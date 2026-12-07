#------train_eval_standalone.py------
#------2026_12_02_Brinley_Hong------
# 将 fullpipeline/ 下的训练链路合并为一个独立脚本（不依赖 src/scripts 包）：
#   dnn.py + focal_loss.py + trainer.py + hierarchical.py + train_hierarchical_dnn.py
#   + src/data/author_dataset.py 的数据加载逻辑
# 训练口径与 fullpipeline 完全一致：
#   - 8:2 分层随机切分（train_test_split, stratify=alliance(num), seed=42）
#   - StandardScaler 仅在训练集 fit
#   - 256-128-64-32，Dense→BN→ReLU→Dropout(0.3)，L2=1e-3（所有 Linear weight）
#   - Adam(1e-3, eps=1e-7)，Focal Loss(alpha=0.25, gamma=2.0) + balanced class weights
#   - ReduceLROnPlateau(factor=0.5, patience=10)、早停 patience=30（均监控训练损失）
#   - 层次模型：先 Formation 父模型，再各 Formation 内 Alliance 子模型，按预测 Formation 路由
# 额外输出：Formation / Alliance 两级的 OA、Macro-F1、Weighted-F1、Balanced Acc、Kappa、
#           Wilson 95% CI、分类报告、混淆矩阵与测试集预测 CSV。
from __future__ import annotations

import argparse
import json
import os
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

# ==================== 全局配置 ====================
BASE_DIR = Path(__file__).resolve().parent
# 兼容脚本放在 fullpipeline/ 或 Train_pytorch/ 两种情况，保证 traindata 路径正确
PROJECT_ROOT = (BASE_DIR.parent if (BASE_DIR.parent / "traindata").exists()
                else BASE_DIR.parents[1])          # .../Eurasia_code
DATA_PATH = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2.csv"
MAPPING_PATH = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2_class_mapping.csv"
OUT_DIR = BASE_DIR / "results_standalone"

EXCLUDED_COLUMNS = ["Index", "Alliance", "X", "Y", "num", "Formation"]
MIN_TRAIN_BATCH = 2
DEFAULT_HIDDEN_UNITS = (256, 128, 64, 32)
DEFAULT_DROPOUT = 0.3
L2 = 0.001

# macOS 上 pip 版 torch 与 conda 版 sklearn 的 OpenMP 运行时共存时，多线程易崩溃；
# fullpipeline 默认限制为 1，这里保持一致，可用 XJ_TORCH_THREADS 覆盖。
torch.set_num_threads(int(os.environ.get("XJ_TORCH_THREADS", "1")))


# ==================== 随机种子与设备 ====================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(prefer: str | None = None) -> torch.device:
    forced = prefer or os.environ.get("XJ_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ==================== 数据加载（合并自 author_dataset.py） ====================
@dataclass
class AuthorDataset:
    X: np.ndarray
    alliance_y: np.ndarray
    formation_y: np.ndarray
    alliance_names: list[str]
    formation_names: list[str]
    feature_columns: list[str]
    mapping: pd.DataFrame

    @property
    def num_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def num_alliances(self) -> int:
        return len(self.alliance_names)

    @property
    def num_formations(self) -> int:
        return len(self.formation_names)


def load_author_dataset(
    data_path: Path,
    mapping_path: Path,
    *,
    expected_features: int = 315,
    expected_alliances: int = 32,
    expected_formations: int = 9,
) -> AuthorDataset:
    data = pd.read_csv(data_path, encoding="utf-8-sig")
    mapping = pd.read_csv(mapping_path, encoding="utf-8-sig")
    merged = data.merge(
        mapping[["Alliance", "Formation", "num"]], on="Alliance", how="left",
        validate="many_to_one",
    )
    if merged["Formation"].isna().any():
        raise ValueError("存在无法映射 Formation 的 Alliance")

    feature_columns = [c for c in merged.columns if c not in EXCLUDED_COLUMNS]
    X = merged[feature_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("特征矩阵存在 NaN/Inf")

    alliance_y = merged["num"].to_numpy(dtype=np.int64)
    alliance_names = mapping.sort_values("num")["Alliance"].tolist()
    formation_names = sorted(mapping["Formation"].unique().tolist())
    formation_id = {name: i for i, name in enumerate(formation_names)}
    formation_y = merged["Formation"].map(formation_id).to_numpy(dtype=np.int64)

    if len(feature_columns) != expected_features:
        raise ValueError(f"预期 {expected_features} 个特征，实际 {len(feature_columns)}")
    if len(alliance_names) != expected_alliances or not np.array_equal(
        np.sort(np.unique(alliance_y)), np.arange(expected_alliances)
    ):
        raise ValueError("Alliance 编码不是完整的 0-31")
    if len(formation_names) != expected_formations or not np.array_equal(
        np.sort(np.unique(formation_y)), np.arange(expected_formations)
    ):
        raise ValueError("Formation 编码不是完整的 0-8")

    return AuthorDataset(X, alliance_y, formation_y, alliance_names,
                         formation_names, feature_columns, mapping)


# ==================== 网络（合并自 dnn.py） ====================
class AllianceDNN(nn.Module):
    def __init__(self, input_dim: int, num_classes: int,
                 hidden_units: Sequence[int] = DEFAULT_HIDDEN_UNITS,
                 dropout: float = DEFAULT_DROPOUT) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_units = tuple(int(u) for u in hidden_units)
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for units in self.hidden_units:
            dense = nn.Linear(in_features, units)
            nn.init.xavier_uniform_(dense.weight)
            nn.init.zeros_(dense.bias)
            layers.append(dense)
            layers.append(nn.BatchNorm1d(units, momentum=0.01, eps=1e-3))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))
            in_features = units
        output_layer = nn.Linear(in_features, self.num_classes)
        nn.init.xavier_uniform_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        layers.append(output_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)

    def l2_weight_parameters(self) -> list[nn.Parameter]:
        return [m.weight for m in self.net if isinstance(m, nn.Linear)]


def build_dnn(input_dim: int, num_classes: int,
              hidden_units: Sequence[int] = DEFAULT_HIDDEN_UNITS,
              dropout: float = DEFAULT_DROPOUT) -> AllianceDNN:
    return AllianceDNN(input_dim, num_classes, hidden_units, dropout)


# ==================== 损失（合并自 focal_loss.py） ====================
class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0,
                 class_weights=None) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        if class_weights is not None:
            self.register_buffer("class_weights",
                                 torch.as_tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        y_pred = y_pred.float().clamp(min=torch.finfo(y_pred.dtype).eps,
                                      max=1.0 - torch.finfo(y_pred.dtype).eps)
        if y_true.dim() == 1:
            y_true = nn.functional.one_hot(
                y_true.long(), num_classes=y_pred.shape[-1]).to(y_pred.dtype)
        cross_entropy = -y_true * torch.log(y_pred)
        weight = self.alpha * torch.pow(1.0 - y_pred, self.gamma)
        per_class = weight * cross_entropy
        if self.class_weights is not None:
            per_class = per_class * self.class_weights.to(per_class.device,
                                                          per_class.dtype)
        return per_class.sum(dim=-1).mean()


# ==================== 训练循环（合并自 trainer.py） ====================
@dataclass
class TrainingConfig:
    epochs: int = 500
    batch_size: int = 64
    learning_rate: float = 0.001
    lr_factor: float = 0.5
    lr_patience: int = 10
    early_stopping_patience: int = 30
    l2: float = 0.001
    adam_epsilon: float = 1e-7
    seed: int = 42
    loss_type: str = "focal"
    alpha: float = 0.25
    gamma: float = 2.0
    use_class_weights: bool = True
    verbose: bool = True


def compute_balanced_class_weights(y, num_classes: int) -> np.ndarray:
    y = np.asarray(y)
    weights = np.ones(int(num_classes), dtype=np.float32)
    present = np.unique(y)
    if present.size:
        weights[present] = compute_class_weight(
            class_weight="balanced", classes=present, y=y).astype(np.float32)
    return weights


def build_criterion(loss_type: str, *, class_weights, alpha: float,
                    gamma: float, device: torch.device):
    if loss_type == "focal":
        focal = FocalLoss(alpha=alpha, gamma=gamma,
                          class_weights=class_weights).to(device)
        return lambda logits, targets: focal(torch.softmax(logits, dim=-1), targets)
    if loss_type == "cce":
        weight = (torch.as_tensor(class_weights, dtype=torch.float32)
                  if class_weights is not None else None)
        ce = nn.CrossEntropyLoss(weight=weight).to(device)
        return lambda logits, targets: ce(logits, targets)
    raise ValueError(f"未知 loss_type：{loss_type}")


def make_batches(X: np.ndarray, y: np.ndarray, batch_size: int,
                 rng: np.random.Generator) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    indices = np.arange(len(X))
    rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        if len(batch_idx) < MIN_TRAIN_BATCH and start > 0:
            continue  # 丢弃长度 1 的尾批，避免 BatchNorm1d 报错
        yield X[batch_idx], y[batch_idx]


def fit_model(model, X, y, config: TrainingConfig, *,
              num_classes: int, class_weights=None) -> dict:
    set_seed(config.seed)
    device = get_device()
    model.to(device)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config.learning_rate, eps=config.adam_epsilon)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.lr_factor, patience=config.lr_patience)

    if class_weights is None and config.use_class_weights:
        class_weights = compute_balanced_class_weights(y, num_classes)
    criterion = build_criterion(config.loss_type, class_weights=class_weights,
                                alpha=config.alpha, gamma=config.gamma, device=device)

    weight_params = model.l2_weight_parameters()
    rng = np.random.default_rng(config.seed)
    history = {"loss": [], "accuracy": []}
    best_loss, best_state, patience_counter = float("inf"), None, 0

    model.train()
    for epoch in range(config.epochs):
        epoch_loss, epoch_correct, epoch_count = 0.0, 0, 0
        for xb, yb in make_batches(X, y, config.batch_size, rng):
            xb_t = torch.as_tensor(xb, dtype=torch.float32, device=device)
            yb_t = torch.as_tensor(yb, dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits = model(xb_t)
            loss = criterion(logits, yb_t)
            if config.l2 > 0 and weight_params:
                loss = loss + config.l2 * sum(w.pow(2).sum() for w in weight_params)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(yb)
            with torch.no_grad():
                epoch_correct += int((logits.argmax(dim=-1) == yb_t).sum().item())
            epoch_count += len(yb)

        avg_loss = epoch_loss / max(epoch_count, 1)
        avg_acc = epoch_correct / max(epoch_count, 1)
        history["loss"].append(avg_loss)
        history["accuracy"].append(avg_acc)
        scheduler.step(avg_loss)

        if avg_loss < best_loss - 1e-9:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if config.verbose and ((epoch + 1) % 50 == 0 or epoch == 0):
            print(f"    epoch {epoch + 1:>4d}/{config.epochs} loss={avg_loss:.6f} "
                  f"acc={avg_acc:.4f} lr={optimizer.param_groups[0]['lr']:.2e}")
        if patience_counter >= config.early_stopping_patience:
            if config.verbose:
                print(f"    早停于第 {epoch + 1} 轮（最佳训练损失 {best_loss:.6f}）")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_proba(model, X, *, device=None, batch_size: int = 16384) -> np.ndarray:
    device = device or get_device()
    model.to(device)
    model.eval()
    X = np.asarray(X, dtype=np.float32)
    out = np.empty((len(X), model.num_classes), dtype=np.float32)
    for start in range(0, len(X), batch_size):
        chunk = torch.as_tensor(X[start:start + batch_size],
                                dtype=torch.float32, device=device)
        out[start:start + batch_size] = model.predict_proba(chunk).cpu().numpy()
    return out


# ==================== 层次结构（合并自 hierarchical.py） ====================
@dataclass
class HierarchySpec:
    formation_names: list[str]
    alliance_names: list[str]
    children: dict[int, list[int]] = field(default_factory=dict)
    singletons: dict[int, int] = field(default_factory=dict)

    @property
    def num_formations(self) -> int:
        return len(self.formation_names)

    @property
    def num_alliances(self) -> int:
        return len(self.alliance_names)

    def local_map(self, formation_index: int) -> np.ndarray:
        nums = self.children[formation_index]
        table = np.full(max(nums) + 1, -1, dtype=np.int64)
        table[nums] = np.arange(len(nums), dtype=np.int64)
        return table


@dataclass
class HierarchicalModels:
    formation_model: AllianceDNN
    child_models: dict[int, AllianceDNN]
    histories: dict[str, dict] = field(default_factory=dict)


def build_hierarchy(mapping: pd.DataFrame, *, alliance_names: list[str],
                    formation_names: list[str]) -> HierarchySpec:
    name_to_index = {n: i for i, n in enumerate(formation_names)}
    grouped: dict[int, list[int]] = {i: [] for i in range(len(formation_names))}
    for _, row in mapping.iterrows():
        grouped[name_to_index[row["Formation"]]].append(int(row["num"]))

    children, singletons = {}, {}
    for idx, nums in grouped.items():
        nums = sorted(nums)
        if not nums:
            raise ValueError(f"Formation {formation_names[idx]} 没有 Alliance")
        if len(nums) == 1:
            singletons[idx] = nums[0]
        else:
            children[idx] = nums
    return HierarchySpec(list(formation_names), list(alliance_names),
                         children, singletons)


def train_hierarchy(X_train, formation_y, alliance_y, spec, config: TrainingConfig,
                    *, hidden_units=DEFAULT_HIDDEN_UNITS, dropout=DEFAULT_DROPOUT):
    X_train = np.asarray(X_train, dtype=np.float32)
    formation_y = np.asarray(formation_y, dtype=np.int64)
    alliance_y = np.asarray(alliance_y, dtype=np.int64)
    input_dim = X_train.shape[1]

    set_seed(config.seed)
    formation_model = build_dnn(input_dim, spec.num_formations, hidden_units, dropout)
    print("  训练 Formation 父模型……")
    histories = {"formation": fit_model(formation_model, X_train, formation_y,
                                        config, num_classes=spec.num_formations)}

    child_models: dict[int, AllianceDNN] = {}
    for formation_index, nums in spec.children.items():
        mask = formation_y == formation_index
        X_child = X_train[mask]
        if len(X_child) < 2:
            raise ValueError(f"Formation {formation_index} 样本不足，无法训练子模型")
        local_y = spec.local_map(formation_index)[alliance_y[mask]]
        if (local_y < 0).any():
            raise ValueError(f"Formation {formation_index} 出现组外 Alliance")
        set_seed(config.seed)
        child = build_dnn(input_dim, len(nums), hidden_units, dropout)
        print(f"  训练子模型 Formation[{formation_index}] "
              f"{spec.formation_names[formation_index]}（{len(nums)} 个 Alliance, "
              f"{len(X_child)} 样本）……")
        histories[f"formation_{formation_index:02d}"] = fit_model(
            child, X_child, local_y, config, num_classes=len(nums))
        child_models[formation_index] = child

    return HierarchicalModels(formation_model, child_models, histories)


def route_hierarchical(models: HierarchicalModels, spec: HierarchySpec, X):
    X = np.asarray(X, dtype=np.float32)
    formation_proba = predict_proba(models.formation_model, X)
    formation_pred = formation_proba.argmax(axis=1)
    alliance_pred = np.full(len(X), -1, dtype=np.int64)
    for formation_index in np.unique(formation_pred):
        mask = formation_pred == formation_index
        if formation_index in spec.singletons:
            alliance_pred[mask] = spec.singletons[formation_index]
        else:
            child = models.child_models[int(formation_index)]
            local_pred = predict_proba(child, X[mask]).argmax(axis=1)
            alliance_pred[mask] = np.asarray(
                spec.children[int(formation_index)])[local_pred]
    if (alliance_pred < 0).any():
        raise ValueError("存在未能路由的样本")
    return formation_pred.astype(np.int64), alliance_pred


# ==================== 指标 ====================
def wilson_ci(acc: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0 or not np.isfinite(acc):
        return float("nan"), float("nan")
    denom = 1 + z * z / n
    center = (acc + z * z / (2 * n)) / denom
    half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / denom
    return float(center - half), float(center + half)


def score(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    oa = float(accuracy_score(y_true, y_pred))
    lo, hi = wilson_ci(oa, len(y_true))
    return {
        "n": int(len(y_true)),
        "OA": oa,
        "OA_ci_low": lo,
        "OA_ci_high": hi,
        "MacroF1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "WeightedF1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "BalancedAcc": float(balanced_accuracy_score(y_true, y_pred)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def write_confusion(path: Path, y_true, y_pred, labels, names) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    frame = pd.DataFrame(matrix, index=[f"{i}_{names[i]}" for i in labels])
    frame.columns = [f"{i}_{names[i]}" for i in labels]
    frame.to_csv(path, encoding="utf-8-sig")


def report_block(title: str, y_true, y_pred, labels, names) -> str:
    return (f"\n=== {title} ===\n"
            + classification_report(y_true, y_pred, labels=labels,
                                    target_names=names, zero_division=0)
            + "\nconfusion_matrix:\n"
            + str(confusion_matrix(y_true, y_pred, labels=labels)) + "\n")


# ==================== 主流程 ====================
def run(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"torch: {torch.__version__} | device: {get_device()} | seed: {args.seed}")
    dataset = load_author_dataset(Path(args.data), Path(args.mapping))
    spec = build_hierarchy(dataset.mapping,
                           alliance_names=dataset.alliance_names,
                           formation_names=dataset.formation_names)

    X_train, X_test, alliance_train, alliance_test, formation_train, formation_test = (
        train_test_split(dataset.X, dataset.alliance_y, dataset.formation_y,
                         test_size=args.test_size, random_state=args.seed,
                         stratify=dataset.alliance_y))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    print(f"特征 {dataset.num_features} | Formation {spec.num_formations} | "
          f"Alliance {spec.num_alliances} | 训练 {X_train.shape} | 测试 {X_test.shape}")

    config = TrainingConfig(epochs=args.epochs, batch_size=args.batch_size,
                            l2=args.l2, seed=args.seed, loss_type=args.loss,
                            verbose=True)
    kinds = ["flat", "hierarchy"] if args.model == "both" else [args.model]
    summary: dict[str, dict] = {}
    reports: list[str] = []
    predictions = pd.DataFrame()

    num_to_formation = (dataset.mapping.drop_duplicates("num")
                        .set_index("num")["Formation"]
                        .map({n: i for i, n in enumerate(dataset.formation_names)})
                        .to_dict())

    for kind in kinds:
        print(f"\n===== 训练 {kind} =====")
        if kind == "flat":
            set_seed(args.seed)
            model = build_dnn(X_train.shape[1], spec.num_alliances)
            hist = fit_model(model, X_train, alliance_train, config,
                             num_classes=spec.num_alliances)
            alliance_pred = predict_proba(model, X_test).argmax(axis=1)
            formation_pred = np.array(
                [num_to_formation[int(v)] for v in alliance_pred], dtype=np.int64)
        else:
            models = train_hierarchy(X_train, formation_train, alliance_train,
                                     spec, config)
            hist = models.histories
            formation_pred, alliance_pred = route_hierarchical(models, spec, X_test)

        # 训练集（样本内）精度：仅用于诊断过拟合，不影响训练过程本身
        if kind == "flat":
            train_alliance_pred = predict_proba(model, X_train).argmax(axis=1)
            train_formation_pred = np.array(
                [num_to_formation[int(v)] for v in train_alliance_pred], dtype=np.int64)
        else:
            train_formation_pred, train_alliance_pred = route_hierarchical(
                models, spec, X_train)
        train_formation_metrics = score(formation_train, train_formation_pred)
        train_alliance_metrics = score(alliance_train, train_alliance_pred)

        formation_metrics = score(formation_test, formation_pred)
        alliance_metrics = score(alliance_test, alliance_pred)
        summary[kind] = {"formation": formation_metrics,
                         "alliance": alliance_metrics,
                         "train_formation": train_formation_metrics,
                         "train_alliance": train_alliance_metrics}

        reports.append(report_block(f"[{kind}] Formation test", formation_test,
                                    formation_pred, list(range(spec.num_formations)),
                                    spec.formation_names))
        reports.append(report_block(f"[{kind}] Alliance test", alliance_test,
                                    alliance_pred, list(range(spec.num_alliances)),
                                    spec.alliance_names))
        write_confusion(out_dir / f"confusion_{kind}_formation.csv",
                        formation_test, formation_pred,
                        list(range(spec.num_formations)), spec.formation_names)
        write_confusion(out_dir / f"confusion_{kind}_alliance.csv",
                        alliance_test, alliance_pred,
                        list(range(spec.num_alliances)), spec.alliance_names)

        predictions = pd.DataFrame({
            "split": "test",
            "model": kind,
            "alliance_true": alliance_test,
            "alliance_pred": alliance_pred,
            "formation_true": formation_test,
            "formation_pred": formation_pred,
        })

        print(f"[{kind}] Formation: OA={formation_metrics['OA']:.4f} "
              f"[{formation_metrics['OA_ci_low']:.3f}-{formation_metrics['OA_ci_high']:.3f}] "
              f"MacroF1={formation_metrics['MacroF1']:.4f} "
              f"Kappa={formation_metrics['Kappa']:.4f}")
        print(f"[{kind}] Alliance : OA={alliance_metrics['OA']:.4f} "
              f"[{alliance_metrics['OA_ci_low']:.3f}-{alliance_metrics['OA_ci_high']:.3f}] "
              f"MacroF1={alliance_metrics['MacroF1']:.4f} "
              f"Kappa={alliance_metrics['Kappa']:.4f}")
        print(f"[{kind}] Train    Formation OA={train_formation_metrics['OA']:.4f} "
              f"MacroF1={train_formation_metrics['MacroF1']:.4f} | "
              f"Alliance OA={train_alliance_metrics['OA']:.4f} "
              f"MacroF1={train_alliance_metrics['MacroF1']:.4f}")

        predictions.to_csv(out_dir / f"predictions_{kind}.csv",
                           index=False, encoding="utf-8-sig")

    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "reports.txt").write_text("".join(reports), encoding="utf-8")

    print("\n===== 汇总 =====")
    rows = []
    for kind, payload in summary.items():
        for level in ("train_formation", "train_alliance", "formation", "alliance"):
            rows.append({"model": kind, "level": level, **payload[level]})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n输出目录: {out_dir}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="单文件版 Formation→Alliance DNN 训练与评估")
    parser.add_argument("--model", choices=["hierarchy", "flat", "both"],
                        default="hierarchy")
    parser.add_argument("--loss", dest="loss", choices=["focal", "cce"],
                        default="focal")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--mapping", type=Path, default=MAPPING_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--l2", type=float, default=L2)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
