"""test1217 独立实验核心。

设计目标：
- 不修改现有 Train_pytorch/scripts/hierarchical_mlp 下的任何脚本与 results/ 下的任何成果；
- 复用 hierarchy_core 的数据读取、分层切分、指标计算，保证与既有实验可比；
- 在此之上增加可迭代的模型/损失/权重/监控/路由/生态特征选项，供 test1217 分区内
  的持续实验使用。

科学依据（均写入配置与结果，便于追溯）：
1. Formation→Alliance 层次结构对应植被分类体系；
2. 软路由 P(Alliance)=Σ_f P(Formation=f)·P(Alliance|Formation=f) 是层次概率的
   严格边缘化，避免父模型硬路由的误差放大；
3. 物候派生特征（峰值、振幅、积分、返青期）是草地群落区分的重要生态性状；
4. 先验/logit 调整用于在总体精度与稀有类召回之间做显式权衡；
5. 标准化与缺失插补只在训练集 fit，测试集不参与任何拟合。
"""
from __future__ import annotations

import json
import logging
import math
import re
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn

# 只读复用现有共享核心，不修改其任何文件
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = PROJECT_ROOT / "Train_pytorch" / "scripts" / "hierarchical_mlp"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))
import hierarchy_core as hc  # noqa: E402

TEST_ROOT = PROJECT_ROOT / "test1217"
DEFAULT_DATA = PROJECT_ROOT / "traindata" / "EA_CA_traindata_deleted1217.csv"

# 与 EA/MLP_4_hierarchy_EA.py 保持一致：标签、坐标、编号与质量标记列不参与建模
META_COLUMNS = [
    "Index", "Alliance", "Formation", "num",
    "X", "Y", "x", "y", "lon", "lat", "longitude", "latitude",
    "system:index", ".geo", "FormationCode", "Group", "GroupCode",
    "SubFormation", "SubtypeCode", "Region", "CoordFlag", "Included",
    "LabelN", "NRows", "PixelRows",
]


# ==================== 配置 ====================
@dataclass
class TestConfig:
    name: str = "exp"
    data: str = str(DEFAULT_DATA)
    out_dir: str = ""
    seed: int = 42
    seeds: tuple[int, ...] = ()
    model_type: str = "hierarchy"          # hierarchy | flat
    arch: str = "mlp"                      # mlp | lnmlp | resmlp
    hidden_units: tuple[int, ...] = (256, 128, 64, 32)
    dropout: float = 0.3
    activation: str = "relu"
    loss: str = "focal"                    # focal | cce
    alpha: float = 0.25
    gamma: float = 2.0
    label_smoothing: float = 0.0
    class_weight_mode: str = "balanced"    # none | balanced | sqrt | capped
    class_weight_cap: float = 3.0
    monitor: str = "loss"                  # loss | oa | macro_f1 | balanced_acc
    scheduler: str = "plateau"             # plateau | cosine | none
    sched_on_loss: bool = False
    lr_factor: float = 0.5
    lr_patience: int = 10
    epochs: int = 500
    batch_size: int = 64
    lr: float = 1e-3
    l2: float = 1e-3
    optimizer: str = "adam"                # adam | adamw
    early_stopping_patience: int = 30
    na_policy: str = "median"              # drop | median | zero
    drop_features: tuple[str, ...] = ()
    derived_phenology: bool = False
    parent_temperature: float = 1.0
    prior_taus: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)
    bootstrap: int = 200
    smoke: bool = False
    smoke_max_per_class: int = 12
    device: str | None = None
    save_models: bool = False
    test_size: float = 0.2
    val_size: float = 0.1

    def to_json(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, Path):
                d[k] = str(v)
            elif isinstance(v, tuple):
                d[k] = list(v)
        return d


# ==================== 日志与工具 ====================
def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("test1217")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                               default=_json_default), encoding="utf-8")


# ==================== 物候派生特征 ====================
def add_phenology_features(dataset: hc.Dataset, logger: logging.Logger) -> hc.Dataset:
    """从逐期 EVI/NDVI/LAI/FPAR/GPP 序列提取物候性状。

    生态学依据：草地群系/群丛的区分常依赖生长季开始时间、峰值时间、峰值大小、
    季节振幅与年积分（生产力）。这些统计量对云污染和缺失比单期值更稳健。
    """
    prefixes = ["EVI", "NDVI", "LAI", "FPAR", "GPP"]
    metric_names = ["mean", "std", "min", "max", "amp", "integral", "peak", "sos"]
    new_cols: list[str] = []
    new_feats: list[np.ndarray] = []
    n = len(dataset.X)
    for prefix in prefixes:
        pattern = re.compile(rf"^{prefix}\d{{6}}$")
        cols = sorted([c for c in dataset.feature_columns if pattern.match(c)],
                      key=lambda c: c[len(prefix):])
        if len(cols) < 4:
            continue
        idxs = [dataset.feature_columns.index(c) for c in cols]
        series = dataset.X[:, idxs].astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(series, axis=1)
            std = np.nanstd(series, axis=1)
            mn = np.nanmin(series, axis=1)
            mx = np.nanmax(series, axis=1)
            amp = mx - mn
            integral = np.nansum(series, axis=1)
        peak = np.full(n, np.nan, dtype=np.float64)
        sos = np.full(n, np.nan, dtype=np.float64)
        denom = max(len(cols) - 1, 1)
        for i in range(n):
            row = series[i]
            if np.isfinite(row).any():
                peak[i] = float(np.nanargmax(row)) / denom
                rmin = np.nanmin(row)
                rmax = np.nanmax(row)
                thr = rmin + 0.2 * (rmax - rmin)
                above = np.where(np.isfinite(row) & (row >= thr))[0]
                if len(above):
                    sos[i] = float(above[0]) / denom
        for name, arr in zip(metric_names,
                             [mean, std, mn, mx, amp, integral, peak, sos]):
            new_cols.append(f"{prefix}_pheno_{name}")
            new_feats.append(arr.astype(np.float32))
    if not new_feats:
        logger.warning("未找到可提取物候的时序特征列，跳过物候派生")
        return dataset
    X_new = np.column_stack([dataset.X] + new_feats).astype(np.float32)
    logger.info("物候派生特征：新增 %d 列（%d -> %d）",
                len(new_cols), dataset.num_features, X_new.shape[1])
    return hc.Dataset(
        X_new, dataset.alliance_y, dataset.formation_y,
        list(dataset.feature_columns) + new_cols,
        dataset.alliance_names, dataset.formation_names,
        dataset.mapping, dataset.frame, dataset.num_to_formation,
    )


# ==================== 模型 ====================
def _make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"未知激活函数: {name}")


class LNMLP(nn.Module):
    """LayerNorm + SiLU/ReLU 的 MLP；与现有 BN+ReLU 版本构成受控对照。"""

    def __init__(self, input_dim: int, num_classes: int,
                 hidden_units: Sequence[int] = (256, 128, 64, 32),
                 dropout: float = 0.3, activation: str = "silu") -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_units = tuple(int(u) for u in hidden_units)
        self.dropout = float(dropout)
        self.activation = activation
        layers: list[nn.Module] = []
        in_features = self.input_dim
        for units in self.hidden_units:
            dense = nn.Linear(in_features, units)
            nn.init.xavier_uniform_(dense.weight)
            nn.init.zeros_(dense.bias)
            layers.extend([dense, nn.LayerNorm(units), _make_activation(activation),
                           nn.Dropout(self.dropout)])
            in_features = units
        out = nn.Linear(in_features, self.num_classes)
        nn.init.xavier_uniform_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)

    def l2_weight_parameters(self) -> list[nn.Parameter]:
        return [m.weight for m in self.net if isinstance(m, nn.Linear)]


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float, activation: str = "silu") -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.act = _make_activation(activation)
        self.drop = nn.Dropout(dropout)
        for linear in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.ln1(self.fc1(x)))
        h = self.drop(h)
        h = self.ln2(self.fc2(h))
        return self.act(x + h)


class ResMLP(nn.Module):
    """残差 MLP：输入投影 + N 个残差块 + 线性分类头。"""

    def __init__(self, input_dim: int, num_classes: int,
                 hidden_units: Sequence[int] = (256, 256, 256, 256),
                 dropout: float = 0.3, activation: str = "silu") -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_units = tuple(int(u) for u in hidden_units)
        self.dropout = float(dropout)
        self.activation = activation
        width = int(self.hidden_units[0])
        self.inp = nn.Sequential(
            nn.Linear(self.input_dim, width), nn.LayerNorm(width),
            _make_activation(activation), nn.Dropout(self.dropout))
        n_blocks = max(1, len(self.hidden_units))
        self.blocks = nn.ModuleList(
            [ResidualBlock(width, self.dropout, activation) for _ in range(n_blocks)])
        self.out = nn.Linear(width, self.num_classes)
        for m in (self.inp[0], self.out):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)

    def l2_weight_parameters(self) -> list[nn.Parameter]:
        return [m.weight for m in self.modules() if isinstance(m, nn.Linear)]


def build_model(cfg: TestConfig, input_dim: int, num_classes: int,
                device: torch.device) -> nn.Module:
    if cfg.arch == "mlp":
        model = hc.AllianceDNN(input_dim, num_classes, tuple(cfg.hidden_units), cfg.dropout)
    elif cfg.arch == "lnmlp":
        model = LNMLP(input_dim, num_classes, tuple(cfg.hidden_units),
                      cfg.dropout, cfg.activation)
    elif cfg.arch == "resmlp":
        model = ResMLP(input_dim, num_classes, tuple(cfg.hidden_units),
                       cfg.dropout, cfg.activation)
    else:
        raise ValueError(f"未知 arch: {cfg.arch}")
    return model.to(device)


# ==================== 损失与训练 ====================
def make_criterion(cfg: TestConfig, class_weights, device: torch.device):
    if cfg.loss == "focal":
        focal = hc.FocalLoss(alpha=cfg.alpha, gamma=cfg.gamma,
                             class_weights=class_weights).to(device)
        return lambda logits, targets: focal(torch.softmax(logits, dim=-1), targets)
    if cfg.loss == "cce":
        weight = (torch.as_tensor(class_weights, dtype=torch.float32, device=device)
                  if class_weights is not None else None)
        ce = nn.CrossEntropyLoss(weight=weight,
                                 label_smoothing=float(cfg.label_smoothing)).to(device)
        return lambda logits, targets: ce(logits, targets)
    raise ValueError(f"未知 loss: {cfg.loss}")


@torch.no_grad()
def eval_model(model: nn.Module, X: np.ndarray, y: np.ndarray, criterion,
               device: torch.device, batch_size: int = 4096
               ) -> tuple[float, float, float, float]:
    """返回 (加权损失, OA, macro-F1, balanced accuracy)。"""
    if len(X) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    model.eval()
    total_loss, correct = 0.0, 0
    preds = np.empty(len(X), dtype=np.int64)
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[start:start + batch_size], dtype=torch.long, device=device)
        logits = model(xb)
        total_loss += float(criterion(logits, yb).item()) * len(yb)
        pred = logits.argmax(dim=-1)
        preds[start:start + len(yb)] = pred.cpu().numpy()
        correct += int((pred == yb).sum().item())
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y, preds))
    return total_loss / len(X), correct / len(X), macro_f1, bal_acc


def train_single(cfg: TestConfig, input_dim: int, num_classes: int,
                 X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray, y_val: np.ndarray,
                 device: torch.device, logger: logging.Logger, name: str
                 ) -> tuple[nn.Module, dict]:
    hc.set_seed(cfg.seed)
    model = build_model(cfg, input_dim, num_classes, device)
    class_weights = hc.compute_class_weights(
        y_train, num_classes, cfg.class_weight_mode, cfg.class_weight_cap)
    criterion = make_criterion(cfg, class_weights, device)

    if cfg.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-7)
        manual_l2 = True
    elif cfg.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                      eps=1e-7, weight_decay=cfg.l2)
        manual_l2 = False
    else:
        raise ValueError(f"未知 optimizer: {cfg.optimizer}")
    l2_params = model.l2_weight_parameters() if manual_l2 else []

    if cfg.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min" if cfg.monitor == "loss" else "max",
            factor=cfg.lr_factor, patience=cfg.lr_patience)
    elif cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.01)
    elif cfg.scheduler == "none":
        scheduler = None
    else:
        raise ValueError(f"未知 scheduler: {cfg.scheduler}")

    rng = np.random.default_rng(cfg.seed)
    use_val = len(X_val) > 0
    if not use_val:
        logger.warning("%s: 验证集为空，早停/调度退化为训练指标", name)
    use_max = use_val and cfg.monitor in ("oa", "macro_f1", "balanced_acc")
    best_score = -float("inf") if use_max else float("inf")
    tol = 1e-6 if (use_val and cfg.monitor in ("macro_f1", "balanced_acc")) else 1e-9
    best_state, best_epoch, patience_counter, epochs_run = None, 0, 0, 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "val_macro_f1": [], "val_balanced_acc": [], "monitor_metric": cfg.monitor}

    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss, epoch_correct = 0.0, 0
        for batch in hc.make_batches(len(X_train), cfg.batch_size, rng):
            xb = torch.as_tensor(np.ascontiguousarray(X_train[batch]),
                                 dtype=torch.float32, device=device)
            yb = torch.as_tensor(y_train[batch], dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            if cfg.l2 > 0 and l2_params:
                loss = loss + cfg.l2 * sum(w.pow(2).sum() for w in l2_params)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(batch)
            epoch_correct += int((logits.argmax(dim=-1) == yb).sum().item())
        train_loss = epoch_loss / len(X_train)
        train_acc = epoch_correct / len(X_train)

        if use_val:
            val_loss, val_acc, val_f1, val_bal = eval_model(
                model, X_val, y_val, criterion, device)
            if cfg.monitor == "loss":
                monitor, sched_metric = val_loss, val_loss
            elif cfg.monitor == "oa":
                monitor, sched_metric = val_acc, val_acc
            elif cfg.monitor == "macro_f1":
                monitor = val_f1
                sched_metric = val_loss if cfg.sched_on_loss else val_f1
            elif cfg.monitor == "balanced_acc":
                monitor = val_bal
                sched_metric = val_loss if cfg.sched_on_loss else val_bal
            else:
                raise ValueError(f"未知 monitor: {cfg.monitor}")
        else:
            val_loss = val_acc = val_f1 = val_bal = float("nan")
            monitor = train_acc if cfg.monitor != "loss" else train_loss
            sched_metric = monitor

        if scheduler is not None:
            if cfg.scheduler == "plateau":
                scheduler.step(sched_metric)
            else:
                scheduler.step()

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["val_macro_f1"].append(float(val_f1))
        history["val_balanced_acc"].append(float(val_bal))
        epochs_run = epoch + 1

        improved = ((monitor > best_score + tol) if use_max
                    else (monitor < best_score - 1e-9))
        if improved:
            best_score = monitor
            best_epoch = epochs_run
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 25 == 0 or epoch == 0:
            logger.info("  %s epoch %4d | train_loss=%.5f acc=%.4f | "
                        "val_loss=%s acc=%s f1=%s bal=%s | monitor=%.4f | lr=%.2e",
                        name, epochs_run, train_loss, train_acc,
                        f"{val_loss:.5f}" if use_val else "NA",
                        f"{val_acc:.4f}" if use_val else "NA",
                        f"{val_f1:.4f}" if use_val else "NA",
                        f"{val_bal:.4f}" if use_val else "NA",
                        monitor, optimizer.param_groups[0]["lr"])
        if patience_counter >= cfg.early_stopping_patience:
            logger.info("  %s 早停于第 %d 轮（最佳 %s=%.6f, 最佳轮次 %d）",
                        name, epochs_run, cfg.monitor, best_score, best_epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = int(best_epoch)
    history["best_monitor"] = float(best_score)
    history["epochs_run"] = int(epochs_run)
    return model, history


# ==================== 层次训练与路由 ====================
def train_hierarchy_one_seed(dataset: hc.Dataset, split: np.ndarray,
                             X_scaled: np.ndarray, spec: hc.HierarchySpec,
                             cfg: TestConfig, device: torch.device,
                             logger: logging.Logger) -> dict:
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]
    logger.info("  训练 Formation 父模型（arch=%s, loss=%s, weights=%s, monitor=%s）",
                cfg.arch, cfg.loss, cfg.class_weight_mode, cfg.monitor)
    formation_model, hist = train_single(
        cfg, dataset.num_features, spec.num_formations,
        X_scaled[tr], dataset.formation_y[tr],
        X_scaled[va], dataset.formation_y[va],
        device, logger, "Formation")
    children, histories = {}, {"formation": hist}
    for f, nums in spec.children.items():
        mask_tr = tr[dataset.formation_y[tr] == f]
        if len(mask_tr) < hc.MIN_TRAIN_BATCH:
            raise ValueError(f"Formation {f} 训练样本不足")
        local = spec.local_map(f)
        y_tr = local[dataset.alliance_y[mask_tr]]
        if (y_tr < 0).any():
            raise ValueError(f"Formation {f} 训练集出现组外 Alliance")
        mask_va = va[dataset.formation_y[va] == f]
        y_va_all = local[dataset.alliance_y[mask_va]]
        keep = y_va_all >= 0
        mask_va, y_va = mask_va[keep], y_va_all[keep]
        logger.info("  训练子模型 Formation[%d] %s（%d Alliance, 训练 %d, 验证 %d）",
                    f, spec.formation_names[f], len(nums), len(mask_tr), len(mask_va))
        child, chist = train_single(
            cfg, dataset.num_features, len(nums),
            X_scaled[mask_tr], y_tr, X_scaled[mask_va], y_va,
            device, logger, f"Formation[{f}]-{spec.formation_names[f]}")
        children[f] = child
        histories[f"formation_{f:02d}"] = chist
    return {"formation_model": formation_model, "child_models": children,
            "histories": histories}


def train_hierarchy(dataset: hc.Dataset, split: np.ndarray, X_scaled: np.ndarray,
                    spec: hc.HierarchySpec, cfg: TestConfig, device: torch.device,
                    logger: logging.Logger) -> list[dict]:
    seeds = tuple(cfg.seeds) if cfg.seeds else (cfg.seed,)
    bundles = []
    for seed in seeds:
        logger.info("===== seed %d / %d =====", seed, len(seeds))
        cfg_seed = replace(cfg, seed=int(seed))
        bundles.append(train_hierarchy_one_seed(dataset, split, X_scaled, spec,
                                                cfg_seed, device, logger))
    return bundles


@torch.no_grad()
def ensemble_probabilities(bundles: list[dict], X: np.ndarray,
                           spec: hc.HierarchySpec, device: torch.device
                           ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    formation_probs = [hc.predict_proba(b["formation_model"], X, device)
                       for b in bundles]
    formation_prob = np.mean(formation_probs, axis=0).astype(np.float32)
    child_probs: dict[int, np.ndarray] = {}
    for f in spec.children:
        probs = [hc.predict_proba(b["child_models"][f], X, device) for b in bundles]
        child_probs[f] = np.mean(probs, axis=0).astype(np.float32)
    return formation_prob, child_probs


def route_hard(formation_prob: np.ndarray, child_probs: dict[int, np.ndarray],
               spec: hc.HierarchySpec, num_alliances: int
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(formation_prob)
    formation_pred = formation_prob.argmax(axis=1).astype(np.int64)
    alliance_pred = np.full(n, -1, dtype=np.int64)
    confidence = np.zeros(n, dtype=np.float32)
    for f in range(spec.num_formations):
        mask = formation_pred == f
        if not mask.any():
            continue
        if f in spec.singletons:
            alliance_pred[mask] = spec.singletons[f]
            confidence[mask] = formation_prob[mask, f]
        else:
            cp = child_probs[f][mask]
            local = cp.argmax(axis=1)
            alliance_pred[mask] = np.asarray(spec.children[f])[local]
            confidence[mask] = formation_prob[mask, f] * cp[np.arange(len(local)), local]
    if (alliance_pred < 0).any():
        raise ValueError("存在未能路由的样本")
    return formation_pred, alliance_pred, confidence


def soft_scores(formation_prob: np.ndarray, child_probs: dict[int, np.ndarray],
                spec: hc.HierarchySpec, num_alliances: int,
                temperature: float = 1.0) -> np.ndarray:
    """P(Alliance=a) = Σ_f P(Formation=f) P(Alliance=a | Formation=f)。"""
    p = np.asarray(formation_prob, dtype=np.float64)
    if temperature != 1.0:
        p = np.exp(np.log(np.clip(p, 1e-12, None)) / temperature)
        p = p / p.sum(axis=1, keepdims=True)
    scores = np.zeros((len(p), num_alliances), dtype=np.float64)
    for f in range(spec.num_formations):
        if f in spec.singletons:
            scores[:, spec.singletons[f]] += p[:, f]
        else:
            cols = np.asarray(spec.children[f])
            scores[:, cols] += p[:, f][:, None] * np.asarray(child_probs[f], dtype=np.float64)
    return scores


def apply_prior_adjustment(scores: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    if tau == 0.0:
        return scores
    adj = np.power(np.clip(prior, 1e-12, None), -float(tau))
    return scores * adj[None, :]


def route_oracle(formation_true: np.ndarray, child_probs: dict[int, np.ndarray],
                 spec: hc.HierarchySpec, num_alliances: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    n = len(formation_true)
    alliance_pred = np.full(n, -1, dtype=np.int64)
    confidence = np.zeros(n, dtype=np.float32)
    for f in range(spec.num_formations):
        mask = formation_true == f
        if not mask.any():
            continue
        if f in spec.singletons:
            alliance_pred[mask] = spec.singletons[f]
            confidence[mask] = 1.0
        else:
            cp = child_probs[f][mask]
            local = cp.argmax(axis=1)
            alliance_pred[mask] = np.asarray(spec.children[f])[local]
            confidence[mask] = cp[np.arange(len(local)), local]
    if (alliance_pred < 0).any():
        raise ValueError("Oracle 路由存在未覆盖样本")
    return alliance_pred, confidence


# ==================== 保存模型 ====================
def save_model(model: nn.Module, cfg: TestConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": {
            "input_dim": int(model.input_dim),
            "num_classes": int(model.num_classes),
            "hidden_units": list(model.hidden_units),
            "dropout": float(model.dropout),
            "arch": cfg.arch,
            "activation": cfg.activation,
        },
    }, path)


# ==================== 主实验流程 ====================
def _metrics_block(y_true, y_pred, labels, n_boot, seed):
    return hc.compute_metrics(y_true, y_pred, labels, n_boot, seed)


def _test_identifiers(dataset: hc.Dataset, test_idx: np.ndarray) -> dict:
    frame = dataset.frame
    return {
        "Index": frame["Index"].to_numpy()[test_idx]
        if "Index" in frame.columns else np.arange(len(test_idx)),
        "X": frame["X"].to_numpy()[test_idx] if "X" in frame.columns else np.nan,
        "Y": frame["Y"].to_numpy()[test_idx] if "Y" in frame.columns else np.nan,
    }


def run_experiment(cfg: TestConfig) -> dict:
    out_dir = Path(cfg.out_dir) if cfg.out_dir else TEST_ROOT / "results" / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir)
    device = hc.get_device(cfg.device)
    logger.info("torch=%s | device=%s | seed=%d | threads=%d",
                torch.__version__, device, cfg.seed, torch.get_num_threads())
    logger.info("config=%s", json.dumps(cfg.to_json(), ensure_ascii=False))

    dataset, na_info = hc.load_ea_dataset(
        Path(cfg.data), expected_features=None, meta_columns=tuple(META_COLUMNS),
        na_policy=cfg.na_policy, drop_features=tuple(cfg.drop_features),
        logger=logger)
    if cfg.derived_phenology:
        dataset = add_phenology_features(dataset, logger)
    if cfg.smoke:
        rng = np.random.RandomState(cfg.seed)
        keep = []
        for c in np.unique(dataset.alliance_y):
            idx = np.where(dataset.alliance_y == c)[0]
            rng.shuffle(idx)
            keep.extend(idx[:cfg.smoke_max_per_class].tolist())
        keep = np.sort(np.array(keep, dtype=int))
        dataset = hc.subset_dataset(dataset, keep)
        logger.info("[SMOKE] 子采样后: %d 样本", len(dataset.X))
    logger.info("数据: %d 样本, %d 特征, %d Formation, %d Alliance",
                len(dataset.X), dataset.num_features, dataset.num_formations,
                dataset.num_alliances)

    split_cfg = hc.ExperimentConfig(
        split="stratified", test_size=cfg.test_size, val_size=cfg.val_size,
        seed=cfg.seed)
    split = hc.make_split(dataset.alliance_y, dataset.frame, split_cfg, logger)
    split_info = hc.describe_split(split, dataset, logger)
    split_frame = dataset.frame.copy()
    split_frame["split"] = split
    split_frame.to_csv(out_dir / "split_assignment.csv", index=False,
                       encoding="utf-8-sig")

    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]

    na_values = hc.fit_na_values(dataset.X[train_idx], cfg.na_policy)
    X_filled = hc.apply_na_values(dataset.X, na_values)
    if not np.isfinite(X_filled).all():
        raise ValueError("插补后特征矩阵仍存在 NaN/Inf")
    if na_values is not None:
        np.save(out_dir / "na_values.npy", na_values)
    scaler = StandardScaler().fit(X_filled[train_idx])
    joblib.dump(scaler, out_dir / "scaler.joblib")
    X_scaled = scaler.transform(X_filled).astype(np.float32)

    spec = hc.build_hierarchy(dataset.mapping, dataset.alliance_names,
                              dataset.formation_names)
    n_boot = min(cfg.bootstrap, 50) if cfg.smoke else cfg.bootstrap
    labels_f = list(range(spec.num_formations))
    labels_a = list(range(spec.num_alliances))
    formation_test = dataset.formation_y[test_idx]
    alliance_test = dataset.alliance_y[test_idx]

    summary: dict = {}
    reports: list[str] = []
    identifiers = _test_identifiers(dataset, test_idx)

    if cfg.model_type == "flat":
        model, hist = train_single(
            cfg, dataset.num_features, dataset.num_alliances,
            X_scaled[train_idx], dataset.alliance_y[train_idx],
            X_scaled[val_idx], dataset.alliance_y[val_idx],
            device, logger, "flat-Alliance")
        prob = hc.predict_proba(model, X_scaled[test_idx], device)
        alliance_pred = prob.argmax(axis=1)
        confidence = prob.max(axis=1)
        formation_pred = np.array(
            [dataset.num_to_formation[int(v)] for v in alliance_pred], dtype=np.int64)
        summary["formation"] = _metrics_block(formation_test, formation_pred, labels_f,
                                              n_boot, cfg.seed)
        summary["alliance_e2e"] = _metrics_block(alliance_test, alliance_pred, labels_a,
                                                 n_boot, cfg.seed)
        per = hc.per_class_table(alliance_test, alliance_pred, labels_a,
                                 dataset.alliance_names)
        per.to_csv(out_dir / "per_class_alliance_flat.csv", index=False,
                   encoding="utf-8-sig")
        hc.confusion_frame(alliance_test, alliance_pred, labels_a,
                           dataset.alliance_names).to_csv(
            out_dir / "confusion_alliance_flat.csv", encoding="utf-8-sig")
        pred_frame = pd.DataFrame({**identifiers,
                                   "formation_true": formation_test,
                                   "formation_pred": formation_pred,
                                   "alliance_true": alliance_test,
                                   "alliance_pred": alliance_pred,
                                   "confidence": confidence})
        pred_frame.to_csv(out_dir / "predictions_test.csv", index=False,
                          encoding="utf-8-sig")
        histories = {"flat": hist}
        if cfg.save_models:
            save_model(model, cfg, out_dir / "models" / "flat_model.pt")
    else:
        bundles = train_hierarchy(dataset, split, X_scaled, spec, cfg, device, logger)
        X_test = X_scaled[test_idx]
        formation_prob, child_probs = ensemble_probabilities(bundles, X_test, spec, device)
        formation_pred, hard_pred, hard_conf = route_hard(
            formation_prob, child_probs, spec, spec.num_alliances)
        scores = soft_scores(formation_prob, child_probs, spec, spec.num_alliances,
                             temperature=cfg.parent_temperature)
        soft_pred = scores.argmax(axis=1).astype(np.int64)
        soft_sum = scores.sum(axis=1, keepdims=True)
        soft_conf = (scores.max(axis=1, keepdims=True) /
                     np.clip(soft_sum, 1e-12, None)).ravel().astype(np.float32)
        oracle_pred, oracle_conf = route_oracle(
            formation_test, child_probs, spec, spec.num_alliances)

        summary["formation"] = _metrics_block(formation_test, formation_pred, labels_f,
                                              n_boot, cfg.seed)
        summary["alliance_e2e"] = _metrics_block(alliance_test, hard_pred, labels_a,
                                                 n_boot, cfg.seed)
        summary["alliance_soft"] = _metrics_block(alliance_test, soft_pred, labels_a,
                                                  n_boot, cfg.seed)
        summary["alliance_oracle"] = _metrics_block(alliance_test, oracle_pred, labels_a,
                                                    n_boot, cfg.seed)

        # 先验调整：在训练集频率上对 soft 概率做 logit 调整，不参与任何拟合
        train_prior = np.bincount(dataset.alliance_y[train_idx],
                                  minlength=spec.num_alliances).astype(np.float64)
        train_prior = np.clip(train_prior / max(train_prior.sum(), 1.0), 1e-12, None)
        prior_results = {}
        for tau in cfg.prior_taus:
            tau = float(tau)
            if tau == 0.0:
                continue
            adj_scores = apply_prior_adjustment(scores, train_prior, tau)
            adj_pred = adj_scores.argmax(axis=1).astype(np.int64)
            prior_results[f"tau_{tau:.2f}"] = _metrics_block(
                alliance_test, adj_pred, labels_a, n_boot, cfg.seed)
            if tau == 0.5:
                best_tau_pred = adj_pred
        summary["alliance_soft_prior"] = prior_results

        # 逐类与混淆矩阵（主口径）
        for prefix, y_pred, names in [
            ("formation", formation_pred, spec.formation_names),
            ("alliance_e2e", hard_pred, spec.alliance_names),
            ("alliance_soft", soft_pred, spec.alliance_names),
            ("alliance_oracle", oracle_pred, spec.alliance_names),
        ]:
            labels = labels_f if prefix == "formation" else labels_a
            y_true = formation_test if prefix == "formation" else alliance_test
            hc.per_class_table(y_true, y_pred, labels, names).to_csv(
                out_dir / f"per_class_{prefix}.csv", index=False, encoding="utf-8-sig")
            hc.confusion_frame(y_true, y_pred, labels, names).to_csv(
                out_dir / f"confusion_{prefix}.csv", encoding="utf-8-sig")
            reports.append(f"\n=== {prefix} ===\n" +
                           str(accuracy_score(y_true, y_pred)))

        pred_frame = pd.DataFrame({
            **identifiers,
            "formation_true": formation_test,
            "formation_pred": formation_pred,
            "alliance_true": alliance_test,
            "alliance_pred_hard": hard_pred,
            "alliance_pred_soft": soft_pred,
            "alliance_pred_oracle": oracle_pred,
            "confidence_hard": hard_conf,
            "confidence_soft": soft_conf,
            "confidence_oracle": oracle_conf,
        })
        pred_frame.to_csv(out_dir / "predictions_test.csv", index=False,
                          encoding="utf-8-sig")

        histories = {f"seed_{i}": b["histories"] for i, b in enumerate(bundles)}
        if cfg.save_models:
            for i, b in enumerate(bundles):
                save_model(b["formation_model"], cfg,
                           out_dir / "models" / f"seed_{i}" / "formation_model.pt")
                for f, child in b["child_models"].items():
                    save_model(child, cfg,
                               out_dir / "models" / f"seed_{i}" /
                               f"child_formation_{f:02d}.pt")

    _write_json(out_dir / "metrics.json", {"hierarchy": summary})
    _write_json(out_dir / "history.json", histories)
    (out_dir / "reports.txt").write_text("".join(reports), encoding="utf-8")
    metadata = {
        "task": cfg.name,
        "feature_columns": dataset.feature_columns,
        "num_features": dataset.num_features,
        "alliance_names": dataset.alliance_names,
        "formation_names": dataset.formation_names,
        "num_to_formation": {str(k): int(v) for k, v in dataset.num_to_formation.items()},
        "children": {str(k): list(v) for k, v in spec.children.items()},
        "singletons": {str(k): int(v) for k, v in spec.singletons.items()},
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                   "n_features_in": int(scaler.n_features_in_)},
        "na_handling": {"policy": cfg.na_policy,
                        "values": None if na_values is None else na_values.tolist(),
                        "details": na_info},
        "split": {"mode": "stratified", "test_size": cfg.test_size,
                  "val_size": cfg.val_size, "seed": cfg.seed, **split_info},
        "derived_phenology": cfg.derived_phenology,
        "seed": cfg.seed,
    }
    _write_json(out_dir / "metadata.json", metadata)
    _write_json(out_dir / "config.json", cfg.to_json())
    logger.info("输出目录: %s", out_dir)
    return {"name": cfg.name, "out_dir": str(out_dir), "metrics": summary}
