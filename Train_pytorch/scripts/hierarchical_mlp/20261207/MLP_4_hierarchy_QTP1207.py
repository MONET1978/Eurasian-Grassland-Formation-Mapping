#------MLP_4_hierarchy_QTP1207.py------
#------2026_12_07_Brinley_Hong------
# 青藏高原（QTP）草地 Formation→Alliance 层次化分类（PyTorch，R4 方案）
#
# R4 固定配置：
#   - 模型：仅层次模型（Formation 父模型 + 每个 Formation 下的 Alliance 子模型）；
#   - 损失：普通 CrossEntropyLoss，不使用类权重 / Focal / label smoothing；
#   - 早停与最优权重选择：验证集 macro-F1；学习率调度仍按 val_loss；
#   - 切分：stratified 随机分层（7:1:2），seed=42；
#   - 缺失值：显式剔除含 NaN/Inf 的行，并在 run.log 记录缺失最多的波段；
#   - 网络：hidden (256,128,64,32)，dropout 0.3，L2 1e-3，Adam 1e-3，batch 64；
#   - 训练：最多 500 epoch，early stopping patience 30，bootstrap 1000。
#
# 数据输入：
#   traindata/QTP_traindata1207.csv（QTP 子集，标签内嵌：Alliance/Formation/num）
#
# 评估与产物：
#   Formation、Alliance e2e、Alliance oracle 三个层级的 OA / Macro-F1 / Weighted-F1 /
#   Balanced-Acc / Kappa（含 bootstrap 置信区间）、per-class 表、混淆矩阵与报告。
#
# 输出目录（默认）：results/QTP1207_R4_<YYYYmmdd_HHMMSS>（每次运行独立，可回访）
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import joblib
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
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from torch import nn

# ==================== 全局常量 ====================
BASE_DIR = Path(__file__).resolve().parent


def _find_project_root(start: Path) -> Path:
    """向上查找同时包含 traindata/ 与 results/ 的项目根目录。"""
    for candidate in (start, *start.parents):
        if (candidate / "traindata").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError(
        f"无法从 {start} 向上定位项目根目录（需同时包含 traindata/ 与 results/）")


PROJECT_ROOT = _find_project_root(BASE_DIR)
DEFAULT_DATA = PROJECT_ROOT / "traindata" / "QTP_traindata1207.csv"
DEFAULT_OUT = PROJECT_ROOT / "results" / "QTP1207_R4"
SMOKE_OUT = PROJECT_ROOT / "results" / "QTP1207_smoke_slim"

META_COLUMNS = ["Index", "Alliance", "X", "Y", "num", "Formation"]
EXPECTED_FEATURES = 315
MIN_TRAIN_BATCH = 2

# macOS 上 pip 版 torch 与 conda 版 sklearn 的 OpenMP 运行时共存时多线程易崩溃，
# 默认限制为 1 线程；可用 XJ_TORCH_THREADS 覆盖。
torch.set_num_threads(int(os.environ.get("XJ_TORCH_THREADS", "1")))


# ==================== 配置 ====================
@dataclass
class ExperimentConfig:
    """R4 实验的超参数与路径（固定配置，不再暴露消融开关）。"""

    data: Path = DEFAULT_DATA
    out_dir: Path = DEFAULT_OUT
    test_size: float = 0.2
    val_size: float = 0.1
    hidden_units: tuple[int, ...] = (256, 128, 64, 32)
    dropout: float = 0.3
    l2: float = 0.001
    learning_rate: float = 0.001
    adam_epsilon: float = 1e-7
    batch_size: int = 64
    epochs: int = 500
    lr_factor: float = 0.5
    lr_patience: int = 10
    early_stopping_patience: int = 30
    seed: int = 42
    bootstrap: int = 1000
    smoke: bool = False
    smoke_max_per_class: int = 12
    device: str | None = None

    def to_json(self) -> dict:
        payload = asdict(self)
        for key in ("data", "out_dir"):
            payload[key] = str(payload[key])
        payload["hidden_units"] = list(self.hidden_units)
        return payload


# ==================== 日志 / 随机种子 / 设备 ====================
def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("MLP4Hierarchy")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(prefer: str | None = None) -> torch.device:
    forced = prefer or os.environ.get("XJ_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ==================== 数据加载与校验 ====================
@dataclass
class Dataset:
    X: np.ndarray
    alliance_y: np.ndarray
    formation_y: np.ndarray
    feature_columns: list[str]
    alliance_names: list[str]
    formation_names: list[str]
    mapping: pd.DataFrame
    frame: pd.DataFrame
    num_to_formation: dict[int, int] = field(default_factory=dict)

    @property
    def num_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def num_alliances(self) -> int:
        return len(self.alliance_names)

    @property
    def num_formations(self) -> int:
        return len(self.formation_names)


def load_ea_dataset(data_path: Path, *, expected_features: int = EXPECTED_FEATURES,
                    logger: logging.Logger | None = None,
                    drop_missing: bool = False) -> Dataset:
    """读取样点表（标签内嵌，无独立映射表）。

    适配点：
    - Alliance ``num`` 稀疏（如 0-339 中仅 313 个取值），重编码为 0..K-1；
    - 少量样本 Formation 缺失，用同一 num 的其他行补齐，补不齐则剔除并记录；
    - 特征缺失行显式剔除并在日志中报告缺失最多的波段。
    """
    data = pd.read_csv(data_path, encoding="utf-8-sig")
    if not {"Alliance", "Formation", "num"}.issubset(data.columns):
        raise ValueError("样点表需包含 Alliance/Formation/num 列")

    feature_columns = [c for c in data.columns if c not in META_COLUMNS]
    if len(feature_columns) != expected_features:
        raise ValueError(f"特征列数异常：期望 {expected_features}，实际 {len(feature_columns)}")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("特征列存在重名")
    non_numeric = [c for c in feature_columns if not pd.api.types.is_numeric_dtype(data[c])]
    if non_numeric:
        raise ValueError(f"特征列存在非数值字段: {non_numeric[:5]}")

    # 同一 Alliance 名称在合并多批次时可能出现多个 num（如 247/339）。
    # build_hierarchy 按 Alliance 名去重，若不统一编码会漏掉重复编码的类别，
    # 进而在子模型 local_map 触发越界。这里统一为最小 num，并记录被合并的名称。
    per_name_num = data.groupby("Alliance")["num"].nunique()
    multi_num = per_name_num[per_name_num > 1]
    if len(multi_num):
        per_name_form = data.groupby("Alliance")["Formation"].nunique(dropna=True)
        bad = per_name_form[per_name_form > 1]
        if len(bad):
            raise ValueError(f"同一 Alliance 对应多个 Formation: {bad.index[:5].tolist()}")
        canon = data.groupby("Alliance")["num"].transform("min")
        n_fix = int((canon != data["num"]).sum())
        data["num"] = canon.astype(int)
        if logger:
            logger.warning("统一 %d 行的 Alliance 编码（同名多 num → 最小 num）：%s",
                           n_fix, multi_num.head(10).to_dict())

    # num → Alliance 必须一对一：否则 name_map 的 drop_duplicates("num")
    # 会静默丢弃一个名称，该类样本被错标为另一类（不报错却污染训练集）。
    per_num_name = data.groupby("num")["Alliance"].nunique()
    dup_num = per_num_name[per_num_name > 1]
    if len(dup_num):
        raise ValueError(f"同一 num 对应多个 Alliance 名称: {dup_num.index[:5].tolist()}")

    pair = data.dropna(subset=["Formation"])[["num", "Formation"]].drop_duplicates()
    if pair["num"].duplicated().any():
        raise ValueError("同一 num 对应多个 Formation，标签体系不一致")
    num_to_form_name = {int(k): str(v) for k, v in pair.set_index("num")["Formation"].items()}

    missing = data["Formation"].isna()
    if missing.any():
        data.loc[missing, "Formation"] = data.loc[missing, "num"].map(num_to_form_name)
    if data["Formation"].isna().any():
        n_drop = int(data["Formation"].isna().sum())
        data = data.dropna(subset=["Formation"]).reset_index(drop=True)
        if logger:
            logger.warning("剔除 %d 行无法确定 Formation 的样本", n_drop)

    # 12_07 表存在产品覆盖缺失（整段 LAI/FPAR/GPP 为空）。
    # R4 口径固定为“显式剔除”，并把缺失最多的波段写进日志。
    finite_row = np.isfinite(
        data[feature_columns].to_numpy(dtype=np.float32)).all(axis=1)
    if not finite_row.all():
        n_bad = int((~finite_row).sum())
        if not drop_missing:
            raise ValueError(
                f"特征矩阵存在 {n_bad} 行 NaN/Inf；如需剔除请设 drop_missing=True")
        per_band = data[feature_columns].isna().sum()
        per_band = per_band[per_band > 0].sort_values(ascending=False).head(10)
        if logger:
            logger.warning("剔除 %d 行含 NaN/Inf 的样本（%d → %d）",
                           n_bad, len(data), int(finite_row.sum()))
            logger.warning("缺失最多的特征列: %s", per_band.to_dict())
        data = data.loc[finite_row].reset_index(drop=True)

    name_map = {int(k): str(v) for k, v in
                data.drop_duplicates("num").set_index("num")["Alliance"].items()}
    sorted_nums = sorted(name_map)
    num_to_label = {n: i for i, n in enumerate(sorted_nums)}
    alliance_names = [name_map[n] for n in sorted_nums]

    data["Formation"] = data["Formation"].astype(str)
    formation_names = sorted(data["Formation"].unique().tolist())
    fid = {name: i for i, name in enumerate(formation_names)}

    X = data[feature_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("特征矩阵存在 NaN/Inf")

    alliance_y = data["num"].map(num_to_label).to_numpy(dtype=np.int64)
    formation_y = data["Formation"].map(fid).to_numpy(dtype=np.int64)
    num_to_formation = {num_to_label[n]: fid[num_to_form_name[n]] for n in sorted_nums}

    mapping = pd.DataFrame({
        "Alliance": alliance_names,
        "Formation": [num_to_form_name[n] for n in sorted_nums],
        "num": list(range(len(sorted_nums))),
        "orig_num": sorted_nums,
    })

    keep_cols = [c for c in ["Index", "Alliance", "X", "Y"] if c in data.columns]
    frame = data[keep_cols].copy()
    frame["num"] = alliance_y
    frame["Formation_id"] = formation_y
    frame["Formation"] = data["Formation"]
    frame["orig_num"] = data["num"].astype(int).to_numpy()

    return Dataset(X, alliance_y, formation_y, feature_columns, alliance_names,
                   formation_names, mapping, frame, num_to_formation)


def audit_dataset(dataset: Dataset) -> dict:
    """生成数据审计报告（特征、缺失、类别分布）。"""
    counts = pd.Series(dataset.alliance_y).value_counts().sort_index()
    return {
        "n_samples": int(len(dataset.X)),
        "n_features": dataset.num_features,
        "feature_columns": dataset.feature_columns,
        "has_nan": bool(np.isnan(dataset.X).any()),
        "has_inf": bool(np.isinf(dataset.X).any()),
        "min_value": float(dataset.X.min()),
        "max_value": float(dataset.X.max()),
        "n_alliances": dataset.num_alliances,
        "n_formations": dataset.num_formations,
        "alliance_counts": {dataset.alliance_names[i]: int(counts.get(i, 0))
                            for i in range(dataset.num_alliances)},
        "formation_counts": {dataset.formation_names[i]: int((dataset.formation_y == i).sum())
                             for i in range(dataset.num_formations)},
    }


def subset_dataset(dataset: Dataset, indices: np.ndarray) -> Dataset:
    frame = dataset.frame.iloc[indices].reset_index(drop=True)
    return Dataset(
        dataset.X[indices], dataset.alliance_y[indices], dataset.formation_y[indices],
        dataset.feature_columns, dataset.alliance_names, dataset.formation_names,
        dataset.mapping, frame, dataset.num_to_formation,
    )


# ==================== 数据切分（固定分层随机） ====================
def make_split(alliance_y: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    """返回长度为 n 的 split 数组（train/val/test），R4 固定 70:10:20 分层。"""
    n = len(alliance_y)
    rng = np.random.RandomState(cfg.seed)
    split = np.full(n, "train", dtype=object)
    # 按 Alliance 自适应分配：样本量 >=3 的类切出 test，>=4 的再切出 val；
    # 稀疏类（1-2 个样本）全部留在训练集，保证每个类别都能参与训练。
    for c in np.unique(alliance_y):
        idx = np.where(alliance_y == c)[0]
        rng.shuffle(idx)
        k = len(idx)
        n_test = max(1, int(round(cfg.test_size * k))) if k >= 3 else 0
        n_val = max(1, int(round(cfg.val_size * k))) if k >= 4 else 0
        while n_test + n_val > k - 1:
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_val]] = "val"
    return split


def describe_split(split: np.ndarray, dataset: Dataset, logger: logging.Logger) -> dict:
    info = {}
    for part in ("train", "val", "test"):
        m = split == part
        info[part] = {
            "n": int(m.sum()),
            "n_formations": int(len(np.unique(dataset.formation_y[m]))),
            "n_alliances": int(len(np.unique(dataset.alliance_y[m]))),
        }
        logger.info("%s: %d 样本, %d Formation, %d Alliance",
                    part, info[part]["n"], info[part]["n_formations"],
                    info[part]["n_alliances"])
    return info


# ==================== 网络 ====================
class AllianceDNN(nn.Module):
    """与 baseline 完全一致的 4 隐层 MLP：Dense→BN→ReLU→Dropout。"""

    def __init__(self, input_dim: int, num_classes: int,
                 hidden_units: Sequence[int] = (256, 128, 64, 32),
                 dropout: float = 0.3) -> None:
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


# ==================== 训练循环 ====================
def make_batches(n_samples: int, batch_size: int,
                 rng: np.random.Generator) -> list[np.ndarray]:
    """打乱并切分 batch；把长度为 1 的尾批并入前一批，避免样本被丢弃。"""
    order = rng.permutation(n_samples)
    chunks = [order[s:s + batch_size] for s in range(0, n_samples, batch_size)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
        chunks.pop()
    if not chunks or len(chunks[0]) < MIN_TRAIN_BATCH:
        raise ValueError("训练样本不足：BatchNorm1d 至少需要 2 个样本")
    return chunks


@torch.no_grad()
def eval_loss_metrics(model: nn.Module, X: np.ndarray, y: np.ndarray,
                      criterion, device: torch.device,
                      batch_size: int = 4096) -> tuple[float, float, float]:
    """返回 (加权损失, 准确率, macro-F1)。macro-F1 在验证集中出现的类上平均。"""
    if len(X) == 0:
        return float("nan"), float("nan"), float("nan")
    model.eval()
    total_loss, correct = 0.0, 0
    y_pred = np.empty(len(X), dtype=np.int64)
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[start:start + batch_size], dtype=torch.long, device=device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * len(yb)
        pred = logits.argmax(dim=-1)
        y_pred[start:start + len(yb)] = pred.cpu().numpy()
        correct += int((pred == yb).sum().item())
    macro_f1 = float(f1_score(y, y_pred, average="macro", zero_division=0))
    return total_loss / len(X), correct / len(X), macro_f1


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device,
                  batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = np.empty((len(X), model.num_classes), dtype=np.float32)
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        out[start:start + batch_size] = model.predict_proba(xb).cpu().numpy()
    return out


def train_one(input_dim: int, num_classes: int, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray, cfg: ExperimentConfig,
              device: torch.device, logger: logging.Logger, name: str) -> tuple[nn.Module, dict]:
    """训练单个模型；验证集 macro-F1 用于早停与最优权重选择，val_loss 用于调度。"""
    set_seed(cfg.seed)
    model = AllianceDNN(input_dim, num_classes, cfg.hidden_units, cfg.dropout).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 eps=cfg.adam_epsilon)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience)
    l2_params = model.l2_weight_parameters()
    rng = np.random.default_rng(cfg.seed)

    use_val = len(X_val) > 0
    if not use_val:
        logger.warning("%s: 验证集为空，早停/调度退化为训练损失（请检查切分）", name)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "val_macro_f1": []}
    best_score = float("-inf")
    best_state, best_epoch, patience_counter = None, 0, 0
    epochs_run = 0

    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss, epoch_correct = 0.0, 0
        for batch in make_batches(len(X_train), cfg.batch_size, rng):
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
            epoch_loss += loss.item() * len(batch)
            epoch_correct += int((logits.argmax(dim=-1) == yb).sum().item())
        train_loss = epoch_loss / len(X_train)
        train_acc = epoch_correct / len(X_train)

        if use_val:
            val_loss, val_acc, val_macro_f1 = eval_loss_metrics(
                model, X_val, y_val, criterion, device)
            score = val_macro_f1
        else:
            val_loss, val_acc, val_macro_f1 = float("nan"), float("nan"), float("nan")
            score = train_loss

        # 学习率调度仍以 val_loss 为准，保持与基线一致
        scheduler.step(val_loss if use_val else train_loss)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_macro_f1)
        epochs_run = epoch + 1

        improved = (score > best_score + 1e-6) if use_val else (score < best_score - 1e-9)
        if improved:
            best_score = score
            best_epoch = epochs_run
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 25 == 0 or epoch == 0:
            logger.info("  %s epoch %4d | train_loss=%.5f acc=%.4f | val_loss=%s "
                        "acc=%s f1=%s | val_macro_f1=%.4f | lr=%.2e", name, epochs_run,
                        train_loss, train_acc,
                        f"{val_loss:.5f}" if use_val else "NA",
                        f"{val_acc:.4f}" if use_val else "NA",
                        f"{val_macro_f1:.4f}" if use_val else "NA",
                        score, optimizer.param_groups[0]["lr"])
        if patience_counter >= cfg.early_stopping_patience:
            logger.info("  %s 早停于第 %d 轮（最佳 val_macro_f1=%.6f, 最佳轮次 %d）",
                        name, epochs_run, best_score, best_epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_monitor_score"] = best_score
    history["monitor"] = "val_macro_f1"
    history["epochs_run"] = epochs_run
    return model, history


# ==================== 层次结构 ====================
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
class HierarchyModels:
    formation_model: nn.Module
    child_models: dict[int, nn.Module]
    histories: dict[str, dict] = field(default_factory=dict)


def build_hierarchy(mapping: pd.DataFrame, alliance_names: list[str],
                    formation_names: list[str]) -> HierarchySpec:
    name_to_index = {n: i for i, n in enumerate(formation_names)}
    grouped: dict[int, list[int]] = {i: [] for i in range(len(formation_names))}
    for _, row in mapping.drop_duplicates("Alliance").iterrows():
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
    return HierarchySpec(list(formation_names), list(alliance_names), children, singletons)


def train_hierarchy(dataset: Dataset, split: np.ndarray, scaler: StandardScaler,
                    spec: HierarchySpec, cfg: ExperimentConfig,
                    device: torch.device, logger: logging.Logger) -> HierarchyModels:
    X = scaler.transform(dataset.X).astype(np.float32)
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]

    logger.info("  训练 Formation 父模型……")
    formation_model, hist = train_one(
        dataset.num_features, spec.num_formations, X[tr], dataset.formation_y[tr],
        X[va], dataset.formation_y[va], cfg, device, logger, "Formation")
    models = HierarchyModels(formation_model, {}, {"formation": hist})

    for f, nums in spec.children.items():
        mask_tr = tr[dataset.formation_y[tr] == f]
        if len(mask_tr) < MIN_TRAIN_BATCH:
            raise ValueError(f"Formation {f} 训练样本不足，无法训练子模型")
        local = spec.local_map(f)
        y_tr = local[dataset.alliance_y[mask_tr]]
        if (y_tr < 0).any():
            raise ValueError(f"Formation {f} 训练集出现组外 Alliance")

        mask_va = va[dataset.formation_y[va] == f]
        y_va_all = local[dataset.alliance_y[mask_va]]
        keep = y_va_all >= 0
        if not keep.all():
            logger.warning("  Formation[%d]: %d 个验证样本的 Alliance 不在训练子集中，"
                           "已从早停验证集剔除", f, int((~keep).sum()))
        mask_va, y_va = mask_va[keep], y_va_all[keep]

        logger.info("  训练子模型 Formation[%d] %s（%d 个 Alliance, 训练 %d, 验证 %d）",
                    f, spec.formation_names[f], len(nums), len(mask_tr), len(mask_va))
        child, chist = train_one(
            dataset.num_features, len(nums), X[mask_tr], y_tr,
            X[mask_va], y_va, cfg, device, logger,
            f"Formation[{f}]-{spec.formation_names[f]}")
        models.child_models[f] = child
        models.histories[f"formation_{f:02d}"] = chist
    return models


def route_hierarchy(models: HierarchyModels, spec: HierarchySpec, X: np.ndarray,
                    device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按预测 Formation 路由，返回 (formation_pred, alliance_pred, confidence)。"""
    formation_prob = predict_proba(models.formation_model, X, device)
    formation_pred = formation_prob.argmax(axis=1)
    alliance_pred = np.full(len(X), -1, dtype=np.int64)
    confidence = np.zeros(len(X), dtype=np.float32)
    for f in np.unique(formation_pred):
        f = int(f)
        mask = formation_pred == f
        if f in spec.singletons:
            alliance_pred[mask] = spec.singletons[f]
            confidence[mask] = formation_prob[mask, f]
        else:
            child = models.child_models[f]
            child_prob = predict_proba(child, X[mask], device)
            local = child_prob.argmax(axis=1)
            alliance_pred[mask] = np.asarray(spec.children[f])[local]
            confidence[mask] = formation_prob[mask, f] * child_prob[np.arange(len(local)), local]
    if (alliance_pred < 0).any():
        raise ValueError("存在未能路由的样本")
    return formation_pred.astype(np.int64), alliance_pred, confidence


def route_oracle(models: HierarchyModels, spec: HierarchySpec, X: np.ndarray,
                 formation_true: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """已知真实 Formation 时的 Alliance 上界评估（Oracle 路由）。"""
    alliance_pred = np.full(len(X), -1, dtype=np.int64)
    confidence = np.zeros(len(X), dtype=np.float32)
    for f in np.unique(formation_true):
        f = int(f)
        mask = formation_true == f
        if f in spec.singletons:
            alliance_pred[mask] = spec.singletons[f]
            confidence[mask] = 1.0
        else:
            child = models.child_models[f]
            prob = predict_proba(child, X[mask], device)
            local = prob.argmax(axis=1)
            alliance_pred[mask] = np.asarray(spec.children[f])[local]
            confidence[mask] = prob[np.arange(len(local)), local]
    if (alliance_pred < 0).any():
        raise ValueError("Oracle 路由存在未覆盖样本")
    return alliance_pred, confidence


# ==================== 指标 ====================
def wilson_ci(acc: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0 or not np.isfinite(acc):
        return float("nan"), float("nan")
    denom = 1 + z * z / n
    center = (acc + z * z / (2 * n)) / denom
    half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / denom
    return float(center - half), float(center + half)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric_fn, labels,
                 n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    if len(y_true) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        values.append(metric_fn(y_true[idx], y_pred[idx], labels=labels))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int],
                    n_boot: int, seed: int) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return {"n": 0}
    oa = float(accuracy_score(y_true, y_pred))
    lo, hi = wilson_ci(oa, len(y_true))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro",
                              zero_division=0))
    f1_lo, f1_hi = bootstrap_ci(
        y_true, y_pred,
        lambda a, b, labels: f1_score(a, b, labels=labels, average="macro",
                                      zero_division=0),
        labels, n_boot, seed)
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=labels))
    k_lo, k_hi = bootstrap_ci(
        y_true, y_pred,
        lambda a, b, labels: cohen_kappa_score(a, b, labels=labels),
        labels, n_boot, seed + 1)
    return {
        "n": int(len(y_true)),
        "OA": oa,
        "OA_ci_low": lo,
        "OA_ci_high": hi,
        "MacroF1": macro_f1,
        "MacroF1_ci_low": f1_lo,
        "MacroF1_ci_high": f1_hi,
        "WeightedF1": float(f1_score(y_true, y_pred, labels=labels,
                                     average="weighted", zero_division=0)),
        "BalancedAcc": float(balanced_accuracy_score(y_true, y_pred)),
        "Kappa": kappa,
        "Kappa_ci_low": k_lo,
        "Kappa_ci_high": k_hi,
    }


def per_class_table(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int],
                    names: list[str]) -> pd.DataFrame:
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0)
    return pd.DataFrame({
        "label": list(labels),
        "name": [names[i] for i in labels],
        "precision": p,
        "recall": r,
        "f1": f1,
        "support": s,
    })


def confusion_frame(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int],
                    names: list[str]) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, y_pred, labels=list(labels))
    tags = [f"{i}_{names[i]}" for i in labels]
    return pd.DataFrame(matrix, index=tags, columns=tags)


# ==================== 工件保存 ====================
def save_classifier(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": {
            "input_dim": model.input_dim,
            "num_classes": model.num_classes,
            "hidden_units": list(model.hidden_units),
            "dropout": model.dropout,
        },
    }, path)


def save_training_curves(histories: dict[str, dict], path: Path,
                         logger: logging.Logger) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        logger.warning("未安装 matplotlib，跳过训练曲线图")
        return
    keys = list(histories.keys())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key in keys:
        hist = histories[key]
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        axes[0].plot(epochs, hist["train_loss"], lw=1, label=f"{key} train")
        axes[0].plot(epochs, hist["val_loss"], lw=1, ls="--", label=f"{key} val")
        axes[1].plot(epochs, hist["train_acc"], lw=1, label=f"{key} train")
        axes[1].plot(epochs, hist["val_acc"], lw=1, ls="--", label=f"{key} val")
    axes[0].set_title("Loss"); axes[1].set_title("Accuracy")
    axes[0].set_xlabel("Epoch"); axes[1].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3); axes[1].grid(alpha=0.3)
    axes[0].legend(fontsize=6); axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ==================== 主流程 ====================
def evaluate_and_save(prefix: str, y_true: np.ndarray, y_pred: np.ndarray,
                      labels: Sequence[int], names: list[str], out_dir: Path,
                      cfg: ExperimentConfig, reports: list[str],
                      logger: logging.Logger) -> dict:
    metrics = compute_metrics(y_true, y_pred, labels, cfg.bootstrap, cfg.seed)
    table = per_class_table(y_true, y_pred, labels, names)
    table.to_csv(out_dir / f"per_class_{prefix}.csv", index=False, encoding="utf-8-sig")
    confusion_frame(y_true, y_pred, labels, names).to_csv(
        out_dir / f"confusion_{prefix}.csv", encoding="utf-8-sig")
    reports.append(f"\n=== {prefix} ===\n"
                   + classification_report(y_true, y_pred, labels=list(labels),
                                           target_names=names, zero_division=0)
                   + "\nconfusion_matrix:\n"
                   + str(confusion_matrix(y_true, y_pred, labels=list(labels))) + "\n")
    logger.info("[%s] n=%d OA=%.4f [%.3f-%.3f] MacroF1=%.4f WeightedF1=%.4f "
                "BalAcc=%.4f Kappa=%.4f", prefix, metrics["n"], metrics["OA"],
                metrics["OA_ci_low"], metrics["OA_ci_high"], metrics["MacroF1"],
                metrics["WeightedF1"], metrics["BalancedAcc"], metrics["Kappa"])
    return metrics


def run(cfg: ExperimentConfig) -> dict:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir)
    device = get_device(cfg.device)
    logger.info("torch=%s | device=%s | seed=%d | threads=%d",
                torch.__version__, device, cfg.seed, torch.get_num_threads())
    logger.info("config=%s", json.dumps(cfg.to_json(), ensure_ascii=False))

    dataset = load_ea_dataset(Path(cfg.data), logger=logger, drop_missing=True)
    logger.info("数据: %d 样本, %d 特征, %d Formation, %d Alliance",
                len(dataset.X), dataset.num_features, dataset.num_formations,
                dataset.num_alliances)

    if cfg.smoke:
        rng = np.random.RandomState(cfg.seed)
        keep = []
        for c in np.unique(dataset.alliance_y):
            idx = np.where(dataset.alliance_y == c)[0]
            rng.shuffle(idx)
            keep.extend(idx[:cfg.smoke_max_per_class].tolist())
        keep = np.sort(np.array(keep, dtype=int))
        dataset = subset_dataset(dataset, keep)
        logger.info("[SMOKE] 子采样后: %d 样本", len(dataset.X))

    audit = audit_dataset(dataset)
    (out_dir / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    split = make_split(dataset.alliance_y, cfg)
    split_info = describe_split(split, dataset, logger)
    split_frame = dataset.frame.copy()
    split_frame["split"] = split
    split_frame.to_csv(out_dir / "split_assignment.csv", index=False,
                       encoding="utf-8-sig")

    train_idx = np.where(split == "train")[0]
    test_idx = np.where(split == "test")[0]
    scaler = StandardScaler().fit(dataset.X[train_idx])
    joblib.dump(scaler, out_dir / "scaler.joblib")

    spec = build_hierarchy(dataset.mapping, dataset.alliance_names,
                           dataset.formation_names)
    X_scaled = scaler.transform(dataset.X).astype(np.float32)
    X_test = X_scaled[test_idx]
    formation_test = dataset.formation_y[test_idx]
    alliance_test = dataset.alliance_y[test_idx]

    reports: list[str] = []

    logger.info("===== 训练 hierarchy =====")
    models = train_hierarchy(dataset, split, scaler, spec, cfg, device, logger)
    formation_pred, alliance_pred, confidence = route_hierarchy(
        models, spec, X_test, device)
    oracle_pred, oracle_conf = route_oracle(
        models, spec, X_test, formation_test, device)
    save_classifier(models.formation_model,
                    out_dir / "models" / "hierarchy" / "formation_model.pt")
    for f, child in models.child_models.items():
        save_classifier(child, out_dir / "models" / "hierarchy" / "children"
                        / f"formation_{f:02d}.pt")
    histories = models.histories

    # 验证集指标：用于“Macro-F1 不降”的选型约束，不参与 test 调参
    val_idx = np.where(split == "val")[0]
    val_formation_pred, val_alliance_pred, _ = route_hierarchy(
        models, spec, X_scaled[val_idx], device)
    formation_val = dataset.formation_y[val_idx]
    alliance_val = dataset.alliance_y[val_idx]
    n_boot = min(cfg.bootstrap, 200)
    val_metrics = {
        "formation": compute_metrics(
            formation_val, val_formation_pred,
            list(range(spec.num_formations)), n_boot, cfg.seed),
        "alliance_e2e": compute_metrics(
            alliance_val, val_alliance_pred,
            list(range(spec.num_alliances)), n_boot, cfg.seed),
    }
    (out_dir / "metrics_val.json").write_text(
        json.dumps({"hierarchy": val_metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    maj = int(np.bincount(formation_val).argmax())
    cm_val = confusion_matrix(formation_val, val_formation_pred,
                              labels=list(range(spec.num_formations)))
    maj_recall = cm_val[maj, maj] / max(int(cm_val[maj].sum()), 1)
    logger.info("[VAL] Formation OA=%.4f MacroF1=%.4f | 多数类 %s recall=%.4f",
                val_metrics["formation"]["OA"],
                val_metrics["formation"]["MacroF1"],
                spec.formation_names[maj], maj_recall)
    logger.info("[VAL] Alliance e2e OA=%.4f MacroF1=%.4f",
                val_metrics["alliance_e2e"]["OA"],
                val_metrics["alliance_e2e"]["MacroF1"])

    summary: dict[str, dict] = {
        "formation": evaluate_and_save(
            "hierarchy_formation", formation_test, formation_pred,
            list(range(spec.num_formations)), spec.formation_names,
            out_dir, cfg, reports, logger),
        "alliance_e2e": evaluate_and_save(
            "hierarchy_alliance_e2e", alliance_test, alliance_pred,
            list(range(spec.num_alliances)), spec.alliance_names,
            out_dir, cfg, reports, logger),
    }
    summary["alliance_oracle"] = evaluate_and_save(
        "hierarchy_alliance_oracle", alliance_test, oracle_pred,
        list(range(spec.num_alliances)), spec.alliance_names,
        out_dir, cfg, reports, logger)

    pd.DataFrame({
        "Index": dataset.frame["Index"].to_numpy()[test_idx]
        if "Index" in dataset.frame.columns else np.arange(len(test_idx)),
        "X": dataset.frame["X"].to_numpy()[test_idx] if "X" in dataset.frame.columns else np.nan,
        "Y": dataset.frame["Y"].to_numpy()[test_idx] if "Y" in dataset.frame.columns else np.nan,
        "model": "hierarchy",
        "alliance_true": alliance_test,
        "alliance_pred": alliance_pred,
        "formation_true": formation_test,
        "formation_pred": formation_pred,
        "confidence": confidence,
    }).to_csv(out_dir / "predictions_hierarchy_test.csv", index=False,
              encoding="utf-8-sig")
    pd.DataFrame({
        "alliance_true": alliance_test,
        "alliance_pred_oracle": oracle_pred,
        "confidence_oracle": oracle_conf,
    }).to_csv(out_dir / "predictions_hierarchy_oracle_test.csv", index=False,
              encoding="utf-8-sig")

    (out_dir / "history_hierarchy.json").write_text(
        json.dumps(histories, ensure_ascii=False, indent=2), encoding="utf-8")
    save_training_curves(histories, out_dir / "training_curves_hierarchy.png", logger)
    (out_dir / "reports.txt").write_text("".join(reports), encoding="utf-8")

    metadata = {
        "task": "QTP grassland Formation->Alliance hierarchical classification "
                "(QTP subset, R4)",
        "feature_columns": dataset.feature_columns,
        "num_features": dataset.num_features,
        "alliance_names": dataset.alliance_names,
        "formation_names": dataset.formation_names,
        "num_to_formation": {str(k): v for k, v in dataset.num_to_formation.items()},
        "children": {str(k): v for k, v in spec.children.items()},
        "singletons": {str(k): v for k, v in spec.singletons.items()},
        "model": {
            "type": "AllianceDNN",
            "framework": "pytorch",
            "hidden_units": list(cfg.hidden_units),
            "dropout": cfg.dropout,
            "loss": "cross_entropy",
            "l2": cfg.l2,
        },
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "n_features_in": int(scaler.n_features_in_),
        },
        "class_mapping": [
            {
                "Alliance": str(row["Alliance"]),
                "Formation": str(row["Formation"]),
                "num": int(row["num"]),
                "orig_num": int(row["orig_num"]),
            }
            for row in dataset.mapping.drop_duplicates("num").sort_values("num")
            .to_dict(orient="records")
        ],
        "split": {"mode": "stratified", "test_size": cfg.test_size,
                  "val_size": cfg.val_size, "seed": cfg.seed, **split_info},
        "seed": cfg.seed,
        "torch_version": torch.__version__,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(
        json.dumps(cfg.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [{"model": "hierarchy", "level": level, **metrics}
            for level, metrics in summary.items()]
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "metrics.json").write_text(
        json.dumps({"hierarchy": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    logger.info("===== 汇总 =====")
    for line in table.to_string(index=False).splitlines():
        logger.info(line)
    logger.info("输出目录: %s", out_dir)
    return {"hierarchy": summary}


# ==================== CLI ====================
def make_run_dir(base: Path) -> Path:
    """在 base 后追加运行时间戳；同一秒重名时追加序号，保证多次训练互不覆盖。

    用 mkdir 原子创建，避免两次几乎同时启动的运行写进同一目录。
    """
    stamp = time.strftime("%Y%m%d_%H%M%S")
    k = 0
    while True:
        name = f"{base}_{stamp}" if k == 0 else f"{base}_{stamp}_{k:02d}"
        try:
            Path(name).mkdir(parents=True)
            return Path(name)
        except FileExistsError:
            k += 1


def parse_args(argv: Sequence[str] | None = None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="青藏高原草地 Formation→Alliance 层次分类（R4 固定方案）")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="输出目录基名，实际目录会自动追加运行时间戳")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟测试：3 epoch + 每类最多 12 个样本")
    parser.add_argument("--device", default=None, help="cpu / cuda / mps，默认自动选择")
    args = parser.parse_args(argv)

    base_out = args.out_dir if args.out_dir is not None else (
        SMOKE_OUT if args.smoke else DEFAULT_OUT)
    out_dir = make_run_dir(Path(base_out))
    epochs = 3 if args.smoke else args.epochs
    return ExperimentConfig(
        data=args.data, out_dir=out_dir, test_size=args.test_size,
        val_size=args.val_size, epochs=epochs, batch_size=args.batch_size,
        learning_rate=args.lr, l2=args.l2, seed=args.seed,
        bootstrap=args.bootstrap, smoke=args.smoke, device=args.device,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    start = time.time()
    try:
        summary = run(cfg)
    except Exception:
        logging.getLogger("MLP4Hierarchy").exception("实验失败")
        raise
    logging.getLogger("MLP4Hierarchy").info("总耗时 %.1f s", time.time() - start)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
