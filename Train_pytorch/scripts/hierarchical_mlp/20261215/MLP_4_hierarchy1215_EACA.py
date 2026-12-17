#------MLP_4_hierarchy1215_EACA.py------
#------2026_12_15_Brinley_Hong------
# 欧亚草地 Formation→Alliance 层次化分类（EA_CA 1207 数据验证版）
#
# 数据输入（默认）：traindata/EA_CA_traindata1207.csv
#   321 列 = 6 个标签/坐标列 + 315 个数值特征；23 309 样点，403 Alliance，7 Formation
#
# 与 MLP_4_hierarchy1215_EA352.py 的关系：
#   - 模型、损失、优化器、评估指标、缺失值与类别权重选项完全一致；
#   - 仅更换数据常量（特征数 315、元数据列 6 个），用于检验在 EA352 上得到的
#     「关闭类别权重 + γ=1」配置是否能迁移到另一份欧亚样点表。
#
# 数据输入（默认）：
#   traindata/EA352_traindata_1215.csv
#   369 列 = 17 个标签/元数据列 + 352 个数值特征；17428 样点。
#
# 输出目录（默认 results/20261215_hierarchy_ea352/）。指标均来自实际运行。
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
from typing import Iterator, Sequence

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
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

# ==================== 全局常量 ====================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[3]  # .../Eurasia_code
DEFAULT_DATA = PROJECT_ROOT / "traindata" / "EA_CA_traindata1207.csv"
DEFAULT_MAPPING = None
DEFAULT_OUT = PROJECT_ROOT / "results" / "20261215_hierarchy_eaca1207"

# EA_CA(1207) 表中除特征外的 6 列：样点标识（Index）、标签体系（Alliance/Formation/num）
# 与坐标（X/Y）。注意 X/Y 为经纬度，不作特征，仅供空间分块切分与预测输出；
# 若把坐标纳入特征会造成空间自相关泄漏（已在 EA352 上做过对照，精度不升反降）。
META_COLUMNS = ["Index", "Alliance", "X", "Y", "num", "Formation"]
EXPECTED_FEATURES = 315
# 以下两个常量仅用于保留的 load_dataset()（新疆数据）默认校验；
# EA_CA 数据通过 load_ea_dataset() 自动识别 403 Alliance / 7 Formation。
EXPECTED_ALLIANCES = 32
EXPECTED_FORMATIONS = 9
MIN_TRAIN_BATCH = 2

# macOS 上 pip 版 torch 与 conda 版 sklearn 的 OpenMP 运行时共存时多线程易崩溃，
# 默认限制为 1 线程；可用 XJ_TORCH_THREADS 覆盖。
torch.set_num_threads(int(os.environ.get("XJ_TORCH_THREADS", "1")))


# ==================== 配置 ====================
@dataclass
class ExperimentConfig:
    """一次完整实验的超参数与路径。"""

    data: Path = DEFAULT_DATA
    mapping: Path | None = DEFAULT_MAPPING
    out_dir: Path = DEFAULT_OUT
    split: str = "stratified"          # stratified | spatial
    test_size: float = 0.2
    val_size: float = 0.1
    block_deg: float = 0.5             # 空间分块边长（度），约 50 km
    model: str = "hierarchy"           # hierarchy | flat | both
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
    loss: str = "focal"                # focal | cce
    alpha: float = 0.25
    gamma: float = 2.0
    class_weight_mode: str = "balanced"  # none | balanced | sqrt | capped
    class_weight_cap: float = 3.0       # capped 模式下的权重上限
    monitor: str = "loss"               # loss | oa（早停与学习率调度的监控指标）
    drop_features: tuple[str, ...] = ()  # 需要剔除的特征列名
    na_policy: str = "drop"            # drop | median | zero
    seed: int = 42
    eval_batch_size: int = 16384
    bootstrap: int = 1000
    smoke: bool = False
    smoke_max_per_class: int = 12
    device: str | None = None
    # --- 稀有群系 one-vs-rest gate（默认关闭；为空时训练与推理行为与既有结果完全一致）---
    rare_gates: tuple[str, ...] = ()     # 需要单独设 gate 的 Formation 名称
    gate_threshold: float | None = None  # None=按训练集 cross-fitting 自动选取
    gate_fp_cap: float = 0.01            # 选取阈值时对非目标类的误报率上限
    gate_folds: int = 5                  # 交叉拟合折数（用于 OOF 概率与阈值选择）
    gate_epochs: int = 120               # 单个 gate 的最大训练轮数

    def to_json(self) -> dict:
        payload = asdict(self)
        for key in ("data", "mapping", "out_dir"):
            payload[key] = str(payload[key])
        payload["hidden_units"] = list(self.hidden_units)
        payload["rare_gates"] = list(self.rare_gates)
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


def load_dataset(
    data_path: Path,
    mapping_path: Path,
    *,
    expected_features: int = EXPECTED_FEATURES,
    expected_alliances: int = EXPECTED_ALLIANCES,
    expected_formations: int = EXPECTED_FORMATIONS,
) -> Dataset:
    """读取样点表与类别映射表，并做严格一致性校验。

    关键修复：当原始 CSV 已经包含 Formation/num 时，不再直接 merge 产生
    Formation_x/Formation_y、num_x/num_y 冲突列；而是以映射表为准生成规范标签列，
    并与数据中已有标签逐行比对，不一致直接报错。
    """
    data = pd.read_csv(data_path, encoding="utf-8-sig")
    mapping = pd.read_csv(mapping_path, encoding="utf-8-sig")
    if "Alliance" not in data.columns:
        raise ValueError(f"{data_path} 缺少 Alliance 列")
    required_map = {"Alliance", "Formation", "num"}
    if not required_map.issubset(mapping.columns):
        raise ValueError(f"{mapping_path} 缺少列: {required_map - set(mapping.columns)}")

    # 1) 特征列：只从“原始样点表”的列中取，排除所有标签/辅助字段
    feature_columns = [c for c in data.columns if c not in META_COLUMNS]
    if len(feature_columns) != expected_features:
        raise ValueError(f"特征列数异常：期望 {expected_features}，实际 {len(feature_columns)}")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("特征列存在重名")
    non_numeric = [c for c in feature_columns if not pd.api.types.is_numeric_dtype(data[c])]
    if non_numeric:
        raise ValueError(f"特征列存在非数值字段: {non_numeric[:5]}")

    # 2) 规范标签：以映射表为唯一来源，避免同名列合并冲突
    key = mapping[["Alliance", "Formation", "num"]].copy()
    key["num"] = key["num"].astype(int)
    if key["Alliance"].duplicated().any():
        raise ValueError("映射表中 Alliance 存在重复项")
    if key["num"].duplicated().any():
        raise ValueError("映射表中 num 存在重复编码")
    labels = data[["Alliance"]].merge(key, on="Alliance", how="left",
                                      validate="many_to_one")
    unmatched = labels.loc[labels["num"].isna(), "Alliance"].unique().tolist()
    if unmatched:
        raise ValueError(f"以下 Alliance 无法映射到 Formation/num: {unmatched}")

    if "Formation" in data.columns:
        bad = data["Formation"].astype(str).to_numpy() != labels["Formation"].astype(str).to_numpy()
        if bad.any():
            raise ValueError(f"原始 CSV 的 Formation 与映射表不一致（{int(bad.sum())} 行）")
    if "num" in data.columns:
        bad = data["num"].astype(int).to_numpy() != labels["num"].astype(int).to_numpy()
        if bad.any():
            raise ValueError(f"原始 CSV 的 num 与映射表不一致（{int(bad.sum())} 行）")

    # 3) 特征矩阵
    X = data[feature_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        n_bad = int((~np.isfinite(X)).sum())
        raise ValueError(f"特征矩阵存在 {n_bad} 个 NaN/Inf")
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("特征矩阵包含缺失值或无穷值")

    # 4) 类别编码连续性校验
    nums = np.sort(mapping["num"].unique())
    if nums.size != expected_alliances or not np.array_equal(nums, np.arange(expected_alliances)):
        raise ValueError(f"Alliance 编码不是完整的 0-{expected_alliances - 1}")
    alliance_names = mapping.sort_values("num")["Alliance"].tolist()

    formation_names = sorted(mapping["Formation"].unique().tolist())
    if len(formation_names) != expected_formations:
        raise ValueError(f"Formation 数量异常：期望 {expected_formations}，实际 {len(formation_names)}")
    fid = {name: i for i, name in enumerate(formation_names)}
    formation_y = labels["Formation"].map(fid).to_numpy(dtype=np.int64)
    if not np.array_equal(np.sort(np.unique(formation_y)), np.arange(expected_formations)):
        raise ValueError(f"Formation 编码不是完整的 0-{expected_formations - 1}")

    alliance_y = labels["num"].to_numpy(dtype=np.int64)
    num_to_formation = (mapping.drop_duplicates("num").set_index("num")["Formation"]
                        .map(fid).to_dict())
    num_to_formation = {int(k): int(v) for k, v in num_to_formation.items()}

    keep_cols = [c for c in ["Index", "Alliance", "X", "Y"] if c in data.columns]
    frame = data[keep_cols].copy()
    frame["num"] = alliance_y
    frame["Formation_id"] = formation_y
    frame["Formation"] = labels["Formation"].to_numpy()

    return Dataset(X, alliance_y, formation_y, feature_columns, alliance_names,
                   formation_names, mapping, frame, num_to_formation)


def load_ea_dataset(data_path: Path, *, expected_features: int = EXPECTED_FEATURES,
                    na_policy: str = "drop", drop_features: Sequence[str] = (),
                    logger: logging.Logger | None = None) -> tuple[Dataset, dict]:
    """读取 EA352 样点表（标签内嵌，无独立映射表）。

    适配点：
    - Alliance ``num`` 为 0-242 的密集编码，仍做一次重编码以保证 0..K-1 连续；
    - ``num=194``（其他薹草 Carex spp. 高寒草原）在源表中同时标注为根茎草草地(55)
      与丛生草草地(5)，属标注冲突；按多数票统一并在日志/审计中记录明细；
    - 缺失值按 ``na_policy`` 处理：drop 直接整行剔除；median/zero 保留 NaN，
      插补值在切分后仅用训练集统计量估计（见 apply_na_policy）。
    """
    data = pd.read_csv(data_path, encoding="utf-8-sig")
    if not {"Alliance", "Formation", "num"}.issubset(data.columns):
        raise ValueError("欧亚样点表需包含 Alliance/Formation/num 列")

    feature_columns = [c for c in data.columns if c not in META_COLUMNS]
    if len(feature_columns) != expected_features:
        raise ValueError(f"特征列数异常：期望 {expected_features}，实际 {len(feature_columns)}")
    if drop_features:
        absent = [c for c in drop_features if c not in feature_columns]
        if absent:
            raise ValueError(f"待剔除特征不存在: {absent}")
        feature_columns = [c for c in feature_columns if c not in set(drop_features)]
        if logger:
            logger.info("按配置剔除 %d 个特征 %s（剩余 %d 个）",
                        len(drop_features), list(drop_features), len(feature_columns))
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("特征列存在重名")
    non_numeric = [c for c in feature_columns if not pd.api.types.is_numeric_dtype(data[c])]
    if non_numeric:
        raise ValueError(f"特征列存在非数值字段: {non_numeric[:5]}")

    # 1) Formation 标注冲突按多数票统一（记录明细，不改动样本量）
    conflicts = {}
    by_num = data.dropna(subset=["Formation"]).groupby("num")["Formation"]
    for num, names in by_num.agg(lambda s: sorted(s.unique())).items():
        if len(names) <= 1:
            continue
        sub = data[data["num"] == num]
        counts = sub["Formation"].value_counts()
        major = str(counts.index[0])
        n_fix = int((sub["Formation"] != major).sum())
        data.loc[(data["num"] == num) & (data["Formation"] != major), "Formation"] = major
        conflicts[int(num)] = {
            "alliance": str(sub["Alliance"].iloc[0]),
            "formations_found": [str(n) for n in names],
            "majority": major,
            "counts": {str(k): int(v) for k, v in counts.items()},
            "n_relabelled": n_fix,
        }
        if logger:
            logger.warning("Formation 标注冲突 num=%s %s：%s，统一为「%s」（改标 %d 行）",
                           num, conflicts[int(num)]["alliance"], counts.to_dict(),
                           major, n_fix)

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

    # 2) 缺失值：仅 drop 策略在此整行剔除；median/zero 保留 NaN 待切分后插补
    na_info: dict = {"policy": na_policy}
    if na_policy == "drop":
        finite_row = np.isfinite(
            data[feature_columns].to_numpy(dtype=np.float32)).all(axis=1)
        if not finite_row.all():
            per_band = data[feature_columns].isna().sum()
            per_band = per_band[per_band > 0].sort_values(ascending=False).head(10)
            n_bad = int((~finite_row).sum())
            data = data.loc[finite_row].reset_index(drop=True)
            if logger:
                logger.warning("剔除 %d 行含 NaN/Inf 的样本（剩余 %d 行）", n_bad, len(data))
                logger.warning("缺失最多的特征列: %s", per_band.to_dict())
            na_info["n_dropped"] = n_bad
    else:
        na_cells = int(data[feature_columns].isna().to_numpy().sum())
        na_rows = int(data[feature_columns].isna().any(axis=1).sum())
        na_info["n_rows_with_na"] = na_rows
        na_info["n_na_cells"] = na_cells
        if logger:
            logger.warning("保留含缺失样本：%d 行含 NaN（%d 个缺失单元），插补策略=%s",
                           na_rows, na_cells, na_policy)

    name_map = {int(k): str(v) for k, v in
                data.drop_duplicates("num").set_index("num")["Alliance"].items()}
    sorted_nums = sorted(name_map)
    num_to_label = {n: i for i, n in enumerate(sorted_nums)}
    alliance_names = [name_map[n] for n in sorted_nums]

    data["Formation"] = data["Formation"].astype(str)
    formation_names = sorted(data["Formation"].unique().tolist())
    fid = {name: i for i, name in enumerate(formation_names)}

    X = data[feature_columns].to_numpy(dtype=np.float32)
    if na_policy == "drop" and not np.isfinite(X).all():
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

    na_info["formation_conflicts"] = conflicts
    dataset = Dataset(X, alliance_y, formation_y, feature_columns, alliance_names,
                      formation_names, mapping, frame, num_to_formation)
    return dataset, na_info


def fit_na_values(X_train: np.ndarray, policy: str) -> np.ndarray | None:
    """在训练集上估计缺失插补值；返回 None 表示该策略不做插补。"""
    if policy == "drop":
        return None
    n_features = X_train.shape[1]
    if policy == "zero":
        return np.zeros(n_features, dtype=np.float32)
    values = np.nanmedian(X_train.astype(np.float64), axis=0)  # 逐列忽略 NaN
    values = np.where(np.isfinite(values), values, 0.0)        # 整列全缺失时退化为 0
    return values.astype(np.float32)


def apply_na_values(X: np.ndarray, values: np.ndarray | None) -> np.ndarray:
    """用训练集插补值填充 NaN/Inf，返回新数组（不修改入参）。"""
    X = np.asarray(X, dtype=np.float32).copy()
    if values is None:
        return X
    bad = ~np.isfinite(X)
    if bad.any():
        X[bad] = np.take(values, np.where(bad)[1])
    return X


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


# ==================== 数据切分 ====================
def spatial_block_split(frame: pd.DataFrame, alliance_y: np.ndarray,
                        formation_y: np.ndarray, cfg: ExperimentConfig,
                        logger: logging.Logger) -> np.ndarray | None:
    """按经纬度网格整块划分 train/val/test，避免空间自相关泄漏。"""
    if "X" not in frame.columns or "Y" not in frame.columns:
        logger.warning("缺少 X/Y 坐标，无法执行空间分块，回退分层随机切分")
        return None
    x = frame["X"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)
    bx = np.floor(x / cfg.block_deg).astype(np.int64)
    by = np.floor(y / cfg.block_deg).astype(np.int64)
    block = np.array([f"{a}_{b}" for a, b in zip(bx, by)], dtype=object)

    ids, counts = np.unique(block, return_counts=True)
    n = len(frame)
    target_test, target_val = cfg.test_size * n, cfg.val_size * n
    n_alliance, n_formation = len(np.unique(alliance_y)), len(np.unique(formation_y))

    best_split, best_score = None, -1
    for attempt in range(300):
        rng = np.random.RandomState(cfg.seed + attempt)
        order = rng.permutation(len(ids))
        assigned, counter = {}, {"train": 0, "val": 0, "test": 0}
        for j in order:
            k = int(counts[j])
            if counter["test"] < target_test:
                part = "test"
            elif counter["val"] < target_val:
                part = "val"
            else:
                part = "train"
            assigned[ids[j]] = part
            counter[part] += k
        split = np.array([assigned[b] for b in block], dtype=object)
        score = (len(set(formation_y[split == "train"]))
                 + len(set(formation_y[split == "test"]))
                 + len(set(alliance_y[split == "train"])))
        if score > best_score:
            best_score, best_split = score, split
        if (len(set(formation_y[split == "train"])) == n_formation
                and len(set(formation_y[split == "test"])) == n_formation
                and len(set(alliance_y[split == "train"])) == n_alliance):
            best_split = split
            break
    assert best_split is not None

    # 兜底：若某 Alliance 完全不在训练集，将其所在最小块整体移入训练集
    for a in range(n_alliance):
        m = alliance_y == a
        if np.any(m & (best_split == "train")):
            continue
        candidates = np.unique(block[m])
        candidates = sorted(candidates,
                            key=lambda b: (0 if best_split[block == b][0] == "val" else 1,
                                           int(np.sum(block == b))))
        chosen = candidates[0]
        best_split[block == chosen] = "train"
        logger.warning("Alliance[%d] 训练集缺失，已将空间块 %s 整体移入训练集",
                       a, chosen)
    return best_split


def make_split(alliance_y: np.ndarray, frame: pd.DataFrame, cfg: ExperimentConfig,
               logger: logging.Logger) -> np.ndarray:
    """返回长度为 n 的 split 数组（train/val/test），默认 70:10:20 分层。"""
    n = len(alliance_y)
    if cfg.split == "spatial":
        split = spatial_block_split(frame, alliance_y,
                                    frame["Formation_id"].to_numpy(), cfg, logger)
        if split is not None:
            split = np.asarray(split, dtype=object)
            logger.info("空间分块切分完成")
            return split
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


# ==================== 网络与损失（保持原设计） ====================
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


class FocalLoss(nn.Module):
    """多分类 Focal Loss（与 baseline 同形式）。输入为 softmax 概率。"""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, class_weights=None):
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
            y_true = nn.functional.one_hot(y_true.long(),
                                           num_classes=y_pred.shape[-1]).to(y_pred.dtype)
        cross_entropy = -y_true * torch.log(y_pred)
        weight = self.alpha * torch.pow(1.0 - y_pred, self.gamma)
        per_class = weight * cross_entropy
        if self.class_weights is not None:
            per_class = per_class * self.class_weights.to(per_class.device, per_class.dtype)
        return per_class.sum(dim=-1).mean()


def compute_balanced_class_weights(y, num_classes: int) -> np.ndarray:
    y = np.asarray(y)
    weights = np.ones(int(num_classes), dtype=np.float32)
    present = np.unique(y)
    if present.size:
        weights[present] = compute_class_weight(
            class_weight="balanced", classes=present, y=y).astype(np.float32)
    return weights


def compute_class_weights(y, num_classes: int, mode: str = "balanced",
                          cap: float = 3.0) -> np.ndarray | None:
    """按模式生成类别权重：none 不加权 / balanced 逆频率 / sqrt 逆频率开方 /
    capped 逆频率上限截断（缓解大类被过度抑制，利于 Overall Accuracy）。"""
    if mode == "none":
        return None
    weights = compute_balanced_class_weights(y, num_classes)
    if mode == "balanced":
        return weights
    if mode == "sqrt":
        return np.sqrt(weights).astype(np.float32)
    if mode == "capped":
        return np.clip(weights, 1.0, cap).astype(np.float32)
    raise ValueError(f"未知 class_weight_mode: {mode}")


def build_criterion(loss_type: str, class_weights, alpha: float, gamma: float,
                    device: torch.device):
    if loss_type == "focal":
        focal = FocalLoss(alpha=alpha, gamma=gamma,
                          class_weights=class_weights).to(device)
        return lambda logits, targets: focal(torch.softmax(logits, dim=-1), targets)
    if loss_type == "cce":
        weight = (torch.as_tensor(class_weights, dtype=torch.float32)
                  if class_weights is not None else None)
        ce = nn.CrossEntropyLoss(weight=weight).to(device)
        return lambda logits, targets: ce(logits, targets)
    raise ValueError(f"未知 loss_type: {loss_type}")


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
def eval_loss_accuracy(model: nn.Module, X: np.ndarray, y: np.ndarray,
                       criterion, device: torch.device,
                       batch_size: int = 4096) -> tuple[float, float]:
    if len(X) == 0:
        return float("nan"), float("nan")
    model.eval()
    total_loss, correct = 0.0, 0
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[start:start + batch_size], dtype=torch.long, device=device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * len(yb)
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
    return total_loss / len(X), correct / len(X)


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
    """训练单个模型；验证集用于学习率调度与 Early Stopping。"""
    set_seed(cfg.seed)
    model = AllianceDNN(input_dim, num_classes, cfg.hidden_units, cfg.dropout).to(device)
    class_weights = compute_class_weights(y_train, num_classes,
                                          cfg.class_weight_mode, cfg.class_weight_cap)
    criterion = build_criterion(cfg.loss, class_weights, cfg.alpha, cfg.gamma, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 eps=cfg.adam_epsilon)
    # monitor=oa 时以验证集精度为监控指标（越大越好），否则以验证损失为准
    use_oa = cfg.monitor == "oa"
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max" if use_oa else "min",
        factor=cfg.lr_factor, patience=cfg.lr_patience)
    l2_params = model.l2_weight_parameters()
    rng = np.random.default_rng(cfg.seed)

    use_val = len(X_val) > 0
    if not use_val:
        logger.warning("%s: 验证集为空，早停/调度退化为训练损失（请检查切分）", name)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_score = -float("inf") if use_oa else float("inf")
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
            val_loss, val_acc = eval_loss_accuracy(model, X_val, y_val, criterion, device)
            monitor = val_acc if use_oa else val_loss
        else:
            val_loss, val_acc = float("nan"), float("nan")
            monitor = train_acc if use_oa else train_loss

        scheduler.step(monitor)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        epochs_run = epoch + 1

        improved = (monitor > best_score + 1e-9) if use_oa else (monitor < best_score - 1e-9)
        if improved:
            best_score = monitor
            best_epoch = epochs_run
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 25 == 0 or epoch == 0:
            logger.info("  %s epoch %4d | train_loss=%.5f acc=%.4f | val_loss=%s "
                        "acc=%s | lr=%.2e", name, epochs_run, train_loss, train_acc,
                        f"{val_loss:.5f}" if use_val else "NA",
                        f"{val_acc:.4f}" if use_val else "NA",
                        optimizer.param_groups[0]["lr"])
        if patience_counter >= cfg.early_stopping_patience:
            logger.info("  %s 早停于第 %d 轮（最佳监控%s %.6f, 最佳轮次 %d）",
                        name, epochs_run, "精度" if use_oa else "损失",
                        best_score, best_epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_monitor"] = best_score
    history["monitor_metric"] = cfg.monitor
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


def train_hierarchy(dataset: Dataset, split: np.ndarray, X_all: np.ndarray,
                    spec: HierarchySpec, cfg: ExperimentConfig,
                    device: torch.device, logger: logging.Logger) -> HierarchyModels:
    X = X_all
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


def route_by_formation(models: HierarchyModels, spec: HierarchySpec, X: np.ndarray,
                       formation_pred: np.ndarray, formation_prob: np.ndarray,
                       device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """给定 Formation 预测结果执行 Alliance 路由，返回 (alliance_pred, confidence)。

    把「决定 Formation」与「按 Formation 路由」拆开，是为了让稀有群系 gate 能在两者
    之间插入覆盖决策；未触发 gate 的样本其路由路径与 route_hierarchy 完全一致。
    """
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
    return alliance_pred, confidence


def route_hierarchy(models: HierarchyModels, spec: HierarchySpec, X: np.ndarray,
                    device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按预测 Formation 路由，返回 (formation_pred, alliance_pred, confidence)。"""
    formation_prob = predict_proba(models.formation_model, X, device)
    formation_pred = formation_prob.argmax(axis=1)
    alliance_pred, confidence = route_by_formation(models, spec, X, formation_pred,
                                                   formation_prob, device)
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


# ==================== 稀有群系 one-vs-rest gate ====================
# 设计动机：父模型是 7 类全局 softmax，灌草丛(199/23309)与小半乔木和灌木荒漠(83/23309)
# 的梯度份额被大类完全压制，argmax 从不输出这两类（F1=0），但其子模型在给定父标签时
# 是可用的（Alliance Oracle F1 0.7–0.8）。因此在「父模型 argmax」与「子模型路由」之间
# 插入一个二分类检测器：平衡采样训练，高置信时才覆盖父预测，未触发样本的路径不变。
# 阈值在训练集 cross-fitting 的 OOF 概率上选取，并约束非目标类误报率上限（gate_fp_cap），
# 以保证对其他类的影响有明确上界。

GATE_HIDDEN_UNITS = (128, 64, 32)


def balanced_gate_batches(y: np.ndarray, batch_size: int,
                          rng: np.random.Generator) -> Iterator[np.ndarray]:
    """生成正负各半的平衡 batch（每 epoch 步数与原训练一致，有放回补齐）。"""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("gate 训练集缺少正类或负类样本")
    n_batches = max(1, int(np.ceil(len(y) / batch_size)))
    n_pos = max(1, batch_size // 2)
    n_neg = max(1, batch_size - n_pos)
    for _ in range(n_batches):
        p = rng.choice(pos, n_pos, replace=len(pos) < n_pos)
        n = rng.choice(neg, n_neg, replace=len(neg) < n_neg)
        yield np.concatenate([p, n])


def train_gate(input_dim: int, X_train: np.ndarray, y_train: np.ndarray,
               X_val: np.ndarray, y_val: np.ndarray, cfg: ExperimentConfig,
               device: torch.device, logger: logging.Logger, name: str,
               epochs: int | None = None) -> tuple[nn.Module, dict]:
    """训练单个 one-vs-rest gate；验证集 AUC 早停。"""
    set_seed(cfg.seed)
    model = AllianceDNN(input_dim, 2, GATE_HIDDEN_UNITS, cfg.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 eps=cfg.adam_epsilon)
    l2_params = model.l2_weight_parameters()
    rng = np.random.default_rng(cfg.seed)
    epochs = int(epochs if epochs is not None else cfg.gate_epochs)
    patience_limit = min(cfg.early_stopping_patience, 20)

    history = {"train_loss": [], "val_auc": [], "best_epoch": 0, "epochs_run": 0}
    best_score, best_state, patience_counter = -np.inf, None, 0
    has_both = len(np.unique(y_val)) > 1

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch in balanced_gate_batches(y_train, cfg.batch_size, rng):
            xb = torch.as_tensor(np.ascontiguousarray(X_train[batch]),
                                 dtype=torch.float32, device=device)
            yb = torch.as_tensor(y_train[batch], dtype=torch.long, device=device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            if cfg.l2 > 0 and l2_params:
                loss = loss + cfg.l2 * sum(w.pow(2).sum() for w in l2_params)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        history["train_loss"].append(epoch_loss / max(len(y_train), 1))

        if has_both:
            prob = predict_proba(model, X_val, device)[:, 1]
            monitor = float(roc_auc_score(y_val, prob))
        else:
            monitor = float(-history["train_loss"][-1])
        history["val_auc"].append(monitor)
        history["epochs_run"] = epoch + 1

        if monitor > best_score + 1e-9:
            best_score, patience_counter = monitor, 0
            history["best_epoch"] = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        if (epoch + 1) % 20 == 0:
            logger.info("  %s epoch %3d | train_loss=%.5f | val_auc=%.4f",
                        name, epoch + 1, history["train_loss"][-1], monitor)
        if patience_counter >= patience_limit:
            logger.info("  %s 早停于第 %d 轮（最佳 val_auc=%.4f）",
                        name, epoch + 1, best_score)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def gate_cross_fitted_prob(X_train: np.ndarray, y_bin: np.ndarray,
                           cfg: ExperimentConfig, device: torch.device,
                           logger: logging.Logger, name: str) -> np.ndarray:
    """在训练集内部做 cross-fitting，返回与样本对齐的 OOF 正类概率。

    阈值必须在不参与训练的 OOF 概率上选取，否则阈值会被 gate 自己的过拟合推低。
    """
    folds = max(2, int(cfg.gate_folds))
    counts = np.bincount(y_bin, minlength=2)
    folds = int(min(folds, counts.min())) if counts.min() >= 2 else 2
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg.seed)
    oof = np.zeros(len(y_bin), dtype=np.float32)
    for k, (a, b) in enumerate(skf.split(X_train, y_bin)):
        # 折内再切 10% 作早停验证，避免用被预测的样本来决定停止轮次
        sub = y_bin[a]
        if len(a) >= 20 and np.bincount(sub, minlength=2).min() >= 2:
            a_fit, a_es = train_test_split(a, test_size=0.1, stratify=sub,
                                           random_state=cfg.seed + k)
        else:
            logger.warning("%s-fold%d 样本过少，早停验证集退化为训练集", name, k + 1)
            a_fit, a_es = a, a
        model, _ = train_gate(X_train.shape[1], X_train[a_fit], y_bin[a_fit],
                              X_train[a_es], y_bin[a_es], cfg, device, logger,
                              f"{name}-fold{k + 1}")
        oof[b] = predict_proba(model, X_train[b], device)[:, 1]
    return oof


def select_gate_threshold(pos_scores: np.ndarray, neg_scores: np.ndarray,
                          fp_cap: float) -> dict:
    """在 OOF 概率上选阈值：最大化 gate 自身 F1，并约束非目标类误报率 <= fp_cap。

    候选阈值取自负类得分的分位点，而不是固定 0.05–0.95 网格：平衡采样训练的
    二分类 softmax 在高分段会饱和（大量负类得分接近 1），固定网格会落到饱和区
    之外而被误判为「无可行阈值」。
    """
    n_pos, n_neg = int(len(pos_scores)), int(len(neg_scores))
    if n_pos == 0 or n_neg == 0:
        return {"threshold": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "fpr": 0.0, "n_fired": 0, "n_tp": 0, "n_fp": 0,
                "note": "gate 训练集缺失正类或负类"}

    srt = np.sort(neg_scores)[::-1]  # 负类得分降序，第 k 个即「允许 k 个负类被触发」
    k_cap = int(np.floor(fp_cap * n_neg))
    candidates = np.unique(np.concatenate([
        np.arange(0, max(k_cap, 0) + 1),
        (np.geomspace(1, n_neg, 40).astype(int) - 1),
        [n_neg - 1],
    ]).clip(0, n_neg - 1))
    best = None
    for k in candidates:
        t = float(srt[k]) + 1e-6
        tp = int(np.sum(pos_scores >= t))
        fp = int(np.sum(neg_scores >= t))
        fpr = fp / n_neg
        prec = tp / max(tp + fp, 1)
        rec = tp / n_pos
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if fpr > fp_cap:
            continue
        if best is None or f1 > best["f1"] + 1e-9:
            best = {"threshold": round(t, 4), "precision": prec, "recall": rec,
                    "f1": f1, "fpr": fpr, "n_fired": tp + fp,
                    "n_tp": tp, "n_fp": fp}
    if best is None:
        # 全部候选都超限：退到最高分之上，保证不触发（对其他类零影响）
        t = float(max(pos_scores.max(initial=0.0), neg_scores.max(initial=0.0))) + 1e-3
        best = {"threshold": round(t, 4), "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "fpr": 0.0, "n_fired": 0, "n_tp": 0, "n_fp": 0,
                "note": "无候选阈值满足误报率上限，gate 关闭（不触发）"}
    best["fp_cap_allowed"] = k_cap
    best["n_candidates"] = int(len(candidates))
    return best


def fit_rare_gates(dataset: Dataset, split: np.ndarray, X_scaled: np.ndarray,
                   cfg: ExperimentConfig, device: torch.device,
                   logger: logging.Logger) -> dict:
    """为 cfg.rare_gates 指定的 Formation 各训练一个 gate，并选定阈值。"""
    name_to_index = {n: i for i, n in enumerate(dataset.formation_names)}
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]
    gates: dict = {"formations": [], "names": [], "thresholds": [], "models": {},
                   "diagnostics": {}}

    for name in cfg.rare_gates:
        if name not in name_to_index:
            raise ValueError(f"rare_gates 中的「{name}」不在 Formation 列表 {dataset.formation_names}")
        f = name_to_index[name]
        y_bin_tr = (dataset.formation_y[tr] == f).astype(np.int64)
        y_bin_va = (dataset.formation_y[va] == f).astype(np.int64)
        if y_bin_tr.sum() < 5:
            raise ValueError(f"「{name}」训练集正样本仅 {int(y_bin_tr.sum())} 个，无法训练 gate")

        logger.info("== gate: %s（训练正样本 %d / 负样本 %d）==",
                    name, int(y_bin_tr.sum()), int(len(y_bin_tr) - y_bin_tr.sum()))
        oof = gate_cross_fitted_prob(X_scaled[tr], y_bin_tr, cfg, device, logger, name)
        oof_auc = (float(roc_auc_score(y_bin_tr, oof))
                   if len(np.unique(y_bin_tr)) > 1 else float("nan"))
        pos_scores, neg_scores = oof[y_bin_tr == 1], oof[y_bin_tr == 0]
        if cfg.gate_threshold is None:
            chosen = select_gate_threshold(pos_scores, neg_scores, cfg.gate_fp_cap)
        else:
            chosen = select_gate_threshold(pos_scores, neg_scores, 1.0)
            chosen["threshold"] = float(cfg.gate_threshold)
            chosen["note"] = "使用命令行指定阈值"
        logger.info("  %s OOF AUC=%.4f | 阈值=%.4f | OOF 工作点 F1=%.3f (P=%.3f R=%.3f, "
                    "误报率=%.4f, 触发 %d/%d)", name, oof_auc, chosen["threshold"],
                    chosen["f1"], chosen["precision"], chosen["recall"],
                    chosen["fpr"], chosen["n_fired"], len(tr))

        model, hist = train_gate(dataset.num_features, X_scaled[tr], y_bin_tr,
                                 X_scaled[va], y_bin_va, cfg, device, logger, name)
        # 最终 gate 在验证集上的实际工作点（只用于报告 OOF 阈值是否可迁移）
        val_point = None
        if len(va) > 0:
            val_prob = predict_proba(model, X_scaled[va], device)[:, 1]
            hit = val_prob >= chosen["threshold"]
            tp = int(np.sum(hit & (y_bin_va == 1)))
            fp = int(np.sum(hit & (y_bin_va == 0)))
            n_pos_va = int(y_bin_va.sum())
            n_neg_va = int(len(y_bin_va) - n_pos_va)
            val_point = {
                "n_positive": n_pos_va, "n_negative": n_neg_va,
                "recall": tp / max(n_pos_va, 1),
                "precision": tp / max(tp + fp, 1),
                "fpr": fp / max(n_neg_va, 1),
                "n_fired": tp + fp,
            }
        gates["formations"].append(int(f))
        gates["names"].append(name)
        gates["thresholds"].append(float(chosen["threshold"]))
        gates["models"][int(f)] = model
        gates["diagnostics"][name] = {
            "train_positive": int(y_bin_tr.sum()),
            "train_negative": int(len(y_bin_tr) - y_bin_tr.sum()),
            "oof_auc": oof_auc,
            "selected_oof_point": chosen,
            "val_point_at_selected_threshold": val_point,
            "early_stop_best_epoch": hist["best_epoch"],
            "early_stop_epochs_run": hist["epochs_run"],
        }
    return gates


def apply_rare_gates(formation_pred: np.ndarray, gate_probs: np.ndarray,
                     gates: dict) -> tuple[np.ndarray, np.ndarray]:
    """用 gate 概率覆盖父模型预测，返回 (覆盖后预测, 是否被 gate 触发的布尔向量)。"""
    pred = formation_pred.copy()
    fired = np.zeros(len(pred), dtype=bool)
    for k, f in enumerate(gates["formations"]):
        mask = (gate_probs[:, k] >= gates["thresholds"][k]) & ~fired
        pred[mask] = int(f)
        fired |= mask
    return pred, fired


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


# ==================== 工件保存与独立加载 ====================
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


def load_classifier(path: Path, device: torch.device) -> AllianceDNN:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    conf = payload["model_config"]
    model = AllianceDNN(int(conf["input_dim"]), int(conf["num_classes"]),
                        tuple(conf["hidden_units"]), float(conf["dropout"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model


class HierarchyPredictor:
    """独立加载训练工件，用于后续栅格推理（输入须与 metadata 特征顺序一致）。"""

    def __init__(self, models: HierarchyModels, spec: HierarchySpec,
                 scaler: StandardScaler, feature_columns: list[str],
                 device: torch.device,
                 na_values: np.ndarray | None = None,
                 gates: dict | None = None) -> None:
        self.models = models
        self.spec = spec
        self.scaler = scaler
        self.feature_columns = feature_columns
        self.device = device
        self.na_values = na_values
        self.gates = gates

    @classmethod
    def load(cls, model_dir: str | Path, device: torch.device | None = None):
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        device = device or get_device()
        spec = HierarchySpec(
            formation_names=meta["formation_names"],
            alliance_names=meta["alliance_names"],
            children={int(k): list(v) for k, v in meta["children"].items()},
            singletons={int(k): int(v) for k, v in meta["singletons"].items()},
        )
        scaler = joblib.load(model_dir / "scaler.joblib")
        model_root = model_dir / "models" / "hierarchy"
        formation = load_classifier(model_root / "formation_model.pt", device)
        children = {
            f: load_classifier(model_root / "children" / f"formation_{f:02d}.pt", device)
            for f in spec.children
        }
        models = HierarchyModels(formation, children)
        na_payload = meta.get("na_handling") or {}
        na_values = (np.asarray(na_payload["values"], dtype=np.float32)
                     if na_payload.get("values") is not None else None)
        # 稀有群系 gate 若存在则一并加载，推理端与评估端使用同一套阈值
        gate_meta = meta.get("rare_gates")
        gates = None
        if gate_meta:
            gates = {
                "formations": [int(f) for f in gate_meta["formations"]],
                "names": list(gate_meta["names"]),
                "thresholds": [float(t) for t in gate_meta["thresholds"]],
                "models": {
                    int(f): load_classifier(
                        model_root / "gates" / f"gate_formation_{int(f):02d}.pt", device)
                    for f in gate_meta["formations"]
                },
            }
        return cls(models, spec, scaler, list(meta["feature_columns"]), device,
                   na_values, gates)

    @torch.no_grad()
    def predict(self, X: np.ndarray, batch_size: int = 16384
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != len(self.feature_columns):
            raise ValueError(f"输入特征维度应为 {len(self.feature_columns)}，实际 {X.shape}")
        Xs = self.scaler.transform(apply_na_values(X, self.na_values)).astype(np.float32)
        formation_pred, alliance_pred = np.empty(len(Xs), np.int64), np.empty(len(Xs), np.int64)
        confidence = np.empty(len(Xs), np.float32)
        for start in range(0, len(Xs), batch_size):
            chunk = Xs[start:start + batch_size]
            formation_prob = predict_proba(self.models.formation_model, chunk, self.device)
            f_pred = formation_prob.argmax(axis=1).astype(np.int64)
            if self.gates is not None:
                gate_probs = np.column_stack([
                    predict_proba(self.gates["models"][f], chunk, self.device)[:, 1]
                    for f in self.gates["formations"]])
                f_pred, fired = apply_rare_gates(f_pred, gate_probs, self.gates)
                for k, f in enumerate(self.gates["formations"]):
                    sel = fired & (f_pred == f)
                    if sel.any():
                        formation_prob[sel, :] = 0.0
                        formation_prob[sel, f] = gate_probs[sel, k]
            a_pred, conf = route_by_formation(self.models, self.spec, chunk, f_pred,
                                              formation_prob, self.device)
            formation_pred[start:start + batch_size] = f_pred
            alliance_pred[start:start + batch_size] = a_pred
            confidence[start:start + batch_size] = conf
        return formation_pred, alliance_pred, confidence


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

    dataset, na_info = load_ea_dataset(Path(cfg.data), na_policy=cfg.na_policy,
                                       drop_features=cfg.drop_features, logger=logger)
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
    audit["na_handling"] = na_info
    (out_dir / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    split = make_split(dataset.alliance_y, dataset.frame, cfg, logger)
    split_info = describe_split(split, dataset, logger)
    split_frame = dataset.frame.copy()
    split_frame["split"] = split
    split_frame.to_csv(out_dir / "split_assignment.csv", index=False,
                       encoding="utf-8-sig")

    train_idx = np.where(split == "train")[0]
    test_idx = np.where(split == "test")[0]
    # 缺失值插补值只在训练集上估计，再作用于全体，避免测试集信息泄漏
    na_values = fit_na_values(dataset.X[train_idx], cfg.na_policy)
    X_filled = apply_na_values(dataset.X, na_values)
    if not np.isfinite(X_filled).all():
        raise ValueError("插补后特征矩阵仍存在 NaN/Inf")
    if na_values is not None:
        np.save(out_dir / "na_values.npy", na_values)
        logger.info("插补策略=%s：已保存逐特征插补值 na_values.npy", cfg.na_policy)
    scaler = StandardScaler().fit(X_filled[train_idx])
    joblib.dump(scaler, out_dir / "scaler.joblib")

    spec = build_hierarchy(dataset.mapping, dataset.alliance_names,
                           dataset.formation_names)
    X_scaled = scaler.transform(X_filled).astype(np.float32)
    X_test = X_scaled[test_idx]
    formation_test = dataset.formation_y[test_idx]
    alliance_test = dataset.alliance_y[test_idx]

    kinds = ["flat", "hierarchy"] if cfg.model == "both" else [cfg.model]
    summary: dict[str, dict] = {}
    reports: list[str] = []
    gates: dict | None = None

    for kind in kinds:
        logger.info("===== 训练 %s =====", kind)
        if kind == "flat":
            model, hist = train_one(
                dataset.num_features, dataset.num_alliances,
                X_scaled[train_idx], dataset.alliance_y[train_idx],
                X_scaled[np.where(split == "val")[0]],
                dataset.alliance_y[np.where(split == "val")[0]],
                cfg, device, logger, "flat-Alliance")
            save_classifier(model, out_dir / "models" / "flat" / "alliance_model.pt")
            proba = predict_proba(model, X_test, device)
            alliance_pred = proba.argmax(axis=1)
            confidence = proba.max(axis=1)
            formation_pred = np.array(
                [dataset.num_to_formation[int(v)] for v in alliance_pred],
                dtype=np.int64)
            histories = {"flat": hist}
        else:
            models = train_hierarchy(dataset, split, X_scaled, spec, cfg, device, logger)
            formation_prob_test = predict_proba(models.formation_model, X_test, device)
            formation_pred = formation_prob_test.argmax(axis=1).astype(np.int64)
            alliance_pred, confidence = route_by_formation(
                models, spec, X_test, formation_pred, formation_prob_test, device)
            oracle_pred, oracle_conf = route_oracle(
                models, spec, X_test, formation_test, device)
            save_classifier(models.formation_model,
                            out_dir / "models" / "hierarchy" / "formation_model.pt")
            for f, child in models.child_models.items():
                save_classifier(child, out_dir / "models" / "hierarchy" / "children"
                                / f"formation_{f:02d}.pt")
            histories = models.histories
            # 稀有群系 gate：仅在显式指定 --rare-gates 时训练
            if cfg.rare_gates:
                gates = fit_rare_gates(dataset, split, X_scaled, cfg, device, logger)
                for f, gate in gates["models"].items():
                    save_classifier(gate, out_dir / "models" / "hierarchy" / "gates"
                                    / f"gate_formation_{f:02d}.pt")

        summary[kind] = {
            "formation": evaluate_and_save(
                f"{kind}_formation", formation_test, formation_pred,
                list(range(spec.num_formations)), spec.formation_names,
                out_dir, cfg, reports, logger),
            "alliance_e2e": evaluate_and_save(
                f"{kind}_alliance_e2e", alliance_test, alliance_pred,
                list(range(spec.num_alliances)), spec.alliance_names,
                out_dir, cfg, reports, logger),
        }
        if kind == "hierarchy":
            summary[kind]["alliance_oracle"] = evaluate_and_save(
                "hierarchy_alliance_oracle", alliance_test, oracle_pred,
                list(range(spec.num_alliances)), spec.alliance_names,
                out_dir, cfg, reports, logger)

        if kind == "hierarchy" and gates is not None:
            gate_probs = np.column_stack([
                predict_proba(gates["models"][f], X_test, device)[:, 1]
                for f in gates["formations"]])
            gated_formation_pred, fired = apply_rare_gates(
                formation_pred, gate_probs, gates)
            conf_prob = formation_prob_test.copy()
            for k, f in enumerate(gates["formations"]):
                sel = fired & (gated_formation_pred == f)
                if sel.any():
                    conf_prob[sel, :] = 0.0
                    conf_prob[sel, f] = gate_probs[sel, k]
            gated_alliance_pred, gated_conf = route_by_formation(
                models, spec, X_test, gated_formation_pred, conf_prob, device)

            summary[kind]["formation_gated"] = evaluate_and_save(
                "hierarchy_formation_gated", formation_test, gated_formation_pred,
                list(range(spec.num_formations)), spec.formation_names,
                out_dir, cfg, reports, logger)
            summary[kind]["alliance_e2e_gated"] = evaluate_and_save(
                "hierarchy_alliance_e2e_gated", alliance_test, gated_alliance_pred,
                list(range(spec.num_alliances)), spec.alliance_names,
                out_dir, cfg, reports, logger)

            base_pc = per_class_table(formation_test, formation_pred,
                                      list(range(spec.num_formations)),
                                      spec.formation_names)
            gated_pc = per_class_table(formation_test, gated_formation_pred,
                                       list(range(spec.num_formations)),
                                       spec.formation_names)
            delta = base_pc[["label", "name", "support"]].copy()
            delta["f1_base"] = base_pc["f1"]
            delta["f1_gated"] = gated_pc["f1"]
            delta["recall_base"] = base_pc["recall"]
            delta["recall_gated"] = gated_pc["recall"]
            delta.to_csv(out_dir / "gate_per_class_delta.csv", index=False,
                         encoding="utf-8-sig")
            logger.info("gate 覆盖 %d 个测试样本；逐类 F1 变化见 gate_per_class_delta.csv",
                        int(fired.sum()))

            out_cols = {
                "Index": dataset.frame["Index"].to_numpy()[test_idx]
                if "Index" in dataset.frame.columns else np.arange(len(test_idx)),
                "X": dataset.frame["X"].to_numpy()[test_idx]
                if "X" in dataset.frame.columns else np.nan,
                "Y": dataset.frame["Y"].to_numpy()[test_idx]
                if "Y" in dataset.frame.columns else np.nan,
                "formation_true": formation_test,
                "formation_pred_base": formation_pred,
                "formation_pred_gated": gated_formation_pred,
                "gate_fired": fired.astype(int),
                "alliance_true": alliance_test,
                "alliance_pred_gated": gated_alliance_pred,
                "confidence_gated": gated_conf,
            }
            for k, name in enumerate(gates["names"]):
                out_cols[f"gate_prob::{name}"] = gate_probs[:, k]
            pd.DataFrame(out_cols).to_csv(out_dir / "gate_probs_test.csv", index=False,
                                          encoding="utf-8-sig")

            (out_dir / "gate_report.json").write_text(json.dumps({
                "formations": gates["names"],
                "thresholds": gates["thresholds"],
                "fp_cap": cfg.gate_fp_cap,
                "diagnostics": gates["diagnostics"],
                "test_n_fired": int(fired.sum()),
                "test_fired_by_true_formation": {
                    spec.formation_names[f]: int(np.sum(fired & (formation_test == f)))
                    for f in range(spec.num_formations)},
                "test_fired_from_other_formations": {
                    spec.formation_names[f]: int(np.sum(fired & (formation_test != f)))
                    for f in range(spec.num_formations)},
            }, ensure_ascii=False, indent=2), encoding="utf-8")

        pd.DataFrame({
            "Index": dataset.frame["Index"].to_numpy()[test_idx]
            if "Index" in dataset.frame.columns else np.arange(len(test_idx)),
            "X": dataset.frame["X"].to_numpy()[test_idx] if "X" in dataset.frame.columns else np.nan,
            "Y": dataset.frame["Y"].to_numpy()[test_idx] if "Y" in dataset.frame.columns else np.nan,
            "model": kind,
            "alliance_true": alliance_test,
            "alliance_pred": alliance_pred,
            "formation_true": formation_test,
            "formation_pred": formation_pred,
            "confidence": confidence,
        }).to_csv(out_dir / f"predictions_{kind}_test.csv", index=False,
                  encoding="utf-8-sig")
        if kind == "hierarchy":
            pd.DataFrame({
                "alliance_true": alliance_test,
                "alliance_pred_oracle": oracle_pred,
                "confidence_oracle": oracle_conf,
            }).to_csv(out_dir / "predictions_hierarchy_oracle_test.csv", index=False,
                      encoding="utf-8-sig")

        (out_dir / f"history_{kind}.json").write_text(
            json.dumps(histories, ensure_ascii=False, indent=2), encoding="utf-8")
        save_training_curves(histories, out_dir / f"training_curves_{kind}.png", logger)

    (out_dir / "reports.txt").write_text("".join(reports), encoding="utf-8")

    metadata = {
        "task": "Eurasia grassland (EA352) Formation->Alliance hierarchical classification",
        "feature_columns": dataset.feature_columns,
        "num_features": dataset.num_features,
        "alliance_names": dataset.alliance_names,
        "formation_names": dataset.formation_names,
        "num_to_formation": {str(k): v for k, v in dataset.num_to_formation.items()},
        "children": {str(k): v for k, v in spec.children.items()},
        "singletons": {str(k): v for k, v in spec.singletons.items()},
        "rare_gates": None if gates is None else {
            "formations": list(gates["formations"]),
            "names": list(gates["names"]),
            "thresholds": list(gates["thresholds"]),
            "diagnostics": gates["diagnostics"],
        },
        "model": {
            "type": "AllianceDNN",
            "framework": "pytorch",
            "hidden_units": list(cfg.hidden_units),
            "dropout": cfg.dropout,
            "loss": cfg.loss,
            "class_weight_mode": cfg.class_weight_mode,
            "monitor": cfg.monitor,
            "dropped_features": list(cfg.drop_features),
            "alpha": cfg.alpha,
            "gamma": cfg.gamma,
            "l2": cfg.l2,
        },
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "n_features_in": int(scaler.n_features_in_),
        },
        "na_handling": {
            "policy": cfg.na_policy,
            "values": None if na_values is None else na_values.tolist(),
            "details": na_info,
        },
        "class_mapping": [
            {str(k): (int(v) if isinstance(v, (np.integer,)) else
                      float(v) if isinstance(v, (np.floating,)) else str(v))
             for k, v in row.items()}
            for row in dataset.mapping.drop_duplicates("num").sort_values("num")
            .to_dict(orient="records")
        ],
        "split": {"mode": cfg.split, "test_size": cfg.test_size,
                  "val_size": cfg.val_size, "seed": cfg.seed, **split_info},
        "seed": cfg.seed,
        "torch_version": torch.__version__,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(
        json.dumps(cfg.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for kind, payload in summary.items():
        for level, metrics in payload.items():
            rows.append({"model": kind, "level": level, **metrics})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("===== 汇总 =====")
    for line in table.to_string(index=False).splitlines():
        logger.info(line)
    logger.info("输出目录: %s", out_dir)
    return summary


# ==================== CLI ====================
def parse_args(argv: Sequence[str] | None = None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="新疆草地 Formation→Alliance 层次分类（规范科研实验版）")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["stratified", "spatial"], default="stratified")
    parser.add_argument("--block-deg", type=float, default=0.5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--model", choices=["hierarchy", "flat", "both"], default="hierarchy")
    parser.add_argument("--loss", choices=["focal", "cce"], default="focal")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--class-weights", choices=["none", "balanced", "sqrt", "capped"],
                        default="balanced", help="类别权重模式；none/低强度更利于 OA")
    parser.add_argument("--class-weight-cap", type=float, default=3.0)
    parser.add_argument("--monitor", choices=["loss", "oa"], default="loss",
                        help="早停与调度监控指标：loss 或 val OA")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--na-policy", choices=["drop", "median", "zero"], default="drop",
                        help="缺失值处理：drop 整行剔除 / median 训练集中位数插补 / zero 0 填充")
    parser.add_argument("--drop-features", default="",
                        help="逗号分隔的待剔除特征名，如 Aspect,某些冗余列")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟测试：3 epoch + 每类最多 12 个样本")
    parser.add_argument("--device", default=None, help="cpu / cuda / mps，默认自动选择")
    parser.add_argument("--rare-gates", default="",
                        help="逗号分隔的稀有 Formation 名称，为每个训练 one-vs-rest gate；"
                             "空=关闭（既有行为不变）")
    parser.add_argument("--gate-threshold", type=float, default=None,
                        help="gate 固定阈值；缺省则在训练集 cross-fitting 的 OOF 概率上自动选取")
    parser.add_argument("--gate-fp-cap", type=float, default=0.01,
                        help="阈值选取时非目标类误报率上限，用于界定对其他类的影响")
    parser.add_argument("--gate-folds", type=int, default=5,
                        help="gate 交叉拟合折数（OOF 概率与阈值选择）")
    parser.add_argument("--gate-epochs", type=int, default=120,
                        help="单个 gate 的最大训练轮数")
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    if out_dir is None:
        if args.smoke:
            out_dir = PROJECT_ROOT / "results" / "20261215_hierarchy_ea352_smoke"
        else:
            out_dir = DEFAULT_OUT.with_name(f"{DEFAULT_OUT.name}_{args.na_policy}")
    epochs = 3 if args.smoke else args.epochs
    drop_features = tuple(c.strip() for c in args.drop_features.split(",") if c.strip())
    return ExperimentConfig(
        data=args.data, mapping=args.mapping, out_dir=out_dir,
        split=args.split, block_deg=args.block_deg, test_size=args.test_size,
        val_size=args.val_size, model=args.model, loss=args.loss,
        alpha=args.alpha, gamma=args.gamma,
        class_weight_mode=args.class_weights,
        class_weight_cap=args.class_weight_cap,
        monitor=args.monitor, drop_features=drop_features,
        epochs=epochs, batch_size=args.batch_size, learning_rate=args.lr,
        l2=args.l2, na_policy=args.na_policy, seed=args.seed,
        bootstrap=args.bootstrap, smoke=args.smoke, device=args.device,
        rare_gates=tuple(c.strip() for c in args.rare_gates.split(",") if c.strip()),
        gate_threshold=args.gate_threshold, gate_fp_cap=args.gate_fp_cap,
        gate_folds=args.gate_folds,
        gate_epochs=3 if args.smoke else args.gate_epochs,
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
