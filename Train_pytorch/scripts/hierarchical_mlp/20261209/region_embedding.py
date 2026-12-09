#------region_embedding.py------
#------2026_12_09_Brinley_Hong------
# 区域条件化 Formation / Alliance 分类对照实验（region embedding + region dropout）
#
# 科学问题：
#   地带性群系因地理隔离而发生物种替代，光谱与生境指数难以区分这些“姊妹类”。
#   希望在模型中注入地理区域信息，但又不破坏跨区域外推能力。
#
# 设计原则：
#   1. 区域不是连续坐标，而是离散的“区域标签”，通过 Embedding 进入网络；
#   2. 训练时以 region_dropout 的概率把区域标签替换为 UNKNOWN，
#      使模型必须同时学会“有区域信息”和“无区域信息”两种情形；
#   3. 跨区域验证（leave-region-out）时，留出区域的标签一律置为 UNKNOWN，
#      这样测到的就是“模型在未见区域上是否仍可用”，而不是坐标记忆；
#   4. 随机划分下同时报告 region=true 与 region=unknown 两套精度，
#      二者差距即模型对区域信息的依赖程度。
#
# 可计算的区域定义（--region-source）：
#   none     不使用区域（基线）
#   grid     经纬度规则网格（--grid-deg，默认 5°），透明可复现
#   climate  气候/土壤变量的 PCA + KMeans 聚类（无监督，不涉及标签）
# 依赖外部数据、当前未接入：
#   ecoregion  需提供 shp/geojson（WWF 生态区或植被区划），文件就绪后接入
#   range      需提供 Alliance 出现点表（iNat/GBIF 导出），且在方法上需注意
#              presence-only 不等于优势分布区
#
# 训练口径：CCE + 类别权重指数 beta（默认 0.25，来自父模型对照实验结论），
#           按验证集 macro-F1 选择模型。
#
# 输出（默认 results/<date>_region_embedding/）：
#   run.log  runs.csv  summary.csv  per_class.csv  region_vocab.json
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn

# ==================== 路径与参考脚本 ====================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[3]
REF_PATH = BASE_DIR.parents[0] / "20261203" / "MLP_4_hierarchy1203_EA.py"
DEFAULT_DATA = PROJECT_ROOT / "traindata" / "EA_CA_traindata1207.csv"
DEFAULT_OUT = PROJECT_ROOT / "results" / "20261209_region_embedding"

CLIMATE_PREFIXES = ("PR", "aet", "SOIL", "LST")


def load_reference_module(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"未找到参考脚本: {path}")
    spec = importlib.util.spec_from_file_location("mlp4_hierarchy_ref", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


REF = load_reference_module(REF_PATH)


# ==================== 区域编码 ====================
class RegionEncoder:
    """把样本映射为离散区域编号；训练集中未出现的区域记为 UNKNOWN。

    grid    : 原始区域 = 经纬网格编号
    climate : 原始区域 = 气候变量的 KMeans 簇编号（在全样本上无监督拟合，
              不使用任何标签；留出簇验证时该簇样本全部置为 UNKNOWN）
    """

    def __init__(self, source: str, *, grid_deg: float = 5.0,
                 n_clusters: int = 10, seed: int = 42) -> None:
        if source not in ("grid", "climate"):
            raise ValueError(f"不支持的 region_source: {source}")
        self.source = source
        self.grid_deg = float(grid_deg)
        self.n_clusters = int(n_clusters)
        self.seed = int(seed)
        self.map: dict = {}
        self.num_real = 0
        self.unknown_id = 0
        self._kmeans: KMeans | None = None
        self._scaler: StandardScaler | None = None

    # ---------- 原始区域编号（不依赖训练集） ----------
    def raw_ids(self, frame: pd.DataFrame, X_clim: np.ndarray) -> np.ndarray:
        if self.source == "grid":
            bx = np.floor(frame["X"].to_numpy(dtype=float) / self.grid_deg).astype(np.int64)
            by = np.floor(frame["Y"].to_numpy(dtype=float) / self.grid_deg).astype(np.int64)
            return np.array([f"{a}_{b}" for a, b in zip(bx, by)], dtype=object)
        return self._fit_climate(X_clim)

    def _fit_climate(self, X_clim: np.ndarray) -> np.ndarray:
        self._scaler = StandardScaler().fit(X_clim)
        Z = self._scaler.transform(X_clim).astype(np.float32)
        n_comp = int(min(5, Z.shape[1]))
        Zp = PCA(n_components=n_comp, random_state=self.seed).fit_transform(Z)
        self._kmeans = KMeans(n_clusters=self.n_clusters, n_init=10,
                              random_state=self.seed).fit(Zp)
        return self._kmeans.labels_.astype(np.int64)

    # ---------- 训练集词表 ----------
    def fit(self, raw: np.ndarray, train_mask: np.ndarray) -> None:
        seen = sorted(set(raw[train_mask].tolist()), key=str)
        self.map = {v: i for i, v in enumerate(seen)}
        self.num_real = len(seen)
        self.unknown_id = self.num_real

    @property
    def num_regions(self) -> int:
        return self.num_real + 1

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return np.array([self.map.get(v, self.unknown_id) for v in raw], dtype=np.int64)


# ==================== 模型 ====================
class RegionMLP(nn.Module):
    """特征分支 + 区域 embedding（拼接）→ Dense-BN-ReLU-Dropout 堆叠。"""

    def __init__(self, input_dim: int, num_classes: int,
                 num_regions: int | None = None, region_dim: int = 8,
                 hidden_units: Sequence[int] = (256, 128, 64, 32),
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_units = tuple(int(u) for u in hidden_units)
        self.dropout = float(dropout)
        self.has_region = num_regions is not None
        self.region_dim = int(region_dim) if self.has_region else 0

        in_dim = self.input_dim
        if self.has_region:
            self.region_emb = nn.Embedding(int(num_regions), self.region_dim)
            nn.init.normal_(self.region_emb.weight, std=0.05)
            in_dim += self.region_dim

        layers: list[nn.Module] = []
        for units in self.hidden_units:
            dense = nn.Linear(in_dim, units)
            nn.init.xavier_uniform_(dense.weight)
            nn.init.zeros_(dense.bias)
            layers += [dense, nn.BatchNorm1d(units, momentum=0.01, eps=1e-3),
                       nn.ReLU(), nn.Dropout(self.dropout)]
            in_dim = units
        out = nn.Linear(in_dim, self.num_classes)
        nn.init.xavier_uniform_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, region: torch.Tensor | None = None) -> torch.Tensor:
        if self.has_region:
            if region is None:
                raise ValueError("该模型需要区域编号输入")
            x = torch.cat([x, self.region_emb(region)], dim=1)
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, region: torch.Tensor | None = None) -> torch.Tensor:
        return torch.softmax(self.forward(x, region), dim=-1)

    def l2_weight_parameters(self) -> list[nn.Parameter]:
        # 仅正则化全连接层权重；区域 embedding 不参与 L2，避免把区域信号压向 0
        return [m.weight for m in self.net if isinstance(m, nn.Linear)]


def make_class_weights(y: np.ndarray, num_classes: int, beta: float) -> np.ndarray:
    counts = np.bincount(np.asarray(y), minlength=num_classes).astype(np.float64)
    weights = np.ones(num_classes, dtype=np.float32)
    present = counts > 0
    if beta > 0 and present.any():
        raw = counts[present] ** (-beta)
        weights[present] = (raw * len(y) / float((counts[present] * raw).sum())).astype(np.float32)
    return weights


# ==================== 训练 / 评估 ====================
def make_batches(n: int, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    order = rng.permutation(n)
    chunks = [order[s:s + batch_size] for s in range(0, n, batch_size)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
        chunks.pop()
    return chunks


@torch.no_grad()
def predict_logits(model: RegionMLP, X: np.ndarray, region: np.ndarray | None,
                   device: torch.device, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = np.empty((len(X), model.num_classes), dtype=np.float32)
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        rb = None
        if model.has_region:
            rb = torch.as_tensor(region[start:start + batch_size],
                                 dtype=torch.long, device=device)
        out[start:start + batch_size] = model(xb, rb).cpu().numpy()
    return out


@torch.no_grad()
def eval_metrics(model: RegionMLP, X: np.ndarray, y: np.ndarray, region: np.ndarray | None,
                 device: torch.device) -> tuple[float, float, np.ndarray]:
    """返回 (loss, macro_f1, preds)，loss 用无权重 CCE 仅作监控。"""
    logits = predict_logits(model, X, region, device)
    logits_t = torch.as_tensor(logits)
    loss = nn.functional.cross_entropy(logits_t, torch.as_tensor(y)).item()
    preds = logits.argmax(axis=1)
    return loss, float(f1_score(y, preds, average="macro", zero_division=0)), preds


def train_model(X_tr, y_tr, r_tr, X_va, y_va, r_va, *, num_classes: int,
                num_regions: int | None, args, device, seed: int,
                logger: logging.Logger) -> RegionMLP:
    REF.set_seed(seed)
    model = RegionMLP(X_tr.shape[1], num_classes, num_regions,
                      region_dim=args.region_dim, hidden_units=args.hidden_units,
                      dropout=args.dropout).to(device)
    weights = make_class_weights(y_tr, num_classes, args.class_weight_beta)
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32, device=device)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience)
    l2_params = model.l2_weight_parameters()
    rng = np.random.default_rng(seed)
    unknown_id = num_regions - 1 if num_regions is not None else None

    best_f1, best_state, best_epoch, patience = -1.0, None, 0, 0
    for epoch in range(args.epochs):
        model.train()
        for batch in make_batches(len(X_tr), args.batch_size, rng):
            xb = torch.as_tensor(np.ascontiguousarray(X_tr[batch]),
                                 dtype=torch.float32, device=device)
            yb = torch.as_tensor(y_tr[batch], dtype=torch.long, device=device)
            rb = None
            if model.has_region:
                ids = r_tr[batch].copy()
                # region dropout：随机替换为 UNKNOWN，迫使模型学习无区域信息的情形
                if args.region_dropout > 0:
                    drop = rng.random(len(ids)) < args.region_dropout
                    ids[drop] = unknown_id
                rb = torch.as_tensor(ids, dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits = model(xb, rb)
            loss = criterion(logits, yb)
            if args.l2 > 0 and l2_params:
                loss = loss + args.l2 * sum(w.pow(2).sum() for w in l2_params)
            loss.backward()
            optimizer.step()

        val_loss, val_f1, _ = eval_metrics(model, X_va, y_va, r_va, device)
        scheduler.step(val_loss)
        if val_f1 > best_f1 + 1e-9:
            best_f1, best_epoch, patience = val_f1, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if (epoch + 1) % 25 == 0 or epoch == 0:
            logger.info("      ep%3d | val_loss=%.4f val_macroF1=%.4f best=%.4f",
                        epoch + 1, val_loss, val_f1, best_f1)
        if patience >= args.early_stopping_patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info("    训练结束: best_val_macroF1=%.4f @ep%d", best_f1, best_epoch)
    return model


def metric_row(y_true: np.ndarray, pred: np.ndarray, num_classes: int) -> dict:
    labels = list(range(num_classes))
    return {
        "n": int(len(y_true)),
        "OA": float(accuracy_score(y_true, pred)),
        "MacroF1": float(f1_score(y_true, pred, labels=labels, average="macro",
                                  zero_division=0)),
        "WeightedF1": float(f1_score(y_true, pred, labels=labels, average="weighted",
                                     zero_division=0)),
        "BalancedAcc": float(balanced_accuracy_score(y_true, pred)),
        "Kappa": float(cohen_kappa_score(y_true, pred, labels=labels)),
    }


# ==================== 主流程 ====================
def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("RegionEmbedding")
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


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description="区域条件化分类（region embedding + dropout）")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--target", choices=["formation", "alliance"], default="formation")
    parser.add_argument("--region-source", default="grid",
                        help="none|grid|climate，可用逗号分隔同时运行多个")
    parser.add_argument("--grid-deg", type=float, default=5.0)
    parser.add_argument("--climate-clusters", type=int, default=10)
    parser.add_argument("--region-dim", type=int, default=8)
    parser.add_argument("--region-dropout", type=float, default=0.2)
    parser.add_argument("--class-weight-beta", type=float, default=0.25)
    parser.add_argument("--hidden-units", type=str, default="256,128,64,32")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr-patience", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=30)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--folds", type=int, default=4, help="跨区域验证折数")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    args.hidden_units = tuple(int(x) for x in args.hidden_units.split(","))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    logger = setup_logging(out_dir)
    device = REF.get_device(args.device)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    logger.info("torch=%s | device=%s | target=%s | region_source=%s | seeds=%s",
                torch.__version__, device, args.target, args.region_source, seeds)

    dataset = REF.load_ea_dataset(Path(args.data), logger=logger)
    X_all = dataset.X
    frame = dataset.frame
    y_all = (dataset.formation_y if args.target == "formation"
             else dataset.alliance_y)
    num_classes = dataset.num_formations if args.target == "formation" else dataset.num_alliances
    names = dataset.formation_names if args.target == "formation" else dataset.alliance_names

    climate_idx = [i for i, c in enumerate(dataset.feature_columns)
                   if c.startswith(CLIMATE_PREFIXES)]
    if not climate_idx:
        raise ValueError("未找到气候/土壤类特征列")
    X_clim = X_all[:, climate_idx]
    logger.info("样本=%d 特征=%d 类别=%d 气候类特征=%d",
                len(X_all), X_all.shape[1], num_classes, len(climate_idx))

    requested = [s.strip() for s in args.region_source.split(",") if s.strip()]
    for s in requested:
        if s not in ("none", "grid", "climate"):
            raise ValueError(f"不支持的区域定义: {s}（可选 none/grid/climate）")
    sources = ["none"] + [s for s in requested if s != "none"]

    # 预构造区域编码（网格/气候两种原始编号与训练集无关）
    encoders: dict[str, RegionEncoder] = {}
    raw_ids: dict[str, np.ndarray] = {}
    for src in sources:
        if src == "none":
            continue
        enc = RegionEncoder(src, grid_deg=args.grid_deg,
                            n_clusters=args.climate_clusters, seed=seeds[0])
        encoders[src] = enc
        raw_ids[src] = enc.raw_ids(frame, X_clim)
        logger.info("区域定义 %s: 原始区域数=%d", src, len(np.unique(raw_ids[src])))
    # 交叉验证分组：始终用 5° 网格作为分组依据（与是否启用区域特征无关）
    group_enc = RegionEncoder("grid", grid_deg=args.grid_deg)
    raw_ids["__group__"] = group_enc.raw_ids(frame, X_clim)

    # ---------- 两种验证方式 ----------
    # random       : 与既有实验一致的分层随机划分（同一 split_seed=42）
    # leave_region : 以区域为分组留出，测跨区域外推
    split_cfg = REF.ExperimentConfig(seed=42, test_size=0.2, val_size=0.1)
    random_split = np.asarray(REF.make_split(dataset.alliance_y, frame, split_cfg,
                                             logger), dtype=object)

    def stratified_folds():
        tr = random_split == "train"
        va = random_split == "val"
        te = random_split == "test"
        yield tr, va, te

    def region_folds(src: str):
        if src == "none":
            # 无区域模型在跨区域验证中仍按同一分组切分，保证与区域模型可比
            group = raw_ids["__group__"]
        else:
            group = raw_ids[src]
        gkf = GroupKFold(n_splits=args.folds)
        for tr_idx, te_idx in gkf.split(X_all, y_all, group):
            tr_mask = np.zeros(len(X_all), bool)
            va_mask = np.zeros(len(X_all), bool)
            tr_mask[tr_idx] = True
            # 从训练集里再切 10% 做验证（按类分层，避免某类完全缺失）
            rng = np.random.RandomState(42)
            for c in np.unique(y_all[tr_idx]):
                idx = tr_idx[y_all[tr_idx] == c]
                if len(idx) < 4:
                    continue
                rng.shuffle(idx)
                n_val = max(1, int(round(0.1 * len(idx))))
                va_mask[idx[:n_val]] = True
            tr_mask &= ~va_mask
            te_mask = np.zeros(len(X_all), bool)
            te_mask[te_idx] = True
            yield tr_mask, va_mask, te_mask

    rows: list[dict] = []
    pc_rows: list[pd.DataFrame] = []
    vocab_dump = {}

    for split_mode in ("random", "leave_region"):
        for src in sources:
            logger.info("===== 验证=%s | 区域=%s =====", split_mode, src)
            for seed in seeds:
                t0 = time.time()
                fold_preds = np.full(len(y_all), -1, dtype=np.int64)
                fold_eval = np.zeros(len(y_all), bool)
                fold_preds_unk = np.full(len(y_all), -1, dtype=np.int64)
                fold_eval_unk = np.zeros(len(y_all), bool)

                folds = (stratified_folds() if split_mode == "random"
                         else region_folds(src))
                for fold_id, (tr_mask, va_mask, te_mask) in enumerate(folds):
                    if src == "none":
                        r_all, r_unk = None, None
                        n_regions = None
                    else:
                        enc = encoders[src]
                        if split_mode == "random":
                            enc.fit(raw_ids[src], tr_mask)
                            r_all = enc.transform(raw_ids[src])
                            r_unk = r_all.copy()
                            r_unk[:] = enc.unknown_id
                        else:
                            enc.fit(raw_ids[src], tr_mask)
                            r_all = enc.transform(raw_ids[src])
                            r_unk = r_all.copy()
                            # 留出区域在训练集中必然未出现 → 已自动映射为 UNKNOWN；
                            # 气候簇需要显式强制，避免簇编号被当作已知区域
                            r_all[te_mask] = enc.unknown_id
                            r_unk[te_mask] = enc.unknown_id
                        n_regions = enc.num_regions
                    vocab_dump[src] = {"num_real": enc.num_real,
                                       "unknown_id": enc.unknown_id}

                    model = train_model(
                        X_all[tr_mask], y_all[tr_mask],
                        None if r_all is None else r_all[tr_mask],
                        X_all[va_mask], y_all[va_mask],
                        None if r_all is None else r_all[va_mask],
                        num_classes=num_classes, num_regions=n_regions,
                        args=args, device=device, seed=seed, logger=logger)

                    pred = predict_logits(model, X_all[te_mask],
                                          None if r_all is None else r_all[te_mask],
                                          device).argmax(axis=1)
                    fold_preds[te_mask] = pred
                    fold_eval |= te_mask
                    if r_unk is not None:
                        pred_u = predict_logits(model, X_all[te_mask],
                                                r_unk[te_mask], device).argmax(axis=1)
                        fold_preds_unk[te_mask] = pred_u
                        fold_eval_unk |= te_mask

                variants = [("none" if src == "none" else "true")] 
                if src != "none" and split_mode == "random":
                    variants.append("unknown")
                for variant in variants:
                    mask = fold_eval
                    pred = fold_preds if variant != "unknown" else fold_preds_unk
                    m = metric_row(y_all[mask], pred[mask], num_classes)
                    rows.append({"target": args.target, "region_source": src,
                                 "split": split_mode, "region_mode": variant,
                                 "seed": seed, **m,
                                 "num_regions": (encoders[src].num_regions
                                                 if src != "none" else 1),
                                 "seconds": round(time.time() - t0, 1)})
                    p, r, f, s = precision_recall_fscore_support(
                        y_all[mask], pred[mask], labels=list(range(num_classes)),
                        zero_division=0)
                    pc = pd.DataFrame({"target": args.target, "region_source": src,
                                       "split": split_mode, "region_mode": variant,
                                       "seed": seed, "label": list(range(num_classes)),
                                       "name": names, "precision": p, "recall": r,
                                       "f1": f, "support": s})
                    pc_rows.append(pc)
                    logger.info("  [%s | %s | %s | seed=%d] OA=%.4f MacroF1=%.4f "
                                "BalAcc=%.4f Kappa=%.4f (%.0fs)",
                                split_mode, src, variant, seed, m["OA"],
                                m["MacroF1"], m["BalancedAcc"], m["Kappa"],
                                time.time() - t0)

    runs = pd.DataFrame(rows)
    runs.to_csv(out_dir / "runs.csv", index=False, encoding="utf-8-sig")
    metric_cols = ["OA", "MacroF1", "WeightedF1", "BalancedAcc", "Kappa", "n"]
    agg = runs.groupby(["target", "region_source", "split", "region_mode"])[metric_cols] \
              .agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index().sort_values("OA_mean", ascending=False)
    agg.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")

    pc_all = pd.concat(pc_rows, ignore_index=True)
    pc_all.to_csv(out_dir / "per_class.csv", index=False, encoding="utf-8-sig")
    (out_dir / "region_vocab.json").write_text(
        json.dumps(vocab_dump, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("===== 汇总 =====")
    for line in agg.to_string(index=False).splitlines():
        logger.info(line)
    logger.info("输出目录: %s", out_dir)
    preview = [{"target": str(r.target), "region_source": str(r.region_source),
                "split": str(r.split), "region_mode": str(r.region_mode),
                "OA_mean": float(r.OA_mean), "MacroF1_mean": float(r.MacroF1_mean)}
               for r in agg.itertuples(index=False)]
    print(json.dumps(preview, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
