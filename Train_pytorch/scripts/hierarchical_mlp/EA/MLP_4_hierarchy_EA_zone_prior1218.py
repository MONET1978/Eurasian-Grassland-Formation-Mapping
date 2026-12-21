#------MLP_4_hierarchy_EA_zone_prior1218.py------
#------2026_12_18_Brinley_Hong------
# 欧亚草地 Formation→Alliance 层次分类：分区先验条件化（软先验，非硬分区训练）
#
# 科学动机：
#   部分群系在光谱/环境特征上高度相似，但受地带性地理隔离限制，实际只出现在特定
#   生态区。硬分区训练（各区分开建模）会丢失跨区共享样本；本脚本改为在统一层次
#   ResMLP 中注入 RESOLVE 生态分区的“地理隔离先验”，让模型在需要时使用分区信息，
#   在分区缺失或证据充分时可退回特征判别。
#
# 三种注入方式（--zone-mode）：
#   none  ：best1218 原始 ResMLP（对照）
#   film  ：分区嵌入经 FiLM 调制残差块隐层（gamma/beta 零初始化，训练期 zone dropout）
#   prior ：训练集估计的经验先验 log P(zone | class)，作为可调权重的 logit 偏置
#   both  ：FiLM + 经验先验同时启用
#
# 训练口径与 MLP_4_hierarchy_EA_best1218.py 对齐：
#   ResMLP(256×3, LayerNorm+SiLU, Dropout 0.3)、Focal(alpha=0.25, gamma=2.0)、
#   无类别权重、验证 OA 早停(patience 30)、Adam lr=5e-4/L2=1e-3、软路由；
#   数据 traindata/EA_CA_traindata_deleted1217.csv，分层 7:1:2，seed=42。
#
# 输出：results/<stem>_zone_prior_<时间戳>/
#   含各 mode 的模型、预测、指标、按分区指标，以及各 mode 相对 none 的配对 bootstrap。
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn

# 复用父目录的共享训练核心
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hierarchy_core as core  # noqa: E402
from hierarchy_core import (  # noqa: E402
    PROJECT_ROOT,
    ExperimentConfig,
    make_run_dir,
)

DEFAULT_DATA = PROJECT_ROOT / "traindata" / "EA_CA_traindata_deleted1217.csv"
DEFAULT_ZONE = PROJECT_ROOT / "traindata" / "regional" / "eco_five_site_assignment.csv"
NON_FEATURE_COLUMNS = [
    "Index", "Alliance", "Formation", "num",
    "X", "Y", "x", "y", "lon", "lat", "longitude", "latitude",
    "system:index", ".geo", "FormationCode", "Group", "GroupCode",
    "SubFormation", "SubtypeCode", "Region", "CoordFlag", "Included",
    "LabelN", "NRows", "PixelRows",
]
# RESOLVE 5 分区编号 0-4；未叠置(-1) 映射为未知索引 5
N_ZONES = 5


def dump(p: Path, data) -> None:
    def clean(v):
        if isinstance(v, float) and not np.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    p.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                 encoding="utf-8")


def attach_zone(dataset: core.Dataset, zone_path: Path, n_zones: int) -> np.ndarray:
    """按坐标把 RESOLVE 生态分区映射到样本；-1 记为未知索引 n_zones。"""
    eco = pd.read_csv(zone_path)
    if not {"X", "Y", "zone"}.issubset(eco.columns):
        raise ValueError(f"{zone_path} 需包含 X/Y/zone 列")
    keys = dataset.frame[["X", "Y"]].copy()
    merged = keys.merge(eco[["X", "Y", "zone"]], on=["X", "Y"], how="left",
                        validate="many_to_one")
    if len(merged) != len(keys):
        raise ValueError("分区表存在重复坐标，无法一一对齐")
    if merged["zone"].isna().any():
        n_missing = int(merged["zone"].isna().sum())
        raise ValueError(f"{n_missing} 个样本未能匹配生态分区，请检查坐标与分区表")
    z = merged["zone"].astype(int).to_numpy()
    return np.where(z < 0, n_zones, z).astype(np.int64)


def empirical_zone_prior(zone_idx: np.ndarray, y: np.ndarray, n_classes: int,
                         n_zones: int, alpha: float = 1.0) -> np.ndarray:
    """由训练集估计 log P(zone | class)，返回 [n_zones+1, n_classes] 偏置矩阵。

    - 只统计已知分区（0..n_zones-1），未知分区行保持 0（不施加先验）；
    - alpha 为加性平滑，避免小样本类先验过度集中；
    - 作为 logit 偏置加入模型时，等价于贝叶斯后验中的 log P(zone|class) 项。
    """
    counts = np.zeros((n_classes, n_zones), dtype=np.float64)
    for z in range(n_zones):
        m = zone_idx == z
        if m.any():
            counts[:, z] = np.bincount(y[m], minlength=n_classes)
    totals = counts.sum(axis=1, keepdims=True)
    probs = (counts + alpha) / (totals + alpha * n_zones)
    prior = np.zeros((n_zones + 1, n_classes), dtype=np.float32)
    prior[:n_zones, :] = np.log(probs).T.astype(np.float32)
    return prior


class ZoneConditionedResMLP(nn.Module):
    """带分区先验的 ResMLP：结构与 best1218 的 ResMLP 一致，额外支持 FiLM 与 logit 先验。"""

    def __init__(self, input_dim: int, num_classes: int,
                 hidden_units=(256, 256, 256), dropout: float = 0.3,
                 activation: str = "silu", n_zones: int = N_ZONES,
                 zone_dim: int = 16, use_film: bool = False,
                 zone_prior: np.ndarray | None = None,
                 prior_weight: float = 1.0, zone_dropout: float = 0.2,
                 film_scale: float = 1.0) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_units = tuple(int(u) for u in hidden_units)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.n_zones = int(n_zones)
        self.zone_dim = int(zone_dim)
        self.use_film = bool(use_film)
        self.prior_weight = float(prior_weight)
        self.zone_dropout = float(zone_dropout)
        self.film_scale = float(film_scale)

        width = int(self.hidden_units[0])
        self.inp = nn.Sequential(
            nn.Linear(self.input_dim, width), nn.LayerNorm(width),
            core._make_activation(activation), nn.Dropout(self.dropout))
        self.blocks = nn.ModuleList(
            [core.ResidualBlock(width, self.dropout, activation)
             for _ in range(max(1, len(self.hidden_units)))])
        self.out = nn.Linear(width, self.num_classes)
        for m in (self.inp[0], self.out):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

        if self.use_film:
            # 未知分区也有独立嵌入（索引 n_zones），zone dropout 时回退到该索引
            self.zone_embedding = nn.Embedding(self.n_zones + 1, self.zone_dim)
            nn.init.normal_(self.zone_embedding.weight, mean=0.0, std=0.02)
            self.film = nn.Linear(self.zone_dim, 2 * width)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        if zone_prior is not None:
            self.register_buffer("zone_prior",
                                 torch.as_tensor(zone_prior, dtype=torch.float32))
        else:
            self.register_buffer("zone_prior", None)

    def forward(self, x: torch.Tensor, zone: torch.Tensor | None = None) -> torch.Tensor:
        if zone is None:
            z = torch.full((x.shape[0],), self.n_zones, dtype=torch.long, device=x.device)
        else:
            z = zone.long()
        if self.training and self.zone_dropout > 0:
            drop = torch.rand(z.shape[0], device=z.device) < self.zone_dropout
            z = torch.where(drop, torch.full_like(z, self.n_zones), z)
        h = self.inp(x)
        if self.use_film:
            e = self.zone_embedding(z)
            gamma, beta = self.film(e).chunk(2, dim=-1)
            h = h * (1.0 + self.film_scale * gamma) + self.film_scale * beta
        for block in self.blocks:
            h = block(h)
            if self.use_film:
                gamma, beta = self.film(e).chunk(2, dim=-1)
                h = h * (1.0 + self.film_scale * gamma) + self.film_scale * beta
        logits = self.out(h)
        if self.zone_prior is not None:
            logits = logits + self.prior_weight * self.zone_prior[z]
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor,
                      zone: torch.Tensor | None = None) -> torch.Tensor:
        return torch.softmax(self.forward(x, zone), dim=-1)

    def l2_weight_parameters(self) -> list[nn.Parameter]:
        return [m.weight for m in self.modules() if isinstance(m, nn.Linear)]


def _logits(model: nn.Module, xb: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
    if isinstance(model, ZoneConditionedResMLP):
        return model(xb, zb)
    return model(xb)


@torch.no_grad()
def eval_loss_metrics(model: nn.Module, X: np.ndarray, y: np.ndarray, zone: np.ndarray,
                      criterion, device: torch.device,
                      batch_size: int = 4096) -> tuple[float, float, float]:
    if len(X) == 0:
        return float("nan"), float("nan"), float("nan")
    model.eval()
    total_loss, correct = 0.0, 0
    y_pred = np.empty(len(X), dtype=np.int64)
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        zb = torch.as_tensor(zone[start:start + batch_size], dtype=torch.long, device=device)
        yb = torch.as_tensor(y[start:start + batch_size], dtype=torch.long, device=device)
        logits = _logits(model, xb, zb)
        total_loss += criterion(logits, yb).item() * len(yb)
        pred = logits.argmax(dim=-1)
        y_pred[start:start + len(yb)] = pred.cpu().numpy()
        correct += int((pred == yb).sum().item())
    macro_f1 = float(f1_score(y, y_pred, average="macro", zero_division=0))
    return total_loss / len(X), correct / len(X), macro_f1


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, zone: np.ndarray,
                  device: torch.device, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = np.empty((len(X), model.num_classes), dtype=np.float32)
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        zb = torch.as_tensor(zone[start:start + batch_size], dtype=torch.long, device=device)
        out[start:start + batch_size] = torch.softmax(
            _logits(model, xb, zb), dim=-1).cpu().numpy()
    return out


def train_zone_model(input_dim: int, num_classes: int,
                     X_train: np.ndarray, y_train: np.ndarray, zone_train: np.ndarray,
                     X_val: np.ndarray, y_val: np.ndarray, zone_val: np.ndarray,
                     cfg: ExperimentConfig, device: torch.device,
                     logger, name: str, use_film: bool,
                     zone_prior: np.ndarray | None, prior_weight: float,
                     zone_dropout: float, n_zones: int, zone_dim: int
                     ) -> tuple[nn.Module, dict]:
    """与 hierarchy_core.train_one 同口径，但模型前向可接受分区条件。"""
    core.set_seed(cfg.seed)
    if use_film or zone_prior is not None:
        model: nn.Module = ZoneConditionedResMLP(
            input_dim, num_classes, tuple(cfg.hidden_units), cfg.dropout,
            cfg.activation, n_zones=n_zones, zone_dim=zone_dim,
            use_film=use_film, zone_prior=zone_prior, prior_weight=prior_weight,
            zone_dropout=zone_dropout).to(device)
    else:
        model = core.build_model(cfg, input_dim, num_classes, device)
    class_weights = core.compute_class_weights(
        y_train, num_classes, cfg.class_weight_mode, cfg.class_weight_cap)
    criterion = core.build_criterion(cfg.loss, class_weights, cfg.alpha, cfg.gamma, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 eps=cfg.adam_epsilon)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max" if cfg.monitor == "oa" else "min",
        factor=cfg.lr_factor, patience=cfg.lr_patience)
    l2_params = model.l2_weight_parameters()
    rng = np.random.default_rng(cfg.seed)

    use_val = len(X_val) > 0
    if not use_val:
        logger.warning("%s: 验证集为空，早停/调度退化为训练损失", name)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "val_macro_f1": []}
    use_max = use_val and cfg.monitor in ("oa", "macro_f1")
    best_score = -float("inf") if use_max else float("inf")
    tol = 1e-6 if (use_val and cfg.monitor == "macro_f1") else 1e-9
    best_state, best_epoch, patience_counter, epochs_run = None, 0, 0, 0

    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss, epoch_correct = 0.0, 0
        for batch in core.make_batches(len(X_train), cfg.batch_size, rng):
            xb = torch.as_tensor(np.ascontiguousarray(X_train[batch]),
                                 dtype=torch.float32, device=device)
            yb = torch.as_tensor(y_train[batch], dtype=torch.long, device=device)
            zb = torch.as_tensor(zone_train[batch], dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits = _logits(model, xb, zb)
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
                model, X_val, y_val, zone_val, criterion, device)
            if cfg.monitor == "loss":
                monitor, sched_metric = val_loss, val_loss
            elif cfg.monitor == "oa":
                monitor, sched_metric = val_acc, val_acc
            else:
                monitor, sched_metric = val_macro_f1, val_loss
        else:
            val_loss = val_acc = val_macro_f1 = float("nan")
            monitor = train_acc if cfg.monitor == "oa" else train_loss
            sched_metric = monitor

        scheduler.step(sched_metric)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_macro_f1)
        epochs_run = epoch + 1

        improved = (monitor > best_score + tol) if use_max else (monitor < best_score - 1e-9)
        if improved:
            best_score = monitor
            best_epoch = epochs_run
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 25 == 0 or epoch == 0:
            logger.info("  %s epoch %4d | train_loss=%.5f acc=%.4f | val_loss=%s "
                        "acc=%s f1=%s | monitor=%.4f | lr=%.2e", name, epochs_run,
                        train_loss, train_acc,
                        f"{val_loss:.5f}" if use_val else "NA",
                        f"{val_acc:.4f}" if use_val else "NA",
                        f"{val_macro_f1:.4f}" if use_val else "NA",
                        monitor, optimizer.param_groups[0]["lr"])
        if patience_counter >= cfg.early_stopping_patience:
            logger.info("  %s 早停于第 %d 轮（最佳 %s=%.6f, 最佳轮次 %d）",
                        name, epochs_run, cfg.monitor, best_score, best_epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_monitor"] = best_score
    history["monitor_metric"] = cfg.monitor
    history["epochs_run"] = epochs_run
    return model, history


def save_zone_classifier(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, ZoneConditionedResMLP):
        arch = "zone_resmlp"
    elif isinstance(model, core.ResMLP):
        arch = "resmlp"
    else:
        arch = "mlp"
    conf = {
        "arch": arch,
        "input_dim": model.input_dim,
        "num_classes": model.num_classes,
        "hidden_units": list(model.hidden_units),
        "dropout": model.dropout,
        "activation": getattr(model, "activation", "silu"),
    }
    if arch == "zone_resmlp":
        conf.update({
            "n_zones": model.n_zones,
            "zone_dim": model.zone_dim,
            "use_film": model.use_film,
            "prior_weight": model.prior_weight,
            "zone_dropout": model.zone_dropout,
            "film_scale": model.film_scale,
            "has_zone_prior": model.zone_prior is not None,
        })
    payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "model_config": conf}
    torch.save(payload, path)


def load_zone_classifier(path: Path, device: torch.device) -> nn.Module:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    conf = payload["model_config"]
    arch = conf.get("arch", "resmlp")
    if arch == "zone_resmlp":
        model: nn.Module = ZoneConditionedResMLP(
            int(conf["input_dim"]), int(conf["num_classes"]),
            tuple(conf["hidden_units"]), float(conf["dropout"]),
            str(conf.get("activation", "silu")),
            n_zones=int(conf.get("n_zones", N_ZONES)),
            zone_dim=int(conf.get("zone_dim", 16)),
            use_film=bool(conf.get("use_film", False)),
            zone_prior=(torch.zeros(int(conf.get("n_zones", N_ZONES)) + 1,
                                    int(conf["num_classes"])).numpy()
                        if conf.get("has_zone_prior") else None),
            prior_weight=float(conf.get("prior_weight", 1.0)),
            zone_dropout=float(conf.get("zone_dropout", 0.0)),
            film_scale=float(conf.get("film_scale", 1.0)))
    elif arch == "resmlp":
        model = core.ResMLP(int(conf["input_dim"]), int(conf["num_classes"]),
                            tuple(conf["hidden_units"]), float(conf["dropout"]),
                            str(conf.get("activation", "silu")))
    else:
        model = core.AllianceDNN(int(conf["input_dim"]), int(conf["num_classes"]),
                                 tuple(conf["hidden_units"]), float(conf["dropout"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model


def _ensemble_prob(model_list: list[nn.Module], X: np.ndarray, zone: np.ndarray,
                   device: torch.device) -> np.ndarray:
    return np.mean([predict_proba(m, X, zone, device) for m in model_list],
                   axis=0).astype(np.float32)


def formation_probability(members: list[dict], X: np.ndarray, zone: np.ndarray,
                          device: torch.device) -> np.ndarray:
    return _ensemble_prob([m["formation"] for m in members], X, zone, device)


def child_probability(members: list[dict], f: int, X: np.ndarray, zone: np.ndarray,
                      device: torch.device) -> np.ndarray:
    return _ensemble_prob([m["children"][f] for m in members], X, zone, device)


def route_hard(members: list[dict], spec: core.HierarchySpec, X: np.ndarray,
               zone: np.ndarray, formation_pred: np.ndarray,
               formation_prob: np.ndarray, device: torch.device
               ) -> tuple[np.ndarray, np.ndarray]:
    alliance_pred = np.full(len(X), -1, dtype=np.int64)
    confidence = np.zeros(len(X), dtype=np.float32)
    for f in np.unique(formation_pred):
        f = int(f)
        mask = formation_pred == f
        if f in spec.singletons:
            alliance_pred[mask] = spec.singletons[f]
            confidence[mask] = formation_prob[mask, f]
        else:
            cp = child_probability(members, f, X[mask], zone[mask], device)
            local = cp.argmax(axis=1)
            alliance_pred[mask] = np.asarray(spec.children[f])[local]
            confidence[mask] = formation_prob[mask, f] * cp[np.arange(len(local)), local]
    return alliance_pred, confidence


def soft_scores(members: list[dict], spec: core.HierarchySpec, X: np.ndarray,
                zone: np.ndarray, device: torch.device,
                formation_prob: np.ndarray | None = None) -> np.ndarray:
    p = (formation_probability(members, X, zone, device)
         if formation_prob is None else np.asarray(formation_prob, dtype=np.float64))
    scores = np.zeros((len(p), spec.num_alliances), dtype=np.float64)
    for f in range(spec.num_formations):
        if f in spec.singletons:
            scores[:, spec.singletons[f]] += p[:, f]
        else:
            cols = np.asarray(spec.children[f])
            cp = child_probability(members, f, X, zone, device)
            scores[:, cols] += p[:, f][:, None] * cp.astype(np.float64)
    return scores


def route_soft(members: list[dict], spec: core.HierarchySpec, X: np.ndarray,
               zone: np.ndarray, device: torch.device,
               formation_prob: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if formation_prob is None:
        formation_prob = formation_probability(members, X, zone, device)
    formation_pred = formation_prob.argmax(axis=1).astype(np.int64)
    scores = soft_scores(members, spec, X, zone, device, formation_prob=formation_prob)
    alliance_pred = scores.argmax(axis=1).astype(np.int64)
    denom = scores.sum(axis=1, keepdims=True)
    confidence = (scores.max(axis=1, keepdims=True)
                  / np.clip(denom, 1e-12, None)).ravel().astype(np.float32)
    return formation_pred, alliance_pred, confidence


def route_oracle(members: list[dict], spec: core.HierarchySpec, X: np.ndarray,
                 zone: np.ndarray, formation_true: np.ndarray,
                 device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    alliance_pred = np.full(len(X), -1, dtype=np.int64)
    confidence = np.zeros(len(X), dtype=np.float32)
    for f in np.unique(formation_true):
        f = int(f)
        mask = formation_true == f
        if f in spec.singletons:
            alliance_pred[mask] = spec.singletons[f]
            confidence[mask] = 1.0
        else:
            prob = child_probability(members, f, X[mask], zone[mask], device)
            local = prob.argmax(axis=1)
            alliance_pred[mask] = np.asarray(spec.children[f])[local]
            confidence[mask] = prob[np.arange(len(local)), local]
    return alliance_pred, confidence


def train_hierarchy_mode(dataset: core.Dataset, split: np.ndarray, X_scaled: np.ndarray,
                         zone_idx: np.ndarray, spec: core.HierarchySpec,
                         cfg: ExperimentConfig, device: torch.device, logger,
                         args) -> tuple[list[dict], dict]:
    """按层次结构训练多种子成员；分区条件按 --zone-scope 作用于父/子模型。"""
    seeds = tuple(cfg.seeds) if cfg.seeds else (cfg.seed,)
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]
    scope = args.zone_scope
    film_parent = args.zone_mode in ("film", "both") and scope in ("both", "parent")
    film_child = args.zone_mode in ("film", "both") and scope in ("both", "child")
    prior_parent = args.zone_mode in ("prior", "both") and scope in ("both", "parent")
    prior_child = args.zone_mode in ("prior", "both") and scope in ("both", "child")

    members, all_histories = [], {}
    for si, seed in enumerate(seeds):
        cfg_seed = replace(cfg, seed=int(seed))
        logger.info("===== %s：seed %d（%d/%d）=====", args.zone_mode, seed, si + 1, len(seeds))
        parent_prior = None
        if prior_parent:
            parent_prior = empirical_zone_prior(
                zone_idx[tr], dataset.formation_y[tr], spec.num_formations,
                args.n_zones, args.prior_alpha)
        logger.info("  训练 Formation 父模型……")
        parent_model, phist = train_zone_model(
            dataset.num_features, spec.num_formations,
            X_scaled[tr], dataset.formation_y[tr], zone_idx[tr],
            X_scaled[va], dataset.formation_y[va], zone_idx[va],
            cfg_seed, device, logger, "Formation",
            film_parent, parent_prior, args.prior_weight, args.zone_dropout,
            args.n_zones, args.zone_dim)
        children, histories = {}, {"formation": phist}
        for f, nums in spec.children.items():
            mask_tr = tr[dataset.formation_y[tr] == f]
            local = spec.local_map(f)
            y_tr = local[dataset.alliance_y[mask_tr]]
            if (y_tr < 0).any():
                raise ValueError(f"Formation {f} 训练集出现组外 Alliance")
            mask_va = va[dataset.formation_y[va] == f]
            y_va_all = local[dataset.alliance_y[mask_va]]
            keep = y_va_all >= 0
            if not keep.all():
                logger.warning("  Formation[%d]: %d 个验证样本 Alliance 不在训练子集中，已剔除",
                               f, int((~keep).sum()))
            mask_va, y_va = mask_va[keep], y_va_all[keep]
            child_prior = None
            if prior_child:
                child_prior = empirical_zone_prior(
                    zone_idx[mask_tr], y_tr, len(nums), args.n_zones, args.prior_alpha)
            logger.info("  训练子模型 Formation[%d] %s（%d Alliance, 训练 %d, 验证 %d）",
                        f, spec.formation_names[f], len(nums), len(mask_tr), len(mask_va))
            child_model, chist = train_zone_model(
                dataset.num_features, len(nums),
                X_scaled[mask_tr], y_tr, zone_idx[mask_tr],
                X_scaled[mask_va], y_va, zone_idx[mask_va],
                cfg_seed, device, logger,
                f"Formation[{f}]-{spec.formation_names[f]}",
                film_child, child_prior, args.prior_weight, args.zone_dropout,
                args.n_zones, args.zone_dim)
            children[f] = child_model
            histories[f"formation_{f:02d}"] = chist
        members.append({"formation": parent_model, "children": children})
        for k, v in histories.items():
            all_histories[f"seed_{si}:{k}"] = v
    return members, all_histories


def save_mode_bundle(members: list[dict], out_dir: Path) -> None:
    for si, member in enumerate(members):
        root = out_dir / "models" / "hierarchy" / f"seed_{si}"
        save_zone_classifier(member["formation"], root / "formation_model.pt")
        for f, child in member["children"].items():
            save_zone_classifier(child, root / "children" / f"formation_{f:02d}.pt")


def zone_metric_row(y_true: np.ndarray, y_pred: np.ndarray,
                    labels: list[int]) -> dict:
    active = [k for k in labels if k in set(y_true)]
    return {
        "n": int(len(y_true)),
        "OA": float(np.mean(y_true == y_pred)) if len(y_true) else float("nan"),
        "MacroF1": float(f1_score(y_true, y_pred, labels=active, average="macro",
                                  zero_division=0)) if active else float("nan"),
    }


def paired_bootstrap_delta(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                           labels: list[int], metric: str,
                           n_boot: int = 1000, seed: int = 42) -> dict:
    """pred_a - pred_b 的配对 bootstrap 区间（同一批测试样本重抽样）。"""
    def value(yt, pa, pb):
        if metric == "OA":
            return float(np.mean(yt == pa) - np.mean(yt == pb))
        return float(f1_score(yt, pa, labels=labels, average="macro", zero_division=0)
                     - f1_score(yt, pb, labels=labels, average="macro", zero_division=0))
    rng = np.random.default_rng(seed)
    delta = value(y_true, pred_a, pred_b)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(value(y_true[idx], pred_a[idx], pred_b[idx]))
    lo, hi = np.quantile(vals, [.025, .975])
    return {"delta": delta, "CI95_low": float(lo), "CI95_high": float(hi)}


def evaluate_mode(members: list[dict], spec: core.HierarchySpec, dataset: core.Dataset,
                  split: np.ndarray, X_scaled: np.ndarray, zone_idx: np.ndarray,
                  mode: str, mode_dir: Path, cfg: ExperimentConfig,
                  device: torch.device, logger, reports: list[str]) -> dict:
    mode_dir.mkdir(parents=True, exist_ok=True)
    test_idx = np.where(split == "test")[0]
    X_test = X_scaled[test_idx]
    zone_test = zone_idx[test_idx]
    formation_test = dataset.formation_y[test_idx]
    alliance_test = dataset.alliance_y[test_idx]

    f_prob = formation_probability(members, X_test, zone_test, device)
    formation_pred = f_prob.argmax(axis=1).astype(np.int64)
    alliance_hard, conf_hard = route_hard(
        members, spec, X_test, zone_test, formation_pred, f_prob, device)
    _, alliance_soft, conf_soft = route_soft(
        members, spec, X_test, zone_test, device, formation_prob=f_prob)
    alliance_oracle, conf_oracle = route_oracle(
        members, spec, X_test, zone_test, formation_test, device)

    f_labels = list(range(spec.num_formations))
    a_labels = list(range(spec.num_alliances))
    metrics = {
        "formation": core.evaluate_and_save(
            "formation", formation_test, formation_pred, f_labels,
            spec.formation_names, mode_dir, cfg, reports, logger),
        "alliance_hard": core.evaluate_and_save(
            "alliance_e2e", alliance_test, alliance_hard, a_labels,
            spec.alliance_names, mode_dir, cfg, reports, logger),
        "alliance_soft": core.evaluate_and_save(
            "alliance_soft", alliance_test, alliance_soft, a_labels,
            spec.alliance_names, mode_dir, cfg, reports, logger),
        "alliance_oracle": core.evaluate_and_save(
            "alliance_oracle", alliance_test, alliance_oracle, a_labels,
            spec.alliance_names, mode_dir, cfg, reports, logger),
    }
    dump(mode_dir / "metrics.json", metrics)

    frame = dataset.frame.iloc[test_idx].reset_index(drop=True)
    pred = pd.DataFrame({
        "Index": frame["Index"] if "Index" in frame.columns else np.arange(len(test_idx)),
        "X": frame["X"] if "X" in frame.columns else np.nan,
        "Y": frame["Y"] if "Y" in frame.columns else np.nan,
        "zone": zone_test,
        "formation_true": formation_test,
        "formation_pred": formation_pred,
        "alliance_true": alliance_test,
        "alliance_hard": alliance_hard,
        "alliance_soft": alliance_soft,
        "alliance_oracle": alliance_oracle,
        "confidence_hard": conf_hard,
        "confidence_soft": conf_soft,
        "confidence_oracle": conf_oracle,
    })
    pred.to_csv(mode_dir / "predictions_test.csv", index=False, encoding="utf-8-sig")

    # 按分区评估（MacroF1 在该分区测试集出现的类上平均）
    rows = []
    for z in sorted(np.unique(zone_test)):
        mask = zone_test == z
        y_f = formation_test[mask]
        y_a = alliance_test[mask]
        f_act = [int(k) for k in np.unique(y_f)]
        a_act = [int(k) for k in np.unique(y_a)]
        for level, yt, yp, labels in [
                ("formation", y_f, formation_pred[mask], f_act),
                ("alliance_hard", y_a, alliance_hard[mask], a_act),
                ("alliance_soft", y_a, alliance_soft[mask], a_act),
                ("alliance_oracle", y_a, alliance_oracle[mask], a_act)]:
            rows.append({"zone": int(z), "level": level, **zone_metric_row(yt, yp, labels)})
    pd.DataFrame(rows).to_csv(mode_dir / "per_zone_metrics.csv", index=False,
                              encoding="utf-8-sig")
    return {
        "metrics": metrics,
        "formation_pred": formation_pred,
        "alliance_hard": alliance_hard,
        "alliance_soft": alliance_soft,
        "alliance_oracle": alliance_oracle,
    }


def build_config(args, out_dir: Path) -> ExperimentConfig:
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    return ExperimentConfig(
        data=args.data,
        out_dir=out_dir,
        meta_columns=tuple(NON_FEATURE_COLUMNS),
        expected_features=None,
        task=("Eurasia grassland zone-prior conditioned ResMLP hierarchical classification "
              f"(modes={args.modes})"),
        split=args.split,
        test_size=0.2,
        val_size=0.1,
        model="hierarchy",
        arch="resmlp",
        activation="silu",
        hidden_units=(256, 256, 256),
        dropout=0.3,
        loss="focal",
        alpha=0.25,
        gamma=2.0,
        class_weight_mode="none",
        class_weight_cap=3.0,
        monitor="oa",
        routing="soft",
        seeds=seeds,
        na_policy="median",
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        l2=args.l2,
        seed=args.seed,
        bootstrap=args.bootstrap,
        smoke=args.smoke,
        device=args.device,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="欧亚草地层次分类：RESOLVE 分区先验条件化实验（软先验，非硬分区）")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--zone-file", type=Path, default=DEFAULT_ZONE,
                        help="RESOLVE 5 分区逐点归属表（X/Y/zone）")
    parser.add_argument("--modes", default="none,film,prior,both",
                        help="逗号分隔：none/film/prior/both；none 为基线")
    parser.add_argument("--zone-scope", choices=["both", "parent", "child"], default="both",
                        help="分区先验作用位置：父模型 / 子模型 / 两者")
    parser.add_argument("--zone-dim", type=int, default=16)
    parser.add_argument("--zone-dropout", type=float, default=0.2,
                        help="训练期将分区随机置为未知的概率")
    parser.add_argument("--prior-weight", type=float, default=1.0,
                        help="经验 log P(zone|class) 先验的 logit 权重")
    parser.add_argument("--prior-alpha", type=float, default=1.0,
                        help="经验先验的加性平滑系数")
    parser.add_argument("--n-zones", type=int, default=N_ZONES)
    parser.add_argument("--split", choices=["stratified", "spatial"], default="stratified",
                        help="数据切分：stratified=best1218 分层随机；spatial=0.5° 空间分块")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default="42",
                        help="逗号分隔的多种子；默认单种子 42（快速筛查）")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟测试：3 epoch + 每类最多 12 个样本")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    valid = {"none", "film", "prior", "both"}
    if not set(args.modes).issubset(valid):
        raise SystemExit(f"--modes 只能取 {sorted(valid)}")

    if args.out_dir is None:
        suffix = "smoke" if args.smoke else "zone_prior"
        if args.split != "stratified" and not args.smoke:
            suffix += f"_{args.split}"
        out_dir = make_run_dir(PROJECT_ROOT / "results" /
                               f"{Path(args.data).stem}_hierarchy_{suffix}")
    else:
        out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_config(args, out_dir)
    if args.smoke:
        cfg = replace(cfg, epochs=3, smoke=True)
    logger = core.setup_logging(out_dir)
    device = core.get_device(args.device)
    logger.info("torch=%s | device=%s | modes=%s | seeds=%s | epochs=%d",
                torch.__version__, device, args.modes, cfg.seeds, cfg.epochs)
    logger.info("config=%s", json.dumps(cfg.to_json(), ensure_ascii=False))
    dump(out_dir / "config.json", {
        **cfg.to_json(),
        "zone_file": str(Path(args.zone_file).resolve()),
        "zone_scope": args.zone_scope, "zone_dim": args.zone_dim,
        "zone_dropout": args.zone_dropout, "prior_weight": args.prior_weight,
        "prior_alpha": args.prior_alpha, "modes": args.modes,
    })

    dataset, na_info = core.load_ea_dataset(
        Path(cfg.data), expected_features=cfg.expected_features,
        meta_columns=cfg.meta_columns, na_policy=cfg.na_policy,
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
        dataset = core.subset_dataset(dataset, keep)
        logger.info("[SMOKE] 子采样后: %d 样本", len(dataset.X))

    zone_idx = attach_zone(dataset, Path(args.zone_file), args.n_zones)
    audit = core.audit_dataset(dataset)
    audit["na_handling"] = na_info
    audit["zone_counts"] = {int(k): int(v) for k, v in
                            zip(*np.unique(zone_idx, return_counts=True))}
    dump(out_dir / "data_audit.json", audit)

    split = core.make_split(dataset.alliance_y, dataset.frame, cfg, logger)
    split_info = core.describe_split(split, dataset, logger)
    split_frame = dataset.frame.copy()
    split_frame["split"] = split
    split_frame["zone"] = zone_idx
    split_frame.to_csv(out_dir / "split_assignment.csv", index=False,
                       encoding="utf-8-sig")

    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]
    na_values = core.fit_na_values(dataset.X[train_idx], cfg.na_policy)
    X_filled = core.apply_na_values(dataset.X, na_values)
    if not np.isfinite(X_filled).all():
        raise ValueError("插补后特征矩阵仍存在 NaN/Inf")
    if na_values is not None:
        np.save(out_dir / "na_values.npy", na_values)
    scaler = StandardScaler().fit(X_filled[train_idx])
    joblib.dump(scaler, out_dir / "scaler.joblib")
    X_scaled = scaler.transform(X_filled).astype(np.float32)

    spec = core.build_hierarchy(dataset.mapping, dataset.alliance_names,
                                dataset.formation_names)

    # 分区先验诊断：地理隔离强度、测试覆盖、经验先验矩阵
    train_z = zone_idx[train_idx]
    test_z = zone_idx[test_idx]
    tr_ally = dataset.alliance_y[train_idx]
    zone_sets: dict[int, set[int]] = {}
    for z in range(args.n_zones):
        for c in np.unique(tr_ally[train_z == z]):
            zone_sets.setdefault(int(c), set()).add(z)
    excl_counts = pd.Series([len(v) for v in zone_sets.values()]).value_counts().sort_index()
    # 测试集中真实类在其分区训练样本中出现过的比例
    seen_zone = set(zip(tr_ally[train_z < args.n_zones].tolist(),
                        train_z[train_z < args.n_zones].tolist()))
    test_known = test_z < args.n_zones
    coverage = float(np.mean([
        (int(a), int(z)) in seen_zone
        for a, z in zip(dataset.alliance_y[test_idx][test_known],
                        test_z[test_known])])) if test_known.any() else float("nan")
    parent_prior_diag = empirical_zone_prior(
        train_z, dataset.formation_y[train_idx], spec.num_formations,
        args.n_zones, args.prior_alpha)
    pd.DataFrame(parent_prior_diag[:args.n_zones],
                 columns=spec.formation_names,
                 index=[f"zone_{z}" for z in range(args.n_zones)]).to_csv(
        out_dir / "zone_prior_formation_logp.csv", encoding="utf-8-sig")
    diagnostics = {
        "n_zones": args.n_zones,
        "zone_counts_all": {int(k): int(v) for k, v in
                            zip(*np.unique(zone_idx, return_counts=True))},
        "zone_counts_train": {int(k): int(v) for k, v in
                              zip(*np.unique(zone_idx[train_idx], return_counts=True))},
        "zone_counts_test": {int(k): int(v) for k, v in
                             zip(*np.unique(zone_idx[test_idx], return_counts=True))},
        "alliances_by_n_zones": {int(k): int(v) for k, v in excl_counts.items()},
        "test_alliance_seen_in_same_zone_train": coverage,
        "prior_alpha": args.prior_alpha,
        "prior_weight": args.prior_weight,
    }
    dump(out_dir / "zone_prior_diagnostics.json", diagnostics)
    logger.info("分区诊断: %s", json.dumps(diagnostics, ensure_ascii=False))

    reports: list[str] = []
    all_results: dict[str, dict] = {}
    for mode in args.modes:
        logger.info("########## mode=%s ##########", mode)
        mode_dir = out_dir / f"mode_{mode}"
        members, histories = train_hierarchy_mode(
            dataset, split, X_scaled, zone_idx, spec, cfg, device, logger,
            argparse.Namespace(**vars(args), zone_mode=mode))
        save_mode_bundle(members, mode_dir)
        (mode_dir / "history.json").write_text(
            json.dumps(histories, ensure_ascii=False, indent=2), encoding="utf-8")
        all_results[mode] = evaluate_mode(
            members, spec, dataset, split, X_scaled, zone_idx, mode, mode_dir,
            cfg, device, logger, reports)

    (out_dir / "reports.txt").write_text("".join(reports), encoding="utf-8")

    # 相对基线 none 的配对 bootstrap（同测试样本、同指标口径）
    baseline = "none" if "none" in all_results else args.modes[0]
    comparison_rows = []
    y_f = dataset.formation_y[test_idx]
    y_a = dataset.alliance_y[test_idx]
    f_labels = list(range(spec.num_formations))
    a_labels = list(range(spec.num_alliances))
    base_res = all_results[baseline]
    for mode, res in all_results.items():
        if mode == baseline:
            continue
        for level, yt, pa, pb, labels in [
                ("formation", y_f, res["formation_pred"], base_res["formation_pred"], f_labels),
                ("alliance_hard", y_a, res["alliance_hard"], base_res["alliance_hard"], a_labels),
                ("alliance_soft", y_a, res["alliance_soft"], base_res["alliance_soft"], a_labels),
                ("alliance_oracle", y_a, res["alliance_oracle"], base_res["alliance_oracle"], a_labels)]:
            for metric in ["OA", "MacroF1"]:
                row = {"mode": mode, "baseline": baseline, "level": level, "metric": metric,
                       **paired_bootstrap_delta(yt, pa, pb, labels, metric,
                                                n_boot=max(200, cfg.bootstrap), seed=cfg.seed)}
                comparison_rows.append(row)
    pd.DataFrame(comparison_rows).to_csv(out_dir / "comparison.csv", index=False,
                                         encoding="utf-8-sig")
    dump(out_dir / "comparison.json", comparison_rows)

    summary = {
        "out_dir": str(out_dir),
        "modes": args.modes,
        "baseline": baseline,
        "diagnostics": diagnostics,
        "metrics": {m: r["metrics"] for m, r in all_results.items()},
    }
    dump(out_dir / "summary.json", summary)
    dump(out_dir / "metadata.json", {
        "feature_columns": dataset.feature_columns,
        "formation_names": spec.formation_names,
        "alliance_names": spec.alliance_names,
        "children": {str(k): v for k, v in spec.children.items()},
        "singletons": {str(k): v for k, v in spec.singletons.items()},
        "split": split_info,
        "zone_file": str(Path(args.zone_file).resolve()),
        "n_zones": args.n_zones,
    })
    logger.info("完成: %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
