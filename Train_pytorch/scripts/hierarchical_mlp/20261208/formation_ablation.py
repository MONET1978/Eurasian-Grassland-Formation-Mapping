#------formation_ablation.py------
#------2026_12_08_Brinley_Hong------
# 父模型（Formation）对照实验脚本
#
# 目的：只训练层次结构中的 Formation 父模型，系统比较不同的损失函数与类别权重方案，
#      回答“优势群系被系统性漏判”是否由 Focal + balanced 双重重加权造成，以及
#      哪一种训练口径能在 OA / Macro-F1 / BalancedAcc 之间取得更合理的平衡。
#
# 与 MLP_4_hierarchy1203_EA.py 的关系：
#   - 数据读取、切分、模型结构、优化器、学习率调度、L2 正则、早停、随机种子设置
#     全部直接复用原脚本中的函数与类，不做任何改动，保证对照实验的可比性；
#   - 新增的唯一变量是“损失口径”：
#       * loss = cce | focal
#       * beta = 类别权重指数，w_c ∝ (1/n_c)^beta，并归一化使 Σ n_c·w_c = n
#                （beta=0 等价于不加权；beta=1 等价于 sklearn balanced 权重）
#       * logit_tau = 推理期先验校正强度，logit_c - tau·log(π_c)
#       * select = 早停/模型选择准则（loss | acc | macro_f1），修正原脚本
#                  “按 val loss 选模型、却按 OA 汇报”的口径错位问题。
#
# 输出（默认 results/<date>_formation_ablation/）：
#   run.log                 运行日志
#   runs.csv                每次 (实验 × 种子) 的完整指标
#   summary.csv             按实验聚合的 mean / std
#   per_class_recall.csv    按实验聚合的各类 recall / precision
#   predictions/<exp>__s<seed>.csv  测试集逐样本预测（便于后续配对检验）
#   confusion_best.csv      最优实验跨种子累计混淆矩阵
#
# 用法示例：
#   python formation_ablation.py --data traindata/EA_CA_traindata1207.csv \
#       --out-dir results/20261208_formation_ablation
#   python formation_ablation.py --only cce_beta0.5,cce_unweighted --seeds 42
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from torch import nn

# ==================== 路径与参考脚本 ====================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[3]          # .../Eurasia_code
REF_PATH = BASE_DIR.parents[0] / "20261203" / "MLP_4_hierarchy1203_EA.py"
DEFAULT_DATA = PROJECT_ROOT / "traindata" / "EA_CA_traindata1207.csv"
DEFAULT_OUT = PROJECT_ROOT / "results" / "20261208_formation_ablation"


def load_reference_module(path: Path):
    """以文件路径方式导入参考脚本，复用其数据加载 / 切分 / 模型 / 种子逻辑。"""
    if not path.exists():
        raise FileNotFoundError(f"未找到参考脚本: {path}")
    spec = importlib.util.spec_from_file_location("mlp4_hierarchy_ref", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


REF = load_reference_module(REF_PATH)


# ==================== 实验定义 ====================
@dataclass
class ExpSpec:
    """单个对照实验的训练口径。"""

    name: str
    loss: str = "cce"                  # cce | focal
    beta: float = 0.0                  # 类别权重指数
    alpha: float = 0.25                # focal alpha
    gamma: float = 2.0                 # focal gamma
    logit_tau: float = 0.0             # 推理期先验校正强度
    hidden_units: tuple[int, ...] = (256, 128, 64, 32)
    dropout: float = 0.3
    l2: float = 1e-3
    select: str = "loss"               # loss | acc | macro_f1


def build_suite() -> dict[str, ExpSpec]:
    """对照实验清单：先固定网络/优化器，只变损失口径。"""
    specs = [
        # 复现原脚本口径：focal + balanced（beta=1），按 val loss 选模型
        ExpSpec("baseline_focal_balanced", loss="focal", beta=1.0),
        # focal 去掉类别权重，检验“双重重加权”本身的影响
        ExpSpec("focal_unweighted", loss="focal", beta=0.0),
        # 纯 CCE，不加权
        ExpSpec("cce_unweighted", loss="cce", beta=0.0),
        # 温和的类别权重
        ExpSpec("cce_beta0.25", loss="cce", beta=0.25),
        ExpSpec("cce_beta0.5", loss="cce", beta=0.5),
        ExpSpec("cce_beta0.75", loss="cce", beta=0.75),
        # 推理期先验校正（训练口径不变，只改决策阈值）
        ExpSpec("cce_beta0.5_logitadj0.5", loss="cce", beta=0.5, logit_tau=0.5),
        ExpSpec("cce_beta0.5_logitadj1.0", loss="cce", beta=0.5, logit_tau=1.0),
        # 模型选择改用 val macro-F1（修正按 loss 选、按 OA 报的口径错位）
        ExpSpec("cce_beta0.5_macrof1", loss="cce", beta=0.5, select="macro_f1"),
        # 容量收缩，检验欠拟合/过拟合方向
        ExpSpec("cce_beta0.5_smallnet", loss="cce", beta=0.5,
                hidden_units=(128, 64, 32), dropout=0.35),
    ]
    return {s.name: s for s in specs}


# ==================== 损失与权重 ====================
def make_class_weights(y_train: np.ndarray, num_classes: int, beta: float) -> np.ndarray:
    """w_c ∝ (1/n_c)^beta，归一化使 Σ n_c·w_c = n。

    beta=0 → 全 1（不加权）；beta=1 → 与 sklearn balanced 完全等价。
    """
    counts = np.bincount(np.asarray(y_train), minlength=num_classes).astype(np.float64)
    weights = np.ones(num_classes, dtype=np.float32)
    present = counts > 0
    if beta > 0 and present.any():
        raw = counts[present] ** (-beta)
        # 归一化到有效样本量：Σ n_c w_c = n
        scale = len(y_train) / float((counts[present] * raw).sum())
        weights[present] = (raw * scale).astype(np.float32)
    return weights


class LossWrapper:
    """统一 focal / cce 的调用形式：输入 logits，输出标量损失。"""

    def __init__(self, spec: ExpSpec, class_weights: np.ndarray, device: torch.device):
        self.kind = spec.loss
        if spec.loss == "focal":
            self.fn = REF.FocalLoss(alpha=spec.alpha, gamma=spec.gamma,
                                    class_weights=class_weights).to(device)
        elif spec.loss == "cce":
            weight = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
            self.fn = nn.CrossEntropyLoss(weight=weight).to(device)
        else:
            raise ValueError(f"未知 loss: {spec.loss}")

    def __call__(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.kind == "focal":
            return self.fn(torch.softmax(logits, dim=-1), target)
        return self.fn(logits, target)


# ==================== 评估 ====================
@torch.no_grad()
def evaluate_split(model: nn.Module, X: np.ndarray, y: np.ndarray, criterion,
                   device: torch.device, batch_size: int = 4096) -> tuple[float, float, float, np.ndarray]:
    """返回 (loss, acc, macro_f1, preds)。"""
    model.eval()
    total_loss, preds = 0.0, np.empty(len(X), dtype=np.int64)
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[start:start + batch_size], dtype=torch.long, device=device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * len(yb)
        preds[start:start + batch_size] = logits.argmax(dim=-1).cpu().numpy()
    return (total_loss / len(X), float(accuracy_score(y, preds)),
            float(f1_score(y, preds, average="macro", zero_division=0)), preds)


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, device: torch.device,
                   batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = np.empty((len(X), model.num_classes), dtype=np.float32)
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.ascontiguousarray(X[start:start + batch_size]),
                             dtype=torch.float32, device=device)
        out[start:start + batch_size] = model(xb).cpu().numpy()
    return out


def test_metrics(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> dict:
    labels = list(range(len(names)))
    return {
        "OA": float(accuracy_score(y_true, y_pred)),
        "MacroF1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                  zero_division=0)),
        "WeightedF1": float(f1_score(y_true, y_pred, labels=labels, average="weighted",
                                     zero_division=0)),
        "BalancedAcc": float(balanced_accuracy_score(y_true, y_pred)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
    }


def per_class_scores(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int],
                     names: list[str]) -> pd.DataFrame:
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0)
    return pd.DataFrame({"label": list(labels),
                         "name": [names[i] for i in labels],
                         "precision": p, "recall": r, "f1": f1, "support": s})


# ==================== 训练 ====================
def train_one(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
              spec: ExpSpec, args, device: torch.device, seed: int,
              logger: logging.Logger) -> tuple[nn.Module, dict]:
    """训练单个 Formation 模型；每轮同时记录 val loss / acc / macro-F1 三个监控量。"""
    REF.set_seed(seed)
    num_classes = int(len(np.unique(np.concatenate([y_tr, y_va]))))
    model = REF.AllianceDNN(X_tr.shape[1], num_classes, spec.hidden_units,
                            spec.dropout).to(device)
    weights = make_class_weights(y_tr, num_classes, spec.beta)
    criterion = LossWrapper(spec, weights, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=args.adam_epsilon)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience)
    l2_params = model.l2_weight_parameters()
    rng = np.random.default_rng(seed)

    # 三种选择准则各保存一份最优状态，训练结束时按 spec.select 取用
    best = {
        "loss": {"value": float("inf"), "epoch": 0, "state": None},
        "acc": {"value": -1.0, "epoch": 0, "state": None},
        "macro_f1": {"value": -1.0, "epoch": 0, "state": None},
    }
    patience_counter, epochs_run = 0, 0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        epoch_loss, epoch_correct = 0.0, 0
        batches = REF.make_batches(len(X_tr), args.batch_size, rng)
        for batch in batches:
            xb = torch.as_tensor(np.ascontiguousarray(X_tr[batch]),
                                 dtype=torch.float32, device=device)
            yb = torch.as_tensor(y_tr[batch], dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            if spec.l2 > 0 and l2_params:
                loss = loss + spec.l2 * sum(w.pow(2).sum() for w in l2_params)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
            epoch_correct += int((logits.argmax(dim=-1) == yb).sum().item())
        train_loss = epoch_loss / len(X_tr)
        train_acc = epoch_correct / len(X_tr)

        val_loss, val_acc, val_mf1, _ = evaluate_split(model, X_va, y_va,
                                                       criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_mf1)
        epochs_run = epoch + 1

        improved = False
        if val_loss < best["loss"]["value"] - 1e-9:
            best["loss"] = {"value": val_loss, "epoch": epochs_run,
                            "state": {k: v.detach().cpu().clone()
                                      for k, v in model.state_dict().items()}}
            improved = True
        if val_acc > best["acc"]["value"] + 1e-9:
            best["acc"] = {"value": val_acc, "epoch": epochs_run,
                           "state": {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()}}
        if val_mf1 > best["macro_f1"]["value"] + 1e-9:
            best["macro_f1"] = {"value": val_mf1, "epoch": epochs_run,
                                "state": {k: v.detach().cpu().clone()
                                          for k, v in model.state_dict().items()}}

        # 早停与调度始终以 val loss 为准，保证不同 select 准则之间训练轨迹一致
        if improved:
            patience_counter = 0
        else:
            patience_counter += 1
        if (epoch + 1) % 25 == 0 or epoch == 0:
            logger.info("    %s ep%3d | train_loss=%.4f acc=%.4f | val_loss=%.4f "
                        "acc=%.4f mf1=%.4f | lr=%.1e", spec.name, epochs_run,
                        train_loss, train_acc, val_loss, val_acc, val_mf1,
                        optimizer.param_groups[0]["lr"])
        if patience_counter >= args.early_stopping_patience:
            break

    chosen = best[spec.select]
    if chosen["state"] is not None:
        model.load_state_dict(chosen["state"])
    info = {"select": spec.select, "selected_epoch": chosen["epoch"],
            "epochs_run": epochs_run,
            "best_val_loss": best["loss"]["value"], "best_val_loss_epoch": best["loss"]["epoch"],
            "best_val_acc": best["acc"]["value"], "best_val_acc_epoch": best["acc"]["epoch"],
            "best_val_macro_f1": best["macro_f1"]["value"],
            "best_val_macro_f1_epoch": best["macro_f1"]["epoch"],
            "train_seconds": time.time() - t0}
    return model, info


# ==================== 主流程 ====================
def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("FormationAblation")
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
    parser = argparse.ArgumentParser(description="Formation 父模型损失口径对照实验")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=str, default="42,43,44",
                        help="训练随机种子列表，逗号分隔")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="固定划分数种子，保证各实验使用同一 train/val/test")
    parser.add_argument("--only", type=str, default=None,
                        help="只运行指定实验（逗号分隔）")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--adam-epsilon", type=float, default=1e-7)
    parser.add_argument("--lr-patience", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=30)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    logger = setup_logging(out_dir)
    device = REF.get_device(args.device)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    suite = build_suite()
    if args.only:
        wanted = [s.strip() for s in args.only.split(",") if s.strip()]
        missing = [w for w in wanted if w not in suite]
        if missing:
            raise KeyError(f"未知实验: {missing}，可选: {list(suite)}")
        suite = {k: suite[k] for k in wanted}

    logger.info("torch=%s | device=%s | seeds=%s | split_seed=%d",
                torch.__version__, device, seeds, args.split_seed)
    logger.info("参考脚本: %s", REF_PATH)

    # ---------- 数据（与原脚本完全一致） ----------
    dataset = REF.load_ea_dataset(Path(args.data), logger=logger)
    logger.info("数据: %d 样本, %d 特征, %d Formation, %d Alliance",
                len(dataset.X), dataset.num_features, dataset.num_formations,
                dataset.num_alliances)

    split_cfg = REF.ExperimentConfig(seed=args.split_seed,
                                     test_size=args.test_size,
                                     val_size=args.val_size, split="stratified")
    split = REF.make_split(dataset.alliance_y, dataset.frame, split_cfg, logger)
    REF.describe_split(split, dataset, logger)

    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]
    scaler = StandardScaler().fit(dataset.X[train_idx])
    X_tr = scaler.transform(dataset.X[train_idx]).astype(np.float32)
    X_va = scaler.transform(dataset.X[val_idx]).astype(np.float32)
    X_te = scaler.transform(dataset.X[test_idx]).astype(np.float32)
    y_tr = dataset.formation_y[train_idx]
    y_va = dataset.formation_y[val_idx]
    y_te = dataset.formation_y[test_idx]
    names = dataset.formation_names
    num_classes = dataset.num_formations
    majority_class = int(np.bincount(y_tr, minlength=num_classes).argmax())

    # 推理期先验校正使用的训练集类先验
    train_prior = np.bincount(y_tr, minlength=num_classes).astype(np.float64)
    train_prior = train_prior / train_prior.sum()
    log_prior = torch.as_tensor(np.log(np.clip(train_prior, 1e-12, None)),
                                dtype=torch.float32, device=device)

    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict] = []
    per_class_rows: list[dict] = []
    per_class_frames: list[pd.DataFrame] = []
    confusions: dict[str, np.ndarray] = {}

    for exp_name, spec in suite.items():
        logger.info("===== 实验 %s | loss=%s beta=%.2f tau=%.2f select=%s =====",
                    exp_name, spec.loss, spec.beta, spec.logit_tau, spec.select)
        for seed in seeds:
            model, info = train_one(X_tr, y_tr, X_va, y_va, spec, args,
                                    device, seed, logger)
            # 测试集：先取 logits，再按需做先验校正
            logits = predict_logits(model, X_te, device)
            if spec.logit_tau > 0:
                logits = logits - spec.logit_tau * log_prior.cpu().numpy()[None, :]
            prob = torch.softmax(torch.as_tensor(logits), dim=-1).numpy()
            y_pred = prob.argmax(axis=1)
            conf = prob.max(axis=1)

            m = test_metrics(y_te, y_pred, names)
            pc = per_class_scores(y_te, y_pred, list(range(num_classes)), names)
            pc.insert(0, "experiment", exp_name)
            pc.insert(1, "seed", seed)
            per_class_frames.append(pc)

            row = {
                "experiment": exp_name, "seed": seed,
                "loss": spec.loss, "beta": spec.beta,
                "alpha": spec.alpha, "gamma": spec.gamma,
                "logit_tau": spec.logit_tau, "select": spec.select,
                "hidden_units": "-".join(map(str, spec.hidden_units)),
                "dropout": spec.dropout, "l2": spec.l2,
                **info, **m,
                "majority_recall": float(pc.loc[pc.label == majority_class, "recall"].iloc[0]),
                "majority_precision": float(pc.loc[pc.label == majority_class, "precision"].iloc[0]),
                "OA_minus_BalAcc": m["OA"] - m["BalancedAcc"],
            }
            run_rows.append(row)

            confusion = confusion_matrix(y_te, y_pred, labels=list(range(num_classes)))
            confusions[exp_name] = confusions.get(exp_name, 0) + confusion

            pd.DataFrame({"Index": dataset.frame["Index"].to_numpy()[test_idx],
                          "y_true": y_te, "y_pred": y_pred,
                          "confidence": conf}).to_csv(
                pred_dir / f"{exp_name}__s{seed}.csv", index=False,
                encoding="utf-8-sig")

            logger.info("  [%s | seed=%d] OA=%.4f MacroF1=%.4f WeightedF1=%.4f "
                        "BalAcc=%.4f Kappa=%.4f | 优势类 recall=%.4f | best_ep=%d "
                        "(%.1fs)", exp_name, seed, m["OA"], m["MacroF1"],
                        m["WeightedF1"], m["BalancedAcc"], m["Kappa"],
                        row["majority_recall"], info["selected_epoch"],
                        info["train_seconds"])

    # ---------- 聚合与保存 ----------
    runs = pd.DataFrame(run_rows)
    runs.to_csv(out_dir / "runs.csv", index=False, encoding="utf-8-sig")

    metric_cols = ["OA", "MacroF1", "WeightedF1", "BalancedAcc", "Kappa",
                   "majority_recall", "majority_precision", "OA_minus_BalAcc",
                   "selected_epoch", "epochs_run"]
    agg = runs.groupby("experiment")[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["loss"] = agg["experiment"].map({k: v.loss for k, v in suite.items()})
    agg["beta"] = agg["experiment"].map({k: v.beta for k, v in suite.items()})
    agg["logit_tau"] = agg["experiment"].map({k: v.logit_tau for k, v in suite.items()})
    agg["select"] = agg["experiment"].map({k: v.select for k, v in suite.items()})
    agg = agg.sort_values("OA_mean", ascending=False)
    agg.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")

    pc_all = pd.concat(per_class_frames, ignore_index=True)
    pc_agg = (pc_all.groupby(["experiment", "label", "name"])[["precision", "recall", "f1"]]
              .agg(["mean", "std"]))
    pc_agg.columns = [f"{a}_{b}" for a, b in pc_agg.columns]
    pc_agg.reset_index().to_csv(out_dir / "per_class_recall.csv", index=False,
                                encoding="utf-8-sig")

    best_exp = agg.iloc[0]["experiment"]
    pd.DataFrame(confusions[best_exp],
                 index=[f"{i}_{n}" for i, n in enumerate(names)],
                 columns=[f"{i}_{n}" for i, n in enumerate(names)]).to_csv(
        out_dir / "confusion_best.csv", encoding="utf-8-sig")

    logger.info("===== 汇总（按 OA 均值降序） =====")
    show_cols = ["experiment", "loss", "beta", "logit_tau", "select",
                 "OA_mean", "OA_std", "MacroF1_mean", "BalancedAcc_mean",
                 "majority_recall_mean", "Kappa_mean"]
    for line in agg[show_cols].to_string(index=False).splitlines():
        logger.info(line)
    logger.info("最优实验: %s", best_exp)
    logger.info("输出目录: %s", out_dir)
    print(json.dumps({"best": best_exp,
                      "OA_mean": float(agg.iloc[0]["OA_mean"]),
                      "MacroF1_mean": float(agg.iloc[0]["MacroF1_mean"])},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
