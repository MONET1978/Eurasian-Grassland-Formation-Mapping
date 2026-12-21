"""统一模型与生态分区模型在同一空间留出上的配对训练。

迁移自 Eurasia_SamplesData/1217_分区训练实验/scripts/train_paired.py。
与原版的差别只在模型入口：原版 import 的两份独立脚本
（MLP_4_hierarchy_QTP1207 / MLP_4_hierarchy1215_EA352）已合并为本目录
上级的 hierarchy_core.py，其余训练口径、筛选、路由与评分逻辑保持一致。
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hierarchical_mlp"))

import hierarchy_core as core  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA = PROJECT_ROOT / "traindata" / "regional"
TABLES = DATA / "tables"
RESULTS = PROJECT_ROOT / "results" / "1217_regional_partition"
LOGGER = logging.getLogger("regional_partition")

# 各数据集的固定训练口径（与 1217 原始运行一致）。
# ea352：原 EA 脚本默认 focal(gamma=1) + 无类别加权 + 训练集内中位数插补，监控验证损失。
# 315：原 QTP R4 口径，普通 CCE + 无类别加权，按验证集 macro-F1 选最优轮次。
ENGINE_KIND = {"merged315": "qtp", "qtp315": "qtp", "ea352": "ea352"}


def dump(p, data):
    def clean(v):
        if isinstance(v, float) and not np.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    p.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def task(d, x, tr, va, cfg, path, name, level, kind):
    path.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    y = d[level].to_numpy()
    labels = np.unique(y[tr])
    va = va[np.isin(y[va], labels)]
    if len(labels) == 1:
        dump(path / "constant.json", {"label": str(labels[0])})
        return (lambda xx: np.repeat(labels[0], len(xx)),
                lambda xx: np.ones((len(xx), 1), dtype=np.float32))
    if not len(va):
        # 原 QTP 分支在没有验证点时不更新首个最优分数，这里改走 EA 的训练损失选轮次路径，
        # 并把损失换成 CCE（与原版 task() 的重建方式一致）。
        if kind == "qtp":
            cfg = core.ExperimentConfig(epochs=cfg.epochs, batch_size=cfg.batch_size,
                                        seed=cfg.seed,
                                        early_stopping_patience=cfg.early_stopping_patience,
                                        loss="cce", class_weight_mode="none")
    model, h = core.train_one(x.shape[1], len(labels), x[tr], np.searchsorted(labels, y[tr]),
                              x[va], np.searchsorted(labels, y[va]), cfg, device, LOGGER, name)
    core.save_classifier(model, path / "model.pt")
    dump(path / "fit.json", {"labels": [str(v) for v in labels], "train": len(tr),
                             "validation": len(va), "engine": kind, "history": h})

    def predict(xx):
        return labels[core.predict_proba(model, xx, device, 16384).argmax(axis=1)]

    def probabilities(xx):
        return core.predict_proba(model, xx, device, 16384)

    return predict, probabilities


def fit_scope(d, raw, scope_tr, scope_va, apply, cfg, folder, minimum, kind):
    tr = scope_tr
    if minimum > 0:
        count = d.num.iloc[tr].value_counts()
        tr = tr[d.num.iloc[tr].isin(count[count.ge(minimum)].index).to_numpy()]
    if len(tr) < 2:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(raw[tr])
    scaler = StandardScaler().fit(imputer.transform(raw[tr]))
    np.savez(folder / "preprocessing.npz",
             median=imputer.statistics_, mean=scaler.mean_, scale=scaler.scale_)
    x = scaler.transform(imputer.transform(raw)).astype(np.float32)
    fp, fp_proba = task(d, x, tr, scope_va, cfg, folder / "formation",
                        str(folder.name) + "/formation", "Formation", kind)
    pred_f = fp(x[apply])
    forms = np.unique(d.Formation.iloc[tr].to_numpy())
    pred_a = np.full(len(apply), -1, dtype=np.int64)
    children = []
    for i, f in enumerate(forms):
        tr_f = tr[d.Formation.iloc[tr].eq(f).to_numpy()]
        va_f = scope_va[d.Formation.iloc[scope_va].eq(f).to_numpy()]
        ap, ap_proba = task(d, x, tr_f, va_f, cfg, folder / f"child_{i:02d}",
                            str(folder.name) + "/" + f, "num", kind)
        child_labels = np.unique(d.num.iloc[tr_f].to_numpy())
        children.append((ap, ap_proba, child_labels))
        mask = pred_f == f
        if mask.any():
            pred_a[mask] = ap(x[apply[mask]])
    assert np.all(pred_a >= 0)
    # 软路由（best1218 推理口径）：P(a) = Σ_f P(f) · P(a|f)，对层次概率严格边缘化，
    # 避免父模型一次硬判决错误直接导致子模型路由错误。
    alliance_labels = np.unique(d.num.iloc[tr].to_numpy())
    soft = np.zeros((len(apply), len(alliance_labels)), dtype=np.float32)
    parent_proba = fp_proba(x[apply])
    for i, (ap, ap_proba, child_labels) in enumerate(children):
        cols = np.searchsorted(alliance_labels, child_labels)
        soft[:, cols] += parent_proba[:, i:i + 1] * ap_proba(x[apply])
    pred_a_soft = alliance_labels[soft.argmax(axis=1)]
    dump(folder / "scope.json", {"train_count": len(tr),
                                 "train_classes": sorted(d.num.iloc[tr].unique().tolist()),
                                 "validation_rows": len(scope_va)})
    return pred_f, pred_a, pred_a_soft


def get_metrics(y, p, labels):
    active = [k for k in labels if k in set(y)]
    return {"n": len(y), "OA": accuracy_score(y, p),
            "MacroF1": f1_score(y, p, labels=active, average="macro", zero_division=0)}


def score(pred, folder):
    metrics = []
    levels = ["Formation", "num"] + (["num_soft"] if "unified_num_soft" in pred.columns else [])

    def truth(level):
        # num_soft 的真值列仍是 num（软路由只改变 Alliance 的推理方式）
        return "num" if level == "num_soft" else level

    for subset, mask in [("all_test", np.ones(len(pred), dtype=bool)),
                         ("common_global_train_classes", pred.class_supported.to_numpy())]:
        t = pred.loc[mask]
        for mode in ["unified", "regional"]:
            for level in levels:
                y = t[truth(level)].to_numpy()
                p = t[f"{mode}_{level}"].to_numpy()
                labels = np.union1d(y, p)
                m = get_metrics(y, p, labels)
                metrics.append({"subset": subset, "model": mode, "level": level, **m})
                if subset != "all_test":
                    continue
                pr, rec, f1, sup = precision_recall_fscore_support(y, p, labels=labels,
                                                                   zero_division=0)
                pd.DataFrame({"label": labels, "UA": pr, "PA": rec, "F1": f1,
                              "support": sup}).to_csv(
                    folder / f"{mode}_{level}_per_class.csv", index=False)
                pd.DataFrame(confusion_matrix(y, p, labels=labels), index=labels,
                             columns=labels).to_csv(folder / f"{mode}_{level}_confusion.csv")
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    report = []
    t = pred.loc[pred.class_supported].reset_index(drop=True)
    groups = list(t.groupby(["col", "row"]).indices.values())
    rng = np.random.default_rng(42)
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
             for _ in range(250)]
    for level in levels:
        y = t[truth(level)].to_numpy()
        u = t[f"unified_{level}"].to_numpy()
        r = t[f"regional_{level}"].to_numpy()
        labels = np.unique(y)
        for metric in ["OA", "MacroF1"]:
            def function(ix):
                if metric == "OA":
                    return float(np.mean(y[ix] == r[ix]) - np.mean(y[ix] == u[ix]))
                return float(f1_score(y[ix], r[ix], labels=labels, average="macro", zero_division=0)
                             - f1_score(y[ix], u[ix], labels=labels, average="macro", zero_division=0))
            values = [function(ix) for ix in draws]
            low, high = np.quantile(values, [.025, .975])
            report.append({"level": level, "metric": metric,
                           "delta": function(np.arange(len(t))),
                           "CI95_low": low, "CI95_high": high,
                           "blocks": len(groups), "n": len(t)})
    pd.DataFrame(report).to_csv(folder / "paired_block_bootstrap.csv", index=False)
    per_zone = []
    for zone, t in pred.groupby("zone"):
        for mode in ["unified", "regional"]:
            for level in levels:
                y = t[truth(level)].to_numpy()
                p = t[f"{mode}_{level}"].to_numpy()
                per_zone.append({"zone": zone, "model": mode, "level": level,
                                 **get_metrics(y, p, np.union1d(y, p))})
    pd.DataFrame(per_zone).to_csv(folder / "per_zone_metrics.csv", index=False)


def build_config(dataset, args):
    base = dict(epochs=args.epochs, batch_size=64, seed=42,
                early_stopping_patience=10, device=args.device)
    cfg = core.ExperimentConfig(**base)
    if args.preset == "best1218":
        # 同步 MLP_4_hierarchy_EA_best1218 的最新模型口径：
        # ResMLP(256×3, LayerNorm+SiLU, Dropout .3) + focal(α=.25, γ=2) + 无类别权重
        # + 验证集 OA 早停(patience 30) + AdamW lr=5e-4 + L2=1e-3；推理为软路由。
        cfg.arch = "resmlp"
        cfg.activation = "silu"
        cfg.hidden_units = (256, 256, 256)
        cfg.dropout = 0.3
        cfg.loss = "focal"
        cfg.alpha = 0.25
        cfg.gamma = 2.0
        cfg.class_weight_mode = "none"
        cfg.monitor = "oa"
        cfg.learning_rate = 5e-4
        cfg.l2 = 1e-3
        cfg.early_stopping_patience = 30
    elif ENGINE_KIND[dataset] == "ea352":
        cfg.gamma = 1.
        cfg.class_weight_mode = "none"
        cfg.na_policy = "median"
    else:
        cfg.loss = "cce"
        cfg.class_weight_mode = "none"
        cfg.monitor = "macro_f1"
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["merged315", "ea352", "qtp315"])
    parser.add_argument("protocol", choices=["block", "east_holdout"])
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--preset", choices=["1217", "best1218"], default="1217",
                        help="1217=原配对口径；best1218=同步最新 ResMLP+focal+OA早停+软路由模型")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--local-minimum", type=int, default=0,
                        help="0 表示复用全域训练类门槛，不额外追加区内门槛")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available in this process")
    kind = ENGINE_KIND[args.dataset] if args.preset == "1217" else "best1218"
    folder = RESULTS / f"{args.tag}_{args.dataset}_{args.protocol}"
    folder.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO,
                        handlers=[logging.FileHandler(folder / "train.log"),
                                  logging.StreamHandler()],
                        format="%(asctime)s %(message)s")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = build_config(args.dataset, args)
    feat = json.loads((TABLES / f"{args.dataset}_features.json").read_text())
    d = pd.read_csv(TABLES / f"{args.dataset}_features.csv.gz",
                    usecols=["Index", *feat], low_memory=False)
    metadata = pd.read_csv(TABLES / f"{args.dataset}_{args.protocol}_assignments.csv")
    d = metadata.merge(d, on="Index", validate="one_to_one")
    raw = d[feat].to_numpy(dtype=np.float32)
    raw[~np.isfinite(raw)] = np.nan
    tr = np.flatnonzero(d.split.eq("train") & d.class_supported)
    va = np.flatnonzero(d.split.eq("val") & d.class_supported)
    te = np.flatnonzero(d.split.eq("test"))
    assert len(tr) and len(va) and len(te)
    assert d.num.iloc[tr].value_counts().min() >= 10
    config = {"args": vars(args), "model": cfg.to_json(), "device": args.device,
              "python": platform.python_version(),
              "versions": {k: version(k) for k in
                           ["torch", "numpy", "pandas", "scikit-learn", "scipy"]},
              "feature_count": len(feat), "train_retained": len(tr),
              "val_retained": len(va), "test_all": len(te)}
    dump(folder / "config.json", config)
    (folder / "features.json").write_text(json.dumps(feat, indent=2))
    uf, ua, ua_soft = fit_scope(d, raw, tr, va, te, cfg, folder / "unified", 0, kind)
    rf, ra, ra_soft = uf.copy(), ua.copy(), ua_soft.copy()
    route = np.full(len(te), "unified_fallback", dtype=object)
    for z in sorted(set(d.zone.iloc[te]) - {-1}):
        chosen = d.zone.iloc[te].eq(z).to_numpy()
        ztr = tr[d.zone.iloc[tr].eq(z).to_numpy()]
        zva = va[d.zone.iloc[va].eq(z).to_numpy()]
        result = fit_scope(d, raw, ztr, zva, te[chosen], cfg, folder / f"region_{z}",
                           args.local_minimum, kind)
        if result is not None:
            rf[chosen], ra[chosen], ra_soft[chosen] = result
            route[chosen] = "regional"
    pred = d.iloc[te][metadata.columns].copy()
    pred["unified_Formation"] = uf
    pred["unified_num"] = ua
    pred["unified_num_soft"] = ua_soft
    pred["regional_Formation"] = rf
    pred["regional_num"] = ra
    pred["regional_num_soft"] = ra_soft
    pred["route"] = route
    pred.to_csv(folder / "predictions.csv", index=False)
    score(pred, folder)
    LOGGER.info("DONE %s test=%d common=%d regional=%d", folder.name, len(te),
                pred.class_supported.sum(), np.sum(route == "regional"))


if __name__ == "__main__":
    main()
