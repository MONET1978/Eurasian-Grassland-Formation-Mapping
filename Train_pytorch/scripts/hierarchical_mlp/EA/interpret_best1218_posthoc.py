#------interpret_best1218_posthoc.py------
#------2026_12_20_Brinley_Hong------
# 对已有 best1218 训练产物做“输出端/后验”解释，不重新训练、不修改模型结构。
#
# 输入：results/EA_CA_traindata_deleted1217_tsfill_hierarchy_best1218_20261218_104049
#   - models/ 下 3 种子层次模型（Formation 父模型 + 各 Formation 子模型）
#   - scaler.joblib / metadata.json / split_assignment.csv
#   - confusion_*.csv / per_class_*.csv / predictions_*.csv / metrics.json
#
# 计算内容（全部为推理/前向-反向，不更新任何权重）：
#   1) 集成模型在测试集上的软路由预测复现（与已保存预测核对一致）；
#   2) Integrated Gradients（IG，逐种子后取平均）→ 单特征、特征组、分 Formation/Alliance 的贡献率；
#   3) 置换重要性（单特征与特征组）→ 与 IG 互相印证，识别“重要/不重要/有害”特征；
#   4) 基于已有混淆矩阵、预测表、置信度做输出端误差结构与可靠性解释。
#
# 用法：
#   python interpret_best1218_posthoc.py \
#     --run-dir results/EA_CA_traindata_deleted1217_tsfill_hierarchy_best1218_20261218_104049
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import base64
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC",
                                   "Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hierarchy_core as core  # noqa: E402
from hierarchy_core import PROJECT_ROOT  # noqa: E402

DEFAULT_RUN = (PROJECT_ROOT / "results" /
               "EA_CA_traindata_deleted1217_tsfill_hierarchy_best1218_20261218_104049")

# 特征分组（按名称前缀/精确名；与数据审计口径一致）
FINE_ORDER = [
    "地形", "年均地温LST", "气候-降水PR", "蒸散AET", "土壤水SOIL",
    "季节地温LST", "EVI", "NDVI", "LAI", "FPAR", "GPP",
    "Sentinel-2光谱", "缺失指示",
]
COARSE_MAP = {
    "地形": "静态生境", "年均地温LST": "静态生境", "气候-降水PR": "静态生境",
    "蒸散AET": "静态生境", "土壤水SOIL": "静态生境",
    "季节地温LST": "季节动态", "EVI": "季节动态", "NDVI": "季节动态",
    "LAI": "季节动态", "FPAR": "季节动态", "GPP": "季节动态",
    "Sentinel-2光谱": "Sentinel-2光谱时序",
    "缺失指示": "缺失指示",
}
COARSE_ORDER = ["静态生境", "季节动态", "Sentinel-2光谱时序", "缺失指示"]
MISS_FLAGS = {"isna_LAI", "isna_FPAR", "isna_GPP", "n_missing_feature", "n_imputed_feature"}


def fine_group(feature: str) -> str:
    if feature in MISS_FLAGS or feature.startswith("isna_") or feature.startswith("n_"):
        return "缺失指示"
    if feature in ("Aspect", "Slope", "DSM"):
        return "地形"
    if feature.startswith("PR"):
        return "气候-降水PR"
    if feature.startswith("aet"):
        return "蒸散AET"
    if feature.startswith("SOIL"):
        return "土壤水SOIL"
    if feature.startswith("LST"):
        # LST2018..LST2022 为年均；LST220101 等为 2022 双周序列
        return "年均地温LST" if len(feature) == 7 and feature[3:].isdigit() else "季节地温LST"
    for prod in ("EVI", "NDVI", "LAI", "FPAR", "GPP"):
        if feature.startswith(prod):
            return prod
    if feature.startswith("SR"):
        return "Sentinel-2光谱"
    return "其他"


def feature_desc(feature: str, group: str) -> str:
    """把编码列名转成可读说明（不臆测未确认的列名含义，仅做格式解码）。"""
    if group == "地形":
        return {"Aspect": "坡向 Aspect", "Slope": "坡度 Slope", "DSM": "高程 DSM"}.get(feature, feature)
    if group == "缺失指示":
        return {"isna_LAI": "LAI 缺失指示", "isna_FPAR": "FPAR 缺失指示",
                "isna_GPP": "GPP 缺失指示", "n_missing_feature": "缺失特征计数",
                "n_imputed_feature": "填补特征计数"}.get(feature, feature)
    if feature.startswith("SR"):
        # SR230101b01 → 2023-01-01 波段 b01
        date, band = feature[2:8], feature[8:]
        return f"Sentinel-2 {date[:2]}-{date[2:4]}-{date[4:6]} {band}"
    for prod in ("EVI", "NDVI", "LAI", "FPAR", "GPP", "LST"):
        if feature.startswith(prod) and feature[len(prod):].isdigit():
            code = feature[len(prod):]
            if len(code) == 6:
                return f"{prod} {code[:2]}-{code[2:4]}-{code[4:6]}"
            return f"{prod}{code}"
    return feature


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ==================== 模型前向与归因 ====================
def seed_scores(member: core.HierarchyModels, x: torch.Tensor,
                spec: core.HierarchySpec, device: torch.device) -> torch.Tensor:
    """单个种子的层次软路由概率 P(a)=Σ_f P(f)P(a|f)。"""
    fp = torch.softmax(member.formation_model(x), dim=-1)
    sc = torch.zeros((x.shape[0], spec.num_alliances), dtype=fp.dtype, device=device)
    for f in range(spec.num_formations):
        if f in spec.singletons:
            sc[:, spec.singletons[f]] = sc[:, spec.singletons[f]] + fp[:, f]
        else:
            cp = torch.softmax(member.child_models[f](x), dim=-1)
            cols = torch.as_tensor(spec.children[f], device=device, dtype=torch.long)
            sc[:, cols] = sc[:, cols] + fp[:, f:f + 1] * cp
    return sc


def integrated_gradients_seed(member: core.HierarchyModels, Xs: np.ndarray,
                              targets: np.ndarray, spec: core.HierarchySpec,
                              device: torch.device, steps: int = 24,
                              batch_size: int = 1024) -> np.ndarray:
    """单种子 IG：基线为标准化空间的训练均值（零向量），目标为指定类别概率。"""
    n, d = Xs.shape
    ig = np.zeros((n, d), dtype=np.float32)
    for s0 in range(0, n, batch_size):
        xb = torch.tensor(Xs[s0:s0 + batch_size], device=device)
        tb = torch.tensor(targets[s0:s0 + batch_size], device=device)
        grad_acc = torch.zeros_like(xb)
        for k in range(steps):
            alpha = (k + 0.5) / steps
            xk = (xb * alpha).detach().requires_grad_(True)
            sc = seed_scores(member, xk, spec, device)
            obj = sc.gather(1, tb[:, None]).sum()
            grad, = torch.autograd.grad(obj, xk)
            grad_acc += grad
        ig[s0:s0 + batch_size] = (xb * (grad_acc / steps)).detach().cpu().numpy()
    return ig


def ensemble_scores_np(Xs: np.ndarray, predictor: core.HierarchyPredictor,
                       device: torch.device) -> np.ndarray:
    with torch.no_grad():
        return core.soft_scores(predictor.models, predictor.spec, Xs, device)


def savefig(fig, path: Path) -> str:
    """保存图片并返回 base64（用于自包含 HTML 报告）。"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    data = buf.getvalue()
    path.write_bytes(data)
    return base64.b64encode(data).decode("ascii")


def plot_hbar(df: pd.DataFrame, label_col: str, value_col: str, path: Path,
              title: str, xlabel: str, colors=None, top: int | None = None) -> str:
    d = df if top is None else df.head(top)
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.32 * len(d) + 1.2)))
    y = np.arange(len(d))[::-1]
    vals = d[value_col].to_numpy()
    bar_colors = None if colors is None else [colors.get(v, "#888888") for v in d["_color_key"]]
    ax.barh(y, vals, color=bar_colors, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(d[label_col].astype(str), fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.3g}", va="center", fontsize=7)
    fig.tight_layout()
    return savefig(fig, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="best1218 后验解释（不重新训练）")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None,
                        help="训练表路径；缺省读取 run 目录 config.json 中的 data")
    parser.add_argument("--ig-steps", type=int, default=24)
    parser.add_argument("--perm-samples", type=int, default=0,
                        help="置换重要性使用的测试样本数；0 表示全部测试样本")
    parser.add_argument("--perm-seed", type=int, default=2026)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit(f"run 目录不存在: {run_dir}")
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    data_path = Path(args.data) if args.data else (PROJECT_ROOT / cfg["data"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (
        run_dir.parent / f"{run_dir.name}_posthoc_interpret_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else core.get_device()
    log(f"run={run_dir.name} | data={data_path.name} | device={device} | out={out_dir}")

    # ---------- 1. 加载模型与数据 ----------
    predictor = core.HierarchyPredictor.load(run_dir, device=device)
    spec = predictor.spec
    feature_columns = list(predictor.feature_columns)
    d = len(feature_columns)
    assert d == meta["num_features"], (d, meta["num_features"])

    split_df = pd.read_csv(run_dir / "split_assignment.csv", encoding="utf-8-sig")
    test_rows = split_df[split_df["split"] == "test"].reset_index(drop=True)
    n_test = len(test_rows)

    df = pd.read_csv(data_path, usecols=["Index"] + feature_columns + ["Alliance", "Formation", "num"],
                     encoding="utf-8-sig")
    df = df.set_index("Index")
    X_raw = df.loc[test_rows["Index"].to_numpy(), feature_columns].to_numpy(np.float32)
    Xs = predictor.scaler.transform(core.apply_na_values(X_raw, predictor.na_values)).astype(np.float32)

    saved_soft = pd.read_csv(run_dir / "predictions_hierarchy_soft_test.csv", encoding="utf-8-sig")
    assert len(saved_soft) == n_test and np.array_equal(
        saved_soft["Index"].to_numpy(), test_rows["Index"].to_numpy())
    y_true = saved_soft["alliance_true"].to_numpy(np.int64)
    y_pred_saved = saved_soft["alliance_pred_soft"].to_numpy(np.int64)
    conf_saved = saved_soft["confidence_soft"].to_numpy(np.float64)

    # 复现软路由预测，校验与已保存结果一致
    base_scores = ensemble_scores_np(Xs, predictor, device)
    y_pred = base_scores.argmax(axis=1).astype(np.int64)
    match = float((y_pred == y_pred_saved).mean())
    assert match > 0.999, f"软路由复现与保存预测不一致: match={match}"
    oa_soft = float((y_pred == y_true).mean())
    mean_true_prob = float(base_scores[np.arange(n_test), y_true].mean())
    log(f"测试集 n={n_test} | 软路由复现一致率={match:.4f} | OA_soft={oa_soft:.4f}")

    formation_prob = core.formation_probability(predictor.models, Xs, device)
    formation_pred = formation_prob.argmax(axis=1).astype(np.int64)
    formation_true = test_rows["Formation_id"].to_numpy(np.int64)
    formation_oa = float((formation_pred == formation_true).mean())

    # 特征分组
    groups_fine = np.array([fine_group(c) for c in feature_columns])
    groups_coarse = np.array([COARSE_MAP[g] for g in groups_fine])
    for g in FINE_ORDER:
        assert (groups_fine == g).any(), f"特征组 {g} 为空，请检查分组规则"
    desc = np.array([feature_desc(c, g) for c, g in zip(feature_columns, groups_fine)])

    # ---------- 2. Integrated Gradients（逐种子） ----------
    log(f"计算 Integrated Gradients（steps={args.ig_steps}，目标=集成软路由预测类）……")
    t0 = time.time()
    members = predictor.models.members if isinstance(predictor.models, core.HierarchyEnsemble) \
        else [predictor.models]
    ig_seed = np.zeros((len(members), n_test, d), dtype=np.float32)
    for mi, member in enumerate(members):
        ig_seed[mi] = integrated_gradients_seed(
            member, Xs, y_pred, spec, device, steps=args.ig_steps)
        log(f"  seed {mi} 完成 ({time.time() - t0:.1f}s)")
    ig = ig_seed.mean(axis=0)
    abs_ig = np.abs(ig)
    mean_abs = abs_ig.mean(axis=0)              # (d,)
    mean_signed = ig.mean(axis=0)               # (d,)
    total_abs = float(mean_abs.sum())

    # 多种子排序稳定性
    seed_rank = np.array([
        pd.Series(ig_seed[mi].__abs__().mean(axis=0)).rank(pct=True).to_numpy()
        for mi in range(len(members))
    ])
    seed_corr = []
    for a in range(len(members)):
        for b in range(a + 1, len(members)):
            seed_corr.append(float(pd.Series(seed_rank[a]).corr(pd.Series(seed_rank[b]))))
    log(f"  IG 完成 ({time.time() - t0:.1f}s) | 种子间特征排序相关={np.round(seed_corr, 3)}")

    # 分 Formation 的 IG 组贡献
    form_rows = []
    form_feat_rows = []
    for f in range(spec.num_formations):
        m = formation_true == f
        if m.sum() == 0:
            continue
        fa = abs_ig[m].mean(axis=0)
        ftot = float(fa.sum())
        row = {"formation_id": f, "formation": spec.formation_names[f], "support": int(m.sum())}
        for g in FINE_ORDER:
            row[g] = float(fa[groups_fine == g].sum() / max(ftot, 1e-12) * 100)
        form_rows.append(row)
        order = np.argsort(fa)[::-1][:15]
        for rank, j in enumerate(order, start=1):
            form_feat_rows.append({
                "formation_id": f, "formation": spec.formation_names[f], "support": int(m.sum()),
                "rank": rank, "feature": feature_columns[j], "desc": desc[j],
                "group": groups_fine[j], "mean_abs_ig": float(fa[j]),
                "within_formation_share_pct": float(fa[j] / max(ftot, 1e-12) * 100),
            })
    form_group_df = pd.DataFrame(form_rows)
    form_feat_df = pd.DataFrame(form_feat_rows)
    form_group_df.to_csv(out_dir / "formation_group_importance.csv", index=False,
                         encoding="utf-8-sig")
    form_feat_df.to_csv(out_dir / "per_formation_feature_importance.csv", index=False,
                        encoding="utf-8-sig")

    # 分 Alliance 的 IG 顶层特征（测试集 support>=10 的类）
    alli_rows = []
    per_class_soft = pd.read_csv(run_dir / "per_class_hierarchy_alliance_soft.csv", encoding="utf-8-sig")
    f1_map = dict(zip(per_class_soft["label"].astype(int), per_class_soft["f1"]))
    support_map = dict(zip(per_class_soft["label"].astype(int), per_class_soft["support"]))
    for c in range(spec.num_alliances):
        m = y_true == c
        if m.sum() < 10:
            continue
        ca = abs_ig[m].mean(axis=0)
        ctot = float(ca.sum())
        order = np.argsort(ca)[::-1][:10]
        for rank, j in enumerate(order, start=1):
            alli_rows.append({
                "alliance_id": c, "alliance": spec.alliance_names[c],
                "support": int(m.sum()), "f1": float(f1_map.get(c, np.nan)),
                "rank": rank, "feature": feature_columns[j], "desc": desc[j],
                "group": groups_fine[j], "mean_abs_ig": float(ca[j]),
                "within_alliance_share_pct": float(ca[j] / max(ctot, 1e-12) * 100),
            })
    alli_df = pd.DataFrame(alli_rows)
    alli_df.to_csv(out_dir / "per_alliance_feature_importance.csv", index=False,
                   encoding="utf-8-sig")

    # ---------- 3. 置换重要性（单特征 + 特征组） ----------
    perm_n = n_test if args.perm_samples <= 0 else min(args.perm_samples, n_test)
    if perm_n < n_test:
        rng_sub = np.random.RandomState(args.perm_seed)
        sub_idx = np.sort(rng_sub.choice(n_test, perm_n, replace=False))
    else:
        sub_idx = np.arange(n_test)
    Xp = Xs[sub_idx]
    yt = y_true[sub_idx]
    base_perm = base_scores[sub_idx]
    oa_base = float((base_perm.argmax(axis=1) == yt).mean())
    pt_base = float(base_perm[np.arange(len(yt)), yt].mean())
    log(f"计算置换重要性（n={len(yt)}，{d} 个单特征 + {len(FINE_ORDER)} 组）……")
    t0 = time.time()
    perm_d_oa = np.zeros(d, dtype=np.float64)
    perm_d_pt = np.zeros(d, dtype=np.float64)
    rng = np.random.RandomState(args.perm_seed)
    for j in range(d):
        perm = rng.permutation(len(yt))
        Xtmp = Xp.copy()
        Xtmp[:, j] = Xtmp[perm, j]
        s = ensemble_scores_np(Xtmp, predictor, device)
        perm_d_oa[j] = oa_base - float((s.argmax(axis=1) == yt).mean())
        perm_d_pt[j] = pt_base - float(s[np.arange(len(yt)), yt].mean())
        if (j + 1) % 40 == 0:
            log(f"  单特征置换 {j + 1}/{d} ({time.time() - t0:.1f}s)")
    log(f"  单特征置换完成 ({time.time() - t0:.1f}s)")

    group_perm_rows = []
    rng_g = np.random.RandomState(args.perm_seed + 1)
    for g in FINE_ORDER:
        cols = np.where(groups_fine == g)[0]
        perm = rng_g.permutation(len(yt))
        Xtmp = Xp.copy()
        Xtmp[:, cols] = Xtmp[perm][:, cols]   # 整组联合置换，保留组内相关性
        s = ensemble_scores_np(Xtmp, predictor, device)
        group_perm_rows.append({
            "fine_group": g, "coarse_group": COARSE_MAP[g], "n_features": int(len(cols)),
            "perm_delta_oa": oa_base - float((s.argmax(axis=1) == yt).mean()),
            "perm_delta_trueprob": pt_base - float(s[np.arange(len(yt)), yt].mean()),
        })
    coarse_perm_rows = []
    for g in COARSE_ORDER:
        cols = np.where(groups_coarse == g)[0]
        perm = rng_g.permutation(len(yt))
        Xtmp = Xp.copy()
        Xtmp[:, cols] = Xtmp[perm][:, cols]
        s = ensemble_scores_np(Xtmp, predictor, device)
        coarse_perm_rows.append({
            "coarse_group": g, "n_features": int(len(cols)),
            "perm_delta_oa": oa_base - float((s.argmax(axis=1) == yt).mean()),
            "perm_delta_trueprob": pt_base - float(s[np.arange(len(yt)), yt].mean()),
        })
    group_perm_df = pd.DataFrame(group_perm_rows)
    coarse_perm_df = pd.DataFrame(coarse_perm_rows)

    # ---------- 4. 汇总表 ----------
    imp = pd.DataFrame({
        "feature": feature_columns,
        "desc": desc,
        "fine_group": groups_fine,
        "coarse_group": groups_coarse,
        "mean_abs_ig": mean_abs,
        "mean_signed_ig": mean_signed,
        "ig_share_pct": mean_abs / max(total_abs, 1e-12) * 100,
        "perm_delta_oa": perm_d_oa,
        "perm_delta_trueprob": perm_d_pt,
    })
    imp["ig_rank"] = imp["mean_abs_ig"].rank(ascending=False, method="min").astype(int)
    imp["perm_rank"] = imp["perm_delta_trueprob"].rank(ascending=False, method="min").astype(int)
    imp = imp.sort_values("mean_abs_ig", ascending=False).reset_index(drop=True)
    imp.to_csv(out_dir / "feature_importance_global.csv", index=False, encoding="utf-8-sig")

    # 特征组表
    gsum = []
    for g in FINE_ORDER:
        m = groups_fine == g
        gr = group_perm_df.set_index("fine_group").loc[g]
        gsum.append({
            "fine_group": g, "coarse_group": COARSE_MAP[g], "n_features": int(m.sum()),
            "ig_share_pct": float(mean_abs[m].sum() / max(total_abs, 1e-12) * 100),
            "ig_share_per_feature_pct": float(mean_abs[m].sum() / max(total_abs, 1e-12) * 100 / m.sum()),
            "perm_delta_oa": float(gr["perm_delta_oa"]),
            "perm_delta_trueprob": float(gr["perm_delta_trueprob"]),
        })
    group_df = pd.DataFrame(gsum).sort_values("ig_share_pct", ascending=False).reset_index(drop=True)
    group_df.to_csv(out_dir / "group_importance.csv", index=False, encoding="utf-8-sig")
    coarse_perm_df.to_csv(out_dir / "coarse_group_importance.csv", index=False, encoding="utf-8-sig")

    # 单特征 IG 与置换排序一致性
    both_rank_corr = float(pd.Series(imp["mean_abs_ig"]).corr(pd.Series(imp["perm_delta_trueprob"]),
                                                             method="spearman"))
    log(f"IG 与置换重要性特征排序 Spearman 相关={both_rank_corr:.3f}")

    # ---------- 5. 输出端误差结构（混淆矩阵 / 预测表 / 置信度） ----------
    cm_path = run_dir / "confusion_hierarchy_alliance_soft.csv"
    cm_df = pd.read_csv(cm_path, index_col=0, encoding="utf-8-sig")
    cm_labels = [int(c.split("_", 1)[0]) for c in cm_df.columns]
    cm = cm_df.to_numpy(np.int64)
    name_by_id = dict(zip(cm_labels, [c.split("_", 1)[1] for c in cm_df.columns]))
    id_pos = {lab: i for i, lab in enumerate(cm_labels)}

    pair_rows = []
    for i, ti in enumerate(cm_labels):
        for j, pj in enumerate(cm_labels):
            if i != j and cm[i, j] > 0:
                pair_rows.append({
                    "true_id": ti, "true_name": name_by_id[ti],
                    "pred_id": pj, "pred_name": name_by_id[pj],
                    "count": int(cm[i, j]),
                    "true_support": int(cm[i].sum()),
                    "share_of_true_pct": float(cm[i, j] / max(cm[i].sum(), 1) * 100),
                })
    pairs_df = pd.DataFrame(pair_rows).sort_values("count", ascending=False).reset_index(drop=True)
    pairs_df.to_csv(out_dir / "confusion_alliance_directed_pairs.csv", index=False,
                    encoding="utf-8-sig")

    # 对称混淆对（无序对），区分群系内/跨群系
    alliance_to_formation = {}
    for f, nums in spec.children.items():
        for n in nums:
            alliance_to_formation[int(n)] = int(f)
    for f, n in spec.singletons.items():
        alliance_to_formation[int(n)] = int(f)
    sym = {}
    for r in pair_rows:
        a, b = r["true_id"], r["pred_id"]
        key = (min(a, b), max(a, b))
        sym.setdefault(key, {"a_id": key[0], "b_id": key[1],
                             "a_name": name_by_id[key[0]], "b_name": name_by_id[key[1]],
                             "count_ab": 0, "count_ba": 0})
        if a == key[0]:
            sym[key]["count_ab"] += r["count"]
        else:
            sym[key]["count_ba"] += r["count"]
    sym_rows = []
    for v in sym.values():
        same_f = alliance_to_formation.get(v["a_id"]) == alliance_to_formation.get(v["b_id"])
        v["total"] = v["count_ab"] + v["count_ba"]
        v["same_formation"] = bool(same_f)
        v["formation_a"] = spec.formation_names[alliance_to_formation[v["a_id"]]]
        v["formation_b"] = spec.formation_names[alliance_to_formation[v["b_id"]]]
        sym_rows.append(v)
    sym_df = pd.DataFrame(sym_rows).sort_values("total", ascending=False).reset_index(drop=True)
    sym_df.to_csv(out_dir / "confusion_alliance_symmetric_pairs.csv", index=False,
                  encoding="utf-8-sig")

    # 群系层级混淆矩阵（归一化）
    conf_f = pd.read_csv(run_dir / "confusion_hierarchy_formation.csv", index_col=0,
                         encoding="utf-8-sig")
    f_labels = [int(c.split("_", 1)[0]) for c in conf_f.columns]
    f_names = [c.split("_", 1)[1] for c in conf_f.columns]
    cf = conf_f.to_numpy(np.int64)
    cf_norm = cf / np.clip(cf.sum(axis=1, keepdims=True), 1, None)
    pd.DataFrame(cf_norm, index=f_names, columns=f_names).to_csv(
        out_dir / "confusion_formation_normalized.csv", encoding="utf-8-sig")

    # 误差分解（硬路由 + 软路由）
    hard = pd.read_csv(run_dir / "predictions_hierarchy_test.csv", encoding="utf-8-sig")
    assert len(hard) == n_test
    hard_correct = (hard["alliance_pred"].to_numpy() == y_true)
    hard_f_wrong = (hard["formation_pred"].to_numpy() != hard["formation_true"].to_numpy())
    hard_err = ~hard_correct
    soft_err = y_pred != y_true
    soft_f_wrong = formation_pred != formation_true
    err_decomp = {
        "n_test": int(n_test),
        "hard": {
            "alliance_oa": float(hard_correct.mean()),
            "formation_oa": float((~hard_f_wrong).mean()),
            "total_alliance_errors": int(hard_err.sum()),
            "errors_from_wrong_formation": int((hard_err & hard_f_wrong).sum()),
            "errors_within_correct_formation": int((hard_err & ~hard_f_wrong).sum()),
            "share_errors_from_wrong_formation_pct": float((hard_err & hard_f_wrong).sum() / max(hard_err.sum(), 1) * 100),
            "share_errors_within_correct_formation_pct": float((hard_err & ~hard_f_wrong).sum() / max(hard_err.sum(), 1) * 100),
        },
        "soft": {
            "alliance_oa": oa_soft,
            "formation_oa": formation_oa,
            "total_alliance_errors": int(soft_err.sum()),
            "errors_from_wrong_formation": int((soft_err & soft_f_wrong).sum()),
            "errors_within_correct_formation": int((soft_err & ~soft_f_wrong).sum()),
            "share_errors_from_wrong_formation_pct": float((soft_err & soft_f_wrong).sum() / max(soft_err.sum(), 1) * 100),
            "share_errors_within_correct_formation_pct": float((soft_err & ~soft_f_wrong).sum() / max(soft_err.sum(), 1) * 100),
        },
        "oracle_oa": float(metrics["hierarchy"]["alliance_oracle"]["OA"]),
        "oracle_within_formation_error_pct": float((1 - metrics["hierarchy"]["alliance_oracle"]["OA"]) * 100),
        "formation_error_pct": float((1 - formation_oa) * 100),
    }
    (out_dir / "error_decomposition.json").write_text(
        json.dumps(err_decomp, ensure_ascii=False, indent=2), encoding="utf-8")

    # 置信度—准确率分箱
    correct_soft = (y_pred == y_true).astype(int)
    bins = np.quantile(conf_saved, np.linspace(0, 1, 11))
    bins[0] -= 1e-9
    bins[-1] += 1e-9
    bin_id = np.clip(np.digitize(conf_saved, bins[1:-1]), 0, 9)
    conf_rows = []
    for b in range(10):
        m = bin_id == b
        if m.sum() == 0:
            continue
        conf_rows.append({
            "bin": b + 1, "n": int(m.sum()),
            "conf_low": float(conf_saved[m].min()), "conf_high": float(conf_saved[m].max()),
            "mean_conf": float(conf_saved[m].mean()), "accuracy": float(correct_soft[m].mean()),
            "calibration_gap": float(conf_saved[m].mean() - correct_soft[m].mean()),
        })
    conf_bins_df = pd.DataFrame(conf_rows)
    conf_bins_df.to_csv(out_dir / "confidence_bins.csv", index=False, encoding="utf-8-sig")

    # 分群系指标（来自已有 per_class 文件）
    per_class_form = pd.read_csv(run_dir / "per_class_hierarchy_formation.csv", encoding="utf-8-sig")
    per_class_form.to_csv(out_dir / "per_class_formation.csv", index=False, encoding="utf-8-sig")

    # ---------- 6. 图表 ----------
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    group_colors = {g: plt.get_cmap("tab20")(i % 20) for i, g in enumerate(FINE_ORDER)}

    coarse_ig = (group_df.groupby("coarse_group")["ig_share_pct"].sum()
                 .reindex(COARSE_ORDER).reset_index())
    coarse_ig["_color_key"] = coarse_ig["coarse_group"]
    coarse_colors = {"静态生境": "#4C72B0", "季节动态": "#DD8452",
                     "Sentinel-2光谱时序": "#55A868", "缺失指示": "#8172B3"}
    img_coarse = plot_hbar(coarse_ig, "coarse_group", "ig_share_pct",
                           fig_dir / "coarse_modality_share.png",
                           "粗粒度模态的预测贡献率（IG 绝对贡献占比）",
                           "贡献占比 (%)", colors=coarse_colors)

    gd_plot = group_df.copy()
    gd_plot["_color_key"] = gd_plot["fine_group"]
    img_group = plot_hbar(gd_plot, "fine_group", "ig_share_pct",
                          fig_dir / "fine_group_share.png",
                          "细粒度特征组的预测贡献率（IG 绝对贡献占比）",
                          "贡献占比 (%)", colors=group_colors)

    gp_plot = group_df.sort_values("perm_delta_oa", ascending=False).copy()
    gp_plot["_color_key"] = gp_plot["fine_group"]
    img_group_perm = plot_hbar(gp_plot, "fine_group", "perm_delta_oa",
                               fig_dir / "fine_group_perm_delta_oa.png",
                               "特征组置换重要性（整组置换后的 OA 下降）",
                               "ΔOA", colors=group_colors)

    top_feat = imp.head(25).copy()
    top_feat["label"] = top_feat["desc"]
    top_feat["_color_key"] = top_feat["fine_group"]
    img_top_feat = plot_hbar(top_feat, "label", "ig_share_pct",
                             fig_dir / "top25_feature_share.png",
                             "Top 25 单特征预测贡献率（IG）",
                             "贡献占比 (%)", colors=group_colors)

    top_perm = imp.sort_values("perm_delta_trueprob", ascending=False).head(25).copy()
    top_perm["label"] = top_perm["desc"]
    top_perm["_color_key"] = top_perm["fine_group"]
    img_top_perm = plot_hbar(top_perm, "label", "perm_delta_trueprob",
                             fig_dir / "top25_feature_perm.png",
                             "Top 25 单特征置换重要性（置换后真实类概率下降）",
                             "ΔP(true class)", colors=group_colors)

    # 分 Formation 的组贡献热图
    heat = form_group_df.set_index("formation")[FINE_ORDER].to_numpy()
    fig, ax = plt.subplots(figsize=(11, 0.65 * len(form_group_df) + 1.8))
    im = ax.imshow(heat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(1.0, heat.max()))
    ax.set_xticks(np.arange(len(FINE_ORDER)))
    ax.set_xticklabels(FINE_ORDER, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(form_group_df)))
    ax.set_yticklabels([f"{r.formation} (n={r.support})" for r in form_group_df.itertuples()],
                       fontsize=8)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            if heat[i, j] >= 0.8:
                ax.text(j, i, f"{heat[i, j]:.0f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="组贡献占比 (%)")
    ax.set_title("不同 Formation 的特征组贡献结构（IG 占比，%）")
    fig.tight_layout()
    img_heat = savefig(fig, fig_dir / "formation_group_heatmap.png")

    # 置信度—准确率曲线
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", color="#999999", label="理想校准")
    ax.plot(conf_bins_df["mean_conf"], conf_bins_df["accuracy"], marker="o",
            color="#4C72B0", label="测试集分箱")
    ax.set_xlabel("预测置信度（软路由概率归一化）")
    ax.set_ylabel("实际准确率")
    ax.set_title("输出端置信度—准确率校准")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    img_conf = savefig(fig, fig_dir / "confidence_calibration.png")

    # 顶层混淆对
    top_sym = sym_df.head(15).copy()
    top_sym["label"] = [
        (f"{a} ↔ {b}"[:30] + "…") if len(f"{a} ↔ {b}") > 30 else f"{a} ↔ {b}"
        for a, b in zip(top_sym["a_name"], top_sym["b_name"])]
    top_sym["_color_key"] = "x"
    img_confpairs = plot_hbar(top_sym, "label", "total",
                              fig_dir / "top_confused_pairs.png",
                              "Top 15 对称混淆 Alliance 对（双向合计样本数）",
                              "混淆样本数", colors={"x": "#C44E52"})

    # ---------- 7. 摘要与 HTML 报告 ----------
    top20_share = float(imp.head(20)["ig_share_pct"].sum())
    top50_share = float(imp.head(50)["ig_share_pct"].sum())
    negligible = imp[imp["ig_share_pct"] < 0.05]
    neg_perm = imp[imp["perm_delta_oa"] < 0].sort_values("perm_delta_oa")

    summary = {
        "run_dir": str(run_dir),
        "data": str(data_path),
        "n_test": int(n_test),
        "n_features": int(d),
        "soft_routing_reproduce_match": match,
        "oa_soft": oa_soft,
        "formation_oa": formation_oa,
        "oracle_oa": err_decomp["oracle_oa"],
        "ig_vs_permutation_spearman": both_rank_corr,
        "ig_seed_rank_corr": seed_corr,
        "top20_feature_ig_share_pct": top20_share,
        "top50_feature_ig_share_pct": top50_share,
        "n_features_ig_share_below_0.05pct": int(len(negligible)),
        "n_features_negative_perm_delta_oa": int(len(neg_perm)),
        "coarse_group_ig_share_pct": {
            r.coarse_group: float(r.ig_share_pct) for r in coarse_ig.itertuples()},
        "error_decomposition": err_decomp,
        "top10_features_ig": imp.head(10)[
            ["feature", "desc", "fine_group", "ig_share_pct",
             "perm_delta_oa", "perm_delta_trueprob"]].to_dict("records"),
        "top5_confused_pairs": sym_df.head(5)[
            ["a_name", "b_name", "total", "same_formation"]].to_dict("records"),
    }
    (out_dir / "interpretation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    def fmt_table(df: pd.DataFrame, cols: list[str], float_cols: list[str] | None = None,
                  rename: dict | None = None, n: int | None = None) -> str:
        dd = df.copy() if n is None else df.head(n).copy()
        dd = dd[cols]
        if float_cols:
            for c in float_cols:
                if c in dd.columns:
                    dd[c] = dd[c].map(lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else v)
        if rename:
            dd = dd.rename(columns=rename)
        return dd.to_html(index=False, escape=True, border=0, classes="tbl")

    coarse_tbl = coarse_ig[["coarse_group", "ig_share_pct"]].copy()
    coarse_perm_tbl = coarse_perm_df.copy()
    group_tbl = group_df[["fine_group", "coarse_group", "n_features", "ig_share_pct",
                          "ig_share_per_feature_pct", "perm_delta_oa", "perm_delta_trueprob"]]
    feat_tbl = imp[["ig_rank", "feature", "desc", "fine_group", "ig_share_pct",
                    "perm_delta_oa", "perm_delta_trueprob"]]
    form_tbl = form_group_df.copy()
    form_feat_tbl = form_feat_df[form_feat_df["rank"] <= 8]
    pair_tbl = sym_df.head(20)[["a_name", "b_name", "formation_a", "formation_b",
                                 "total", "same_formation"]]
    form_metric_tbl = per_class_form[["name", "precision", "recall", "f1", "support"]]
    decomp_tbl = pd.DataFrame([
        {"指标": "Formation OA（父模型）", "数值": f"{formation_oa:.4f}"},
        {"指标": "Alliance 软路由 OA", "数值": f"{oa_soft:.4f}"},
        {"指标": "Alliance Oracle OA（给定真实 Formation 的上界）", "数值": f"{err_decomp['oracle_oa']:.4f}"},
        {"指标": "Alliance 硬路由总错误数", "数值": f"{err_decomp['hard']['total_alliance_errors']}"},
        {"指标": "其中：Formation 误判导致", "数值": f"{err_decomp['hard']['errors_from_wrong_formation']} ({err_decomp['hard']['share_errors_from_wrong_formation_pct']:.1f}%)"},
        {"指标": "其中：Formation 正确但子类混淆", "数值": f"{err_decomp['hard']['errors_within_correct_formation']} ({err_decomp['hard']['share_errors_within_correct_formation_pct']:.1f}%)"},
        {"指标": "Alliance 软路由总错误数", "数值": f"{err_decomp['soft']['total_alliance_errors']}"},
        {"指标": "其中：Formation 误判导致（软路由）", "数值": f"{err_decomp['soft']['errors_from_wrong_formation']} ({err_decomp['soft']['share_errors_from_wrong_formation_pct']:.1f}%)"},
    ])

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>best1218 后验解释报告</title>
<style>
body{{font-family:-apple-system,"PingFang SC","Helvetica Neue",Arial,sans-serif;max-width:1180px;margin:24px auto;padding:0 20px;color:#222;line-height:1.6}}
h1{{font-size:24px;margin-bottom:4px}} h2{{font-size:19px;margin-top:34px;border-left:4px solid #4C72B0;padding-left:10px}}
h3{{font-size:15px;margin-top:22px}}
.meta{{color:#666;font-size:13px}} .card{{background:#f7f9fc;border:1px solid #e3e8f0;border-radius:8px;padding:14px 18px;margin:12px 0}}
.kpi{{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}}
.kpi div{{background:#fff;border:1px solid #e3e8f0;border-radius:8px;padding:10px 16px;min-width:150px}}
.kpi b{{font-size:20px;display:block;color:#1f4e79}}
table.tbl{{border-collapse:collapse;font-size:12.5px;margin:8px 0;width:100%}}
table.tbl th{{background:#eef2f7;text-align:left;padding:5px 8px;border-bottom:1px solid #d5dde8;position:sticky;top:0}}
table.tbl td{{padding:4px 8px;border-bottom:1px solid #eef1f5;vertical-align:top}}
img{{max-width:100%;border:1px solid #e3e8f0;border-radius:6px;margin:8px 0}}
.small{{font-size:12.5px;color:#555}} code{{background:#eef1f5;padding:1px 5px;border-radius:4px;font-size:12px}}
</style></head><body>
<h1>欧亚草地 Formation→Alliance 层次模型：输出端后验解释</h1>
<p class="meta">数据：{data_path.name} ｜ 模型：{run_dir.name} ｜ 测试集 n={n_test}，特征 d={d} ｜ 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<p class="meta">本报告仅对已训练模型做前向/反向推理与既有结果统计，<b>未重新训练、未修改模型结构</b>。</p>

<h2>0. 关键指标一览</h2>
<div class="kpi">
<div><span>Formation OA</span><b>{formation_oa:.3f}</b></div>
<div><span>Alliance 软路由 OA</span><b>{oa_soft:.3f}</b></div>
<div><span>Alliance Oracle OA</span><b>{err_decomp['oracle_oa']:.3f}</b></div>
<div><span>Top20 特征 IG 贡献</span><b>{top20_share:.1f}%</b></div>
<div><span>IG–置换排序相关</span><b>{both_rank_corr:.2f}</b></div>
</div>
<div class="card"><b>三句话结论：</b>
<ol>
<li><b>模态贡献极不均衡：</b>粗粒度模态中，{", ".join(f"{r.coarse_group} {r.ig_share_pct:.1f}%" for r in coarse_ig.itertuples())}。说明模型并非均匀使用多模态信息。</li>
<li><b>特征高度冗余：</b>Top20 特征贡献 {top20_share:.1f}%、Top50 贡献 {top50_share:.1f}%；有 {len(negligible)} 个特征单独贡献低于 0.05%，{len(neg_perm)} 个特征置换后 OA 不降反升（可视为噪声/冗余特征）。</li>
<li><b>误差主要来源：</b>硬路由 Alliance 错误中 {err_decomp['hard']['share_errors_from_wrong_formation_pct']:.1f}% 来自 Formation 父模型误判，{err_decomp['hard']['share_errors_within_correct_formation_pct']:.1f}% 来自同群系内子类混淆；Oracle 上界 {err_decomp['oracle_oa']:.3f} 与软路由 {oa_soft:.3f} 的差距说明父级路由是当前主要瓶颈之一。</li>
</ol></div>

<h2>1. 模态/特征组对预测结果的贡献率</h2>
<p class="small">贡献率定义：以集成软路由预测类概率为目标，逐种子计算 Integrated Gradients（基线为训练均值，步数 {args.ig_steps}），取平均后对特征取绝对值再按组求和归一化。IG 反映“该特征相对训练均值的偏离对当前预测概率的贡献”。</p>
{fmt_table(coarse_tbl, ["coarse_group","ig_share_pct"], ["ig_share_pct"], {"coarse_group":"粗粒度模态","ig_share_pct":"IG 贡献占比 (%)"})}
<img src="data:image/png;base64,{img_coarse}" alt="coarse modality share">
<h3>粗粒度模态的置换重要性</h3>
{fmt_table(coarse_perm_tbl, ["coarse_group","n_features","perm_delta_oa","perm_delta_trueprob"], ["perm_delta_oa","perm_delta_trueprob"], {"coarse_group":"粗粒度模态","n_features":"特征数","perm_delta_oa":"整组置换 ΔOA","perm_delta_trueprob":"整组置换 ΔP(真实类)"})}
<h3>细粒度特征组</h3>
{fmt_table(group_tbl, ["fine_group","coarse_group","n_features","ig_share_pct","ig_share_per_feature_pct","perm_delta_oa","perm_delta_trueprob"], ["ig_share_pct","ig_share_per_feature_pct","perm_delta_oa","perm_delta_trueprob"], {"fine_group":"特征组","coarse_group":"所属模态","n_features":"特征数","ig_share_pct":"IG 贡献占比 (%)","ig_share_per_feature_pct":"单特征平均贡献 (%)","perm_delta_oa":"整组置换 ΔOA","perm_delta_trueprob":"整组置换 ΔP(真实类)"})}
<img src="data:image/png;base64,{img_group}" alt="fine group share">
<img src="data:image/png;base64,{img_group_perm}" alt="fine group permutation">
<p class="small">注意：“单特征平均贡献”可避免维度效应——组内列数越多，总占比天然越大；比较生态重要性时应同时看单特征平均贡献与置换 ΔOA。</p>

<h2>2. 哪些特征重要、哪些不重要</h2>
<h3>2.1 IG 重要性 Top 25</h3>
<img src="data:image/png;base64,{img_top_feat}" alt="top25 ig">
<h3>2.2 置换重要性 Top 25</h3>
<img src="data:image/png;base64,{img_top_perm}" alt="top25 perm">
<h3>2.3 全局特征重要性表（按 IG 排序，前 60 行；完整表见 feature_importance_global.csv）</h3>
{fmt_table(feat_tbl, ["ig_rank","feature","desc","fine_group","ig_share_pct","perm_delta_oa","perm_delta_trueprob"], ["ig_share_pct","perm_delta_oa","perm_delta_trueprob"], {"ig_rank":"IG 排名","feature":"特征列","desc":"可读说明","fine_group":"特征组","ig_share_pct":"IG 贡献占比 (%)","perm_delta_oa":"置换 ΔOA","perm_delta_trueprob":"置换 ΔP(真实类)"}, n=60)}
<h3>2.4 不重要/冗余特征</h3>
<p class="small">按 IG 贡献率最低的 20 个特征（贡献率合计仅 {float(imp.tail(20)['ig_share_pct'].sum()):.2f}%），以及置换后 OA 不降反升（ΔOA&lt;0）的特征（共 {len(neg_perm)} 个，最多列出前 15 个）。后者提示该特征在当前模型中可能主要贡献噪声或与其他特征高度冗余。</p>
{fmt_table(imp.sort_values("ig_share_pct").head(20), ["feature","desc","fine_group","ig_share_pct","perm_delta_oa"], ["ig_share_pct","perm_delta_oa"], {"feature":"特征列","desc":"可读说明","fine_group":"特征组","ig_share_pct":"IG 贡献占比 (%)","perm_delta_oa":"置换 ΔOA"})}
{fmt_table(neg_perm.head(15), ["feature","desc","fine_group","ig_share_pct","perm_delta_oa"], ["ig_share_pct","perm_delta_oa"], {"feature":"特征列","desc":"可读说明","fine_group":"特征组","ig_share_pct":"IG 贡献占比 (%)","perm_delta_oa":"置换 ΔOA"})}

<h2>3. 分 Formation 的驱动结构</h2>
<p class="small">按测试集真实 Formation 分组，统计 IG 组贡献占比（%）。每个 Formation 的 Top 8 单特征见下表，完整 Top15 见 per_formation_feature_importance.csv。</p>
<img src="data:image/png;base64,{img_heat}" alt="formation group heatmap">
{fmt_table(form_tbl, ["formation_id","formation","support"] + FINE_ORDER, FINE_ORDER, {"formation_id":"ID","formation":"Formation","support":"测试样本"})}
{fmt_table(form_feat_tbl, ["formation","rank","feature","desc","group","within_formation_share_pct"], ["within_formation_share_pct"], {"formation":"Formation","rank":"排名","feature":"特征列","desc":"可读说明","group":"特征组","within_formation_share_pct":"组内占比 (%)"}, n=40)}
<p class="small">各 Alliance 的 Top10 驱动特征（测试集 support≥10 的类）见 per_alliance_feature_importance.csv；单类指标见 per_class_formation.csv。</p>

<h2>4. 输出端误差结构与可靠性</h2>
<h3>4.1 误差分解</h3>
{fmt_table(decomp_tbl, ["指标","数值"])}
<p class="small">解读：Oracle 路由假设 Formation 已知，因此 Oracle OA 与 Formation OA 的差距反映“子模型在正确父级内区分 Alliance 的能力”；软路由 OA 与 Oracle OA 的差距反映父级路由损失。</p>
<h3>4.2 分 Formation 指标</h3>
{fmt_table(form_metric_tbl, ["name","precision","recall","f1","support"], ["precision","recall","f1"], {"name":"Formation","precision":"Precision","recall":"Recall","f1":"F1","support":"测试样本"})}
<h3>4.3 主要混淆 Alliance 对（Top 20 对称对）</h3>
<img src="data:image/png;base64,{img_confpairs}" alt="top confused pairs">
{fmt_table(pair_tbl, ["a_name","b_name","formation_a","formation_b","total","same_formation"], None, {"a_name":"Alliance A","b_name":"Alliance B","formation_a":"A 所属 Formation","formation_b":"B 所属 Formation","total":"双向混淆数","same_formation":"是否同群系"})}
<p class="small">定向混淆明细见 confusion_alliance_directed_pairs.csv；群系层归一化混淆矩阵见 confusion_formation_normalized.csv。</p>
<h3>4.4 置信度校准</h3>
<img src="data:image/png;base64,{img_conf}" alt="confidence calibration">
{fmt_table(conf_bins_df, ["bin","n","mean_conf","accuracy","calibration_gap"], ["mean_conf","accuracy","calibration_gap"], {"bin":"分位箱","n":"样本数","mean_conf":"平均置信度","accuracy":"实际准确率","calibration_gap":"置信度-准确率差"})}
<p class="small">软路由 confidence 为归一化后的最大类概率。若校准差距随分位变化，可用于下游制图时设置置信度阈值或不确定性掩膜。</p>

<h2>5. 方法与注意事项</h2>
<ul class="small">
<li><b>不重新训练：</b>直接加载 {run_dir.name}/models 下 3 种子层次模型（Formation 父模型 + 7 个子模型）与 scaler、缺失插补值；测试集预测复现与已保存结果一致率 {match:.4f}。</li>
<li><b>IG：</b>目标为集成软路由预测类概率，基线为标准化空间零向量（训练均值），中点步数 {args.ig_steps}；先逐种子计算再平均，种子间特征排序相关为 {np.round(seed_corr, 3).tolist()}。</li>
<li><b>置换重要性：</b>在测试集（n={len(yt)}）上随机打乱单列（或整组联合打乱）后重新前向，记录 OA 与真实类平均概率的下降；相关特征会分摊重要性，故与 IG 互为补充（两者特征排序 Spearman={both_rank_corr:.2f}）。</li>
<li><b>缺失指示特征：</b>tsfill 数据新增的 isna_*/n_missing_feature/n_imputed_feature 也被模型作为输入；若它们贡献较高，可能反映缺失模式与地理/季节结构的关联，不应直接作生态学解释。</li>
<li><b>归因≠因果：</b>IG/置换解释的是“该模型如何使用特征”，不能单独证明生态因果关系；需与生态位知识、独立分布数据交叉验证。</li>
</ul>
<p class="small">输出目录：{out_dir}</p>
</body></html>
"""
    (out_dir / "interpretation_report.html").write_text(html, encoding="utf-8")
    log(f"报告已生成: {out_dir / 'interpretation_report.html'}")
    log(f"关键结果: OA_soft={oa_soft:.4f} | IG-置换Spearman={both_rank_corr:.3f} | "
        f"Top20贡献={top20_share:.1f}% | 模态占比="
        f"{ {r.coarse_group: round(float(r.ig_share_pct), 1) for r in coarse_ig.itertuples()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
