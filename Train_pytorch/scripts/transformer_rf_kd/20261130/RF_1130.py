# -*- coding: utf-8 -*-
"""
================================================================================
RF_1130.py —— 新疆 250m 草地群系(Alliance)/植被型(Formation) 分类：随机森林基线
作者: Brinley Hong    日期: 2026-11-30
================================================================================

【目的】
用随机森林（Random Forest, Breiman 2001）对同一份新疆样本表（约 1391 点 × 315 维
多源遥感特征，标签为 Formation 9 类 / Alliance 32 类）训练与评估，回答两个问题：
  1) 合适的训练精度是多少；
  2) 哪些特征 / 特征组对分类效果影响最大（影响权重）。

【为什么用随机森林】
- 输入是"异构表格特征 + 小样本(千级) + 高维(315) + 类别不平衡"，RF 是稳健的
  非线性基线：对量纲不敏感（无需标准化）、自带袋外估计、可输出特征重要性。
- 与 FT-Transformer / DNN 使用完全相同的空间分块 5 折，便于横向比较。

【精度口径（什么才是"合适的训练精度"）】
- train_acc（袋内）：同一批样本训练+预测，严重乐观，只作上限参考；
- OOB（袋外）：每棵树未见样本投票，是内部无偏估计；
- 空间块外 OOF：按经纬度 KMeans 分 5 块，用其余 4 块训练、留出块预测。
  样本存在空间自相关，随机切分会高估精度（Ploton et al. 2020），
  因此**主报告精度采用空间块外 OOF**，与 Transformer_1130 / DNN_KD_1130 可比。

【特征影响权重】
- 不纯度重要性（feature_importances_，MDI）：每折计算后取均值±标准差并归一化为
  权重；速度快，但对高基数 / 连续特征有偏。
- 置换重要性（permutation_importance，准确率下降）：在**留出块**上打乱单个特征，
  衡量"该特征对泛化精度的影响"，更贴近问题 2 的语义。
- 语义组聚合：按 Transformer_1130 的 13 个物理语义组汇总（AET/Aspect/DSM/.../SR），
  并额外给出"整组置换"的准确率下降，避免组内共线导致的低估。

【协议与不污染既有成果】
- 复用 Transformer_1130 的数据加载、标签编码、空间分块与类别名映射；
- 不改动任何原有文件；仅新增本脚本，结果写到 models{date}/rf/。
================================================================================
"""

import os

# macOS 上 numpy/sklearn 的 libomp 可能重复加载导致崩溃，先设置环境变量兜底
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import datetime
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[3]  # .../Eurasia_code
sys.path.insert(0, str(BASE))
import Transformer_1130 as T  # noqa: E402  复用数据加载、分组、切分、评估口径

SEED = T.SEED

CONFIG = {
    # 随机森林超参数（小样本高维表格数据的稳健默认值）
    "n_estimators": 500,               # 树的数量；越多越稳，500 已足够收敛
    "max_features": "sqrt",            # 每次分裂随机考察 sqrt(315)≈18 个特征
    "min_samples_leaf": 1,             # 叶子最小样本数
    "class_weight": "balanced_subsample",  # 每棵子树内按类别频率反比加权，缓解不平衡
    "n_jobs": -1,
    "oob_score": True,                 # 袋外估计，作为内部无偏参考
    # 评估协议（与 Transformer_1130 完全一致）
    "n_folds": T.CONFIG["n_folds"],    # 空间 5 折
    "perm_repeats": 5,                 # 置换重要性重复次数
    "top_k": 20,                       # 打印前 k 个重要特征
}

# ----------------------------------------------------------------------------
# 训练工具
# ----------------------------------------------------------------------------
def fit_rf(X, y, seed):
    """拟合一个随机森林；若当前 sklearn 版本不接受 oob_score 则自动降级。"""
    params = {
        "n_estimators": CONFIG["n_estimators"],
        "max_features": CONFIG["max_features"],
        "min_samples_leaf": CONFIG["min_samples_leaf"],
        "class_weight": CONFIG["class_weight"],
        "n_jobs": CONFIG["n_jobs"],
        "random_state": seed,
        "oob_score": CONFIG["oob_score"],
    }
    try:
        return RandomForestClassifier(**params).fit(X, y)
    except TypeError:
        params.pop("oob_score", None)
        return RandomForestClassifier(**params).fit(X, y)

def get_oob(model):
    return float(getattr(model, "oob_score_", float("nan")))

def group_permutation_importance(model, X_val, y_val, group_col_indices, n_repeats, seed):
    """整组置换：打乱一组特征，返回留出块准确率的下降（均值, 标准差）。"""
    base = accuracy_score(y_val, model.predict(X_val))
    rng = np.random.default_rng(seed)
    out = {}
    for gname, cols in group_col_indices.items():
        if not cols:
            continue
        drops = []
        for _ in range(n_repeats):
            x_perm = X_val.copy()
            perm = rng.permutation(len(X_val))
            x_perm[:, cols] = x_perm[perm][:, cols]
            drops.append(base - accuracy_score(y_val, model.predict(x_perm)))
        out[gname] = (float(np.mean(drops)), float(np.std(drops)))
    return base, out

def normalize_weights(values):
    """把非负重要性归一化为权重（和为 1）；全零时返回全零。"""
    v = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    s = v.sum()
    return v / s if s > 0 else np.zeros_like(v)

# ----------------------------------------------------------------------------
# 单任务空间分块交叉验证 + 特征重要性
# ----------------------------------------------------------------------------
def spatial_block_cv_task(task, y, names, X, folds, feature_cols, group_col_indices, seed):
    n_folds = CONFIG["n_folds"]
    n_features = X.shape[1]
    oof = np.zeros(len(y), dtype=np.int64)
    imp_mat = np.zeros((n_folds, n_features), dtype=np.float64)
    perm_mat = np.zeros((n_folds, n_features), dtype=np.float64)
    group_perm = {g: [] for g in group_col_indices if group_col_indices[g]}
    train_acc, oob_scores, fold_acc = [], [], []

    for k in range(n_folds):
        tr_idx = np.where(folds != k)[0]
        val_idx = np.where(folds == k)[0]
        rf = fit_rf(X[tr_idx], y[tr_idx], seed + k)

        oof[val_idx] = rf.predict(X[val_idx])
        imp_mat[k] = rf.feature_importances_

        # 单特征置换重要性：在留出块上衡量"打乱该特征后准确率下降"
        pi = permutation_importance(
            rf, X[val_idx], y[val_idx], scoring="accuracy",
            n_repeats=CONFIG["perm_repeats"], random_state=seed + k)
        perm_mat[k] = pi.importances_mean

        # 整组置换重要性
        _, gd = group_permutation_importance(
            rf, X[val_idx], y[val_idx], group_col_indices,
            CONFIG["perm_repeats"], seed + k)
        for g, (m, _) in gd.items():
            group_perm[g].append(m)

        train_acc.append(accuracy_score(y[tr_idx], rf.predict(X[tr_idx])))
        oob_scores.append(get_oob(rf))
        fold_acc.append(accuracy_score(y[val_idx], oof[val_idx]))
        print(f"[RF {task} Fold {k}] val_acc={fold_acc[-1]:.4f} "
              f"train_acc={train_acc[-1]:.4f} oob={oob_scores[-1]:.4f}", flush=True)

    acc, macro_f1, weighted_f1 = T.metric_summary(
        y, oof, names, f"RandomForest {task} 空间块外 OOF")

    table = pd.DataFrame({
        "feature": feature_cols,
        "group": [T.infer_feature_groups(feature_cols)[1][g] for g in
                  T.infer_feature_groups(feature_cols)[0]],
        "impurity_mean": imp_mat.mean(axis=0),
        "impurity_std": imp_mat.std(axis=0),
        "perm_mean": perm_mat.mean(axis=0),
        "perm_std": perm_mat.std(axis=0),
    })
    table["impurity_weight"] = normalize_weights(table["impurity_mean"])
    table["perm_weight"] = normalize_weights(table["perm_mean"])
    table = table.sort_values("perm_mean", ascending=False).reset_index(drop=True)

    group_tab = table.groupby("group", as_index=False).agg(
        impurity_mean=("impurity_mean", "sum"),
        perm_mean=("perm_mean", "sum"),
        n_features=("feature", "size"),
    )
    group_tab["perm_weight"] = normalize_weights(group_tab["perm_mean"])
    group_tab = group_tab.sort_values("perm_mean", ascending=False).reset_index(drop=True)

    result = {
        "task": task,
        "oof_acc": float(acc),
        "oof_macro_f1": float(macro_f1),
        "oof_weighted_f1": float(weighted_f1),
        "fold_acc": [float(v) for v in fold_acc],
        "train_acc_mean": float(np.mean(train_acc)),
        "oob_mean": float(np.nanmean(oob_scores)),
        "group_perm": {g: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                       for g, v in group_perm.items() if v},
    }
    return result, table, group_tab

def print_top_features(table, task, k):
    print(f"\n[{task}] 影响最大的 {k} 个特征（按留出块置换重要性排序）")
    print(f"  {'feature':<18}{'group':<8}{'perm_mean':>10}{'perm_w':>9}{'mdi_mean':>10}")
    for _, r in table.head(k).iterrows():
        print(f"  {r['feature']:<18}{r['group']:<8}"
              f"{r['perm_mean']:>10.4f}{r['perm_weight']:>9.4f}{r['impurity_mean']:>10.4f}")

def print_group_table(group_tab, task):
    print(f"\n[{task}] 语义组影响权重（组内特征置换重要性之和）")
    print(f"  {'group':<8}{'n_feat':>7}{'perm_mean':>11}{'perm_w':>9}{'mdi_mean':>10}")
    for _, r in group_tab.iterrows():
        print(f"  {r['group']:<8}{int(r['n_features']):>7}"
              f"{r['perm_mean']:>11.4f}{r['perm_weight']:>9.4f}{r['impurity_mean']:>10.4f}")

# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    print(f"seed={SEED}")
    print(f"CONFIG={CONFIG}")

    train_csv = Path(os.environ.get(
        "TRAIN_CSV", str(PROJECT_ROOT / "traindata" / "XJtraindata20250626_2.csv")))
    mapping_csv = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2_class_mapping.csv"

    class_mapping = pd.read_csv(mapping_csv, encoding="utf-8-sig")
    (X, y_formation, y_alliance, coord, feature_cols, group_ids, group_names,
     formation_encoder, alliance_encoder) = T.load_and_prepare_data(train_csv, class_mapping)

    formation_names = [str(c) for c in formation_encoder.classes_]
    num2name = dict(zip(class_mapping["num"], class_mapping["Alliance"]))
    alliance_names = [str(num2name.get(int(c), c)) for c in alliance_encoder.classes_]

    group_col_indices = T.group_column_indices(group_ids, group_names)

    # 与 Transformer_1130 / DNN_KD_1130 完全一致的空间分块
    coord_scaled = StandardScaler().fit_transform(coord)
    folds = KMeans(n_clusters=CONFIG["n_folds"], n_init=10,
                   random_state=SEED).fit_predict(coord_scaled)
    print(f"[空间分块] 各块样本数: {np.bincount(folds).tolist()}", flush=True)

    res_f, tab_f, grp_f = spatial_block_cv_task(
        "Formation", y_formation, formation_names, X, folds, feature_cols, group_col_indices, SEED)
    res_a, tab_a, grp_a = spatial_block_cv_task(
        "Alliance", y_alliance, alliance_names, X, folds, feature_cols, group_col_indices, SEED)

    print_top_features(tab_f, "Formation", CONFIG["top_k"])
    print_group_table(grp_f, "Formation")
    print_top_features(tab_a, "Alliance", CONFIG["top_k"])
    print_group_table(grp_a, "Alliance")

    # 结论行：明确"主报告精度"与"乐观参考"
    print("\n===== 推荐报告的精度（空间块外 OOF，可比口径） =====")
    print(f"Formation: acc={res_f['oof_acc']:.4f}  macro-F1={res_f['oof_macro_f1']:.4f}  "
          f"weighted-F1={res_f['oof_weighted_f1']:.4f}")
    print(f"Alliance : acc={res_a['oof_acc']:.4f}  macro-F1={res_a['oof_macro_f1']:.4f}  "
          f"weighted-F1={res_a['oof_weighted_f1']:.4f}")
    print("[参考，偏乐观] 袋内训练精度 / OOB："
          f"Formation {res_f['train_acc_mean']:.4f} / {res_f['oob_mean']:.4f}；"
          f"Alliance {res_a['train_acc_mean']:.4f} / {res_a['oob_mean']:.4f}")

    # 最终部署模型（全量训练）
    rf_f = fit_rf(X, y_formation, SEED)
    rf_a = fit_rf(X, y_alliance, SEED)

    out_dir = PROJECT_ROOT / "results" / f"rf_{datetime.datetime.now():%Y%m%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_f, out_dir / "rf_formation.joblib")
    joblib.dump(rf_a, out_dir / "rf_alliance.joblib")
    with open(out_dir / "rf_meta.pkl", "wb") as f:
        pickle.dump({
            "feature_cols": feature_cols,
            "group_ids": group_ids,
            "group_names": group_names,
            "formation_classes": formation_names,
            "alliance_classes": alliance_names,
            "config": CONFIG,
            "seed": SEED,
            "final_impurity_formation": rf_f.feature_importances_,
            "final_impurity_alliance": rf_a.feature_importances_,
        }, f)

    tab_f.to_csv(out_dir / "rf_feature_importance_formation.csv", index=False, encoding="utf-8-sig")
    tab_a.to_csv(out_dir / "rf_feature_importance_alliance.csv", index=False, encoding="utf-8-sig")
    grp_f.to_csv(out_dir / "rf_group_importance_formation.csv", index=False, encoding="utf-8-sig")
    grp_a.to_csv(out_dir / "rf_group_importance_alliance.csv", index=False, encoding="utf-8-sig")

    res = {
        "method": "RandomForest",
        "seed": SEED,
        "config": CONFIG,
        "data": {"n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
                 "n_folds": CONFIG["n_folds"]},
        "formation": {**res_f,
                      "top_features": tab_f.head(CONFIG["top_k"]).to_dict(orient="records"),
                      "group_importance": grp_f.to_dict(orient="records")},
        "alliance": {**res_a,
                     "top_features": tab_a.head(CONFIG["top_k"]).to_dict(orient="records"),
                     "group_importance": grp_a.to_dict(orient="records")},
        "note": "主报告精度为空间块外 OOF；train_acc 为袋内乐观值，OOB 为内部无偏参考。",
    }
    with open(out_dir / "rf_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"\n[保存] 模型/元数据/权重表已写入 {out_dir}")
    print("[完成] 随机森林训练、评估与特征重要性分析全部结束。")

if __name__ == "__main__":
    main()