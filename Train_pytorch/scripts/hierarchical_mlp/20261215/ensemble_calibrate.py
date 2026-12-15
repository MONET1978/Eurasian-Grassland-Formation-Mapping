"""EA352 层次模型 OA 提升实验：多种子集成 + 先验阈值校正。

对应建议：
  #2 决策阈值/先验校正——在验证集上搜索先验指数 tau，使 val OA 最大，再用于测试集；
  #4 多种子集成——同一配置训练 N 个种子，父/子模型概率取平均后再路由。

设计约束（避免评估污染）：
  - 数据切分、中位数插补、标准化均在固定种子 42 下一次性确定，所有集成成员共用；
  - tau 只在验证集上选择，测试集只评估一次；
  - 不保存 40 份模型权重（N seeds × 8 模型），只保存指标、预测与配置，便于复查。

用法示例：
  KMP_DUPLICATE_LIB_OK=TRUE python3 ensemble_calibrate.py \
      --seeds 42,2024,7,123,999 --na-policy median \
      --class-weights none --gamma 1.0 --monitor oa
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[3]


def load_base():
    """以模块方式载入主训练脚本，复用其数据加载、训练与评估实现。"""
    path = BASE_DIR / "MLP_4_hierarchy1215_EA352.py"
    spec = importlib.util.spec_from_file_location("ea352_base", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


base = load_base()


def route_ensemble(models_list, spec, X: np.ndarray, device):
    """多种子集成路由：父/子概率按成员平均，返回 (formation, alliance, confidence)。"""
    formation_prob = np.mean(
        [base.predict_proba(m.formation_model, X, device) for m in models_list], axis=0)
    formation_pred = formation_prob.argmax(axis=1)
    alliance_pred = np.full(len(X), -1, dtype=np.int64)
    confidence = np.zeros(len(X), dtype=np.float32)
    for f in np.unique(formation_pred):
        f = int(f)
        mask = formation_pred == f
        if f in spec.singletons:
            alliance_pred[mask] = spec.singletons[f]
            confidence[mask] = formation_prob[mask, f]
            continue
        child_prob = np.mean(
            [base.predict_proba(m.child_models[f], X[mask], device) for m in models_list],
            axis=0)
        local = child_prob.argmax(axis=1)
        alliance_pred[mask] = np.asarray(spec.children[f])[local]
        confidence[mask] = formation_prob[mask, f] * child_prob[np.arange(len(local)), local]
    if (alliance_pred < 0).any():
        raise ValueError("存在未能路由的样本")
    return formation_prob, formation_pred.astype(np.int64), alliance_pred, confidence


def route_ensemble_oracle(models_list, spec, X: np.ndarray, formation_true: np.ndarray,
                          device):
    """已知真实 Formation 时的子模型集成上界。"""
    alliance_pred = np.full(len(X), -1, dtype=np.int64)
    confidence = np.zeros(len(X), dtype=np.float32)
    for f in np.unique(formation_true):
        f = int(f)
        mask = formation_true == f
        if f in spec.singletons:
            alliance_pred[mask] = spec.singletons[f]
            confidence[mask] = 1.0
            continue
        prob = np.mean(
            [base.predict_proba(m.child_models[f], X[mask], device) for m in models_list],
            axis=0)
        local = prob.argmax(axis=1)
        alliance_pred[mask] = np.asarray(spec.children[f])[local]
        confidence[mask] = prob[np.arange(len(local)), local]
    if (alliance_pred < 0).any():
        raise ValueError("Oracle 路由存在未覆盖样本")
    return alliance_pred, confidence


def apply_prior(prob: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    """先验校正：p_c ∝ p_c / prior_c^tau。tau=0 不校正，tau=1 完全抵消训练先验。"""
    adj = prob / np.power(prior, tau)[None, :]
    return adj / adj.sum(axis=1, keepdims=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EA352 集成 + 先验校正实验")
    parser.add_argument("--seeds", default="42,2024,7,123,999")
    parser.add_argument("--na-policy", choices=["drop", "median", "zero"], default="median")
    parser.add_argument("--class-weights", choices=["none", "balanced", "sqrt", "capped"],
                        default="balanced")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--monitor", choices=["loss", "oa"], default="loss")
    parser.add_argument("--drop-features", default="")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"
                                                / "20261215_oa_boost_ensemble"))
    args = parser.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    drop_features = tuple(c.strip() for c in args.drop_features.split(",") if c.strip())
    cfg = base.ExperimentConfig(
        out_dir=Path(args.out_dir), na_policy=args.na_policy,
        class_weight_mode=args.class_weights, gamma=args.gamma, alpha=args.alpha,
        monitor=args.monitor, drop_features=drop_features, epochs=args.epochs,
        seed=42)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = base.setup_logging(out_dir)
    device = base.get_device()
    logger.info("集成实验：seeds=%s | device=%s | config=%s", seeds, device,
                json.dumps(cfg.to_json(), ensure_ascii=False))

    # ---- 数据、切分、插补、标准化：全部固定种子，成员间共享 ----
    dataset, na_info = base.load_ea_dataset(Path(cfg.data), na_policy=cfg.na_policy,
                                           drop_features=cfg.drop_features, logger=logger)
    logger.info("数据: %d 样本, %d 特征, %d Formation, %d Alliance", len(dataset.X),
                dataset.num_features, dataset.num_formations, dataset.num_alliances)
    split = base.make_split(dataset.alliance_y, dataset.frame, cfg, logger)
    split_info = base.describe_split(split, dataset, logger)
    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]

    na_values = base.fit_na_values(dataset.X[train_idx], cfg.na_policy)
    X_filled = base.apply_na_values(dataset.X, na_values)
    scaler = StandardScaler().fit(X_filled[train_idx])
    X_scaled = scaler.transform(X_filled).astype(np.float32)
    spec = base.build_hierarchy(dataset.mapping, dataset.alliance_names,
                                dataset.formation_names)

    # ---- 逐种子训练 ----
    models_list, histories = [], {}
    for s in seeds:
        logger.info("===== 训练成员 seed=%d =====", s)
        member_cfg = replace(cfg, seed=s)
        models = base.train_hierarchy(dataset, split, X_scaled, spec, member_cfg,
                                      device, logger)
        models_list.append(models)
        histories[str(s)] = {k: {"epochs_run": v["epochs_run"],
                                 "best_epoch": v["best_epoch"],
                                 "best_monitor": v["best_monitor"]}
                             for k, v in models.histories.items()}

    # ---- 集成评估（未校正） ----
    X_test, X_val = X_scaled[test_idx], X_scaled[val_idx]
    f_test, a_test = dataset.formation_y[test_idx], dataset.alliance_y[test_idx]
    f_val, a_val = dataset.formation_y[val_idx], dataset.alliance_y[val_idx]

    prob_test, f_pred, a_pred, conf = route_ensemble(models_list, spec, X_test, device)
    a_oracle, conf_oracle = route_ensemble_oracle(models_list, spec, X_test, f_test, device)
    prob_val, f_pred_val, a_pred_val, conf_val = route_ensemble(
        models_list, spec, X_val, device)

    f_labels = list(range(spec.num_formations))
    a_labels = list(range(spec.num_alliances))
    rows, reports = [], []

    def add(level: str, y_true, y_pred):
        m = base.compute_metrics(y_true, y_pred, f_labels if level.startswith("formation")
                                 else a_labels, 200, cfg.seed)
        rows.append({"level": level, **m})
        logger.info("[%s] n=%d OA=%.4f MacroF1=%.4f WeightedF1=%.4f Kappa=%.4f", level,
                    m["n"], m["OA"], m["MacroF1"], m["WeightedF1"], m["Kappa"])
        return m

    add("formation_ensemble", f_test, f_pred)
    add("alliance_e2e_ensemble", a_test, a_pred)
    add("alliance_oracle_ensemble", a_test, a_oracle)

    # ---- 先验校正：tau 仅在验证集上选择 ----
    train_prior = np.bincount(dataset.formation_y[train_idx], minlength=spec.num_formations)
    train_prior = (train_prior + 1e-6) / train_prior.sum()
    taus = np.round(np.linspace(0.0, 1.5, 31), 3)
    val_oa = []
    for tau in taus:
        pred_val = apply_prior(prob_val, train_prior, tau).argmax(axis=1)
        val_oa.append(float((pred_val == f_val).mean()))
    best_tau = float(taus[int(np.argmax(val_oa))])
    logger.info("先验校正：val OA 由 %.4f（tau=0）提升至 %.4f（tau=%.3f）",
                val_oa[0], max(val_oa), best_tau)

    prob_test_cal = apply_prior(prob_test, train_prior, best_tau)
    f_pred_cal = prob_test_cal.argmax(axis=1)
    # 用校正后的父模型概率重新路由，子模型概率乘上校正后的父概率
    a_pred_cal = np.full(len(X_test), -1, dtype=np.int64)
    conf_cal = np.zeros(len(X_test), dtype=np.float32)
    for f in np.unique(f_pred_cal):
        f = int(f)
        mask = f_pred_cal == f
        if f in spec.singletons:
            a_pred_cal[mask] = spec.singletons[f]
            conf_cal[mask] = prob_test_cal[mask, f]
            continue
        child_prob = np.mean(
            [base.predict_proba(m.child_models[f], X_test[mask], device) for m in models_list],
            axis=0)
        local = child_prob.argmax(axis=1)
        a_pred_cal[mask] = np.asarray(spec.children[f])[local]
        conf_cal[mask] = prob_test_cal[mask, f] * child_prob[np.arange(len(local)), local]

    add("formation_ensemble_prior", f_test, f_pred_cal)
    add("alliance_e2e_ensemble_prior", a_test, a_pred_cal)

    # ---- 落盘 ----
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    base.per_class_table(f_test, f_pred_cal, f_labels, spec.formation_names).to_csv(
        out_dir / "per_class_formation_prior.csv", index=False, encoding="utf-8-sig")
    base.confusion_frame(f_test, f_pred_cal, f_labels, spec.formation_names).to_csv(
        out_dir / "confusion_formation_prior.csv", encoding="utf-8-sig")
    pd.DataFrame({
        "Index": dataset.frame["Index"].to_numpy()[test_idx],
        "formation_true": f_test, "formation_pred": f_pred,
        "formation_pred_prior": f_pred_cal,
        "alliance_true": a_test, "alliance_pred": a_pred,
        "alliance_pred_prior": a_pred_cal, "confidence": conf,
    }).to_csv(out_dir / "predictions_ensemble_test.csv", index=False,
              encoding="utf-8-sig")
    (out_dir / "calibration.json").write_text(json.dumps({
        "seeds": seeds, "tau_grid": taus.tolist(), "val_oa_curve": val_oa,
        "best_tau": best_tau, "val_oa_tau0": val_oa[0], "val_oa_best": max(val_oa),
        "train_prior": train_prior.tolist(),
        "note": "tau 仅在验证集上选择；测试集仅评估一次",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({
        **cfg.to_json(), "seeds": seeds, "split_info": split_info,
        "na_handling": na_info,
        "member_histories": histories,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("===== 汇总 =====")
    for line in table.to_string(index=False).splitlines():
        logger.info(line)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
