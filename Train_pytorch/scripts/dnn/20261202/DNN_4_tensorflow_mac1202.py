#------DNN_4_tensorflow_mac1202.py------
#------2026_12_02_Brinley_Hong------
# 本脚本是 20250629xj输出-简化流程-增加基准提示.ipynb 的 TensorFlow/Keras 版，
# 针对 Apple Silicon macOS 重写，并与 PyTorch 版 DNN_4_pytorch_mac1202.py 严格对齐：
#   1) 网络结构 256-128-64-32 + BN + Dropout + L2，Focal Loss + balanced class weight 均保持一致
#   2) 训练集:测试集 = 8:2；默认复用 results1202/split_stratified.csv 的 test 行（恰好 20%），
#      这样 TensorFlow 与 PyTorch 的测试集完全相同，便于成对比较
#   3) 从 80% 训练集中再分层留出 15% 作为内部验证集，早停/学习率衰减都监控"验证集损失"
#      （笔记本原版监控训练损失，会高估模型；此处按科研规范改为验证损失）
#   4) 同时输出 Formation（9 类）与 Alliance（32 类，层次式端到端）的 OA / Macro-F1 /
#      Weighted-F1 / Balanced Accuracy / 分类报告 / 混淆矩阵，并生成与 PyTorch 的对比表
# 说明：原笔记本从 187 个 TIF 提取特征；本机无这些 TIF，因此使用与 PyTorch 版相同的
#       traindata/XJtraindata20250626_2.csv（315 维特征）。这是两者可比的前提。
import datetime
import os
import pickle
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, regularizers

# ==================== 设备与随机种子 ====================
# 小规模表格 MLP 在 Apple Silicon 上用 CPU 往往比 Metal 更快更稳；
# 如需启用 Metal GPU，运行前设置 TF_USE_GPU=1。
if os.environ.get("TF_USE_GPU", "0") != "1":
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception as exc:  # 极端情况下后端已初始化
        print(f"[提示] 关闭 GPU 失败: {exc}")

SEED = 42
tf.keras.utils.set_random_seed(SEED)
try:
    tf.config.experimental.enable_op_determinism()
except Exception as exc:
    print(f"[提示] 无法启用确定性算子: {exc}")

CONFIG = {
    "hidden_dims": [256, 128, 64, 32],
    "dropout": 0.3,
    "l2": 1e-3,
    "bn_momentum": 0.99,   # Keras 的 momentum 是旧值的保留率，0.99 等价于 PyTorch 的 0.01
    "bn_eps": 1e-3,
    "lr": 1e-3,
    "adam_eps": 1e-7,
    "batch_size": 64,
    "max_epochs": 500,
    "early_stop_patience": 30,
    "lr_patience": 10,
    "lr_factor": 0.5,
    "focal_gamma": 2.0,
    "focal_alpha": 0.25,
    "inner_val_ratio": 0.15,   # 从训练集中分层留出的内部验证集比例
    "eval_batch_size": 512,
}


# ==================== 数据 ====================
def load_data(train_csv, mapping_csv):
    """读取训练表，合并 Alliance->num/Formation 映射，返回 df 与特征列。"""
    print(f"读取训练表: {train_csv}")
    df = pd.read_csv(train_csv, encoding="utf-8-sig")
    mapping = pd.read_csv(mapping_csv, encoding="utf-8-sig")

    if "num" not in df.columns or "Formation" not in df.columns:
        df = df.merge(mapping[["Alliance", "num", "Formation"]], on="Alliance", how="left")

    n_missing = int(df[["num", "Formation"]].isna().any(axis=1).sum())
    if n_missing:
        print(f"警告：{n_missing} 个样本的 Alliance 未匹配到映射表，已删除")
        df = df.dropna(subset=["num", "Formation"]).reset_index(drop=True)
    df["num"] = df["num"].astype(int)

    meta_cols = ["Index", "Alliance", "X", "Y", "Formation", "num"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("特征矩阵存在 NaN/Inf，请先清洗")

    print(f"数据构建完成: 样本数 {len(df)}, 特征维度 {len(feature_cols)}")
    print(f"Formation 类别数: {df['Formation'].nunique()}, Alliance(num) 类别数: {df['num'].nunique()}")
    return df, feature_cols, mapping


def make_split(df, shared_split_csv, test_ratio=0.2):
    """返回 split 数组（train/test）。优先复用 PyTorch 的切分表，保证测试集一致。"""
    n = len(df)
    if shared_split_csv is not None and Path(shared_split_csv).exists():
        sp = pd.read_csv(shared_split_csv, encoding="utf-8-sig")
        if sp["Index"].duplicated().any():
            raise ValueError("切分表中 Index 存在重复")
        if df["Index"].duplicated().any():
            raise ValueError("训练表中 Index 存在重复")
        merged = df[["Index"]].merge(sp[["Index", "split"]], on="Index", how="left")
        if merged["split"].isna().any():
            raise ValueError("切分表未覆盖全部训练样本，请检查 Index")
        split = np.where(merged["split"].to_numpy() == "test", "test", "train")
        desc = f"复用 {Path(shared_split_csv).name} 的 test 行（其余全部作为训练集）"
    else:
        rng = np.random.RandomState(SEED)
        split = np.full(n, "train", dtype=object)
        nums = df["num"].to_numpy()
        for c in np.unique(nums):
            idx = np.where(nums == c)[0]
            rng.shuffle(idx)
            k = len(idx)
            n_test = max(1, int(round(test_ratio * k))) if k >= 3 else 0
            n_test = min(n_test, k - 1)
            split[idx[:n_test]] = "test"
        desc = f"按 Alliance(num) 分层随机 {int((1 - test_ratio) * 10)}:{int(test_ratio * 10)} 切分 (seed={SEED})"
    return split, desc


def carve_inner_val(pos, nums, ratio, seed):
    """从训练集位置 pos 中按 Alliance(num) 分层留出内部验证集。"""
    rng = np.random.RandomState(seed)
    val = []
    for c in np.unique(nums[pos]):
        idx = pos[nums[pos] == c].copy()
        rng.shuffle(idx)
        k = len(idx)
        if k < 4:
            continue
        n_val = min(max(1, int(round(ratio * k))), k - 1)
        val.extend(idx[:n_val].tolist())
    val = np.array(sorted(val), dtype=int)
    tr = np.setdiff1d(pos, val)
    return tr, val


def describe_split(df, split, tr, va, te, desc):
    print(f"---- 切分方式: {desc} ----")
    for name, idx in [("train(含内部验证)", np.sort(np.concatenate([tr, va]))),
                      ("inner-val", va), ("test", te)]:
        part = df.iloc[idx]
        print(f"  {name}: {len(idx)} 样本, {part['Formation'].nunique()} 个 Formation, "
              f"{part['num'].nunique()} 个 num")
    tab = pd.crosstab(df["Formation"], pd.Series(split, name="split"))
    print(tab.to_string())


# ==================== 模型与损失 ====================
def build_model(input_dim, num_classes):
    """与 PyTorch 版一致的 4 隐层 MLP；L2 只加在隐层（输出层不加）。"""
    model = tf.keras.Sequential([tf.keras.Input(shape=(input_dim,))])
    for units in CONFIG["hidden_dims"]:
        model.add(layers.Dense(units, activation="relu",
                               kernel_regularizer=regularizers.l2(CONFIG["l2"])))
        model.add(layers.BatchNormalization(momentum=CONFIG["bn_momentum"],
                                            epsilon=CONFIG["bn_eps"]))
        model.add(layers.Dropout(CONFIG["dropout"]))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model


def make_focal_loss(gamma=2.0, alpha=0.25, class_weights=None, epsilon=1e-7):
    """多分类 Focal Loss，与笔记本 multi_category_focal_loss2 等价。"""
    alpha_tensor = tf.constant(alpha, dtype=tf.float32)
    if class_weights is not None:
        weights = np.array([class_weights.get(i, 1.0) for i in range(len(class_weights))],
                           dtype=np.float32)
        cw = tf.constant(weights, dtype=tf.float32)
    else:
        cw = None

    def focal_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        alpha_t = y_true * alpha_tensor + (1.0 - y_true) * (1.0 - alpha_tensor)
        y_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        ce = -tf.math.log(y_t)
        weight = tf.pow(1.0 - y_t, gamma)
        fl = alpha_t * weight * ce
        if cw is not None:
            fl = fl * cw
        return tf.reduce_mean(fl)

    return focal_loss


def train_one(X_tr, y_tr, X_va, y_va, n_classes, name):
    """训练单个模型；有内部验证集时用验证损失早停与衰减学习率。"""
    class_counts = np.unique(y_tr, return_counts=True)[1]
    baseline = float(class_counts.max() / len(y_tr))
    print(f"  [基准提示] {name}: 训练集盲猜最大类基准={baseline:.4f}, "
          f"训练={len(y_tr)}, 内部验证={len(y_va)}, 类别数={n_classes}")

    cw_arr = compute_class_weight("balanced", classes=np.arange(n_classes), y=y_tr)
    cw = dict(enumerate(cw_arr))

    model = build_model(X_tr.shape[1], n_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CONFIG["lr"], epsilon=CONFIG["adam_eps"]),
        loss=make_focal_loss(CONFIG["focal_gamma"], CONFIG["focal_alpha"], cw),
    )

    use_val = len(y_va) > 0
    monitor = "val_loss" if use_val else "loss"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor=monitor,
                                         patience=CONFIG["early_stop_patience"],
                                         restore_best_weights=True, verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=CONFIG["lr_factor"],
                                             patience=CONFIG["lr_patience"],
                                             min_delta=0.0, cooldown=0, min_lr=0.0),
    ]
    fit_kwargs = dict(epochs=CONFIG["max_epochs"], batch_size=CONFIG["batch_size"],
                      verbose=0, callbacks=callbacks)
    if use_val:
        fit_kwargs["validation_data"] = (X_va, tf.keras.utils.to_categorical(y_va, n_classes))
    hist = model.fit(X_tr, tf.keras.utils.to_categorical(y_tr, n_classes), **fit_kwargs)
    n_epochs = len(hist.history.get("loss", []))
    best_val = float(np.min(hist.history["val_loss"])) if use_val else float("nan")
    print(f"  [完成] {name}: 训练轮数={n_epochs}, 最佳验证损失={best_val:.4f}, "
          f"参数量={model.count_params()}")
    return model


# ==================== 评估 ====================
def wilson_ci(acc, n, z=1.96):
    if n == 0 or not np.isfinite(acc):
        return np.nan, np.nan
    p, denom = acc, 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(center - half), float(center + half)


def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return {"n": 0, "accuracy": np.nan, "macro_f1": np.nan,
                "weighted_f1": np.nan, "balanced_accuracy": np.nan,
                "oa_ci_low": np.nan, "oa_ci_high": np.nan}
    acc = float(accuracy_score(y_true, y_pred))
    lo, hi = wilson_ci(acc, len(y_true))
    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "oa_ci_low": lo,
        "oa_ci_high": hi,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def predict_idx(model, X):
    if len(X) == 0:
        return np.array([], dtype=np.int64)
    prob = model.predict(X, batch_size=CONFIG["eval_batch_size"], verbose=0)
    return np.argmax(prob, axis=1).astype(np.int64)


def evaluate(model, X, y_true, label_names, header=""):
    """返回指标字典 + 文本报告（分类报告 + 混淆矩阵）。"""
    if len(y_true) == 0:
        return compute_metrics([], []), ""
    pred = predict_idx(model, X)
    metrics = compute_metrics(y_true, pred)
    text = ""
    if header:
        labels = list(range(len(label_names)))
        text += f"\n{header}\n"
        text += classification_report(y_true, pred, labels=labels,
                                      target_names=label_names, zero_division=0) + "\n"
        text += "confusion_matrix:\n" + str(confusion_matrix(y_true, pred, labels=labels)) + "\n"
    return metrics, text


# ==================== 实验主流程 ====================
def run_experiment(df, feature_cols, split, mapping, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    num_all = df["num"].to_numpy()
    form_all = df["Formation"].to_numpy()
    X_all = df[feature_cols].to_numpy(dtype=np.float32)

    test_pos = np.where(split == "test")[0]
    train_pool = np.where(split == "train")[0]
    tr, va = carve_inner_val(train_pool, num_all, CONFIG["inner_val_ratio"], SEED)
    te = test_pos

    formation_encoder = LabelEncoder().fit(form_all[tr])
    if set(np.unique(form_all[te])) - set(formation_encoder.classes_):
        raise ValueError("测试集出现训练集没有的 Formation")
    y_form = {name: formation_encoder.transform(form_all[idx]).astype(np.int64)
              for name, idx in [("train", tr), ("val", va), ("test", te)]}
    formation_names = list(formation_encoder.classes_)

    results, reports = [], []

    # ---------- Formation 级 ----------
    print("\n=== 训练 Formation（9 类）模型 ===")
    form_model = train_one(X_all[tr], y_form["train"], X_all[va], y_form["val"],
                           len(formation_names), "Formation")
    for sname, idx in [("train", tr), ("val", va), ("test", te)]:
        m, rep = evaluate(form_model, X_all[idx], y_form[sname], formation_names,
                          header=f"[TF] Formation {sname}" if sname == "test" else "")
        results.append({"level": "Formation", "model": "Formation", "split": sname, **m})
        reports.append(rep)

    # ---------- 各 Formation 内部的 Alliance 模型 ----------
    print("\n=== 训练 Formation 内部 Alliance 模型 ===")
    small_models, single_class_map = {}, {}
    num_to_name = (mapping.drop_duplicates("num")
                   .set_index("num")["Alliance"].to_dict())

    for fname in formation_names:
        tr_sub = tr[form_all[tr] == fname]
        va_sub = va[form_all[va] == fname]
        te_sub = te[form_all[te] == fname]
        if len(tr_sub) == 0:
            continue
        num_counts = pd.Series(num_all[tr_sub]).value_counts()
        if len(num_counts) == 1:
            single_class_map[fname] = int(num_counts.index[0])
            continue

        enc = LabelEncoder().fit(num_all[tr_sub])
        if set(np.unique(num_all[te_sub])) - set(enc.classes_):
            raise ValueError(f"{fname} 的测试集出现训练集没有的 Alliance")

        y_tr = enc.transform(num_all[tr_sub]).astype(np.int64)
        y_va = enc.transform(num_all[va_sub]).astype(np.int64) if len(va_sub) else np.array([], np.int64)
        y_te = enc.transform(num_all[te_sub]).astype(np.int64) if len(te_sub) else np.array([], np.int64)

        eng = str(fname)
        print(f"\n--- {fname} (Alliance 数={len(num_counts)}, "
              f"训练={len(tr_sub)}, 验证={len(va_sub)}, 测试={len(te_sub)}) ---")
        model = train_one(X_all[tr_sub], y_tr, X_all[va_sub], y_va, len(num_counts), eng)
        small_models[fname] = (model, enc)

        label_names = [f"{int(v)}-{num_to_name.get(int(v), '?')}" for v in enc.classes_]
        m, rep = evaluate(model, X_all[te_sub], y_te, label_names,
                          header=f"[TF] Alliance(within {fname}) test")
        results.append({"level": "AllianceConditional", "model": fname, "split": "test", **m})
        reports.append(rep)

    # ---------- 层次式端到端（真实制图链路） ----------
    print("\n=== 层次式端到端评估 (Formation -> Alliance) ===")
    form_pred = predict_idx(form_model, X_all[te])
    e2e_pred = np.full(len(te), -1, dtype=np.int64)
    for f_idx in np.unique(form_pred):
        mask = form_pred == f_idx
        fname = formation_encoder.classes_[f_idx]
        if fname in small_models:
            sub_model, enc = small_models[fname]
            e2e_pred[mask] = enc.inverse_transform(predict_idx(sub_model, X_all[te][mask]))
        elif fname in single_class_map:
            e2e_pred[mask] = single_class_map[fname]
    valid = e2e_pred != -1
    y_num_test = num_all[te]

    global_nums = sorted(np.unique(num_all).tolist())
    alliance_label_names = [f"{n}-{num_to_name.get(n, '?')}" for n in global_nums]
    e2e_metrics = compute_metrics(y_num_test[valid], e2e_pred[valid])
    e2e_metrics["coverage"] = float(valid.mean()) if len(valid) else np.nan
    results.append({"level": "Alliance", "model": "HierarchicalEndToEnd", "split": "test",
                    **{k: v for k, v in e2e_metrics.items() if k != "coverage"}})

    labels = global_nums
    reports.append("\n[TF] Alliance 层次式端到端 test\n"
                   + classification_report(y_num_test[valid], e2e_pred[valid],
                                            labels=labels, target_names=alliance_label_names,
                                            zero_division=0)
                   + "\nconfusion_matrix:\n"
                   + str(confusion_matrix(y_num_test[valid], e2e_pred[valid], labels=labels))
                   + f"\ncoverage={e2e_metrics['coverage']:.4f}\n")

    # ---------- 诊断：给定真实 Formation 时 Alliance 的上界 ----------
    oracle_pred = np.full(len(te), -1, dtype=np.int64)
    oracle_form = formation_encoder.transform(form_all[te])
    for f_idx in np.unique(oracle_form):
        mask = oracle_form == f_idx
        fname = formation_encoder.classes_[f_idx]
        if fname in small_models:
            sub_model, enc = small_models[fname]
            oracle_pred[mask] = enc.inverse_transform(predict_idx(sub_model, X_all[te][mask]))
        elif fname in single_class_map:
            oracle_pred[mask] = single_class_map[fname]
    ok = oracle_pred != -1
    oracle_metrics = compute_metrics(y_num_test[ok], oracle_pred[ok])
    results.append({"level": "AllianceOracleFormation", "model": "OracleFormation",
                    "split": "test", **oracle_metrics})
    print(f"Alliance 端到端: OA={e2e_metrics['accuracy']:.4f} "
          f"[{e2e_metrics['oa_ci_low']:.3f}-{e2e_metrics['oa_ci_high']:.3f}], "
          f"Macro-F1={e2e_metrics['macro_f1']:.4f}, 覆盖={e2e_metrics['coverage']:.4f}, "
          f"n={e2e_metrics['n']}/{len(te)}")
    print(f"Alliance(真实 Formation 上界): OA={oracle_metrics['accuracy']:.4f}, "
          f"Macro-F1={oracle_metrics['macro_f1']:.4f}")

    # ---------- 保存 ----------
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(out_dir / "metrics_tf.csv", index=False, encoding="utf-8-sig")

    split_df = df[["Index", "X", "Y", "Formation", "num"]].copy()
    split_df["split_inner"] = "train"
    split_df.loc[va, "split_inner"] = "inner_val"
    split_df.loc[te, "split_inner"] = "test"
    split_df.to_csv(out_dir / "split_tf.csv", index=False, encoding="utf-8-sig")

    (mapping.drop_duplicates("num")[["num", "Alliance", "Eng_Alliance", "Formation"]]
     .sort_values("num")).to_csv(out_dir / "alliance_index.csv", index=False, encoding="utf-8-sig")

    with open(out_dir / "reports_tf.txt", "w", encoding="utf-8") as f:
        f.write("".join(reports))

    return metrics_df


def compare_with_pytorch(tf_metrics, pt_summary_csv, out_dir):
    """生成 TensorFlow 与 PyTorch 的对比表（PyTorch 使用 results1202 的汇总）。"""
    if not Path(pt_summary_csv).exists():
        print(f"[提示] 未找到 PyTorch 汇总 {pt_summary_csv}，跳过对比")
        return None
    pt = pd.read_csv(pt_summary_csv, encoding="utf-8-sig")

    def get_pt(mode, model, split):
        row = pt[(pt["mode"] == mode) & (pt["model"] == model) & (pt["split"] == split)]
        return row.iloc[0] if len(row) else None

    tf_row = {
        "Formation": tf_metrics[(tf_metrics["level"] == "Formation")
                                & (tf_metrics["model"] == "Formation")
                                & (tf_metrics["split"] == "test")].iloc[0],
        "Alliance": tf_metrics[(tf_metrics["level"] == "Alliance")
                               & (tf_metrics["model"] == "HierarchicalEndToEnd")].iloc[0],
    }

    rows = []
    for level, pt_model in [("Formation", "Formation"), ("Alliance", "HierarchicalEndToEnd")]:
        p_s = get_pt("stratified", pt_model, "test")
        p_b = get_pt("spatial", pt_model, "test")
        t = tf_row[level]
        rows.append({
            "level": level,
            "pytorch_stratified_OA": None if p_s is None else p_s["accuracy"],
            "pytorch_spatial_OA": None if p_b is None else p_b["accuracy"],
            "tensorflow_same_test_OA": t["accuracy"],
            "delta_TF_minus_PT_stratified": None if p_s is None else t["accuracy"] - p_s["accuracy"],
            "pytorch_stratified_macroF1": None if p_s is None else p_s["macro_f1"],
            "pytorch_spatial_macroF1": None if p_b is None else p_b["macro_f1"],
            "tensorflow_same_test_macroF1": t["macro_f1"],
            "delta_macroF1": None if p_s is None else t["macro_f1"] - p_s["macro_f1"],
            "n_test": int(t["n"]),
        })
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(Path(out_dir) / "comparison_pytorch_vs_tf.csv",
                  index=False, encoding="utf-8-sig")

    print("\n===== TensorFlow vs PyTorch =====")
    for r in rows:
        print(f"[{r['level']}]")
        print(f"  PyTorch  分层随机 test OA={r['pytorch_stratified_OA']:.4f}, "
              f"Macro-F1={r['pytorch_stratified_macroF1']:.4f}")
        print(f"  PyTorch  空间分块 test OA={r['pytorch_spatial_OA']:.4f}, "
              f"Macro-F1={r['pytorch_spatial_macroF1']:.4f}")
        print(f"  TensorFlow 同一测试集 OA={r['tensorflow_same_test_OA']:.4f} "
              f"(Δ={r['delta_TF_minus_PT_stratified']:+.4f}), "
              f"Macro-F1={r['tensorflow_same_test_macroF1']:.4f} "
              f"(Δ={r['delta_macroF1']:+.4f})")
    return cmp_df


# ==================== 入口 ====================
if __name__ == "__main__":
    print(f"TensorFlow: {tf.__version__} | Keras: {getattr(tf.keras, '__version__', 'n/a')}")
    print(f"devices: {[d.device_type for d in tf.config.list_physical_devices()]}")
    print(f"seed: {SEED}")
    print(f"CONFIG: {CONFIG}")

    BASE_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = BASE_DIR.parents[3]  # .../Eurasia_code
    RESULT_DIR = Path(os.environ.get(
        "TF_RESULT_DIR", str(PROJECT_ROOT / "results" / "20261202_dnn_tensorflow")))
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    data_dir = PROJECT_ROOT / "traindata"
    train_csv = Path(os.environ.get("TRAIN_CSV", str(data_dir / "XJtraindata20250626_2.csv")))
    mapping_csv = data_dir / "XJtraindata20250626_2_class_mapping.csv"
    shared_split = Path(os.environ.get(
        "SHARED_SPLIT_CSV",
        str(PROJECT_ROOT / "results" / "20261202_dnn_pytorch" / "split_stratified.csv")))
    if os.environ.get("MAX_EPOCHS"):
        CONFIG["max_epochs"] = int(os.environ["MAX_EPOCHS"])

    df, feature_cols, mapping = load_data(train_csv, mapping_csv)
    split, split_desc = make_split(df, shared_split, test_ratio=0.2)
    te = np.where(split == "test")[0]
    tr_pool = np.where(split == "train")[0]
    tr, va = carve_inner_val(tr_pool, df["num"].to_numpy(), CONFIG["inner_val_ratio"], SEED)
    print(f"测试集占比: {len(te) / len(df):.4f}")
    describe_split(df, split, tr, va, te, split_desc)

    tf_metrics = run_experiment(df, feature_cols, split, mapping, RESULT_DIR)
    print("\n===== TensorFlow 精度汇总 =====")
    print(tf_metrics.to_string(index=False))

    compare_with_pytorch(
        tf_metrics,
        PROJECT_ROOT / "results" / "20261202_dnn_pytorch" / "metrics_summary.csv",
        RESULT_DIR)
    print(f"\n输出目录: {RESULT_DIR}")
