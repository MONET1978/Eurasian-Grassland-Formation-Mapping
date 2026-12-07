# -*- coding: utf-8 -*-
"""
RF_KD_1130.py —— 知识蒸馏（KD）：随机森林(RF) 当 teacher → 4 层 DNN 当 student

【设计依据】
空间块外 OOF 表明 RF 是当前最强单模型：
    Formation: RF 0.5715 > DNN 0.5068 > FT-Transformer 0.4543
    Alliance : RF 0.4026 > DNN 0.3616 > FT-Transformer 0.2588
前面 DNN→Transformer 的 KD 已证明"教师强于学生时蒸馏有效"，那么把更强的 RF
作为教师蒸进 4 层 DNN，理论上应带来比 Transformer→DNN 更大的收益（后者教师更弱，
Alliance 上表现为负迁移）。

【与树模型的 KD 适配（关键差异）】
RF 没有 logits，只能给 predict_proba。且叶子投票使大量类别概率恰为 0，直接当
软标签几乎退化为 one-hot，丢失"类间相似"信息。因此对教师概率做温度软化：
    p_t^(1/T) / sum(p_t^(1/T))        T=2
等价于 log-prob 视角下 p_t 经 T 平滑，保留非零次类概率。
学生侧仍用 log_softmax(z/T)，蒸馏项乘 T²，与前面两个 KD 脚本口径一致。

【协议完全复刻】
- 同一 KMeans 空间 5 折、同一 monitor 切分、同一 SEED/CONFIG；
- RF teacher 超参直接复用 RF_1130.fit_rf（500 树 / sqrt / balanced_subsample），
  不做标准化（RF 对量纲不敏感，这是其基线协议）；
- student 输入仅在训练折拟合 StandardScaler（防泄漏）；
- 训练折、monitor 折、留出折的教师软标签均来自只见过训练折的 RF。

【不污染既有成果】
不改动任何原有文件；仅新增本脚本，结果写到 results/distill/rf_kd_dnn_results.json。
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[3]  # .../Eurasia_code
sys.path.insert(0, str(BASE))
import Transformer_1130 as T        # noqa: E402  数据加载 / 权重 / 切分 / 指标
import RF_1130 as R                 # noqa: E402  复用 RF 教师的全部超参

DEVICE = T.DEVICE
CONFIG = T.CONFIG
SEED = T.SEED
KD = {"alpha": 0.5, "temperature": 2.0}
OUT_DIR = PROJECT_ROOT / "results" / "distill"


class MLP(nn.Module):
    """4 层 DNN student（结构复刻 DNN_4_pytorch_mac.py / DNN_KD_1130.py）。"""

    def __init__(self, input_dim, num_classes, hidden_dims=(256, 128, 64, 32), dropout=0.3):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def rf_full_proba(rf, X, n_classes):
    """把 RF 的 predict_proba 对齐到全局类别空间。

    某个训练折可能缺稀有类，rf.classes_ 因此少于全局类别数，必须按 classes_ 回填列，
    否则 32 列错位会静默污染软标签。
    """
    out = np.zeros((len(X), n_classes), dtype=np.float32)
    raw = rf.predict_proba(X)
    out[:, rf.classes_.astype(int)] = raw.astype(np.float32)
    return out


def soften(p, temperature):
    """教师概率的温度软化：p^(1/T) 后归一化（零概率仍为零，不会产生 NaN）。"""
    q = np.power(np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0), 1.0 / temperature)
    s = q.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return (q / s).astype(np.float32)


def train_flat_kd(model, x_tr, y_tr, x_mon, y_mon, w, t_tr, t_mon):
    """训练单输出 MLP：loss = (1-α)·CE_hard + α·T²·KL(student‖teacher)。"""
    ce = nn.CrossEntropyLoss(weight=w.to(DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=CONFIG["lr_patience"])
    Tt, a = KD["temperature"], KD["alpha"]
    best, best_state, p, n = float("inf"), None, 0, x_tr.size(0)
    for _ in range(CONFIG["max_epochs"]):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, CONFIG["batch_size"]):
            idx = perm[i:i + CONFIG["batch_size"]]
            if idx.size(0) == 1 and i > 0:  # 单样本尾批会让 BatchNorm 报错
                continue
            opt.zero_grad()
            logits = model(x_tr[idx])
            hard = ce(logits, y_tr[idx])
            kd = F.kl_div(F.log_softmax(logits / Tt, 1), t_tr[idx],
                          reduction="batchmean") * (Tt * Tt)
            ((1 - a) * hard + a * kd).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x_mon)
            mon = ((1 - a) * ce(logits, y_mon)
                   + a * F.kl_div(F.log_softmax(logits / Tt, 1), t_mon,
                                  reduction="batchmean") * (Tt * Tt)).item()
        sched.step(mon)
        if mon < best:
            best, p = mon, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            p += 1
            if p >= CONFIG["early_stop_patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def pred_flat(model, x):
    model.eval()
    return model(x).argmax(1).cpu().numpy()


def task_metrics(y_true, y_pred):
    return {
        "oof_acc": float(accuracy_score(y_true, y_pred)),
        "oof_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "oof_weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def print_comparison(this_res):
    """把本次结果与已有的基线 / KD 结果并排打印（只读，不修改任何文件）。"""
    loaded = {}
    for name, p in [("RF (teacher)", PROJECT_ROOT / "results/rf/rf_results.json"),
                    ("Transformer+KD(←DNN)", PROJECT_ROOT / "results/distill/kd_transformer_results.json"),
                    ("DNN+KD(←Transformer)", PROJECT_ROOT / "results/distill/kd_dnn_results.json")]:
        if p.exists():
            try:
                loaded[name] = json.load(open(p, encoding="utf-8"))
            except Exception:
                pass

    # 基线（4层DNN / FT-Transformer）由同协议对比脚本产出，若存在则一并纳入
    cmp_path = Path("/tmp/compare_results.json")
    if cmp_path.exists():
        try:
            cmp = json.load(open(cmp_path, encoding="utf-8"))
            if "mlp" in cmp:
                loaded["4层DNN"] = cmp["mlp"]
            if "transformer" in cmp:
                loaded["FT-Transformer"] = cmp["transformer"]
        except Exception:
            pass
    loaded = {k: v for k, v in loaded.items() if isinstance(v, dict)}

    print("\n===== 横向对比（空间块外 OOF，同一分块协议） =====")
    print(f"{'模型':<24}{'Formation acc':>14}{'Formation mF1':>14}"
          f"{'Alliance acc':>13}{'Alliance mF1':>12}")
    extra = [("RF→DNN (本次 KD)", this_res)]
    for name, res in list(loaded.items()) + extra:
        f, a = res.get("formation", {}), res.get("alliance", {})
        if not f or not a:
            continue
        print(f"{name:<24}{f['oof_acc']:>14.4f}{f['oof_macro_f1']:>14.4f}"
              f"{a['oof_acc']:>13.4f}{a['oof_macro_f1']:>12.4f}")


def main():
    mapping_csv = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2_class_mapping.csv"
    train_csv = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2.csv"
    class_mapping = pd.read_csv(mapping_csv, encoding="utf-8-sig")
    (X, yf, ya, coord, feature_cols, group_ids, group_names,
     fe_enc, ae_enc) = T.load_and_prepare_data(train_csv, class_mapping)

    nf, na, n = len(fe_enc.classes_), len(ae_enc.classes_), X.shape[0]
    print(f"[KD] teacher=RandomForest, student=4层DNN, alpha={KD['alpha']}, T={KD['temperature']}")

    # 与基线完全一致的空间分块
    coord_scaled = StandardScaler().fit_transform(coord)
    folds = KMeans(n_clusters=CONFIG["n_folds"], n_init=10, random_state=SEED).fit_predict(coord_scaled)
    print(f"[空间分块] 各块样本数: {np.bincount(folds).tolist()}", flush=True)

    oof_f = np.zeros(n, dtype=np.int64)
    oof_a = np.zeros(n, dtype=np.int64)
    oof_rf_f = np.zeros(n, dtype=np.int64)   # 教师自身的 OOF，用于同轮对照
    oof_rf_a = np.zeros(n, dtype=np.int64)

    for k in range(CONFIG["n_folds"]):
        val_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        tr_idx, mon_idx = T.safe_train_monitor_split(tr_idx, ya, CONFIG["monitor_frac"], SEED + k)

        scaler = StandardScaler().fit(X[tr_idx])
        x_tr = torch.tensor(scaler.transform(X[tr_idx]), dtype=torch.float32, device=DEVICE)
        x_mon = torch.tensor(scaler.transform(X[mon_idx]), dtype=torch.float32, device=DEVICE)
        x_val = torch.tensor(scaler.transform(X[val_idx]), dtype=torch.float32, device=DEVICE)
        yf_tr = torch.tensor(yf[tr_idx], dtype=torch.int64, device=DEVICE)
        ya_tr = torch.tensor(ya[tr_idx], dtype=torch.int64, device=DEVICE)
        yf_mon = torch.tensor(yf[mon_idx], dtype=torch.int64, device=DEVICE)
        ya_mon = torch.tensor(ya[mon_idx], dtype=torch.int64, device=DEVICE)

        # ---- RF teacher：仅用训练折拟合，未标准化（与 RF_1130 基线一致） ----
        rf_f = R.fit_rf(X[tr_idx], yf[tr_idx], SEED + k)
        rf_a = R.fit_rf(X[tr_idx], ya[tr_idx], SEED + k)
        oof_rf_f[val_idx] = rf_f.predict(X[val_idx])
        oof_rf_a[val_idx] = rf_a.predict(X[val_idx])

        # 教师软标签（温度软化），只来自训练折训练出的 RF
        Tt = KD["temperature"]
        tf_tr = torch.tensor(soften(rf_full_proba(rf_f, X[tr_idx], nf), Tt), device=DEVICE)
        tf_mon = torch.tensor(soften(rf_full_proba(rf_f, X[mon_idx], nf), Tt), device=DEVICE)
        ta_tr = torch.tensor(soften(rf_full_proba(rf_a, X[tr_idx], na), Tt), device=DEVICE)
        ta_mon = torch.tensor(soften(rf_full_proba(rf_a, X[mon_idx], na), Tt), device=DEVICE)

        wf_tr = T.balanced_weights(yf[tr_idx], nf)
        wa_tr = T.balanced_weights(ya[tr_idx], na)

        # ---- DNN student（KD） ----
        s_f = train_flat_kd(MLP(X.shape[1], nf).to(DEVICE),
                            x_tr, yf_tr, x_mon, yf_mon, wf_tr, tf_tr, tf_mon)
        s_a = train_flat_kd(MLP(X.shape[1], na).to(DEVICE),
                            x_tr, ya_tr, x_mon, ya_mon, wa_tr, ta_tr, ta_mon)

        oof_f[val_idx] = pred_flat(s_f, x_val)
        oof_a[val_idx] = pred_flat(s_a, x_val)
        print(f"[KD Fold {k}] student Formation acc={accuracy_score(yf[val_idx], oof_f[val_idx]):.4f} "
              f"Alliance acc={accuracy_score(ya[val_idx], oof_a[val_idx]):.4f} | "
              f"teacher Formation acc={accuracy_score(yf[val_idx], oof_rf_f[val_idx]):.4f} "
              f"Alliance acc={accuracy_score(ya[val_idx], oof_rf_a[val_idx]):.4f}", flush=True)

    res = {
        "method": "DNN(student) <- RandomForest(teacher), KD",
        "alpha": KD["alpha"], "temperature": KD["temperature"],
        "teacher_config": {k: R.CONFIG[k] for k in
                           ("n_estimators", "max_features", "min_samples_leaf", "class_weight")},
        "formation": task_metrics(yf, oof_f),
        "alliance": task_metrics(ya, oof_a),
        "teacher_same_run": {
            "formation": task_metrics(yf, oof_rf_f),
            "alliance": task_metrics(ya, oof_rf_a),
        },
    }
    print("\n===== RF -> DNN (KD) OOF =====")
    print(json.dumps({k: v for k, v in res.items() if k != "teacher_config"},
                     ensure_ascii=False, indent=2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "rf_kd_dnn_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[保存] 结果已写入 {OUT_DIR / 'rf_kd_dnn_results.json'}")

    print_comparison(res)


if __name__ == "__main__":
    main()
