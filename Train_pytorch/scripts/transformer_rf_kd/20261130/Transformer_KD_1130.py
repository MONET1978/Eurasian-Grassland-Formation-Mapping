# -*- coding: utf-8 -*-
"""
Transformer_KD_1130.py —— 知识蒸馏（KD）：4 层 DNN 当 teacher → FT-Transformer 当 student

【设计依据】
上一轮公平对比（同一空间 5 折块外 OOF）发现 4 层 DNN 泛化略优于 FT-Transformer：
    Formation: DNN 0.507 vs Transformer 0.454
    Alliance : DNN 0.362 vs Transformer 0.259
经典 KD（Hinton et al. 2015）能把 teacher 的"软标签/类间相似结构"迁移给 student。
本脚本检验：把 DNN 的知识蒸馏进 Transformer，能否缩小/反超这一差距。

【协议完全复刻 Transformer_1130.py】
- 相同 KMeans 空间 5 折、相同 monitor 切分、相同 SEED/CONFIG、相同"仅训练折拟合 scaler"。
- teacher：formation 用 9 类 MLP、alliance 用 32 类 MLP，均在训练折上训练（结构同 DNN_4）。
- student：层次化 FT-Transformer，两个 head 同时做 KD。
- 损失：loss = (1-α)·CE_hard + α·T²·KL(student‖teacher)（α=0.5, T=2）。

【不污染既有成果】
不改动任何原有文件；仅新增本脚本，并把结果写到 results/distill/。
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
import Transformer_1130 as T  # noqa: E402  复用数据加载、模型、权重、切分

DEVICE = T.DEVICE
CONFIG = T.CONFIG
SEED = T.SEED
KD = {"alpha": 0.5, "temperature": 2.0}
OUT_DIR = PROJECT_ROOT / "results" / "distill"


# ----------------------------------------------------------------------------
# 4 层 DNN teacher（结构复刻 DNN_4_pytorch_mac.py）
# ----------------------------------------------------------------------------
class MLP(nn.Module):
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


def train_flat(model, x_tr, y_tr, x_mon, y_mon, w, teacher_soft=None, teacher_soft_mon=None):
    """训练单输出 MLP；teacher_soft 非空时启用 KD。返回训练好的模型。"""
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
            loss = ce(logits, y_tr[idx])
            if teacher_soft is not None:
                kd = F.kl_div(F.log_softmax(logits / Tt, 1), teacher_soft[idx],
                              reduction="batchmean") * (Tt * Tt)
                loss = (1 - a) * loss + a * kd
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x_mon)
            mon = ce(logits, y_mon)
            if teacher_soft_mon is not None:
                kd = F.kl_div(F.log_softmax(logits / Tt, 1), teacher_soft_mon,
                              reduction="batchmean") * (Tt * Tt)
                mon = (1 - a) * mon + a * kd
            mon = mon.item()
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
def teacher_probs(model, x):
    model.eval()
    return F.softmax(model(x), dim=1)


# ----------------------------------------------------------------------------
# Transformer student + 双 head KD 训练
# ----------------------------------------------------------------------------
def train_transformer_kd(model, x_tr, yf_tr, ya_tr, x_mon, yf_mon, ya_mon, wf, wa,
                         tf_tr, ta_tr, tf_mon, ta_mon):
    ce_f = nn.CrossEntropyLoss(weight=wf.to(DEVICE))
    ce_a = nn.CrossEntropyLoss(weight=wa.to(DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=CONFIG["lr_patience"])
    Tt, a = KD["temperature"], KD["alpha"]
    lf_w, la_w = CONFIG["lambda_formation"], CONFIG["lambda_alliance"]
    best, best_state, p, n = float("inf"), None, 0, x_tr.size(0)

    for _ in range(CONFIG["max_epochs"]):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, CONFIG["batch_size"]):
            idx = perm[i:i + CONFIG["batch_size"]]
            opt.zero_grad()
            lf, la = model(x_tr[idx])
            hard = lf_w * ce_f(lf, yf_tr[idx]) + la_w * ce_a(la, ya_tr[idx])
            kl_f = F.kl_div(F.log_softmax(lf / Tt, 1), tf_tr[idx], reduction="batchmean") * (Tt * Tt)
            kl_a = F.kl_div(F.log_softmax(la / Tt, 1), ta_tr[idx], reduction="batchmean") * (Tt * Tt)
            loss = (1 - a) * hard + a * (lf_w * kl_f + la_w * kl_a)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            lf, la = model(x_mon)
            hard = lf_w * ce_f(lf, yf_mon) + la_w * ce_a(la, ya_mon)
            kl_f = F.kl_div(F.log_softmax(lf / Tt, 1), tf_mon, reduction="batchmean") * (Tt * Tt)
            kl_a = F.kl_div(F.log_softmax(la / Tt, 1), ta_mon, reduction="batchmean") * (Tt * Tt)
            mon = ((1 - a) * hard + a * (lf_w * kl_f + la_w * kl_a)).item()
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


def main():
    mapping_csv = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2_class_mapping.csv"
    train_csv = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2.csv"
    class_mapping = pd.read_csv(mapping_csv, encoding="utf-8-sig")
    (X, yf, ya, coord, feature_cols, group_ids, group_names,
     fe_enc, ae_enc) = T.load_and_prepare_data(train_csv, class_mapping)

    nf, na, n = len(fe_enc.classes_), len(ae_enc.classes_), X.shape[0]
    n_groups = len(group_names)

    # 与基线完全一致的空间分块
    coord_scaled = StandardScaler().fit_transform(coord)
    folds = KMeans(n_clusters=CONFIG["n_folds"], n_init=10, random_state=SEED).fit_predict(coord_scaled)
    print(f"[空间分块] 各块样本数: {np.bincount(folds).tolist()}", flush=True)

    oof_f = np.zeros(n, dtype=np.int64)
    oof_a = np.zeros(n, dtype=np.int64)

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

        # ---- 训练 DNN teacher（formation + alliance 各一个 MLP） ----
        wf_tr = T.balanced_weights(yf[tr_idx], nf)
        wa_tr = T.balanced_weights(ya[tr_idx], na)
        t_f = train_flat(MLP(X.shape[1], nf).to(DEVICE), x_tr, yf_tr, x_mon, yf_mon, wf_tr)
        t_a = train_flat(MLP(X.shape[1], na).to(DEVICE), x_tr, ya_tr, x_mon, ya_mon, wa_tr)
        tf_tr = teacher_probs(t_f, x_tr)
        ta_tr = teacher_probs(t_a, x_tr)
        tf_mon = teacher_probs(t_f, x_mon)
        ta_mon = teacher_probs(t_a, x_mon)

        # ---- 训练 Transformer student（KD） ----
        student = T.build_model(X.shape[1], group_ids, n_groups, nf, na).to(DEVICE)
        student = train_transformer_kd(student, x_tr, yf_tr, ya_tr, x_mon, yf_mon, ya_mon,
                                       wf_tr, wa_tr, tf_tr, ta_tr, tf_mon, ta_mon)

        pf, pa = T.predict(student, x_val, DEVICE)
        oof_f[val_idx], oof_a[val_idx] = pf, pa
        print(f"[KD Fold {k}] Formation acc={accuracy_score(yf[val_idx], pf):.4f} "
              f"Alliance acc={accuracy_score(ya[val_idx], pa):.4f}", flush=True)

    res = {
        "method": "Transformer(student) <- DNN(teacher), KD",
        "alpha": KD["alpha"], "temperature": KD["temperature"],
        "formation": {
            "oof_acc": float(accuracy_score(yf, oof_f)),
            "oof_macro_f1": float(f1_score(yf, oof_f, average="macro", zero_division=0)),
            "oof_weighted_f1": float(f1_score(yf, oof_f, average="weighted", zero_division=0)),
        },
        "alliance": {
            "oof_acc": float(accuracy_score(ya, oof_a)),
            "oof_macro_f1": float(f1_score(ya, oof_a, average="macro", zero_division=0)),
            "oof_weighted_f1": float(f1_score(ya, oof_a, average="weighted", zero_division=0)),
        },
    }
    print("\n===== Transformer + KD (teacher=DNN) OOF =====")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "kd_transformer_results.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[保存] 结果已写入 {OUT_DIR / 'kd_transformer_results.json'}")


if __name__ == "__main__":
    main()
