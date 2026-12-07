# -*- coding: utf-8 -*-
"""
DNN_KD_1130.py —— 知识蒸馏（KD）：FT-Transformer 当 teacher → 4 层 DNN 当 student

【设计依据】
与 Transformer_KD_1130.py 对称：让 FT-Transformer（具备特征级自注意力、可输出
类间相似软标签）当 teacher，把软知识蒸馏进 4 层 DNN，检验 KD 能否进一步提升
DNN（其块外 OOF：Formation 0.507 / Alliance 0.362）的表现，或至少提供正则收益。

【协议完全复刻 Transformer_1130.py / 基线对比】
- 相同 KMeans 空间 5 折、相同 monitor 切分、相同 SEED/CONFIG、仅训练折拟合 scaler。
- teacher：层次化 FT-Transformer，用 T.train_model（hard CE）训练，两个 head 输出软概率。
- student：formation 用 9 类 MLP、alliance 用 32 类 MLP（结构复刻 DNN_4）。
- 损失：loss = (1-α)·CE_hard + α·T²·KL(student‖teacher)（α=0.5, T=2）。

【不污染既有成果】
不改动任何原有文件；仅新增本脚本，结果写到 results/distill/。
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
import Transformer_1130 as T  # noqa: E402

DEVICE = T.DEVICE
CONFIG = T.CONFIG
SEED = T.SEED
KD = {"alpha": 0.5, "temperature": 2.0}
OUT_DIR = PROJECT_ROOT / "results" / "distill"


class MLP(nn.Module):
    """4 层 DNN student（结构复刻 DNN_4_pytorch_mac.py）。"""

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


def train_flat_kd(model, x_tr, y_tr, x_mon, y_mon, w, t_tr, t_mon):
    """训练单输出 MLP，并用 teacher 软标签做 KD。"""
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
            kd = F.kl_div(F.log_softmax(logits / Tt, 1), t_tr[idx], reduction="batchmean") * (Tt * Tt)
            loss = (1 - a) * hard + a * kd
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x_mon)
            mon = (1 - a) * ce(logits, y_mon) + \
                  a * F.kl_div(F.log_softmax(logits / Tt, 1), t_mon, reduction="batchmean") * (Tt * Tt)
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
def split_probs(teacher, x):
    """取 FT-Transformer 两个 head 的软概率。"""
    teacher.eval()
    lf, la = teacher(x)
    return F.softmax(lf, dim=1), F.softmax(la, dim=1)


@torch.no_grad()
def pred_flat(model, x):
    model.eval()
    return model(x).argmax(1).cpu().numpy()


def main():
    mapping_csv = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2_class_mapping.csv"
    train_csv = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2.csv"
    class_mapping = pd.read_csv(mapping_csv, encoding="utf-8-sig")
    (X, yf, ya, coord, feature_cols, group_ids, group_names,
     fe_enc, ae_enc) = T.load_and_prepare_data(train_csv, class_mapping)

    nf, na, n = len(fe_enc.classes_), len(ae_enc.classes_), X.shape[0]
    n_groups = len(group_names)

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

        wf_tr = T.balanced_weights(yf[tr_idx], nf)
        wa_tr = T.balanced_weights(ya[tr_idx], na)

        # ---- 训练 Transformer teacher ----
        teacher = T.build_model(X.shape[1], group_ids, n_groups, nf, na).to(DEVICE)
        teacher = T.train_model(teacher, x_tr, yf_tr, ya_tr, x_mon, yf_mon, ya_mon,
                                wf_tr, wa_tr, DEVICE)
        tf_tr, ta_tr = split_probs(teacher, x_tr)
        tf_mon, ta_mon = split_probs(teacher, x_mon)

        # ---- 训练 DNN student（KD） ----
        s_f = train_flat_kd(MLP(X.shape[1], nf).to(DEVICE), x_tr, yf_tr, x_mon, yf_mon, wf_tr, tf_tr, tf_mon)
        s_a = train_flat_kd(MLP(X.shape[1], na).to(DEVICE), x_tr, ya_tr, x_mon, ya_mon, wa_tr, ta_tr, ta_mon)

        oof_f[val_idx] = pred_flat(s_f, x_val)
        oof_a[val_idx] = pred_flat(s_a, x_val)
        print(f"[KD Fold {k}] Formation acc={accuracy_score(yf[val_idx], oof_f[val_idx]):.4f} "
              f"Alliance acc={accuracy_score(ya[val_idx], oof_a[val_idx]):.4f}", flush=True)

    res = {
        "method": "DNN(student) <- FT-Transformer(teacher), KD",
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
    print("\n===== DNN + KD (teacher=Transformer) OOF =====")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "kd_dnn_results.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[保存] 结果已写入 {OUT_DIR / 'kd_dnn_results.json'}")


if __name__ == "__main__":
    main()
