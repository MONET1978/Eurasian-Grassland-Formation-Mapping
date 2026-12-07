# -*- coding: utf-8 -*-
"""
================================================================================
Transformer_1130.py —— 新疆 250m 草地群系(Alliance)/植被型(Formation) 分类制图
FT-Transformer（Feature Tokenizer + Transformer）训练与评估脚本
作者: Brinley Hong    日期: 2026-11-30
================================================================================

【方法选型依据（有理有据）】
本课题输入是一张"多源遥感特征样本表"：1391 个采样点 × 315 维特征，特征来自
多源产品（植被指数 EVI/NDVI、叶面积 LAI、光合 FPAR/GPP、地表温度 LST、蒸散 aet、
降水 PR、土壤水 SOIL、地表反射率 SR、地形 Aspect/DSM/Slope），并带两个层级标签：
  - Formation（植被型 / 大类，9 类）
  - Alliance（群系 / 小类，32 类，num 0~31）
特征本质是"异构表格数据 + 每条特征有明确物理语义 + 层次化标签"，因此选用：

1) FT-Transformer（Gorishniy et al., NeurIPS 2021, "Revisiting Deep Learning
   Models for Tabular Data"）：把每条特征投影成 token，再用自注意力在"特征级"
   建模特征间交互，是表格数据 Transformer 的代表方法，泛化能力强、可扩展。
2) 知识引导（Knowledge-guided）：把 315 维特征按物理语义分为 13 组
   （AET/Aspect/DSM/Slope/EVI/FPAR/LAI/LST/NDVI/PR/SOIL/GPP/SR），注入可学习的
   "特征组嵌入"，让模型知道哪些 token 属于同一物理量，从而共享统计结构。
3) 层次化分类头（Hierarchical head）：同一主干同时输出 Formation(粗) 与
   Alliance(细) 两个 logits，联合加权交叉熵训练，利用"群系→植被型"的分类学先验。
4) 空间分块交叉验证（Spatial block CV）：按经纬度 KMeans 分成 5 个空间块做
   5 折交叉验证，评估"块外"泛化，避免随机切分因空间自相关而高估精度
   （Ploton et al. 2020; Roberts et al. 2017; 遥感大尺度制图最佳实践）。
5) 组置换重要性（Group permutation importance）：量化每组特征对精度的贡献，
   给出可解释性证据。

【数据组织与特征特性】
- 315 维特征列 = 除 Index/Alliance/X/Y 之外的所有列，严格保持 CSV 原始列顺序。
- 按命名前缀自动归类到 13 个语义组（见 GROUP_RULES）。
- 数值标准化：每维 z-score，只在训练折上拟合 StandardScaler，再原样应用到
  验证/测试（避免归一化信息泄漏）。
- 标签：Alliance 用 num(0~31) 编码，Formation 用 LabelEncoder 编码；二者均保存。

【产物】
- 打印 + 日志：空间 5 折 OOF 精度/宏 F1、混淆矩阵、per-class 报告、组置换重要性。
- 保存最终部署模型（全量训练）到 models{date}/transformer/。
================================================================================
"""

import os

# macOS 上 numpy/sklearn/torch 的 libomp 可能重复加载导致崩溃，先设置环境变量兜底
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import datetime
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ----------------------------------------------------------------------------
# 随机种子（注：MPS 上无法保证 bitwise 确定性，但可保证切分/初始化可复现）
# ----------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 设备：优先 MPS（Apple Silicon），否则 CPU；本机已有 MPS
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
if DEVICE.type == "mps":
    torch.mps.manual_seed(SEED)

# ----------------------------------------------------------------------------
# 超参数集中管理
# ----------------------------------------------------------------------------
CONFIG = {
    # 模型结构
    "d_token": 32,          # 特征 token 嵌入维度
    "n_heads": 4,           # 多头注意力头数（需整除 d_token）
    "n_layers": 3,          # Transformer encoder 层数
    "ffn_dim": 128,         # 前馈层维度
    "dropout": 0.1,         # Dropout 概率
    # 优化
    "lr": 1e-3,             # 学习率
    "weight_decay": 1e-4,   # AdamW 权重衰减（L2）
    "batch_size": 64,
    "max_epochs": 400,      # 最大轮数
    "early_stop_patience": 30,  # 早停耐心（按 monitor 损失）
    "lr_patience": 10,      # 学习率衰减耐心
    # 层次化损失权重：Alliance(细) 为主目标，Formation(粗) 为辅
    "lambda_formation": 0.3,
    "lambda_alliance": 1.0,
    # 评估
    "n_folds": 5,           # 空间分块交叉验证折数
    "monitor_frac": 0.15,   # 训练折内再切出早停 monitor 的比例
}

# ----------------------------------------------------------------------------
# 特征语义分组（知识引导）：前缀 -> 物理量名
# 顺序无关（前缀互不重叠），用于把 315 维特征归类到 13 组
# ----------------------------------------------------------------------------
GROUP_RULES = [
    ("aet",    "AET"),     # 实际蒸散量（气候/水分）
    ("aspect", "Aspect"),  # 坡向（地形/静态）
    ("dsm",    "DSM"),     # 数字表面模型（地形/静态）
    ("slope",  "Slope"),   # 坡度（地形/静态）
    ("evi",    "EVI"),     # 增强植被指数（植被/时序）
    ("fpar",   "FPAR"),    # 光合有效辐射吸收比（植被/时序）
    ("lai",    "LAI"),     # 叶面积指数（植被/时序）
    ("lst",    "LST"),     # 地表温度（气候/时序）
    ("ndvi",   "NDVI"),    # 归一化植被指数（植被/时序）
    ("pr",     "PR"),      # 降水（气候）
    ("soil",   "SOIL"),    # 土壤水（气候）
    ("gpp",    "GPP"),     # 总初级生产力（植被/时序）
    ("sr",     "SR"),      # 地表反射率 7 波段（光谱/时序）
]


def infer_feature_groups(feature_cols):
    """把特征列名映射到 13 个语义组，返回 (group_ids, group_names)。"""
    group_names = []
    group_ids = []
    for c in feature_cols:
        lc = c.lower()
        gname = "Other"
        for prefix, name in GROUP_RULES:
            if lc.startswith(prefix):
                gname = name
                break
        if gname not in group_names:
            group_names.append(gname)
        group_ids.append(group_names.index(gname))
    return group_ids, group_names


def group_column_indices(group_ids, group_names):
    """返回 {组名: [列下标列表]}，供组置换重要性使用。"""
    indices = {name: [] for name in group_names}
    for col_idx, gid in enumerate(group_ids):
        indices[group_names[gid]].append(col_idx)
    return indices


# ----------------------------------------------------------------------------
# 模型：FT-Transformer（Feature Tokenizer + Transformer + 层次化分类头）
# ----------------------------------------------------------------------------
class FeatureTokenizer(nn.Module):
    """把每条数值特征 x_f 投影为 token：x_f * W_f + b_f（W_f, b_f ∈ R^d_token）。"""

    def __init__(self, n_features, d_token):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias = nn.Parameter(torch.empty(n_features, d_token))
        nn.init.normal_(self.weight, std=0.01)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        # x: (B, F) -> (B, F, D)
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class HierarchicalFTTransformer(nn.Module):
    """FT-Transformer 主干 + 特征组嵌入 + 层次化(Formation/Alliance)双分类头。"""

    def __init__(self, n_features, group_ids, n_groups, n_formation, n_alliance,
                 d_token, n_heads, n_layers, ffn_dim, dropout):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        self.group_embed = nn.Embedding(n_groups, d_token)          # 特征组知识嵌入
        self.register_buffer("group_ids", torch.tensor(group_ids, dtype=torch.long))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_token)

        def head(out_dim):
            return nn.Sequential(
                nn.Linear(d_token, d_token), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_token, out_dim),
            )

        self.formation_head = head(n_formation)
        self.alliance_head = head(n_alliance)

    def forward(self, x):
        # x: (B, F)
        tokens = self.tokenizer(x)                                   # (B, F, D)
        tokens = tokens + self.group_embed(self.group_ids)           # 注入组语义 (B, F, D)
        cls = self.cls_token.expand(x.size(0), -1, -1)               # (B, 1, D)
        tokens = torch.cat([cls, tokens], dim=1)                     # (B, 1+F, D)
        out = self.encoder(tokens)                                   # (B, 1+F, D)
        cls_out = self.norm(out[:, 0])                               # (B, D)
        return self.formation_head(cls_out), self.alliance_head(cls_out)


def build_model(n_features, group_ids, n_groups, n_formation, n_alliance):
    return HierarchicalFTTransformer(
        n_features=n_features, group_ids=group_ids, n_groups=n_groups,
        n_formation=n_formation, n_alliance=n_alliance,
        d_token=CONFIG["d_token"], n_heads=CONFIG["n_heads"], n_layers=CONFIG["n_layers"],
        ffn_dim=CONFIG["ffn_dim"], dropout=CONFIG["dropout"],
    )


# ----------------------------------------------------------------------------
# 数据读取与预处理
# ----------------------------------------------------------------------------
def load_and_prepare_data(train_csv, class_mapping):
    """读取训练表，合并层次标签，返回 (X, y_formation, y_alliance, feature_cols, group_ids, group_names, encoders)。"""
    META_COLS = ["Index", "Alliance", "X", "Y"]
    df = pd.read_csv(train_csv, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"训练表 {train_csv} 为空")

    # 左连接补全 Formation / num；映射表 Alliance 一一对应，不应膨胀行数
    if any(c not in df.columns for c in ["Formation", "num"]):
        n_before = len(df)
        df = df.merge(class_mapping[["Alliance", "num", "Formation"]], on="Alliance", how="left")
        if len(df) != n_before:
            raise ValueError("映射表 Alliance 存在重复，导致样本膨胀")

    # 特征列 = 除元数据列与标签列之外的所有列，严格保持 CSV 原始顺序
    feature_cols = [c for c in df.columns if c not in META_COLS + ["Formation", "num"]]
    if not feature_cols:
        raise ValueError("未找到特征列")

    # 标签缺失清洗（正常情况下不触发）
    n_missing = int(df["Formation"].isna().sum() + df["num"].isna().sum())
    if n_missing:
        print(f"[警告] 有 {n_missing} 个标签缺失（Alliance 未匹配映射表），将删除对应样本")
        df = df.dropna(subset=["Formation", "num"]).reset_index(drop=True)

    bad_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if bad_cols:
        raise ValueError(f"存在非数值特征列: {bad_cols}")

    X = df[feature_cols].to_numpy(dtype=np.float32)
    coord = df[["X", "Y"]].to_numpy(dtype=np.float32)

    formation_encoder = LabelEncoder()
    y_formation = formation_encoder.fit_transform(df["Formation"].astype(str))
    alliance_encoder = LabelEncoder()
    y_alliance = alliance_encoder.fit_transform(df["num"].astype(int))

    group_ids, group_names = infer_feature_groups(feature_cols)

    print(f"[数据] 样本数={len(X)}, 特征数={X.shape[1]}, 特征组={len(group_names)}")
    print(f"[数据] Formation 类别数={len(formation_encoder.classes_)}")
    print(f"[数据] Alliance 类别数={len(alliance_encoder.classes_)}")
    return X, y_formation, y_alliance, coord, feature_cols, group_ids, group_names, \
        formation_encoder, alliance_encoder


# ----------------------------------------------------------------------------
# 训练单折（返回按 monitor 损失早停后的最佳模型）
# ----------------------------------------------------------------------------
def train_model(model, x_train, yf_train, ya_train, x_mon, yf_mon, ya_mon,
                wf, wa, device):
    ce_f = nn.CrossEntropyLoss(weight=wf.to(device))
    ce_a = nn.CrossEntropyLoss(weight=wa.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=CONFIG["lr_patience"])

    best_loss = float("inf")
    best_state = None
    patience = 0
    n = x_train.size(0)

    for epoch in range(CONFIG["max_epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for i in range(0, n, CONFIG["batch_size"]):
            idx = perm[i:i + CONFIG["batch_size"]]
            xb, yfb, yab = x_train[idx], yf_train[idx], ya_train[idx]
            optimizer.zero_grad()
            logits_f, logits_a = model(xb)
            loss = CONFIG["lambda_formation"] * ce_f(logits_f, yfb) \
                 + CONFIG["lambda_alliance"] * ce_a(logits_a, yab)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * idx.size(0)
        epoch_loss /= n

        model.eval()
        with torch.no_grad():
            logits_f, logits_a = model(x_mon)
            mon_loss = (CONFIG["lambda_formation"] * ce_f(logits_f, yf_mon)
                        + CONFIG["lambda_alliance"] * ce_a(logits_a, ya_mon)).item()
        scheduler.step(mon_loss)

        if mon_loss < best_loss:
            best_loss = mon_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= CONFIG["early_stop_patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    logits_f, logits_a = model(x.to(device))
    return logits_f.argmax(1).cpu().numpy(), logits_a.argmax(1).cpu().numpy()


def balanced_weights(y, n_classes):
    """balanced 类别权重；对训练折内未出现的类别置 0（交叉熵 weight=0 即忽略该类）。

    不能用 sklearn.compute_class_weight：当某折缺失稀有类时它会除以 0 得到 inf。
    """
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes, dtype=np.float64)
    mask = counts > 0
    weights[mask] = len(y) / (n_classes * counts[mask])
    return torch.tensor(weights, dtype=torch.float32)


def safe_train_monitor_split(tr_idx, y_alliance, test_size, seed):
    """在训练折内切出早停 monitor；按 alliance 分层，稀有类样本不足时退化为随机切分。"""
    try:
        return train_test_split(tr_idx, test_size=test_size, random_state=seed,
                                stratify=y_alliance[tr_idx])
    except ValueError:
        return train_test_split(tr_idx, test_size=test_size, random_state=seed)


def metric_summary(y_true, y_pred, target_names, name):
    labels = list(range(len(target_names)))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"\n===== {name} =====")
    print(f"accuracy={acc:.4f}  macro-F1={macro_f1:.4f}  weighted-F1={weighted_f1:.4f}")
    print(classification_report(y_true, y_pred, labels=labels,
                                target_names=target_names, zero_division=0))
    return acc, macro_f1, weighted_f1


# ----------------------------------------------------------------------------
# 组置换重要性（可解释性）
# ----------------------------------------------------------------------------
@torch.no_grad()
def permutation_importance_groups(model, x_val, ya_val, group_col_indices, device):
    model.eval()
    base_acc = (model(x_val)[1].argmax(1) == ya_val).float().mean().item()
    n = x_val.size(0)
    importances = {}
    for gname, cols in group_col_indices.items():
        if not cols:
            continue
        x_perm = x_val.clone()
        for c in cols:
            x_perm[:, c] = x_perm[torch.randperm(n, device=device), c]
        perm_acc = (model(x_perm)[1].argmax(1) == ya_val).float().mean().item()
        importances[gname] = base_acc - perm_acc
    return base_acc, importances


# ----------------------------------------------------------------------------
# 空间分块交叉验证
# ----------------------------------------------------------------------------
def spatial_block_cv(X, y_formation, y_alliance, coord, group_ids, group_names,
                     encoders, formation_names, alliance_names, device):
    n_formation = len(encoders[0].classes_)
    n_alliance = len(encoders[1].classes_)
    n_features = X.shape[1]
    n_groups = len(group_names)
    n = X.shape[0]

    # KMeans 按经纬度聚成 n_folds 个空间块（先标准化坐标消除经纬度量纲差异）
    coord_scaled = StandardScaler().fit_transform(coord)
    kmeans = KMeans(n_clusters=CONFIG["n_folds"], n_init=10, random_state=SEED)
    folds = kmeans.fit_predict(coord_scaled)
    print(f"\n[空间分块] 各块样本数: {np.bincount(folds).tolist()}")

    # 累计 OOF（out-of-fold）预测，用于整体混淆矩阵与报告
    oof_f = np.zeros(n, dtype=np.int64)
    oof_a = np.zeros(n, dtype=np.int64)
    fold_acc_f, fold_acc_a = [], []

    for k in range(CONFIG["n_folds"]):
        val_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        # 训练折内再切出早停 monitor（按 alliance 分层；稀有类样本不足时退化为随机切分）
        tr_idx, mon_idx = safe_train_monitor_split(
            tr_idx, y_alliance, CONFIG["monitor_frac"], SEED + k)

        scaler = StandardScaler().fit(X[tr_idx])
        x_tr = torch.tensor(scaler.transform(X[tr_idx]), dtype=torch.float32, device=device)
        x_mon = torch.tensor(scaler.transform(X[mon_idx]), dtype=torch.float32, device=device)
        x_val = torch.tensor(scaler.transform(X[val_idx]), dtype=torch.float32, device=device)
        yf_tr = torch.tensor(y_formation[tr_idx], dtype=torch.int64, device=device)
        ya_tr = torch.tensor(y_alliance[tr_idx], dtype=torch.int64, device=device)
        yf_mon = torch.tensor(y_formation[mon_idx], dtype=torch.int64, device=device)
        ya_mon = torch.tensor(y_alliance[mon_idx], dtype=torch.int64, device=device)

        wf = balanced_weights(y_formation[tr_idx], n_formation)
        wa = balanced_weights(y_alliance[tr_idx], n_alliance)

        model = build_model(n_features, group_ids, n_groups, n_formation, n_alliance).to(device)
        model = train_model(model, x_tr, yf_tr, ya_tr, x_mon, yf_mon, ya_mon, wf, wa, device)

        pred_f, pred_a = predict(model, x_val, device)
        oof_f[val_idx] = pred_f
        oof_a[val_idx] = pred_a
        acc_f = accuracy_score(y_formation[val_idx], pred_f)
        acc_a = accuracy_score(y_alliance[val_idx], pred_a)
        fold_acc_f.append(acc_f)
        fold_acc_a.append(acc_a)
        print(f"[Fold {k}] 验证块样本={len(val_idx)}  Formation acc={acc_f:.4f}  Alliance acc={acc_a:.4f}")

        # 用第 0 折做组置换重要性
        if k == 0:
            imp_model = model
            imp_x_val = x_val
            imp_ya_val = torch.tensor(y_alliance[val_idx], dtype=torch.int64, device=device)
            imp_group_idx = group_column_indices(group_ids, group_names)

    print(f"\n[空间CV汇总] Formation  acc 均值={np.mean(fold_acc_f):.4f} ± {np.std(fold_acc_f):.4f}")
    print(f"[空间CV汇总] Alliance  acc 均值={np.mean(fold_acc_a):.4f} ± {np.std(fold_acc_a):.4f}")

    # 全样本 OOF 指标
    print("\n================ 空间交叉验证 OOF 评估（未见块上的预测）================")
    print(f"[基准] Formation 多数类占比={np.max(np.bincount(y_formation))/n:.4f}")
    print(f"[基准] Alliance  多数类占比={np.max(np.bincount(y_alliance))/n:.4f}")
    metric_summary(y_formation, oof_f, formation_names, "Formation (OOF)")
    metric_summary(y_alliance, oof_a, alliance_names, "Alliance (OOF)")

    # 组置换重要性
    base_acc, importances = permutation_importance_groups(
        imp_model, imp_x_val, imp_ya_val, imp_group_idx, device)
    print(f"\n===== 组置换重要性（Fold0 验证块，Alliance 基线 acc={base_acc:.4f}）=====")
    for gname, imp in sorted(importances.items(), key=lambda kv: -kv[1]):
        print(f"  {gname:8s}: Δacc={imp:+.4f}")
    return oof_f, oof_a, folds


# ----------------------------------------------------------------------------
# 最终部署模型：全量训练并保存
# ----------------------------------------------------------------------------
def train_and_save_final(X, y_formation, y_alliance, feature_cols, group_ids, group_names, encoders, save_dir):
    n_formation = len(encoders[0].classes_)
    n_alliance = len(encoders[1].classes_)
    n_features = X.shape[1]
    n_groups = len(group_names)
    n = X.shape[0]

    tr_idx, mon_idx = safe_train_monitor_split(
        np.arange(n), y_alliance, CONFIG["monitor_frac"], SEED)

    scaler = StandardScaler().fit(X[tr_idx])
    x_tr = torch.tensor(scaler.transform(X[tr_idx]), dtype=torch.float32, device=DEVICE)
    x_mon = torch.tensor(scaler.transform(X[mon_idx]), dtype=torch.float32, device=DEVICE)
    yf_tr = torch.tensor(y_formation[tr_idx], dtype=torch.int64, device=DEVICE)
    ya_tr = torch.tensor(y_alliance[tr_idx], dtype=torch.int64, device=DEVICE)
    yf_mon = torch.tensor(y_formation[mon_idx], dtype=torch.int64, device=DEVICE)
    ya_mon = torch.tensor(y_alliance[mon_idx], dtype=torch.int64, device=DEVICE)

    wf = balanced_weights(y_formation[tr_idx], n_formation)
    wa = balanced_weights(y_alliance[tr_idx], n_alliance)

    model = build_model(n_features, group_ids, n_groups, n_formation, n_alliance).to(DEVICE)
    model = train_model(model, x_tr, yf_tr, ya_tr, x_mon, yf_mon, ya_mon, wf, wa, DEVICE)

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
               save_dir / "fttransformer.pt")
    meta = {
        "formation_encoder": encoders[0],
        "alliance_encoder": encoders[1],
        "feature_cols": feature_cols,
        "group_names": group_names,
        "group_ids": group_ids,
        "scaler": scaler,
        "config": CONFIG,
    }
    with open(save_dir / "fttransformer_meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    print(f"\n[保存] 最终模型已保存到 {save_dir / 'fttransformer.pt'}")
    print(f"[保存] 编码器/归一化器/特征组信息已保存到 {save_dir / 'fttransformer_meta.pkl'}")
    return model


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"torch={torch.__version__}  device={DEVICE}  seed={SEED}")
    print(f"CONFIG={CONFIG}")

    BASE_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = BASE_DIR.parents[3]  # .../Eurasia_code
    train_csv = Path(os.environ.get(
        "TRAIN_CSV", str(PROJECT_ROOT / "traindata" / "XJtraindata20250626_2.csv")))
    mapping_csv = PROJECT_ROOT / "traindata" / "XJtraindata20250626_2_class_mapping.csv"

    class_mapping = pd.read_csv(mapping_csv, encoding="utf-8-sig")
    (X, y_formation, y_alliance, coord, feature_cols, group_ids, group_names,
     formation_encoder, alliance_encoder) = load_and_prepare_data(train_csv, class_mapping)

    # 人类可读的类别名（中文），用于评估报告
    formation_names = [str(c) for c in formation_encoder.classes_]
    num2name = dict(zip(class_mapping["num"], class_mapping["Alliance"]))
    alliance_names = [str(num2name.get(int(c), c)) for c in alliance_encoder.classes_]

    # 1) 空间分块交叉验证：评估块外泛化 + 组置换重要性
    oof_f, oof_a, folds = spatial_block_cv(
        X, y_formation, y_alliance, coord, group_ids, group_names,
        (formation_encoder, alliance_encoder), formation_names, alliance_names, DEVICE)

    # 2) 最终部署模型（全量训练并保存）
    save_date = datetime.datetime.now().strftime("%Y%m%d")
    model_dir = PROJECT_ROOT / "results" / f"transformer_{save_date}" / "transformer"
    train_and_save_final(X, y_formation, y_alliance, feature_cols, group_ids, group_names,
                         (formation_encoder, alliance_encoder), model_dir)

    print("\n[完成] 训练与评估全部结束。")
