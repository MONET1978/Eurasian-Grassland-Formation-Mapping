#------DNN_4_pytorch_mac1202.py------
#------2026_12_02_Brinley_Hong------
# 本脚本在 DNN_4_pytorch_mac.py 的基础上只做三件事：
#   1) 切分训练集/验证集/测试集，提供“分层随机”与“空间分块”两种切分模式（两种都跑）
#   2) 早停与学习率衰减改为监控“验证集损失”，不再用训练集损失早停
#   3) 输出验证集/测试集的样本外精度，并与旧脚本（DNN_4_pytorch_mac.py）的样本内精度对比出图
# 其余网络结构、Focal Loss、L2 正则、优化器等均保持与原脚本一致，保证可比性。
import datetime  # 导入日期时间模块
import glob  # 通配符匹配文件路径（预留）
import os  # 读写环境变量及路径操作
import pickle  # 序列化保存 LabelEncoder
import random  # Python 内置随机种子
from pathlib import Path  # 面向对象路径处理


# rasterio 仅在推理/坐标变换时需要，训练阶段不使用
try:
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import transform
except ModuleNotFoundError:
    rasterio = None
    CRS = None
    transform = None
    print("[提示] 未安装 rasterio，训练流程不受影响；仅推理/坐标变换功能不可用")
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (  # 评估指标
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neighbors import NearestNeighbors  # 空间泄漏诊断用

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

#随机种子参数42
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

#检测设备：仅在 macOS Apple Silicon 的 MPS 上运行
_mps = getattr(torch.backends, "mps", None)
if _mps is None or not _mps.is_available():
    raise RuntimeError("未检测到可用的 MPS 后端：请在 Apple Silicon macOS 上运行本脚本")
DEVICE = torch.device("mps")
torch.mps.manual_seed(SEED)

#把 Keras 里的超参集中成字典（与原脚本完全一致，另加切分相关参数）
CONFIG = {
    "hidden_dims": [256, 128, 64, 32],
    "dropout": 0.3,
    "l2": 0.001,
    "bn_momentum": 0.01,
    "bn_eps": 1e-3,
    "lr": 1e-3,
    "adam_eps": 1e-7,
    "batch_size": 64,
    "max_epochs": 500,
    "early_stop_patience": 30,
    "early_stop_mode": "min",
    "early_stop_best": True,
    "early_stop_verbose": 1,
    "lr_patience": 10,
    "lr_factor": 0.5,
    "focal_gamma": 2,
    "focal_alpha": 0.25,
    # ---- 新增：切分与评估 ----
    "val_ratio": 0.2,       # 验证集比例
    "test_ratio": 0.2,      # 测试集比例
    "spatial_block_deg": 0.5,  # 空间分块边长（度），0.5° 约 50 km
    "eval_batch_size": 512,    # 评估前向的批大小
}

#旧脚本（DNN_4_pytorch_mac.py）在“全量 1391 样本”上的样本内精度，
#来源：train_log/train_20261130_1654.log，仅用于对比图，不是本次重新训练的结果
OLD_INSAMPLE_4LAYER_DNN = {
    "Formation": {"accuracy": 0.7980, "macro_f1": 0.8118, "n": 1391},
    "TussokSteppe": {"accuracy": 0.9913, "macro_f1": 0.9921, "n": 231},
    "TussokMeadow": {"accuracy": 0.9683, "macro_f1": 0.9741, "n": 63},
    "Semi-ArborandShurbDesert": {"accuracy": 1.0000, "macro_f1": 1.0000, "n": 155},
    "Semi-ShurbandHerbDesert": {"accuracy": 0.9781, "macro_f1": 0.9827, "n": 366},
    "RhizomeMeadow": {"accuracy": 1.0000, "macro_f1": 1.0000, "n": 178},
}

#图里使用的模型显示名（英文，避免 matplotlib 中文字体缺失）
DISPLAY_NAME = {
    "Formation": "Formation\n(9 classes)",
    "TussokSteppe": "Tussok\nSteppe",
    "TussokMeadow": "Tussok\nMeadow",
    "Semi-ArborandShurbDesert": "Semi-Arbor &\nShrub Desert",
    "Semi-ShurbandHerbDesert": "Semi-Shrub &\nHerb Desert",
    "RhizomeMeadow": "Rhizome\nMeadow",
}


#定义MLP模型
class MLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dims, dropout, bn_momentum, bn_eps):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim, momentum=bn_momentum, eps=bn_eps))
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def build_model(input_dim, num_classes):
    return MLP(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=CONFIG["hidden_dims"],
        dropout=CONFIG["dropout"],
        bn_momentum=CONFIG["bn_momentum"],
        bn_eps=CONFIG["bn_eps"],
    )


#定义MultiCategoryFocalLoss损失函数（与原脚本一致）
class MultiCategoryFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, class_weights=None, epsilon=1e-7):
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        if class_weights is not None:
            weights = np.array(
                [class_weights.get(i, 1.0) for i in range(len(class_weights))],
                dtype=np.float32,
            )
            self.register_buffer("class_weights", torch.tensor(weights))
        else:
            self.register_buffer("class_weights", None)

    def forward(self, logits, target):
        num_classes = logits.size(1)
        probs = torch.softmax(logits, dim=1)
        y_true = F.one_hot(target, num_classes=num_classes).float()
        y_pred = torch.clamp(probs, self.epsilon, 1.0 - self.epsilon)
        alpha_t = y_true * self.alpha + (1.0 - y_true) * (1.0 - self.alpha)
        y_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        ce = -torch.log(y_t)
        weight = torch.pow(1.0 - y_t, self.gamma)
        fl = alpha_t * weight * ce
        if self.class_weights is not None:
            fl = fl * self.class_weights
        return fl.mean()


def l2_penalty(model, l2_lambda):
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    penalty = torch.zeros((), device=next(model.parameters()).device)
    for layer in linear_layers[:-1]:
        penalty += torch.sum(layer.weight ** 2)
    return l2_lambda * penalty


#==================== 数据读取与切分 ====================
def load_and_prepare_data(train_csv, class_mapping):
    """读取训练表；返回清洗后的 DataFrame 与特征列名（其余逻辑与原脚本一致）。"""
    META_COLS = ['Index', 'Alliance', 'X', 'Y']
    LABEL_COLS = ['Formation', 'num']

    print(f"读取训练表: {train_csv}")
    df = pd.read_csv(train_csv, encoding='utf-8-sig')
    if df.empty:
        raise ValueError(f"训练表 {train_csv} 为空")

    if any(c not in df.columns for c in LABEL_COLS):
        n_before = len(df)
        df = df.merge(class_mapping[['Alliance', 'num', 'Formation']], on='Alliance', how='left')
        if len(df) != n_before:
            raise ValueError(f"合并后行数由 {n_before} 变为 {len(df)}，映射表 Alliance 存在重复")

    feature_cols = [c for c in df.columns if c not in META_COLS and c not in LABEL_COLS]
    if not feature_cols:
        raise ValueError("训练表中未找到特征列")

    n_missing = int(df['Formation'].isna().sum() + df['num'].isna().sum())
    if n_missing:
        print(f"警告：有 {n_missing} 个标签缺失（Alliance 未匹配到映射表），将删除对应样本")
        df = df.dropna(subset=['Formation', 'num']).reset_index(drop=True)
    df['num'] = df['num'].astype(int)

    bad_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if bad_cols:
        raise ValueError(f"训练表中存在非数值特征列: {', '.join(bad_cols)}")

    feature_matrix = df[feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(feature_matrix).all():
        raise ValueError("特征矩阵存在 NaN/Inf，请先清洗后再训练")

    print(f"最终训练数据构建完成: 样本数 {len(df)}, 特征维度 {len(feature_cols)}")
    print(f"大类(Formation)类别数: {df['Formation'].nunique()}")
    print(f"小类(num)唯一值数: {df['num'].nunique()}")
    if 'X' not in df.columns or 'Y' not in df.columns:
        print("警告：数据中缺少 X/Y 坐标，空间分块切分将退化为分层随机切分")
    return df, feature_cols


def stratified_split(df, val_ratio, test_ratio, seed):
    """按最小类别 num 分层的随机切分，保证每个类别在训练集中至少 1 个样本。"""
    rng = np.random.RandomState(seed)
    split = np.full(len(df), 'train', dtype=object)
    num = df['num'].to_numpy()
    for c in np.unique(num):
        idx = np.where(num == c)[0]
        rng.shuffle(idx)
        k = len(idx)
        n_test = max(1, int(round(test_ratio * k))) if k >= 3 else 0
        n_val = max(1, int(round(val_ratio * k))) if k >= 4 else 0
        while n_test + n_val > k - 1:  # 必须给训练集留至少 1 个
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break
        split[idx[:n_test]] = 'test'
        split[idx[n_test:n_test + n_val]] = 'val'
    return split


def _block_ids(df, block_deg):
    """按经纬度网格生成块编号；X/Y 为 WGS84 经纬度。"""
    bx = np.floor(df['X'].to_numpy(dtype=float) / block_deg).astype(np.int64)
    by = np.floor(df['Y'].to_numpy(dtype=float) / block_deg).astype(np.int64)
    return np.array([f"{a}_{b}" for a, b in zip(bx, by)], dtype=object)


def _ensure_train_coverage(split, block, groups):
    """兜底：若某类别在训练集中缺失，把它所在的最小空间块整体移入训练集。"""
    for g in np.unique(groups):
        m = groups == g
        if np.any(m & (split == 'train')):
            continue
        cand = np.unique(block[m])
        # 优先从验证集搬块，尽量保住测试集的样本外评估能力
        order = {s: i for i, s in enumerate(['val', 'test'])}
        cand = sorted(cand, key=lambda b: (order.get(split[block == b][0], 2), np.sum(block == b)))
        b = cand[0]
        split[block == b] = 'train'
        print(f"  警告：类别[{g}]在训练集中缺失，已将空间块[{b}]整体移入训练集")
    return split


def spatial_block_split(df, val_ratio, test_ratio, seed, block_deg, max_tries=300):
    """整块划分：同一空间块只进入 train/val/test 之一，避免空间自相关泄漏。"""
    if 'X' not in df.columns or 'Y' not in df.columns:
        return stratified_split(df, val_ratio, test_ratio, seed), 0
    block = _block_ids(df, block_deg)
    ids, counts = np.unique(block, return_counts=True)
    formations = df['Formation'].to_numpy()
    nums = df['num'].to_numpy()
    n = len(df)
    target_test, target_val = test_ratio * n, val_ratio * n
    n_form = len(np.unique(formations))
    n_num = len(np.unique(nums))

    best_split, best_score = None, -1
    for t in range(max_tries):
        rng = np.random.RandomState(seed + t)
        order = rng.permutation(len(ids))
        assigned, counter = {}, {'train': 0, 'val': 0, 'test': 0}
        for j in order:
            k = int(counts[j])
            if counter['test'] < target_test:
                s = 'test'
            elif counter['val'] < target_val:
                s = 'val'
            else:
                s = 'train'
            assigned[ids[j]] = s
            counter[s] += k
        split = np.array([assigned[b] for b in block], dtype=object)
        # 约束：每个 Formations 都要出现在 train/val/test，每个 num 都要出现在 train
        cover_train = len(set(formations[split == 'train']))
        cover_val = len(set(formations[split == 'val']))
        cover_test = len(set(formations[split == 'test']))
        num_in_train = len(set(nums[split == 'train']))
        score = cover_train + cover_val + cover_test + num_in_train
        if score > best_score:
            best_score, best_split = score, split
        if (cover_train == n_form and cover_val == n_form and cover_test == n_form
                and num_in_train == n_num):
            split = best_split
            split = _ensure_train_coverage(split, block, nums)
            return split, t + 1

    print("  警告：未找到满足全部覆盖约束的空间分块方案，使用覆盖最好的方案并修补训练集覆盖")
    split = _ensure_train_coverage(best_split, block, nums)
    return split, max_tries


def spatial_leak_diagnostic(df, split):
    """报告验证/测试点到最近训练点的距离，用于判断空间切分是否真正隔离。"""
    if 'X' not in df.columns or 'Y' not in df.columns or np.sum(split == 'train') < 2:
        return
    lon = df['X'].to_numpy(dtype=float)
    lat = df['Y'].to_numpy(dtype=float)
    lat0 = np.deg2rad(np.nanmean(lat))
    xy_km = np.c_[lon * np.cos(lat0), lat] * 111.0
    nn = NearestNeighbors(n_neighbors=1).fit(xy_km[split == 'train'])
    for s in ['val', 'test']:
        if np.sum(split == s) == 0:
            continue
        dist, _ = nn.kneighbors(xy_km[split == s])
        dist = dist[:, 0]
        print(f"  [{s}] 到最近训练点的距离(km): 中位数={np.median(dist):.1f}, "
              f"25分位={np.percentile(dist, 25):.1f}, 5分位={np.percentile(dist, 5):.1f}")


def describe_split(df, split, mode):
    print(f"---- {mode} 切分结果 ----")
    for s in ['train', 'val', 'test']:
        m = split == s
        print(f"  {s}: {int(m.sum())} 样本, {df.loc[m, 'Formation'].nunique()} 个 Formation, "
              f"{df.loc[m, 'num'].nunique()} 个 num")
    tab = pd.crosstab(df['Formation'], pd.Series(split, name='split'))
    print(tab.to_string())
    spatial_leak_diagnostic(df, split)


#==================== 训练与评估 ====================
def _to_tensor(values):
    # 注意：pandas 转出的数组常为列优先；在 MPS 上先建 CPU 张量再 .to(DEVICE) 会偶发段错误，
    # 因此这里先转为 C 连续数组，再用 as_tensor 直接指定设备。
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    return torch.as_tensor(arr, dtype=torch.float32, device=DEVICE)


def predict_batches(model, x_tensor, batch_size=None):
    """分批前向，返回 numpy 预测类别；评估时统一使用 eval 模式。"""
    batch_size = batch_size or CONFIG["eval_batch_size"]
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x_tensor), batch_size):
            logits = model(x_tensor[start:start + batch_size])
            preds.append(logits.argmax(dim=1).cpu().numpy())
    if not preds:
        return np.array([], dtype=np.int64)
    return np.concatenate(preds)


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return {"n": 0, "accuracy": np.nan, "macro_f1": np.nan,
                "weighted_f1": np.nan, "balanced_accuracy": np.nan}
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def _loss_and_acc(model, x_tensor, y_tensor, criterion):
    """在给定数据集上计算平均损失与精度（eval 模式，不计 L2）。"""
    if len(x_tensor) == 0:
        return np.nan, np.nan
    model.eval()
    total_loss, correct = 0.0, 0
    bs = CONFIG["eval_batch_size"]
    with torch.no_grad():
        for start in range(0, len(x_tensor), bs):
            xb = x_tensor[start:start + bs]
            yb = y_tensor[start:start + bs]
            logits = model(xb)
            total_loss += criterion(logits, yb).item() * len(xb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
    return total_loss / len(x_tensor), correct / len(x_tensor)


def train_and_evaluate(x_train, y_train, x_val, y_val, num_classes, name):
    """训练单个模型：用验证集损失早停/调学习率，返回最佳权重下的模型与训练曲线。"""
    n_train, n_val = len(x_train), len(x_val)
    class_counts = np.unique(y_train.cpu().numpy(), return_counts=True)[1]
    baseline_acc = np.max(class_counts) / n_train
    print(f"  [基准提示] {name}: 训练集盲猜最大类基准={baseline_acc:.4f}, "
          f"样本数={n_train}, 验证集={n_val}, 类别数={num_classes}")

    class_weights_array = compute_class_weight(
        class_weight='balanced', classes=np.arange(num_classes), y=y_train.cpu().numpy())
    class_weights = dict(enumerate(class_weights_array))

    model = build_model(x_train.shape[1], num_classes).to(DEVICE)
    criterion = MultiCategoryFocalLoss(
        gamma=CONFIG["focal_gamma"], alpha=CONFIG["focal_alpha"],
        class_weights=class_weights).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"],
                                 betas=(0.9, 0.999), eps=CONFIG["adam_eps"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=CONFIG["lr_factor"], patience=CONFIG["lr_patience"],
        threshold=0.0, threshold_mode="abs", cooldown=0, min_lr=0.0)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss = np.inf
    best_state, best_epoch, patience_cnt, n_epochs = None, 0, 0, 0

    for epoch in range(CONFIG["max_epochs"]):
        model.train()
        perm = np.random.permutation(n_train)
        batches = [perm[s:s + CONFIG["batch_size"]]
                   for s in range(0, len(perm), CONFIG["batch_size"])]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2] = np.concatenate([batches[-2], batches[-1]])
            batches.pop()

        epoch_loss, correct = 0.0, 0
        for idx in batches:
            idx_t = torch.as_tensor(idx, device=DEVICE)
            xb, yb = x_train[idx_t], y_train[idx_t]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb) + l2_penalty(model, CONFIG["l2"])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
            correct += (logits.argmax(dim=1) == yb).sum().item()
        epoch_loss /= n_train
        epoch_acc = correct / n_train

        # ---- 关键改动：早停与学习率衰减都基于验证集损失 ----
        if n_val > 0:
            val_loss, val_acc = _loss_and_acc(model, x_val, y_val, criterion)
            monitor_loss = val_loss
        else:
            val_loss, val_acc = np.nan, np.nan
            monitor_loss = epoch_loss
        scheduler.step(monitor_loss)

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(epoch_acc)
        history["val_acc"].append(val_acc)
        n_epochs = epoch + 1

        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = n_epochs
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= CONFIG["early_stop_patience"]:
                if CONFIG["early_stop_verbose"]:
                    print(f"  早停：{name} 连续 {patience_cnt} 轮验证损失未改善，停止于第 {n_epochs} 轮")
                break

    if n_val == 0:
        print(f"  警告：{name} 没有验证样本，早停退化为监控训练损失")

    if CONFIG["early_stop_best"] and best_state is not None:
        model.load_state_dict(best_state)

    train_loss, train_acc = _loss_and_acc(model, x_train, y_train, criterion)
    if n_val > 0:
        val_loss, val_acc = _loss_and_acc(model, x_val, y_val, criterion)
    print(f"  [完成] {name}: 训练轮数={n_epochs}, 最佳轮数={best_epoch}, "
          f"最佳验证损失={best_loss:.4f}, 训练精度={train_acc:.4f}, "
          f"验证精度={val_acc if n_val > 0 else float('nan'):.4f}")
    return model, history


def save_model(model, save_dir, name, encoder=None):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f'{name}.pt'
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state_dict, ckpt_path)
    if encoder is not None:
        with open(save_dir / f'{name}_encoder.pkl', 'wb') as f:
            pickle.dump(encoder, f)
    return ckpt_path


def get_eng_formation_map(class_mapping_path, class_mapping_df):
    if class_mapping_df is None or 'Eng_Formation' not in class_mapping_df.columns:
        class_mapping_df = pd.read_csv(class_mapping_path, encoding='utf-8-sig')
    return dict(zip(class_mapping_df['Formation'], class_mapping_df['Eng_Formation']))


def _evaluate_split(model, df_part, feature_cols, y_encoded, label_names=None, report_header=""):
    """在给定子集上做推理并返回指标 + 文本报告。"""
    if len(df_part) == 0:
        return ({"n": 0, "accuracy": np.nan, "macro_f1": np.nan,
                 "weighted_f1": np.nan, "balanced_accuracy": np.nan}, "")
    x = _to_tensor(df_part[feature_cols].to_numpy(np.float32))
    pred = predict_batches(model, x)
    y_true = np.asarray(y_encoded)
    metrics = compute_metrics(y_true, pred)
    report = ""
    if report_header:
        report += f"\n{report_header}\n"
        if label_names is not None:
            # 显式给出 labels，避免测试子集缺少某个类别时 target_names 长度不匹配
            all_labels = list(range(len(label_names)))
            report += classification_report(y_true, pred, labels=all_labels,
                                            target_names=label_names, zero_division=0) + "\n"
            report += "confusion_matrix:\n" + str(
                confusion_matrix(y_true, pred, labels=all_labels)) + "\n"
        else:
            report += classification_report(y_true, pred, zero_division=0) + "\n"
            report += "confusion_matrix:\n" + str(confusion_matrix(y_true, pred)) + "\n"
    return metrics, report


def run_experiment(df, feature_cols, split, mode, eng_formation_map, out_dir):
    """在给定切分下训练全部模型，返回各模型在 train/val/test 上的指标。"""
    train_df = df.loc[split == 'train'].reset_index(drop=True)
    val_df = df.loc[split == 'val'].reset_index(drop=True)
    test_df = df.loc[split == 'test'].reset_index(drop=True)

    formation_encoder = LabelEncoder().fit(train_df['Formation'])
    for part, pname in [(val_df, 'val'), (test_df, 'test')]:
        unseen = set(part['Formation']) - set(formation_encoder.classes_)
        if unseen:
            raise ValueError(f"{mode} 切分下 {pname} 出现训练集没有的 Formation: {unseen}")

    y_train_f = formation_encoder.transform(train_df['Formation']).astype(np.int64)
    y_val_f = formation_encoder.transform(val_df['Formation']).astype(np.int64)
    y_test_f = formation_encoder.transform(test_df['Formation']).astype(np.int64)

    x_train = _to_tensor(train_df[feature_cols].to_numpy(np.float32))
    x_val = _to_tensor(val_df[feature_cols].to_numpy(np.float32))
    x_test = _to_tensor(test_df[feature_cols].to_numpy(np.float32))
    yt_train = torch.tensor(y_train_f, dtype=torch.int64).to(DEVICE)
    yt_val = torch.tensor(y_val_f, dtype=torch.int64).to(DEVICE)

    all_formation_names = list(formation_encoder.classes_)
    results = {}
    reports = []

    # ---------- 大类模型 ----------
    print(f"\n=== [{mode}] 训练大类（Formation）模型 ===")
    formation_model, hist = train_and_evaluate(
        x_train, yt_train, x_val, yt_val, len(all_formation_names), 'Formation')
    save_model(formation_model, Path(out_dir) / f'models_{mode}', 'formation_model')

    entry = {"history": hist, "n_train": len(train_df), "n_val": len(val_df),
             "n_test": len(test_df)}
    entry["train"], _ = _evaluate_split(
        formation_model, train_df, feature_cols, y_train_f, all_formation_names)
    entry["val"], _ = _evaluate_split(
        formation_model, val_df, feature_cols, y_val_f, all_formation_names)
    entry["test"], rep = _evaluate_split(
        formation_model, test_df, feature_cols, y_test_f, all_formation_names,
        report_header=f"[{mode}] Formation 测试集")
    reports.append(rep)
    results["Formation"] = entry

    # ---------- 各 Formation 内部的小类模型 ----------
    small_models = {}
    single_class_map = {}  # Formation 名 -> 唯一 num
    for formation in all_formation_names:
        tr_sub = train_df[train_df['Formation'] == formation].reset_index(drop=True)
        va_sub = val_df[val_df['Formation'] == formation].reset_index(drop=True)
        te_sub = test_df[test_df['Formation'] == formation].reset_index(drop=True)
        if len(tr_sub) == 0:
            continue
        num_counts = tr_sub['num'].value_counts()
        if len(num_counts) == 1:
            single_class_map[formation] = int(num_counts.index[0])
            continue

        num_encoder = LabelEncoder().fit(tr_sub['num'])
        unseen = set(te_sub['num']) - set(num_encoder.classes_)
        if unseen:
            raise ValueError(f"{mode} 下 {formation} 的测试集出现训练集没有的 num: {unseen}")

        y_tr = num_encoder.transform(tr_sub['num']).astype(np.int64)
        y_va = num_encoder.transform(va_sub['num']).astype(np.int64) if len(va_sub) else np.array([], np.int64)
        y_te = num_encoder.transform(te_sub['num']).astype(np.int64) if len(te_sub) else np.array([], np.int64)

        x_tr = _to_tensor(tr_sub[feature_cols].to_numpy(np.float32))
        x_va = _to_tensor(va_sub[feature_cols].to_numpy(np.float32)) if len(va_sub) \
            else torch.zeros((0, len(feature_cols)), dtype=torch.float32, device=DEVICE)
        yt_tr = torch.tensor(y_tr, dtype=torch.int64).to(DEVICE)
        yt_va = torch.tensor(y_va, dtype=torch.int64).to(DEVICE)

        eng_name = eng_formation_map.get(formation, str(formation)).replace(' ', '')
        print(f"\n=== [{mode}] 训练小类模型: {formation} -> {eng_name} "
              f"(小类数={len(num_counts)}, 训练={len(tr_sub)}, 验证={len(va_sub)}, 测试={len(te_sub)}) ===")
        model, hist = train_and_evaluate(x_tr, yt_tr, x_va, yt_va, len(num_counts), eng_name)
        save_model(model, Path(out_dir) / f'models_{mode}', f'small_class_model_{eng_name}', num_encoder)
        small_models[formation] = (model, num_encoder)

        entry = {"history": hist, "n_train": len(tr_sub), "n_val": len(va_sub),
                 "n_test": len(te_sub)}
        label_names = [str(v) for v in num_encoder.classes_]
        entry["train"], _ = _evaluate_split(model, tr_sub, feature_cols, y_tr, label_names)
        entry["val"], _ = _evaluate_split(model, va_sub, feature_cols, y_va, label_names)
        entry["test"], rep = _evaluate_split(
            model, te_sub, feature_cols, y_te, label_names,
            report_header=f"[{mode}] {eng_name} 测试集")
        reports.append(rep)
        results[eng_name] = entry

    # ---------- 层次式端到端评估（真实制图链路） ----------
    test_num_true = test_df['num'].to_numpy(np.int64)
    e2e_pred = hierarchical_predict(
        formation_model, small_models, single_class_map, formation_encoder, x_test)
    valid = e2e_pred != -1
    e2e_metrics = compute_metrics(test_num_true[valid], e2e_pred[valid])
    e2e_metrics["coverage"] = float(valid.mean()) if len(valid) else np.nan
    print(f"\n[{mode}] 层次式端到端测试集: accuracy={e2e_metrics['accuracy']:.4f}, "
          f"macro-F1={e2e_metrics['macro_f1']:.4f}, 覆盖={e2e_metrics['coverage']:.4f}, "
          f"n={e2e_metrics['n']}/{len(test_df)}")
    results["__end_to_end__"] = e2e_metrics

    # ---------- 保存切分表与报告 ----------
    split_df = df[['Index', 'X', 'Y', 'Formation', 'num']].copy() if 'Index' in df.columns \
        else df[['X', 'Y', 'Formation', 'num']].copy()
    split_df['split'] = split
    split_df.to_csv(Path(out_dir) / f'split_{mode}.csv', index=False, encoding='utf-8-sig')
    with open(Path(out_dir) / f'reports_{mode}.txt', 'w', encoding='utf-8') as f:
        f.write("".join(reports))
    return results


def hierarchical_predict(formation_model, small_models, single_class_map,
                         formation_encoder, x_tensor):
    """先预测 Formation，再在对应 Formation 内预测小类，返回小类 num（-1 表示无法判定）。"""
    fmt_pred = predict_batches(formation_model, x_tensor)
    out = np.full(len(x_tensor), -1, dtype=np.int64)
    for f_idx in np.unique(fmt_pred):
        mask = fmt_pred == f_idx
        formation = formation_encoder.classes_[f_idx]
        if formation in small_models:
            sub_model, num_encoder = small_models[formation]
            sub_pred = predict_batches(sub_model, x_tensor[mask])
            out[mask] = num_encoder.inverse_transform(sub_pred)
        elif formation in single_class_map:
            out[mask] = single_class_map[formation]
    return out


#==================== 结果汇总与绘图 ====================
def results_to_dataframe(results_by_mode):
    rows = []
    for mode, results in results_by_mode.items():
        for model, entry in results.items():
            if model.startswith("__"):
                continue
            for s in ['train', 'val', 'test']:
                m = entry[s]
                rows.append({
                    "mode": mode, "model": model, "split": s, "n": m["n"],
                    "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "balanced_accuracy": m["balanced_accuracy"],
                })
        e2e = results.get("__end_to_end__")
        if e2e:
            rows.append({"mode": mode, "model": "HierarchicalEndToEnd", "split": "test",
                         "n": e2e["n"], "accuracy": e2e["accuracy"],
                         "macro_f1": e2e["macro_f1"], "weighted_f1": np.nan,
                         "balanced_accuracy": np.nan})
    return pd.DataFrame(rows)


def plot_comparison(results_by_mode, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['axes.unicode_minus'] = False
    model_keys = ["Formation", "TussokSteppe", "TussokMeadow",
                  "Semi-ArborandShurbDesert", "Semi-ShurbandHerbDesert", "RhizomeMeadow"]
    modes = list(results_by_mode.keys())
    mode_label = {"stratified": "Random split", "spatial": "Spatial-block split"}

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    x = np.arange(len(model_keys))

    for ax, metric, title in [(axes[0, 0], "accuracy", "(a) Overall accuracy"),
                              (axes[0, 1], "macro_f1", "(b) Macro-F1")]:
        series = [("Old script: training set (in-sample)",
                   [OLD_INSAMPLE_4LAYER_DNN[k][metric] for k in model_keys], "lightgray")]
        colors = ["#4C72B0", "#DD8452"]
        for i, mode in enumerate(modes):
            series.append((f"New: {mode_label.get(mode, mode)} test",
                           [results_by_mode[mode].get(k, {}).get("test", {}).get(metric, np.nan)
                            for k in model_keys], colors[i % len(colors)]))
        width = 0.8 / len(series)
        for j, (label, vals, color) in enumerate(series):
            ax.bar(x + (j - (len(series) - 1) / 2) * width, vals, width,
                   label=label, color=color, edgecolor='black', linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_NAME[k] for k in model_keys], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=8, loc='lower left')

    formation_key = "Formation"
    ax_loss, ax_acc = axes[1, 0], axes[1, 1]
    for i, mode in enumerate(modes):
        hist = results_by_mode[mode].get(formation_key, {}).get("history")
        if not hist:
            continue
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax_loss.plot(epochs, hist["train_loss"], color=["#4C72B0", "#DD8452"][i % 2],
                     linestyle='-', label=f"{mode_label.get(mode, mode)} train")
        ax_loss.plot(epochs, hist["val_loss"], color=["#4C72B0", "#DD8452"][i % 2],
                     linestyle='--', label=f"{mode_label.get(mode, mode)} val")
        ax_acc.plot(epochs, hist["train_acc"], color=["#4C72B0", "#DD8452"][i % 2],
                    linestyle='-', label=f"{mode_label.get(mode, mode)} train")
        ax_acc.plot(epochs, hist["val_acc"], color=["#4C72B0", "#DD8452"][i % 2],
                    linestyle='--', label=f"{mode_label.get(mode, mode)} val")
    ax_loss.set_yscale('log')
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Focal loss (log scale)")
    ax_loss.set_title("(c) Formation model: training vs validation loss", fontsize=12, fontweight='bold')
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(fontsize=8)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0, 1.05)
    ax_acc.set_title("(d) Formation model: training vs validation accuracy", fontsize=12, fontweight='bold')
    ax_acc.grid(alpha=0.3)
    ax_acc.legend(fontsize=8)

    fig.suptitle("4-layer DNN: old in-sample accuracy vs new out-of-sample accuracy", fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"对比图已保存: {out_path}")


#若—main.py，执行完整流程
if __name__ == "__main__":
    print(f"torch version: {torch.__version__}")
    print(f"device: {DEVICE}")
    print(f"seed: {SEED}")
    print(f"CONFIG: {CONFIG}")

    BASE_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = BASE_DIR.parents[3]  # .../Eurasia_code
    RESULT_DIR = PROJECT_ROOT / 'results' / '20261202_dnn_pytorch'
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    #====================配置区====================
    train_csv = Path(os.environ.get(
        'TRAIN_CSV', str(PROJECT_ROOT / 'traindata' / 'XJtraindata20250626_2.csv')))
    mapping_csv = PROJECT_ROOT / 'traindata' / 'XJtraindata20250626_2_class_mapping.csv'
    # 可用环境变量覆盖，便于冒烟测试
    if os.environ.get('MAX_EPOCHS'):
        CONFIG['max_epochs'] = int(os.environ['MAX_EPOCHS'])
    if os.environ.get('SPATIAL_BLOCK_DEG'):
        CONFIG['spatial_block_deg'] = float(os.environ['SPATIAL_BLOCK_DEG'])
    split_modes = [s.strip() for s in os.environ.get('SPLIT_MODES', 'stratified,spatial').split(',')
                   if s.strip()]
    #=============================================

    class_mapping = pd.read_csv(mapping_csv, encoding='utf-8-sig')
    df, feature_cols = load_and_prepare_data(train_csv, class_mapping)
    eng_formation_map = get_eng_formation_map(mapping_csv, class_mapping)
    print(f"切分模式: {split_modes}, 空间块边长: {CONFIG['spatial_block_deg']}°")

    results_by_mode = {}
    for mode in split_modes:
        print("\n" + "=" * 70)
        print(f"开始 {mode} 切分实验")
        print("=" * 70)
        if mode == 'stratified':
            split = stratified_split(df, CONFIG['val_ratio'], CONFIG['test_ratio'], SEED)
            describe_split(df, split, mode)
        elif mode == 'spatial':
            split, tries = spatial_block_split(
                df, CONFIG['val_ratio'], CONFIG['test_ratio'],
                SEED, CONFIG['spatial_block_deg'])
            print(f"空间分块方案尝试次数: {tries}")
            describe_split(df, split, mode)
        else:
            raise ValueError(f"未知切分模式: {mode}")

        results_by_mode[mode] = run_experiment(
            df, feature_cols, split, mode, eng_formation_map, RESULT_DIR)

    # 汇总指标表
    summary = results_to_dataframe(results_by_mode)
    summary_csv = RESULT_DIR / 'metrics_summary.csv'
    summary.to_csv(summary_csv, index=False, encoding='utf-8-sig')
    print(f"\n指标汇总已保存: {summary_csv}")
    print(summary.to_string(index=False))

    # 与旧脚本样本内精度对比
    print("\n===== 与旧脚本（全量训练集，样本内）对比 =====")
    for mode, results in results_by_mode.items():
        print(f"-- {mode} --")
        for model in OLD_INSAMPLE_4LAYER_DNN:
            old = OLD_INSAMPLE_4LAYER_DNN[model]
            new = results.get(model, {}).get("test", {})
            acc = new.get("accuracy", np.nan)
            f1 = new.get("macro_f1", np.nan)
            print(f"  {model:28s} old_acc={old['accuracy']:.4f} -> test_acc={acc:.4f} "
                  f"(Δ={acc - old['accuracy']:+.4f}), old_F1={old['macro_f1']:.4f} -> "
                  f"test_F1={f1:.4f} (Δ={f1 - old['macro_f1']:+.4f}), n_test={new.get('n', 0)}")
        e2e = results.get("__end_to_end__", {})
        if e2e:
            print(f"  {'Hierarchical end-to-end':28s} test_acc={e2e['accuracy']:.4f}, "
                  f"test_macroF1={e2e['macro_f1']:.4f}, coverage={e2e['coverage']:.4f}")

    # 出图
    fig_path = RESULT_DIR / 'fig_dnn_split_comparison.png'
    plot_comparison(results_by_mode, fig_path)
    print("全部完成。")
