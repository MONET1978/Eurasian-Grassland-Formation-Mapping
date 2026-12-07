# -*- coding: utf-8 -*-
"""
原脚本：20250629xj输出-简化流程-增加基准提示.ipynb（TensorFlow 2.10 / Keras）
本脚本：迁移到最新 PyTorch，并适配预提取特征的训练表 EA_QTP_traindata_11_17.csv。

与原文严格对齐的关键参数（勿随意改动）：
  网络结构   : 输入 D=特征数 -> 256 -> 128 -> 64 -> 32 -> num_classes(softmax)
              每个隐藏层 = Linear + ReLU + BatchNorm(eps=1e-3, momentum=0.01) + Dropout(0.3)
              L2 正则 = 0.001（仅作用于 Linear 权重，对应 Keras kernel_regularizer=l2(0.001)）
  损失函数   : Focal Loss (gamma=2.0, alpha=0.25, epsilon=1e-7) × class_weights(balanced) + L2
  优化器     : Adam(lr=1e-3)
  回调       : EarlyStopping(monitor='loss', patience=30, restore_best_weights)
              ReduceLROnPlateau(monitor='loss', factor=0.5, patience=10)
  训练       : epochs=500, batch_size=64
  分层       : 大类(Formation) 模型 + 每个大类下的小类(num) 模型
  预测       : WarpedVRT 对齐 + 分块分层预测；输出 int32，nodata=-9999，LZW 压缩

适配说明（本次改造重点）：
  - 训练表已预提取特征，训练阶段直接读取 CSV，不再用 rasterio 采样点位。
  - 特征列 = 除 [Index, Alliance, X, Y, Formation, num] 之外的所有列，且严格保持
    训练表 CSV 中的原始列顺序。
  - 预测阶段的特征提取【严格依照训练表特征列】：
    以训练表的 feature_cols 为唯一权威顺序，逐一将每个特征映射到预测影像文件夹中
    同名的单波段 tif；若某个训练特征缺失对应 tif，则直接报错，绝不做“按文件名排序”的
    静默兜底，以保证预测波段顺序与训练特征顺序完全一致。
  - 大类标签 = Formation（中文）；小类标签 = num（联盟编号，0 起整数码）。
  - 所有路径改为相对路径（相对脚本所在目录），便于挂载到远程主机共享文件夹后直接运行。
  - GPU 自动检测：有 CUDA（如 RTX 3060 Ti）则用 GPU，否则回退 CPU。

Keras -> PyTorch 等价处理（易踩坑）：
  - Keras BatchNormalization 默认 momentum=0.99 / epsilon=0.001
    => PyTorch 用 momentum=0.01 / eps=1e-3（PyTorch 的 momentum 约定与 Keras 相反）。
  - Keras Dense 默认 glorot_uniform(=Xavier) / bias=zeros => xavier_uniform_ / zeros_。
  - L2 仅作用于权重，不用 optimizer.weight_decay（那会作用到 bias 与 BN 参数）。
  - 模型保存由 .h5 改为 .pt（state_dict）。
"""

import os
import glob
import pickle
import datetime
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from contextlib import ExitStack

from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

# =====================================================================
# 配置区（全部为相对路径，相对本脚本所在目录；按需修改）
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[3]  # .../Eurasia_code

# 预提取特征的训练表（可用环境变量 TRAIN_CSV 覆盖，便于小样本冒烟测试）
TRAIN_CSV = Path(os.environ.get(
    'TRAIN_CSV', str(PROJECT_ROOT / 'traindata' / 'EA_QTP_traindata_11_17.csv')))

# 模型输出目录
MODEL_DIR = PROJECT_ROOT / 'results' / f'dnn_{datetime.datetime.now().strftime("%Y%m%d")}'

# 预测输入影像文件夹（含与训练表特征列一一对应的单波段 tif；按需修改）
PREDICT_TIF_FOLDER = PROJECT_ROOT / 'traindata' / 'predict' / 'tif'

# 预测输出结果
PREDICT_OUTPUT_TIF = PROJECT_ROOT / 'results' / f'prediction_result_{datetime.datetime.now().strftime("%Y%m%d")}.tif'

# 分块大小（原文定义但实际使用 block_windows 分块，此处保留以对齐原文）
PRED_WINDOW_SIZE = 1024

# 训练结束后是否立即预测：远程只训练时设为 0（默认），避免缺少 predict/tif 时报错退出
RUN_PREDICT = os.environ.get('RUN_PREDICT', '0') == '1'

# 设备（GPU 自适应）
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f'检测到 GPU: {torch.cuda.get_device_name(0)}')
print(f'使用设备: {DEVICE}')

# 训练表中的元数据列与标签列（其余均为特征列）
META_COLS = ['Index', 'Alliance', 'X', 'Y']
LABEL_COLS = ['Formation', 'num']


# =====================================================================
# 1. 读取训练表，严格按 CSV 原始列顺序提取特征
# =====================================================================
print(f'正在读取训练表: {TRAIN_CSV}')
df = pd.read_csv(TRAIN_CSV, encoding='utf-8-sig')

# 特征列 = 除元数据列与标签列之外的所有列，严格保持 CSV 中的原始顺序
feature_cols = [c for c in df.columns if c not in META_COLS and c not in LABEL_COLS]
print(f'特征列数量: {len(feature_cols)}（严格按训练表顺序）')

# 标签列缺省校验（标签不能缺失）
df = df.dropna(subset=['Formation', 'num']).reset_index(drop=True)

X = df[feature_cols].values.astype(np.float32)
formation_labels = df['Formation']
num_labels = df['num']

formation_encoder = LabelEncoder()
formation_y = formation_encoder.fit_transform(formation_labels)

X_train = X
num_train = num_labels.values
formation_y_train = formation_y

print(f'样本数: {len(X_train)}, 特征维度: {X_train.shape[1]}')
print(f'大类(Formation)类别数: {len(formation_encoder.classes_)}')
print(f'小类(num)唯一值数: {len(np.unique(num_train))}')
print('训练数据准备完毕。')


# =====================================================================
# 2. 构建神经网络与损失函数（Keras -> PyTorch）
# =====================================================================
class DNNClassifier(nn.Module):
    """与 Keras build_model 严格等价的 MLP。

    Keras 顺序：Dense(256,relu,L2=0.001)->BN->Dropout(0.3)
               ->Dense(128,...)->...->Dense(32,...)->Dense(num_classes,softmax)
    注意 Keras 的 activation 在 Dense 内部，故 BN 在激活之后，此处保持同样顺序：
    Linear -> ReLU -> BatchNorm1d -> Dropout。
    """
    def __init__(self, input_dim, num_classes, l2=0.001, dropout=0.3):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.l2 = l2
        self.dropout = dropout

        self.layers = nn.Sequential(
            nn.Linear(input_dim, 256, bias=True),
            nn.ReLU(),
            nn.BatchNorm1d(256, eps=1e-3, momentum=0.01),
            nn.Dropout(dropout),

            nn.Linear(256, 128, bias=True),
            nn.ReLU(),
            nn.BatchNorm1d(128, eps=1e-3, momentum=0.01),
            nn.Dropout(dropout),

            nn.Linear(128, 64, bias=True),
            nn.ReLU(),
            nn.BatchNorm1d(64, eps=1e-3, momentum=0.01),
            nn.Dropout(dropout),

            nn.Linear(64, 32, bias=True),
            nn.ReLU(),
            nn.BatchNorm1d(32, eps=1e-3, momentum=0.01),
            nn.Dropout(dropout),

            nn.Linear(32, num_classes, bias=True),
            nn.Softmax(dim=1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def l2_penalty(self):
        # Keras kernel_regularizer=l2(0.001) 仅作用于 Dense 权重（不含 bias）
        penalty = sum((m.weight ** 2).sum()
                      for m in self.modules() if isinstance(m, nn.Linear))
        return self.l2 * penalty

    def forward(self, x):
        return self.layers(x)


def multi_category_focal_loss2(gamma=2., alpha=.25, class_weights=None):
    """与 Keras 自定义 focal loss 严格等价的工厂函数。"""
    epsilon = 1.e-7
    gamma = float(gamma)
    alpha = float(alpha)

    if class_weights is not None:
        weights = np.array([class_weights.get(i, 1.0)
                            for i in range(len(class_weights))], dtype=np.float32)
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(DEVICE)
    else:
        class_weights_tensor = None

    def focal_loss_fixed(y_true, y_pred):
        y_pred = torch.clamp(y_pred, epsilon, 1. - epsilon)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        y_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        ce = -torch.log(y_t)
        weight = torch.pow(1. - y_t, gamma)
        fl = alpha_t * weight * ce
        if class_weights_tensor is not None:
            fl = fl * class_weights_tensor
        return torch.mean(fl)

    return focal_loss_fixed


def to_categorical(y, num_classes):
    """等价于 tf.keras.utils.to_categorical。"""
    y = np.asarray(y, dtype=np.int64)
    n = y.shape[0]
    onehot = np.zeros((n, num_classes), dtype=np.float32)
    onehot[np.arange(n), y] = 1.0
    return onehot


def train_and_evaluate(x_train, y_train, num_classes, verbose=0):
    # 多数类基准准确率 (dummy baseline)
    class_counts = np.unique(y_train, return_counts=True)[1]
    baseline_acc = np.max(class_counts) / len(y_train)
    print(f"  [基准提示] 全猜样本量最大类别的准确率(dummy baseline)应为: {baseline_acc:.4f}")

    y_train_cat = to_categorical(y_train, num_classes)

    class_weights_array = compute_class_weight(
        class_weight='balanced', classes=np.arange(num_classes), y=y_train)
    class_weights = dict(enumerate(class_weights_array))

    model = DNNClassifier(x_train.shape[1], num_classes).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, threshold=1e-4)
    loss_fn = multi_category_focal_loss2(alpha=0.25, gamma=2, class_weights=class_weights)

    x_tensor = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
    y_tensor = torch.tensor(y_train_cat, dtype=torch.float32).to(DEVICE)

    epochs = 500
    batch_size = 64
    n_samples = len(x_tensor)

    best_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_samples, device=DEVICE)
        total_loss = 0.0
        n_batches = 0
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i + batch_size]
            # BatchNorm1d 训练模式要求批内样本数 > 1，跳过末尾只剩 1 个样本的批次
            if len(idx) < 2:
                continue
            xb = x_tensor[idx]
            yb = y_tensor[idx]

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(yb, pred) + model.l2_penalty()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        epoch_loss = total_loss / n_batches

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 30:
                break

        scheduler.step(epoch_loss)

    if best_state is not None:
        model.load_state_dict(best_state)

    n_epochs = epoch + 1
    final_loss = best_loss

    model.eval()
    with torch.no_grad():
        pred_all = model(x_tensor)
        acc = (pred_all.argmax(dim=1) == y_tensor.argmax(dim=1)).float().mean().item()

    improvement = acc - baseline_acc
    print(f"训练轮数: {n_epochs}, 最终训练精度: {acc:.4f} "
          f"(比瞎猜基准提升: {improvement:+.4f}), 最终训练损失: {final_loss:.4f}")

    return model


# =====================================================================
# 3. 训练分类模型（分层）
# =====================================================================
def save_state_dict(model, path):
    torch.save(model.state_dict(), str(path))
    print(f"模型已保存到: {path}")


def train_and_save_all_models(X_train, num_train, formation_y_train,
                              formation_encoder, save_dir):
    # 全局（所有小类）多数类基准
    all_class_counts = np.unique(num_train, return_counts=True)[1]
    global_baseline_acc = np.max(all_class_counts) / len(num_train)
    print("=" * 60)
    print("[全局基准提示] 若将模型视为整体，直接盲猜全样本中数量最大的小类：")
    print(f"全局最常见小类样本数: {np.max(all_class_counts)} / 总样本数: {len(num_train)}")
    print(f"全局瞎猜基准准确率 (Overall Baseline): {global_baseline_acc:.4f}")
    print("=" * 60)

    # 大类模型
    num_formation_classes = len(np.unique(formation_y_train))
    print(f"大类（Formation）类别数: {num_formation_classes}")
    formation_model = train_and_evaluate(X_train, formation_y_train, num_formation_classes)
    print('大类训练结束')
    save_state_dict(formation_model, Path(save_dir) / 'formation_model.pt')

    # 小类模型
    small_class_models = {}
    for idx, formation in enumerate(formation_encoder.classes_):
        mask = (formation_y_train == idx)
        X_sub = X_train[mask]
        y_sub = num_train[mask]
        num_encoder = LabelEncoder()
        y_sub_encoded = num_encoder.fit_transform(y_sub)
        n_classes = len(np.unique(y_sub_encoded))
        if n_classes == 1:
            print(f"大类[{formation}] 只有一个小类，无需训练模型")
            continue
        print(f"大类[{formation}]，小类数: {n_classes}")
        model = train_and_evaluate(X_sub, y_sub_encoded, n_classes)
        save_state_dict(model, Path(save_dir) / f'small_class_model_{idx:03d}.pt')
        small_class_models[formation] = (model, num_encoder)
    print('全部模型保存完毕')
    return formation_model, small_class_models


# 主流程
MODEL_DIR.mkdir(parents=True, exist_ok=True)

formation_model, small_class_models = train_and_save_all_models(
    X_train, num_train, formation_y_train, formation_encoder, MODEL_DIR)

# 原文预测部分引用了 single_class_map（旧版遗留），此处从训练数据重建：
# 仅含一个小类的大类 -> 该小类的 num 值。
single_class_map = {}
for idx, formation in enumerate(formation_encoder.classes_):
    mask = (formation_y_train == idx)
    unique_vals = np.unique(num_train[mask])
    if len(unique_vals) == 1:
        single_class_map[idx] = int(unique_vals[0])
print(f"single_class_map（单一小类的大类 -> 默认 num）: {single_class_map}")

# 保存编码器与元信息（便于日后独立加载模型做预测）
with open(Path(MODEL_DIR) / 'encoders.pkl', 'wb') as f:
    pickle.dump({
        'feature_cols': feature_cols,
        'formation_classes': list(formation_encoder.classes_),
        'small_class_models': {k: v[1].classes_.tolist()
                               for k, v in small_class_models.items()},
        'single_class_map': single_class_map,
    }, f)


# =====================================================================
# 4. 预测：特征提取严格依照训练表特征列
# =====================================================================
def predict_proba(model, X, batch_size=1024):
    """等价于 Keras model.predict(X)，返回 softmax 概率矩阵。"""
    model.eval()
    X = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32).to(DEVICE)
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            probs.append(model(X[i:i + batch_size]).cpu().numpy())
    return np.concatenate(probs, axis=0)


def build_feature_band_map(feature_cols, tif_folder):
    """严格按训练表特征列顺序，将每个特征映射到预测影像文件夹中的同名 tif。

    - 以训练表 feature_cols 为唯一权威顺序；
    - 每个特征名 = tif 文件名（不含扩展名），一一对应；
    - 任一训练特征缺少对应 tif 时直接报错，避免波段顺序错乱。
    """
    name_to_path = {}
    for p in glob.glob(os.path.join(str(tif_folder), '*.tif')):
        stem = os.path.splitext(os.path.basename(p))[0]
        name_to_path[stem] = p

    ordered = []
    missing = []
    for c in feature_cols:
        if c in name_to_path:
            ordered.append(name_to_path[c])
        else:
            missing.append(c)

    if missing:
        raise FileNotFoundError(
            f"以下 {len(missing)} 个训练特征在预测影像文件夹中找不到同名 tif（前 20 个）: "
            f"{missing[:20]}")

    extra = [os.path.basename(p) for p in glob.glob(os.path.join(str(tif_folder), '*.tif'))
             if os.path.splitext(os.path.basename(p))[0] not in feature_cols]
    if extra:
        print(f"[提示] 预测文件夹中存在 {len(extra)} 个未用于训练的特征 tif，已忽略: {extra[:10]}...")

    return ordered


if not RUN_PREDICT:
    print("RUN_PREDICT=0：跳过预测阶段。训练模型已保存到:", MODEL_DIR)
    raise SystemExit(0)

print(f"预测影像文件夹: {PREDICT_TIF_FOLDER}")
if not os.path.isdir(PREDICT_TIF_FOLDER):
    raise FileNotFoundError(f"预测影像文件夹不存在: {PREDICT_TIF_FOLDER}")

# 严格按训练表特征顺序建立 特征 -> tif 映射
tif_files = build_feature_band_map(feature_cols, PREDICT_TIF_FOLDER)
print(f"已按训练表特征顺序匹配 {len(tif_files)} 个波段文件。")

with ExitStack() as stack:
    ref_src = stack.enter_context(rasterio.open(tif_files[0]))
    meta = ref_src.meta.copy()
    height = ref_src.height
    width = ref_src.width
    ref_transform = ref_src.transform
    ref_crs = ref_src.crs

    print(f"基准影像尺寸: {width} x {height}, 坐标系: {ref_crs}")

    src_files_vrt = [ref_src]
    print("正在建立虚拟对齐 (WarpedVRT)，这可能比较耗时...")
    for fp in tif_files[1:]:
        src = stack.enter_context(rasterio.open(fp))
        vrt = stack.enter_context(WarpedVRT(
            src, crs=ref_crs, transform=ref_transform,
            width=width, height=height, resampling=Resampling.nearest))
        src_files_vrt.append(vrt)

    print("所有影像已虚拟对齐。开始预测...")

    meta.update(dtype=rasterio.int32, count=1, nodata=-9999, compress='lzw')

    with rasterio.open(PREDICT_OUTPUT_TIF, 'w', **meta) as dst:
        windows = [window for ij, window in ref_src.block_windows(1)]
        total_windows = len(windows)

        for i, window in enumerate(windows):
            if (i + 1) % 10 == 0:
                print(f"正在处理分块: {i + 1} / {total_windows}")

            try:
                chunk_stack = np.stack([vrt.read(1, window=window) for vrt in src_files_vrt])
            except Exception as e:
                print(f"分块 {i + 1} 读取失败: {e}")
                continue

            bands, w_h, w_w = chunk_stack.shape
            reshaped_data = chunk_stack.transpose(1, 2, 0).reshape(-1, bands)

            final_pred_chunk = np.full(reshaped_data.shape[0], -9999, dtype=np.int32)
            valid_mask = ~np.isnan(reshaped_data).any(axis=1)

            if np.sum(valid_mask) > 0:
                X_chunk = reshaped_data[valid_mask]

                formation_prob = predict_proba(formation_model, X_chunk)
                formation_pred = np.argmax(formation_prob, axis=1)

                chunk_alliance_pred = np.zeros_like(formation_pred, dtype=np.int32)
                unique_formations = np.unique(formation_pred)

                for fmt_idx in unique_formations:
                    formation_name = formation_encoder.classes_[fmt_idx]
                    current_fmt_mask = (formation_pred == fmt_idx)

                    if formation_name in small_class_models:
                        sub_model, num_encoder = small_class_models[formation_name]
                        X_sub = X_chunk[current_fmt_mask]
                        sub_prob = predict_proba(sub_model, X_sub)
                        sub_pred_idx = np.argmax(sub_prob, axis=1)
                        sub_pred_val = num_encoder.inverse_transform(sub_pred_idx)
                        chunk_alliance_pred[current_fmt_mask] = sub_pred_val
                    elif fmt_idx in single_class_map:
                        chunk_alliance_pred[current_fmt_mask] = single_class_map[fmt_idx]
                    else:
                        chunk_alliance_pred[current_fmt_mask] = -9999

                final_pred_chunk[valid_mask] = chunk_alliance_pred

            result_2d = final_pred_chunk.reshape(w_h, w_w)
            dst.write(result_2d, 1, window=window)

print(f"全部完成！结果已保存至: {PREDICT_OUTPUT_TIF}")
