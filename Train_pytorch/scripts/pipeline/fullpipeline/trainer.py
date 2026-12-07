"""共享的 PyTorch 训练循环、损失工厂与类别权重。

flat 与 hierarchical 两条训练路径都通过本模块执行，保证超参数、L2 正则、
学习率调度和早停行为完全一致。

与论文 baseline 对齐的默认值：
- Adam(lr=1e-3, eps=1e-7)；ReduceLROnPlateau(factor=0.5, patience=10)
- EarlyStopping(patience=30, restore best weights)
- L2=0.001，仅作用于 Linear 层 weight
- Focal Loss(alpha=0.25, gamma=2.0)，可选 balanced class weights
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight

from src.models.focal_loss import FocalLoss
from src.utils.seed import set_seed

# BatchNorm1d 在训练模式下要求每个 batch 至少 2 个样本，
# 因此需要剔除长度为 1 的尾部 batch（子模型样本量小时常见）。
MIN_TRAIN_BATCH = 2

# macOS 上 pip 安装的 PyTorch 自带一份 libomp，与 conda 版 scikit-learn 的
# OpenMP 运行时共存时，多线程会触发
# "OMP: Error #179: Function pthread_mutex_init failed" 并直接段错误。
# 该问题在连续训练多个模型（层次结构）时几乎必然出现，因此默认把 torch
# 线程数限制为 1；可用环境变量 XJ_TORCH_THREADS 覆盖。
_threads = os.environ.get("XJ_TORCH_THREADS")
torch.set_num_threads(int(_threads) if _threads else 1)


@dataclass
class TrainingConfig:
    """与论文 baseline 对齐的训练超参数。"""

    epochs: int = 500
    batch_size: int = 64
    learning_rate: float = 0.001
    lr_factor: float = 0.5
    lr_patience: int = 10
    early_stopping_patience: int = 30
    l2: float = 0.001
    adam_epsilon: float = 1e-7
    seed: int = 42
    loss_type: str = "focal"
    alpha: float = 0.25
    gamma: float = 2.0
    use_class_weights: bool = True
    verbose: bool = True


def get_device(prefer: str | None = None) -> torch.device:
    """自动选择可用设备：CUDA > MPS(macOS) > CPU。

    可用环境变量 ``XJ_DEVICE`` 强制指定设备（如 ``XJ_DEVICE=cpu``），
    便于在无图形/CI 环境或排查 MPS 特定问题时固定设备。
    """
    forced = prefer or os.environ.get("XJ_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_balanced_class_weights(y, num_classes: int) -> np.ndarray:
    """按 sklearn ``balanced`` 策略计算类别权重。

    训练子集中不存在的类别权重置为 1.0，避免出现除零或缺失键。
    """
    y = np.asarray(y)
    weights = np.ones(int(num_classes), dtype=np.float32)
    present = np.unique(y)
    if present.size:
        computed = compute_class_weight(
            class_weight="balanced", classes=present, y=y
        ).astype(np.float32)
        weights[present] = computed
    return weights


def build_criterion(
    loss_type: str,
    *,
    num_classes: int,
    class_weights=None,
    alpha: float = 0.25,
    gamma: float = 2.0,
    device: torch.device | None = None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """返回 ``(logits, targets) -> loss`` 的可调用对象。

    Focal Loss 需要概率输入，这里统一接收 logits 并在内部做 softmax，
    使训练循环不必关心具体损失形式。

    ``class_weights`` 会让损失对象持有权重张量，必须随 criterion 一起移动到
    目标设备，否则在 MPS/CUDA 上会因权重仍在 CPU 而报错。
    """
    if loss_type == "focal":
        focal = FocalLoss(alpha=alpha, gamma=gamma, class_weights=class_weights)
        if device is not None:
            focal = focal.to(device)

        def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return focal(torch.softmax(logits, dim=-1), targets)

        return criterion

    if loss_type == "cce":
        weight = (
            torch.as_tensor(class_weights, dtype=torch.float32)
            if class_weights is not None
            else None
        )
        ce = torch.nn.CrossEntropyLoss(weight=weight)
        if device is not None:
            ce = ce.to(device)
        return lambda logits, targets: ce(logits, targets)

    raise ValueError(f"未知 loss_type：{loss_type}（应为 focal 或 cce）")


def make_batches(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """按 batch 迭代；自动跳过样本数为 1 的尾部 batch。"""
    indices = np.arange(len(X))
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        if len(batch_idx) < MIN_TRAIN_BATCH and start > 0:
            # 尾部只剩 1 个样本，丢弃以免 BatchNorm1d 报错。
            continue
        yield X[batch_idx], y[batch_idx]


def fit_model(
    model,
    X,
    y,
    config: TrainingConfig,
    *,
    num_classes: int,
    class_weights=None,
) -> dict:
    """执行一个完整的训练循环，返回 ``{"loss": [...], "accuracy": [...]}``。

    Args:
        model: 需实现 ``forward``、``l2_weight_parameters()`` 与 ``num_classes``。
        X: 特征矩阵，形状 ``(n_samples, n_features)``。
        y: 整数类别标签，形状 ``(n_samples,)``。
        config: 训练超参数。
        num_classes: 该次训练的类别数（flat 为 32，子模型为其 Formation 内的 Alliance 数）。
        class_weights: 可选的一维类别权重；为 None 时按 ``config`` 自动计算。
    """
    set_seed(config.seed)
    device = get_device()
    model.to(device)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, eps=config.adam_epsilon
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.lr_factor, patience=config.lr_patience
    )

    if class_weights is None and config.use_class_weights:
        class_weights = compute_balanced_class_weights(y, num_classes)

    criterion = build_criterion(
        config.loss_type,
        num_classes=num_classes,
        class_weights=class_weights,
        alpha=config.alpha,
        gamma=config.gamma,
        device=device,
    )
    weight_params = (
        model.l2_weight_parameters() if hasattr(model, "l2_weight_parameters") else []
    )
    rng = np.random.default_rng(config.seed)

    history = {"loss": [], "accuracy": []}
    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    model.train()
    for epoch in range(config.epochs):
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_count = 0

        for xb, yb in make_batches(X, y, config.batch_size, shuffle=True, rng=rng):
            xb_t = torch.as_tensor(xb, dtype=torch.float32, device=device)
            yb_t = torch.as_tensor(yb, dtype=torch.long, device=device)

            optimizer.zero_grad()
            logits = model(xb_t)
            loss = criterion(logits, yb_t)
            # 仅对 Dense 层 weight 施加 L2，对齐 TF 的 kernel_regularizer。
            if config.l2 > 0 and len(weight_params):
                loss = loss + config.l2 * sum(w.pow(2).sum() for w in weight_params)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(yb)
            with torch.no_grad():
                epoch_correct += int((logits.argmax(dim=-1) == yb_t).sum().item())
            epoch_count += len(yb)

        avg_loss = epoch_loss / max(epoch_count, 1)
        avg_acc = epoch_correct / max(epoch_count, 1)
        history["loss"].append(avg_loss)
        history["accuracy"].append(avg_acc)

        scheduler.step(avg_loss)

        if avg_loss < best_loss - 1e-9:
            best_loss = avg_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if config.verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(
                f"Epoch {epoch + 1:>4d}/{config.epochs} - loss: {avg_loss:.6f} "
                f"- accuracy: {avg_acc:.4f} "
                f"- lr: {optimizer.param_groups[0]['lr']:.2e}"
            )

        if patience_counter >= config.early_stopping_patience:
            if config.verbose:
                print(
                    f"Early stopping at epoch {epoch + 1} "
                    f"(best loss: {best_loss:.6f})"
                )
            break

    # restore_best_weights：加载训练损失最低时的权重。
    if best_state is not None:
        model.load_state_dict(best_state)

    return history


@torch.no_grad()
def predict_proba(
    model,
    X,
    *,
    device: torch.device | None = None,
    batch_size: int = 16384,
) -> np.ndarray:
    """返回 softmax 概率，形状 ``(n_samples, num_classes)``。"""
    device = device or get_device()
    model.to(device)
    model.eval()
    X = np.asarray(X, dtype=np.float32)
    output = np.empty((len(X), model.num_classes), dtype=np.float32)
    for start in range(0, len(X), batch_size):
        chunk = torch.as_tensor(
            X[start:start + batch_size], dtype=torch.float32, device=device
        )
        output[start:start + batch_size] = model.predict_proba(chunk).cpu().numpy()
    return output
