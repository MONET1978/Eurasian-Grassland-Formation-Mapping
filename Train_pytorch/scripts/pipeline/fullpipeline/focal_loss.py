"""可配置的 PyTorch Focal Loss 实现。

默认参数来自论文。作者仓库中还出现了将 balanced class weights 乘到
逐类别 loss 上的实现，本模块通过可选参数提供这一实验分支；它不改变
默认 baseline 的行为。

与原始 TensorFlow 版本保持一致的关键不变量：
- ``alpha=0.25``、``gamma=2.0``。
- 对概率做 ``[epsilon, 1-epsilon]`` 裁剪，避免 ``log(0)``。
- ``cross_entropy = -y_true * log(y_pred)``，权重 ``alpha * (1 - y_pred)^gamma``。
- 可选 ``class_weights`` 按类别广播乘到逐类别 loss 上。
- 返回逐样本 loss（沿类别维度求和），形状为 ``(batch,)``。
"""

from __future__ import annotations

import torch


def focal_loss(alpha: float = 0.25, gamma: float = 2.0, class_weights=None):
    """返回一个按样本计算的多分类 Focal Loss。

    Args:
        alpha: 正类项权重，论文报告值为 0.25。
        gamma: 难样本聚焦参数，论文报告值为 2.0。
        class_weights: 可选的一维类别权重。传入后按类别乘到 loss 上，
            对应作者 Notebook 中的 balanced class weight 实验分支。
    """
    alpha = float(alpha)
    gamma = float(gamma)

    weight_tensor = None
    if class_weights is not None:
        weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32)

    def loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        # 裁剪概率，避免 log(0) 产生 NaN 或无穷值。
        y_pred = y_pred.float()
        y_true = y_true.to(y_pred.dtype)
        eps = torch.finfo(y_pred.dtype).eps
        y_pred = y_pred.clamp(min=eps, max=1.0 - eps)
        cross_entropy = -y_true * torch.log(y_pred)
        weight = alpha * torch.pow(1.0 - y_pred, gamma)
        per_class_loss = weight * cross_entropy
        if weight_tensor is not None:
            per_class_loss = per_class_loss * weight_tensor.to(
                per_class_loss.device, per_class_loss.dtype
            )
        return per_class_loss.sum(dim=-1)

    return loss


class FocalLoss(torch.nn.Module):
    """面向 PyTorch 训练循环的 Focal Loss 模块。

    支持两种标签形式：

    * ``y_true`` 为 one-hot 浮点张量，形状 ``(batch, num_classes)``；
    * ``y_true`` 为整数类别索引，形状 ``(batch,)``。

    ``y_pred`` 始终为 softmax 后的概率张量，形状 ``(batch, num_classes)``。
    返回 batch 内的平均 loss。
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        class_weights=None,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                torch.as_tensor(class_weights, dtype=torch.float32),
            )
        else:
            self.class_weights = None

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if y_true.dim() == 1:
            y_true = torch.nn.functional.one_hot(
                y_true.long(), num_classes=y_pred.shape[-1]
            ).to(y_pred.dtype)
        per_sample = focal_loss(
            alpha=self.alpha,
            gamma=self.gamma,
            class_weights=(
                self.class_weights.detach().cpu().tolist()
                if self.class_weights is not None
                else None
            ),
        )(y_true, y_pred)
        return per_sample.mean()
