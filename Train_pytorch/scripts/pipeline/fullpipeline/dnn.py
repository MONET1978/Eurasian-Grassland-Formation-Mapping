"""论文 baseline DNN 架构（PyTorch 实现）。

网络结构按当前已确认的论文描述实现；输入特征维度由数据集决定。

与原始 TensorFlow 版本保持一致的关键不变量：
- 隐藏层宽度：[256, 128, 64, 32]
- 每层顺序：Dense → BatchNormalization → ReLU → Dropout(0.3)
- 输出层：Dense(num_classes) + softmax
- Dense 层权重初始化为 glorot_uniform（xavier_uniform），偏置为 0，
  与 tf.keras.layers.Dense 默认行为一致。
- BatchNormalization momentum=0.01（对应 TF 的 0.99）、eps=1e-3，
  与 tf.keras.layers.BatchNormalization 默认行为一致。
- L2 正则仅作用于 Dense 层的 kernel（weight），不作用于偏置与 BN 参数，
  通过 :meth:`AllianceDNN.l2_weight_parameters` 暴露给训练循环。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class AllianceDNN(nn.Module):
    """全连接植被 Alliance 分类网络。

    ``forward`` 返回未归一化的 logits（便于与 ``torch.nn.CrossEntropyLoss``
    或 Focal Loss 配合）；需要概率时调用 :meth:`predict_proba`。
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_units: Sequence[int] = (256, 128, 64, 32),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_units = tuple(int(u) for u in hidden_units)
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for index, units in enumerate(self.hidden_units):
            dense = nn.Linear(in_features, units)
            # 对齐 tf.keras.layers.Dense 默认初始化。
            nn.init.xavier_uniform_(dense.weight)
            nn.init.zeros_(dense.bias)
            layers.append(dense)
            # 对齐 tf.keras.layers.BatchNormalization 默认 momentum=0.99、eps=1e-3。
            layers.append(nn.BatchNorm1d(units, momentum=0.01, eps=1e-3))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))
            in_features = units

        output_layer = nn.Linear(in_features, self.num_classes)
        nn.init.xavier_uniform_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        layers.append(output_layer)

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回未归一化 logits，形状为 ``(batch, num_classes)``。"""
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """返回 softmax 概率，形状为 ``(batch, num_classes)``。"""
        return torch.softmax(self.forward(x), dim=-1)

    def l2_weight_parameters(self) -> list[nn.Parameter]:
        """返回仅需施加 L2 正则的 Dense 层 weight 参数。

        对应 TF 中 ``kernel_regularizer=l2(...)`` 只作用于 kernel、
        不作用于 bias 和 BatchNormalization 参数的行为。
        """
        return [
            module.weight
            for module in self.net
            if isinstance(module, nn.Linear)
        ]


def build_dnn(
    input_dim: int,
    num_classes: int,
    hidden_units: Sequence[int] = (256, 128, 64, 32),
    dropout: float = 0.3,
    l2: float = 0.001,
) -> AllianceDNN:
    """构建全连接分类网络。

    Args:
        input_dim: 输入特征数量。
        num_classes: 输出类别数，可为 9 或 32。
        hidden_units: 隐藏层宽度，论文 baseline 为 [256, 128, 64, 32]。
        dropout: Dropout 比例，论文 baseline 为 0.3。
        l2: Dense 层 L2 正则化系数，论文 baseline 为 0.001。
            该值仅用于记录，实际正则由训练循环通过
            :meth:`AllianceDNN.l2_weight_parameters` 施加。
    """
    del l2  # 仅保持与旧接口兼容；正则化在训练侧施加。
    return AllianceDNN(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_units=hidden_units,
        dropout=dropout,
    )
