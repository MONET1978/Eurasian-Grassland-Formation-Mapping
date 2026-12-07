"""Formation → Alliance 两级层次分类（PyTorch）。

对应论文的层次训练流程，也与作者参考代码 07–10 的结构一致：

1. 先训练 9 类 Formation 父模型；
2. 再为每个包含多个 Alliance 的 Formation 训练一个子模型，子模型只使用
   该 Formation 内的样本、并使用局部类别编码；
3. 只含单一 Alliance 的 Formation 不训练子模型，推理时直接映射（直通）；
4. 推理时按父模型预测的 Formation 路由到对应子模型，再把局部编码还原为
   全局 ``num``。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.dnn import AllianceDNN, build_dnn
from src.training.trainer import TrainingConfig, fit_model, predict_proba
from src.utils.seed import set_seed

DEFAULT_HIDDEN_UNITS = (256, 128, 64, 32)
DEFAULT_DROPOUT = 0.3


@dataclass
class HierarchySpec:
    """两级标签结构。

    Attributes:
        formation_names: 索引与 Formation 编码一致的名称列表。
        alliance_names: 索引与 Alliance ``num`` 一致的名称列表。
        children: Formation 编码 → 该组内按升序排列的全局 Alliance ``num``（长度 ≥ 2）。
        singletons: Formation 编码 → 唯一的全局 Alliance ``num``。
    """

    formation_names: list[str]
    alliance_names: list[str]
    children: dict[int, list[int]] = field(default_factory=dict)
    singletons: dict[int, int] = field(default_factory=dict)

    @property
    def num_formations(self) -> int:
        return len(self.formation_names)

    @property
    def num_alliances(self) -> int:
        return len(self.alliance_names)

    def local_map(self, formation_index: int) -> np.ndarray:
        """返回把全局 Alliance ``num`` 映射为局部编码的查找表。"""
        nums = self.children[formation_index]
        table = np.full(max(nums) + 1, -1, dtype=np.int64)
        table[nums] = np.arange(len(nums), dtype=np.int64)
        return table


@dataclass
class HierarchicalModels:
    """训练好或加载后的层次模型集合。"""

    formation_model: AllianceDNN
    child_models: dict[int, AllianceDNN]
    histories: dict[str, dict] = field(default_factory=dict)


def build_hierarchy(
    mapping: pd.DataFrame,
    *,
    alliance_names: list[str],
    formation_names: list[str],
) -> HierarchySpec:
    """依据类别映射表构建两级标签结构。"""
    name_to_index = {name: index for index, name in enumerate(formation_names)}
    grouped: dict[int, list[int]] = {index: [] for index in range(len(formation_names))}
    for _, row in mapping.iterrows():
        formation_index = name_to_index.get(row["Formation"])
        if formation_index is None:
            raise ValueError(f"映射表出现未知 Formation：{row['Formation']}")
        grouped[formation_index].append(int(row["num"]))

    children: dict[int, list[int]] = {}
    singletons: dict[int, int] = {}
    for formation_index, nums in grouped.items():
        nums = sorted(nums)
        if not nums:
            raise ValueError(f"Formation {formation_names[formation_index]} 没有任何 Alliance")
        if len(nums) == 1:
            singletons[formation_index] = nums[0]
        else:
            children[formation_index] = nums

    return HierarchySpec(
        formation_names=list(formation_names),
        alliance_names=list(alliance_names),
        children=children,
        singletons=singletons,
    )


def train_hierarchy(
    X_train: np.ndarray,
    formation_y: np.ndarray,
    alliance_y: np.ndarray,
    spec: HierarchySpec,
    config: TrainingConfig,
    *,
    hidden_units=DEFAULT_HIDDEN_UNITS,
    dropout: float = DEFAULT_DROPOUT,
) -> HierarchicalModels:
    """训练 Formation 父模型与各 Formation 内的 Alliance 子模型。"""
    X_train = np.asarray(X_train, dtype=np.float32)
    formation_y = np.asarray(formation_y, dtype=np.int64)
    alliance_y = np.asarray(alliance_y, dtype=np.int64)
    input_dim = X_train.shape[1]

    set_seed(config.seed)
    formation_model = build_dnn(
        input_dim, spec.num_formations, hidden_units=hidden_units, dropout=dropout
    )
    histories = {
        "formation": fit_model(
            formation_model, X_train, formation_y, config, num_classes=spec.num_formations
        )
    }

    child_models: dict[int, AllianceDNN] = {}
    for formation_index, nums in spec.children.items():
        mask = formation_y == formation_index
        X_child = X_train[mask]
        if len(X_child) < 2:
            raise ValueError(
                f"Formation {formation_index} 的样本数不足（{len(X_child)}），无法训练子模型"
            )
        local_y = spec.local_map(formation_index)[alliance_y[mask]]
        if (local_y < 0).any():
            raise ValueError(f"Formation {formation_index} 的子集出现组外 Alliance 标签")

        set_seed(config.seed)
        child = build_dnn(
            input_dim, len(nums), hidden_units=hidden_units, dropout=dropout
        )
        histories[f"formation_{formation_index:02d}"] = fit_model(
            child, X_child, local_y, config, num_classes=len(nums)
        )
        child_models[formation_index] = child

    return HierarchicalModels(
        formation_model=formation_model,
        child_models=child_models,
        histories=histories,
    )


def _route_core(
    models: HierarchicalModels,
    spec: HierarchySpec,
    X: np.ndarray,
    *,
    device: torch.device | None = None,
    batch_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按预测 Formation 路由，返回 ``(formation_pred, alliance_pred, confidence)``。

    置信度定义为 ``P(Formation) × P(Alliance | Formation)``；单类直通
    Formation 的第二个因子恒为 1，因此置信度退化为该 Formation 的概率。
    """
    X = np.asarray(X, dtype=np.float32)
    formation_proba = predict_proba(
        models.formation_model, X, device=device, batch_size=batch_size
    )
    formation_pred = formation_proba.argmax(axis=1)
    alliance_pred = np.full(len(X), -1, dtype=np.int64)
    confidence = np.zeros(len(X), dtype=np.float32)

    for formation_index in np.unique(formation_pred):
        formation_index = int(formation_index)
        mask = formation_pred == formation_index
        formation_probability = formation_proba[mask, formation_index]

        if formation_index in spec.singletons:
            alliance_pred[mask] = spec.singletons[formation_index]
            confidence[mask] = formation_probability
        elif formation_index in models.child_models:
            child = models.child_models[formation_index]
            child_proba = predict_proba(
                child, X[mask], device=device, batch_size=batch_size
            )
            local_pred = child_proba.argmax(axis=1)
            alliance_pred[mask] = np.asarray(
                spec.children[formation_index], dtype=np.int64
            )[local_pred]
            confidence[mask] = formation_probability * child_proba[
                np.arange(len(local_pred)), local_pred
            ]
        else:
            raise ValueError(
                f"Formation 编码 {formation_index} 既无子模型也无单类映射"
            )

    if (alliance_pred < 0).any():
        raise ValueError("存在未能路由的样本")
    return formation_pred.astype(np.int64), alliance_pred, confidence


def route_hierarchical(
    models: HierarchicalModels,
    spec: HierarchySpec,
    X: np.ndarray,
    *,
    device: torch.device | None = None,
    batch_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """按预测 Formation 路由并还原全局 Alliance 编码。

    Returns:
        ``(formation_pred, alliance_pred)``，均为长度 ``len(X)`` 的整数数组。
    """
    formation_pred, alliance_pred, _ = _route_core(
        models, spec, X, device=device, batch_size=batch_size
    )
    return formation_pred, alliance_pred


def route_hierarchical_proba(
    models: HierarchicalModels,
    spec: HierarchySpec,
    X: np.ndarray,
    *,
    device: torch.device | None = None,
    batch_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """路由并返回 ``(alliance_pred, confidence)``，供栅格预测使用。

    ``confidence`` 为 ``P(Formation) × P(Alliance | Formation)``，取值 ``(0, 1]``。
    """
    _, alliance_pred, confidence = _route_core(
        models, spec, X, device=device, batch_size=batch_size
    )
    return alliance_pred, confidence


# --------------------------------------------------------------------------- #
# 工件存取
# --------------------------------------------------------------------------- #
def _save_classifier(model: AllianceDNN, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "input_dim": model.input_dim,
                "num_classes": model.num_classes,
                "hidden_units": list(model.hidden_units),
                "dropout": model.dropout,
            },
        },
        path,
    )


def _load_classifier(path: Path) -> AllianceDNN:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = AllianceDNN(
        input_dim=int(config["input_dim"]),
        num_classes=int(config["num_classes"]),
        hidden_units=tuple(config["hidden_units"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def save_hierarchy(
    model_dir: str | Path,
    models: HierarchicalModels,
    spec: HierarchySpec,
) -> dict:
    """保存父模型、子模型与标签结构，返回各工件路径。"""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    formation_path = model_dir / "formation_dnn.pt"
    _save_classifier(models.formation_model, formation_path)

    child_paths: dict[str, str] = {}
    for formation_index, child in models.child_models.items():
        child_path = model_dir / "children" / f"formation_{formation_index:02d}.pt"
        _save_classifier(child, child_path)
        child_paths[str(formation_index)] = str(child_path)

    spec_path = model_dir / "hierarchy.json"
    spec_path.write_text(
        json.dumps(
            {
                "formation_names": spec.formation_names,
                "alliance_names": spec.alliance_names,
                "children": {str(k): v for k, v in spec.children.items()},
                "singletons": {str(k): v for k, v in spec.singletons.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "formation_model": str(formation_path),
        "children": child_paths,
        "hierarchy": str(spec_path),
    }


def load_hierarchy(model_dir: str | Path) -> tuple[HierarchicalModels, HierarchySpec]:
    """加载 :func:`save_hierarchy` 产出的模型与标签结构。"""
    model_dir = Path(model_dir)
    payload = json.loads((model_dir / "hierarchy.json").read_text(encoding="utf-8"))
    spec = HierarchySpec(
        formation_names=list(payload["formation_names"]),
        alliance_names=list(payload["alliance_names"]),
        children={int(k): list(v) for k, v in payload["children"].items()},
        singletons={int(k): int(v) for k, v in payload["singletons"].items()},
    )
    formation_model = _load_classifier(model_dir / "formation_dnn.pt")
    child_models = {
        formation_index: _load_classifier(
            model_dir / "children" / f"formation_{formation_index:02d}.pt"
        )
        for formation_index in spec.children
    }
    return HierarchicalModels(formation_model, child_models), spec
