"""训练 Formation → Alliance 两级层次 DNN（PyTorch 版本）。

流程与作者的 07–10 号参考 notebook 一致：

1. 训练 9 类 Formation 父模型；
2. 为每个含多个 Alliance 的 Formation 训练子模型（局部编码、仅用组内样本）；
3. 只含单一 Alliance 的 Formation 不训练子模型，推理时直通；
4. 测试集上按父模型预测的 Formation 路由，还原全局 Alliance 编码。

与 flat baseline 共用 :mod:`src.training.trainer` 的训练循环，超参数一致：
256-128-64-32、Dropout 0.3、L2 0.001、Adam(1e-3, eps=1e-7)、
Focal Loss(alpha=0.25, gamma=2.0) + balanced class weights。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.author_dataset import load_author_dataset
from src.models.hierarchical import (
    DEFAULT_DROPOUT,
    DEFAULT_HIDDEN_UNITS,
    build_hierarchy,
    route_hierarchical,
    save_hierarchy,
    train_hierarchy,
)
from src.training.trainer import TrainingConfig, get_device

DATA_PATH = PROJECT_ROOT / "data/reference/author_dataset/traindata20250626_2.csv"
MAPPING_PATH = PROJECT_ROOT / "data/reference/author_dataset/traindata20250626_2_class_mapping.csv"
MODEL_DIR = PROJECT_ROOT / "data/outputs/models"
HIERARCHY_DIR = MODEL_DIR / "hierarchy"

L2 = 0.001


def run_hierarchy_training(
    data_path: Path | None = None,
    mapping_path: Path | None = None,
    model_dir: Path | None = None,
    *,
    loss_type: str = "focal",
    epochs: int = 500,
    batch_size: int = 64,
    seed: int = 42,
    test_size: float = 0.2,
    verbose: bool = True,
) -> dict:
    """训练层级模型、评估并保存工件，返回摘要字典。"""
    model_dir = Path(model_dir or HIERARCHY_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_author_dataset(
        data_path or DATA_PATH, mapping_path or MAPPING_PATH
    )
    spec = build_hierarchy(
        dataset.mapping,
        alliance_names=dataset.alliance_names,
        formation_names=dataset.formation_names,
    )

    X_train, X_test, alliance_train, alliance_test, formation_train, formation_test = (
        train_test_split(
            dataset.X,
            dataset.alliance_y,
            dataset.formation_y,
            test_size=test_size,
            random_state=seed,
            stratify=dataset.alliance_y,
        )
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    device = get_device()
    if verbose:
        print(f"使用设备: {device}")
        print(f"损失函数: {loss_type}")
        print(f"Formation 数: {spec.num_formations}  Alliance 数: {spec.num_alliances}")
        print(f"含子模型的 Formation: {sorted(spec.children)}")
        print(f"单类直通 Formation: {sorted(spec.singletons)}")
        print(f"训练集: {X_train.shape}  测试集: {X_test.shape}")

    config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        l2=L2,
        seed=seed,
        loss_type=loss_type,
        verbose=verbose,
    )
    models = train_hierarchy(
        X_train,
        formation_train,
        alliance_train,
        spec,
        config,
        hidden_units=DEFAULT_HIDDEN_UNITS,
        dropout=DEFAULT_DROPOUT,
    )

    # 保存层次工件
    artifact_paths = save_hierarchy(model_dir, models, spec)
    scaler_path = model_dir / "hierarchy_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    metadata = {
        "feature_columns": dataset.feature_columns,
        "num_features": dataset.num_features,
        "num_alliances": spec.num_alliances,
        "num_formations": spec.num_formations,
        "alliance_names": spec.alliance_names,
        "formation_names": spec.formation_names,
        # class_names 与 alliance_names 同义；保留该键以复用渲染/预测链路的
        # 类别名称读取逻辑（两者均按全局 Alliance num 索引）。
        "class_names": spec.alliance_names,
        "children": {str(k): v for k, v in spec.children.items()},
        "singletons": {str(k): v for k, v in spec.singletons.items()},
        "model": {
            "type": "AllianceDNN",
            "framework": "pytorch",
            "mode": "hierarchy",
            "loss_type": loss_type,
            "hidden_units": list(DEFAULT_HIDDEN_UNITS),
            "dropout": DEFAULT_DROPOUT,
        },
    }
    metadata_path = model_dir / "hierarchy_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    history_path = model_dir / "hierarchy_history.json"
    history_path.write_text(
        json.dumps(models.histories, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 测试集路由评估
    formation_pred, alliance_pred = route_hierarchical(models, spec, X_test)
    formation_accuracy = float(accuracy_score(formation_test, formation_pred))
    alliance_accuracy = float(accuracy_score(alliance_test, alliance_pred))

    prediction_path = model_dir / f"hierarchy_{loss_type}_test_predictions.csv"
    pd.DataFrame(
        {
            "alliance_true": alliance_test,
            "alliance_pred": alliance_pred,
            "formation_true": formation_test,
            "formation_pred": formation_pred,
        }
    ).to_csv(prediction_path, index=False, encoding="utf-8-sig")

    if verbose:
        print(f"\nFormation 测试精度: {formation_accuracy:.4f}")
        print(f"Alliance 测试精度: {alliance_accuracy:.4f}")
        print("\nAlliance 分类报告:")
        print(
            classification_report(
                alliance_test,
                alliance_pred,
                labels=np.arange(spec.num_alliances),
                target_names=spec.alliance_names,
                zero_division=0,
            )
        )

    return {
        "model_dir": str(model_dir),
        "formation_model": artifact_paths["formation_model"],
        "hierarchy": artifact_paths["hierarchy"],
        "scaler_path": str(scaler_path),
        "metadata_path": str(metadata_path),
        "history_path": str(history_path),
        "prediction_path": str(prediction_path),
        "model_kind": "hierarchy",
        "loss_type": loss_type,
        "formation_accuracy": formation_accuracy,
        "alliance_accuracy": alliance_accuracy,
        "num_formations": spec.num_formations,
        "num_alliances": spec.num_alliances,
        "child_count": len(spec.children),
        "singleton_count": len(spec.singletons),
        "device": str(device),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 Formation→Alliance 层次 DNN。")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--mapping", type=Path, default=MAPPING_PATH)
    parser.add_argument("--model-dir", type=Path, default=HIERARCHY_DIR)
    parser.add_argument(
        "--loss", dest="loss_type", choices=["focal", "cce"], default="focal"
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_hierarchy_training(
        data_path=args.data,
        mapping_path=args.mapping,
        model_dir=args.model_dir,
        loss_type=args.loss_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        test_size=args.test_size,
    )
    print("\n训练摘要:", summary)


if __name__ == "__main__":
    main()
