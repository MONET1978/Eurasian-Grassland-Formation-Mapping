"""训练 32 类 Alliance flat baseline（PyTorch 版本）。

本实验目标：
1. 使用作者 CSV 中的 315 个遥感/环境特征；
2. 不使用 X/Y 坐标作为模型输入；
3. 使用映射表中的 ``num`` 作为 32 类 Alliance 标签；
4. 只用训练集拟合 StandardScaler，避免测试集信息泄漏；
5. 默认使用 Focal Loss（论文 baseline），可用 ``--loss cce`` 切回交叉熵对照。

与论文 baseline 一致的超参数：
- 架构：256-128-64-32，Dense-BN-ReLU-Dropout(0.3)，L2=0.001（仅 Dense weight）
- 优化器：Adam(lr=0.001, eps=1e-7)
- 损失：Focal(alpha=0.25, gamma=2.0) + balanced class weights
- 调度：ReduceLROnPlateau(factor=0.5, patience=10)，EarlyStopping(patience=30, restore best)
- 批大小：64，最大 epoch：500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 以项目根目录为基准，避免从不同目录运行时找不到文件
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.author_dataset import load_author_dataset
from src.models.dnn import build_dnn
from src.training.trainer import TrainingConfig, fit_model, get_device, predict_proba

DATA_PATH = PROJECT_ROOT / "data/reference/author_dataset/traindata20250626_2.csv"
MAPPING_PATH = PROJECT_ROOT / "data/reference/author_dataset/traindata20250626_2_class_mapping.csv"
MODEL_DIR = PROJECT_ROOT / "data/outputs/models"

HIDDEN_UNITS = (256, 128, 64, 32)
DROPOUT = 0.3
L2 = 0.001


def run_training(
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
    """执行完整的训练-保存-评价流程（供交互主调脚本调用）。

    Args:
        data_path: 训练表 CSV 路径，默认作者数据集固定路径。
        mapping_path: 类别映射表 CSV 路径，默认作者数据集固定路径。
        model_dir: 模型输出目录，默认 ``data/outputs/models``。
        loss_type: ``focal``（论文 baseline）或 ``cce``（交叉熵对照）。
        epochs: 最大训练轮数。
        batch_size: 批大小。
        seed: 随机种子。
        test_size: 测试集比例。
        verbose: 是否打印训练过程。

    Returns:
        包含模型路径、Scaler 路径、测试精度、训练轮数等关键信息的字典。
    """
    model_dir = Path(model_dir or MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_author_dataset(
        data_path or DATA_PATH, mapping_path or MAPPING_PATH
    )
    class_names = dataset.alliance_names

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.alliance_y,
        test_size=test_size,
        random_state=seed,
        stratify=dataset.alliance_y,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    device = get_device()
    if verbose:
        print(f"使用设备: {device}")
        print(f"损失函数: {loss_type}")
        print(f"样本数: {dataset.X.shape[0]}  特征数: {dataset.num_features}")
        print(f"Alliance 类别数: {dataset.num_alliances}")
        print(f"训练集: {X_train.shape}  测试集: {X_test.shape}")

    config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        l2=L2,
        seed=seed,
        loss_type=loss_type,
        verbose=verbose,
    )
    model = build_dnn(
        input_dim=X_train.shape[1],
        num_classes=len(class_names),
        hidden_units=HIDDEN_UNITS,
        dropout=DROPOUT,
        l2=L2,
    )
    history = fit_model(model, X_train, y_train, config, num_classes=len(class_names))

    # ============================================================
    # 保存模型及复现所需的全部信息
    # ============================================================
    model_path = model_dir / "alliance_flat_dnn.pt"
    if model_path.exists():
        backup_path = (
            model_dir / f"alliance_flat_dnn_backup_{pd.Timestamp.now():%Y%m%d_%H%M%S}.pt"
        )
        backup_path.write_bytes(model_path.read_bytes())
        if verbose:
            print(f"已备份旧模型：{backup_path}")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "input_dim": X_train.shape[1],
                "num_classes": len(class_names),
                "hidden_units": list(HIDDEN_UNITS),
                "dropout": DROPOUT,
            },
        },
        model_path,
    )

    scaler_path = model_dir / "alliance_flat_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    metadata = {
        "feature_columns": dataset.feature_columns,
        "num_features": dataset.num_features,
        "num_classes": dataset.num_alliances,
        "class_names": class_names,
        "model": {
            "type": "AllianceDNN",
            "framework": "pytorch",
            "mode": "flat",
            "loss_type": loss_type,
            "input_dim": X_train.shape[1],
            "num_classes": len(class_names),
            "hidden_units": list(HIDDEN_UNITS),
            "dropout": DROPOUT,
        },
    }
    metadata_path = model_dir / "alliance_flat_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    history_path = model_dir / "alliance_flat_history.json"
    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if verbose:
        print("\n模型及相关文件已保存：")
        print("模型:", model_path)
        print("Scaler:", scaler_path)
        print("Metadata:", metadata_path)
        print("History:", history_path)

    # 测试集预测
    proba = predict_proba(model, X_test)
    y_pred = proba.argmax(axis=1)

    prediction_path = model_dir / f"alliance_flat_{loss_type}_test_predictions.csv"
    pd.DataFrame({"y_true": y_test, "y_pred": y_pred}).to_csv(
        prediction_path, index=False, encoding="utf-8-sig"
    )

    test_accuracy = float(accuracy_score(y_test, y_pred))
    if verbose:
        print("\n训练轮数:", len(history["loss"]))
        print("测试集 Accuracy:", test_accuracy)
        print("\n分类报告:")
        print(
            classification_report(
                y_test,
                y_pred,
                labels=np.arange(len(class_names)),
                target_names=class_names,
                zero_division=0,
            )
        )
        print("\n混淆矩阵:")
        print(confusion_matrix(y_test, y_pred))

    return {
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "metadata_path": str(metadata_path),
        "history_path": str(history_path),
        "prediction_path": str(prediction_path),
        "model_kind": "flat",
        "loss_type": loss_type,
        "epochs": len(history["loss"]),
        "test_accuracy": test_accuracy,
        "num_classes": len(class_names),
        "hidden_units": list(HIDDEN_UNITS),
        "dropout": DROPOUT,
        "l2": L2,
        "learning_rate": config.learning_rate,
        "batch_size": batch_size,
        "device": str(device),
        "feature_count": dataset.num_features,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 32 类 Alliance flat DNN。")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--mapping", type=Path, default=MAPPING_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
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
    summary = run_training(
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
