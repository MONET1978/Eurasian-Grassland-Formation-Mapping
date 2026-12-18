#------MLP_4_hierarchy_QTP1207.py------
#------2026_12_07_Brinley_Hong------
# 青藏高原（QTP）草地 Formation→Alliance 层次化分类（PyTorch，R4 固定方案）
#
# 固定训练口径：
#   - 模型：Formation 父模型 + 每个 Formation 下的 Alliance 子模型；
#   - 损失：普通 CrossEntropyLoss（无类权重 / Focal / label smoothing）；
#   - 早停与最优权重：验证集 macro-F1；学习率调度仍按 val_loss；
#   - 切分：按 Alliance 分层随机 70:10:20，seed=42；
#   - 缺失值：显式剔除含 NaN/Inf 的行，并记录缺失最多的波段；
#   - 网络：hidden (256,128,64,32)，dropout 0.3，L2 1e-3，Adam 1e-3，batch 64；
#   - 训练：最多 500 epoch，early stopping patience 30，bootstrap 1000。
#
# 数据输入：traindata/QTP_traindata1207.csv（标签内嵌：Alliance/Formation/num）
# 输出目录：results/QTP1207_R4_<YYYYmmdd_HHMMSS>（每次运行独立，可回访）
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 复用父目录的共享训练核心（保持脚本可被直接 python 运行）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hierarchy_core import (  # noqa: E402
    PROJECT_ROOT,
    ExperimentConfig,
    main_entry,
    make_run_dir,
)

DEFAULT_DATA = PROJECT_ROOT / "traindata" / "QTP_traindata1207.csv"
DEFAULT_OUT = PROJECT_ROOT / "results" / "QTP1207_R4"
SMOKE_OUT = PROJECT_ROOT / "results" / "QTP1207_smoke_slim"
# 标签/元数据列，不参与建模
META_COLUMNS = ["Index", "Alliance", "X", "Y", "num", "Formation"]
EXPECTED_FEATURES = 315


def parse_args(argv=None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="青藏高原草地 Formation→Alliance 层次分类（R4 固定方案）")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="输出目录基名，实际目录会自动追加运行时间戳")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟测试：3 epoch + 每类最多 12 个样本")
    parser.add_argument("--device", default=None, help="cpu / cuda / mps，默认自动选择")
    args = parser.parse_args(argv)

    base_out = args.out_dir if args.out_dir is not None else (
        SMOKE_OUT if args.smoke else DEFAULT_OUT)
    out_dir = make_run_dir(Path(base_out))
    return ExperimentConfig(
        data=args.data,
        out_dir=out_dir,
        meta_columns=tuple(META_COLUMNS),
        expected_features=EXPECTED_FEATURES,
        task="QTP grassland Formation->Alliance hierarchical classification (QTP subset, R4)",
        test_size=args.test_size,
        val_size=args.val_size,
        epochs=3 if args.smoke else args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        l2=args.l2,
        seed=args.seed,
        bootstrap=args.bootstrap,
        smoke=args.smoke,
        device=args.device,
        # R4 固定训练口径
        loss="cce",
        class_weight_mode="none",
        monitor="macro_f1",
        evaluate_val=True,
    )


if __name__ == "__main__":
    raise SystemExit(main_entry(parse_args()))
