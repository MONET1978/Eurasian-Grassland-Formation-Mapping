#------MLP_4_hierarchy1215_EACA.py------
#------2026_12_15_Brinley_Hong------
# 欧亚草地 Formation→Alliance 层次化分类（EA_CA 1207 数据验证版）
#
# 数据输入（默认）：traindata/EA_CA_traindata1207.csv
#   321 列 = 6 个标签/坐标列 + 315 个数值特征；23,309 样点，403 Alliance，7 Formation。
# 与 EA349 的关系：模型、损失、优化器、评估指标、缺失值与类别权重选项完全一致；
#   仅更换数据常量（315 特征、6 元数据列），并额外支持稀有群系 one-vs-rest gate。
# 输出目录（默认）：results/20261215_hierarchy_eaca1207_<na_policy>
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
)

DEFAULT_DATA = PROJECT_ROOT / "traindata" / "EA_CA_traindata1207.csv"
DEFAULT_OUT = PROJECT_ROOT / "results" / "20261215_hierarchy_eaca1207"
# 标签/坐标列；X/Y 仅用于空间分块切分与预测输出，不参与建模
META_COLUMNS = ["Index", "Alliance", "X", "Y", "num", "Formation"]
EXPECTED_FEATURES = 315


def parse_args(argv=None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="欧亚草地 Formation→Alliance 层次分类（EA_CA 1207 样点）")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["stratified", "spatial"], default="stratified")
    parser.add_argument("--block-deg", type=float, default=0.5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--model", choices=["hierarchy", "flat", "both"], default="hierarchy")
    parser.add_argument("--loss", choices=["focal", "cce"], default="focal")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--class-weights", choices=["none", "balanced", "sqrt", "capped"],
                        default="balanced", help="类别权重模式；none/低强度更利于 OA")
    parser.add_argument("--class-weight-cap", type=float, default=3.0)
    parser.add_argument("--monitor", choices=["loss", "oa"], default="loss",
                        help="早停与调度监控指标：loss 或 val OA")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--na-policy", choices=["drop", "median", "zero"], default="drop",
                        help="缺失值处理：drop 整行剔除 / median 训练集中位数插补 / zero 0 填充")
    parser.add_argument("--drop-features", default="",
                        help="逗号分隔的待剔除特征名，如 Aspect,某些冗余列")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟测试：3 epoch + 每类最多 12 个样本")
    parser.add_argument("--device", default=None, help="cpu / cuda / mps，默认自动选择")
    parser.add_argument("--rare-gates", default="",
                        help="逗号分隔的稀有 Formation 名称，为每个训练 one-vs-rest gate；"
                             "空=关闭（既有行为不变）")
    parser.add_argument("--gate-threshold", type=float, default=None,
                        help="gate 固定阈值；缺省则在训练集 cross-fitting 的 OOF 概率上自动选取")
    parser.add_argument("--gate-fp-cap", type=float, default=0.01,
                        help="阈值选取时非目标类误报率上限，用于界定对其他类的影响")
    parser.add_argument("--gate-folds", type=int, default=5,
                        help="gate 交叉拟合折数（OOF 概率与阈值选择）")
    parser.add_argument("--gate-epochs", type=int, default=120,
                        help="单个 gate 的最大训练轮数")
    args = parser.parse_args(argv)

    if args.out_dir is None:
        out_dir = (PROJECT_ROOT / "results" / "20261215_hierarchy_eaca1207_smoke"
                   if args.smoke
                   else DEFAULT_OUT.with_name(f"{DEFAULT_OUT.name}_{args.na_policy}"))
    else:
        out_dir = args.out_dir
    drop_features = tuple(c.strip() for c in args.drop_features.split(",") if c.strip())
    return ExperimentConfig(
        data=args.data,
        out_dir=out_dir,
        meta_columns=tuple(META_COLUMNS),
        expected_features=EXPECTED_FEATURES,
        task="Eurasia grassland (EA_CA 1207) Formation->Alliance hierarchical classification",
        split=args.split,
        block_deg=args.block_deg,
        test_size=args.test_size,
        val_size=args.val_size,
        model=args.model,
        loss=args.loss,
        alpha=args.alpha,
        gamma=args.gamma,
        class_weight_mode=args.class_weights,
        class_weight_cap=args.class_weight_cap,
        monitor=args.monitor,
        drop_features=drop_features,
        na_policy=args.na_policy,
        epochs=3 if args.smoke else args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        l2=args.l2,
        seed=args.seed,
        bootstrap=args.bootstrap,
        smoke=args.smoke,
        device=args.device,
        rare_gates=tuple(c.strip() for c in args.rare_gates.split(",") if c.strip()),
        gate_threshold=args.gate_threshold,
        gate_fp_cap=args.gate_fp_cap,
        gate_folds=args.gate_folds,
        gate_epochs=3 if args.smoke else args.gate_epochs,
    )


if __name__ == "__main__":
    raise SystemExit(main_entry(parse_args()))
