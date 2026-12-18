#------MLP_4_hierarchy_EA_best1218.py------
#------2026_12_18_Brinley_Hong------
# 欧亚草地 Formation→Alliance 层次分类（最佳模型迁移版）
#
# 迁移自 test1217 夜间搜索最佳配置：
#   - 网络：ResMLP（输入投影 315→256，3 个残差块，LayerNorm + SiLU，Dropout 0.3）；
#   - 训练：Focal Loss（alpha=0.25, gamma=2.0），无类别权重，Adam lr=5e-4，L2=1e-3；
#   - 监控：验证集 OA 早停，ReduceLROnPlateau(factor=0.5, patience=10)，patience=30；
#   - 集成：3 个随机种子（42,43,44）分别训练，推理时概率平均；
#   - 路由：层次软路由 P(Alliance=a)=Σ_f P(Formation=f)·P(Alliance=a|f)；
#   - 数据：traindata/EA_CA_traindata_deleted1217.csv（275 Alliance / 7 Formation）；
#   - 缺失：训练集中位数插补；分层 7:1:2 切分，seed=42；bootstrap=200。
#
# 输出目录（默认）：results/<训练表文件名>_hierarchy_best1218_<时间戳>（可用 --out-dir 指定）
# 说明：本脚本不改变现有 MLP_4_hierarchy_EA.py / QTP 脚本的默认行为。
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

DEFAULT_DATA = PROJECT_ROOT / "traindata" / "EA_CA_traindata_deleted1217.csv"
# 标签、坐标、编号与质量标记列：自动排除，不参与建模
NON_FEATURE_COLUMNS = [
    "Index", "Alliance", "Formation", "num",
    "X", "Y", "x", "y", "lon", "lat", "longitude", "latitude",
    "system:index", ".geo", "FormationCode", "Group", "GroupCode",
    "SubFormation", "SubtypeCode", "Region", "CoordFlag", "Included",
    "LabelN", "NRows", "PixelRows",
]


def parse_args(argv=None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="欧亚草地 Formation→Alliance 最佳 ResMLP 集成模型（软路由）")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="样点特征表路径；特征列由表头自动识别")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="输出目录；缺省按训练表名 + 时间戳新建")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default="42,43,44",
                        help="逗号分隔的多种子；空字符串表示只用 --seed")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟测试：3 epoch + 每类最多 12 个样本")
    parser.add_argument("--device", default=None, help="cpu / cuda / mps，默认自动选择")
    args = parser.parse_args(argv)

    stem = Path(args.data).stem
    if args.out_dir is None:
        suffix = "smoke" if args.smoke else "best1218"
        out_dir = make_run_dir(PROJECT_ROOT / "results" / f"{stem}_hierarchy_{suffix}")
    else:
        out_dir = args.out_dir
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    return ExperimentConfig(
        data=args.data,
        out_dir=out_dir,
        meta_columns=tuple(NON_FEATURE_COLUMNS),
        expected_features=None,  # 自动按表头识别生态特征列
        task=f"Eurasia grassland ({stem}) ResMLP ensemble3 soft-routing hierarchical classification",
        split="stratified",
        test_size=0.2,
        val_size=0.1,
        model="hierarchy",
        arch="resmlp",
        activation="silu",
        hidden_units=(256, 256, 256),
        dropout=0.3,
        loss="focal",
        alpha=0.25,
        gamma=2.0,
        class_weight_mode="none",
        class_weight_cap=3.0,
        monitor="oa",
        routing="soft",
        seeds=seeds,
        na_policy="median",
        epochs=3 if args.smoke else args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        l2=args.l2,
        seed=args.seed,
        bootstrap=args.bootstrap,
        smoke=args.smoke,
        device=args.device,
    )


if __name__ == "__main__":
    raise SystemExit(main_entry(parse_args()))
