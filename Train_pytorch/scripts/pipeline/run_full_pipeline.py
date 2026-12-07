"""Alliance 植被分类 · 端到端流水线（非交互）。

把 scripts/ 下的功能模块串成一条可复现、可断点续跑的命令行流水线：

    audit → train → evaluate → preprocess → predict → render

设计原则：
- 只做编排：所有计算仍由原模块承担，不复制训练/预测/渲染实现；
- 每个阶段的结果实时写入 ``experiments/<run_id>/manifest.json``，
  中途失败时已完成阶段可复用；
- 硬性门禁（特征数、类别数、映射完整性、波段顺序、有效像元比例）
  不通过即中止，不做静默降级。

用法示例::

    # 训练 + 评估（默认，不涉及栅格）
    python scripts/run_full_pipeline.py --model hierarchy

    # 全流程：训练 → 评估 → 预处理 → 分块预测 → 出图
    python scripts/run_full_pipeline.py --model hierarchy \
        --raster data/raw/raster/Xinjiang_DNN_315_Features_Test01.tif

    # 复用已有模型，只做预处理与出图
    python scripts/run_full_pipeline.py --model hierarchy \
        --stages preprocess,predict,render \
        --raster data/raw/raster/Xinjiang_DNN_315_Features_Test01.tif
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# 以项目根目录为基准，避免从不同目录运行时找不到模块
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = PROJECT_ROOT / "data/reference/author_dataset/traindata20250626_2.csv"
MAPPING_PATH = (
    PROJECT_ROOT / "data/reference/author_dataset/traindata20250626_2_class_mapping.csv"
)
MODEL_DIR = PROJECT_ROOT / "data/outputs/models"
HIERARCHY_DIR = MODEL_DIR / "hierarchy"
MAP_DIR = PROJECT_ROOT / "data/outputs/maps"
FIGURE_DIR = PROJECT_ROOT / "data/outputs/figures"
AUDIT_DIR = PROJECT_ROOT / "data/outputs/raster_audit"
FEATURE_DIR = PROJECT_ROOT / "data/processed/features"
RUN_ROOT = PROJECT_ROOT / "experiments/runs"

STAGE_ORDER = ["audit", "train", "evaluate", "preprocess", "predict", "render"]
MIN_VALID_FRACTION = 0.5


def log(message: str) -> None:
    print(f"[pipeline] {message}", flush=True)


# --------------------------------------------------------------------------- #
# 阶段一：数据审查
# --------------------------------------------------------------------------- #
def stage_audit(data_path: Path, mapping_path: Path) -> dict:
    """审查训练表与映射表；不满足训练要求时抛出异常。"""
    from scripts.audit_training_data import run_audit
    from scripts.main_controller import is_dataset_trainable

    audit = run_audit(data_path, mapping_path)
    trainable, problems = is_dataset_trainable(audit)

    log(
        f"样本 {audit.get('samples')} / 特征 {audit.get('features')} / "
        f"类别 {audit.get('num_classes')} / 映射完整 "
        f"{'是' if audit.get('mapping_complete') else '否'}"
    )
    if not trainable:
        raise RuntimeError("数据审查未通过：" + "；".join(problems))
    return audit


# --------------------------------------------------------------------------- #
# 阶段二：训练
# --------------------------------------------------------------------------- #
def stage_train(
    kinds: list[str],
    data_path: Path,
    mapping_path: Path,
    *,
    loss_type: str,
    epochs: int,
    batch_size: int,
    seed: int,
    test_size: float,
) -> dict:
    """按 kinds 依次训练 flat / hierarchy 模型，返回各自摘要。"""
    summaries: dict[str, dict] = {}

    if "flat" in kinds:
        from scripts.train_alliance_dnn import run_training

        log("训练 flat DNN（32 类一次性分类）……")
        summaries["flat"] = run_training(
            data_path=data_path,
            mapping_path=mapping_path,
            loss_type=loss_type,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            test_size=test_size,
        )

    if "hierarchy" in kinds:
        from scripts.train_hierarchical_dnn import run_hierarchy_training

        log("训练 hierarchy DNN（Formation → Alliance）……")
        summaries["hierarchy"] = run_hierarchy_training(
            data_path=data_path,
            mapping_path=mapping_path,
            loss_type=loss_type,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            test_size=test_size,
        )

    return summaries


# --------------------------------------------------------------------------- #
# 阶段三：评估
# --------------------------------------------------------------------------- #
def _mapping_lookup(mapping_path: Path) -> tuple[dict[int, str], dict[int, int], list[str]]:
    """返回 (alliance num→名称, alliance num→formation 编码, formation 名称表)。

    Formation 编码按名称排序生成，与 ``src/data/author_dataset.py`` 完全一致。
    """
    mapping = pd.read_csv(mapping_path, encoding="utf-8-sig")
    formation_names = sorted(mapping["Formation"].unique().tolist())
    formation_id = {name: index for index, name in enumerate(formation_names)}
    num_to_name = {int(row.num): row.Alliance for row in mapping.itertuples()}
    num_to_formation = {
        int(row.num): formation_id[row.Formation] for row in mapping.itertuples()
    }
    return num_to_name, num_to_formation, formation_names


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        f1_score,
    )

    return {
        "n": int(len(y_true)),
        "oa": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
    }


def _write_confusion(
    path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int],
    names: list[str],
) -> None:
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    frame = pd.DataFrame(matrix, index=[f"{i}_{names[i]}" for i in labels])
    frame.columns = [f"{i}_{names[i]}" for i in labels]
    frame.to_csv(path, encoding="utf-8-sig")


def stage_evaluate(
    kinds: list[str],
    run_dir: Path,
    mapping_path: Path,
    *,
    loss_type: str,
) -> dict:
    """从训练产出的测试集预测 CSV 重算各级指标，写出 JSON 与混淆矩阵。"""
    num_to_name, num_to_formation, formation_names = _mapping_lookup(mapping_path)
    alliance_names = [num_to_name[i] for i in sorted(num_to_name)]
    alliance_labels = list(range(len(alliance_names)))
    formation_labels = list(range(len(formation_names)))

    results: dict[str, dict] = {}
    for kind in kinds:
        if kind == "flat":
            csv_path = MODEL_DIR / f"alliance_flat_{loss_type}_test_predictions.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"缺少测试集预测文件：{csv_path}")
            frame = pd.read_csv(csv_path, encoding="utf-8-sig")
            alliance_true = frame["y_true"].to_numpy()
            alliance_pred = frame["y_pred"].to_numpy()
            formation_true = np.array([num_to_formation[int(v)] for v in alliance_true])
            formation_pred = np.array([num_to_formation[int(v)] for v in alliance_pred])
        else:
            csv_path = HIERARCHY_DIR / f"hierarchy_{loss_type}_test_predictions.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"缺少测试集预测文件：{csv_path}")
            frame = pd.read_csv(csv_path, encoding="utf-8-sig")
            alliance_true = frame["alliance_true"].to_numpy()
            alliance_pred = frame["alliance_pred"].to_numpy()
            formation_true = frame["formation_true"].to_numpy()
            formation_pred = frame["formation_pred"].to_numpy()

        payload = {
            "model_kind": kind,
            "loss_type": loss_type,
            "source_predictions": str(csv_path),
            "alliance": _score(alliance_true, alliance_pred),
            "formation": _score(formation_true, formation_pred),
        }
        results[kind] = payload

        (run_dir / f"metrics_{kind}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_confusion(
            run_dir / f"confusion_{kind}_alliance.csv",
            alliance_true,
            alliance_pred,
            alliance_labels,
            alliance_names,
        )
        _write_confusion(
            run_dir / f"confusion_{kind}_formation.csv",
            formation_true,
            formation_pred,
            formation_labels,
            formation_names,
        )

        log(
            f"{kind}: Alliance OA={payload['alliance']['oa']:.4f} "
            f"MacroF1={payload['alliance']['macro_f1']:.4f} | "
            f"Formation OA={payload['formation']['oa']:.4f}"
        )

    return results


# --------------------------------------------------------------------------- #
# 阶段四：栅格预处理
# --------------------------------------------------------------------------- #
def _metadata_for(kind: str) -> Path:
    if kind == "hierarchy":
        return HIERARCHY_DIR / "hierarchy_metadata.json"
    return MODEL_DIR / "alliance_flat_metadata.json"


def stage_preprocess(raster_path: Path, metadata_path: Path) -> Path:
    """审查波段结构 → NaN 填充 → 比例校准，返回可预测的特征栈路径。"""
    from scripts.audit_raster import run_raster_audit
    from scripts.calibrate_features import run_calibrate
    from scripts.prepare_raster import run_prepare

    if not raster_path.exists():
        raise FileNotFoundError(f"找不到待预测影像：{raster_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"找不到模型 metadata：{metadata_path}")

    audit = run_raster_audit(
        raster_path=raster_path,
        training_path=DATA_PATH,
        metadata_path=metadata_path,
        output_dir=AUDIT_DIR,
    )
    band_ok = bool(audit.get("band_count_matches")) and bool(
        audit.get("band_order_matches")
    )
    valid_fraction = float(audit.get("sample_all_band_valid_fraction", 0.0))
    log(
        f"影像审查：波段 {audit.get('band_count')}/{audit.get('expected_band_count')}，"
        f"顺序匹配 {'是' if audit.get('band_order_matches') else '否'}，"
        f"有效像元 {valid_fraction:.2%}"
    )
    if not band_ok:
        raise RuntimeError("影像波段数量或顺序与模型 metadata 不一致，已中止")
    if valid_fraction < MIN_VALID_FRACTION:
        raise RuntimeError(
            f"全波段有效像元比例 {valid_fraction:.2%} 低于阈值 "
            f"{MIN_VALID_FRACTION:.0%}，已中止"
        )

    # 已校准过的产品不再重复缩放，避免二次校准
    if "calibrated" in raster_path.stem:
        log(f"输入已是校准产品，跳过预处理：{raster_path.name}")
        return raster_path

    stem = raster_path.stem
    nan0_path = FEATURE_DIR / f"{stem}_nan0.tif"
    calibrated_path = FEATURE_DIR / f"{stem}_calibrated_v4.tif"

    log("填充 NaN/Inf 为 0 ……")
    run_prepare(
        input_path=raster_path,
        output_path=nan0_path,
        metadata_path=metadata_path,
        fill_value=0.0,
    )
    log("执行 v4 校准（比例缩放 + 255 填充值修正）……")
    run_calibrate(input_path=nan0_path, output_path=calibrated_path)
    return calibrated_path


# --------------------------------------------------------------------------- #
# 阶段五：分块预测
# --------------------------------------------------------------------------- #
def stage_predict(
    kind: str,
    raster_path: Path,
    *,
    batch_size: int,
) -> dict:
    """对校准后的特征栈分块预测，输出标签图与置信度图。"""
    from scripts.predict_raster import run_predict, run_predict_hierarchical

    MAP_DIR.mkdir(parents=True, exist_ok=True)
    stem = raster_path.stem.replace("_calibrated_v4", "").replace("_nan0", "")
    label_path = MAP_DIR / f"{stem}_Alliance_{kind}.tif"
    confidence_path = MAP_DIR / f"{stem}_Alliance_{kind}_confidence.tif"

    log(f"分块预测（{kind}）……")
    if kind == "flat":
        report = run_predict(
            input_path=raster_path,
            model_path=MODEL_DIR / "alliance_flat_dnn.pt",
            scaler_path=MODEL_DIR / "alliance_flat_scaler.joblib",
            metadata_path=MODEL_DIR / "alliance_flat_metadata.json",
            output_path=label_path,
            confidence_path=confidence_path,
            batch_size=batch_size,
        )
    else:
        report = run_predict_hierarchical(
            input_path=raster_path,
            hierarchy_dir=HIERARCHY_DIR,
            output_path=label_path,
            confidence_path=confidence_path,
            batch_size=batch_size,
        )

    return {
        "model_kind": kind,
        "label_path": str(label_path),
        "confidence_path": str(confidence_path),
        "valid_pixels": report.get("valid_pixels"),
        "total_pixels": report.get("total_pixels"),
    }


# --------------------------------------------------------------------------- #
# 阶段六：出图
# --------------------------------------------------------------------------- #
def _save_map_png(label_path: Path, png_path: Path, metadata_path: Path) -> None:
    """把分类标签图渲染为带图例的 PNG（不弹窗，适合批处理）。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import rasterio
    except ImportError as exc:  # pragma: no cover - 可视化依赖可选
        log(f"跳过 PNG 渲染（缺少依赖：{exc}）")
        return

    from scripts.render_classification import COLORS

    with metadata_path.open("r", encoding="utf-8") as handle:
        class_names = json.load(handle)["class_names"]

    with rasterio.open(label_path) as source:
        values = source.read(1)

    # 大图降采样，仅用于预览
    step = max(1, int(np.sqrt(values.size / 4_000_000)))
    values = values[::step, ::step]

    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    for index, color in enumerate(COLORS):
        rgba[values == index] = color
    rgba[values == 255] = (0, 0, 0, 0)

    figure, axis = plt.subplots(figsize=(12, 9))
    axis.imshow(rgba)
    axis.set_title("Alliance 植被类型分类图")
    axis.axis("off")

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=tuple(c / 255 for c in COLORS[i][:3]),
            markersize=9,
            label=f"{i}. {name}",
        )
        for i, name in enumerate(class_names)
    ]
    axis.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=8,
        title="类别",
    )
    figure.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def stage_render(kind: str, label_path: Path) -> dict:
    """写入颜色表、生成 RGB 可视化图与 PNG 预览。"""
    from scripts.render_classification import run_render

    label_path = Path(label_path)
    if not label_path.exists():
        raise FileNotFoundError(f"找不到分类图：{label_path}")

    metadata_path = _metadata_for(kind)
    rgb_path = label_path.with_name(f"{label_path.stem}_rgb.tif")

    log(f"渲染分类图（{kind}）……")
    run_render(label_path, rgb_path, metadata_path)

    png_path = FIGURE_DIR / f"{label_path.stem}.png"
    _save_map_png(label_path, png_path, metadata_path)
    return {"rgb_path": str(rgb_path), "png_path": str(png_path)}


# --------------------------------------------------------------------------- #
# 编排
# --------------------------------------------------------------------------- #
def _parse_stages(raw: str | None, has_raster: bool) -> list[str]:
    if raw:
        stages = [item.strip() for item in raw.split(",") if item.strip()]
        unknown = [s for s in stages if s not in STAGE_ORDER]
        if unknown:
            raise ValueError(f"未知阶段：{unknown}；可选：{STAGE_ORDER}")
        return [s for s in STAGE_ORDER if s in stages]
    if has_raster:
        return list(STAGE_ORDER)
    return ["audit", "train", "evaluate"]


def run_pipeline(args: argparse.Namespace) -> dict:
    kinds = ["flat", "hierarchy"] if args.model == "both" else [args.model]
    stages = _parse_stages(args.stages, args.raster is not None)

    if "predict" in stages and args.raster is None:
        raise ValueError("predict / render 阶段需要 --raster 指定待预测影像")

    run_id = args.run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}_{args.model}"
    run_dir = RUN_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    serializable_args = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }
    manifest: dict = {
        "run_id": run_id,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": serializable_args,
        "stages_requested": stages,
        "stages": {},
    }
    manifest_path = run_dir / "manifest.json"

    def flush() -> None:
        manifest["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    flush()
    log(f"运行目录：{run_dir}")
    log(f"计划阶段：{' → '.join(stages)}")

    summary: dict = {}
    try:
        if "audit" in stages:
            summary["audit"] = stage_audit(args.data, args.mapping)
            manifest["stages"]["audit"] = "ok"
            flush()

        if "train" in stages:
            summary["train"] = stage_train(
                kinds,
                args.data,
                args.mapping,
                loss_type=args.loss,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                test_size=args.test_size,
            )
            manifest["stages"]["train"] = {
                kind: {
                    "epochs": value.get("epochs"),
                    "test_accuracy": value.get("test_accuracy"),
                    "formation_accuracy": value.get("formation_accuracy"),
                    "alliance_accuracy": value.get("alliance_accuracy"),
                }
                for kind, value in summary["train"].items()
            }
            flush()

        if "evaluate" in stages:
            summary["evaluate"] = stage_evaluate(
                kinds, run_dir, args.mapping, loss_type=args.loss
            )
            manifest["stages"]["evaluate"] = {
                kind: value["alliance"] for kind, value in summary["evaluate"].items()
            }
            flush()

        raster_features: Path | None = None
        if "preprocess" in stages:
            raster_features = stage_preprocess(args.raster, _metadata_for(kinds[0]))
            manifest["stages"]["preprocess"] = str(raster_features)
            flush()

        if "predict" in stages:
            summary["predict"] = {}
            for kind in kinds:
                summary["predict"][kind] = stage_predict(
                    kind, raster_features or args.raster, batch_size=args.batch_size
                )
            manifest["stages"]["predict"] = summary["predict"]
            flush()

        if "render" in stages:
            summary["render"] = {}
            for kind in kinds:
                label_path = summary.get("predict", {}).get(kind, {}).get("label_path")
                if label_path is None:
                    # 复用已有预测结果
                    stem = Path(args.raster).stem
                    stem = stem.replace("_calibrated_v4", "").replace("_nan0", "")
                    label_path = MAP_DIR / f"{stem}_Alliance_{kind}.tif"
                summary["render"][kind] = stage_render(kind, Path(label_path))
            manifest["stages"]["render"] = summary["render"]
            flush()

        manifest["status"] = "ok"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        flush()
        raise

    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    flush()
    log(f"完成，manifest：{manifest_path}")
    manifest["run_dir"] = str(run_dir)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Alliance 植被分类端到端流水线（audit→train→evaluate→preprocess→predict→render）。"
    )
    parser.add_argument(
        "--model", choices=["flat", "hierarchy", "both"], default="hierarchy"
    )
    parser.add_argument("--loss", dest="loss", choices=["focal", "cce"], default="focal")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--mapping", type=Path, default=MAPPING_PATH)
    parser.add_argument(
        "--raster", type=Path, default=None, help="待预测的 315 波段 GeoTIFF"
    )
    parser.add_argument(
        "--stages", default=None, help="逗号分隔的阶段子集，默认按是否提供 --raster 决定"
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    manifest = run_pipeline(parse_args())
    print(json.dumps(manifest["stages"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
