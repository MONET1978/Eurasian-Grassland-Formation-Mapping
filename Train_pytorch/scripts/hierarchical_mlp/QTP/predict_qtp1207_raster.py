#------predict_qtp1207_raster.py------
#------2026_12_25------
# 青藏高原（QTP）草地 QTP1207 模型的分块栅格推理脚本（Windows + CUDA 友好）
#
# 输入：E:\Share\EAData1224 下存放的 250m 全域欧亚 352 波段 GeoTIFF 瓦片
# 模型：results/QTP1207_R4_win_20261224_163952（315 维特征、单种子、hard 路由）
# 逻辑：先按 QTP 掩膜外包框筛出青藏高原范围内的瓦片，再逐片推理；
#       瓦片内仅保留 QTP 范围内的像元，范围外写 nodata。
# 输出：每个 QTP 瓦片生成（与输入同 CRS / transform / 尺寸，文件名加 __pred_<layer>）：
#         <stem>__pred_alliance.tif     uint16，nodata=65535，编码 0..80（QTP 模型自有编码）
#         <stem>__pred_formation.tif    uint8， nodata=255，  编码 0..6
#         <stem>__pred_confidence.tif   float32，nodata=-1，  P(Formation)*P(Alliance|Formation)
#       以及 class_legend.csv（含 orig_num 原始编号）/ prediction_metadata.json /
#       tile_stats.csv / run_summary.json / class_summary.csv 与每个瓦片的 done.json。
#
# 用法（Windows，项目根目录下执行）：
#   python Train_pytorch\scripts\hierarchical_mlp\QTP\predict_qtp1207_raster.py --check-only
#   python Train_pytorch\scripts\hierarchical_mlp\QTP\predict_qtp1207_raster.py --limit 1
#   python Train_pytorch\scripts\hierarchical_mlp\QTP\predict_qtp1207_raster.py
#
# 说明：
#   - 352 波段栅格按波段描述（band description）与 QTP metadata.feature_columns（315 维）
#     逐名匹配，多出的 37 个波段自动忽略；若描述缺失或无法匹配会直接报错（不会错位读取）；
#   - 默认 nodata_policy=mask：任一所需波段无效即掩膜；若需保留云/边缘像元可加
#     --nodata-policy impute（模型训练为 na_policy=drop、无 na_values.npy，脚本会自动
#     用 traindata/QTP_traindata1207.csv 的逐特征中位数插补，并要求 >=80% 波段有效）；
#   - 单种子 hard 路由下 confidence 为该层次路径的联合概率（0..1），无种子不一致图层；
#   - 支持断点续跑：已完成的瓦片默认跳过，配置变更时自动重算，--overwrite 强制重算；
#   - 不修改任何训练脚本；标准化器与类别体系完全从训练 run 目录读取。
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# 复用父目录的共享训练核心与 EA 分块推理实现
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))
sys.path.insert(0, str(_HERE.parents[1] / "EA"))

try:
    import torch
    from rasterio.windows import Window
    from rasterio.windows import bounds as window_bounds
    from rasterio.features import rasterize as rio_rasterize
    from rasterio.features import bounds as geom_bounds
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds, transform_geom
    from rasterio import open as rio_open
    import predict_eaca352_raster as ea
    from hierarchy_core import PROJECT_ROOT, HierarchyPredictor
except Exception as exc:  # pragma: no cover - 缺少依赖时给出清晰提示
    raise SystemExit(
        "依赖导入失败：请确认已安装 torch(CUDA 版)、rasterio、numpy、pandas、"
        "scikit-learn、joblib，并保持 Train_pytorch/scripts/hierarchical_mlp/hierarchy_core.py "
        f"与 EA/predict_eaca352_raster.py 在同级目录。原始错误：{exc!r}"
    )

DEFAULT_LAYERS = "alliance,formation,confidence"


def _default_model_dir() -> Path | None:
    """选 results 下最新的 QTP1207_R4* 训练 run 目录。"""
    cands = [p for p in (PROJECT_ROOT / "results").glob("QTP1207_R4*")
             if (p / "metadata.json").exists()]
    if not cands:
        return None
    return sorted(cands, key=lambda p: p.name)[-1]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QTP1207 ResMLP/MLP 层次模型的分块 GeoTIFF 推理（仅 QTP 范围，CUDA）")
    parser.add_argument("--data-dir", type=Path, default=Path(r"E:\Share\EAData1224"),
                        help="存放输入 352 波段 GeoTIFF 瓦片的目录（递归查找 .tif/.tiff）")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="QTP 训练 run 目录；缺省自动选 results 下最新的 QTP1207_R4*")
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\Share\EAData1224_QTP_pred"),
                        help="输出目录；缺省为 E:\\Share\\EAData1224_QTP_pred")
    parser.add_argument("--tile-list", type=Path, default=None,
                        help="可选：每行一个瓦片路径（绝对路径或相对 data-dir），忽略目录扫描")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 个相交瓦片（0=全部；用于试点）")
    parser.add_argument("--overwrite", action="store_true",
                        help="强制重算已有瓦片")
    parser.add_argument("--check-only", action="store_true",
                        help="只检查相交瓦片数量与首个瓦片的波段映射，不推理")
    parser.add_argument("--device", default="auto",
                        help="auto / cuda / cuda:0 / cpu；默认自动选择 CUDA")
    parser.add_argument("--block-size", type=int, default=512,
                        help="读写窗口边长（像素）；显存/内存不足时降到 256")
    parser.add_argument("--batch-size", type=int, default=32768,
                        help="每个 GPU 推理 batch 的像元数；显存不足时降到 16384/8192")
    parser.add_argument("--nodata-policy", choices=["mask", "impute"], default="mask",
                        help="任一波段无效即掩膜（mask，默认）或用训练中位数插补（impute）")
    parser.add_argument("--min-valid-bands", type=int, default=0,
                        help="impute 模式下至少多少个波段有效才预测（0=自动取 ceil(0.8*特征数)）")
    parser.add_argument("--strict-band-names", action="store_true",
                        help="禁止波段描述缺失时按顺序退化匹配")
    parser.add_argument("--apply-scale-offset", action="store_true",
                        help="若栅格带 scale/offset 则应用（默认只警告不应用）")
    parser.add_argument("--save-layers", default=DEFAULT_LAYERS,
                        help="保存的图层，逗号分隔：alliance,formation,confidence,disagreement")
    parser.add_argument("--compress", default="DEFLATE",
                        choices=["DEFLATE", "LZW", "ZSTD", "NONE"],
                        help="输出 GeoTIFF 压缩方式")
    parser.add_argument("--log-every", type=int, default=20,
                        help="每处理多少个窗口打印一次进度")
    parser.add_argument("--qtp-mask", type=Path,
                        default=PROJECT_ROOT / "traindata" / "regional" / "qtp_zone4_mask.geojson",
                        help="QTP 范围掩膜（GeoJSON/Shapefile/GPKG/掩膜 GeoTIFF）")
    parser.add_argument("--qtp-mask-value", choices=["nodata", "zero"], default="nodata",
                        help="QTP 范围外像元的输出值：nodata（推荐）或 0")
    parser.add_argument("--no-prefilter", action="store_true",
                        help="关闭按 QTP 外包框预筛瓦片（默认开启，仅处理与 QTP 相交的瓦片）")
    parser.add_argument("--na-values", type=Path, default=None,
                        help="可选：手动指定插补值 npy（长度=特征数）")
    parser.add_argument("--na-csv", type=Path, default=None,
                        help="可选：从样点 CSV 计算逐特征中位数作为插补值；"
                             "缺省时 impute 模式自动使用 traindata/QTP_traindata1207.csv")
    return parser.parse_args(argv)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _FullTileMaskCtx:
    """一次性把 QTP 掩膜栅格化到整张瓦片，窗口读取时按偏移切片（比逐窗矢量栅格化快）。"""

    def __init__(self, mask: ea.QtpMask, src):
        self._mds = None
        self._vrt = None
        if mask.kind == "raster":
            self._mds = rio_open(mask.path)
            self._vrt = WarpedVRT(
                self._mds, crs=src.crs, transform=src.transform,
                width=src.width, height=src.height, resampling=Resampling.nearest)
            m = self._vrt.read(1)
            q = np.ones(m.shape, dtype=bool)
            if np.issubdtype(m.dtype, np.floating):
                q &= np.isfinite(m)
            nd = self._mds.nodata
            if nd is not None and np.isfinite(nd):
                q &= (m != nd)
            self.inside = q & (m > 0)
        else:
            tile_bounds = window_bounds(Window(0, 0, src.width, src.height), src.transform)
            relevant = []
            for g in mask.geoms:
                try:
                    gt = transform_geom(mask.crs, src.crs, g)
                    b = geom_bounds(gt)
                except Exception:
                    continue
                if (b[2] < tile_bounds[0] or b[0] > tile_bounds[2] or
                        b[3] < tile_bounds[1] or b[1] > tile_bounds[3]):
                    continue
                relevant.append(gt)
            if relevant:
                self.inside = rio_rasterize(
                    relevant, out_shape=(src.height, src.width), transform=src.transform,
                    fill=0, default_value=1, dtype="uint8", all_touched=False).astype(bool)
            else:
                self.inside = np.zeros((src.height, src.width), dtype=bool)
        self.overlaps = bool(self.inside.any())

    def mask_block(self, win, bh: int, bw: int) -> np.ndarray:
        r = int(win.row_off)
        c = int(win.col_off)
        return self.inside[r:r + bh, c:c + bw]

    def close(self) -> None:
        for obj in (self._vrt, self._mds):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass


class QtpOnlyMask(ea.QtpMask):
    def prepare_for_tile(self, src):
        return _FullTileMaskCtx(self, src)


def mask_bbox(mask: ea.QtpMask):
    """返回 (mask CRS 下的外包框, CRS)。"""
    if mask.kind == "vector":
        bs = [geom_bounds(g) for g in mask.geoms]
        return (min(b[0] for b in bs), min(b[1] for b in bs),
                max(b[2] for b in bs), max(b[3] for b in bs)), mask.crs
    with rio_open(mask.path) as src:
        return tuple(src.bounds), src.crs


def tile_intersects_mask(tile: Path, bbox, crs) -> bool:
    try:
        with rio_open(tile) as src:
            b = tuple(src.bounds)
            mb = transform_bounds(crs, src.crs, *bbox, densify_pts=21)
    except Exception:
        return True  # 无法判断时保留，交给后续精确掩膜
    return not (mb[2] < b[0] or mb[0] > b[2] or mb[3] < b[1] or mb[1] > b[3])


def build_legend(model_dir: Path, predictor: HierarchyPredictor) -> list[dict]:
    rows = ea.build_legend_rows(predictor)
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    orig_by_num = {}
    for item in meta.get("class_mapping", []):
        orig_by_num[int(item["num"])] = item.get("orig_num", "")
    for row in rows:
        row["orig_num"] = orig_by_num.get(int(row["code"]), "")
    return rows


def tile_done_matches(done_path: Path, layer_paths: dict[str, Path],
                      args, expected_mask: str, expected_min_valid: int | None) -> bool:
    if not done_path.exists():
        return False
    if not all(p.exists() and p.stat().st_size > 0 for p in layer_paths.values()):
        return False
    try:
        payload = json.loads(done_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    st = payload.get("stats", {})
    return (payload.get("model_dir") == str(args.model_dir)
            and st.get("qtp_mask") == expected_mask
            and st.get("qtp_mask_mode") == "only"
            and st.get("qtp_mask_value") == args.qtp_mask_value
            and st.get("nodata_policy") == args.nodata_policy
            and st.get("min_valid_bands") == expected_min_valid)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.model_dir is None:
        args.model_dir = _default_model_dir()
    if args.model_dir is None or not Path(args.model_dir).exists():
        raise SystemExit(
            "QTP 模型目录不存在：请用 --model-dir 指定训练 run 目录"
            "（例如 results\\QTP1207_R4_win_20261224_163952）")
    args.model_dir = Path(args.model_dir)
    args.data_dir = Path(args.data_dir)
    args.out_dir = Path(args.out_dir)
    if not args.data_dir.exists():
        raise SystemExit(f"数据目录不存在：{args.data_dir}")
    if not args.qtp_mask.exists():
        raise SystemExit(f"QTP 掩膜文件不存在：{args.qtp_mask}；请用 --qtp-mask 指定")

    layers = ea.parse_layers(args.save_layers)
    args.qtp_mask_mode = "only"
    args.no_qtp_mask = False
    mask = QtpOnlyMask(args.qtp_mask)
    log(f"QTP 掩膜：{args.qtp_mask}（mode=only，value={args.qtp_mask_value}）")

    tiles = ea.discover_tiles(args.data_dir, args.out_dir, args.tile_list)
    if not tiles:
        raise SystemExit(f"未找到 GeoTIFF 瓦片：{args.data_dir}")
    n_scanned = len(tiles)
    if not args.no_prefilter:
        bbox, crs = mask_bbox(mask)
        tiles = [t for t in tiles if tile_intersects_mask(t, bbox, crs)]
        log(f"目录扫描到 {n_scanned} 个瓦片，其中与 QTP 外包框相交 {len(tiles)} 个")
        if not tiles:
            raise SystemExit("没有与 QTP 范围相交的瓦片，请检查 --data-dir / --qtp-mask / 坐标系统")
    else:
        log(f"输入瓦片数量：{len(tiles)}（未做 QTP 预筛）")
    if args.limit and args.limit > 0:
        tiles = tiles[:args.limit]
    log(f"待处理瓦片数量：{len(tiles)}（前几个：{[p.name for p in tiles[:3]]}）")

    meta = json.loads((args.model_dir / "metadata.json").read_text(encoding="utf-8"))
    feature_columns = list(meta["feature_columns"])

    if args.check_only:
        log(f"check-only: {tiles[0]}")
        with rio_open(tiles[0]) as src:
            idx, mode, extra = ea.resolve_band_indices(
                src, feature_columns, strict=args.strict_band_names)
            log(f"  尺寸={src.width}x{src.height} 波段数={src.count} CRS={src.crs} "
                f"dtype={src.dtypes[0]} nodata={src.nodatavals[:3]}")
            log(f"  模型特征数={len(feature_columns)}，波段映射模式={mode}，"
                f"使用波段数={len(idx)}，忽略额外波段={len(extra)}")
            if src.descriptions:
                log(f"  前 8 个波段描述={list(src.descriptions[:8])}")
            log(f"  前 8 个模型特征={feature_columns[:8]}")
            ctx = mask.prepare_for_tile(src)
            try:
                frac = float(ctx.inside.mean()) if ctx.inside is not None else 0.0
                log(f"  QTP 掩膜与首瓦片相交={bool(ctx.overlaps)}，瓦片内 QTP 占比={frac*100:.2f}%")
            finally:
                ctx.close()
        return 0

    device = ea.choose_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        log(f"设备：CUDA {torch.cuda.get_device_name(0)}，CUDA={torch.version.cuda}，"
            f"PyTorch={torch.__version__}（已关闭 TF32 以保持与训练一致的 FP32 概率）")
    else:
        log(f"设备：{device}（PyTorch={torch.__version__}）；如为 CPU/MPS 推理会明显慢于 CUDA")

    log(f"加载模型：{args.model_dir}")
    predictor = HierarchyPredictor.load(args.model_dir, device=device)
    for m in getattr(predictor.models, "members", [predictor.models]):
        m.formation_model.eval()
        for child in m.child_models.values():
            child.eval()
    n_members = len(getattr(predictor.models, "members", [predictor.models]))
    log(f"模型：routing={predictor.routing}，特征数={len(predictor.feature_columns)}，"
        f"成员数={n_members}，Alliance={predictor.spec.num_alliances}，"
        f"Formation={predictor.spec.num_formations}")
    if predictor.routing != "hard":
        log(f"提示：模型 routing={predictor.routing}，按 HierarchyPredictor.predict 口径推理")

    if args.nodata_policy == "impute":
        n_feat = len(predictor.feature_columns)
        if args.min_valid_bands <= 0:
            args.min_valid_bands = int(math.ceil(0.8 * n_feat))
        cur = predictor.na_values
        if cur is None or len(cur) < n_feat:
            na_csv = args.na_csv or (PROJECT_ROOT / "traindata" / "QTP_traindata1207.csv")
            if args.na_values is not None:
                vals = np.load(args.na_values).astype(np.float32).ravel()
                src_desc = str(args.na_values)
            elif na_csv.exists():
                log(f"模型目录无 na_values.npy，改由 {na_csv} 计算逐特征中位数作为插补值")
                df = pd.read_csv(na_csv, usecols=predictor.feature_columns)
                raw = df[predictor.feature_columns].to_numpy(dtype=np.float64)
                med = np.nanmedian(np.where(np.isfinite(raw), raw, np.nan), axis=0)
                vals = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
                src_desc = str(na_csv)
            else:
                raise SystemExit(
                    "nodata_policy=impute 但模型目录没有 na_values.npy，且找不到 "
                    f"{na_csv}；请用 --na-csv 或 --na-values 指定插补值来源")
            if len(vals) != n_feat:
                raise SystemExit(f"插补值长度 {len(vals)} != 模型特征数 {n_feat}")
            predictor.na_values = vals
            log(f"插补值已就绪（来源：{src_desc}，{n_feat} 维）")
        else:
            log(f"插补值来自模型目录 na_values.npy（{n_feat} 维）")
        log(f"impute 模式：至少 {args.min_valid_bands}/{n_feat} 个波段有效才预测")
    else:
        args.min_valid_bands = 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    legend = build_legend(args.model_dir, predictor)
    pd.DataFrame(legend).to_csv(
        args.out_dir / "class_legend.csv", index=False, encoding="utf-8-sig")
    meta_payload = {
        "script": "predict_qtp1207_raster.py",
        "model_dir": str(args.model_dir),
        "routing": predictor.routing,
        "n_features": len(predictor.feature_columns),
        "feature_columns": predictor.feature_columns,
        "n_members": n_members,
        "layers": {layer: ea.LAYER_CFG[layer] for layer in layers},
        "output_naming": "<stem>__pred_<layer>.tif",
        "qtp_mask": str(mask.path),
        "qtp_mask_mode": "only",
        "qtp_mask_value": args.qtp_mask_value,
        "n_tiles_scanned": n_scanned,
        "n_tiles_intersect": len(tiles),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (args.out_dir / "prediction_metadata.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    expected_mask = str(mask.path)
    expected_min_valid = (int(args.min_valid_bands)
                          if args.nodata_policy == "impute" else None)
    t_all = time.time()
    processed = skipped = failed = 0
    for ti, tile in enumerate(tiles, start=1):
        paths = ea.output_paths_for_tile(args.out_dir, args.data_dir, tile, layers)
        if not args.overwrite and tile_done_matches(
                paths["done"], paths["layers"], args, expected_mask, expected_min_valid):
            log(f"[{ti}/{len(tiles)}] 跳过已完成：{tile.name}")
            skipped += 1
            continue
        log(f"[{ti}/{len(tiles)}] 处理：{tile}（{tile.stat().st_size/1e6:.1f} MB）")
        try:
            ea.process_tile(tile, paths, predictor, args, layers, device,
                            predictor.feature_columns, legend, qtp_mask=mask)
            processed += 1
        except Exception as exc:
            failed += 1
            log(f"错误：{tile} 处理失败：{exc!r}")
            continue

    ea.write_run_outputs(args.out_dir, args, predictor, legend)
    log(f"全部结束：处理 {processed}，跳过 {skipped}，失败 {failed}，"
        f"总墙钟 {time.time() - t_all:.1f}s；输出目录：{args.out_dir}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
