#------predict_eaca352_raster.py------
#------2026_12_24------
# 欧亚草地 eaca352_best1218 模型的分块栅格推理脚本（Windows + CUDA 友好）
#
# 输入：E:\Share\EAData1224 下分块存放的 352 波段 GeoTIFF（可用 --data-dir 修改）
# 模型：results/eaca352_best1218（metadata.json / scaler.joblib / na_values.npy /
#       models/hierarchy/seed_0..2），由 HierarchyPredictor 加载
# 输出：每个输入瓦片生成 4 个单波段 GeoTIFF（与输入同 CRS / transform / 尺寸）：
#         <stem>__pred_alliance.tif     uint16，nodata=65535，编码 0..274
#         <stem>__pred_formation.tif    uint8， nodata=255，  编码 0..6
#         <stem>__pred_confidence.tif   float32，nodata=-1，软路由置信度 0..1
#         <stem>__pred_disagreement.tif uint8， nodata=255，三种子 argmax 不一致数 0..2
#       以及 class_legend.csv / prediction_metadata.json / tile_stats.csv / run_summary.json
#       / 每个瓦片的 <stem>__pred.done.json（断点续跑与汇总依据）
#
# 用法（Windows）：
#   python predict_eaca352_raster.py --check-only
#   python predict_eaca352_raster.py --data-dir "E:\Share\EAData1224" \
#       --model-dir results\eaca352_best1218 --out-dir "E:\Share\EAData1224_pred" --limit 1
#   python predict_eaca352_raster.py --data-dir "E:\Share\EAData1224" \
#       --model-dir results\eaca352_best1218 --out-dir "E:\Share\EAData1224_pred"
#
# 说明：
#   - 默认按波段描述（band description）与 metadata.feature_columns 逐名匹配；
#     如描述缺失且波段数正好等于 352，会退化为按顺序读取并打印警告；
#     可用 --strict-band-names 禁止退化匹配；
#   - 默认 nodata_policy=mask：352 个波段任一为 NoData/NaN/Inf 的像元不进模型；
#     --nodata-policy impute 时按训练集中位数（na_values.npy）插补，并用
#     --min-valid-bands 控制至少多少个波段有效才预测（默认 1，慎用于云/边缘像元）；
#   - 不修改任何训练脚本；训练时的标准化与插补参数完全从 run 目录读取。
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# 复用父目录的共享训练核心
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    import rasterio
    from rasterio.windows import Window
    from rasterio.windows import bounds as window_bounds
    from rasterio.windows import transform as window_transform
    from rasterio.features import rasterize as rio_rasterize
    from rasterio.features import bounds as geom_bounds
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_geom
    from hierarchy_core import (
        PROJECT_ROOT,
        HierarchyPredictor,
        apply_na_values,
    )
except Exception as exc:  # pragma: no cover - 缺少依赖时给出清晰提示
    raise SystemExit(
        "依赖导入失败：请确认已安装 torch(CUDA 版)、rasterio、numpy、pandas、"
        "scikit-learn、joblib，并保持 Train_pytorch/scripts/hierarchical_mlp/hierarchy_core.py "
        f"在同级目录。原始错误：{exc!r}"
    )

ALLIANCE_NODATA = 65535
FORMATION_NODATA = 255
CONFIDENCE_NODATA = -1.0
DISAGREEMENT_NODATA = 255

LAYER_CFG = {
    "alliance": {"suffix": "alliance", "dtype": "uint16", "nodata": ALLIANCE_NODATA},
    "formation": {"suffix": "formation", "dtype": "uint8", "nodata": FORMATION_NODATA},
    "confidence": {"suffix": "confidence", "dtype": "float32", "nodata": CONFIDENCE_NODATA},
    "disagreement": {"suffix": "disagreement", "dtype": "uint8", "nodata": DISAGREEMENT_NODATA},
}
DEFAULT_LAYERS = ("alliance", "formation", "confidence", "disagreement")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="eaca352_best1218 ResMLP 集成模型的分块 GeoTIFF 推理（CUDA）")
    parser.add_argument("--data-dir", type=Path, default=Path(r"E:\Share\EAData1224"),
                        help="存放输入 352 波段 GeoTIFF 瓦片的目录（递归查找 .tif/.tiff）")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="训练 run 目录；缺省为 <项目根>/results/eaca352_best1218")
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\Share\EAData1224_pred"),
                        help="输出目录；缺省为 E:\\Share\\EAData1224_pred")
    parser.add_argument("--tile-list", type=Path, default=None,
                        help="可选：每行一个瓦片路径（绝对路径或相对 data-dir），忽略目录扫描")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 个瓦片（0=全部；用于试点）")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="默认跳过已有完整输出与 done.json 的瓦片")
    parser.add_argument("--overwrite", action="store_true",
                        help="强制重算已有瓦片")
    parser.add_argument("--check-only", action="store_true",
                        help="只检查第一个瓦片的波段映射并列出瓦片数量，不推理")
    parser.add_argument("--device", default="auto",
                        help="auto / cuda / cuda:0 / cpu；默认自动选择 CUDA")
    parser.add_argument("--block-size", type=int, default=512,
                        help="读写窗口边长（像素）；显存/内存不足时降到 256")
    parser.add_argument("--batch-size", type=int, default=32768,
                        help="每个 GPU 推理 batch 的像元数；显存不足时降到 16384/8192")
    parser.add_argument("--nodata-policy", choices=["mask", "impute"], default="mask",
                        help="任一波段无效即掩膜（mask）或用训练中位数插补（impute）")
    parser.add_argument("--min-valid-bands", type=int, default=1,
                        help="impute 模式下至少多少个波段有效才预测（默认 1）")
    parser.add_argument("--strict-band-names", action="store_true",
                        help="禁止波段描述缺失时按顺序退化匹配")
    parser.add_argument("--apply-scale-offset", action="store_true",
                        help="若栅格带 scale/offset 则应用（默认只警告不应用）")
    parser.add_argument("--save-layers", default=",".join(DEFAULT_LAYERS),
                        help="保存的图层，逗号分隔：alliance,formation,confidence,disagreement")
    parser.add_argument("--compress", default="DEFLATE",
                        choices=["DEFLATE", "LZW", "ZSTD", "NONE"],
                        help="输出 GeoTIFF 压缩方式")
    parser.add_argument("--seed", type=int, default=42,
                        help="仅用于瓦片抽样/重跑记录（推理是确定性的）")
    parser.add_argument("--log-every", type=int, default=20,
                        help="每处理多少个窗口打印一次进度")
    parser.add_argument("--qtp-mask", type=Path,
                        default=PROJECT_ROOT / "traindata" / "regional" / "qtp_zone4_mask.geojson",
                        help="QTP 屏蔽范围（GeoJSON/Shapefile/GPKG/掩膜 GeoTIFF）；"
                             "默认使用项目 regional/qtp_zone4_mask.geojson")
    parser.add_argument("--no-qtp-mask", action="store_true",
                        help="关闭 QTP 屏蔽（QTP 单独预测时可用，或配合 --qtp-mask-mode only）")
    parser.add_argument("--qtp-mask-mode", choices=["exclude", "only"], default="exclude",
                        help="exclude=屏蔽 QTP（默认）；only=只保留 QTP 内预测（用于 QTP 单独模型）")
    parser.add_argument("--qtp-mask-value", choices=["nodata", "zero"], default="nodata",
                        help="被屏蔽像元的输出值：nodata（推荐）或 0；注意 Alliance 0 本身是有效类别")
    parser.add_argument("--na-values", type=Path, default=None,
                        help="可选：手动指定插补值 npy（长度=特征数）；用于训练时 na_policy=drop、"
                             "模型目录没有 na_values.npy 的情况")
    parser.add_argument("--na-csv", type=Path, default=None,
                        help="可选：从样点 CSV 计算逐特征中位数（忽略 NaN）作为插补值；"
                             "与 --na-values 二选一")
    return parser.parse_args(argv)


def resolve_model_dir(path: Path | None) -> Path:
    if path is not None:
        return path
    return PROJECT_ROOT / "results" / "eaca352_best1218"


def parse_layers(text: str) -> list[str]:
    layers = [s.strip() for s in text.split(",") if s.strip()]
    unknown = [s for s in layers if s not in LAYER_CFG]
    if unknown:
        raise SystemExit(f"未知输出图层: {unknown}，可选: {list(LAYER_CFG)}")
    if "alliance" not in layers:
        raise SystemExit("必须保存 alliance 图层（其他统计与评估依赖它）")
    return layers


def choose_device(prefer: str) -> torch.device:
    if prefer and prefer.lower() != "auto":
        dev = torch.device(prefer)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("指定了 cuda 但当前 PyTorch 检测不到 CUDA，请检查驱动/PyTorch 安装")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def discover_tiles(data_dir: Path, out_dir: Path, tile_list: Path | None) -> list[Path]:
    if tile_list is not None:
        files = []
        for line in tile_list.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line)
            if not p.is_absolute():
                p = data_dir / p
            if p.exists():
                files.append(p)
            else:
                log(f"警告：tile-list 中的文件不存在，已跳过：{p}")
        return sorted(set(files))

    out_res = out_dir.resolve()
    files = []
    for p in sorted(data_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".tif", ".tiff"):
            continue
        try:
            if out_res in p.resolve().parents:
                continue
        except OSError:
            pass
        if "__pred" in p.name or p.name.endswith(".tmp.tif"):
            continue
        files.append(p)
    return files


def resolve_band_indices(src, feature_columns: list[str], strict: bool = False):
    """返回 (1-based 波段索引列表, 匹配模式, 多余描述列表)。"""
    desc = [(d or "").strip() for d in src.descriptions]
    if desc and all(desc):
        desc_to_idx: dict[str, int] = {}
        dup_desc = []
        for i, d in enumerate(desc, start=1):
            if d in desc_to_idx:
                dup_desc.append(d)
            else:
                desc_to_idx[d] = i
        missing = [c for c in feature_columns if c not in desc_to_idx]
        if not missing:
            needed_dup = [c for c in feature_columns if c in dup_desc]
            if needed_dup:
                raise ValueError(f"波段描述存在重复且被模型需要：{needed_dup[:5]}")
            idx = [desc_to_idx[c] for c in feature_columns]
            extra = [d for d in desc if d not in set(feature_columns)]
            return idx, "name", extra

    if src.count == len(feature_columns):
        if strict:
            raise ValueError(
                f"波段数为 {src.count} 但描述无法完整匹配 feature_columns；"
                f"前 5 个描述={desc[:5]}")
        return list(range(1, src.count + 1)), "order_fallback", []

    missing = [c for c in feature_columns if c not in set(desc)]
    raise ValueError(
        f"波段无法映射：栅格波段数={src.count}，模型需要={len(feature_columns)}，"
        f"描述匹配缺失前 10 个={missing[:10]}；请检查 TIFF 波段名/顺序")


def _collect_polygon_geoms(geom) -> list[dict]:
    if not isinstance(geom, dict):
        return []
    t = geom.get("type")
    if t == "FeatureCollection":
        out = []
        for f in geom.get("features", []):
            out.extend(_collect_polygon_geoms(f.get("geometry")))
        return out
    if t == "Feature":
        return _collect_polygon_geoms(geom.get("geometry"))
    if t == "GeometryCollection":
        out = []
        for g in geom.get("geometries", []):
            out.extend(_collect_polygon_geoms(g))
        return out
    if t in ("Polygon", "MultiPolygon"):
        return [geom]
    return []


class _VectorMaskCtx:
    def __init__(self, geoms: list[dict], tile_transform):
        self.geoms = geoms
        self.tile_transform = tile_transform
        self.overlaps = False
        self.bbox = None
        if geoms:
            bs = [geom_bounds(g) for g in geoms]
            self.bbox = (min(b[0] for b in bs), min(b[1] for b in bs),
                         max(b[2] for b in bs), max(b[3] for b in bs))
            self.overlaps = True

    def mask_block(self, win, bh: int, bw: int) -> np.ndarray:
        if not self.overlaps:
            return np.zeros((bh, bw), dtype=bool)
        if self.bbox is not None:
            wb = window_bounds(win, self.tile_transform)
            if (wb[2] < self.bbox[0] or wb[0] > self.bbox[2] or
                    wb[3] < self.bbox[1] or wb[1] > self.bbox[3]):
                return np.zeros((bh, bw), dtype=bool)
        wt = window_transform(win, self.tile_transform)
        m = rio_rasterize(
            self.geoms, out_shape=(bh, bw), transform=wt,
            fill=0, default_value=1, dtype="uint8", all_touched=False)
        return m.astype(bool)

    def close(self) -> None:
        pass


class _RasterMaskCtx:
    def __init__(self, vrt, mds, nodata):
        self.vrt = vrt
        self.mds = mds
        self.nodata = nodata
        self.overlaps = True
        self.bbox = None

    def mask_block(self, win, bh: int, bw: int) -> np.ndarray:
        m = self.vrt.read(1, window=win)
        q = np.ones((bh, bw), dtype=bool)
        if np.issubdtype(m.dtype, np.floating):
            q &= np.isfinite(m)
        if self.nodata is not None and np.isfinite(self.nodata):
            q &= (m != self.nodata)
        return q & (m > 0)

    def close(self) -> None:
        for obj in (self.vrt, self.mds):
            try:
                obj.close()
            except Exception:
                pass


class QtpMask:
    """QTP 范围掩膜：支持 GeoJSON（WGS84）与 GeoTIFF 掩膜（>0 视为 QTP）。"""

    def __init__(self, path: Path, layer: str | None = None):
        self.path = Path(path)
        self.layer = layer
        suffix = self.path.suffix.lower()
        self.kind = "vector"
        self.crs = "EPSG:4326"
        self.geoms: list[dict] = []
        if suffix in (".geojson", ".json"):
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.geoms = _collect_polygon_geoms(data)
        elif suffix in (".shp", ".gpkg", ".gbj", ".fgb"):
            try:
                import fiona
            except Exception as exc:
                raise SystemExit(
                    f"读取 {suffix} 掩膜需要 fiona（未安装：{exc!r}）；"
                    "建议改用 GeoJSON 掩膜或安装 fiona") from exc
            with fiona.open(str(self.path), layer=layer) as col:
                self.crs = col.crs
                for feat in col:
                    self.geoms.extend(_collect_polygon_geoms(feat.get("geometry")))
        else:
            self.kind = "raster"
        if self.kind == "vector" and not self.geoms:
            raise SystemExit(f"QTP 掩膜中没有可用的面要素（Polygon/MultiPolygon）：{self.path}")

    def prepare_for_tile(self, src):
        if self.kind == "raster":
            mds = rasterio.open(self.path)
            vrt = WarpedVRT(
                mds, crs=src.crs, transform=src.transform,
                width=src.width, height=src.height,
                resampling=Resampling.nearest)
            return _RasterMaskCtx(vrt, mds, mds.nodata)

        tile_bounds = window_bounds(Window(0, 0, src.width, src.height), src.transform)
        relevant = []
        for g in self.geoms:
            try:
                gt = transform_geom(self.crs, src.crs, g)
                b = geom_bounds(gt)
            except Exception:
                continue
            if (b[2] < tile_bounds[0] or b[0] > tile_bounds[2] or
                    b[3] < tile_bounds[1] or b[1] > tile_bounds[3]):
                continue
            relevant.append(gt)
        return _VectorMaskCtx(relevant, src.transform)


def build_legend_rows(predictor: HierarchyPredictor) -> list[dict]:
    spec = predictor.spec
    alliance_to_formation: dict[int, tuple[int, str]] = {}
    for f, name in enumerate(spec.formation_names):
        for a in spec.children.get(f, []):
            alliance_to_formation[int(a)] = (int(f), name)
        if f in spec.singletons:
            alliance_to_formation[int(spec.singletons[f])] = (int(f), name)
    rows = []
    for code, name in enumerate(spec.alliance_names):
        f, fname = alliance_to_formation.get(code, (-1, ""))
        rows.append({
            "code": int(code),
            "alliance": name,
            "formation_code": int(f),
            "formation": fname,
        })
    return rows


def write_output_profile(src, layer: str, width: int, height: int, compress: str) -> dict:
    cfg = LAYER_CFG[layer]
    profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        dtype=cfg["dtype"],
        count=1,
        nodata=cfg["nodata"],
        compress=compress,
        BIGTIFF="IF_SAFER",
    )
    for k in ("photometric", "interleave", "predictor", "blockxsize", "blockysize"):
        profile.pop(k, None)
    if width >= 512 and height >= 512:
        profile.update(tiled=True, blockxsize=512, blockysize=512)
    else:
        profile.update(tiled=False)
    return profile


def compute_valid_mask(arr: np.ndarray, nodatavals: np.ndarray, policy: str,
                       min_valid_bands: int):
    """arr: (bands, h, w) float32 raw；返回 (valid, finite_mask)。"""
    finite = np.isfinite(arr)
    for b in range(arr.shape[0]):
        nd = nodatavals[b]
        if np.isfinite(nd):
            finite[b] &= (arr[b] != nd)
    counts = finite.sum(axis=0)
    if policy == "mask":
        return counts == arr.shape[0], finite
    valid = counts >= max(1, int(min_valid_bands))
    return valid, finite


@torch.inference_mode()
def infer_soft_batch(predictor: HierarchyPredictor, Xs: np.ndarray,
                     device: torch.device):
    """对已标准化的一批像元做三种子软路由，返回 (formation, alliance, confidence, disagreement)。

    与 hierarchy_core.route_soft 的集成口径一致：先对每个成员分别计算
    P_f(a) = P_m(f) * P_m(a|f)，对成员求平均得到集成软路由分数；
    disagreement 为每个成员单独 argmax 与最终集成 argmax 不同的成员数。
    """
    members = getattr(predictor.models, "members", None)
    if members is None:
        members = [predictor.models]
    spec = predictor.spec
    n = len(Xs)
    n_form = spec.num_formations
    n_all = spec.num_alliances
    n_mem = len(members)

    xb = torch.as_tensor(np.ascontiguousarray(Xs), dtype=torch.float32, device=device)
    fp_sum = np.zeros((n, n_form), dtype=np.float32)
    child_cols = {}
    cp_sums = {}
    for f in range(n_form):
        if f in spec.singletons:
            child_cols[f] = None
        else:
            cols = np.asarray(spec.children[f], dtype=np.int64)
            child_cols[f] = cols
            cp_sums[f] = np.zeros((n, len(cols)), dtype=np.float32)

    seed_preds = np.zeros((n, n_mem), dtype=np.int32)
    for mi, member in enumerate(members):
        fp_m = member.formation_model.predict_proba(xb).cpu().numpy().astype(np.float32, copy=False)
        fp_sum += fp_m
        scores_m = np.zeros((n, n_all), dtype=np.float64)
        for f in range(n_form):
            cols = child_cols[f]
            if cols is None:
                scores_m[:, int(spec.singletons[f])] += fp_m[:, f].astype(np.float64)
                continue
            cp = member.child_models[f].predict_proba(xb).cpu().numpy().astype(np.float32, copy=False)
            cp_sums[f] += cp
            scores_m[:, cols] += fp_m[:, f].astype(np.float64)[:, None] * cp.astype(np.float64)
        seed_preds[:, mi] = scores_m.argmax(axis=1)

    fp_mean = (fp_sum / float(n_mem)).astype(np.float32)
    ens_scores = np.zeros((n, n_all), dtype=np.float64)
    for f in range(n_form):
        cols = child_cols[f]
        if cols is None:
            ens_scores[:, int(spec.singletons[f])] += fp_mean[:, f].astype(np.float64)
            continue
        cp_mean = (cp_sums[f] / float(n_mem)).astype(np.float32)
        ens_scores[:, cols] += fp_mean[:, f].astype(np.float64)[:, None] * cp_mean.astype(np.float64)

    formation_pred = fp_mean.argmax(axis=1).astype(np.int64)
    alliance_pred = ens_scores.argmax(axis=1).astype(np.int64)
    denom = np.clip(ens_scores.sum(axis=1, keepdims=True), 1e-12, None)
    confidence = (ens_scores.max(axis=1, keepdims=True) / denom).ravel().astype(np.float32)
    disagreement = (seed_preds != alliance_pred[:, None]).sum(axis=1).astype(np.uint8)
    return formation_pred, alliance_pred, confidence, disagreement


def predict_valid_pixels(predictor: HierarchyPredictor, X_raw: np.ndarray,
                         batch_size: int, device: torch.device):
    """X_raw: (N, n_features) 原始特征（未插补未标准化）；返回四个输出数组。"""
    n = len(X_raw)
    n_all = predictor.spec.num_alliances
    f_out = np.empty(n, dtype=np.uint8)
    a_out = np.empty(n, dtype=np.uint16)
    c_out = np.empty(n, dtype=np.float32)
    d_out = np.empty(n, dtype=np.uint8)

    use_custom = (predictor.routing == "soft") and (predictor.gates is None)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        raw = X_raw[start:end]
        if use_custom:
            filled = apply_na_values(raw, predictor.na_values)
            Xs = predictor.scaler.transform(filled).astype(np.float32, copy=False)
            f, a, c, d = infer_soft_batch(predictor, Xs, device)
        else:
            f, a, c = predictor.predict(raw, batch_size=batch_size)
            d = np.zeros(len(raw), dtype=np.uint8)
        f_out[start:end] = f.astype(np.uint8)
        a_out[start:end] = a.astype(np.uint16)
        c_out[start:end] = c.astype(np.float32)
        d_out[start:end] = d.astype(np.uint8)
    return f_out, a_out, c_out, d_out


def output_paths_for_tile(out_dir: Path, data_dir: Path, tile: Path,
                          layers: list[str]) -> dict[str, Path]:
    try:
        rel = tile.resolve().relative_to(data_dir.resolve())
    except ValueError:
        rel = Path(tile.name)
    base_dir = out_dir / rel.parent
    stem = rel.stem
    return {
        "base_dir": base_dir,
        "done": base_dir / f"{stem}__pred.done.json",
        "layers": {
            layer: base_dir / f"{stem}__pred_{LAYER_CFG[layer]['suffix']}.tif"
            for layer in layers
        },
    }


def tile_is_done(paths: dict, layers: list[str]) -> bool:
    if not paths["done"].exists():
        return False
    return all(p.exists() and p.stat().st_size > 0 for p in paths["layers"].values())


def write_done_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def process_tile(tile: Path, paths: dict, predictor: HierarchyPredictor,
                 args, layers: list[str], device: torch.device,
                 feature_columns: list[str], legend: list[dict],
                 qtp_mask: QtpMask | None = None) -> dict:
    n_features = len(feature_columns)
    n_alliances = predictor.spec.num_alliances
    n_formations = predictor.spec.num_formations
    n_members = len(getattr(predictor.models, "members", [predictor.models]))

    with rasterio.open(tile) as src:
        band_idx, band_mode, extra = resolve_band_indices(
            src, feature_columns, strict=args.strict_band_names)
        if band_mode == "order_fallback":
            log(f"警告：{tile.name} 波段描述不可用，按文件顺序读取 {src.count} 个波段；"
                f"请确认顺序与 metadata.feature_columns 一致")
        if extra:
            log(f"提示：{tile.name} 有 {len(extra)} 个未被模型使用的额外波段（例如 {extra[:3]}）")

        all_scales = getattr(src, "scales", None) or tuple([1.0] * src.count)
        all_offsets = getattr(src, "offsets", None) or tuple([0.0] * src.count)
        scales = np.asarray([all_scales[i - 1] for i in band_idx], dtype=np.float64)
        offsets = np.asarray([all_offsets[i - 1] for i in band_idx], dtype=np.float64)
        if (not np.allclose(scales, 1.0)) or (not np.allclose(offsets, 0.0)):
            msg = ("检测到波段 scale/offset 非默认值；训练表若是实际值，通常不应再应用。"
                   "当前：" + ("已按 --apply-scale-offset 应用" if args.apply_scale_offset
                              else "未应用（仅警告）"))
            log(f"警告：{tile.name} {msg}")

        nodatavals = np.asarray(
            [np.nan if src.nodatavals[i - 1] is None else float(src.nodatavals[i - 1])
             for i in band_idx], dtype=np.float64)
        na_values = predictor.na_values
        if args.nodata_policy == "impute":
            if na_values is None or len(na_values) < n_features:
                raise SystemExit("nodata_policy=impute 需要模型目录中的 na_values.npy 且长度匹配")
            na_vec = np.asarray(na_values[:n_features], dtype=np.float32)
        else:
            na_vec = None

        W, H = src.width, src.height
        paths["base_dir"].mkdir(parents=True, exist_ok=True)
        tmp_layers = {layer: p.with_suffix(".tmp.tif") for layer, p in paths["layers"].items()}
        for p in tmp_layers.values():
            if p.exists():
                p.unlink()

        profiles = {layer: write_output_profile(src, layer, W, H, args.compress)
                    for layer in layers}
        dsts = {layer: rasterio.open(tmp_layers[layer], "w", **profiles[layer])
                for layer in layers}
        for layer, dst in dsts.items():
            dst.set_band_description(1, f"{layer}_pred")
            dst.update_tags(1, model_dir=str(args.model_dir),
                            description=f"{Path(args.model_dir).name} {layer} prediction")

        mask_mode = getattr(args, "qtp_mask_mode", "exclude")
        mask_zero = getattr(args, "qtp_mask_value", "nodata") == "zero"
        qtp_ctx = qtp_mask.prepare_for_tile(src) if qtp_mask is not None else None
        stats = {
            "tile": str(tile),
            "width": int(W), "height": int(H),
            "total_pixels": int(W) * int(H),
            "valid_pixels": 0,
            "qtp_inside_pixels": 0,
            "masked_out_valid_pixels": 0,
            "class_counts": [0] * n_alliances,
            "formation_counts": [0] * n_formations,
            "confidence_sum": 0.0,
            "confidence_sq_sum": 0.0,
            "confidence_hist100": [0] * 100,
            "conf_lt_0.3": 0, "conf_lt_0.5": 0, "conf_lt_0.8": 0,
            "disagreement_hist": [0] * (n_members + 1),
            "band_mode": band_mode,
            "band_extra": extra[:10],
            "qtp_mask": str(qtp_mask.path) if qtp_mask is not None else None,
            "qtp_mask_mode": mask_mode if qtp_mask is not None else None,
            "qtp_mask_value": getattr(args, "qtp_mask_value", "nodata")
            if qtp_mask is not None else None,
            "nodata_policy": args.nodata_policy,
            "min_valid_bands": (int(args.min_valid_bands)
                                if args.nodata_policy == "impute" else None),
        }
        blocks_total = math.ceil(H / args.block_size) * math.ceil(W / args.block_size)
        t0 = time.time()
        block_i = 0
        bsize = max(16, int(args.block_size))
        skip_all = bool(qtp_ctx is not None and mask_mode == "only"
                        and not qtp_ctx.overlaps)

        try:
            if skip_all:
                fill_value = 0 if mask_zero else None
                for row in range(0, H, bsize):
                    bh = min(bsize, H - row)
                    for col in range(0, W, bsize):
                        bw = min(bsize, W - col)
                        win = Window(col, row, bw, bh)
                        for layer in layers:
                            cfg = LAYER_CFG[layer]
                            const = 0 if fill_value == 0 else cfg["nodata"]
                            block = np.full((bh, bw), const,
                                            dtype=np.dtype(cfg["dtype"]))
                            dsts[layer].write(block, 1, window=win)
                stats["skipped_outside_qtp"] = True
            else:
                for row in range(0, H, bsize):
                    bh = min(bsize, H - row)
                    for col in range(0, W, bsize):
                        bw = min(bsize, W - col)
                        win = Window(col, row, bw, bh)
                        arr = src.read(indexes=band_idx, window=win).astype(np.float32)
                        if args.apply_scale_offset and (
                                not np.allclose(scales, 1.0) or not np.allclose(offsets, 0.0)):
                            arr = arr * scales.astype(np.float32)[:, None, None] \
                                  + offsets.astype(np.float32)[:, None, None]

                        valid_input, finite = compute_valid_mask(
                            arr, nodatavals, args.nodata_policy, args.min_valid_bands)
                        masked_out = None
                        if qtp_ctx is not None:
                            qtp_block = qtp_ctx.mask_block(win, bh, bw)
                            stats["qtp_inside_pixels"] += int(qtp_block.sum())
                            masked_out = (qtp_block if mask_mode == "exclude"
                                          else ~qtp_block)
                            stats["masked_out_valid_pixels"] += int(
                                (valid_input & masked_out).sum())
                            valid = valid_input & ~masked_out
                        else:
                            valid = valid_input

                        out_blocks = {
                            layer: np.full((bh, bw), LAYER_CFG[layer]["nodata"],
                                           dtype=np.dtype(LAYER_CFG[layer]["dtype"]))
                            for layer in layers
                        }
                        if valid.any():
                            if args.nodata_policy == "impute":
                                arr_f = arr.copy()
                                for b in range(n_features):
                                    bad = ~finite[b]
                                    if bad.any():
                                        arr_f[b][bad] = na_vec[b]
                                X_raw = arr_f[:, valid].T.astype(np.float32, copy=False)
                            else:
                                X_raw = arr[:, valid].T.astype(np.float32, copy=False)

                            f_pred, a_pred, conf, dis = predict_valid_pixels(
                                predictor, X_raw, args.batch_size, device)

                            if "alliance" in out_blocks:
                                out_blocks["alliance"][valid] = a_pred
                            if "formation" in out_blocks:
                                out_blocks["formation"][valid] = f_pred.astype(np.uint8)
                            if "confidence" in out_blocks:
                                out_blocks["confidence"][valid] = conf
                            if "disagreement" in out_blocks:
                                out_blocks["disagreement"][valid] = dis

                            n_valid = int(valid.sum())
                            stats["valid_pixels"] += n_valid
                            counts = np.bincount(a_pred.astype(np.int64),
                                                 minlength=n_alliances)
                            stats["class_counts"] = (
                                np.asarray(stats["class_counts"], dtype=np.int64)
                                + counts).tolist()
                            fcounts = np.bincount(f_pred.astype(np.int64),
                                                  minlength=n_formations)
                            stats["formation_counts"] = (
                                np.asarray(stats["formation_counts"], dtype=np.int64)
                                + fcounts).tolist()
                            stats["confidence_sum"] += float(conf.astype(np.float64).sum())
                            stats["confidence_sq_sum"] += float(
                                (conf.astype(np.float64) ** 2).sum())
                            hist, _ = np.histogram(conf, bins=100, range=(0.0, 1.0))
                            stats["confidence_hist100"] = (
                                np.asarray(stats["confidence_hist100"], dtype=np.int64)
                                + hist.astype(np.int64)).tolist()
                            stats["conf_lt_0.3"] += int((conf < 0.3).sum())
                            stats["conf_lt_0.5"] += int((conf < 0.5).sum())
                            stats["conf_lt_0.8"] += int((conf < 0.8).sum())
                            dhist = np.bincount(dis.astype(np.int64),
                                                minlength=n_members + 1)
                            stats["disagreement_hist"] = (
                                np.asarray(stats["disagreement_hist"], dtype=np.int64)
                                + dhist[:n_members + 1]).tolist()

                        if masked_out is not None and mask_zero:
                            for layer in layers:
                                out_blocks[layer][masked_out] = 0

                        for layer in layers:
                            dsts[layer].write(out_blocks[layer], 1, window=win)

                        block_i += 1
                        if args.log_every > 0 and (block_i % args.log_every == 0
                                                   or block_i == blocks_total):
                            elapsed = time.time() - t0
                            pps = stats["valid_pixels"] / max(elapsed, 1e-6)
                            mean_c = (stats["confidence_sum"] / stats["valid_pixels"]
                                      if stats["valid_pixels"] else float("nan"))
                            log(f"  {tile.name} 窗口 {block_i}/{blocks_total} | 有效像素="
                                f"{stats['valid_pixels']:,} | 平均置信度={mean_c:.3f} | "
                                f"{pps:,.0f} px/s | 已用 {elapsed:.1f}s")
        finally:
            for dst in dsts.values():
                dst.close()
            if qtp_ctx is not None:
                qtp_ctx.close()

        # 校验并原子替换输出
        for layer, p in paths["layers"].items():
            tmp = tmp_layers[layer]
            if not tmp.exists() or tmp.stat().st_size == 0:
                raise RuntimeError(f"输出写入失败：{tmp}")
            os.replace(tmp, p)

        elapsed = time.time() - t0
        stats["elapsed_sec"] = round(elapsed, 3)
        stats["valid_fraction"] = (stats["valid_pixels"] / stats["total_pixels"]
                                   if stats["total_pixels"] else 0.0)
        stats["mean_confidence"] = (
            stats["confidence_sum"] / stats["valid_pixels"]
            if stats["valid_pixels"] else float("nan"))
        stats["conf_lt_0.5_frac"] = (
            stats["conf_lt_0.5"] / stats["valid_pixels"]
            if stats["valid_pixels"] else 0.0)
        stats["disagree_any_frac"] = (
            1.0 - stats["disagreement_hist"][0] / stats["valid_pixels"]
            if stats["valid_pixels"] else 0.0)
        stats["pixels_per_sec"] = round(
            stats["valid_pixels"] / max(elapsed, 1e-6), 1)

        done_payload = {
            "tile": str(tile),
            "outputs": {layer: str(p) for layer, p in paths["layers"].items()},
            "band_mode": band_mode,
            "stats": stats,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_dir": str(args.model_dir),
            "device": str(device),
            "feature_count": n_features,
            "block_size": args.block_size,
            "batch_size": args.batch_size,
            "nodata_policy": args.nodata_policy,
        }
        write_done_json(paths["done"], done_payload)

        log(f"完成 {tile.name}: 有效 {stats['valid_pixels']:,}/{stats['total_pixels']:,} "
            f"({stats['valid_fraction']*100:.1f}%) | 平均置信度 {stats['mean_confidence']:.3f} | "
            f"置信度<0.5 {stats['conf_lt_0.5_frac']*100:.1f}% | 种子不一致 "
            f"{stats['disagree_any_frac']*100:.1f}% | {stats['pixels_per_sec']:,.0f} px/s")
        return done_payload


def write_run_outputs(out_dir: Path, args, predictor: HierarchyPredictor,
                      legend: list[dict]) -> None:
    """汇总所有 done.json，写 tile_stats.csv / run_summary.json / class_summary.csv。"""
    done_files = sorted(out_dir.rglob("*__pred.done.json"))
    n_all = predictor.spec.num_alliances
    n_form = predictor.spec.num_formations
    n_members = len(getattr(predictor.models, "members", [predictor.models]))
    class_counts = np.zeros(n_all, dtype=np.int64)
    formation_counts = np.zeros(n_form, dtype=np.int64)
    conf_hist = np.zeros(100, dtype=np.int64)
    dis_hist = np.zeros(n_members + 1, dtype=np.int64)
    total_pixels = valid_pixels = 0
    qtp_inside_pixels = masked_out_valid_pixels = 0
    conf_sum = 0.0
    low03 = low05 = low08 = 0
    tile_rows = []

    for df in done_files:
        try:
            payload = json.loads(df.read_text(encoding="utf-8"))
        except Exception as exc:
            log(f"警告：读取 {df} 失败，已跳过：{exc}")
            continue
        st = payload.get("stats", {})
        total_pixels += int(st.get("total_pixels", 0))
        valid_pixels += int(st.get("valid_pixels", 0))
        qtp_inside_pixels += int(st.get("qtp_inside_pixels", 0))
        masked_out_valid_pixels += int(st.get("masked_out_valid_pixels", 0))
        class_counts += np.asarray(st.get("class_counts", [0] * n_all), dtype=np.int64)[:n_all]
        formation_counts += np.asarray(
            st.get("formation_counts", [0] * n_form), dtype=np.int64)[:n_form]
        conf_hist += np.asarray(st.get("confidence_hist100", [0] * 100), dtype=np.int64)[:100]
        dis_hist += np.asarray(
            st.get("disagreement_hist", [0] * (n_members + 1)),
            dtype=np.int64)[:n_members + 1]
        conf_sum += float(st.get("confidence_sum", 0.0))
        low03 += int(st.get("conf_lt_0.3", 0))
        low05 += int(st.get("conf_lt_0.5", 0))
        low08 += int(st.get("conf_lt_0.8", 0))
        tile_rows.append({
            "tile": payload.get("tile", ""),
            "width": st.get("width"), "height": st.get("height"),
            "total_pixels": st.get("total_pixels"),
            "valid_pixels": st.get("valid_pixels"),
            "valid_fraction": st.get("valid_fraction"),
            "qtp_inside_pixels": st.get("qtp_inside_pixels"),
            "masked_out_valid_pixels": st.get("masked_out_valid_pixels"),
            "mean_confidence": st.get("mean_confidence"),
            "conf_lt_0.5_frac": st.get("conf_lt_0.5_frac"),
            "disagree_any_frac": st.get("disagree_any_frac"),
            "n_predicted_classes": int(np.sum(np.asarray(st.get("class_counts", [])) > 0))
            if st.get("class_counts") else 0,
            "elapsed_sec": st.get("elapsed_sec"),
            "pixels_per_sec": st.get("pixels_per_sec"),
        })

    def hist_quantile(hist: np.ndarray, q: float) -> float:
        total = hist.sum()
        if total <= 0:
            return float("nan")
        cum = np.cumsum(hist)
        i = int(np.searchsorted(cum, q * total))
        i = min(max(i, 0), len(hist) - 1)
        return (i + 0.5) / len(hist)

    summary = {
        "n_tiles_done": len(tile_rows),
        "total_pixels": int(total_pixels),
        "valid_pixels": int(valid_pixels),
        "valid_fraction": float(valid_pixels / total_pixels) if total_pixels else 0.0,
        "qtp_inside_pixels": int(qtp_inside_pixels),
        "masked_out_valid_pixels": int(masked_out_valid_pixels),
        "qtp_mask": (str(args.qtp_mask) if (not getattr(args, "no_qtp_mask", False)
                                            and getattr(args, "qtp_mask", None)) else None),
        "qtp_mask_mode": getattr(args, "qtp_mask_mode", None)
        if not getattr(args, "no_qtp_mask", False) else None,
        "qtp_mask_value": getattr(args, "qtp_mask_value", None)
        if not getattr(args, "no_qtp_mask", False) else None,
        "mean_confidence": float(conf_sum / valid_pixels) if valid_pixels else None,
        "confidence_quantiles": {
            "p05": hist_quantile(conf_hist, 0.05),
            "p50": hist_quantile(conf_hist, 0.50),
            "p95": hist_quantile(conf_hist, 0.95),
        },
        "conf_lt_0.3_frac": float(low03 / valid_pixels) if valid_pixels else 0.0,
        "conf_lt_0.5_frac": float(low05 / valid_pixels) if valid_pixels else 0.0,
        "conf_lt_0.8_frac": float(low08 / valid_pixels) if valid_pixels else 0.0,
        "disagreement_hist": dis_hist.tolist(),
        "disagree_any_frac": float(1.0 - dis_hist[0] / valid_pixels) if valid_pixels else 0.0,
        "disagree_ge2_frac": float(dis_hist[2:].sum() / valid_pixels)
        if valid_pixels and len(dis_hist) > 2 else 0.0,
        "confidence_hist100": conf_hist.tolist(),
        "formation_names": predictor.spec.formation_names,
        "formation_counts": formation_counts.tolist(),
        "class_names": predictor.spec.alliance_names,
        "class_counts": class_counts.tolist(),
        "n_classes_predicted": int((class_counts > 0).sum()),
        "model_dir": str(args.model_dir),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tile_cols = ["tile", "width", "height", "total_pixels", "valid_pixels",
                 "valid_fraction", "qtp_inside_pixels", "masked_out_valid_pixels",
                 "mean_confidence", "conf_lt_0.5_frac", "disagree_any_frac",
                 "n_predicted_classes", "elapsed_sec", "pixels_per_sec"]
    tile_df = pd.DataFrame(tile_rows, columns=tile_cols)
    if not tile_df.empty:
        tile_df = tile_df.sort_values("tile")
    tile_df.to_csv(out_dir / "tile_stats.csv", index=False, encoding="utf-8-sig")

    # class_summary.csv：带预测像元数的类别表
    class_rows = []
    for i, row in enumerate(legend):
        cnt = int(class_counts[i]) if i < len(class_counts) else 0
        class_rows.append({
            **row,
            "pixel_count": cnt,
            "pixel_fraction": (cnt / valid_pixels) if valid_pixels else 0.0,
        })
    pd.DataFrame(class_rows).to_csv(
        out_dir / "class_summary.csv", index=False, encoding="utf-8-sig")
    log(f"汇总：{len(tile_rows)} 个瓦片，有效像素 {valid_pixels:,}/{total_pixels:,}；"
        f"类别覆盖 {summary['n_classes_predicted']}/{n_all}；平均置信度 "
        f"{summary['mean_confidence'] if summary['mean_confidence'] is not None else float('nan'):.3f}")


def main(argv=None) -> int:
    args = parse_args(argv)
    args.model_dir = resolve_model_dir(args.model_dir)
    layers = parse_layers(args.save_layers)
    args.data_dir = Path(args.data_dir)
    args.out_dir = Path(args.out_dir)
    if not args.model_dir.exists():
        raise SystemExit(f"模型目录不存在：{args.model_dir}")
    if not args.data_dir.exists():
        raise SystemExit(f"数据目录不存在：{args.data_dir}")

    qtp_mask = None
    if args.no_qtp_mask:
        log("QTP 屏蔽：已关闭（--no-qtp-mask）")
    else:
        qtp_path = Path(args.qtp_mask)
        if not qtp_path.exists():
            raise SystemExit(
                f"QTP 掩膜文件不存在：{qtp_path}；请把它拷到项目内，或用 --qtp-mask 指定其他 "
                "GeoJSON/Shapefile/GeoTIFF，或用 --no-qtp-mask 关闭")
        qtp_mask = QtpMask(qtp_path)
        log(f"QTP 屏蔽：{qtp_path}（mode={args.qtp_mask_mode}，"
            f"value={args.qtp_mask_value}）")

    tiles = discover_tiles(args.data_dir, args.out_dir, args.tile_list)
    if args.limit and args.limit > 0:
        tiles = tiles[:args.limit]
    if not tiles:
        raise SystemExit(f"未找到 GeoTIFF 瓦片：{args.data_dir}")
    log(f"输入瓦片数量：{len(tiles)}（前几个：{[p.name for p in tiles[:3]]}）")
    if args.check_only:
        with rasterio.open(tiles[0]) as src:
            idx, mode, extra = resolve_band_indices(
                src, json.loads((args.model_dir / "metadata.json").read_text(
                    encoding="utf-8"))["feature_columns"],
                strict=args.strict_band_names)
            log(f"check-only: {tiles[0]}")
            log(f"  尺寸={src.width}x{src.height} 波段数={src.count} CRS={src.crs} "
                f"dtype={src.dtypes[0]} nodata={src.nodatavals[:3]}")
            log(f"  波段映射模式={mode}，使用波段数={len(idx)}，额外波段={len(extra)}")
            if src.descriptions:
                log(f"  前 8 个波段描述={list(src.descriptions[:8])}")
            log(f"  前 8 个模型特征={json.loads((args.model_dir / 'metadata.json').read_text(encoding='utf-8'))['feature_columns'][:8]}")
            if qtp_mask is not None:
                qtp_ctx = qtp_mask.prepare_for_tile(src)
                try:
                    log(f"  QTP 掩膜与首瓦片相交={bool(qtp_ctx.overlaps)}，"
                        f"模式={args.qtp_mask_mode}，输出值={args.qtp_mask_value}")
                finally:
                    qtp_ctx.close()
        return 0

    device = choose_device(args.device)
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
    if predictor.gates is not None:
        log("提示：模型含 rare_gates，脚本将退回 HierarchyPredictor.predict（不输出种子不一致）")

    if args.nodata_policy == "impute":
        n_feat = len(predictor.feature_columns)
        cur = predictor.na_values
        if cur is None or len(cur) < n_feat:
            if args.na_values is not None:
                vals = np.load(args.na_values).astype(np.float32).ravel()
                src_desc = str(args.na_values)
            elif args.na_csv is not None:
                log(f"模型目录无 na_values.npy，改由 {args.na_csv} 计算逐特征中位数作为插补值")
                df = pd.read_csv(args.na_csv, usecols=predictor.feature_columns)
                raw = df[predictor.feature_columns].to_numpy(dtype=np.float64)
                med = np.nanmedian(np.where(np.isfinite(raw), raw, np.nan), axis=0)
                vals = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
                src_desc = str(args.na_csv)
            else:
                raise SystemExit(
                    "nodata_policy=impute 但模型目录中没有可用的 na_values.npy（训练时 na_policy=drop "
                    "不会保存插补值）。请用 --na-csv traindata\\QTP_traindata1207.csv 从样点表计算中位数，"
                    "或用 --na-values 指定 npy 文件")
            if len(vals) != n_feat:
                raise SystemExit(f"插补值长度 {len(vals)} != 模型特征数 {n_feat}")
            predictor.na_values = vals
            log(f"插补值已就绪（来源：{src_desc}，{n_feat} 维）")
        else:
            log(f"插补值来自模型目录 na_values.npy（{n_feat} 维）")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    legend = build_legend_rows(predictor)
    pd.DataFrame(legend).to_csv(
        args.out_dir / "class_legend.csv", index=False, encoding="utf-8-sig")
    meta_payload = {
        "script": "predict_eaca352_raster.py",
        "model_dir": str(args.model_dir),
        "routing": predictor.routing,
        "n_features": len(predictor.feature_columns),
        "feature_columns": predictor.feature_columns,
        "n_members": n_members,
        "layers": {layer: LAYER_CFG[layer] for layer in layers},
        "output_naming": "<stem>__pred_<layer>.tif",
        "qtp_mask": (str(qtp_mask.path) if qtp_mask is not None else None),
        "qtp_mask_mode": (args.qtp_mask_mode if qtp_mask is not None else None),
        "qtp_mask_value": (args.qtp_mask_value if qtp_mask is not None else None),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (args.out_dir / "prediction_metadata.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    t_all = time.time()
    processed = skipped = failed = 0
    for ti, tile in enumerate(tiles, start=1):
        paths = output_paths_for_tile(args.out_dir, args.data_dir, tile, layers)
        can_skip = (args.skip_existing and not args.overwrite
                    and tile_is_done(paths, layers))
        if can_skip:
            try:
                done_st = json.loads(paths["done"].read_text(encoding="utf-8")).get("stats", {})
                expected_mask = str(qtp_mask.path) if qtp_mask is not None else None
                expected_mode = args.qtp_mask_mode if qtp_mask is not None else None
                expected_val = args.qtp_mask_value if qtp_mask is not None else None
                expected_min_valid = (args.min_valid_bands
                                      if args.nodata_policy == "impute" else None)
                if (done_st.get("qtp_mask") != expected_mask
                        or done_st.get("qtp_mask_mode") != expected_mode
                        or done_st.get("qtp_mask_value") != expected_val
                        or done_st.get("nodata_policy") != args.nodata_policy
                        or done_st.get("min_valid_bands") != expected_min_valid):
                    can_skip = False
                    log(f"[{ti}/{len(tiles)}] 已有输出但掩膜/缺失策略不同，重算：{tile.name}")
            except Exception:
                can_skip = False
        if can_skip:
            log(f"[{ti}/{len(tiles)}] 跳过已完成：{tile.name}")
            skipped += 1
            continue
        log(f"[{ti}/{len(tiles)}] 处理：{tile}（{tile.stat().st_size/1e6:.1f} MB）")
        try:
            process_tile(tile, paths, predictor, args, layers, device,
                         predictor.feature_columns, legend, qtp_mask=qtp_mask)
            processed += 1
        except Exception as exc:
            failed += 1
            log(f"错误：{tile} 处理失败：{exc!r}")
            # 单瓦片失败不终止后续瓦片；可用 --overwrite 重跑失败瓦片
            continue

    write_run_outputs(args.out_dir, args, predictor, legend)
    log(f"全部结束：处理 {processed}，跳过 {skipped}，失败 {failed}，"
        f"总墙钟 {time.time() - t_all:.1f}s；输出目录：{args.out_dir}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
