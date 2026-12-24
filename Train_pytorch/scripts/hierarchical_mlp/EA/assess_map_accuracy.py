#------assess_map_accuracy.py------
#------2026_12_24------
# 全域预测结果的参考样本抽样与成图精度评估工具（配合 predict_eaca352_raster.py）
#
# 两个子命令：
#   1) sample：从预测输出瓦片按“Formation × 置信度分箱”分层随机抽样，生成待判读的
#      参考样本 CSV/GeoJSON；每个样本附带 design weight = N_h / n_h。
#   2) assess：读取已填好参考标签的样本 CSV，计算混淆矩阵、OA、Macro-F1、Weighted-F1、
#      Balanced Accuracy、Kappa、逐类制图用户精度/生产者精度、逐 Formation 指标、
#      置信度阈值下的覆盖率-准确率、以及基于抽样权重的地图/参考面积校正估计。
#
# 用法（Windows）：
#   python assess_map_accuracy.py sample --pred-dir "E:\Share\EAData1224_pred" ^
#       --out-csv "E:\Share\EAData1224_pred\validation_samples.csv" --n-samples 1000
#   # 用 QGIS/Excel 填好 ref_alliance（名称或编码）与可选 ref_formation 后：
#   python assess_map_accuracy.py assess --samples-csv "E:\Share\EAData1224_pred\validation_samples.csv" ^
#       --out-dir "E:\Share\EAData1224_pred\accuracy" --pred-dir "E:\Share\EAData1224_pred"
#
# 说明：
#   - 样本必须独立于训练样点；建议配合野外/高分辨率影像判读；
#   - sample 默认按 Formation × 置信度分箱分层，稀有 Formation 保底抽样；
#   - 若参考标签为 Alliance 名称，会用 class_legend.csv 映射到编码；
#   - assess 输出的加权估计建立在分层随机抽样设计上（weight=N_h/n_h）；
#     若参考样本不是随机抽样，请把 --weights 设为 none，仅看样本混淆矩阵。
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.warp import transform as warp_transform
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"缺少 rasterio：{exc!r}")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ==================== 公共：图例与瓦片发现 ====================
def load_legend(legend_csv: Path | None, model_dir: Path | None) -> pd.DataFrame | None:
    if legend_csv is not None and Path(legend_csv).exists():
        return pd.read_csv(legend_csv)
    if model_dir is not None and (Path(model_dir) / "metadata.json").exists():
        meta = json.loads((Path(model_dir) / "metadata.json").read_text(encoding="utf-8"))
        fnames = meta["formation_names"]
        anames = meta["alliance_names"]
        children = {int(k): list(v) for k, v in meta.get("children", {}).items()}
        singletons = {int(k): int(v) for k, v in (meta.get("singletons") or {}).items()}
        a2f = {}
        for f, name in enumerate(fnames):
            for a in children.get(f, []):
                a2f[int(a)] = (f, name)
            if f in singletons:
                a2f[int(singletons[f])] = (f, name)
        rows = []
        for code, name in enumerate(anames):
            f, fname = a2f.get(code, (-1, ""))
            rows.append({"code": code, "alliance": name,
                         "formation_code": f, "formation": fname})
        return pd.DataFrame(rows)
    return None


def find_alliance_tiles(pred_dir: Path) -> list[Path]:
    return sorted(pred_dir.rglob("*__pred_alliance.tif"))


def sibling_layer(alliance_path: Path, layer: str) -> Path:
    return alliance_path.with_name(
        alliance_path.name.replace("__pred_alliance.tif", f"__pred_{layer}.tif"))


# ==================== sample 子命令 ====================
def parse_edges(text: str) -> np.ndarray:
    edges = np.asarray([float(x) for x in text.split(",") if x.strip()], dtype=np.float64)
    if len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise SystemExit("--conf-edges 必须是严格递增的至少两个数，如 0,0.3,0.5,0.8,1.0001")
    return edges


def allocate_samples(N_h: np.ndarray, n_total: int, min_per: int) -> np.ndarray:
    """按 N_h 比例分配，每个非空层至少 min_per（受该层总数限制），总和不超过 n_total。"""
    N_h = np.asarray(N_h, dtype=np.int64)
    alloc = np.zeros_like(N_h)
    active = [i for i in range(len(N_h)) if N_h[i] > 0]
    if not active:
        return alloc
    n_total = min(int(n_total), int(N_h.sum()))
    for i in active:
        alloc[i] = min(int(N_h[i]), int(min_per))
    # 若 min_per 总和超过 n_total，按比例缩减（保持每层至少 0）
    if alloc.sum() > n_total:
        factor = n_total / max(1, alloc.sum())
        alloc = np.floor(alloc * factor).astype(np.int64)
        alloc = np.minimum(alloc, N_h)

    remaining = n_total - int(alloc.sum())
    while remaining > 0:
        avail = [i for i in active if alloc[i] < N_h[i]]
        if not avail:
            break
        cap = np.asarray([N_h[i] - alloc[i] for i in avail], dtype=np.float64)
        quotas = remaining * cap / cap.sum()
        adds = np.floor(quotas).astype(np.int64)
        adds = np.minimum(adds, cap.astype(np.int64))
        if adds.sum() == 0:
            order = np.argsort(-(quotas - adds))
            for k in order:
                if remaining <= 0:
                    break
                if alloc[avail[k]] < N_h[avail[k]]:
                    alloc[avail[k]] += 1
                    remaining -= 1
        else:
            for k, i in enumerate(avail):
                alloc[i] += int(adds[k])
                remaining -= int(adds[k])
    return alloc


def allocate_block_counts(block_items: list[tuple[int, int]], n_h: int) -> dict[int, int]:
    """block_items: [(block_idx, count)]，把 n_h 个样本按 count 比例分到各块（最大余数法）。"""
    total = sum(c for _, c in block_items)
    if total <= 0 or n_h <= 0:
        return {}
    raw = np.asarray([c * n_h / total for _, c in block_items], dtype=np.float64)
    floors = np.floor(raw).astype(np.int64)
    floors = np.minimum(floors, [c for _, c in block_items])
    rem = n_h - int(floors.sum())
    if rem > 0:
        order = np.argsort(-(raw - floors))
        for k in order:
            if rem <= 0:
                break
            if floors[k] < block_items[k][1]:
                floors[k] += 1
                rem -= 1
    return {block_items[k][0]: int(floors[k]) for k in range(len(block_items)) if floors[k] > 0}


def cmd_sample(args) -> int:
    pred_dir = Path(args.pred_dir)
    tiles = find_alliance_tiles(pred_dir)
    if not tiles:
        raise SystemExit(f"未在 {pred_dir} 找到 *__pred_alliance.tif")
    edges = parse_edges(args.conf_edges)
    n_bins = len(edges) - 1
    legend = load_legend(Path(args.legend_csv) if args.legend_csv else None,
                         Path(args.model_dir) if args.model_dir else None)
    if legend is None:
        legend = load_legend(pred_dir / "class_legend.csv", None)
    # 图例：编码→名称、Formation 名称
    if legend is not None:
        a_code_to_name = dict(zip(legend["code"].astype(int), legend["alliance"].astype(str)))
        f_code_to_name = dict(zip(legend["formation_code"].astype(int),
                                  legend["formation"].astype(str)))
        n_alliances = int(legend["code"].max()) + 1
        n_formations = int(legend["formation_code"].max()) + 1
    else:
        raise SystemExit("sample 需要 --legend-csv 或 --model-dir（用于类别与 Formation 名称）")

    strata_mode = args.strata
    if strata_mode == "formation_conf":
        n_strata = n_formations * n_bins
    elif strata_mode == "formation":
        n_strata = n_formations
    else:
        n_strata = n_alliances

    def stratum_label(s: int) -> str:
        if strata_mode == "formation_conf":
            f, b = divmod(s, n_bins)
            return f"{f_code_to_name.get(f, f)}|conf[{edges[b]:g},{edges[b+1]:g})"
        if strata_mode == "formation":
            return f_code_to_name.get(s, str(s))
        return a_code_to_name.get(s, str(s))

    log(f"发现 {len(tiles)} 个预测瓦片；分层方式={strata_mode}，层数={n_strata}，"
        f"n_samples={args.n_samples}，min_per_stratum={args.min_per_stratum}")

    N_h = np.zeros(n_strata, dtype=np.int64)
    blocks = []  # dict: tile, row, col, bw, bh, counts sparse list
    stratum_blocks: list[list[tuple[int, int]]] = [[] for _ in range(n_strata)]
    total_valid = 0
    t0 = time.time()

    for ti, tile in enumerate(tiles, start=1):
        f_path = sibling_layer(tile, "formation")
        c_path = sibling_layer(tile, "confidence")
        need_f = strata_mode in ("formation_conf", "formation")
        need_c = strata_mode == "formation_conf"
        if need_f and not f_path.exists():
            raise SystemExit(f"缺少 Formation 图层：{f_path}")
        if need_c and not c_path.exists():
            raise SystemExit(f"缺少 Confidence 图层：{c_path}")

        with rasterio.open(tile) as a_src:
            a_nd = a_src.nodata
            H, W = a_src.height, a_src.width
            f_src = rasterio.open(f_path) if need_f else None
            c_src = rasterio.open(c_path) if need_c else None
            bsize = max(16, int(args.block_size))
            try:
                for row in range(0, H, bsize):
                    bh = min(bsize, H - row)
                    for col in range(0, W, bsize):
                        bw = min(bsize, W - col)
                        win = Window(col, row, bw, bh)
                        a = a_src.read(1, window=win)
                        valid = np.ones((bh, bw), dtype=bool)
                        if a_nd is not None and np.isfinite(a_nd):
                            valid &= (a != a_nd)
                        valid &= (a.astype(np.int64) < n_alliances)
                        if f_src is not None:
                            f = f_src.read(1, window=win).astype(np.int64)
                            if f_src.nodata is not None and np.isfinite(f_src.nodata):
                                valid &= (f != int(f_src.nodata))
                            valid &= (f >= 0) & (f < n_formations)
                        if not valid.any():
                            continue
                        if strata_mode == "formation_conf":
                            conf = c_src.read(1, window=win).astype(np.float32)
                            bin_idx = np.digitize(conf, edges[1:-1], right=False)
                            bin_idx = np.clip(bin_idx, 0, n_bins - 1)
                            strata = f * n_bins + bin_idx
                        elif strata_mode == "formation":
                            strata = f
                        else:
                            strata = a.astype(np.int64)
                        vals = strata[valid].astype(np.int64)
                        counts = np.bincount(vals, minlength=n_strata)
                        nz = np.flatnonzero(counts)
                        if len(nz) == 0:
                            continue
                        block_idx = len(blocks)
                        blocks.append({
                            "tile": tile, "row": row, "col": col,
                            "bw": bw, "bh": bh,
                            "counts": [(int(s), int(counts[s])) for s in nz],
                        })
                        N_h += counts
                        for s in nz:
                            stratum_blocks[int(s)].append((block_idx, int(counts[s])))
                        total_valid += int(valid.sum())
            finally:
                for s in (f_src, c_src):
                    if s is not None:
                        s.close()
        if ti % max(1, len(tiles) // 10) == 0 or ti == len(tiles):
            log(f"  扫描瓦片 {ti}/{len(tiles)}，累计有效像素 {total_valid:,}，"
                f"块数 {len(blocks):,}，已用 {time.time()-t0:.1f}s")

    if total_valid == 0:
        raise SystemExit("预测图层中没有有效像素")
    alloc = allocate_samples(N_h, int(args.n_samples), int(args.min_per_stratum))
    active = [s for s in range(n_strata) if alloc[s] > 0]
    log(f"分层分配完成：总有效像素 {total_valid:,}，计划样本 {int(alloc.sum())}，"
        f"非空层 {int((N_h>0).sum())}，抽样层 {len(active)}")

    # 把每层样本分配到块
    block_tasks: dict[int, dict[int, int]] = defaultdict(dict)
    for s in active:
        per_block = allocate_block_counts(stratum_blocks[s], int(alloc[s]))
        for b_idx, k in per_block.items():
            block_tasks[b_idx][s] = k

    # 按瓦片分组打开，读取块并抽样
    tasks_by_tile: dict[Path, list[tuple[int, dict[int, int]]]] = defaultdict(list)
    for b_idx, tasks in block_tasks.items():
        tasks_by_tile[blocks[b_idx]["tile"]].append((b_idx, tasks))

    rng = np.random.default_rng(args.seed)
    rows = []
    for tile, tile_task_list in tasks_by_tile.items():
        f_path = sibling_layer(tile, "formation")
        c_path = sibling_layer(tile, "confidence")
        d_path = sibling_layer(tile, "disagreement")
        need_f = strata_mode in ("formation_conf", "formation")
        need_c = strata_mode == "formation_conf"
        with contextlib.ExitStack() as stack:
            a_src = stack.enter_context(rasterio.open(tile))
            f_src = stack.enter_context(rasterio.open(f_path)) if need_f else None
            c_src = stack.enter_context(rasterio.open(c_path)) if need_c else None
            d_src = (stack.enter_context(rasterio.open(d_path)) if d_path.exists() else None)
            for b_idx, tasks in tile_task_list:
                blk = blocks[b_idx]
                win = Window(blk["col"], blk["row"], blk["bw"], blk["bh"])
                a = a_src.read(1, window=win).astype(np.int64)
                f = f_src.read(1, window=win).astype(np.int64) if f_src is not None else None
                c = c_src.read(1, window=win).astype(np.float32) if c_src is not None else None
                d = d_src.read(1, window=win).astype(np.uint8) if d_src is not None else None
                valid = np.ones(a.shape, dtype=bool)
                if a_src.nodata is not None and np.isfinite(a_src.nodata):
                    valid &= (a != int(a_src.nodata))
                valid &= (a >= 0) & (a < n_alliances)
                if f is not None:
                    if f_src.nodata is not None and np.isfinite(f_src.nodata):
                        valid &= (f != int(f_src.nodata))
                    valid &= (f >= 0) & (f < n_formations)
                if strata_mode == "formation_conf":
                    bin_idx = np.clip(np.digitize(c, edges[1:-1], right=False), 0, n_bins - 1)
                    strata = f * n_bins + bin_idx
                elif strata_mode == "formation":
                    strata = f
                else:
                    strata = a
                valid_flat = valid.ravel()
                strata_flat = strata.ravel()

                for s, k in tasks.items():
                    idx = np.flatnonzero(valid_flat & (strata_flat == s))
                    if len(idx) < k:
                        log(f"警告：块 {b_idx} 层 {s} 期望 {k} 个样本但仅 {len(idx)} 个有效像素，已降为 {len(idx)}")
                        k = len(idx)
                    if k <= 0:
                        continue
                    chosen = rng.choice(idx, size=k, replace=False)
                    for loc in chosen:
                        lr, lc = divmod(int(loc), blk["bw"])
                        gr, gc = blk["row"] + lr, blk["col"] + lc
                        x, y = a_src.xy(gr, gc)
                        rows.append({
                            "stratum_id": int(s),
                            "stratum": stratum_label(int(s)),
                            "stratum_n_pixels": int(N_h[s]),
                            "stratum_n_sample": int(alloc[s]),
                            "weight": float(N_h[s]) / float(max(alloc[s], 1)),
                            "tile": str(tile),
                            "row": int(gr), "col": int(gc),
                            "x": float(x), "y": float(y),
                            "lon": np.nan, "lat": np.nan,
                            "map_formation_code": int(f[lr, lc]) if f is not None else np.nan,
                            "map_formation": f_code_to_name.get(int(f[lr, lc]), "")
                            if f is not None else "",
                            "map_alliance_code": int(a[lr, lc]),
                            "map_alliance": a_code_to_name.get(int(a[lr, lc]), ""),
                            "confidence": float(c[lr, lc]) if c is not None else np.nan,
                            "seed_disagreement": int(d[lr, lc]) if d is not None else np.nan,
                            "ref_alliance_code": "",
                            "ref_alliance": "",
                            "ref_formation_code": "",
                            "ref_formation": "",
                            "notes": "",
                        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("未抽到样本，请检查预测图层与参数")
    df.insert(0, "sample_id", np.arange(1, len(df) + 1))
    # 用 rasterio 的 CRS 批量转 WGS84 经纬度（逐瓦片分组）
    for tile, grp in df.groupby("tile"):
        with rasterio.open(tile) as src:
            crs = src.crs
            xs = grp["x"].to_numpy()
            ys = grp["y"].to_numpy()
            try:
                lons, lats = warp_transform(crs, "EPSG:4326", xs, ys)
                df.loc[grp.index, "lon"] = np.round(lons, 6)
                df.loc[grp.index, "lat"] = np.round(lats, 6)
            except Exception:
                pass
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    df["sample_id"] = np.arange(1, len(df) + 1)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    if args.out_geojson:
        feats = []
        for _, r in df.iterrows():
            lon, lat = r["lon"], r["lat"]
            if not np.isfinite(lon) or not np.isfinite(lat):
                lon, lat = r["x"], r["y"]
            feats.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                "properties": {
                    "sample_id": int(r["sample_id"]),
                    "stratum": r["stratum"],
                    "map_alliance": r["map_alliance"],
                    "confidence": (None if not np.isfinite(r["confidence"])
                                   else round(float(r["confidence"]), 4)),
                    "seed_disagreement": (None if not np.isfinite(r["seed_disagreement"])
                                          else int(r["seed_disagreement"])),
                    "weight": round(float(r["weight"]), 4),
                },
            })
        Path(args.out_geojson).write_text(
            json.dumps({"type": "FeatureCollection", "features": feats},
                       ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pred_dir": str(pred_dir),
        "strata_mode": strata_mode,
        "conf_edges": edges.tolist(),
        "n_samples_requested": int(args.n_samples),
        "n_samples_actual": int(len(df)),
        "min_per_stratum": int(args.min_per_stratum),
        "total_valid_pixels": int(total_valid),
        "n_tiles": len(tiles),
        "strata": [
            {"stratum_id": int(s), "stratum": stratum_label(int(s)),
             "n_pixels": int(N_h[s]), "n_sample": int(alloc[s])}
            for s in range(n_strata) if N_h[s] > 0
        ],
    }
    (out_csv.with_suffix(".sampling.json")).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"已写出 {len(df)} 个参考样本：{out_csv}")
    log(f"分层汇总：{len([s for s in range(n_strata) if N_h[s] > 0])} 层，"
        f"最少层样本 {int(alloc[alloc>0].min()) if (alloc>0).any() else 0}；"
        f"请填写 ref_alliance（名称或编码）与可选 ref_formation 后运行 assess。")
    return 0


# ==================== assess 子命令 ====================
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def normalize_label(value, name2code: dict[str, int], code_set: set[int] | None):
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and abs(value - round(value)) < 1e-6:
            return int(round(value))
        return None
    s = str(value).strip()
    if s == "" or s.lower() in ("na", "nan", "none", "unknown", "?", "待定"):
        return None
    if name2code and s in name2code:
        return int(name2code[s])
    # 允许编码写成字符串，如 "12" 或 "A12"
    try:
        code = int(float(s))
        if code_set is None or code in code_set:
            return code
    except ValueError:
        pass
    if s.upper().startswith("A") and s[1:].isdigit():
        code = int(s[1:])
        if code_set is None or code in code_set:
            return code
    return s


def compute_metrics(counts: np.ndarray, weights_conf: np.ndarray | None = None):
    """counts: (L, L) 行=map，列=reference。返回指标字典与逐类表。"""
    K = counts.shape[0]
    counts = counts.astype(np.float64)
    n = counts.sum()
    row = counts.sum(axis=1)
    col = counts.sum(axis=0)
    tp = np.diag(counts)
    precision = np.divide(tp, row, out=np.zeros_like(tp), where=row > 0)
    recall = np.divide(tp, col, out=np.zeros_like(tp), where=col > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    present = (row + col) > 0
    macro_f1 = float(f1[present].mean()) if present.any() else 0.0
    weighted_f1 = float(np.sum(f1 * col) / n) if n > 0 else 0.0
    balanced_acc = float(recall[col > 0].mean()) if np.any(col > 0) else 0.0
    oa = float(tp.sum() / n) if n > 0 else 0.0
    pe = float(np.sum(row * col) / (n * n)) if n > 0 else 0.0
    kappa = float((oa - pe) / (1 - pe)) if abs(1 - pe) > 1e-12 else 0.0
    return {
        "OA": oa, "MacroF1": macro_f1, "WeightedF1": weighted_f1,
        "BalancedAcc": balanced_acc, "Kappa": kappa,
        "precision": precision, "recall": recall, "f1": f1,
        "row": row, "col": col, "tp": tp,
    }


def bootstrap_ci(map_idx: np.ndarray, ref_idx: np.ndarray, L: int,
                 n_boot: int, seed: int) -> dict:
    if n_boot <= 0 or len(map_idx) == 0:
        return {}
    rng = np.random.default_rng(seed)
    n = len(map_idx)
    oas, f1s, kappas = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        conf = np.zeros((L, L), dtype=np.float64)
        np.add.at(conf, (map_idx[idx], ref_idx[idx]), 1.0)
        m = compute_metrics(conf)
        oas.append(m["OA"]); f1s.append(m["MacroF1"]); kappas.append(m["Kappa"])
    def q(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"OA_ci": q(oas), "MacroF1_ci": q(f1s), "Kappa_ci": q(kappas),
            "n_boot": int(n_boot)}


def cmd_assess(args) -> int:
    samples_csv = Path(args.samples_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(samples_csv)
    log(f"读取参考样本：{len(df)} 行，列={list(df.columns)[:12]}...")

    legend = load_legend(Path(args.legend_csv) if args.legend_csv else None,
                         Path(args.model_dir) if args.model_dir else None)
    if legend is None and args.pred_dir:
        legend = load_legend(Path(args.pred_dir) / "class_legend.csv", None)
    name2code = {}
    code2name = {}
    code2formation = {}
    if legend is not None:
        leg = legend.copy()
        leg["code"] = leg["code"].astype(int)
        name2code = {str(r["alliance"]).strip(): int(r["code"])
                     for _, r in leg.iterrows()}
        code2name = {int(r["code"]): str(r["alliance"]) for _, r in leg.iterrows()}
        if "formation_code" in leg.columns:
            code2formation = {int(r["code"]): int(r["formation_code"])
                              for _, r in leg.iterrows()}
    code_set = set(code2name.keys()) if code2name else None

    map_col = args.map_col
    ref_col = args.ref_col
    if map_col is None:
        map_col = "map_alliance_code" if "map_alliance_code" in df.columns else "map_alliance"
    if ref_col is None:
        candidates = [c for c in ("ref_alliance_code", "ref_alliance",
                                  "reference_alliance", "ref_label")
                      if c in df.columns]
        if candidates:
            # 选择实际填写了标签的列（例如只填了 ref_alliance 名称列）
            ref_col = max(candidates, key=lambda c: int(df[c].notna().sum()))
    if ref_col is None or ref_col not in df.columns:
        raise SystemExit("找不到参考标签列；请用 --ref-col 指定（如 ref_alliance）")
    if map_col not in df.columns:
        raise SystemExit(f"找不到地图标签列：{map_col}")

    df["_map"] = [normalize_label(v, name2code, code_set) for v in df[map_col]]
    df["_ref"] = [normalize_label(v, name2code, code_set) for v in df[ref_col]]
    if legend is not None:
        # 名称拼写错误或不在图例中的标签视为无效，避免 KeyError
        bad_ref = df[~df["_ref"].apply(lambda v: isinstance(v, (int, np.integer)) and int(v) in code_set)]["_ref"].dropna().unique()
        bad_map = df[~df["_map"].apply(lambda v: isinstance(v, (int, np.integer)) and int(v) in code_set)]["_map"].dropna().unique()
        if len(bad_ref):
            log(f"警告：{len(bad_ref)} 个参考标签无法映射到图例，示例：{list(bad_ref)[:5]}")
        if len(bad_map):
            log(f"警告：{len(bad_map)} 个地图标签无法映射到图例，示例：{list(bad_map)[:5]}")
        df.loc[~df["_ref"].apply(lambda v: isinstance(v, (int, np.integer)) and int(v) in code_set), "_ref"] = None
        df.loc[~df["_map"].apply(lambda v: isinstance(v, (int, np.integer)) and int(v) in code_set), "_map"] = None
    before = len(df)
    df = df[df["_map"].notna() & df["_ref"].notna()].copy()
    log(f"有效参考样本：{len(df)}/{before}（剔除参考标签为空/unknown/无法映射的行）")
    if df.empty:
        raise SystemExit("没有有效参考样本")
    if legend is not None:
        df["_map"] = df["_map"].astype(int)
        df["_ref"] = df["_ref"].astype(int)

    # 标签集合：优先 legend 全量，其次两列并集
    if legend is not None:
        labels = sorted(code2name.keys())
    else:
        labels = sorted(set(df["_map"]) | set(df["_ref"]), key=lambda x: str(x))
    L = len(labels)
    code2idx = {lab: i for i, lab in enumerate(labels)}
    map_idx = np.asarray([code2idx[v] for v in df["_map"]], dtype=np.int64)
    ref_idx = np.asarray([code2idx[v] for v in df["_ref"]], dtype=np.int64)
    label_names = [code2name.get(lab, str(lab)) for lab in labels]

    # 抽样权重
    if args.weights == "none":
        w = np.ones(len(df), dtype=np.float64)
        weight_note = "weights=none（仅样本混淆矩阵，不做面积外推）"
    elif "weight" in df.columns and df["weight"].notna().any():
        w = df["weight"].astype(float).to_numpy().copy()
        w[~np.isfinite(w) | (w <= 0)] = 1.0
        weight_note = "使用样本表 weight 列（分层抽样 N_h/n_h）"
    elif {"stratum_n_pixels", "stratum_n_sample"}.issubset(df.columns):
        w = (df["stratum_n_pixels"].astype(float) /
             df["stratum_n_sample"].astype(float)).to_numpy()
        weight_note = "由 stratum_n_pixels/stratum_n_sample 计算 weight"
    elif args.total_pixels:
        w = np.full(len(df), float(args.total_pixels) / len(df))
        weight_note = f"简单随机抽样近似，weight = total_pixels/n = {w[0]:.2f}"
    else:
        w = np.ones(len(df), dtype=np.float64)
        weight_note = "无抽样权重，weight=1（面积估计仅等价于样本计数）"
    log(weight_note + f"；weight 总和={w.sum():,.0f}")

    conf_counts = np.zeros((L, L), dtype=np.float64)
    np.add.at(conf_counts, (map_idx, ref_idx), 1.0)
    conf_weight = np.zeros((L, L), dtype=np.float64)
    np.add.at(conf_weight, (map_idx, ref_idx), w)
    m = compute_metrics(conf_counts)
    mw = compute_metrics(conf_weight)

    correct = (map_idx == ref_idx)
    n = len(df)
    oa_ci = wilson_ci(int(correct.sum()), n)
    boot = bootstrap_ci(map_idx, ref_idx, L, args.bootstrap, args.seed)

    # 逐类表（含全部 legend 类，无样本的支持为 0）
    per_class_rows = []
    for i, lab in enumerate(labels):
        per_class_rows.append({
            "code": lab,
            "alliance": label_names[i],
            "map_pixels": float(m["row"][i]),
            "ref_support": float(m["col"][i]),
            "correct": float(m["tp"][i]),
            "user_accuracy": float(m["precision"][i]),
            "producer_accuracy": float(m["recall"][i]),
            "f1": float(m["f1"][i]),
            "weighted_map_area": float(mw["row"][i]),
            "weighted_ref_area": float(mw["col"][i]),
            "weighted_user_accuracy": float(mw["precision"][i]),
            "weighted_producer_accuracy": float(mw["recall"][i]),
            "weighted_f1": float(mw["f1"][i]),
        })
    per_class_df = pd.DataFrame(per_class_rows)

    # 混淆矩阵（行=map，列=ref；仅输出有样本的行/列？为完整保存全量，文件稍大）
    conf_df = pd.DataFrame(conf_counts.astype(np.int64),
                           index=[f"{lab}|{name}" for lab, name in zip(labels, label_names)],
                           columns=[f"{lab}|{name}" for lab, name in zip(labels, label_names)])
    conf_df.index.name = "map_label"
    conf_df.to_csv(out_dir / "confusion_counts.csv", encoding="utf-8-sig")
    pd.DataFrame(conf_weight, index=conf_df.index, columns=conf_df.columns).to_csv(
        out_dir / "confusion_weighted.csv", encoding="utf-8-sig")
    per_class_df.to_csv(out_dir / "per_class_metrics.csv", index=False, encoding="utf-8-sig")

    # 逐 Formation（若参考 Formation 可推导）
    ref_formation = None
    if "ref_formation_code" in df.columns and df["ref_formation_code"].notna().any():
        ref_formation = df["ref_formation_code"]
    elif "ref_formation" in df.columns and df["ref_formation"].notna().any():
        ref_formation = df["ref_formation"]
    if ref_formation is None and code2formation:
        ref_formation = pd.Series([code2formation.get(v) for v in df["_ref"]])
        map_formation = pd.Series([code2formation.get(v) for v in df["_map"]])
    else:
        map_formation = (df["map_formation_code"] if "map_formation_code" in df.columns
                         else pd.Series([code2formation.get(v) if code2formation else None
                                         for v in df["_map"]]))
    if ref_formation is not None:
        f_rows = []
        for fval in sorted(pd.Series(ref_formation).dropna().unique(), key=lambda x: str(x)):
            mask = (pd.Series(ref_formation).astype(str) == str(fval)).to_numpy()
            if mask.sum() == 0:
                continue
            f_rows.append({
                "formation": str(fval),
                "n_reference": int(mask.sum()),
                "alliance_accuracy": float(correct[mask].mean()),
                "weighted_alliance_accuracy": float(
                    (w[mask] * correct[mask]).sum() / w[mask].sum()),
                "mean_confidence": float(df.loc[mask, "confidence"].mean())
                if "confidence" in df.columns else np.nan,
            })
        pd.DataFrame(f_rows).to_csv(out_dir / "per_formation_metrics.csv",
                                    index=False, encoding="utf-8-sig")

    # 置信度阈值下的覆盖率-准确率
    threshold_rows = []
    if "confidence" in df.columns and df["confidence"].notna().any():
        conf = df["confidence"].astype(float).to_numpy()
        for t in args.thresholds:
            mask = np.isfinite(conf) & (conf >= t)
            k = int((mask & correct).sum())
            threshold_rows.append({
                "confidence_threshold": float(t),
                "n_kept": int(mask.sum()),
                "coverage_sample": float(mask.sum() / n),
                "coverage_weighted": float(w[mask].sum() / w.sum()) if w.sum() > 0 else 0.0,
                "accuracy_sample": float(k / mask.sum()) if mask.sum() else np.nan,
                "accuracy_weighted": float((w[mask & correct].sum() / w[mask].sum())
                                           if mask.sum() else np.nan),
            })
        pd.DataFrame(threshold_rows).to_csv(
            out_dir / "confidence_threshold_metrics.csv", index=False, encoding="utf-8-sig")

    # 面积估计（基于抽样权重；pixel 或 km²）
    area_factor = float(args.pixel_area_km2) if args.pixel_area_km2 else 1.0
    area_unit = "km2" if args.pixel_area_km2 else "equivalent_pixels"
    area_rows = []
    total_w = float(w.sum())
    for i, lab in enumerate(labels):
        map_a = float(mw["row"][i]) * area_factor
        ref_a = float(mw["col"][i]) * area_factor
        area_rows.append({
            "code": lab, "alliance": label_names[i],
            "map_area_est": map_a, "ref_area_est": ref_a,
            "diff_ref_minus_map": ref_a - map_a,
            "pct_diff_vs_map": (ref_a - map_a) / map_a * 100 if map_a > 0 else np.nan,
        })
    pd.DataFrame(area_rows).to_csv(out_dir / "area_estimates.csv",
                                   index=False, encoding="utf-8-sig")

    summary = {
        "samples_csv": str(samples_csv),
        "n_valid": int(n),
        "n_classes_evaluated": int(L),
        "n_classes_present": int(((m["row"] + m["col"]) > 0).sum()),
        "weight_note": weight_note,
        "OA": m["OA"],
        "OA_wilson_ci": list(oa_ci),
        "MacroF1": m["MacroF1"],
        "WeightedF1": m["WeightedF1"],
        "BalancedAcc": m["BalancedAcc"],
        "Kappa": m["Kappa"],
        "bootstrap": boot,
        "weighted_OA": mw["OA"],
        "weighted_MacroF1": mw["MacroF1"],
        "weighted_WeightedF1": mw["WeightedF1"],
        "weighted_BalancedAcc": mw["BalancedAcc"],
        "weighted_Kappa": mw["Kappa"],
        "area_unit": area_unit,
        "weight_sum": total_w,
        "confidence_thresholds": threshold_rows,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "interpretation_note": (
            "OA/MacroF1 等为参考样本上的估计；加权列（weighted_*）按分层抽样权重 N_h/n_h "
            "外推到地图总体，适用于随机分层抽样设计的成图精度估计；"
            "非随机参考样本请只解读未加权样本混淆矩阵。"),
    }
    (out_dir / "accuracy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{
        "n_valid": n, "OA": m["OA"], "OA_ci_low": oa_ci[0], "OA_ci_high": oa_ci[1],
        "MacroF1": m["MacroF1"], "WeightedF1": m["WeightedF1"],
        "BalancedAcc": m["BalancedAcc"], "Kappa": m["Kappa"],
        "weighted_OA": mw["OA"], "weighted_MacroF1": mw["MacroF1"],
        "weighted_WeightedF1": mw["WeightedF1"], "weighted_BalancedAcc": mw["BalancedAcc"],
        "weighted_Kappa": mw["Kappa"],
    }]).to_csv(out_dir / "accuracy_summary.csv", index=False, encoding="utf-8-sig")

    log(f"评估完成：n={n}，OA={m['OA']:.4f}（95% CI {oa_ci[0]:.4f}–{oa_ci[1]:.4f}），"
        f"Macro-F1={m['MacroF1']:.4f}，Weighted-F1={m['WeightedF1']:.4f}，"
        f"Kappa={m['Kappa']:.4f}；加权 OA={mw['OA']:.4f}")
    log(f"输出目录：{out_dir}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="预测栅格参考样本抽样与精度评估")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sample", help="按 Formation×置信度分层随机抽样生成参考样本")
    p.add_argument("--pred-dir", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--out-geojson", type=Path, default=None)
    p.add_argument("--model-dir", type=Path, default=None,
                   help="可选：从模型 metadata 构建类别图例")
    p.add_argument("--legend-csv", type=Path, default=None,
                   help="可选：class_legend.csv 路径")
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--min-per-stratum", type=int, default=10)
    p.add_argument("--strata", choices=["formation_conf", "formation", "alliance"],
                   default="formation_conf")
    p.add_argument("--conf-edges", default="0,0.3,0.5,0.8,1.0001")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("assess", help="读取填好参考标签的样本 CSV，计算成图精度指标")
    p.add_argument("--samples-csv", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--pred-dir", type=Path, default=None,
                   help="可选：自动读取其中的 class_legend.csv")
    p.add_argument("--legend-csv", type=Path, default=None)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--map-col", default=None)
    p.add_argument("--ref-col", default=None)
    p.add_argument("--weights", choices=["auto", "none"], default="auto")
    p.add_argument("--total-pixels", type=int, default=None,
                   help="无 weight 列且为简单随机样本时，用于把样本数放大到总体")
    p.add_argument("--pixel-area-km2", type=float, default=None,
                   help="每个像元的面积（km²）；给定时面积表单位为 km²")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--thresholds", type=float, nargs="+",
                   default=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    p.set_defaults(func=cmd_assess)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))
