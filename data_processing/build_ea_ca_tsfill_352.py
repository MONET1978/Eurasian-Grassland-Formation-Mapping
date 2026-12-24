#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 EA_CA_traindata_deleted1217_tsfill.csv（315 基座 + 5 质控列）扩展到 352 维特征表。

前置步骤：
  1. 把 traindata/EA_CA_traindata_deleted1217_tsfill_gee_upload.csv 上传到 GEE
     table 资产，上传时指定 xColumn=X、yColumn=Y；
  2. 在 GEEcode/EA_CA_352Features.js 填写 POINTS_ASSET 并运行，提交 10 个导出任务；
  3. 将下载的 EACA352_b00.csv ... EACA352_b09.csv 放到
     traindata/GEEdownload/EA_CA_features_352/。

合并规则：
  - 基座 315 维保留 tsfill 表原值（不覆盖已做时序补缺的列）；
  - 增强 37 维（2023 物候 / 2023 生长季光谱指数 / 地形修正 / 2023 气候派生 /
    2019–2023 多年稳定性）取本次 GEE 导出；
  - 主表严格输出 352 维特征（列序对齐 traindata/EA352_traindata_1215.csv）
    + 6 个样点标识列；
  - 5 个补缺质控列单独输出 *_qc.csv，避免被训练入口自动识别成特征。

用法：
    python3 data_processing/build_ea_ca_tsfill_352.py
    python3 data_processing/build_ea_ca_tsfill_352.py --gee-dir /path/to/shards
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TSFILL = ROOT / "traindata" / "EA_CA_traindata_deleted1217_tsfill.csv"
DEFAULT_RAW = ROOT / "traindata" / "EA_CA_traindata_deleted1217.csv"
DEFAULT_REFERENCE = ROOT / "traindata" / "EA352_traindata_1215.csv"
DEFAULT_GEE_DIR = ROOT / "traindata" / "GEEdownload" / "EA_CA_features_352"
DEFAULT_OUT = ROOT / "traindata" / "EA_CA_traindata_deleted1217_tsfill_352.csv"
DEFAULT_QC_OUT = ROOT / "traindata" / "EA_CA_traindata_deleted1217_tsfill_352_qc.csv"
DEFAULT_REPORT = ROOT / "traindata" / "EA_CA_traindata_deleted1217_tsfill_352_report.json"

DEFAULT_META = ["Index", "Alliance", "X", "Y", "num", "Formation"]
REF_META = {
    "Index", "Alliance", "Formation", "num", "X", "Y", "x", "y", "lon", "lat",
    "longitude", "latitude", "system:index", ".geo", "FormationCode", "Group",
    "GroupCode", "SubFormation", "SubtypeCode", "Region", "CoordFlag", "Included",
    "LabelN", "NRows", "PixelRows",
}
QC_COLS = ["isna_LAI", "isna_FPAR", "isna_GPP", "n_missing_feature", "n_imputed_feature"]
MISSING_TOKENS = {"", "nan", "NaN", "NAN", "null", "NULL", "None"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace(list(MISSING_TOKENS), np.nan), errors="coerce")


def norm_index(series: pd.Series) -> pd.Series:
    clean = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return pd.to_numeric(clean, errors="raise").astype("int64")


def parse_geo_xy(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for s in series.astype(str):
        try:
            coords = json.loads(s)["coordinates"]
            xs.append(float(coords[0]))
            ys.append(float(coords[1]))
        except Exception:
            xs.append(np.nan)
            ys.append(np.nan)
    return np.asarray(xs), np.asarray(ys)


def coord_key(x: np.ndarray, y: np.ndarray) -> pd.Series:
    return pd.Series([f"{a:.5f},{b:.5f}" if np.isfinite(a) and np.isfinite(b) else ""
                      for a, b in zip(x, y)])


def numeric_stats(series: pd.Series) -> dict:
    x = to_num(series).astype(float)
    miss = int(x.isna().sum())
    valid = x.dropna()
    stats = {
        "n_missing": miss,
        "missing_rate": round(miss / len(x), 6) if len(x) else None,
        "p1": None, "p50": None, "p99": None,
    }
    if len(valid):
        q = valid.quantile([0.01, 0.5, 0.99]).to_list()
        stats.update({"p1": float(q[0]), "p50": float(q[1]), "p99": float(q[2])})
    return stats


def compare_numeric(a: pd.Series, b: pd.Series, mask: np.ndarray | None = None,
                    rtol: float = 1e-6, atol: float = 1e-6) -> dict:
    x = to_num(a).to_numpy(dtype=float)
    y = to_num(b).to_numpy(dtype=float)
    common = np.isfinite(x) & np.isfinite(y)
    if mask is not None:
        common &= mask
    n = int(common.sum())
    if n == 0:
        return {"n_compare": 0, "n_close": 0, "n_diff": 0, "max_abs_diff": None,
                "close_rate": None}
    diff = np.abs(x[common] - y[common])
    close = np.isclose(x[common], y[common], rtol=rtol, atol=atol)
    return {
        "n_compare": n,
        "n_close": int(close.sum()),
        "n_diff": int((~close).sum()),
        "max_abs_diff": float(diff.max()),
        "close_rate": float(close.mean()),
    }


def read_csv_str(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False,
                       encoding="utf-8-sig", low_memory=False, **kwargs)


def load_gee_shards(gee_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    files = sorted(Path(p) for p in glob.glob(str(gee_dir / "*.csv")))
    files = [p for p in files if not p.name.startswith(".")]
    if not files:
        raise SystemExit(
            f"未找到 GEE 导出分片：{gee_dir}/*.csv\n"
            "请先运行 GEEcode/EA_CA_352Features.js（导出目录 EA_CA_features_352），"
            "把 EACA352_b00.csv ... EACA352_b09.csv 放到该目录后再执行本脚本。"
        )
    parts, heads = [], None
    meta = []
    for p in files:
        df = read_csv_str(p)
        cols = tuple(df.columns)
        if heads is None:
            heads = cols
        elif cols != heads:
            raise SystemExit(f"GEE 分片表头不一致：{p.name} 与 {files[0].name}")
        parts.append(df)
        meta.append({"file": p.name, "rows": int(len(df)), "sha256": sha256(p)})
    out = pd.concat(parts, ignore_index=True)
    print(f"[load] GEE 分片 {len(files)} 个 -> {len(out)} 行 x {len(out.columns)} 列")
    return out, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="合并 GEE 导出与 EA_CA tsfill 基座表，生成 352 维特征表")
    ap.add_argument("--tsfill", type=Path, default=DEFAULT_TSFILL)
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW,
                    help="未补缺的 EA_CA_traindata_deleted1217.csv，用于核对 GEE 基座列")
    ap.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    ap.add_argument("--gee-dir", type=Path, default=DEFAULT_GEE_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--qc-out", type=Path, default=DEFAULT_QC_OUT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--skip-validation", action="store_true",
                    help="跳过与 raw/EA352 的交叉校验（仅做结构校验与合并）")
    args = ap.parse_args()

    tsfill_path = args.tsfill.resolve()
    ref_path = args.reference.resolve()
    gee_dir = args.gee_dir.resolve()
    if not tsfill_path.is_file():
        raise SystemExit(f"缺少 tsfill 表：{tsfill_path}")
    if not ref_path.is_file():
        raise SystemExit(f"缺少参考表：{ref_path}")

    # ---------- 1) 特征 schema：315 基座 + 37 增强 = 352 ----------
    ref_header = pd.read_csv(ref_path, nrows=0, encoding="utf-8-sig").columns.tolist()
    f352 = [c for c in ref_header if c not in REF_META]
    if len(f352) != 352:
        raise SystemExit(f"参考表特征数应为 352，实际 {len(f352)}（检查 REF_META 是否完整）")

    tsfill_cols = pd.read_csv(tsfill_path, nrows=0, encoding="utf-8-sig").columns.tolist()
    missing_meta = [c for c in DEFAULT_META if c not in tsfill_cols]
    missing_qc = [c for c in QC_COLS if c not in tsfill_cols]
    if missing_meta or missing_qc:
        raise SystemExit(f"tsfill 表缺少列：meta={missing_meta}, qc={missing_qc}")
    base_features = [c for c in tsfill_cols if c not in set(DEFAULT_META) | set(QC_COLS)]
    enhanced = [c for c in f352 if c not in set(base_features)]
    if len(base_features) != 315:
        raise SystemExit(f"tsfill 基座特征数应为 315，实际 {len(base_features)}")
    if len(enhanced) != 37:
        raise SystemExit(f"增强特征数应为 37，实际 {len(enhanced)}：{enhanced}")
    unknown_base = [c for c in base_features if c not in set(f352)]
    if unknown_base:
        raise SystemExit(f"tsfill 中存在不在 352 白名单内的基座列：{unknown_base}")
    print(f"[schema] 352 特征 = {len(base_features)} 基座 + {len(enhanced)} 增强")

    # ---------- 2) 读入 tsfill 与 GEE 分片 ----------
    tsfill = read_csv_str(tsfill_path)
    tsfill["_idx"] = norm_index(tsfill["Index"])
    if not tsfill["_idx"].is_unique:
        dup = tsfill.loc[tsfill["_idx"].duplicated(), "Index"].head().tolist()
        raise SystemExit(f"tsfill 表 Index 不唯一：{dup}")

    gee, shard_meta = load_gee_shards(gee_dir)
    dup_cols = pd.Index(gee.columns)[pd.Index(gee.columns).duplicated()].tolist()
    if dup_cols:
        raise SystemExit(f"GEE 导出存在重复列名：{dup_cols}")
    if "Index" not in gee.columns:
        raise SystemExit("GEE 导出缺少 Index 列，无法回填；请确认导出的属性列已带入")
    missing_enh = [c for c in enhanced if c not in gee.columns]
    if missing_enh:
        raise SystemExit(f"GEE 导出缺少 {len(missing_enh)} 个增强波段：{missing_enh}")
    gee["_idx"] = norm_index(gee["Index"])
    if not gee["_idx"].is_unique:
        dup = gee.loc[gee["_idx"].duplicated(), "Index"].head().tolist()
        raise SystemExit(f"GEE 导出 Index 重复（可能存在重复下载的分片）：{dup}")

    set_ts = set(tsfill["_idx"])
    set_gee = set(gee["_idx"])
    missing_in_gee = sorted(set_ts - set_gee)
    extra_in_gee = sorted(set_gee - set_ts)
    if missing_in_gee or extra_in_gee:
        raise SystemExit(
            f"Index 对齐失败：tsfill 有而 GEE 缺 {len(missing_in_gee)} 个"
            f"（示例 {missing_in_gee[:10]}）；GEE 多出 {len(extra_in_gee)} 个"
            f"（示例 {extra_in_gee[:10]}）"
        )
    print(f"[align] Index 完美对齐：{len(tsfill)} 行")

    # ---------- 3) 坐标核对（GEE .geo vs tsfill X/Y） ----------
    coord_check = {"checked": False}
    if ".geo" in gee.columns:
        gx, gy = parse_geo_xy(gee[".geo"])
        gxy = pd.DataFrame({"_idx": gee["_idx"], "gx": gx, "gy": gy})
        chk = tsfill[["_idx", "X", "Y"]].merge(gxy, on="_idx", how="left", validate="one_to_one")
        tx = to_num(chk["X"]).to_numpy(dtype=float)
        ty = to_num(chk["Y"]).to_numpy(dtype=float)
        dx = np.abs(chk["gx"].to_numpy(dtype=float) - tx)
        dy = np.abs(chk["gy"].to_numpy(dtype=float) - ty)
        max_d = float(np.nanmax(np.maximum(dx, dy)))
        coord_check = {"checked": True, "max_abs_diff_deg": max_d,
                       "n_gt_1e-4": int((np.maximum(dx, dy) > 1e-4).sum())}
        if max_d > 1e-4:
            print(f"[warn] GEE 坐标与 tsfill X/Y 最大偏差 {max_d:.6f}°：请确认上传表对应关系")
        else:
            print(f"[check] 坐标一致，最大偏差 {max_d:.2e}°")

    # ---------- 4) 回填增强 37 维 ----------
    gee_aligned = gee.set_index("_idx").reindex(tsfill["_idx"])
    if gee_aligned["Index"].isna().any():
        raise SystemExit("回填后仍存在未匹配的 GEE 行，终止")

    out = pd.DataFrame(index=tsfill.index)
    for c in DEFAULT_META:
        out[c] = tsfill[c]
    for c in f352:
        out[c] = tsfill[c] if c in set(base_features) else gee_aligned[c].to_numpy()
    if len(out.columns) != len(DEFAULT_META) + 352:
        raise SystemExit(f"输出列数异常：{len(out.columns)}")

    # ---------- 5) 交叉校验 ----------
    warnings: list[str] = []
    checks: dict = {}

    # 5.1 增强特征缺失率与分布（对照 EA352）
    ref = read_csv_str(ref_path)
    enh_missing = []
    for c in enhanced:
        ca_stats = numeric_stats(out[c])
        ref_stats = numeric_stats(ref[c])
        row = {"feature": c, **{f"ca_{k}": v for k, v in ca_stats.items()},
               **{f"ref_{k}": v for k, v in ref_stats.items()}}
        enh_missing.append(row)
    checks["enhanced_stats"] = enh_missing
    ca_rates = {r["feature"]: r["ca_missing_rate"] for r in enh_missing}
    ref_rates = {r["feature"]: r["ref_missing_rate"] for r in enh_missing}
    big_gap = [(c, ca_rates[c], ref_rates[c]) for c in enhanced
               if ca_rates[c] is not None and ref_rates[c] is not None
               and abs(ca_rates[c] - ref_rates[c]) > 0.05]
    if big_gap:
        warnings.append(f"以下增强特征缺失率与 EA352 相差 >5 个百分点：{big_gap}")
    print("[check] 增强特征缺失率对照完成（详见报告）")

    if not args.skip_validation:
        # 5.2 与 EA352 重叠坐标（15,792 行）的增强特征逐列核对
        rx, ry = parse_geo_xy(ref[".geo"])
        ref_key = pd.DataFrame({".geo": ref[".geo"], "key": coord_key(rx, ry)})
        ref_dup = ref_key.assign(**{c: ref[c] for c in enhanced})
        nun = ref_dup.groupby("key")[enhanced].nunique(dropna=False)
        conflict = int((nun > 1).any(axis=1).sum())
        if conflict:
            warnings.append(f"EA352 中存在 {conflict} 个坐标键的增强特征不一致，核对时按首行取值")
        ref_unique = ref_dup.drop_duplicates("key").set_index("key")[enhanced]

        tx = to_num(tsfill["X"]).to_numpy(dtype=float)
        ty = to_num(tsfill["Y"]).to_numpy(dtype=float)
        tkey = coord_key(tx, ty)
        matched = tkey.isin(ref_unique.index).to_numpy()
        ref_m = ref_unique.reindex(tkey[matched])
        enh_cmp = []
        for c in enhanced:
            res = compare_numeric(out.loc[matched, c], ref_m[c])
            enh_cmp.append({"feature": c, **res})
        checks["enhanced_vs_ea352_matched"] = {
            "n_matched_rows": int(matched.sum()),
            "per_feature": enh_cmp,
            "worst_close_rate": min(
                (r["close_rate"] for r in enh_cmp if r["close_rate"] is not None),
                default=None),
        }
        low = [r for r in enh_cmp if r["close_rate"] is not None and r["close_rate"] < 0.999]
        if low:
            warnings.append(
                "以下增强特征与 EA352 重叠样点的一致率 <99.9%：" +
                "; ".join(f"{r['feature']} {r['close_rate']:.4f} (max {r['max_abs_diff']:.4g})"
                          for r in low[:10]))
        print(f"[check] 与 EA352 重叠样点 {int(matched.sum())} 行，增强特征一致性已写入报告")

        # 5.3 基座 315 维与未补缺 raw 表核对（验证 GEE 侧数据版本一致）
        raw_path = args.raw.resolve()
        if raw_path.is_file():
            raw_header = pd.read_csv(raw_path, nrows=0, encoding="utf-8-sig").columns.tolist()
            if all(c in raw_header for c in base_features):
                raw = read_csv_str(raw_path, usecols=["Index"] + base_features)
                raw["_idx"] = norm_index(raw["Index"])
                raw_al = raw.set_index("_idx").reindex(tsfill["_idx"])
                base_cmp = []
                n_diff_total = 0
                for c in base_features:
                    res = compare_numeric(gee_aligned[c], raw_al[c])
                    if res["n_diff"]:
                        n_diff_total += res["n_diff"]
                        if len(base_cmp) < 20:
                            base_cmp.append({"feature": c, **res})
                checks["base_vs_raw"] = {
                    "n_features_checked": len(base_features),
                    "n_diff_cells_total": n_diff_total,
                    "mismatch_examples": base_cmp,
                }
                if n_diff_total:
                    warnings.append(f"GEE 基座列与 raw 表有 {n_diff_total} 个单元格不一致，详见报告")
                print(f"[check] GEE 基座列 vs 未补缺 raw：差异单元格 {n_diff_total}")
            else:
                warnings.append("raw 表缺少部分基座列，跳过基座核对")
        else:
            warnings.append(f"未找到 raw 表 {raw_path}，跳过基座核对")

    # ---------- 6) 输出主表 + 质控副表 + 报告 ----------
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    qc_out = tsfill[["Index"] + QC_COLS].copy()
    qc_out.to_csv(args.qc_out, index=False, encoding="utf-8-sig")
    print(f"[write] {args.out} ({len(out)} 行 x {len(out.columns)} 列)")
    print(f"[write] {args.qc_out} ({len(qc_out)} 行)")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "tsfill": {"path": str(tsfill_path), "rows": int(len(tsfill)), "sha256": sha256(tsfill_path)},
            "reference": {"path": str(ref_path), "rows": int(len(ref)), "sha256": sha256(ref_path)},
            "gee_shards": shard_meta,
        },
        "schema": {
            "n_features": 352,
            "n_base": len(base_features),
            "n_enhanced": len(enhanced),
            "meta_columns": DEFAULT_META,
            "qc_sidecar_columns": QC_COLS,
            "feature_order_source": ref_path.name,
        },
        "rows": {
            "tsfill": int(len(tsfill)),
            "gee_export": int(len(gee)),
            "merged": int(len(out)),
        },
        "checks": {
            "index_match": True,
            "coord": coord_check,
            **checks,
            "warnings": warnings,
        },
        "outputs": {
            "main": {"path": str(args.out), "rows": int(len(out)), "cols": int(len(out.columns)),
                     "sha256": sha256(args.out)},
            "qc_sidecar": {"path": str(args.qc_out), "rows": int(len(qc_out)),
                           "cols": int(len(qc_out.columns)), "sha256": sha256(args.qc_out)},
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                           encoding="utf-8")
    print(f"[write] {args.report}")
    if warnings:
        print("[warn] " + "\n[warn] ".join(warnings))
    else:
        print("[done] 校验通过，无警告")


if __name__ == "__main__":
    main()
