"""test1217 持续迭代实验驱动（夜间自动搜索）。

原则：
- 所有配置、日志、结果、模型只写入 test1217/，不修改现有脚本与 results/；
- 所有实验共享同一分层切分（seed=42，7:1:2），便于严格配对比较；
- 以生态学与植被分类体系为依据设计搜索空间：
  * 层次路由（硬路由 vs 软边缘化 P(Alliance)=Σ P(F)P(A|F)）；
  * 物候派生特征（峰值、振幅、积分、返青期）；
  * 损失/类别权重/监控指标/标签平滑/优化器/调度器；
  * 先验 logit 调整（稀有类召回与总体精度的显式权衡）；
  * 多随机种子集成提升稳定性；
  * 特征组消融（气候、地形、Sentinel-2 光谱、土壤）。
- 每轮实验后解析 metrics.json，写入 search_summary.csv，并基于结果自适应生成下一阶段配置；
- 到指定截止时间停止启动新实验，保留完整可复现配置与最佳结果。

用法：
    python test1217/overnight_search.py --dry-run
    python test1217/overnight_search.py --max-runs 1
    python test1217/overnight_search.py --cutoff "2026-12-18 07:30"
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

TEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_DIR.parent
CONFIG_DIR = TEST_DIR / "configs"
RESULT_DIR = TEST_DIR / "results"
SUMMARY_CSV = RESULT_DIR / "search_summary.csv"
DRIVER_LOG = RESULT_DIR / "overnight_driver.log"
DATA_PATH = PROJECT_ROOT / "traindata" / "EA_CA_traindata_deleted1217.csv"

META_COLUMNS = {
    "Index", "Alliance", "Formation", "num", "X", "Y", "x", "y", "lon", "lat",
    "longitude", "latitude", "system:index", ".geo", "FormationCode", "Group",
    "GroupCode", "SubFormation", "SubtypeCode", "Region", "CoordFlag", "Included",
    "LabelN", "NRows", "PixelRows",
}

SUMMARY_FIELDS = [
    "name", "status", "runtime_s", "arch", "loss", "class_weight_mode", "monitor",
    "derived_phenology", "drop_features", "seeds", "lr", "dropout", "hidden_units",
    "formation_OA", "formation_MacroF1", "hard_OA", "hard_MacroF1",
    "soft_OA", "soft_MacroF1", "soft_WeightedF1", "soft_BalancedAcc",
    "oracle_OA", "oracle_MacroF1", "tau025_OA", "tau025_MacroF1",
    "tau050_OA", "tau050_MacroF1", "tau075_OA", "tau075_MacroF1",
    "score_balanced", "score_oa_macro", "finished_at",
]

SIG_KEYS = [
    "data", "model_type", "arch", "hidden_units", "dropout", "activation", "loss",
    "alpha", "gamma", "label_smoothing", "class_weight_mode", "class_weight_cap",
    "monitor", "scheduler", "sched_on_loss", "lr_factor", "lr_patience", "epochs",
    "batch_size", "lr", "l2", "optimizer", "early_stopping_patience", "na_policy",
    "drop_features", "derived_phenology", "parent_temperature", "seeds",
    "test_size", "val_size",
]


def log(msg: str) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    with DRIVER_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_base() -> dict:
    path = CONFIG_DIR / "v01_mlp_focal_none_oa.json"
    base = json.loads(path.read_text(encoding="utf-8"))
    base.pop("name", None)
    base.pop("out_dir", None)
    base["data"] = str(DATA_PATH)
    base["epochs"] = 500
    base["bootstrap"] = 200
    base["smoke"] = False
    base["save_models"] = False
    base.setdefault("drop_features", [])
    return base


BASE = load_base()


def make_cfg(name: str, **overrides) -> dict:
    cfg = copy.deepcopy(BASE)
    cfg.update(overrides)
    cfg["name"] = name
    return cfg


def signature(cfg: dict) -> tuple:
    vals = []
    for k in SIG_KEYS:
        v = cfg.get(k, BASE.get(k))
        if isinstance(v, list):
            v = tuple(v)
        vals.append((k, v))
    return tuple(vals)


def load_columns() -> list[str]:
    df = pd.read_csv(DATA_PATH, nrows=1)
    return [c for c in df.columns if c not in META_COLUMNS]


def prefix_cols(columns: list[str], prefixes: tuple[str, ...]) -> list[str]:
    return [c for c in columns if any(c.startswith(p) for p in prefixes)]


def build_stage1(columns: list[str]) -> list[dict]:
    cfgs = [
        make_cfg("v02_cce_balanced_oa", loss="cce", class_weight_mode="balanced", monitor="oa"),
        make_cfg("v03_cce_none_oa", loss="cce", class_weight_mode="none", monitor="oa"),
        make_cfg("v04_focal_sqrt_oa", class_weight_mode="sqrt", monitor="oa"),
        make_cfg("v05_focal_capped_oa", class_weight_mode="capped", class_weight_cap=3.0, monitor="oa"),
        make_cfg("v06_focal_none_macrof1", monitor="macro_f1", sched_on_loss=True),
        make_cfg("v07_cce_none_macrof1", loss="cce", class_weight_mode="none",
                 monitor="macro_f1", sched_on_loss=True),
        make_cfg("v08_focal_none_loss", monitor="loss"),
        make_cfg("v09_focal_none_balacc", monitor="balanced_acc"),
        make_cfg("v10_cce_none_oa_ls005", loss="cce", class_weight_mode="none",
                 monitor="oa", label_smoothing=0.05),
        make_cfg("v11_cce_none_oa_ls010", loss="cce", class_weight_mode="none",
                 monitor="oa", label_smoothing=0.10),
        make_cfg("v12_focal_none_oa_lr5e4", lr=5e-4),
        make_cfg("v13_focal_none_oa_lr2e3", lr=2e-3),
        make_cfg("v14_focal_none_oa_dropout02", dropout=0.2),
        make_cfg("v15_focal_none_oa_dropout04", dropout=0.4),
        make_cfg("v16_focal_none_oa_wide512", hidden_units=[512, 256, 128, 64]),
        make_cfg("v17_focal_none_oa_narrow", hidden_units=[128, 64, 32]),
        make_cfg("v18_focal_none_oa_batch128", batch_size=128),
        make_cfg("v19_focal_none_oa_cosine", scheduler="cosine"),
        make_cfg("v20_focal_none_oa_phenology", derived_phenology=True),
        make_cfg("v21_lnmlp_focal_none_oa", arch="lnmlp", activation="silu"),
        make_cfg("v22_resmlp_focal_none_oa", arch="resmlp", activation="silu",
                 hidden_units=[256, 256, 256], dropout=0.3),
        make_cfg("v23_focal_none_oa_adamw", optimizer="adamw"),
        make_cfg("v24_flat_focal_none_oa", model_type="flat"),
        make_cfg("v25_cce_balanced_phenology", loss="cce", class_weight_mode="balanced",
                 monitor="oa", derived_phenology=True),
        make_cfg("v26_focal_gamma1_oa", gamma=1.0),
    ]
    return cfgs


def parse_metrics(name: str, cfg: dict, metrics: dict, runtime: float,
                  status: str = "ok") -> dict:
    h = metrics.get("hierarchy", {}) if isinstance(metrics, dict) else {}
    f = h.get("formation", {}) or {}
    hard = h.get("alliance_e2e", {}) or {}
    soft = h.get("alliance_soft", {}) or {}
    oracle = h.get("alliance_oracle", {}) or {}
    prior = h.get("alliance_soft_prior", {}) or {}

    def m(d: dict, key: str):
        val = d.get(key, "")
        try:
            return float(val)
        except (TypeError, ValueError):
            return ""

    soft_oa = m(soft, "OA")
    soft_f1 = m(soft, "MacroF1")
    score_balanced = (0.5 * soft_oa + 0.5 * soft_f1
                      if isinstance(soft_oa, float) and isinstance(soft_f1, float)
                      else "")
    score_oa_macro = (0.65 * soft_oa + 0.35 * soft_f1
                      if isinstance(soft_oa, float) and isinstance(soft_f1, float)
                      else "")
    row = {
        "name": name,
        "status": status,
        "runtime_s": round(float(runtime), 1),
        "arch": cfg.get("arch", ""),
        "loss": cfg.get("loss", ""),
        "class_weight_mode": cfg.get("class_weight_mode", ""),
        "monitor": cfg.get("monitor", ""),
        "derived_phenology": cfg.get("derived_phenology", False),
        "drop_features": ",".join(cfg.get("drop_features", []) or []),
        "seeds": ",".join(str(s) for s in (cfg.get("seeds") or [cfg.get("seed", 42)])),
        "lr": cfg.get("lr", ""),
        "dropout": cfg.get("dropout", ""),
        "hidden_units": str(cfg.get("hidden_units", "")),
        "formation_OA": m(f, "OA"),
        "formation_MacroF1": m(f, "MacroF1"),
        "hard_OA": m(hard, "OA"),
        "hard_MacroF1": m(hard, "MacroF1"),
        "soft_OA": soft_oa,
        "soft_MacroF1": soft_f1,
        "soft_WeightedF1": m(soft, "WeightedF1"),
        "soft_BalancedAcc": m(soft, "BalancedAcc"),
        "oracle_OA": m(oracle, "OA"),
        "oracle_MacroF1": m(oracle, "MacroF1"),
        "tau025_OA": m(prior.get("tau_0.25", {}), "OA"),
        "tau025_MacroF1": m(prior.get("tau_0.25", {}), "MacroF1"),
        "tau050_OA": m(prior.get("tau_0.50", {}), "OA"),
        "tau050_MacroF1": m(prior.get("tau_0.50", {}), "MacroF1"),
        "tau075_OA": m(prior.get("tau_0.75", {}), "OA"),
        "tau075_MacroF1": m(prior.get("tau_0.75", {}), "MacroF1"),
        "score_balanced": score_balanced,
        "score_oa_macro": score_oa_macro,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return row


def upsert_summary(row: dict) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if SUMMARY_CSV.exists():
        df = pd.read_csv(SUMMARY_CSV)
        df = df[df["name"] != row["name"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    for col in SUMMARY_FIELDS:
        if col not in df.columns:
            df[col] = ""
    df = df[SUMMARY_FIELDS]
    df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")


def ingest_existing() -> set[str]:
    done = set()
    if not RESULT_DIR.exists():
        return done
    for d in sorted(RESULT_DIR.iterdir()):
        if not d.is_dir() or "smoke" in d.name:
            continue
        metrics_path = d / "metrics.json"
        cfg_path = CONFIG_DIR / f"{d.name}.json"
        if not metrics_path.exists() or not cfg_path.exists():
            continue
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            row = parse_metrics(d.name, cfg, metrics, runtime=0.0, status="ok")
            upsert_summary(row)
            done.add(d.name)
        except Exception as exc:  # noqa: BLE001
            log(f"读取已有结果失败 {d.name}: {exc}")
    return done


def run_one(cfg: dict, timeout: int = 3600) -> dict:
    name = cfg["name"]
    cfg_path = CONFIG_DIR / f"{name}.json"
    out_dir = RESULT_DIR / name
    metrics_path = out_dir / "metrics.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            row = parse_metrics(name, cfg, metrics, runtime=0.0, status="cached")
            upsert_summary(row)
            log(f"跳过已完成: {name}")
            return row
        except Exception:  # noqa: BLE001
            pass
    started = time.time()
    log(f"启动: {name}")
    stdout_path = out_dir / "driver_stdout.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(TEST_DIR / "run_test1217.py"), "--config", str(cfg_path)]
    status = "ok"
    try:
        with stdout_path.open("w", encoding="utf-8") as out:
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=out,
                                  stderr=subprocess.STDOUT, timeout=timeout,
                                  check=False)
        if proc.returncode != 0:
            status = f"exit_{proc.returncode}"
    except subprocess.TimeoutExpired:
        status = "timeout"
    runtime = time.time() - started
    if metrics_path.exists() and status == "ok":
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = {}
    row = parse_metrics(name, cfg, metrics, runtime=runtime, status=status)
    upsert_summary(row)
    log(f"完成: {name} | status={status} | {runtime:.1f}s | "
        f"soft_OA={row['soft_OA']} soft_F1={row['soft_MacroF1']}")
    return row


def load_summary() -> pd.DataFrame:
    if not SUMMARY_CSV.exists():
        return pd.DataFrame(columns=SUMMARY_FIELDS)
    df = pd.read_csv(SUMMARY_CSV)
    return df


def top_rows(df: pd.DataFrame, key: str, n: int = 2) -> list[dict]:
    if df.empty or key not in df.columns:
        return []
    sub = df[df["status"].isin(["ok", "cached"])].copy()
    sub[key] = pd.to_numeric(sub[key], errors="coerce")
    sub = sub.dropna(subset=[key]).sort_values(key, ascending=False).head(n)
    return sub.to_dict(orient="records")


def cfg_from_row(row: dict) -> dict:
    name = row["name"]
    path = CONFIG_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return make_cfg(name)


def variant_configs(base_cfg: dict, tag: str) -> list[dict]:
    """围绕一个强配置生成单因素变体（用于第二阶段自适应搜索）。"""
    b = copy.deepcopy(base_cfg)
    b.pop("name", None)
    b.pop("out_dir", None)
    out = []

    def add(suffix: str, **kw):
        c = copy.deepcopy(b)
        c.update(kw)
        c["name"] = f"{tag}_{suffix}"
        out.append(c)

    # 损失/权重/监控
    if b.get("loss") != "cce":
        add("cce_bal_oa", loss="cce", class_weight_mode="balanced", monitor="oa")
        add("cce_none_oa", loss="cce", class_weight_mode="none", monitor="oa")
    if b.get("class_weight_mode") != "sqrt":
        add("focal_sqrt_oa", loss="focal", class_weight_mode="sqrt", monitor="oa")
    if b.get("monitor") != "macro_f1":
        add("macrof1", monitor="macro_f1", sched_on_loss=True)
    # 物候与模型结构
    add("phenology", derived_phenology=not bool(b.get("derived_phenology", False)))
    add("resmlp", arch="resmlp", activation="silu",
        hidden_units=[256, 256, 256], dropout=b.get("dropout", 0.3))
    add("lnmlp", arch="lnmlp", activation="silu",
        hidden_units=b.get("hidden_units", [256, 128, 64, 32]))
    # 优化与容量
    add("lr5e4", lr=float(b.get("lr", 1e-3)) * 0.5)
    add("lr2e3", lr=float(b.get("lr", 1e-3)) * 2.0)
    add("dropout02", dropout=0.2)
    add("dropout04", dropout=0.4)
    add("wide512", hidden_units=[512, 256, 128, 64])
    add("cosine", scheduler="cosine")
    if b.get("loss") == "cce":
        add("ls005", label_smoothing=0.05)
    return out


def feature_ablation_configs(base_cfg: dict, columns: list[str], tag: str) -> list[dict]:
    b = copy.deepcopy(base_cfg)
    b.pop("name", None)
    b.pop("out_dir", None)
    out = []
    climate = prefix_cols(columns, ("PR", "LST", "aet", "SOIL"))
    sr = prefix_cols(columns, ("SR",))
    terrain = [c for c in ("Aspect", "Slope", "DSM") if c in columns]
    groups = {
        "drop_terrain": terrain,
        "drop_climate": climate,
        "drop_sr": sr,
        "drop_soil": prefix_cols(columns, ("SOIL",)),
        "spectral_only": sorted(set(climate + terrain)),
    }
    for suffix, drops in groups.items():
        c = copy.deepcopy(b)
        c["drop_features"] = drops
        c["name"] = f"{tag}_{suffix}"
        out.append(c)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-runs", type=int, default=0, help="0 表示不限")
    p.add_argument("--cutoff", default="2026-12-18 07:30",
                   help="停止启动新实验的时间（本地时间）")
    p.add_argument("--stage1-only", action="store_true")
    args = p.parse_args(argv)

    cutoff = datetime.strptime(args.cutoff, "%Y-%m-%d %H:%M")
    columns = load_columns()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    done = ingest_existing()
    seen = set()
    for d in RESULT_DIR.iterdir():
        if d.is_dir():
            cp = CONFIG_DIR / f"{d.name}.json"
            if cp.exists():
                try:
                    seen.add(signature(json.loads(cp.read_text(encoding="utf-8"))))
                except Exception:  # noqa: BLE001
                    pass
    stage1 = build_stage1(columns)
    if args.dry_run:
        for c in stage1:
            print(c["name"])
        print("stage1 count:", len(stage1))
        return 0

    launched = 0

    def can_run() -> bool:
        if args.max_runs and launched >= args.max_runs:
            return False
        return datetime.now() < cutoff

    def submit(cfg: dict) -> bool:
        nonlocal launched
        sig = signature(cfg)
        if cfg["name"] in done or sig in seen:
            return False
        if not can_run():
            return False
        seen.add(sig)
        done.add(cfg["name"])
        run_one(cfg)
        launched += 1
        return True

    # Stage 1: 单因素/结构对照
    for cfg in stage1:
        if not submit(cfg):
            if not can_run():
                break

    if args.stage1_only:
        return 0

    # Stage 2: 基于当前 Pareto 前沿做局部搜索
    df = load_summary()
    seeds_for_search = []
    for key in ("score_balanced", "soft_MacroF1"):
        for r in top_rows(df, key, 1):
            if r["name"] not in [x["name"] for x in seeds_for_search]:
                seeds_for_search.append(r)
    for i, row in enumerate(seeds_for_search[:2]):
        base_cfg = cfg_from_row(row)
        tag = f"r{i}_{row['name'][:24]}"
        for cfg in variant_configs(base_cfg, tag):
            if not submit(cfg):
                if not can_run():
                    break
        if not can_run():
            break

    # Stage 3: 特征组消融（生态变量贡献）
    df = load_summary()
    top = top_rows(df, "score_balanced", 1)
    if top:
        base_cfg = cfg_from_row(top[0])
        for cfg in feature_ablation_configs(base_cfg, columns, "abl"):
            if not submit(cfg):
                if not can_run():
                    break
    if not can_run():
        return 0

    # Stage 4: 多种子集成（提升稳定性与精度）
    df = load_summary()
    ens_rows = []
    for key in ("score_balanced", "soft_OA"):
        for r in top_rows(df, key, 2):
            if r["name"] not in [x["name"] for x in ens_rows]:
                ens_rows.append(r)
    for i, row in enumerate(ens_rows[:3]):
        base_cfg = cfg_from_row(row)
        base_cfg.pop("name", None)
        base_cfg.pop("out_dir", None)
        base_cfg["seeds"] = [42, 43, 44]
        base_cfg["save_models"] = True
        base_cfg["name"] = f"ens3_{row['name'][:30]}"
        if not submit(base_cfg):
            if not can_run():
                break
    if not can_run():
        return 0

    # Stage 5: 若仍有时间，对最佳配置做 5 种子集成与更多局部变体
    df = load_summary()
    top = top_rows(df, "score_balanced", 1)
    if top:
        base_cfg = cfg_from_row(top[0])
        base_cfg.pop("name", None)
        base_cfg.pop("out_dir", None)
        base_cfg["seeds"] = [42, 43, 44, 45, 46]
        base_cfg["save_models"] = True
        base_cfg["name"] = f"ens5_{top[0]['name'][:30]}"
        submit(base_cfg)

    # 动态补充：围绕当前最佳继续做受控单因素变体，直到截止时间或无新配置
    extra_round = 0
    while can_run() and extra_round < 6:
        df = load_summary()
        tops = top_rows(df, "score_balanced", 3)
        new_any = False
        for row in tops:
            base_cfg = cfg_from_row(row)
            for cfg in variant_configs(base_cfg, f"x{extra_round}_{row['name'][:20]}"):
                if submit(cfg):
                    new_any = True
                    if not can_run():
                        break
            if not can_run():
                break
        if not new_any:
            break
        extra_round += 1

    log(f"驱动结束：共启动 {launched} 个新实验；汇总见 {SUMMARY_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
