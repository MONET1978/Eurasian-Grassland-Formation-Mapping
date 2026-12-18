"""汇总各数据集的配对精度、空间块区间、覆盖情况与按来源分组精度。

迁移自 Eurasia_SamplesData/1217_分区训练实验/scripts/summarize.py。
原版还包含“从主工作区 results 复制历史运行配置与指标”的功能，由于历史快照
已随迁移包提供（historical/historical_metrics.csv），这里只保留本轮汇总部分。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[3] / "results" / "1217_regional_partition"
TABLES = Path(__file__).resolve().parents[3] / "traindata" / "regional" / "tables"
CASES = ["merged315_block", "merged315_east_holdout", "ea352_block", "qtp315_block"]


def main():
    results, supports, ci, subgroup = [], [], [], []
    for tag in ("pilot", "mps"):
        for case in CASES:
            folder = RESULTS / (tag + "_" + case)
            if not (folder / "paired_block_bootstrap.csv").exists():
                continue
            device = "cpu" if tag == "pilot" else "mps"
            results.append(pd.read_csv(folder / "metrics.csv").assign(case=case, device=device))
            b = pd.read_csv(folder / "paired_block_bootstrap.csv")
            ci.append(b.assign(case=case, device=device))
            p = pd.read_csv(folder / "predictions.csv")
            for source, g in p.groupby("source"):
                for kind, t in [("all_test", g), ("common_global_train_classes", g[g.class_supported])]:
                    if not len(t):
                        continue
                    subgroup.append({"case": case, "device": device, "source": source,
                                     "subset": kind, "n": len(t),
                                     "unified_alliance_OA": t.num.eq(t.unified_num).mean(),
                                     "regional_alliance_OA": t.num.eq(t.regional_num).mean()})
            cfg = json.loads((folder / "config.json").read_text())
            tr = pd.read_csv(TABLES / (case + "_assignments.csv"),
                             usecols=["split", "num", "zone", "class_supported"])
            supports.append({"case": case, "device": device,
                             "train_retained": cfg["train_retained"],
                             "training_classes": tr.loc[tr.split.eq("train") & tr.class_supported,
                                                        "num"].nunique(),
                             "val_retained": cfg["val_retained"], "test_all": len(p),
                             "test_common": p.class_supported.sum(),
                             "fallback": p.route.ne("regional").sum(),
                             "train_sites_classes_under10": int(
                                 (tr.split.eq("train") & ~tr.class_supported).sum())})
    pd.concat(results, ignore_index=True).to_csv(RESULTS / "paired_metrics.csv", index=False)
    pd.concat(ci, ignore_index=True).to_csv(RESULTS / "paired_deltas.csv", index=False)
    pd.DataFrame(supports).to_csv(RESULTS / "coverage.csv", index=False)
    pd.DataFrame(subgroup).to_csv(RESULTS / "source_metrics.csv", index=False)
    print("Summarised", len(results), "paired runs into", RESULTS)


if __name__ == "__main__":
    main()
