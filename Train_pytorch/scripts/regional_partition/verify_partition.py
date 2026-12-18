"""校验空间划分隔离性、稀有类筛选与配对预测的一致性。

迁移自 Eurasia_SamplesData/1217_分区训练实验/scripts/verify_experiment.py。

与业务数据相关的三处适配：
  1. 路径改为主工作区 traindata/regional/tables 与 results/1217_regional_partition；
  2. 训练表（*_train.csv.gz）不随迁移包提供，若缺失则跳过该项一致性断言；
  3. 历史运行（original_results）不在主工作区，不再逐指标比对。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RESULTS = Path(__file__).resolve().parents[3] / "results" / "1217_regional_partition"
TABLES = Path(__file__).resolve().parents[3] / "traindata" / "regional" / "tables"


def main():
    checked = []
    for a in sorted(TABLES.glob("*_assignments.csv")):
        name = a.name.removesuffix("_assignments.csv")
        dataset = name.split("_", 1)[0]
        d = pd.read_csv(a)
        assert d.Index.is_unique
        assert not d.duplicated(["X", "Y", "num"]).any()
        assert d.groupby(["X", "Y"]).split.nunique().max() == 1
        active = d[d.split.ne("buffer")]
        assert active.groupby(["col", "row"]).split.nunique().max() == 1
        train = d[d.split.eq("train")]
        cnt = train.num.value_counts()
        assert d.num.map(cnt).fillna(0).eq(d.train_class_count).all()
        assert d.class_supported.eq(d.train_class_count.ge(10)).all()
        train_table = TABLES / f"{name}_train.csv.gz"
        if train_table.is_file():
            tab = pd.read_csv(train_table, usecols=["Index", "num"])
            expected = train.loc[train.class_supported, ["Index", "num"]]
            pd.testing.assert_frame_equal(tab, expected.reset_index(drop=True))
        feat = pd.read_csv(TABLES / f"{dataset}_features.csv.gz", usecols=["Index", "east", "north"])
        coords = d[["Index", "split"]].merge(feat, validate="one_to_one")
        eff = coords[["east", "north"]].to_numpy()
        distances = {}
        for role, other in [("train", "test"), ("train", "val"), ("val", "test")]:
            near = cKDTree(eff[coords.split.eq(other)]).query(eff[coords.split.eq(role)])[0].min()
            assert near >= 10000 - 1e-6
            distances[f"{role}_to_{other}_min_projected_m"] = float(near)
        runs = []
        for tag in ("pilot", "mps"):
            run = RESULTS / f"{tag}_{name}"
            if not (run / "paired_block_bootstrap.csv").exists():
                continue
            p = pd.read_csv(run / "predictions.csv")
            test = d[d.split.eq("test")]
            assert p.Index.is_unique
            np.testing.assert_array_equal(p.Index, test.Index)
            np.testing.assert_array_equal(p.num, test.num)
            np.testing.assert_array_equal(p.class_supported, test.class_supported)
            meta = json.loads((run / "config.json").read_text())
            assert meta["device"] == ("mps" if tag == "mps" else "cpu")
            assert len(list(run.glob("*/**/model.pt"))) > 0
            assert p.loc[p.route.eq("unified_fallback"), "regional_num"].eq(
                p.loc[p.route.eq("unified_fallback"), "unified_num"]).all()
            runs.append(tag)
        checked.append({"case": name, "prediction_runs": runs, **distances})
    out = RESULTS / "verification.json"
    out.write_text(json.dumps(checked, indent=2) + "\n")
    print("Verified", len(checked), "assignment tables.")


if __name__ == "__main__":
    main()
