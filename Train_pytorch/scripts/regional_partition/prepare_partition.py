"""构建配对的空间留出划分，并用外层训练记录的生态区拟合分区路由。

迁移自 Eurasia_SamplesData/1217_分区训练实验/scripts/prepare_experiment.py，
只改动输入输出路径与原始表定位方式；划分规则、缓冲距离、生态区叠置与
训练内分区拟合全部保留。

流程：
  1. 投影到 EPSG:6933，按 50 km 等积格取 col/row；
  2. 用 sha256("42:col:row") 的哈希值分配角色，目标约 70% 训练 / 10% 验证 / 20% 测试，
     同一物理格在所有数据集变体间共享角色；east_holdout 额外把 col>=224 且 row>=94
     的连续格整体设为测试区；
  3. 先剔除距测试点 <10 km 的验证点，再剔除距保留验证或测试点 <10 km 的训练点，
     这些点记为 buffer（投影距离，EPSG:6933）；
  4. 生态区先用既有逐点叠置结果，新坐标在 RESOLVE 简化面上重新相交；
  5. 仅用外层训练划分拟合 5 个分区（zone_reference.fit），未命中生态区记 -1，
     推理时回退统一模型；
  6. 训练样本数 <10 的 Alliance 标为不受支持（class_supported=False），
     统一与分区两组共用该筛选。

产物（traindata/regional/tables/）：
  *_features.csv.gz / *_features.json        逐点特征与有序特征清单
  *_assignments.csv                          逐点 split/zone/class_supported
  *_train.csv.gz                             已筛选的训练表
  *_ecoregions.csv                           生态区名 -> 分区编号
  *_excluded.csv                             隔离记录（同坐标同 num、num 父类冲突）
  inputs.json                                原始表 SHA-256 与各角色行数
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from osgeo import ogr, osr
from scipy.spatial import cKDTree

from zone_reference import fit

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA = PROJECT_ROOT / "traindata" / "regional"
TABLES = DATA / "tables"

FILES = {"merged315": "EA_CA_QTP_traindata_12_07.csv",
         "ea352": "EA352_traindata_1215.csv",
         "qtp315": "QTP_traindata1207.csv"}
# 原始表按顺序查找：主工作区 traindata 优先，其次样本工作区的 origin 目录。
RAW_CANDIDATES = {
    "merged315": [PROJECT_ROOT / "traindata" / FILES["merged315"],
                  PROJECT_ROOT.parent / "Eurasia_SamplesData" / "traindata" / "origin" / FILES["merged315"]],
    "ea352": [PROJECT_ROOT / "traindata" / FILES["ea352"],
              PROJECT_ROOT.parent / "Eurasia_SamplesData" / "traindata" / "origin" / FILES["ea352"]],
    "qtp315": [PROJECT_ROOT / "traindata" / FILES["qtp315"],
               PROJECT_ROOT.parent / "Eurasia_SamplesData" / "traindata" / "origin" / FILES["qtp315"]],
}
META = {"Index", "Alliance", "X", "Y", "num", "Formation", "system:index", ".geo", "FormationCode",
        "Group", "GroupCode", "SubFormation", "SubtypeCode", "Region", "CoordFlag", "Included",
        "LabelN", "NRows", "PixelRows"}
ogr.UseExceptions()


def raw_path(name):
    for p in RAW_CANDIDATES[name]:
        if p.is_file():
            return p
    raise FileNotFoundError("缺少原始表，已尝试：" + "; ".join(str(p) for p in RAW_CANDIDATES[name]))


def sha(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def project(d):
    a, b = osr.SpatialReference(), osr.SpatialReference()
    for ref, code in [(a, 4326), (b, 6933)]:
        ref.ImportFromEPSG(code)
        ref.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return np.asarray(osr.CoordinateTransformation(a, b).TransformPoints(d[["X", "Y"]].to_numpy()))[:, :2]


def ecology(d):
    known = pd.read_csv(DATA / "eco_five_site_assignment.csv", usecols=["X", "Y", "eco"])
    names = d[["X", "Y"]].merge(known, on=["X", "Y"], how="left", validate="many_to_one").eco.fillna("").to_numpy()
    how = np.where(names != "", "existing_point_overlay", "unmatched").astype(object)
    ds = ogr.Open(str(DATA / "map_data.gpkg"))
    polygons = ds.GetLayerByName("biomes")
    biome = {}
    candidates = np.flatnonzero(names == "")
    xy = d[["X", "Y"]].to_numpy()
    hits = {i: [] for i in candidates}
    for f in polygons:
        name = f["ecoregion"]
        biome[name] = f["biome"]
        geom = f.GetGeometryRef()
        if not geom.IsValid():
            geom = geom.MakeValid()
        xa, xb, ya, yb = geom.GetEnvelope()
        near = candidates[(xy[candidates, 0] >= xa) & (xy[candidates, 0] <= xb) &
                          (xy[candidates, 1] >= ya) & (xy[candidates, 1] <= yb)]
        if not len(near):
            continue
        prepared = geom.CreatePreparedGeometry()
        for i in near:
            pt = ogr.Geometry(ogr.wkbPoint)
            pt.AddPoint_2D(*xy[i])
            if prepared.Intersects(pt):
                hits[i].append(name)
    for i, hits_i in hits.items():
        distinct = set(hits_i)
        if len(distinct) == 1:
            names[i] = next(iter(distinct))
            how[i] = "simplified_polygon_overlay"
        elif len(distinct) > 1:
            how[i] = "ambiguous_polygon_overlay"
    return names, pd.Series(names).map(biome).fillna("Unassigned"), how


def split(d, protocol):
    # 用物理格哈希分配角色，使同一格在不同数据集变体间保持一致。
    blocks = d[["col", "row"]].drop_duplicates()
    fraction = np.array([int.from_bytes(hashlib.sha256(f"42:{x}:{y}".encode()).digest()[:8], "big") / 2**64
                         for x, y in blocks.itertuples(index=False, name=None)])
    blocks["split"] = np.select([fraction < .2, fraction < .3], ["test", "val"], default="train")
    if protocol == "east_holdout":
        # 北部草原带地理分界线以东的整块区域留作测试。
        blocks["split"] = np.where(fraction < .14, "val", "train")
        blocks.loc[(blocks.col >= 224) & (blocks.row >= 94), "split"] = "test"
    roles = blocks.set_index(["col", "row"]).split.reindex(
        pd.MultiIndex.from_frame(d[["col", "row"]])).to_numpy(dtype=object, copy=True)
    xy = d[["east", "north"]].to_numpy()
    for role, reference in [("val", ["test"]), ("train", ["test", "val"])]:
        i = np.flatnonzero(roles == role)
        r = np.isin(roles, reference)
        if r.any():
            dist = cKDTree(xy[r]).query(xy[i])[0]
            roles[i[dist < 10000]] = "buffer"
    assert all((roles == r).sum() > 0 for r in ["train", "val", "test"])
    assert pd.DataFrame({"cell": list(zip(d.col, d.row)), "split": roles}).query(
        "split != 'buffer'").groupby("cell").split.nunique().max() == 1
    return roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=FILES)
    args = parser.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    qtp = pd.read_csv(raw_path("qtp315"), usecols=["Index", "X", "Y", "num", "Formation", "Alliance"])
    trace = pd.read_csv(DATA / "sample_trace.csv", usecols=["Index", "数据来源"])
    source = trace.set_index("Index")["数据来源"]
    existing = TABLES / "inputs.json"
    manifest = json.loads(existing.read_text()) if args.only and existing.exists() else {}
    for name in FILES:
        if args.only and args.only != name:
            continue
        path = raw_path(name)
        d = pd.read_csv(path, low_memory=False)
        features = [c for c in d if c not in META]
        assert len(features) == (352 if name == "ea352" else 315)
        assert all(pd.api.types.is_numeric_dtype(d[c]) for c in features)
        if ".geo" in d:
            d[["X", "Y"]] = np.asarray([json.loads(v)["coordinates"] for v in d[".geo"]])
        if name == "merged315":
            pd.testing.assert_frame_equal(
                d.set_index("Index").loc[qtp.Index, qtp.columns[1:]].reset_index(drop=True),
                qtp.drop(columns="Index"), check_dtype=False)
        assert d.Index.is_unique and d[["num", "Formation", "Alliance", "X", "Y"]].notna().all().all()
        d = d.sort_values("Index").reset_index(drop=True)
        conflict = d.groupby("num").Formation.nunique()
        conflict_ids = conflict[conflict.gt(1)].index
        conflict_rows = d[d.num.isin(conflict_ids)]
        duplicate = d.duplicated(["X", "Y", "num"], keep="first")
        assert d.groupby("num").Alliance.nunique().max() == 1
        exclusions = d.loc[duplicate | d.num.isin(conflict_ids),
                           ["Index", "X", "Y", "num", "Formation", "Alliance"]].copy()
        exclusions["reason"] = np.where(exclusions.num.isin(conflict_ids),
                                        "num_parent_conflict", "same_coordinate_same_num")
        exclusions.to_csv(TABLES / f"{name}_excluded.csv", index=False)
        d = d.loc[~(duplicate | d.num.isin(conflict_ids))].reset_index(drop=True)
        d["source"] = d.Index.map(source).map({"EA_QTP1203": "EA", "CA_FlexBeta_群系识别(3)": "CA"})
        if name == "ea352":
            d["source"] = "EA352_batch"  # 其 Index 命名空间与 1203 来源独立。
        else:
            d.loc[d.Index.isin(qtp.Index), "source"] = "QTP"
        d["source"] = d.source.fillna("unverified")
        d["eco"], d["biome"], d["overlay_method"] = ecology(d)
        d[["east", "north"]] = project(d)
        d[["col", "row"]] = np.floor(d[["east", "north"]] / 50000).astype(int)
        d["z"] = d.DSM
        d["slope"] = d.Slope
        d.to_csv(TABLES / f"{name}_features.csv.gz", index=False)
        (TABLES / f"{name}_features.json").write_text(json.dumps(features, indent=2))
        manifest[name] = {"source": str(path.resolve()), "sha256": sha(path), "rows": len(d),
                          "excluded": len(exclusions), "conflict_rows": len(conflict_rows),
                          "conflict_ids": [int(v) for v in conflict_ids], "protocols": {}}
        for protocol in (["block", "east_holdout"] if name == "merged315" else ["block"]):
            roles = split(d, protocol)
            train = d.loc[(roles == "train") & d.eco.ne("")]
            _, runs = fit(train)
            mapping = runs["地理优先"][0]
            d["zone"] = d.eco.map(mapping).fillna(-1).astype(int)
            d["split"] = roles
            counts = d.loc[roles == "train", "num"].value_counts()
            d["train_class_count"] = d.num.map(counts).fillna(0).astype(int)
            d["class_supported"] = d.train_class_count.ge(10)
            cols = ["Index", "X", "Y", "num", "Alliance", "Formation", "source", "eco",
                    "overlay_method", "col", "row", "split", "zone", "train_class_count",
                    "class_supported"]
            d[cols].to_csv(TABLES / f"{name}_{protocol}_assignments.csv", index=False)
            d.set_index("Index").loc[d.loc[(roles == "train") & d.class_supported, "Index"],
                                     ["X", "Y", "num", "Alliance", "Formation", *features,
                                      "zone", "col", "row"]].to_csv(
                TABLES / f"{name}_{protocol}_train.csv.gz")
            mapping.rename("zone").to_csv(TABLES / f"{name}_{protocol}_ecoregions.csv")
            manifest[name]["protocols"][protocol] = d.groupby("split").size().to_dict()
        print("PREPARED", name, manifest[name], flush=True)
    (TABLES / "inputs.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
