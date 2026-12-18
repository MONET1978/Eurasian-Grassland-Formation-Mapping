"""用 RESOLVE 生态区把点位聚成 5 个生态分区（分区编号 0-4）。

迁移自 Eurasia_SamplesData/1217_分区训练实验/scripts/eco_five_reference.py，
只改动输入输出路径，聚类特征、候选权重、选优规则与断言全部保留：

  1. 特征分五组分别标准化并按组内维数归一：地理(east,north)、地形(z,log1p slope)、
     生物群区、Formation 比例、数据来源比例；
  2. 组内先按 50 km 格取中位数再按生态区聚合，避免采样密集区主导；
  3. 对样本量 >=5 的生态区做 Ward 层次聚类（5 类），稀有生态区按最近质心分配；
  4. 候选权重中“地理优先”方案按“最少占用 50 km 格数优先、轮廓系数次之”选优。

产物（默认写入 traindata/regional/）：
  eco_five_site_assignment.csv   逐唯一坐标的生态区与分区归属
  zone_definition/eco_five_ecoregions.csv   生态区名 -> 分区编号
  zone_definition/eco_five_candidates.csv   四个候选权重的轮廓系数与占用格数
  zone_definition/eco_five_summary.csv      分区概况
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from osgeo import ogr, osr
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist

ogr.UseExceptions()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA = PROJECT_ROOT / "traindata" / "regional"
OUT = DATA / "zone_definition"
EA_TABLE = PROJECT_ROOT / "traindata" / "EA_CA_traindata1207.csv"

# QTP 原始点位表不在主工作区内时，从样本工作区读取。仅用于补充高程/坡度中位数与原始标签。
QTP_CANDIDATES = [
    DATA / "raw" / "QTPsamples.csv",
    PROJECT_ROOT.parent / "Eurasia_SamplesData" / "Data" / "originData" / "QTPsamples.csv",
    PROJECT_ROOT.parent / "samples" / "QTPsamples.csv",
]

NAMES = [
    "戈壁–鄂尔多斯干旱草原与半荒漠",
    "哈萨克北部–西西伯利亚草原林缘",
    "天山–新疆盆地及中亚干旱区",
    "蒙古高原东部–东北草甸草原",
    "青藏高原高寒草原与草甸",
]


def resolve(paths):
    for p in paths:
        if Path(p).is_file():
            return Path(p)
    raise FileNotFoundError("缺少输入文件，已尝试：" + "; ".join(str(p) for p in paths))


def standardized(x):
    return (x - x.mean(axis=0)) / x.std(axis=0).replace(0, 1)


def read():
    db = ogr.Open(str(DATA / "map_data.gpkg"))
    layer = db.GetLayerByName("unique_locations")
    gp = pd.DataFrame([(f.GetGeometryRef().GetX(), f.GetGeometryRef().GetY(),
                        f["biome"], f["ecoregion"] or "") for f in layer],
                      columns=["X", "Y", "biome", "eco"])
    a = pd.read_csv(EA_TABLE, usecols=["Index", "X", "Y", "DSM", "Slope", "Formation", "num"])
    tr = pd.read_csv(DATA / "sample_trace.csv", usecols=["Index", "数据来源"])
    a = a.merge(tr, on="Index", validate="one_to_one").rename(columns={"DSM": "z", "Slope": "slope"})
    a["source"] = a.pop("数据来源").map({"EA_QTP1203": "EA", "CA_FlexBeta_群系识别(3)": "CA"})
    q = pd.read_csv(resolve(QTP_CANDIDATES),
                    usecols=["Wgs84X", "Wgs84Y", "dem1", "slope1", "ClassName"])
    q = q.rename(columns=dict(Wgs84X="X", Wgs84Y="Y", dem1="z", slope1="slope"))
    labels = q.groupby(["X", "Y"]).ClassName.agg(lambda s: "|".join(sorted(set(s)))).reset_index()
    q = q.groupby(["X", "Y"], as_index=False)[["z", "slope"]].median().merge(labels, validate="one_to_one")
    q["source"] = "QTP"
    d = pd.concat([a, q], ignore_index=True).merge(gp, on=["X", "Y"], validate="one_to_one")
    assert len(d) == len(gp) == 36849 and d.source.notna().all()
    a_ref, b_ref = (osr.SpatialReference() for _ in range(2))
    for s, c in [(a_ref, 4326), (b_ref, 6933)]:
        s.ImportFromEPSG(c)
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    t = osr.CoordinateTransformation(a_ref, b_ref)
    d[["east", "north"]] = np.asarray(t.TransformPoints(d[["X", "Y"]].to_numpy()))[:, :2]
    d[["col", "row"]] = np.floor(d[["east", "north"]] / 50000).astype(int)
    return d


def profile(d):
    # 生态区内先按 50 km 格取中位数，使每个格等权，削弱局部密集采样的杠杆。
    g = d.groupby(["eco", "col", "row"])[["east", "north", "z", "slope"]].median()
    g["slope"] = np.log1p(g.slope)
    stats = g.groupby("eco").median()
    stats = stats.fillna(stats.median())
    support = g.groupby("eco").size()
    cats = []
    for field in ("Formation", "source"):
        x = d.dropna(subset=[field])
        v = pd.crosstab([x.eco, x.col, x.row], x[field], normalize="index").groupby("eco").mean()
        v = v.reindex(stats.index).fillna(v.mean())
        cats.append(np.sqrt(v))
    biome = pd.get_dummies(d.drop_duplicates("eco").set_index("eco").biome).reindex(stats.index)
    return stats, support, cats, biome


def fit(d):
    observed = d[d.eco.ne("")]
    stats, support, (formation, source), biome = profile(observed)
    # 稀有生态区在拟合后用最近质心分配归属。
    eligible = support.ge(5)

    def group(df):
        return df.to_numpy() / np.sqrt(len(df.columns))

    geo = group(standardized(stats[["east", "north"]]))
    terrain = group(standardized(stats[["z", "slope"]]))
    ecology = biome.to_numpy(dtype=float) / np.sqrt(2)
    frm = formation.to_numpy() / np.sqrt(2)
    src = source.to_numpy() / np.sqrt(2)
    features = [geo, terrain, ecology, frm, src]
    candidates = {
        "地理优先": [1.8, .8, .45, .35, .10],
        "生态地理均衡": [1.4, 1.15, .55, .50, .15],
        "地形优先": [1.0, 1.55, .65, .50, .12],
        "类别优先": [1.2, 1.0, .55, 1.05, .14],
    }
    evaluation = np.column_stack([f * w for f, w in zip(features, [1.4, 1.15, .55, .50, .15])])
    runs = {}
    for name, weights in candidates.items():
        x = np.column_stack([f * w for f, w in zip(features, weights)])
        dense = x[eligible]
        lab = cut_tree(linkage(dense, "ward"), n_clusters=5).ravel()
        centers = np.stack([dense[lab == j].mean(axis=0) for j in range(5)])
        all_lab = cdist(x, centers).argmin(axis=1)
        all_lab[eligible] = lab
        zone = pd.Series(all_lab, index=stats.index)
        region = observed.eco.map(zone)
        n = region.value_counts().reindex(range(5), fill_value=0)
        occupied = observed.assign(zone=region).drop_duplicates(["zone", "col", "row"]).groupby("zone").size()
        distances = cdist(evaluation[eligible], evaluation[eligible])
        vals = []
        for i, k in enumerate(lab):
            same = lab == k
            if same.sum() == 1:
                vals.append(0)
                continue
            aa = distances[i, same].sum() / (same.sum() - 1)
            bb = min(distances[i, lab == j].mean() for j in range(5) if j != k)
            vals.append((bb - aa) / max(bb, aa))
        runs[name] = (zone, float(np.mean(vals)), int(occupied.min()))
        print("\n", name, "silhouette", round(float(np.mean(vals)), 3),
              "support", dict(n), dict(occupied))
        for j in range(5):
            g = observed[region.eq(j)]
            print(j, len(g), g[["X", "Y", "z"]].median().round(1).to_dict(),
                  g.eco.value_counts().head(4).to_dict())
    return observed, runs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = read()
    observed, runs = fit(data)
    # 空间验证优先看覆盖，覆盖相同时用轮廓系数决胜。
    selected = max(runs, key=lambda k: (runs[k][2], runs[k][1]))
    assert selected == "地理优先", "若选优结果改变，请重新核对分区命名。"
    labels = runs[selected][0]
    med = observed.assign(zone=observed.eco.map(labels)).groupby("zone")[["X", "Y", "z"]].median()
    assert med.z.idxmax() == 4 and med.X.idxmax() == 3 and med.Y.idxmax() == 1
    mapping = pd.DataFrame({"生态区": labels.index, "分区编号": labels.values,
                            "候选生态区": [NAMES[i] for i in labels]})
    mapping.to_csv(OUT / "eco_five_ecoregions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([(k, v[1], v[2], k == selected) for k, v in runs.items()],
                 columns=["方案", "轮廓系数", "最少占用50km格数", "选用"]).to_csv(
        OUT / "eco_five_candidates.csv", index=False, encoding="utf-8-sig")

    data["zone"] = data.eco.map(labels).fillna(-1).astype(int)
    rows = []
    for zone, g in data.groupby("zone"):
        a = g[g["num"].notna()]
        q = g[g.source.eq("QTP")]
        fm = a.Formation.value_counts().head(2)
        rows.append({
            "分区编号": zone, "候选生态区": NAMES[zone] if zone >= 0 else "未叠置",
            "唯一坐标数": len(g), "占用50km格数": len(g[["col", "row"]].drop_duplicates()),
            "高程中位数_m": g.z.median(), "坡度中位值": g.slope.median(),
            "EA位置数": int(g.source.eq("EA").sum()), "CA位置数": int(g.source.eq("CA").sum()),
            "QTP位置数": len(q), "EA_CA原编码Alliance数": a["num"].nunique(),
            "EA_CA前两位Formation": "；".join(f"{k} {n}" for k, n in fm.items()),
            "QTP最多原标签": q.ClassName.value_counts().index[0] if len(q) else "",
        })
    table = pd.DataFrame(rows)
    assert table["唯一坐标数"].sum() == 36849
    table.to_csv(OUT / "eco_five_summary.csv", index=False, encoding="utf-8-sig")
    data[["X", "Y", "eco", "zone", "source", "col", "row"]].to_csv(
        DATA / "eco_five_site_assignment.csv", index=False, encoding="utf-8-sig")
    print("WROTE", DATA / "eco_five_site_assignment.csv")


if __name__ == "__main__":
    sys.exit(main())
