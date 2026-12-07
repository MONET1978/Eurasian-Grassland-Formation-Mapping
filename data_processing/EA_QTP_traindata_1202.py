"""合并 GEE 12_02 批次特征，生成可训练表。

输入：traindata/GEEdownload/GEE12_02/QTP315_samples_b0*.csv（9 批，315 特征）
输出：traindata/GEEdownload/GEE12_02/EA_QTP_traindata_12_02.csv

与 11_17 版流程一致：精度简化 -> 按像元去重 -> 剔除标签冲突 -> 按训练表列序输出。
差异：GEE 本次导出未带 X/Y 属性（上传资产丢失坐标列），按 Index 从样点表回填。
"""
import glob

import numpy as np
import pandas as pd

SRC = 'traindata/GEEdownload/GEE12_02'
OUT = f'{SRC}/EA_QTP_traindata_12_02.csv'
REF = 'traindata/XJtraindata20250626_2.csv'
POINTS = 'traindata/samples/upload/EA_QTP_samples_gee1202.csv'


def decimals(c):
    """每个变量的保留精度（小数位），依据 GEE 原始产品的有效分辨率设定。"""
    if c in ('X', 'Y'):
        return 6            # ~0.1 m，远细于 250 m 采样分辨率
    if c in ('DSM', 'Aspect', 'Slope') or c.startswith(('EVI', 'NDVI', 'SR', 'GPP')):
        return 0            # 源数据本身即为整数
    if c.startswith(('LAI', 'FPAR')):
        return 1            # 源产品步长 0.5
    if c.startswith('LST'):
        return 2
    if c.startswith('PR') or c.startswith('SOIL'):
        return 2
    if c.startswith('aet'):
        return 1
    return None


files = sorted(glob.glob(f'{SRC}/QTP315_samples_b*.csv'))
df = pd.concat([pd.read_csv(f, encoding='utf-8-sig') for f in files], ignore_index=True)
n_raw = len(df)

# 1) 去掉无信息列：GEE 内部 id、空几何体
df = df.drop(columns=[c for c in ('system:index', '.geo') if c in df.columns])

# 2) 回填 X/Y：12_02 首轮导出缺坐标属性，Index 在样点表中唯一
pts = pd.read_csv(POINTS, encoding='utf-8-sig', usecols=['Index', 'X', 'Y'])
df = df.merge(pts, on='Index', how='left')
if df[['X', 'Y']].isna().any().any():
    raise ValueError('X/Y 回填失败：存在未匹配到样点表的 Index')

# 3) 缺失检查：reduceRegions 会保留每一个输入点，缺失波段为空值。
#    这里只统计、不删除——任何缺失处理都必须由研究者显式决定，禁止静默丢样本。
ref_cols = pd.read_csv(REF, encoding='utf-8-sig', nrows=0).columns.tolist()
feat_all = [c for c in ref_cols
            if c not in ('Index', 'Alliance', 'X', 'Y', 'Formation', 'num')]
miss = df[feat_all].isna()
if miss.any().any():
    per_band = miss.sum()[lambda s: s > 0].sort_values(ascending=False)
    per_band.to_csv(f'{SRC}/EA_QTP_traindata_12_02_missing_by_band.csv',
                    header=['n_missing'])
    n_bad = int(miss.any(axis=1).sum())
    print(f'存在缺失值的点 {n_bad}/{len(df)}；按波段统计已写入 '
          f'{SRC}/EA_QTP_traindata_12_02_missing_by_band.csv')
    print(per_band.head(20).to_string())
    raise SystemExit('检测到缺失特征，未删除任何样本；请先确定缺失处理口径后再合并')

# 4) 精度简化：去掉浮点存储/统计平均产生的无效尾数
for c in df.columns:
    n = decimals(c)
    if n is None or not pd.api.types.is_numeric_dtype(df[c]):
        continue
    df[c] = np.rint(df[c].to_numpy().astype('float64') * 10**n) / 10**n
    if n == 0:
        df[c] = df[c].astype('int64')
    else:
        df[c] = df[c].round(n) + 0.0   # 消除 -0.0

# 5) 按像元去重：同一 250 m 像元内的多点采样，315 维特征完全相同，用特征向量
#    作为像元指纹（已核对：所有同特征组内点位跨度 ≤ 250 m，确为同一像元）。
#    指纹只取 315 个特征列，不含 X/Y 与标签元数据，否则同一像元的重复记录会被漏掉。
feat_key = [c for c in ref_cols if c not in ('Index', 'Alliance', 'X', 'Y', 'Formation', 'num')]
key = df[feat_key].astype('string').fillna('NA').agg('|'.join, axis=1)
df = df.assign(_k=key)

# 5a) 同一像元被赋予多个 Alliance（样地重叠）-> 标签不可判定，整组剔除
conflict = df.groupby('_k')['Alliance'].transform('nunique') > 1
n_conflict_rows = int(conflict.sum())
df = df[~conflict]

# 5b) 同一像元只保留一条（X/Y 取该像元内首个采样点）
df = df.drop_duplicates('_k').drop(columns='_k').reset_index(drop=True)

# 6) 列顺序沿用项目现有训练表（XJtraindata）约定，标签列置于末尾
ref = pd.read_csv(REF, encoding='utf-8-sig', nrows=0).columns.tolist()
missing = [c for c in ref if c not in df.columns]
if missing:
    raise ValueError(f'训练表列缺失: {missing}')
keep = [c for c in ref if c in df.columns] + [c for c in ('Formation', 'num') if c in df.columns]
df[keep].to_csv(OUT, index=False, encoding='utf-8-sig')

print(f'输入 {len(files)} 个文件 {n_raw} 行 -> 输出 {len(df)} 行 × {len(keep)} 列')
print(f'剔除标签冲突行 {n_conflict_rows}，去重 {n_raw - n_conflict_rows - len(df)} 行')
print(f'特征列 {len([c for c in keep if c not in ("Index", "Alliance", "X", "Y", "Formation", "num")])} 个')
print(f'Formation 缺失 {int(df["Formation"].isna().sum())} 行，num 类别 {df["num"].nunique()} 个')
print(f'已写出: {OUT}')
