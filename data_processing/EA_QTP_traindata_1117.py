import glob
import re

import numpy as np
import pandas as pd

SRC = 'traindata/GEEdownload/GEE11_17'
OUT = 'traindata/EA_QTP_traindata_11_17.csv'
REF = 'traindata/XJtraindata20250626_2.csv'

# 每个变量的保留精度（小数位），依据 GEE 原始产品的有效分辨率设定
def decimals(c):
    if c in ('X', 'Y'):
        return 6            # ~0.1 m，远细于 10 m 采样分辨率
    if c in ('DSM', 'Aspect', 'Slope') or c.startswith(('EVI', 'NDVI', 'SR', 'GPP')):
        return 0            # 源数据本身即为整数（已按 1e4 缩放）
    if c.startswith(('LAI', 'FPAR')):
        return 1            # 源产品步长 0.5
    if c.startswith('LST'):
        return 2            # 缩放后 0.02 K 量级
    if c.startswith('PR') or c.startswith('SOIL'):
        return 2            # mm / %
    if c.startswith('aet'):
        return 1            # mm，源步长 0.5
    return None


files = sorted(glob.glob(f'{SRC}/QTP315_samples_b0*.csv'))
df = pd.concat([pd.read_csv(f, encoding='utf-8-sig') for f in files], ignore_index=True)
n_raw = len(df)

# 1) 去掉无信息列：GEE 内部 id、空几何体
df = df.drop(columns=[c for c in ('system:index', '.geo') if c in df.columns])

# 2) 精度简化：去掉浮点存储/统计平均产生的无效尾数
feat = [c for c in df.columns if c not in ('Index', 'num', 'Alliance', 'Formation')]
for c in df.columns:
    n = decimals(c)
    if n is None or not pd.api.types.is_numeric_dtype(df[c]):
        continue
    df[c] = np.rint(df[c].to_numpy().astype('float64') * 10**n) / 10**n
    if n == 0:
        df[c] = df[c].astype('int64')
    else:
        df[c] = df[c].round(n) + 0.0   # 消除 -0.0

# 3) 去重：同一像元（特征向量完全相同）只保留一条
key = df[feat].astype(str).agg('|'.join, axis=1)
df = df.assign(_k=key)

# 3a) 同一像元被赋予多个 Alliance（样地重叠）→ 标签不可判定，整组剔除
conflict = df.groupby('_k')['Alliance'].transform('nunique') > 1
n_conflict_rows = int(conflict.sum())
df = df[~conflict]

# 3b) 完全重复的记录只保留一条
df = df.drop_duplicates('_k').drop(columns='_k').reset_index(drop=True)

# 4) 列顺序沿用项目现有训练表（XJtraindata）约定，标签列置于末尾
ref = pd.read_csv(REF, encoding='utf-8-sig', nrows=0).columns.tolist()
keep = [c for c in ref if c in df.columns] + [c for c in ('Formation', 'num') if c in df.columns]
df[keep].to_csv(OUT, index=False, encoding='utf-8-sig')

print(f'输入 {len(files)} 个文件 {n_raw} 行 -> 输出 {len(df)} 行 × {len(keep)} 列')
print(f'剔除标签冲突行 {n_conflict_rows}，去重 {n_raw - n_conflict_rows - len(df)} 行')
