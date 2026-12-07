import glob
import pandas as pd
# 特征文件路径
SRC = 'traindata/GEEdownload/GEE11_17'
REF = 'traindata/XJtraindata20250626_2.csv'
OUT = 'traindata/EA_QTP_traindata02_features.csv'

YEARS = [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008,
         2009, 2010, 2011, 2012, 2018, 2019, 2020, 2021]
ANN = {f'PR{y}' for y in YEARS} | {'aet2020', 'aet2021', 'SOIL2020', 'SOIL2021'}
MON = {f'{p}21{m:02d}' for p in ('aet', 'PR', 'SOIL') for m in range(1, 13)}

def decimals(c):
    if c in ('X', 'Y'):
        return 6
    if c == 'DSM':
        return 0
    if c in ('Aspect', 'Slope'):
        return 2
    if c.startswith(('EVI', 'NDVI', 'SR', 'GPP')):
        return 0
    if c.startswith(('LAI', 'FPAR')):
        return 1
    if c.startswith('LST'):
        return 2
    if c in MON:
        return 1
    if c in ANN:
        return 2
    return None

df = pd.concat([pd.read_csv(f, encoding='utf-8-sig')
                for f in sorted(glob.glob(f'{SRC}/*.csv'))], ignore_index=True)
df = df.drop(columns=[c for c in ('.geo', 'system:index') if c in df.columns])

for c in df.columns:
    n = decimals(c)
    if n is None or not pd.api.types.is_numeric_dtype(df[c]):
        continue
    df[c] = df[c].round(n).astype('Int64') if n == 0 else df[c].round(n)

ref = pd.read_csv(REF, encoding='utf-8-sig', nrows=0).columns.tolist()
keep = [c for c in ref if c in df.columns]
keep += [c for c in ('Formation', 'num') if c in df.columns]
df[keep].to_csv(OUT, index=False, encoding='utf-8')
print(f'{len(df)} 行 × {len(keep)} 列 -> {OUT}')