# Under_review 群系中英文对应与样地 CSV 导出计划

## 一、任务摘要

把三份数据接起来，产出一套"带经纬度的样地表 + 中文群系名与英文名对照表"：

- 属性表（群系标签）：`traindata/Under_review/Clustering_FlexBeta_群系识别.xlsx` 的 `Alliance`（中文群系名）；
- 坐标与样地属性：`traindata/Under_review/data_result.xlsx`（`Sheet1` 12,300 行 + `reClustering` 质量字段）；
- 命名参考：`Samples/EAsamples_0720.csv`、`taxonomy/merged_result20260721.csv`（仅作英文类型词表参考）。

用户已确认：英文名采用**拉丁建群种 + 类型英文**（如 `瑞士羊茅草原` → `Festuca valesiaca steppe`）；输出**样地主表 + 231 行群系对照表**两个 CSV。

## 二、现状分析（已实际探查）

### 2.1 三份数据的实际形态

| 数据 | 规模 | 关键字段 | 用途 |
|---|---|---|---|
| `data_result.xlsx` / `Sheet1` | 12,300 × 14 | `Plot_ID`、`Latitude`、`Longitude`、`ARID`、`dominant`（拉丁种名串）、`cover`、`Species_Richness`、`Level_05/10/20/50`、`Clade_In_Plot` | 坐标与样地属性（主键来源） |
| 同上 / `reClustering` | 12,300 × 18 | `Plot_Type`、`Plot_Purity`、`Assigned_Strict_Set`、`Assigned_Sub_Cluster` | 质量伴随列 |
| `Clustering_FlexBeta_群系识别.xlsx` | 12,300 × 13 | `Alliance`（231 个中文名）、`备注`、`Dom_Flag` | 中文群系标签 |
| `Samples/EAsamples_0720.csv` | 17,431 × 15 | `Alliance`（中文（拉丁）类型）、`Formation`、`Eng_Formation` | 命名与英文类型词表参考 |
| `taxonomy/merged_result20260721.csv` | 244 × 25 | `Alliance`、`Formation`、`Eng_Formation`、`SubForm`、`Eng_SubFrom`、`建群种` | 同上 |

### 2.2 三条必须落进方案的硬事实

1. **不能按坐标与 `EAsamples_0720.csv` 做样地级连接**：两者最近邻距离中位数约 598 km，1 km 内仅 3 个；且 `EAsamples_0720.csv` 坐标本身有脏值（纬度最大 1.17×10⁸、3,184 行为度分秒字符串）。该文件只能当"英文类型词表"用，不能当连接表。
2. **中文群系名与仓内两份中英表零重叠**：新数据 231 个中文名与 `EAsamples_0720`/`taxonomy` 的 243 个名称，完全匹配 0 个、按"植物名前缀"匹配也仅 42/231。因此**无法查表得到英文名，只能按数据构造**。
3. **群系名与其优势种高度一致，构造是可靠的**：`dominant` 列的拉丁优势种与中文名严格对应（已抽样验证）——

| 中文群系 | 样地数 | 出现最多的拉丁优势种 |
|---|---|---|
| 瑞士羊茅草原 | 462 | *Festuca valesiaca*（405） |
| 垂枝桦林 | 356 | *Betula pendula*（272） |
| 欧洲赤松林 | 352 | *Pinus sylvestris*（325） |
| 拂子茅草原化草甸 | 341 | *Calamagrostis epigeios*（263） |
| 针茅草原 | 319 | *Stipa capillata*（264） |
| 白梭梭荒漠 | 26 | *Haloxylon persicum*（26/26） |
| 红砂荒漠 | 20 | *Reumuria songarica*（20/20） |

### 2.3 已定位的连接与字段问题（上次审查结论，本方案直接沿用）

- `Clustering_FlexBeta` 与 `Sheet1` 有 54 处行序不一致 → **必须按 `Plot_ID` 合并，禁止按行号**；
- 5 个脏 ID：`98-176`–`98-180` 在主表为 `98-176.>`、物种矩阵列为 `98-176 >` → 用"去除非字母数字字符"的规范 ID 作为连接键，输出保留原值；
- `Alliance` 缺失 1,651 行（13.4%）→ 这些样地英文名为空，`Name_Flag = unlabeled`，不做任何推断。

## 三、拟实施内容

### 3.1 新建脚本

`proceed/Under_review_中英群系对应/build_under_review_export.py`

实现顺序（全部只读输入，输出仅两个 CSV）：

1. **读取与合并**
   - 读 `Sheet1`、`reClustering`、`Clustering_FlexBeta`；
   - 以规范化 `Plot_ID` 为键左连接（主表为主），断言 12,300 行、`Plot_ID` 唯一、坐标与源表逐值一致。
2. **群系级统计（231 类）**
   - 对每个 `Alliance`：样地数 `n_plots`；
   - 将 `dominant` 按逗号切分，取每行首个拉丁种名（作者给出的第一优势种），统计众数 → `dominant_species`（拉丁建群种）；
   - `dominant_share` = 首优势种等于众数的样地占比（用于标记低一致性类）；
   - 同时统计"出现在 entire dominant 列表"的众数作为交叉校验 `dominant_species_any`。
3. **类型后缀英文（有序最长匹配）**
   从中文名尾部匹配类型词，词表（中文 → 英文）固定如下，未匹配则 `Type_EN = ""` 且 `Name_Flag += suffix_unmapped`：
   `草原化草甸→steppe meadow`、`荒漠草原→desert steppe`、`草甸草原→meadow steppe`、`杂类草草甸→forb meadow`、`盐生草甸→halophytic meadow`、`沼泽化草甸→marsh meadow`、`高山稀疏植被→alpine sparse vegetation`、`山地石质稀疏植被→montane rocky sparse vegetation`、`石质稀疏植被→rocky sparse vegetation`、`沉水植被→submerged vegetation`、`高山冻原→alpine tundra`、`沼泽→swamp`、`草原→steppe`、`草甸→meadow`、`荒漠→desert`、`灌丛→shrubland`、`冻原→tundra`、`林→forest`、`稀疏植被→sparse vegetation`、`草丛→grassland`。
4. **英文名构造**
   - `English_Name = "<dominant_species> <Type_EN>"`；
   - 中文名含 `+`（复合群系，如 `拂子茅+细叶早熟禾草原化草甸`）：保留众数拉丁种，`English_Name` 仍按上式生成，`Name_Flag += compound`，并在对照表中列出参与复合的两个中文组分，供人工补全；
   - `dominant_share < 0.5` 的类标记 `low_purity`，不强行改成别的名字。
5. **输出**
   - `under_review_plots_latlon.csv`（12,300 行，UTF-8 BOM）：`NO., Plot_ID, Latitude, Longitude, ARID, Alliance_CN, Alliance_EN, Dominant_Species_Latin, Dominant_Share, Type_CN, Type_EN, Dominant_Plot, Level_05_Groups, Level_10_Groups, Level_20_Groups, Level_50_Groups, Clade_In_Plot, Species_Richness, cover, Maxcover, Plot_Type, Plot_Purity, Assigned_Strict_Set, Assigned_Sub_Cluster, Name_Flag`；
   - `alliance_cn_en_crosswalk.csv`（231 行，UTF-8 BOM）：`Alliance_CN, Type_CN, Type_EN, Dominant_Species_Latin, Dominant_Share, N_Plots, Alliance_EN, In_EA_Vocabulary(是否出现在 EAsamples_0720), Name_Flag`；
   - 编码统一 `utf-8-sig`（Excel 打开中文不乱码）。

### 3.2 报告

`proceed/Under_review_中英群系对应/README.md`（简短，约 1 页）：字段表、构造规则、覆盖率与低一致性类清单、已知限制（复合名、低纯度类、未标注样地、不能与 EAsamples_0720 做样点连接）。

## 四、假设与决策

1. **"英文名"= 拉丁建群种 + 英文植被类型**（用户已确认），不自造俗名、不做音译。
2. **建群种取 `dominant` 首项的众数**（作者已认定的优势种，优先于物种矩阵重算，避免与原始标签口径冲突）；矩阵众数仅作交叉校验，不进入输出。
3. **不按坐标连接 `EAsamples_0720.csv`**（已证明两者不是同一批样点，且其坐标有脏值），只在其 `Alliance` 中检索是否存在同名类型，作为 `In_EA_Vocabulary` 参考列。
4. **缺失标签（1,651 行）不做任何填充**，英文名为空并标记 `unlabeled`。
5. 脏 ID 用规范化键连接，输出保留原始 `Plot_ID`，不修改源文件。
6. 输出写入新目录 `proceed/Under_review_中英群系对应/`，不覆盖既有审查报告与图。

## 五、验证方式

1. 行数断言：主表 12,300 行、`Plot_ID` 唯一；对照表 231 行且 `N_Plots` 合计 = 10,649。
2. 坐标一致性：输出 `Latitude/Longitude` 与 `Sheet1` 逐值相等（最大绝对差 = 0）。
3. 抽样人工核对 8 个已知对应：`瑞士羊茅草原→Festuca valesiaca steppe`、`垂枝桦林→Betula pendula forest`、`欧洲赤松林→Pinus sylvestris forest`、`拂子茅草原化草甸→Calamagrostis epigeios steppe meadow`、`针茅草原→Stipa capillata steppe`、`白梭梭荒漠→Haloxylon persicum desert`、`红砂荒漠→Reumuria songarica desert`、`鸭茅草甸→Dactylis glomerata meadow`。
4. 覆盖率核查：`Type_EN` 非空比例、`dominant_share` 分布、`Name_Flag` 各标记计数，全部写入 README。
5. 只读承诺：输出前后对三份源文件做 MD5 比对，确认未改动。
