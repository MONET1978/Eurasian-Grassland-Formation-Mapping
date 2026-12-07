# Under_review 输出表复审与中亚 samples 样本表生成计划

## 一、任务摘要

两件事：

1. **复审**已生成的 `proceed/Under_review_中英群系对应/under_review_plots_latlon.csv`（12,300×25）与 `alliance_cn_en_crosswalk.csv`（231×11）的格式与内容，修正/标注发现的问题；
2. **生成最终可用的中亚 samples 样本表**：schema 与 `Samples/EAsamples_0720.csv` 兼容（可直接进 GEE 特征提取流程），并按 `taxonomy/` 的属性对应补上 **Formation（植被型）** 与 **植被型组（FormationGroup）** 两级——明确"type（草原/草甸/荒漠…后缀）≠ Formation"，type 对应的是**植被型组**级，Formation 是更细的植被型（如 根茎草草地 / 丛生草草地 / 半灌木和草本荒漠）。

## 二、现状分析（本轮已实际探查）

### 2.1 已生成表的格式复审结论（通过项）

- 编码 utf-8-sig，pandas 读取 dtype 正常；坐标无缺失、范围 42.84–67.42°N / 70.21–90.00°E；`Plot_ID` 唯一；
- 缺失模式正确：仅 1,651 个无 `Alliance` 的样地在 `Alliance_CN/EN、Dominant_*、Type_*` 上为空；
- 边界 ID 正确落表：`98-176.>`（unlabeled）、`97-1/1`（假羊茅草原化草甸）、`99-93` 与 `99-93'` 为两行；
- 8 个抽样中英对应全部与数据一致（红砂荒漠 = *Reaumuria songarica* desert，为源表拼写）。

### 2.2 内容复审新发现的问题（需处理）

1. **Alliance_EN 不唯一：221/231**，10 组碰撞（19 行）。例：`灰蓝柳灌丛` 与 `圆叶桦灌丛` 同为 *Betula rotundifolia* shrubland；`拂子茅草原化草甸` 与 `拂子茅+细叶早熟禾草原化草甸` 同为 *Calamagrostis epigeios* steppe meadow。
2. **中文名建群种与 dominant 众数不一致**（低纯度类的实质原因）：`柳兰草甸` 的 dominant 首项众数是 *Equisetum arvense*（0.26），而 *Chamaenerion angustifolium* 在 58% 样地的 dominant 串中出现；`灰蓝柳灌丛` 中 *Salix glauca* 出现率 0.53 但首项众数是 *Betula rotundifolia*。即"按名定种"与"按数据定种"冲突，仓库内**没有中文种名→拉丁词典**可直接解决（旧词表括号内拉丁名仅覆盖约 243 个旧群系）。
3. **Type_CN 的层级定位需要更正**：对照 `taxonomy/merged_result20260721.csv`，其 `FormationGrou`（植被型组）= 草原/草甸/荒漠/草丛/沼泽，与我的 Type_CN 同层；而 `Formation`（植被型）= 丛生草草地/杂类草草地/根茎草草地/半灌木草地/半灌木和草本荒漠/灌草丛/草本（和苔藓）沼泽，共 7 类，比 type 细一级。当前输出只有 type 层，缺 Formation 层。

### 2.3 Formation 可桥接覆盖率（实测）

| 桥 | 覆盖 | 说明 |
|---|---|---|
| 拉丁建群种 → taxonomy `建群种`（201 种） | 34/231 类 | 继承 Formation/SubForm/亚型码/型码/2020植被型组；其中 13 种在 taxonomy 内对应 >1 个 Formation，需按 Type_CN 消歧 |
| 群系全名 → 1:100万图例 `植被名`（属代号_名_类型.xlsx，422 条） | 25/231 类 | 继承 植被名（=1:1M 植被型）与 植被大/植被亚（含林、灌丛、沼泽、高山植被） |
| 其余 | ~180/231 类 | taxonomy 两表词表均不覆盖（旧词表为 EA/QTP 命名体系，与新中亚词表仅 1 个重合） |

结论：**Formation 无法全量查表**，必须分级赋値并显式标注来源；type 层（植被型组）可全量给出（含林/灌丛/冻原扩展）。

## 三、拟实施内容

### 3.1 复审脚本（只读输入，写审计结果）

`proceed/Under_review_中英群系对应/audit_outputs.py`：

1. 格式：编码、dtype、列清单、缺失模式、坐标/ARID 值域、`Plot_ID` 唯一性、utf-8-sig 可被 pandas 与 csv 模块双读；
2. 内容：plots↔crosswalk 按 `Alliance_CN` 回连一致性（EN/种/Type/Share 逐列相等）；`Dominant_Share∈[0,1]`；`Name_Flag` 语义与计数；8 个抽样映射；边界 ID 三例；
3. 新检查：Alliance_EN 碰撞组清单；低纯度类中"名示种 vs 数据众数"差异清单（用 dominant 串任意位置出现率量化）；
4. 结果写 `proceed/Under_review_中英群系对应/audit_outputs.json`，并把"复审记录"一节追加进该目录 README.md（不新建报告文件）。

### 3.2 修正已生成表（最小改动）

- `alliance_cn_en_crosswalk.csv` 增加列 `EN_Collision`（Y/N，10 组碰撞标 Y）；
- `under_review_plots_latlon.csv` 同步增加 `EN_Collision`；
- 两表其余列不动（Alliance_EN 定位为**辅助描述元数据，不作唯一键**，主键仍是 `Alliance_CN`/`Plot_ID`）；
- 修正由 `proceed/Under_review_中英群系对应/build_under_review_export.py` 内完成（改脚本重跑，保证可复现），不手改 CSV。

### 3.3 最终中亚 samples 表

新文件：`Samples/EA_CentralAsia_samples_20261201.csv`（utf-8-sig），schema 为 EAsamples_0720 超集：

`Index, 地区/国家, 纬度, 经度, X, Y, Alliance, Alliance_EN, 数据条数, 亚型码, 2020亚型（略改）, 型码, Formation, Eng_Formation, SubForm, FormationGrou, FormationGrou_1M_candidate, 2020植被型组, Plot_ID, Plot_Type, Plot_Purity, Dominant_Species_Latin, Dominant_Share, Name_Flag, EN_Collision, Formation_Source`

- 每样地一行（12,300 行）；`地区/国家`='中亚'；`X`=经度、`Y`=纬度（沿用 EAsamples_0720 约定）；`Alliance`=中文群系名（无标签样地为空）；`数据条数`=该群系样地数；
- **Formation 分级赋值**（`Formation_Source` 标注）：
  1. `species_bridge`：拉丁建群种命中 taxonomy `建群种` → 继承 `Formation/SubForm/亚型码/型码/2020植被型组/Eng_Formation`；一种多 Formation 时按 Type_CN 与 taxonomy 行 `FormationGrou` 一致者消歧，仍冲突则取该种在 taxonomy 中样地数（`num`）最大行并标 `Formation_Source=species_bridge_ambiguous`；
  2. `legend_name`：群系全名命中 1:1M 图例 `植被名` → `Formation`=植被名、`FormationGrou`=植被大、`SubForm`=植被亚；
  3. `unmapped`：其余 Formation/SubForm/码留空，`FormationGrou` 仍由 Type_CN 映射给出（草原→草原、草甸/草原化草甸/沼泽化草甸/杂类草草甸/盐生草甸→草甸、荒漠/荒漠草原→荒漠、林→林、灌丛→灌丛、沼泽→沼泽、高山冻原/高山稀疏植被/山地石质稀疏植被/沉水植被→高山植被/沼泽等扩展组，映射表写入 README）；对 8 个林群系额外给 `FormationGrou_1M_candidate`（针叶林/阔叶林，按建群种属的生活型：Pinus/Picea/Abies/Larix→针叶林，Betula/Populus→阔叶林），**仅作候选列**供人工确认，不进入 Formation/FormationGrou 正式列（1:1M 图例植被名为中文，仓库内无拉丁属→植被大 的现成对应，故不自动定级）；
- 无标签 1,651 行：Alliance 及所有分类列为空，`Name_Flag=unlabeled`，保留坐标与样地属性（按"保留全部样本"口径）；
- 生成脚本：`proceed/Under_review_中英群系对应/build_central_asia_samples.py`（只读输入 + 写 1 个 CSV + 1 个 json 摘要）。

### 3.4 README 增补

在 `proceed/Under_review_中英群系对应/README.md` 追加：复审记录（格式/内容/新发现问题）、type↔植被型组↔植被型 三层关系说明、Formation 分级规则与覆盖率、最终样本表字段表与使用方式（GEE 特征提取入口 `GEEcode/`）。

## 四、假设与决策

1. **Alliance_EN 不作唯一键**：碰撞组仅标 `EN_Collision`，不强行改名（改名需中文种名→拉丁词典，仓库内不存在，硬编模型知识不可复核）；
2. **Formation 宁空勿造**：桥接不上的类 Formation 留空 + `Formation_Source=unmapped`，但植被型组（type 层）全量给出，保证表可用于分层与制图；
3. 1:1M 图例桥仅用**全名精确命中**（25 类），不做模糊匹配，避免"雪岭云杉林 vs 西伯利亚云杉林"这类错配；
4. 最终表放 `Samples/`（与既有样本表同目录、同编码、schema 超集），便于 GEE 流程直接读取；不改动任何既有 Samples 文件；
5. 所有修正通过重跑脚本完成，源 Excel 保持只读（MD5 校验）。

## 五、验证方式

1. 复审脚本断言：plots 12,300 行 / crosswalk 231 行 / 回连逐列一致 / 坐标零缺失 / 边界 ID 三例在表；
2. 最终表断言：12,300 行；`Formation_Source` 计数 = {species_bridge*:34 左右, legend_name:≤25, unmapped:其余} 且三者之和=231 类；`FormationGrou` 无缺失（有标签行）；
3. 抽样核对：`瑞士羊茅草原`（species_bridge 或 unmapped，视命中）、`欧洲山杨林`（legend_name→阔叶林）、`芦苇沼泽`（legend_name→沼泽）、`冰草草原`（legend_name）；
4. 与 `EAsamples_0720.csv` 做 schema 兼容性检查（共有列同名同义）；
5. 源文件 MD5 前后一致；README 复审记录中的数字与 `audit_outputs.json`、`build_summary.json` 一致。
