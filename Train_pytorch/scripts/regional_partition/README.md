# 生态分区训练模块（regional_partition）

从 `Eurasia_SamplesData/1217_分区训练实验/` 迁移的精简可复现版本：保留 RESOLVE 生态分区数据、
空间留出构造、统一/分区配对训练与分区残差条件化模型，模型入口改为本工作区的 `hierarchy_core`。

## 目录

```
Train_pytorch/scripts/regional_partition/
  zone_reference.py      用 RESOLVE 生态区聚出 5 个分区（Ward + 加权特征），生成 zone 映射
  prepare_partition.py   50 km 等积格哈希划分 + 10 km 缓冲 + 生态区叠置 + 训练内分区拟合
  train_paired.py        统一模型 vs 分区模型配对训练、Formation→Alliance 路由、空间块 bootstrap
  refine_resolve.py      共享双任务 MLP + 分区残差条件化（RESOLVE 信息以残差注入）
  summarize.py           汇总配对指标 / 区间 / 覆盖 / 按来源分组
  verify_partition.py    划分互斥、缓冲距离、稀有类筛选、预测一致性检查

traindata/regional/
  map_data.gpkg           RESOLVE 简化生态区（biomes 143 面）、unique_locations 36,849 点、
                          grid50km 1,822 格、source_points、land
  eco_five_site_assignment.csv  逐唯一坐标的生态区与分区归属（X/Y/eco/zone/source/col/row）
  sample_trace.csv       Index → 数据来源（EA_QTP1203 / CA）
  inputs_sha256.json     三份输入快照的 SHA-256
  tables/                *_assignments.csv（逐点 split/zone/class_supported）
                          *_ecoregions.csv（生态区名 → 分区编号）

results/1217_regional_partition/
  paired_metrics.csv / paired_deltas.csv / coverage.csv / source_metrics.csv
  verification.json      划分检查记录
  refinement/v02_*       分区残差条件化的配对结果
  historical/historical_metrics.csv
  分区训练结果与历史对照.md
```

## 算法原理

**1. 空间留出（prepare_partition.py）**
投影到 EPSG:6933，按 50 km 等积格取 `col/row`；用 `sha256("42:col:row")` 的 64 位哈希值把整格
分配为 test(<0.2) / val(<0.3) / train，同一物理格在所有数据集变体间共享角色。`east_holdout`
另把 `col>=224 且 row>=94` 的连续区域整体设为测试（约 116°E、40°N 向东北）。随后按投影距离做
10 km 缓冲：先剔除距测试点 <10 km 的验证点，再剔除距保留验证或测试点 <10 km 的训练点，记为 buffer。

**2. 生态分区（zone_reference.py）**
五组特征分别标准化并按组内维数归一后加权拼接：地理 `(east,north)`、地形 `(z, log1p slope)`、
生物群区 one-hot、Formation 比例、数据来源比例。生态区内先按 50 km 格取中位数再聚合，使采样密集区
不占主导。样本量 ≥5 的生态区做 Ward 5 类聚类，稀有生态区按最近质心分配。四个候选权重中
“地理优先”`[1.8, 0.8, 0.45, 0.35, 0.10]` 按“最少占用 50 km 格数优先、轮廓系数次之”选优。
分区编号 0–4 对应：戈壁–鄂尔多斯干旱草原与半荒漠 / 哈萨克北部–西西伯利亚草原林缘 /
天山–新疆盆地及中亚干旱区 / 蒙古高原东部–东北草甸草原 / 青藏高原高寒草原与草甸。未命中生态区记 `-1`。

**3. 配对训练（train_paired.py）**
统一模型用全域训练点；分区模型在**外层训练划分内**按 zone 各自拟合，未出现过的生态区与 `-1`
在推理时回退统一模型（`route=unified_fallback`）。两者共用同一特征列、同一划分、同一
`class_supported` 筛选（训练样本 <10 的 Alliance 不进拟合也不进早停验证）。每个 scope 内先
Formation 父模型、再按父类预测路由到各 Alliance 子模型；单类节点输出确定性结果；中位数插补与
标准化只在各自训练范围内拟合。口径：merged315/qtp315 用 CCE + 无类别加权 + 验证 MacroF1 选轮次；
ea352 用 focal(gamma=1) + 无类别加权 + 验证损失选轮次；seed 42、batch 64、最多 28 轮、耐心 10 轮。

**4. 分区残差条件化（refine_resolve.py）**
共享主干（512→256→128）同时输出 Alliance 与 Formation 两个头，损失按 0.35 加权；分区信息不拼接
进输入，而是 `z = z + 0.35 * Residual(zone_onehot)` 加到共享表示上，训练时 zone 以 0.40 概率置零，
残差层零初始化使训练起点与统一模型等价。推理用 `a + power * b[:, parent]`（power 在 0/0.25/0.5
中按验证集 `MacroF1 + 0.35*OA` 选择）把 Formation 先验并入 Alliance 对数概率。

## 运行

准备与分区（需 `osgeo`，用 base 环境）：

```sh
/opt/miniconda3/bin/python -B Train_pytorch/scripts/regional_partition/zone_reference.py
/opt/miniconda3/bin/python -B Train_pytorch/scripts/regional_partition/prepare_partition.py
```

训练与汇总（用 torch 环境）：

```sh
P=/opt/miniconda3/envs/grassland_pytorch/bin/python
S=Train_pytorch/scripts/regional_partition
$P -B $S/train_paired.py merged315 block --device cpu --epochs 28 --tag pilot
$P -B $S/train_paired.py merged315 east_holdout --device cpu --epochs 28 --tag pilot
$P -B $S/train_paired.py ea352 block --device cpu --epochs 28 --tag pilot
$P -B $S/train_paired.py qtp315 block --device cpu --epochs 28 --tag pilot
$P -B $S/verify_partition.py
$P -B $S/summarize.py
$P -B $S/refine_resolve.py block --tag v02 --device mps      # 需先有 pilot_merged315_block
```

`--tag` 控制输出目录，已存在的目录不会被覆盖（`mkdir(exist_ok=False)`）。

`--preset best1218`（2026-12-18 新增）把配对训练口径同步到
`MLP_4_hierarchy_EA_best1218` 最新模型：ResMLP(256×3, LayerNorm+SiLU, Dropout .3) +
focal(α=.25, γ=2) + 无类别权重 + 验证 OA 早停(patience 30) + Adam lr=5e-4/L2=1e-3，
另在 predictions.csv 与 metrics.csv 中输出 `*_num_soft` 软路由列
（P(a)=Σ_f P(f)·P(a|f)，与硬路由并列评估）。默认 `--preset 1217` 保持原口径不变。
已有运行：`results/1217_regional_partition/best1218sync_merged315_block/`
（MPS，单种子，epochs 120）。

## 与 1217 原实现的差异

- 模型入口：原版 `import MLP_4_hierarchy_QTP1207 / MLP_4_hierarchy1215_EA352`，本版统一改为
  `import hierarchy_core`。`AllianceDNN`、`train_one`、`predict_proba`、`save_classifier`、
  `make_batches`、`set_seed` 签名一致，但 `hierarchy_core` 之后新增了 ResMLP、rare gate、
  空间划分等功能，**重跑数值不会与 1217 逐位一致**；已迁移的结果文件是原始运行的产物。
- `summarize.py` 不再从 `results/` 复制历史运行快照（历史指标已随包提供）。
- `verify_partition.py` 在训练表缺失时跳过训练表一致性断言。
- 未迁移：`refine_mps.py`（v01 软路由实验，已被判定为不可引用）、MPS 旁证日志、smoke 运行、
  `original_results/` 下的历史配置副本。
- 未随包提供的派生文件：`tables/*_features.csv.gz`、`tables/*_train.csv.gz`、各次运行的
  `model.pt` 与 `preprocessing.npz`。要重跑训练需先运行 `prepare_partition.py` 重新生成训练表；
  原始表定位顺序见 `prepare_partition.RAW_CANDIDATES`（merged315 的 `EA_CA_QTP_traindata_12_07.csv`
  当前只在 `Eurasia_SamplesData/traindata/origin/` 下，代码已回退查找）。

## 结果摘要（1217 原始运行的 CPU 配对结果）

| 对照 | 可支持类 OA 统一 → 分区 | 可支持类 MacroF1 统一 → 分区 | 分区−统一 MacroF1（空间块 95% 区间） |
|---|---|---|---|
| 合并 315，空间留块 | 25.97% → 24.42% | 4.96% → 5.21% | +0.26（−0.36, +0.74） |
| 合并 315，东部留出 | 6.86% → 7.45% | 0.39% → 0.58% | +0.19（+0.09, +0.29） |
| EA352，空间留块 | 25.15% → 25.50% | 6.58% → 7.82% | +1.24（−0.13, +2.21） |
| QTP315，空间留块 | 32.15% → 30.41% | 2.48% → 2.79% | +0.31（−0.49, +1.87） |

结论口径：分区训练只在 MacroF1 上有一致但很小的正向倾向，OA 多数下降；仅东部留出的 MacroF1
配对区间为正，单一东部留出不足以证明跨区可迁移收益。分区残差条件化的 v02 结果在东部留出的
可支持类子集上 Formation OA +9.9 个百分点、MacroF1 +3.6 个百分点（区间为正），但在空间留块的
同一子集上 Formation OA 下降 1.4 个百分点，属于口径敏感结果，引用时要同时给出两套协议。

## 已知局限

- 新坐标的生态区叠置使用 RESOLVE 简化面，边界归属需用完整 RESOLVE 边界复核；`overlay_method`
  列标出了 `existing_point_overlay` / `simplified_polygon_overlay` / `ambiguous_polygon_overlay`。
- 分区编号是**每个数据集与划分内**的编号，不可跨数据集直接比较；映射见 `tables/*_ecoregions.csv`。
- 单一随机种子、28 轮上限、单一地理划分，区间只反映空间块重抽样（250 次），不含种子与留出区域变化。

## 软先验方向（2026-12-18 新增）

硬分区训练（按 zone 分别拟合）在 1217 与 best1218 口径下均只带来 MacroF1 的小幅正向倾向，
OA 多数下降，且 49% 的 Alliance 仅出现在单一分区，切分主要损失共享样本量。因此新增
`hierarchical_mlp/EA/MLP_4_hierarchy_EA_zone_prior1218.py`，改为**统一层次模型 + RESOLVE
分区先验条件化**（不切分训练集）：

- `--zone-mode none|film|prior|both`：none 为 best1218 对照；film 用分区嵌入 FiLM 调制
  ResMLP 隐层（零初始化、训练期 zone dropout）；prior 将训练集估计的 `log P(zone|class)`
  作为可调权重的 logit 先验；both 同时启用。
- 数据与训练口径对齐 best1218（EA_CA_traindata_deleted1217.csv、分层 7:1:2、ResMLP
  256×3、focal α=0.25/γ=2、OA 早停、软路由），并支持 `--split spatial` 做空间留出对照。

首轮单种子（seed 42，200 轮，MPS）结果：
- 分层随机切分：none 软路由 OA 56.11%；film 54.07%、prior 53.03%、both 54.00%（均下降）。
  诊断显示基线 1,978 个错误中 99.65% 的预测类在样本所属分区的训练集里也出现过（跨区错误仅 7 个），
  主要混淆对为同域共存群系，分区先验缺少可纠正的跨区错误空间。
- 空间留出：none 软路由 OA 25.65%；prior 26.73%、both 26.76%（both 配对 CI +0.11～+2.22pp），
  但 MacroF1 基本持平；prior 的 Formation MacroF1 下降 2.1pp。结论属单种子、单一划分下的初步证据，
  采用前需多种子与多地理留出复核。

