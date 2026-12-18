# MLP_4_hierarchy_EA_best1218 模型说明

本文档对应脚本 [MLP_4_hierarchy_EA_best1218.py](./MLP_4_hierarchy_EA_best1218.py)，记录其网络架构原理、超参数、随机种子、数据切分方式、特征读取与预处理流程、训练与推理细节，便于复现和后续扩展。

---

## 1. 任务与层次结构

### 1.1 分类目标

- 父任务：**Formation（植被型组）** 分类，共 7 类。
- 子任务：在每个 Formation 内部做 **Alliance（群丛/群系）** 细粒度分类，共 275 类。
- 最终输出：250 m 尺度上的 Alliance 级草地分类，同时保留 Formation 层级结果用于生态解释与误差诊断。

### 1.2 Formation → Alliance 层次结构

脚本先训练一个 Formation 父模型，再为每个 Formation 训练一个独立的 Alliance 子模型：

| Formation 索引 | Formation 名称 | Alliance 数 |
|---:|---|---:|
| 0 | 丛生草草地 | 89 |
| 1 | 半灌木和草本荒漠 | 59 |
| 2 | 半灌木草地 | 20 |
| 3 | 小半乔木和灌木荒漠 | 3 |
| 4 | 杂类草草地 | 57 |
| 5 | 根茎草草地 | 42 |
| 6 | 灌草丛 | 5 |

合计 275 个 Alliance。所有 Formation 下均有至少 3 个 Alliance，因此本数据没有单 Alliance 的 singleton Formation。

### 1.3 层次路由

**硬路由**（用于 `alliance_e2e` 指标）：

```text
f_hat = argmax_f P(Formation = f)
a_hat = argmax_{a in children(f_hat)} P(Alliance = a | Formation = f_hat)
```

**软路由**（本脚本的最终推理方式，用于 `alliance_soft` 指标）：

```text
P(Alliance = a) = Σ_f P(Formation = f) · P(Alliance = a | Formation = f)
a_hat = argmax_a P(Alliance = a)
```

软路由是层次概率的严格边缘化，避免父模型一次硬判决错误直接导致子模型路由到错误组；在最佳模型中，软路由相比硬路由可提升约 1.4 个百分点 OA。

**Oracle 路由**（仅评估用）：

```text
使用真实 Formation 选择对应子模型，再取子模型 argmax
```

Oracle 用于衡量“子模型本身的上限”，不参与训练或调参。

---

## 2. 特征读取方式

### 2.1 默认数据

```text
traindata/EA_CA_traindata_deleted1217.csv
```

默认统计：

| 项目 | 数值 |
|---|---:|
| 样本数 | 22,558 |
| 总列数 | 321 |
| 自动识别生态特征数 | 315 |
| 自动排除的标签/坐标/属性列数 | 6 |
| Formation 数 | 7 |
| Alliance 数 | 275 |

### 2.2 特征列自动识别

脚本不硬编码特征数量。读取 CSV 表头后，按 `NON_FEATURE_COLUMNS` 白名单排除以下列：

```text
Index, Alliance, Formation, num,
X, Y, x, y, lon, lat, longitude, latitude,
system:index, .geo,
FormationCode, Group, GroupCode, SubFormation, SubtypeCode,
Region, CoordFlag, Included, LabelN, NRows, PixelRows
```

剩余列全部作为生态环境特征。对默认表，`Alliance/Formation/num/X/Y/Index` 6 列被排除，剩余 315 列进入模型。

特征读取校验包括：

1. 表必须包含 `Alliance`、`Formation`、`num` 三列；
2. 特征列不得重名；
3. 特征列必须全部为数值类型；
4. 如使用 `--drop-features`，列出的特征必须存在，否则报错；
5. `num`、`Alliance`、`Formation` 之间做一致性校验：
   - 同一 Alliance 出现多个 `num` 时统一为最小 `num`；
   - 同一 `num` 出现多个 Formation 标注时按多数票统一；
   - `num` 与 Alliance、`num` 与 Formation 必须一一对应；
   - 缺失 Formation 时用同 `num` 已知标签回填，仍无法确定的样本剔除。

特征顺序会完整写入运行目录的 `metadata.json`，后续栅格推理必须严格按该顺序组织特征。

### 2.3 缺失值处理

本脚本默认 `--na-policy` 为 `median`：

1. 读取阶段保留含 NaN 的样本，不整行删除；
2. 在**训练集**上逐特征计算中位数作为插补值；
3. 如果某特征在训练集全部缺失，插补值退化为 0；
4. 用训练集得到的插补值填充训练、验证、测试集；
5. 插补值保存为 `na_values.npy`。

缺失插补值只在训练集估计，测试集不参与统计，避免信息泄漏。

### 2.4 标准化

使用 `StandardScaler`：

- 只在训练集上 `fit`；
- 再对训练、验证、测试集统一 `transform`；
- 标准化参数保存为 `scaler.joblib`，均值与尺度同时写入 `metadata.json`。

---

## 3. 数据集划分方式

本脚本使用**按 Alliance 分层的随机 7:1:2 切分**，不做空间分块切分。

切分逻辑（`hierarchy_core.make_split`）：

- 使用 `numpy.random.RandomState(seed=42)` 固定随机流；
- 对每个 Alliance 类别内部打乱样本；
- 样本数 `k >= 3` 时切出测试集：`n_test = max(1, round(0.2 × k))`；
- 样本数 `k >= 4` 时再切出验证集：`n_val = max(1, round(0.1 × k))`；
- 若 `n_test + n_val` 超过 `k - 1`，自动缩减验证/测试样本，保证训练集至少保留 1 个样本；
- 其余样本作为训练集。

默认表实际切分结果：

| 划分 | 样本数 | 用途 |
|---|---:|---|
| 训练集 train | 15,794 | 参数训练、缺失插补值估计、标准化 fit |
| 验证集 val | 2,257 | 早停、最优权重选择、学习率调度 |
| 测试集 test | 4,507 | 最终评估，不参与训练或调参 |

切分结果保存为 `split_assignment.csv`，每条样本的归属可追溯。所有实验和集成成员共享同一套切分，因此结果可直接配对比较。

---

## 4. 网络架构原理

### 4.1 整体结构

每个分类模型使用 **ResMLP（残差多层感知机）**，结构为：

```text
输入特征 x (315 维)
    │
    ▼
Linear(315 → 256)
    │
LayerNorm(256)
    │
SiLU
    │
Dropout(0.3)
    │
    ▼
ResidualBlock × 3（宽度 256）
    │
    ▼
Linear(256 → num_classes)
    │
    ▼
分类 logits
```

### 4.2 残差块细节

每个残差块内部：

```text
h = Linear1(x)            # 256 → 256
h = LayerNorm1(h)
h = SiLU(h)
h = Dropout(0.3)(h)
h = Linear2(h)            # 256 → 256
h = LayerNorm2(h)
out = SiLU(x + h)         # 残差连接 + SiLU
```

设计依据：

- **残差连接**：缓解深层 MLP 的优化退化，让梯度更容易传回浅层；在 315 维遥感与生态特征上比普通 4 层 MLP 更稳定；
- **LayerNorm**：不依赖 batch 统计量，适合小批量、类别不均衡的遥感样点表，也避免 BatchNorm 在极小类子模型上的统计波动；
- **SiLU**：平滑激活函数，配合 LayerNorm 在表格/遥感特征上通常比 ReLU 更稳定；
- **Dropout 0.3**：抑制过拟合；
- **Xavier uniform 初始化**：Linear 权重使用 Xavier，bias 初始化为 0。

### 4.3 参数规模

| 模型 | 参数量 |
|---|---:|
| Formation 父模型（315 → 7） | 481,031 |
| 单种子全部子模型（275 类，7 个子模型） | 3,425,299 |
| 单种子层次模型合计 | 3,906,330 |
| 3 种子集成合计 | 11,718,990 |

作为对照，原普通 MLP（4 隐层 `256-128-64-32`）单种子层次模型约 1,010,010 参数。ResMLP 参数更多，但通过残差、LayerNorm 与较低学习率换取了显著更高的精度。

---

## 5. 超参数

### 5.1 模型与损失

| 参数 | 取值 |
|---|---|
| 模型类型 | `hierarchy`（Formation 父模型 + Alliance 子模型） |
| 网络结构 | `resmlp` |
| 隐层配置 | `hidden_units = (256, 256, 256)`，即宽度 256、3 个残差块 |
| 激活函数 | `silu` |
| Dropout | 0.3 |
| 损失函数 | Focal Loss |
| Focal alpha | 0.25 |
| Focal gamma | 2.0 |
| 类别权重 | `none`（不使用类别权重） |
| Label smoothing | 0（Focal 分支不使用） |

Focal Loss 形式：

```text
FL = mean( -alpha · (1 - p_t)^gamma · log(p_t) )
```

其中 `p_t` 为真实类别的预测概率。`gamma=2.0` 降低易分样本的权重，使训练聚焦于难分样本；`alpha=0.25` 控制正类/难例的总体权重。本配置不使用额外类别权重，以避免在层次父模型上对稀有 Formation 过度补偿、牺牲总体 OA。

### 5.2 优化与训练控制

| 参数 | 取值 |
|---|---|
| 优化器 | Adam |
| 学习率 | `5e-4` |
| Adam epsilon | `1e-7` |
| L2 正则 | `1e-3`，只作用于 Linear 权重，不作用于 bias 和 LayerNorm 参数 |
| Batch size | 64 |
| 最大 epoch | 500 |
| 早停监控 | 验证集 OA（越大越好） |
| 早停 patience | 30 |
| 学习率调度 | ReduceLROnPlateau，mode=max，factor=0.5，patience=10 |
| 最优权重 | 保存验证集 OA 最高轮次的模型参数 |
| 验证集为空时 | 退化为训练指标（正常配置不会触发） |

训练过程中每个 epoch：

1. 用 `numpy.random.default_rng(seed)` 打乱训练集并切 batch；
2. 前向计算 Focal Loss，加上 `L2 × Σ Linear.weight²`；
3. 反向传播并更新参数；
4. 在验证集上计算 loss、OA、macro-F1；
5. 按验证集 OA 更新最优权重与早停计数；
6. 按验证集 OA 更新学习率调度器。

### 5.3 随机种子

| 用途 | 种子 |
|---|---|
| 数据切分 | 42 |
| 单模型训练（父模型 + 各子模型） | 42、43、44 |
| 多种子集成 | 42、43、44，共 3 个成员 |

每个种子都会：

- 调用 `set_seed(seed)` 设置 Python `random`、NumPy、PyTorch（含 CUDA/MPS）；
- 重新初始化父模型和全部 7 个子模型；
- 使用独立的 `np.random.default_rng(seed)` 生成 batch 顺序。

因此 3 个种子对应 3 套独立的层次模型（每套 1 个父模型 + 7 个子模型，共 24 个模型），推理时对概率做平均。

---

## 6. 多种子集成与推理

### 6.1 集成方式

对每个种子分别训练完整的层次模型，然后：

- Formation 概率：3 个父模型 softmax 概率取平均；
- 每个 Formation 的 Alliance 子模型概率：3 个对应子模型 softmax 概率取平均；
- 在平均后的概率上执行软路由。

集成可以降低随机初始化、batch 顺序和 Dropout 随机性带来的方差，提升精度与稳定性。在最佳模型中，单种子软路由 OA 约 0.5611，3 种子集成提升到约 0.5700。

### 6.2 推理与工件

训练完成后保存：

```text
results/<run_dir>/
├── models/hierarchy/
│   ├── seed_0/
│   │   ├── formation_model.pt
│   │   └── children/formation_00.pt ... formation_06.pt
│   ├── seed_1/...
│   └── seed_2/...
├── metadata.json
├── config.json
├── scaler.joblib
├── na_values.npy
├── split_assignment.csv
├── metrics.json
├── metrics_summary.csv
├── per_class_*.csv
├── confusion_*.csv
├── predictions_hierarchy_test.csv          # 硬路由预测
├── predictions_hierarchy_soft_test.csv     # 软路由预测
└── predictions_hierarchy_oracle_test.csv   # Oracle 预测
```

独立推理使用 `hierarchy_core.HierarchyPredictor.load(run_dir)`：

- 自动检测 `models/hierarchy/seed_*` 目录并加载 3 个成员；
- 自动读取 `metadata.json` 中的 `routing` 字段；
- 输入特征必须与 `metadata.json` 的 `feature_columns` 顺序一致；
- 内部完成缺失插补、标准化、层次概率平均与软路由。

---

## 7. 评估指标

最终在测试集上评估四套口径：

| 口径 | 含义 |
|---|---|
| `formation` | 父模型 Formation 预测 |
| `alliance_e2e` | 硬路由端到端 Alliance 预测 |
| `alliance_soft` | 软路由端到端 Alliance 预测（本模型最终口径） |
| `alliance_oracle` | 使用真实 Formation 的 Oracle 上界 |

每套口径输出：

- OA 及 Wilson 95% 置信区间；
- Macro-F1 及 bootstrap 95% 置信区间；
- Weighted-F1；
- Balanced Accuracy；
- Cohen's Kappa 及 bootstrap 置信区间；
- 逐类 Precision / Recall / F1 / Support；
- 混淆矩阵。

本脚本默认 `--bootstrap 200`，与 `test1217` 最佳配置一致；如需更精细的置信区间可显式传入 `--bootstrap 1000`。

最佳模型在默认测试集（4,507 样本）上的结果：

| 口径 | OA | MacroF1 | WeightedF1 | BalancedAcc | Kappa |
|---|---:|---:|---:|---:|---:|
| Formation | 0.7435 | 0.6433 | 0.7410 | 0.6475 | 0.6407 |
| Alliance 硬路由 | 0.5558 | 0.4633 | 0.5466 | 0.4586 | 0.5481 |
| **Alliance 软路由** | **0.5700** | **0.4832** | **0.5615** | **0.4814** | **0.5624** |
| Alliance Oracle | 0.7111 | 0.6342 | 0.7058 | 0.6364 | 0.7062 |

---

## 8. 运行方式

```bash
# 完整最佳模型（3 种子集成 + 软路由）
/opt/miniconda3/envs/grassland_pytorch/bin/python \
  Train_pytorch/scripts/hierarchical_mlp/EA/MLP_4_hierarchy_EA_best1218.py

# 冒烟测试
/opt/miniconda3/envs/grassland_pytorch/bin/python \
  Train_pytorch/scripts/hierarchical_mlp/EA/MLP_4_hierarchy_EA_best1218.py \
  --smoke --seeds 42

# 指定输出目录
/opt/miniconda3/envs/grassland_pytorch/bin/python \
  Train_pytorch/scripts/hierarchical_mlp/EA/MLP_4_hierarchy_EA_best1218.py \
  --out-dir results/EA_CA_best1218
```

默认输出目录为：

```text
results/EA_CA_traindata_deleted1217_hierarchy_best1218_<YYYYmmdd_HHMMSS>
```

冒烟测试输出为：

```text
results/EA_CA_traindata_deleted1217_hierarchy_smoke_<YYYYmmdd_HHMMSS>
```

---

## 9. 与普通 MLP 的关键差异

| 维度 | 普通 MLP（旧版默认） | 本最佳模型 |
|---|---|---|
| 网络 | 4 隐层 `256-128-64-32`，BN + ReLU | ResMLP，宽度 256 × 3 残差块，LayerNorm + SiLU |
| 参数量（层次模型/种子） | 约 1.01M | 约 3.91M |
| 学习率 | 1e-3 | 5e-4 |
| 类别权重 | 默认 balanced | none |
| 早停监控 | 默认 loss | OA |
| 集成 | 单种子 | 3 种子概率平均 |
| 路由 | 默认硬路由 | 软路由（同时输出硬路由对照） |
| 训练数据 | 默认 EA352 | EA_CA_traindata_deleted1217.csv |

两者的数据切分、缺失插补、标准化、层次结构、Focal Loss 与评估指标定义保持一致，便于做受控比较。
