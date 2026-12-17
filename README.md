# 欧亚大陆草地群系分类制图

**Eurasian Grassland Formation Mapping** —— 面向亚欧大陆的 250 m 草地群系（Vegetation Formation）与群丛/联盟（Alliance）层次分类制图。

本仓库包含从 Google Earth Engine 多源遥感特征提取、样点特征落地、层次化深度网络训练评估，到栅格推理制图的完整研究代码。**数据、样点与训练产物均不进入版本库**（见 `.gitignore`），仅保留可复现的代码、元数据规范与研究文档。

---

## 1. 研究目标

1. 构建亚欧大陆草地群系的分类制图体系，实现大尺度（250 m）空间分布制图；
2. 整合多源遥感、气候、地形与土壤变量，构建具有生态学解释力的特征体系；
3. 以层次化深度网络（Formation → Alliance）替代单层平铺分类，尊重植被分类体系的层级约束；
4. 提升分类精度、生态合理性与跨区域泛化能力，并量化分类不确定性。

> 层级关系：**植被型（Formation）⊃ 群系/联盟（Alliance）**。一个 Formation 下含多个 Alliance，禁止把 Alliance 当 Formation 使用。

---

## 2. 技术路线

```
GEE 多源特征提取 (250 m)
        │  352 维特征 × 样点
        ▼
样点特征表 (traindata/EA352_traindata_1215.csv)
        │  17,428 样点 / 7 Formation / 243 Alliance
        ▼
层次化 MLP：Formation 父模型 → 各 Formation 内 Alliance 子模型
        │  Focal Loss + 类别权重 + L2 + Dropout + Early Stopping
        ▼
评估 (OA / Macro-F1 / Kappa / Bootstrap CI / Oracle vs E2E)
        │
        ▼
训练产物（scaler / 层次模型 / metadata）→ HierarchyPredictor 推理制图
```

---

## 3. 目录结构

```
Eurasia_code/
├── GEEcode/                         # Google Earth Engine 特征提取
│   ├── EA_352Features.js            # ★ 当前主用：315 基座 + 37 增强 = 352 维
│   ├── EA_QTP_315Features.js        # 青藏高原样点 315 维（与历史训练表逐列对齐）
│   └── EA_QTP_253Features.js        # 早期 253 维版本（保留作对照）
├── data_processing/                 # GEE 导出批次 → 可训练表的合并与质控
│   ├── EA_QTP_traindata_1117.py
│   ├── EA_QTP_traindata_1202.py
│   └── precision_prcs.py
├── Train_pytorch/                   # 训练、评估与推理
│   ├── requirements.txt
│   └── scripts/
│       ├── hierarchical_mlp/        # ★ 层次化 MLP（按日期分版本）
│       │   ├── hierarchy_core.py    # 共享核心：数据校验/切分/模型/训练/路由/指标/工件
│       │   ├── 20261207/MLP_4_hierarchy_QTP1207.py
│       │   │                        # 青藏高原 R4 固定口径（CE + macro-F1 早停）
│       │   └── 20261215/
│       │       ├── MLP_4_hierarchy1215_EA349.py   # ★ EA352 样点主训练脚本
│       │       └── MLP_4_hierarchy1215_EACA.py    # EA_CA 1207 验证 + 稀有群系 gate
│       ├── dnn/                     # 单层 DNN（PyTorch 对照）
│       └── notebooks/               # 早期流程探索 notebook
├── agents/                          # 研究协作约定（AGENTS.md）与提示词示例
├── figures/                         # 模型架构图等成图素材
├── .env.example                     # 路径配置模板
└── .gitignore
```

**本地仅存、不入库**（均由 `.gitignore` 排除）：`traindata/`（样点与特征表）、`results/`（训练产物）、`doc/`（白皮书与手稿）、`models*/`、`.env`、`.trae/`。

> 三个训练入口脚本只保留「数据常量 + 默认配置 + CLI」，共享逻辑统一放在 `hierarchy_core.py`，修改训练逻辑时只需改这一处。

---

## 4. 特征体系（352 维）

基座 315 维与历史训练表 `EA_CA_traindata1207.csv` 的列集合**完全一致**，可直接复用已训练模型做推理；增强 37 维用于重训与对比实验。

| 组 | 变量 | 列数 | 来源 / 时相 |
|---|---|---|---|
| F01 | AET 实际蒸散 | 14 | TerraClimate，2020–2021 年值 + 2021 月值 |
| F02–F04 | Aspect / DSM / Slope | 3 | SRTM 30 m，静态 |
| F05 | EVI | 23 | MOD13Q1，2022 年 16 天合成 |
| F06 | FPAR | 23 | MOD15A2H，2022 年 8 天 → 16 天 |
| F07 | LAI | 23 | MOD15A2H，2022 年 8 天 → 16 天 |
| F08 | LST 白天地温 | 28 | MOD11A2，2018–2022 年均值 + 2022 年 23 期 |
| F09 | NDVI | 23 | MOD13Q1，2022 年 16 天合成 |
| F10 | PR 降水 | 28 | TerraClimate，2001–2012 + 2018–2021 年值 + 2021 月值 |
| F11 | SOIL 土壤水分 | 14 | TerraClimate，2020–2021 年值 + 2021 月值 |
| F12 | GPP | 23 | MOD17A2H，2023 年 8 天 → 16 天 |
| F13 | SR 地表反射率 | 113 | MOD09A1，2023 年 23 个日期 × 选定波段 |
| B | 物候（NDVI / EVI） | 14 | 2023 年 23 期序列：max/min/amp/int/cv/SOS/EOS |
| B | 光谱指数 | 10 | NDVI/EVI/SAVI/NDMI/NBR/BSI/反照率/TCT 三分量 |
| B | 地形修正 | 4 | 坡向正余弦、TPI、相对起伏 |
| B | 气候派生 | 6 | 2023 年 AET/PR/PET/土壤水/VPD/干燥度 |
| B | 多年稳定性 | 3 | 2019–2023 NDVI 变异系数、线性趋势、年 GPP |

**重要口径约定**

- 基座沿用**原始 DN**（未乘比例因子），与历史点表数值域一致；入模前需按产品比例因子缩放（EVI/NDVI ÷10⁴、LAI ÷10、GPP ×10⁻⁴ 等）。
- 基座存在**继承性时相错配**：植被指数 2022 年、GPP/SR 2023 年、气候 2001–2021 年。这是为兼容既有训练表而保留的历史缺陷，增强轨道才统一到 2023 年。
- SR 仅 113 列（完整年应为 46 期 × 7 波段 = 322 列），缺失部分为历史表口径所致。

---

## 5. 环境与安装

```bash
git clone https://github.com/MONET1978/Eurasian-Grassland-Formation-Mapping.git
cd Eurasian-Grassland-Formation-Mapping

python -m venv .venv && source .venv/bin/activate
pip install -r Train_pytorch/requirements.txt

cp .env.example .env      # 按本机路径修改；.env 已被 git 忽略
set -a; source .env; set +a
```

主要依赖：`torch 2.15`、`scikit-learn 1.9`、`pandas 3.1`、`numpy 2.4`、`rasterio 1.4`（制图阶段）、`matplotlib / seaborn`。设备自动选择 `cuda / mps / cpu`。

---

## 6. 快速开始

### 6.1 特征提取（GEE）

1. 打开 `GEEcode/EA_352Features.js`，把样点表 CSV 上传为 GEE table 资产（上传时**必须指定 `xColumn=X`、`yColumn=Y`**，否则要素无几何、会被 AOI 全部排除）；
2. 将资产 ID 填入 `POINTS_ASSET`；
3. `INCLUDE_ENHANCED = true` 输出 352 列，`false` 输出 315 列基座；
4. Run 后到 Drive 目录 `EA_features_352/` 下载 `EA352_samples_b00..b06.csv`（17,428 点 / 7 批）。

> 采样用 `reduceRegions(first)` 而非 `sampleRegions`：后者只要某波段在该像元被 mask 就整点丢弃，会系统性丢失荒漠样点。

**样点构成**（训练表 17,428 点）：内蒙 7,314、黑吉辽甘肃宁夏 6,728、新疆 3,221、中亚 128、蒙古 37；植被型组 C 草地 14,146、D 荒漠 3,252、F 沼泽 30。

上传用表 `traindata/samples/upload/EA_samples0720_gee.csv`（17,429 行 × 17 列）由原始样点表转换而来：ASCII 列名、X/Y 取原值、剔除 2 行越界坐标；`CoordFlag`（坐标可疑）/ `PixelRows`（重复像元）/ `LabelN`（标签冲突）为质量标记，完整字段映射与已知缺陷见脚本头部注释。

### 6.2 训练与评估

```bash
# EA352 样点主训练脚本
python Train_pytorch/scripts/hierarchical_mlp/20261215/MLP_4_hierarchy1215_EA349.py \
    --data traindata/EA352_traindata_1215.csv \
    --out-dir results/20261215_hierarchy_ea352 \
    --model hierarchy --loss focal --na-policy median --split stratified

# EA_CA 1207 验证脚本（可选 --rare-gates 启用稀有群系 one-vs-rest gate）
python Train_pytorch/scripts/hierarchical_mlp/20261215/MLP_4_hierarchy1215_EACA.py \
    --data traindata/EA_CA_traindata1207.csv \
    --out-dir results/20261215_hierarchy_eaca1207 \
    --na-policy median

# 青藏高原 R4 固定口径（每次运行自动追加时间戳）
python Train_pytorch/scripts/hierarchical_mlp/20261207/MLP_4_hierarchy_QTP1207.py \
    --data traindata/QTP_traindata1207.csv
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--model` | `hierarchy` / `flat` / `both` |
| `--split` | `stratified`（随机分层）/ `spatial`（按 `--block-deg` 分块的空间切分） |
| `--na-policy` | `drop`（整行剔除）/ `median`（训练集中位数插补）/ `zero`（0 填充） |
| `--smoke` | 冒烟测试：3 epoch + 每类最多 12 样本 |
| `--bootstrap` | 指标置信区间重采样次数，默认 1000 |

### 6.3 推理端加载（HierarchyPredictor）

训练产物（`metadata.json`、`scaler.joblib`、`models/hierarchy/*.pt`）可由 `hierarchy_core.HierarchyPredictor.load(model_dir)` 独立加载，用于后续栅格分块推理；输入特征列顺序须与 `metadata.json` 中的 `feature_columns` 严格一致。

---

## 7. 模型与训练配置

| 项目 | 取值 |
|---|---|
| 结构 | MLP 256–128–64–32，Dense → BN → ReLU → Dropout(0.3) |
| 正则 | L2 = 1e-3（全部 Linear 权重） |
| 损失 | Focal Loss（α=0.25, γ=2.0）+ balanced 类别权重 |
| 优化器 | Adam（lr=1e-3, eps=1e-7）+ ReduceLROnPlateau（×0.5, patience=10） |
| 训练 | batch=64，max epochs=500，early stopping patience=30 |
| 切分 | stratified 7:1:2（test 0.2 / val 0.1），seed=42 |
| 归一化 | StandardScaler（**仅在训练集 fit**） |
| 缺失值 | 默认 `drop`，可选 `median` / `zero`；插补值仅在训练集估计，避免数据泄漏 |

> 上表为 EA349 / EACA 默认配置。QTP1207 为固定 R4 口径：CrossEntropyLoss（无类别权重）、以验证集 macro-F1 早停与选最优权重（学习率调度仍看 val_loss），其余结构相同。

**评估口径**：不只报告 Overall Accuracy，同时给出 Macro-F1、Weighted-F1、Balanced Accuracy、Kappa，并附 Bootstrap（1000 次）置信区间；Alliance 同时报告 **E2E**（父模型预测结果直接路由）与 **Oracle**（给定真实 Formation）两种口径，用于分离"父模型误差"与"子模型误差"。

---

## 8. 实验结果（实际运行）

EA352 样点、`--split stratified --na-policy median`，测试集 n = 3,478：

| 层级 | OA | Macro-F1 | Weighted-F1 | Balanced Acc | Kappa |
|---|---|---|---|---|---|
| Formation（7 类） | 0.576 | 0.511 | 0.577 | 0.703 | 0.465 |
| Alliance E2E（243 类） | 0.256 | 0.220 | 0.237 | 0.339 | 0.242 |
| Alliance Oracle（243 类） | 0.409 | 0.456 | 0.397 | 0.629 | 0.399 |

缺失值策略消融（同一数据与切分）：

| 策略 | 测试集 n | Formation OA | Formation Macro-F1 | Alliance E2E OA |
|---|---|---|---|---|
| median 插补 | 3,478 | 0.576 | 0.511 | 0.256 |
| drop 整行剔除 | 2,747 | 0.502 | 0.483 | 0.237 |
| zero 填充 | 3,478 | 0.498 | 0.417 | 0.221 |

> 以上均为单次随机分层切分的结果，**不代表空间外推能力**；跨区域泛化需用 `--split spatial` 另行评估。`results/` 不入库，上述数字可在本地复跑后由 `metrics.json` 与 `reports.txt` 核对。

---

## 9. 复现约定

1. **特征 schema 是严格契约**：训练与推理的列名、列序、波段数必须一致（315 / 352 二选一，不可混用）。
2. **禁止数据泄漏**：StandardScaler 与中位数插补只在训练集 fit；样本去重与标签冲突处理在切分之前完成。
3. **随机种子固定**（默认 42），每次运行写出 `config.json`、`data_audit.json`、`metrics.json`、`split_assignment.csv`、`run.log`，可逐项核对。
4. **样点质量标记**：坐标可疑（`CoordFlag=2`）、重复像元（`PixelRows>1`）、标签冲突（`LabelN>1`）均带入表中，是否剔除由训练脚本显式决定，不做隐式丢弃。
5. **不虚构结果**：所有指标须来自实际运行产物；观察结果、文献结论与假设需在文稿中明确区分。

---

## 10. 已知限制

- **类别极不平衡**：Alliance 243 类中大量类别样本数 < 10（部分仅 2–5 个），per-class F1 方差极大，Macro-F1 置信区间宽；Formation 层的 沼泽（30 点）、灌草丛（204 点）同样偏少。
- **基座时相错配**：植被指数（2022）与 GPP/SR（2023）不同年，气候变量跨度 2001–2021，可能引入年际噪声；增强轨道已统一到 2023 年，但未回填基座。
- **未缩放 DN 直接入模**：当前训练表使用原始整型 DN，量纲差异靠标准化吸收；若改用物理量，需重训并同步更新推理端。
- **制图端尚未完成全区分块推理与不确定性产品**（当前为样点级评估 + 单幅试验栅格）。

---

## 11. 数据可用性、许可与引用

**数据可用性**：本仓库不包含任何样点表、样点坐标或训练/推理栅格。`traindata/`、`results/`、`models*/` 与 `.env` 均由 `.gitignore` 排除，历史提交中也不存在样点数据文件。复现所需数据请联系作者按数据共享协议获取。

本仓库暂未指定开源许可证；在正式公开数据与成果前请先补充 `LICENSE`。方法学细节、精度评价与制图结果以论文/白皮书为准（相关文档不入库，可向作者索取），论文发表前请勿直接引用本仓库结果。

联系人：Brinley Hong（仓库维护者）。
