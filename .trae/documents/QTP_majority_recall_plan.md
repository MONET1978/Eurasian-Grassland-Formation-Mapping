# QTP 多数类 Recall 提升方案（仅损失 / 权重 / 早停）

## 1. Summary

在 `MLP_4_hierarchy_QTP1207.py` 上做**训练期**改动，目标是提升多数类“丛生草草地”的 recall，同时以**验证集 Macro-F1 不低于当前基线**为约束（Formation 0.379 / Alliance e2e 0.286）。不改网络结构、不改切分、不改缺失值口径。

当前问题的直接证据（`Results_QTP1207/per_class_hierarchy_formation.csv`）：

| 类别 | precision | recall | support |
|---|---|---|---|
| 丛生草草地（占 80.9%） | 0.940 | **0.248** | 2645 |
| 半灌木和草本荒漠 | 0.327 | 0.945 | 55 |
| 小半乔木和灌木荒漠 | 0.526 | 1.000 | 10 |

即模型能区分多数类（precision 0.94），但被“平衡类权重 + Focal γ=2 + 以加权 val loss 早停”系统性推离多数类。三个杠杆按作用从大到小为：**父模型类权重 → 早停监控指标 → Focal 强度**。

## 2. Current State Analysis

关键代码位置（均已核对）：

- `ExperimentConfig`（L99–130）：已有 `loss/alpha/gamma/use_class_weights`，但 `alpha/gamma` 未暴露 CLI；`use_class_weights` 是全局开关，无法只对 Formation 父模型关闭。
- `FocalLoss`（L636–660）：`alpha` 是**全局缩放**而非 `alpha_t`；`(1-p)^γ` 会额外压低高置信度多数类。
- `compute_balanced_class_weights`（L663–670）：使用 sklearn `class_weight="balanced"`，QTP Formation 上多数类权重约 0.18、最小类约 48，相差约 270 倍。
- `build_criterion`（L673–684）：Focal / CE 共用同一套类权重。
- `train_one`（L731–810）：早停监控 `val_loss`（加权 Focal 损失），对多数类 recall 不友好；无 label smoothing。
- `train_hierarchy`（L863–901）：父模型与所有子模型共用同一个 `cfg`，无法单独调整父模型权重。
- `run`（L1155+）：只保存 test 指标，无 val 指标，无法在“不碰 test”的前提下执行 Macro-F1 约束。
- `parse_args`（L1340–1390）：未暴露 gamma / alpha / 类权重模式 / monitor。

## 3. Proposed Changes

**只修改** `Train_pytorch/scripts/hierarchical_mlp/20261207/MLP_4_hierarchy_QTP1207.py`。`20261203/MLP_4_hierarchy1203_EA.py` 保持不动，确保全欧亚结果可比。

### 3.1 配置与 CLI

在 `ExperimentConfig` 增加（`from dataclasses import replace` 已需补 import）：

```python
class_weight_mode: str = "balanced"      # balanced | sqrt | none
formation_weight_mode: str = "inherit"   # inherit | balanced | sqrt | none
weight_cap: float = 0.0                  # >0 时截断最大类权重（建议 20）
label_smoothing: float = 0.0
monitor: str = "val_loss"                # val_loss | val_acc | val_macro_f1
```

`parse_args` 新增并写入 cfg：

```text
--class-weight-mode {balanced,sqrt,none}      默认 balanced
--formation-weight-mode {inherit,balanced,sqrt,none}  默认 inherit
--weight-cap FLOAT                            默认 0（不截断）
--gamma FLOAT                                 默认 2.0
--alpha FLOAT                                 默认 0.25
--label-smoothing FLOAT                       默认 0.0
--monitor {val_loss,val_acc,val_macro_f1}     默认 val_loss
```

**为什么**：把当前写死的三个偏置来源变成可消融开关，且默认值完全复现基线。

### 3.2 类权重模式

将 `compute_balanced_class_weights` 替换为：

```python
def compute_class_weights(y, num_classes, mode="balanced", cap=0.0):
    w = np.ones(int(num_classes), dtype=np.float32)
    present, counts = np.unique(np.asarray(y), return_counts=True)
    if present.size:
        if mode == "balanced":
            w[present] = len(y) / (present.size * counts)
        elif mode == "sqrt":
            w[present] = 1.0 / np.sqrt(counts)
            w[present] *= present.size / w[present].sum()   # 仅在场类均值=1
        elif mode == "none":
            pass
        else:
            raise ValueError(f"未知 class_weight_mode: {mode}")
    if cap and cap > 0:
        w = np.minimum(w, float(cap))
    return w
```

`train_one` 改为按 `cfg.class_weight_mode` / `cfg.weight_cap` 计算权重。

**为什么**：`sqrt` 把 270× 的权重差压到约 16×，是“提多数类 recall 但尽量不牺牲 Macro-F1”的中间档；`none` 给出 OA 上界参照。

### 3.3 父模型单独设权重

`train_hierarchy` 中仅对 Formation 父模型使用覆盖配置：

```python
parent_cfg = cfg
if cfg.formation_weight_mode != "inherit":
    parent_cfg = replace(cfg, class_weight_mode=cfg.formation_weight_mode)
formation_model, hist = train_one(..., parent_cfg, ...)
```

子模型继续用 `cfg`。

**为什么**：当前的 270× 权重主要惩罚父模型；子模型内部类别数少、长尾更可控。只放开父模型可精准提升路由到“丛生草草地”的比例，而不破坏 Alliance 子模型对稀有类的识别。

### 3.4 Focal / CE 可调

- `FocalLoss.__init__` 增加 `label_smoothing`；one-hot 后执行 `y = y*(1-eps) + eps/K`。
- `build_criterion` 增加 `label_smoothing` 参数；CE 直接传 `nn.CrossEntropyLoss(weight=..., label_smoothing=eps)`。
- `alpha/gamma` 从 cfg 透传（当前已透传，仅补 CLI）。

**为什么**：γ 从 2 降到 1 或改用 CE 是第二个去偏置杠杆；label smoothing 只作为最后一档微调，默认关闭。

### 3.5 早停监控改为可配置

- `eval_loss_accuracy` 扩展为 `eval_loss_metrics`，额外返回 **val macro-F1**（`f1_score(..., average="macro", zero_division=0)`，只在 val 中出现的类上平均；val 仅 1,635 样本，开销可忽略）。
- `train_one` 按 `cfg.monitor` 选择 best state：`val_loss` 越小越好，`val_acc` / `val_macro_f1` 越大越好；`ReduceLROnPlateau` 仍以 `val_loss` 调度，保持学习率行为不变。
- `history` 增加 `val_macro_f1`，日志同时打印 monitor 值。

**为什么**：当前 best checkpoint 是“加权损失最小”，与多数类 recall 目标不一致；改为 val Macro-F1 可在不牺牲少数类整体表现的前提下选择更均衡的 epoch。

### 3.6 验证集指标落盘（用于约束，不看 test）

`run` 中训练完成后、评估 test 之前：

- 对 `split == "val"` 计算 hierarchy 的 Formation 与 Alliance e2e 预测；
- 调用现有 `compute_metrics`，写入 `metrics_val.json`（不写图、不写 per-class 文件）；
- 日志输出 val 的 Formation/Alliance Macro-F1 与多数类 recall（`np.bincount(y_true).argmax()` 对应类）。

**为什么**：让“Macro-F1 不降”的选型在验证集上完成，避免用 test 反复挑模型造成泄漏。`config.json` 会自动记录新增字段。

## 4. 实验矩阵（同一 split=stratified、seed=42、missing-policy=drop）

| 编号 | 关键参数 | 目的 |
|---|---|---|
| R0 | 现有基线（已跑完） | 参照：Formation Macro-F1 0.379 / e2e 0.286 |
| R1 | `--formation-weight-mode none` | 只放开父模型权重 |
| R2 | R1 + `--monitor val_macro_f1` | 再换早停指标 |
| R3 | `--class-weight-mode sqrt --weight-cap 20 --monitor val_macro_f1` | 全模型软权重 |
| R4 | `--loss cce --class-weight-mode none --monitor val_macro_f1` | 多数类 recall 上界参照 |
| R5（可选） | R1–R4 最优 + `--label-smoothing 0.05` | 校准微调 |

命令模板：

```bash
PY=/opt/miniconda3/envs/grassland_pytorch/bin/python
S=Train_pytorch/scripts/hierarchical_mlp/20261207/MLP_4_hierarchy_QTP1207.py
$PY $S --formation-weight-mode none --monitor val_macro_f1 \
  --out-dir Train_pytorch/Results_QTP1207_R2 --device mps
```

每次运行约 4–5 min（基线 247 s）。

## 5. 选型规则（决策完整）

在 **val** 上执行，test 只报告一次：

1. 硬约束：Formation Macro-F1 ≥ 0.379 − 0.01，且 Alliance e2e Macro-F1 ≥ 0.286 − 0.01；
2. 满足约束的 arm 中，按“丛生草草地 recall 最大 → Formation OA 最大”排序；
3. 若无 arm 满足，则选 R2 并如实报告“提高多数类 recall 必须以 Macro-F1 下降为代价”，不宣称提升；
4. 报告选中的 arm 的 test 指标，并附 R4 作为 OA 上界参考。

**预期（待验证的假设，不是结论）**：R1 的多数类 recall 可能升至 0.6–0.8、OA 明显上升；若 Formation Macro-F1 跌幅超过 0.01，则回退到 R3 或 `weight_cap=20` 的中间档。

## 6. Assumptions & Decisions

- 只改 QTP 脚本；全欧亚脚本不改，保证与 20261207 结果可比。
- 本轮不做空间切分、不做缺失值插补、不做结构加宽、不做推理期先验/阈值校准（这些留到下一轮）。
- `monitor=val_macro_f1` 的 macro 在“验证集中出现的类”上平均；与测试集全类 macro 可能略有差异，报告中需注明。
- 类别权重与 Focal 仍可同时使用（可消融），但 `none`/`sqrt` 档位下不再有 270× 极端权重。
- 所有 arm 固定 seed、split、缺失口径，只变目标函数相关参数。

## 7. Verification

1. `python -m py_compile` 通过。
2. 冒烟：`--smoke --formation-weight-mode none --monitor val_macro_f1` 能跑通，`config.json` 含新字段，`history_*.json` 含 `val_macro_f1`。
3. 权重函数单测（内联 5 行）：`balanced` 与旧实现一致；`sqrt` 在 present 类上均值=1；`cap` 生效；`none` 全 1。
4. R1 全量运行：`metrics_val.json` 存在；val 多数类 recall > 0.248；Formation OA > 0.353；满足第 5 节约束。
5. 对照检查：R0 与 R1 的 `split_assignment.csv` 完全一致（同一 seed/split），确保差异只来自损失/权重/早停。
