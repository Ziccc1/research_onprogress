# EIR / Multi-Direct-OPD

基于 [Direct-OPD](https://arxiv.org/pdf/2607.05394) 的多 Teacher 集成隐式奖励蒸馏框架（Ensemble Implicit Reward）。项目在 `Qwen3-1.7B` 的 on-policy rollout 和 Top-16 候选 token 上，计算多个 Teacher 的 post-RL 与 pre-RL log-prob 差（隐式奖励 $\Delta = \log p_{\text{post}} - \log p_{\text{pre}}$），探索从**静态多 Teacher 集成**到基于 Reward Geometry 的**动态 Teacher Pair 选择（Dynamic EIR）**。

## 模型配置

- **Student**：`Qwen3-1.7B`
- **Teacher 池（共 4 个 Teacher，复用对应 Reference，物理最多评分 6 个 checkpoint）**：
  - `1` JustRL-DeepSeek-1.5B（Ref：`DeepSeek-R1-Distill-Qwen-1.5B`）
  - `2` QuestA-Nemotron-1.5B（Ref：`OpenMath-Nemotron-1.5B`）
  - `3` DeepScaleR-1.5B-Preview（共用 `DeepSeek-R1-Distill-Qwen-1.5B`）
  - `4` DeepMath-1.5B（共用 `DeepSeek-R1-Distill-Qwen-1.5B`）

默认模型目录布局为 `models/<模型名>/<revision>`（可通过 `MODEL_ROOT`、`TRAIN_DATASET` 覆盖）。环境配置与数据/模型准备见 [Setup](docs/setup.md)。

## 实验与快速启动

所有默认 Direct-ID 训练均通过 `scripts/Multi-Direct-OPD.sh <ARM>` 从仓库根目录启动，默认训练 300 步、seed 42、每 20 步保存 checkpoint 并评测 AIME24/25（可用 `TOTAL_TRAINING_STEPS`、`SAVE_FREQ`、`TEST_FREQ`、`LOGGER` 覆盖）。

| 实验系列 | 训练臂（`ARM`） | 说明 |
|---|---|---|
| **Dynamic EIR** | `DYNAMIC_EIR`, `DYNAMIC_EIR_MASK` | 同时挂载 4 个 Teacher，常规步仅激活 2 个；按 `TEACHER_SELECTION_INTERVAL`（默认 20）在当前训练批上探测 6 组 Pair 的 state-wise centered cosine，选择均值绝对值最小（最接近正交）的组合于下一步切换。`MASK` 版额外将激活组合中 `cos < -0.2` 位置的隐式奖励置零（保持原 loss 分母与 KL/熵项不变）。 |
| **逐位置 Random 对照** | `RANDOM_TOKENWISE_EIR` | 将当前训练 batch 的 Local Pair 标签在有效位置间随机打乱，精确匹配当批 Pair 和教师用量。随机排列由训练 seed 和全局步数决定。 |
| **逐位置 Soft EIR** | `SOFT_TOKENWISE_EIR` | 每个有效位置用 `softmax(-abs(centered cosine) / τ)` 对六组原始 Pair 平均奖励加权。余弦未定义的 Pair 权重为零，六组均无定义时取均匀权重。 |
| **逐位置 EIR** | `TOKENWISE_EIR` | 每步评分四个 Teacher，在每个有效回复位置选取 Centered Cosine 绝对值最小的 Pair，当步等权平均其原始 Top-16 隐式奖励。并列取最小 Pair ID，六组均无定义时回退至 JustRL + QuestA。 |
| **双 Teacher 对照** | `JUSTRL_QUESTA`, `JUSTRL_DEEPSCALER`, `JUSTRL_DEEPMATH`, `QUESTA_DEEPSCALER`, `QUESTA_DEEPMATH`, `DEEPSCALER_DEEPMATH` | 固定两两组合，等权平均隐式奖励。 |
| **Scaling / 单 Teacher** | `E1`–`E5` | 单 Teacher 基线（`E1`/`E2`）及 2/3/4 Teacher 等权集成（`E3`/`E4`/`E5`）。 |
| **冲突过滤 / 顺序训练** | `E3_CENTERED_COSINE_NEG02`, `E3_CENTERED_COSINE_NEG04`, `JUSTRL_THEN_QUESTA`, `QUESTA_THEN_JUSTRL` | 在 JustRL + QuestA 上按 centered cosine 阈值过滤 loss 位置，或前后半程顺序切换 Teacher。 |

常用启动示例：

```bash
# Dynamic EIR（默认 SwanLab，可通过 TEACHER_SELECTION_INTERVAL 调整探测间隔）
bash scripts/Multi-Direct-OPD.sh DYNAMIC_EIR
bash scripts/Multi-Direct-OPD.sh DYNAMIC_EIR_MASK

# 逐位置 EIR（SwanLab 每步记录各 Pair 占有效位置的比例）
bash scripts/train_tokenwise_eir.sh

# Random、Soft 0.1 和 Soft 0.3 各自放在独立的 8 卡节点
bash scripts/train_random_tokenwise_eir.sh
SOFT_PAIR_TAU=0.1 bash scripts/train_soft_tokenwise_eir.sh
SOFT_PAIR_TAU=0.3 bash scripts/train_soft_tokenwise_eir.sh

# 静态双 Teacher / Scaling 对照
bash scripts/Multi-Direct-OPD.sh E3
bash scripts/Multi-Direct-OPD.sh JUSTRL_DEEPSCALER
```

## 评测与文档

- **权重导出与独立评测**：`scripts/convert_fsdp_to_hf.sh` 导出 HF 权重，`scripts/eval.sh` / `scripts/eval_beyondaime.sh` 运行留出集评测（AIME26、HMMT、BeyondAIME）。
- **详细文档**：[环境与数据准备](docs/setup.md) · [训练运行手册与指标口径](docs/TRAINING_RUNBOOK.md) · [方法规范](research/METHOD_SPECIFICATION.md) · [指标字典](docs/METRIC_DICTIONARY.md)

项目基于 [Direct-OPD](https://github.com/BytedTsinghua-SIA/Direct-OPD) 与 [S2D-OPD](https://github.com/Luli3220/S2D-OPD) 构建，详见 [LICENSE](LICENSE)。
