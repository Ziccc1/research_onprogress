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
| **QuestA + DeepMath KL 调度对照** | `QUESTA_DEEPMATH_CONTROLLED_KL`, `QUESTA_DEEPMATH_ORTHOGONAL_CONTROLLED_KL` | Full Average 和 Orthogonal 各自沿用原有奖励，共用 Half Reward 的逐步 KL 系数。 |
| **QuestA + DeepMath 投影对照** | `QUESTA_DEEPMATH_PARALLEL`, `QUESTA_DEEPMATH_ORTHOGONAL` | 对逐位置中心化后的 DeepMath 奖励做正交分解，将完整的 DeepMath 均值加回所选分量，再与 QuestA 等权融合。 |
| **RQ1 机理对照** | `QUESTA_HALF_REWARD`, `QUESTA_DEEPMATH_SHUFFLED` | Half 将 QuestA 的隐式奖励减半。Shuffled 按 Student 候选排名对齐后，在 batch 内置换 DeepMath 的完整奖励向量，再与 QuestA 等权融合。 |
| **Weak-to-Strong OPD** | `W2S_AVG_3`, `W2S_SUM_3` | Qwen3-4B Student，JustRL、QuestA、DeepMath 每步评分并复用 Reference。分别对三份原始隐式奖励取均值或求和。 |
| **三 Teacher EIR** | `EIR_AVG_3`, `EIR_ANGLE` | JustRL、QuestA、DeepMath 每步评分。Avg-3 等权平均三份原始奖励。Angle 逐位置选择融合向量与两位教师的绝对夹角差最小的 Pair，再平均两份原始奖励。 |
| **Dynamic EIR** | `DYNAMIC_EIR`, `DYNAMIC_EIR_MASK` | 同时挂载 4 个 Teacher，常规步仅激活 2 个；按 `TEACHER_SELECTION_INTERVAL`（默认 20）在当前训练批上探测 6 组 Pair 的 state-wise centered cosine，选择均值绝对值最小（最接近正交）的组合于下一步切换。`MASK` 版额外将激活组合中 `cos < -0.2` 位置的隐式奖励置零（保持原 loss 分母与 KL/熵项不变）。 |
| **逐位置 Random 对照** | `RANDOM_TOKENWISE_EIR` | 将当前训练 batch 的 Local Pair 标签在有效位置间随机打乱，精确匹配当批 Pair 和教师用量。随机排列由训练 seed 和全局步数决定。 |
| **逐位置 Soft EIR** | `SOFT_TOKENWISE_EIR` | 每个有效位置用 `softmax(-abs(centered cosine) / τ)` 对六组原始 Pair 平均奖励加权。余弦未定义的 Pair 权重为零，六组均无定义时取均匀权重。 |
| **逐位置 EIR** | `TOKENWISE_EIR` | 每步评分四个 Teacher，在每个有效回复位置选取 Centered Cosine 绝对值最小的 Pair，当步等权平均其原始 Top-16 隐式奖励。并列取最小 Pair ID，六组均无定义时回退至 JustRL + QuestA。 |
| **双 Teacher 对照** | `JUSTRL_QUESTA`, `JUSTRL_DEEPSCALER`, `JUSTRL_DEEPMATH`, `QUESTA_DEEPSCALER`, `QUESTA_DEEPMATH`, `DEEPSCALER_DEEPMATH` | 固定两两组合，等权平均隐式奖励。 |
| **Scaling / 单 Teacher** | `E1`–`E5` | 单 Teacher 基线（`E1`/`E2`）及 2/3/4 Teacher 等权集成（`E3`/`E4`/`E5`）。 |
| **冲突过滤 / 顺序训练** | `E3_CENTERED_COSINE_NEG02`, `E3_CENTERED_COSINE_NEG04`, `JUSTRL_THEN_QUESTA`, `QUESTA_THEN_JUSTRL` | 在 JustRL + QuestA 上按 centered cosine 阈值过滤 loss 位置，或前后半程顺序切换 Teacher。 |

常用启动示例：

```bash
# JustRL、QuestA、DeepMath 三教师实验
bash scripts/Multi-Direct-OPD.sh EIR_AVG_3
bash scripts/Multi-Direct-OPD.sh EIR_ANGLE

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

### JustRL + QuestA Conflict Flip

在单机 8 卡任务里启动一条新训练曲线。无需等待 MC 结果。

```bash
bash scripts/train_conflict_flip.sh
```

该命令等价于 `bash scripts/Multi-Direct-OPD.sh JUSTRL_QUESTA_CONFLICT_FLIP`。对照为 `JUSTRL_QUESTA`。沿用原模型路径、数据、学习率、batch、评测和日志配置。默认 Qwen3-1.7B、300 步、seed 42，固定 2048 回复窗口和 Adaptive KL，不使用 Critic。请沿用 AVG 作业的环境变量，避免复用其 `EXPERIMENT_NAME`、`CHECKPOINT_DIR` 或 `TRAIN_LOG`。默认实验名为 `direct_opd_JUSTRL_QUESTA_CONFLICT_FLIP_steps300_seed42`。

在有效回复的普通 token 位置，从 Student Top-16 中按概率取前两个普通候选，要求二者全词表概率均 ≥ 0.05。先算原始 AVG。仅当两个教师的 post−pre log-prob 差对这两个候选给出相反排序时，将两个 AVG 值分别改为 `2μ − r`，其中 `μ = (p_a r_a + p_b r_b)/(p_a + p_b)`。均值用 FP64 计算，写回 FP32 后沿用原 Top-16 权重、损失分母和 KL 控制器。其他候选和位置保持原值。训练按严格异号判断，MC 另排除绝对 gap ≤ 1e−6 的数值平局，并要求跨模型字节映射通过。

- `conflict_flip/conflict_rate` 是合格位置中的冲突比例。`changed_fraction` 是所有有效位置中实际改变的比例。`mc_near_tie_conflicts` 统计按 MC 容差会被排除的冲突。
- `weighted_mean_max_error`、`weighted_second_moment_max_error`、`gap_reversal_max_error` 记录逐位置守恒误差。`weighted_reward_delta_l2_ratio` 度量加权奖励改变量相对 AVG 的 L2 范数，不能视为参数梯度变化。以上均在 `conflict_flip/` 下。结合 `actor/adaptive_kl_coef_after` 检查 KL 轨迹。

MC 完成后，在保留原始 `manifest.json` 和 `report/counts.json` 的机器执行以下命令。可加 `--run-dir /path/to/formal`。只读取已有结果，不生成新样本。

```bash
python3 scripts/analyze_conflict_flip_mc.py
```

输出为 MC 运行目录下的 `alignment/alignment.csv` 和 `alignment/alignment.json`。脚本将 Student 原顺序的 gap 转到 J 偏好的 A 减 B，按题计算 `p_A p_B / (p_A + p_B) × Δr_avg × (Q_A − Q_B)`。主结果看随机冲突层 S17，另报 S4 和强冲突层。仅用完整批次，沿用 MC 报告中每臂的实际目标次数（当前为 16 次）。按题配对 bootstrap 3000 次，少于 5 题只报均值。正值表示 AVG 方向的局部一阶收益为正，训练效果仍需和 AVG 实测比较。

### 三教师几何统计

Angle 在 Student Top-16 上逐位置计算 FP32 几何量，余弦截断到 `[-1, 1]` 后求夹角，记录单位为度。任一教师的中心化奖励范数或中心化融合向量的范数不超过 `1e-6` 时，该 Pair 在该位置无效。并列时取最小 Pair ID，三组全无效时使用三教师原始奖励均值。

SwanLab 在 `eir_3/pair_{12,14,24}/` 下每 10 步记录当窗口的整体均值、有效计数和无效率。Angle 还记录选中位置的均值、选中数和选中比例，以及 `eir_3/fallback_ratio`。选中、无效及回退比例以全部有效回复位置为分母。整体均值以该 Pair 几何有效的位置为分母，选中均值以该 Pair 的选中位置为分母。每个 checkpoint 内的 `eir_pair_summary.json` 保存到该步为止的累计计数、总和和均值，续跑时累计接续。

### RQ1 机理对照

```bash
bash scripts/Multi-Direct-OPD.sh QUESTA_HALF_REWARD
bash scripts/Multi-Direct-OPD.sh QUESTA_DEEPMATH_SHUFFLED
```

同口径基线使用 `E2`（QuestA）和 `QUESTA_DEEPMATH`（等权融合）。四组通过 `Multi-Direct-OPD.sh` 启动，默认 Qwen3-1.7B、Adaptive KL、300 步训练、每 20 步验证。Half 仅评分 QuestA 和 Nemotron reference。Shuffled 每步按训练 seed 和全局步数生成随机循环置换，在整个 batch 的有效 token state 间交换完整 DeepMath 奖励向量，再按各 state 的 Student Top-16 排名对齐。每个 donor 恰好使用一次。仅有一个有效 state 时使用原向量。

四组每 10 步在 `rq1/reward/` 记录实际训练奖励的均值、总体标准差、RMS、绝对值 P90/P99/P99.9、逐 state 的 Centered L2 Norm 均值，以及 Student 加权奖励向量的 L2 均值和逐 state 加权奖励均值。同频率记录 `rq1/student/entropy_nats`。已有监控包括 `student/gradient_norm_pre_clip`、`student/kl_to_initial_estimate_nats`、`actor/adaptive_kl_coef_after`、`student/response_length_mean_tokens` 和 `val/aime24_aime25/avg@32`。

### QuestA + DeepMath Raw Projection

```bash
# 两个独立的 8 卡节点各运行一条
bash scripts/Multi-Direct-OPD.sh QUESTA_DEEPMATH_PARALLEL
bash scripts/Multi-Direct-OPD.sh QUESTA_DEEPMATH_ORTHOGONAL
```

两组沿用 `QUESTA_DEEPMATH` 的评分 checkpoint、Qwen3-1.7B 初始化、Adaptive KL 和训练配置，默认用 SwanLab。每个有效 reply state 在相同的 Student Top-16 候选上分别中心化 QuestA（`q`）和 DeepMath（`d`），以 FP64 计算 `α = dot(d, q) / ||q||²`。当 `||q|| ≤ 1e-6` 时，平行分量记为零，正交分量取 `d`。

训练时两组都保留原始 QuestA 奖励，并加回该 state 的完整 DeepMath 均值。两组分别使用 `(r_Q + mean(r_D) + d_parallel) / 2` 和 `(r_Q + mean(r_D) + d_orthogonal) / 2`，再用原有 Student Top-16 概率加权。在同一个 rollout 上，两组在 Student 加权前的逐 state 均值均等于 Full Average 的逐 state 均值。默认实验名包含 `full_mean`，对应独立的 checkpoint 和日志目录。

每 10 步记录 `reward_projection/geometry/` 下的 DeepMath 及两种分量的逐 state 平均 L2，另对 DeepMath L2 非零的 state 记录分量 L2 与 DeepMath L2 的比值均值。Centered Cosine 和投影符号比例统计两个中心化向量的 L2 均大于 `1e-6` 的 state，同时记录不满足条件的比例。`reward_projection/alpha/` 对 QuestA L2 大于 `1e-6` 的 state 记录 α 的均值、中位数、P5/P25/P75/P95/P99 和 `α < -1` 的反转率。`reward_projection/reward/` 记录 Student 加权前的融合 L2 均值、Mean、Std 和有符号 P90/P99/P99.9。`rq1/reward/rms` 和 `rq1/reward/student_weighted_l2_norm_mean` 分别记录原始融合奖励的 RMS 和实际传入优势计算的逐 state 加权向量 L2 均值。

### QuestA + DeepMath Controlled KL

```bash
# 两个独立的 8 卡节点各运行一条
bash scripts/Multi-Direct-OPD.sh QUESTA_DEEPMATH_CONTROLLED_KL
bash scripts/Multi-Direct-OPD.sh QUESTA_DEEPMATH_ORTHOGONAL_CONTROLLED_KL
```

Full Average 沿用 `(r_Q + r_D) / 2`。Orthogonal 沿用 `(r_Q + mean(r_D) + d_orthogonal) / 2`。两组关闭 Adaptive KL，保留对初始 Student 的 KL 惩罚，第 `t` 次 Actor 更新使用 `max(0.5, 2.5 * 0.99 ** t)`。Step 1 使用 `2.475`，Step 161 起使用 `0.5`。断点续训沿用恢复后的全局步数计算系数。

两组默认使用当前 Qwen3-1.7B 初始化、`MODEL_DTYPE=fp32`、seed 42、300 步训练及每 20 步评测，分别写入独立的 checkpoint 和 SwanLab 日志。每步同时记录调度值 `actor/controlled_kl_coef`、Actor 使用的 `actor/kl_coef`，以及相对初始 Student 的 KL 估计 `student/kl_to_initial_estimate_nats`。

### Weak-to-Strong 奖励诊断

```bash
# 在两个独立节点分别执行
bash scripts/Multi-Direct-OPD.sh W2S_AVG_3
bash scripts/Multi-Direct-OPD.sh W2S_SUM_3
```

默认 Student 路径为 `$MODEL_ROOT/Qwen3-4B/3101254bbe4169895668a0e7653c3fd1f313576e`，可用 `ACTOR_MODEL_PATH` 指向集群上的同一 Qwen3-4B 快照。Teacher 池为 JustRL、QuestA 和 DeepMath，每步评分三个 Teacher 和两个不同的 Reference。[Qwen3-4B 快照](https://huggingface.co/Qwen/Qwen3-4B/tree/3101254bbe4169895668a0e7653c3fd1f313576e)

相同 rollout 上，Sum3 的原始融合奖励与 Student 概率加权后的优势均为 Avg3 的三倍，奖励经理直接传递 Dense 奖励，`token_reward_direct` 只乘 response mask。Student 权重在 Top-16 上归一化，自适应 KL 按加权奖励均值的符号调整。

SwanLab 按 `weak_to_strong/topk/` 和 `weak_to_strong/sampled/` 分别记录 `tail/`、`off_support/` 和 `dominance/`。Step 0 来自首次 Actor 更新前的训练 rollout，后续第 10、20、… 步使用对应训练批次的更新前统计。诊断批次的同一次 Teacher forward 同时读出 Top-16 和实际采样 token 的 log-prob。两套统计只计有效回复位置，Student Probability 使用同次 Student 评分的全词表概率。

Tail 对每位 Teacher 及实际的融合奖励记录均值、总体标准差、Fisher excess kurtosis、绝对值分位数及尾部比例。Off-support 按每位 Teacher 的 `max(P_post, P_pre)` 分桶，阈值相等时归入较高的桶，桶内峰度针对绝对奖励。Dominance 使用三个原始奖励的绝对值，分母加 `1e-8`。空桶保留计数，零方差或中位数为零时省略对应的未定义指标。无法取得 Teacher 评分的采样位置在相应指标中计入 `invalid_count`。

## 评测与文档

- **权重导出与独立评测**：`scripts/convert_fsdp_to_hf.sh` 导出 HF 权重，`scripts/eval.sh` / `scripts/eval_beyondaime.sh` 运行留出集评测（AIME26、HMMT、BeyondAIME）。
- **详细文档**：[环境与数据准备](docs/setup.md) · [训练运行手册与指标口径](docs/TRAINING_RUNBOOK.md) · [方法规范](research/METHOD_SPECIFICATION.md) · [指标字典](docs/METRIC_DICTIONARY.md)

项目基于 [Direct-OPD](https://github.com/BytedTsinghua-SIA/Direct-OPD) 与 [S2D-OPD](https://github.com/Luli3220/S2D-OPD) 构建，详见 [LICENSE](LICENSE)。
