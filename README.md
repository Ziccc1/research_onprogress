# Multi-Direct-OPD

在 Qwen3-1.7B 的 rollout 上，等权平均多组 teacher 的 post-RL 与 pre-RL log-prob 差，用于 Dense Direct-OPD 训练。

## 双 Teacher 对照

| 训练臂 | Teacher |
|---|---|
| `JUSTRL_DEEPSCALER` | JustRL-DeepSeek + DeepScaleR-1.5B-Preview |
| `DEEPSCALER_DEEPMATH` | DeepScaleR-1.5B-Preview + DeepMath-1.5B |

两臂固定 DeepScaleR，对两个 Teacher 的 log-prob 差各赋 0.5 权重。每批评分三个 checkpoint，包括共用的 DeepSeek-R1-Distill-Qwen-1.5B reference。默认使用相同的 Student 初始化、训练数据和 seed 42。两臂各有独立的实验名、日志和 checkpoint 目录。

在项目根目录运行，两臂默认各训练 300 步，每 20 步保存 checkpoint 并评测 AIME24/25。首次评测在第 20 步，最后一次在第 300 步。

```bash
bash scripts/Multi-Direct-OPD.sh JUSTRL_DEEPSCALER
bash scripts/Multi-Direct-OPD.sh DEEPSCALER_DEEPMATH
```

### JustRL + QuestA 的 Centered Cosine 过滤

两组沿用 E3 的 Teacher、Student 和数据设置。在每个有效回复位置，分别对两位 Teacher 在 Student Top-16 上的 `post − pre` 向量减去各自候选均值，再计算余弦。只有 `cos < 阈值` 的位置从 Actor 的蒸馏、KL 和熵损失中排除。等于阈值或余弦未定义的有效位置保留。

```bash
bash scripts/train_centered_cosine_mask.sh -0.2
bash scripts/train_centered_cosine_mask.sh -0.4
```

默认每组训练 300 步，每 20 步评测 AIME24/25。两组使用独立的实验名和 checkpoint 目录，默认记录到 SwanLab。`training/filtered_state_ratio` 每步记录被屏蔽的位置数除以有效回复位置总数。

## Dynamic EIR

在两个独立作业中从仓库根目录运行。默认每组训练 300 步，使用 SwanLab。实验名包含版本、选择间隔、训练预算和 seed。

```bash
bash scripts/Multi-Direct-OPD.sh DYNAMIC_EIR
bash scripts/Multi-Direct-OPD.sh DYNAMIC_EIR_MASK
```

`TEACHER_SELECTION_INTERVAL` 对应训练参数 `teacher_selection_interval`，默认 20。例如 `TEACHER_SELECTION_INTERVAL=10 bash scripts/Multi-Direct-OPD.sh DYNAMIC_EIR`。探测步为 1、1 + interval、1 + 2 × interval，以已提交的训练步计数。验证频率独立设置。

初始组合为 JustRL + QuestA。每次探测在当步的 Student rollout 和同一组 Top-16 上评分全部四位 Teacher，共用的 reference 只评分一次。在每个有效回复位置上，分别中心化两位 Teacher 的 Top-16 隐式奖励向量，再算余弦。六组中取有符号均值绝对值最小的一组，相同时按 Pair ID 升序选择。零范数位置从两个余弦均值中排除，低于阈值的比例以全部有效回复位置为分母。没有可定义余弦的组合跳过竞选，六组均无定义时沿用当前组合。

探测步用原组合的等权平均奖励训练，Actor 更新成功后提交新组合，下一步生效。普通步只评分激活组合需要的 post 和 reference。Dynamic EIR + Mask 将当步训练组合中 `cos < -0.2` 的位置的整行隐式奖励置零。原 response mask 用于 loss reduction、KL 和熵，adaptive KL 的输入取置零前的加权奖励均值。断点保存下一步的激活组合和累计选择次数，恢复已提交步数后按相同周期继续探测。

Pair ID 的两位数字依次指 Teacher，1 为 JustRL，2 为 QuestA，3 为 DeepScaleR，4 为 DeepMath。`dynamic_eir/active_pair_id` 为当步监督组合，探测步的 `selected_pair_id` 为下一步组合（同一前缀）。每组探测指标在 `dynamic_eir/pair_<ID>/` 下记录 `mean_centered_cosine`、`mean_absolute_centered_cosine`、`fraction_below_neg02` 和 `selection_frequency`。探测步还记录各组的 `mean_euclidean_distance`，即先对每个有效 state 的两个原始 Top-16 隐式奖励向量求欧氏距离，再对 state 等权平均。此指标仅用于监控。选择频率为累计被选次数除以已提交探测次数，同时按 Teacher 记录。Mask 版逐步记录 `dynamic_eir/mask_ratio`。

## Scaling 实验

| 实验 | Teacher | 每批实际评分的 checkpoint 数 |
|---|---|---:|
| E3 | JustRL-DeepSeek + QuestA-Nemotron | 4 |
| E4 | E3 + DeepScaleR-1.5B-Preview | 5 |
| E5 | E4 + DeepMath-1.5B | 6 |

JustRL、DeepScaleR 和 DeepMath 共用 DeepSeek-R1-Distill-Qwen-1.5B，每批只评分一次。QuestA 使用自己的 OpenMath-Nemotron-1.5B。可通过 `training/teacher_scoring_checkpoint_count` 核对上表。 [DeepScaleR](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview) · [DeepMath](https://huggingface.co/zwhe99/DeepMath-1.5B)

E3–E5 默认也训练 300 步，每 20 步保存并评测 AIME24/25。可用 `TOTAL_TRAINING_STEPS`、`SAVE_FREQ` 和 `TEST_FREQ` 覆盖默认值。

```bash
bash scripts/Multi-Direct-OPD.sh E3
bash scripts/Multi-Direct-OPD.sh E4
bash scripts/Multi-Direct-OPD.sh E5
```

## 模型与脚本

沿用 E3 的模型与训练数据。使用默认布局 `models/<模型名>/<revision>`，或设置 `MODEL_ROOT` 和 `TRAIN_DATASET`。新模型可以按以下命令下载。已有环境与数据准备见 [Setup](docs/setup.md)。

```bash
deepscaler_rev=e3f524ce413a296b4d388e7560dd5c82c1c56725
deepmath_rev=e234ce1e7ca64e982a586e97c3411e2f75da9068
hf download agentica-org/DeepScaleR-1.5B-Preview --revision "$deepscaler_rev" \
  --local-dir "${MODEL_ROOT:-models}/DeepScaleR-1.5B-Preview/$deepscaler_rev"
hf download zwhe99/DeepMath-1.5B --revision "$deepmath_rev" \
  --local-dir "${MODEL_ROOT:-models}/DeepMath-1.5B/$deepmath_rev"
```

- `scripts/Multi-Direct-OPD.sh` 启动默认 Direct-ID 训练，支持 E1–E5、双 Teacher 对照和两个顺序训练实验。
- `scripts/direct_opd_train.sh` 启动登记版 E1–E3。配置与复现命令见 [运行手册](docs/TRAINING_RUNBOOK.md)。
- `scripts/convert_fsdp_to_hf.sh` 导出 checkpoint，`scripts/eval.sh` 运行独立评测。

训练与评测默认记录到 WandB。Reward 分布、Student 和效率指标每步记录，Reward Geometry 每 10 步记录。验证保留 `avg@32`、`pass@32` 和逐样本结果。 [指标口径](docs/TRAINING_RUNBOOK.md#wandb-监控)

项目基于 Direct-OPD 与 S2D-OPD。 [Direct-OPD](https://github.com/BytedTsinghua-SIA/Direct-OPD) · [S2D-OPD](https://github.com/Luli3220/S2D-OPD) · [许可证](LICENSE)
