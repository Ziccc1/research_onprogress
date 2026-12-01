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
