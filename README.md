# Multi-Direct-OPD

本次实验研究两组 Teacher 的 RL-induced Policy Shift 是否互补，以及固定等权融合能否改善 Student 的迁移效果。训练方法采用 Dense Token-level Direct-OPD，训练与评测代码基于 S2D-OPD。

## 方法与实验矩阵

Student 生成响应，并在每个有效位置保留原始有序 Top-16 候选。每组 Teacher 的 Pre-RL 和 Post-RL checkpoint 对同一组候选评分，取 Post-RL 与 Pre-RL 的 log-prob 差作为该组 Policy Shift。E3 在相同候选坐标上等权融合两组 Shift。Dense Reward 为 Shift 与 Student Top-16 概率权重的乘积，并停止梯度。Actor 使用初始 Student 作为 KL 参考。

Student 为 Qwen3-1.7B。

| 实验 | 训练信号 |
|---|---|
| E0 | 初始 Student，直接评测 |
| E1 | Pair 1 · DeepSeek-R1-Distill-Qwen-1.5B → JustRL-DeepSeek-1.5B |
| E2 | Pair 2 · OpenMath-Nemotron-1.5B → QuestA-Nemotron-1.5B |
| E3 | Pair 1 和 Pair 2，固定 0.5 / 0.5 |

当前 Student-Vocabulary Baseline 要求普通 Student 候选 ID 在启用的 Teacher 词表中具有同一 ID 语义。显式登记的控制事件单独处理。必需评分缺失、不兼容或非有限时拒绝更新。正式入口禁用 S2D Selective Supervision。

### 一步训练如何得到 Reward

```mermaid
flowchart TD
    A["Student rollout"] --> B["原有序 Top-16 候选与 Student 权重 q"]
    B -->|"E1 或 E3"| C["Pair 1 · 共用上下文的 Pre/Post 评分"]
    B -->|"E2 或 E3"| D["Pair 2 · 共用上下文的 Pre/Post 评分"]
    C --> E["Pair 1 Shift"]
    D --> F["Pair 2 Shift"]
    E --> G["E1 取 Pair 1 · E2 取 Pair 2 · E3 取固定等权融合"]
    F --> G
    G --> H["核验本组全部有效候选评分"]
    H -->|"评分齐全且有限"| I["保留候选轴的 Dense Reward"]
    H -->|"缺失、不兼容或非有限"| J["拒绝更新并留下失败记录"]
    I --> K["Dense Actor 更新 + 初始 Student KL"]
```

令 $v_{t,j}$ 为状态 $t$ 的第 $j$ 个 Student 候选，$q_{t,j}$ 为原始 Top-16 log-prob 在候选轴上归一化后的权重。对 Pair $i$，Pre/Post 在同一 Pair-native 前缀上评分，计算：

$$
\Delta_i(t,j)=\log\pi_{i,\mathrm{post}}(v_{t,j}\mid s_{i,t})-
\log\pi_{i,\mathrm{pre}}(v_{t,j}\mid s_{i,t}).
$$

E3 使用 $e=0.5\Delta_1+0.5\Delta_2$；E1、E2 分别使用各自的单组 Shift。候选级训练 Reward 是 $\operatorname{stopgrad}(q\odot e)$。候选 ID、$q$、Shift 和 Reward 对齐在 `[B,T,16]`，有效响应 mask 为 `[B,T]`。不同 Pair 共享原始消息与历史，同组 Pre/Post 共享完全相同的 Teacher 前缀；跨组模板与内部 Token 序列可能不同。

## 运行流程

模型快照和训练 Parquet 就位后，可从仓库根目录按默认参数启动 E3。脚本直接校验本地模型和 tokenizer。E1、E2 可作为脚本的第一个参数传入。

~~~bash
bash scripts/Multi-Direct-OPD.sh prepare-data --input "$RAW_TRAIN_DATASET" --output "$TRAIN_DATASET"
bash scripts/Multi-Direct-OPD.sh E1
bash scripts/Multi-Direct-OPD.sh E2
bash scripts/Multi-Direct-OPD.sh E3
~~~

转换一次训练集，三组共享输出 Parquet。默认入口的 E3 可按[运行手册](docs/TRAINING_RUNBOOK.md#默认参数启动)设置周期采集，输出 Agreement、向量范数和方向等机制指标。E3 相对两条单组对照的解题收益使用独立评测比较。
此入口默认每步 128 题、每题生成 4 条回答，seed 为 42，训练上限为 300 步。训练和验证输出上限分别为 2,048 和 32,768 token。下方是需要登记配置和评测清单的实验流程。

准备 Linux 运行环境、本地固定版本的模型快照、训练数据，以及登记的评测 split。运行依赖包括 PyTorch、Ray、FSDP 和 vLLM。[配置示例](scripts/direct_opd_train.example.json)列出所需字段，[上游环境说明](docs/setup.md)用于参考依赖和数据准备。

| 阶段 | 输入与操作 | 输出或准入条件 |
|---|---|---|
| 1. 模型与 Tokenizer 审计 | 从示例建立配置，核验五套本地快照、控制事件和登记候选域的 Token ID 语义。 | 生成审计清单，登记文件路径与 SHA-256。 |
| 2. 正式训练 | 用相同 Student 初始化、配对 seed、数据设置和有效 Student Token Budget 运行 E1–E3。每个臂与 seed 使用独立 checkpoint 目录。 | 按臂核验 schema 5 准入证据。E1/E2 只要求各自 Pair 完整，E3 需要两个 Pair 均完整。正式运行继续逐批核验。 |
| 3. 独立评测 | E0–E3 共用登记清单。AIME24/25 用于验证，AIME26、HMMT Nov 2025 和 HMMT Feb 2026 用作留出。入口核验 split 的文件哈希、完整题集和每题 32 个请求 seed。 | 保存逐请求结果及 Mean@32。留出使用已选定并冻结的 checkpoint。 |
| 4. 配对比较 | 在相同预算与评测日程下比较 `E3−E1`、`E3−E2`，结合训练中的抽样指标 解释来源差异、互补与抵消。 | 按题与训练 seed 保留配对关系。缺少任一训练臂时报告可用结果和缺失原因，完整 Ensemble 增益仍待验证。 |

以下命令从仓库根目录执行。

~~~bash
export PYTHON_BIN="$(command -v python)"
export PYTHONPATH="$PWD/verl:${PYTHONPATH:-}"

mkdir -p runs
cp scripts/direct_opd_train.example.json runs/e3.json

# 先填写已登记的模型、Tokenizer 和数据路径
"$PYTHON_BIN" -m verl.workers.reward_model.direct_opd_audit runs/e3.json \
  --domain "$AUDIT_DOMAIN" --data-version "$AUDIT_DATA_VERSION" \
  --output runs/tokenizer-audit.json

# 把审计和训练准入清单写入 runs/e3.json，并设置 TRAINING_SEED 和 TOTAL_TRAINING_STEPS
bash scripts/direct_opd_train.sh E3 runs/e3.json

# 设置 EVALUATION_SPLIT、EVALUATION_SEED、EVALUATION_MANIFEST、
# EVALUATION_MANIFEST_SHA256 及唯一的 EXPERIMENT_NAME
# 留出评测另需 EVALUATION_FROZEN_CHECKPOINT 和 EVALUATION_FROZEN_CHECKPOINT_SHA256
bash scripts/eval.sh "$EVALUATION_MODEL_PATH"
~~~

## 研究指标与记录位置

43 项指标保留原编号。下表按研究问题展示，公式、优先级、主辅口径和待确认事项见[指标字典](docs/METRIC_DICTIONARY.md)。

| 想看什么 | 对应指标 |
|---|---|
| 单组 Shift 的幅度与分布 | #1 L1 范数、#2 L2 范数、#3 最大绝对 Shift、#4 标准差、#5 正 Shift 比例、#6 负 Shift 比例、#7 近零比例、#8 Student 加权绝对 Shift、#9 Shift 集中度 |
| 两个 16 维向量的方向、排序和距离 | #10 余弦相似度、#11 Student 加权余弦、#12 Spearman 秩相关、#13 欧氏距离、#14 归一化欧氏距离、#15 幅度比 |
| 两组是否在同一候选上同向 | #16 符号一致率、#17 Student 加权符号一致率。分别报告双正、双负和总一致率 |
| 支持、来源特异性与冲突 | #18 双 Active 支持占比、#19 来源特异支持占比、#20 冲突占比、#21 双不活跃占比、#22 双 Active 概率质量、#23 来源特异概率质量、#24 冲突概率质量、#25 支持并集占比、#26 方向性冲突幅度 |
| 融合信号有多强、抵消多少 | #27 Ensemble L1、#28 Ensemble L2、#29 Ensemble 标准差、#30 抵消比率、#31 Student 加权 Ensemble Reward |
| Student 和训练 Reward 如何变化 | #32 初始 Student KL 漂移、#33 熵变化、#34 策略更新幅度、#35 Reward 均值、#36 Reward 标准差、#37 正 Reward 比例 |
| 下游表现 | #38 Pass@1、#39 Pass@K、#40 Mean@K、#41 投票准确率、#42 有效答案率 |
| 两组在同一候选上的差异 | #43 Cross-Pair Shift Variance，按原 Student 权重计算两组 Shift 的逐候选方差 |

**Agreement 与 Conflict 的分母。** 候选在满足 $|\Delta_i|>\tau$ 时对该组为 Active。#16–17 只在双 Active 上计算。#20、#24 主报全候选冲突占比或概率质量，同时另报双 Active 条件口径。#26 的主口径只聚合双 Active 异号候选，另报未门控敏感性。#30 分开报告 Student 加权的逐候选 L1 抵消和向量整体 L2 衰减。条件分母为空、向量范数过小或评分缺失时按字典记 NA。

**几何量的比较单位。** 所有向量比较使用同一个 Student 状态、同一组有序 Top-16 候选和原始 $q$。正式机制分析逐状态求值，再依次汇总到响应、题目和数据集，报告有效分母与 NA 比例。下游统计以题目为单位。待确认的几何、训练动态与下游定义可输出候选分析，正式结果采用已登记口径。

| 什么时候记录 | 本地数据 |
|---|---|
| 每个成功训练步 | Actor 指标、各来源的加权 Shift 与 Reward、#35–37 的候选级和状态级统计，以及 Teacher 总评分与分侧 RPC 耗时。E3 可在同一步看到 Pair 1、Pair 2 和 Ensemble。 |
| 配置的 E3 周期步 | 通过 `metrics_interval` 和 `metrics_max_states` 启用，从当前训练批抽样记录 Agreement、向量范数、余弦、Conflict、Cancellation 和 Variance。日志附有效状态数和 NA 比例。 |
| 每次独立评测或 checkpoint 离线对照 | 逐请求评测 JSONL 与 #40 Mean@32。#32–34 需要冻结状态上的 checkpoint 对照，#38–39、#41–42 依登记估计器、Sample ID 和答案规则离线计算。 |

本次实验入口默认写本地日志，可启用结构化文件后端。采集与复算命令见[运行手册 · 本地研究指标](docs/TRAINING_RUNBOOK.md#本地研究指标)。

## 仓库结构

~~~text
scripts/
  Multi-Direct-OPD.sh             使用默认参数启动 E1–E3
  direct_opd_train.example.json    模型、审计和正式训练配置示例
  direct_opd_train.sh              已获准的 E1–E3 训练入口
  eval.sh                         独立评测
  convert_fsdp_to_hf.sh            导出 FSDP checkpoint
  prepare_skywork_math.py          准备训练数据
  train_s2d_opd.sh                 训练和评测共用启动器
verl/
  tests/                          CPU/Mock 回归与准入测试
  verl/trainer/                   Hydra 入口及训练 Driver
  verl/workers/actor/             Dense Actor 更新与 KL
  verl/workers/reward_model/      审计、Teacher 评分、准入、指标及恢复
  verl/workers/rollout/           Student 生成与逐请求元数据
docs/
  setup.md                        上游环境和数据准备参考
  TRAINING_RUNBOOK.md              本次实验的配置、准入与运行命令
  EXPERIMENT_PROTOCOL.md           实验矩阵、数据 split 与比较规则
  METRIC_DICTIONARY.md              43 项指标的编号、定义与统计口径
research/
  METHOD_SPECIFICATION.md         当前方法规范与历史设计记录
~~~

## 参考文档

| 文档 | 查什么 |
|---|---|
| [方法规范 · 当前活动方法](research/METHOD_SPECIFICATION.md#当前活动方法student-vocabulary-v1) | Teacher 上下文和候选事件、Policy Shift、Reward 张量与 Dense 更新。 |
| [实验协议 · 当前协议](docs/EXPERIMENT_PROTOCOL.md#当前协议正式准入-schema-5) | 审计、条件准入、E0–E3、登记评测及配对比较。 |
| [运行手册](docs/TRAINING_RUNBOOK.md) | 启动命令、配置示例、schema 5 工件、checkpoint 恢复和本地离线指标。 |
| [指标字典](docs/METRIC_DICTIONARY.md) | 全部 43 项正式编号、精确定义、Core / Secondary、分母、阈值和待确认项。 |

## 验证状态

八卡训练和评测仍待服务器验证。

## 研究与代码来源

训练方法来源于 [Direct-OPD](https://github.com/BytedTsinghua-SIA/Direct-OPD)。工程代码基于 [S2D-OPD](https://github.com/Luli3220/S2D-OPD) 的提交 `af3181b86320a0bf558ba8cf62789af01a60220c`，仓库保留上游[许可证](LICENSE)。
