# 运行手册

## 默认参数启动

默认从 `models/<模型名>/<commit SHA>/` 加载模型，从 `datasets/train/skywork-or1-math-dapo-original.parquet` 读取训练数据。支持用 `MODEL_ROOT` 和 `TRAIN_DATASET` 环境变量指定服务器路径。

~~~bash
bash scripts/Multi-Direct-OPD.sh
~~~

默认 E3，也可以传入 E1–E5 或 [README 中列出的训练臂名称](../README.md#实验与快速启动)。每步 128 题，每题 4 条回答，默认 8 卡、seed 42。默认训练 300 步，每 20 步保存 checkpoint 并评测 AIME24/25。训练和验证输出上限分别为 2,048 和 32,768 token。此入口直接核对本地模型、tokenizer 和训练数据，使用步数上限和独立的 checkpoint 目录，无需填写实验配置、审计清单和准入 JSON。

默认入口沿用 S2D 的直接 ID 评分。日志会打印 `Dense Teacher scoring contract: s2d-direct-ids-v1`。每个状态的 Teacher 前缀来自 Student 的有效输入和已采样历史，保留 Student Position IDs。Teacher 在前缀末位置用原 Student Top-16 ID 读取 log-prob。Qwen3 的 `151667` 按同编号输出列处理，采样到该 ID 后，后续状态仍把原编号作为历史输入。词表越界、评分缺失或非有限分数会拒绝更新。这个设置只验证数值索引和评分，跨模型 ID 的 Token 语义仍可能不同。

默认入口按完整轨迹分配 Teacher rank。每条轨迹对每个 Teacher checkpoint 做一次因果前向，按有效响应位置分块在 FP32 中计算完整词表的 `logsumexp`，返回原始 Top-16 对应的分数。前向按统一宽度限制每个 micro-batch 的填充 Token 数，各 rank 执行相同数量的 FSDP 前向。Driver 按原批次顺序校验并合并张量。成功批次保留评分回执，评分失败会随 JSONL 保存已返回的分数与失败码张量（同名 `.pt`）。服务器首步耗时和峰值显存需实测。

评分契约参与 checkpoint 恢复校验。从旧版默认入口切换时，给每个臂设置新的 `EXPERIMENT_NAME`，使用新的 checkpoint 目录。E1–E3 对照应使用同一评分契约。

## 顺序 Teacher 对照

两个方向均从初始 Student 连续训练 300 步。第 150 步使用第一组 Teacher，第 151 步切到第二组。两组模型在启动时加载，每步只评分当步 Pair 的 Pre/Post 两侧。训练配置、评分契约和评测设定与 E1–E3 一致。

~~~bash
# 配置与已完成 E1–E3 配对的 TRAINING_SEED、数据和验证设置
TOTAL_TRAINING_STEPS=300 bash scripts/Multi-Direct-OPD.sh JUSTRL_THEN_QUESTA
TOTAL_TRAINING_STEPS=300 bash scripts/Multi-Direct-OPD.sh QUESTA_THEN_JUSTRL
~~~

默认目录按实验臂和 seed 分开。若覆盖 EXPERIMENT_NAME 或 CHECKPOINT_DIR，为每个方向分配独立路径。每次运行额外保存 global_step_150，清理 checkpoint 时保留它及 global_step_300。从本臂存档恢复时，依据已提交步数选择下一步 Teacher，并恢复 Actor、Optimizer、Scheduler、KL 系数、RNG 和数据游标。日志中的 training/active_teacher_pair 为当步 Pair，training/effective_student_tokens 为累计有效 Student Token，两段各自的消耗可由第 150 和第 300 步累计数计算。正式比较使用同一独立评测协议下的第 300 步 checkpoint。

## 登记实验

适用 student-vocabulary-v1 和训练准入 schema 5。八卡训练和正式评测仍待验证。以下命令从 S2D-OPD 根目录执行，使用同一个锁定的 Bash/Python 环境。

~~~bash
export PYTHON_BIN=/path/to/locked/python
export PYTHONPATH="$PWD/verl"
mkdir -p runs
cp scripts/direct_opd_train.example.json runs/e3.json
~~~

示例给出已讨论的固定模型路径和待核对的控制绑定。填写各快照的 model、tokenizer、revision，锁 Student Qwen3-1.7B、Pair 1 R1-Distill → JustRL、Pair 2 OpenMath-Nemotron → QuestA-Nemotron。逐 checkpoint 核对控制事件 event、token_id、piece、evidence。EOS、EOT、BOS、PAD、Think 分别登记。Student PAD 若也是备用 EOS，实际采样可以用它结束生成，候选计分仍以 PAD 不可评分为准。Teacher EOS/PAD 同 ID 仅按明确登记的 EOS 事件接收 EOS 映射。没有单 Token Think 的 Pair 保持 Unsupported。原生模板已开启 Think 时，重复的 Student Think 起始记录失败。

## Stage 1 · 真实 Tokenizer 审计

1. 核对本地 tokenizer.json、tokenizer_config.json、模板、config.json、generation_config.json、权重和索引。审计读取权重文件计算内容哈希，无模型 Forward。
2. 固定 Token-ID 域 JSONL 和数据版本。每行保存原始有序消息、已生成历史 IDs 和该状态真实有序 Top-16。可用登记的已有轨迹或批准的 Tokenizer 用例，后者只检验契约。数据形状如下。

~~~json
{"messages":[{"role":"user","content":"Find x."}],"history_ids":[],"candidate_ids":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}
~~~

3. 生成不可变记录并登记打印的 SHA-256。输出只允许新建。

~~~bash
"$PYTHON_BIN" -m verl.workers.reward_model.direct_opd_audit runs/e3.json \
  --domain /path/to/token-id-audit-domain.jsonl --data-version registered-v1 \
  --output runs/tokenizer-audit.json
~~~

Stage 1 schema=1 绑定 contract、top_k、source_sha256、五个 artifacts（student、pair_1_pre/post、pair_2_pre/post）、controls、mapping、audit_data、domain_coverage。artifact 含 revision、snapshot_sha256、weights_sha256、tokenizer_sha256、config_sha256、chat_template_sha256、generation_config_sha256。mapping 按 Pair 记录普通 Identity 数、排序 ID 哈希、显式控制映射和已定义词表 Unsupported 及原因。未知 logits 列未定义 Token String，样本中命中按 UNKNOWN_STUDENT_ID。coverage 记录各 Pair 和 joint 的 states、complete_states、candidates、mapped_candidates。运行 JSON 的 tokenizer_audit 填写以下对象。

~~~json
{"manifest":"runs/tokenizer-audit.json","sha256":"REGISTERED_SHA256","audit_domain":"/path/to/token-id-audit-domain.jsonl"}
~~~

普通 ID 须两边存在相同 BPE piece 和同语义的 Decoder/BPE 配置。控制事件必须出现在 tokenizer.json 的 added_tokens；角色依据合并 tokenizer_config.json、special_tokens_map.json、模型与生成配置，显式配置与名称冲突时拒绝。各 Pair 模板独立；Pre/Post 共用完全相同的 Prefix、历史、候选、attention 和 positions。跨组模板差异仍是实验控制和局限。

## Stage 2 · E0–E3

| Arm | 入口 | 评分 |
|---|---|---|
| E0 | scripts/eval.sh + 原始 Student HF 路径 | 初始基线 |
| E1 | scripts/direct_opd_train.sh E1 | Pair 1 两侧 |
| E2 | scripts/direct_opd_train.sh E2 | Pair 2 两侧 |
| E3 | scripts/direct_opd_train.sh E3 | 两组全部四侧，固定 0.5/0.5 |

从训练示例 JSON 复制各 arm 配置，并把 `dataset` 指向正式训练 Parquet。示例的 `prompts=128` 和 `responses=4` 对应每步 512 条训练回答。已有配置若包含 `training_prompts`，该字段优先。训练输出上限默认为 2,048 token，验证输出上限为 32,768 token。所有训练组共享 Student、数据、每步题数和回答数、步数、有效 Token 上限、配对 Training Seed、优化设置和评测安排。以下设置模式用本地 Tokenizer 和 Parquet 在 CPU 生成 JSON。输出 `training_settings` 和 `training_domain_sha256`，后者绑定首 epoch 经采样、模板处理和落尾后的实际题序、消息与 Token IDs。启用 shuffle 时需登记数据 seed。

~~~bash
export TRAINING_SEED=REGISTERED_INTEGER
export TOTAL_TRAINING_STEPS=APPROVED_INTEGER
DIRECT_OPD_PRINT_SETTINGS=True bash scripts/direct_opd_train.sh E3 runs/e3.json
~~~

每个训练配置的 admission 填对象 {"manifest":"runs/e3-acceptance.json","sha256":"REGISTERED_SHA256"}。训练清单使用 schema 5。生成当前源码对应的 tokenizer 审计和配对设置，再签发训练清单。

| 字段 | 值 |
|---|---|
| schema, arm, approved, contract, top_k | 5、E1/E2/E3、负责人批准 true、student-vocabulary-v1、16 |
| tokenizer_audit_sha256, source_sha256, dataset_sha256 | Tokenizer 审计文件 SHA、当前源码内容 SHA、正式训练 Parquet SHA |
| max_input_tokens, teacher_micro_batch_size, training_settings, training_domain_sha256 | 前两项与训练配置一致，后两项使用打印输出 |
| artifacts | 登记 Student 和两个 Pair 的四侧完整快照身份，所有臂均核对五个快照。覆盖准入的评分要求仍按各臂独立判断。 |
| evaluation_manifest_sha256 | E0–E3 共用的独立 Evaluation 清单 SHA-256。 |
| budget | training_seeds 至少三个不同整数；training_steps、max_effective_student_tokens、prompts_per_step、responses |
| evidence.pairing | 填写配对文件的 `{path,sha256}`，路径可相对训练清单。所有训练臂共用配对文件，登记 `passed=true`、`dataset_sha256`、`training_domain_sha256`、`budget`、`training_settings` 和 `evaluation_manifest_sha256`。训练入口比对这些值，创建 loader 后复算实际数据域摘要。 |

审批和证据签发由研究流程管理。哈希绑定实际文件内容。按 arm/已登记 seed 执行，配置引用真凭据后才允许正式启动。

~~~bash
bash scripts/direct_opd_train.sh E1 runs/e1.json
bash scripts/direct_opd_train.sh E2 runs/e2.json
bash scripts/direct_opd_train.sh E3 runs/e3.json
~~~

每个 arm/seed 使用独立 CHECKPOINT_DIR。预算按 training/effective_student_tokens 记录；下一整批超限时退出，实际消耗可能小于上限。Ref 使用初始 Student 快照和 low_var_kl。各 Actor/Ref rank 复验实际加载目录内容，检查 HF 加载报告，并在训练前比对加载后的 Tokenizer 和模型语义 Config 回执。准备更新时摘要覆盖实际候选、优势、各 logp、位置、Attention、温度与当步 KL 系数。评分失败批输出 failed_step_*_*.jsonl；apply 开始后进程故障需停止全组，从最近完整已发布存档恢复。沿用同配置/数据/模型/预算/seed 重启。

正式训练要求开启 Initial Student KL 和 Adaptive KL，保持 `adaptive_kl_loss_reward_key=delta_opd/weighted_reward_mean`。原 Controller 使用有效候选的有符号 Reward 均值。43 项研究诊断不写入训练状态。

### 独立 Evaluation

验证集为 AIME24/25。留出集按 AIME26、HMMT Nov 2025、HMMT Feb 2026、BeyondAIME 的顺序读取，用已选并冻结的 HF 路径及 snapshot_sha256。随仓 Parquet 已用 PyArrow 21 核对读取。每题 32 个唯一 Sample Index/请求 seed，按布尔 acc 算 Mean@32。八 DP rank CPU Smoke 每题分到各 rank 四个不同的 sample index，真实八卡需验请求和评分行。正式 Pass@K、主要检验、阈值和 checkpoint 选择由负责人登记。E0 直接用原 Student HF 快照，训练组可用下例导出。

负责人为 E0–E3 签发同一个 `schema: 1` Evaluation 清单。顶层 `splits` 包含 `validation` 和 `heldout`。每个 split 登记 `dataset_sha256`（按 loader 文件顺序）、`prompt_keys`（整个题集，由 `stable_prompt_key(data_source, raw_prompt)` 生成）、`base_seed`、`request_seeds`（32 项，按 Sample Index，沿用现有 `(base_seed + index) % 2**31`）。入口在读评测数据前核对字节哈希和 base seed，在生成前核对各请求实际 seed，最后核对题键全集与评分行。输出记录同一清单 SHA，汇总配对时可复核。保留 `TEST_DATASET` 路径覆盖以支持服务器部署，内容和顺序必须与清单一致。

将已有的三套留出评测扩为四套时，在 `heldout.dataset_sha256` 末尾追加 `eval/beyondaime.parquet` 的 SHA-256，在 `heldout.prompt_keys` 加入用该文件 `data_source` 和 `prompt` 计算的 100 个题键，再更新 `EVALUATION_MANIFEST_SHA256`。使用旧清单复跑三套留出评测时，可通过 `TEST_DATASET` 指定原文件列表。

~~~bash
"$PYTHON_BIN" -m verl.model_merger merge --backend fsdp \
  --local_dir /path/to/global_step_N/actor --target_dir /path/to/student_hf
EVALUATION_SPLIT=validation EVALUATION_SEED=REGISTERED_INTEGER \
  EVALUATION_MANIFEST=runs/evaluation.json EVALUATION_MANIFEST_SHA256=REGISTERED_SHA256 \
  EXPERIMENT_NAME=unique-validation-name bash scripts/eval.sh /path/to/student_hf
~~~

留出用 EVALUATION_SPLIT=heldout，另设 EVALUATION_FROZEN_CHECKPOINT 和 EVALUATION_FROZEN_CHECKPOINT_SHA256。两条主对比为 E3−E1、E3−E2，共用训练 seed 及 per-prompt 评测日程。缺对照无法完成完整 H4。显著性推断按题聚类。八卡训练和独立评测仍需在实验服务器验证。

## WandB 监控

| 指标 | 频率与口径 |
|---|---|
| `implicit_reward/<teacher 或 average>/{mean,std,p1,p5,p50,p95,p99}` | 每步。汇总本批所有有效 student state 上对齐的 Top-K log-prob 差，采用未乘 student 概率的隐式 Reward。Std 使用总体标准差。 |
| `reward_geometry/<teacher_a>__<teacher_b>/*` | 每 10 步。Cosine 和 L1 Cancellation 逐 state 计算后取均值。Centered 在各 teacher 向量内减去该 state 的候选均值。Sign Agreement 的分母为双方都非零的候选。分母为零时跳过相应观测。 |
| `reward_geometry/across_teachers_variance` | 每 10 步。每个对齐候选在 teacher 维度上的总体方差，再对有效 state 和候选取均值。 |
| `student/*` | 每步。Entropy 来自 student 全词表前向，KL 是对初始 student 的 sampled-token k3 估计。Policy Loss 记录实际优化目标，Gradient Norm 取裁剪前值，PPO Clip Fraction 沿用现有指标。长度与截断复用 vLLM 的生成 token 数和 `length` 结束原因。 |
| `efficiency/*` | 每步。Forward Wall Time 含 RPC 和收包，teacher post-RL、teacher pre-RL 和初始 student 分开记录。共享 ref 只计一次。累计 GPU Hours 为训练 step wall time 乘分配 GPU 数并换算成小时，范围为 rollout 到 actor update，累计值随 checkpoint 保存。 |
| `val/<benchmark>/{avg@32,pass@32}`、`val/samples@32` | 每次验证。用每题实际生成的 32 条结果计算，WandB 表保留逐样本预测与正误等元数据，完整生成文本保存在本地 JSONL。 |

本地离线命令从 S2D-OPD 根目录运行，并使用项目 Python 环境。

~~~bash
export PYTHONPATH="$PWD/verl:${PYTHONPATH:-}"
python -m verl.workers.reward_model.direct_opd_metric_report evaluation \
  /path/to/official_eval_rows.jsonl /path/to/metric_report.json
python -m verl.workers.reward_model.direct_opd_metric_report checkpoints-from-models \
  /path/to/frozen_states.jsonl /path/to/checkpoint_report.json \
  --current /path/to/current_hf --initial /path/to/initial_hf \
  --previous /path/to/adjacent_hf
~~~

- `evaluation` 默认只汇总 #40。负责人登记后再传 #38 的 `--pass1-index` 或 `--pass1-empirical`，#39 的 `--pass-k`（默认组合估计）或同时提供 `--fixed-pass-indices`。#41–42 使用登记的 `--answer-field`（规范化字符串）和 `--validity-field`（布尔），或显式批准用 `--nonempty-answer-valid`。投票同时传 `--vote` 和 `--tie`，strict majority 未超过有效票半数记 0，空投票和缺证据为 NA。报告保留所用选项、逐题及 benchmark 层均值、有效数和 NA。
- `frozen_states.jsonl` 每行含 `prompt_key,response_id,state,prefix_token_ids`。预先冻结状态选择。前缀由对应的 prompt token IDs 和截至该位置的 response token IDs 组成。 `checkpoints-from-models` 使用本地 HF 格式快照，CPU 每次加载一个模型，复用同一前缀和词表。临时得分缓存需约 `4 × 状态数 × 词表大小 × checkpoint 数` 字节。 #32 为当前对初始化 KL，#33 为同状态当前减初始化熵，#34 为当前对相邻 checkpoint KL，未给相邻快照时为 NA。已有同域全词表 log-prob 工件也可经 `checkpoints` 子命令汇总。以上是候选分析口径，未获批准的数值不进入正式结论。

## Multi-Direct-OPD 性能和 4K／8K 配置

默认启动仍使用 2K 响应、32K 同步验证和原有精度。下列开关针对本地模型快捷入口，使用新实验目录保存和恢复各组合的 checkpoint。已登记的训练配置应沿用原实验设置。

| 开关 | 用途 |
| --- | --- |
| `OPD_PERF_METRICS=True` | 生成逐步 `OPD_PERF` JSON，记录模式切换、权重同步、Student 前向、Teacher RPC、Driver 摘要及更新投票，另记录各 rank 的 CUDA allocator 阶段峰值。 |
| `OPD_HEAD_CHUNK_ROWS=256` | Student 与 KL Anchor 只投影有效响应的预测位置，每块最多 256 行完整词表。Top‑K 或固定候选 gather 使用同一完整词表，归一化、entropy 和块间权重梯度累加在 FP32 完成，反向按块重新计算 logits。 |
| `OPD_LONG_CONTEXT=True MAX_RESP_LENGTH=4096` 或 `8192` | 配合 chunked head，按 prompt 加 response 配置 Actor、KL Anchor、Teacher 的单轨迹预算。默认 1024 prompt 对应 5120／9216 上下文。 |
| `OPD_TEACHER_RESPONSE_PROJECTION=True` | 在每个 FSDP 前向内保留正常 decoder，只对有效预测位置按块执行 LM head。支持 Qwen2、Qwen3、Llama 的普通文本模型。 |
| `OPD_TEACHER_RESIDENT=True` | 将冻结 Teacher shards 留在 GPU，FSDP1／FSDP2 可用。用 `TEACHER_FSDP_STRATEGY=fsdp` 或 `fsdp2` 调整。可以单独用 `TEACHER_MODEL_DTYPE=bf16` 验证 Teacher BF16，Actor 初始化仍由 `MODEL_DTYPE` 控制。 |
| `OPD_TEACHER_FORWARD_TOKEN_BUDGET`、`OPD_TEACHER_RPC_SEQUENCES_PER_RANK`、`OPD_TEACHER_LOGIT_CHUNK_SIZE` | 独立调整 Teacher 每次前向填充预算、每次 RPC 的每 rank 序列数及有效位置投影块。 |
| `OPD_TEACHER_REUSE_INPUTS=True` | 每步只打包、哈希并发布一次相同 Teacher 输入分片。各 checkpoint 独立评分，rank、revision、完整内容 SHA‑256 和失败码均参与校验。Actor 更新摘要也保持精确 SHA‑256。 |
| `CALCULATE_ROLLOUT_LOG_PROBS=False OPD_ROLLOUT_BF16_SYNC=True` | 省去 rollout 侧所采样 token 的 log-prob。同步的普通 BF16 vLLM 在 gather 前转换大型 DTensor 权重分片，保留每步权重更新。 |
| `FREE_CACHE_ENGINE=False` | 对常驻 rollout 做独立 A/B。训练和 rollout 同时占用显存，首次验证应使用独占节点。权重同步后清空旧 prefix cache。 |

默认 `teacher_rpc_sequences_per_rank=64`、`teacher_forward_token_budget=32768`，`CALCULATE_ROLLOUT_LOG_PROBS` 默认 `False`。这两项只影响打包与并行度，不改变每个 token 的分数。

FP32 oracle 与 GPU 批形变化按容差比较。CPU 用例中，极端 BF16 全词表归一化与 FP64 的差为 0.00629，新的 FP32 归一化在 2e‑6 内。固定候选的合成 OPD 目标与旧 BF16 路径相比，log-prob、advantage 和梯度最大绝对差分别为 0.0421、1.67e‑4 和 0.00202，最小梯度余弦为 0.9633。切换精度或分块投影需要单独记录实验配置。路由复用的 CPU 对照保留逐张量和更新回执的 bitwise 一致性。

### 只有一台八卡 worker 时：保留内联验证

正式训练默认不设置 `OPD_OFFLINE_VALIDATION`（即 False）。保留相同的 32K 上限、每题 32 抽、原 test/save 频率；需要论文 heldout 时按原规则冻结最佳 checkpoint。不要在这台卡上再起一个 evaluator。下面的离线模式是选项，不是默认提速；在同一节点顺序补评时，转换、加载、重复生成都要算入总墙钟。

CPU 复算已归档、已打分的正式 JSONL（不重新生成、不运行判题器）：

~~~bash
python scripts/replay_opd_evaluation.py /archive/0.jsonl --split heldout \
  --manifest /archive/evaluation.json --manifest-sha256 "$REGISTERED_MANIFEST_SHA" \
  --rows-sha256 "$TRUSTED_ARCHIVED_ROWS_SHA"
~~~

两个 SHA 必须来自可信登记/归档收据；不要用当前待检文件临时自算的哈希替代预先封存的摘要。入口核验完整注册题集、每题 32 个唯一请求及其 seed、split、原始行 SHA，按既有二元 `acc` 等权重算逐科 avg/pass@32。它不会自动认定两个不同 checkpoint 或不同解码配置等价；换权重、模板、解码设置、清单就不能代替新生成，换 verifier 则应对原文重新判题。

### 可选：独立 32K 验证

`OPD_OFFLINE_VALIDATION=True` 关闭训练中的同步验证和验证数据加载，并将训练 vLLM 默认上下文设为 prompt 加训练响应长度。KV 预留仍受 `GPU_MEMORY_UTILIZATION` 单独控制，常驻 A/B 在两侧使用相同的利用率预算。用 `SAVE_FREQ` 保留验证所需的步，例如每 20 步。测试可在训练结束后运行，也可在另一独立资源分配上同时运行。评测端沿用登记验证清单、每题 32 个请求 seed、32K 响应上限及 Mean@32。历史内联训练监控与登记评测的逐请求 seed 和汇总口径需分别记录。

~~~bash
# 训练节点
OPD_OFFLINE_VALIDATION=True OPD_LONG_CONTEXT=True OPD_HEAD_CHUNK_ROWS=256 \
  MAX_RESP_LENGTH=8192 SAVE_FREQ=20 OPD_LOCAL_RAY=True \
  OUTPUT_ROOT=/shared/opd-checkpoints EXPERIMENT_NAME=e3-8k \
  bash scripts/Multi-Direct-OPD.sh E3

# 独立评测节点。去掉 --last-step 可只消费当前已发布的 checkpoint。
EVALUATION_SEED=42 EVALUATION_MANIFEST=/shared/evaluation.json \
  EVALUATION_MANIFEST_SHA256=REGISTERED_SHA256 \
  python scripts/eval_opd_checkpoints.py /shared/opd-checkpoints/e3-8k /shared/opd-eval/e3-8k --last-step 300
~~~

评测程序只消费提交标记已发布的非零步，检查模型分片 SHA‑256，先导出 HF 模型目录，再调用已登记验证入口。逐步 `result.json` 记录来源 checkpoint、评测清单和原始请求结果路径。失败可重跑，已成功的同一 checkpoint 和清单会跳过。使用 `--last-step` 时，最终步必须实际发布。验证数据路径、环境及模型文件仍按运行手册前文准备。

### 单机八卡 A/B

在独立 8×H200 141GB 分配中使用相同模型路径、数据与 seed。脚本为每个 run 启动本地 Ray，输出到仓库外的 `/tmp/opd-ab-*`，可用 `--output` 改到共享盘的新目录。

~~~bash
python scripts/benchmark_direct_opd.py --arm E3 --tokens 2048 --steps 6
python scripts/benchmark_direct_opd.py --arm E3 --tokens 4096 --variant projection
python scripts/benchmark_direct_opd.py --arm E3 --tokens 8192 --variant all --order ba
~~~

`--dry-run` 输出两侧参数。默认 `--variant shared-inline` 按相同 32K/32 抽、同等 save/test 计划依次跑完整两侧；只改变 Teacher 的 forward token budget 和每 rank 的 RPC 序列数，不能区分两项的各自贡献。用 `job_wall_s` 比较，不把训练中提前移走的验证当作收益。6 步为入口冒烟，不代表 300 步；正式比较可显式传 `--steps 300` 并核对双方均交付完整 15 个点、相同请求数与质量。

可用 `--variant teacher`、`teacher-bf16`、`transport` 或 `resident` 拆分变量。用 `--variant offline` 对照一次末步内联验证的训练墙钟，同时在独立评测节点记录评测耗时。如果一侧 OOM，脚本会保留退出码与已完成的步，继续运行另一侧。结果表默认跳过第 1 步，报告子阶段中位数、每卡端到端 token/s、vLLM length 截断率、分阶段 allocator 最大值以及全进程 500ms NVML 采样峰值。NVML 峰值包含模型初始化、checkpoint 和 vLLM 独立分配器的显存。

### 单机 8×H200 默认高速路径与实测

`scripts/Multi-Direct-OPD.sh` 与 `scripts/train_s2d_opd.sh` 已默认开启以下单机 8×H200 无损/近无损系统优化（均可通过环境变量覆盖关闭）：

- **Teacher Fast Path**：`OPD_TEACHER_UNSHARDED=True`（每卡常驻完整 1.5B BF16 Teacher，跳过 FSDP AllGather 并启用动态 token-budget 变长组批）、`OPD_TEACHER_CONCURRENT_RPC=True`（唯一 route 并发派发）、`OPD_TEACHER_RESPONSE_PROJECTION=True`、`OPD_TEACHER_REUSE_INPUTS=True`、`OPD_TEACHER_LOGIT_CHUNK_SIZE=2048`、`OPD_TEACHER_FORWARD_TOKEN_BUDGET=65536`、`TEACHER_MODEL_DTYPE=bf16`。
- **Actor / Ref / Rollout 常驻与编译**：`REF_MODEL_DTYPE=bf16`、`REF_PARAM_OFFLOAD=False`、`ENABLE_ACTIVATION_OFFLOAD=False`、`OPD_ROLLOUT_BF16_SYNC=True`、`FREE_CACHE_ENGINE=False`（跳过无释放场景的 `aggressive_empty_cache`）、`VLLM_USE_INDUCTOR=True`、`VLLM_CUDAGRAPH_MODE=FULL_AND_PIECEWISE`、`MAX_NUM_SEQS=64`。`MAX_MODEL_LEN <= 5120` 时默认 `ENABLE_GRADIENT_CHECKPOINTING=False`，长上下文（`> 5120`）默认 `True`；`TEST_FREQ=0` 且无验证时自动收紧 `MAX_MODEL_LEN` 并使用 `GPU_MEMORY_UTILIZATION=0.35`，开启 32K 内联验证时自动使用 `0.48`。
- **CPU 与 Checkpoint 流水线**：`sequence_inputs` 向量化、Teacher/Actor 分片 SHA-256 与 checkpoint manifest 校验多线程并发（`OPD_FAST_MANIFEST_HASH=1`）、`NaiveRewardManager` `batch_decode` + 持久化 `fork` 进程池并行判题（`OPD_FAST_REWARD_MANAGER=1`）并与 `direct_opd_student_log_prob` / `direct_opd_score` 异步重叠。

8×H200（141 GiB）实测对照（Arm `E3`）：

| 场景 | 指标 | Pre-PR#4 | PR#4 (`main`) | 本 PR 默认高速路径 |
|---|---|---:|---:|---:|
| **2K 训练** (`TEST_FREQ=0`, 5 steps) | `timing_s/step` | 58.66s | 48.06s | **36.13s** (**-38.4%** vs Pre-PR#4) |
| **2K 训练** | `direct_opd_score` | 18.52s | 12.36s | **9.28s** (**2.0×**) |
| **2K 训练** | `update_actor` | 12.69s | 12.82s | **7.55s** (**-41.1%**) |
| **2K 训练** | `save_checkpoint` | — | 25.13s | **6.22s** (**4.0×**) |
| **2K 训练** | `wall_tokens_per_s_per_gpu` | 2267.6 | 2750.9 | **3649.5** (**+60.9%**) |
| **4K 训练** (`TEST_FREQ=0`, 4 steps) | `timing_s/step` | — | 107.59s | **75.85s** (**-29.5%**) |
| **8K 训练** (`TEST_FREQ=0`, 4 steps) | `timing_s/step` | — | 187.00s | **161.31s**（关闭 GC 为 **159.87s**） |
| **32K×32 内联验证 + Save** (step 1) | `timing_s/step` | — | 63.19s | **38.24s** (**-39.5%**) |
| **32K×32 内联验证 + Save** (step 1) | `save_checkpoint` | — | 25.24s | **7.06s** (**3.58×**) |
| **32K×32 内联验证 + Save** (step 1) | `val/aime24_aime25/avg@32` | — | 0.4208 | **0.4339** (`0` NaN/Inf, `0` failed) |
