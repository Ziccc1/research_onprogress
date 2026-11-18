# 运行手册

适用 student-vocabulary-v1 和正式验收 schema 4。真实五模型、Pilot、八卡和正式 Evaluation 均为 Not Verified。以下命令从 S2D-OPD 根目录执行，使用同一个锁定的 Bash/Python 环境。

~~~bash
export PYTHON_BIN=/path/to/locked/python
export PYTHONPATH="$PWD/verl"
mkdir -p runs
cp scripts/direct_opd_pilot.example.json runs/pilot.json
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
"$PYTHON_BIN" -m verl.workers.reward_model.direct_opd_audit runs/pilot.json \
  --domain /path/to/token-id-audit-domain.jsonl --data-version registered-v1 \
  --output runs/tokenizer-audit.json
~~~

Stage 1 schema=1 绑定 contract、top_k、source_sha256、五个 artifacts（student、pair_1_pre/post、pair_2_pre/post）、controls、mapping、audit_data、domain_coverage。artifact 含 revision、snapshot_sha256、weights_sha256、tokenizer_sha256、config_sha256、chat_template_sha256、generation_config_sha256。mapping 按 Pair 记录普通 Identity 数、排序 ID 哈希、显式控制映射和已定义词表 Unsupported 及原因。未知 logits 列未定义 Token String，样本中命中按 UNKNOWN_STUDENT_ID。coverage 记录各 Pair 和 joint 的 states、complete_states、candidates、mapped_candidates。运行 JSON 的 tokenizer_audit 填写以下对象。

~~~json
{"manifest":"runs/tokenizer-audit.json","sha256":"REGISTERED_SHA256","audit_domain":"/path/to/token-id-audit-domain.jsonl"}
~~~

普通 ID 须两边存在相同 BPE piece 和同语义的 Decoder/BPE 配置。控制事件必须出现在 tokenizer.json 的 added_tokens；角色依据合并 tokenizer_config.json、special_tokens_map.json、模型与生成配置，显式配置与名称冲突时拒绝。各 Pair 模板独立；Pre/Post 共用完全相同的 Prefix、历史、候选、attention 和 positions。跨组模板差异仍是实验控制和局限。

## Stage 2 · 固定 Student-Vocabulary Pilot

- 取登记的 50 题，每题 4 回答。dataset 指向预处理后 Pilot Parquet，prompts=50、responses=4。填写 pilot_seed、tau、epsilon 和唯一的 output。尚未批准的阈值与资源配置为 Pending Approval。
- Student 原始 Top-16 和 q 共用。teacher_micro_batch_size 控制同次前向的状态数，rpc_batch_size 控制每次 RPC 传入状态数。样例微批 1，可增加但需实测。
- 先单独运行预检，随后由实验执行人运行 Pilot。
- 纯诊断 Pilot 只加载登记的 Pilot Parquet。此入口不构造验证集、验证 loader 或评测 reward manager。正式 Evaluation 单独验收登记的评测文件。

~~~bash
"$PYTHON_BIN" -m verl.workers.reward_model.direct_opd_preflight runs/pilot.json
bash scripts/direct_opd_pilot.sh runs/pilot.json
~~~

JSONL 的 `run` 包含源码、审计、数据和评分资源配置、登记 base seed、实际 EOS IDs、vLLM 调用前的有效 `SamplingParams`（除 seed 外）以及 Student Actor 和四个 Teacher 的实际加载回执。每个回执包含 rank、实际本地快照 SHA-256、运行时 Tokenizer 和 Config 指纹。Worker 在回执前检查 HF 加载报告。Student 生成走 Actor→vLLM 权重同步路径，此回执证明 Actor 的加载来源。每条 `student_response` 记录 vLLM 实际提交的 request seed、生成序列和数量、Top-16 ID/logp 和结束原因。另有逐候选、汇总和终止记录。

准入由实际生成长度和首 EOS（含 EOS）重建有效状态，按实际状态数乘 16 重算候选分母并逐坐标核对原 q 和必需 Pair 的有限 Pre/Post/Shift。对已收到的部分 rank 回包写 `teacher_rank_partial`，其余用 `teacher_rpc_failure` 和 failed terminal。对真实目标模型还要验单条/变长批量一致性、显存、耗时、故障注入和配对。

## Stage 3 · E0–E3

| Arm | 入口 | 评分 |
|---|---|---|
| E0 | scripts/eval.sh + 原始 Student HF 路径 | 初始基线 |
| E1 | scripts/direct_opd_train.sh E1 | Pair 1 两侧 |
| E2 | scripts/direct_opd_train.sh E2 | Pair 2 两侧 |
| E3 | scripts/direct_opd_train.sh E3 | 两组全部四侧，固定 0.5/0.5 |

从 Pilot JSON 复制各 arm 配置。训练 prompts 是每步题数，dataset 是正式 Parquet。所有训练组共享 Student、数据、每步题数/回答数、步数、有效 Token 上限、配对 Training Seed、主优化/生成设置及评测安排。以下设置模式用本地 Tokenizer 和 Parquet 在 CPU 生成 JSON，不启动 Ray 或读取模型权重。输出 training_settings 和 training_domain_sha256，后者绑定首 epoch 经采样、模板处理和落尾后的实际题序、消息与 Token IDs。启用 shuffle 时需登记数据 seed。

~~~bash
export TRAINING_SEED=REGISTERED_INTEGER
export TOTAL_TRAINING_STEPS=APPROVED_INTEGER
DIRECT_OPD_PRINT_SETTINGS=True bash scripts/direct_opd_train.sh E3 runs/e3.json
~~~

每个训练配置的 admission 填对象 {"manifest":"runs/e3-acceptance.json","sha256":"REGISTERED_SHA256"}。正式 acceptance schema=4。用当前源码重新生成 Stage 1 审计、Stage 2 Pilot 和配对设置，再签发正式清单。

| 字段 | 值 |
|---|---|
| schema, arm, approved, contract, top_k | 4、E1/E2/E3、负责人批准 true、student-vocabulary-v1、16 |
| tokenizer_audit_sha256, source_sha256, dataset_sha256, pilot_dataset_sha256 | Stage 1 文件 SHA、Stage 1/2 同源码内容 SHA、正式训练 Parquet SHA、登记的 Pilot Parquet SHA |
| max_input_tokens, teacher_micro_batch_size, training_settings, training_domain_sha256 | 前两项与 Pilot 和训练配置一致，后两项使用打印输出 |
| artifacts | 登记 Student 和两个 Pair 的四侧完整快照身份，所有臂均核对五个快照。覆盖准入的评分要求仍按各臂独立判断。 |
| pilot_run | 从批准的 Pilot 配置和运行证据核对并登记 `seed`、`eos_token_ids`、实际 `generation_settings` 和各模型 `rank_counts`。运行记录的五模型回执必须逐 rank 齐全并匹配快照。 |
| evaluation_manifest_sha256 | E0–E3 共用的独立 Evaluation 清单 SHA-256。 |
| budget | training_seeds 至少三个不同整数；training_steps、max_effective_student_tokens、prompts_per_step、responses |
| fixed_domain | {path,sha256} 指向原 Stage 2 Pilot JSONL；路径可相对 acceptance JSON |
| evidence | fixed_domain_coverage、numerical_parity、resources、pairing 各为 {path,sha256}；各证据文件含 passed=true、fixed_domain_sha256 和实际验收记录 |
| pairing 额外字段 | 所有臂复用同一配对文件。登记 `dataset_sha256`、`training_domain_sha256`、`budget`、`training_settings`、`evaluation_manifest_sha256`。实际训练在创建 loader 后复算域摘要，设置涵盖 Actor/Ref/Teacher 精度、rollout dtype 及 checkpoint/评测频率。 |
| numerical_parity / resources 额外字段 | 两份证据各含 `arm`、`source_sha256`、`training_settings`、`pilot_run` 和 `measurements`。前者按该臂各 `pair_N_pre/post` 写 `compared_candidates`、`max_abs_error` 和获准的 `atol`，逐侧验误差。后者写实测 `peak_gpu_bytes` 和获准的 `gpu_budget_bytes`，要求峰值在预算内。 |
| fixed_domain_coverage 额外字段 | arm、contract、tokenizer_audit_sha256、expected_candidates、complete_candidates；均与准入对应统计相符 |

审批和证据签发由研究流程管理。哈希绑定实际文件内容。按 arm/已登记 seed 执行，配置引用真凭据后才允许正式启动。

~~~bash
bash scripts/direct_opd_train.sh E1 runs/e1.json
bash scripts/direct_opd_train.sh E2 runs/e2.json
bash scripts/direct_opd_train.sh E3 runs/e3.json
~~~

每个 arm/seed 使用独立 CHECKPOINT_DIR。预算按 training/effective_student_tokens 记录；下一整批超限时退出，实际消耗可能小于上限。Ref 使用初始 Student 快照和 low_var_kl。各 Actor/Ref rank 复验实际加载目录内容，检查 HF 加载报告，并在训练前比对加载后的 Tokenizer 和模型语义 Config 回执。准备更新时摘要覆盖实际候选、优势、各 logp、位置、Attention、温度与当步 KL 系数。评分失败批输出 failed_step_*_*.jsonl；apply 开始后进程故障需停止全组，从最近完整已发布存档恢复。沿用同配置/数据/模型/预算/seed 重启。

正式训练要求开启 Initial Student KL 和 Adaptive KL，保持 `adaptive_kl_loss_reward_key=delta_opd/weighted_reward_mean`。原 Controller 使用有效候选的有符号 Reward 均值。43 项研究诊断不写入训练状态。

### 独立 Evaluation

验证集 AIME24/25。留出 AIME26 和两份 HMMT，用已选并冻结的 HF 路径及 snapshot_sha256。先在目标环境确认 parquet reader 能读取 data_source，本机用 PyArrow 19 复查随仓五份文件均读取失败。每题 32 个唯一 Sample Index/请求 seed，按布尔 acc 算 Mean@32。八 DP rank CPU Smoke 每题分到各 rank 四个不同的 sample index，真实八卡需验请求和评分行。正式 Pass@K、主要检验、阈值和 checkpoint 选择由负责人登记。E0 直接用原 Student HF 快照，训练组可用下例导出。

负责人为 E0–E3 签发同一个 `schema: 1` Evaluation 清单。顶层 `splits` 包含 `validation` 和 `heldout`。每个 split 登记 `dataset_sha256`（按 loader 文件顺序）、`prompt_keys`（整个题集，由 `stable_prompt_key(data_source, raw_prompt)` 生成）、`base_seed`、`request_seeds`（32 项，按 Sample Index，沿用现有 `(base_seed + index) % 2**31`）。入口在读评测数据前核对字节哈希和 base seed，在生成前核对各请求实际 seed，最后核对题键全集与评分行。输出记录同一清单 SHA，汇总配对时可复核。保留 `TEST_DATASET` 路径覆盖以支持服务器部署，内容和顺序必须与清单一致。

~~~bash
"$PYTHON_BIN" -m verl.model_merger merge --backend fsdp \
  --local_dir /path/to/global_step_N/actor --target_dir /path/to/student_hf
EVALUATION_SPLIT=validation EVALUATION_SEED=REGISTERED_INTEGER \
  EVALUATION_MANIFEST=runs/evaluation.json EVALUATION_MANIFEST_SHA256=REGISTERED_SHA256 \
  EXPERIMENT_NAME=unique-validation-name bash scripts/eval.sh /path/to/student_hf
~~~

留出用 EVALUATION_SPLIT=heldout，另设 EVALUATION_FROZEN_CHECKPOINT 和 EVALUATION_FROZEN_CHECKPOINT_SHA256。两条主对比为 E3−E1、E3−E2，共用训练 seed 及 per-prompt 评测日程。缺对照无法完成完整 H4。显著性推断按题聚类。目标数据、真实 Pilot、八卡训练和独立评测均需在实验服务器验收。

## 本地研究指标

项目的 Pilot 和训练入口默认用 console。E1–E3 每个成功提交步在本地日志记录各已启用来源的 `research/pairN/8`、`weighted_reward_state_mean`，E3 同批再记录 Ensemble。#35–37 同时输出 `research/candidate_reward/*` 和 `research/state_reward/*`，各自附有效样本数。输入为原 `q×Δ` 和 Dense mask。Candidate 口径保留有效零，State 口径先对 K 求和，两者都排除 padding。 `timing_s/direct_opd_scoring` 是 Driver 的评分总时长，含计划与 RPC。 `timing_s/direct_opd_rpc/pairN_pre|post` 是各侧各 RPC wall time 的和，含 Worker 与 Driver 收包/校验。

在 E3 配置中将 `metrics_interval` 和 `metrics_max_states` 都设为已登记正整数，并填写已批准的 `tau` 与 `epsilon`，即可在指定成功步上从当前批有效状态等间隔抽样，记录 `research/periodic/*` 的均值、有效状态数和 NA 比例。默认两个参数都为 0。在线样本随当前 Student 变化，固定域科学比较继续使用 Pilot。新 Pilot 另保存 Student 去除物理 padding 的 prompt token IDs、阈值、分侧 RPC 时间以及 #9 两种集中度、#11 加权余弦和 #14 归一化欧氏的候选数值。#9/#11/#14 在正式字典中仍为 Pending。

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
- `frozen_states.jsonl` 每行含 `prompt_key,response_id,state,prefix_token_ids`。预先冻结状态选择。新 Pilot 可用 `prompt_token_ids + response_ids[:state]` 复原 Student 前缀。 `checkpoints-from-models` 使用本地 HF 格式快照，CPU 每次加载一个模型，复用同一前缀和词表。临时得分缓存需约 `4 × 状态数 × 词表大小 × checkpoint 数` 字节。 #32 为当前对初始化 KL，#33 为同状态当前减初始化熵，#34 为当前对相邻 checkpoint KL，未给相邻快照时为 NA。已有同域全词表 log-prob 工件也可经 `checkpoints` 子命令汇总。以上是候选分析口径，未获批准的数值不进入正式结论。
