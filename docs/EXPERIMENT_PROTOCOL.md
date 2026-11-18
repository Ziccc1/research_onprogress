# 第一版实验协议 · Student-Vocabulary Direct-OPD

## 当前协议（正式准入 schema 4）

1. **Stage 1 审计。** 锁定五套真实模型与 Tokenizer，核验普通 ID 同义、组内 Pre/Post 身份与显式控制事件。每个 Pair 使用自己的原生模板并共享其 Pre/Post 上下文。记录跨 Pair 模板差异及其对条件分布解释的限制。Tokenizer 审计工件本身为 schema 1。
2. **Stage 2 Pilot。** 纯诊断入口只读 Pilot 数据。冻结 Student rollout，50 题各 4 条，登记 vLLM 实际请求 seed、有效采样设置与五模型加载回执。按真实响应长度与首 EOS 得到有效状态，再以有效状态数×16 作候选分母。每个原候选逐侧评分并记录有限性、身份、失败码和原 $q$。[43 项指标](METRIC_DICTIONARY.md)保持原编号及 NA/Pending，仅用于机制诊断。
3. **Stage 3 正式矩阵。** E0 为初始 Student、仅评测。E1 只取 Pair 1 的 Shift，E2 只取 Pair 2，E3 固定 0.5/0.5。E1、E2 各要求本 Pair 完整评分，E3 要求两组完整。三条训练臂各自通过 schema 4 准入、目标资源与运行安全验收，每次更新还须验证实际完整覆盖。H4 用同预算、同数据设置、配对训练 seed 和同评测日程比较 E3−E1、E3−E2。缺 E3 或单源对照时只能报告已有的独立基线，无法完成 H4。Token budget、运行资源、配对及正式判据采用负责人签发的设置。
4. **独立 Evaluation。** 验证集 AIME24/25，留出 AIME26 和两份 HMMT。E0–E3 共享一份固定 SHA 的登记清单，逐 split 验证数据文件哈希、完整稳定题键及每个 index 的登记 seed。复用已有 S2D seed 派生。Mean@32 先按题平均布尔正确率，再跨题平均。独立冻结留出 checkpoint。Pass@K、H4/H5 判据及 checkpoint 选择另行预登记，统计推断以题为单位。真实八卡仍为 Not Verified，独立 replay 与 H4/H5 自动分析尚未接入。

实施及工件见[运行手册](TRAINING_RUNBOOK.md)，方法定义见[Student-Vocabulary v1](../research/METHOD_SPECIFICATION.md#当前活动方法student-vocabulary-v1)。

## 配对比较与报告

- 同一训练 seed 下比较 E3−E1 与 E3−E2。使用相同初始化、有效 Student Token Budget、数据设置和逐题评测日程。E0 是共享的初始化参照。
- 验证集用于获准的模型选择。留出集使用已冻结的 checkpoint。报告每个 benchmark 和 split 的题均成绩、配对差异与实际入组的 run。
- 机制分析使用冻结 Student rollout 的双 Pair 共同完整状态。记录 Active 主阈值、敏感性网格、有效分母和 NA 比例。候选和 Token 属于题内相关观测，统计推断以题目为单位。Pass@K、显著性判据及机制与性能关联的统计方案在分析前登记。
