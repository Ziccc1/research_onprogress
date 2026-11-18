# 方法规范

## 当前活动方法：Student-Vocabulary v1


Student 使用当前 Actor 同步生成，保留每个有效决策 $t$ 的原有序 Top-16 $c_{tj}$ 与 $q_t=\mathrm{softmax}_K(\log p_S)$。每个 Pair 使用原生模板和 generation prefix。从原始消息构造 Teacher 前缀，再追加已验证的 Student 历史 ID。普通词项仅在同一数值 ID 的语义一致时允许，其 Teacher gather ID 恒为 $c_{tj}$。显式登记的控制事件通过有证据、同行为的单 Teacher ID 表示，Student PAD 与未核验事件记 Unsupported。Pair 内 Pre/Post 共用 Prefix、attention 和位置。跨 Pair 共享原始消息和历史，序列化及条件分布可能不同，作为实验控制和局限性报告。

每侧对固定 Teacher Prefix 取最终有效位置的 logits，先在全词表作 FP32 `log_softmax`，再 gather 候选 ID。候选仅作 gather 目标。$\Delta_i=L_{i,\mathrm{post}}-L_{i,\mathrm{pre}}$。E1/E2 各取单 $\Delta_i$，E3 取 $0.5\Delta_1+0.5\Delta_2$，$R=\operatorname{stopgrad}(q\odot\Delta)$。原候选、q、Reward 和直接 Advantage 对齐在 $[B,T,16]$，原 Dense response mask 使用 $[B,T]$。有效坐标上任一必需评分缺失、不兼容、越界或非有限则整步拒绝。Actor 保留 Dense Direct-OPD Loss、初始 Student KL 与原 Adaptive KL（输入为有效坐标的有符号加权 Reward 均值）。E0 为初始 Student。机制指标用于比较两组 Shift。正式训练遵循 [Tokenizer 审计和 schema 5 准入](../docs/TRAINING_RUNBOOK.md)。

## 比较与解释

两组 Teacher 的 Pre/Post 在组内使用相同 Tokenizer、前缀及预测位置。组间共享原始消息和历史，Pair-native 模板差异需要在实验解释中披露。E1 和 E2 是单组对照，E3 使用两组 Shift 的固定权重。对共同有效状态比较 Shift 幅度、方向、支持来源及抵消。训练前锁定诊断阈值，正式比较采用配对 seed、预算和逐题评测日程。参见[实验协议](../docs/EXPERIMENT_PROTOCOL.md)与[指标字典](../docs/METRIC_DICTIONARY.md)。
