# 指标字典：第一版 43 个候选指标

**当前 Baseline。** 保留 #1–#43 的编号、定义和优先级。覆盖与失败原因单独记录。JSD 用于 Pilot 诊断，在可证明互斥的单 Token 事件和剩余质量桶上计算。

Stage 0 Revision 保留原 57 项中的 42 项，增加 Cross-Pair Shift Variance。Core 为第一版需实现的口径，Secondary 根据资源安排，Deferred 留待后续。下表逐项标注优先级。标有**待确认**的公式或数据绑定需要负责人确认，并在实现前记录。优先级决定实施顺序，统计计算默认离线或按已批准的频率记录。

本地实现可以输出 #9、#11、#14 和 #32–39、#41–42 的候选口径。正式定义与审批状态沿用本文。训练记录 #35–37 的 Candidate 与 State 两套候选统计。其余候选分析和配置见[运行手册](TRAINING_RUNBOOK.md#本地研究指标)。

## 1. 输入、有效性与聚合

- 每个状态 $t$ 有 $k_t$ 个有效候选 $j\in J_t$。所有 shift 向量指标使用同一 Student State（同一 prompt 和响应前缀）、同一个 Student Top-K 候选集合及同一候选顺序，$d_1[t,j]$、$d_2[t,j]$ 和 $q[t,j]$ 的坐标逐项对应同一 Token。$K$ 是配置中的 Top-K，$k_t$ 是用于诊断的有效候选数。$d_1,d_2$ 是两组 log-prob shift，$q$ 是 Student Top-K 归一化概率，$\sum_{j\in J_t}q_{tj}=1$，$e=(d_1+d_2)/2$。文中向量每状态的逻辑长度为 $k_t$。实际 Tensor 形状、存储精度、字段和来源待 Stage 1 核实。
- 只纳入有效响应位置和对齐候选。padding 排除。ID 错配、缺少一侧分数、非有限值、概率非法、空候选集分别记录原因并标为无效。不得将无效候选填为零、悄悄重归一化或把失败算成无 shift。Stage A 应保留候选顺序、原始分数和 mask，用于复算与核对。
- 对集合 $U\subseteq J_t$，$n(U)$ 为候选数，$Q(U)=\sum_{j\in U}q_j$。空子集在总候选占比或总质量中贡献 0。没有有效状态、条件分母为空、数值失稳或定义缺失时记 NA，并报告有效分母和 NA 比例。$\tau\ge0$ 是 Active 诊断阈值，$\epsilon>0$ 是数值稳定阈值。数值和适用量纲待确认，使用 $\le\epsilon$ 标记各自量纲下的近零值。Active 主阈值和敏感性网格的登记要求见第 2 节。
- **统计层次**。Candidate 保存边界、类别、$q$ 和分数。State 在对齐候选上计算 A–D、G。汇总建议依次为 State → Response（每条回答内的有效位置等权）→ Prompt（同题回答等权）→ Dataset（题目等权）。标为待确认的汇总和加权细节需预登记。条件比率先按有效状态算，只有确需按候选池化时才另报分母加权结果。F 从回答评分到题目，再到数据集。E 同时记录训练 step/运行层级，按其实际来源注明组成单位。保留样本计数、缺失率和权重，跨状态不按 Top-K 排名对位比较 token 语义。
- 幅度、距离、冲突幅度、方差和抵消等可按需报告 Mean、SD、Median、P90、P95。对支持比例及有缺失的相关指标同时给出覆盖率或有效题数。推断比较以题目聚类和配对，不将同题候选、位置或多条回答当作独立题目。

## 2. Cross-Source Relationship Analysis

以 $A_i(t,j)=\mathbb{I}(\lvert d_{i,tj}\rvert>\tau)$ 定义 Active。绝对值等于 $\tau$ 时归于非 Active。主分析使用预先登记的 $\tau_{\rm main}$。在查看下游性能结果之前锁定主阈值及敏感性网格，具体取值待负责人确认。使用同一份冻结的状态、候选及 $q$，对网格中各 $\tau$ 重算所有依赖 Active 分类的报告值，同时记录有效分母、NA 比例及其随阈值的变化。保留主阈值结果，禁止按任何训练分支或下游性能、效应量反向选阈值。

| 类别 | 候选级定义 |
|---|---|
| Neither Active ($N$) | $A_1=0,\ A_2=0$ |
| Pair 1 Only ($X_1$) | $A_1=1,\ A_2=0$ |
| Pair 2 Only ($X_2$) | $A_1=0,\ A_2=1$ |
| Agreement ($G$) | $A_1=A_2=1,\ \operatorname{sign}d_1=\operatorname{sign}d_2$。双正记作 $G_+$，双负记作 $G_-$，$G=G_+\cup G_-$。 |
| Conflict ($F$) | $A_1=A_2=1,\ d_1d_2<0$ |

五类互斥并覆盖 $J_t$。Shared $S=G\cup F$，Source-exclusive $X=X_1\cup X_2$，Support Union $U=S\cup X$。对五类均保存计数与 $q$ 质量。Source-exclusive 的项目口径沿用清单名 Complementary Support / Mass，实际含义是来源特异覆盖，分别报告两个 Only 子类。正向 shift、符号一致、方向分歧和覆盖关系均为机制代理，不能据此给候选赋正确性或互补性标签。

**Agreement（#16、#17）**统一以双 Active 集合 $S$ 为条件。分别报告 Positive Agreement、Negative Agreement、Total Agreement，对应分子使用 $G_+$、$G_-$、$G$。未加权口径用 $n(\cdot)/n(S)$，Student 加权口径用 $Q(\cdot)/Q(S)$。条件分母为零时三项均为 NA。加权分母近零时按数值阈值记 NA。

**Conflict（#20、#24）**的分子只计双 Active 异号集合 $F$。两项分别报告全候选主口径和双 Active 条件辅助口径，保留各自的分母及有效统计范围。

| 指标 | 全候选主口径 | 双 Active 条件辅助口径 |
|---|---|---|
| Conflict Support Ratio（#20） | $n(F)/k_t$ | Conditional Conflict Support Ratio，$n(F)/n(S)$ |
| Conflict Probability Mass（#24，Student 加权） | $Q(F)=Q(F)/Q(J_t)$，其中 $Q(J_t)=1$ | Conditional Conflict Probability Mass，$Q(F)/Q(S)$ |

有效状态没有 Shared 时，两个全候选主口径为 0，条件口径为 NA。$Q(S)$ 近零时加权条件口径记 NA。条件分母有效时，条件冲突率与同样加权方式下的 Total Agreement 之和为 1。

**Active-gated Directional Conflict Magnitude** 是 #26 的主口径，衡量双 Active 异号候选上按 Student 概率加权的重叠幅度。
$$
D_t^{\rm active}=\sum_{j\in F}q_j\min(\lvert d_{1j}\rvert,\lvert d_{2j}\rvert).
$$
**Ungated Directional Conflict Magnitude** 是 #26 的敏感性口径，涵盖全部有效异号候选，包括至少一侧幅度未超过 $\tau$ 的候选。
$$
D_t^{\rm raw}=\sum_{j\in J_t}q_j\,\mathbb I(d_{1j}d_{2j}<0)\min(\lvert d_{1j}\rvert,\lvert d_{2j}\rvert).
$$
两者均以全候选归一化的 $q$ 加权，单位为 shift。Conflict Probability Mass 给出冲突候选上的概率质量，方向性冲突幅度进一步计入可相互抵消的较小绝对值。

**Student-weighted L1 Cancellation Ratio** 是 #30 的主口径。令 $a=\sum_jq_j(\lvert d_{1j}\rvert+\lvert d_{2j}\rvert)$。对于有效分母，
$$
C_{L1,q}=1-\frac{\sum_jq_j\lvert d_{1j}+d_{2j}\rvert}{a}
=\frac{2D_t^{\rm raw}}{a}.
$$
该比率量化同一候选上的异号幅度抵消，恒等式使用未门控幅度。$2D_t^{\rm active}/a$ 只表示其中双 Active 冲突的贡献。

**L2 Vector Attenuation Ratio** 是 #30 的辅助敏感性口径。令 $b=\lVert d_1\rVert_2+\lVert d_2\rVert_2$，对于有效分母，$A_{L2}=1-\lVert d_1+d_2\rVert_2/b$。旧版的 L2 分母带加性 $\epsilon$，本口径以近零判定处理分母。该比率量化向量合成的几何衰减。比如两个向量的非零分量位于不同候选时，$A_{L2}$ 可为正，此时没有逐候选抵消。

分别在 $a\le\epsilon$、$b\le\epsilon$ 时记对应口径为 NA。保留各自分母及原因，独立报告 NA 数和比例（分母为该口径尝试计算的有效对齐状态数），统计汇总时保留其有效样本数。

## 3. 逐项定义与优先级

### A. Individual Policy Shift Characteristics（9）

$d$ 分别取 $d_1$ 和 $d_2$。需要 Ensemble 对照时用相同规则评估 $e$，与 D 组同定义的值复用。$\operatorname{mean}$ 是对有效元素的均值。

| # | 指标 | 优先级 | 公式与输入 | 原始统计层次与边界 |
|---:|---|---|---|---|
| 1 | Shift L1 Norm | Core | $\lVert d\rVert_1=\sum_j\lvert d_j\rvert$ | State，零向量为 0。跨不同 $k_t$ 比较时记录候选数。 |
| 2 | Shift L2 Norm | Core | $\lVert d\rVert_2=\sqrt{\sum_j d_j^2}$ | State，零向量为 0。 |
| 3 | Maximum Absolute Shift | Core | $\max_j\lvert d_j\rvert$ | State，单候选时为该候选绝对值。 |
| 4 | Shift Standard Deviation | Secondary | 候选总体 SD $\sqrt{\operatorname{mean}_j[(d_j-\operatorname{mean}_j d_j)^2]}$ | State，常数向量或单候选为 0。 |
| 5 | Positive Shift Ratio | Core | $n(\{d_j>\tau\})/k_t$ | Candidate 指示 → State，阈值等号排除。 |
| 6 | Negative Shift Ratio | Core | $n(\{d_j<-\tau\})/k_t$ | Candidate 指示 → State，阈值等号排除。 |
| 7 | Near-zero Shift Ratio | Core | $n(\{\lvert d_j\rvert\le\tau\})/k_t$ | Candidate 指示 → State，含阈值等号。 |
| 8 | Student-weighted Absolute Shift | Core | $\sum_jq_j\lvert d_j\rvert$ | State，合法的零权重不贡献。 |
| 9 | Shift Concentration | Secondary | **待确认**。候选方案基于 $p_j=\lvert d_j\rvert/\sum_u\lvert d_u\rvert$ 的 HHI $\sum_jp_j^2$，或用 $-\sum_jp_j\log p_j/\log k_t$ 的补数衡量集中度。 | State。总绝对幅度近零为 NA，熵方案需约定单候选行为。HHI 更强调大分量，归一化熵更便于跨候选数比较。 |

### B. Vector Magnitude, Direction and Geometry（8）

所有向量使用同一 Student State、同一 Student Top-K 候选及同一顺序。$L_i=\lVert d_i\rVert_2$，$L_{i,q}=\sqrt{\sum_jq_j d_{ij}^2}$。余弦测整体方向，符号一致率测双 Active 候选的逐项方向，Spearman 测候选排序，距离同时响应规模与方向。两向量都为零时欧氏距离为 0，普通及加权余弦、归一化距离、Spearman 记 NA。仅一侧为零时，欧氏距离为另一侧的范数，归一化距离在分母有效时为 1，两种余弦与 Spearman 均为 NA。

| # | 指标 | 优先级 | 公式与输入 | 原始统计层次与边界 |
|---:|---|---|---|---|
| 10 | Cosine Similarity | Core | $d_1^\top d_2/(L_1 L_2+\epsilon)$，沿用原字典历史公式。 | State。任一范数近零记 NA。是否在有效区间去掉加性 $\epsilon$ 待确认，尤其影响小范数和派生恒等式。 |
| 11 | Student-weighted Cosine Similarity | Core | **待确认的公式口径**为 $\sum_jq_jd_{1j}d_{2j}/(L_{1,q}L_{2,q})$，即对 $\sqrt q\,d_1$ 和 $\sqrt q\,d_2$ 取余弦。使用同一状态的完整 $q$，零权重坐标贡献为 0。 | State。任一加权范数 $\le\epsilon$ 时 NA，包括原向量非零、但非零分量全落在零权重候选上的情况。 |
| 12 | Spearman Correlation | Core | 分别对 $d_1,d_2$ 的有符号值升序赋秩。相等值使用其所占秩的平均值，再将两个秩向量按原候选坐标配对计算 Pearson 相关。 | State。少于两个有效候选或任一秩向量为常数时 NA。按实际相等判定并列，若引入近似并列容差则待确认。 |
| 13 | Euclidean Distance | Core | $\lVert d_1-d_2\rVert_2$ | State，等向量为 0，保留尺度单位。 |
| 14 | Normalized Euclidean Distance | Core | **待确认的分母口径**为 $\lVert d_1-d_2\rVert_2/(L_1+L_2)$，保留相对幅度信息。 | State。$L_1+L_2\le\epsilon$ 时 NA。分母有效时值域为 $[0,1]$，共同正比例缩放不改变比值。 |
| 15 | Magnitude Ratio | Secondary | $L_1/(L_2+\epsilon)$，Pair 1 / Pair 2。 | State。$L_2$ 近零时 NA，报告两侧范数；稳定常数约定待确认。 |
| 16 | Sign Agreement | Core | 分报 $n(G_+)/n(S)$、$n(G_-)/n(S)$ 和 $n(G)/n(S)$。 | Candidate 分类 → State。报告 $n(S)$，为零时三项均为 NA。 |
| 17 | Student-weighted Sign Agreement | Core | 分报 $Q(G_+)/Q(S)$、$Q(G_-)/Q(S)$ 和 $Q(G)/Q(S)$。 | Candidate 分类 → State。报告 $Q(S)$，为零或近零时三项均为 NA。 |

### C. Cross-Source Complementarity and Conflict（9）

$S,X,F,N,U$ 依第 2 节定义。主口径的支持占比均以全部有效候选 $k_t$ 为分母，概率质量均在全部有效候选已归一化的 $q$ 上求和。#20、#24 同时单列条件辅助口径。

| # | 指标 | 优先级 | 公式与输入 | 原始统计层次与边界 |
|---:|---|---|---|---|
| 18 | Shared Support Ratio | Core | $n(S)/k_t$ | Candidate 分类 → State。含 Agreement 与 Conflict。 |
| 19 | Complementary Support Ratio | Core | $n(X)/k_t$ | Candidate 分类 → State。附 $n(X_1)/k_t$、$n(X_2)/k_t$。 |
| 20 | Conflict Support Ratio | Core | 主 $n(F)/k_t$，辅助 $n(F)/n(S)$。 | Candidate 分类 → State。无 Shared 时主口径为 0，辅助为 NA。 |
| 21 | Inactive Support Ratio | Core | $n(N)/k_t$ | Candidate 分类 → State。两组都未越过阈值。 |
| 22 | Shared Probability Mass | Core | $Q(S)$ | Candidate $q$ → State，空集为 0。 |
| 23 | Complementary Probability Mass | Core | $Q(X)$ | Candidate $q$ → State。附 $Q(X_1)$ 和 $Q(X_2)$。 |
| 24 | Conflict Probability Mass | Core | 主 $Q(F)$，辅助 $Q(F)/Q(S)$。 | Candidate $q$ → State。主口径不超过 $Q(S)$，辅助在 $Q(S)$ 为零或近零时为 NA。 |
| 25 | Support Union Ratio | Core | $n(U)/k_t$ | Candidate 分类 → State。全非 Active 时 0。派生项，保留。 |
| 26 | Directional Conflict Magnitude | Core | 主 Active-gated ($D_t^{\rm active}$)，敏感性 Ungated ($D_t^{\rm raw}$)。见第 2 节。 | Candidate 对向重叠幅度及 $q$ → State。各自所用事件为空时为 0。 |

### D. Ensemble Signal Characteristics（5）

| # | 指标 | 优先级 | 公式与输入 | 原始统计层次与边界 |
|---:|---|---|---|---|
| 27 | Ensemble L1 Norm | Core | $\lVert e\rVert_1$ | State，零融合向量为 0。 |
| 28 | Ensemble L2 Norm | Core | $\lVert e\rVert_2$ | State，零融合向量为 0。 |
| 29 | Ensemble Standard Deviation | Secondary | 对 $e$ 用 #4 总体 SD 口径。 | State，常数向量或单候选为 0。 |
| 30 | Cancellation Ratio | Core | 主 Student-weighted L1 Cancellation Ratio ($C_{L1,q}$)，辅助 L2 Vector Attenuation Ratio ($A_{L2}$)。见第 2 节。 | State。分别在分母近零时记 NA，并单独报告 NA 比例。 |
| 31 | Student-weighted Ensemble Reward | Core | $r_t^{\rm diag}=\sum_jq_j e_j$。 | State，有符号期望。该值用于诊断，实际训练 reward 的张量、加权和归约另审计。 |

### E. Training Dynamics（6）

以下指标属于训练日志或独立固定观测。公式为候选统计或结构表达，**源字段、采样频率、比较参照和归约绑定均待确认**。如仓库估计量与分布级统计不同，需记录两种口径，不能直接用日志名称判定等价。

| # | 指标 | 优先级 | 公式与输入 | 原始统计层次与边界 |
|---:|---|---|---|---|
| 32 | Student KL Drift | Secondary | **待确认**。候选为同一状态上的 $D_{\rm KL}(\pi_{\theta_m}\Vert\pi_{\theta_0})=\sum_v \pi_{\theta_m}(v)\log[\pi_{\theta_m}(v)/\pi_{\theta_0}(v)]$。待审计确认使用全词表还是已核实的采样估计，及所选状态。 | State → step/run；参考、方向、支持及估计器必须可复核。参考缺失或支持不一致需记录异常。 |
| 33 | Student Entropy Change | Secondary | **待确认**。固定同一状态对比 $H(\pi_{\theta_m})-H(\pi_{\theta_0})$，$H(p)=-\sum_v p(v)\log p(v)$。 | State → step/run；明确词表或近似支持，$0\log0=0$。不同状态分布的在线熵差须另标。 |
| 34 | Policy Update Magnitude | Secondary | **待确认**。候选为固定状态上的相邻 checkpoint $D_{\rm KL}(\pi_{\theta_m}\Vert\pi_{\theta_{m-1}})$；另一选项为参数更新范数 $\lVert\theta_m-\theta_{m-1}\rVert_2$。前者测行为变化，后者依赖参数化。 | 首选方案可能是 State → step/run，参数方案为 step/run。没有同口径相邻 checkpoint 时 NA。勿与初始 anchor 漂移混用。 |
| 35 | Reward Mean | Secondary | 对待审计确认的有效 reward 样本集合 $R$，$\bar r=\operatorname{mean}_{r\in R}r$。 | Candidate 或 State（**待确认**）→ step/run；明确是否已加权、是否含 KL、有效 mask 与分母。 |
| 36 | Reward Standard Deviation | Secondary | $\sqrt{\operatorname{mean}_{r\in R}(r-\bar r)^2}$，与 #35 同一 $R$。 | Candidate 或 State（**待确认**）→ step/run；总体 SD 单元素为 0，空集 NA。 |
| 37 | Positive Reward Ratio | Secondary | $n(\{r\in R:r>0\})/n(R)$，与 #35 同一 $R$。 | Candidate 或 State（**待确认**）→ step/run；零不计入正，空集 NA。 |

### F. Downstream Performance（5）

输入为按题目与 Sample ID 对齐的生成回答、提取答案、正确标签 $z_{x,r}\in\{0,1\}$、有效答案标签 $b_{x,r}\in\{0,1\}$。$n_x$ 为题 $x$ 的计划样本数，$c_x=\sum_r z_{x,r}$。以下标注为候选口径，答案规范化、无效答案评分、缺失请求和截断规则待锁定。候选提议将已生成但无有效答案的样本计为错误，并保留在 Mean@K 的计划分母。缺请求属于执行异常，先追踪与补齐，不当作普通错误或静默删样本。评测 $K$ 与训练 Top-K 无关。

| # | 指标 | 优先级 | 公式与输入 | 原始统计层次与边界 |
|---:|---|---|---|---|
| 38 | Pass@1 | Core | **待确认**。单次口径取预先指定的 1 个 Sample ID 的 $z$。若采用用 $n_x$ 次估计单抽正确概率，则为 $c_x/n_x$，与相同样本上的 Mean@$n_x$ 相同。 | Response → Prompt → Dataset，不按正确性挑选单次样本。 |
| 39 | Pass@K | Core | **待确认估计器和评测 $K$**。候选为 $1-\binom{n_x-c_x}{K}/\binom{n_x}{K}$，基于完整采样池估计至少一次成功。若用固定 $K$ 个样本直接计命中，题分为 $\mathbb I(\sum_{r=1}^K z_{x,r}>0)$，需另标。 | Prompt → Dataset；$1\le K\le n_x$，不足时 NA；成功数为 0 时为 0。 |
| 40 | Mean@K | Core | 对预先规定的一组 $K$ 个 Sample ID，题分 $K^{-1}\sum_{r=1}^K z_{x,r}$，再按题平均。avg@32 对应 $K=32$。 | Response → Prompt → Dataset；$K$、ID 子集、无效和缺失处理**待确认**。 |
| 41 | Majority Vote Accuracy | Core | 对规范化答案做逐题投票，题分是获选答案通过同一验证器的指示量，再按题平均。 | Response → Prompt → Dataset；无有效答案、平票、是否需过半及同票处理**待确认**，不能按真值破平票。 |
| 42 | Valid Answer Rate | Core | $\sum_r b_{x,r}/n_x$，再按题平均。$b$ 表示满足答案提取与格式规则。 | Response → Prompt → Dataset；合法格式可答错。所用解析器、空答和截断的定义**待确认**。 |

### G. Cross-Pair Shift Variance（1）

| # | 指标 | 优先级 | 公式与输入 | 原始统计层次与边界 |
|---:|---|---|---|---|
| 43 | Cross-Pair Shift Variance | Core | $V_t=\sum_j q_j[(d_{1j}-e_j)^2+(d_{2j}-e_j)^2]/2=\tfrac14\sum_j q_j(d_{1j}-d_{2j})^2$ | Candidate 两来源总体方差 → State。完全一致为 0，零权重差异不贡献。无需门控，缺少任一来源则 NA。 |

$V_t=\tfrac14D_{\rm weighted}^2$，其中 $D_{\rm weighted}=\sqrt{\sum_jq_j(d_{1j}-d_{2j})^2}$。它是同一状态内两个已选来源之间的分歧量，单位为 shift 的平方，与 #13 的未加权距离口径不同。均匀 $q$ 时 $V_t=D_{\rm unweighted}^2/(4k_t)$。高值可来自尺度、相反方向或来源特异覆盖，无法单独判断有益互补。只描述所选两组 checkpoint，无法估计潜在来源的总体不确定性。

## 4. 数学依赖与暂缓项

- #5 + #6 + #7 = 1。#18 + #19 + #21 = 1。#25 = #18 + #19 = 1 − #21。#20 ≤ #18，#24 ≤ #22。已知 #16 和 #18 可复算 #20，已知 #17 和 #22 可复算 #24，前提是相同有效集合和分母非零。双 Active 近零质量返回 NA 时保留原始计数和质量。
- 对未加稳定项的普通余弦 $c$，$D^2=L_1^2+L_2^2-2 L_1L_2 c$，$\lVert e\rVert_2^2=(L_1^2+L_2^2+2 L_1L_2 c)/4$。沿用 #10 的加性 $\epsilon$ 时，等式的交叉项使用原点积，或由 $c_\epsilon(L_1L_2+\epsilon)$ 恢复。#14 的候选口径和 #15 可由范数和距离派生；#27 通常不能仅由两组 L1 得到。
- #30 加权 L1 的幅度损失分子等于 #26 未门控值的两倍。完整有限支持且 $a_t>\epsilon$ 时，$C_{L1,q}=2D_t^{\rm raw}/a_t$。可用该形式避免接近零抵消时相近数相减。#26 门控主值只覆盖其中双 Active 部分。#43 等于同坐标 $D_{q,2,t}$ 的平方除以 4，$D_{q,2,t}^2=\sum_jq_{tj}(d_{1tj}-d_{2tj})^2$，区别于 #13 的未加权距离。#43 与 $D_{q,2,t}$ 是同一来源差异的变换。#31 的状态期望可能与训练日志有关，是否与 #35 同源及是否仅差候选维分母取决于真实实现。#38 的多抽估计与 #40 可能数值相同。保留题目指定的全部指标，记录依赖而不将其当作重复证据。
- **Deferred，原 57 项中移出的 15 项**。Mean Absolute Shift、Ensemble Mean Absolute Shift 可由 L1 除以候选数得到。Dot Product、Vector Angle 可从既有几何量复算。Pearson Correlation、Centered Cosine、Manhattan Distance、Top-K Rank Correlation 与保留的几何或排序分析存在信息重叠，其中同一中心化口径的 Pearson 和 Centered Cosine 相等，同一秩规则下的 Spearman 和 Top-K Rank Correlation 也相同。Weighted Complementarity Score、Pair 1 Contribution Share、Pair 2 Contribution Share 缺少已批准的标量或归因口径。Gradient Norm、Gradient Cosine Similarity、Gradient Conflict Rate 因额外计算暂缓。Reward Variance 是同一口径下 Reward SD 的平方。
- 动态权重、动态 Mask、基于指标选 Teacher、综合互补分及自适应 Ensemble 属于后续设计。发现更多精确或近似冗余时记录证据，由负责人决定取舍。

## 5. 方差、登记与验证要求

| 波动来源 | 报告对象 |
|---|---|
| Candidate / State Variance | 同一状态内部的候选 shift 离散，见 #4、#29 的平方。 |
| Cross-Pair Variance | 固定状态和候选上的两来源差异，见 #43。 |
| Response / Prompt Variance | 同题回答之间或不同题目之间的指标波动，按两个层次分别标注。 |
| Training Seed Variance | 不同配对训练运行间表现或差值的波动，训练配置和评测 schedule 固定。 |
| Evaluation Sampling Variance | 固定 checkpoint、更换独立评测 schedule 时的变化。单一 schedule 无法分离这项方差。 |

实现前为各项锁定输入字段及真实形状、mask、dtype、公式版本、聚合分母、阈值、NA、测试 fixture 与记录频率。测试至少覆盖全零、近零和常数向量、完全同向、异号等幅与不等幅、低于 Active 阈值的异号变化、互不重叠支持、共同支持集的 $q$ 质量为零、并列秩、候选错序、无效/缺失候选、padding、答案缺失和平票，以及第 4 节恒等式。表中 Core 33 项、Secondary 10 项，Deferred 的 15 项单独登记。主、辅助与敏感性口径在原编号下分别报告。
