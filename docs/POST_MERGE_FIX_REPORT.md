# 合并后工程修复报告

本轮基于合并 PR #1 后的 main `246dd51726cacad34b7772fbfac0fadf7baff141`，分支为 `fix/post-merge-runtime-correctness`。该 main 与审查过的 PR head `42c386fa3f81cf0e4a0c7885f550c39191883215` 源码树一致。

修复位于独立工作区 `C:/Users/37905/.codex/worktrees/post-merge-runtime-fixes/S2D-OPD`。原开发工作区已有未提交变更，本轮修复与其隔离。

## 完成的修改

| 文件与函数 | 修改 | 适用范围 |
|---|---|---|
| `verl/verl/trainer/ppo/metric_utils.py`，`compute_data_metrics` | 回答级 score/reward 同时汇总 T、K，排除 padding。Advantage/Return 统计保留有效零，极值只读有效坐标，Advantage 标准差使用总体 SD | 日志汇总，兼容二维和三维输入 |
| `verl/verl/trainer/ppo/core_algos.py`，`compute_policy_loss_vanilla` | 将 clipfrac 的统计 mask 显式展开到 K 维，分母使用有效候选数 | 仅影响 no-grad 统计结果 |
| `verl/verl/workers/reward_model/direct_opd_admission.py`，`require_baseline_runtime` | 对当前 scorer 未实现的非 1 Teacher Temperature 提前报错，覆盖 NaN | 当前批准的 temperature=1.0 正常通过 |
| `verl/verl/trainer/ppo/ray_trainer.py`，`_create_dataloader` | Dense 训练启动时比较过滤/drop_last 后的可消费完整批数与目标步数，不足时报清晰错误 | 沿用配置的训练步数、epoch 和数据顺序 |
| `verl/tests/test_runtime_correctness_on_cpu.py` | 新增 17 个 CPU 回归用例，覆盖本轮缺陷、PR #1 修复和正确的 Token Budget 上界调用 | 回归检查 |
| `docs/TRAINING_RUNBOOK.md` | 记录日志统计口径变更，提醒历史同名曲线需标注版本 | 运行与结果分析 |

总体 SD 与现有 `research/*` Reward 统计采用相同约定。上述日志修复没有写回 Reward、Advantage 或其他训练 Tensor。新增测试对输入 Tensor 作前后比对，并检查 clipping 和非 clipping 两种情况下的解析 Loss、梯度和 clipfrac。

## 设计契约检查

本轮沿用 PR #1 的 Teacher bf16 autocast 和 offset=0 原采样器路径。未重复实现非零 offset 采样器。

Student 原始 Top-16、原 q 归一化、候选级 `[B,T,16]` Policy Shift、E3 固定 0.5/0.5、Dense Actor Loss、Initial Student KL、Adaptive KL 和 Response Mask 的训练定义均按当前方案运行。43 项候选指标的编号和公式、主实验参数、数据文件及评测日程均使用既有设置。

CR04 的 Token Budget 单位错误已经撤回。实际调用具有 `prompts × responses × max_response_length`，本轮只加入回归检查确认该表达式，保存逻辑无需修改。

## 测试

本轮在合并后的独立工作区执行以下命令，环境中设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 和工作区 `verl` 的 `PYTHONPATH`，移除本机不可写的 TLS keylog 环境变量。

~~~bash
python -m pytest -q verl/tests/test_direct_opd_mapping_on_cpu.py verl/tests/test_direct_opd_update_on_cpu.py verl/tests/test_direct_opd_handoff_on_cpu.py verl/tests/test_aime_average_metrics.py verl/tests/test_validation_balancing.py verl/tests/test_runtime_correctness_on_cpu.py -p no:cacheprovider
~~~

最终实际结果为 **136 passed，0 failed，0 skipped，5.80 秒**。其中 119 项为已有测试，17 项为本轮回归检查。

将新增用例用于与合并 main 源码树相同的未修复 PR 副本，结果为 9 failed、8 passed。这是修复前的对照结果，失败集中在旧日志口径、clipfrac、温度配置和缺少预算校验。修复后的上述 136 项已全部通过。

~~~bash
python -m ruff check --no-cache --select F821,F822 verl/verl/trainer/ppo/metric_utils.py verl/verl/trainer/ppo/core_algos.py verl/verl/trainer/ppo/ray_trainer.py verl/verl/workers/reward_model/direct_opd_admission.py verl/tests/test_runtime_correctness_on_cpu.py
python -m ruff check --no-cache verl/tests/test_runtime_correctness_on_cpu.py
git diff --check
~~~

Ruff 和 Git 差异检查均通过。另以 AST 比对确认 `compute_policy_loss_vanilla` 相对 main 只修改了 clipfrac 的 mask 赋值。测试使用 CPU 与现有的 AST/轻量模型方式，真实 CUDA FlashAttention、Ray/vLLM 全链路、八卡故障注入及真实 Checkpoint 恢复为 **Not Verified**。

## 已知问题状态

| 审查项 | 当前状态 |
|---|---|
| CR01 Teacher autocast | PR #1 已合并，本轮补回归检查。真实 GPU 待验证 |
| CR02 缺失采样器导入 | PR #1 已合并，默认路径回归通过。非零 offset 继续显式拒绝 |
| CR03 Teacher rank 分数分歧 | Open。数值容差与具体拒绝策略需要负责人确认 |
| CR04 Token Budget 单位 | 撤回。原调用正确，本轮回归通过 |
| CR05 Parquet 读取 | 目标服务器各登记文件读取为 Not Verified。数据重编码或依赖调整需先确认并核对清单哈希 |
| CR06 旧日志统计 | 本轮已修复，CPU 回归通过 |
| CR07 clipfrac 分母 | 本轮已修复，Loss/梯度回归通过 |
| CR08 Teacher 重复 Prefix forward | Open。需要实际耗时/显存测量；合批、缓存方案需先确认并做数值等价验证 |
| CR09 非默认分支缺失模块 | Open。本次默认 FSDP 静态数据路径未调用这些模块，相关可选后端仍未实现 |
| CR10 Teacher Temperature | 本轮已修复为显式校验，当前固定 1.0，CPU 回归通过 |
| CR11 完整训练批次不足 | 本轮已增加启动校验，CPU 回归通过 |

## 运行交接

本轮产物是基于已合并 main 的局部源码变更与回归测试。进入真实 Pilot 或完整训练前，还需验证真实五模型评分、各训练臂首个完整 step、资源与超时、保存恢复及正式数据读取。

源码变动会改变已有恢复身份的 source hash。原崩溃运行的 step 0 应作为原运行证据保留，修复后的运行使用新的实验输出命名并登记相应代码版本。
