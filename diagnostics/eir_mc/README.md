# EIR 单机交叉续写诊断

**拉取代码**　在现有仓库的 main 分支执行 `git pull --ff-only origin main`。沿用现有模型和数据路径即可直接运行。默认最多 8 卡，不设固定时长。

**正式启动**　在公司平台申请单机、1 个任务、8 张 H20，工作目录选仓库根目录。用已有 Direct-OPD 推理环境，启动命令只填下面这一行。

```bash
bash scripts/run_eir_mc.sh
```

| 操作 | 命令或位置 |
| --- | --- |
| 查看进度 | `bash scripts/run_eir_mc.sh --status` |
| 中断后重新排队 | 同一配置、同一持久目录，执行 `bash scripts/run_eir_mc.sh --resume` |
| 使用当前已保存的数据出报告 | `bash scripts/run_eir_mc.sh --merge`，运行中输出到独立的 `snapshots/` 子目录 |
| 正式报告 | `<output>/<run_id>/formal/report/report.md` |
| 只带回这一份 | `<output>/<run_id>/formal/report/sanitized.zip` |

## 上机前检查

仅在需要覆盖默认配置时执行 `cp diagnostics/eir_mc/example.json diagnostics/eir_mc/local.json`，按需调整 `model_root`、`train`、`eval_dir`、持久目录 `output` 和 `run_id`。默认配置无需复制。

仓库原有脚本在已分配机器上运行，没有公司排队提交接口。本入口直接在分配的机器内启动子进程，不会申请机器、启动训练或连接其他节点。使用 Python 3.10+，推荐仓库的 3.12 环境，需要 CUDA、BF16、torch、transformers、vLLM 和 pyarrow。可设置 `PYTHON_BIN`。一个任务应能看到全部分配的卡，避免按 GPU 各启动一份脚本。

- 登录机可运行 `bash scripts/run_eir_mc.sh --dry-run` 查看预计工作量。GPU 节点可运行 `bash scripts/run_eir_mc.sh --check` 检查环境和快照。正式启动自动做同样的预检。
- 建议首次在 GPU 节点用 `bash scripts/run_eir_mc.sh --smoke` 做小样本验收。独立的 `smoke/` 目录应有 1 个位置、16 条后缀和报告。脚本会再次读取 manifest 并检查已完成项不会重算。可加 `--resume` 验证跨进程恢复。若只有一致点会明确标为 smoke_agree。
- 默认沿用 `MODEL_ROOT`、`TRAIN_DATASET` 或 `DATA_ROOT`、`GPUS_PER_NODE`、`EIR_MC_OUTPUT` 或 `OUTPUT_ROOT`。本地配置中改过的值优先。已有 `ACTOR_MODEL_PATH` 会指定 S17，请避免残留其他实验的环境变量。各模型也可在 `models` 字典中按下表角色单独指定路径，优先级最高。
- 使用仓库已有的 Skywork DAPO 训练 parquet 和 `eval/` 下六份验证、测试 parquet。脚本剥离固定提示和空白后按题文去重，不检测语义改写。模型和数据都从本地读。输出盘须支持进程锁、硬链接和原子重命名。请勿打包 `pool/`、`manifest.json`、`samples/` 或本地配置。

## 模型核对

路径为 `<model_root>/<模型名>/<revision>`。模型与 tokenizer 在同一快照目录。教师来自仓库的 `JUSTRL_QUESTA` 配置，学生来自 `Multi-Direct-OPD.sh`。首次运行请确认目录确实来自对应快照。脚本校验 revision 目录名，计算本地文件摘要并在恢复时复核。

| 角色 | 模型 | revision |
|---|---|---|
| S17 | Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e |
| S4 | Qwen3-4B | 3101254bbe4169895668a0e7653c3fd1f313576e |
| J | JustRL-DeepSeek-1.5B | 0637e4096c789c67f9eecbe8355e0bdeddede1c2 |
| BJ | DeepSeek-R1-Distill-Qwen-1.5B | ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 |
| Q | QuestA-Nemotron-1.5B | 5c0f7ec8aec547b31af6e125ea57e30622612a15 |
| BQ | OpenMath-Nemotron-1.5B | 59280da0e5508b98f4ae90e8886442f28ed561cb |

## 运行与解读

S17 在 512 题上各采样一次，配额不足且时间允许时按固定顺序扩到最多 1024 题。用 2K 窗口、全词表温度 1 的概率和原 Top-16 选普通动作。六个模型共用 S17 渲染的完整文本，包括 assistant 边界。对不同 tokenizer 重新编码同一提示，按字节片段映射历史与单 token 动作，核验两种拼接。保留原始学生前缀，不按教师模板重新开对话。映射失败计入 `pool_stats.json`。

8 卡时每卡独立推理。建池逐个加载模型，续写阶段 BJ、BQ、S17、S4 各 2 个常驻副本。每个请求单独设种子，温度 0.7、top-p 0.95，正式 MC 总回复上限与 Validation 一致，为 32,768 token。上限包含已有回复前缀、1 个强制动作和后续生成，prompt 另占上下文。若任一续写模型的上下文不足，同一选点的所有模型和两臂统一缩短预算。原 8K 实验请保留在原目录，32K 实验使用新的输出目录。完整回答交给原 `math_dapo.compute_score`，沿用最后 300 字符内的 Answer 提取规则。格式失败指提取失败或末行不以 Answer: 开头，不覆盖判分。

默认 48 个随机冲突、16 个强冲突和 16 个匹配一致点，题目互斥。每个位置都由 BJ、BQ、S17、S4 四个模型分别从 A、B 两个动作各续写 16 次。总计 80 × 2 × 4 × 16 = 10,240 条后缀，不含建池。首批 10 个位置的每臂 8 次测速共 640 条，直接计入总量。即使时间充足也不追加，旧配置里的 `extend` 不再生效。使用 `SLURM_JOB_END_TIME` 或可选的单次作业 `hours` 中较早者，预留最多 60 分钟且不超过可用时间的 10%。如已启动过每臂 32 次的旧实验，请换新的 `EIR_MC_OUTPUT`，不要跨版本续跑。

`plan.json` 记录测速与计划，`missing.json` 记录缺测。按样本键原子保存，进程中断时仅重算尚未落盘的请求。改实验配置、模型、数据或代码请换 run_id。退出码 3 表示未达目标或收到停止信号，先看报告与缺口。预算不足可重新排队恢复，题池本身不足需查看筛选统计。

主表仅用四模型两臂齐全的完整批次。按题配对 bootstrap 3000 次，少于 5 题只展示描述统计。`details.csv` 含每臂分子分母，D 用比例，`summary.csv` 和 `effects.svg` 用百分点。仅随机冲突层用于主检验，不能从均值差推出逐题翻转率。

本地测试可运行 `python3 -m unittest diagnostics.eir_mc.test_mc`。缺少 torch、transformers 或 pyarrow 时对应可选测试会跳过。
