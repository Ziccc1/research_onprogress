# Setup

This repository includes the **<u>S</u>elective <u>S</u>upervision for <u>D</u>irect-OPD** ($S^2$D-OPD) training code and processed evaluation datasets. Model weights and the main training parquet must be downloaded separately.

## Environment

```bash
conda create -n s2d-opd python=3.12 -y
conda activate s2d-opd

cd verl
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
pip install math-verify pyarrow transformers
cd ..
```

The launch scripts use `/usr/bin/python3.12` by default. Override it when the environment uses another path:

```bash
export PYTHON_BIN="$(which python)"
```

## Required files

The default paths are:

```text
models/
  Qwen3-1.7B/
  JustRL-DeepSeek-1.5B/
  DeepSeek-R1-Distill-Qwen-1.5B/

datasets/
  train/skywork-or1-math-dapo-original.parquet

eval/
  aime24.parquet
  aime25.parquet
  aime26.parquet
  hmmt_nov_2025.parquet
  hmmt_feb_2026.parquet
  beyondaime.parquet
```

Download the model weights from [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [JustRL-DeepSeek-1.5B](https://huggingface.co/hbx/JustRL-DeepSeek-1.5B), and [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B). The processed evaluation files are already included.

### Training data

Download the [Skywork-OR1 math parquet](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data/blob/main/data/math-00000-of-00001.parquet), then convert it from the repository root:

```bash
mkdir -p datasets/raw datasets/train

curl -L --fail \
  https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data/resolve/main/data/math-00000-of-00001.parquet \
  -o datasets/raw/skywork-or1-math.parquet

python scripts/prepare_skywork_math.py \
  --input datasets/raw/skywork-or1-math.parquet \
  --output datasets/train/skywork-or1-math-dapo-original.parquet
```

The converter applies the DAPO-style prompt used by Direct-OPD and validates the generated parquet.

## Training

For the current Direct-OPD E1–E3 experiments, follow the [training runbook](TRAINING_RUNBOOK.md). The shared launcher also supports a standalone single-pair run with dense supervision.

```bash
bash scripts/train_s2d_opd.sh
```

To redirect models, data, checkpoints, and logs:

```bash
MODEL_ROOT=/path/to/models \
DATA_ROOT=/path/to/datasets \
OUTPUT_ROOT=/path/to/checkpoints \
LOG_ROOT=/path/to/logs \
bash scripts/train_s2d_opd.sh
```

Common overrides:

```bash
ACTOR_MODEL_PATH=/path/to/student \
REWARD_MODEL_PATH=/path/to/post_rl_teacher \
TEACHER_REF_MODEL_PATH=/path/to/pre_rl_teacher \
TRAIN_DATASET=/path/to/train.parquet \
TOTAL_TRAINING_STEPS=300 \
GPUS_PER_NODE=8 \
NUM_NODES=1 \
bash scripts/train_s2d_opd.sh
```

AIME24 and AIME25 are used as validation sets during training. Checkpoints are saved under `${OUTPUT_ROOT}/${EXPERIMENT_NAME}`, and validation generations are written under `${CHECKPOINT_DIR}/outputs/validation_log/`.

## Selection and masking ablations

For the JustRL teacher/reference pair, run `scripts/train_s2d_opd.sh` with the
settings below and `JS_TOKEN_FILTER_ENABLED=True`. Set a unique `EXPERIMENT_NAME` for each run. The default relative
selector ranks the top 10% within each response.

| Experiment | Environment overrides | Reward positions | Anchor-KL positions |
| --- | --- | --- | --- |
| Student entropy | `TOKEN_SELECTION_SCORE=entropy` | Selected | Selected |
| Reward magnitude | `TOKEN_SELECTION_SCORE=reward_magnitude` | Selected | Selected |
| JSD reward-only mask | `TOKEN_MASK_SCOPE=reward_only` | Selected | All valid |
| JSD KL-only mask | `TOKEN_MASK_SCOPE=kl_only` | All valid | Selected |

Use `JS_TOKEN_SELECTION_MODE=ladder JS_LADDER_SPLIT=90_100` for the former top-10% ladder preset, or set the split to `0_10` for bottom-10%. Use `JS_TOKEN_SELECTION_MODE=random` for random selection.

The main launcher exposes two independent settings:

- `TOKEN_SELECTION_SCORE=divergence|entropy|reward_magnitude|teachability` (default: `divergence`).
  Divergence continues to use `DIVERGENCE_ESTIMATOR=JSD|FKL|RKL`.
- `TOKEN_MASK_SCOPE=both|reward_only|kl_only` (default: `both`).
  These options control **where masking applies**, not whether a loss term exists.
  Both one-term masking ablations require `USE_KL_LOSS=True`.

For example, entropy selection with a dense KL anchor:

```bash
JS_TOKEN_FILTER_ENABLED=True TOKEN_SELECTION_SCORE=entropy TOKEN_MASK_SCOPE=reward_only \
JS_TOP_FRACTION=0.10 JS_TOKEN_SELECTION_MODE=relative \
bash scripts/train_s2d_opd.sh
```

Entropy is `-sum_v p_student(v) log p_student(v)` over the **full vocabulary**,
at the training temperature, obtained from the existing student log-probability
forward. It is not the entropy of renormalized top-16 candidates. Reward magnitude
is `sum_v p_bar_student(v) * abs(log p_teacher(v) - log p_reference(v))`
on the existing Direct-OPD candidate support, with normalized student weights.
Absolute values are taken before summing, so positive and negative shifts do not
cancel. Neither selector needs an extra model forward. Scores and masks are
detached and fixed for the actor updates on that rollout batch.

For divergence, entropy and reward magnitude, all ranking scopes, percentile
intervals and absolute cutoffs apply to the chosen score. Thresholds therefore
have score-specific units; the legacy `js_*` option
names are retained for compatibility. Random selection still ignores scores.
With filtering enabled, the reward and KL
keep ratios are logged separately as `actor/reward_token_keep_ratio` and
`actor/kl_token_keep_ratio` (the latter describes the mask when KL is enabled).

With the default `LOSS_AGG_MODE=token-mean`, each term is divided by its own mask's
valid-position count **within each micro-batch**, then uses the existing gradient
accumulation scaling. This preserves the previous reduction behavior; it is not
a new global token-count reduction across micro-batches or distributed ranks.
The adaptive KL controller still uses the all-token reward statistic. The default
entropy regularization coefficient is zero; if explicitly enabled, entropy
regularization retains the selected-position mask regardless of mask scope.
`JS_TOKEN_FILTER_ENABLED=False` makes reward and KL both dense.

## TA selection + Direct-OPD

Enable the teachability selector from [TA-OPD, Section 4](https://arxiv.org/abs/2605.26844)
through the shared launcher. `LOG_PROB_TOP_K` and `JS_TOP_FRACTION` set candidate
support and the position budget.

```bash
EXPERIMENT_NAME=justrl_qwen3_1p7b_ta_rho0.10_k16 \
JS_TOKEN_FILTER_ENABLED=True TOKEN_SELECTION_SCORE=teachability JS_TOKEN_SELECTION_AGGREGATION=rollout-agg \
JS_TOKEN_SELECTION_MODE=relative LOG_PROB_TOP_K=16 JS_TOP_FRACTION=0.10 \
bash scripts/train_s2d_opd.sh
```

For each response position, the selector computes:

- `D = KL(p_teacher_bar || p_student_bar)` on the **deduplicated union** of
  student and RL-teacher top-k IDs, with both distributions renormalized on that union.
- `C = sum(p_teacher(v) for v in student_topk)`, using full-vocabulary teacher
  probabilities, without renormalizing the coverage mass.
- `score = Norm(D) * Norm(C)`, where `Norm(z) = clip((z - Q05) / (Q95 - Q05 + 1e-8), 0, 1)`.

Quantiles and the top-`ceil(rho * N)` mask are computed once over all valid
positions in the **complete gathered rollout batch**. Padding and, when present,
format-masked responses do not participate. Ties use the earlier flattened
position; empty batches select nothing. This is `rollout-agg`, distinct from the
existing per-response and PPO-mini-batch ranking scopes. Scores and masks stay
detached and fixed throughout the actor updates for this rollout.

This implementation uses exact cross-probabilities on the union, rather than
filling missing top-k probabilities with epsilon. It adds one student scoring
forward on RL-teacher top-k IDs. Teacher scoring is reused. The original student
top-k IDs remain the reward/loss candidates, and the reference teacher continues
to define the Direct-OPD log-ratio reward. The launcher applies the TA mask to
both the reward-driven policy loss and anchor KL. Loss normalization is still
the existing per-micro-batch reduction described above, not TA-OPD's full objective.

The supported configuration is `reward_mode=delta_opd`, `TOP_K_STRATEGY=only_stu`,
FSDP/FSDP2, and actor `ulysses_sequence_parallel_size=1` (the current default).
The existing specified-ID scoring path does not shard target IDs for Ulysses;
TA configuration rejects that combination explicitly. Direct use of the main
launcher requires `TOKEN_SELECTION_SCORE=teachability`,
`JS_TOKEN_SELECTION_AGGREGATION=rollout-agg`, and
`JS_TOKEN_SELECTION_MODE=relative` (or `top_js`).

`ta/disagreement_*`, `ta/compatibility_*`, `ta/score_*`, and
`ta/selected_fraction` report rollout-wide selector statistics.
For matched selector comparisons, also match ranking scope and budget allocation.
The default JSD setting ranks positions within each response, while the TA example
ranks across the rollout.

## Held-out evaluation

The default held-out suite includes AIME26, the two HMMT sets, and BeyondAIME. The bundled BeyondAIME file contains all 100 official test problems in source order with the same boxed-answer prompt and rule-grading format used by AIME and HMMT. [Official BeyondAIME dataset and CC0 license](https://huggingface.co/datasets/ByteDance-Seed/BeyondAIME/blob/c705198ae1043810b1e1693bd879250b51a7a523/README.md)

Set the evaluation manifest, checkpoint registration, and seed as described in the [training runbook](TRAINING_RUNBOOK.md#独立-evaluation). Then evaluate a Hugging Face-format model.

```bash
EVALUATION_SPLIT=heldout bash scripts/eval.sh /path/to/model
```

The launcher uses the training validation path with `VAL_ONLY=True` and generates 32 responses per problem. A `TEST_DATASET` override must match the files and order in the registered split.

To evaluate BeyondAIME on its own, pass the local Hugging Face checkpoint directory to the standalone launcher. It saves the generated evaluation manifest alongside the run outputs and reports `val/beyondaime/avg@32` and `val/beyondaime/pass@32` through the same evaluation path. It defaults to seed 42. Set `EVALUATION_SEED` to match the earlier run when comparing results.

```bash
LOGGER="['console','swanlab']" EXPERIMENT_NAME=my_checkpoint_beyondaime \
  bash scripts/eval_beyondaime.sh /path/to/model
```

## Notes

- `LOGGER="['console']"` disables W&B logging.
- `MANAGE_RAY=True` starts and stops a local Ray head inside the launcher.
- `PYTHON_BIN`, `CUDA_VISIBLE_DEVICES`, and the batch-size variables can be overridden for the local environment.
