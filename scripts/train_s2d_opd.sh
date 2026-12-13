#!/usr/bin/env bash
set -euo pipefail

# Main S2D-OPD training entry point.
# Relative mode retains the highest JS_TOP_FRACTION using JS_TOKEN_SELECTION_AGGREGATION.
# Absolute mode retains valid tokens at or above JS_DIVERGENCE_THRESHOLD.

if [ "${DEBUG:-0}" = "1" ]; then
  set -x
fi

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/verl:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.99}
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-7200}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-true}
export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export PYTHON_BIN=${PYTHON_BIN:-/usr/bin/python3.12}
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
PYTHON_BIN_DIR=$(cd "$(dirname "${PYTHON_BIN}")" && pwd)
RAY_BIN=${RAY_BIN:-"${PYTHON_BIN_DIR}/ray"}
if [ ! -x "${RAY_BIN}" ]; then
  RAY_BIN=ray
fi


MODEL_ROOT=${MODEL_ROOT:-"${REPO_ROOT}/models"}
DATA_ROOT=${DATA_ROOT:-"${REPO_ROOT}/datasets"}
OUTPUT_ROOT=${OUTPUT_ROOT:-checkpoints}
LOG_ROOT=${LOG_ROOT:-logs}

PROJECT_NAME=${PROJECT_NAME:-s2d-opd}
JS_LADDER_SPLIT=${JS_LADDER_SPLIT:-90_100}
TOKEN_SELECTION_SCORE=${TOKEN_SELECTION_SCORE:-divergence}
TOKEN_MASK_SCOPE=${TOKEN_MASK_SCOPE:-both}
JS_TOKEN_FILTER_ENABLED=${JS_TOKEN_FILTER_ENABLED:-False}
DEFAULT_EXPERIMENT_NAME=justrl_qwen3_1p7b_dense
if [[ "${JS_TOKEN_FILTER_ENABLED}" == [Tt][Rr][Uu][Ee] ]]; then
  DEFAULT_EXPERIMENT_NAME=justrl_qwen3_1p7b_js_${JS_LADDER_SPLIT}_kl
  if [ "${TOKEN_SELECTION_SCORE}" != "divergence" ] || [ "${TOKEN_MASK_SCOPE}" != "both" ]; then
    DEFAULT_EXPERIMENT_NAME=${DEFAULT_EXPERIMENT_NAME}_${TOKEN_SELECTION_SCORE}_${TOKEN_MASK_SCOPE}
  fi
fi
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${DEFAULT_EXPERIMENT_NAME}}
ACTOR_MODEL_PATH=${ACTOR_MODEL_PATH:-"${MODEL_ROOT}/Qwen3-1.7B"}
REWARD_MODEL_PATH=${REWARD_MODEL_PATH:-"${MODEL_ROOT}/JustRL-DeepSeek-1.5B"}
TEACHER_REF_MODEL_PATH=${TEACHER_REF_MODEL_PATH:-"${MODEL_ROOT}/DeepSeek-R1-Distill-Qwen-1.5B"}
TRAIN_DATASET=${TRAIN_DATASET:-"${DATA_ROOT}/train/skywork-or1-math-dapo-original.parquet"}
TEST_DATASET=${TEST_DATASET:-"['${REPO_ROOT}/eval/aime24.parquet','${REPO_ROOT}/eval/aime25.parquet']"}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"${OUTPUT_ROOT}/${EXPERIMENT_NAME}"}
OUTPUTS_DIR=${OUTPUTS_DIR:-"${CHECKPOINT_DIR}/outputs"}
TRAIN_LOG=${TRAIN_LOG:-"${LOG_ROOT}/${EXPERIMENT_NAME}.log"}

ADV_ESTIMATOR=${ADV_ESTIMATOR:-token_reward_direct}
GRPO_OUTCOME_WEIGHT=${GRPO_OUTCOME_WEIGHT:-1.0}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESP_LENGTH=${MAX_RESP_LENGTH:-2048}
MAX_VAL_RESP_LENGTH=${MAX_VAL_RESP_LENGTH:-32768}
TRAIN_CONTEXT=$((MAX_PROMPT_LENGTH + MAX_RESP_LENGTH))
DEFAULT_MODEL_LEN=$((MAX_PROMPT_LENGTH + (MAX_RESP_LENGTH > MAX_VAL_RESP_LENGTH ? MAX_RESP_LENGTH : MAX_VAL_RESP_LENGTH)))
if [ "${OPD_OFFLINE_VALIDATION:-False}" = "True" ]; then
  DEFAULT_MODEL_LEN=$TRAIN_CONTEXT
elif [ "${TEST_FREQ:-20}" = "0" ] && [[ "${VAL_ONLY:-False}" == [fF][aA][lL][sS][eE] ]] && [[ "${VAL_BEFORE_TRAIN:-False}" == [fF][aA][lL][sS][eE] ]] && [[ "${VAL_AT_END:-False}" != [tT][rR][uU][eE] ]]; then
  DEFAULT_MODEL_LEN=$TRAIN_CONTEXT
fi
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$DEFAULT_MODEL_LEN}
MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-128}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
TEMPERATURE=${TEMPERATURE:-1.0}
TEACHER_TEMPERATURE=${TEACHER_TEMPERATURE:-1.0}
REPETITION_PENALTY=${REPETITION_PENALTY:-1.0}
N_RESPONSES=${N_RESPONSES:-4}
LOG_PROB_TOP_K=${LOG_PROB_TOP_K:-16}
TOP_K_STRATEGY=${TOP_K_STRATEGY:-only_stu}
REWARD_WEIGHT_MODE=${REWARD_WEIGHT_MODE:-student_p}
KL_LOSS_COEF=${KL_LOSS_COEF:-2.5}
USE_KL_LOSS=${USE_KL_LOSS:-True}
ADAPTIVE_KL_LOSS_COEF=${ADAPTIVE_KL_LOSS_COEF:-True}
JS_TOP_FRACTION=${JS_TOP_FRACTION:-0.10}
JS_TOKEN_SELECTION_MODE=${JS_TOKEN_SELECTION_MODE:-relative}
JS_TOKEN_SELECTION_AGGREGATION=${JS_TOKEN_SELECTION_AGGREGATION:-response-agg}
JS_DIVERGENCE_THRESHOLD=${JS_DIVERGENCE_THRESHOLD:-0.0}
DIVERGENCE_PERCENTILE_AREAS=${DIVERGENCE_PERCENTILE_AREAS:-[]}
JS_TOKEN_SELECTION_SEED=${JS_TOKEN_SELECTION_SEED:-42}
DIVERGENCE_ESTIMATOR=${DIVERGENCE_ESTIMATOR:-JSD}
ADAPTIVE_KL_LOSS_REWARD_KEY=${ADAPTIVE_KL_LOSS_REWARD_KEY:-delta_opd/weighted_reward_mean}
ADAPTIVE_KL_LOSS_EPS=${ADAPTIVE_KL_LOSS_EPS:-0.01}
ADAPTIVE_KL_LOSS_MIN_COEF=${ADAPTIVE_KL_LOSS_MIN_COEF:-0.5}
ADAPTIVE_KL_LOSS_MAX_COEF=${ADAPTIVE_KL_LOSS_MAX_COEF:-2.5}
MODEL_DTYPE=${MODEL_DTYPE:-fp32}
TEACHER_MODEL_DTYPE=${TEACHER_MODEL_DTYPE:-bf16}
REF_MODEL_DTYPE=${REF_MODEL_DTYPE:-bf16}
TEACHER_FSDP_STRATEGY=${TEACHER_FSDP_STRATEGY:-fsdp}
CALCULATE_ROLLOUT_LOG_PROBS=${CALCULATE_ROLLOUT_LOG_PROBS:-False}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
PARALLEL_SIZE=${PARALLEL_SIZE:-1}
OPTIM_LR=${OPTIM_LR:-1e-6}
if [ -z "${GPU_MEMORY_UTILIZATION:-}" ]; then
  if [ "${MAX_MODEL_LEN}" -gt 9216 ]; then
    GPU_MEMORY_UTILIZATION=0.48
  else
    GPU_MEMORY_UTILIZATION=0.35
  fi
fi
FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-False}
ENFORCE_EAGER=${ENFORCE_EAGER:-False}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
ENABLE_CHUNKED_PREFILL=${ENABLE_CHUNKED_PREFILL:-True}
ENABLE_PREFIX_CACHING=${ENABLE_PREFIX_CACHING:-True}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NUM_NODES=${NUM_NODES:-1}
LOGGER=${LOGGER:-"['console', 'wandb']"}
REWARD_MODEL_ENABLE=${REWARD_MODEL_ENABLE:-True}
TEACHER_REF_REWARD_MODEL_ENABLE=${TEACHER_REF_REWARD_MODEL_ENABLE:-True}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-False}
VAL_ONLY=${VAL_ONLY:-False}
LOG_VAL_GENERATIONS=${LOG_VAL_GENERATIONS:-2}
VAL_N=${VAL_N:-32}
SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:-20}
if [ "${OPD_OFFLINE_VALIDATION:-False}" = "True" ]; then
  if [[ "$VAL_ONLY" != [fF][aA][lL][sS][eE] || "$VAL_BEFORE_TRAIN" != [fF][aA][lL][sS][eE] ]] || (( SAVE_FREQ < 1 )); then
    echo "Offline validation requires checkpointing and a training-only launcher." >&2
    exit 2
  fi
  TEST_FREQ=0
fi
TOTAL_EPOCHS=${TOTAL_EPOCHS:-2}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-300}
IS_PLOT=${IS_PLOT:-True}
MANAGE_RAY=${MANAGE_RAY:-True}
ENABLE_ACTIVATION_OFFLOAD=${ENABLE_ACTIVATION_OFFLOAD:-False}
if [ -z "${ENABLE_GRADIENT_CHECKPOINTING:-}" ]; then
  if [ "${MAX_MODEL_LEN}" -gt 5120 ]; then
    ENABLE_GRADIENT_CHECKPOINTING=True
  else
    ENABLE_GRADIENT_CHECKPOINTING=False
  fi
fi
REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-False}
VLLM_USE_INDUCTOR=${VLLM_USE_INDUCTOR:-True}
VLLM_CUDAGRAPH_MODE=${VLLM_CUDAGRAPH_MODE:-FULL_AND_PIECEWISE}
VLLM_CUDAGRAPH_CAPTURE_SIZES=${VLLM_CUDAGRAPH_CAPTURE_SIZES:-}
VLLM_COMPILE_SIZES=${VLLM_COMPILE_SIZES:-}
VLLM_SPECULATIVE_CONFIG=${VLLM_SPECULATIVE_CONFIG:-}
OPD_HEAD_CHUNK_ROWS=${OPD_HEAD_CHUNK_ROWS:-512}
OPD_TEACHER_RESPONSE_PROJECTION=${OPD_TEACHER_RESPONSE_PROJECTION:-True}
OPD_TEACHER_UNSHARDED=${OPD_TEACHER_UNSHARDED:-True}
OPD_TEACHER_RESIDENT=${OPD_TEACHER_RESIDENT:-True}
OPD_TEACHER_CONCURRENT_RPC=${OPD_TEACHER_CONCURRENT_RPC:-True}
OPD_TEACHER_REUSE_INPUTS=${OPD_TEACHER_REUSE_INPUTS:-True}
OPD_TEACHER_RPC_SEQUENCES_PER_RANK=${OPD_TEACHER_RPC_SEQUENCES_PER_RANK:-64}
OPD_TEACHER_FORWARD_TOKEN_BUDGET=${OPD_TEACHER_FORWARD_TOKEN_BUDGET:-$(( TRAIN_CONTEXT > 65536 ? TRAIN_CONTEXT : 65536 ))}
OPD_TEACHER_LOGIT_CHUNK_SIZE=${OPD_TEACHER_LOGIT_CHUNK_SIZE:-2048}
OPD_ROLLOUT_BF16_SYNC=${OPD_ROLLOUT_BF16_SYNC:-True}

if [[ ! "${JS_LADDER_SPLIT}" =~ ^([0-9]+([.][0-9]+)?)_([0-9]+([.][0-9]+)?)$ ]]; then
  echo "Invalid JS_LADDER_SPLIT='${JS_LADDER_SPLIT}'; expected START_END, for example 90_100." >&2
  exit 2
fi
JS_LADDER_START_PERCENT=${BASH_REMATCH[1]}
JS_LADDER_END_PERCENT=${BASH_REMATCH[3]}

if [ "${OPD_LONG_CONTEXT:-False}" = "True" ]; then
  if [ -z "${DIRECT_OPD_DEFAULT_MODEL_ROOT:-}" ] || [[ ! "${OPD_HEAD_CHUNK_ROWS:-}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Set a positive OPD_HEAD_CHUNK_ROWS with Multi-Direct-OPD.sh to enable long-context training." >&2
    exit 2
  fi
  PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$(( TRAIN_CONTEXT > 16384 ? TRAIN_CONTEXT : 16384 ))}
  ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-$(( TRAIN_CONTEXT > 32768 ? TRAIN_CONTEXT : 32768 ))}
  REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-$ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU}
  OPD_TEACHER_MAX_INPUT_TOKENS=${OPD_TEACHER_MAX_INPUT_TOKENS:-$TRAIN_CONTEXT}
  OPD_TEACHER_FORWARD_TOKEN_BUDGET=${OPD_TEACHER_FORWARD_TOKEN_BUDGET:-$(( TRAIN_CONTEXT > 65536 ? TRAIN_CONTEXT : 65536 ))}
  for budget in "$PPO_MAX_TOKEN_LEN_PER_GPU" "$ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU" "$REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU" "$MAX_MODEL_LEN"; do
    if (( budget < TRAIN_CONTEXT )); then
      echo "Actor, Reference and rollout budgets must cover $TRAIN_CONTEXT tokens." >&2
      exit 2
    fi
  done
fi
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}
ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-32768}
REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-32768}
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-65536}
mkdir -p "${LOG_ROOT}" "${CHECKPOINT_DIR}" "${OUTPUTS_DIR}/validation_log"

VLLM_ENGINE_OVERRIDES=()
DIRECT_OPD_OVERRIDES=()
if [ "${OPD_LOCAL_RAY:-False}" = "True" ]; then
  MANAGE_RAY=False
  DIRECT_OPD_OVERRIDES+=(++ray_kwargs.ray_init.address=local)
fi
if [ "${DIRECT_OPD_PRINT_SETTINGS:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+direct_opd_print_settings=True)
  MANAGE_RAY=False
fi
if [ -n "${DIRECT_OPD_TRAINING_CONFIG:-}" ]; then
  DIRECT_OPD_OVERRIDES+=(+direct_opd_training_config="${DIRECT_OPD_TRAINING_CONFIG}")
fi
if [ -n "${DIRECT_OPD_DEFAULT_MODEL_ROOT:-}" ]; then
  DIRECT_OPD_OVERRIDES+=(+direct_opd_default_model_root="${DIRECT_OPD_DEFAULT_MODEL_ROOT}")
fi
if [ -n "${DIRECT_OPD_TRAINING_ARM:-}" ]; then
  DIRECT_OPD_OVERRIDES+=(+direct_opd_training_arm="${DIRECT_OPD_TRAINING_ARM}")
fi
if [[ "${DIRECT_OPD_TRAINING_ARM:-}" == *TOKENWISE_EIR || "${DIRECT_OPD_TRAINING_ARM:-}" == EIR_AVG_3 ||
      "${DIRECT_OPD_TRAINING_ARM:-}" == EIR_ANGLE || "${DIRECT_OPD_TRAINING_ARM:-}" == W2S_* ||
      "${DIRECT_OPD_TRAINING_ARM:-}" == QUESTA_HALF_REWARD ||
      "${DIRECT_OPD_TRAINING_ARM:-}" == QUESTA_DEEPMATH_SHUFFLED ||
      "${DIRECT_OPD_TRAINING_ARM:-}" == QUESTA_DEEPMATH_PARALLEL ||
      "${DIRECT_OPD_TRAINING_ARM:-}" == QUESTA_DEEPMATH_ORTHOGONAL ||
      "${DIRECT_OPD_TRAINING_ARM:-}" == *_CONTROLLED_KL ]]; then
  DIRECT_OPD_OVERRIDES+=("hydra.run.dir=${OUTPUTS_DIR}/hydra")
  export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${OUTPUTS_DIR}/swanlog}"
fi
if [[ "${DIRECT_OPD_TRAINING_ARM:-}" == SOFT_TOKENWISE_EIR ]]; then
  DIRECT_OPD_OVERRIDES+=(+soft_pair_tau="${SOFT_PAIR_TAU:-0.2}")
fi
if [[ "${DIRECT_OPD_TRAINING_ARM:-}" == DYNAMIC_EIR* ]]; then
  DIRECT_OPD_OVERRIDES+=(+teacher_selection_interval="${TEACHER_SELECTION_INTERVAL:-20}")
fi
if [ -n "${VAL_AT_END:-}" ]; then
  DIRECT_OPD_OVERRIDES+=(+trainer.val_at_end="${VAL_AT_END}")
fi
if [ "${DIRECT_OPD_EVAL:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+direct_opd_eval=True +direct_opd_eval_split="${EVALUATION_SPLIT:-}"
    +direct_opd_eval_manifest="${EVALUATION_MANIFEST:-}" +direct_opd_eval_manifest_sha256="${EVALUATION_MANIFEST_SHA256:-}"
    trainer.resume_mode=disable)
  if [ -n "${EVALUATION_FROZEN_CHECKPOINT:-}" ]; then
    DIRECT_OPD_OVERRIDES+=(+direct_opd_eval_frozen_checkpoint="$EVALUATION_FROZEN_CHECKPOINT"
      +direct_opd_eval_frozen_checkpoint_sha256="${EVALUATION_FROZEN_CHECKPOINT_SHA256:-}")
  fi
fi
for name in MAX_INPUT_TOKENS FORWARD_TOKEN_BUDGET RPC_SEQUENCES_PER_RANK LOGIT_CHUNK_SIZE; do
  variable="OPD_TEACHER_${name}"
  if [ -n "${!variable:-}" ]; then
    key=$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')
    DIRECT_OPD_OVERRIDES+=("+opd_teacher_${key}=${!variable}")
  fi
done
if [ "${OPD_TEACHER_RESPONSE_PROJECTION:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+opd_teacher_response_projection=True)
fi
if [ "${OPD_TEACHER_REUSE_INPUTS:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+opd_teacher_reuse_inputs=True)
fi
if [ "${OPD_ROLLOUT_BF16_SYNC:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+actor_rollout_ref.opd_rollout_bf16_sync=True)
fi
if [ "${OPD_TEACHER_RESIDENT:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+opd_teacher_resident=True)
fi
if [ "${OPD_TEACHER_UNSHARDED:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+opd_teacher_unsharded=True)
fi
if [ "${OPD_TEACHER_CONCURRENT_RPC:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+opd_teacher_concurrent_rpc=True)
fi
if [ "${OPD_STRIPE_ROLLOUT:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+trainer.opd_stripe_rollout=True)
fi
if [ -n "${OPD_HEAD_CHUNK_ROWS:-}" ]; then
  DIRECT_OPD_OVERRIDES+=(+actor_rollout_ref.opd_head_chunk_rows="${OPD_HEAD_CHUNK_ROWS}")
fi
if [ "${OPD_PERF_METRICS:-False}" = "True" ]; then
  DIRECT_OPD_OVERRIDES+=(+actor_rollout_ref.opd_perf_metrics=True)
fi
if [ -n "${ROLLOUT_SEED:-}" ]; then
  DIRECT_OPD_OVERRIDES+=(++actor_rollout_ref.rollout.seed="${ROLLOUT_SEED}")
fi
if [ -n "${VLLM_USE_INDUCTOR}" ]; then
  VLLM_ENGINE_OVERRIDES+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.use_inductor="${VLLM_USE_INDUCTOR}")
fi
if [ -n "${VLLM_CUDAGRAPH_MODE}" ]; then
  VLLM_ENGINE_OVERRIDES+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="${VLLM_CUDAGRAPH_MODE}")
fi
if [ -n "${VLLM_CUDAGRAPH_CAPTURE_SIZES}" ]; then
  VLLM_ENGINE_OVERRIDES+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="${VLLM_CUDAGRAPH_CAPTURE_SIZES}")
fi
if [ -n "${VLLM_COMPILE_SIZES}" ]; then
  VLLM_ENGINE_OVERRIDES+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.compile_sizes="${VLLM_COMPILE_SIZES}")
fi
if [ -n "${VLLM_SPECULATIVE_CONFIG}" ]; then
  VLLM_ENGINE_OVERRIDES+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config="${VLLM_SPECULATIVE_CONFIG}")
fi

if [ "${MANAGE_RAY}" = "True" ]; then
  "${RAY_BIN}" stop --force || true
  "${RAY_BIN}" start --head --disable-usage-stats
  sleep 5
fi

set +e
"${PYTHON_BIN}" -m verl.trainer.main_ppo \
  algorithm.adv_estimator="${ADV_ESTIMATOR}" \
  algorithm.grpo_outcome_weight="${GRPO_OUTCOME_WEIGHT}" \
  data.shuffle=False \
  data.train_files="${TRAIN_DATASET}" \
  data.val_files="${TEST_DATASET}" \
  data.train_batch_size="${MINI_BATCH_SIZE}" \
  data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
  data.max_response_length="${MAX_RESP_LENGTH}" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="${ACTOR_MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_activation_offload="${ENABLE_ACTIVATION_OFFLOAD}" \
  actor_rollout_ref.model.enable_gradient_checkpointing="${ENABLE_GRADIENT_CHECKPOINTING}" \
  actor_rollout_ref.actor.optim.lr="${OPTIM_LR}" \
  actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH_SIZE}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU}" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size="${PARALLEL_SIZE}" \
  actor_rollout_ref.actor.use_kl_loss="${USE_KL_LOSS}" \
  actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}" \
  actor_rollout_ref.actor.adaptive_kl_loss_coef="${ADAPTIVE_KL_LOSS_COEF}" \
  actor_rollout_ref.actor.js_token_filter_enabled="${JS_TOKEN_FILTER_ENABLED}" \
  actor_rollout_ref.actor.js_top_fraction="${JS_TOP_FRACTION}" \
  actor_rollout_ref.actor.js_token_selection_mode="${JS_TOKEN_SELECTION_MODE}" \
  actor_rollout_ref.actor.js_token_selection_aggregation="${JS_TOKEN_SELECTION_AGGREGATION}" \
  actor_rollout_ref.actor.js_divergence_threshold="${JS_DIVERGENCE_THRESHOLD}" \
  actor_rollout_ref.actor.js_ladder_start_percent="${JS_LADDER_START_PERCENT}" \
  actor_rollout_ref.actor.js_ladder_end_percent="${JS_LADDER_END_PERCENT}" \
  "actor_rollout_ref.actor.divergence_percentile_areas=${DIVERGENCE_PERCENTILE_AREAS}" \
  actor_rollout_ref.actor.js_token_selection_seed="${JS_TOKEN_SELECTION_SEED}" \
  actor_rollout_ref.actor.divergence_estimator="${DIVERGENCE_ESTIMATOR}" \
  actor_rollout_ref.actor.token_selection_score="${TOKEN_SELECTION_SCORE}" \
  actor_rollout_ref.actor.token_mask_scope="${TOKEN_MASK_SCOPE}" \
  actor_rollout_ref.actor.adaptive_kl_loss_reward_key="${ADAPTIVE_KL_LOSS_REWARD_KEY}" \
  actor_rollout_ref.actor.adaptive_kl_loss_eps="${ADAPTIVE_KL_LOSS_EPS}" \
  actor_rollout_ref.actor.adaptive_kl_loss_min_coef="${ADAPTIVE_KL_LOSS_MIN_COEF}" \
  actor_rollout_ref.actor.adaptive_kl_loss_max_coef="${ADAPTIVE_KL_LOSS_MAX_COEF}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE}" \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
  actor_rollout_ref.actor.fsdp_config.model_dtype="${MODEL_DTYPE}" \
  actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" \
  actor_rollout_ref.ref.fsdp_config.param_offload="${REF_PARAM_OFFLOAD}" \
  actor_rollout_ref.ref.fsdp_config.model_dtype="${REF_MODEL_DTYPE}" \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature="${TEMPERATURE}" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
  +actor_rollout_ref.rollout.reward_mode=delta_opd \
  +actor_rollout_ref.rollout.log_prob_top_k="${LOG_PROB_TOP_K}" \
  +actor_rollout_ref.rollout.top_k_strategy="${TOP_K_STRATEGY}" \
  +actor_rollout_ref.rollout.reward_weight_mode="${REWARD_WEIGHT_MODE}" \
  +actor_rollout_ref.rollout.teacher_temperature="${TEACHER_TEMPERATURE}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${PARALLEL_SIZE}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
  actor_rollout_ref.rollout.free_cache_engine="${FREE_CACHE_ENGINE}" \
  actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER}" \
  actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}" \
  actor_rollout_ref.rollout.enable_chunked_prefill="${ENABLE_CHUNKED_PREFILL}" \
  actor_rollout_ref.rollout.enable_prefix_caching="${ENABLE_PREFIX_CACHING}" \
  actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.n="${N_RESPONSES}" \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  +actor_rollout_ref.rollout.val_kwargs.max_tokens="${MAX_VAL_RESP_LENGTH}" \
  actor_rollout_ref.rollout.val_kwargs.n="${VAL_N}" \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  actor_rollout_ref.rollout.repetition_penalty="${REPETITION_PENALTY}" \
  actor_rollout_ref.rollout.calculate_log_probs="${CALCULATE_ROLLOUT_LOG_PROBS}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  reward_model.enable="${REWARD_MODEL_ENABLE}" \
  reward_model.strategy="${TEACHER_FSDP_STRATEGY}" \
  +reward_model.reward_kwargs.enable_format_reward=False \
  reward_model.model.path="${REWARD_MODEL_PATH}" \
  reward_model.model.input_tokenizer=null \
  reward_model.model.use_remove_padding=True \
  reward_model.model.fsdp_config.param_offload=False \
  +reward_model.model.dtype="${TEACHER_MODEL_DTYPE}" \
  reward_model.micro_batch_size_per_gpu=24 \
  +teacher_ref_reward_model.enable="${TEACHER_REF_REWARD_MODEL_ENABLE}" \
  +teacher_ref_reward_model.model.path="${TEACHER_REF_MODEL_PATH}" \
  +teacher_ref_reward_model.model.input_tokenizer=null \
  +teacher_ref_reward_model.model.use_remove_padding=True \
  +teacher_ref_reward_model.model.fsdp_config.param_offload=False \
  +teacher_ref_reward_model.model.dtype="${TEACHER_MODEL_DTYPE}" \
  +teacher_ref_reward_model.micro_batch_size_per_gpu=24 \
  custom_reward_function.path="${REPO_ROOT}/verl/verl/utils/reward_score/ttrl_math/__init__.py" \
  custom_reward_function.name=reward_func \
  trainer.val_before_train="${VAL_BEFORE_TRAIN}" \
  trainer.val_only="${VAL_ONLY}" \
  trainer.log_val_generations="${LOG_VAL_GENERATIONS}" \
  trainer.logger="${LOGGER}" \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.validation_data_dir="${OUTPUTS_DIR}/validation_log/${EXPERIMENT_NAME}" \
  trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
  trainer.nnodes="${NUM_NODES}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
  trainer.default_local_dir="${CHECKPOINT_DIR}" \
  trainer.is_plot="${IS_PLOT}" \
  "${VLLM_ENGINE_OVERRIDES[@]}" \
  ${DIRECT_OPD_OVERRIDES[@]+"${DIRECT_OPD_OVERRIDES[@]}"} \
  2>&1 | tee -a "${TRAIN_LOG}"
STATUS=${PIPESTATUS[0]}
set -e

if [ "${MANAGE_RAY}" = "True" ]; then
  "${RAY_BIN}" stop --force || true
fi
exit "${STATUS}"
