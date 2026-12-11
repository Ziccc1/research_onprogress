#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -gt 1 ]; then
  printf '%s\n' 'Usage: bash scripts/Multi-Direct-OPD.sh [ARM]' \
    'Arms: E1 E2 E3 E4 E5 JUSTRL_QUESTA JUSTRL_DEEPSCALER JUSTRL_DEEPMATH' \
    '      QUESTA_DEEPSCALER QUESTA_DEEPMATH DEEPSCALER_DEEPMATH JUSTRL_THEN_QUESTA QUESTA_THEN_JUSTRL' \
    '      E3_CENTERED_COSINE_NEG02 E3_CENTERED_COSINE_NEG04 DYNAMIC_EIR DYNAMIC_EIR_MASK' \
    '      TOKENWISE_EIR RANDOM_TOKENWISE_EIR SOFT_TOKENWISE_EIR EIR_AVG_3 EIR_ANGLE W2S_AVG_3 W2S_SUM_3' >&2
  exit 2
fi
case "${1:-E3}" in
  E1|E2|E3|E4|E5|JUSTRL_QUESTA|JUSTRL_DEEPSCALER|JUSTRL_DEEPMATH|\
  QUESTA_DEEPSCALER|QUESTA_DEEPMATH|DEEPSCALER_DEEPMATH|JUSTRL_THEN_QUESTA|QUESTA_THEN_JUSTRL|\
  E3_CENTERED_COSINE_NEG02|E3_CENTERED_COSINE_NEG04|DYNAMIC_EIR|DYNAMIC_EIR_MASK|\
  TOKENWISE_EIR|RANDOM_TOKENWISE_EIR|SOFT_TOKENWISE_EIR|EIR_AVG_3|EIR_ANGLE|W2S_AVG_3|W2S_SUM_3)
    export DIRECT_OPD_TRAINING_ARM="${1:-E3}" ;;
  *) printf '%s\n' "Unknown Direct-OPD training arm: $1" >&2; exit 2 ;;
esac

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
export PYTHON_BIN=${PYTHON_BIN:-$(command -v python)}
export MODEL_ROOT="${MODEL_ROOT:-$repo/models}"
if [[ "$DIRECT_OPD_TRAINING_ARM" == W2S_* ]]; then
  default_actor_path="$MODEL_ROOT/Qwen3-4B/3101254bbe4169895668a0e7653c3fd1f313576e"
else
  default_actor_path="$MODEL_ROOT/Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
fi
export ACTOR_MODEL_PATH="${ACTOR_MODEL_PATH:-$default_actor_path}"
export DIRECT_OPD_DEFAULT_MODEL_ROOT="$MODEL_ROOT"
unset DIRECT_OPD_TRAINING_CONFIG

export ROLLOUT_SEED="${TRAINING_SEED:-42}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-300}"
if [[ "$DIRECT_OPD_TRAINING_ARM" == E4 || "$DIRECT_OPD_TRAINING_ARM" == E5 ]]; then
  export VAL_AT_END="${VAL_AT_END:-False}"
  default_experiment_name="direct_opd_${DIRECT_OPD_TRAINING_ARM}_scale${TOTAL_TRAINING_STEPS}_seed${ROLLOUT_SEED}"
else
  default_experiment_name="direct_opd_${DIRECT_OPD_TRAINING_ARM}_default_seed${ROLLOUT_SEED}"
fi
if [[ "$DIRECT_OPD_TRAINING_ARM" == DYNAMIC_EIR* ]]; then
  export TEACHER_SELECTION_INTERVAL="${TEACHER_SELECTION_INTERVAL:-20}"
  default_experiment_name="direct_opd_${DIRECT_OPD_TRAINING_ARM}_i${TEACHER_SELECTION_INTERVAL}_steps${TOTAL_TRAINING_STEPS}_seed${ROLLOUT_SEED}"
elif [[ "$DIRECT_OPD_TRAINING_ARM" == SOFT_TOKENWISE_EIR ]]; then
  export SOFT_PAIR_TAU="${SOFT_PAIR_TAU:-0.2}"
  if [[ ! "$SOFT_PAIR_TAU" =~ ^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]]; then
    echo "SOFT_PAIR_TAU must be a positive number, e.g. 0.2" >&2
    exit 2
  fi
  default_experiment_name="direct_opd_SOFT_TOKENWISE_EIR_tau${SOFT_PAIR_TAU}_steps${TOTAL_TRAINING_STEPS}_seed${ROLLOUT_SEED}"
elif [[ "$DIRECT_OPD_TRAINING_ARM" == *TOKENWISE_EIR || "$DIRECT_OPD_TRAINING_ARM" == EIR_AVG_3 || "$DIRECT_OPD_TRAINING_ARM" == EIR_ANGLE || "$DIRECT_OPD_TRAINING_ARM" == W2S_* ]]; then
  default_experiment_name="direct_opd_${DIRECT_OPD_TRAINING_ARM}_steps${TOTAL_TRAINING_STEPS}_seed${ROLLOUT_SEED}"
fi
if [[ "$DIRECT_OPD_TRAINING_ARM" == DYNAMIC_EIR* || "$DIRECT_OPD_TRAINING_ARM" == *TOKENWISE_EIR || "$DIRECT_OPD_TRAINING_ARM" == EIR_AVG_3 || "$DIRECT_OPD_TRAINING_ARM" == EIR_ANGLE || "$DIRECT_OPD_TRAINING_ARM" == W2S_* ]]; then
  export LOGGER=${LOGGER:-"['console', 'swanlab']"}
fi
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-$default_experiment_name}"
export JS_TOKEN_FILTER_ENABLED=False TOKEN_SELECTION_SCORE=divergence TOP_K_STRATEGY=only_stu LOG_PROB_TOP_K=16
export REWARD_WEIGHT_MODE=student_p ADV_ESTIMATOR=token_reward_direct LOSS_AGG_MODE=token-mean
export REWARD_MODEL_ENABLE=True TEACHER_REF_REWARD_MODEL_ENABLE=False VAL_ONLY=False VAL_BEFORE_TRAIN=False
export LOGGER=${LOGGER:-"['console', 'wandb']"} MANAGE_RAY=${MANAGE_RAY:-False}
exec bash "$repo/scripts/train_s2d_opd.sh"
