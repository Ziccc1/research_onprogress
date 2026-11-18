#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
export PYTHON_BIN=${PYTHON_BIN:-$(command -v python)}

if [ "${1:-}" = "prepare-data" ]; then
  shift
  exec "$PYTHON_BIN" scripts/prepare_skywork_math.py "$@"
fi

if [ "$#" -gt 1 ]; then
  printf '%s\n' 'Usage: bash scripts/Multi-Direct-OPD.sh [E1|E2|E3] | prepare-data --input RAW --output TRAIN' >&2
  exit 2
fi
case "${1:-E3}" in
  E1|E2|E3) export DIRECT_OPD_TRAINING_ARM="${1:-E3}" ;;
  *) printf '%s\n' 'Choose training arm E1, E2, or E3' >&2; exit 2 ;;
esac

export MODEL_ROOT="${MODEL_ROOT:-$repo/models}"
export ACTOR_MODEL_PATH="${ACTOR_MODEL_PATH:-$MODEL_ROOT/Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e}"
export DIRECT_OPD_DEFAULT_MODEL_ROOT="$MODEL_ROOT"
unset DIRECT_OPD_TRAINING_CONFIG

export ROLLOUT_SEED="${TRAINING_SEED:-42}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-direct_opd_${DIRECT_OPD_TRAINING_ARM}_default_seed${ROLLOUT_SEED}}"
export JS_TOKEN_FILTER_ENABLED=False TOKEN_SELECTION_SCORE=divergence TOP_K_STRATEGY=only_stu LOG_PROB_TOP_K=16
export REWARD_WEIGHT_MODE=student_p ADV_ESTIMATOR=token_reward_direct LOSS_AGG_MODE=token-mean
export REWARD_MODEL_ENABLE=True TEACHER_REF_REWARD_MODEL_ENABLE=False VAL_ONLY=False VAL_BEFORE_TRAIN=False
export LOGGER=${LOGGER:-"['console']"} MANAGE_RAY=${MANAGE_RAY:-False}
exec bash "$repo/scripts/train_s2d_opd.sh"
