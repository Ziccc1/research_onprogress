#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
  printf '%s\n' 'Usage: bash scripts/direct_opd_train.sh E1|E2|E3 CONFIG.json' >&2
  exit 2
fi
case "$1" in
  E1|E2|E3) export DIRECT_OPD_TRAINING_ARM="$1" ;;
  *) printf '%s\n' 'Choose training arm E1, E2, or E3' >&2; exit 2 ;;
esac
: "${TRAINING_SEED:?Set TRAINING_SEED to the registered run seed}"
: "${TOTAL_TRAINING_STEPS:?Set TOTAL_TRAINING_STEPS to the registered run budget}"
export ROLLOUT_SEED="$TRAINING_SEED"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-direct_opd_${DIRECT_OPD_TRAINING_ARM}_seed${TRAINING_SEED}}"
repo=$(cd "$(dirname "$0")/.." && pwd)
config=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
cd "$repo"
export PYTHONPATH="$repo/verl:$repo/verl/verl/workers/reward_model:${PYTHONPATH:-}"
python_bin=${PYTHON_BIN:-python}
if [ "${DIRECT_OPD_PRINT_SETTINGS:-False}" != "True" ]; then
  "$python_bin" -m verl.workers.reward_model.direct_opd_preflight "$config" --arm "$DIRECT_OPD_TRAINING_ARM"
else
  export MANAGE_RAY=False
fi
settings_output=$("$python_bin" -c '
import sys

from verl.workers.reward_model.direct_opd_config import read_config

config = read_config(sys.argv[1], arm=sys.argv[2])
print(config["student"]["model"], config["dataset"], config["prompts"], config["responses"], sep="\n")
' "$config" "$DIRECT_OPD_TRAINING_ARM")
mapfile -t settings <<< "$settings_output"
export ACTOR_MODEL_PATH="${settings[0]}"
export TRAIN_DATASET="${settings[1]}"
export MINI_BATCH_SIZE="${settings[2]}"
export N_RESPONSES="${settings[3]}"
export DIRECT_OPD_TRAINING_CONFIG="$config"
export JS_TOKEN_FILTER_ENABLED=False TOKEN_SELECTION_SCORE=divergence TOP_K_STRATEGY=only_stu LOG_PROB_TOP_K=16
export REWARD_WEIGHT_MODE=student_p ADV_ESTIMATOR=token_reward_direct LOSS_AGG_MODE=token-mean
export REWARD_MODEL_ENABLE=True TEACHER_REF_REWARD_MODEL_ENABLE=False VAL_ONLY=False VAL_BEFORE_TRAIN=False
export LOGGER=${LOGGER:-"['console', 'wandb']"}
export GPUS_PER_NODE=${GPUS_PER_NODE:-8} NUM_NODES=${NUM_NODES:-1} MANAGE_RAY=${MANAGE_RAY:-False}
exec bash "$repo/scripts/train_s2d_opd.sh"
