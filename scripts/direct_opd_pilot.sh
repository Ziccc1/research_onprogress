#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ]; then
  printf '%s\n' "Usage: bash scripts/direct_opd_pilot.sh CONFIG.json" >&2
  exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
config=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$repo"
export PYTHONPATH="$repo/verl:$repo/verl/verl/workers/reward_model:${PYTHONPATH:-}"
python_bin=${PYTHON_BIN:-python}
preflight_args=()
if [ -n "${DIRECT_OPD_TRAINING_ARM:-}" ]; then
  preflight_args+=(--arm "$DIRECT_OPD_TRAINING_ARM")
fi
if [ "${DIRECT_OPD_PRINT_SETTINGS:-False}" != "True" ]; then
  "$python_bin" -m verl.workers.reward_model.direct_opd_preflight "$config" "${preflight_args[@]}"
else
  export MANAGE_RAY=False
fi
mapfile -t settings < <("$python_bin" -c 'import json,sys; c=json.load(open(sys.argv[1],encoding="utf-8")); print(c["student"]["model"], c["dataset"], c["prompts"], c["responses"], c["pilot_seed"], sep="\n")' "$config")
export ACTOR_MODEL_PATH="${settings[0]}"
export TRAIN_DATASET="${settings[1]}"
export MINI_BATCH_SIZE="${settings[2]}"
export N_RESPONSES="${settings[3]}"
export DIRECT_OPD_PILOT_CONFIG="$config"
if [ -z "${DIRECT_OPD_TRAINING_ARM:-}" ]; then
  export ROLLOUT_SEED="${settings[4]}"
fi
export JS_TOKEN_FILTER_ENABLED=False TOKEN_SELECTION_SCORE=divergence TOP_K_STRATEGY=only_stu LOG_PROB_TOP_K=16
export REWARD_WEIGHT_MODE=student_p ADV_ESTIMATOR=token_reward_direct LOSS_AGG_MODE=token-mean
export REWARD_MODEL_ENABLE=True TEACHER_REF_REWARD_MODEL_ENABLE=False VAL_ONLY=False VAL_BEFORE_TRAIN=False
export LOGGER=${LOGGER:-"['console']"}
export GPUS_PER_NODE=${GPUS_PER_NODE:-8} NUM_NODES=${NUM_NODES:-1} MANAGE_RAY=${MANAGE_RAY:-False}
exec bash "$repo/scripts/train_s2d_opd.sh"
