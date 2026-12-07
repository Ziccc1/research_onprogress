#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

if [ "$#" -ne 1 ]; then
  echo "Usage: bash scripts/eval.sh MODEL_PATH" >&2
  exit 2
fi

export ACTOR_MODEL_PATH="$1"
: "${EVALUATION_SPLIT:?Set EVALUATION_SPLIT to validation or heldout}"
: "${EVALUATION_SEED:?Set the registered evaluation seed}"
: "${EVALUATION_MANIFEST:?Set the registered evaluation manifest path}"
: "${EVALUATION_MANIFEST_SHA256:?Set the registered evaluation manifest SHA-256}"
: "${EXPERIMENT_NAME:?Set a unique evaluation run name}"

export PYTHON_BIN=${PYTHON_BIN:-$(command -v python)}
case "$EVALUATION_SPLIT" in
  validation)
    export TEST_DATASET=${TEST_DATASET:-"['${REPO_ROOT}/eval/aime24.parquet','${REPO_ROOT}/eval/aime25.parquet']"}
    ;;
  heldout)
    : "${EVALUATION_FROZEN_CHECKPOINT:?Set the previously selected checkpoint path}"
    : "${EVALUATION_FROZEN_CHECKPOINT_SHA256:?Set the registered SHA-256 of the selected checkpoint snapshot}"
    export TEST_DATASET=${TEST_DATASET:-"['${REPO_ROOT}/eval/aime26.parquet','${REPO_ROOT}/eval/hmmt_nov_2025.parquet','${REPO_ROOT}/eval/hmmt_feb_2026.parquet','${REPO_ROOT}/eval/beyondaime.parquet']"}
    ;;
  *) echo "Invalid evaluation split" >&2; exit 2 ;;
esac
export VAL_BEFORE_TRAIN=True
export VAL_ONLY=True
export DIRECT_OPD_EVAL=True
export VAL_N=32
export ROLLOUT_SEED="$EVALUATION_SEED"
export JS_TOKEN_FILTER_ENABLED=False
export TOKEN_SELECTION_SCORE=divergence
export REWARD_MODEL_ENABLE=False
export TEACHER_REF_REWARD_MODEL_ENABLE=False
export LOGGER=${LOGGER:-"['console', 'wandb']"}
export MANAGE_RAY=${MANAGE_RAY:-False}

exec bash "${SCRIPT_DIR}/train_s2d_opd.sh"
