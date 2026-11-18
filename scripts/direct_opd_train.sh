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
exec bash "$(dirname "$0")/direct_opd_pilot.sh" "$2"
