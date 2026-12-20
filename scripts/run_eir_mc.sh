#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled SWANLAB_MODE=disabled VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "${PYTHON_BIN:-python3}" -m diagnostics.eir_mc.run "$@"
