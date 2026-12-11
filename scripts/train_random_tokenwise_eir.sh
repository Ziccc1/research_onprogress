#!/usr/bin/env bash
set -euo pipefail

if (( $# )); then
  echo "Usage: bash scripts/train_random_tokenwise_eir.sh" >&2
  exit 2
fi
exec bash "$(dirname "$0")/Multi-Direct-OPD.sh" RANDOM_TOKENWISE_EIR
