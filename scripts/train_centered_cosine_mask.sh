#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  printf '%s\n' 'Usage: bash scripts/train_centered_cosine_mask.sh -0.2|-0.4' >&2
  exit 2
fi
case "$1" in
  -0.2) arm=E3_CENTERED_COSINE_NEG02 ;;
  -0.4) arm=E3_CENTERED_COSINE_NEG04 ;;
  *) printf '%s\n' "Unsupported centered cosine threshold: $1" >&2; exit 2 ;;
esac

export LOGGER=${LOGGER:-"['console', 'swanlab']"}
exec bash "$(dirname "$0")/Multi-Direct-OPD.sh" "$arm"
