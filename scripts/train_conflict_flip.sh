#!/usr/bin/env bash
set -euo pipefail

if (( $# )); then
  echo "Usage: bash scripts/train_conflict_flip.sh" >&2
  exit 2
fi
exec bash "$(dirname "$0")/Multi-Direct-OPD.sh" JUSTRL_QUESTA_CONFLICT_FLIP
