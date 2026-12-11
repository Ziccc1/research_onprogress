#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  printf '%s\n' 'Usage: bash scripts/eval_beyondaime.sh MODEL_PATH' >&2
  exit 2
fi
if [ ! -d "$1" ]; then
  printf 'Expected a local Hugging Face model directory: %s\n' "$1" >&2
  exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/.." && pwd)
model=$(cd "$1" && pwd -P)
export PYTHON_BIN=${PYTHON_BIN:-$(command -v python || command -v python3)}
export PYTHONPATH="$repo_root/verl:${PYTHONPATH:-}"
export EVALUATION_SEED=${EVALUATION_SEED:-42}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-beyondaime_$(date -u +%Y%m%dT%H%M%SZ)_$$}
export LOGGER=${LOGGER:-"['console']"}

cd "$repo_root"
checkpoint_dir=${CHECKPOINT_DIR:-${OUTPUT_ROOT:-checkpoints}/$EXPERIMENT_NAME}
outputs_dir=${OUTPUTS_DIR:-$checkpoint_dir/outputs}
mkdir -p "$outputs_dir"
outputs_dir=$(cd "$outputs_dir" && pwd -P)

registration=$("$PYTHON_BIN" - "$repo_root" "$model" "$EVALUATION_SEED" "$outputs_dir" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
from verl.workers.reward_model.direct_opd_admission import snapshot_identity
from verl.workers.reward_model.direct_opd_metrics import stable_prompt_key

repo, model, seed_arg, outputs_dir = sys.argv[1:]
eval_dir = Path(repo) / "eval"
model = Path(model)
seed = int(seed_arg)
if not 0 <= seed < 2**31:
    raise SystemExit("EVALUATION_SEED must be in [0, 2**31)")
request_seeds = [(seed + index) % 2**31 for index in range(32)]


def register_split(*files):
    paths = [eval_dir / file for file in files]
    keys = [
        stable_prompt_key(row["data_source"], row["prompt"])
        for path in paths
        for row in pq.read_table(path, columns=["data_source", "prompt"]).to_pylist()
    ]
    return {
        "base_seed": seed,
        "request_seeds": request_seeds,
        "dataset_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
        "prompt_keys": keys,
    }


manifest = {
    "schema": 1,
    "splits": {
        "validation": register_split("aime24.parquet", "aime25.parquet"),
        "heldout": register_split("beyondaime.parquet"),
    },
}
snapshot = snapshot_identity({"model": str(model), "tokenizer": str(model), "revision": model.name})
payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
manifest_hash = hashlib.sha256(payload).hexdigest()
manifest_path = Path(outputs_dir) / f"beyondaime-manifest-{manifest_hash}.json"
with NamedTemporaryFile(dir=outputs_dir, delete=False) as stream:
    tmp = Path(stream.name)
    try:
        stream.write(payload)
        stream.flush()
        tmp.replace(manifest_path)
    finally:
        tmp.unlink(missing_ok=True)
print(seed, manifest_hash, snapshot["snapshot_sha256"])
PY
)
read -r EVALUATION_SEED EVALUATION_MANIFEST_SHA256 EVALUATION_FROZEN_CHECKPOINT_SHA256 <<< "$registration"
export EVALUATION_SEED EVALUATION_MANIFEST_SHA256 EVALUATION_FROZEN_CHECKPOINT_SHA256
export EVALUATION_MANIFEST="$outputs_dir/beyondaime-manifest-$EVALUATION_MANIFEST_SHA256.json"
export EVALUATION_SPLIT=heldout EVALUATION_FROZEN_CHECKPOINT="$model"
export TEST_DATASET="['$repo_root/eval/beyondaime.parquet']"
unset DIRECT_OPD_TRAINING_ARM DIRECT_OPD_TRAINING_CONFIG DIRECT_OPD_DEFAULT_MODEL_ROOT DIRECT_OPD_PRINT_SETTINGS

bash "$script_dir/eval.sh" "$model"
