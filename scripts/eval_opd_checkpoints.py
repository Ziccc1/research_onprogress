# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Evaluate published Direct-OPD checkpoints in an independently provisioned job."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def model_manifest(checkpoint, step):
    """Read the commit marker and verify exactly the model shards the merger will load."""
    marker = (checkpoint / "committed_manifest.json").read_bytes()
    data = json.loads(marker)
    if data["committed_step"] != step or not data["update_digest"]:
        raise ValueError(f"Commit manifest does not describe step {step}")
    actor = checkpoint / "actor"
    world_size = int(json.loads((actor / "fsdp_config.json").read_text())["world_size"])
    expected = {
        f"actor/model_world_size_{world_size}_rank_{rank}.pt"
        for rank in range(world_size)
    }
    actual = {
        f"actor/{path.name}" for path in actor.glob("model_world_size_*_rank_*.pt")
    }
    model_hashes = {
        name: digest
        for name, digest in data["sha256"].items()
        if name.startswith("actor/model_")
    }
    if not expected or expected != actual or expected != model_hashes.keys():
        raise ValueError(f"Wrong model shard set at step {step}")
    return hashlib.sha256(marker).hexdigest(), model_hashes


def evaluate(checkpoint, step, output, env):
    run = output / checkpoint.name
    run.mkdir(exist_ok=True)
    done = run / "result.json"
    fingerprint, shards = model_manifest(checkpoint, step)
    if done.is_file():
        result = json.loads(done.read_text())
        if (
            result["manifest_sha256"],
            result["evaluation_manifest_sha256"],
            result["evaluation_seed"],
        ) != (
            fingerprint,
            env["EVALUATION_MANIFEST_SHA256"],
            env["EVALUATION_SEED"],
        ):
            raise ValueError(
                f"Existing step {step} result belongs to a different checkpoint or evaluation"
            )
        requests = run / result["request_rows"]
        if requests.is_file() and requests.stat().st_size:
            return

    for name, expected in shards.items():
        with (checkpoint / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Model shard checksum mismatch: {checkpoint / name}")

    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=run))
    hf = attempt / "hf"
    eval_env = {
        **env,
        "EVALUATION_SPLIT": "validation",
        "EXPERIMENT_NAME": f"direct-opd-step-{step}",
        "CHECKPOINT_DIR": str(attempt / "eval-checkpoints"),
        "OUTPUTS_DIR": str(attempt / "results"),
        "TRAIN_LOG": str(attempt / "evaluation.log"),
        "LOG_ROOT": str(attempt),
        "MAX_VAL_RESP_LENGTH": "32768",
        "USE_KL_LOSS": "False",
        "CALCULATE_ROLLOUT_LOG_PROBS": "False",
        "GPU_MEMORY_UTILIZATION": env.get("EVAL_GPU_MEMORY_UTILIZATION", "0.65"),
        "MAX_MODEL_LEN": str(int(env.get("MAX_PROMPT_LENGTH", "1024")) + 32768),
        "MANAGE_RAY": "False",
        "OPD_LOCAL_RAY": "True",
        "OPD_OFFLINE_VALIDATION": "False",
        "OPD_LONG_CONTEXT": "False",
    }
    for key in (
        "DIRECT_OPD_TRAINING_ARM",
        "DIRECT_OPD_DEFAULT_MODEL_ROOT",
        "DIRECT_OPD_TRAINING_CONFIG",
        "OPD_HEAD_CHUNK_ROWS",
        "SKIP_ROLLOUT",
        "DIRECT_OPD_PRINT_SETTINGS",
    ):
        eval_env.pop(key, None)
    print(f"Evaluating committed step {step} in {attempt}", flush=True)
    subprocess.run(
        ["bash", str(SCRIPTS / "convert_fsdp_to_hf.sh"), str(checkpoint), str(hf)],
        env=eval_env,
        check=True,
    )
    subprocess.run(
        ["bash", str(SCRIPTS / "eval.sh"), str(hf)], env=eval_env, check=True
    )
    rows = list(
        (attempt / "results" / "validation_log" / eval_env["EXPERIMENT_NAME"]).glob(
            "*.jsonl"
        )
    )
    if len(rows) != 1 or rows[0].stat().st_size == 0:
        raise RuntimeError(
            f"Evaluation produced no complete request rows for step {step}"
        )
    result = {
        "step": step,
        "request_rows": str(rows[0].relative_to(run)),
        "manifest_sha256": fingerprint,
        "evaluation_manifest_sha256": eval_env["EVALUATION_MANIFEST_SHA256"],
        "evaluation_seed": eval_env["EVALUATION_SEED"],
        "attempt": attempt.name,
    }
    staging = attempt / "result.json"
    staging.write_text(json.dumps(result, sort_keys=True) + "\n")
    staging.replace(done)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument(
        "--last-step",
        type=int,
        help="Poll until this step is evaluated. Default: process current commits.",
    )
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args()
    if (
        args.last_step is not None and args.last_step < 1
    ) or not 0 < args.poll_seconds <= 60:
        parser.error(
            "last-step must be positive and poll-seconds must be within (0, 60]"
        )
    env = dict(os.environ)
    for key in ("EVALUATION_MANIFEST", "EVALUATION_MANIFEST_SHA256", "EVALUATION_SEED"):
        if not env.get(key):
            parser.error(f"Set {key} for the registered validation split")
    env["PYTHON_BIN"] = sys.executable
    source, output = args.checkpoint_root.resolve(), args.output_root.resolve()
    if output.is_relative_to(source):
        parser.error("Use a separate evaluation output root")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = set()
        while True:
            published = {}
            for checkpoint in source.glob("global_step_*"):
                suffix = checkpoint.name.removeprefix("global_step_")
                if (
                    suffix.isdecimal()
                    and (checkpoint / "committed_manifest.json").is_file()
                ):
                    step = int(suffix)
                    if step > 0 and (args.last_step is None or step <= args.last_step):
                        published[step] = checkpoint
            for step in sorted(published.keys() - completed):
                evaluate(published[step], step, output, env)
                completed.add(step)
            if args.last_step is None or args.last_step in completed:
                return
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
