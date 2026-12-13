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


"""Run matched Direct-OPD profiles on an isolated single-node 8×H200 allocation."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEACHER = {
    "OPD_TEACHER_RESPONSE_PROJECTION": "True",
    "OPD_TEACHER_RESIDENT": "True",
    "OPD_TEACHER_RPC_SEQUENCES_PER_RANK": "64",
}
TRANSPORT = {
    "CALCULATE_ROLLOUT_LOG_PROBS": "False",
    "OPD_TEACHER_REUSE_INPUTS": "True",
    "OPD_ROLLOUT_BF16_SYNC": "True",
}
PROJECTION = {"OPD_HEAD_CHUNK_ROWS": "256", "OPD_LONG_CONTEXT": "True"}
VARIANTS = (
    "shared-inline",
    "all",
    "teacher",
    "teacher-bf16",
    "projection",
    "transport",
    "resident",
    "offline",
)


def cases(args):
    context = args.tokens + args.prompt_tokens
    baseline = {
        "MAX_RESP_LENGTH": str(args.tokens),
        "MAX_PROMPT_LENGTH": str(args.prompt_tokens),
        "MAX_VAL_RESP_LENGTH": "32768",
        "MAX_MODEL_LEN": str(32768 + args.prompt_tokens),
        "PPO_MAX_TOKEN_LEN_PER_GPU": str(max(4096, context)),
        "REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU": str(max(16384, context)),
        "ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU": str(max(16384, context)),
        "CALCULATE_ROLLOUT_LOG_PROBS": "True",
        "OPD_TEACHER_MAX_INPUT_TOKENS": str(max(8192, context)),
        "OPD_TEACHER_FORWARD_TOKEN_BUDGET": str(max(8192, context)),
        "OPD_TEACHER_RPC_SEQUENCES_PER_RANK": "8",
        "TOTAL_TRAINING_STEPS": str(args.steps),
        "TEST_FREQ": str(args.steps if args.variant == "offline" else 0),
        "SAVE_FREQ": str(args.steps),
        "GPU_MEMORY_UTILIZATION": "0.65",
        "FREE_CACHE_ENGINE": "True",
        "TEACHER_MODEL_DTYPE": "fp32",
        "MODEL_DTYPE": "fp32",
        "OPD_PERF_METRICS": "True",
        "OPD_LOCAL_RAY": "True",
        "MANAGE_RAY": "False",
        "GPUS_PER_NODE": "8",
        "NUM_NODES": "1",
        "RAY_DEDUP_LOGS": "0",
        "LOGGER": "['console']",
        "IS_PLOT": "False",
    }
    if args.variant == "shared-inline":
        # Match all scheduled validation and checkpoint work on the same eight GPUs.
        baseline.update(
            TEST_FREQ=str(min(20, args.steps)),
            SAVE_FREQ=str(min(20, args.steps)),
            VAL_AT_END="True",
            VAL_N="32",
            OPD_OFFLINE_VALIDATION="False",
            CALCULATE_ROLLOUT_LOG_PROBS="False",
        )
    candidate = baseline.copy()
    if args.variant == "shared-inline":
        candidate.update(
            OPD_TEACHER_RPC_SEQUENCES_PER_RANK="64",
            OPD_TEACHER_FORWARD_TOKEN_BUDGET=str(max(32768, context)),
        )
    if args.variant in {"all", "teacher", "teacher-bf16"}:
        candidate.update(TEACHER)
        candidate["OPD_TEACHER_FORWARD_TOKEN_BUDGET"] = str(max(32768, context))
    if args.variant == "teacher-bf16":
        baseline = candidate.copy()
        candidate["TEACHER_MODEL_DTYPE"] = "bf16"
    if args.variant in {"all", "projection"}:
        candidate.update(PROJECTION)
    if args.variant in {"all", "transport"}:
        candidate.update(TRANSPORT)
    if args.variant in {"all", "resident", "offline"}:
        candidate.update(
            OPD_OFFLINE_VALIDATION="True",
            MAX_MODEL_LEN=str(context),
            GPU_MEMORY_UTILIZATION=str(args.rollout_util),
        )
    if args.variant == "resident":
        baseline = candidate.copy()
        candidate["FREE_CACHE_ENGINE"] = "False"
    return {"before": baseline, "after": candidate}


def summarize(log_path, gpu_path, warmup):
    with log_path.open() as stream:
        steps = {}
        validation_steps = set()
        for line in stream:
            if "OPD_PERF " in line:
                data = json.loads(line.split("OPD_PERF ", 1)[1])
                if (
                    data.pop("validation/has_avg32", False)
                    and data.get("timing_s/testing", 0) > 0
                ):
                    validation_steps.add(data["step"])
                if data["step"] > warmup:
                    steps[data["step"]] = data
    rows = list(steps.values())
    result = {"steps": sorted(steps), "validation_steps": sorted(validation_steps)}
    for key in sorted({k for row in rows for k in row} - {"step"}):
        values = [row[key] for row in rows if key in row]
        result[key] = (
            max(values) if key.startswith("memory/") else statistics.median(values)
        )
    peak = 0.0
    with gpu_path.open() as stream:
        for line in stream:
            _, _, used_mib = line.rpartition(",")
            try:
                peak = max(peak, float(used_mib))
            except ValueError:
                continue
    if peak:
        result["memory/nvml_peak_used_gib"] = peak / 1024
    return result


def run_case(arm, output, settings, warmup):
    output.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("OPD_", "DIRECT_OPD_"))
    }
    for key in (
        "DIRECT_OPD_PRINT_SETTINGS",
        "DIRECT_OPD_EVAL",
        "CALCULATE_ROLLOUT_LOG_PROBS",
    ):
        env.pop(key, None)
    log = output / "train.log"
    gpu = output / "gpu.csv"
    env.update(
        settings,
        PYTHON_BIN=sys.executable,
        EXPERIMENT_NAME=output.name,
        LOG_ROOT=str(output),
        OUTPUT_ROOT=str(output),
        CHECKPOINT_DIR=str(output / "checkpoints"),
        OUTPUTS_DIR=str(output / "outputs"),
        TRAIN_LOG=str(log),
    )
    started = time.monotonic()
    with gpu.open("w") as stream:
        sampler = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,memory.used",
                "--format=csv,noheader,nounits",
                "--loop-ms=500",
            ],
            stdout=stream,
        )
        try:
            result = subprocess.run(
                ["bash", str(REPO / "scripts/Multi-Direct-OPD.sh"), arm],
                env=env,
                check=False,
            )
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
    summary = summarize(log, gpu, warmup) if log.is_file() else {"steps": []}
    summary.update(status=result.returncode, job_wall_s=time.monotonic() - started)
    return summary


def print_table(results):
    print("| Metric | Before | After |\n|---|---:|---:|")
    keys = {key for result in results.values() for key in result} - {
        "steps",
        "validation_steps",
    }
    for key in sorted(keys):
        values = [results[side].get(key) for side in ("before", "after")]
        cells = [f"{value:.4g}" if value is not None else "—" for value in values]
        print(f"| {key} | {cells[0]} | {cells[1]} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=(2048, 4096, 8192), default=2048)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument(
        "--arm",
        choices=(
            "E1",
            "E2",
            "E3",
            "E4",
            "E5",
            "JUSTRL_DEEPSCALER",
            "DEEPSCALER_DEEPMATH",
        ),
        default="E3",
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--variant", choices=VARIANTS, default="shared-inline")
    parser.add_argument("--rollout-util", type=float, default=0.35)
    parser.add_argument("--order", choices=("ab", "ba"), default="ab")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        args.prompt_tokens < 1
        or not 0 <= args.warmup < args.steps
        or not 0 < args.rollout_util < 1
    ):
        parser.error(
            "Require positive prompt-tokens, 0 <= warmup < steps and 0 < rollout-util < 1"
        )
    settings = cases(args)
    if args.dry_run:
        print(json.dumps(settings, indent=2, sort_keys=True))
        return 0

    import torch

    devices = [
        torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())
    ]
    if len(devices) != 8 or any(
        "H200" not in device.name or device.total_memory < 130 * 1024**3
        for device in devices
    ):
        parser.error("Run in a job with exactly eight allocated 141 GB H200 GPUs")
    if args.output:
        output = args.output.resolve()
        if output.is_relative_to(REPO):
            parser.error("Keep benchmark outputs outside the repository")
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = Path(tempfile.mkdtemp(prefix="opd-ab-", dir="/tmp"))
    print(f"Benchmark output: {output}", flush=True)
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    order = ("before", "after") if args.order == "ab" else ("after", "before")
    results = {}
    for side in order:
        results[side] = run_case(args.arm, output / side, settings[side], args.warmup)
        (output / "summary.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )
    print_table(results)
    expected = list(range(args.warmup + 1, args.steps + 1))
    if args.variant == "shared-inline":
        frequency = int(settings["before"]["TEST_FREQ"])
        scheduled = sorted({*range(frequency, args.steps + 1, frequency), args.steps})
        if any(r.get("validation_steps") != scheduled for r in results.values()):
            print(
                f"Missing or unexpected inline avg@32; expected steps: {scheduled}",
                file=sys.stderr,
            )
            return 1
    return int(
        any(
            result["status"] or result["steps"] != expected
            for result in results.values()
        )
    )


if __name__ == "__main__":
    sys.exit(main())
