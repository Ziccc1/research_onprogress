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


import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("tokens", [2048, 4096, 8192])
def test_benchmark_launches_matched_isolated_configurations(tokens, tmp_path):
    dry = subprocess.check_output(
        [
            sys.executable,
            str(REPO / "scripts/benchmark_direct_opd.py"),
            "--variant",
            "all",
            "--tokens",
            str(tokens),
            "--dry-run",
        ]
    )
    options = json.loads(dry)
    fake_python = tmp_path / "driver"
    fake_python.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n")
    fake_python.chmod(0o755)

    for side, settings in options.items():
        target = tmp_path / side
        env = {key: value for key, value in os.environ.items() if not key.startswith(("OPD_", "DIRECT_OPD_"))}
        env.update(
            settings,
            PYTHON_BIN=str(fake_python),
            OUTPUT_ROOT=str(target),
            LOG_ROOT=str(target),
            CHECKPOINT_DIR=str(target / "ckpt"),
            TRAIN_LOG=str(target / "train.log"),
        )
        output = subprocess.check_output(
            ["bash", str(REPO / "scripts/Multi-Direct-OPD.sh"), "E3"],
            env=env,
            text=True,
        ).splitlines()
        assert "++ray_kwargs.ray_init.address=local" in output
        assert f"data.max_response_length={tokens}" in output
        assert f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={max(4096, tokens + 1024)}" in output
        assert "trainer.test_freq=0" in output
        assert f"actor_rollout_ref.rollout.max_model_len={tokens + 1024 if side == 'after' else 33792}" in output


@pytest.mark.parametrize("tokens", [2048, 4096, 8192])
@pytest.mark.parametrize(
    "variant, after_rpc_sequences, after_rollout_log_probs",
    [("teacher", "64", "True"), ("transport", "8", "False"), ("all", "64", "False")],
)
def test_benchmark_dry_run_settings(tokens, variant, after_rpc_sequences, after_rollout_log_probs):
    dry = subprocess.check_output(
        [
            sys.executable,
            str(REPO / "scripts/benchmark_direct_opd.py"),
            "--variant",
            variant,
            "--tokens",
            str(tokens),
            "--dry-run",
        ]
    )
    options = json.loads(dry)
    before, after = options["before"], options["after"]
    assert before["OPD_TEACHER_RPC_SEQUENCES_PER_RANK"] == "8"
    assert before["CALCULATE_ROLLOUT_LOG_PROBS"] == "True"
    assert after["OPD_TEACHER_RPC_SEQUENCES_PER_RANK"] == after_rpc_sequences
    assert after["CALCULATE_ROLLOUT_LOG_PROBS"] == after_rollout_log_probs
    if variant in {"teacher", "all"}:
        assert after["OPD_TEACHER_FORWARD_TOKEN_BUDGET"] == str(max(32768, tokens + 1024))


def test_offline_evaluation_verifies_and_retries(tmp_path, monkeypatch):
    evaluator = load("eval_opd_checkpoints")
    source = tmp_path / "global_step_20"
    actor = source / "actor"
    actor.mkdir(parents=True)
    (actor / "fsdp_config.json").write_text(json.dumps({"world_size": 1}))
    shard = actor / "model_world_size_1_rank_0.pt"
    shard.write_bytes(b"model")
    marker = {
        "committed_step": 20,
        "update_digest": "update",
        "sha256": {f"actor/{shard.name}": hashlib.sha256(b"model").hexdigest()},
    }
    (source / "committed_manifest.json").write_text(json.dumps(marker))
    output = tmp_path / "eval"
    output.mkdir()
    env = {"EVALUATION_SEED": "42", "EVALUATION_MANIFEST_SHA256": "manifest", "OPD_HEAD_CHUNK_ROWS": "256"}
    commands = []

    def run(command, *, env, check):
        commands.append(command)
        assert env["OPD_LOCAL_RAY"] == "True"
        assert env["MANAGE_RAY"] == "False"
        assert env["MAX_MODEL_LEN"] == "33792"
        assert env["MAX_VAL_RESP_LENGTH"] == "32768"
        assert "OPD_HEAD_CHUNK_ROWS" not in env
        if Path(command[1]).name == "eval.sh":
            if len(commands) == 2:
                raise subprocess.CalledProcessError(1, command)
            rows = Path(env["OUTPUTS_DIR"]) / "validation_log" / env["EXPERIMENT_NAME"]
            rows.mkdir(parents=True)
            (rows / "0.jsonl").write_text("{}\n")

    monkeypatch.setattr(evaluator.subprocess, "run", run)
    shard.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        evaluator.evaluate(source, 20, output, env)
    assert not commands
    shard.write_bytes(b"model")
    with pytest.raises(subprocess.CalledProcessError):
        evaluator.evaluate(source, 20, output, env)
    done = output / source.name / "result.json"
    assert not done.exists()
    evaluator.evaluate(source, 20, output, env)
    result = json.loads(done.read_text())
    assert result["step"] == 20
    assert (done.parent / result["request_rows"]).is_file()
    evaluator.evaluate(source, 20, output, env)
    assert len(commands) == 4


def test_benchmark_uses_median_timing_max_peaks_and_skips_warmup(tmp_path):
    benchmark = load("benchmark_direct_opd")
    log, gpu = tmp_path / "run.log", tmp_path / "gpu.csv"
    log.write_text(
        "\n".join(
            "ray worker OPD_PERF " + json.dumps({"step": step, "timing_s/gen": gen, "memory/peak": peak})
            for step, gen, peak in [(1, 90, 90), (2, 20, 4), (3, 30, 6)]
        )
    )
    gpu.write_text("ts,0,1024\nts,1,2048\nts,1,N/A\n")
    assert benchmark.summarize(log, gpu, warmup=1) == {
        "steps": [2, 3],
        "validation_steps": [],
        "timing_s/gen": 25,
        "memory/peak": 6,
        "memory/nvml_peak_used_gib": 2,
    }


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"test_freq": 0, "val_before_train": False}, False),
        ({"test_freq": 20, "val_before_train": False}, True),
        ({"test_freq": 0, "val_before_train": True}, True),
        ({"test_freq": 0, "val_before_train": False, "val_only": True}, True),
    ],
)
def test_validation_dataset_is_only_needed_for_scheduled_validation(settings, expected):
    path = REPO / "verl/verl/trainer/ppo/utils.py"
    node = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "need_validation"
    )
    namespace = {"DictConfig": SimpleNamespace}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    assert namespace["need_validation"](SimpleNamespace(trainer=settings)) is expected
