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

"""Exercise the same arm, teacher handoff and Student weights as training."""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
pkg = ModuleType("_flip_test")
pkg.__path__ = [str(ROOT / "verl/verl/workers/reward_model")]
sys.modules[pkg.__name__] = pkg
training = importlib.import_module(f"{pkg.__name__}.direct_opd_training")
config = importlib.import_module(f"{pkg.__name__}.direct_opd_config")
scoring = importlib.import_module(f"{pkg.__name__}.direct_opd_scoring")


def test_launcher_matches_avg(tmp_path):
    driver = tmp_path / "dry"
    driver.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    driver.chmod(0o755)
    env = dict(PATH=os.environ["PATH"], PYTHON_BIN=str(driver), OUTPUT_ROOT=str(tmp_path), LOG_ROOT=str(tmp_path))

    def command(*args, **overrides):
        output = subprocess.check_output(["bash", *args], cwd=ROOT, env={**env, **overrides}, text=True)
        return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)

    baseline = command("scripts/Multi-Direct-OPD.sh", "JUSTRL_QUESTA")
    flip = command("scripts/train_conflict_flip.sh", MAX_RESP_LENGTH="8192", ADAPTIVE_KL_LOSS_COEF="False")
    assert flip["+direct_opd_training_arm"] == "JUSTRL_QUESTA_CONFLICT_FLIP"
    assert "Qwen3-1.7B/" in flip["actor_rollout_ref.model.path"]
    assert flip["data.max_response_length"] == "2048"
    assert flip["actor_rollout_ref.actor.adaptive_kl_loss_coef"] == "True"
    assert flip["trainer.total_training_steps"] == "300"
    assert flip.keys() == baseline.keys()
    assert {k for k in flip if flip[k] != baseline[k]} == {
        "+direct_opd_training_arm",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.validation_data_dir",
    }


def test_random_weighted_moments_and_gap():
    generator = torch.Generator().manual_seed(42)
    n = 20_000
    p = torch.full((n, 16), 0.003)
    p[:, [3, 9]] = 0.06 + 0.35 * torch.rand(n, 2, generator=generator)
    j, q = torch.randn((2, n, 16), generator=generator)
    # Force unequal opposite gaps. Both Student rank orders occur and the slots are non-adjacent.
    j[:, 3] = j[:, 9] + 1.5
    q[:, 3] = q[:, 9] - 0.5
    avg = 0.5 * (j + q)
    rollout = scoring.FrozenRollout(
        (),
        torch.ones(1, n, dtype=torch.long),
        torch.ones(1, n, dtype=torch.bool),
        torch.arange(16).expand(1, n, 16),
        p.log()[None],
    )
    result, metrics = training.flip_conflicts(rollout, {1: j, 2: q}, avg, torch.ones(17, dtype=torch.bool))
    assert metrics["conflict_flip/changed_states"] == n
    assert torch.equal(avg, 0.5 * (j + q))
    others = [i for i in range(16) if i not in (3, 9)]
    assert torch.equal(result[:, others], avg[:, others])
    torch.testing.assert_close(result[:, 3] - result[:, 9], avg[:, 9] - avg[:, 3], atol=5e-7, rtol=0)
    for weights in (p, rollout.student_q[0]):
        for power in (1, 2):

            def moment(x, weights=weights, power=power):
                return (weights.double() * x.double().pow(power)).sum(1)

            torch.testing.assert_close(moment(result), moment(avg), atol=5e-7, rtol=5e-7)


def test_dense_flip_only_changes_the_two_eligible_slots(tmp_path, monkeypatch):
    vocab = SimpleNamespace(
        get_vocab=lambda: {str(i): i for i in range(32)},
        all_special_ids=[0],
        get_added_vocab=lambda: {"<think>": 1},
    )
    trainer = SimpleNamespace(
        tokenizer=vocab,
        actor_rollout_wg=SimpleNamespace(world_size=1),
        config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path))),
    )
    avg_cfg = config.default_training_config(
        "models", arm="JUSTRL_QUESTA", student_path="student", dataset="train", prompts=1, responses=1
    )
    flip_cfg = dict(avg_cfg, conflict_flip=True)
    n = 8
    valid = torch.tensor([[True] * (n - 1) + [False]])
    # Column 0 is a control, 1 is added, response position 5 is special, and 7 is masked.
    response = torch.tensor([[23, 22, 21, 20, 19, 0, 18, 0]])
    probs = torch.full((1, n, 16), 0.001)
    probs[0, :, :4] = torch.tensor([0.33, 0.22, 0.15, 0.05])
    probs[0, 1, 3] = 0.049
    batch = SimpleNamespace(
        batch={
            "input_ids": torch.cat([torch.tensor([[17]]), response], 1),
            "attention_mask": torch.cat([torch.ones(1, 1, dtype=torch.bool), valid], 1).long(),
            "position_ids": torch.arange(n + 1)[None],
            "responses": response,
            "response_mask": valid,
            "student_top_k_ids": torch.arange(16).expand(1, n, 16),
            "student_top_k_log_probs": probs.log(),
            "old_log_probs": torch.zeros(1, n),
        },
        non_tensor_batch={"raw_prompt": [[{"role": "user", "content": "test"}]]},
    )
    j, q = torch.zeros(2, n - 1, 16)
    j[:, 2] = 1.5
    q[:, 2] = -0.5
    q[2, 2] = 0.5  # agree
    q[3, 2] = 0  # tie
    q[4, 2] = -1.5  # exact AVG cancellation
    j[6, 2], q[6, 2] = -0.5, 1.5  # Q has the larger absolute gap
    calls = []

    def route(inputs, rollout, group, *, pair, side, report, **kwargs):
        calls.append((pair, side))
        scores = torch.full_like(inputs["candidate_ids"], -5.0, dtype=torch.float)
        if side == "post":
            scores[valid] += {1: j, 2: q}[pair]
        report[pair, side] = (scores, torch.zeros_like(scores, dtype=torch.uint8))
        return scores, f"{pair}_{side}"

    monkeypatch.setattr(training, "score_teacher_route", route)
    groups = dict.fromkeys(config.worker_role(*route) for route in config.teacher_score_routes(flip_cfg).values())
    runs = [training.DenseTraining(trainer, cfg, cfg) for cfg in (avg_cfg, flip_cfg)]
    base, flip = [runtime.score(batch, {1: None, 2: None}, groups, step=1) for runtime in runs]
    assert len(calls) == 8 and calls[:4] == calls[4:]
    expected = base["delta_log_ratio"].clone()
    # mu=.375, so (.5,0) becomes (.25,.75), not (0,.5).
    expected[0, [0, 6], 2:4] = torch.tensor([0.25, 0.75])
    assert flip.keys() == base.keys() == {"delta_log_ratio", "rm_scores"}
    torch.testing.assert_close(flip["delta_log_ratio"], expected)
    torch.testing.assert_close(flip["rm_scores"], probs.log().softmax(-1) * expected)
    torch.testing.assert_close(flip["rm_scores"][valid].mean(), base["rm_scores"][valid].mean())
    assert runs[0].scored_payload != runs[1].scored_payload
    assert not any(k.startswith("conflict_flip/") for k in runs[0].diagnostics)
    stats = runs[1].diagnostics
    assert stats["conflict_flip/eligible_states"] == 5
    assert stats["conflict_flip/conflict_states"] == 3
    assert stats["conflict_flip/changed_states"] == 2
    with pytest.raises(ValueError, match="simultaneous"):
        training.DenseTraining(trainer, dict(flip_cfg, pair_schedule=[(300, 1)]), flip_cfg)


def test_mc_alignment_orientation_and_missing_batch(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    alignment = importlib.import_module("scripts.analyze_conflict_flip_mc")
    m = importlib.import_module("diagnostics.eir_mc.common")
    batches = []
    for i, layer in enumerate(["random", "strong", "control"]):
        point = {
            "id": str(i),
            "pos": 5,
            "layer": layer,
            "batch": i,
            "kind": "conflict" if i < 2 else "agree",
            "post": "same",
            "p1": 0.3,
            "p2": 0.1,
            "new": 8186,
            "a_rank": 2 if i == 0 else 1,
            "dJ": -3 if i == 0 else 1,
            "dQ": 1 if i != 1 else -3,
        }
        batches.append([point])
    payload = {"version": "mock", "batches": batches}
    mid = m.digest(payload)
    doc = {"payload": payload, "sha256": mid}
    rows = []
    for (p,) in batches:
        base = {model + a: {"n": 4, "ok": 2} for model in m.MC for a in "AB"}
        base["S17A"]["ok"] = 4
        base["S4A"]["ok"] = 1
        extra = {arm: {"n": 0, "ok": 0} for arm in base}
        rows.append(dict(p, id=m.digest([mid, p["id"]])[:20], base=base, extra=extra, planned=True))
    pack = {"version": "mock", "manifest": mid, "rows": rows, "n": 4, "metadata": {}}
    result = alignment.compute(doc, pack)
    assert len(result["points"]) == 2
    assert [s["alignment"] for s in result["summary"]] == pytest.approx([0.0375, -0.01875, -0.0375, 0.01875])
    assert result["points"][0]["p_A"] == 0.1
    rows[0]["base"]["BJA"]["n"] = 3
    assert alignment.compute(doc, pack)["summary"][0]["n"] == 0
    with pytest.raises(m.Invalid, match="do not match"):
        alignment.compute(doc, dict(pack, manifest="different"))


def test_ties_and_near_ties_are_distinguished():
    ids = torch.arange(16).expand(1, 2, 16)
    p = torch.full((1, 2, 16), 0.001)
    p[:, :, :2] = torch.tensor([0.4, 0.2])
    rollout = scoring.FrozenRollout((), torch.tensor([[3, 3]]), torch.tensor([[True, True]]), ids, p.log())
    j, q = torch.zeros(2, 2, 16)
    j[:, 0] = 1
    q[0, 0] = -1e-7
    avg = (j + q) / 2
    result, stats = training.flip_conflicts(rollout, {1: j, 2: q}, avg, torch.ones(17, dtype=torch.bool))
    assert stats["conflict_flip/mc_near_tie_conflicts"] == 1
    assert result[0, 0] < result[0, 1]
    assert torch.equal(result[1], avg[1])
