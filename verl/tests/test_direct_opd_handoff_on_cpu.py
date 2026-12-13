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
import importlib
import json
import math
import pickle
import random
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

package = ModuleType("_direct_opd_handoff")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "verl" / "workers" / "reward_model")]
sys.modules[package.__name__] = package
metrics = importlib.import_module(f"{package.__name__}.direct_opd_metrics")
configuration = importlib.import_module(f"{package.__name__}.direct_opd_config")
preflight = importlib.import_module(f"{package.__name__}.direct_opd_preflight")
training = importlib.import_module(f"{package.__name__}.direct_opd_training")
scoring = importlib.import_module(f"{package.__name__}.direct_opd_scoring")
sequence = importlib.import_module(f"{package.__name__}.direct_opd_sequence")
update = importlib.import_module(f"{package.__name__}.direct_opd_update")
admission = importlib.import_module(f"{package.__name__}.direct_opd_admission")
metric_report = importlib.import_module(f"{package.__name__}.direct_opd_metric_report")


@pytest.mark.parametrize("arm,pairs", [("E1", ("1",)), ("E2", ("2",)), ("E3", ("1", "2"))])
def test_default_config_uses_the_registered_snapshot_layout_without_manifests(arm, pairs):
    example_path = Path(__file__).resolve().parents[2] / "scripts" / "direct_opd_train.example.json"
    example = configuration.read_config(example_path, arm=arm)
    config = configuration.default_training_config(
        "models", arm=arm, student_path=example["student"]["model"],
        dataset=example["dataset"], prompts=128, responses=4,
    )
    assert tuple(config["pairs"]) == pairs
    assert config["contract"] == configuration.S2D_DIRECT_IDS
    assert example["contract"] == configuration.CONTRACT
    assert all(key not in config for key in ("admission", "tokenizer_audit"))
    for pair in pairs:
        for side in ("pre", "post"):
            assert config["pairs"][pair][side]["revision"] == example["pairs"][pair][side]["revision"]
            assert Path(config["pairs"][pair][side]["model"]) == Path(example["pairs"][pair][side]["model"])


def student_think_batch():
    candidates = torch.tensor([151667, 151668, *range(100, 114)]).expand(2, 2, 16).clone()
    return SimpleNamespace(
        batch={
            "input_ids": torch.tensor([[0, 31, 32, 151667, 42], [33, 34, 35, 51, 0]]),
            "attention_mask": torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
            "position_ids": torch.tensor([[0, 4, 5, 6, 7], [3, 4, 5, 6, 7]]),
            "responses": torch.tensor([[151667, 42], [51, 0]]),
            "response_mask": torch.tensor([[True, True], [True, False]]),
            "student_top_k_ids": candidates,
            "student_top_k_log_probs": torch.linspace(-0.5, -2, 16).expand(2, 2, 16),
        },
        non_tensor_batch={"raw_prompt": [[{"role": "user", "content": "One"}], [{"role": "user", "content": "Two"}]]},
    )


class DirectIDTeacher:
    config = SimpleNamespace(vocab_size=151936)

    def __init__(self, strength):
        self.strength = strength
        self.calls = []

    def __call__(self, *, input_ids, attention_mask, position_ids, use_cache):
        assert use_cache is False
        self.calls.append((input_ids.tolist(), attention_mask.tolist(), position_ids.tolist()))
        context = ((input_ids % 17) * attention_mask).cumsum(dim=-1) + position_ids
        vocab = torch.arange(self.config.vocab_size, dtype=torch.float32) % 19
        return SimpleNamespace(logits=context.unsqueeze(-1) * vocab * self.strength)


@pytest.mark.parametrize("arm", ["E1", "E2", "E3"])
def test_default_arms_score_think_with_original_inputs_and_preserve_dense_reward(arm):
    batch = student_think_batch()
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    config = configuration.default_training_config(
        "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1,
    )
    routes = {int(pair): None for pair in config["pairs"]}
    expected_shifts = {}

    def scorer(pair, plans):
        assert [(p.batch, p.state) for p in plans] == [(0, 0), (0, 1), (1, 0)]
        assert all(p.teacher_ids == p.student_ids for p in plans)
        sides = []
        for strength in (0.001 * pair, 0.003 * pair):
            teacher = DirectIDTeacher(strength)
            scores = scoring.score_teacher_states(teacher, plans, device="cpu", max_input_tokens=8, micro_batch_size=3)
            assert teacher.calls == [(
                [[31, 32, 0], [31, 32, 151667], [33, 34, 35]],
                [[1, 1, 0], [1, 1, 1], [1, 1, 1]],
                [[4, 5, 0], [4, 5, 6], [3, 4, 5]],
            )]
            full_logits = teacher(
                **{name: batch.batch[name] for name in ("input_ids", "attention_mask", "position_ids")},
                use_cache=False,
            ).logits
            expected = full_logits[[0, 0, 1], [2, 3, 2]].log_softmax(-1).gather(
                -1, rollout.topk_ids[rollout.response_mask],
            )
            torch.testing.assert_close(torch.tensor([row.scores for row in scores]), expected)
            assert all(row.failures == (None,) * 16 for row in scores)
            sides.append((expected, [tuple(zip(row.scores, row.failures, strict=True)) for row in scores]))
        expected_shifts[pair] = sides[1][0] - sides[0][0]
        return sides[0][1], sides[1][1]

    report = scoring.score_rollout(rollout, routes, scorer, config)
    first = scoring.CandidateKey(0, 0, 0, 151667)
    assert next(iter(report)) == first
    assert all(side["teacher_id"] == 151667 for side in report[first].values())
    rewards = scoring.prepare_dense_reward(report, rollout, tuple(routes))
    expected_shift = torch.stack(list(expected_shifts.values())).mean(dim=0)
    assert rewards["rm_scores"].shape == (2, 2, 16)
    torch.testing.assert_close(rewards["delta_log_ratio"][rollout.response_mask], expected_shift)
    torch.testing.assert_close(
        rewards["rm_scores"][rollout.response_mask], rollout.student_q[rollout.response_mask] * expected_shift,
    )
    assert rewards["rm_scores"][1, 1].eq(0).all()


def test_direct_ids_reject_response_coordinate_mismatch_and_out_of_range_teacher_ids():
    batch = student_think_batch()
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    batch.batch["responses"] = batch.batch["responses"].flip(0)
    wrong = training.frozen_from_batch(batch, direct_ids=True)
    with pytest.raises(ValueError, match="response coordinates do not align"):
        scoring.plan_rollout(wrong, {1: None}, 8, direct_ids=True)

    teacher = DirectIDTeacher(0.001)
    first = next(scoring.plan_rollout(rollout, {1: None}, 8, direct_ids=True)[1])
    out_of_range = teacher.config.vocab_size
    bad_prefix = replace(first, prefix=(out_of_range, *first.prefix[1:]))
    bad_candidate = replace(first, batch=1, teacher_ids=(out_of_range, *first.teacher_ids[1:]))
    prefix, candidate = scoring.score_teacher_states(
        teacher, (bad_prefix, bad_candidate), device="cpu", max_input_tokens=8, micro_batch_size=2,
    )
    assert prefix.failures == ("TEACHER_PREFIX_ID_OUT_OF_RANGE",) * 16
    assert prefix.scores == (None,) * 16
    assert candidate.failures[0] == "TEACHER_ID_OUT_OF_RANGE"
    assert candidate.scores[0] is None and candidate.scores[1] is not None
    assert teacher.calls[0][0] == [[31, 32]]


def test_sequence_rpc_sends_compact_shards_without_changing_request():
    rows, prompt_width, response_width, ranks = 8, 8, 16, 2
    mask = torch.ones((rows, response_width), dtype=torch.bool)
    mask[:4, 8:] = False
    width = prompt_width + response_width
    ids = torch.arange(rows * width).view(rows, width)
    attention = torch.cat((torch.ones((rows, prompt_width), dtype=torch.bool), mask), dim=-1)
    positions = torch.arange(width).expand_as(ids)
    candidates = torch.arange(rows * response_width * 16).view(rows, response_width, 16)
    rollout = scoring.FrozenRollout(
        ((),) * rows, ids[:, prompt_width:], mask, candidates, torch.zeros_like(candidates, dtype=torch.float32),
        (ids, attention, positions),
    )
    inputs = sequence.sequence_inputs(rollout, max_input_tokens=32)
    config = dict(teacher_rpc_sequences_per_rank=2, teacher_forward_token_budget=32,
                  teacher_logit_chunk_size=1, rpc_timeout=30)
    replies = []
    seen = []
    measurements = {}

    def sizes(payload):
        tensors = (payload,) if isinstance(payload, torch.Tensor) else payload.values()
        return (
            sum(t.numel() * t.element_size() for t in tensors),
            sum(t.untyped_storage().nbytes() for t in tensors),
            len(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)),
        )

    def rpc(shards, settings):
        start = len(seen)
        end = start + ranks * config["teacher_rpc_sequences_per_rank"]
        batch_width = int(inputs["attention_mask"][start:end].sum(-1).max())
        # Recreate the previous request, including its per-dispatch contiguous conversion before chunking.
        legacy = {name: value[start:end] for name, value in inputs.items()}
        for name in ("input_ids", "attention_mask", "position_ids"):
            legacy[name] = legacy[name][:, :batch_width].contiguous()
        before = [{name: value.chunk(ranks)[rank] for name, value in legacy.items()} for rank in range(ranks)]
        assert before[1]["candidate_ids"].is_contiguous() and before[1]["candidate_ids"].storage_offset() > 0
        assert before[1]["candidate_ids"].untyped_storage().nbytes() > 4096
        replies.clear()
        for rank, (shard, old, (revision, _, _)) in enumerate(zip(shards, before, settings, strict=True)):
            assert tuple(shard) == tuple(old) == sequence.INPUT_FIELDS
            seen.extend(shard["row_ids"].tolist())
            for name, value in shard.items():
                torch.testing.assert_close(value, old[name], rtol=0, atol=0, check_dtype=True)
                assert value.is_contiguous() and value.storage_offset() == 0
                assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
            digest = update.dense_payload_digest(old, sequence.INPUT_FIELDS)
            assert update.dense_payload_digest(shard, sequence.INPUT_FIELDS) == digest
            if start == 0 and rank == 1:
                measurements["full shard"] = sizes(old), sizes(shard)
                measurements["candidate IDs"] = sizes(old["candidate_ids"]), sizes(shard["candidate_ids"])
            shape = shard["candidate_ids"].shape
            replies.append(sequence.SequenceReply(
                rank, revision, digest, torch.zeros(shape), torch.zeros(shape, dtype=torch.uint8),
            ))
        return list(range(ranks))

    group = SimpleNamespace(world_size=ranks, score_direct_opd_sequences=rpc)
    transport = SimpleNamespace(wait=lambda refs, **kwargs: (refs[-1:], refs[:-1]),
                                get=lambda ref, **kwargs: replies[ref])
    sequence.score_teacher_route(inputs, rollout, group, pair=1, side="pre", revision="fixture",
                                 config=config, report={}, transport=transport)
    assert seen == list(range(rows))
    for name, (old, new) in measurements.items():
        assert old[0] == new[0] == new[1] < old[1]
        assert new[2] < old[2]
        print(f"{name} (logical/storage/pickle bytes): {old} -> {new}")
    assert measurements["candidate IDs"][0][0] == 4096
    compact = torch.zeros((3, 4))
    assert sequence._compact_rpc_tensor(compact) is compact
    strided = compact.t()
    dense = sequence._compact_rpc_tensor(strided)
    assert dense.is_contiguous() and dense.untyped_storage().nbytes() == strided.untyped_storage().nbytes()
    torch.testing.assert_close(dense, strided)


@pytest.mark.parametrize(
    ("arm", "step", "expected_pairs"),
    [
        ("E1", 1, (1,)),
        ("E2", 1, (2,)),
        ("E3", 19, (1, 2)),
        ("E3", 20, (1, 2)),
        ("E4", 50, (1, 2, 3)),
        ("E5", 50, (1, 2, 3, 4)),
        ("JUSTRL_QUESTA", 300, (1, 2)),
        ("JUSTRL_DEEPSCALER", 300, (1, 3)),
        ("JUSTRL_DEEPMATH", 300, (1, 4)),
        ("QUESTA_DEEPSCALER", 300, (2, 3)),
        ("QUESTA_DEEPMATH", 300, (2, 4)),
        ("DEEPSCALER_DEEPMATH", 300, (3, 4)),
        ("JUSTRL_THEN_QUESTA", 150, (1,)),
        ("JUSTRL_THEN_QUESTA", 151, (2,)),
        ("QUESTA_THEN_JUSTRL", 150, (2,)),
        ("QUESTA_THEN_JUSTRL", 151, (1,)),
    ],
)
def test_sequence_training_matches_prefix_oracle_and_shards_by_response(
    arm, step, expected_pairs, tmp_path, monkeypatch,
):
    batch = student_think_batch()
    batch.batch["responses"][0, 1] = batch.batch["input_ids"][0, -1] = 151645  # EOS is scored, never embedded.
    batch.batch["student_top_k_ids"][0, 1, 0] = 151645
    batch.batch["old_log_probs"] = torch.zeros(2, 2)
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    config = configuration.default_training_config(
        "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1,
    )
    resources = {int(pair): None for pair in config["pairs"]}
    parts = scoring.plan_rollout(rollout, resources, 8, direct_ids=True)
    for pair in parts:
        parts[pair] = tuple(parts[pair])
    replies = []
    returned_scores = {}
    rpc_calls = []

    def fake_route(pair, side):
        strength = pair * (0.001 if side == "pre" else 0.003)
        oracle = scoring.score_teacher_states(
            DirectIDTeacher(strength), parts[pair], device="cpu", max_input_tokens=8, micro_batch_size=1,
        )

        def rpc(shards, settings):
            rpc_calls.append((pair, side))
            assert [shard["row_ids"].tolist() for shard in shards] == [[0], [1]]
            replies.clear()
            for rank, (shard, (revision, budget, chunk)) in enumerate(zip(shards, settings, strict=True)):
                teacher = DirectIDTeacher(strength)
                scores, codes = sequence.score_teacher_sequences(
                    teacher, shard, device="cpu", token_budget=budget, logit_chunk_size=1,
                    vocab_size=teacher.config.vocab_size,
                )
                assert len(teacher.calls) == 1
                assert teacher.calls[0][0] == ([[31, 32, 151667]] if rank == 0 else [[33, 34, 35]])
                expected = torch.tensor([item.scores for item in oracle if item.batch == rank])
                valid = rollout.response_mask[rank:rank + 1]
                # The scalar FP32 log_softmax can differ by more than 1e-4 on ARM.
                # Check the sequence scorer against an FP64 reference below.
                torch.testing.assert_close(scores[valid], expected, atol=2e-4, rtol=0)
                model_input = {key: shard[key] for key in ("input_ids", "attention_mask", "position_ids")}
                logits = teacher(**model_input, use_cache=False).logits[0, shard["predictors"][valid]].double()
                precise = logits.log_softmax(-1).gather(-1, shard["candidate_ids"][valid])
                torch.testing.assert_close(scores[valid], precise.float(), atol=2e-6, rtol=0)
                assert not codes.any()
                returned_scores[pair, side, rank] = scores
                replies.append(sequence.SequenceReply(
                    rank, revision, update.dense_payload_digest(shard, sequence.INPUT_FIELDS), scores, codes,
                ))
            return list(range(len(replies)))

        return SimpleNamespace(world_size=2, score_direct_opd_sequences=rpc), oracle

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(
        wait=lambda refs, **kwargs: (refs[-1:], refs[:-1]), get=lambda ref, **kwargs: replies[ref],
    ))
    shared_pre_pair = next((pair for pair in resources if pair != 2), None)
    groups, scores = {}, {}
    for pair in resources:
        for side in ("pre", "post"):
            if side == "pre" and pair not in (2, shared_pre_pair):
                assert config["pairs"][str(pair)][side] == config["pairs"][str(shared_pre_pair)][side]
                scores[pair, side] = scores[shared_pre_pair, side]
            else:
                groups[configuration.worker_role(pair, side)], scores[pair, side] = fake_route(pair, side)
    trainer = SimpleNamespace(actor_rollout_wg=SimpleNamespace(world_size=2),
                              config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path))))
    runtime = training.DenseTraining(trainer, config, config)
    runtime.stop_workers = lambda: None
    monitor_step = len(expected_pairs) > 1 and step % 10 == 0
    with monkeypatch.context() as before:
        before.setattr(sequence, "_compact_rpc_tensor", lambda tensor: tensor)
        unpacked = runtime.score(batch, resources, groups, step - 1 if monitor_step else step)
        unpacked_scores = returned_scores.copy()
        assert not any(key.startswith("reward_geometry/") for key in runtime.diagnostics)
    returned_scores.clear()
    rpc_calls.clear()
    result = runtime.score(batch, resources, groups, step)
    expected_routes = [
        (pair, side) for pair in expected_pairs for side in ("pre", "post")
        if side == "post" or pair in (2, shared_pre_pair)
    ]
    assert rpc_calls == expected_routes
    assert runtime.diagnostics["training/teacher_count"] == len(expected_pairs)
    assert runtime.diagnostics["training/teacher_scoring_checkpoint_count"] == len(expected_routes)
    assert returned_scores.keys() == unpacked_scores.keys() == {
        (pair, side, rank) for pair, side in expected_routes for rank in (0, 1)
    }
    if "pair_schedule" in config:
        assert runtime.diagnostics["training/active_teacher_pair"] == expected_pairs[0]
        baseline_config = configuration.default_training_config(
            "models", arm=f"E{expected_pairs[0]}", student_path="student", dataset="train", prompts=2, responses=1,
        )
        baseline = training.DenseTraining(trainer, baseline_config, baseline_config)
        baseline_result = baseline.score(batch, dict.fromkeys(expected_pairs), groups, step)
        for name, value in result.items():
            assert torch.equal(value, baseline_result[name])
    for key, value in returned_scores.items():
        assert torch.equal(value, unpacked_scores[key])
    for name, value in result.items():
        assert torch.equal(value, unpacked[name])
    monitored = {key for key in runtime.diagnostics if key.startswith("reward_geometry/")}
    teacher_names = {1: "justrl_deepseek", 2: "questa_nemotron", 3: "deepscaler", 4: "deepmath"}
    if monitor_step:
        assert "reward_geometry/across_teachers_variance" in monitored
        for left, right in combinations(expected_pairs, 2):
            stem = f"reward_geometry/{teacher_names[left]}__{teacher_names[right]}"
            assert f"{stem}/raw_cosine_similarity" in monitored
            assert f"{stem}/centered_cosine_similarity" in monitored
            assert f"{stem}/centered_cancellation_ratio" in monitored
            assert f"{stem}/sign_agreement_ratio" in monitored
        sign_keys = [key for key in monitored if key.endswith("/sign_agreement_ratio")]
        assert len(sign_keys) == math.comb(len(expected_pairs), 2)
    else:
        assert not monitored
    shifts = [torch.tensor([row.scores for row in scores[pair, "post"]])
              - torch.tensor([row.scores for row in scores[pair, "pre"]]) for pair in expected_pairs]
    expected = torch.stack(shifts).mean(dim=0)
    assert runtime.diagnostics["implicit_reward/average/mean"] == pytest.approx(expected.mean().item(), abs=1e-4)
    torch.testing.assert_close(result["delta_log_ratio"][rollout.response_mask], expected, atol=2e-4, rtol=0)
    torch.testing.assert_close(result["rm_scores"][rollout.response_mask],
                               expected * rollout.student_q[rollout.response_mask], atol=3e-5, rtol=0)
    assert not result["rm_scores"][~rollout.response_mask].any()
    manifest, receipts = runtime.preparation
    assert isinstance(manifest, update.SequenceUpdateManifest)
    assert manifest.pairs == expected_pairs
    assert {key for key in runtime.diagnostics if key.startswith("implicit_reward/") and key.endswith("/p50")} == {
        f"implicit_reward/{name}/p50" for name in ("average", *(teacher_names[pair] for pair in expected_pairs))
    }
    if shared_pre_pair in expected_pairs:
        receipts_by_role = dict(receipts)
        shared = receipts_by_role[configuration.worker_role(shared_pre_pair, "pre")]
        for pair in expected_pairs:
            assert (receipts_by_role[configuration.worker_role(pair, "pre")] == shared) == (pair != 2)
    update.validate_shards(manifest, receipts)
    with pytest.raises(update.UpdateRejected, match="Missing"):
        update.validate_shards(manifest, receipts[:-1])


@pytest.mark.parametrize(
    ("arm", "threshold", "kept"),
    [
        ("E3_CENTERED_COSINE_NEG02", -0.2, [[False, False], [True, False]]),
        ("E3_CENTERED_COSINE_NEG04", -0.4, [[False, True], [True, False]]),
    ],
)
def test_centered_cosine_arm_scores_full_rollout_and_binds_state_mask(arm, threshold, kept, tmp_path, monkeypatch):
    batch = student_think_batch()
    batch.batch["old_log_probs"] = torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
    config = configuration.default_training_config(
        "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1,
    )
    assert tuple(config["pairs"]) == ("1", "2")
    assert config["centered_cosine_threshold"] == threshold
    left = torch.tensor([1.0, -1.0] + [0.0] * 14)
    partial_conflict = torch.tensor([-1.0, 1.0, 3.0, -3.0] + [0.0] * 12)
    shifts = {1: left.expand(3, -1) + 5, 2: torch.stack((-left, partial_conflict, left)) + 12}
    calls = []

    def score_route(_inputs, rollout, _group, *, pair, side, report, **kwargs):
        calls.append((pair, side))
        scores = torch.zeros_like(rollout.student_log_probs)
        if side == "post":
            scores[rollout.response_mask] = shifts[pair]
        report[pair, side] = (scores, torch.zeros_like(scores, dtype=torch.uint8))
        return scores, f"{pair}_{side}"

    monkeypatch.setattr(training, "score_teacher_route", score_route)
    trainer = SimpleNamespace(
        actor_rollout_wg=SimpleNamespace(world_size=1),
        config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path))),
    )
    runtime = training.DenseTraining(trainer, config, config)
    routes = [(pair, side) for pair in (1, 2) for side in ("pre", "post")]
    groups = dict.fromkeys(configuration.worker_role(*route) for route in routes)
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    original_mask = rollout.response_mask.clone()
    tensors = runtime.score(batch, dict.fromkeys((1, 2)), groups, step=1)

    assert calls == routes
    assert tensors[update.DIRECT_OPD_LOSS_MASK].tolist() == kept
    assert torch.equal(batch.batch["response_mask"], original_mask)
    expected = (shifts[1] + shifts[2]) / 2
    torch.testing.assert_close(
        tensors["rm_scores"][rollout.response_mask], expected * rollout.student_q[rollout.response_mask],
    )
    assert runtime.diagnostics["training/filtered_state_ratio"] == pytest.approx((3 - sum(map(sum, kept))) / 3)
    payload = {**batch.batch, **tensors}
    assert runtime.preparation[0].scored_input == update.scored_payload_digest(payload)
    del payload[update.DIRECT_OPD_LOSS_MASK]
    assert runtime.preparation[0].scored_input != update.scored_payload_digest(payload)


def test_centered_cosine_keeps_exact_threshold_and_constant_rows():
    left = torch.tensor([[1.0, -1.0, 1.0, -1.0] + [0.0] * 12]).expand(3, -1)
    right = torch.tensor([
        [-1.0, 1.0, -1.0, 1.0, 6.0, -6.0, 3.0, -3.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0],
        [-2.0, 2.0, -2.0, 2.0, 6.0, -6.0, 2.0, -2.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [3.0] * 16,
    ])
    assert metrics.centered_cosine_below(left + 5, right + 12, -0.2).tolist() == [False, True, False]
    assert metrics.centered_cosine_below(left + 5, right + 12, -0.4).tolist() == [False, False, False]


def test_implicit_reward_summary_and_state_centering():
    left = torch.tensor([[1.0, 2.0, 3.0]])
    right = torch.tensor([[3.0, 2.0, 1.0]])
    result = metrics.implicit_reward_metrics({"left": left, "right": right}, (left + right) / 2, include_geometry=True)
    assert result["implicit_reward/left/std"] == pytest.approx(math.sqrt(2 / 3))
    assert [result[f"implicit_reward/left/p{p}"] for p in (1, 5, 50, 95, 99)] == pytest.approx(
        [1.02, 1.1, 2.0, 2.9, 2.98]
    )
    assert result["implicit_reward/average/std"] == 0
    pair = "reward_geometry/left__right"
    assert result[f"{pair}/raw_cosine_similarity"] == pytest.approx(10 / 14)
    assert result[f"{pair}/centered_cosine_similarity"] == pytest.approx(-1)
    assert result[f"{pair}/raw_cancellation_ratio"] == 0
    assert result[f"{pair}/centered_cancellation_ratio"] == 1
    assert result[f"{pair}/sign_agreement_ratio"] == 1
    assert result["reward_geometry/across_teachers_variance"] == pytest.approx(2 / 3)
    torch.testing.assert_close(left, torch.tensor([[1.0, 2.0, 3.0]]))
    torch.testing.assert_close(right, torch.tensor([[3.0, 2.0, 1.0]]))

    zeros = torch.zeros_like(left)
    result = metrics.implicit_reward_metrics({"left": zeros, "right": zeros}, zeros, include_geometry=True)
    assert not any(key.startswith(pair) for key in result)


def test_sequence_forward_restores_row_order_and_marks_invalid_prefix():
    batch = student_think_batch()
    batch.batch["attention_mask"][1] = torch.tensor([0, 0, 1, 1, 0])
    batch.batch["responses"][0, 0] = batch.batch["input_ids"][0, 3] = DirectIDTeacher.config.vocab_size
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    inputs = sequence.sequence_inputs(rollout, 8)
    teacher = DirectIDTeacher(0.001)
    scores, codes = sequence.score_teacher_sequences(
        teacher, inputs, device="cpu", token_budget=3, logit_chunk_size=1, vocab_size=teacher.config.vocab_size,
    )
    assert [call[0] for call in teacher.calls] == [[[35]], [[31, 32, 0]]]
    assert torch.isfinite(scores[[0, 1], [0, 0]]).all()
    assert codes[0, 1].eq(sequence.PREFIX_RANGE).all() and scores[0, 1].isnan().all()
    assert not codes[1].any() and not scores[1, 1].any()


@pytest.mark.parametrize(("defect", "failed_side"), [
    ("missing", "pre"), ("missing", "post"), ("misordered", "pre"), ("nonfinite", "pre"), ("out_of_range", "pre"),
])
@pytest.mark.parametrize(("arm", "step", "pair"), [
    ("E1", 1, 1), ("E5", 1, 1), ("JUSTRL_THEN_QUESTA", 151, 2), ("QUESTA_THEN_JUSTRL", 151, 1),
])
def test_sequence_scoring_rejects_entire_step_and_preserves_rank_evidence(
    defect, failed_side, arm, step, pair, tmp_path, monkeypatch,
):
    batch = student_think_batch()
    batch.batch["old_log_probs"] = torch.zeros(2, 2)
    if defect == "out_of_range":
        batch.batch["student_top_k_ids"][1, 0, 0] = DirectIDTeacher.config.vocab_size
    config = configuration.default_training_config(
        "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1,
    )
    replies = []

    def rpc(shards, settings):
        replies.clear()
        for rank, (shard, (revision, budget, chunk)) in enumerate(zip(shards, settings, strict=True)):
            scores, codes = sequence.score_teacher_sequences(
                DirectIDTeacher(0.001), shard, device="cpu", token_budget=budget, logit_chunk_size=chunk,
                vocab_size=DirectIDTeacher.config.vocab_size,
            )
            replies.append(sequence.SequenceReply(
                rank, revision, update.dense_payload_digest(shard, sequence.INPUT_FIELDS), scores, codes,
            ))
        return [0, 1]

    def get(ref, **kwargs):
        if ref == 1 and replies[ref].revision == config["pairs"][str(pair)][failed_side]["revision"]:
            if defect == "missing":
                raise RuntimeError("rank disconnected")
            if defect == "misordered":
                return replace(replies[ref], input_digest=replies[0].input_digest)
            if defect == "nonfinite":
                replies[ref].scores[0, 0, 0] = torch.nan
        return replies[ref]

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(wait=lambda refs, **kwargs: (refs[:1], refs[1:]), get=get))
    group = SimpleNamespace(world_size=2, score_direct_opd_sequences=rpc)
    trainer = SimpleNamespace(actor_rollout_wg=SimpleNamespace(world_size=2),
                              config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path))))
    runtime = training.DenseTraining(trainer, config, config)
    stops = []
    runtime.stop_workers = lambda: stops.append(True)
    runtime.committed_step = step - 1
    resources = {int(name): None for name in config["pairs"]}
    groups = {configuration.worker_role(*route): group for route in configuration.teacher_score_routes(config).values()}
    with pytest.raises(update.UpdateRejected, match="Dense scoring failed before update"):
        runtime.score(batch, resources, groups, step)
    assert stops == [True] and runtime.preparation is None and runtime.committed_step == step - 1
    rows = [json.loads(line) for line in next(tmp_path.glob(f"failed_step_{step}_*.jsonl")).read_text().splitlines()]
    failure = next(row for row in rows if row["kind"] == "teacher_sequence_failure")
    assert failure["pair"] == pair and failure["side"] == failed_side
    captured = torch.load(next(tmp_path.glob(f"failed_step_{step}_*.pt")), weights_only=True)["scores_and_failures"]
    assert {scored_pair for scored_pair, _ in captured} == {pair}
    assert captured[pair, failed_side][0][0].isfinite().all()
    if failed_side == "post":
        assert captured[pair, "pre"][0].isfinite().all()
    if defect == "out_of_range":
        assert failure["code"] == "TEACHER_ID_OUT_OF_RANGE"
        assert failure["coordinate"] == [1, 0, 0, DirectIDTeacher.config.vocab_size]
    else:
        assert failure["code"] == "TEACHER_RPC_FAILED" and failure["rank"] == 1


def test_default_run_identity_changes_with_training_data(tmp_path, monkeypatch):
    dataset = tmp_path / "train.parquet"
    dataset.write_bytes(b"original")
    config = {"student": {}, "pairs": {}, "dataset": str(dataset)}
    monkeypatch.setattr(admission, "model_identities", lambda student, pairs: {"student": {"revision": "local"}})
    monkeypatch.setattr(admission, "source_identity", lambda: "source")
    before = admission.local_training_identity(config, training_seed=42)
    dataset.write_bytes(b"changed")
    after = admission.local_training_identity(config, training_seed=42)
    assert before["dataset_sha256"] != after["dataset_sha256"]
    assert after["model_identities"] == {"student": {"revision": "local"}}
    assert after["max_effective_student_tokens"] is None


def test_candidate_geometry_variants_and_zero_denominators():
    result = metrics.state_metrics([2, 0], [0, 1], [0.8, 0.2], tau=0, epsilon=1e-8, candidate_geometry=True)
    assert result[9]["pair1.hhi"] == 1
    assert result[9]["pair1.normalized_entropy_complement"] == 1
    assert result[9]["ensemble.hhi"] == pytest.approx(5 / 9)
    assert result[11] == 0
    assert result[14] == pytest.approx(math.sqrt(5) / 3)
    zero = metrics.state_metrics([0, 0], [0, 0], [0.5, 0.5], tau=0, epsilon=1e-8, candidate_geometry=True)
    assert all(value is None for value in zero[9].values())
    assert zero[11] is None and zero[14] is None


def test_reward_variants_keep_valid_zeros_and_exclude_padding():
    result = metrics.reward_sample_metrics(
        torch.tensor([[[1.0, -1.0], [0.0, 2.0], [99.0, -99.0]]]), torch.tensor([[True, True, False]])
    )
    assert result["candidate"] == {"count": 4, 35: 0.5, 36: pytest.approx(math.sqrt(1.25)), 37: 0.5}
    assert result["state"] == {"count": 2, 35: 1.0, 36: 1.0, 37: 0.5}


@pytest.mark.parametrize("rule,expected", [("na", None), ("incorrect", 0), ("lowest_sample_id", 1)])
def test_downstream_variants_use_registered_sample_ids_and_explicit_tie_rules(rule, expected):
    samples = {0: True, 1: False, 2: True, 3: False}
    result = metrics.downstream_metric_variants(
        samples, range(4), pass1_index=1, pass_k=2, answers={0: "A", 1: "B"},
        validity={0: True, 1: True, 2: False, 3: False}, vote="plurality", tie=rule,
    )
    assert result == {38: 0, 39: pytest.approx(5 / 6), 40: 0.5, 41: expected, 42: 0.5}
    fixed = metrics.downstream_metric_variants(samples, range(4), pass_k=2, fixed_pass_indices=[1, 3])
    assert fixed[39] == 0


def test_evaluation_metric_report_keeps_missing_answer_fields_as_na():
    rows = [
        {"prompt_key": "p", "benchmark": "math", "sample_index": i, "request_seed": i + 11,
         "score": int(i == 0), "acc": i == 0, "split": "validation", "evaluation_manifest_sha256": "sha"}
        for i in range(32)
    ]
    rows[0]["pred"] = "4"
    result = metric_report.evaluation_report(rows, pass1_index=0, answer_field="pred", nonempty_answer_valid=True)
    assert result["per_prompt"]["math"]["p"][38] == 1
    assert result["by_benchmark"]["math"][40]["mean"] == 1 / 32
    assert result["by_benchmark"]["math"][42]["na_ratio"] == 1


def test_checkpoint_variants_require_aligned_vocabulary_prefix_and_adjacency():
    header = {
        "kind": "run", "vocabulary_size": 2, "vocabulary_sha256": "vocab",
        "frozen_domain_sha256": "domain", "current_checkpoint_sha256": "current-sha",
        "initial_checkpoint_sha256": "initial-sha", "previous_checkpoint_sha256": "previous-sha",
    }
    row = {
        "prompt_key": "p", "response_id": "r", "state": 0, "prefix_sha256": "prefix",
        **{
            role: {"prefix_sha256": "prefix", "vocabulary_sha256": "vocab", "checkpoint_sha256": f"{role}-sha",
                   "log_probs": [math.log(p), math.log(1 - p)]}
            for role, p in (("current", 0.8), ("initial", 0.5), ("previous", 0.8))
        },
    }
    result = metric_report.checkpoint_report(iter((header, row)))["metrics"]
    assert result[32]["dataset"]["mean"] == pytest.approx(0.8 * math.log(1.6) + 0.2 * math.log(0.4))
    assert result[33]["dataset"]["mean"] == pytest.approx(-result[32]["dataset"]["mean"])
    assert result[34]["dataset"]["mean"] == 0
    row["previous"]["prefix_sha256"] = "different"
    with pytest.raises(ValueError, match="prefix and full vocabulary"):
        metric_report.checkpoint_report(iter((header, row)))


def test_local_checkpoint_report_scores_exact_frozen_prefixes(tmp_path, monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self, p):
            super().__init__()
            self.log_probs = torch.tensor([math.log(p), math.log(1 - p)])
            self.config = SimpleNamespace(vocab_size=2)

        def forward(self, input_ids, *, use_cache, logits_to_keep):
            assert input_ids.tolist() == [[0, 1, 1]]
            assert not use_cache and logits_to_keep == 1 and not self.training and not torch.is_grad_enabled()
            return SimpleNamespace(logits=self.log_probs.view(1, 1, 2))

    models = {"current": Model(0.8), "initial": Model(0.5)}

    def load(path, *, local_files_only, trust_remote_code):
        assert local_files_only and not trust_remote_code
        return models[path]

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(
        from_pretrained=load
    )))
    monkeypatch.setattr(admission, "snapshot_identity", lambda section, **kwargs: {
        "tokenizer_sha256": "registered", "snapshot_sha256": section["model"],
    })
    domain = tmp_path / "frozen.jsonl"
    write_jsonl(domain, [{"prompt_key": "p", "response_id": "r", "state": 2, "prefix_token_ids": [0, 1, 1]}])
    result = metric_report.local_checkpoint_report(domain, {role: role for role in models})["metrics"]
    assert result[32]["dataset"]["mean"] == pytest.approx(
        0.8 * math.log(1.6) + 0.2 * math.log(0.4), abs=1e-7
    )
    assert result[34]["dataset"]["na_ratio"] == 1


def test_metrics_retains_all_ids_and_matches_hand_calculated_signals():
    x, y, q = [2.0, -2.0, 1.0, -0.1, 0.0], [1.0, 1.0, 0.0, 0.2, 0.0], [0.2] * 5
    result = metrics.state_metrics(x, y, q, tau=0.5, epsilon=1e-7)
    assert list(result) == list(range(1, 44))
    assert {i for i, v in result.items() if v == metrics.PENDING_DEFINITION} == metrics.PENDING
    assert result[1][0] == pytest.approx(5.1)
    assert result[3] == [2, 1]
    for pair in range(2):
        assert sum(result[i][pair] for i in (5, 6, 7)) == pytest.approx(1)
    assert result[8] == pytest.approx([1.02, 0.44])
    assert result[16] == pytest.approx(dict(positive=0.5, negative=0, total=0.5))
    assert result[17] == pytest.approx(result[16])
    assert sum((result[18], result[19]["total"], result[21])) == pytest.approx(1)
    assert result[20] == pytest.approx(dict(full=0.2, shared=0.5))
    assert result[24] == pytest.approx(result[20])
    assert result[25] == pytest.approx(0.6)
    assert result[26] == pytest.approx(dict(active=0.2, raw=0.22))
    assert result[30]["l1"] == pytest.approx(2 * 0.22 / (1.02 + 0.44))
    assert result[43] == pytest.approx((1 + 9 + 1 + 0.09) * 0.2 / 4)
    assert result[31] == pytest.approx(0.31)


def test_empty_denominators_and_ranking():
    zeros = metrics.state_metrics([0, 0], [0, 0], [0.2, 0.8], tau=0, epsilon=1e-9)
    for i in (10, 12, 15):
        assert zeros[i] is None
    assert zeros[20] == {"full": 0, "shared": None}
    assert zeros[30] == {"l1": None, "l2": None}
    opposite = metrics.state_metrics([1, 1, 2], [3, 3, 1], [0.2, 0.4, 0.4], tau=0, epsilon=1e-9)
    assert opposite[12] == pytest.approx(-1)
    with pytest.raises(ValueError, match="normalized"):
        metrics.state_metrics([1], [1], [0.5], tau=0, epsilon=1e-9)


def test_direction_monitor_reuses_dictionary_formulas_and_handles_na():
    x, y, q = [1.0, -2.0, 0.0, 1.0], [2.0, -1.0, 3.0, -1.0], [0.1, 0.2, 0.3, 0.4]
    settings = {"tau": 0.5, "epsilon": 1e-8}
    direction = metrics.state_metrics(x, y, q, directional_only=True, **settings)
    all_metrics = metrics.state_metrics(x, y, q, **settings)
    assert set(direction) == {10, 17, 22}
    assert direction == {key: all_metrics[key] for key in direction}
    assert direction[10] == pytest.approx(3 / (math.sqrt(6 * 15) + settings["epsilon"]))
    assert direction[17] == pytest.approx({"positive": 1 / 7, "negative": 2 / 7, "total": 3 / 7})
    assert direction[22] == pytest.approx(0.7)
    zero = metrics.state_metrics(x, [0.0] * 4, q, directional_only=True, **settings)
    assert zero == {10: None, 17: {"positive": None, "negative": None, "total": None}, 22: 0.0}


def test_geometry_and_l2_attenuation_without_candidate_conflict():
    result = metrics.state_metrics([1, 0], [0, 1], [0.5, 0.5], tau=0, epsilon=1e-9)
    assert result[10] == 0
    assert result[13] == pytest.approx(2**0.5)
    assert result[27] == 1
    assert result[28] == pytest.approx(2**-0.5)
    assert result[30]["l1"] == 0
    assert result[30]["l2"] == pytest.approx(1 - 2**-0.5)
    assert result[43] == 0.25


def test_prompt_macro_weighting_and_missing_denominators():
    o = metrics.Observation
    result = metrics.summarize_hierarchy(
        [o("p1", "r1", 0, 2), o("p1", "r1", 1, 4), o("p1", "r2", 0, 9), o("p2", "r3", 0, 2), o("p2", "r3", 1, None)]
    )
    assert result["response"]["p2"]["r3"]["na_ratio"] == 0.5
    assert result["prompt"]["p1"]["mean"] == 6
    assert result["dataset"]["mean"] == 4


def test_mean32_schedule_requires_all_unique_actual_requests():
    ids = list(range(32))
    seeds = [500 + i for i in ids]
    metrics.validate_eval_schedule(["p1"] * 32 + ["p2"] * 32, ids * 2, seeds * 2, [0] * 64)
    assert metrics.downstream_metrics({i: i < 8 for i in ids}, ids)[40] == 0.25
    assert metrics.downstream_metrics({1: False}, ids)[40] is None
    with pytest.raises(ValueError, match="duplicate derived seed"):
        metrics.validate_eval_schedule(["p"] * 32, ids, [1] * 32, [0] * 32)
    with pytest.raises(ValueError, match="differ"):
        metrics.validate_eval_schedule(["p"] * 32 + ["q"] * 32, ids * 2, seeds + seeds[::-1], [0] * 64)


@pytest.mark.parametrize("defect", [None, "seed", "missing_prompt", "extra_prompt", "data", "split_seed"])
def test_official_evaluation_requires_registered_split_files_prompts_and_index_seeds(tmp_path, defect):
    data = tmp_path / "registered.parquet"
    data.write_bytes(b"registered data")
    keys = [metrics.stable_prompt_key("math", [{"role": "user", "content": str(i)}]) for i in range(2)]
    ids = list(range(32))
    seeds = [31 + index for index in ids]
    split = {
        "dataset_sha256": [hashlib.sha256(data.read_bytes()).hexdigest()],
        "prompt_keys": keys,
        "base_seed": 31,
        "request_seeds": seeds,
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"schema": 1, "splits": {"validation": split, "heldout": split}}), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if defect in ("data", "split_seed"):
        if defect == "data":
            data.write_bytes(b"unregistered data")
        with pytest.raises(ValueError, match="files or base seed"):
            seed = 32 if defect == "split_seed" else 31
            admission.verify_evaluation_manifest(path, digest, "validation", [data], seed)
        return
    registration = admission.verify_evaluation_manifest(path, digest, "validation", [data], 31)
    observed = keys if defect != "extra_prompt" else [*keys, "unregistered"]
    if defect == "missing_prompt":
        observed = keys[:1]
    if defect == "seed":
        seeds = [seed + 100 for seed in seeds]
    prompts = [key for key in observed for _ in ids]
    inputs = (prompts, ids * len(observed), seeds * len(observed), [1] * len(prompts))
    if defect:
        with pytest.raises(ValueError, match="registered split"):
            metrics.validate_eval_schedule(*inputs, registration=registration)
    else:
        metrics.validate_eval_schedule(*inputs, registration=registration)


def test_preflight_reports_missing_assets_before_attempting_models(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    config = configuration.read_config(repo / "scripts" / "direct_opd_train.example.json", arm="E3")
    config["dataset"] = str(tmp_path / "nonexistent.parquet")
    for section in [
        config["student"],
        *(section[role] for section in config["pairs"].values() for role in ("pre", "post")),
    ]:
        section["model"] = section["tokenizer"] = str(tmp_path / section["revision"])
    monkeypatch.setattr(
        preflight, "verify_tokenizer_audit", lambda _: pytest.fail("missing paths must fail before loads")
    )
    errors = preflight.preflight(config, arm="E3")
    assert sum("Local weight files missing" in error for error in errors) == 5
    assert any("dataset missing" in error for error in errors)


class MockActors:
    world_size = 2

    def __init__(self):
        self.params = [torch.nn.Parameter(torch.tensor(1.0)) for _ in range(self.world_size)]
        self.optimizers = [torch.optim.SGD([p], lr=0.1, momentum=0.9) for p in self.params]
        self.schedulers = [torch.optim.lr_scheduler.StepLR(o, step_size=1, gamma=0.5) for o in self.optimizers]
        self.fail_rank = None
        self.fail_vote = False
        self.applied = False

    def prepare_dense_update(self, update_id, digest, payloads):
        self.payloads = payloads
        return [update.Vote(update_id, digest, str(rank), not self.fail_vote) for rank in range(self.world_size)]

    def apply_dense_update(self, batch):
        self.applied = True
        assert batch.meta_info["dense_update_token"]
        assert tuple(update.actor_payload_digest(shard) for shard in batch.chunk(2)) == self.payloads
        for rank, (p, opt, scheduler) in enumerate(zip(self.params, self.optimizers, self.schedulers, strict=True)):
            if rank == self.fail_rank:
                raise RuntimeError("injected rank loss")
            p.grad = torch.ones_like(p)
            opt.step()
            scheduler.step()
        return SimpleNamespace(collect_fn=lambda outputs: outputs, futures=["updated"])

    def dense_update_receipt(self, update_id, digest):
        return [update.ApplyReceipt(update_id, digest, str(rank)) for rank in range(self.world_size)]

    def save_dense_checkpoint(self, directory, step):
        root = Path(directory)
        root.mkdir()
        for rank in range(self.world_size):
            states = {
                "model": self.params[rank].detach(),
                "optim": self.optimizers[rank].state_dict(),
                "extra_state": self.schedulers[rank].state_dict(),
                "dense_rollout_rng": torch.get_rng_state(),
            }
            for name, value in states.items():
                torch.save(value, root / f"{name}_world_size_2_rank_{rank}.pt")

    def load_dense_checkpoint(self, directory):
        if directory is None:
            return

        def load(name, rank):
            return torch.load(Path(directory) / f"{name}_world_size_2_rank_{rank}.pt", weights_only=True)

        for rank in range(self.world_size):
            self.params[rank].data.copy_(load("model", rank))
            self.optimizers[rank].load_state_dict(load("optim", rank))
            self.schedulers[rank].load_state_dict(load("extra_state", rank))
            torch.set_rng_state(load("dense_rollout_rng", rank))


@pytest.mark.parametrize(
    ("arm", "first_pair", "second_pair"),
    [("JUSTRL_THEN_QUESTA", 1, 2), ("QUESTA_THEN_JUSTRL", 2, 1)],
)
@pytest.mark.parametrize("saved_step", [149, 150])
def test_sequential_checkpoint_restores_teacher_schedule(
    tmp_path, monkeypatch, arm, first_pair, second_pair, saved_step,
):
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs, timeout: refs))
    config = configuration.default_training_config(
        "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1,
    )
    config["checkpoint_timeout"] = 3
    order = ((150, first_pair), (300, second_pair))
    assert config["pair_schedule"] == order
    example_path = Path(__file__).resolve().parents[2] / "scripts" / "direct_opd_train.example.json"
    with pytest.raises(ValueError, match="E1, E2, or E3"):
        configuration.read_config(example_path, arm=arm)

    cursor = {"batch": saved_step}
    actor = SimpleNamespace(kl_loss_coef=0.3)
    trainer = SimpleNamespace(
        actor_rollout_wg=MockActors(),
        config=SimpleNamespace(
            trainer=SimpleNamespace(default_local_dir=tmp_path), actor_rollout_ref=SimpleNamespace(actor=actor)
        ),
        train_dataloader=SimpleNamespace(state_dict=lambda: cursor.copy(), load_state_dict=cursor.update),
    )
    run = training.DenseTraining(trainer, config, config)
    resources = {1: None, 2: None}
    assert run.teacher_pairs_for_step(resources, 1) == (first_pair,)
    assert run.teacher_pairs_for_step(resources, 300) == (second_pair,)
    for invalid_step in (0, 301):
        with pytest.raises(ValueError, match="outside the Teacher schedule"):
            run.teacher_pairs_for_step(resources, invalid_step)
    assert not run.checkpoint_at_teacher_switch(149)
    assert run.checkpoint_at_teacher_switch(150)
    assert not run.checkpoint_at_teacher_switch(151)

    receipts = tuple((configuration.worker_role(first_pair, side), side) for side in ("pre", "post"))
    manifest = update.SequenceUpdateManifest(str(saved_step), ("0", "1"), "payload", (first_pair,), receipts)
    run.coordinator = SimpleNamespace(phase="committed", manifest=manifest)
    run.committed_step = saved_step
    run.committed_tokens = 3 * saved_step
    run.save(saved_step)

    cursor["batch"] = 0
    actor.kl_loss_coef = 1.0
    trainer.actor_rollout_wg = MockActors()
    restored = training.DenseTraining(trainer, config, config)
    restored.restore()
    assert restored.committed_step == trainer.global_steps == cursor["batch"] == saved_step
    assert restored.committed_tokens == 3 * saved_step
    assert actor.kl_loss_coef == 0.3
    expected_pair = first_pair if saved_step == 149 else second_pair
    assert restored.teacher_pairs_for_step(resources, restored.committed_step + 1) == (expected_pair,)

    reversed_config = {**config, "pair_schedule": ((150, second_pair), (300, first_pair))}
    reversed_run = training.DenseTraining(trainer, reversed_config, reversed_config)
    reversed_run.stop_workers = lambda: None
    with pytest.raises(update.RecoveryRequired, match="Configuration"):
        reversed_run.restore()


@pytest.mark.parametrize("precommit_failure", ["missing_teacher", "rank_reject"])
def test_training_restarts_from_committed_checkpoint_after_partial_update(tmp_path, monkeypatch, precommit_failure):
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs, timeout: refs))
    cursor, stopped = {"batch": 0}, []
    config = {"update_timeout": 3, "checkpoint_timeout": 3}
    actor = SimpleNamespace(kl_loss_coef=0.2)
    trainer = SimpleNamespace(
        config=SimpleNamespace(
            trainer=SimpleNamespace(default_local_dir=tmp_path), actor_rollout_ref=SimpleNamespace(actor=actor)
        ),
        train_dataloader=SimpleNamespace(state_dict=lambda: cursor.copy(), load_state_dict=cursor.update),
    )

    def runtime():
        trainer.actor_rollout_wg = MockActors()
        lifecycle = training.DenseTraining(trainer, config, {"arm": "E1"})
        lifecycle.stop_workers = stopped.append
        return lifecycle

    def prepare(lifecycle, step, *, missing=False):
        key = scoring.CandidateKey(0, 0, 0, 7)
        slots = tuple(update.ScoreSlot(1, side, key, side, "ctx", 7) for side in ("pre", "post"))
        manifest = update.UpdateManifest(str(step), (key,), (1,), ("0", "1"), (("teacher", slots),))
        shard = update.ScoreShard(str(step), manifest.digest, "teacher", tuple((slot, -2.0, None) for slot in slots))
        lifecycle.preparation = (manifest, () if missing else (shard,))

    class Batch:
        meta_info = {"temperature": 1.0, "actor_kl_loss_coef": 0.2}
        non_tensor_batch = {
            "generated_token_count": np.array([2, 3]),
            "generation_finish_reason": np.array(["stop", "length"]),
        }
        batch = {
            "input_ids": torch.ones(2, 1, dtype=torch.long),
            "responses": torch.ones(2, 1, dtype=torch.long),
            "attention_mask": torch.ones(2, 1, dtype=torch.long),
            "position_ids": torch.zeros(2, 1, dtype=torch.long),
            "old_log_probs": torch.ones(2, 1),
            "student_top_k_log_probs": torch.ones(2, 1, 1),
            "ref_log_prob": torch.ones(2, 1),
            "response_mask": torch.ones(2, 1, dtype=torch.bool),
            "student_top_k_ids": torch.tensor([[[7]], [[8]]]),
            "rm_scores": torch.ones(2, 1, 1),
            "advantages": torch.ones(2, 1, 1),
        }

        def __len__(self):
            return 2

        def chunk(self, count):
            return [
                SimpleNamespace(
                    batch={name: value[i : i + 1] for name, value in self.batch.items()}, meta_info=self.meta_info
                )
                for i in range(count)
            ]

    batch = Batch()
    run = runtime()
    run.restore()
    run.scored_payload = update.dense_payload_digest(batch.batch, update.SCORED_PAYLOAD_FIELDS)
    prepare(run, 1, missing=precommit_failure == "missing_teacher")
    run.actor.fail_vote = precommit_failure == "rank_reject"
    with pytest.raises(update.UpdateRejected):
        run.update_actor(batch, 1)
    assert not run.actor.applied
    assert all(p.item() == 1 for p in run.actor.params)
    assert not any(o.state for o in run.actor.optimizers)
    assert all(s.last_epoch == 0 for s in run.actor.schedulers)
    assert run.committed_step == 0
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "0"

    run = runtime()
    run.restore()
    run.scored_payload = update.dense_payload_digest(batch.batch, update.SCORED_PAYLOAD_FIELDS)
    prepare(run, 1)
    assert run.update_actor(batch, 1) == ["updated"]
    monitor = run.record_step_efficiency(batch, step_seconds=450.0, reference_seconds=2.0, n_gpus=8)
    assert monitor["efficiency/cumulative_gpu_hours"] == 1.0
    assert monitor["efficiency/rollout_tokens"] == 5
    assert monitor["student/response_length_mean_tokens"] == 2.5
    assert monitor["student/truncation_ratio"] == 0.5
    cursor.update(batch=1)
    actor.kl_loss_coef = 0.3
    run.save(1)
    (tmp_path / "global_step_2").mkdir()
    expected = tuple(p.item() for p in run.actor.params)
    random_values = random.random(), np.random.random(), torch.rand(1).item()
    prepare(run, 2)
    run.actor.fail_rank = 1
    with pytest.raises(update.RecoveryRequired):
        run.update_actor(batch, 2)
    assert run.actor.params[0].item() != expected[0]
    assert run.actor.params[1].item() == expected[1]
    assert stopped == ["1", "2"]
    cursor.update(batch=2)
    actor.kl_loss_coef = 0.4

    restored = runtime()
    restored.restore()
    assert restored.committed_step == trainer.global_steps == cursor["batch"] == 1
    monitor = restored.record_step_efficiency(batch, step_seconds=225.0, reference_seconds=1.0, n_gpus=8)
    assert monitor["efficiency/cumulative_gpu_hours"] == 1.5
    assert monitor["efficiency/cumulative_rollout_tokens"] == 10
    assert actor.kl_loss_coef == 0.3
    assert tuple(p.item() for p in restored.actor.params) == expected
    assert all(s.last_epoch == 1 for s in restored.actor.schedulers)
    assert all(opt.param_groups[0]["lr"] == 0.05 and opt.state for opt in restored.actor.optimizers)
    assert (random.random(), np.random.random(), torch.rand(1).item()) == random_values


def test_actual_response_lengths_exclude_artificial_pad_including_empty_returns():
    root = Path(__file__).resolve().parents[1] / "verl"
    namespace = {"torch": torch}
    for file, function in (
        ("utils/torch_functional.py", "get_response_mask"),
        ("workers/rollout/vllm_rollout/vllm_rollout_spmd.py", "_response_mask_from_lengths"),
    ):
        tree = ast.parse((root / file).read_text(encoding="utf-8"))
        node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function)
        exec(compile(ast.Module(body=[node], type_ignores=[]), file, "exec"), namespace)
    pad, eos = 151643, 151645
    padded = torch.tensor([[42, pad, pad], [pad, pad, pad], [eos, pad, pad], [42, pad, pad], [42, 44, 46]])
    mask = namespace["_response_mask_from_lengths"](padded, [1, 0, 1, 2, 3], [pad, eos], torch.long)
    assert mask.tolist() == [[1, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]


@pytest.mark.parametrize(
    "option", ["rollout_is", "rollout_rs", "rollout_token_veto_threshold", "bypass_old_logprob_for_rollout"]
)
def test_dense_config_rejects_rollout_correction(option):
    admission.require_dense_rollout({"rollout_is": None, "rollout_rs": None, "bypass_old_logprob_for_rollout": False})
    with pytest.raises(ValueError, match="without rollout correction"):
        admission.require_dense_rollout({option: True})


def test_approved_manifest_rejects_changed_same_revision_weights_and_unapproved_run(tmp_path, monkeypatch):
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    directory = tmp_path / "test-revision"
    directory.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json", "model.safetensors"):
        (directory / name).write_text("{}" if name.endswith(".json") else name)
    model = {"revision": "test-revision", "model": str(directory), "tokenizer": str(directory)}
    data = tmp_path / "data.parquet"
    data.write_bytes(b"test data")
    config = {
        "student": model,
        "pairs": {"1": {"pre": model, "post": model}},
        "registered_pairs": {pair: {"pre": model, "post": model} for pair in ("1", "2")},
        "dataset": str(data),
        "contract": "student-vocabulary-v1",
        "tokenizer_audit": {"sha256": "pinned-audit"},
        "teacher_micro_batch_size": 1,
        "prompts": 2,
        "responses": 4,
        "max_input_tokens": 512,
    }
    params = dict(training_seed=1, training_steps=5, dataset=[str(data)])
    with pytest.raises(ValueError, match="pinned approved"):
        admission.verify_training_admission(config, "E1", **params)
    dataset_sha = hashlib.sha256(data.read_bytes()).hexdigest()
    settings = {"actor": {"entropy_coeff": 0}}
    budget = dict(
        training_seeds=[1, 2, 3], training_steps=5, max_effective_student_tokens=999, prompts_per_step=2, responses=4
    )
    pairing_path = tmp_path / "pairing.json"
    pairing = dict(
        passed=True, dataset_sha256=dataset_sha, training_settings=settings, budget=budget,
        training_domain_sha256="paired-domain", evaluation_manifest_sha256="e" * 64,
    )
    evidence = {"pairing": {"path": pairing_path.name, "sha256": write(pairing_path, pairing)}}
    monkeypatch.setattr(admission, "source_identity", lambda: "test-code")
    manifest = dict(
        schema=5,
        evaluation_manifest_sha256="e" * 64,
        training_domain_sha256="paired-domain",
        arm="E1",
        approved=True,
        contract="student-vocabulary-v1",
        tokenizer_audit_sha256="pinned-audit",
        top_k=16,
        max_input_tokens=512,
        teacher_micro_batch_size=1,
        dataset_sha256=dataset_sha,
        training_settings=settings,
        budget=budget,
        source_sha256="test-code",
        evidence=evidence,
        artifacts=admission.model_identities(config["student"], config["registered_pairs"]),
    )
    manifest_path = tmp_path / "acceptance.json"
    config["admission"] = dict(manifest=str(manifest_path), sha256=write(manifest_path, manifest))
    assert admission.verify_training_admission(config, "E1", **params)["max_effective_student_tokens"] == 999
    with pytest.raises(ValueError, match="does not approve"):
        admission.verify_training_admission(config, "E1", **params, resolved_settings={"actor": {"entropy_coeff": 1}})
    manifest["training_settings"] = {"data": {"train_prompt_offset": 7}}
    config["admission"]["sha256"] = write(manifest_path, manifest)
    with pytest.raises(ValueError, match="Pairing evidence differs"):
        admission.verify_training_admission(config, "E1", **params, resolved_settings=manifest["training_settings"])
    manifest["training_settings"] = settings
    config["admission"]["sha256"] = write(manifest_path, manifest)
    (directory / "model.safetensors").write_bytes(b"changed weights at the same revision")
    with pytest.raises(ValueError, match="content differs"):
        admission.verify_training_admission(config, "E1", **params)
    separate = tmp_path / "other" / "test-revision"
    separate.mkdir(parents=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (separate / name).write_text("different content")
    with pytest.raises(ValueError, match="content differ"):
        admission.verify_tokenizer_binding({**model, "tokenizer": str(separate)})


def test_official_mean32_uses_binary_correctness():
    keys = ["prompt"] * 32
    suite = ["math"] * 32
    results = metrics.official_eval_results(keys, suite, range(32), [True] * 16 + [False] * 16)
    assert results == {("math", "prompt"): 0.5}
    with pytest.raises(ValueError, match="binary"):
        metrics.official_eval_results(keys, suite, range(32), [1.0] * 32)
    with pytest.raises(ValueError, match="all registered responses"):
        metrics.official_eval_results(keys[:16], suite[:16], range(16), [True] * 16)

    result = metrics.validation_metrics_at_32({("AIME24", "a"): 0.5, ("AIME24", "b"): 0, ("AIME25", "c"): 1})
    assert result == {
        "val/aime24/avg@32": 0.25, "val/aime24/pass@32": 0.5,
        "val/aime25/avg@32": 1.0, "val/aime25/pass@32": 1.0,
        "val/aime24_aime25/avg@32": 0.625,
    }


def test_rank_payload_hash_binds_candidate_order_mask_and_reward():
    base = {
        name: torch.tensor([[1, 2], [3, 4]]) for name in (*update.SCORED_PAYLOAD_FIELDS, "advantages", "ref_log_prob")
    }
    original = update.dense_payload_digest(base)
    for field in (*update.SCORED_PAYLOAD_FIELDS, "advantages", "ref_log_prob"):
        changed = {**base, field: base[field].flip(0)}
        assert update.dense_payload_digest(changed) != original


@pytest.mark.parametrize("val_only", [False, True])
def test_training_only_and_validation_only_load_just_their_data(val_only):
    path = Path(__file__).resolve().parents[1] / "verl" / "trainer" / "ppo" / "ray_trainer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RayPPOTrainer")
    function = next(
        node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == "_create_dataloader"
    )
    function.body = [node for node in function.body if not isinstance(node, ast.ImportFrom)]
    utils_tree = ast.parse(path.with_name("utils.py").read_text(encoding="utf-8"))
    need_validation = next(
        node for node in utils_tree.body if isinstance(node, ast.FunctionDef) and node.name == "need_validation"
    )
    created = []
    expected_file = "evaluation.parquet" if val_only else "training.parquet"

    def create_rl_dataset(files, *_args, **kwargs):
        created.append(files)
        assert files == [expected_file]
        assert kwargs.get("is_train", True) is not val_only
        return [1]

    namespace = {
        "Optional": __import__("typing").Optional,
        "Sampler": object,
        "DictConfig": object,
        "create_rl_sampler": lambda *_: None,
        "create_rl_dataset": create_rl_dataset,
        "StatefulDataLoader": lambda dataset, **_kwargs: dataset,
    }
    exec(compile(ast.Module(body=[need_validation, function], type_ignores=[]), str(path), "exec"), namespace)

    class Config(dict):
        __getattr__ = dict.__getitem__

    instance = SimpleNamespace(
        config=SimpleNamespace(
            trainer=Config(val_only=val_only, val_before_train=False, test_freq=0, total_epochs=1, total_training_steps=1),
            actor_rollout_ref=SimpleNamespace(actor={}, critic={}),
            critic=Config(),
            data=Config(
                train_files=["training.parquet" if not val_only else "missing.parquet"],
                val_files=["evaluation.parquet" if val_only else "missing.parquet"],
                val_batch_size=None,
                train_batch_size=1,
                dataloader_num_workers=0,
            ),
        ),
        direct_opd_training=None,
        tokenizer=None,
        processor=None,
    )
    namespace["_create_dataloader"](instance, None, None, object(), None)
    assert created == [[expected_file]]
    assert (instance.train_dataloader is None) is val_only
    assert (instance.val_dataloader is not None) is val_only
    assert instance.total_training_steps == (0 if val_only else 1)


@pytest.mark.parametrize(
    ("group", "setting", "value"),
    [
        ("rollout", "skip_rollout", True),
        ("rollout", "do_sample", False),
        ("actor", "use_rollout_log_probs", True),
        ("model", "lora_rank", 8),
        ("model", "lora_adapter_path", "adapter"),
        ("model", "override_config", {"vocab_size": 9}),
        ("rollout", "engine_kwargs", {"vllm": {"tokenizer": "other-artifact"}}),
        ("reward_model", "reward_manager", "other"),
    ],
)
def test_baseline_guard_rejects_runtime_bypass(group, setting, value):
    groups = {key: {} for key in ("rollout", "actor", "model", "reward_model", "data")}
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(**{key: groups[key] for key in ("rollout", "actor", "model")}),
        reward_model=groups["reward_model"],
        data=groups["data"],
    )
    admission.require_baseline_runtime(config)
    groups[group][setting] = value
    with pytest.raises(ValueError, match="pinned Student"):
        admission.require_baseline_runtime(config)


def write_jsonl(path, rows):
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")


def test_initial_student_reference_and_kl_estimator_are_pinned(tmp_path):
    model = {"path": str(tmp_path / "student")}
    actor = {"kl_loss_type": "low_var_kl"}
    ref = {"model": {"path": model["path"]}}
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(model=model, actor=actor, rollout={}, ref=ref),
        data={},
        reward_model={},
    )
    admission.require_baseline_runtime(config)
    ref["model"]["path"] = str(tmp_path / "alternate")
    with pytest.raises(ValueError, match="KL Anchor"):
        admission.require_baseline_runtime(config)
    ref["model"] = None
    actor["kl_loss_type"] = "abs"
    with pytest.raises(ValueError, match="low_var_kl"):
        admission.require_baseline_runtime(config)


@pytest.mark.parametrize("key", ["delta_opd/log_ratio_abs_mean", "delta_opd/weighted_reward_token_mean", "jsd/mean"])
def test_adaptive_kl_cannot_consume_diagnostic_or_alternate_reward(key):
    actor = {"adaptive_kl_loss_coef": True, "adaptive_kl_loss_reward_key": "delta_opd/weighted_reward_mean"}
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(model={}, actor=actor, rollout={}), data={}, reward_model={}
    )
    admission.require_baseline_runtime(config)
    actor["adaptive_kl_loss_reward_key"] = key
    with pytest.raises(ValueError, match="signed weighted reward mean"):
        admission.require_baseline_runtime(config)


def test_formal_entry_rejects_disabling_adaptive_kl():
    actor = {"use_kl_loss": True, "adaptive_kl_loss_coef": True}
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(model={}, actor=actor, rollout={}), data={}, reward_model={}
    )
    admission.require_baseline_runtime(config, formal=True)
    actor["adaptive_kl_loss_coef"] = False
    admission.require_baseline_runtime(config)
    with pytest.raises(ValueError, match="requires Initial Student KL and Adaptive KL"):
        admission.require_baseline_runtime(config, formal=True)


def test_controlled_kl_requires_the_initial_student_penalty_and_disables_adaptive_kl():
    actor = {"use_kl_loss": True, "adaptive_kl_loss_coef": False}
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(model={}, actor=actor, rollout={}), data={}, reward_model={},
    )
    admission.require_baseline_runtime(config, formal=True, controlled_kl=True)
    for use_kl_loss, adaptive_kl in ((False, False), (True, True)):
        actor.update(use_kl_loss=use_kl_loss, adaptive_kl_loss_coef=adaptive_kl)
        with pytest.raises(ValueError, match="with Adaptive KL disabled"):
            admission.require_baseline_runtime(config, formal=True, controlled_kl=True)


@pytest.mark.parametrize(
    ("name", "changed"),
    [
        ("train_prompt_offset", 7),
        ("train_max_samples", 50),
        ("filter_overlong_prompts", True),
        ("apply_chat_template_kwargs", {"enable_thinking": False}),
        ("seed", 52),
    ],
)
def test_training_settings_bind_effective_data_selection(monkeypatch, name, changed):
    codec = SimpleNamespace(create=lambda obj: obj, to_container=lambda obj, **kwargs: obj)
    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(OmegaConf=codec))

    class Actor(dict):
        optim = {}

    config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=Actor(), rollout={}), data={}, trainer={})
    baseline = admission.training_settings(config)
    config.data[name] = changed
    assert admission.training_settings(config) != baseline


@pytest.mark.parametrize(
    "changed",
    [
        "ref_log_prob",
        "old_log_probs",
        "student_top_k_log_probs",
        "attention_mask",
        "position_ids",
        "response_mask",
        "actor_kl_loss_coef",
        "temperature",
        "missing_ref",
        "nonfinite_ref",
        "changed_loss_mask",
        "missing_loss_mask",
    ],
)
def test_actor_worker_collective_rejects_changed_loss_payload(monkeypatch, changed):
    source = Path(__file__).resolve().parents[1] / "verl" / "workers" / "fsdp_workers.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ActorRolloutRefWorker")
    fn = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "apply_dense_update")
    fn.decorator_list = []
    world = object()
    namespace = {
        "torch": torch,
        "DataProto": object,
        "get_device_id": lambda: "cpu",
        "dist": SimpleNamespace(group=SimpleNamespace(WORLD=world)),
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), namespace)

    def collective(readiness, *, group):
        assert group is world
        collective_calls.append(readiness.isfinite().item())
        if not collective_calls[-1]:
            raise update.RecoveryRequired("collective rejected payload")

    collective_calls = []
    monkeypatch.setattr(update, "require_collective_finite_gradient", collective)
    monkeypatch.setitem(sys.modules, "verl.workers.reward_model.direct_opd_update", update)
    candidate = torch.ones(1, 1, 16)
    sampled = torch.ones(1, 1)
    batch = {
        name: candidate.clone()
        if name
        in (
            "student_top_k_ids",
            "student_top_k_log_probs",
            "rm_scores",
            "advantages",
        )
        else sampled.clone()
        for name in (*update.SCORED_PAYLOAD_FIELDS, "advantages", "ref_log_prob")
    }
    if changed in {"changed_loss_mask", "missing_loss_mask"}:
        batch[update.DIRECT_OPD_LOSS_MASK] = torch.ones_like(sampled, dtype=torch.bool)
    token = ("step", "digest")
    meta = {"temperature": 1.0, "actor_kl_loss_coef": 0.2, "dense_update_token": token}
    data = SimpleNamespace(batch=batch, meta_info=meta)
    pending = (*token, update.actor_payload_digest(data))
    actor = SimpleNamespace(_dense_pending=pending, update_actor=lambda _: pytest.fail("optimizer must not run"))
    if changed in meta:
        meta[changed] += 1
    elif changed == "missing_ref":
        del batch["ref_log_prob"]
    elif changed == "nonfinite_ref":
        batch["ref_log_prob"].fill_(float("nan"))
    elif changed == "missing_loss_mask":
        del batch[update.DIRECT_OPD_LOSS_MASK]
    elif changed == "changed_loss_mask":
        batch[update.DIRECT_OPD_LOSS_MASK].zero_()
    else:
        batch[changed].zero_()
    with pytest.raises(update.RecoveryRequired, match="collective rejected"):
        namespace["apply_dense_update"](actor, data)
    assert collective_calls == [False]
    assert actor._dense_pending == pending


@pytest.mark.parametrize("artifact", ["model.safetensors", "tokenizer.json", "config.json"])
def test_rank_local_student_snapshot_rejects_altered_bytes(tmp_path, artifact):
    source = tmp_path / "revision"
    source.mkdir()
    cached = tmp_path / "rank-local-cache"
    cached.mkdir()
    names = ("tokenizer.json", "tokenizer_config.json", "config.json", "model.safetensors")
    for name in names:
        payload = b"{}" if name.endswith(".json") else b"fixture-weights"
        (source / name).write_bytes(payload)
        (cached / name).write_bytes(payload)
    approved = admission.snapshot_identity({"model": source, "tokenizer": source, "revision": "revision"})
    assert admission.verify_student_load_directory(cached, approved) == approved["snapshot_sha256"]
    (cached / artifact).write_bytes(b'{"wrong": true}')
    with pytest.raises(ValueError, match="Rank-local Student/Ref snapshot differs"):
        admission.verify_student_load_directory(cached, approved)


@pytest.mark.parametrize("defect", ["weights", "tokenizer", "config", "missing_rank", "loading_info"])
def test_loaded_student_and_ref_receipts_require_matching_runtime_identity(defect):
    def receipt(rank, *, snapshot="approved", backend="{}", hidden_size=16, error=None, dtype="float32"):
        tokenizer = SimpleNamespace(
            backend_tokenizer=SimpleNamespace(to_str=lambda: backend),
            chat_template="{{ messages }}",
            special_tokens_map={"eos_token": "<end>"},
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = SimpleNamespace(
            to_dict=lambda: {"hidden_size": hidden_size, "dtype": dtype, "_name_or_path": str(rank)}
        )
        return admission.student_load_receipt(rank, snapshot, tokenizer, model, error or {})

    actor = [receipt(0), receipt(1)]
    ref = [receipt(0, dtype="bfloat16"), receipt(1)]
    approved = {"snapshot_sha256": "approved"}
    admission.verify_student_load_receipts(actor, ref, approved, 2)
    if defect == "loading_info":
        with pytest.raises(ValueError, match="did not load cleanly"):
            receipt(1, error={"missing_keys": ["model.weight"]})
        return
    if defect == "missing_rank":
        ref.pop()
    elif defect == "weights":
        ref[1] = receipt(1, snapshot="different")
    elif defect == "tokenizer":
        ref[1] = receipt(1, backend='{"type":"different"}')
    else:
        ref[1] = receipt(1, hidden_size=32)
    with pytest.raises(ValueError, match="snapshot receipts|across ranks|Actor and Ref"):
        admission.verify_student_load_receipts(actor, ref, approved, 2)


def test_baseline_preflight_has_no_legacy_search_budget_requirement(tmp_path, monkeypatch):
    section = tmp_path / "pinned"
    section.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        (section / name).write_bytes(b"fixture")
    snapshot = dict(model=str(section), tokenizer=str(section), revision="pinned")
    dataset = tmp_path / "fixture.parquet"
    dataset.touch()
    config = dict(
        student=snapshot,
        pairs={"1": {"pre": snapshot, "post": snapshot}},
        dataset=str(dataset),
        tau=0.1,
        epsilon=1e-8,
    )
    verified = []
    monkeypatch.setattr(preflight, "verify_tokenizer_audit", verified.append)
    monkeypatch.setattr(preflight, "launcher_admission", lambda cfg, arm: None)
    assert preflight.preflight(config, arm="E1") == []
    assert verified == [config]


def test_resolved_pair_settings_cover_vllm_extra_sampling_and_controller(monkeypatch):
    codec = SimpleNamespace(create=lambda obj: obj, to_container=lambda obj, **kwargs: obj)
    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(OmegaConf=codec))

    class Actor(dict):
        optim = {}

    actor = Actor(use_kl_loss=True, adaptive_kl_loss_coef=True)
    rollout = {"seed": 1, "reward_mode": "delta_opd", "stop_token_ids": [42], "max_tokens": 512}
    algorithm = {"use_kl_in_reward": False, "kl_penalty": "kl", "kl_ctrl": {"type": "fixed"}}
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(actor=actor, rollout=rollout), algorithm=algorithm, data={}, trainer={}
    )
    approved = admission.training_settings(config)
    rollout["seed"] = 2
    rollout.pop("reward_mode")
    assert admission.training_settings(config) == approved
    rollout["stop_token_ids"] = [43]
    assert admission.training_settings(config) != approved
    rollout["stop_token_ids"] = [42]
    actor["adaptive_kl_loss_coef"] = False
    assert admission.training_settings(config) != approved
    actor["adaptive_kl_loss_coef"] = True
    algorithm["kl_ctrl"] = {"type": "adaptive"}
    assert admission.training_settings(config) != approved
    algorithm["kl_ctrl"] = {"type": "fixed"}
    assert admission.training_settings(config) == approved
    for field in ("save_freq", "test_freq"):
        config.trainer[field] = 4
        assert admission.training_settings(config) != approved
        config.trainer.pop(field)
    actor["fsdp_config"] = {"model_dtype": "bfloat16"}
    assert admission.training_settings(config) != approved
    actor.pop("fsdp_config")
    config.reward_model = {"model": {"dtype": "float32"}}
    assert admission.training_settings(config) != approved


def test_training_domain_binds_actual_prompt_and_order_without_advancing_sampler():
    rows = [
        {
            "raw_prompt": [{"role": "user", "content": str(i)}],
            "raw_prompt_ids": [i + 1],
            "input_ids": torch.tensor([0, i + 1]),
            "attention_mask": torch.tensor([0, 1]),
        }
        for i in range(5)
    ]
    generator = torch.Generator().manual_seed(41)
    sampler = torch.utils.data.RandomSampler(rows, generator=generator)
    old_rng = generator.get_state()
    digest = admission.training_domain_sha256(rows, sampler, 2)
    assert torch.equal(old_rng, generator.get_state())
    assert digest == admission.training_domain_sha256(rows, sampler, 2)
    first = next(iter(torch.utils.data.RandomSampler(rows, generator=generator.clone_state())))
    rows[first]["raw_prompt_ids"] = [100]
    assert digest != admission.training_domain_sha256(rows, sampler, 2)
    assert digest != admission.training_domain_sha256(rows, list(reversed(range(5))), 2)


@pytest.mark.parametrize("arm", ["DYNAMIC_EIR", "DYNAMIC_EIR_MASK"])
def test_dynamic_eir_probe_training_and_resume(arm, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs, timeout: refs))
    config = configuration.default_training_config(
        "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1,
        teacher_selection_interval=2,
    )
    config.update(update_timeout=3, checkpoint_timeout=3)
    trainer = SimpleNamespace(
        actor_rollout_wg=MockActors(),
        config=SimpleNamespace(
            trainer=SimpleNamespace(default_local_dir=tmp_path),
            actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(kl_loss_coef=0.3)),
        ),
        train_dataloader=SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda _: None),
    )
    resources = {int(pair): None for pair in config["pairs"]}
    routes = configuration.teacher_score_routes(config)
    groups = dict.fromkeys(configuration.worker_role(*route) for route in routes.values())
    calls = []
    a = torch.tensor([1., -1.] + [0.] * 14)
    b = torch.tensor([0., 0., 1., -1.] + [0.] * 12)
    shifts = {1: a.expand(3, -1) + 1, 2: -a.expand(3, -1) + 3, 3: torch.stack((a, -a, b)) + 2, 4: a.expand(3, -1)}

    def score_route(_inputs, rollout, _group, *, pair, side, report, **kwargs):
        calls.append((pair, side))
        scores = torch.zeros_like(rollout.student_log_probs)
        if side == "post":
            scores[rollout.response_mask] = shifts[pair]
        report[pair, side] = (scores, torch.zeros_like(scores, dtype=torch.uint8))
        return scores, f"{pair}_{side}"

    monkeypatch.setattr(training, "score_teacher_route", score_route)

    class Batch(SimpleNamespace):
        def __len__(self):
            return len(self.batch["responses"])

        def chunk(self, count):
            return [
                SimpleNamespace(batch={k: v[i:i + 1] for k, v in self.batch.items()}, meta_info=self.meta_info)
                for i in range(count)
            ]

    def new_run():
        run = training.DenseTraining(trainer, config, config)
        run.stop_workers = lambda: None
        return run

    run = new_run()
    run.restore()
    for step in (1, 2, 3):
        batch = Batch(**vars(student_think_batch()), meta_info={"temperature": 1.0, "actor_kl_loss_coef": 0.3})
        batch.batch["old_log_probs"] = torch.zeros(2, 2)
        batch.batch["ref_log_prob"] = torch.zeros(2, 2)
        rollout = training.frozen_from_batch(batch, direct_ids=True)
        mask = rollout.response_mask
        calls.clear()
        result = run.score(batch, resources, groups, step)
        active = (1, 2) if step == 1 else (1, 3)
        probe = step in (1, 3)
        assert run.selection.active == active
        assert run.diagnostics["dynamic_eir/active_pair_id"] == (12 if step == 1 else 13)
        assert len(set(calls)) == len(calls) == (6 if probe else 3)
        assert {pair for pair, side in calls if side == "post"} == (set(resources) if probe else set(active))
        if probe:
            assert run.diagnostics["dynamic_eir/selected_pair_id"] == 13
            prefix = "dynamic_eir/pair_13/"
            assert run.diagnostics[prefix + "mean_centered_cosine"] == pytest.approx(0)
            assert run.diagnostics[prefix + "mean_absolute_centered_cosine"] == pytest.approx(2 / 3)
            assert run.diagnostics[prefix + "fraction_below_neg02"] == pytest.approx(1 / 3)
            # Offsets of one on all 16 candidates remain in the raw distance.
            assert run.diagnostics[prefix + "mean_euclidean_distance"] == pytest.approx(
                (4 + math.sqrt(24) + math.sqrt(20)) / 3
            )
            assert sum(k.endswith("/mean_euclidean_distance") for k in run.diagnostics) == 6
            assert sum(k.endswith("/mean_centered_cosine") for k in run.diagnostics) == 6
        else:
            assert "dynamic_eir/selected_pair_id" not in run.diagnostics
            assert not any(k.endswith("/mean_euclidean_distance") for k in run.diagnostics)
        expected = (shifts[active[0]] + shifts[active[1]]) / 2
        if arm == "DYNAMIC_EIR_MASK":
            unmasked_mean = (expected * rollout.student_q[mask]).mean().item()
            assert run.diagnostics["dynamic_eir/unmasked_weighted_reward_mean"] == pytest.approx(unmasked_mean)
            assert run.diagnostics["dynamic_eir/mask_ratio"] == pytest.approx(1 if step == 1 else 1 / 3)
            expected[[True, True, True] if step == 1 else [False, True, False]] = 0
        else:
            assert "dynamic_eir/mask_ratio" not in run.diagnostics
        torch.testing.assert_close(result["delta_log_ratio"][mask], expected)
        torch.testing.assert_close(result["rm_scores"][mask], expected * rollout.student_q[mask])
        assert update.DIRECT_OPD_LOSS_MASK not in result
        batch.batch.update(result, advantages=result["rm_scores"])
        if step == 1:
            run.actor.fail_vote = True
            with pytest.raises(update.UpdateRejected):
                run.update_actor(batch, step)
            assert run.selection.active == (1, 2) and sum(run.selection.counts.values()) == 0
            run.actor.fail_vote = False
            run.score(batch, resources, groups, step)
        run.update_actor(batch, step)
        assert run.selection.active == (1, 3)
        if probe:
            assert run.diagnostics["dynamic_eir/pair_13/selection_frequency"] == 1
            assert run.diagnostics["dynamic_eir/teacher_3/selection_frequency"] == 1
        run.save(step)
        trainer.actor_rollout_wg = MockActors()
        run = new_run()
        run.restore()
        assert run.committed_step == step and run.selection.active == (1, 3)
        assert run.selection.counts[(1, 3)] == (step + 1) // 2
        assert run.actor.schedulers[0].last_epoch == step


def test_dynamic_eir_interval_and_undefined_cosines():
    kwargs = dict(arm="DYNAMIC_EIR", student_path="student", dataset="train", prompts=2, responses=1)
    assert configuration.default_training_config("models", **kwargs)["teacher_selection_interval"] == 20
    for interval in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            configuration.default_training_config("models", **kwargs, teacher_selection_interval=interval)
    selection = training.DynamicTeacherSelection(20)
    assert [i for i in range(1, 43) if selection.is_probe(i)] == [1, 21, 41]
    shifts = dict.fromkeys((1, 2, 3, 4), torch.ones(3, 16))
    metrics = {}
    assert not selection.evaluate(shifts, 1, True, metrics).any()
    assert metrics["dynamic_eir/selected_pair_id"] == 12
    assert math.isnan(metrics["dynamic_eir/pair_12/mean_centered_cosine"])


def test_dynamic_eir_ranks_absolute_signed_mean_before_taking_absolute_state_cosines():
    selection = training.DynamicTeacherSelection(1)
    a = torch.tensor([1., -1., 0., 0.])
    b = torch.tensor([0., 0., 1., -1.])
    shifts = {
        1: a.expand(4, -1), 2: torch.stack((a, -a, a, -a)),
        3: (a + b).expand(4, -1), 4: (a + b).expand(4, -1),
    }
    metrics = {}
    selection.evaluate(shifts, 1, False, metrics)
    assert metrics["dynamic_eir/pair_12/mean_centered_cosine"] == 0
    assert metrics["dynamic_eir/pair_12/mean_absolute_centered_cosine"] == pytest.approx(1)
    assert metrics["dynamic_eir/pair_13/mean_absolute_centered_cosine"] < 0.8
    assert metrics["dynamic_eir/selected_pair_id"] == 12


@pytest.mark.parametrize(("arm", "tau"), [
    ("TOKENWISE_EIR", 0.2), ("RANDOM_TOKENWISE_EIR", 0.2),
    ("SOFT_TOKENWISE_EIR", 0.1), ("SOFT_TOKENWISE_EIR", 0.3),
])
def test_tokenwise_eir_selects_per_state_and_uses_raw_rewards(tmp_path, monkeypatch, arm, tau):
    config = configuration.default_training_config(
        "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1, soft_pair_tau=tau,
    )
    trainer = SimpleNamespace(
        actor_rollout_wg=SimpleNamespace(world_size=1),
        config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path))),
    )
    a = torch.tensor([1., -1.] + [0.] * 14)
    b = torch.tensor([0., 0., 1., -1.] + [0.] * 12)
    z = torch.zeros_like(a)
    shifts = {
        1: torch.stack((a, a + b, z)) + 2, 2: torch.stack((b, a + b, z)) - 5,
        3: torch.stack((-a, a, z)) + 7, 4: torch.stack((a + b, b, z)) + 11,
    }
    calls = []

    def score_route(_inputs, rollout, _group, *, pair, side, report, **kwargs):
        calls.append((pair, side))
        scores = torch.zeros_like(rollout.student_log_probs)
        if side == "post":
            scores[rollout.response_mask] = shifts[pair]
        report[pair, side] = (scores, torch.zeros_like(scores, dtype=torch.uint8))
        return scores, f"{pair}_{side}"

    monkeypatch.setattr(training, "score_teacher_route", score_route)
    batch = student_think_batch()
    batch.batch["old_log_probs"] = torch.zeros(2, 2)
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    mask = rollout.response_mask
    resources = dict.fromkeys(int(i) for i in config["pairs"])
    routes = set(configuration.teacher_score_routes(config).values())
    groups = dict.fromkeys(configuration.worker_role(*route) for route in routes)
    run = training.DenseTraining(trainer, config, config)
    for step in (1, 2):
        calls.clear()
        result = run.score(batch, resources, groups, step)
        assert len(calls) == len(set(calls)) == 6
        assert {i for i, side in calls if side == "post"} == {1, 2, 3, 4}
        if arm != "SOFT_TOKENWISE_EIR":
            choices = [(1, 2), (3, 4), (1, 2)]
            if arm == "RANDOM_TOKENWISE_EIR":
                order = np.random.default_rng([42, step]).permutation(len(choices))
                choices = [choices[i] for i in order]
                if step == 1:
                    assert choices != [(1, 2), (3, 4), (1, 2)]
            expected = torch.stack([(shifts[i][t] + shifts[j][t]) / 2 for t, (i, j) in enumerate(choices)])
            assert run.diagnostics["tokenwise_eir/pair_12/selection_frequency"] == pytest.approx(2 / 3)
            assert run.diagnostics["tokenwise_eir/pair_34/selection_frequency"] == pytest.approx(1 / 3)
            assert run.diagnostics["tokenwise_eir/undefined_fraction"] == pytest.approx(1 / 3)
        else:
            assert config["soft_pair_tau"] == tau
            pairs = list(combinations(shifts, 2))
            centered = {i: x - x.mean(dim=-1, keepdim=True) for i, x in shifts.items()}
            cosines = torch.stack([
                torch.nn.functional.cosine_similarity(centered[i], centered[j]) for i, j in pairs
            ], dim=-1)
            weights = torch.softmax(-cosines.abs() / tau, dim=-1)
            expected = sum(weights[:, k:k+1] * (shifts[i] + shifts[j]) / 2 for k, (i, j) in enumerate(pairs))
            assert run.diagnostics["soft_tokenwise_eir/undefined_fraction"] == pytest.approx(1 / 3)
            for k, (i, j) in enumerate(pairs):
                assert run.diagnostics[f"soft_tokenwise_eir/pair_{i}{j}/mean_weight"] == pytest.approx(
                    weights[:, k].mean().item()
                )
        torch.testing.assert_close(result["delta_log_ratio"][mask], expected)
        torch.testing.assert_close(result["rm_scores"][mask], expected * rollout.student_q[mask])
        assert not result["rm_scores"][~mask].any()


def test_soft_pair_temperature_and_partial_undefined():
    kwargs = dict(arm="SOFT_TOKENWISE_EIR", student_path="student", dataset="train", prompts=2, responses=1)
    for tau in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="soft_pair_tau"):
            configuration.default_training_config("models", soft_pair_tau=tau, **kwargs)
    a = torch.tensor([[1., -1., 0., 0.]])
    b = torch.tensor([[0., 0., 1., -1.]])
    shifts = {1: a + 5, 2: b - 2, 3: a + b + 8, 4: torch.full_like(a, 100)}
    metrics = {}
    result = training.soft_tokenwise_pair_reward(shifts, 1e-300, metrics)
    torch.testing.assert_close(result, (shifts[1] + shifts[2]) / 2)
    assert metrics["soft_tokenwise_eir/pair_12/mean_weight"] == 1.0
    result = training.soft_tokenwise_pair_reward(shifts, 1e20, metrics)
    torch.testing.assert_close(result, (shifts[1] + shifts[2] + shifts[3]) / 3)
    assert metrics["soft_tokenwise_eir/pair_14/mean_weight"] == 0.0


@pytest.mark.parametrize(("arm", "select"), [("EIR_AVG_3", False), ("EIR_ANGLE", True)])
def test_three_teacher_eir_scores_and_restores_committed_geometry(arm, select, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs, timeout: refs))
    config = configuration.default_training_config(
        "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1,
    )
    config.update(update_timeout=3, checkpoint_timeout=3)
    assert tuple(config["pairs"]) == ("1", "2", "4")
    trainer = SimpleNamespace(
        actor_rollout_wg=MockActors(),
        config=SimpleNamespace(
            trainer=SimpleNamespace(default_local_dir=tmp_path),
            actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(kl_loss_coef=0.3)),
        ),
        train_dataloader=SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda _: None),
    )
    a = torch.tensor([1., -1.] + [0.] * 14)
    b = torch.tensor([0., 0., 1., -1.] + [0.] * 12)
    shifts = {
        1: torch.stack((a, torch.zeros_like(a), a)) + 2,
        2: torch.stack((3 * b, a, -a)) + 7,
        4: torch.stack((b, b, a * 1e-7)) - 0.25,
    }
    average = torch.stack(tuple(shifts.values())).mean(dim=0)
    expected = average.clone()
    if select:
        expected[0] = (shifts[1][0] + shifts[4][0]) / 2
        expected[1] = (shifts[2][1] + shifts[4][1]) / 2
    calls = []
    resources = dict.fromkeys(map(int, config["pairs"]))
    routes = set(configuration.teacher_score_routes(config).values())
    groups = dict.fromkeys(configuration.worker_role(*route) for route in routes)

    def score_route(_inputs, rollout, _group, *, pair, side, report, **kwargs):
        calls.append((pair, side))
        scores = torch.zeros_like(rollout.student_log_probs)
        if side == "post":
            scores[rollout.response_mask] = shifts[pair]
        report[pair, side] = (scores, torch.zeros_like(scores, dtype=torch.uint8))
        return scores, f"{pair}_{side}"

    monkeypatch.setattr(training, "score_teacher_route", score_route)

    class Batch(SimpleNamespace):
        def __len__(self):
            return len(self.batch["responses"])

        def chunk(self, count):
            return [
                SimpleNamespace(batch={k: v[i:i + 1] for k, v in self.batch.items()}, meta_info=self.meta_info)
                for i in range(count)
            ]

    run = training.DenseTraining(trainer, config, config)
    run.stop_workers = lambda: None
    run.restore()
    for step in range(1, 12):
        batch = Batch(**vars(student_think_batch()), meta_info={"temperature": 1.0, "actor_kl_loss_coef": 0.3})
        batch.batch.update(old_log_probs=torch.zeros(2, 2), ref_log_prob=torch.zeros(2, 2))
        rollout = training.frozen_from_batch(batch, direct_ids=True)
        mask = rollout.response_mask
        calls.clear()
        result = run.score(batch, resources, groups, step)
        assert set(calls) == routes and len(calls) == 5
        assert {i for i, side in calls if side == "post"} == {1, 2, 4}
        torch.testing.assert_close(result["delta_log_ratio"][mask], expected)
        torch.testing.assert_close(result["rm_scores"][mask], expected * rollout.student_q[mask])
        assert not result["rm_scores"][~mask].any()
        assert update.DIRECT_OPD_LOSS_MASK not in result
        batch.batch.update(result, advantages=result["rm_scores"])
        if step == 1:
            run.actor.fail_vote = True
            with pytest.raises(update.UpdateRejected):
                run.update_actor(batch, step)
            assert not run.eir_totals
            run.actor.fail_vote = False
            run.score(batch, resources, groups, step)
        run.update_actor(batch, step)
        prefix = "eir_3/pair_14/"
        if step == 10:
            assert run.diagnostics["eir_3/state_count"] == 30
            assert run.diagnostics[prefix + "valid_count"] == 10
            assert run.diagnostics[prefix + "all_mean_centered_cosine"] == pytest.approx(0)
            assert run.diagnostics[prefix + "invalid_geometry_ratio"] == pytest.approx(2 / 3)
            if select:
                assert run.diagnostics["eir_3/fallback_ratio"] == pytest.approx(1 / 3)
                assert run.diagnostics[prefix + "selected_count"] == 10
                assert run.diagnostics[prefix + "selection_ratio"] == pytest.approx(1 / 3)
                assert run.diagnostics[prefix + "selected_mean_angle_a_deg"] == pytest.approx(45)
                assert run.diagnostics[prefix + "selected_mean_angle_b_deg"] == pytest.approx(45)
                assert run.diagnostics[prefix + "selected_mean_absolute_angle_difference_deg"] == pytest.approx(0)
                assert run.diagnostics[prefix + "selected_mean_reward_norm_a"] == pytest.approx(math.sqrt(2))
                assert run.diagnostics[prefix + "selected_mean_reward_norm_b"] == pytest.approx(math.sqrt(2))
                assert run.diagnostics[prefix + "selected_mean_averaged_reward_norm"] == pytest.approx(1)
            else:
                eir_keys = [key for key in run.diagnostics if key.startswith("eir_3/")]
                assert not any("selected" in key or "fallback" in key for key in eir_keys)
        else:
            assert not any(k.startswith("eir_3/") for k in run.diagnostics)
        if step == 7:
            run.save(step)
            trainer.actor_rollout_wg = MockActors()
            run = training.DenseTraining(trainer, config, config)
            run.restore()
            assert run.committed_step == 7
            assert run.eir_totals["state_count"] == run.eir_window["state_count"] == 21

    run.save(11)
    summary = json.loads((tmp_path / "global_step_11" / training.EIR_PAIR_SUMMARY).read_text())
    assert summary["state_count"] == 33 and summary["step"] == 11
    assert set(summary["pairs"]) == {"12", "14", "24"}
    assert summary["pairs"]["14"]["valid_count"] == 11
    if select:
        assert summary["fallback_count"] == summary["pairs"]["14"]["selected_count"] == 11
        assert summary["pairs"]["14"]["selected_sums"]["averaged_reward_norm"] == pytest.approx(11)
    else:
        assert "fallback_count" not in summary and "selected_count" not in summary["pairs"]["14"]


def test_eir_angle_tie_uses_first_pair_id():
    direction = torch.tensor([[1., -1., 1., -1.]])
    shifts = {4: direction + 10, 2: direction + 5, 1: direction}
    average = torch.stack(tuple(shifts.values())).mean(dim=0)
    reward, totals = metrics.three_teacher_eir_reward(shifts, average, select=True)
    torch.testing.assert_close(reward, (shifts[1] + shifts[2]) / 2)
    assert totals["pair_12/selected_count"] == 1
    assert totals["pair_14/selected_count"] == totals["pair_24/selected_count"] == 0
    assert totals["fallback_count"] == 0


def test_w2s_sampled_action_is_gathered_from_the_same_teacher_forward():
    batch = student_think_batch()
    # This terminal action is outside the Teacher vocabulary and is never a prefix ID.
    batch.batch["responses"][0, 1] = batch.batch["input_ids"][0, -1] = DirectIDTeacher.config.vocab_size
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    base = sequence.sequence_inputs(rollout, 8)
    augmented = sequence.sequence_inputs(rollout, 8, include_sampled_action=True)
    assert torch.equal(augmented["candidate_ids"][..., -1], rollout.responses)
    assert rollout.responses[1, 0] not in rollout.topk_ids[1, 0]
    calls = []
    for inputs in (base, augmented):
        teacher = DirectIDTeacher(0.001)
        calls.append(teacher.calls)
        replies = []

        def rpc(shards, settings):
            (shard,), ((revision, token_budget, logit_chunk_size),) = shards, settings
            scores, codes = sequence.score_teacher_sequences(
                teacher, shard, device="cpu", token_budget=token_budget, logit_chunk_size=logit_chunk_size,
                vocab_size=teacher.config.vocab_size,
            )
            digest = update.dense_payload_digest(shard, sequence.INPUT_FIELDS)
            replies.append(sequence.SequenceReply(0, revision, digest, scores, codes))
            return [0]

        report = {}
        sequence.score_teacher_route(
            inputs, rollout, SimpleNamespace(world_size=1, score_direct_opd_sequences=rpc),
            pair=1, side="post", revision="test", report=report,
            config=dict(teacher_rpc_sequences_per_rank=2, teacher_forward_token_budget=8,
                        teacher_logit_chunk_size=2, rpc_timeout=3),
            transport=SimpleNamespace(wait=lambda refs, **kwargs: (refs, []),
                                      get=lambda ref, **kwargs: replies[ref]),
        )
        scores, codes = report[1, "post"]
        if inputs is base:
            expected = scores
        else:
            torch.testing.assert_close(scores[..., :-1], expected)
            assert scores[0, 0, -1] == scores[0, 0, 0]
            assert torch.isfinite(scores[1, 0, -1])
            assert codes[0, 1, -1] == sequence.CANDIDATE_RANGE
            assert torch.isnan(scores[0, 1, -1])
    assert calls[0] == calls[1] and len(calls[0]) == 1


def test_w2s_arms_keep_reward_scale_and_monitor_both_action_sets(tmp_path, monkeypatch):
    shifts = {1: 2., 2: -4., 4: 11.}
    batch = student_think_batch()
    batch.batch["old_log_probs"] = torch.tensor([[-8., -9.], [-10., float("nan")]])
    mask = batch.batch["response_mask"]
    calls = []

    def score_route(inputs, rollout, _group, *, pair, side, report, **kwargs):
        ids = inputs["candidate_ids"]
        calls.append((pair, side, ids.shape[-1]))
        support = torch.tensor([1e-2, 1e-3, 1e-4, 1e-5, 1e-6] + [0.05] * 11).log()
        delta = shifts[pair]
        # JustRL and DeepMath receive the same reference tensor from the JustRL route.
        pre = support if pair == 2 else support - 13.
        values = pre + delta if side == "post" else pre
        if ids.shape[-1] == 17:
            sampled_delta = 12. if pair == 1 else delta
            sampled_pre = -13. if pair == 2 else -25.
            sample_value = sampled_pre + sampled_delta if side == "post" else sampled_pre
            values = torch.cat((values, torch.tensor([sample_value])))
        scores = torch.zeros_like(ids, dtype=torch.float32)
        scores[rollout.response_mask] = values
        if ids.shape[-1] == 17 and pair == 4 and side == "post":
            scores[0, 1, -1] = float("nan")
        report[pair, side] = (scores, torch.zeros_like(scores, dtype=torch.uint8))
        return scores, f"{pair}_{side}"

    monkeypatch.setattr(training, "score_teacher_route", score_route)
    outputs = {}
    for arm in ("W2S_AVG_3", "W2S_SUM_3"):
        config = configuration.default_training_config(
            "models", arm=arm, student_path="Qwen3-4B", dataset="train", prompts=2, responses=1,
        )
        trainer = SimpleNamespace(
            actor_rollout_wg=SimpleNamespace(world_size=1),
            config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path / arm))),
        )
        routes = set(configuration.teacher_score_routes(config).values())
        assert len(routes) == 5 and set(config["pairs"]) == {"1", "2", "4"}
        groups = dict.fromkeys(configuration.worker_role(*route) for route in routes)
        run = training.DenseTraining(trainer, config, config)
        for step, expected_columns in ((1, 17), (9, 16), (10, 17), (11, 16)):
            calls.clear()
            result = run.score(batch, dict.fromkeys((1, 2, 4)), groups, step)
            assert len(calls) == 5 and {width for _, _, width in calls} == {expected_columns}
            assert not result["rm_scores"][~mask].any()
            if expected_columns == 16:
                assert not run.reward_risk_diagnostics
                continue
            outputs[arm] = result
            stats = run.reward_risk_diagnostics
            assert stats["weak_to_strong/topk/tail/ensemble/count"] == 48
            assert stats["weak_to_strong/topk/tail/ensemble/mean"] == pytest.approx(3 if arm == "W2S_AVG_3" else 9)
            assert stats["weak_to_strong/sampled/tail/ensemble/count"] == 2
            assert stats["weak_to_strong/sampled/tail/ensemble/invalid_count"] == 1
            assert stats["weak_to_strong/sampled/tail/ensemble/mean"] == pytest.approx(
                19 / 3 if arm == "W2S_AVG_3" else 19,
            )
            assert stats["weak_to_strong/topk/dominance/mean"] == pytest.approx(11 / 17)
            assert stats["weak_to_strong/topk/dominance/gt_0_5_ratio"] == 1
            assert stats["weak_to_strong/sampled/dominance/mean"] == pytest.approx(12 / 27)
            assert stats["weak_to_strong/sampled/dominance/invalid_count"] == 1
            prefix = "weak_to_strong/topk/off_support/questa_nemotron/"
            for label in ("1e-3_to_1e-2", "1e-4_to_1e-3", "1e-5_to_1e-4", "lt_1e-5"):
                assert stats[prefix + label + "/count"] == 3
            assert stats[prefix + "ge_1e-2/count"] == 36
            lo = "weak_to_strong/sampled/off_support/justrl_deepseek/lt_1e-5/"
            assert stats[lo + "count"] == 3
            assert stats[lo + "student_probability_mean"] == pytest.approx(np.exp([-8., -9., -10.]).mean())
            assert stats[lo + "abs_gt_10_ratio"] == 1
    for name in ("delta_log_ratio", "rm_scores"):
        torch.testing.assert_close(outputs["W2S_SUM_3"][name], 3 * outputs["W2S_AVG_3"][name])


def test_reward_tail_risk_uses_signed_population_moments_and_strict_thresholds():
    rewards = np.array([-10., -5., -3., 1., 2., 11.], dtype=np.float32)
    stats = metrics._reward_tail_risk(rewards)
    standardized = (rewards.astype(np.float64) - rewards.mean(dtype=np.float64)) / rewards.std(dtype=np.float64)
    assert stats["mean"] == pytest.approx(rewards.mean())
    assert stats["std"] == pytest.approx(rewards.std())
    assert stats["kurtosis"] == pytest.approx((standardized**4).mean() - 3)
    assert stats["abs_p99_over_p50"] == pytest.approx(np.quantile(abs(rewards), 0.99) / 4)
    assert stats["abs_p99_9"] == pytest.approx(np.quantile(abs(rewards), 0.999))
    assert stats["abs_gt_3_ratio"] == 3 / 6
    assert stats["abs_gt_5_ratio"] == 2 / 6
    assert stats["abs_gt_10_ratio"] == 1 / 6


def test_rq1_controls_keep_student_coordinates_and_shuffle_deepmath_by_rank(tmp_path, monkeypatch):
    batch = student_think_batch()
    mask = batch.batch["response_mask"].clone()
    candidate_ids = batch.batch["student_top_k_ids"].clone()
    rank = torch.stack((torch.arange(16), torch.arange(16).roll(5), torch.arange(16).flip(0)))
    batch.batch["student_top_k_log_probs"] = batch.batch["student_top_k_log_probs"].clone()
    batch.batch["student_top_k_log_probs"][mask] = -1.0 - rank.float() / 4
    batch.batch["old_log_probs"] = torch.zeros_like(mask, dtype=torch.float32)
    batch.batch["entropys"] = torch.tensor([[1., 2.], [3., float("nan")]])
    original_log_probs = batch.batch["student_top_k_log_probs"].clone()
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    questa = torch.arange(48, dtype=torch.float32).reshape(3, 16) / 4
    offsets = torch.tensor([10., 20., 30.])
    deepmath = offsets[:, None] + rank
    shifts = {2: questa, 4: deepmath}
    calls = []

    def score_route(inputs, rollout, _group, *, pair, side, report, **kwargs):
        calls.append((pair, side))
        assert torch.equal(inputs["candidate_ids"], candidate_ids)
        scores = torch.zeros_like(inputs["candidate_ids"], dtype=torch.float32)
        scores[rollout.response_mask] = -100.
        if side == "post":
            scores[rollout.response_mask] += shifts[pair]
        report[pair, side] = (scores, torch.zeros_like(scores, dtype=torch.uint8))
        return scores, f"{pair}_{side}"

    monkeypatch.setattr(training, "score_teacher_route", score_route)
    for arm in (
        "E2", "QUESTA_HALF_REWARD", "QUESTA_DEEPMATH", "QUESTA_DEEPMATH_SHUFFLED", "QUESTA_DEEPMATH_CONTROLLED_KL",
    ):
        config = configuration.default_training_config(
            "models", arm=arm, student_path="student", dataset="train", prompts=2, responses=1,
        )
        if arm == "QUESTA_DEEPMATH_CONTROLLED_KL":
            baseline = configuration.default_training_config(
                "models", arm="QUESTA_DEEPMATH", student_path="student", dataset="train", prompts=2, responses=1,
            )
            assert config == {**baseline, "half_reward_kl_schedule": True}
        trainer = SimpleNamespace(
            actor_rollout_wg=SimpleNamespace(world_size=1),
            config=SimpleNamespace(
                direct_opd_training_arm=arm, trainer=SimpleNamespace(default_local_dir=str(tmp_path / arm)),
            ),
        )
        resources = dict.fromkeys(map(int, config["pairs"]))
        routes = set(configuration.teacher_score_routes(config).values())
        groups = dict.fromkeys(configuration.worker_role(*route) for route in routes)
        run = training.DenseTraining(trainer, config, config)
        step_10_reward = None
        for step in (10, 11, 10):
            calls.clear()
            result = run.score(batch, resources, groups, step)
            assert set(calls) == routes and len(calls) == (2 if len(resources) == 1 else 4)
            if arm == "E2":
                expected = questa
            elif arm == "QUESTA_HALF_REWARD":
                expected = 0.5 * questa
            elif arm in {"QUESTA_DEEPMATH", "QUESTA_DEEPMATH_CONTROLLED_KL"}:
                expected = 0.5 * questa + 0.5 * deepmath
            else:
                shuffled = 2 * result["delta_log_ratio"][mask] - questa
                donor_offsets = (shuffled - rank)[:, 0]
                assert not (donor_offsets == offsets).any()
                torch.testing.assert_close(donor_offsets.sort().values, offsets)
                torch.testing.assert_close(shuffled, donor_offsets[:, None] + rank)
                if step == 10:
                    if step_10_reward is not None:
                        torch.testing.assert_close(shuffled, step_10_reward)
                    step_10_reward = shuffled
                expected = 0.5 * questa + 0.5 * (donor_offsets[:, None] + rank)
            torch.testing.assert_close(result["delta_log_ratio"][mask], expected)
            weighted = expected * rollout.student_q[mask]
            torch.testing.assert_close(result["rm_scores"][mask], weighted)
            assert not result["rm_scores"][~mask].any()
            assert update.DIRECT_OPD_LOSS_MASK not in result
            if step == 10:
                stats = run.diagnostics
                assert stats["rq1/reward/mean"] == pytest.approx(expected.mean().item())
                assert stats["rq1/reward/std"] == pytest.approx(expected.std(unbiased=False).item())
                assert stats["rq1/reward/rms"] == pytest.approx(expected.square().mean().sqrt().item())
                centered = expected - expected.mean(dim=-1, keepdim=True)
                assert stats["rq1/reward/centered_l2_norm_mean"] == pytest.approx(centered.norm(dim=-1).mean().item())
                assert stats["rq1/reward/student_weighted_mean"] == pytest.approx(weighted.sum(dim=-1).mean().item())
                assert stats["rq1/reward/student_weighted_l2_norm_mean"] == pytest.approx(weighted.norm(dim=-1).mean())
                for percentile, suffix in ((0.90, "90"), (0.99, "99"), (0.999, "99_9")):
                    key = "rq1/reward/abs_p" + suffix
                    assert stats[key] == pytest.approx(np.quantile(expected.abs().numpy(), percentile))
                assert stats["rq1/student/entropy_nats"] == 2.0
            else:
                assert not any(key.startswith("rq1/") for key in run.diagnostics)
        assert torch.equal(batch.batch["student_top_k_ids"], candidate_ids)
        assert torch.equal(batch.batch["student_top_k_log_probs"], original_log_probs)
        assert torch.equal(batch.batch["response_mask"], mask)


def test_rq1_shuffle_with_one_valid_state_preserves_reward():
    rewards = torch.tensor([[4., -1., 3.]])
    log_probs = torch.tensor([[-4., -1., -3.]])
    result = training.shuffle_rewards_by_student_rank(rewards, log_probs, np.random.default_rng(42))
    torch.testing.assert_close(result, rewards)


@pytest.mark.parametrize("component,controlled_kl", [("parallel", False), ("orthogonal", False), ("orthogonal", True)])
def test_questa_deepmath_raw_projection_uses_selected_component_and_common_offset(
    component, controlled_kl, tmp_path, monkeypatch,
):
    arm = f"QUESTA_DEEPMATH_{component.upper()}"
    if controlled_kl:
        arm += "_CONTROLLED_KL"
    settings = dict(student_path="student", dataset="train", prompts=2, responses=1)
    config = configuration.default_training_config("models", arm=arm, **settings)
    baseline = configuration.default_training_config("models", arm="QUESTA_DEEPMATH", **settings)
    expected_config = {**baseline, "full_mean_reward_projection": component}
    if controlled_kl:
        expected_config["half_reward_kl_schedule"] = True
    assert config == expected_config
    trainer = SimpleNamespace(
        actor_rollout_wg=SimpleNamespace(world_size=1),
        config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path))),
    )
    batch = student_think_batch()
    rollout = training.frozen_from_batch(batch, direct_ids=True)
    mask = rollout.response_mask
    batch.batch["old_log_probs"] = torch.zeros_like(mask, dtype=torch.float32)
    unit = torch.tensor([1., -1., 0., 0.]).repeat(4)
    cross = torch.tensor([0., 0., 2., -2.]).repeat(4)
    anchor = torch.stack((unit, 2 * unit, torch.zeros_like(unit)))
    parallel = torch.stack((3 * unit, -3 * unit, torch.zeros_like(unit)))
    orthogonal = torch.stack((cross, 2 * cross, cross))
    added = parallel + orthogonal
    shifts = {
        2: anchor + torch.tensor([4., -6., 2.])[:, None],
        4: added + torch.tensor([8., 2., 3.])[:, None],
    }
    calls = []

    def score_route(inputs, rollout, _group, *, pair, side, report, **kwargs):
        calls.append((pair, side))
        assert torch.equal(inputs["candidate_ids"], batch.batch["student_top_k_ids"])
        scores = torch.full_like(inputs["candidate_ids"], -100., dtype=torch.float32)
        if side == "post":
            scores[rollout.response_mask] += shifts[pair]
        report[pair, side] = (scores, torch.zeros_like(scores, dtype=torch.uint8))
        return scores, f"{pair}_{side}"

    monkeypatch.setattr(training, "score_teacher_route", score_route)
    monkeypatch.setattr(metrics, "_REWARD_GEOMETRY_CHUNK_SIZE", 2)
    resources = {2: None, 4: None}
    routes = set(configuration.teacher_score_routes(config).values())
    groups = dict.fromkeys(configuration.worker_role(*route) for route in routes)
    run = training.DenseTraining(trainer, config, config)
    selected = parallel if component == "parallel" else orthogonal
    expected = 0.5 * (shifts[2] + selected + shifts[4].mean(dim=-1, keepdim=True))
    full_mean = (0.5 * (shifts[2] + shifts[4])).mean(dim=-1)

    for step in (10, 11):
        calls.clear()
        result = run.score(batch, resources, groups, step)
        assert set(calls) == routes and len(calls) == 4
        torch.testing.assert_close(result["delta_log_ratio"][mask], expected)
        torch.testing.assert_close(result["delta_log_ratio"][mask].mean(dim=-1), full_mean)
        torch.testing.assert_close(result["rm_scores"][mask], expected * rollout.student_q[mask])
        assert not result["delta_log_ratio"][~mask].any()
        assert not result["rm_scores"][~mask].any()
        assert update.DIRECT_OPD_LOSS_MASK not in result

        stats = run.diagnostics
        if step == 11:
            assert not any(key.startswith("reward_projection/") for key in stats)
            continue
        geom = "reward_projection/geometry/"
        norms = added.norm(dim=-1)
        assert stats[geom + "deepmath_l2_norm_mean"] == pytest.approx(norms.mean().item())
        for name, vectors in (("parallel", parallel), ("orthogonal", orthogonal)):
            norm = vectors.norm(dim=-1)
            assert stats[geom + f"{name}_l2_norm_mean"] == pytest.approx(norm.mean().item())
            assert stats[geom + f"{name}_l2_ratio_mean"] == pytest.approx((norm / norms).mean().item())
        assert stats[geom + "near_zero_anchor_ratio"] == pytest.approx(1 / 3)
        assert stats[geom + "undefined_cosine_ratio"] == pytest.approx(1 / 3)
        assert stats[geom + "centered_cosine_mean"] == pytest.approx((3 / math.sqrt(13) - 3 / 5) / 2)
        assert stats[geom + "abs_centered_cosine_mean"] == pytest.approx((3 / math.sqrt(13) + 3 / 5) / 2)
        assert stats[geom + "parallel_positive_ratio"] == stats[geom + "parallel_negative_ratio"] == 0.5
        assert stats[geom + "parallel_zero_ratio"] == 0
        alpha = "reward_projection/alpha/"
        assert stats[alpha + "mean"] == stats[alpha + "median"] == 0.75
        assert stats[alpha + "reversal_ratio"] == 0.5
        for percentile in (5, 25, 75, 95, 99):
            assert stats[alpha + f"p{percentile:02}"] == pytest.approx(np.percentile([-1.5, 3.0], percentile))
        reward = "reward_projection/reward/"
        assert stats[reward + "l2_norm_mean"] == pytest.approx(expected.norm(dim=-1).mean().item())
        assert stats[reward + "mean"] == pytest.approx(expected.mean().item())
        assert stats[reward + "std"] == pytest.approx(expected.std(unbiased=False).item())
        for percentile, suffix in ((0.90, "90"), (0.99, "99"), (0.999, "99_9")):
            assert stats[reward + "p" + suffix] == pytest.approx(np.quantile(expected.numpy(), percentile))


def test_reward_projection_keeps_full_mean_with_near_zero_anchor_and_constant_rewards():
    q = torch.tensor([[1e-7, -1e-7, 0., 0.], [3., 1., 2., 2.], [1., -1., 0., 0.], [4., 2., 3., 3.]])
    d = torch.tensor([[2., -2., 4., -4.], [5., 5., 5., 5.], [0., 0., 2., -2.], [-2., 0., -1., -1.]])
    parallel, stats = metrics.project_teacher_reward(q, d, component="parallel", collect_metrics=True)
    orthogonal, _ = metrics.project_teacher_reward(q, d, component="orthogonal", collect_metrics=False)
    torch.testing.assert_close(parallel[0], 0.5 * q[0])
    torch.testing.assert_close(orthogonal[0], 0.5 * (q[0] + d[0]))
    common_reward = 0.5 * (q + d.mean(dim=-1, keepdim=True))
    full_reward = 0.5 * (q + d)
    torch.testing.assert_close(parallel + orthogonal - common_reward, full_reward)
    for arm in (parallel, orthogonal):
        torch.testing.assert_close(arm[1], full_reward[1])
    geometry = "reward_projection/geometry/"
    assert stats[geometry + "parallel_negative_ratio"] == stats[geometry + "parallel_zero_ratio"] == 0.5
    assert stats[geometry + "near_zero_anchor_ratio"] == 0.25
    assert stats[geometry + "undefined_cosine_ratio"] == 0.5
    assert stats[geometry + "parallel_l2_ratio_mean"] == pytest.approx(1 / 3)
    assert stats["reward_projection/alpha/mean"] == pytest.approx(-1 / 3)
    assert stats["reward_projection/alpha/reversal_ratio"] == 0

    _, zero_stats = metrics.project_teacher_reward(q, torch.zeros_like(d), component="parallel", collect_metrics=True)
    assert zero_stats[geometry + "undefined_cosine_ratio"] == 1
    assert geometry + "centered_cosine_mean" not in zero_stats
    assert geometry + "parallel_l2_ratio_mean" not in zero_stats
    _, unusable = metrics.project_teacher_reward(q[:1], d[:1], component="parallel", collect_metrics=True)
    assert "reward_projection/alpha/reversal_ratio" not in unusable
