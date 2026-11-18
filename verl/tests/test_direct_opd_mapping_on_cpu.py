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

import hashlib
import importlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

package = ModuleType("_direct_opd_mapping_tests")
root = Path(__file__).resolve().parents[1]
package.__path__ = [str(root / "verl" / "workers" / "reward_model")]
sys.modules[package.__name__] = package
mapping = importlib.import_module(f"{package.__name__}.direct_opd_mapping")
scoring = importlib.import_module(f"{package.__name__}.direct_opd_scoring")
pilot = importlib.import_module(f"{package.__name__}.direct_opd_pilot")
training = importlib.import_module(f"{package.__name__}.direct_opd_training")
update = importlib.import_module(f"{package.__name__}.direct_opd_update")
audit = importlib.import_module(f"{package.__name__}.direct_opd_audit")


def vocabulary(offset=0, *, collision=False, think=True, eos_alias=False):
    ordinary = {f"piece-{i}": i for i in range(32)}
    if collision:
        del ordinary["piece-15"]
        ordinary["different"] = 15
    roles = [("EOS", "<end>"), ("EOT", "<turn>"), ("BOS", "<begin>"), ("PAD", "<pad>")]
    if think:
        roles.extend([("THINK_START", "<think>"), ("THINK_END", "</think>")])
    bindings = [
        {"event": role, "piece": piece, "token_id": 40 + offset + i, "evidence": "mock artifact"}
        for i, (role, piece) in enumerate(roles)
    ]
    added = [{"id": row["token_id"], "content": row["piece"], "special": True} for row in bindings]
    eos, pad = 40 + offset, 43 + offset
    return mapping.Vocabulary.from_artifacts(
        {"model": {"type": "BPE", "vocab": ordinary}, "added_tokens": added, "decoder": {"type": "ByteLevel"}},
        meta={"eos_token": "<end>", "pad_token": "<pad>", "bos_token": "<begin>", "eot_token": "<turn>"},
        model={"vocab_size": 72},
        generation={"bos_token_id": 42 + offset, "eos_token_id": [eos, pad] if eos_alias else eos, "pad_token_id": pad},
        bindings=bindings,
    )


class MockTokenizer:
    def __init__(self, prefix, think=False):
        self.prefix = prefix
        self.think = think
        self.render_calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        self.render_calls.append(messages)
        return "native assistant " + ("<think>\n" if self.think else "")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens and text.startswith("native assistant")
        return self.prefix


def adapters(*, bad_pair2=False):
    student = vocabulary(eos_alias=True)
    return {
        i: mapping.TeacherContextAdapter(
            mapping.TokenMapping.build(student, vocabulary(i * 10, collision=(i == 2 and bad_pair2))),
            MockTokenizer((42 + i * 10, i, 21)),
        )
        for i in (1, 2)
    }


def make_rollout(*, missing_candidate=False):
    candidates = torch.arange(16).repeat(1, 3, 1)
    if missing_candidate:
        candidates[0, 1, -1] = 43
    return scoring.FrozenRollout(
        ([{"role": "user", "content": "math"}],),
        torch.tensor([[8, 40, 43]]),
        torch.tensor([[True, True, False]]),
        candidates,
        torch.linspace(-1, -8, 16).repeat(1, 3, 1).requires_grad_(),
    )


def test_identity_only_when_piece_and_backend_semantics_agree():
    source = vocabulary()
    teacher = vocabulary(10, collision=True)
    token_map = mapping.TokenMapping.build(source, teacher)
    assert token_map.map_token(14) == 14
    assert token_map.audit()["ordinary_identity_count"] == 31
    with pytest.raises(mapping.MappingFailure, match="ORDINARY_IDENTITY_UNVERIFIED"):
        token_map.map_token(15)
    with pytest.raises(mapping.MappingFailure, match="UNKNOWN_STUDENT_ID"):
        token_map.map_token(35)
    altered = replace(teacher, semantics={"decoder": "different semantics"})
    with pytest.raises(mapping.MappingFailure, match="ORDINARY_IDENTITY_UNVERIFIED"):
        mapping.TokenMapping.build(source, altered).map_token(14)


def test_scoring_plan_never_substitutes_an_ordinary_piece_at_a_different_teacher_id():
    source = vocabulary()
    target = vocabulary(10, collision=True)
    target = replace(target, ordinary=target.ordinary | {35: "piece-15"}, pieces=target.pieces | {35: "piece-15"})
    adapter = mapping.TeacherContextAdapter(mapping.TokenMapping.build(source, target), MockTokenizer((52, 1, 21)))
    [first, _] = list(scoring.plan_rollout(make_rollout(), {1: adapter}, 64)[1])
    assert first.student_ids == tuple(range(16))
    assert first.teacher_ids == (*range(15), None)
    assert first.failures[-1] == "ORDINARY_IDENTITY_UNVERIFIED"


def test_controls_are_explicit_distinct_and_padding_is_not_an_event():
    target = vocabulary(10, think=False)
    token_map = mapping.TokenMapping.build(vocabulary(eos_alias=True), target)
    assert token_map.map_token(40) == 50
    assert token_map.map_token(41) == 51
    for index, reason in ((43, "PAD_CANDIDATE"), (44, "UNMAPPED_CONTROL"), (42, "UNMAPPED_CONTROL")):
        with pytest.raises(mapping.MappingFailure, match=reason):
            token_map.map_token(index)
    only_eot = replace(target, controls={51: "EOT"})
    with pytest.raises(mapping.MappingFailure, match="UNMAPPED_CONTROL"):
        mapping.TokenMapping.build(vocabulary(), only_eot).map_token(40)


def test_native_template_and_history_are_kept_with_no_duplicate_insertion():
    active = adapters()
    rollout = make_rollout()
    plans = {key: list(rows) for key, rows in scoring.plan_rollout(rollout, active, 64).items()}
    assert plans[1][1].prefix == (52, 1, 21, 8)
    assert plans[2][1].prefix == (62, 2, 21, 8)
    assert plans[1][1].student_ids == plans[2][1].student_ids == tuple(range(16))
    assert active[1].tokenizer.render_calls == [rollout.messages[0]]
    first = active[1]
    native_think = replace(first, tokenizer=MockTokenizer((52, 21, 54), think=True))
    context = native_think.prompt(rollout.messages[0])
    with pytest.raises(mapping.MappingFailure, match="DUPLICATE_THINK_START"):
        native_think.append_history(context, 44)
    assert native_think.append_history(context, 45).ids == (52, 21, 54, 55)
    with pytest.raises(mapping.MappingFailure, match="TERMINATOR_IN_HISTORY"):
        native_think.append_history(context, 40)


class MockTeacher:
    def __init__(self):
        self.calls = []

    def __call__(self, *, input_ids, attention_mask, position_ids, use_cache):
        assert not torch.is_grad_enabled() and not use_cache
        self.calls.append((input_ids, attention_mask, position_ids))
        logits = torch.arange(72).float() / 10 + input_ids.unsqueeze(-1) * torch.arange(72).float() / 100
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("micro_batch,forward_count", [(1, 2), (2, 1)])
def test_top16_gather_and_microbatch_match_scalar_reference(micro_batch, forward_count):
    teacher = MockTeacher()
    plans = list(scoring.plan_rollout(make_rollout(), adapters(), 64)[1])
    results = scoring.score_teacher_states(
        teacher, plans, device="cpu", max_input_tokens=64, micro_batch_size=micro_batch
    )
    assert len(teacher.calls) == forward_count
    for plan, result in zip(plans, results, strict=True):
        assert plan.student_ids == result.student_ids and result.failures == (None,) * 16
        logits = torch.arange(72).float() / 10 + plan.prefix[-1] * torch.arange(72).float() / 100
        expected = [float(logits[i]) - math.log(sum(math.exp(value) for value in logits.tolist())) for i in range(16)]
        assert result.scores == pytest.approx(expected, abs=2e-6)
    if micro_batch == 2:
        assert teacher.calls[0][1].tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
        assert teacher.calls[0][2].tolist() == [[0, 1, 2, 0], [0, 1, 2, 3]]


def mock_route(pair, chunk):
    return tuple(
        [
            tuple(
                (None, error) if error else (-5 + (shift if pair == 1 else 4 * shift), None) for error in plan.failures
            )
            for plan in chunk
        ]
        for shift in (0, 1)
    )


def test_router_pre_post_share_exact_plan_and_rank_failures_reject():
    calls = []
    plan = list(scoring.plan_rollout(make_rollout(), adapters(), 64)[1])[:1]

    def group(side):
        def rpc(chunk, **kwargs):
            calls.append((side, chunk))
            rows = scoring.score_teacher_states(
                MockTeacher(),
                chunk,
                device="cpu",
                max_input_tokens=64,
                micro_batch_size=1,
            )
            unlucky = replace(rows[0], scores=(None, *rows[0].scores[1:]), failures=("NAN", *(None,) * 15))
            return [(0, side, rows), (1, side, (unlucky,) if side == "post" else rows)]

        return SimpleNamespace(score_direct_opd_states=rpc)

    scorer = scoring.RayStateScorer(
        {(1, side): scoring.TeacherRoute(side, (0, 1), group(side)) for side in ("pre", "post")},
        timeout=20,
        max_input_tokens=64,
        micro_batch_size=1,
        stop_group=lambda: None,
        get_results=lambda refs, timeout: refs,
    )
    pre, post = scorer(1, plan)
    assert calls == [("pre", plan), ("post", plan)]
    assert pre[0][0][1] is None
    assert post[0][0] == (None, "RANK_1:NAN")


@pytest.mark.parametrize(("arm", "pairs", "expected"), [("E1", (1,), 1.0), ("E2", (2,), 4.0), ("E3", (1, 2), 2.5)])
def test_arm_shift_ensemble_dense_reward_and_unchanged_jsd_diagnostics(arm, pairs, expected):
    config = pilot.read_config(root.parents[0] / "scripts/direct_opd_pilot.example.json", arm=arm)
    rollout = make_rollout()
    assert tuple(map(int, config["pairs"])) == pairs
    active = {pair: adapters()[pair] for pair in pairs}
    report = scoring.score_rollout(rollout, active, mock_route, config)
    reward = scoring.prepare_dense_reward(report, rollout, pairs)
    assert not reward["rm_scores"].requires_grad
    assert reward["rm_scores"].shape == (1, 3, 16)
    torch.testing.assert_close(reward["rm_scores"][0, :2], rollout.student_q[0, :2] * expected)
    assert torch.count_nonzero(reward["rm_scores"][0, 2]) == 0
    routes = {(pair, side): SimpleNamespace(revision=f"{pair}-{side}") for pair in pairs for side in ("pre", "post")}
    manifest, shards = training.prepare_update(report, routes, 1, ("0", "1"))
    update.validate_shards(manifest, shards)
    local_metrics = training.training_research_metrics(report, rollout, reward, tau=0.1, epsilon=1e-8, max_states=1)
    assert local_metrics["research/valid_candidates"] == 32
    for pair in pairs:
        assert local_metrics[f"research/pair{pair}/8"] == pytest.approx({1: 1.0, 2: 4.0}[pair])
    assert local_metrics["research/state_reward/35"] == pytest.approx(expected)
    # JSD consumes diagnostics only. It changes neither reward, mask nor the Student weights.
    if pairs == (1, 2):
        assert local_metrics["research/ensemble/weighted_reward_state_mean"] == pytest.approx(expected)
        assert local_metrics["research/periodic/sampled_states"] == 1
        assert local_metrics["research/periodic/43/mean/state_mean"] == pytest.approx(2.25)
        mask = rollout.response_mask.clone()
        result = pilot.diagnostic_summary(
            list(pilot.scoring_records(report, rollout, ["p"])),
            prompts=1,
            responses=1,
            tau=0.1,
            epsilon=1e-8,
        )
        assert "jsd.cross_pre" in result["summaries"]
        torch.testing.assert_close(
            scoring.prepare_dense_reward(report, rollout, pairs)["rm_scores"], reward["rm_scores"]
        )
        torch.testing.assert_close(rollout.response_mask, mask)
    with pytest.raises(ValueError, match="original ordered"):
        scoring.prepare_dense_reward(dict(reversed(list(report.items()))), rollout, pairs)


def test_invalid_candidate_aborts_before_optimizer_and_preserves_original_failed_coordinates(tmp_path, monkeypatch):
    runtime = training.DenseTraining(
        SimpleNamespace(config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=tmp_path))),
        {"max_input_tokens": 64, "rpc_batch_size": 8},
        {},
    )
    stop = []
    runtime.stop_workers = lambda: stop.append(True)
    rollout = make_rollout(missing_candidate=True)
    monkeypatch.setattr(training, "frozen_from_batch", lambda batch: rollout)
    monkeypatch.setattr(training, "configured_scorer", lambda *args: mock_route)
    with pytest.raises(update.UpdateRejected, match="PAD_CANDIDATE"):
        runtime.score(None, adapters(), {}, 1)
    assert runtime.preparation is None and runtime.committed_step == 0 and stop == [True]
    rows = [json.loads(line) for line in next(tmp_path.glob("failed_step_1_*.jsonl")).read_text().splitlines()]
    failed = next(row for row in rows if row["kind"] == "candidate")
    assert failed["coordinate"] == [0, 1, 15, 43]
    assert failed["q"] == pytest.approx(rollout.student_q[0, 1, 15].item())
    assert failed["pairs"]["1"]["failure"] == "PAD_CANDIDATE"
    assert len(rows[0]["student_top_k_ids"][1]) == 16


def test_tokenizer_audit_verifies_domain_mapping_and_five_artifacts(tmp_path, monkeypatch):
    config = pilot.read_config(root.parents[0] / "scripts/direct_opd_pilot.example.json", arm="E3")
    domain = tmp_path / "domain.jsonl"
    domain.write_text(
        json.dumps(
            {
                "candidate_ids": list(range(16)),
                "history_ids": [],
                "messages": [{"role": "user", "content": "math"}],
            }
        )
    )
    monkeypatch.setattr(audit, "source_identity", lambda: "source")
    monkeypatch.setattr(
        audit, "snapshot_identity", lambda section: {"revision": section["revision"], "weights": "mock"}
    )
    monkeypatch.setattr(audit, "load_adapters", lambda config, **kwargs: adapters(bad_pair2=True))
    record = audit.create_tokenizer_audit(config, domain, "mock-v1")
    assert set(record["artifacts"]) == audit.ARTIFACTS
    assert record["domain_coverage"]["1"]["complete_states"] == 1
    assert record["domain_coverage"]["joint"]["mapped_candidates"] == 15
    manifest = tmp_path / "audit.json"
    manifest.write_text(json.dumps(record), encoding="utf-8")
    config["tokenizer_audit"] = {
        "manifest": str(manifest),
        "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "audit_domain": str(domain),
    }
    assert set(audit.verify_tokenizer_audit(config)) == {1, 2}
    domain.write_text("{}")
    with pytest.raises(ValueError, match="audit data identity"):
        audit.verify_tokenizer_audit(config)


@pytest.mark.parametrize("rpc_fails", [False, True])
def test_pilot_writes_original_sample_and_research_report(tmp_path, monkeypatch, rpc_fails):
    dataset = tmp_path / "pilot.parquet"
    dataset.write_bytes(b"mock dataset")
    admission = importlib.import_module(f"{package.__name__}.direct_opd_admission")
    monkeypatch.setattr(admission, "source_identity", lambda: "locked")
    stops = []
    if rpc_fails:

        def scorer_for_probe(*args):
            def reply(chunk, *, pair, revision, **kwargs):
                if revision == "2-post":
                    raise TimeoutError("injected fourth Teacher failure")
                scores = scoring.score_teacher_states(
                    MockTeacher(),
                    chunk,
                    device="cpu",
                    max_input_tokens=64,
                    micro_batch_size=1,
                )
                return [(0, revision, scores)]

            return scoring.RayStateScorer(
                {
                    (pair, side): scoring.TeacherRoute(
                        f"{pair}-{side}",
                        (0,),
                        SimpleNamespace(score_direct_opd_states=reply),
                    )
                    for pair in (1, 2)
                    for side in ("pre", "post")
                },
                timeout=5,
                max_input_tokens=64,
                micro_batch_size=1,
                stop_group=lambda: stops.append(True),
                get_results=lambda refs, timeout: refs,
            )

        monkeypatch.setattr(pilot, "configured_scorer", scorer_for_probe)
    else:
        monkeypatch.setattr(pilot, "configured_scorer", lambda *args: mock_route)
    rollout = make_rollout()
    batch = SimpleNamespace(
        batch={
            "student_top_k_ids": rollout.topk_ids,
            "student_top_k_log_probs": rollout.student_log_probs,
            "prompts": torch.tensor([[0, 42, 11]]),
            "attention_mask": torch.tensor([[0, 1, 1, 1, 1, 0]]),
            "responses": rollout.responses,
            "response_mask": rollout.response_mask,
        },
        non_tensor_batch={
            "raw_prompt": rollout.messages,
            "data_source": ["fixed"],
            "dense_sample_index": [0],
            "dense_request_seed": [985],
            "dense_request_sampling": ['{"n":1,"temperature":0.7}'],
            "generation_finish_reason": ["stop"],
            "generated_token_count": [2],
        },
        meta_info={"direct_opd_eos_token_ids": [40]},
    )
    output = tmp_path / "pilot.jsonl"
    config = {
        "dataset": str(dataset),
        "output": str(output),
        "student": {"revision": "r"},
        "prompts": 1,
        "responses": 1,
        "tau": 0.1,
        "epsilon": 1e-8,
        "pilot_seed": 18,
        "max_input_tokens": 64,
        "teacher_micro_batch_size": 1,
        "rpc_batch_size": 8,
        "tokenizer_audit": {"sha256": "approved-audit"},
    }
    load_receipts = {"student": [[0, "snapshot", "tokenizer", "config"]]}
    if rpc_fails:
        with pytest.raises(scoring.TeacherRPCError, match="Pair 2 post"):
            pilot.run_pilot_batch(batch, config, adapters(), {}, stop_group=lambda: None, load_receipts=load_receipts)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        candidates = [row for row in rows if row["kind"] == "candidate"]
        assert len(candidates) == 32 and stops == [True]
        for row in candidates:
            assert row["pairs"]["1"]["supported"] and row["shift"] is None
            assert row["pairs"]["2"]["pre"] is not None and row["pairs"]["2"]["post"] is None
            assert row["pairs"]["2"]["post_failure"] == "TEACHER_RPC_TIMEOUT"
        assert rows[-2] == {
            "kind": "teacher_rpc_failure",
            "pair": 2,
            "side": "post",
            "states": [[0, 0], [0, 1]],
            "code": "TEACHER_RPC_TIMEOUT",
        }
        assert rows[-1]["status"] == "failed"
        assert not any(row["kind"] == "summary" for row in rows)
        return
    pilot.run_pilot_batch(batch, config, adapters(), {}, stop_group=lambda: None, load_receipts=load_receipts)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["source_sha256"] == "locked" and rows[0]["tokenizer_audit_sha256"] == "approved-audit"
    assert rows[0]["generation_settings"] == {"n": 1, "temperature": 0.7}
    assert rows[0]["load_receipts"] == load_receipts
    assert rows[1]["request_seed"] == 985 and rows[1]["response_ids"] == [8, 40]
    assert rows[1]["prompt_token_ids"] == [42, 11]
    assert sum(row["kind"] == "candidate" for row in rows) == 32
    assert rows[-2]["summary"]["coverage"]["joint"]["complete_prompts"] == 1
    assert "11" in rows[-2]["summary"]["summaries"]
    assert rows[-2]["summary"]["research"]["11"] == "PENDING_DEFINITION"
    assert len(rows[-2]["summary"]["research"]) == 43
    assert rows[-1] == {"kind": "terminal", "status": "complete"}
    with pytest.raises(FileExistsError):
        pilot.run_pilot_batch(batch, config, adapters(), {}, stop_group=lambda: None, load_receipts=load_receipts)


def test_pair_loader_rejects_pre_post_template_mismatch(monkeypatch):
    config = pilot.read_config(root.parents[0] / "scripts/direct_opd_pilot.example.json", arm="E1")
    paths = {Path(config["student"]["tokenizer"]).name: vocabulary()}
    for side in ("pre", "post"):
        paths[config["pairs"]["1"][side]["revision"]] = vocabulary(10)
    post = config["pairs"]["1"]["post"]["revision"]
    admission = importlib.import_module(f"{package.__name__}.direct_opd_admission")
    monkeypatch.setattr(admission, "verify_tokenizer_binding", lambda section: None)
    monkeypatch.setattr(mapping, "_artifacts", lambda section, controls: paths[section["revision"]])

    def load(path, **kwargs):
        revision = Path(path).name
        return SimpleNamespace(
            is_fast=True,
            chat_template="post template" if revision == post else "template",
            backend_tokenizer=SimpleNamespace(to_str=lambda: "{}"),
            special_tokens_map={},
            get_vocab=lambda: {piece: index for index, piece in paths[revision].pieces.items()},
        )

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load))
    )
    with pytest.raises(ValueError, match="Pre/Post tokenizer, template"):
        mapping.load_adapters(config)


@pytest.mark.parametrize(
    ("event", "token_id", "piece"),
    [
        ("EOT", 0, "plain"),
        ("MESSAGE_END", 40, "<|im_end|>"),
        ("END_OF_TURN", 41, "<untyped-added-token>"),
        ("EOT", 42, "<|end_of_turn|>"),
    ],
)
def test_turn_control_registry_cannot_relabel_ordinary_or_eos_or_another_turn_role(event, token_id, piece):
    backend = {
        "model": {"type": "BPE", "vocab": {"plain": 0}},
        "added_tokens": [
            {"id": 40, "content": "<|im_end|>"},
            {"id": 41, "content": "<untyped-added-token>"},
            {"id": 42, "content": "<|end_of_turn|>"},
            {"id": 43, "content": "<|EOT|>"},
        ],
        "decoder": {"type": "ByteLevel"},
    }
    props = {
        "meta": {"eos_token": "<|im_end|>", "end_of_turn_token": "<|end_of_turn|>"},
        "model": {"vocab_size": 50},
        "generation": {"eos_token_id": 40},
    }
    with pytest.raises(ValueError, match="turn terminator|control binding"):
        mapping.Vocabulary.from_artifacts(
            backend,
            **props,
            bindings=[dict(event=event, token_id=token_id, piece=piece, evidence="fixture")],
        )
    allowed = mapping.Vocabulary.from_artifacts(
        backend,
        **props,
        bindings=[dict(event="EOT", token_id=43, piece="<|EOT|>", evidence="fixture")],
    )
    assert allowed.event(43) == "EOT"


@pytest.mark.parametrize(
    ("event", "piece", "meta"),
    [
        ("THINK_START", "<think>", {}),
        ("EOS", "ordinary", {"eos_token": "ordinary"}),
        ("PAD", "ordinary", {"pad_token": "ordinary"}),
    ],
)
def test_control_event_cannot_bind_plain_bpe_even_with_matching_spelling_or_role(event, piece, meta):
    backend = {"model": {"type": "BPE", "vocab": {piece: 0}}, "added_tokens": [], "decoder": {"type": "ByteLevel"}}
    with pytest.raises(ValueError, match="control binding"):
        mapping.Vocabulary.from_artifacts(
            backend,
            meta=meta,
            model={"vocab_size": 32},
            generation={},
            bindings=[{"event": event, "piece": piece, "token_id": 0, "evidence": "fixture"}],
        )


def test_reply_from_one_rank_is_retained_when_later_rank_faults(monkeypatch, tmp_path):
    rollout = make_rollout()
    adapter_map = adapters()
    replies = {}

    def send(chunk, *, pair, revision, **kwargs):
        scores = scoring.score_teacher_states(
            MockTeacher(),
            chunk,
            device="cpu",
            max_input_tokens=64,
            micro_batch_size=2,
        )
        for rank in range(2):
            replies[revision, rank] = rank, revision, scores
        return [(revision, rank) for rank in range(2)]

    def get(ref, *, timeout):
        if ref == ("2-post", 1):
            raise RuntimeError("Rank 1 disconnected")
        return replies[ref]

    fake_ray = SimpleNamespace(wait=lambda refs, **kwargs: (refs[:1], refs[1:]), get=get)
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    routes = {
        (pair, side): scoring.TeacherRoute(f"{pair}-{side}", (0, 1), SimpleNamespace(score_direct_opd_states=send))
        for pair in (1, 2)
        for side in ("pre", "post")
    }
    stops = []
    scorer = scoring.RayStateScorer(
        routes, timeout=4, max_input_tokens=64, micro_batch_size=2, stop_group=lambda: stops.append(True)
    )
    report = {}
    with pytest.raises(scoring.TeacherRPCError, match="Pair 2 post") as failure:
        scoring.score_rollout(
            rollout, adapter_map, scorer, {"max_input_tokens": 64, "rpc_batch_size": 8}, report=report
        )
    assert stops == [True]
    assert set(failure.value.rank_replies) == {0}
    assert all(scores[2]["post"] is None for scores in report.values())
    with pytest.raises(ValueError, match="Incomplete Dense"):
        scoring.prepare_dense_reward(report, rollout, (1, 2))
    pilot.write_failed_batch(tmp_path, 1, rollout, report, failure.value, required_pairs={1, 2})
    rows = [json.loads(line) for line in next(tmp_path.glob("failed_step_1_*.jsonl")).read_text().splitlines()]
    partial = [row for row in rows if row["kind"] == "teacher_rank_partial"]
    assert len(partial) == 2
    assert all(
        row["pair"] == 2 and row["side"] == "post" and row["rank"] == 0 and len(row["scores"]) == 16 for row in partial
    )
    assert rows[-1]["status"] == "failed"


def test_teacher_causal_prefix_single_and_varlen_batch_scores_agree():
    class TinyCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []
            generator = torch.Generator().manual_seed(123)
            self.register_buffer("table", torch.randn(41, 8, generator=generator))
            self.register_buffer("head", torch.randn(8, 41, generator=generator))

        def forward(self, *, input_ids, attention_mask, position_ids, use_cache):
            assert use_cache is False
            self.calls.append((input_ids.clone(), attention_mask.clone(), position_ids.clone()))
            hidden = self.table[input_ids] + position_ids.unsqueeze(-1) / 11
            weights = (hidden @ hidden.transpose(-1, -2)) / math.sqrt(hidden.shape[-1])
            allowed = torch.ones_like(weights, dtype=torch.bool).tril() & attention_mask[:, None, :].bool()
            fused = weights.masked_fill(~allowed, float("-inf")).softmax(-1) @ hidden
            return SimpleNamespace(logits=fused @ self.head)

    prefixes = [(1, 2, 3, 4), (5,), (6, 0, 7)]
    # Every model input is a prefix. Candidate 40 is tested only in the output gather.
    plans = [
        scoring.StatePlan(1, i, 0, prefix, f"hash-{i}", tuple(range(16)), tuple(range(25, 41)), (None,) * 16)
        for i, prefix in enumerate(prefixes)
    ]
    model = TinyCausalLM().eval()
    batched = scoring.score_teacher_states(model, plans, device="cpu", max_input_tokens=4, micro_batch_size=3)
    assert len(model.calls) == 1
    inputs, mask, positions = model.calls[0]
    assert inputs.tolist() == [[1, 2, 3, 4], [5, 0, 0, 0], [6, 0, 7, 0]]
    assert mask.tolist() == [[1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0]]
    assert positions.tolist() == [[0, 1, 2, 3], [0, 0, 0, 0], [0, 1, 2, 0]]
    single = scoring.score_teacher_states(model, plans, device="cpu", max_input_tokens=4, micro_batch_size=1)
    assert len(model.calls) == 4
    for index, (left, right) in enumerate(zip(batched, single, strict=True)):
        assert left.prefix_hash == right.prefix_hash and left.failures == right.failures == (None,) * 16
        torch.testing.assert_close(torch.tensor(left.scores), torch.tensor(right.scores), atol=2e-6, rtol=1e-6)
        assert model.calls[index + 1][0].tolist() == [list(prefixes[index])]
    wrong = replace(plans[0], teacher_ids=(41, *plans[0].teacher_ids[1:]))
    (invalid,) = scoring.score_teacher_states(model, [wrong], device="cpu", max_input_tokens=4, micro_batch_size=1)
    assert invalid.scores[0] is None and invalid.failures[0] == "TEACHER_ID_OUT_OF_RANGE"
    with pytest.raises(ValueError, match="micro_batch_size"):
        scoring.score_teacher_states(model, plans, device="cpu", max_input_tokens=4, micro_batch_size=0)
    with pytest.raises(ValueError, match="prefix length"):
        scoring.score_teacher_states(model, plans, device="cpu", max_input_tokens=3, micro_batch_size=2)


def test_explicit_turn_role_cannot_be_overridden_by_alias_spelling():
    backend = {
        "model": {"type": "BPE", "vocab": {"word": 0}},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [{"id": 40, "content": "<|EOT|>"}, {"id": 41, "content": "<turn>"}],
    }
    with pytest.raises(ValueError, match="turn terminator"):
        mapping.Vocabulary.from_artifacts(
            backend,
            meta={"eot_token": "<turn>"},
            model={"vocab_size": 50},
            generation={},
            bindings=[{"event": "EOT", "token_id": 40, "piece": "<|EOT|>", "evidence": "fixture"}],
        )


def test_conflicting_tokenizer_files_cannot_supply_an_eos_role(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text('{"eos_token":"<end>"}')
    (tmp_path / "special_tokens_map.json").write_text('{"eos_token":"<other>"}')
    with pytest.raises(ValueError, match="Conflicting tokenizer artifact role"):
        mapping._artifacts({"model": str(tmp_path), "tokenizer": str(tmp_path)}, [])
