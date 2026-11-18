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
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

package = ModuleType("_direct_opd_handoff")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "verl" / "workers" / "reward_model")]
sys.modules[package.__name__] = package
metrics = importlib.import_module(f"{package.__name__}.direct_opd_metrics")
pilot = importlib.import_module(f"{package.__name__}.direct_opd_pilot")
preflight = importlib.import_module(f"{package.__name__}.direct_opd_preflight")
training = importlib.import_module(f"{package.__name__}.direct_opd_training")
scoring = importlib.import_module(f"{package.__name__}.direct_opd_scoring")
update = importlib.import_module(f"{package.__name__}.direct_opd_update")
admission = importlib.import_module(f"{package.__name__}.direct_opd_admission")
metric_report = importlib.import_module(f"{package.__name__}.direct_opd_metric_report")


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


def test_geometry_and_l2_attenuation_without_candidate_conflict():
    result = metrics.state_metrics([1, 0], [0, 1], [0.5, 0.5], tau=0, epsilon=1e-9)
    assert result[10] == 0
    assert result[13] == pytest.approx(2**0.5)
    assert result[27] == 1
    assert result[28] == pytest.approx(2**-0.5)
    assert result[30]["l1"] == 0
    assert result[30]["l2"] == pytest.approx(1 - 2**-0.5)
    assert result[43] == 0.25


def test_jsd_requires_complete_distinct_tokens_and_valid_probability():
    a, b = [1, 2], [8, 7]
    score = metrics.distribution_jsd([0.2, 0.4], [0.4, 0.2], (a, b), complete=True, tolerance=1e-8)
    assert score == pytest.approx(0.2 * __import__("math").log(2 / 3) + 0.4 * __import__("math").log(4 / 3))
    for p, paths, complete in (
        ([0.2, 0.4], (a, [8, 8]), True),
        ([0.9, 0.2], (a, b), True),
        ([0.2, 0.4], (a, b), False),
    ):
        assert metrics.distribution_jsd(p, [0.4, 0.2], paths, complete=complete, tolerance=1e-8) is None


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


def test_diagnostic_keeps_partial_rows_and_distinguishes_mapping():
    rows = [
        dict(
            prompt="p1",
            coordinate=(0, 0, i, i),
            q=1 / 16,
            pairs={
                p: dict(
                    supported=i < 15,
                    teacher_id=i if i < 15 else None,
                    pre_failure=None,
                    post_failure=None,
                    failure=None,
                    shift=1.0,
                    pre=-4.0,
                    post=-3.0,
                )
                for p in (1, 2)
            },
        )
        for i in range(16)
    ]
    result = pilot.diagnostic_summary(rows, prompts=1, responses=1, tau=0.1, epsilon=1e-8)
    joint = result["coverage"]["joint"]
    assert joint["complete_prompts"] == 0
    assert joint["alignment"]["mapping"]["dataset"]["mean"] == 15 / 16
    assert joint["alignment"]["scoring"]["dataset"]["mean"] == 15 / 16
    assert joint["alignment"]["unsupported_mass"]["dataset"]["mean"] == 1 / 16
    assert result["research"][9] == "PENDING_DEFINITION"
    assert result["research"][43] == "NO_INPUT_OR_NA"
    assert len(result["research"]) == 43
    assert "NaN" not in json.dumps(result, allow_nan=False)


def test_preflight_reports_missing_assets_before_attempting_models(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    config = pilot.read_config(repo / "scripts" / "direct_opd_pilot.example.json", arm="E3")
    config["dataset"] = str(tmp_path / "nonexistent.parquet")
    for section in [
        config["student"],
        *(section[role] for section in config["pairs"].values() for role in ("pre", "post")),
    ]:
        section["model"] = section["tokenizer"] = str(tmp_path / section["revision"])
    monkeypatch.setattr(
        preflight, "verify_tokenizer_audit", lambda _: pytest.fail("missing paths must fail before loads")
    )
    errors = preflight.preflight(config)
    assert sum("Local weight files missing" in error for error in errors) == 5
    assert any("dataset missing" in error for error in errors)
    assert any("diagnostic tau" in error for error in errors)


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
    domain = tmp_path / "pilot.jsonl"
    identity = admission.snapshot_identity(model)
    approval, domain_rows = pilot_domain_records(identity=identity)
    write_jsonl(domain, domain_rows)
    domain_sha = hashlib.sha256(domain.read_bytes()).hexdigest()
    config = {
        "student": model,
        "pairs": {"1": {"pre": model, "post": model}},
        "registered_pairs": {pair: {"pre": model, "post": model} for pair in ("1", "2")},
        "pilot_seed": 7,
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
    evidence = {}
    for kind in ("fixed_domain_coverage", "numerical_parity", "resources", "pairing"):
        path = tmp_path / f"{kind}.json"
        sha = write(
            path,
            dict(
                passed=True,
                fixed_domain_sha256=domain_sha,
                arm="E1",
                contract="student-vocabulary-v1",
                tokenizer_audit_sha256="pinned-audit",
                expected_candidates=3200,
                **(
                    {
                        "dataset_sha256": dataset_sha,
                        "training_settings": settings,
                        "budget": budget,
                        "training_domain_sha256": "paired-domain",
                        "evaluation_manifest_sha256": "e" * 64,
                    }
                    if kind == "pairing"
                    else {}
                ),
                **(
                    {
                        "source_sha256": approval["source_sha256"],
                        "pilot_run": approval["pilot_run"],
                        "training_settings": settings,
                        "measurements": (
                            {f"pair_1_{side}": {"compared_candidates": 16, "max_abs_error": 1e-5, "atol": 1e-4}
                             for side in ("pre", "post")}
                            if kind == "numerical_parity"
                            else {"peak_gpu_bytes": 100, "gpu_budget_bytes": 110}
                        ),
                    }
                    if kind in ("numerical_parity", "resources")
                    else {}
                ),
                complete_candidates=3200,
            ),
        )
        evidence[kind] = {"path": path.name, "sha256": sha}
    monkeypatch.setattr(admission, "source_identity", lambda: "test-code")
    manifest = dict(
        schema=4,
        pilot_run=approval["pilot_run"],
        evaluation_manifest_sha256="e" * 64,
        training_domain_sha256="paired-domain",
        pilot_dataset_sha256=approval["pilot_dataset_sha256"],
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
        fixed_domain=dict(path=domain.name, sha256=domain_sha),
        source_sha256="test-code",
        evidence=evidence,
        artifacts=approval["artifacts"],
    )
    manifest_path = tmp_path / "acceptance.json"
    config["admission"] = dict(manifest=str(manifest_path), sha256=write(manifest_path, manifest))
    assert admission.verify_training_admission(config, "E1", **params)["max_effective_student_tokens"] == 999
    with pytest.raises(ValueError, match="does not approve"):
        admission.verify_training_admission(config, "E1", **params, resolved_settings={"actor": {"entropy_coeff": 1}})
    manifest["training_settings"] = {"data": {"train_prompt_offset": 7}}
    config["admission"]["sha256"] = write(manifest_path, manifest)
    with pytest.raises(ValueError, match="evidence is not bound"):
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


def test_rank_payload_hash_binds_candidate_order_mask_and_reward():
    base = {
        name: torch.tensor([[1, 2], [3, 4]]) for name in (*update.SCORED_PAYLOAD_FIELDS, "advantages", "ref_log_prob")
    }
    original = update.dense_payload_digest(base)
    for field in (*update.SCORED_PAYLOAD_FIELDS, "advantages", "ref_log_prob"):
        changed = {**base, field: base[field].flip(0)}
        assert update.dense_payload_digest(changed) != original


@pytest.mark.parametrize("pilot_only", [False, True])
def test_loader_only_reads_the_data_needed_by_eval_or_pilot(pilot_only):
    path = Path(__file__).resolve().parents[1] / "verl" / "trainer" / "ppo" / "ray_trainer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RayPPOTrainer")
    function = next(
        node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == "_create_dataloader"
    )
    function.body = [node for node in function.body if not isinstance(node, ast.ImportFrom)]
    created = []

    def create_rl_dataset(files, *_args, **kwargs):
        created.append(files)
        assert files == (["pilot.parquet"] if pilot_only else ["evaluation.parquet"])
        assert kwargs.get("is_train", True) is pilot_only
        return [1]

    namespace = {
        "Optional": __import__("typing").Optional,
        "Sampler": object,
        "create_rl_dataset": create_rl_dataset,
        "StatefulDataLoader": lambda dataset, **_kwargs: dataset,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)

    class Config(dict):
        __getattr__ = dict.__getitem__

    instance = SimpleNamespace(
        config=SimpleNamespace(
            trainer=Config(val_only=not pilot_only, total_epochs=1, total_training_steps=1),
            actor_rollout_ref=SimpleNamespace(actor={}, critic={}),
            critic=Config(),
            data=Config(
                train_files=["pilot.parquet" if pilot_only else "missing.parquet"],
                val_files=["unreadable.parquet" if pilot_only else "evaluation.parquet"],
                val_batch_size=None,
                train_batch_size=1,
                dataloader_num_workers=0,
            ),
        ),
        direct_opd_pilot={} if pilot_only else None,
        direct_opd_training=None,
        tokenizer=None,
        processor=None,
    )
    if pilot_only:
        instance.config = Config(**vars(instance.config))
    namespace["_create_dataloader"](instance, None, None, object(), object() if pilot_only else None)
    if pilot_only:
        assert created == [["pilot.parquet"]] and instance.val_dataloader is None
    else:
        assert created == [["evaluation.parquet"]] and instance.train_dataloader is None
        assert instance.total_training_steps == 0


def test_missing_state_is_visible_in_mechanism_denominator():
    rows = []
    for state in (0, 1):
        for rank in range(16):
            rows.append(
                {
                    "prompt": "p",
                    "coordinate": [0, state, rank, rank],
                    "q": 1 / 16,
                    "pairs": {
                        p: {
                            "teacher_id": rank,
                            "pre_failure": None,
                            "post_failure": None,
                            "failure": None,
                            "supported": state == 0,
                            "pre": -10.0,
                            "post": -9.0,
                            "shift": 1.0,
                        }
                        for p in (1, 2)
                    },
                }
            )
    summary = pilot.diagnostic_summary(rows, prompts=1, responses=1, tau=0.1, epsilon=1e-8)
    result = summary["summaries"]["1.pair1"]["response"]["p"]["0"]
    assert result["valid"] == 1 and result["total"] == 2 and result["na_ratio"] == 0.5
    assert summary["coverage"]["joint"]["alignment"]["mapping"]["dataset"]["mean"] == 1
    assert summary["coverage"]["joint"]["alignment"]["scoring"]["dataset"]["mean"] == 0.5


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


def pilot_domain_records(*, varied_lengths=False, identity=None):
    approval = {
        "contract": "student-vocabulary-v1",
        "source_sha256": "test-code",
        "tokenizer_audit_sha256": "pinned-audit",
        "max_input_tokens": 512,
        "teacher_micro_batch_size": 1,
        "pilot_dataset_sha256": "pinned-pilot-data",
    }
    roles = ("student", "pair_1_pre", "pair_1_post", "pair_2_pre", "pair_2_post")
    identity = {"snapshot_sha256": "pinned-model"} if identity is None else identity
    sampling = {"n": 1, "temperature": 0.7, "max_tokens": 512}
    approval["artifacts"] = dict.fromkeys(roles, identity)
    approval["pilot_run"] = {
        "seed": 7, "generation_settings": sampling, "rank_counts": dict.fromkeys(roles, 1), "eos_token_ids": [42, 43],
    }
    rows = [{
        "kind": "run", "seed": 7, "eos_token_ids": [42, 43], **approval,
        "generation_settings": dict(sampling),
        "load_receipts": {role: [[0, identity["snapshot_sha256"], "tokenizer", "config"]] for role in roles},
    }]
    candidates = []
    for b in range(200):
        messages = [{"role": "user", "content": f"Question {b // 4}"}]
        key = metrics.stable_prompt_key("math", messages)
        generated = [7, 8, 43, 99] if varied_lengths and b == 0 else [7]
        valid = generated[:-1] if len(generated) > 1 else generated
        rows.append(
            {
                "kind": "student_response",
                "batch_row": b,
                "sample_index": b,
                "request_seed": 7 + b,
                "data_source": "math",
                "messages": messages,
                "prompt": key,
                "response_ids": valid,
                "generated_token_count": len(generated),
                "generated_token_ids": generated,
                "student_top_k_ids": [list(range(16)) for _ in valid],
                "student_top_k_log_probs": [[-4.0] * 16 for _ in valid],
            }
        )
        for t, j in ((t, j) for t in range(len(valid)) for j in range(16)):
            candidates.append(
                {
                    "kind": "candidate",
                    "prompt": key,
                    "coordinate": [b, t, j, j],
                    "student_log_prob": -4.0,
                    "q": 1 / 16,
                    "pairs": {
                        str(pair): {
                            "supported": True,
                            "teacher_id": j,
                            "prefix_hash": "p",
                            "pre": -4.0,
                            "post": -3.0,
                            "shift": 1.0,
                        }
                        for pair in (1, 2)
                    },
                }
            )
    coverage = {
        "planned_prompts": 50,
        "planned_responses": 200,
        "complete_prompts": 50,
        "complete_responses": 200,
        "expected_candidates": len(candidates),
        "complete_candidates": len(candidates),
        "observed_states": len(candidates) // 16,
        "complete_states": len(candidates) // 16,
    }
    rows.extend(candidates)
    rows.append({"kind": "summary", "summary": {"coverage": {scope: dict(coverage) for scope in ("1", "2", "joint")}}})
    rows.append({"kind": "terminal", "status": "complete"})
    return approval, rows


def write_jsonl(path, rows):
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")


@pytest.mark.parametrize(
    "defect",
    [
        "summary_only",
        "missing",
        "duplicate",
        "reordered",
        "not_finite",
        "missing_side",
        "wrong_shift",
        "wrong_prefix",
        "duplicate_teacher_id",
        "wrong_seed",
        "wrong_data",
        "summary_mismatch",
        "failed_terminal",
    ],
)
def test_pilot_admission_reads_original_ordered_records(tmp_path, defect):
    approval, rows = pilot_domain_records()
    first = 201
    if defect == "summary_only":
        rows = [rows[0], *rows[-2:]]
    elif defect == "missing":
        rows.pop(first)
    elif defect == "duplicate":
        rows.insert(first + 1, rows[first])
    elif defect == "reordered":
        rows[first], rows[first + 1] = rows[first + 1], rows[first]
    elif defect == "not_finite":
        rows[first]["pairs"]["2"]["post"] = float("inf")
    elif defect == "missing_side":
        rows[first]["pairs"]["2"].pop("post")
    elif defect == "wrong_shift":
        rows[first]["pairs"]["2"]["shift"] = 0.8
    elif defect == "wrong_prefix":
        rows[first + 1]["pairs"]["2"]["prefix_hash"] = "other state"
    elif defect == "duplicate_teacher_id":
        rows[first + 1]["pairs"]["2"]["teacher_id"] = 0
    elif defect == "wrong_seed":
        rows[1]["request_seed"] += 1
    elif defect == "wrong_data":
        rows[0]["pilot_dataset_sha256"] = "different"
    elif defect == "summary_mismatch":
        rows[-2]["summary"]["coverage"]["joint"]["complete_states"] = 201
    else:
        rows[-1]["status"] = "failed"
    path = tmp_path / "pilot.jsonl"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="Pilot"):
        admission._pilot_coverage(path, "E3", approval)


def test_pilot_admits_single_pair_with_other_pair_unsupported(tmp_path):
    approval, rows = pilot_domain_records()
    rows[201]["pairs"]["2"]["supported"] = False
    path = tmp_path / "pilot.jsonl"
    write_jsonl(path, rows)
    assert admission._pilot_coverage(path, "E1", approval)["complete_candidates"] == 3200
    with pytest.raises(ValueError, match="Pair 2"):
        admission._pilot_coverage(path, "E3", approval)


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


@pytest.mark.parametrize("defect", ["request_seed", "sampling", "eos", "missing_model", "wrong_snapshot", "wrong_rank"])
def test_fixed_domain_rejects_invalid_observed_runtime_evidence(tmp_path, defect):
    approval, rows = pilot_domain_records()
    target = rows[0]["load_receipts"]
    if defect == "request_seed":
        rows[1]["request_seed"] = 17
    elif defect == "sampling":
        rows[0]["generation_settings"]["temperature"] = 1.0
    elif defect == "eos":
        rows[0]["eos_token_ids"] = [99]
    elif defect == "missing_model":
        del target["pair_2_post"]
    elif defect == "wrong_snapshot":
        target["pair_2_post"][0][1] = "wrong-hash"
    else:
        target["pair_2_post"][0][0] = 1
    path = tmp_path / "pilot.jsonl"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="Pilot response|Pilot runtime evidence|snapshot receipts|valid rollout EOS"):
        admission._pilot_coverage(path, "E1", approval)


@pytest.mark.parametrize("kind", ["numerical_parity", "resources"])
def test_operational_evidence_is_bound_and_measured(kind):
    record = {"pilot_run": {"seed": 7}, "source_sha256": "head", "training_settings": {"trainer": {"save_freq": 8}}}
    good = (
        {"peak_gpu_bytes": 200, "gpu_budget_bytes": 250}
        if kind == "resources"
        else {f"pair_1_{side}": {"compared_candidates": 16, "max_abs_error": 0.001, "atol": 0.01}
              for side in ("pre", "post")}
    )
    result = {**record, "arm": "E1", "measurements": good}
    admission.verify_operational_evidence(kind, result, record, "E1")
    for field, incorrect in (("arm", "E2"), ("source_sha256", "old"), ("training_settings", {}), ("pilot_run", {})):
        with pytest.raises(ValueError, match="not bound"):
            admission.verify_operational_evidence(kind, {**result, field: incorrect}, record, "E1")
    if kind == "resources":
        good["peak_gpu_bytes"] = 251
    else:
        good["pair_1_post"]["max_abs_error"] = 0.02
    with pytest.raises(ValueError, match="measurements failed"):
        admission.verify_operational_evidence(kind, result, record, "E1")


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


@pytest.mark.parametrize("defect", [None, "valid_prefix", "generated_count", "q"])
def test_pilot_varied_response_lengths_use_generated_ids_through_first_eos(tmp_path, defect):
    approval, rows = pilot_domain_records(varied_lengths=True)
    if defect == "valid_prefix":
        rows[1]["response_ids"][-1] = 99
    elif defect == "generated_count":
        rows[1]["generated_token_count"] = 3
    elif defect == "q":
        rows[201]["q"] = float("nan")
    path = tmp_path / "pilot.jsonl"
    write_jsonl(path, rows)
    if defect is None:
        coverage = admission._pilot_coverage(path, "E3", approval)
        assert coverage["observed_states"] == 202
        assert coverage["expected_candidates"] == 202 * 16
    else:
        with pytest.raises(ValueError, match="Pilot"):
            admission._pilot_coverage(path, "E3", approval)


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
    assert preflight.preflight(config) == []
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
