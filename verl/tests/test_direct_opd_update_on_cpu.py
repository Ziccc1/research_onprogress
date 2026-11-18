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

import importlib
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
import torch

package = ModuleType("_direct_opd_distributed")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "verl" / "workers" / "reward_model")]
sys.modules[package.__name__] = package
safety = importlib.import_module(f"{package.__name__}.direct_opd_update")
scoring = importlib.import_module(f"{package.__name__}.direct_opd_scoring")


@pytest.fixture
def manifest():
    key = scoring.CandidateKey(0, 0, 0, 42)
    pre = safety.ScoreSlot(1, "pre", key, "pre-rev", "plan-hash", 7)
    post = replace(pre, side="post", teacher_revision="post-rev")
    return safety.UpdateManifest("update-1", (key,), (1,), ("rank0", "rank1"), (("teacher0", (pre, post)),))


def _shards(manifest):
    return tuple(
        safety.ScoreShard(manifest.update_id, manifest.digest, worker, tuple((slot, -1.0, None) for slot in slots))
        for worker, slots in manifest.ownership
    )


def _votes(manifest):
    return tuple(safety.Vote(manifest.update_id, manifest.digest, rank, True) for rank in manifest.ranks)


def _apply_receipts(manifest):
    return tuple(safety.ApplyReceipt(manifest.update_id, manifest.digest, rank) for rank in manifest.ranks)


def test_fourth_teacher_failure_prevents_all_training_state_mutations(manifest):
    key = manifest.coordinates[0]
    workers = tuple(
        (
            f"teacher-{pair}-{side}",
            (safety.ScoreSlot(pair, side, key, f"{pair}-{side}", f"plan-{pair}", 1),),
        )
        for pair in (1, 2)
        for side in ("pre", "post")
    )
    manifest = replace(manifest, pairs=(1, 2), ownership=workers)
    shards = _shards(manifest)
    broken = replace(shards[-1], scores=((workers[-1][1][0], None, "NONFINITE_SCORE"),))
    state = {
        rank: dict(actor=10, critic=20, optimizer=30, scheduler=40, kl=0.2, committed_step=2, checkpoint=2)
        for rank in manifest.ranks
    }
    original = {rank: values.copy() for rank, values in state.items()}
    stopped = []

    def apply(update, deadline):
        for values in state.values():
            values.update(dict.fromkeys(values, 99))
        return _apply_receipts(update)

    rejected = safety.UpdateCoordinator(manifest, 5)
    with pytest.raises(safety.UpdateRejected, match="teacher-2-post"):
        rejected.execute(
            prepare=lambda *_: (*shards[:-1], broken),
            vote=lambda m, _: _votes(m),
            apply=apply,
            stop_group=stopped.append,
        )
    assert state == original and stopped == [manifest.update_id]
    accepted = safety.UpdateCoordinator(manifest, 5)
    accepted.execute(prepare=lambda *_: shards, vote=lambda m, _: _votes(m), apply=apply, stop_group=stopped.append)
    assert all(all(value == 99 for value in values.values()) for values in state.values())


@pytest.mark.parametrize("problem", ["worker", "timeout", "duplicate", "missing", "nonfinite", "rank", "manifest"])
def test_precommit_failure_does_not_mutate_any_training_state(manifest, problem):
    coordinator = safety.UpdateCoordinator(manifest, 5)
    shard = _shards(manifest)[0]
    state = dict(actor=0, critic=0, optimizer=0, scheduler=0, kl=0, committed_step=0, checkpoint=0)
    original = state.copy()
    stopped = []

    def prepare(update, deadline):
        if problem == "timeout":
            raise TimeoutError
        if problem == "worker":
            raise RuntimeError("worker lost")
        if problem == "duplicate":
            return shard, shard
        if problem == "missing":
            return (replace(shard, scores=shard.scores[:-1]),)
        if problem == "nonfinite":
            return (replace(shard, scores=((shard.scores[0][0], float("nan"), None), shard.scores[1])),)
        if problem == "manifest":
            return (replace(shard, digest="different"),)
        return (shard,)

    def votes(update, deadline):
        first, second = _votes(update)
        return first, replace(second, commit=problem != "rank")

    def mutate(update, deadline):
        state.update(dict.fromkeys(state, 1))

    with pytest.raises(safety.UpdateRejected, match="Pre-commit abort"):
        coordinator.execute(prepare=prepare, vote=votes, apply=mutate, stop_group=stopped.append)
    assert state == original and stopped == [manifest.update_id] and coordinator.phase == "abort"


def test_manifest_cannot_omit_all_scores_for_a_required_coordinate(manifest):
    new_key = replace(manifest.coordinates[0], rank=1)
    with pytest.raises(ValueError, match="Wrong score slots"):
        replace(manifest, coordinates=(*manifest.coordinates, new_key))


def test_missing_apply_acknowledgement_enters_recovery(manifest):
    stopped = []
    coordinator = safety.UpdateCoordinator(manifest, 5)
    with pytest.raises(safety.RecoveryRequired):
        coordinator.execute(
            prepare=lambda m, _: _shards(m),
            vote=lambda m, _: _votes(m),
            apply=lambda m, _: _apply_receipts(m)[:-1],
            stop_group=stopped.append,
        )
    assert coordinator.phase == "recovery" and stopped == [manifest.update_id]


@pytest.mark.parametrize(("gradient", "peer_ready"), [(float("nan"), 1), (1.0, 0), (1.0, 1)])
def test_optimizer_finite_gate_uses_all_ranks(monkeypatch, gradient, peer_ready):
    group = object()
    calls = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def all_reduce(value, *, op, group):
        calls.append((op, group))
        value.fill_(min(value.item(), peer_ready))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    if math.isfinite(gradient) and peer_ready:
        safety.require_collective_finite_gradient(torch.tensor(gradient), group=group)
    else:
        with pytest.raises(safety.RecoveryRequired, match="non-finite gradient"):
            safety.require_collective_finite_gradient(torch.tensor(gradient), group=group)
    assert calls == [(torch.distributed.ReduceOp.MIN, group)]


@pytest.mark.parametrize("problem", ["nonfinite_gradient", "partial_optimizer_then_crash"])
def test_after_commit_failure_blocks_publication_and_verifies_previous_checkpoint(tmp_path, manifest, problem):
    files = (
        "actor-r0",
        "actor-r1",
        "critic-r0",
        "critic-r1",
        "optimizer",
        "scheduler",
        "kl",
        "rng",
        "cursor",
        "config",
    )
    for name in files:
        (tmp_path / name).write_text(f"{name}=old", encoding="ascii")
    previous = safety.UpdateCoordinator(manifest, 5)
    previous.execute(
        prepare=lambda m, _: _shards(m),
        vote=lambda m, _: _votes(m),
        apply=lambda m, _: _apply_receipts(m),
        stop_group=lambda *_: None,
    )
    safety.publish_checkpoint_manifest(tmp_path, previous, 10, files, config_digest="configuration")
    next_update = safety.UpdateCoordinator(replace(manifest, update_id="update-2"), 5)
    stopped = []
    live_updates = []

    def apply(*_):
        if problem == "partial_optimizer_then_crash":
            live_updates.append("rank0 optimizer advanced")
        raise RuntimeError(problem)

    with pytest.raises(safety.RecoveryRequired):
        next_update.execute(
            prepare=lambda m, _: _shards(m), vote=lambda m, _: _votes(m), apply=apply, stop_group=stopped.append
        )
    assert stopped == ["update-2"]
    assert len(live_updates) == (problem == "partial_optimizer_then_crash")
    with pytest.raises(safety.RecoveryRequired, match="partial checkpoint"):
        safety.publish_checkpoint_manifest(tmp_path, next_update, 11, files, config_digest="configuration")
    result = safety.verify_checkpoint_manifest(tmp_path, files, config_digest="configuration")
    assert result["committed_step"] == 10
    assert {(tmp_path / name).read_text() for name in files} == {f"{name}=old" for name in files}
    (tmp_path / files[0]).unlink()
    with pytest.raises(safety.RecoveryRequired, match="Missing checkpoint shard"):
        safety.verify_checkpoint_manifest(tmp_path, files, config_digest="configuration")
