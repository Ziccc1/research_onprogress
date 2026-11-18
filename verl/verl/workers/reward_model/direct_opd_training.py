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

"""Transaction and checkpoint wiring for the actor-only Dense Direct-OPD arms."""

import os
import random
import warnings
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .direct_opd_metrics import training_research_metrics
from .direct_opd_pilot import frozen_from_batch, worker_role, write_failed_batch
from .direct_opd_scoring import configured_scorer, prepare_dense_reward, score_rollout
from .direct_opd_update import (
    CHECKPOINT_MANIFEST,
    SCORED_PAYLOAD_FIELDS,
    ScoreShard,
    ScoreSlot,
    UpdateCoordinator,
    UpdateManifest,
    UpdateRejected,
    _hash_json,
    actor_payload_digest,
    dense_payload_digest,
    publish_checkpoint_manifest,
    publish_initial_checkpoint,
    verify_checkpoint_manifest,
)


class DenseTraining:
    def __init__(self, trainer, config, static_config, *, admission=None):
        self.trainer = trainer
        self.config = {**config, "training_seed": admission["training_seed"]} if admission else config
        self.config_digest = _hash_json(static_config)
        self.committed_step = 0
        self.committed_tokens = 0
        self.max_tokens = admission["max_effective_student_tokens"] if admission is not None else None
        self.pending_tokens = 0
        self.coordinator = None
        self.preparation = None
        self.checkpoint_root = Path(trainer.config.trainer.default_local_dir).resolve()

    @property
    def actor(self):
        return self.trainer.actor_rollout_wg

    def stop_workers(self, update_id=None):
        import ray

        groups = [self.actor, *self.trainer.direct_opd_teacher_groups.values()]
        ref = getattr(self.trainer, "ref_policy_wg", None)
        if ref is not None:
            groups.append(ref)
        for worker in {worker for group in groups for worker in group.workers}:
            try:
                ray.kill(worker, no_restart=True)
            except Exception as exc:
                warnings.warn(f"Could not stop a Dense worker after update {update_id}: {exc}", stacklevel=2)

    def score(self, batch, resources, teacher_groups, step):
        self.preparation = None
        self.research_metrics = {}
        scorer, rollout, report = None, None, {}
        try:
            scorer = configured_scorer(self.config, teacher_groups, self.stop_workers)
            rollout = frozen_from_batch(batch)
            self.pending_tokens = int(rollout.response_mask.sum().item())
            started = monotonic()
            score_rollout(rollout, resources, scorer, self.config, report=report)
            scoring_seconds = monotonic() - started
            pairs = tuple(sorted(resources))
            tensors = prepare_dense_reward(report, rollout, pairs)
            scored_input = {
                name: tensors[name] if name in tensors else batch.batch[name] for name in SCORED_PAYLOAD_FIELDS
            }
            self.scored_payload = dense_payload_digest(scored_input, SCORED_PAYLOAD_FIELDS)
            manifest, shards = prepare_update(
                report, scorer.routes, step, tuple(str(rank) for rank in range(self.actor.world_size))
            )
        except Exception as exc:
            if not getattr(scorer, "failed", False):
                self.stop_workers()
            if rollout is not None:
                try:
                    write_failed_batch(
                        self.checkpoint_root, step, rollout, report, exc, required_pairs=resources.keys()
                    )
                except OSError as log_error:
                    warnings.warn(f"Could not save failed Dense batch: {log_error}", stacklevel=2)
            raise UpdateRejected(f"Dense scoring failed before update {step}: {exc}") from exc
        self.preparation = (manifest, shards)
        self.research_metrics["timing_s/direct_opd_scoring"] = scoring_seconds
        self.research_metrics.update({
            f"timing_s/direct_opd_rpc/{role}": seconds
            for role, seconds in getattr(scorer, "rpc_seconds", {}).items()
        })
        interval = self.config.get("metrics_interval", 0)
        max_states = self.config["metrics_max_states"] if interval and step % interval == 0 else 0
        try:
            self.research_metrics.update(training_research_metrics(
                report, rollout, tensors, tau=self.config.get("tau"), epsilon=self.config.get("epsilon"),
                max_states=max_states,
            ))
        except (ValueError, RuntimeError, ArithmeticError, TypeError) as exc:
            warnings.warn(f"Could not summarize Direct-OPD research metrics at step {step}: {exc}", stacklevel=2)
        return tensors

    def update_actor(self, batch, step):
        import ray

        if self.preparation is None or step != self.committed_step + 1:
            self.stop_workers()
            raise UpdateRejected("Missing scoring preparation or non-sequential Dense update")
        manifest, shards = self.preparation
        self.preparation = None
        coordinator = UpdateCoordinator(manifest, self.config["update_timeout"])
        token = (manifest.update_id, manifest.digest)
        output = None

        def wait(refs, deadline):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Dense update RPC exceeded its deadline")
            return ray.get(refs, timeout=remaining)

        def vote(_manifest, deadline):
            if dense_payload_digest(batch.batch, SCORED_PAYLOAD_FIELDS) != self.scored_payload:
                raise ValueError("Actor inputs, candidate order, mask, or rewards differ from the scored payload")
            if len(batch) % self.actor.world_size:
                raise ValueError("Cannot partition Dense payload evenly across the Actor ranks")
            payloads = tuple(actor_payload_digest(shard) for shard in batch.chunk(self.actor.world_size))
            return tuple(wait(self.actor.prepare_dense_update(*token, payloads), deadline))

        def apply(_manifest, deadline):
            nonlocal output
            batch.meta_info["dense_update_token"] = token
            future = self.actor.apply_dense_update(batch)
            output = future.collect_fn(wait(future.futures, deadline))
            return tuple(wait(self.actor.dense_update_receipt(*token), deadline))

        coordinator.execute(prepare=lambda *_: shards, vote=vote, apply=apply, stop_group=self.stop_workers)
        self.coordinator = coordinator
        self.committed_step = step
        self.committed_tokens += self.pending_tokens
        self.pending_tokens = 0
        return output

    def can_score(self, batch):
        return self.max_tokens is None or (
            self.committed_tokens + int(batch.batch["response_mask"].sum().item()) <= self.max_tokens
        )

    def checkpoint_before_budget_risk(self, maximum_next_batch):
        return self.max_tokens is not None and self.max_tokens - self.committed_tokens < maximum_next_batch

    def checkpoint_files(self):
        n = self.actor.world_size
        return (
            "driver.pt",
            "data.pt",
            *(
                f"actor/{kind}_world_size_{n}_rank_{rank}.pt"
                for rank in range(n)
                for kind in ("model", "optim", "extra_state", "dense_rollout_rng")
            ),
        )

    def save(self, step):
        import ray

        if step != self.committed_step:
            raise RuntimeError("Cannot save an uncommitted step")
        root = self.checkpoint_root / f"global_step_{step}"
        if root.exists() and not (root / CHECKPOINT_MANIFEST).is_file():
            from uuid import uuid4

            root.rename(root.with_name(f"{root.name}.incomplete-{uuid4().hex}"))
        root.mkdir(parents=True, exist_ok=False)
        try:
            ray.get(
                self.actor.save_dense_checkpoint(str(root / "actor"), step), timeout=self.config["checkpoint_timeout"]
            )
            torch.save(self.trainer.train_dataloader.state_dict(), root / "data.pt")
            state = {
                "kl_loss_coef": float(self.trainer.config.actor_rollout_ref.actor.kl_loss_coef),
                "effective_student_tokens": self.committed_tokens,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
            }
            torch.save(state, root / "driver.pt")
            if step == 0:
                publish_initial_checkpoint(root, self.checkpoint_files(), config_digest=self.config_digest)
            else:
                publish_checkpoint_manifest(
                    root, self.coordinator, step, self.checkpoint_files(), config_digest=self.config_digest
                )
            tracker = self.checkpoint_root / "latest_checkpointed_iteration.txt"
            staging = tracker.with_suffix(".pending")
            staging.write_text(str(step), encoding="ascii")
            os.replace(staging, tracker)
        except Exception:
            self.stop_workers()
            raise

    def restore(self):
        import ray

        roots = sorted(
            (int(path.name.removeprefix("global_step_")), path)
            for path in self.checkpoint_root.glob("global_step_*")
            if path.name.removeprefix("global_step_").isdigit() and (path / CHECKPOINT_MANIFEST).is_file()
        )
        if not roots:
            try:
                seed = self.config.get("training_seed", 0) % (2**32)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                ray.get(self.actor.load_dense_checkpoint(None), timeout=self.config["checkpoint_timeout"])
            except Exception:
                self.stop_workers()
                raise
            self.save(0)
            return
        step, root = roots[-1]
        try:
            payload = verify_checkpoint_manifest(root, self.checkpoint_files(), config_digest=self.config_digest)
            if payload["committed_step"] != step:
                raise ValueError("Checkpoint step and manifest disagree")
            state = torch.load(root / "driver.pt", map_location="cpu", weights_only=False)
            ray.get(self.actor.load_dense_checkpoint(str(root / "actor")), timeout=self.config["checkpoint_timeout"])
            data = torch.load(root / "data.pt", map_location="cpu", weights_only=False)
            self.trainer.train_dataloader.load_state_dict(data)
            self.trainer.config.actor_rollout_ref.actor.kl_loss_coef = state["kl_loss_coef"]
            self.committed_tokens = state["effective_student_tokens"]
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"])
        except Exception:
            self.stop_workers()
            raise
        self.committed_step = step
        self.trainer.global_steps = step


def prepare_update(report, routes, step, ranks):
    coordinates = tuple(report)
    by_route = {route: [] for route in routes}
    for key, pairs in report.items():
        for (pair, side), route in routes.items():
            result = pairs[pair]
            slot = ScoreSlot(pair, side, key, route.revision, result["prefix_hash"], result["teacher_id"])
            by_route[pair, side].append((slot, result[side], result[f"{side}_failure"] or result["failure"]))
    ownership = tuple(
        (worker_role(pair, side), tuple(slot for slot, _, _ in values)) for (pair, side), values in by_route.items()
    )
    manifest = UpdateManifest(str(step), coordinates, tuple(sorted({pair for pair, _ in routes})), ranks, ownership)
    shards = tuple(
        ScoreShard(manifest.update_id, manifest.digest, worker_role(pair, side), tuple(values))
        for (pair, side), values in by_route.items()
    )
    return manifest, shards
