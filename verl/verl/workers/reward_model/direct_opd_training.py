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

import json
import os
import random
import warnings
from collections import Counter
from itertools import combinations
from math import isfinite
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from .direct_opd_config import EIR_THREE_TEACHERS, S2D_DIRECT_IDS, teacher_score_routes, worker_role
from .direct_opd_metrics import (
    centered_cosine_below,
    implicit_reward_metrics,
    mean_euclidean_distance,
    project_teacher_reward,
    rq1_reward_metrics,
    stable_prompt_key,
    state_centered_cosines,
    summarize_three_teacher_geometry,
    three_teacher_eir_reward,
    weak_to_strong_reward,
    weak_to_strong_risk_metrics,
)
from .direct_opd_scoring import (
    FrozenRollout,
    TeacherRPCError,
    configured_scorer,
    dense_reward_from_shifts,
    prepare_dense_reward,
    score_rollout,
)
from .direct_opd_sequence import (
    FAILURE_CODES,
    SequenceScoringError,
    prepare_teacher_shards,
    score_teacher_route,
    sequence_inputs,
)
from .direct_opd_update import (
    CHECKPOINT_MANIFEST,
    DIRECT_OPD_LOSS_MASK,
    SCORED_PAYLOAD_FIELDS,
    ScoreShard,
    ScoreSlot,
    SequenceUpdateManifest,
    UpdateCoordinator,
    UpdateManifest,
    UpdateRejected,
    _hash_json,
    actor_payload_digest,
    publish_checkpoint_manifest,
    publish_initial_checkpoint,
    scored_payload_digest,
    verify_checkpoint_manifest,
)

TEACHER_NAMES = {
    "JustRL-DeepSeek-1.5B": "justrl_deepseek",
    "QuestA-Nemotron-1.5B": "questa_nemotron",
    "DeepScaleR-1.5B-Preview": "deepscaler",
    "DeepMath-1.5B": "deepmath",
}
EIR_PAIR_SUMMARY = "eir_pair_summary.json"


def frozen_from_batch(batch, *, direct_ids=False):
    tokens = batch.batch
    student_inputs = None
    if direct_ids:
        student_inputs = tuple(tokens[name].detach().cpu() for name in ("input_ids", "attention_mask", "position_ids"))
    return FrozenRollout(
        tuple([dict(message) for message in row] for row in batch.non_tensor_batch["raw_prompt"]),
        tokens["responses"].detach().cpu(),
        tokens["response_mask"].detach().cpu().bool(),
        tokens["student_top_k_ids"].detach().cpu(),
        tokens["student_top_k_log_probs"].detach().float().cpu(),
        student_inputs,
    )


def _finite(value):
    return value if isfinite(value) else None


def scoring_records(report, rollout, prompt_ids, *, required_pairs=None):
    q = rollout.student_q
    for key, pairs in report.items():
        b, t, j, token_id = key.batch, key.state, key.rank, key.student_token_id
        shifts = [result["shift"] for result in pairs.values()]
        complete = required_pairs is None or pairs.keys() == required_pairs
        yield {
            "kind": "candidate",
            "prompt": prompt_ids[b],
            "coordinate": (b, t, j, token_id),
            "q": _finite(q[b, t, j].item()),
            "student_log_prob": _finite(rollout.student_log_probs[b, t, j].item()),
            "shift": sum(shifts) / len(shifts) if complete and all(value is not None for value in shifts) else None,
            "pairs": pairs,
        }


def _write(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _write_rpc_failure(stream, exc):
    for rank, rows in sorted(exc.rank_replies.items()):
        for row in rows:
            _write(
                stream,
                {
                    "kind": "teacher_rank_partial",
                    "pair": exc.pair,
                    "side": exc.side,
                    "rank": rank,
                    "state": (row.batch, row.state),
                    "code": exc.code,
                    "prefix_hash": row.prefix_hash,
                    "student_ids": row.student_ids,
                    "teacher_ids": row.teacher_ids,
                    "failures": row.failures,
                    "scores": [
                        value if failure is None else None
                        for value, failure in zip(row.scores, row.failures, strict=True)
                    ],
                },
            )
    _write(
        stream,
        {
            "kind": "teacher_rpc_failure",
            "pair": exc.pair,
            "side": exc.side,
            "states": exc.states,
            "code": exc.code,
        },
    )


def response_records(rollout, prompt_ids):
    for b, messages in enumerate(rollout.messages):
        mask = rollout.response_mask[b]
        record = {
            "kind": "student_response",
            "batch_row": b,
            "prompt": prompt_ids[b],
            "messages": messages,
            "response_ids": rollout.responses[b, mask].tolist(),
            "student_top_k_ids": rollout.topk_ids[b, mask].tolist(),
            "student_top_k_log_probs": [
                [_finite(value) for value in row] for row in rollout.student_log_probs[b, mask].tolist()
            ],
        }
        if rollout.student_inputs is not None:
            ids, attention, positions = rollout.student_inputs
            record["student_forward_inputs"] = {
                "input_ids": ids[b].tolist(),
                "attention_mask": attention[b].tolist(),
                "position_ids": positions[b].tolist(),
            }
        yield record


def write_failed_batch(root, step, rollout, report, exc, *, required_pairs, sequence_report=None):
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"failed_step_{step}_{uuid4().hex}.jsonl"
    keys = [stable_prompt_key("", messages) for messages in rollout.messages]
    with output.open("x", encoding="utf-8") as stream:
        for row in response_records(rollout, keys):
            _write(stream, row)
        for row in scoring_records(report, rollout, keys, required_pairs=required_pairs):
            if isinstance(exc, TeacherRPCError) or any(not item["supported"] for item in row["pairs"].values()):
                _write(stream, row)
        if isinstance(exc, TeacherRPCError):
            _write_rpc_failure(stream, exc)
        if isinstance(exc, SequenceScoringError):
            _write(stream, {"kind": "teacher_sequence_failure", **exc.evidence})
        if sequence_report:
            partial = output.with_suffix(".pt")
            torch.save({"scores_and_failures": sequence_report, "failure_codes": FAILURE_CODES}, partial)
            _write(stream, {"kind": "teacher_sequence_scores", "file": partial.name})
        _write(stream, {"kind": "terminal", "status": "failed", "step": step, "error": str(exc)})


class DynamicTeacherSelection:
    """Probe the training rollout and publish the new pair only after the Actor commits."""

    pairs = tuple(combinations((1, 2, 3, 4), 2))

    def __init__(self, interval):
        if type(interval) is not int or interval < 1:
            raise ValueError("teacher_selection_interval must be a positive integer")
        self.interval = interval
        self.active = (1, 2)
        self.pending = None
        self.counts = dict.fromkeys(self.pairs, 0)

    def is_probe(self, step):
        return (step - 1) % self.interval == 0

    @staticmethod
    def pair_id(pair):
        return 10 * pair[0] + pair[1]

    def evaluate(self, shifts, step, mask_enabled, metrics):
        self.pending = None
        metrics["dynamic_eir/active_pair_id"] = self.pair_id(self.active)
        candidates = {}
        filtered = None
        probe = self.is_probe(step)
        if not probe and not mask_enabled:
            return None
        pairs = self.pairs if probe else (self.active,)
        for pair in pairs:
            cosines = state_centered_cosines(shifts[pair[0]], shifts[pair[1]])
            below = cosines < -0.2
            if pair == self.active and mask_enabled:
                filtered = torch.from_numpy(below)
                metrics["dynamic_eir/mask_ratio"] = float(below.mean())
            if probe:
                defined = cosines[np.isfinite(cosines)]
                mean = float(defined.mean()) if defined.size else float("nan")
                prefix = f"dynamic_eir/pair_{self.pair_id(pair)}"
                metrics[f"{prefix}/mean_euclidean_distance"] = mean_euclidean_distance(shifts[pair[0]], shifts[pair[1]])
                metrics[f"{prefix}/mean_centered_cosine"] = mean
                metrics[f"{prefix}/mean_absolute_centered_cosine"] = (
                    float(np.abs(defined).mean()) if defined.size else float("nan")
                )
                metrics[f"{prefix}/fraction_below_neg02"] = float(below.mean())
                if defined.size:
                    candidates[pair] = abs(mean)
        if probe:
            self.pending = min(candidates, key=candidates.get) if candidates else self.active
            metrics["dynamic_eir/selected_pair_id"] = self.pair_id(self.pending)
        return filtered

    def commit(self, metrics):
        if self.pending is None:
            return
        self.active = self.pending
        self.pending = None
        self.counts[self.active] += 1
        probes = sum(self.counts.values())
        for pair, count in self.counts.items():
            metrics[f"dynamic_eir/pair_{self.pair_id(pair)}/selection_frequency"] = count / probes
        for teacher in (1, 2, 3, 4):
            count = sum(n for pair, n in self.counts.items() if teacher in pair)
            metrics[f"dynamic_eir/teacher_{teacher}/selection_frequency"] = count / probes

    def restore(self, state, step):
        active, counts = state["active"], state["counts"]
        probes = (step + self.interval - 1) // self.interval
        if (active not in self.pairs or counts.keys() != self.counts.keys()
                or any(type(n) is not int or n < 0 for n in counts.values())
                or sum(counts.values()) != probes or (probes and not counts[active])
                or (not probes and active != (1, 2))):
            raise ValueError("Invalid Dynamic EIR selection checkpoint")
        self.active, self.counts, self.pending = active, counts, None


def tokenwise_pair_reward(shifts, metrics, *, shuffle_rng=None):
    """Choose local pairs, optionally permuting their assignments among valid states."""
    pairs = DynamicTeacherSelection.pairs
    best = np.full(len(shifts[1]), np.inf)
    # Pair 12 also serves as the fallback for states with six undefined cosines.
    selected = np.zeros(len(best), dtype=np.int8)
    for index, (left, right) in enumerate(pairs):
        distance = np.abs(state_centered_cosines(shifts[left], shifts[right]))
        better = distance < best
        selected[better] = index
        best[better] = distance[better]

    if shuffle_rng is not None:
        shuffle_rng.shuffle(selected)

    combined = torch.empty_like(shifts[1])
    for index, (left, right) in enumerate(pairs):
        rows = torch.from_numpy(selected == index)
        combined[rows] = shifts[left][rows] * 0.5 + shifts[right][rows] * 0.5
        pair_id = DynamicTeacherSelection.pair_id((left, right))
        metrics[f"tokenwise_eir/pair_{pair_id}/selection_frequency"] = rows.sum().item() / len(best)
    metrics["tokenwise_eir/undefined_fraction"] = float(np.isinf(best).mean())
    return combined


def soft_tokenwise_pair_reward(shifts, tau, metrics):
    """Mix the six raw pair rewards with a separate Gibbs distribution per state."""
    pairs = DynamicTeacherSelection.pairs
    combined = torch.empty_like(shifts[1])
    totals = np.zeros(len(pairs))
    undefined_count = 0
    for start in range(0, len(combined), 4096):
        rows = slice(start, start + 4096)
        distances = np.column_stack([
            np.abs(state_centered_cosines(shifts[i][rows], shifts[j][rows])) for i, j in pairs
        ])
        distances[~np.isfinite(distances)] = np.inf
        undefined = np.isinf(distances).all(axis=1)
        undefined_count += int(undefined.sum())
        distances[undefined] = 0.0  # Equal pair weights if all directions are undefined.
        distances -= distances.min(axis=1, keepdims=True)
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-distances / tau)
        weights /= weights.sum(axis=1, keepdims=True)
        totals += weights.sum(axis=0)

        # Each teacher contributes half the weight of every pair that contains it.
        reward = torch.zeros_like(combined[rows], dtype=torch.float64)
        for teacher, shift in shifts.items():
            columns = [k for k, pair in enumerate(pairs) if teacher in pair]
            coefficient = torch.from_numpy(0.5 * weights[:, columns].sum(axis=1))
            reward.addcmul_(shift[rows], coefficient[:, None])
        combined[rows] = reward
    for pair, total in zip(pairs, totals, strict=True):
        pair_id = DynamicTeacherSelection.pair_id(pair)
        metrics[f"soft_tokenwise_eir/pair_{pair_id}/mean_weight"] = float(total / len(combined))
    metrics["soft_tokenwise_eir/undefined_fraction"] = undefined_count / len(combined)
    return combined


def shuffle_rewards_by_student_rank(rewards, student_log_probs, rng):
    """Move complete reward rows between states, aligning slots by Student rank."""
    # A random cycle uses every donor once and avoids self-matches for batches with multiple states.
    order = torch.from_numpy(rng.permutation(len(rewards)))
    donors = torch.empty_like(order)
    donors[order] = order.roll(1)
    shuffled = torch.empty_like(rewards)
    for start in range(0, len(rewards), 4096):
        rows = slice(start, start + 4096)
        source = donors[rows]
        donor_ranks = student_log_probs[source].argsort(dim=-1, descending=True, stable=True)
        recipient_ranks = student_log_probs[rows].argsort(dim=-1, descending=True, stable=True)
        shuffled[rows].scatter_(1, recipient_ranks, rewards[source].gather(1, donor_ranks))
    return shuffled


class DenseTraining:
    def __init__(self, trainer, config, static_config, *, admission=None, measure=False):
        self.trainer = trainer
        self.measure = measure
        self.research_metrics = {}
        self.config = {**config, "training_seed": admission["training_seed"]} if admission else config
        self.rq1_reward_control = config.get("rq1_reward_control")
        if self.rq1_reward_control is not None and (
            self.rq1_reward_control not in {"half", "shuffled"} or config["contract"] != S2D_DIRECT_IDS
            or set(config["pairs"]) != ({"2"} if self.rq1_reward_control == "half" else {"2", "4"})
        ):
            raise ValueError("RQ1 controls require Direct-ID QuestA, plus DeepMath for the shuffled control")
        self.reward_projection = config.get("full_mean_reward_projection")
        if self.reward_projection is not None and (
            self.reward_projection not in {"parallel", "orthogonal"} or config["contract"] != S2D_DIRECT_IDS
            or set(config["pairs"]) != {"2", "4"} or config.get("pair_schedule") is not None
        ):
            raise ValueError("Reward projection requires simultaneous Direct-ID QuestA and DeepMath scoring")
        arm = getattr(trainer.config, "direct_opd_training_arm", None)
        self.rq1_diagnostics = config.get("contract") == S2D_DIRECT_IDS and (
            self.rq1_reward_control is not None or self.reward_projection is not None
            or config.get("half_reward_kl_schedule", False)
            or arm in {"E2", "QUESTA_DEEPMATH"}
        )
        self.weak_to_strong_aggregation = config.get("weak_to_strong_aggregation")
        if self.weak_to_strong_aggregation is not None and (
            self.weak_to_strong_aggregation not in {"average", "sum"} or config["contract"] != S2D_DIRECT_IDS
            or set(config["pairs"]) != set(EIR_THREE_TEACHERS)
        ):
            raise ValueError("Weak-to-strong diagnostics require Direct-ID JustRL, QuestA and DeepMath")
        self.reward_risk_diagnostics = {}
        self.eir_mode = config.get("eir_three_teacher_mode")
        if self.eir_mode is not None and (
            self.eir_mode not in {"average", "angle"} or config["contract"] != S2D_DIRECT_IDS
            or set(config["pairs"]) != set(EIR_THREE_TEACHERS)
        ):
            raise ValueError("Three-teacher EIR requires Direct-ID JustRL, QuestA and DeepMath")
        self.eir_totals = Counter()
        self.eir_window = Counter()
        self.pending_eir_geometry = None
        self.centered_cosine_threshold = config.get("centered_cosine_threshold")
        if self.centered_cosine_threshold is not None and (
            config["contract"] != S2D_DIRECT_IDS or tuple(config["pairs"]) != ("1", "2")
            or config.get("pair_schedule") is not None
            or not -1 <= self.centered_cosine_threshold <= 1
        ):
            raise ValueError("Centered cosine masking requires simultaneous Direct-ID JustRL and QuestA scoring")
        self.selection = None
        if "teacher_selection_interval" in config:
            if (config["contract"] != S2D_DIRECT_IDS or set(config["pairs"]) != {"1", "2", "3", "4"}
                    or config.get("pair_schedule") is not None):
                raise ValueError("Dynamic EIR requires all four Direct-ID Teachers")
            self.selection = DynamicTeacherSelection(config["teacher_selection_interval"])
        self.config_digest = _hash_json(static_config)
        self.committed_step = 0
        self.committed_tokens = 0
        self.cumulative_gpu_hours = 0.0
        self.cumulative_rollout_tokens = 0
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

    def teacher_pairs_for_step(self, resources, step):
        if self.selection is not None:
            return self.selection.active
        schedule = self.config.get("pair_schedule")
        if schedule is None:
            return tuple(sorted(resources))
        if not 1 <= step <= schedule[-1][0]:
            raise ValueError(f"Training step {step} is outside the Teacher schedule")
        return next((pair,) for last_step, pair in schedule if step <= last_step)

    def score(self, batch, resources, teacher_groups, step):
        self.preparation = None
        self.diagnostics = {}
        self.research_metrics = {}
        self.reward_risk_diagnostics = {}
        self.pending_eir_geometry = None
        scorer, rollout, report = None, None, {}
        sequence_report, pair_shifts, rpc_seconds = {}, None, {}
        direct_ids = self.config.get("contract") == S2D_DIRECT_IDS
        try:
            if self.selection is not None and step != self.committed_step + 1:
                raise ValueError("Dynamic EIR probe step must follow the committed training step")
            active_pairs = self.teacher_pairs_for_step(resources, step)
            scored_pairs = tuple(sorted(resources)) if self.selection and self.selection.is_probe(step) else active_pairs
            started = monotonic()
            rollout = frozen_from_batch(batch, direct_ids=direct_ids)
            self.research_metrics["timing_s/direct_opd_freeze"] = monotonic() - started
            self.pending_tokens = int(rollout.response_mask.sum().item())
            started = monotonic()
            if direct_ids:
                collect_risk = self.weak_to_strong_aggregation is not None and (step == 1 or step % 10 == 0)
                pair_shifts, shards = self.score_sequences(
                    rollout, teacher_groups, sequence_report, rpc_seconds, scored_pairs,
                    include_sampled_action=collect_risk,
                )
                if self.rq1_reward_control == "half":
                    combined = 0.5 * pair_shifts[2]
                elif self.rq1_reward_control == "shuffled":
                    seed = self.config.get("training_seed", 42) % (2**32)
                    rng = np.random.default_rng([seed, step])
                    shuffled = shuffle_rewards_by_student_rank(
                        pair_shifts[4], rollout.student_log_probs[rollout.response_mask], rng,
                    )
                    combined = 0.5 * pair_shifts[2] + 0.5 * shuffled
                elif self.reward_projection is not None:
                    combined, projection_metrics = project_teacher_reward(
                        pair_shifts[2], pair_shifts[4],
                        component=self.reward_projection, collect_metrics=step % 10 == 0,
                    )
                    self.diagnostics.update(projection_metrics)
                elif self.weak_to_strong_aggregation is not None:
                    combined = weak_to_strong_reward(pair_shifts, self.weak_to_strong_aggregation)
                    if collect_risk:
                        names = {
                            pair: TEACHER_NAMES[Path(self.config["pairs"][str(pair)]["post"]["model"]).parent.name]
                            for pair in scored_pairs
                        }
                        teacher_log_probs = {
                            name: (sequence_report[pair, "post"][0], sequence_report[pair, "pre"][0])
                            for pair, name in names.items()
                        }
                        self.reward_risk_diagnostics = weak_to_strong_risk_metrics(
                            {name: pair_shifts[pair] for pair, name in names.items()}, combined,
                            teacher_log_probs, rollout, batch.batch["old_log_probs"],
                            self.weak_to_strong_aggregation,
                        )
                elif "soft_pair_tau" in self.config:
                    combined = soft_tokenwise_pair_reward(pair_shifts, self.config["soft_pair_tau"], self.diagnostics)
                elif self.config.get("tokenwise_pair_selection"):
                    rng = None
                    if self.config.get("shuffle_tokenwise_pairs"):
                        seed = self.config.get("training_seed", 42) % (2**32)
                        rng = np.random.default_rng([seed, step])
                    combined = tokenwise_pair_reward(pair_shifts, self.diagnostics, shuffle_rng=rng)
                else:
                    values = [pair_shifts[pair] for pair in active_pairs]
                    combined = values[0]
                    if len(values) > 1:
                        combined = combined / len(values)
                        for shift in values[1:]:
                            combined.add_(shift / len(values))
                if self.eir_mode is not None:
                    combined, self.pending_eir_geometry = three_teacher_eir_reward(
                        pair_shifts, combined, select=self.eir_mode == "angle",
                    )
                reward_started = monotonic()
                tensors = dense_reward_from_shifts(rollout, combined)
                self.research_metrics["timing_s/direct_opd_build_rewards"] = monotonic() - reward_started
                if self.selection is not None:
                    filtered = self.selection.evaluate(
                        pair_shifts, step, self.config["dynamic_reward_mask"], self.diagnostics,
                    )
                    if filtered is not None:
                        valid = rollout.response_mask
                        self.diagnostics["dynamic_eir/unmasked_weighted_reward_mean"] = (
                            tensors["rm_scores"][valid].mean().item()
                        )
                        zero_reward = torch.zeros_like(valid)
                        zero_reward[valid] = filtered
                        tensors["delta_log_ratio"][zero_reward] = 0
                        tensors["rm_scores"][zero_reward] = 0
            else:
                scorer = configured_scorer(self.config, teacher_groups, self.stop_workers)
                score_rollout(rollout, resources, scorer, self.config, report=report)
                tensors = prepare_dense_reward(report, rollout, active_pairs)
                rpc_seconds = getattr(scorer, "rpc_seconds", {})
            scoring_seconds = monotonic() - started
            started = monotonic()
            scored_input = {
                name: tensors[name] if name in tensors else batch.batch[name] for name in SCORED_PAYLOAD_FIELDS
            }
            if self.centered_cosine_threshold is not None:
                filtered = centered_cosine_below(*pair_shifts.values(), threshold=self.centered_cosine_threshold)
                loss_mask = rollout.response_mask.clone()
                loss_mask[rollout.response_mask] = ~filtered
                tensors[DIRECT_OPD_LOSS_MASK] = scored_input[DIRECT_OPD_LOSS_MASK] = loss_mask
                self.diagnostics["training/filtered_state_ratio"] = filtered.sum().item() / self.pending_tokens
            self.scored_payload = scored_payload_digest(scored_input)
            ranks = tuple(str(rank) for rank in range(self.actor.world_size))
            if direct_ids:
                manifest = SequenceUpdateManifest(
                    str(step), ranks, self.scored_payload, scored_pairs, shards,
                )
            else:
                manifest, shards = prepare_update(report, scorer.routes, step, ranks)
        except Exception as exc:
            if not getattr(scorer, "failed", False):
                self.stop_workers()
            if rollout is not None:
                try:
                    write_failed_batch(
                        self.checkpoint_root, step, rollout, report, exc, required_pairs=scored_pairs,
                        sequence_report=sequence_report,
                    )
                except OSError as log_error:
                    warnings.warn(f"Could not save failed Dense batch: {log_error}", stacklevel=2)
            raise UpdateRejected(f"Dense scoring failed before update {step}: {exc}") from exc
        self.preparation = (manifest, shards)
        self.research_metrics["timing_s/direct_opd_scored_receipt"] = monotonic() - started
        self.research_metrics["timing_s/direct_opd_scoring"] = scoring_seconds
        self.research_metrics.update({
            f"timing_s/direct_opd_rpc/{role}": seconds for role, seconds in rpc_seconds.items()
        })
        if self.config.get("pair_schedule") is not None:
            self.diagnostics["training/active_teacher_pair"] = active_pairs[0]
        self.diagnostics["training/teacher_count"] = len(active_pairs)
        self.diagnostics["training/teacher_scoring_checkpoint_count"] = len(rpc_seconds)
        for side, name in (("post", "teacher"), ("pre", "teacher_reference")):
            self.diagnostics[f"efficiency/{name}_forward_wall_seconds"] = sum(
                seconds for role, seconds in rpc_seconds.items() if role.endswith(f"_{side}")
            )
        started = monotonic()
        try:
            average = tensors["delta_log_ratio"][rollout.response_mask]
            if pair_shifts is None:
                pair_shifts = {
                    pair: torch.tensor(
                        [row[pair]["shift"] for row in report.values()], dtype=average.dtype,
                    ).view_as(average)
                    for pair in active_pairs
                }
            names = {
                pair: TEACHER_NAMES.get(
                    Path(self.config["pairs"][str(pair)]["post"]["model"]).parent.name, f"teacher_{pair}",
                )
                for pair in active_pairs
            }
            sources = {
                name if list(names.values()).count(name) == 1 else f"{name}_{pair}": pair_shifts[pair]
                for pair, name in names.items()
            }
            self.diagnostics.update(implicit_reward_metrics(sources, average, include_geometry=step % 10 == 0))
            if self.rq1_diagnostics and step % 10 == 0:
                valid = rollout.response_mask
                self.diagnostics.update(rq1_reward_metrics(average, tensors["rm_scores"][valid]))
                entropy = batch.batch.get("entropys")
                if entropy is not None:
                    self.diagnostics["rq1/student/entropy_nats"] = entropy.detach().float().cpu()[valid].mean().item()
        except (ValueError, RuntimeError, ArithmeticError, TypeError) as exc:
            warnings.warn(f"Could not summarize Direct-OPD implicit rewards at step {step}: {exc}", stacklevel=2)
        self.research_metrics["timing_s/direct_opd_research_metrics"] = monotonic() - started
        return tensors

    def record_step_efficiency(self, batch, *, step_seconds, reference_seconds, n_gpus):
        lengths = batch.non_tensor_batch.get("generated_token_count")
        if lengths is None:
            lengths = batch.batch["response_mask"].sum(dim=-1).detach().cpu().numpy()
        rollout_tokens = int(np.sum(lengths))
        self.cumulative_rollout_tokens += rollout_tokens
        self.cumulative_gpu_hours += step_seconds * n_gpus / 3600
        diagnostics = {
            "student/response_length_mean_tokens": float(np.mean(lengths)),
            "efficiency/step_wall_seconds": step_seconds,
            "efficiency/student_reference_forward_wall_seconds": reference_seconds,
            "efficiency/cumulative_gpu_hours": self.cumulative_gpu_hours,
            "efficiency/rollout_tokens": rollout_tokens,
            "efficiency/cumulative_rollout_tokens": self.cumulative_rollout_tokens,
        }
        reasons = batch.non_tensor_batch.get("generation_finish_reason")
        if reasons is not None:
            known = [reason for reason in reasons if reason is not None]
            if known:
                diagnostics["student/truncation_ratio"] = known.count("length") / len(known)
        return diagnostics

    def score_sequences(self, rollout, groups, report, rpc_seconds, scored_pairs, *, include_sampled_action=False):
        import ray

        started = monotonic()
        inputs = sequence_inputs(
            rollout, self.config["max_input_tokens"], include_sampled_action=include_sampled_action,
        )
        topk = rollout.topk_ids.shape[-1]
        self.research_metrics["timing_s/direct_opd_pack_sequences"] = monotonic() - started
        mask = rollout.response_mask
        prepared = None
        if self.config.get("teacher_reuse_inputs", False):
            started = monotonic()
            widths = {group.world_size for group in groups.values()}
            if len(widths) != 1 or min(widths) < 1 or len(mask) % min(widths):
                raise ValueError("All Teacher routes must use the same evenly partitioned rank layout")
            prepared = tuple(prepare_teacher_shards(
                inputs, widths.pop(), self.config["teacher_rpc_sequences_per_rank"], put=ray.put,
            ))
            self.research_metrics["timing_s/direct_opd_prepare_teacher_shards"] = monotonic() - started
        routes = teacher_score_routes(self.config)
        route_digests = {}
        receipts, shifts = [], {}
        unique_routes = list(dict.fromkeys(routes[pair, side] for pair in scored_pairs for side in ("pre", "post")))

        def _score_one(route):
            start = monotonic()
            scorer_pair, scorer_side = route
            snapshot = self.config["pairs"][str(scorer_pair)][scorer_side]
            local_perf = {} if self.measure else None
            _, digest = score_teacher_route(
                inputs, rollout, groups[worker_role(*route)], pair=scorer_pair, side=scorer_side,
                revision=snapshot["revision"], config=self.config, report=report, transport=ray,
                perf=local_perf, prepared=prepared,
            )
            return route, digest, f"pair{scorer_pair}_{scorer_side}", monotonic() - start, local_perf

        if self.config.get("teacher_concurrent_rpc", False) and len(unique_routes) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(len(unique_routes), 4)) as pool:
                route_results = list(pool.map(_score_one, unique_routes))
        else:
            route_results = [_score_one(route) for route in unique_routes]

        for route, digest, key, elapsed, local_perf in route_results:
            route_digests[route] = digest
            rpc_seconds[key] = elapsed
            if local_perf:
                for pkey, pvalue in local_perf.items():
                    self.research_metrics[pkey] = max(self.research_metrics.get(pkey, 0.0), pvalue)

        for pair in scored_pairs:
            for side in ("pre", "post"):
                route = routes[pair, side]
                # Each logical side keeps a receipt, even when it shares the verified score tensor.
                report[pair, side] = report[route]
                receipts.append((worker_role(pair, side), route_digests[route]))
            shift = report[pair, "post"][0][..., :topk][mask] - report[pair, "pre"][0][..., :topk][mask]
            if not shift.isfinite().all():
                raise SequenceScoringError(pair, None, "NONFINITE_SHIFT", "Pre/Post difference overflowed")
            shifts[pair] = shift
        return shifts, tuple(receipts)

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
            started = monotonic()
            scored_payload = (
                manifest.scored_input if isinstance(manifest, SequenceUpdateManifest) else self.scored_payload
            )
            if scored_payload_digest(batch.batch) != scored_payload:
                raise ValueError("Actor inputs, candidate order, mask, or rewards differ from the scored payload")
            if len(batch) % self.actor.world_size:
                raise ValueError("Cannot partition Dense payload evenly across the Actor ranks")
            actor_shards = batch.chunk(self.actor.world_size)
            if len(actor_shards) > 1:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(8, len(actor_shards))) as pool:
                    payloads = tuple(pool.map(actor_payload_digest, actor_shards))
            else:
                payloads = tuple(actor_payload_digest(shard) for shard in actor_shards)
            self.research_metrics["timing_s/direct_opd_update_digest"] = monotonic() - started
            started = monotonic()
            votes = tuple(wait(self.actor.prepare_dense_update(*token, payloads), deadline))
            self.research_metrics["timing_s/direct_opd_update_vote"] = monotonic() - started
            return votes

        def apply(_manifest, deadline):
            nonlocal output
            batch.meta_info["dense_update_token"] = token
            future = self.actor.apply_dense_update(batch)
            output = future.collect_fn(wait(future.futures, deadline))
            started = monotonic()
            receipts = tuple(wait(self.actor.dense_update_receipt(*token), deadline))
            self.research_metrics["timing_s/direct_opd_update_receipt"] = monotonic() - started
            return receipts

        coordinator.execute(prepare=lambda *_: shards, vote=vote, apply=apply, stop_group=self.stop_workers)
        if self.selection is not None:
            self.selection.commit(self.diagnostics)
        if self.pending_eir_geometry is not None:
            self.eir_totals.update(self.pending_eir_geometry)
            self.eir_window.update(self.pending_eir_geometry)
            self.pending_eir_geometry = None
            if step % 10 == 0:
                summary = summarize_three_teacher_geometry(self.eir_window, select=self.eir_mode == "angle")
                for pair_id, values in summary.pop("pairs").items():
                    self.diagnostics.update({
                        f"eir_3/pair_{pair_id}/{key}": value
                        for key, value in values.items() if isinstance(value, (int, float))
                    })
                self.diagnostics.update({f"eir_3/{key}": value for key, value in summary.items() if value is not None})
                self.eir_window.clear()
        self.coordinator = coordinator
        self.committed_step = step
        self.committed_tokens += self.pending_tokens
        self.pending_tokens = 0
        return output

    def can_score(self, batch):
        return self.max_tokens is None or (
            self.committed_tokens + int(batch.batch["response_mask"].sum().item()) <= self.max_tokens
        )

    def checkpoint_at_teacher_switch(self, step):
        schedule = self.config.get("pair_schedule")
        return schedule is not None and step == schedule[0][0]

    def checkpoint_before_budget_risk(self, maximum_next_batch):
        return self.max_tokens is not None and self.max_tokens - self.committed_tokens < maximum_next_batch

    def checkpoint_files(self):
        n = self.actor.world_size
        return (
            "driver.pt",
            "data.pt",
            *((EIR_PAIR_SUMMARY,) if self.eir_mode is not None else ()),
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
                "cumulative_gpu_hours": self.cumulative_gpu_hours,
                "cumulative_rollout_tokens": self.cumulative_rollout_tokens,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
            }
            if self.selection is not None:
                state["dynamic_eir"] = {"active": self.selection.active, "counts": self.selection.counts}
            if self.eir_mode is not None:
                state["eir_geometry"] = {"total": dict(self.eir_totals), "window": dict(self.eir_window)}
                summary = summarize_three_teacher_geometry(self.eir_totals, select=self.eir_mode == "angle")
                summary.update(step=step, mode=self.eir_mode)
                (root / EIR_PAIR_SUMMARY).write_text(
                    json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
                )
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
            if self.selection is not None:
                self.selection.restore(state["dynamic_eir"], step)
            if self.eir_mode is not None:
                self.eir_totals = Counter(state["eir_geometry"]["total"])
                self.eir_window = Counter(state["eir_geometry"]["window"])
            ray.get(self.actor.load_dense_checkpoint(str(root / "actor")), timeout=self.config["checkpoint_timeout"])
            data = torch.load(root / "data.pt", map_location="cpu", weights_only=False)
            self.trainer.train_dataloader.load_state_dict(data)
            self.trainer.config.actor_rollout_ref.actor.kl_loss_coef = state["kl_loss_coef"]
            self.committed_tokens = state["effective_student_tokens"]
            self.cumulative_gpu_hours = state.get("cumulative_gpu_hours", 0.0)
            self.cumulative_rollout_tokens = state.get("cumulative_rollout_tokens", self.committed_tokens)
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
