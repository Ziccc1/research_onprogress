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

"""Reflect a conflicting pair in unweighted AVG reward space, before dense Student weighting."""

import math

import torch


def ordinary_token_mask(tokenizer):
    """Cache the live Student's ordinary BPE IDs, excluding added/control tokens and vocabulary padding."""
    excluded = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
    ordinary = set(tokenizer.get_vocab().values()) - excluded
    if len(ordinary) < 2:
        raise ValueError("Conflict Flip requires two ordinary Student tokens")
    # The final False entry is a sentinel for unused vocabulary slots.
    mask = torch.zeros(max(ordinary) + 2, dtype=torch.bool)
    mask[list(ordinary)] = True
    return mask


@torch.no_grad()
def flip_conflicts(rollout, shifts, average, ordinary):
    """Inputs are FP32 CPU tensors compacted in response-mask order. Preserve raw Teacher scores."""
    if set(shifts) != {1, 2} or any(x.shape != average.shape for x in shifts.values()):
        raise ValueError("Expected aligned JustRL and QuestA shifts")
    valid = rollout.response_mask
    ids = rollout.topk_ids[valid]
    logp = rollout.student_log_probs[valid]
    sampled = rollout.responses[valid]
    if ids.shape != average.shape or logp.shape != ids.shape or not len(ids):
        raise ValueError("Missing or misaligned Student support")
    flipped = average.clone()
    eligible = conflicts = near_ties = changed = 0
    gap_sum = delta_energy = avg_energy = 0.0
    mean_error = second_error = gap_error = 0.0
    for start in range(0, len(ids), 16384):
        block = slice(start, start + 16384)
        tokens = ids[block]
        ordinary_ids = ordinary[tokens.clamp(0, len(ordinary) - 1)] & (tokens >= 0)
        response = sampled[block]
        ordinary_response = ordinary[response.clamp(0, len(ordinary) - 1)] & (response >= 0)
        # Top-k transport order is not a contract. Preserve original rank for exact log-prob ties.
        scores = logp[block].masked_fill(~ordinary_ids, -torch.inf)
        slots = scores.argsort(dim=1, descending=True, stable=True)[:, :2]
        # Compare full-vocabulary log-probs directly: FP32 exp(log(0.05)) rounds below the threshold.
        use = ordinary_response & (scores.gather(1, slots) >= math.log(0.05)).all(dim=1)
        eligible += int(use.sum())
        j, q = (shifts[k][block].gather(1, slots) for k in (1, 2))
        dj, dq = j[:, 0] - j[:, 1], q[:, 0] - q[:, 1]
        conflict = use & (((dj > 0) & (dq < 0)) | ((dj < 0) & (dq > 0)))
        conflicts += int(conflict.sum())
        near_ties += int((conflict & (torch.minimum(dj.abs(), dq.abs()) <= 1e-6)).sum())
        weights = logp[block].softmax(dim=1)
        avg_energy += (weights * average[block]).square().sum(dtype=torch.float64).item()
        rows = conflict.nonzero(as_tuple=True)[0]
        if not len(rows):
            continue
        cols = slots[rows]
        index = (rows[:, None], cols)
        before = average[block][index].double()
        # The common top-k normalizer cancels in the local mean. Round only the final reward to FP32.
        p = logp[block][index].double().exp()
        mu = (p * before).sum(1, keepdim=True) / p.sum(1, keepdim=True)
        after = (2 * mu - before).to(average.dtype)
        flipped[block][index] = after

        # Audit the actual stored values and the coefficients consumed by the dense loss.
        after = after.double()
        w = weights[index].double()
        diff = after - before
        gap = before[:, 0] - before[:, 1]
        changed += int((diff != 0).any(1).sum())
        gap_sum += gap.abs().sum().item()
        delta_energy += (w * diff).square().sum().item()
        mean_error = max(mean_error, (w * diff).sum(1).abs().max().item())
        second_error = max(second_error, (w * (after.square() - before.square())).sum(1).abs().max().item())
        gap_error = max(gap_error, (gap + after[:, 0] - after[:, 1]).abs().max().item())

    metrics = {
        "valid_states": len(ids),
        "eligible_states": eligible,
        "conflict_states": conflicts,
        "mc_near_tie_conflicts": near_ties,
        "changed_states": changed,
        "changed_fraction": changed / len(ids),
        "weighted_mean_max_error": mean_error,
        "weighted_second_moment_max_error": second_error,
        "gap_reversal_max_error": gap_error,
    }
    if eligible:
        metrics["conflict_rate"] = conflicts / eligible
    if conflicts:
        metrics["avg_abs_gap_on_conflicts"] = gap_sum / conflicts
    if avg_energy:
        metrics["weighted_reward_delta_l2_ratio"] = (delta_energy / avg_energy) ** 0.5
    return flipped, {f"conflict_flip/{k}": v for k, v in metrics.items()}
