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

"""Geometry and research metrics for Direct-OPD rewards."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from .direct_opd_config import EIR_THREE_TEACHERS

PENDING_DEFINITION = "PENDING_DEFINITION"
PENDING = frozenset({9, 11, 14, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42})
METRIC_IDS = tuple(range(1, 44))


def state_metrics(d1, d2, q, *, tau: float, epsilon: float, candidate_geometry=False, directional_only=False) -> dict:
    """Original ordered Top-K vectors for a single complete State."""
    if not math.isfinite(tau) or tau < 0 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Require a registered nonnegative tau and positive epsilon")
    x, y, weights = (torch.as_tensor(v, dtype=torch.float64) for v in (d1, d2, q))
    if x.ndim != 1 or not x.numel() or x.shape != y.shape or x.shape != weights.shape:
        raise ValueError("Expected aligned nonempty full Top-K vectors")
    if not all(torch.isfinite(v).all() for v in (x, y, weights)) or (weights < 0).any():
        raise ValueError("Missing or invalid candidates must remain outside complete-state metrics")
    if not math.isclose(weights.sum().item(), 1, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Expected the original normalized Student q")

    def ratio(n, d, minimum=0.0):
        return n / d if d > minimum else None

    def fraction(mask):
        return mask.double().mean().item()

    def mass(mask):
        return weights[mask].sum().item()

    def rank(v):
        order = v.argsort(stable=True)
        _, counts = v[order].unique_consecutive(return_counts=True)
        ends = counts.cumsum(0)
        midpoints = ends.double() - (counts.double() - 1) / 2
        ranks = torch.empty_like(v)
        ranks[order] = torch.repeat_interleave(midpoints, counts)
        return ranks - ranks.mean()

    a, b = x.abs() > tau, y.abs() > tau
    shared, exclusive, inactive = a & b, a ^ b, ~(a | b)
    positive = shared & (x > 0) & (y > 0)
    negative = shared & (x < 0) & (y < 0)
    subsets = (positive, negative, positive | negative)
    labels = ("positive", "negative", "total")
    shared_mass = mass(shared)
    nx, ny = x.norm().item(), y.norm().item()
    direction = {
        10: x.dot(y).item() / (nx * ny + epsilon) if min(nx, ny) > epsilon else None,
        17: {label: ratio(mass(mask), shared_mass, epsilon) for label, mask in zip(labels, subsets, strict=True)},
        22: shared_mass,
    }
    if directional_only:
        return direction

    raw_conflict = ((x > 0) & (y < 0)) | ((x < 0) & (y > 0))
    conflict = shared & raw_conflict
    overlap = weights * torch.minimum(x.abs(), y.abs())
    ensemble = (x + y) * 0.5
    l1x, sdx = x.abs().sum().item(), x.std(unbiased=False).item()
    l1y, sdy = y.abs().sum().item(), y.std(unbiased=False).item()
    l1e, ne, sde = ensemble.abs().sum().item(), ensemble.norm().item(), ensemble.std(unbiased=False).item()
    rx, ry = rank(x), rank(y)
    denom = (weights * (x.abs() + y.abs())).sum().item()
    raw = overlap[raw_conflict].sum().item()
    individual = [
        {
            1: l1,
            2: norm,
            3: v.abs().max().item(),
            4: sd,
            5: fraction(v > tau),
            6: fraction(v < -tau),
            7: fraction(v.abs() <= tau),
            8: (weights * v.abs()).sum().item(),
        }
        for v, l1, norm, sd in ((x, l1x, nx, sdx), (y, l1y, ny, sdy))
    ]
    out = dict.fromkeys(METRIC_IDS)
    out.update(dict.fromkeys(PENDING, PENDING_DEFINITION))
    out.update({number: [row[number] for row in individual] for number in range(1, 9)})
    out.update(direction)
    out.update(
        {
            12: ratio(rx.dot(ry).item(), rx.norm().item() * ry.norm().item()),
            13: (x - y).norm().item(),
            15: nx / (ny + epsilon) if ny > epsilon else None,
            16: {
                label: ratio(mask.sum().item(), shared.sum().item())
                for label, mask in zip(labels, subsets, strict=True)
            },
            18: fraction(shared),
            19: {"total": fraction(exclusive), "pair1_only": fraction(a & ~b), "pair2_only": fraction(b & ~a)},
            20: {"full": fraction(conflict), "shared": ratio(conflict.sum().item(), shared.sum().item())},
            21: fraction(inactive),
            23: {"total": mass(exclusive), "pair1_only": mass(a & ~b), "pair2_only": mass(b & ~a)},
            24: {"full": mass(conflict), "shared": ratio(mass(conflict), shared_mass, epsilon)},
            25: fraction(a | b),
            26: {"active": overlap[conflict].sum().item(), "raw": raw},
            27: l1e,
            28: ne,
            29: sde,
            30: {"l1": ratio(2 * raw, denom, epsilon), "l2": 1 - 2 * ne / (nx + ny) if nx + ny > epsilon else None},
            31: (weights * (x + y) * 0.5).sum().item(),
            43: (weights * (x - y).square()).sum().item() / 4,
        }
    )
    if candidate_geometry:
        out[9] = {}
        for label, vector in (("pair1", x), ("pair2", y), ("ensemble", ensemble)):
            absolute = vector.abs()
            total = absolute.sum().item()
            if total <= epsilon:
                hhi = entropy = None
            else:
                probabilities = absolute / total
                hhi = probabilities.square().sum().item()
                entropy = (
                    1 + torch.special.xlogy(probabilities, probabilities).sum().item() / math.log(vector.numel())
                    if vector.numel() > 1 else None
                )
            out[9].update({f"{label}.hhi": hhi, f"{label}.normalized_entropy_complement": entropy})
        weighted_x, weighted_y = weights.sqrt() * x, weights.sqrt() * y
        norm_x, norm_y = weighted_x.norm().item(), weighted_y.norm().item()
        out[11] = ratio(weighted_x.dot(weighted_y).item(), norm_x * norm_y) if min(norm_x, norm_y) > epsilon else None
        out[14] = ratio(out[13], nx + ny, epsilon)
    return dict(sorted(out.items()))


def reward_sample_metrics(reward, response_mask):
    """Keep both candidate and state definitions of dictionary #35–37."""
    if reward.ndim != 3 or response_mask.shape != reward.shape[:2] or response_mask.dtype != torch.bool:
        raise ValueError("Expected candidate reward [B,T,K] and boolean response mask [B,T]")
    valid = reward.detach()[response_mask].double()
    if not torch.isfinite(valid).all():
        raise ValueError("Non-finite valid reward sample")
    result = {}
    for unit, values in (("candidate", valid.flatten()), ("state", valid.sum(dim=-1))):
        result[unit] = {
            "count": values.numel(),
            35: values.mean().item() if values.numel() else None,
            36: values.std(unbiased=False).item() if values.numel() else None,
            37: (values > 0).double().mean().item() if values.numel() else None,
        }
    return result


_RISK_CHUNK_SIZE = 262144
_SUPPORT_LOG_EDGES = np.log(np.array([1e-5, 1e-4, 1e-3, 1e-2])).astype(np.float32)
_SUPPORT_BUCKETS = ("lt_1e-5", "1e-5_to_1e-4", "1e-4_to_1e-3", "1e-3_to_1e-2", "ge_1e-2")


def weak_to_strong_reward(shifts, aggregation):
    values = iter(shifts.values())
    combined = next(values).clone()
    for value in values:
        combined.add_(value)
    return combined.div_(len(shifts)) if aggregation == "average" else combined


def _reward_moments(values):
    mean = float(values.mean(dtype=np.float64))
    squared_sum = fourth_sum = 0.0
    for start in range(0, values.size, _RISK_CHUNK_SIZE):
        centered = values[start:start + _RISK_CHUNK_SIZE].astype(np.float64) - mean
        squared = np.square(centered)
        squared_sum += float(squared.sum())
        fourth_sum += float(np.square(squared).sum())
    variance = squared_sum / values.size
    moments = {"mean": mean, "std": math.sqrt(variance)}
    if variance > 0:
        moments["kurtosis"] = (fourth_sum / values.size) / variance**2 - 3.0
    return moments


def _extreme_reward_ratios(magnitudes):
    return {f"abs_gt_{edge}_ratio": float((magnitudes > edge).mean()) for edge in (3, 5, 10)}


def _reward_tail_risk(rewards):
    finite = rewards[np.isfinite(rewards)]
    metrics = {"count": finite.size, "invalid_count": rewards.size - finite.size}
    if finite.size:
        magnitudes = np.abs(finite)
        metrics.update(_reward_moments(finite))
        quantiles = np.quantile(magnitudes, (0.5, 0.95, 0.99, 0.999))
        metrics.update(zip(("abs_p50", "abs_p95", "abs_p99", "abs_p99_9"), map(float, quantiles), strict=True))
        if quantiles[0] > 0:
            metrics["abs_p99_over_p50"] = float(quantiles[2] / quantiles[0])
        metrics.update(_extreme_reward_ratios(magnitudes))
    return metrics


def _off_support_risk(rewards, log_support, student_log_probs):
    bucket_ids = np.searchsorted(_SUPPORT_LOG_EDGES, log_support, side="right")
    finite = np.isfinite(rewards) & np.isfinite(log_support) & np.isfinite(student_log_probs)
    metrics = {"invalid_count": int((~finite).sum())}
    for bucket_id, label in enumerate(_SUPPORT_BUCKETS):
        selected = finite & (bucket_ids == bucket_id)
        magnitudes = np.abs(rewards[selected])
        metrics[f"{label}/count"] = magnitudes.size
        if magnitudes.size:
            moments = _reward_moments(magnitudes)
            student_probability = np.exp(student_log_probs[selected].astype(np.float64))
            metrics[f"{label}/student_probability_mean"] = float(student_probability.mean())
            metrics[f"{label}/abs_mean"] = moments["mean"]
            metrics[f"{label}/abs_p99"] = float(np.quantile(magnitudes, 0.99))
            if "kurtosis" in moments:
                metrics[f"{label}/abs_kurtosis"] = moments["kurtosis"]
            metrics.update({f"{label}/{key}": value for key, value in _extreme_reward_ratios(magnitudes).items()})
    return metrics


def _teacher_dominance(rewards):
    size = next(iter(rewards.values())).size
    dominance = np.empty(size, dtype=np.float64)
    for start in range(0, size, _RISK_CHUNK_SIZE):
        rows = slice(start, start + _RISK_CHUNK_SIZE)
        magnitudes = np.abs(np.stack([values[rows] for values in rewards.values()]))
        dominance[rows] = magnitudes.max(axis=0) / (magnitudes.sum(axis=0, dtype=np.float64) + 1e-8)
    finite = dominance[np.isfinite(dominance)]
    metrics = {"count": finite.size, "invalid_count": size - finite.size}
    if finite.size:
        p95, p99 = np.quantile(finite, (0.95, 0.99))
        metrics.update(
            mean=float(finite.mean()), p95=float(p95), p99=float(p99),
            gt_0_5_ratio=float((finite > 0.5).mean()), gt_0_8_ratio=float((finite > 0.8).mean()),
        )
    return metrics


def weak_to_strong_risk_metrics(shifts, combined, teacher_log_probs, rollout, sampled_student_log_probs, aggregation):
    """Summarize raw rewards separately for scored Top-K and sampled response actions."""
    mask = rollout.response_mask
    sampled_shifts = {
        name: post[..., -1][mask] - pre[..., -1][mask] for name, (post, pre) in teacher_log_probs.items()
    }
    scopes = (
        ("topk", shifts, combined, rollout.student_log_probs, slice(0, -1)),
        ("sampled", sampled_shifts, weak_to_strong_reward(sampled_shifts, aggregation),
         sampled_student_log_probs, -1),
    )
    metrics = {}
    for scope, deltas, aggregate, student_log_probs, columns in scopes:
        prefix = f"weak_to_strong/{scope}"
        student = student_log_probs.detach().float().cpu()[mask].numpy().reshape(-1)
        rewards = {name: value.numpy().reshape(-1) for name, value in deltas.items()}
        for name, values in (*rewards.items(), ("ensemble", aggregate.numpy().reshape(-1))):
            metrics.update({f"{prefix}/tail/{name}/{k}": v for k, v in _reward_tail_risk(values).items()})
        for name, (post, pre) in teacher_log_probs.items():
            log_support = torch.maximum(post[..., columns][mask], pre[..., columns][mask]).numpy().reshape(-1)
            metrics.update({
                f"{prefix}/off_support/{name}/{k}": v
                for k, v in _off_support_risk(rewards[name], log_support, student).items()
            })
        metrics.update({f"{prefix}/dominance/{k}": v for k, v in _teacher_dominance(rewards).items()})
    return metrics


def implicit_reward_metrics(teacher_rewards, average_reward, *, include_geometry=False):
    """Summarize aligned unweighted log-ratios over valid [state, candidate] coordinates."""
    sources = {name: reward.detach().cpu().numpy() for name, reward in teacher_rewards.items()}
    average = average_reward.detach().cpu().numpy()
    if average.ndim != 2 or not average.size or any(reward.shape != average.shape for reward in sources.values()):
        raise ValueError("Expected nonempty aligned implicit rewards")

    metrics = {}
    percentiles = (1, 5, 50, 95, 99)
    for name, reward in (*sources.items(), ("average", average)):
        prefix = f"implicit_reward/{name}"
        metrics[f"{prefix}/mean"] = float(reward.mean(dtype=np.float64))
        metrics[f"{prefix}/std"] = float(reward.std(dtype=np.float64))
        for percentile, value in zip(percentiles, np.percentile(reward, percentiles), strict=True):
            metrics[f"{prefix}/p{percentile}"] = float(value)
    if include_geometry and len(sources) > 1:
        metrics.update(_implicit_reward_geometry(sources))
    return metrics


_REWARD_GEOMETRY_CHUNK_SIZE = 4096
_EIR_GEOMETRY_MIN_NORM = 1e-6
_EIR_PAIRS = tuple(combinations(map(int, EIR_THREE_TEACHERS), 2))
_EIR_GEOMETRY_FIELDS = (
    "centered_cosine", "angle_a_deg", "angle_b_deg", "absolute_angle_difference_deg",
    "reward_norm_a", "reward_norm_b", "averaged_reward_norm",
)


def rq1_reward_metrics(rewards, weighted_rewards):
    """Summarize the reward actually sent into the Direct-OPD objective."""
    raw = rewards.detach().cpu().numpy()
    centered_norm_sum = 0.0
    weighted_norm_sum = 0.0
    for start in range(0, len(raw), _REWARD_GEOMETRY_CHUNK_SIZE):
        rows = slice(start, start + _REWARD_GEOMETRY_CHUNK_SIZE)
        centered = _center_candidate_scores(raw[rows].astype(np.float64))
        centered_norm_sum += np.linalg.norm(centered, axis=-1).sum().item()
        weighted_norm_sum += weighted_rewards[rows].double().norm(dim=-1).sum().item()
    mean = float(raw.mean(dtype=np.float64))
    std = float(raw.std(dtype=np.float64))
    p90, p99, p999 = np.quantile(np.abs(raw), (0.90, 0.99, 0.999))
    return {
        "rq1/reward/mean": mean,
        "rq1/reward/std": std,
        "rq1/reward/rms": math.hypot(mean, std),
        "rq1/reward/centered_l2_norm_mean": centered_norm_sum / len(raw),
        "rq1/reward/abs_p90": float(p90),
        "rq1/reward/abs_p99": float(p99),
        "rq1/reward/abs_p99_9": float(p999),
        "rq1/reward/student_weighted_mean": weighted_rewards.sum(dim=-1).mean().item(),
        "rq1/reward/student_weighted_l2_norm_mean": weighted_norm_sum / len(raw),
    }


def project_teacher_reward(anchor, added, *, component, collect_metrics):
    """Split the added reward into two components whose sum recovers the original reward."""
    if anchor.ndim != 2 or anchor.shape != added.shape or not anchor.numel():
        raise ValueError("Reward projection requires nonempty, aligned [state, candidate] rewards")
    reward = torch.empty_like(anchor, dtype=torch.float32)
    totals = Counter()
    alpha_samples = []
    min_squared_norm = _EIR_GEOMETRY_MIN_NORM**2
    for start in range(0, len(anchor), _REWARD_GEOMETRY_CHUNK_SIZE):
        rows = slice(start, start + _REWARD_GEOMETRY_CHUNK_SIZE)
        raw_anchor = anchor[rows].double()
        raw_added = added[rows].double()
        added_mean = raw_added.mean(dim=-1, keepdim=True)
        q = _center_candidate_scores(raw_anchor)
        d = raw_added - added_mean
        q_squared_norm = q.square().sum(dim=-1)
        dot = (q * d).sum(dim=-1)
        has_anchor = q_squared_norm > min_squared_norm
        # Keep the entire centered added signal in the residual when the anchor direction is unreliable.
        alpha = (dot / q_squared_norm.clamp_min(min_squared_norm)).masked_fill_(~has_anchor, 0.0)
        parallel = alpha[:, None] * q
        orthogonal = d - parallel
        selected = parallel if component == "parallel" else orthogonal
        # Both arms share the same offset and together add exactly one full DeepMath reward.
        reward[rows] = 0.5 * (raw_anchor + selected) + 0.25 * added_mean
        if not collect_metrics:
            continue

        added_norm = d.norm(dim=-1)
        parallel_norm = parallel.norm(dim=-1)
        orthogonal_norm = orthogonal.norm(dim=-1)
        totals["deepmath_norm"] += added_norm.sum().item()
        totals["parallel_norm"] += parallel_norm.sum().item()
        totals["orthogonal_norm"] += orthogonal_norm.sum().item()
        totals["reward_norm"] += reward[rows].double().norm(dim=-1).sum().item()
        totals["near_zero_anchor_count"] += (~has_anchor).sum().item()
        alpha_samples.append(alpha[has_anchor])

        has_added = added_norm > 0
        totals["added_count"] += has_added.sum().item()
        totals["parallel_ratio"] += (parallel_norm[has_added] / added_norm[has_added]).sum().item()
        totals["orthogonal_ratio"] += (orthogonal_norm[has_added] / added_norm[has_added]).sum().item()

        valid = has_anchor & (added_norm > _EIR_GEOMETRY_MIN_NORM)
        valid_dot = dot[valid]
        cosine = (valid_dot / (q_squared_norm[valid].sqrt() * added_norm[valid])).clamp(-1, 1)
        totals["cosine_count"] += valid_dot.numel()
        totals["cosine"] += cosine.sum().item()
        totals["abs_cosine"] += cosine.abs().sum().item()
        totals["positive"] += (valid_dot > 0).sum().item()
        totals["negative"] += (valid_dot < 0).sum().item()

    if not collect_metrics:
        return reward, {}

    raw = reward.detach().cpu().numpy()
    p90, p99, p999 = np.quantile(raw, (0.90, 0.99, 0.999))
    geometry = "reward_projection/geometry"
    state_count = len(anchor)
    stats = {
        f"{geometry}/deepmath_l2_norm_mean": totals["deepmath_norm"] / state_count,
        f"{geometry}/parallel_l2_norm_mean": totals["parallel_norm"] / state_count,
        f"{geometry}/orthogonal_l2_norm_mean": totals["orthogonal_norm"] / state_count,
        f"{geometry}/near_zero_anchor_ratio": totals["near_zero_anchor_count"] / state_count,
        f"{geometry}/undefined_cosine_ratio": 1 - totals["cosine_count"] / state_count,
        "reward_projection/reward/l2_norm_mean": totals["reward_norm"] / state_count,
        "reward_projection/reward/mean": float(raw.mean(dtype=np.float64)),
        "reward_projection/reward/std": float(raw.std(dtype=np.float64)),
        "reward_projection/reward/p90": float(p90),
        "reward_projection/reward/p99": float(p99),
        "reward_projection/reward/p99_9": float(p999),
    }
    if added_count := totals["added_count"]:
        stats[f"{geometry}/parallel_l2_ratio_mean"] = totals["parallel_ratio"] / added_count
        stats[f"{geometry}/orthogonal_l2_ratio_mean"] = totals["orthogonal_ratio"] / added_count
    if cosine_count := totals["cosine_count"]:
        stats.update({
            f"{geometry}/centered_cosine_mean": totals["cosine"] / cosine_count,
            f"{geometry}/abs_centered_cosine_mean": totals["abs_cosine"] / cosine_count,
            f"{geometry}/parallel_positive_ratio": totals["positive"] / cosine_count,
            f"{geometry}/parallel_negative_ratio": totals["negative"] / cosine_count,
            f"{geometry}/parallel_zero_ratio": 1 - (totals["positive"] + totals["negative"]) / cosine_count,
        })
    alpha = torch.cat(alpha_samples).detach().cpu().numpy()
    if alpha.size:
        p05, p25, median, p75, p95, p99 = np.quantile(alpha, (0.05, 0.25, 0.50, 0.75, 0.95, 0.99))
        stats.update({
            "reward_projection/alpha/mean": float(alpha.mean()),
            "reward_projection/alpha/median": float(median),
            "reward_projection/alpha/p05": float(p05),
            "reward_projection/alpha/p25": float(p25),
            "reward_projection/alpha/p75": float(p75),
            "reward_projection/alpha/p95": float(p95),
            "reward_projection/alpha/p99": float(p99),
            "reward_projection/alpha/reversal_ratio": float((alpha < -1).mean()),
        })
    return reward, stats


def three_teacher_eir_reward(shifts, average, *, select):
    """Compute FP32 pair geometry and return the raw training reward and batch totals."""
    totals = Counter(state_count=len(average))
    reward = average.clone() if select else average
    eps = _EIR_GEOMETRY_MIN_NORM
    for start in range(0, len(average), _REWARD_GEOMETRY_CHUNK_SIZE):
        end = start + _REWARD_GEOMETRY_CHUNK_SIZE
        reward_chunk = reward[start:end]
        raw = {teacher: scores[start:end].float() for teacher, scores in shifts.items()}
        centered = {teacher: _center_candidate_scores(scores) for teacher, scores in raw.items()}
        norms = {teacher: scores.norm(dim=-1) for teacher, scores in centered.items()}
        unit = {teacher: scores / norms[teacher].clamp_min(eps)[:, None] for teacher, scores in centered.items()}
        pair_values, pair_valid = [], []
        for a, b in _EIR_PAIRS:
            merged = 0.5 * centered[a] + 0.5 * centered[b]
            merged_norm = merged.norm(dim=-1)
            merged_unit = merged / merged_norm.clamp_min(eps)[:, None]
            cosine = (unit[a] * unit[b]).sum(dim=-1).clamp(-1, 1)
            angle_a = torch.rad2deg((merged_unit * unit[a]).sum(dim=-1).clamp(-1, 1).acos())
            angle_b = torch.rad2deg((merged_unit * unit[b]).sum(dim=-1).clamp(-1, 1).acos())
            values = torch.stack((
                cosine, angle_a, angle_b, (angle_a - angle_b).abs(), norms[a], norms[b], merged_norm,
            ), dim=-1)
            valid = (values[:, 4:] > eps).all(dim=-1) & values.isfinite().all(dim=-1)
            pair_values.append(values)
            pair_valid.append(valid)

        if select:
            valid = torch.stack(pair_valid, dim=1)
            costs = torch.stack([values[:, 3] for values in pair_values], dim=1)
            # argmin returns the first minimum in the fixed ascending Pair ID order.
            chosen = costs.masked_fill(~valid, torch.inf).argmin(dim=1)
            fallback = ~valid.any(dim=1)
            totals["fallback_count"] += fallback.sum().item()

        for index, ((a, b), values, valid) in enumerate(zip(_EIR_PAIRS, pair_values, pair_valid, strict=True)):
            prefix = f"pair_{a}{b}"
            groups = {"all": valid}
            if select:
                selected = (chosen == index) & ~fallback
                groups["selected"] = selected
                reward_chunk[selected] = 0.5 * raw[a][selected] + 0.5 * raw[b][selected]
            for scope, mask in groups.items():
                totals[f"{prefix}/{scope}_count"] += mask.sum().item()
                sums = values[mask].sum(dim=0, dtype=torch.float64).tolist()
                for field, value in zip(_EIR_GEOMETRY_FIELDS, sums, strict=True):
                    totals[f"{prefix}/{scope}_sum_{field}"] += value
    return reward, totals


def summarize_three_teacher_geometry(totals, *, select):
    """Summarize observations from state-weighted counts and sums."""
    state_count = totals.get("state_count", 0)
    summary = {"state_count": state_count, "pairs": {}}
    if select:
        fallback = totals.get("fallback_count", 0)
        summary.update(fallback_count=fallback, fallback_ratio=fallback / state_count if state_count else None)
    for a, b in _EIR_PAIRS:
        prefix = f"pair_{a}{b}"
        valid = totals.get(f"{prefix}/all_count", 0)
        pair = {
            "valid_count": valid,
            "invalid_geometry_ratio": (state_count - valid) / state_count if state_count else None,
        }
        for scope in ("all", "selected") if select else ("all",):
            count = totals.get(f"{prefix}/{scope}_count", 0)
            if scope == "selected":
                pair.update(selected_count=count, selection_ratio=count / state_count if state_count else None)
            sums = {field: totals.get(f"{prefix}/{scope}_sum_{field}", 0.0) for field in _EIR_GEOMETRY_FIELDS}
            pair[f"{scope}_sums"] = sums
            pair.update({f"{scope}_mean_{field}": value / count if count else None for field, value in sums.items()})
        summary["pairs"][f"{a}{b}"] = pair
    return summary


def _center_candidate_scores(scores):
    return scores - scores.mean(axis=-1, keepdims=True)


def _cosine_terms(left, right):
    return (left * right).sum(axis=-1), np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)


def state_centered_cosines(left, right):
    """One signed cosine per valid state, NaN for a zero-norm centered vector."""
    if left.ndim != 2 or left.shape != right.shape:
        raise ValueError("Expected aligned Teacher rewards with shape [state, candidate]")
    x, y = (scores.detach().cpu().numpy() for scores in (left, right))
    cosines = np.full(x.shape[0], np.nan, dtype=np.float64)
    for start in range(0, x.shape[0], _REWARD_GEOMETRY_CHUNK_SIZE):
        rows = slice(start, start + _REWARD_GEOMETRY_CHUNK_SIZE)
        numerator, denominator = _cosine_terms(
            _center_candidate_scores(x[rows].astype(np.float64)),
            _center_candidate_scores(y[rows].astype(np.float64)),
        )
        np.divide(numerator, denominator, out=cosines[rows], where=denominator > 0)
    return cosines


def mean_euclidean_distance(left, right):
    """Mean state-wise L2 distance between the original Top-K implicit rewards."""
    distance_sum = 0.0
    for start in range(0, len(left), _REWARD_GEOMETRY_CHUNK_SIZE):
        rows = slice(start, start + _REWARD_GEOMETRY_CHUNK_SIZE)
        diff = left[rows].double() - right[rows].double()
        distance_sum += torch.linalg.vector_norm(diff, dim=-1).sum().item()
    return distance_sum / len(left)


def centered_cosine_below(left, right, threshold):
    return torch.from_numpy(state_centered_cosines(left, right) < threshold)


def _implicit_reward_geometry(sources):
    names = tuple(sources)
    rewards = tuple(sources.values())
    state_count, top_k = rewards[0].shape
    pairs = tuple(combinations(range(len(names)), 2))
    totals = defaultdict(float)
    counts = defaultdict(int)
    variance_sum = 0.0

    def add_ratios(key, numerator, denominator):
        valid = denominator > 0
        totals[key] += np.divide(numerator[valid], denominator[valid]).sum()
        counts[key] += np.count_nonzero(valid)

    for start in range(0, state_count, _REWARD_GEOMETRY_CHUNK_SIZE):
        rows = slice(start, start + _REWARD_GEOMETRY_CHUNK_SIZE)
        raw = np.stack([reward[rows] for reward in rewards]).astype(np.float64)
        centered = _center_candidate_scores(raw)
        variance_sum += raw.var(axis=0).sum()
        for i, j in pairs:
            prefix = f"reward_geometry/{names[i]}__{names[j]}"
            x_sign, y_sign = np.sign(raw[i]), np.sign(raw[j])
            both_nonzero = (x_sign != 0) & (y_sign != 0)
            key = f"{prefix}/sign_agreement_ratio"
            totals[key] += np.count_nonzero((x_sign == y_sign) & both_nonzero)
            counts[key] += np.count_nonzero(both_nonzero)
            for mode, reward in (("raw", raw), ("centered", centered)):
                x, y = reward[i], reward[j]
                add_ratios(f"{prefix}/{mode}_cosine_similarity", *_cosine_terms(x, y))
                absolute_total = np.abs(x).sum(axis=-1) + np.abs(y).sum(axis=-1)
                add_ratios(
                    f"{prefix}/{mode}_cancellation_ratio",
                    np.maximum(absolute_total - np.abs(x + y).sum(axis=-1), 0.0),
                    absolute_total,
                )

    metrics = {key: float(total / counts[key]) for key, total in totals.items() if counts[key]}
    metrics["reward_geometry/across_teachers_variance"] = float(variance_sum / (state_count * top_k))
    return metrics


def validation_metrics_at_32(per_prompt):
    """Summarize correctness with equal weight per prompt using the observed 32 draws."""
    by_benchmark = defaultdict(list)
    for (benchmark, _), mean in per_prompt.items():
        by_benchmark[str(benchmark).lower()].append(mean)

    metrics = {}
    for benchmark, means in by_benchmark.items():
        metrics[f"val/{benchmark}/avg@32"] = math.fsum(means) / len(means)
        metrics[f"val/{benchmark}/pass@32"] = sum(mean > 0 for mean in means) / len(means)

    aime = ("val/aime24/avg@32", "val/aime25/avg@32")
    if all(key in metrics for key in aime):
        metrics["val/aime24_aime25/avg@32"] = math.fsum(metrics[key] for key in aime) / len(aime)
    return metrics


def downstream_metrics(samples: Mapping[int, bool], sample_indices: Sequence[int]) -> dict:
    if not sample_indices or len(set(sample_indices)) != len(sample_indices):
        raise ValueError("Expected nonempty unique registered Sample Indices")
    return {
        38: PENDING_DEFINITION,
        39: PENDING_DEFINITION,
        40: sum(samples[i] for i in sample_indices) / len(sample_indices)
        if all(i in samples and type(samples[i]) is bool for i in sample_indices)
        else None,
        41: PENDING_DEFINITION,
        42: PENDING_DEFINITION,
    }


def downstream_metric_variants(
    samples, indices, *, pass1_index=None, pass1_empirical=False, pass_k=None, fixed_pass_indices=None,
    answers=None, validity=None, vote=None, tie=None,
):
    """Compute explicitly selected downstream variants on a registered sample pool."""
    result = downstream_metrics(samples, indices)
    complete = result[40] is not None
    if pass1_empirical:
        result[38] = result[40]
    elif pass1_index is not None:
        result[38] = int(samples[pass1_index]) if complete and pass1_index in indices else None
    if pass_k is not None:
        result[39] = None
        if complete and 1 <= pass_k <= len(indices):
            if fixed_pass_indices is None:
                misses = len(indices) - sum(samples[index] for index in indices)
                result[39] = 1 - math.comb(misses, pass_k) / math.comb(len(indices), pass_k)
            elif (
                len(set(fixed_pass_indices)) == len(fixed_pass_indices) == pass_k
                and set(fixed_pass_indices) <= set(indices)
            ):
                result[39] = int(any(samples[index] for index in fixed_pass_indices))
    if validity is not None:
        eligibility_known = all(index in validity and type(validity[index]) is bool for index in indices)
        result[42] = sum(validity[index] for index in indices) / len(indices) if eligibility_known else None
    if vote is not None:
        if vote not in ("majority", "plurality") or tie not in ("na", "incorrect", "lowest_sample_id"):
            raise ValueError("Register the vote and tie rules")
        result[41] = None
        if complete and validity is not None and eligibility_known and answers is not None:
            valid = [index for index in indices if validity[index]]
            if valid and all(isinstance(answers.get(index), str) and answers[index] for index in valid):
                counts = Counter(answers[index] for index in valid)
                top_count = max(counts.values())
                if vote == "majority" and top_count * 2 <= len(valid):
                    result[41] = 0
                else:
                    winners = {answer for answer, count in counts.items() if count == top_count}
                    if len(winners) == 1 or tie == "lowest_sample_id":
                        winner = answers[min(index for index in valid if answers[index] in winners)]
                        labels = {samples[index] for index in valid if answers[index] == winner}
                        result[41] = int(labels.pop()) if len(labels) == 1 else None
                    elif tie == "incorrect":
                        result[41] = 0
    return result


def student_distribution_metrics(current_logp, initial_logp, previous_logp=None):
    """Full-vocabulary variants on one shared state, current || reference."""
    def distribution(values):
        logp = torch.as_tensor(values, dtype=torch.float64)
        if logp.ndim != 1 or not logp.numel() or logp.isnan().any() or logp.isposinf().any():
            raise ValueError("Expected a valid one-dimensional log distribution")
        if not math.isclose(logp.logsumexp(0).item(), 0, abs_tol=2e-5):
            raise ValueError("Expected a normalized full-vocabulary log distribution")
        return logp

    current, initial = distribution(current_logp), distribution(initial_logp)

    def kl(reference):
        if reference.shape != current.shape:
            raise ValueError("Student checkpoint vocabularies differ")
        support = current.isfinite()
        if not reference[support].isfinite().all():
            return None
        return max(0.0, (current[support].exp() * (current[support] - reference[support])).sum().item())

    def entropy(logp):
        finite = logp[logp.isfinite()]
        return -(finite.exp() * finite).sum().item()

    initial_kl = kl(initial)
    adjacent_kl = None if previous_logp is None else kl(distribution(previous_logp))
    return {32: initial_kl, 33: entropy(current) - entropy(initial), 34: adjacent_kl}


def validate_eval_schedule(prompt_ids, sample_indices, seeds, scores, *, expected=32, registration=None):
    rows = defaultdict(dict)
    for prompt, index, seed, score in zip(prompt_ids, sample_indices, seeds, scores, strict=True):
        if type(index) is not int or type(seed) is not int or index in rows[prompt] or not math.isfinite(score):
            raise ValueError(f"Duplicate index or invalid score for {prompt}")
        rows[prompt][index] = seed
    if not rows or any(
        set(samples) != set(range(expected)) or len(set(samples.values())) != expected for samples in rows.values()
    ):
        raise ValueError("Incomplete evaluation schedule or duplicate derived seed")
    # Paired checkpoints must share one schedule; within a run the same index has the same seed.
    schedules = {tuple(samples[index] for index in range(expected)) for samples in rows.values()}
    if len(schedules) != 1:
        raise ValueError("Evaluation seeds differ between prompt schedules")
    if registration is not None:
        registered_prompts, registered_seeds = registration
        if rows.keys() != registered_prompts or schedules != {registered_seeds}:
            raise ValueError("Evaluation prompts or request seed schedule differ from the registered split")


def stable_prompt_key(source, messages):
    ordered = [(message["role"], message["content"]) for message in messages]
    payload = json.dumps((str(source), ordered), ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def official_eval_results(prompt_keys, benchmarks, indices, correctness):
    prompts = {}
    for key, benchmark, index, correct in zip(prompt_keys, benchmarks, indices, correctness, strict=True):
        group = prompts.setdefault((benchmark, key), {})
        if index in group or type(correct) is not bool:
            raise ValueError("Expected one official binary correctness label per prompt and sample")
        group[index] = correct
    if not prompts or any(set(group) != set(range(32)) for group in prompts.values()):
        raise ValueError("Mean@32 needs all registered responses for each prompt")
    return {key: downstream_metrics(group, range(32))[40] for key, group in prompts.items()}


@dataclass(frozen=True)
class Observation:
    prompt: str
    response: str
    state: int
    value: float | None


def summarize_hierarchy(observations: Sequence[Observation]) -> dict:
    """Equal weighting of children at every level; missing children remain in availability."""
    hierarchy = {}
    for item in observations:
        states = hierarchy.setdefault(item.prompt, {}).setdefault(item.response, {})
        if item.state in states:
            raise ValueError("Duplicate state in metric report")
        states[item.state] = item.value

    def summary(values):
        valid = [value for value in values if value is not None and math.isfinite(value)]
        if not valid:
            return dict(
                mean=None,
                sd=None,
                median=None,
                p90=None,
                p95=None,
                valid=0,
                total=len(values),
                na_ratio=1.0 if values else None,
            )
        v = torch.tensor(valid, dtype=torch.float64)
        median, p90, p95 = torch.quantile(v, v.new_tensor([0.5, 0.9, 0.95])).tolist()
        return dict(
            mean=v.mean().item(),
            sd=v.std(unbiased=False).item(),
            median=median,
            p90=p90,
            p95=p95,
            valid=len(valid),
            total=len(values),
            na_ratio=1 - len(valid) / len(values),
        )

    response = {p: {r: summary(list(s.values())) for r, s in rows.items()} for p, rows in hierarchy.items()}
    prompt = {p: summary([r["mean"] for r in rows.values()]) for p, rows in response.items()}
    return {"response": response, "prompt": prompt, "dataset": summary([row["mean"] for row in prompt.values()])}
