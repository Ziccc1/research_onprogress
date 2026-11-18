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

"""Offline Direct-OPD research metrics. No metric participates in training."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

PENDING_DEFINITION = "PENDING_DEFINITION"
PENDING = frozenset({9, 11, 14, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42})
METRIC_IDS = tuple(range(1, 44))


def state_metrics(d1, d2, q, *, tau: float, epsilon: float, candidate_geometry=False) -> dict:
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

    def magnitudes(v):
        return (v.abs().sum().item(), v.norm().item(), v.std(unbiased=False).item())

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
    raw_conflict = ((x > 0) & (y < 0)) | ((x < 0) & (y > 0))
    conflict = shared & raw_conflict
    overlap = weights * torch.minimum(x.abs(), y.abs())
    l1x, nx, sdx = magnitudes(x)
    l1y, ny, sdy = magnitudes(y)
    l1e, ne, sde = magnitudes((x + y) * 0.5)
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
    subsets = (positive, negative, positive | negative)
    labels = ("positive", "negative", "total")
    out = dict.fromkeys(METRIC_IDS)
    out.update(dict.fromkeys(PENDING, PENDING_DEFINITION))
    out.update({number: [row[number] for row in individual] for number in range(1, 9)})
    out.update(
        {
            10: x.dot(y).item() / (nx * ny + epsilon) if min(nx, ny) > epsilon else None,
            12: ratio(rx.dot(ry).item(), rx.norm().item() * ry.norm().item()),
            13: (x - y).norm().item(),
            15: nx / (ny + epsilon) if ny > epsilon else None,
            16: {
                label: ratio(mask.sum().item(), shared.sum().item())
                for label, mask in zip(labels, subsets, strict=True)
            },
            17: {label: ratio(mass(mask), mass(shared), epsilon) for label, mask in zip(labels, subsets, strict=True)},
            18: fraction(shared),
            19: {"total": fraction(exclusive), "pair1_only": fraction(a & ~b), "pair2_only": fraction(b & ~a)},
            20: {"full": fraction(conflict), "shared": ratio(conflict.sum().item(), shared.sum().item())},
            21: fraction(inactive),
            22: mass(shared),
            23: {"total": mass(exclusive), "pair1_only": mass(a & ~b), "pair2_only": mass(b & ~a)},
            24: {"full": mass(conflict), "shared": ratio(mass(conflict), mass(shared), epsilon)},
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
        for label, vector in (("pair1", x), ("pair2", y), ("ensemble", (x + y) * 0.5)):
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


def training_research_metrics(report, rollout, tensors, *, tau, epsilon, max_states):
    """Summarize a complete score report without changing its tensors or order."""
    mask = rollout.response_mask
    weights = rollout.student_q[mask]
    states, width = weights.shape
    result = {"research/valid_states": states, "research/valid_candidates": states * width}
    for unit, row in reward_sample_metrics(tensors["rm_scores"], mask).items():
        for key, value in row.items():
            if value is not None:
                result[f"research/{unit}_reward/{key}"] = value

    pair_ids = tuple(next(iter(report.values())))
    shifts = {
        f"pair{pair}": torch.tensor(
            [row[pair]["shift"] for row in report.values()], dtype=weights.dtype
        ).view_as(weights)
        for pair in pair_ids
    }
    if len(shifts) == 2:
        shifts["ensemble"] = tensors["delta_log_ratio"][mask]
    for source, shift in shifts.items():
        result[f"research/{source}/8"] = (weights * shift.abs()).sum(-1).mean().item()
        result[f"research/{source}/weighted_reward_state_mean"] = (weights * shift).sum(-1).mean().item()

    if max_states and len(pair_ids) == 2:
        values = defaultdict(list)
        sampled = min(max_states, states)
        for idx in (i * states // sampled for i in range(sampled)):
            stats = state_metrics(
                shifts["pair1"][idx], shifts["pair2"][idx], weights[idx],
                tau=tau, epsilon=epsilon, candidate_geometry=True,
            )
            for number, value in stats.items():
                if value == PENDING_DEFINITION or number in (38, 39, 40, 41, 42):
                    continue
                if isinstance(value, list):
                    entries = {f"pair{i}": item for i, item in enumerate(value, 1)}
                else:
                    entries = value if isinstance(value, dict) else {"mean": value}
                for label, item in entries.items():
                    values[f"{number}/{label}"].append(item)
        result["research/periodic/sampled_states"] = sampled
        for key, items in values.items():
            valid = [value for value in items if value is not None]
            result[f"research/periodic/{key}/valid_states"] = len(valid)
            result[f"research/periodic/{key}/na_ratio"] = 1 - len(valid) / sampled
            if valid:
                result[f"research/periodic/{key}/state_mean"] = math.fsum(valid) / len(valid)
    return result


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


def distribution_jsd(p, q, token_ids, *, complete: bool, tolerance: float) -> float | None:
    """JSD on disjoint one-token events plus one residual bucket per model."""
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("Invalid probability tolerance")
    first, second = token_ids
    if not complete or not first or len(first) != len(second):
        return None
    if any(None in ids or len(set(ids)) != len(ids) for ids in token_ids):
        return None
    distributions = []
    for values in (p, q):
        v = torch.as_tensor(values, dtype=torch.float64)
        if v.shape != (len(first),) or not torch.isfinite(v).all() or (v < 0).any() or (v > 1).any():
            return None
        other = 1 - v.sum().item()
        if other < 0:
            return None
        distributions.append(torch.cat((v, v.new_tensor([other]))))
    p, q = distributions
    m = (p + q) / 2
    return sum((v[v > 0] * (v[v > 0] / m[v > 0]).log()).sum().item() for v in (p, q)) / 2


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
