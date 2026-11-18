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

"""Fixed-rollout diagnostics for the Student-Vocabulary baseline."""

import json
import math
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from uuid import uuid4

from .direct_opd_mapping import CONTRACT, TOP_K
from .direct_opd_metrics import (
    METRIC_IDS,
    PENDING,
    PENDING_DEFINITION,
    Observation,
    distribution_jsd,
    stable_prompt_key,
    state_metrics,
    summarize_hierarchy,
)
from .direct_opd_scoring import FrozenRollout, TeacherRPCError, configured_scorer, prepare_dense_reward, score_rollout

TRAINING_PAIRS = {"E1": ("1",), "E2": ("2",), "E3": ("1", "2")}


def worker_role(pair, side):
    return f"direct_opd_pair_{pair}_{side}"


def read_config(filename, *, arm=None):
    with open(filename, encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("contract") != CONTRACT or set(config["pairs"]) != {"1", "2"}:
        raise ValueError(f"Require {CONTRACT} and both registered Teacher Pairs")
    for key in ("prompts", "responses", "rpc_batch_size", "teacher_micro_batch_size", "max_input_tokens"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"Require positive integer {key}")
    if not math.isfinite(config["rpc_timeout"]) or config["rpc_timeout"] <= 0:
        raise ValueError("Require a positive scoring timeout")
    interval = config.get("metrics_interval", 0)
    max_states = config.get("metrics_max_states", 0)
    if (
        type(interval) is not int or interval < 0 or type(max_states) is not int or max_states < 0
        or bool(interval) != bool(max_states)
    ):
        raise ValueError("Enable periodic metrics using positive metrics_interval and metrics_max_states")
    tau, epsilon = config.get("tau"), config.get("epsilon")
    if interval and (
        type(tau) not in (int, float) or not math.isfinite(tau) or tau < 0
        or type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0
    ):
        raise ValueError("Periodic research metrics require the registered tau and epsilon")
    if arm is None:
        if not config["output"] or type(config.get("pilot_seed")) is not int:
            raise ValueError("Pilot needs an output filename and registered seed")
    else:
        if arm not in TRAINING_PAIRS:
            raise ValueError("Training arm must be E1, E2, or E3")
        config["registered_pairs"] = config["pairs"]
        config["pairs"] = {pair: config["pairs"][pair] for pair in TRAINING_PAIRS[arm]}
    return config


def frozen_from_batch(batch):
    tokens = batch.batch
    return FrozenRollout(
        tuple([dict(message) for message in row] for row in batch.non_tensor_batch["raw_prompt"]),
        tokens["responses"].detach().cpu(),
        tokens["response_mask"].detach().cpu().bool(),
        tokens["student_top_k_ids"].detach().cpu(),
        tokens["student_top_k_log_probs"].detach().float().cpu(),
    )


def _finite(value):
    return value if math.isfinite(value) else None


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


def _mechanism_measurements(measurements, state, candidates, complete, tau, epsilon, candidate_geometry):
    p, b, t = state
    if not complete:
        for name in ("pair1", "pair2", "cross_pre", "cross_post", "change"):
            measurements[f"jsd.{name}"].append(Observation(p, str(b), t, None))
        return
    stats = state_metrics(
        [row["pairs"][1]["shift"] for row in candidates],
        [row["pairs"][2]["shift"] for row in candidates],
        [row["q"] for row in candidates],
        tau=tau,
        epsilon=epsilon,
        candidate_geometry=candidate_geometry,
    )
    for number, value in stats.items():
        if isinstance(value, list):
            values = {f"{number}.pair{i}": item for i, item in enumerate(value, 1)}
        elif isinstance(value, dict):
            values = {f"{number}.{label}": item for label, item in value.items()}
        else:
            values = {} if value == PENDING_DEFINITION else {str(number): value}
        for name, item in values.items():
            measurements[name].append(Observation(p, str(b), t, item))
    jsd = {}
    configurations = {
        "pair1": ((1, "pre"), (1, "post")),
        "pair2": ((2, "pre"), (2, "post")),
        "cross_pre": ((1, "pre"), (2, "pre")),
        "cross_post": ((1, "post"), (2, "post")),
    }
    for label, ((lp, ls), (rp, rs)) in configurations.items():
        jsd[label] = distribution_jsd(
            [math.exp(row["pairs"][lp][ls]) for row in candidates],
            [math.exp(row["pairs"][rp][rs]) for row in candidates],
            (
                [row["pairs"][lp]["teacher_id"] for row in candidates],
                [row["pairs"][rp]["teacher_id"] for row in candidates],
            ),
            complete=True,
            tolerance=epsilon,
        )
    pre, post = jsd["cross_pre"], jsd["cross_post"]
    jsd["change"] = post - pre if pre is not None and post is not None else None
    for name, value in jsd.items():
        measurements[f"jsd.{name}"].append(Observation(p, str(b), t, value))


def diagnostic_summary(rows, *, prompts, responses, tau, epsilon, prompt_ids=(), candidate_geometry=False):
    states = defaultdict(list)
    for row in rows:
        b, t, _, _ = row["coordinate"]
        states[row["prompt"], b, t].append(row)
    levels = {}
    measurements = defaultdict(list)
    for scope, pairs in ((1, (1,)), (2, (2,)), ("joint", (1, 2))):
        coverage = {}
        response_flags = {}
        failures = Counter()
        complete_candidates = 0
        for (p, b, t), candidates in states.items():
            ok = [all(row["pairs"][pair]["supported"] for pair in pairs) for row in candidates]
            complete_candidates += sum(ok)
            complete = len(ok) == TOP_K and all(ok)
            mass = sum(
                row["q"] for row, valid in zip(candidates, ok, strict=True) if not valid and row["q"] is not None
            )
            coverage[p, b, t] = {
                "complete": complete,
                "scoring": sum(ok) / TOP_K,
                "mapping": sum(
                    all(row["pairs"][pair]["teacher_id"] is not None for pair in pairs) for row in candidates
                )
                / TOP_K,
                "unsupported_mass": mass if all(row["q"] is not None for row in candidates) else None,
            }
            response_flags[p, b] = response_flags.get((p, b), True) and complete
            for row in candidates:
                for pair in pairs:
                    result = row["pairs"][pair]
                    for failure in {result["failure"], result["pre_failure"], result["post_failure"]}:
                        if failure is not None:
                            failures[failure] += 1
            if scope == "joint":
                _mechanism_measurements(measurements, (p, b, t), candidates, complete, tau, epsilon, candidate_geometry)
        observed_responses = set(response_flags)
        for b, p in enumerate(prompt_ids):
            response_flags.setdefault((p, b), False)
        prompt_flags = defaultdict(list)
        for (p, _), valid in response_flags.items():
            prompt_flags[p].append(valid)
        levels[scope] = {
            "alignment": {
                name: summarize_hierarchy([Observation(p, str(b), t, row[name]) for (p, b, t), row in coverage.items()])
                for name in ("complete", "scoring", "mapping", "unsupported_mass")
            },
            "failure_counts": dict(failures),
            "expected_candidates": len(states) * TOP_K,
            "complete_candidates": complete_candidates,
            "complete_states": sum(row["complete"] for row in coverage.values()),
            "observed_states": len(coverage),
            "complete_responses": sum(response_flags.values()),
            "empty_responses": len(response_flags) - len(observed_responses),
            "complete_prompts": sum(len(v) == responses and all(v) for v in prompt_flags.values()),
            "planned_responses": prompts * responses,
            "planned_prompts": prompts,
        }
        if scope == "joint":
            missing = [Observation(p, str(b), t, None) for (p, b, t), row in coverage.items() if not row["complete"]]
            for name, items in measurements.items():
                if not name.startswith("jsd."):
                    items.extend(missing)
    available = {
        key.split(".")[0] for key, items in measurements.items() if any(row.value is not None for row in items)
    }
    return {
        "coverage": levels,
        "research": {
            i: PENDING_DEFINITION if i in PENDING else ("COMPUTED" if str(i) in available else "NO_INPUT_OR_NA")
            for i in METRIC_IDS
        },
        "summaries": {metric: summarize_hierarchy(items) for metric, items in measurements.items()},
    }


@contextmanager
def _diagnostic_stream(output):
    with output.open("x", encoding="utf-8") as stream:
        try:
            yield stream
        except Exception as exc:
            _write(stream, {"kind": "terminal", "status": "failed", "error": str(exc)})
            raise
        else:
            _write(stream, {"kind": "terminal", "status": "complete"})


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
        yield {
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


def write_failed_batch(root, step, rollout, report, exc, *, required_pairs):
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
        _write(stream, {"kind": "terminal", "status": "failed", "step": step, "error": str(exc)})


def run_pilot_batch(batch, config, adapters, workers, *, stop_group, load_receipts):
    from .direct_opd_admission import _sha256_file, source_identity

    scorer = configured_scorer(config, workers, stop_group)
    rollout = frozen_from_batch(batch)
    raw = batch.non_tensor_batch
    settings = [json.loads(value) for value in raw["dense_request_sampling"]]
    if len(settings) != len(rollout.messages) or not settings or any(value != settings[0] for value in settings):
        raise ValueError("Pilot needs identical observed generation settings for every request")
    if len(raw["dense_request_seed"]) != len(settings):
        raise ValueError("Pilot lacks actual seeds for all requests")
    sources = raw.get("data_source", ["unknown"] * len(rollout.messages))
    prompt_ids = [
        stable_prompt_key(source, messages) for source, messages in zip(sources, rollout.messages, strict=True)
    ]
    if len(set(prompt_ids)) != config["prompts"] or any(
        count != config["responses"] for count in Counter(prompt_ids).values()
    ):
        raise ValueError("The Pilot batch must contain the registered number of prompts and responses")
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with _diagnostic_stream(output) as stream:
        _write(
            stream,
            {
                "kind": "run",
                "contract": CONTRACT,
                "tokenizer_audit_sha256": config["tokenizer_audit"]["sha256"],
                "source_sha256": source_identity(),
                "pilot_dataset_sha256": _sha256_file(Path(config["dataset"])),
                "max_input_tokens": config["max_input_tokens"],
                "teacher_micro_batch_size": config["teacher_micro_batch_size"],
                "student_revision": config["student"]["revision"],
                "seed": config["pilot_seed"],
                "research_thresholds": {"tau": config["tau"], "epsilon": config["epsilon"]},
                "candidate_geometry_metrics": [9, 11, 14],
                "generation_settings": settings[0],
                "load_receipts": load_receipts,
                "eos_token_ids": batch.meta_info["direct_opd_eos_token_ids"],
            },
        )
        for row in response_records(rollout, prompt_ids):
            b = row["batch_row"]
            prompt = batch.batch["prompts"][b]
            prompt_mask = batch.batch["attention_mask"][b, :prompt.numel()].bool()
            row["prompt_token_ids"] = prompt[prompt_mask].tolist()
            row["data_source"] = str(sources[b])
            row["generation_finish_reason"] = str(raw["generation_finish_reason"][b])
            row["generated_token_count"] = int(raw["generated_token_count"][b])
            row["generated_token_ids"] = rollout.responses[b, : row["generated_token_count"]].tolist()
            row["sample_index"] = int(raw["dense_sample_index"][b])
            row["request_seed"] = int(raw["dense_request_seed"][b])
            _write(stream, row)
        started = monotonic()
        report = {}
        try:
            score_rollout(rollout, adapters, scorer, config, report=report)
        except TeacherRPCError as exc:
            for row in scoring_records(report, rollout, prompt_ids, required_pairs=adapters.keys()):
                _write(stream, row)
            _write_rpc_failure(stream, exc)
            raise
        rows = list(scoring_records(report, rollout, prompt_ids))
        for row in rows:
            _write(stream, row)
        summary = diagnostic_summary(
            rows,
            prompts=config["prompts"],
            responses=config["responses"],
            tau=config["tau"],
            epsilon=config["epsilon"],
            prompt_ids=prompt_ids,
            candidate_geometry=True,
        )
        if summary["coverage"]["joint"]["complete_prompts"] == config["prompts"]:
            reward = prepare_dense_reward(report, rollout, (1, 2))["rm_scores"]
            summary["dense_preview"] = {"shape": list(reward.shape), "requires_grad": reward.requires_grad}
        _write(stream, {
            "kind": "summary", "summary": summary, "scoring_seconds": monotonic() - started,
            "teacher_rpc_seconds": getattr(scorer, "rpc_seconds", {}),
        })
