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

"""State-wise Teacher scoring, original Student coordinates, and Dense reward assembly."""

from dataclasses import dataclass
from itertools import islice
from math import isfinite
from time import monotonic
from warnings import warn

import torch

from .direct_opd_config import S2D_DIRECT_IDS
from .direct_opd_mapping import TOP_K, MappingFailure, _digest


@dataclass(frozen=True, slots=True)
class CandidateKey:
    batch: int
    state: int
    rank: int
    student_token_id: int


@dataclass(frozen=True)
class FrozenRollout:
    messages: tuple
    responses: torch.Tensor
    response_mask: torch.Tensor
    topk_ids: torch.Tensor
    student_log_probs: torch.Tensor
    student_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @property
    def student_q(self):
        return self.student_log_probs.detach().float().softmax(-1)


@dataclass(frozen=True)
class StatePlan:
    pair: int
    batch: int
    state: int
    prefix: tuple[int, ...]
    prefix_hash: str
    student_ids: tuple[int, ...]
    teacher_ids: tuple[int | None, ...]
    failures: tuple[str | None, ...]
    position_ids: tuple[int, ...] | None = None


def plan_state(adapter, pair, batch, state, student_ids, context, failure, max_input_tokens):
    if failure is None and len(context.ids) > max_input_tokens:
        failure = "TEACHER_INPUT_LIMIT"
    targets = []
    failures = []
    for index in student_ids:
        target, reason = None, failure
        if reason is None:
            try:
                target = adapter.candidate(context, index)
            except MappingFailure as exc:
                reason = exc.code
        targets.append(target)
        failures.append(reason)
    return StatePlan(
        pair,
        batch,
        state,
        context.ids if context else (),
        context.digest() if context else "",
        tuple(student_ids),
        tuple(targets),
        tuple(failures),
    )


def plan_rollout(rollout, adapters, max_input_tokens, *, direct_ids=False):
    ids, mask, responses, logps = (
        rollout.topk_ids,
        rollout.response_mask,
        rollout.responses,
        rollout.student_log_probs,
    )
    if (
        ids.ndim != 3
        or ids.shape[-1] != TOP_K
        or logps.shape != ids.shape
        or mask.shape != ids.shape[:2]
        or responses.shape != mask.shape
        or len(rollout.messages) != len(ids)
        or mask.dtype != torch.bool
        or ids.dtype != torch.long
        or responses.dtype != torch.long
        or (mask[:, 1:] & ~mask[:, :-1]).any()
    ):
        raise ValueError("Require original Top-16 and a contiguous Student response mask")
    lengths = mask.sum(-1).tolist()

    def candidate_state(batch, state, failure):
        candidates = tuple(ids[batch, state].tolist())
        if not torch.isfinite(logps[batch, state]).all():
            failure = "NONFINITE_STUDENT_LOG_PROB"
        if len(set(candidates)) != TOP_K:
            failure = "DUPLICATE_STUDENT_CANDIDATE"
        return candidates, failure

    if direct_ids:
        if rollout.student_inputs is None:
            raise ValueError("S2D direct IDs require the Student forward inputs")
        input_ids, attention, positions = rollout.student_inputs
        if (
            input_ids.ndim != 2
            or input_ids.shape[0] != len(ids)
            or input_ids.shape != attention.shape
            or input_ids.shape != positions.shape
            or input_ids.dtype != torch.long
            or positions.dtype != torch.long
            or not ((attention == 0) | (attention == 1)).all()
        ):
            raise ValueError("Invalid Student forward tensors for S2D direct IDs")
        prompt_width = input_ids.shape[1] - responses.shape[1]
        if (
            prompt_width < 1
            or not torch.equal(attention[:, prompt_width:].bool(), mask)
            or not torch.equal(input_ids[:, prompt_width:][mask], responses[mask])
        ):
            raise ValueError("Student forward inputs and response coordinates do not align")
        attention = attention.bool()

        def direct_states(pair):
            for batch, length in enumerate(lengths):
                row_ids = tuple(input_ids[batch, attention[batch]].tolist())
                row_positions = tuple(positions[batch, attention[batch]].tolist())
                prompt_length = len(row_ids) - length
                for state in range(length):
                    # Causal logits predict the candidate from the prompt and previously sampled tokens.
                    end = prompt_length + state
                    prefix, prefix_positions = row_ids[:end], row_positions[:end]
                    failure = None
                    if not end:
                        failure = "EMPTY_STUDENT_PREFIX"
                    elif end > max_input_tokens:
                        failure = "TEACHER_INPUT_LIMIT"
                    candidates, failure = candidate_state(batch, state, failure)
                    yield StatePlan(
                        pair=pair,
                        batch=batch,
                        state=state,
                        prefix=prefix,
                        prefix_hash=_digest((prefix, prefix_positions)),
                        student_ids=candidates,
                        teacher_ids=(None,) * TOP_K if failure else candidates,
                        failures=(failure,) * TOP_K,
                        position_ids=prefix_positions,
                    )

        return {pair: direct_states(pair) for pair in adapters}

    def states(pair, adapter):
        for batch, length in enumerate(lengths):
            if not length:
                continue
            context, failure = None, None
            try:
                context = adapter.prompt(rollout.messages[batch])
            except MappingFailure as exc:
                failure = exc.code
            for state in range(length):
                if state != 0 and failure is None:
                    try:
                        context = adapter.append_history(context, responses[batch, state - 1].item())
                    except MappingFailure as exc:
                        failure = "HISTORY_" + exc.code
                candidates, state_failure = candidate_state(batch, state, failure)
                yield plan_state(adapter, pair, batch, state, candidates, context, state_failure, max_input_tokens)

    return {pair: states(pair, adapter) for pair, adapter in adapters.items()}


@dataclass(frozen=True)
class StateScores:
    batch: int
    state: int
    prefix_hash: str
    student_ids: tuple[int, ...]
    teacher_ids: tuple[int | None, ...]
    scores: tuple[float | None, ...]
    failures: tuple[str | None, ...]


@torch.no_grad()
def score_teacher_states(model, plans, *, device, max_input_tokens, micro_batch_size):
    """Right-pad states for a common forward, gather only at each prefix's last valid position."""
    if type(micro_batch_size) is not int or micro_batch_size < 1:
        raise ValueError("Teacher micro_batch_size must be positive")

    def result(plan, values, failures):
        return StateScores(
            plan.batch, plan.state, plan.prefix_hash, plan.student_ids, plan.teacher_ids, values, failures
        )

    def forward(chunk):
        lengths = [len(plan.prefix) for plan in chunk]
        if min(lengths) < 1 or max(lengths) > max_input_tokens:
            raise ValueError("Invalid Teacher prefix length")
        # Use an existing vocabulary index for physical padding; attention and positions exclude it.
        width = max(lengths)
        inputs = torch.tensor([plan.prefix + (0,) * (width - len(plan.prefix)) for plan in chunk], device=device)
        columns = torch.arange(width, device=device).expand_as(inputs)
        last = torch.tensor(lengths, device=device) - 1
        attention = columns <= last[:, None]
        positions = torch.tensor(
            [
                (plan.position_ids or tuple(range(length))) + (0,) * (width - length)
                for plan, length in zip(chunk, lengths, strict=True)
            ],
            device=device,
        )
        # Teacher FSDP modules are loaded under reward_model.model.dtype=fp32 /
        # teacher_ref_reward_model.model.dtype=fp32 by default. FlashAttention
        # only supports fp16/bf16, so we run the forward under autocast bf16
        # regardless of the loaded model dtype. Logits are cast back to fp32
        # below for stable log_softmax. Keep the original fp32 path on CPU.
        device_type = torch.device(device).type
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
            raw = model(
                input_ids=inputs,
                attention_mask=attention.long(),
                position_ids=positions,
                use_cache=False,
            ).logits
        if raw.ndim != 3 or raw.shape[:2] != inputs.shape:
            raise ValueError("Unexpected Teacher model logits layout")
        logits = raw[torch.arange(len(chunk), device=device), last].float()
        target = torch.tensor(
            [[index if index is not None else -1 for index in plan.teacher_ids] for plan in chunk], device=device
        )
        in_vocab = (target >= 0) & (target < logits.shape[-1])
        values = logits.log_softmax(-1).gather(-1, target.masked_fill(~in_vocab, 0)).cpu().tolist()
        for plan, row, valid in zip(chunk, values, in_vocab.cpu().tolist(), strict=True):
            failures = tuple(
                original
                or (
                    "TEACHER_ID_OUT_OF_RANGE"
                    if not ok
                    else "NONFINITE_TEACHER_LOG_PROB"
                    if not isfinite(value)
                    else None
                )
                for original, ok, value in zip(plan.failures, valid, row, strict=True)
            )
            yield result(
                plan,
                tuple(value if error is None else None for value, error in zip(row, failures, strict=True)),
                failures,
            )

    scored = {}
    seen = set()
    supported = []
    vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
    for plan in plans:
        key = (plan.batch, plan.state)
        if key in seen:
            raise ValueError("Duplicate Teacher state")
        seen.add(key)
        if len(plan.student_ids) != TOP_K or len(plan.teacher_ids) != TOP_K or len(plan.failures) != TOP_K:
            raise ValueError("Teacher plan changed the Student Top-16 domain")
        if any(type(index) is not int or index < 0 for index in plan.prefix):
            raise ValueError("Teacher Prefix contains an invalid Token ID")
        if any(index is not None and (type(index) is not int or index < 0) for index in plan.teacher_ids):
            raise ValueError("Teacher gather targets must be nonnegative Token IDs")
        if plan.position_ids is not None and (
            len(plan.position_ids) != len(plan.prefix)
            or any(type(position) is not int or position < 0 for position in plan.position_ids)
        ):
            raise ValueError("Invalid Student position IDs in Teacher prefix")
        if not any(index is not None for index in plan.teacher_ids):
            scored[key] = result(plan, (None,) * TOP_K, plan.failures)
        elif plan.position_ids is not None and vocab_size is not None and max(plan.prefix) >= vocab_size:
            scored[key] = result(plan, (None,) * TOP_K, ("TEACHER_PREFIX_ID_OUT_OF_RANGE",) * TOP_K)
        else:
            supported.append(plan)
    for start in range(0, len(supported), micro_batch_size):
        for row in forward(supported[start : start + micro_batch_size]):
            scored[row.batch, row.state] = row
    return tuple(scored[plan.batch, plan.state] for plan in plans)


@dataclass(frozen=True)
class TeacherRoute:
    revision: str
    ranks: tuple[int, ...]
    worker_group: object


class TeacherRPCError(RuntimeError):
    def __init__(self, pair, side, chunk, pre_scores, cause, rank_replies=None):
        self.pair = pair
        self.side = side
        self.states = tuple((plan.batch, plan.state) for plan in chunk)
        self.pre_scores = pre_scores
        self.rank_replies = rank_replies or {}
        self.code = "TEACHER_RPC_TIMEOUT" if isinstance(cause, TimeoutError) else "TEACHER_RPC_FAILED"
        super().__init__(f"Pair {pair} {side}: {self.code} at {self.states[0]}: {cause}")


class RayStateScorer:
    def __init__(self, routes, *, timeout, max_input_tokens, micro_batch_size, stop_group, get_results=None):
        self.wait_results = None
        if get_results is None:
            import ray

            get_results = ray.get
            self.wait_results = ray.wait
        self.routes = routes
        self.timeout = timeout
        self.max_input_tokens = max_input_tokens
        self.micro_batch_size = micro_batch_size
        self.stop_group = stop_group
        self.get_results = get_results
        self.failed = False
        self.rpc_seconds = {}

    def __call__(self, pair, chunk):
        deadline = monotonic() + self.timeout
        replies = []
        for side in ("pre", "post"):
            rank_replies = {}
            started = monotonic()
            try:
                replies.append(self._side(pair, side, chunk, deadline, rank_replies))
            except Exception as exc:
                self.failed = True
                try:
                    self.stop_group()
                except Exception as stop_error:
                    warn(f"Unable to stop failed Teacher workers: {stop_error}", stacklevel=2)
                raise TeacherRPCError(pair, side, chunk, replies[0] if replies else None, exc, rank_replies) from exc
            role = f"pair{pair}_{side}"
            self.rpc_seconds[role] = self.rpc_seconds.get(role, 0.0) + monotonic() - started
        return tuple(replies)

    def _iter_rank_replies(self, refs, deadline):
        if self.wait_results is None:
            yield from self.get_results(refs, timeout=max(0, deadline - monotonic()))
            return
        pending = list(refs)
        while pending:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Teacher rank replies timed out")
            ready, pending = self.wait_results(pending, num_returns=1, timeout=remaining)
            if not ready:
                raise TimeoutError("Teacher rank replies timed out")
            yield self.get_results(ready[0], timeout=max(0, deadline - monotonic()))

    def _side(self, pair, side, chunk, deadline, rank_replies):
        route = self.routes[pair, side]
        if not route.ranks or len(set(route.ranks)) != len(route.ranks) or monotonic() >= deadline:
            raise ValueError("Teacher route invalid or timed out")
        refs = route.worker_group.score_direct_opd_states(
            chunk,
            pair=pair,
            revision=route.revision,
            max_input_tokens=self.max_input_tokens,
            micro_batch_size=self.micro_batch_size,
        )
        for rank, revision, rows in self._iter_rank_replies(refs, deadline):
            if rank not in route.ranks or rank in rank_replies:
                raise ValueError("Unexpected or duplicate Teacher rank")
            if revision != route.revision or len(rows) != len(chunk):
                raise ValueError(f"Teacher rank {rank} returned wrong revision or state count")
            for plan, row in zip(chunk, rows, strict=True):
                if (
                    (row.batch, row.state, row.prefix_hash, row.student_ids, row.teacher_ids)
                    != (plan.batch, plan.state, plan.prefix_hash, plan.student_ids, plan.teacher_ids)
                    or len(row.scores) != TOP_K
                    or len(row.failures) != TOP_K
                ):
                    raise ValueError("Teacher returned a different prefix or candidate order")
                for index, (value, error) in enumerate(zip(row.scores, row.failures, strict=True)):
                    if error is None and (plan.teacher_ids[index] is None or value is None or not isfinite(value)):
                        raise ValueError("Teacher returned an invalid candidate score")
            rank_replies[rank] = rows
        if monotonic() >= deadline:
            raise TimeoutError("Teacher scoring deadline expired")
        if rank_replies.keys() != set(route.ranks):
            raise ValueError("Missing Teacher rank")
        ranks = sorted(rank_replies)
        resolved = [
            [(value if error is None else None, error) for value, error in zip(row.scores, row.failures, strict=True)]
            for row in rank_replies[ranks[0]]
        ]
        for rank in ranks[1:]:
            for i, row in enumerate(rank_replies[rank]):
                for j, error in enumerate(row.failures):
                    if error is not None and resolved[i][j][1] is None:
                        resolved[i][j] = (None, f"RANK_{rank}:{error}")
        return tuple(tuple(row) for row in resolved)


def configured_scorer(config, workers, stop_group):
    routes = {}
    for name, section in config["pairs"].items():
        for side in ("pre", "post"):
            group = workers[f"direct_opd_pair_{name}_{side}"]
            routes[int(name), side] = TeacherRoute(section[side]["revision"], tuple(range(group.world_size)), group)
    return RayStateScorer(
        routes,
        timeout=config["rpc_timeout"],
        max_input_tokens=config["max_input_tokens"],
        micro_batch_size=config["teacher_micro_batch_size"],
        stop_group=stop_group,
    )


def score_rollout(rollout, adapters, scorer, config, *, report=None):
    """Keep unsupported candidates and report failures on the original global coordinates."""
    plans = plan_rollout(
        rollout, adapters, config["max_input_tokens"], direct_ids=config.get("contract") == S2D_DIRECT_IDS,
    )
    by_coordinate = {} if report is None else report
    for pair, states in plans.items():
        width = config["rpc_batch_size"]
        while chunk := tuple(islice(states, width)):
            failure_detail = None
            try:
                pre, post = scorer(pair, chunk)
            except TeacherRPCError as exc:
                failure_detail = exc
                unavailable = tuple(((None, exc.code),) * TOP_K for _ in chunk)
                if exc.side == "pre":
                    pre = unavailable
                    post = tuple(((None, "NOT_SCORED_AFTER_RPC_FAILURE"),) * TOP_K for _ in chunk)
                else:
                    pre, post = exc.pre_scores, unavailable
            for plan, lhs, rhs in zip(chunk, pre, post, strict=True):
                changes = torch.tensor(
                    [value if value is not None else float("nan") for value, _ in rhs], dtype=torch.float32
                )
                changes -= torch.tensor(
                    [value if value is not None else float("nan") for value, _ in lhs], dtype=torch.float32
                )
                for rank, (student_id, target, left, right) in enumerate(
                    zip(plan.student_ids, plan.teacher_ids, lhs, rhs, strict=True)
                ):
                    key = CandidateKey(plan.batch, plan.state, rank, student_id)
                    pre_value, pre_error = left
                    post_value, post_error = right
                    shift, failure = None, plan.failures[rank]
                    if not (failure or pre_error or post_error):
                        shift = changes[rank].item()
                        if not isfinite(shift):
                            shift, failure = None, "NONFINITE_SHIFT"
                    by_coordinate.setdefault(key, {})[pair] = {
                        "teacher_id": target,
                        "prefix_hash": plan.prefix_hash,
                        "pre": pre_value,
                        "post": post_value,
                        "shift": shift,
                        "supported": shift is not None,
                        "failure": failure,
                        "pre_failure": pre_error,
                        "post_failure": post_error,
                    }
            if failure_detail is not None:
                raise failure_detail
    return by_coordinate


def prepare_dense_reward(report, rollout, pairs):
    coordinates = [
        CandidateKey(b, t, j, index)
        for b, t in rollout.response_mask.nonzero().tolist()
        for j, index in enumerate(rollout.topk_ids[b, t].tolist())
    ]
    if not coordinates or coordinates != list(report):
        raise ValueError("Teacher reports must cover original ordered Student coordinates")
    values = []
    for key in coordinates:
        sides = report[key]
        if set(sides) != set(pairs) or not all(sides[pair]["supported"] for pair in pairs):
            raise ValueError(f"Incomplete Dense Teacher scores at {key}: {sides}")
        shifts = [sides[pair]["shift"] for pair in pairs]
        values.append(shifts[0] if len(shifts) == 1 else 0.5 * shifts[0] + 0.5 * shifts[1])
    return dense_reward_from_shifts(rollout, torch.as_tensor(values, dtype=torch.float32).reshape(-1, TOP_K))


def dense_reward_from_shifts(rollout, shifts):
    delta = torch.zeros_like(rollout.student_log_probs, dtype=torch.float32)
    delta[rollout.response_mask] = shifts
    weights = rollout.student_q
    reward = torch.zeros_like(delta)
    reward[rollout.response_mask] = weights[rollout.response_mask] * delta[rollout.response_mask]
    if not torch.isfinite(reward).all():
        raise ValueError("Non-finite Dense reward")
    return {"delta_log_ratio": delta.detach(), "rm_scores": reward.detach()}
