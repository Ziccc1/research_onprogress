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

"""Dense direct-ID Teacher scoring on whole causal trajectories."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic

import torch

from .direct_opd_config import worker_role
from .direct_opd_mapping import TOP_K
from .direct_opd_update import _hash_json, dense_payload_digest

OK, MISSING, PREFIX_RANGE, CANDIDATE_RANGE, NONFINITE = range(5)
FAILURE_CODES = {
    MISSING: "MISSING_TEACHER_SCORE", PREFIX_RANGE: "TEACHER_PREFIX_ID_OUT_OF_RANGE",
    CANDIDATE_RANGE: "TEACHER_ID_OUT_OF_RANGE", NONFINITE: "NONFINITE_TEACHER_LOG_PROB",
}
INPUT_FIELDS = ("row_ids", "input_ids", "attention_mask", "position_ids", "predictors", "candidate_ids")


def sequence_inputs(rollout, max_input_tokens, *, include_sampled_action=False):
    if rollout.student_inputs is None:
        raise ValueError("S2D direct IDs require Student forward inputs")
    raw_ids, attention, positions = rollout.student_inputs
    mask, candidates = rollout.response_mask, rollout.topk_ids
    if (
        raw_ids.ndim != 2 or raw_ids.shape != attention.shape or raw_ids.shape != positions.shape
        or raw_ids.shape[0] != len(rollout.messages) or raw_ids.dtype != torch.long or positions.dtype != torch.long
        or mask.ndim != 2 or mask.shape[0] != len(raw_ids) or mask.dtype != torch.bool
        or candidates.shape != (*mask.shape, TOP_K) or candidates.dtype != torch.long
        or rollout.student_log_probs.shape != candidates.shape or rollout.responses.shape != mask.shape
        or rollout.responses.dtype != torch.long or not ((attention == 0) | (attention == 1)).all()
        or (mask[:, 1:] & ~mask[:, :-1]).any() or not mask.any()
    ):
        raise ValueError("Invalid Student inputs, response mask or Top-16 coordinates")
    prompt_width = raw_ids.shape[1] - mask.shape[1]
    attention = attention.bool()
    if (prompt_width < 1 or not torch.equal(attention[:, prompt_width:], mask)
            or not torch.equal(raw_ids[:, prompt_width:][mask], rollout.responses[mask])):
        raise ValueError("Student forward inputs and response coordinates do not align")
    valid_ids = candidates[mask].sort(dim=-1).values
    if (valid_ids < 0).any() or (valid_ids[:, 1:] == valid_ids[:, :-1]).any():
        raise ValueError("Invalid or duplicate Student candidate ID")
    if not rollout.student_log_probs[mask].isfinite().all():
        raise ValueError("NONFINITE_STUDENT_LOG_PROB")

    prompt_lengths = attention[:, :prompt_width].sum(-1)
    active = mask.any(dim=-1)
    if ((prompt_lengths == 0) & active).any():
        raise ValueError("EMPTY_STUDENT_PREFIX")
    # The last sampled token is never an input to a scored prediction.
    lengths = (attention.sum(-1) - 1).masked_fill(~active, 1)
    width = int(lengths.max())
    if width > max_input_tokens:
        raise ValueError("TEACHER_INPUT_LIMIT")
    ids = raw_ids.new_zeros((len(mask), width))
    pos = torch.zeros_like(ids)
    col_idx = attention.long().cumsum(dim=-1) - 1
    keep_mask = attention & active.unsqueeze(-1) & (col_idx < lengths.unsqueeze(-1))
    keep_rows, keep_src = keep_mask.nonzero(as_tuple=True)
    keep_dst = col_idx[keep_rows, keep_src]
    ids[keep_rows, keep_dst] = raw_ids[keep_rows, keep_src]
    pos[keep_rows, keep_dst] = positions[keep_rows, keep_src]
    if (pos < 0).any():
        raise ValueError("Invalid Student position IDs")
    predictors = (prompt_lengths[:, None] - 1 + torch.arange(mask.shape[1])).masked_fill(~mask, -1)
    if include_sampled_action:
        candidates = torch.cat((candidates, rollout.responses.unsqueeze(-1)), dim=-1)
    return dict(zip(INPUT_FIELDS, (
        torch.arange(len(mask)), ids, torch.arange(width) < lengths[:, None], pos, predictors, candidates,
    ), strict=True))


@torch.no_grad()
def score_teacher_sequences(
    model, inputs, *, device, token_budget, logit_chunk_size, vocab_size,
    project_response_only=False, dynamic_batching=False,
):
    """Forward each sequence once, then gather valid response rows in bounded FP32 chunks."""
    ids = inputs["input_ids"].to(device)
    attention = inputs["attention_mask"].to(device)
    positions = inputs["position_ids"].to(device)
    predictors = inputs["predictors"].to(device)
    candidates = inputs["candidate_ids"].to(device)
    scores = torch.zeros_like(candidates, dtype=torch.float32)
    failures = torch.zeros_like(candidates, dtype=torch.uint8)
    lengths = attention.sum(-1).cpu()
    if int(lengths.max()) > token_budget or logit_chunk_size < 1:
        raise ValueError("Teacher scoring budget cannot fit the input")
    device_type = torch.device(device).type
    sorted_rows = lengths.argsort(stable=True)
    if dynamic_batching:
        batches = []
        current = []
        for idx in sorted_rows.tolist():
            seq_len = int(lengths[idx])
            if current and (len(current) + 1) * seq_len > token_budget:
                batches.append(torch.tensor(current, dtype=torch.long))
                current = [idx]
            else:
                current.append(idx)
        if current:
            batches.append(torch.tensor(current, dtype=torch.long))
    else:
        if ids.shape[1] > token_budget:
            raise ValueError("Teacher scoring budget cannot fit the input")
        # The shared width gives every FSDP rank the same number of forwards.
        rows_per_forward = max(1, token_budget // ids.shape[1])
        batches = sorted_rows.split(rows_per_forward)
    for rows in batches:
        width = int(lengths[rows[-1]])
        rows = rows.to(device)
        local_ids = ids[rows, :width]
        bad_input = (local_ids < 0) | (local_ids >= vocab_size)
        local_predictors = predictors[rows]
        coords = (local_predictors >= 0).nonzero()
        model_inputs = dict(
            input_ids=local_ids.masked_fill(bad_input, 0), attention_mask=attention[rows, :width].long(),
            position_ids=positions[rows, :width], use_cache=False,
        )
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
            if project_response_only:
                local, time = coords.unbind(-1)
                target = candidates[rows[local], time]
                in_vocab = (target >= 0) & (target < vocab_size)
                safe_targets = target.masked_fill(~in_vocab, 0)
                output = model(
                    **model_inputs,
                    opd_projection=(local, local_predictors[local, time], safe_targets[:, 0], safe_targets,
                                    safe_targets.shape[-1], 1.0, False, logit_chunk_size),
                )
            else:
                logits = model(**model_inputs).logits
        if project_response_only:
            bad_prefixes = bad_input.cumsum(-1) > 0
            selected = output.candidate_log_probs
            status = torch.where(in_vocab, torch.where(selected.isfinite(), OK, NONFINITE), CANDIDATE_RANGE)
            status = status.masked_fill(bad_prefixes[local, local_predictors[local, time], None], PREFIX_RANGE)
            failures[rows[local], time] = status.to(torch.uint8)
            scores[rows[local], time] = selected.masked_fill(status != OK, float("nan"))
            continue
        if logits.ndim != 3 or logits.shape[:2] != local_ids.shape:
            raise ValueError("Unexpected Teacher model logits layout")
        bad_prefixes = bad_input.cumsum(-1) > 0
        for coords in coords.split(logit_chunk_size):
            if not coords.numel():
                continue
            local, time = coords.unbind(-1)
            column = local_predictors[local, time]
            target = candidates[rows[local], time]
            in_vocab = (target >= 0) & (target < logits.shape[-1])
            values = logits[local, column].float()
            selected = values.gather(-1, target.masked_fill(~in_vocab, 0)) - values.logsumexp(-1, keepdim=True)
            status = torch.where(in_vocab, torch.where(selected.isfinite(), OK, NONFINITE), CANDIDATE_RANGE)
            status = status.masked_fill(bad_prefixes[local, column, None], PREFIX_RANGE)
            failures[rows[local], time] = status.to(torch.uint8)
            scores[rows[local], time] = selected.masked_fill(status != OK, float("nan"))
        del logits
    return scores.cpu(), failures.cpu()


@dataclass(frozen=True)
class SequenceReply:
    rank: int
    revision: str
    input_digest: str
    scores: torch.Tensor
    failures: torch.Tensor
    memory: dict[str, float] | None = None


class SequenceScoringError(ValueError):
    def __init__(self, pair, side, code, detail, *, rank=None, rows=None, coordinate=None):
        self.evidence = dict(pair=pair, side=side, code=code, rank=rank, rows=rows, coordinate=coordinate)
        super().__init__(f"Pair {pair} {side}: {code}: {detail}")


def _compact_rpc_tensor(tensor):
    logical_bytes = tensor.numel() * tensor.element_size()
    if tensor.is_contiguous() and tensor.storage_offset() == 0 and tensor.untyped_storage().nbytes() == logical_bytes:
        return tensor
    # Contiguous slices can still serialize their entire backing storage.
    return tensor.clone(memory_format=torch.contiguous_format)


def prepare_teacher_shards(inputs, ranks, sequences_per_rank, *, put=None):
    """Prepare immutable RPC inputs and the expected exact digest for each rank."""
    count = len(inputs["row_ids"])
    rows_per_rpc = ranks * sequences_per_rank
    for start in range(0, count, rows_per_rpc):
        end = min(count, start + rows_per_rpc)
        # Bound the physical input width by the longest trajectory in this dispatch, shared by all ranks.
        width = int(inputs["attention_mask"][start:end].sum(-1).max())
        width = max(1, width)
        chunk = {name: value[start:end] for name, value in inputs.items()}
        for name in ("input_ids", "attention_mask", "position_ids"):
            chunk[name] = chunk[name][:, :width]
        shards = [
            {name: _compact_rpc_tensor(value) for name, value in zip(chunk, values, strict=True)}
            for values in zip(*(value.chunk(ranks) for value in chunk.values()), strict=True)
        ]
        if len(shards) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(shards))) as pool:
                digests = list(pool.map(lambda shard: dense_payload_digest(shard, INPUT_FIELDS), shards))
        else:
            digests = [dense_payload_digest(shard, INPUT_FIELDS) for shard in shards]
        row_ids = [shard["row_ids"] for shard in shards]
        yield start, end, row_ids, [put(shard) for shard in shards] if put else shards, digests


def score_teacher_route(
    inputs, rollout, group, *, pair, side, revision, config, report, transport, perf=None, prepared=None,
):
    count = len(rollout.response_mask)
    ranks = group.world_size
    if ranks < 1 or count % ranks:
        raise SequenceScoringError(pair, side, "TEACHER_SHARD_LAYOUT", "Batch must divide evenly across ranks")
    candidates = inputs["candidate_ids"]
    scores = torch.full_like(candidates, float("nan"), dtype=torch.float32)
    failures = torch.full_like(scores, MISSING, dtype=torch.uint8)
    report[pair, side] = (scores, failures)
    settings = (revision, config["teacher_forward_token_budget"], config["teacher_logit_chunk_size"])
    if perf is not None:
        settings += (True,)
    batches = prepared if prepared is not None else prepare_teacher_shards(
        inputs, ranks, config["teacher_rpc_sequences_per_rank"],
    )
    for start, end, row_ids, shards, expected in batches:
        deadline = monotonic() + config["rpc_timeout"]
        try:
            refs = group.score_direct_opd_sequences(shards, [settings] * ranks)
        except Exception as exc:
            raise SequenceScoringError(pair, side, "TEACHER_RPC_FAILED", str(exc), rows=(start, end)) from exc
        if len(refs) != ranks:
            raise SequenceScoringError(pair, side, "TEACHER_RPC_FAILED", "Wrong number of rank refs", rows=(start, end))
        pending = dict(zip(refs, range(ranks), strict=True))
        if len(pending) != ranks:
            raise SequenceScoringError(pair, side, "TEACHER_RPC_FAILED", "Duplicate rank refs", rows=(start, end))
        while pending:
            try:
                ready, _ = transport.wait(list(pending), num_returns=1, timeout=max(0, deadline - monotonic()))
            except Exception as exc:
                raise SequenceScoringError(pair, side, "TEACHER_RPC_FAILED", str(exc), rows=(start, end)) from exc
            if not ready or monotonic() >= deadline:
                raise SequenceScoringError(
                    pair, side, "TEACHER_RPC_TIMEOUT", f"Pending ranks: {list(pending.values())}", rows=(start, end),
                )
            ref = ready[0]
            rank = pending.pop(ref)
            rows = row_ids[rank]
            bounds = (int(rows[0]), int(rows[-1]) + 1)
            try:
                reply = transport.get(ref, timeout=max(0, deadline - monotonic()))
                _accept_reply(
                    reply, rank, revision, expected[rank], rollout.response_mask[rows],
                    candidate_count=candidates.shape[-1],
                )
            except Exception as exc:
                code = "TEACHER_RPC_TIMEOUT" if monotonic() >= deadline else "TEACHER_RPC_FAILED"
                raise SequenceScoringError(pair, side, code, str(exc), rank=rank, rows=bounds) from exc
            if monotonic() >= deadline:
                raise SequenceScoringError(pair, side, "TEACHER_RPC_TIMEOUT", "Reply exceeded deadline",
                                           rank=rank, rows=bounds)
            if perf is not None:
                for key, value in (reply.memory or {}).items():
                    perf[key] = max(perf.get(key, 0.0), value)
            scores[rows], failures[rows] = reply.scores, reply.failures
        # The optional sampled-action column is diagnostic. Out-of-vocabulary
        # samples remain NaN for coverage accounting and never feed the loss.
        invalid = (failures[start:end, :, :TOP_K] != OK) & rollout.response_mask[start:end].unsqueeze(-1)
        if invalid.any():
            row, t, j = invalid.nonzero()[0].tolist()
            b = start + row
            coordinate = (b, t, j, int(rollout.topk_ids[b, t, j]))
            raise SequenceScoringError(
                pair, side, FAILURE_CODES[int(failures[b, t, j])], "Invalid candidate score", coordinate=coordinate,
            )
    digest = dense_payload_digest({"scores": scores}, ("scores",))
    return worker_role(pair, side), _hash_json((revision, digest))


def _accept_reply(reply, rank, revision, digest, mask, *, candidate_count=TOP_K):
    if not isinstance(reply, SequenceReply) or (
        reply.rank, reply.revision, reply.input_digest
    ) != (rank, revision, digest):
        raise ValueError("Wrong rank, revision or ordered input digest")
    shape = (*mask.shape, candidate_count)
    if (reply.scores.shape != shape or reply.failures.shape != shape
            or reply.scores.dtype != torch.float32 or reply.failures.dtype != torch.uint8):
        raise ValueError("Wrong candidate score shape or dtype")
    valid_scores, valid_codes = reply.scores[mask], reply.failures[mask]
    if not ((valid_codes == OK) | ((valid_codes >= PREFIX_RANGE) & (valid_codes <= NONFINITE))).all():
        raise ValueError("Unknown Teacher failure code")
    if (valid_scores.isfinite() != (valid_codes == OK)).any():
        raise ValueError("Missing or non-finite Teacher score without a failure code")
    if reply.scores[~mask].any() or reply.failures[~mask].any():
        raise ValueError("Teacher returned scores for response padding")
