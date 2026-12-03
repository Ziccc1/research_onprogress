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


"""Response-only vocabulary projection for the pinned Direct-OPD text models."""

from types import MethodType
from typing import NamedTuple

import torch
from torch.nn import functional as F


class Projection(NamedTuple):
    log_probs: torch.Tensor
    candidate_ids: torch.Tensor
    candidate_log_probs: torch.Tensor
    entropy: torch.Tensor


def _project_rows(hidden, weight, bias, targets, candidate_ids, top_k, temperature, entropy):
    # Match the old GEMM and temperature dtypes. Normalize and subtract in FP32.
    logits = F.linear(hidden, weight, bias).div_(temperature)
    if candidate_ids is None:
        candidate_ids = logits.topk(top_k, dim=-1).indices
    logits = logits.float()
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    normalizer = shifted.logsumexp(dim=-1, keepdim=True)
    chosen = shifted.gather(-1, targets[:, None]).squeeze(-1) - normalizer.squeeze(-1)
    candidates = shifted.gather(-1, candidate_ids) - normalizer
    if entropy:
        probabilities = (shifted - normalizer).exp()
        expected = (probabilities * shifted.masked_fill(shifted == -torch.inf, 0)).sum(dim=-1)
        entropies = normalizer.squeeze(-1) - expected
    else:
        entropies = logits.new_empty((len(logits), 0))
    return Projection(chosen, candidate_ids, candidates, entropies)


class _ChunkedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, candidate_ids, top_k, temperature, entropy, chunk_rows):
        blocks = []
        for start in range(0, max(1, len(hidden)), chunk_rows):
            rows = slice(start, start + chunk_rows)
            blocks.append(
                _project_rows(
                    hidden[rows],
                    weight,
                    bias,
                    targets[rows],
                    None if candidate_ids is None else candidate_ids[rows],
                    top_k,
                    temperature,
                    entropy,
                )
            )
        output = Projection(*(torch.cat(parts, dim=0) for parts in zip(*blocks, strict=True)))
        ctx.save_for_backward(hidden, weight, bias, targets, output.candidate_ids)
        ctx.settings = (temperature, entropy, chunk_rows)
        ctx.mark_non_differentiable(output.candidate_ids)
        ctx.set_materialize_grads(False)
        return tuple(output)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_target, _grad_ids, grad_candidates, grad_entropy):
        hidden, weight, bias, targets, candidate_ids = ctx.saved_tensors
        temperature, entropy, chunk_rows = ctx.settings
        need_hidden, need_weight, need_bias = ctx.needs_input_grad[:3]
        grad_hidden = torch.empty_like(hidden) if need_hidden else None
        # Accumulate per-block contributions in FP32 before the final sharded-weight gradient cast.
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None
        grad_bias = torch.zeros_like(bias, dtype=torch.float32) if need_bias else None

        with torch.autocast(device_type=hidden.device.type, enabled=False):
            for start in range(0, len(hidden), chunk_rows):
                rows = slice(start, start + chunk_rows)
                logits = F.linear(hidden[rows], weight, bias).div_(temperature).float()
                shifted = logits - logits.amax(dim=-1, keepdim=True)
                probabilities = (shifted - shifted.logsumexp(dim=-1, keepdim=True)).exp()
                total = logits.new_zeros((len(logits), 1))
                if grad_target is not None:
                    total.add_(grad_target[rows, None])
                if grad_candidates is not None:
                    total.add_(grad_candidates[rows].sum(dim=-1, keepdim=True))
                grad_logits = -probabilities * total
                if grad_target is not None:
                    grad_logits.scatter_add_(1, targets[rows, None], grad_target[rows, None])
                if grad_candidates is not None:
                    grad_logits.scatter_add_(1, candidate_ids[rows], grad_candidates[rows])
                if entropy and grad_entropy is not None:
                    safe = shifted.masked_fill(shifted == -torch.inf, 0)
                    mean = (probabilities * safe).sum(dim=-1, keepdim=True)
                    grad_logits.add_((probabilities * (mean - safe)) * grad_entropy[rows, None])
                grad_logits.div_(temperature)
                compute_grad = grad_logits.to(hidden.dtype)
                if need_hidden:
                    grad_hidden[rows] = compute_grad @ weight
                if need_weight:
                    grad_weight.add_(compute_grad.T @ hidden[rows])
                if need_bias:
                    grad_bias.add_(grad_logits.sum(dim=0))

        return (
            grad_hidden,
            grad_weight.to(weight.dtype) if need_weight else None,
            grad_bias.to(bias.dtype) if need_bias else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_projection(
    hidden,
    weight,
    bias,
    targets,
    candidate_ids=None,
    *,
    top_k,
    temperature=1.0,
    entropy=False,
    chunk_rows,
):
    """Bound full-vocabulary activations by chunk_rows in forward and backward."""
    if chunk_rows < 1 or temperature <= 0 or not 0 <= top_k <= weight.shape[0]:
        raise ValueError("Invalid Direct-OPD head chunk size, temperature or Top-K")
    device_type = hidden.device.type
    if torch.is_autocast_enabled(device_type):
        # Keep one compute-dtype weight for all blocks, including recomputation.
        dtype = torch.get_autocast_dtype(device_type)
        hidden, weight = hidden.to(dtype), weight.to(dtype)
        bias = None if bias is None else bias.to(dtype)
    with torch.autocast(device_type=device_type, enabled=False):
        return Projection(
            *_ChunkedProjection.apply(
                hidden,
                weight,
                bias,
                targets,
                candidate_ids,
                top_k,
                temperature,
                entropy,
                chunk_rows,
            )
        )


def response_predictors(attention, indices, response_length):
    """Map valid sampled token positions to their causal predecessor in the packed input."""
    sequence_length = attention.shape[1]
    prompt_length = sequence_length - response_length
    rows, times = attention[:, prompt_length:].nonzero(as_tuple=True)
    padded_predictors = rows * sequence_length + prompt_length + times - 1
    return rows * response_length + times, torch.searchsorted(indices, padded_predictors)


def install_response_projection(model):
    """Install before wrapping with FSDP so the decoder and LM head share its forward."""
    if model.config.model_type not in {"qwen2", "qwen3", "llama"} or not isinstance(
        model.get_output_embeddings(), torch.nn.Linear
    ):
        raise ValueError("Direct-OPD response projection requires a supported text decoder and linear LM head")

    original_forward = type(model).forward

    def forward(self, *args, opd_projection=None, **kwargs):
        if opd_projection is None:
            return original_forward(self, *args, **kwargs)
        rows, columns, targets, candidates, top_k, temperature, entropy, chunk_rows = opd_projection
        hidden = self.model(*args, **kwargs, return_dict=True).last_hidden_state[rows, columns]
        head = self.get_output_embeddings()
        return chunked_projection(
            hidden,
            head.weight,
            head.bias,
            targets,
            candidates,
            top_k=top_k,
            temperature=temperature,
            entropy=entropy,
            chunk_rows=chunk_rows,
        )

    model.forward = MethodType(forward, model)
