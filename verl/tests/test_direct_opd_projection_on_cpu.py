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


import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_direct_opd_handoff_on_cpu import configuration, scoring, sequence
from torch.nn import functional as F

path = Path(__file__).resolve().parents[1] / "verl/models/transformers/direct_opd.py"
spec = importlib.util.spec_from_file_location("opd_projection", path)
head = importlib.util.module_from_spec(spec)
spec.loader.exec_module(head)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fixed_candidates", [False, True])
def test_projection_log_probs_entropy_and_gradients(dtype, fixed_candidates):
    torch.manual_seed(29)
    hidden = (torch.randn(13, 24) / 5).requires_grad_()
    weight = (torch.randn(2049, 24) / 4).requires_grad_()
    bias = (torch.randn(2049) / 5).requires_grad_()
    targets = torch.randint(0, len(weight), (len(hidden),))
    temperature = 0.8
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        logits = F.linear(hidden, weight, bias).div(temperature)
        candidates = logits.topk(16, dim=-1).indices
        if fixed_candidates:
            # Includes duplicate IDs and overlaps the sampled target.
            candidates[:, :2] = targets[:, None]
        output = head.chunked_projection(
            hidden,
            weight,
            bias,
            targets,
            candidates if fixed_candidates else None,
            top_k=16,
            temperature=temperature,
            entropy=True,
            chunk_rows=4,
        )
    assert torch.equal(candidates, output.candidate_ids)
    norm = logits.float().log_softmax(dim=-1)
    expected = (
        norm.gather(-1, targets[:, None]).squeeze(-1),
        norm.gather(-1, candidates),
        -(norm.exp() * norm).sum(-1),
    )
    coefficients = [torch.randn_like(values) for values in expected]
    actual = (output.log_probs, output.candidate_log_probs, output.entropy)
    for new, old in zip(actual, expected, strict=True):
        torch.testing.assert_close(new, old, atol=5e-6, rtol=0)

    inputs = (hidden, weight, bias)
    expected_grads = torch.autograd.grad(
        sum((x * g).sum() for x, g in zip(expected, coefficients, strict=True)), inputs
    )
    actual_grads = torch.autograd.grad(sum((x * g).sum() for x, g in zip(actual, coefficients, strict=True)), inputs)
    tolerance = 3e-6 if dtype == torch.float32 else 0.04
    for new, old in zip(actual_grads, expected_grads, strict=True):
        difference = (new - old).abs().max().item()
        cosine = F.cosine_similarity(new.flatten(), old.flatten(), dim=0).item()
        print(f"{dtype} fixed={fixed_candidates}: grad max_abs={difference:.8g}, cos={cosine:.8f}")
        assert difference <= tolerance
        assert cosine > 0.9999


def test_large_vocab_bf16_uses_fp32_normalization_and_no_saved_logits():
    hidden = torch.zeros(9, 3, requires_grad=True)
    weight = torch.zeros(151936, 3, requires_grad=True)
    targets = torch.arange(len(hidden))
    shapes = []
    with torch.autograd.graph.saved_tensors_hooks(lambda x: (shapes.append(tuple(x.shape)), x)[1], lambda x: x):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = head.chunked_projection(hidden, weight, None, targets, top_k=16, chunk_rows=2)
            legacy = -F.linear(hidden.detach(), weight.detach()).logsumexp(dim=-1)
        actual.log_probs.sum().backward()
    expected = -torch.tensor(len(weight), dtype=torch.float64).log().float()
    torch.testing.assert_close(actual.log_probs, expected.expand_as(actual.log_probs), atol=2e-6, rtol=0)
    assert (legacy.float() - expected).abs().max() > 1e-3
    assert all(len(weight) not in shape or shape == tuple(weight.shape) for shape in shapes)
    print(f"151936 vocab legacy max_abs={(legacy.float() - expected).abs().max().item():.8g}")


def test_response_coordinates_and_empty_rank_are_differentiable():
    mask = torch.tensor([[0, 1, 1, 1, 0], [1, 1, 1, 0, 0], [0, 1, 0, 0, 0]])
    indices = mask.flatten().nonzero().flatten()
    valid, predictors = head.response_predictors(mask, indices, 3)
    assert valid.tolist() == [0, 1, 3]
    assert indices[predictors].tolist() == [1, 2, 6]
    hidden = torch.empty(0, 4, requires_grad=True)
    weight = torch.randn(17, 4, requires_grad=True)
    output = head.chunked_projection(hidden, weight, None, torch.empty(0, dtype=torch.long), top_k=16, chunk_rows=2)
    output.candidate_log_probs.sum().backward()
    assert not weight.grad.any()
    assert output.log_probs.shape == (0,)


@pytest.mark.parametrize("candidate_count", [16, 17])
@torch.no_grad()
def test_teacher_projection_matches_full_forward_and_preserves_advantages(candidate_count):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(52)
    config = Qwen3Config(
        vocab_size=67,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    teacher = Qwen3ForCausalLM(config).eval()
    predictors = torch.tensor([[1, 2, 3], [0, 1, -1], [-1, -1, -1]])
    targets = torch.randint(config.vocab_size, (3, 3, candidate_count))
    inputs = {
        "input_ids": torch.randint(config.vocab_size, (3, 4)),
        "predictors": predictors,
        "candidate_ids": targets,
        "attention_mask": torch.arange(4) < torch.tensor([[4], [2], [1]]),
        "position_ids": torch.arange(4).expand(3, 4),
    }
    valid = predictors >= 0
    settings = dict(device="cpu", logit_chunk_size=2, vocab_size=config.vocab_size)
    head.install_response_projection(teacher)

    def score_pair(model, budget, optimized):
        return sequence.score_teacher_sequences(
            model,
            inputs,
            token_budget=budget,
            project_response_only=optimized,
            **settings,
        )

    baseline_pre, baseline_codes = score_pair(teacher, 4, False)
    optimized_pre, optimized_codes = score_pair(teacher, 12, True)
    assert torch.equal(optimized_codes, baseline_codes)
    teacher.model.layers[0].mlp.down_proj.weight.mul_(1.5)
    baseline_post, _ = score_pair(teacher, 4, False)
    optimized_post, _ = score_pair(teacher, 12, True)
    # W2S can request a 17th diagnostic log-prob, but the loss remains Top-16.
    student_log_probs = torch.randn_like(baseline_pre[..., :16])
    rollout = SimpleNamespace(
        response_mask=valid, student_log_probs=student_log_probs, student_q=student_log_probs.softmax(dim=-1)
    )
    baseline = scoring.dense_reward_from_shifts(rollout, (baseline_post - baseline_pre)[..., :16][valid])
    optimized = scoring.dense_reward_from_shifts(rollout, (optimized_post - optimized_pre)[..., :16][valid])
    for old, new in (
        (baseline_pre, optimized_pre),
        (baseline_post, optimized_post),
        (baseline["rm_scores"], optimized["rm_scores"]),
    ):
        torch.testing.assert_close(new, old, atol=2e-6, rtol=0)
        print(f"teacher / token_reward_direct advantage max_abs={(new - old).abs().max().item():.8g}")

    bf16_teacher = copy.deepcopy(teacher).to(torch.bfloat16)
    head.install_response_projection(bf16_teacher)
    bf16_post, _ = score_pair(bf16_teacher, 12, True)
    torch.testing.assert_close(bf16_post[valid], optimized_post[valid], atol=0.015, rtol=0)
    print(f"teacher bf16 CPU max_abs={(bf16_post - optimized_post).abs().max().item():.8g}")

    targets[0, 1, -1] = config.vocab_size
    inputs["input_ids"][1, 1] = config.vocab_size
    old_scores, old_codes = score_pair(teacher, 4, False)
    new_scores, new_codes = score_pair(teacher, 12, True)
    assert torch.equal(old_codes, new_codes)
    torch.testing.assert_close(old_scores, new_scores, equal_nan=True, atol=2e-6, rtol=0)


def test_8k_teacher_budget_includes_prompt():
    runtime = configuration.default_training_config(
        "models",
        arm="E3",
        student_path="student",
        dataset="train",
        prompts=2,
        responses=1,
    )
    with pytest.raises(ValueError, match="9215"):
        configuration.configure_teacher_runtime(runtime, {}, max_trajectory=9215)
    configuration.configure_teacher_runtime(
        runtime,
        {"opd_teacher_max_input_tokens": 9216, "opd_teacher_forward_token_budget": 18432},
        max_trajectory=9215,
    )
    assert runtime["max_input_tokens"] == 9216
    assert runtime["teacher_forward_token_budget"] == 18432


def test_legacy_bf16_opd_objective_and_gradient():
    torch.manual_seed(74)
    hidden = (torch.randn(12, 24) / 5).requires_grad_()
    weight = (torch.randn(512, 24) / 4).requires_grad_()
    targets = torch.randint(0, len(weight), (len(hidden),))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = F.linear(hidden, weight)
        ids = logits.topk(16).indices
        old_normalizer = logits.logsumexp(dim=-1, keepdim=True)
        old_candidates = logits.gather(-1, ids) - old_normalizer
        old_target = (logits.gather(-1, targets[:, None]) - old_normalizer).squeeze(-1)
        new = head.chunked_projection(hidden, weight, None, targets, ids, top_k=16, chunk_rows=4)
    teacher_shift = torch.randn_like(new.candidate_log_probs) / 10
    old_advantage = old_candidates.detach().float().softmax(-1) * teacher_shift
    new_advantage = new.candidate_log_probs.detach().softmax(-1) * teacher_shift
    reference = old_target.detach().float() + torch.linspace(-0.1, 0.1, len(targets))
    old_policy = old_candidates.detach().float() + 0.01

    def loss(candidate_log_prob, target_log_prob, advantage):
        ratio = (candidate_log_prob.float() - old_policy).exp()
        kl = reference - target_log_prob.float()
        return -(ratio * advantage).mean() + (kl.expm1() - kl).mean()

    for old, updated, tolerance in (
        (old_candidates.float(), new.candidate_log_probs, 0.06),
        (old_target.float(), new.log_probs, 0.06),
        (old_advantage, new_advantage, 0.001),
    ):
        difference = (old - updated).abs().max().item()
        print(f"legacy BF16 max_abs={difference:.8g}")
        assert difference < tolerance
    prior = torch.autograd.grad(loss(old_candidates, old_target, old_advantage), (hidden, weight))
    actual = torch.autograd.grad(loss(new.candidate_log_probs, new.log_probs, new_advantage), (hidden, weight))
    for old, updated in zip(prior, actual, strict=True):
        difference = (old - updated).abs().max().item()
        cosine = F.cosine_similarity(old.flatten(), updated.flatten(), dim=0, eps=1e-12).item()
        print(f"legacy BF16 grad max_abs={difference:.8g}, cos={cosine:.8f}")
        assert difference < 0.003
        assert cosine > 0.95
