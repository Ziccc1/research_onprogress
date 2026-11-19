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

import __future__

import ast
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "verl"
package = ModuleType("_runtime_correctness")
package.__path__ = [str(ROOT / "workers" / "reward_model")]
sys.modules[package.__name__] = package
scoring = importlib.import_module(package.__name__ + ".direct_opd_scoring")


class Config(dict):
    __getattr__ = dict.__getitem__


def load_definitions(path, names, namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in selected} == set(names)
    for node in selected:
        node.decorator_list = []
    code = compile(ast.Module(body=selected, type_ignores=[]), path, "exec", __future__.annotations.compiler_flag)
    exec(code, namespace)


@pytest.mark.parametrize("shuffle", [False, True])
def test_zero_offset_uses_the_original_sampler_entry(shuffle):
    namespace = {}
    load_definitions("trainer/main_ppo.py", {"create_rl_sampler"}, namespace)
    settings = Config(shuffle=shuffle, sampler=None, train_prompt_offset=0, seed=42)
    sampler = namespace["create_rl_sampler"](settings, range(5))
    assert sorted(sampler) == list(range(5))
    assert len(sampler) == 5
    if not shuffle:
        assert list(sampler) == list(range(5))


def test_nonzero_offset_is_explicitly_unsupported():
    namespace = {}
    load_definitions("trainer/main_ppo.py", {"create_rl_sampler"}, namespace)
    with pytest.raises(NotImplementedError, match="train_prompt_offset"):
        namespace["create_rl_sampler"](Config(shuffle=False, sampler=None, train_prompt_offset=2), range(5))


def test_training_entry_does_not_import_the_missing_sampler():
    tree = ast.parse((ROOT / "trainer" / "main_ppo.py").read_text(encoding="utf-8"))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == "verl.experimental.dataset.sampler"]
    assert imports
    assert all(alias.name != "SequentialOffsetSampler" for node in imports for alias in node.names)


def test_teacher_forward_enters_the_autocast_context_and_keeps_fp32_logprob(monkeypatch):
    active, entered = [], []

    class Autocast:
        def __init__(self, **kwargs):
            entered.append(kwargs)

        def __enter__(self):
            active.append(True)

        def __exit__(self, *args):
            active.pop()

    class Model:
        def __call__(self, input_ids, **kwargs):
            assert active
            logits = torch.arange(32, dtype=torch.float32).expand(*input_ids.shape, 32)
            return SimpleNamespace(logits=logits)

    monkeypatch.setattr(torch, "autocast", Autocast)
    plan = scoring.StatePlan(1, 0, 0, (1, 2), "prefix", tuple(range(16)), tuple(range(16)), (None,) * 16)
    (row,) = scoring.score_teacher_states(Model(), (plan,), device="cpu", max_input_tokens=8, micro_batch_size=1)
    assert entered == [{"device_type": "cpu", "dtype": torch.bfloat16, "enabled": False}]
    expected = torch.arange(32, dtype=torch.float32).log_softmax(-1)[:16]
    torch.testing.assert_close(torch.tensor(row.scores), expected)
    assert not active


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize("valid_states", [1, 2])
def test_metrics_include_valid_zeros_and_ignore_nonfinite_padding(dimensions, valid_states):
    namespace = {"torch": torch}
    load_definitions("trainer/ppo/metric_utils.py", {"_compute_response_info", "compute_data_metrics"}, namespace)
    values = torch.tensor([[2.0, 0.0, float("nan")]])
    if dimensions == 3:
        values = torch.stack((values, torch.tensor([[0.0, 0.0, float("nan")]])), dim=-1)
    before = values.clone()
    mask = torch.tensor([[True, valid_states == 2, False]])
    batch = SimpleNamespace(
        batch={
            "responses": torch.ones(1, 3, dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, int(valid_states == 2), 0]]),
            "response_mask": mask,
            "token_level_scores": values, "token_level_rewards": values,
            "true_reward_score": torch.tensor([[1.0, 0.0, float("nan")]]),
            "advantages": values, "returns": values,
        },
        non_tensor_batch={},
    )
    result = namespace["compute_data_metrics"](batch, use_critic=False)
    mean_key = "critic/advantages/mean_overall" if dimensions == 3 else "critic/advantages/mean"
    expected_values = values[mask].flatten()
    assert result["critic/score/mean"] == result["critic/rewards/mean"] == 2.0
    assert result["critic/true_reward/mean"] == 1.0
    assert result[mean_key] == result["critic/returns/mean"] == expected_values.mean().item()
    assert result["critic/advantages/std"] == expected_values.std(unbiased=False).item()
    assert result["critic/advantages/min"] == expected_values.min().item()
    assert all(torch.isfinite(torch.as_tensor(value)).all() for value in result.values())
    torch.testing.assert_close(values, before, equal_nan=True)


@pytest.mark.parametrize("log_ratio,expected_clipfrac", [(1.0, 1.0), (0.05, 0.0)])
def test_topk_clipfrac_is_a_fraction_without_changing_policy_loss_or_gradient(log_ratio, expected_clipfrac):
    namespace = {"torch": torch, "AlgoConfig": type("AlgoConfig", (), {})}
    load_definitions("utils/torch_functional.py", {"masked_sum", "masked_mean"}, namespace)
    namespace["verl_F"] = SimpleNamespace(masked_mean=namespace["masked_mean"])
    load_definitions("trainer/ppo/core_algos.py", {"agg_loss", "compute_policy_loss_vanilla"}, namespace)
    current = torch.full((1, 1, 16), log_ratio, requires_grad=True)
    loss, metrics = namespace["compute_policy_loss_vanilla"](
        old_log_prob=torch.zeros_like(current), log_prob=current,
        advantages=torch.ones_like(current), response_mask=torch.ones(1, 1),
        config=Config(clip_ratio=0.2, clip_ratio_low=None, clip_ratio_high=None),
    )
    assert metrics["actor/pg_clipfrac"] == expected_clipfrac
    expected_ratio = torch.tensor(log_ratio).exp().clamp(max=1.2)
    torch.testing.assert_close(loss, -16 * expected_ratio)
    loss.backward()
    expected_gradient = 0.0 if expected_clipfrac else -torch.tensor(log_ratio).exp().item()
    torch.testing.assert_close(current.grad, torch.full_like(current, expected_gradient))


@pytest.mark.parametrize("temperature,accepted", [(1.0, True), (0.7, False), (float("nan"), False)])
def test_baseline_rejects_a_silently_ignored_teacher_temperature(temperature, accepted):
    namespace = {"Path": Path}
    load_definitions("workers/reward_model/direct_opd_admission.py", {"require_baseline_runtime"}, namespace)
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout={"teacher_temperature": temperature}, actor={}, model={"path": "student"}, ref={},
        ),
        reward_model={}, data={},
    )
    if accepted:
        namespace["require_baseline_runtime"](config)
    else:
        with pytest.raises(ValueError, match="teacher_temperature"):
            namespace["require_baseline_runtime"](config)


def test_budget_checkpoint_call_uses_a_token_upper_bound():
    tree = ast.parse((ROOT / "trainer" / "ppo" / "ray_trainer.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "checkpoint_before_budget_risk"]
    assert len(calls) == 1
    expression = ast.Expression(calls[0].args[0])
    owner = SimpleNamespace(
        direct_opd_arm_config={"prompts": 128, "responses": 4},
        config=SimpleNamespace(data=SimpleNamespace(max_response_length=2048)),
    )
    assert eval(compile(expression, "budget", "eval"), {"self": owner}) == 128 * 4 * 2048


@pytest.mark.parametrize("requested,available", [(300, 2), (2, 2)])
def test_dense_step_budget_rejects_insufficient_filtered_batches(requested, available):
    tree = ast.parse((ROOT / "trainer" / "ppo" / "ray_trainer.py").read_text(encoding="utf-8"))
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RayPPOTrainer")
    method = next(
        node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == "_create_dataloader"
    )
    guard = next(node for node in method.body if isinstance(node, ast.If)
                 and "available_training_steps" in ast.unparse(node.test))
    code = compile(ast.Module(body=[guard], type_ignores=[]), "training_budget", "exec")
    namespace = {
        "self": SimpleNamespace(direct_opd_training=object()),
        "total_training_steps": requested, "available_training_steps": available,
    }
    if requested > available:
        with pytest.raises(ValueError, match="complete batches"):
            exec(code, namespace)
    else:
        exec(code, namespace)
