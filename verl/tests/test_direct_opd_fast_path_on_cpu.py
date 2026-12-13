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

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.workers.reward_manager.naive import NaiveRewardManager
from verl.workers.reward_model.direct_opd_config import configure_teacher_runtime, default_training_config
from verl.workers.reward_model.direct_opd_mapping import TOP_K
from verl.workers.reward_model.direct_opd_metrics import implicit_reward_metrics
from verl.workers.reward_model.direct_opd_sequence import (
    score_teacher_sequences,
    sequence_inputs,
)
from verl.workers.reward_model.direct_opd_update import (
    RecoveryRequired,
    _publish_checkpoint,
    verify_checkpoint_manifest,
)


def _dummy_math_score(data_source, solution_str, ground_truth, extra_info=None):
    ok = str(ground_truth) in solution_str
    return {"score": 1.0 if ok else 0.0, "acc": ok}


class _DummyTokenizer:
    def batch_decode(self, seqs, skip_special_tokens=True):
        return [" ".join(str(x) for x in s) for s in seqs]

    def decode(self, seq, skip_special_tokens=True):
        ids = seq.tolist() if hasattr(seq, "tolist") else list(seq)
        return " ".join(str(x) for x in ids)


class _TinyCausalLM(torch.nn.Module):
    def __init__(self, vocab_size=32, hidden=16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, hidden)
        self.head = torch.nn.Linear(hidden, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        return SimpleNamespace(logits=self.head(self.emb(input_ids)))


def test_vectorized_sequence_inputs_matches_reference():
    torch.manual_seed(0)
    # Batch of 4: row 2 has empty response (inactive), others varied left-padded prompts & right-padded responses
    prompt_width, resp_width = 5, 6
    prompts = torch.tensor([
        [0, 0, 10, 11, 12],
        [1, 2, 3, 4, 5],
        [0, 7, 8, 9, 10],
        [0, 0, 0, 13, 14],
    ])
    responses = torch.tensor([
        [20, 21, 22, 0, 0, 0],
        [23, 24, 25, 26, 27, 0],
        [0, 0, 0, 0, 0, 0],
        [28, 29, 0, 0, 0, 0],
    ])
    input_ids = torch.cat([prompts, responses], dim=1)
    attn_prompt = torch.tensor([
        [0, 0, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1],
        [0, 0, 0, 1, 1],
    ])
    resp_mask = (responses != 0).long()
    attention_mask = torch.cat([attn_prompt, resp_mask], dim=1)
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)

    topk_ids = torch.arange(1, TOP_K + 1).view(1, 1, TOP_K).expand(4, resp_width, TOP_K).clone()
    topk_lp = -torch.rand(4, resp_width, TOP_K)
    student_lp = -torch.rand(4, resp_width, TOP_K)

    rollout = SimpleNamespace(
        student_inputs=(input_ids, attention_mask, position_ids),
        messages=[[{"role": "user", "content": "x"}]] * 4,
        responses=responses,
        response_mask=resp_mask.bool(),
        topk_ids=topk_ids,
        topk_log_probs=topk_lp,
        student_log_probs=student_lp,
    )
    out = sequence_inputs(rollout, max_input_tokens=32, include_sampled_action=True)

    # Verify against row-by-row reference
    active = resp_mask.bool().any(dim=-1)
    lengths = (attention_mask.bool().sum(-1) - 1).masked_fill(~active, 1)
    width = int(lengths.max())
    ref_ids = input_ids.new_zeros((4, width))
    ref_pos = torch.zeros_like(ref_ids)
    for row in active.nonzero().flatten().tolist():
        keep = attention_mask[row].bool().nonzero().flatten()[:-1]
        ref_ids[row, : len(keep)] = input_ids[row, keep]
        ref_pos[row, : len(keep)] = position_ids[row, keep]

    assert torch.equal(out["input_ids"], ref_ids)
    assert torch.equal(out["position_ids"], ref_pos)
    assert out["candidate_ids"].shape == (4, resp_width, TOP_K + 1)


def test_dynamic_batching_teacher_scoring_matches_static():
    torch.manual_seed(1)
    model = _TinyCausalLM(vocab_size=32).eval()
    inputs = {
        "row_ids": torch.arange(6),
        "input_ids": torch.randint(0, 32, (6, 10)),
        "attention_mask": torch.tensor([
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        ], dtype=torch.bool),
        "position_ids": torch.arange(10).unsqueeze(0).expand(6, -1).clone(),
        "predictors": torch.tensor([
            [1, 2, -1, -1],
            [4, 5, 6, 7],
            [1, -1, -1, -1],
            [5, 6, 7, 8],
            [2, 3, -1, -1],
            [3, 4, -1, -1],
        ]),
        "candidate_ids": torch.randint(0, 32, (6, 4, 3)),
    }
    s_static, f_static = score_teacher_sequences(
        model, inputs, device="cpu", token_budget=20, logit_chunk_size=3, vocab_size=32, dynamic_batching=False,
    )
    s_dyn, f_dyn = score_teacher_sequences(
        model, inputs, device="cpu", token_budget=20, logit_chunk_size=3, vocab_size=32, dynamic_batching=True,
    )
    assert torch.equal(f_static, f_dyn)
    assert torch.allclose(s_static, s_dyn, atol=1e-6, equal_nan=True)


def test_implicit_reward_metrics_torch_matches_numpy():
    torch.manual_seed(2)
    r1 = torch.randn(64, 16)
    r2 = torch.randn(64, 16)
    avg = 0.5 * (r1 + r2)
    metrics = implicit_reward_metrics({"pair_1": r1, "pair_2": r2}, avg, include_geometry=True)
    for name, arr in (("pair_1", r1.numpy()), ("pair_2", r2.numpy()), ("average", avg.numpy())):
        assert metrics[f"implicit_reward/{name}/mean"] == pytest.approx(float(arr.mean(dtype=np.float64)), abs=1e-12)
        assert metrics[f"implicit_reward/{name}/std"] == pytest.approx(float(arr.std(dtype=np.float64)), abs=1e-12)
        for p, v in zip((1, 5, 50, 95, 99), np.percentile(arr, (1, 5, 50, 95, 99)), strict=True):
            assert metrics[f"implicit_reward/{name}/p{p}"] == pytest.approx(float(v), abs=1e-12)


def test_parallel_checkpoint_manifest_publish_and_verify(tmp_path):
    files = ("shard_0.pt", "shard_1.pt", "shard_2.pt", "shard_3.pt")
    for name in files:
        (tmp_path / name).write_bytes(f"payload-{name}".encode())
    _publish_checkpoint(
        tmp_path, committed_step=3, expected_files=files,
        config_digest="cfg123", update_id="upd1", update_digest="udig1",
    )
    payload = verify_checkpoint_manifest(tmp_path, files, config_digest="cfg123")
    assert payload["committed_step"] == 3
    (tmp_path / "shard_2.pt").write_bytes(b"corrupted")
    with pytest.raises(RecoveryRequired, match="Corrupt checkpoint shard: shard_2.pt"):
        verify_checkpoint_manifest(tmp_path, files, config_digest="cfg123")


def test_naive_reward_manager_parallel_and_serial_equivalence():
    n_items = 12
    prompts = torch.tensor([[1, 2, 3]] * n_items)
    responses = torch.tensor([[5, 6, 0]] * n_items)
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 0]] * n_items)
    gts = ["5 6" if i % 2 == 0 else "9 9" for i in range(n_items)]
    data = DataProto.from_dict(
        tensors={"prompts": prompts, "responses": responses, "attention_mask": attention_mask},
        non_tensors={
            "reward_model": np.array([{"ground_truth": gt} for gt in gts], dtype=object),
            "data_source": np.array(["math"] * n_items, dtype=object),
        },
    )
    mgr_parallel = NaiveRewardManager(tokenizer=_DummyTokenizer(), num_examine=1, compute_score=_dummy_math_score)
    mgr_lambda = NaiveRewardManager(
        tokenizer=_DummyTokenizer(), num_examine=1,
        compute_score=lambda data_source, solution_str, ground_truth, extra_info=None: _dummy_math_score(
            data_source, solution_str, ground_truth, extra_info
        ),
    )
    out_p = mgr_parallel(data, return_dict=True)
    out_s = mgr_lambda(data, return_dict=True)
    assert torch.equal(out_p["reward_tensor"], out_s["reward_tensor"])
    assert out_p["reward_extra_info"]["acc"] == out_s["reward_extra_info"]["acc"]


def test_configure_teacher_runtime_fast_flags():
    cfg = default_training_config(
        "/tmp/models", arm="E3", student_path="/tmp/models/student",
        dataset="/tmp/data.parquet", prompts=128, responses=4,
    )
    assert cfg["teacher_logit_chunk_size"] == 2048
    configure_teacher_runtime(
        cfg,
        {"opd_teacher_unsharded": True, "opd_teacher_concurrent_rpc": True},
        max_trajectory=3072,
    )
    assert cfg["teacher_unsharded"] is True
    assert cfg["teacher_concurrent_rpc"] is True
