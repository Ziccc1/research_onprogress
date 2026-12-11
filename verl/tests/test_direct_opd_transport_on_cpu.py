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


import ast
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_direct_opd_handoff_on_cpu import configuration, sequence, student_think_batch, training, update


def test_digest_matches_byte_serialization():
    tensors = {
        "strided": torch.arange(60).reshape(5, 12)[:, ::3],
        "bfloat16": torch.tensor([0.0, -0.0, float("nan")]).bfloat16(),
        "empty": torch.empty(2, 0, dtype=torch.int64),
    }
    digest = hashlib.sha256()
    for name, tensor in tensors.items():
        digest.update(json.dumps((name, str(tensor.dtype), list(tensor.shape))).encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    assert update.dense_payload_digest(tensors, tensors.keys()) == digest.hexdigest()


@pytest.mark.parametrize("arm, expected_routes", [("E3", 4), ("E5", 6), ("W2S_AVG_3", 5), ("W2S_SUM_3", 5)])
def test_routes_reuse_the_same_objects_and_preserve_exact_update(monkeypatch, tmp_path, arm, expected_routes):
    batch = student_think_batch()
    batch.batch["old_log_probs"] = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)
    config = configuration.default_training_config(
        "models",
        arm=arm,
        student_path="student",
        dataset="train",
        prompts=2,
        responses=1,
    )
    objects = {}
    receipts = {}
    registered = {int(pair): None for pair in config["pairs"]}
    calls = []

    def put(value):
        key = f"ref-{len(objects)}"
        objects[key] = deepcopy(value)
        return key

    def group(pair, side, corrupt):
        def call(shards, settings):
            calls.append((pair, side))
            for rank, (shard, (revision, _, _)) in enumerate(zip(shards, settings, strict=True)):
                if isinstance(shard, str):
                    shard = objects[shard]
                ids = shard["row_ids"]
                valid = (shard["predictors"] >= 0).unsqueeze(-1)
                values = shard["candidate_ids"].float().remainder(9) * (-0.1 if side == "post" else -0.2)
                digest = update.dense_payload_digest(shard, sequence.INPUT_FIELDS)
                if corrupt and rank == 0:
                    digest = "wrong digest"
                receipts[rank] = sequence.SequenceReply(
                    rank,
                    revision,
                    digest,
                    values * valid,
                    torch.zeros_like(values, dtype=torch.uint8),
                )
                assert ids.tolist() == [rank]
            return list(receipts)

        return SimpleNamespace(world_size=2, score_direct_opd_sequences=call)

    monkeypatch.setitem(
        __import__("sys").modules,
        "ray",
        SimpleNamespace(
            put=put,
            wait=lambda refs, **_: (refs[-1:], refs[:-1]),
            get=lambda key, **_: receipts[key],
        ),
    )
    trainer = SimpleNamespace(
        actor_rollout_wg=SimpleNamespace(world_size=2),
        config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path))),
    )

    def run(reuse, corrupt=False):
        groups = {
            configuration.worker_role(pair, side): group(pair, side, corrupt and pair == 2 and side == "post")
            for pair in registered
            for side in ("pre", "post")
        }
        runtime = training.DenseTraining(trainer, {**config, "teacher_reuse_inputs": reuse}, config)
        runtime.stop_workers = lambda: None
        calls.clear()
        result = runtime.score(batch, registered, groups, step=1)
        if arm.startswith("W2S_"):
            assert runtime.reward_risk_diagnostics
            assert result["rm_scores"].shape[-1] == 16
            for obj in objects.values():
                assert obj["candidate_ids"].shape[-1] == 17
        assert len(calls) == expected_routes
        return result, runtime.preparation

    original, prior = run(False)
    optimized, current = run(True)
    assert len(objects) == 2  # Both ranks reuse the same inputs across physical checkpoints.
    assert prior == current
    for name in original:
        assert torch.equal(original[name], optimized[name])
    with pytest.raises(update.UpdateRejected, match="ordered input digest"):
        run(True, corrupt=True)


def test_rollout_bf16_shard_cast_matches_bf16_destination():
    path = Path(__file__).resolve().parents[1] / "verl/workers/fsdp_workers.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_materialize_rollout_weight"
    )

    class FixtureDTensor:
        def __init__(self, shards):
            self.shards = shards

        def to(self, **kwargs):
            assert kwargs.pop("non_blocking")
            return FixtureDTensor([x.to(**kwargs) for x in self.shards])

        def full_tensor(self):
            return torch.cat(self.shards)

        def is_floating_point(self):
            return self.shards[0].is_floating_point()

    namespace = {"torch": torch, "DTensor": FixtureDTensor}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    materialize = namespace[node.name]
    source = torch.randn(32, 64)
    sharded = FixtureDTensor(source.chunk(8))
    bf16 = materialize("model.layers.0.self_attn.q_proj.weight", sharded, "cpu", True)
    assert torch.equal(bf16.view(torch.int16), source.bfloat16().view(torch.int16))
    norm = materialize("model.layers.0.input_layernorm.weight", sharded, "cpu", True)
    assert norm.dtype == torch.float32
    assert torch.equal(norm, source)
