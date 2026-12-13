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

"""Configuration shared by the Direct-OPD training arms and launchers."""

import json
import math
from pathlib import Path

from .direct_opd_mapping import CONTRACT

TRAINING_PAIRS = {"E1": ("1",), "E2": ("2",), "E3": ("1", "2")}
CENTERED_COSINE_THRESHOLDS = {"E3_CENTERED_COSINE_NEG02": -0.2, "E3_CENTERED_COSINE_NEG04": -0.4}
EIR_THREE_TEACHERS = ("1", "2", "4")
EIR_THREE_TEACHER_MODES = {"EIR_AVG_3": "average", "EIR_ANGLE": "angle"}
WEAK_TO_STRONG_AGGREGATIONS = {"W2S_AVG_3": "average", "W2S_SUM_3": "sum"}
RQ1_REWARD_CONTROLS = {"QUESTA_HALF_REWARD": "half", "QUESTA_DEEPMATH_SHUFFLED": "shuffled"}
QUESTA_DEEPMATH_PROJECTIONS = {
    "QUESTA_DEEPMATH_PARALLEL": "parallel",
    "QUESTA_DEEPMATH_ORTHOGONAL": "orthogonal",
    "QUESTA_DEEPMATH_ORTHOGONAL_CONTROLLED_KL": "orthogonal",
}
CONTROLLED_KL_ARMS = {"QUESTA_DEEPMATH_CONTROLLED_KL", "QUESTA_DEEPMATH_ORTHOGONAL_CONTROLLED_KL"}
DEFAULT_TRAINING_PAIRS = TRAINING_PAIRS | {
    "E4": ("1", "2", "3"),
    "E5": ("1", "2", "3", "4"),
    "SOFT_TOKENWISE_EIR": ("1", "2", "3", "4"),
    "TOKENWISE_EIR": ("1", "2", "3", "4"),
    "RANDOM_TOKENWISE_EIR": ("1", "2", "3", "4"),
    "DYNAMIC_EIR": ("1", "2", "3", "4"),
    "DYNAMIC_EIR_MASK": ("1", "2", "3", "4"),
    "JUSTRL_QUESTA": TRAINING_PAIRS["E3"],
    "JUSTRL_DEEPSCALER": ("1", "3"),
    "JUSTRL_DEEPMATH": ("1", "4"),
    "QUESTA_DEEPSCALER": ("2", "3"),
    "QUESTA_DEEPMATH": ("2", "4"),
    "QUESTA_HALF_REWARD": TRAINING_PAIRS["E2"],
    "QUESTA_DEEPMATH_SHUFFLED": ("2", "4"),
    "DEEPSCALER_DEEPMATH": ("3", "4"),
} | dict.fromkeys(CENTERED_COSINE_THRESHOLDS, TRAINING_PAIRS["E3"]) | dict.fromkeys(
    EIR_THREE_TEACHER_MODES | WEAK_TO_STRONG_AGGREGATIONS, EIR_THREE_TEACHERS,
) | dict.fromkeys(QUESTA_DEEPMATH_PROJECTIONS.keys() | CONTROLLED_KL_ARMS, ("2", "4"))
SEQUENTIAL_PAIR_ORDERS = {"JUSTRL_THEN_QUESTA": (1, 2), "QUESTA_THEN_JUSTRL": (2, 1)}
S2D_DIRECT_IDS = "s2d-direct-ids-v1"


def worker_role(pair, side):
    return f"direct_opd_pair_{pair}_{side}"


def snapshot_key(section):
    return section["model"], section["tokenizer"], section["revision"]


def teacher_score_routes(config):
    """Map logical pair sides to physical scorers for the configured contract."""
    routes = {}
    pre_routes = {}
    for pair, section in sorted(config["pairs"].items(), key=lambda item: int(item[0])):
        pair = int(pair)
        pre = (pair, "pre")
        # Direct-ID sides consume the same Student tensors. Mapped sides may use different contexts.
        if config["contract"] == S2D_DIRECT_IDS:
            routes[pre] = pre_routes.setdefault(snapshot_key(section["pre"]), pre)
        else:
            routes[pre] = pre
        routes[pair, "post"] = (pair, "post")
    return routes


def default_training_config(
    model_root, *, arm, student_path, dataset, prompts, responses, teacher_selection_interval=20, soft_pair_tau=0.2,
):
    """Use the default snapshots without reading an experiment manifest."""
    order = SEQUENTIAL_PAIR_ORDERS.get(arm)
    pair_ids = DEFAULT_TRAINING_PAIRS.get(arm) if order is None else TRAINING_PAIRS["E3"]
    if pair_ids is None:
        raise ValueError(f"Unknown default Direct-OPD training arm: {arm}")
    root = Path(model_root)

    def snapshot(path):
        return {"model": str(path), "tokenizer": str(path), "revision": path.name}

    deepseek = root / "DeepSeek-R1-Distill-Qwen-1.5B" / "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
    nemotron = root / "OpenMath-Nemotron-1.5B" / "59280da0e5508b98f4ae90e8886442f28ed561cb"
    sources = {
        "1": (deepseek, root / "JustRL-DeepSeek-1.5B" / "0637e4096c789c67f9eecbe8355e0bdeddede1c2"),
        "2": (nemotron, root / "QuestA-Nemotron-1.5B" / "5c0f7ec8aec547b31af6e125ea57e30622612a15"),
        "3": (deepseek, root / "DeepScaleR-1.5B-Preview" / "e3f524ce413a296b4d388e7560dd5c82c1c56725"),
        "4": (deepseek, root / "DeepMath-1.5B" / "e234ce1e7ca64e982a586e97c3411e2f75da9068"),
    }
    pairs = {}
    for pair in pair_ids:
        pre, post = sources[pair]
        pairs[pair] = {"pre": snapshot(pre), "post": snapshot(post)}
    config = {
        "student": snapshot(Path(student_path)),
        "pairs": pairs,
        "dataset": str(dataset),
        "prompts": prompts,
        "responses": responses,
        "contract": S2D_DIRECT_IDS,
        "max_input_tokens": 8192,
        "rpc_timeout": 120,
        "rpc_batch_size": 16,
        "teacher_micro_batch_size": 1,
        "teacher_rpc_sequences_per_rank": 64,
        "teacher_forward_token_budget": 32768,
        "teacher_logit_chunk_size": 2048,
    }
    if arm == "SOFT_TOKENWISE_EIR":
        if type(soft_pair_tau) not in (int, float) or not math.isfinite(soft_pair_tau) or soft_pair_tau <= 0:
            raise ValueError("soft_pair_tau must be a finite positive number")
        config["soft_pair_tau"] = float(soft_pair_tau)
    if arm in ("TOKENWISE_EIR", "RANDOM_TOKENWISE_EIR"):
        config["tokenwise_pair_selection"] = True
    if arm == "RANDOM_TOKENWISE_EIR":
        config["shuffle_tokenwise_pairs"] = True
    if arm in ("DYNAMIC_EIR", "DYNAMIC_EIR_MASK"):
        if type(teacher_selection_interval) is not int or teacher_selection_interval < 1:
            raise ValueError("teacher_selection_interval must be a positive integer")
        config["teacher_selection_interval"] = teacher_selection_interval
        config["dynamic_reward_mask"] = arm == "DYNAMIC_EIR_MASK"
    if order is not None:
        config["pair_schedule"] = ((150, order[0]), (300, order[1]))
    if arm in CENTERED_COSINE_THRESHOLDS:
        config["centered_cosine_threshold"] = CENTERED_COSINE_THRESHOLDS[arm]
    if arm in EIR_THREE_TEACHER_MODES:
        config["eir_three_teacher_mode"] = EIR_THREE_TEACHER_MODES[arm]
    if arm in WEAK_TO_STRONG_AGGREGATIONS:
        config["weak_to_strong_aggregation"] = WEAK_TO_STRONG_AGGREGATIONS[arm]
    if arm in RQ1_REWARD_CONTROLS:
        config["rq1_reward_control"] = RQ1_REWARD_CONTROLS[arm]
    if arm in QUESTA_DEEPMATH_PROJECTIONS:
        config["full_mean_reward_projection"] = QUESTA_DEEPMATH_PROJECTIONS[arm]
    if arm in CONTROLLED_KL_ARMS:
        config["half_reward_kl_schedule"] = True
    return config


def configure_teacher_runtime(registered, config, *, max_trajectory):
    for key in ("max_input_tokens", "forward_token_budget", "rpc_sequences_per_rank", "logit_chunk_size"):
        name = "max_input_tokens" if key == "max_input_tokens" else f"teacher_{key}"
        value = config.get(f"opd_teacher_{key}", registered[name])
        if type(value) is not int or value < 1:
            raise ValueError(f"Require a positive integer for {name}")
        registered[name] = value

    for key in ("response_projection", "resident", "reuse_inputs", "unsharded", "concurrent_rpc"):
        if config.get(f"opd_teacher_{key}", False):
            registered[f"teacher_{key}"] = True

    if max_trajectory > min(registered["max_input_tokens"], registered["teacher_forward_token_budget"]):
        raise ValueError(
            f"Teacher must fit one trajectory of {max_trajectory} tokens in both max_input_tokens "
            "and teacher_forward_token_budget"
        )


def read_config(filename, *, arm):
    if arm not in TRAINING_PAIRS:
        raise ValueError("Training arm must be E1, E2, or E3")
    with open(filename, encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("contract") != CONTRACT or set(config["pairs"]) != {"1", "2"}:
        raise ValueError(f"Require {CONTRACT} and both registered Teacher Pairs")
    if "training_prompts" in config:
        if type(config["training_prompts"]) is not int or config["training_prompts"] < 1:
            raise ValueError("Require positive integer training_prompts")
        config["prompts"] = config["training_prompts"]
    for key in ("prompts", "responses", "rpc_batch_size", "teacher_micro_batch_size", "max_input_tokens"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"Require positive integer {key}")
    if not math.isfinite(config["rpc_timeout"]) or config["rpc_timeout"] <= 0:
        raise ValueError("Require a positive scoring timeout")
    config["registered_pairs"] = config["pairs"]
    config["pairs"] = {pair: config["pairs"][pair] for pair in TRAINING_PAIRS[arm]}
    return config
