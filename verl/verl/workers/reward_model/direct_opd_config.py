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

from .direct_opd_mapping import CONTRACT

TRAINING_PAIRS = {"E1": ("1",), "E2": ("2",), "E3": ("1", "2")}


def worker_role(pair, side):
    return f"direct_opd_pair_{pair}_{side}"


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
    config["registered_pairs"] = config["pairs"]
    config["pairs"] = {pair: config["pairs"][pair] for pair in TRAINING_PAIRS[arm]}
    return config
