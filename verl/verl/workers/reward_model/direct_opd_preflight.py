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

"""Validate local artifacts and Pilot configuration without loading model weights."""

import argparse
import json
import math
from pathlib import Path

from .direct_opd_admission import launcher_admission
from .direct_opd_audit import verify_tokenizer_audit
from .direct_opd_pilot import read_config


def preflight(config, *, arm=None):
    failures = []
    models = [config["student"], *(section[side] for section in config["pairs"].values() for side in ("pre", "post"))]
    for model in models:
        for field, names in (("model", ("config.json",)), ("tokenizer", ("tokenizer.json", "tokenizer_config.json"))):
            path = Path(model[field])
            if path.name != model["revision"] or not all((path / name).is_file() for name in names):
                failures.append(f"{field} revision or required files missing: {path}")
        model_dir = Path(model["model"])
        if not any(
            file.is_file() for pattern in ("*.safetensors", "pytorch_model*.bin") for file in model_dir.glob(pattern)
        ):
            failures.append(f"Local weight files missing: {model_dir}")
    if not Path(config["dataset"]).is_file():
        failures.append(f"Pilot dataset missing: {config['dataset']}")
    if arm is None and (config.get("tau") is None or not math.isfinite(config["tau"]) or config["tau"] < 0):
        failures.append("Set the registered diagnostic tau")
    if arm is None and (
        config.get("epsilon") is None or not math.isfinite(config["epsilon"]) or config["epsilon"] <= 0
    ):
        failures.append("Set the registered diagnostic epsilon")
    if not failures:
        try:
            if arm is not None:
                launcher_admission(config, arm)
            verify_tokenizer_audit(config)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            failures.append(f"Direct-OPD preflight failed: {exc}")
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--arm", choices=("E1", "E2", "E3"))
    args = parser.parse_args()
    config = read_config(args.config, arm=args.arm)
    failures = preflight(config, arm=args.arm)
    print(json.dumps({"ready": not failures, "failures": failures}, ensure_ascii=False))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
