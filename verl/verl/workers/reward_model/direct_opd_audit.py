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

"""Build and verify pinned Stage 1 tokenizer evidence without model forward or weight loading."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .direct_opd_admission import _json_with_hash, _sha256_file, snapshot_identity, source_identity
from .direct_opd_mapping import CONTRACT, TOP_K, MappingFailure, load_adapters
from .direct_opd_pilot import read_config
from .direct_opd_scoring import plan_state

ARTIFACTS = {"student", "pair_1_pre", "pair_1_post", "pair_2_pre", "pair_2_post"}


def _sections(config):
    return {
        "student": config["student"],
        **{
            f"pair_{pair}_{side}": section[side]
            for pair, section in config["pairs"].items()
            for side in ("pre", "post")
        },
    }


def _bindings(config):
    return {
        "student": config["student"]["controls"],
        **{str(pair): cfg["controls"] for pair, cfg in config["pairs"].items()},
    }


def _domain_coverage(domain_payload, adapters):
    counts = {scope: Counter() for scope in (*map(str, adapters), "joint")}
    for line in domain_payload.splitlines():
        state = json.loads(line)
        ids = state["candidate_ids"]
        history = state["history_ids"]
        messages = state["messages"]
        if (
            len(ids) != TOP_K
            or len(set(ids)) != TOP_K
            or any(type(i) is not int or i < 0 for i in (*ids, *history))
            or not messages
            or not all(isinstance(msg["role"], str) and isinstance(msg["content"], str) for msg in messages)
        ):
            raise ValueError("Audit records require original messages, history IDs and distinct ordered Top-16")
        supports = {}
        for pair, adapter in adapters.items():
            context = None
            failure = None
            try:
                context = adapter.prompt(messages)
                for index in history:
                    context = adapter.append_history(context, index)
            except MappingFailure as exc:
                failure = exc.code
            plan = plan_state(adapter, pair, 0, len(history), ids, context, failure, float("inf"))
            supports[str(pair)] = [reason is None for reason in plan.failures]
        supports["joint"] = [all(group) for group in zip(*supports.values(), strict=True)]
        for scope, flags in supports.items():
            counts[scope].update(
                {
                    "states": 1,
                    "complete_states": int(all(flags)),
                    "candidates": TOP_K,
                    "mapped_candidates": sum(flags),
                }
            )
    if not counts["joint"]:
        raise ValueError("Audit data must contain at least one registered state")
    return {scope: dict(value) for scope, value in counts.items()}


def create_tokenizer_audit(config, domain, data_version):
    if set(config["pairs"]) != {"1", "2"} or not data_version.strip():
        raise ValueError("Tokenizer audit requires all five models and a registered data version")
    payload = domain.read_bytes()
    adapters = load_adapters(config)
    return {
        "schema": 1,
        "contract": CONTRACT,
        "top_k": TOP_K,
        "source_sha256": source_identity(),
        "artifacts": {name: snapshot_identity(section) for name, section in _sections(config).items()},
        "controls": _bindings(config),
        "mapping": {str(pair): adapter.mapping.audit() for pair, adapter in adapters.items()},
        "audit_data": {"version": data_version, "sha256": hashlib.sha256(payload).hexdigest()},
        "domain_coverage": _domain_coverage(payload, adapters),
    }


def verify_tokenizer_audit(config, *, live_student=None):
    lock = config.get("tokenizer_audit")
    if not isinstance(lock, dict) or not lock.get("manifest") or not lock.get("sha256"):
        raise ValueError("Require SHA-pinned Stage 1 tokenizer audit")
    record = _json_with_hash(Path(lock["manifest"]), lock["sha256"])
    if (
        record.get("schema") != 1
        or record.get("contract") != CONTRACT
        or record.get("top_k") != TOP_K
        or set(record["artifacts"]) != ARTIFACTS
        or set(record["mapping"]) != {"1", "2"}
        or set(record["controls"]) != {"student", "1", "2"}
        or record["source_sha256"] != source_identity()
        or not record["audit_data"]["version"]
    ):
        raise ValueError("Tokenizer audit scope or source identity is invalid")
    domain = Path(lock["audit_domain"])
    if _sha256_file(domain) != record["audit_data"]["sha256"]:
        raise ValueError("Tokenizer audit data identity differs")
    for name, section in _sections(config).items():
        if snapshot_identity(section) != record["artifacts"][name]:
            raise ValueError(f"Tokenizer audit artifact mismatch: {name}")
    if any(record["controls"].get(name) != value for name, value in _bindings(config).items()):
        raise ValueError("Active special-token bindings differ from audited bindings")
    adapters = load_adapters(config, live_student=live_student)
    for pair, adapter in adapters.items():
        if adapter.mapping.audit() != record["mapping"][str(pair)]:
            raise ValueError(f"Active token mapping differs from audited mapping: Pair {pair}")
    counts = _domain_coverage(domain.read_bytes(), adapters)
    for scope, value in counts.items():
        if (scope != "joint" or len(adapters) == 2) and record["domain_coverage"].get(scope) != value:
            raise ValueError(f"Tokenizer audit coverage evidence mismatches scope {scope}")
    return adapters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--domain", type=Path, required=True)
    parser.add_argument("--data-version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Audit all five snapshots before the Pilot seed and thresholds have to be registered.
    config = read_config(args.config, arm="E3")
    audit = create_tokenizer_audit(config, args.domain, args.data_version)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"{args.output}: {_sha256_file(args.output)}")


if __name__ == "__main__":
    main()
