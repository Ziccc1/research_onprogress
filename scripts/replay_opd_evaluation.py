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


"""Report metrics from one pinned, already-graded evaluation artifact; never generate samples."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def replay(rows, manifest, manifest_sha, rows_sha, split):
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha:
        raise ValueError("manifest SHA-256 mismatch")
    doc = json.loads(raw)
    if doc.get("schema") != 1 or split not in ("validation", "heldout"):
        raise ValueError("unsupported evaluation schema or split")
    reg = doc["splits"][split]
    keys, seeds = reg["prompt_keys"], reg["request_seeds"]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or any(
            not isinstance(k, str)
            or len(k) != 64
            or any(c not in "0123456789abcdef" for c in k)
            for k in keys
        )
        or len(seeds) != 32
        or len(set(seeds)) != 32
        or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds)
    ):
        raise ValueError("invalid registered prompts or seeds")
    expected = set(keys)
    groups = defaultdict(dict)
    benchmarks = {}
    digest = hashlib.sha256()
    with rows.open("rb") as stream:
        for raw_line in stream:
            digest.update(raw_line)
            r = json.loads(raw_line)
            k, i, seed = r["prompt_key"], r["sample_index"], r["request_seed"]
            b, acc = r["benchmark"], r["acc"]
            if (
                k not in expected
                or type(i) is not int
                or not 0 <= i < 32
                or type(seed) is not int
                or seed != seeds[i]
                or i in groups[k]
                or type(acc) is not bool
                or r["split"] != split
                or r["evaluation_manifest_sha256"] != manifest_sha
                or not isinstance(b, str)
                or not b
                or benchmarks.setdefault(k, b) != b
            ):
                raise ValueError("unexpected or duplicate registered evaluation row")
            groups[k][i] = acc
    if digest.hexdigest() != rows_sha:
        raise ValueError("generation rows SHA-256 mismatch")
    if set(groups) != expected or any(len(row) != 32 for row in groups.values()):
        raise ValueError("incomplete registered evaluation")
    by_benchmark = defaultdict(list)
    for key, samples in groups.items():
        by_benchmark[benchmarks[key].lower()].append(sum(samples.values()) / 32)
    metrics = {}
    for b, means in sorted(by_benchmark.items()):
        metrics[f"val/{b}/avg@32"] = math.fsum(means) / len(means)
        metrics[f"val/{b}/pass@32"] = sum(v > 0 for v in means) / len(means)
    if {"aime24", "aime25"} <= by_benchmark.keys():
        metrics["val/aime24_aime25/avg@32"] = (
            metrics["val/aime24/avg@32"] + metrics["val/aime25/avg@32"]
        ) / 2
    return {
        "source": "archived_acc",
        "split": split,
        "rows_sha256": rows_sha,
        "evaluation_manifest_sha256": manifest_sha,
        "requests": 32 * len(groups),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument(
        "--rows-sha256", required=True, help="Digest from the trusted archived run"
    )
    parser.add_argument("--split", choices=("validation", "heldout"), required=True)
    args = parser.parse_args()
    try:
        report = replay(
            args.rows, args.manifest, args.manifest_sha256, args.rows_sha256, args.split
        )
    except (KeyError, ValueError, OSError, TypeError) as error:
        parser.exit(2, f"Replay rejected: {error}\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
