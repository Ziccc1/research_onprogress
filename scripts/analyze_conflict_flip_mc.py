#!/usr/bin/env python3
"""Compute paired Student alignment from an existing EIR manifest and anonymous counts, without inference."""

import argparse
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics.eir_mc.common import Invalid, digest, read, require, save, seed
from diagnostics.eir_mc.config import config
from diagnostics.eir_mc.report import analyze, csv_text

STUDENTS = ("S17", "S4")


def contributions(point, row):
    # dJ and dQ use the original Student i,j order, whereas D is oriented toward JustRL's A.
    p1, p2 = point["p1"], point["p2"]
    require(point["kind"] == "conflict" and point["dJ"] * point["dQ"] < 0, "non-conflict point")
    first = point["dJ"] > 0
    require(point["a_rank"] == (1 if first else 2) and 0.05 <= p2 <= p1 <= 1, "inconsistent actions")
    gap = (point["dJ"] + point["dQ"]) * (0.5 if first else -0.5)
    scale = p1 * p2 / (p1 + p2) * gap
    return {
        "id": row["id"],
        "layer": row["layer"],
        "p_A": p1 if first else p2,
        "p_B": p2 if first else p1,
        "avg_gap_AB": gap,
        **{f"D_{m}": row[m] for m in STUDENTS},
        **{m: scale * row[m] for m in STUDENTS},
    }


def summarize(rows, layer):
    values = [r for r in rows if r["layer"] == layer]
    n = len(values)
    estimates = {m: [] for m in STUDENTS}
    if n >= 5:
        rng = random.Random(seed("alignment", layer))
        for _ in range(3000):
            sample = rng.choices(values, k=n)
            for m in STUDENTS:
                estimates[m].append(math.fsum(r[m] for r in sample) / n)
    for m in STUDENTS:
        draws = sorted(estimates[m])
        yield {
            "layer": layer,
            "student": m,
            "n": n,
            "alignment": math.fsum(r[m] for r in values) / n if n else None,
            "low_95": draws[74] if draws else None,
            "high_95": draws[2924] if draws else None,
        }


def compute(doc, pack):
    mid = doc["sha256"]
    manifest = doc["payload"]
    require(
        mid == digest(manifest) == pack["manifest"] and manifest["version"] == pack["version"],
        "MC report and manifest do not match",
    )
    points = {digest([mid, p["id"]])[:20]: p for batch in manifest["batches"] for p in batch}
    require(
        len(points) == sum(map(len, manifest["batches"])) and set(points) == {r["id"] for r in pack["rows"]},
        "missing or duplicate MC points",
    )
    details, report = analyze(pack)
    rows = []
    for row in details:
        point = points[row["id"]]
        require(
            all(row[k] == point[k] for k in ("batch", "layer", "pos", "a_rank", "dJ", "dQ", "p2")),
            "MC position mismatch",
        )
        if row["included"] and row["layer"] in ("random", "strong"):
            rows.append(contributions(point, row))
    summary = [s for layer in ("random", "strong") for s in summarize(rows, layer)]
    return {
        "manifest": mid,
        "per_arm": report["target"],
        "incomplete_batches": report["incomplete_batches"],
        "summary": summary,
        "points": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Formal MC directory containing manifest.json")
    args = parser.parse_args()
    root = args.run_dir
    if root is None:
        c = config(SimpleNamespace(config=None, smoke=False))
        root = Path(c["output"]) / c["run_id"] / "formal"
    counts = root / "report/counts.json"
    require(
        counts.is_file() and (root / "manifest.json").is_file(),
        "Need manifest.json and report/counts.json on the MC machine. Run bash scripts/run_eir_mc.sh --merge first.",
    )
    pack = read(counts)
    require(not pack["metadata"]["protocol"]["smoke"], "Use a formal MC report")
    result = compute(read(root / "manifest.json"), pack)
    out = root / "alignment"
    save(out / "alignment.json", result)
    summary = result["summary"]
    text = csv_text(summary, list(summary[0]))
    (out / "alignment.csv").write_text(text, encoding="utf-8")
    print(text, end="")
    print(out / "alignment.json")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
