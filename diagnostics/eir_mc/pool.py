"""Incremental, frozen S17 trajectories and multi-teacher scoring."""

import time
from collections import Counter

from .common import ROLES, TEACHERS, Invalid, digest, read, require, save, seed
from .replay import lock_point, mappings, prepare
from .selection import classify, select, summarize


def build(ctx, fleet, items, toks):
    c, root = ctx.c, ctx.root
    ordinary, maps = mappings(c["paths"], toks)
    pool = []
    counts = Counter()
    steps = []

    def path(role, k):
        return root / "pool" / role / (k + ".json.gz")

    order = list(items)
    for start in range(0, len(order), c["pool"]):
        began = time.time()
        keys = order[start : start + c["pool"]]
        jobs = []
        for k in keys:
            out = path("roll", k)
            if not out.exists():
                jobs.append(
                    {"ids": items[k]["ids"], "new": 2048, "seed": seed(c["seed"], k, "rollout"), "out": str(out)}
                )
        fleet.dispatch("rollout", ["S17"], {"S17": jobs})
        jobs = []
        for k in keys:
            out = path("S17", k)
            if out.exists():
                continue
            prompt = items[k]["ids"]
            trajectory = prompt + read(path("roll", k))["tokens"]
            jobs.append(
                {
                    "ids": trajectory[:-1],
                    "indices": list(range(len(prompt) - 1, len(trajectory) - 1)),
                    "out": str(out),
                }
            )
        fleet.dispatch("score", ["S17"], {"S17": jobs})
        valid = []
        for k in keys:
            ctx.tick("align")
            plan = path("plan", k)
            if not plan.exists():
                states, data, filters = prepare(
                    items[k], read(path("roll", k))["tokens"], read(path("S17", k)), toks, ordinary, maps, c
                )
                save(plan, {"states": states, "data": data, "filters": filters}, frozen=True)
            rec = read(plan)
            counts.update(rec["filters"])
            if rec["states"]:
                valid.append(k)
        for m in TEACHERS:
            jobs = []
            for k in valid:
                out = path(m, k)
                if out.exists():
                    continue
                rec = read(path("plan", k))
                loc = [p["indices"][m] for p in rec["states"]]
                jobs.append(
                    {
                        "ids": rec["data"]["seqs"][m][: loc[-1] + 1],
                        "indices": loc,
                        "targets": [p["actions"][m] for p in rec["states"]],
                        "out": str(out),
                    }
                )
            fleet.dispatch("score", [m], {m: jobs})
        for k in valid:
            ctx.tick("classify")
            scores = {m: read(path(m, k)) for m in TEACHERS}
            states = read(path("plan", k))["states"]
            require(all(len(v) == len(states) for v in scores.values()), "teacher length mismatch")
            for i, p in enumerate(states):
                logs = {m: v[i] for m, v in scores.items()}
                pool.append(dict(p, logs=logs, **classify(logs, p["p1"], p["p2"])))
        while True:
            selected, audit = select(pool, c["batches"], c["seed"], c["smoke"])
            rejected = set()
            for batch in selected:
                for i, p in enumerate(batch):
                    k = p["id"]
                    try:
                        batch[i] = lock_point(
                            p, read(path("plan", k))["data"], toks, items[k], read(path("roll", k))["tokens"]
                        )
                    except Invalid:
                        rejected.add((k, p["pos"]))
            if not rejected:
                break
            counts["failed_replay"] += len(rejected)
            pool = [p for p in pool if (p["id"], p["pos"]) not in rejected]
        elapsed = time.time() - began
        steps.append({"size": len(keys), "seconds": elapsed, "shortfall": audit["shortfall"]})
        stats = summarize(pool, counts, start + len(keys))
        save(root / "pool_stats.json", dict(stats, selection=audit, steps=steps))
        if not any(audit["shortfall"]) or ctx.left() < max(3 * elapsed, 1800):
            break
    require(selected, "no aligned point, see pool_stats.json")
    save(root / "positions.json.gz", pool)
    manifest = {"version": ctx.version, "batches": selected, "selection": audit, "stats": stats}
    save(root / "manifest.json", {"payload": manifest, "sha256": digest(manifest)}, frozen=True)


def verify(ctx, toks, items):
    doc = read(ctx.root / "manifest.json")
    data = doc["payload"]
    require(doc["sha256"] == digest(data) and data["version"] == ctx.version, "manifest/config mismatch")
    seen = set()
    for i, batch in enumerate(data["batches"]):
        for p in batch:
            require(p["id"] not in seen and p["batch"] == i, "duplicate/misplaced question")
            seen.add(p["id"])
            item = items[p["id"]]
            s = p["replay"]["S17"]
            require(
                s["offset"] == len(item["ids"])
                and s["ids"][: s["offset"]] == item["ids"]
                and len(s["ids"]) == s["offset"] + p["pos"]
                and p["truth"] == item["truth"],
                "question drift",
            )
            inputs = {
                "seqs": {m: p["replay"][m]["ids"] for m in ROLES},
                "lengths": {m: p["replay"][m]["offset"] for m in ROLES},
            }
            check = lock_point(p, inputs, toks, item, s["ids"][s["offset"] :])
            require(check == p, "replay drift")
    return doc["sha256"], data
