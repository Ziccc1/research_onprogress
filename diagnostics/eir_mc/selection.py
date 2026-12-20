"""Position-level filters, shift orientation and question-level sampling."""

import math
import random
import struct
from collections import Counter, defaultdict

from .common import MC_RESPONSE_TOKENS, require, seed

EPS = 1e-6
LAYERS = ("random", "strong", "control")


def fp(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def candidates(top, ordinary):
    valid = [(t, p) for t, p in top if t in ordinary]
    if len(valid) < 2:
        return None, "support"
    if valid[1][1] < 0.05:
        return None, "probability"
    return valid[:2], None


def classify(logs, p1, p2):
    """All input values are full-vocabulary log probabilities at T=1."""

    def diff(a, b):
        return fp(fp(a) - fp(b))

    def shift(t):
        return diff(*(diff(a, b) for a, b in zip(logs[t], logs["B" + t])))

    j, q = shift("J"), shift("Q")
    require(math.isfinite(j) and math.isfinite(q), "nonfinite log probability")
    u, v = diff(*logs["J"]), diff(*logs["Q"])
    strength = min(abs(j), abs(q))
    return {
        "dJ": j,
        "dQ": q,
        "kind": "tie" if strength <= EPS else "conflict" if j * q < 0 else "agree",
        "post": "tie" if min(abs(u), abs(v)) <= EPS else "same" if u * v > 0 else "opposite",
        "a_rank": 1 if j > 0 else 2,
        "score": p1 * p2 / (p1 + p2) * strength,
    }


def budget(pos, prompt_lengths, limits, response=MC_RESPONSE_TOKENS):
    return min(response, min(limits[m] - n for m, n in prompt_lengths.items())) - pos - 1


def bucket(p):
    return (p["pos"] // 512, int(p["p2"] >= 0.1) + int(p["p2"] >= 0.2))


def select(pool, n_batches, base, smoke=False):
    def rng(name):
        return random.Random(seed(base, name))

    used = set()

    def by_question(rows):
        groups = defaultdict(list)
        for p in rows:
            if p["id"] not in used:
                groups[p["id"]].append(p)
        return groups

    def draw(rows, n, layer):
        groups = by_question(rows)
        r = rng(layer)
        ids = r.sample(sorted(groups), min(n, len(groups)))
        used.update(ids)
        return [dict(r.choice(groups[k]), layer=layer) for k in ids], len(groups)

    conflicts = [p for p in pool if p["kind"] == "conflict"]
    quotas = [1, 0, 0] if smoke else [6 * n_batches, 2 * n_batches, 2 * n_batches]
    main, nq = draw(conflicts, quotas[0], "random")
    if smoke and not main:
        main, _ = draw([p for p in pool if p["kind"] == "agree"], 1, "smoke_agree")
    ordered = sorted(conflicts, key=lambda p: -p["score"])
    cutoff = ordered[math.ceil(len(ordered) / 5) - 1]["score"] if ordered else None
    high = [p for p in ordered if p["score"] >= cutoff]
    strong, ns = draw(high, quotas[1], "strong")
    r = rng("control")
    targets = rng("targets").sample(main, min(len(main), quotas[2]))
    controls = []
    remaining = [p for p in pool if p["kind"] == "agree" and p["id"] not in used]
    nc = len(by_question(remaining))
    # Give every target an exact match before relaxing the Manhattan distance.
    pending = targets.copy()
    for distance in range(6):
        for t in pending.copy():
            x, y = bucket(t)
            groups = by_question(p for p in remaining if abs(bucket(p)[0] - x) + abs(bucket(p)[1] - y) == distance)
            if not groups:
                continue
            k = r.choice(sorted(groups))
            used.add(k)
            controls.append(dict(r.choice(groups[k]), layer="control", target=t["id"], distance=distance))
            pending.remove(t)
    batches = [[] for _ in range(n_batches)]
    audit = {
        "eligible_questions": [nq, ns, nc],
        "cutoff": cutoff,
        "strong_pool": len(high),
        "ties": "include all at cutoff (ceil 20%)",
        "targets": [t["id"] for t in targets],
        "unmatched": [t["id"] for t in pending],
        "match_distances": dict(Counter(p["distance"] for p in controls)),
        "requested": quotas,
        "shortfall": [n - len(g) for n, g in zip(quotas, (main, strong, controls))],
    }
    for name, group in zip(LAYERS, (main, strong, controls)):
        rng(name + "-order").shuffle(group)
        for i, p in enumerate(group):
            batches[i % n_batches].append(p)
    batches = [b for b in batches if b]
    for i, b in enumerate(batches):
        r = rng(("insert", i))
        first = [p for p in b if p["layer"] == "random"]
        for p in b:
            if p["layer"] != "random":
                first.insert(r.randrange(len(first) + 1), p)
        batches[i] = [dict(p, batch=i) for p in first]
    audit["batches"] = [dict(Counter(p["layer"] for p in b)) for b in batches]
    return batches, audit


def describe(values):
    v = sorted(values)
    if not v:
        return {"n": 0}
    return dict(
        n=len(v),
        mean=sum(v) / len(v),
        **{f"p{i}": v[round((len(v) - 1) * i / 100)] for i in (0, 5, 25, 50, 75, 95, 100)},
    )


def summarize(pool, counts, n):
    conflict = [p for p in pool if p["kind"] == "conflict"]
    eligible = sum(p["kind"] != "tie" for p in pool)
    return {
        "filters": dict(counts),
        "questions": n,
        "kinds": dict(Counter(p["kind"] for p in pool)),
        "post": dict(Counter(p["post"] for p in pool)),
        "conflict_post": dict(Counter(p["post"] for p in conflict)),
        "conflict_rate": len(conflict) / eligible if eligible else None,
        "question_rate": len({p["id"] for p in conflict}) / n if n else None,
        "distributions": {
            label: {
                field: describe(p[field] for p in rows) for field in ("pos", "p2", "entropy", "dJ", "dQ", "score")
            }
            for label, rows in [("aligned", pool), ("conflict", conflict)]
        },
    }
