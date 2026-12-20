"""Anonymous sufficient statistics. A question is the bootstrap unit."""

import csv
import io
import json
import random
import zipfile
from collections import Counter

from .common import MC, digest, key, read, require, save, seed

FIELDS = ("ok", "truncated", "extracted", "no_answer", "format_fail", "length", "total_length")
METRICS = (*MC, "BJ-BQ", "S4-S17")


def collect(root, manifest, mid, plan, c, reason="", destination=None):
    missing = []
    rows = []
    n = c["n"]
    extra = (root / "extension.json").exists() and read(root / "extension.json")["go"]
    failures = Counter()
    for batch in manifest["batches"]:
        for p in batch:
            row = {k: p[k] for k in ("batch", "layer", "post", "a_rank", "pos", "p2", "dJ", "dQ", "new")}
            row.update(
                match_target=digest([mid, p["target"]])[:20] if "target" in p else None,
                match_distance=p.get("distance"),
            )
            row.update(id=digest([mid, p["id"]])[:20], planned=p["batch"] < plan["count"])
            for phase, start in [("base", 0), ("extra", n)]:
                row[phase] = {}
                for m in MC:
                    for a in "AB":
                        sums = dict.fromkeys(("n", *FIELDS), 0)
                        for i in range(start, start + n):
                            k = key(p, m, a, i)
                            path = root / "samples" / (k + ".json.gz")
                            if path.exists():
                                res = read(path)
                                require(
                                    res["key"] == k
                                    and res["manifest"] == mid
                                    and res["seed"] == seed(c["seed"], k)
                                    and res["ok"] in (0, 1)
                                    and len(res["tokens"]) == res["length"],
                                    "invalid sample key/seed",
                                )
                                sums["n"] += 1
                                for f in FIELDS:
                                    sums[f] += res[f]
                            elif phase == "base" or extra:
                                fault = root / "failures" / (k + ".json")
                                cause = (
                                    "system"
                                    if fault.exists()
                                    else (reason or ("incomplete" if row["planned"] else "budget"))
                                )
                                missing.append([k, cause])
                                failures[cause] += 1
                        row[phase][m + a] = sums
            rows.append(row)
    save((destination or root) / "missing.json", missing)
    public_selection = dict(manifest["selection"])
    for field in ("targets", "unmatched"):
        public_selection[field] = [digest([mid, q])[:20] for q in public_selection[field]]
    return {
        "version": manifest["version"],
        "manifest": mid,
        "rows": rows,
        "n": n,
        "metadata": {
            "selection": public_selection,
            "data_filters": read(root / "data_filters.json") if (root / "data_filters.json").exists() else {},
            "devices": plan.get("devices"),
            "stats": manifest["stats"],
            "missing": dict(failures),
            "extended": extra,
            "planned_batches": plan["count"],
            "stop": reason,
            "protocol": c["protocol"],
        },
    }


def interval(points, label):
    if not points:
        return []
    vectors = []
    for p in points:
        d = [p[m] for m in MC]
        vectors.append([*d, d[0] - d[1], d[3] - d[2]])
    n = len(vectors)
    rng = random.Random(seed("paired", label))
    boot = [[] for _ in METRICS]
    if n >= 5:
        for _ in range(3000):
            draw = rng.choices(vectors, k=n)
            for dst, col in zip(boot, zip(*draw)):
                dst.append(sum(col) / n)
    result = []
    for metric, col, samples in zip(METRICS, zip(*vectors), boot):
        samples.sort()
        result.append(
            {
                "group": label,
                "metric": metric,
                "n": n,
                "mean_pp": 100 * sum(col) / n,
                "low_pp": 100 * samples[74] if samples else None,
                "high_pp": 100 * samples[2924] if samples else None,
            }
        )
    return result


def analyze(pack):
    raw = pack["rows"]
    require(raw and len({r["id"] for r in raw}) == len(raw), "duplicate question or empty manifest")
    n = pack["n"]

    def complete(r, phase):
        counts = r[phase]
        require(
            set(counts) == {m + a for m in MC for a in "AB"}
            and all(0 <= v["ok"] <= v["n"] <= n for v in counts.values()),
            "invalid counts",
        )
        return all(v["n"] == n for v in counts.values())

    batches = {r["batch"] for r in raw}
    bad = {r["batch"] for r in raw if not r["planned"] or not complete(r, "base")}
    extended = not bad and all(complete(r, "extra") for r in raw)
    target = n * 2 if extended else n
    details = []
    totals = Counter()
    for r in raw:
        row = {
            k: r[k] for k in ("id", "batch", "planned", "layer", "pos", "p2", "a_rank", "post", "dJ", "dQ", "new")
        }
        row.update(match_target=r.get("match_target"), match_distance=r.get("match_distance"))
        row["included"] = r["batch"] not in bad
        for m in MC:
            qs = []
            for a in "AB":
                arm = m + a
                t = Counter(r["base"][arm])
                if extended:
                    t.update(r["extra"][arm])
                row[arm + "_correct"] = t["ok"]
                row[arm + "_n"] = t["n"]
                qs.append(t["ok"] / t["n"] if t["n"] else None)
                if row["included"]:
                    totals.update({(arm, f): v for f, v in t.items()})
            row[m] = qs[0] - qs[1] if None not in qs else None
        details.append(row)
    main = [r for r in details if r["included"]]
    groups = {}
    for layer in ("random", "strong", "control", "smoke_agree"):
        group = [r for r in main if r["layer"] == layer]
        if layer == "smoke_agree" and not group:
            continue
        groups[layer] = group
        for a in (1, 2):
            groups[f"{layer}/A{a}"] = [r for r in group if r["a_rank"] == a]
        if layer in ("random", "strong"):
            groups[layer + "/post_same"] = [r for r in group if r["post"] == "same"]
    summary = [s for label, g in groups.items() for s in interval(g, label)]
    diagnostics = {}
    for arm in [m + a for m in MC for a in "AB"]:
        count = totals[arm, "n"]
        diagnostics[arm] = dict(n=count, **{f: totals[arm, f] / count if count else None for f in FIELDS})
    attempted = sum(v["n"] for r in raw for v in r["extra"].values())
    report = {
        "target": target,
        "selected": len(raw),
        "planned": sum(r["planned"] for r in raw),
        "included": len(main),
        "base_suffixes": sum(v["n"] for r in raw for v in r["base"].values()),
        "extra_suffixes": attempted,
        "extra_complete": sum(complete(r, "extra") for r in raw),
        "complete_batches": len(batches - bad),
        "incomplete_batches": sorted(bad),
        "groups": {k: len(g) for k, g in groups.items()},
        "summary": summary,
        "arms": diagnostics,
        "run": pack["metadata"],
    }
    return details, report


def csv_text(rows, fields):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def chart(rows):
    rows = [r for r in rows if r["metric"] in MC]
    height = 100 + len(rows) * 25
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" font-family="sans-serif" font-size="13">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="18" y="24">Success A − B (percentage points) · paired 95% CI where n ≥ 5</text>',
    ]
    scale = max([10] + [abs(r[k] or 0) for r in rows for k in ("low_pp", "mean_pp", "high_pp")])

    def x(v):
        return 525 + 230 * v / scale

    for v in [-scale, 0, scale]:
        out.append(f'<path d="M{x(v)} 58V{height - 10}" stroke="#ccd5dc"/><text x="{x(v)}" y="47">{v:.1f}</text>')
    for i, r in enumerate(rows):
        y = 75 + 25 * i
        color = ["#126872", "#c15a32", "#614995", "#2879b4"][MC.index(r["metric"])]
        out.append(f'<text x="18" y="{y + 4}">{r["group"]} · {r["metric"]} (n={r["n"]})</text>')
        if r["low_pp"] is not None:
            out.append(f'<path d="M{x(r["low_pp"])} {y}H{x(r["high_pp"])}" stroke="{color}" stroke-width="2"/>')
        out.append(
            f'<circle cx="{x(r["mean_pp"])}" cy="{y}" r="4" fill="{color}"/><text x="800" y="{y + 4}">{r["mean_pp"]:+.2f}</text>'
        )
    return "".join(out) + "</svg>"


def publish(root, pack):
    details, report = analyze(pack)
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    fields = ["group", "metric", "n", "mean_pp", "low_pp", "high_pp"]
    summary = report["summary"]
    lines = [
        "# EIR 交叉续写诊断",
        "",
        f"已选 {len(details)} 题，计划 {report['planned']} 题，纳入 {report['included']} 题，每臂目标 {report['target']} 次。",
        f"未完成或预算外批次 {report['incomplete_batches']}。追加轮已返回 {report['extra_suffixes']} 条，完整 {report['extra_complete']} 题。",
        "仅纳入预定完整批次，按题等权。截断照常判分。随机冲突是唯一主检验，强冲突和按位置、第二候选概率匹配的对照作描述。",
    ]
    if report["incomplete_batches"] or any(pack["metadata"]["selection"]["shortfall"]):
        lines += ["**未达到完整目标样本量。**"]
    if pack["metadata"]["protocol"]["smoke"]:
        lines += ["**仅冒烟测试。**"]
    lines += ["", "|层|指标|题数|均值（百分点）|配对 bootstrap 95% 区间|", "|---|---|---:|---:|---|"]
    for r in summary:
        ci = "仅描述" if r["low_pp"] is None else f"{r['low_pp']:.2f} 至 {r['high_pp']:.2f}"
        lines.append(f"|{r['group']}|{r['metric']}|{r['n']}|{r['mean_pp']:+.2f}|{ci}|")
    lines += [
        "",
        "D 为 A 减 B 的成功率。BJ−BQ 为正时仍需分别检查 BJ > 0 和 BQ < 0 及其区间。学生均值差不能推断逐题翻转，reference 偏好不明确也不能判定信号均为噪声。仅适用于本次前缀、动作对和解码预算。",
        "",
        "![A−B](effects.svg)",
        "",
        "每臂的截断率、答案提取率及平均长度见 summary.json 的 arms。追加轮单列于 extra.csv。",
    ]
    extras = [dict(id=r["id"], arm=k, **v) for r in pack["rows"] for k, v in r["extra"].items() if v["n"]]
    files = {
        "report.md": "\n".join(lines),
        "effects.svg": chart(summary),
        "summary.csv": csv_text(summary, fields),
        "details.csv": csv_text(details, list(details[0])),
        "extra.csv": csv_text(extras, ["id", "arm", "n", *FIELDS]),
        "summary.json": json.dumps(report, indent=2),
        "counts.json": json.dumps(pack),
    }
    tmp = out / "bundle.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            (out / name).write_text(content, encoding="utf8")
            z.writestr(name, content)
    tmp.replace(out / "sanitized.zip")
    return report
