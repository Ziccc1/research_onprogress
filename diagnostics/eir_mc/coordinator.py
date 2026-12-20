"""One single-node job, with a process lock and restartable local stages."""

import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path

from .common import MC, Invalid, read, require, save, seed, tasks
from .engine import Fleet
from .pool import build, verify
from .report import collect, publish


class Busy(Invalid):
    pass


class Stop(Exception):
    pass


@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(root.stat().st_mode & 0o077 == 0, "run directory must be private (chmod 700)")
    with open(root / "job.lock", "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy("job already running") from None
        yield


class Context:
    def __init__(self, c, root, start):
        self.c, self.root, self.start = c, root, start
        self.models = MC
        self.stopped = False
        self.last = self.log_at = self.done = self.tokens = self.positions = 0
        self.phase = "start"
        self.version = self.mid = ""
        deadlines = []
        if c["hours"] is not None:
            deadlines.append(float(os.environ.get("SLURM_JOB_START_TIME") or start) + 3600 * c["hours"])
        scheduler_end = float(os.environ.get("SLURM_JOB_END_TIME") or 0)
        if scheduler_end > 0:
            deadlines.append(scheduler_end)
        self.deadline = min(deadlines) if deadlines else None
        self.reserve = min(c["reserve_minutes"] * 60, max(0, (self.deadline - start) * 0.1)) if deadlines else 0

    def left(self):
        return float("inf") if self.deadline is None else max(0, self.deadline - time.time() - self.reserve)

    def log(self, message):
        print(f"[eir-mc] {message}", flush=True)

    def write_status(self, phase):
        self.phase = phase
        self.last = time.time()
        record = {
            "stage": phase,
            "updated": self.last,
            "positions": self.positions,
            "new_suffixes": self.done,
            "tokens_s": round(self.tokens / max(1, self.last - self.start), 1),
            "remaining_s": int(self.left()) if self.deadline else None,
        }
        save(self.root / "status.json", record)
        if self.last >= self.log_at or phase in ("complete", "partial", "failed", "stopped"):
            self.log(
                f"{phase} positions={self.positions} new={self.done} tok/s={record['tokens_s']} left_s={record['remaining_s']} logs={self.root}"
            )
            self.log_at = self.last + 120

    def progress(self, mode, m, row):
        self.tokens += row["tokens"]
        if mode == "mc":
            self.done += row["n"]

    def tick(self, phase):
        if self.stopped or not self.left():
            raise Stop()
        if time.time() - self.last > 10 or phase.split("/")[0] != self.phase.split("/")[0]:
            self.write_status(phase)


def predict(pilot, batches, c, left):
    costs = []
    for i in range(len(batches)):
        remaining = (sum(map(len, batches[: i + 1])) * c["n"] - len(batches[0]) * c["pilot"]) * 2
        costs.append(pilot["load"] + remaining * pilot["per_arm"] * 1.3)
    return {
        "count": sum(t < left for t in costs),
        "pilot": pilot,
        "cost_seconds": costs,
        "safety": 1.3,
        "available_seconds": left if left != float("inf") else None,
    }


def measure(stats, devices):
    require(stats and all(s["n"] for s in stats.values()), "missing pilot timing")
    groups = list(stats.values())
    for s in groups:
        s["mean_length"] = s["tokens"] / s["n"]
        s["effective_tokens_s"] = s["tokens"] / max(0.001, s["wall"] - s["load"], s["seconds"] / s["replicas"])
    load = rate = 0.0
    for i in range(0, len(groups), devices):
        wave = groups[i : i + devices]
        load += max(s["load"] for s in wave)
        rate += max(max(s["wall"] - s["load"], s["seconds"] / s["replicas"]) / s["n"] for s in wave)
    return {"load": load, "per_arm": rate, "models": stats}


def run_mc(ctx, fleet, points, start, end):
    jobs = {m: [] for m in ctx.models}
    for p, m, a, i, k in tasks(points, ctx.models, start, end):
        out = ctx.root / "samples" / (k + ".json.gz")
        if out.exists():
            continue
        replay = p["replay"][m]
        jobs[m].append(
            {
                "ids": replay["ids"] + [replay[a]],
                "offset": replay["offset"],
                "new": p["new"],
                "truth": p["truth"],
                "key": k,
                "seed": seed(ctx.c["seed"], k),
                "manifest": ctx.mid,
                "out": str(out),
            }
        )
    if not any(jobs.values()):
        return {}
    try:
        return fleet.dispatch("mc", ctx.models, jobs)
    except (Invalid, OSError, EOFError):
        for group in jobs.values():
            for job in group:
                if not Path(job["out"]).exists():
                    save(ctx.root / "failures" / (job["key"] + ".json"), {"reason": "system"})
        raise


def benchmark(ctx, fleet, batches):
    c = ctx.c
    path = ctx.root / "pilot.json"
    if not path.exists():
        began = time.time()
        metrics = run_mc(ctx, fleet, batches[0], 0, c["pilot"])
        if len(metrics) == len(MC) and all(v["n"] for v in metrics.values()):
            estimate = measure(metrics, len(ctx.devices))
        else:
            # Complete samples can survive a crash just before pilot.json publication.
            elapsed = max(time.time() - began, time.time() - ctx.start)
            estimate = {
                "load": 0,
                "per_arm": elapsed / (2 * c["pilot"] * len(batches[0])),
                "models": metrics,
                "recovered": True,
            }
        save(path, dict(estimate, manifest=ctx.mid), frozen=True)
    pilot = read(path)
    require(pilot["manifest"] == ctx.mid, "pilot manifest mismatch")
    return pilot


def schedule(ctx, pilot, batches):
    c = ctx.c
    plan = predict(pilot, batches, c, ctx.left())
    plan.update(manifest=ctx.mid, devices=len(ctx.devices), reserve_seconds=ctx.reserve)
    path = ctx.root / "plan.json"
    if path.exists():
        old = read(path)
        require(old["manifest"] == ctx.mid, "plan manifest mismatch")
        # Requeue: charge only missing work, while retaining every previously committed batch.
        missing = dict.fromkeys(MC, 0)
        costs = []
        for batch in batches:
            for _, m, _, _, k in tasks(batch, MC, 0, c["n"]):
                if not (ctx.root / "samples" / (k + ".json.gz")).exists():
                    missing[m] += 1
            costs.append(pilot["load"] + max(missing.values()) * pilot["per_arm"] * 1.3)
        plan.update(cost_seconds=costs, count=sum(v < ctx.left() for v in costs))
        if old["count"] >= plan["count"]:
            return old
    save(ctx.root / "plans" / f"{time.time_ns()}.json", plan, frozen=True)
    save(path, plan)
    return plan


def workflow(ctx, toks, items, factory=Fleet):
    c, root = ctx.c, ctx.root
    fleet = factory(ctx)
    manifest = None
    plan = {"count": 0}
    reason = "system"
    try:
        if not (root / "manifest.json").exists():
            build(ctx, fleet, items, toks)
        ctx.mid, manifest = verify(ctx, toks, items)
        batches = manifest["batches"]
        seeds = [seed(c["seed"], k) for b in batches for *_, k in tasks(b, MC, 0, 2 * c["n"])]
        require(len(seeds) == len(set(seeds)), "seed collision")
        estimate = benchmark(ctx, fleet, batches)
        plan = schedule(ctx, estimate, batches)
        ctx.log(f"plan {plan['count']}/{len(batches)} batches")
        started = time.time()
        for b in batches[: plan["count"]]:
            ctx.tick("base")
            run_mc(ctx, fleet, b, 0, c["n"])
            require(
                all((root / "samples" / (k + ".json.gz")).exists() for *_, k in tasks(b, MC, 0, c["n"])),
                "incomplete base batch",
            )
            ctx.positions += len(b)
            if c["smoke"]:
                require(verify(ctx, toks, items)[0] == ctx.mid, "smoke replay failed")
                require(not run_mc(ctx, fleet, b, 0, c["n"]), "smoke repeated a completed generation")
        all_base = plan["count"] == len(batches) and not any(manifest["selection"]["shortfall"])
        extra_cost = (
            1.3 * max(time.time() - started, estimate["per_arm"] * 2 * c["n"] * ctx.positions) + estimate["load"]
        )
        decision = root / "extension.json"
        if not decision.exists() or not read(decision)["go"]:
            enabled = c["extend"] is True or (c["extend"] == "auto" and ctx.deadline is not None)
            save(
                decision,
                {
                    "manifest": ctx.mid,
                    "go": enabled and all_base and extra_cost < ctx.left(),
                    "seconds": extra_cost,
                },
            )
        extra = read(decision)
        require(extra["manifest"] == ctx.mid, "extension manifest mismatch")
        if extra["go"]:
            for b in batches:
                ctx.tick("extra")
                run_mc(ctx, fleet, b, c["n"], 2 * c["n"])
                require(
                    all(
                        (root / "samples" / (k + ".json.gz")).exists() for *_, k in tasks(b, MC, c["n"], 2 * c["n"])
                    ),
                    "incomplete extension",
                )
        reason = ""
    except Stop:
        reason = "stopped"
        raise
    finally:
        fleet.close()
        if manifest:
            ctx.write_status("report")
            if (root / "plan.json").exists():
                plan = read(root / "plan.json")
            pack = collect(root, manifest, ctx.mid, plan, c, reason)
            report = publish(root, pack)
            ctx.log(f"report {root / 'report/report.md'} included={report['included']}")
    require(report["included"] == sum(map(len, batches[: plan["count"]])), "incomplete sample records")
    ctx.write_status("complete" if all_base else "partial")
    return all_base
