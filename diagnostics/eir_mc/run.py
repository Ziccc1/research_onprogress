"""Single-node queue entry point, also supports offline reporting."""

import argparse
import signal
import sys
import time
from pathlib import Path

from .common import Invalid, digest, read, require, save
from .config import config, preflight
from .coordinator import Busy, Context, Stop, run_lock, workflow
from .report import collect, publish


def args_parse():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for key in ("check", "dry-run", "status", "merge"):
        flags.add_argument("--" + key, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", help="Override optional diagnostics/eir_mc/local.json")
    return parser.parse_args()


def identity(c):
    return digest([c["run_id"], c["protocol"]])


def merge(c, root, destination=None):
    destination = destination or root
    record = read(root / "protocol.json")
    require(
        record["run"] == digest(c["run_id"]) and record["protocol"]["smoke"] == c["smoke"], "experiment mismatch"
    )
    c.update(protocol=record["protocol"], n=record["protocol"]["n"], seed=record["protocol"]["seed"])
    doc = read(root / "manifest.json")
    require(
        digest(doc["payload"]) == doc["sha256"] and doc["payload"]["version"] == identity(c), "manifest mismatch"
    )
    plan = read(root / "plan.json") if (root / "plan.json").exists() else {"count": 0, "manifest": doc["sha256"]}
    require(plan["manifest"] == doc["sha256"], "plan mismatch")
    report = publish(destination, collect(root, doc["payload"], doc["sha256"], plan, c, destination=destination))
    print(
        destination / "report/sanitized.zip",
        f"included={report['included']}, incomplete={report['incomplete_batches']}",
    )


def main():
    start = time.time()
    args = args_parse()
    c = config(args)
    root = Path(c["output"]) / c["run_id"] / ("smoke" if c["smoke"] else "formal")
    if args.status:
        print(root)
        for name in ("status", "plan"):
            p = root / (name + ".json")
            if p.exists():
                print(read(p) if name == "status" else f"planned batches {read(p)['count']}")
        if not (root / "status.json").exists():
            print("No recorded job")
        return 0
    if args.merge:
        require((root / "manifest.json").exists(), "no manifest for this run_id")
        try:
            with run_lock(root):
                merge(c, root)
        except Busy:
            # Read only the already published sample files. A live job owns the main report.
            merge(c, root, root / "snapshots" / str(time.time_ns()))
        return 0
    if args.dry_run:
        sites = 1 if c["smoke"] else c["batches"] * 10
        print("bash scripts/run_eir_mc.sh", *(x for x in sys.argv[1:] if x != "--dry-run"))
        print(f"one node, up to {c['gpus']} GPUs | S17 rollouts {c['pool']}..{c['pool_max']} | score J/BJ/Q/BQ")
        print(f"BJ BQ S17 S4 | {sites} positions × 2 × 4 × {c['n']} = {sites * 8 * c['n']} base suffixes")
        print(
            f"rollout limit {c['protocol']['rollout']['max_tokens']} | total MC response limit {c['response']} tokens"
        )
        print("hours", c["hours"] or "scheduler only", "output", root)
        return 0
    if args.check:
        gpu, _, items = preflight(c)
        print("OK", len(gpu), "GPUs,", len(items[0]), "eligible questions")
        return 0
    ctx = Context(c, root, start)
    with run_lock(root):
        existing = (root / "protocol.json").exists()
        require(args.resume or not existing, "existing experiment: --resume or a new run_id")
        try:

            def halt(*_):
                ctx.stopped = True

            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, halt)
            ctx.write_status("preflight")
            ctx.devices, toks, (items, filters) = preflight(c)
            ctx.version = identity(c)
            record = {"run": digest(c["run_id"]), "protocol": c["protocol"]}
            path = root / "protocol.json"
            if existing:
                require(read(path) == record, "configuration, code, model or data changed")
            else:
                save(path, record, frozen=True)
            save(root / "data_filters.json", filters)
            ctx.log(f"ready GPUs={len(ctx.devices)} roles={ctx.models} version={ctx.version[:12]}")
            ctx.tick("ready")
            return 0 if workflow(ctx, toks, items) else 3
        except Stop:
            ctx.write_status("stopped")
            return 3
        except BaseException:
            ctx.write_status("failed")
            raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Invalid as e:
        print(e, file=sys.stderr)
        sys.exit(2)
    except Exception as e:  # noqa: BLE001 - never print data in third-party exceptions
        import traceback

        print(
            type(e).__name__,
            [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(e.__traceback__)[-5:]],
            file=sys.stderr,
        )
        sys.exit(2)
