"""Offline preflight. Fail before the first generation request."""

import importlib
import importlib.metadata
import os
import re
import shutil
import tempfile
from pathlib import Path

from .common import (
    EVAL,
    HERE,
    MC_RESPONSE_TOKENS,
    ROOT,
    SNAP,
    VERIFIER,
    WORKERS,
    Invalid,
    digest,
    file_hash,
    grade,
    read,
    require,
)
from .replay import dataset, decode, encode, render, vocabulary


def config(args):
    c = read(HERE / "example.json")
    env = os.environ
    defaults = dict(c)
    c.update(
        model_root=env.get("MODEL_ROOT", c["model_root"]),
        train=env.get(
            "TRAIN_DATASET",
            str(Path(env.get("DATA_ROOT", "datasets")) / "train/skywork-or1-math-dapo-original.parquet"),
        ),
        output=env.get("EIR_MC_OUTPUT", str(Path(env.get("OUTPUT_ROOT", "outputs")) / "eir_mc")),
        gpus=int(env.get("GPUS_PER_NODE", 8)),
    )
    local = Path(args.config) if args.config else HERE / "local.json"
    require(not args.config or local.is_file(), "specified --config file does not exist")
    if local.is_file():
        overrides = read(local)
        # Accept old local files without letting a legacy "auto" setting double the fixed budget.
        overrides.pop("extend", None)
        require(not overrides.keys() - c.keys(), "unknown local.json field")
        c.update({k: v for k, v in overrides.items() if v != defaults[k]})
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", c["run_id"]), "invalid run_id")
    require(
        (c["hours"] is None or c["hours"] > 0)
        and c["reserve_minutes"] >= 0
        and c["wait_minutes"] > 0
        and 0 < c["memory"] < 1
        and c["disk_gb"] > 0,
        "invalid time or memory budget",
    )
    require(
        all(type(c[k]) is int and c[k] > 0 for k in ("pool", "pool_max", "batch", "score_batch", "gpus"))
        and 1 <= c["pool"] <= c["pool_max"],
        "invalid pool/GPU/batch",
    )
    paths = {m: str(Path(c["model_root"]) / s) for m, s in SNAP.items()}
    if env.get("ACTOR_MODEL_PATH"):
        paths["S17"] = env["ACTOR_MODEL_PATH"]
    require(not c["models"].keys() - paths.keys(), "unknown model role")
    paths.update(c["models"])
    held = [str(Path(c["eval_dir"]) / (p + ".parquet")) for p in EVAL]
    c.update(
        paths=paths,
        held=held,
        smoke=args.smoke,
        n=16,
        pilot=8,
        response=MC_RESPONSE_TOKENS,
        batches=8,
        extend=False,
    )
    if args.smoke:
        c.update(pool=2, pool_max=4, n=2, pilot=1, response=2560, batches=1)
    c["protocol"] = dict(
        schema=1,
        **{k: c[k] for k in ("smoke", "seed", "pool", "pool_max", "response", "n", "pilot", "batches", "extend")},
        resources={k: c[k] for k in ("gpus", "batch", "score_batch", "memory")},
        rollout={"max_tokens": 2048, "temperature": 1.0, "top_p": 1.0},
        scoring="T=1 FP32 full-vocab log_softmax; student top16; p>=.05",
        continuation={"temperature": 0.7, "top_p": 0.95, "top_k": -1},
        template="S17 literal; assistant prompt included once",
        revisions={m: {"model": Path(s).name, "tokenizer": Path(s).name} for m, s in SNAP.items()},
    )
    return c


def preflight(c):
    issues = []
    import sys

    if sys.version_info < (3, 10):  # noqa: UP036 - CLI also runs on older login nodes
        issues.append("Python 3.10+ required")

    def attempt(key, fn):
        try:
            return fn()
        except Invalid as e:
            issues.append(key + " (" + str(e) + ")")
        except Exception as e:  # noqa: BLE001 - never print data in third-party exceptions
            issues.append(key + " (" + type(e).__name__ + ")")

    for k, p in [("train", c["train"]), *zip(EVAL, c["held"])]:
        if not Path(p).is_file():
            issues.append(k + " parquet missing")
    for m, s in SNAP.items():
        path = Path(c["paths"][m])
        if path.name != Path(s).name:
            issues.append(m + " revision must be " + Path(s).name)
        for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            if not (path / f).is_file():
                issues.append(m + "/" + f + " missing")
        if not list(path.glob("*.safetensors")) and not list(path.glob("pytorch_model*.bin")):
            issues.append(m + " weights missing")
    versions = {}
    for name in ["torch", "transformers", "vllm", "pyarrow"]:

        def check(name=name):
            dep = importlib.import_module(name)
            if name == "vllm":
                dep.SamplingParams(n=1, seed=123, max_tokens=1)
            versions[name] = importlib.metadata.version(name)

        attempt(name, check)

    def devices():
        import torch

        count = torch.cuda.device_count()
        require(count > 0 and torch.cuda.is_bf16_supported(), "requires BF16 GPU")
        ids = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(count)))).split(",")
        require(len(set(ids)) == len(ids) and len(ids) >= count, "invalid GPU allocation")
        return ids[: min(count, c["gpus"])]

    gpu = attempt("CUDA allocation / BF16", devices) or []

    def storage():
        path = Path(c["output"])
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path) as t:
            a = Path(t) / "a"
            a.write_bytes(b"ok")
            os.link(a, Path(t) / "b")
            require((Path(t) / "b").read_bytes() == b"ok", "write")
        require(shutil.disk_usage(path).free >= c["disk_gb"] * 10**9, "space")

    attempt("output permissions/disk", storage)
    if not grade("Answer: 42", "42")["ok"] or grade("Answer: 41", "42")["ok"]:
        issues.append("math_dapo verifier")
    if issues:
        raise Invalid("\n".join(issues))
    from transformers import AutoConfig, AutoTokenizer

    toks = {}
    limits = {}
    fingerprints = {}
    weights = {}
    stops = {}
    semantics = {}
    for m, path in c["paths"].items():

        def model(m=m, path=path):
            p = Path(path)
            cfg = AutoConfig.from_pretrained(path, local_files_only=True)
            limits[m] = cfg.max_position_embeddings
            require(cfg.model_type in ("qwen2", "qwen3") and limits[m] >= 3072, "incompatible configuration")
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            semantics[m] = vocabulary(path, tok).semantics
            generation = read(p / "generation_config.json") if (p / "generation_config.json").exists() else {}
            stop = generation.get("eos_token_id") or cfg.eos_token_id
            stops[m] = sorted(set(stop if isinstance(stop, list) else [stop]) | {tok.eos_token_id})
            require(all(0 <= i < cfg.vocab_size for i in stops[m]), "invalid eos ids")
            toks[m] = tok
            for index in p.glob("*.index.json"):
                for weight in set(read(index)["weight_map"].values()):
                    require((p / weight).is_file(), "incomplete weights")
            files = [f for f in p.iterdir() if f.suffix in (".json", ".safetensors", ".bin", ".jinja", ".txt")]
            hashes = {f.name: file_hash(f) for f in files}
            weights[m] = digest(sorted(v for k, v in hashes.items() if k.endswith((".safetensors", ".bin"))))
            fingerprints[m] = digest(hashes)

        attempt(m + " checkpoint/tokenizer", model)
    items = None
    if not issues:

        def probe():
            require(len(set(weights.values())) == len(SNAP), "identical checkpoint files")
            require(all(v == semantics["S17"] for v in semantics.values()), "incompatible BPE decoders")
            text, _ = render(toks["S17"], [{"role": "user", "content": "1+1?"}])
            for tok in toks.values():
                require(decode(tok, encode(tok, text)) == text, "prompt mismatch")

        attempt("S17 literal prompt/assistant boundary", probe)
        items = attempt("training/eval schema, prompt, ground truth", lambda: dataset(c, toks["S17"]))
    if issues:
        raise Invalid("\n".join(issues))
    c.update(limits=limits, stops=stops)
    c["protocol"].update(
        stops=stops,
        versions=versions,
        limits=limits,
        checkpoints=fingerprints,
        data=digest([file_hash(p) for p in [c["train"], *c["held"]]]),
        code=digest(
            [
                file_hash(f)
                for f in [
                    *sorted(HERE.glob("*.py")),
                    VERIFIER,
                    WORKERS / "direct_opd_mapping.py",
                    WORKERS / "direct_opd_config.py",
                    ROOT / "scripts/prepare_skywork_math.py",
                ]
            ]
        ),
    )
    return gpu, toks, items
