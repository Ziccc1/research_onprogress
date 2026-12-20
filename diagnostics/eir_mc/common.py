"""Frozen experiment contract and local, atomic storage."""

import gzip
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKERS = ROOT / "verl/verl/workers/reward_model"
# Load the training contract without initializing Ray or importing the training stack.
pkg = ModuleType("_eir_opd")
pkg.__path__ = [str(WORKERS)]
sys.modules[pkg.__name__] = pkg
default_training_config = importlib.import_module("_eir_opd.direct_opd_config").default_training_config
mapping = importlib.import_module("_eir_opd.direct_opd_mapping")
TOP_K, TokenMapping, Vocabulary = mapping.TOP_K, mapping.TokenMapping, mapping.Vocabulary


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VERIFIER = ROOT / "verl/verl/utils/reward_score/math_dapo.py"
grader = module("math_dapo", VERIFIER)
MC = ("BJ", "BQ", "S17", "S4")
MC_RESPONSE_TOKENS = 32768  # Match MAX_VAL_RESP_LENGTH in scripts/train_s2d_opd.sh.
TEACHERS = ("J", "BJ", "Q", "BQ")
ROLES = (*TEACHERS, "S17", "S4")
STUDENTS = {
    "S17": "Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "S4": "Qwen3-4B/3101254bbe4169895668a0e7653c3fd1f313576e",
}
PAIRS = default_training_config(
    ".", arm="JUSTRL_QUESTA", student_path=STUDENTS["S17"], dataset="", prompts=1, responses=1
)["pairs"]
SNAP = {
    **STUDENTS,
    **{role: PAIRS[str(i // 2 + 1)][("post", "pre")[i % 2]]["model"] for i, role in enumerate(TEACHERS)},
}
EVAL = ["aime24", "aime25", "aime26", "hmmt_nov_2025", "hmmt_feb_2026", "beyondaime"]


class Invalid(RuntimeError):
    """Only use public, fixed diagnostics in messages."""


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def seed(*parts):
    return int(digest(parts)[:15], 16)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        return json.load(f)


def save(path, obj, *, frozen=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=1)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        if frozen:
            tmp.chmod(0o400)
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def grade(text, truth):
    result = grader.compute_score(text, truth)
    extracted = result["pred"] not in ("", "[INVALID]", None)
    return {
        "ok": int(result["acc"]),
        "extracted": int(extracted),
        "no_answer": int(not extracted),
        "format_fail": int(not extracted or not text.strip().splitlines()[-1].lower().startswith("answer:")),
    }


def key(p, m, a, i):
    return f"{p['id']}.{p['pos']}.{m}.{a}.{i}"


def tasks(points, models, start, end):
    for p in points:
        for m in models:
            for a in "AB":
                for i in range(start, end):
                    yield p, m, a, i, key(p, m, a, i)
