"""No GPU, model download or cluster required."""

import importlib.util
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .common import MC, ROLES, Invalid, digest, grade, read, save, seed
from .config import config
from .coordinator import Context, Stop, predict, run_lock, workflow
from .engine import forward, generate
from .replay import lock_point, prepare, render
from .report import analyze, interval
from .selection import budget, candidates, classify, select


class Tokenizer:
    def apply_chat_template(self, msgs, **kwargs):
        return msgs[0]["content"] + "<|im_start|>assistant\n"

    def encode(self, s, **kwargs):
        return list(s.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


def fixture():
    c = config(SimpleNamespace(config=None, smoke=True))
    c.update(limits=dict.fromkeys(ROLES, 4096), wait_minutes=0.1)
    return c


T = {m: Tokenizer() for m in ROLES}
O = set(range(32, 127))
MAP = {m: {i: i for i in O} for m in ROLES}


def item(i):
    prompt = [{"role": "user", "content": "PRIVATE-QUESTION-" + str(i)}]
    return {"id": str(i), "ids": render(T["S17"], prompt)[1], "prompt": prompt, "truth": "42"}


def top(i):
    return {"index": i, "top": [[1, 0.4], [65, 0.3], [66, 0.2]], "entropy": 0.6}


class Synthetic:
    def __init__(self, ctx):
        self.ctx = ctx

    def close(self):
        pass

    def dispatch(self, mode, models, jobs):
        metrics = {}
        for m in models:
            if not jobs[m]:
                continue
            metrics[m] = {
                "n": len(jobs[m]),
                "seconds": 0.01,
                "load": 0.01,
                "wall": 0.02,
                "replicas": 1,
                "tokens": 50,
                "grade_s": 0.001,
            }
            for j in jobs[m]:
                path = Path(j["out"])
                if path.exists():
                    raise AssertionError("duplicate work")
                if mode == "rollout":
                    res = {"tokens": [88, 89, 1]}
                elif mode == "score":
                    if m == "S17":
                        res = [top(i) for i in j["indices"]]
                    else:
                        res = [
                            {"BJ": [-3, -3], "J": [-2, -3], "BQ": [-1, -4], "Q": [-1, -3]}[m] for _ in j["indices"]
                        ]
                else:
                    self.ctx.generations.append(j["seed"])
                    prompt = T[m].decode(j["ids"])
                    assert prompt.endswith(("assistant\nA", "assistant\nB", "assistant\nXA", "assistant\nXB"))
                    good = (m == "BJ" and prompt.endswith("A")) or (m == "BQ" and prompt.endswith("B"))
                    text = "\nAnswer: " + ("42" if good else "41")
                    res = dict(
                        **grade(prompt + text, j["truth"]),
                        key=j["key"],
                        manifest=j["manifest"],
                        seed=j["seed"],
                        tokens=list(text.encode()),
                        length=len(text),
                        total_length=len(text) + 1,
                        truncated=0,
                    )
                save(path, res, frozen=True)
        return metrics


class Contract(unittest.TestCase):
    def test_pull_and_run_defaults(self):
        import os

        from .common import HERE

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "example.json").write_bytes((HERE / "example.json").read_bytes())
            with (
                patch("diagnostics.eir_mc.config.HERE", root),
                patch.dict(os.environ, {"MODEL_ROOT": "existing", "TRAIN_DATASET": "train.parquet"}, clear=True),
            ):
                args = SimpleNamespace(config=None, smoke=False)
                cfg = config(args)
                self.assertTrue(cfg["paths"]["BJ"].startswith("existing/"))
                self.assertEqual(cfg["train"], "train.parquet")
                self.assertIsNone(cfg["hours"])
                save(root / "local.json", {"train": "custom.parquet"})
                self.assertEqual(config(args)["train"], "custom.parquet")
                args.config = str(root / "missing.json")
                with self.assertRaises(Invalid):
                    config(args)

    def test_fixed_four_model_budget(self):
        from .common import tasks

        with tempfile.TemporaryDirectory() as t:
            local = Path(t) / "local.json"
            save(local, {"extend": "auto", "hours": 48})
            c = config(SimpleNamespace(config=local, smoke=False))
        self.assertEqual((c["n"], c["pilot"], c["batches"]), (16, 8, 8))
        self.assertFalse(c["protocol"]["extend"])
        self.assertEqual(MC, ("BJ", "BQ", "S17", "S4"))
        points = [{"id": str(i), "pos": 3} for i in range(80)]
        pilot = {k for *_, k in tasks(points[:10], MC, 0, c["pilot"])}
        full = {k for *_, k in tasks(points, MC, 0, c["n"])}
        self.assertTrue(pilot < full)
        self.assertEqual((len(pilot), len(full - pilot), len(full)), (640, 9600, 10240))

    def test_shift(self):
        logs = {"J": [-2, -3], "BJ": [-1, -4], "Q": [-2, -3], "BQ": [-3, -3]}
        r = classify(logs, 0.3, 0.2)
        self.assertEqual((r["a_rank"], r["post"], r["kind"]), (2, "same", "conflict"))
        self.assertAlmostEqual(r["score"], 0.12)
        self.assertEqual(classify(dict(logs, J=[-1, -4]), 0.3, 0.2)["kind"], "tie")
        self.assertEqual(classify(dict(logs, Q=[-1, -1]), 0.3, 0.2)["post"], "tie")
        self.assertEqual(classify(dict(logs, J=[-1, -4.0000005]), 0.3, 0.2)["kind"], "tie")

    def test_probabilities_and_budget(self):
        self.assertEqual(candidates([(0, 0.8), (65, 0.07), (66, 0.049)], O)[1], "probability")
        self.assertEqual(candidates([(0, 0.8), (65, 0.07), (66, 0.05)], O)[0][0][0], 65)
        self.assertEqual(budget(3, {"x": 40}, {"x": 65536}), 32764)
        self.assertEqual(budget(3, {"x": 40}, {"x": 46}), 2)
        pilot = {"load": 1, "per_arm": 10}
        self.assertEqual(predict(pilot, [[1]], fixture(), 1)["count"], 0)
        self.assertEqual(predict(pilot, [[1]], fixture(), float("inf"))["count"], 1)

    def test_formal_validation_length_and_shared_context_limit(self):
        cfg = config(SimpleNamespace(config=None, smoke=False))
        self.assertEqual(cfg["protocol"]["response"], 32768)
        self.assertEqual(cfg["protocol"]["rollout"]["max_tokens"], 2048)
        self.assertEqual(fixture()["response"], 2560)
        self.assertEqual(budget(2047, {"S17": 1024}, {"S17": 33792}), 30720)
        x = item(1)
        n = len(x["ids"])
        stats = [top(n - 1), top(n)]
        cfg["limits"] = dict.fromkeys(ROLES, 65536)
        rows, _, _ = prepare(x, [88, 89], stats, T, O, MAP, cfg)
        self.assertEqual([p["new"] for p in rows], [32767, 32766])
        # One model's context includes the prompt. Its cap applies to both actions and all four continuers.
        cfg["limits"]["BQ"] = 32768
        rows, _, counts = prepare(x, [88, 89], stats, T, O, MAP, cfg)
        self.assertEqual([p["new"] for p in rows], [32767 - n, 32766 - n])
        self.assertEqual(counts["reduced_budget"], 2)

    def test_replay(self):
        x = item(1)
        n = len(x["ids"])
        with self.assertRaises(Invalid):
            prepare(x, [88], [top(n)], T, O, MAP, fixture())
        rows, data, counts = prepare(x, [88, 89, 1], [top(n + i - 1) for i in range(3)], T, O, MAP, fixture())
        self.assertEqual(counts["special_position"], 1)
        p = dict(rows[1], a_rank=2)
        r = lock_point(p, data, T, x, [88, 89, 1])["replay"]["BJ"]
        self.assertEqual(r["ids"] + [r["A"]], x["ids"] + [88, 66])
        data["seqs"]["BQ"][0] = 0
        with self.assertRaises(Invalid):
            lock_point(p, data, T, x, [88, 89, 1])

    def test_selection(self):
        pool = [
            {"id": i, "pos": j, "kind": "conflict" if i < 180 else "agree", "p2": 0.2, "score": i + j}
            for i in range(240)
            for j in range(3)
        ]
        b, a = select(pool, 8, 1)
        self.assertEqual((b, a), select(pool, 8, 1))
        self.assertEqual(len({p["id"] for batch in b for p in batch}), 80)
        self.assertEqual(a["batches"], [{"random": 6, "strong": 2, "control": 2}] * 8)
        self.assertTrue(all(p["score"] >= a["cutoff"] for batch in b for p in batch if p["layer"] == "strong"))
        batches, a = select(pool[:150], 8, 1)
        self.assertEqual(sum(p["layer"] == "random" for batch in batches for p in batch), 48)
        self.assertEqual(a["shortfall"][2], 16)

    def test_bootstrap(self):
        rows = interval([{"BJ": 0.25, "BQ": -0.5, "S17": 0, "S4": 0.5}] * 6, "random")
        self.assertEqual((rows[4]["low_pp"], rows[4]["high_pp"], rows[5]["mean_pp"]), (75, 75, 50))

    def test_batched_seeds(self):
        class LLM:
            def generate(self, prompts, sampling_params, use_tqdm):
                return [
                    SimpleNamespace(
                        prompt_token_ids=p["prompt_token_ids"],
                        outputs=[SimpleNamespace(token_ids=[s.seed], finish_reason="length")],
                    )
                    for p, s in zip(prompts, sampling_params)
                ]

        jobs = [{"seed": seed(42, i), "new": 1, "ids": [65]} for i in range(32)]
        with patch.dict("sys.modules", vllm=SimpleNamespace(SamplingParams=SimpleNamespace)):
            self.assertEqual(len({r["tokens"][0] for r in generate(LLM(), jobs, False)}), 32)
            with self.assertRaises(Invalid):
                list(generate(LLM(), jobs * 2, False))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_forward(self):
        import torch

        fake = SimpleNamespace(
            model=lambda input_ids, **kw: SimpleNamespace(
                last_hidden_state=torch.nn.functional.one_hot(input_ids, num_classes=32).float()
            ),
            lm_head=lambda h: h,
        )
        jobs = [
            {"ids": [1, 3, 2], "indices": [0, 1], "targets": [[1, 3], [1, 3]]},
            {"ids": [4], "indices": [0], "targets": [[4, 3]]},
        ]
        s = list(forward(fake, jobs, True, "cpu"))
        t = list(forward(fake, jobs, False, "cpu"))
        self.assertEqual(s[0][1]["top"][0][0], 3)
        self.assertAlmostEqual(t[0][0][0] - t[0][0][1], 1)
        self.assertAlmostEqual(t[1][0][0], t[0][0][0])

    def test_grader(self):
        self.assertEqual(grade("Answer: 42", "42")["ok"], 1)
        self.assertEqual(grade("42", "42")["no_answer"], 1)


class Job(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_job(self):
        c = fixture()
        ctx = Context(c, self.root, time.time())
        ctx.devices = ["0", "1", "2", "3"]
        ctx.generations = []
        ctx.version = digest(c["protocol"])
        x = item(0)
        with run_lock(self.root), patch("diagnostics.eir_mc.pool.mappings", return_value=(O, MAP)):
            self.assertTrue(workflow(ctx, T, {x["id"]: x}, Synthetic))
        return ctx.generations

    def test_full_and_resume(self):
        keys = self.run_job()
        self.assertEqual(len(set(keys)), 16)
        report = self.root / "report"
        self.assertNotIn("PRIVATE-QUESTION", (report / "counts.json").read_text())
        self.assertEqual(read(report / "summary.json")["included"], 1)
        import json
        import zipfile

        with zipfile.ZipFile(report / "sanitized.zip") as bundle:
            counts = json.loads(bundle.read("counts.json"))
            for name in bundle.namelist():
                self.assertNotIn(b"PRIVATE-QUESTION", bundle.read(name))
                self.assertNotIn(str(self.root).encode(), bundle.read(name))
        rows, _ = analyze(counts)
        self.assertEqual((rows[0]["BJ"], rows[0]["BQ"]), (1, -1))
        counts["rows"][0]["base"]["BJA"].update(n=1, ok=1)
        self.assertEqual(analyze(counts)[1]["included"], 0)
        with self.assertRaises(Invalid):
            analyze(dict(counts, rows=counts["rows"] * 2))
        path = next((self.root / "samples").glob("*.gz"))
        k = read(path)["seed"]
        path.unlink()
        self.assertEqual(self.run_job(), [k])
        self.assertEqual(self.run_job(), [])

    def test_live_report(self):
        import sys

        from .run import main

        self.run_job()
        config_path = self.root / "test.json"
        save(config_path, {"run_id": "job", "output": str(self.root)})
        job = self.root / "job" / "smoke"
        job.parent.mkdir()
        job.mkdir(mode=0o700)
        c = fixture()
        readme = read(self.root / "manifest.json")
        c["protocol"]["smoke"] = True
        readme["payload"]["version"] = digest(["job", c["protocol"]])
        readme["sha256"] = digest(readme["payload"])
        save(job / "protocol.json", {"run": digest("job"), "protocol": c["protocol"]})
        save(job / "manifest.json", readme)
        save(job / "plan.json", {"count": 1, "manifest": readme["sha256"]})
        argv = ["eir", "--config", str(config_path), "--smoke", "--merge"]
        with patch.object(sys, "argv", argv), run_lock(job):
            self.assertEqual(main(), 0)
            self.assertFalse((job / "report").exists())
            report = next(job.glob("snapshots/*/report/summary.json"))
            self.assertEqual(read(report)["included"], 0)

    def test_stop_and_lock(self):
        a = Context(fixture(), self.root, time.time())
        with run_lock(self.root), self.assertRaises(Invalid), run_lock(self.root):
            pass
        a.stopped = True
        with self.assertRaises(Stop):
            a.tick("mc")

    def test_queue_deadline(self):
        import os

        start = time.time()
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Context(fixture(), self.root, start).left(), float("inf"))
            self.assertGreater(Context(dict(fixture(), hours=48), self.root, start).left(), 86400)
            os.environ["SLURM_JOB_END_TIME"] = str(start + 600)
            self.assertLessEqual(Context(dict(fixture(), hours=48), self.root, start).left(), 540)

    def test_manifest_drift(self):
        self.run_job()
        path = self.root / "manifest.json"
        doc = read(path)
        doc["payload"]["batches"][0][0]["replay"]["S4"]["ids"].append(1)
        save(path, doc)
        with self.assertRaises(Invalid):
            self.run_job()


class Integration(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "optional HF stack"
    )
    def test_tiny_qwen(self):
        import torch
        from transformers import (
            Qwen2Config,
            Qwen2ForCausalLM,
            Qwen3Config,
            Qwen3ForCausalLM,
        )

        for cls, cfg in [(Qwen2ForCausalLM, Qwen2Config), (Qwen3ForCausalLM, Qwen3Config)]:
            model = cls(
                cfg(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=16,
                    vocab_size=128,
                )
            ).eval()
            jobs = [
                {"ids": [11, 32, 17, 43, 21], "indices": [0, 2, 4], "targets": [[77, 43]] * 3},
                {"ids": [13, 14], "indices": [0, 1], "targets": [[44, 45]] * 2},
            ]
            result = list(forward(model, jobs, False, "cpu"))
            with torch.inference_mode():
                for job, res in zip(jobs, result):
                    for i, loc in enumerate(job["indices"]):
                        actual = (
                            model(torch.tensor([job["ids"][: loc + 1]]))
                            .logits[0, -1]
                            .log_softmax(-1)[job["targets"][i]]
                        )
                        torch.testing.assert_close(actual, torch.tensor(res[i]), atol=1e-6, rtol=0)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "optional parquet stack")
    def test_holdouts(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from scripts.prepare_skywork_math import PROMPT_PREFIX, PROMPT_SUFFIX

        from .common import ROOT
        from .replay import dataset

        with tempfile.TemporaryDirectory() as t:
            c = fixture()
            c["held"] = [str(f) for f in (ROOT / "eval").glob("*.parquet")]
            self.assertEqual(len(c["held"]), 6)
            c["train"] = str(Path(t) / "test.parquet")
            banned = [
                pq.read_table(path).to_pylist()[0]["prompt"][0]["content"].split(" Please reason step by step")[0]
                for path in c["held"]
            ]
            rows = [
                {
                    "prompt": [{"role": "user", "content": PROMPT_PREFIX + q + PROMPT_SUFFIX}],
                    "data_source": "math_dapo",
                    "reward_model": {"ground_truth": "42"},
                }
                for q in banned + ["Q1", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
            ]
            pq.write_table(pa.Table.from_pylist(rows), c["train"])
            c["pool_max"] = 20
            a, count = dataset(c, T["S17"])
            b, _ = dataset(c, T["S17"])
            self.assertEqual(count["heldout"], 6)
            self.assertEqual(count["duplicate"], 1)
            self.assertEqual(a, b)
            self.assertEqual(len(a), 6)

    def test_partial_extension_does_not_change_base(self):
        base = {m + a: {"n": 32, "ok": 8} for m in MC for a in "AB"}
        row = {
            "base": base,
            "extra": {k: {"n": 32, "ok": 32} for k in base},
            "batch": 0,
            "planned": True,
            "id": "anon",
            "unique": "u",
            "layer": "random",
            "pos": 1,
            "p2": 0.1,
            "a_rank": 2,
            "post": "same",
            "dJ": 1,
            "dQ": -1,
            "new": 32766,
        }
        pack = {"rows": [row], "version": "v", "n": 32, "metadata": {}}
        self.assertEqual(analyze(pack)[1]["target"], 64)
        row["extra"]["BJA"] = {"n": 31, "ok": 31}
        details, stats = analyze(pack)
        self.assertEqual((stats["target"], details[0]["BJ"]), (32, 0))
        row["base"]["BJA"]["n"] = 31
        self.assertEqual(analyze(pack)[1]["included"], 0)

    def test_replica_subprocesses(self):
        """Exercise real pipes, scheduling and on-disk reuse with a fake vLLM API."""
        import os
        import sys

        from .engine import Fleet

        if sys.version_info < (3, 10):  # noqa: UP036 - CLI also runs on older login nodes
            self.skipTest("server Python 3.10+")
        with tempfile.TemporaryDirectory() as t, patch.dict(os.environ, PYTHONPATH=t):
            root = Path(t)
            (root / "transformers.py").write_text("""
class AutoTokenizer:
    @classmethod
    def from_pretrained(cls,*args,**kwargs): return cls()
    def get_vocab(self):return {}
    def decode(self,ids,**kwargs):return bytes(ids).decode()
""")
            (root / "vllm.py").write_text("""
import os
from types import SimpleNamespace as SamplingParams
from transformers import AutoTokenizer
class LLM:
    def __init__(self,**kw):assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    def get_tokenizer(self):return AutoTokenizer()
    def generate(self,prompts,sampling_params,use_tqdm):
        return [SamplingParams(prompt_token_ids=p['prompt_token_ids'],outputs=[SamplingParams(
            token_ids=list(b'Answer: 42'),finish_reason='stop')]) for p in prompts]
""")
            ctx = Context(fixture(), root, time.time())
            ctx.devices = ["1", "3", "4", "5"]
            fleet = Fleet(ctx)
            jobs = {
                m: [
                    {
                        "out": str(root / f"{m}{i}.gz"),
                        "ids": [65, 10],
                        "offset": 0,
                        "seed": i + 1,
                        "new": 11,
                        "key": str(i),
                        "truth": "42",
                        "manifest": "m",
                    }
                    for i in range(9)
                ]
                for m in ctx.models
            }
            try:
                metrics = fleet.dispatch("mc", ctx.models, jobs)
                self.assertEqual(metrics["S17"]["n"], 9)
                self.assertTrue(all(read(Path(j["out"]))["ok"] == 1 for group in jobs.values() for j in group))
                self.assertEqual(fleet.dispatch("mc", ctx.models, jobs)["S17"]["n"], 0)
            finally:
                fleet.close()
