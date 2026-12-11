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


import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/replay_opd_evaluation.py"
spec = importlib.util.spec_from_file_location("opd_replay", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestSingleWorker(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rows = Path(self.tmp.name) / "rows.jsonl"
        self.manifest = Path(self.tmp.name) / "manifest.json"
        self.keys = ["a" * 64, "c" * 64]
        self.seeds = list(range(42, 74))
        self.manifest.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "splits": {
                        "validation": {"prompt_keys": self.keys, "request_seeds": self.seeds},
                        "heldout": {"prompt_keys": ["f" * 64], "request_seeds": self.seeds},
                    },
                }
            )
        )
        self.manifest_sha = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.data = [
            dict(
                prompt_key=key,
                sample_index=i,
                request_seed=seed,
                benchmark=b,
                acc=(i < n),
                evaluation_manifest_sha256=self.manifest_sha,
                split="validation",
            )
            for key, b, n in zip(self.keys, ["AIME24", "AIME25"], [8, 16], strict=False)
            for i, seed in enumerate(self.seeds)
        ]

    def write_rows(self, data):
        self.rows.write_text("".join(json.dumps(r) + "\n" for r in data))
        return hashlib.sha256(self.rows.read_bytes()).hexdigest()

    def call(self, data):
        sha = self.write_rows(data)
        return module.replay(self.rows, self.manifest, self.manifest_sha, sha, "validation")

    def test_replay_cli_matches_expected_metrics(self):
        sha = self.write_rows(self.data[::-1])
        out = subprocess.check_output(
            [
                sys.executable,
                str(SCRIPT),
                str(self.rows),
                "--manifest",
                str(self.manifest),
                "--manifest-sha256",
                self.manifest_sha,
                "--rows-sha256",
                sha,
                "--split",
                "validation",
            ],
            text=True,
        )
        report = json.loads(out)
        self.assertEqual(report["requests"], 64)
        self.assertEqual(
            report["metrics"],
            {
                "val/aime24/avg@32": 0.25,
                "val/aime25/avg@32": 0.5,
                "val/aime24/pass@32": 1,
                "val/aime25/pass@32": 1,
                "val/aime24_aime25/avg@32": 0.375,
            },
        )

    def test_reject_corrupt_or_partial(self):
        for bad in [self.data[:-1], self.data[:32], self.data + self.data[:1]]:
            with self.subTest(count=len(bad)), self.assertRaises(ValueError):
                self.call(bad)
        for key, value in [
            ("request_seed", 0),
            ("sample_index", True),
            ("benchmark", "wrong"),
            ("acc", 1),
            ("split", "heldout"),
            ("prompt_key", "d" * 64),
            ("evaluation_manifest_sha256", "other"),
        ]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.call([dict(self.data[0], **{key: value}), *self.data[1:]])

    def test_reject_digest_mismatch(self):
        sha = self.write_rows(self.data)
        for manifest_sha, rows_sha in [("bad", sha), (self.manifest_sha, "bad")]:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                module.replay(self.rows, self.manifest, manifest_sha, rows_sha, "validation")

    def test_inline_validation_requires_both_timer_and_metric(self):
        spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts/benchmark_direct_opd.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        log = Path(self.tmp.name) / "run.log"
        gpu = Path(self.tmp.name) / "gpu.csv"
        gpu.write_text("")
        events = [
            {"step": 1, "timing_s/testing": 1.2, "validation/has_avg32": True},
            {"step": 2, "timing_s/testing": 1.1},
            {"step": 3, "validation/has_avg32": True},
        ]
        log.write_text("".join("OPD_PERF " + json.dumps(r) + "\n" for r in events))
        self.assertEqual(bench.summarize(log, gpu, warmup=1)["validation_steps"], [1])

    def test_shared_benchmark_is_default_and_matches_launcher(self):
        bench = ROOT / "scripts/benchmark_direct_opd.py"
        dry = json.loads(subprocess.check_output([sys.executable, str(bench), "--steps", "21", "--dry-run"]))
        self.assertEqual(
            {k for k in dry["before"] if dry["before"][k] != dry["after"][k]},
            {"OPD_TEACHER_FORWARD_TOKEN_BUDGET", "OPD_TEACHER_RPC_SEQUENCES_PER_RANK"},
        )
        for side, settings in dry.items():
            folder = Path(self.tmp.name) / side
            folder.mkdir()
            driver = folder / "driver"
            driver.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            driver.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("OPD_", "DIRECT_OPD_"))}
            env.update(
                settings,
                PYTHON_BIN=str(driver),
                OUTPUT_ROOT=str(folder),
                LOG_ROOT=str(folder),
                TRAIN_LOG=str(folder / "log"),
            )
            args = subprocess.check_output(
                ["bash", str(ROOT / "scripts/Multi-Direct-OPD.sh"), "E3"], env=env, text=True
            ).splitlines()
            self.assertIn("trainer.test_freq=20", args)
            self.assertIn("+trainer.val_at_end=True", args)
            self.assertIn("actor_rollout_ref.rollout.max_model_len=33792", args)
            self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=32", args)
            self.assertIn("+actor_rollout_ref.rollout.val_kwargs.max_tokens=32768", args)
            self.assertIn("+opd_teacher_forward_token_budget=" + settings["OPD_TEACHER_FORWARD_TOKEN_BUDGET"], args)


if __name__ == "__main__":
    unittest.main()
