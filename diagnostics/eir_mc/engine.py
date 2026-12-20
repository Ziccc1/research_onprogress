"""One persistent TP=1 replica per assigned GPU. Only token IDs enter vLLM."""

import os
import signal
import subprocess
import sys
import time
from multiprocessing.connection import Connection, Pipe, wait
from pathlib import Path

from .common import TOP_K, Invalid, grade, require, save


def project(model, hidden, jobs, student):
    import torch

    for b, job in enumerate(jobs):
        rows = []
        for start in range(0, len(job["indices"]), 128):
            loc = job["indices"][start : start + 128]
            lp = model.lm_head(hidden[b, loc]).float().log_softmax(-1)
            if not torch.isfinite(lp).all():
                raise Invalid("nonfinite logits")
            if student:
                values, ids = lp.topk(TOP_K)
                entropy = -(lp.exp() * lp).sum(-1)
                for i, ts, ps, e in zip(loc, ids.tolist(), values.exp().tolist(), entropy.tolist()):
                    rows.append({"index": i, "top": list(zip(ts, ps)), "entropy": e})
            else:
                target = torch.tensor(job["targets"][start : start + 128], device=lp.device)
                rows.extend(lp.gather(-1, target).tolist())
        yield rows


def forward(model, jobs, student, device="cuda"):
    import torch

    with torch.inference_mode():
        width = max(len(j["ids"]) for j in jobs)
        ids = torch.zeros((len(jobs), width), device=device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, j in enumerate(jobs):
            n = len(j["ids"])
            ids[i, :n] = torch.tensor(j["ids"], device=device)
            mask[i, :n] = 1
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        yield from project(model, hidden, jobs, student)


def generate(llm, jobs, rollout, stops=None):
    from vllm import SamplingParams

    params = [
        SamplingParams(
            n=1,
            seed=j["seed"],
            max_tokens=j["new"],
            temperature=1.0 if rollout else 0.7,
            top_p=1.0 if rollout else 0.95,
            top_k=-1,
            repetition_penalty=1.0,
            stop_token_ids=stops,
            detokenize=False,
        )
        for j in jobs
    ]
    require(len({p.seed for p in params}) == len(jobs), "duplicate sampling seed")
    results = llm.generate([{"prompt_token_ids": j["ids"]} for j in jobs], sampling_params=params, use_tqdm=False)
    require(len(results) == len(jobs), "missing generation")
    for j, result in zip(jobs, results):
        require(list(result.prompt_token_ids) == j["ids"] and len(result.outputs) == 1, "generation input drift")
        output = result.outputs[0]
        ids = list(output.token_ids)
        require(output.finish_reason in ("length", "stop") and 0 < len(ids) <= j["new"], "incomplete generation")
        yield {
            "tokens": ids,
            "seed": j["seed"],
            "truncated": int(output.finish_reason == "length"),
            "length": len(ids),
        }


def load(settings):
    path = settings["path"]
    if settings["mode"] == "score":
        import torch
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval().requires_grad_(False).to("cuda"), None
    from transformers import AutoTokenizer
    from vllm import LLM

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    llm = LLM(
        model=path,
        tokenizer=path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=settings["memory"],
        max_model_len=settings["limit"],
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=settings["batch"],
        generation_config="vllm",
        disable_log_stats=True,
        seed=0,
    )
    require(tok.get_vocab() == llm.get_tokenizer().get_vocab(), "vLLM tokenizer mismatch")
    return llm, tok


def execute(settings, model, tok, jobs):
    mode = settings["mode"]
    start = time.monotonic()
    results = (
        forward(model, jobs, settings["model"] == "S17")
        if mode == "score"
        else generate(model, jobs, mode == "rollout", settings.get("stops"))
    )
    total = 0
    grading = 0
    for job, res in zip(jobs, results, strict=True):
        if mode == "mc":
            before = time.monotonic()
            full = job["ids"][job["offset"] :] + res["tokens"]
            answer = tok.decode(full, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            res.update(
                grade(answer, job["truth"]), key=job["key"], manifest=job["manifest"], total_length=len(full)
            )
            grading += time.monotonic() - before
        save(Path(job["out"]), res, frozen=True)
        total += len(job["ids"]) if mode == "score" else res["length"]
    return {"seconds": time.monotonic() - start, "tokens": total, "grade_s": grading, "n": len(jobs)}


def child(fd):
    conn = Connection(fd)
    try:
        settings = conn.recv()
        start = time.monotonic()
        model, tok = load(settings)
        conn.send({"load": time.monotonic() - start})
        while True:
            jobs = conn.recv()
            if jobs is None:
                break
            conn.send(execute(settings, model, tok, jobs))
    except EOFError:
        pass
    except BaseException as e:  # noqa: BLE001 - forward only a sanitized worker failure
        import traceback

        frames = traceback.extract_tb(e.__traceback__)
        conn.send({"error": type(e).__name__, "where": [(Path(f.filename).name, f.lineno) for f in frames[-4:]]})


class Fleet:
    def __init__(self, ctx):
        self.ctx = ctx
        self.workers = {}
        self.assignment = None

    def close(self):
        for proc, pipe in self.workers.values():
            pipe.close()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for proc, _ in self.workers.values():
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        self.workers.clear()
        self.assignment = None

    def dispatch(self, mode, models, jobs):
        # Small allocations can run several waves. With 8 GPUs all four continuers stay resident.
        devices = self.ctx.devices
        metrics = {}
        for i in range(0, len(models), len(devices)):
            wave = models[i : i + len(devices)]
            if not any(jobs[m] for m in wave):
                continue
            for attempt in range(2):
                try:
                    self.wave(mode, wave, jobs, metrics)
                    break
                except (Invalid, OSError, EOFError) as e:
                    self.close()
                    if self.ctx.stopped or attempt:
                        raise
                    self.ctx.log("retry " + (str(e) if isinstance(e, Invalid) else type(e).__name__))
        return metrics

    def wave(self, mode, models, jobs, metrics):
        c = self.ctx.c
        scoring = mode == "score"
        size = c["score_batch" if scoring else "batch"]
        assignment = (mode, tuple(models))
        if self.assignment != assignment:
            self.close()
            self.assignment = assignment
        pending = {m: [j for j in jobs[m] if not Path(j["out"]).exists()] for m in models}
        # Distribute alternating requests across replicas and preserve adjacent prefixes within each batch.
        slots = {m: [] for m in models}
        for i, gpu in enumerate(self.ctx.devices):
            slots[models[i % len(models)]].append(gpu)
        active = {}
        started = time.monotonic()
        for m in models:
            metrics.setdefault(
                m,
                {"n": 0, "tokens": 0, "load": 0, "seconds": 0, "grade_s": 0, "replicas": len(slots[m]), "wall": 0},
            )
            parts = [pending[m][i :: len(slots[m])] for i in range(len(slots[m]))]
            for gpu, part in zip(slots[m], parts):
                if not part:
                    continue
                self.ctx.tick(mode + "/" + m)
                if gpu not in self.workers:
                    parent, other = Pipe()
                    fd = other.fileno()
                    proc = subprocess.Popen(
                        [sys.executable, "-m", "diagnostics.eir_mc.engine", str(fd)],
                        pass_fds=(fd,),
                        env={
                            **{
                                k: v
                                for k, v in os.environ.items()
                                if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
                            },
                            "CUDA_VISIBLE_DEVICES": gpu,
                        },
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    other.close()
                    self.workers[gpu] = (proc, parent)
                    parent.send(
                        {
                            "mode": mode,
                            "model": m,
                            "stops": c.get("stops", {}).get(m),
                            "path": c["paths"][m],
                            "memory": c["memory"],
                            "batch": size,
                            "limit": c["limits"][m]
                            if scoring
                            else min(
                                c["limits"][m],
                                3072 if mode == "rollout" else c["response"] + c.get("max_prompt", 2048),
                            ),
                        }
                    )
                else:
                    proc, parent = self.workers[gpu]
                    parent.send(part[:size])
                    part = part[size:]
                active[parent] = (m, part, proc, time.monotonic())
        while active:
            self.ctx.tick(mode + "/" + ",".join(models))
            for pipe in wait(list(active), timeout=1):
                m, part, proc, _ = active.pop(pipe)
                row = pipe.recv()
                if "error" in row:
                    raise Invalid(f"{mode}/{m} {row['error']} {row['where']}")
                s = metrics[m]
                if "load" in row:
                    s["load"] = max(s["load"], row["load"])
                else:
                    for k in row:
                        s[k] += row[k]
                    self.ctx.progress(mode, m, row)
                s["wall"] = time.monotonic() - started
                self.ctx.tick(mode + "/" + m)
                if part:
                    pipe.send(part[:size])
                    active[pipe] = (m, part[size:], proc, time.monotonic())
            for _, _, p, last in active.values():
                require(
                    p.poll() is None and time.monotonic() - last < c["wait_minutes"] * 60, "GPU worker timeout/exit"
                )


if __name__ == "__main__":
    child(int(sys.argv[1]))
