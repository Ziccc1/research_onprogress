"""Compute research metric variants from local evaluation or checkpoint artifacts."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .direct_opd_metrics import (
    PENDING_DEFINITION,
    Observation,
    downstream_metric_variants,
    student_distribution_metrics,
    summarize_hierarchy,
    validate_eval_schedule,
)


def _read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def evaluation_report(rows, *, pass1_index=None, pass1_empirical=False, pass_k=None, fixed_pass_indices=None,
                      answer_field=None, validity_field=None, nonempty_answer_valid=False, vote=None, tie=None):
    if not rows or len({(row["evaluation_manifest_sha256"], row["split"]) for row in rows}) != 1:
        raise ValueError("Expected one official evaluation split and manifest")
    split = rows[0]["split"]
    validate_eval_schedule(
        [row["prompt_key"] for row in rows], [row["sample_index"] for row in rows],
        [row["request_seed"] for row in rows], [row["score"] for row in rows],
    )
    if any(type(row["acc"]) is not bool for row in rows):
        raise ValueError("Expected official boolean correctness labels")
    groups = defaultdict(dict)
    for row in rows:
        groups[row["benchmark"], row["prompt_key"]][row["sample_index"]] = row
    per_prompt = {}
    measures = defaultdict(list)
    for (benchmark, prompt), group in groups.items():
        answers = (
            {index: row[answer_field] for index, row in group.items() if answer_field in row}
            if answer_field else None
        )
        validity = None
        if validity_field:
            validity = {index: row.get(validity_field) for index, row in group.items()}
        elif nonempty_answer_valid:
            validity = {
                index: isinstance(value, str) and bool(value.strip())
                for index, value in answers.items()
            }
        stats = downstream_metric_variants(
            {index: row["acc"] for index, row in group.items()}, range(32),
            pass1_index=pass1_index, pass1_empirical=pass1_empirical, pass_k=pass_k,
            fixed_pass_indices=fixed_pass_indices, answers=answers, validity=validity, vote=vote, tie=tie,
        )
        per_prompt.setdefault(benchmark, {})[prompt] = stats
        for number, value in stats.items():
            if value != PENDING_DEFINITION:
                measures[benchmark, number].append(Observation(prompt, "samples", 0, value))
    by_benchmark = {}
    for (benchmark, number), items in measures.items():
        by_benchmark.setdefault(benchmark, {})[number] = summarize_hierarchy(items)["dataset"]
    return {
        "split": split, "evaluation_manifest_sha256": rows[0]["evaluation_manifest_sha256"],
        "per_prompt": per_prompt, "by_benchmark": by_benchmark,
    }


def checkpoint_report(rows):
    header = next(rows, None)
    if not header or header.get("kind") != "run":
        raise ValueError("Expected a checkpoint comparison header")
    for field in (
        "vocabulary_sha256", "current_checkpoint_sha256", "initial_checkpoint_sha256", "frozen_domain_sha256",
    ):
        if not header.get(field):
            raise ValueError(f"Checkpoint comparison lacks {field}")
    width = header.get("vocabulary_size")
    if type(width) is not int or width < 1:
        raise ValueError("Register the full vocabulary size")
    measures = defaultdict(list)
    for row in rows:
        current = row["current"]
        initial = row["initial"]
        previous = row.get("previous")
        if (previous is not None) != bool(header.get("previous_checkpoint_sha256")):
            raise ValueError("Adjacent policy scores must match the registered checkpoint roles")
        if not row["prefix_sha256"] or any(
            side["prefix_sha256"] != row["prefix_sha256"] or side["vocabulary_sha256"] != header["vocabulary_sha256"]
            or side["checkpoint_sha256"] != header[f"{role}_checkpoint_sha256"]
            or len(side["log_probs"]) != width
            for role, side in (("current", current), ("initial", initial), ("previous", previous)) if side is not None
        ):
            raise ValueError("Checkpoint distributions must match the registered role, prefix and full vocabulary")
        stats = student_distribution_metrics(
            current["log_probs"], initial["log_probs"], None if previous is None else previous["log_probs"],
        )
        for number, value in stats.items():
            measures[number].append(Observation(row["prompt_key"], row["response_id"], row["state"], value))
    if not measures:
        raise ValueError("Checkpoint comparison contains no states")
    return {**header, "metrics": {key: summarize_hierarchy(items) for key, items in measures.items()}}


def score_checkpoint_prefixes(model, prefixes):
    import inspect

    import torch

    options = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    model.eval()
    with torch.inference_mode():
        for ids in prefixes:
            logits = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False, **options).logits
            yield logits[0, -1].float().log_softmax(-1).numpy()


def local_checkpoint_report(domain, snapshots):
    import numpy as np
    from transformers import AutoModelForCausalLM

    from .direct_opd_admission import snapshot_identity
    from .direct_opd_update import _sha256_file

    states = list(_read_jsonl(domain))
    if not states or any(
        not row["prefix_token_ids"] or any(type(token) is not int or token < 0 for token in row["prefix_token_ids"])
        for row in states
    ):
        raise ValueError("Register exact nonempty Student prefix_token_ids for the frozen states")
    identities = {
        role: snapshot_identity(
            {"model": path, "tokenizer": path, "revision": Path(path).name}, require_revision_dir=False,
        )
        for role, path in snapshots.items()
    }
    vocabularies = {identity["tokenizer_sha256"] for identity in identities.values()}
    if len(vocabularies) != 1:
        raise ValueError("Student checkpoints must preserve the frozen tokenizer vocabulary")
    vocabulary = next(iter(vocabularies))
    header = {
        "kind": "run", "vocabulary_sha256": vocabulary, "frozen_domain_sha256": _sha256_file(domain),
        **{f"{role}_checkpoint_sha256": value["snapshot_sha256"] for role, value in identities.items()},
    }
    with TemporaryDirectory() as temp:
        paths = {role: Path(temp) / f"{role}.npy" for role in snapshots}
        for role, path in snapshots.items():
            model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            width = int(model.config.vocab_size)
            if header.setdefault("vocabulary_size", width) != width:
                raise ValueError("Student checkpoint logits vocabularies differ")
            output = np.lib.format.open_memmap(paths[role], mode="w+", dtype=np.float32, shape=(len(states), width))
            try:
                prefixes = (row["prefix_token_ids"] for row in states)
                for index, logp in enumerate(score_checkpoint_prefixes(model, prefixes)):
                    output[index] = logp
                output.flush()
            finally:
                del output, model
        scores = {role: np.load(path, mmap_mode="r") for role, path in paths.items()}

        def records():
            yield header
            for index, row in enumerate(states):
                prefix = json.dumps(row["prefix_token_ids"], separators=(",", ":")).encode()
                prefix_hash = hashlib.sha256(prefix).hexdigest()
                yield {
                    **row, "prefix_sha256": prefix_hash,
                    **{
                        role: {
                            "prefix_sha256": prefix_hash, "vocabulary_sha256": vocabulary,
                            "checkpoint_sha256": identities[role]["snapshot_sha256"],
                            "log_probs": values[index].tolist(),
                        }
                        for role, values in scores.items()
                    },
                }

        try:
            return checkpoint_report(records())
        finally:
            scores.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="source", required=True)
    evaluation = commands.add_parser("evaluation")
    policy = commands.add_parser("checkpoints")
    local = commands.add_parser("checkpoints-from-models")
    local.add_argument("--current", type=Path, required=True)
    local.add_argument("--initial", type=Path, required=True)
    local.add_argument("--previous", type=Path)
    for command in (evaluation, policy, local):
        command.add_argument("input", type=Path)
        command.add_argument("output", type=Path)
    pass1 = evaluation.add_mutually_exclusive_group()
    pass1.add_argument("--pass1-index", type=int, choices=range(32), metavar="0–31")
    pass1.add_argument("--pass1-empirical", action="store_true")
    evaluation.add_argument("--pass-k", type=int, choices=range(1, 33), metavar="1–32")
    evaluation.add_argument("--fixed-pass-indices", type=int, nargs="+")
    evaluation.add_argument("--answer-field")
    validity = evaluation.add_mutually_exclusive_group()
    validity.add_argument("--validity-field")
    validity.add_argument("--nonempty-answer-valid", action="store_true")
    evaluation.add_argument("--vote", choices=("plurality", "majority"))
    evaluation.add_argument("--tie", choices=("na", "incorrect", "lowest_sample_id"))
    args = parser.parse_args()
    if args.source == "evaluation":
        options = vars(args).copy()
        for key in ("source", "input", "output"):
            options.pop(key)
        if args.fixed_pass_indices is not None and (
            args.pass_k is None or len(set(args.fixed_pass_indices)) != args.pass_k
            or not set(args.fixed_pass_indices) <= set(range(32)) or len(args.fixed_pass_indices) != args.pass_k
        ):
            parser.error("--fixed-pass-indices requires --pass-k distinct registered indices")
        if args.nonempty_answer_valid and not args.answer_field:
            parser.error("--nonempty-answer-valid requires --answer-field")
        if args.vote and (not args.answer_field or not args.tie or not (
            args.validity_field or args.nonempty_answer_valid
        )):
            parser.error("--vote requires an answer field, an explicit validity rule and a tie rule")
        result = {
            "candidate_definitions": options,
            **evaluation_report(list(_read_jsonl(args.input)), **options),
        }
    else:
        if args.source == "checkpoints":
            checkpoint = checkpoint_report(_read_jsonl(args.input))
        else:
            snapshots = {
                role: path for role in ("current", "initial", "previous") if (path := getattr(args, role))
            }
            checkpoint = local_checkpoint_report(args.input, snapshots)
        result = {
            "candidate_definitions": {
                "32": "full_vocabulary_current_to_initial_kl",
                "33": "full_vocabulary_current_entropy_minus_initial_entropy",
                "34": "full_vocabulary_current_to_previous_kl",
            },
            **checkpoint,
        }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
