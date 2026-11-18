"""Verify the approved fixed-domain evidence and bind it to local run artifacts."""

import hashlib
import json
import os
from collections import Counter
from copy import copy
from ctypes import c_float
from itertools import islice
from math import exp, isclose, isfinite
from pathlib import Path

from .direct_opd_mapping import CONTRACT, TOP_K
from .direct_opd_metrics import stable_prompt_key
from .direct_opd_update import _hash_json, _sha256_file


def require_dense_rollout(correction):
    if correction and (
        correction.get("bypass_old_logprob_for_rollout")
        or correction.get("use_pure_rollout_correction")
        or any(
            correction.get(name) is not None
            for name in (
                "rollout_is",
                "rollout_rs",
                "rollout_token_veto_threshold",
            )
        )
    ):
        raise ValueError("Dense Direct-OPD requires original logprobs and response mask without rollout correction")


def require_baseline_runtime(config, *, formal=False):
    rollout = config.actor_rollout_ref.rollout
    actor = config.actor_rollout_ref.actor
    model = config.actor_rollout_ref.model
    ref = getattr(config.actor_rollout_ref, "ref", None) or {}
    ref_model = ref.get("model") or {}
    if "path" in ref_model and (
        not ref_model["path"] or Path(ref_model["path"]).resolve() != Path(model["path"]).resolve()
    ):
        raise ValueError("Direct-OPD KL Anchor must use the approved initial Student snapshot")
    if actor.get("kl_loss_type", "low_var_kl") != "low_var_kl":
        raise ValueError("Direct-OPD requires the original low_var_kl estimator")
    reward_key = "delta_opd/weighted_reward_mean"
    if actor.get("adaptive_kl_loss_reward_key", reward_key) != reward_key:
        raise ValueError("Direct-OPD Adaptive KL must consume the signed weighted reward mean")
    if formal and (not actor.get("use_kl_loss", False) or not actor.get("adaptive_kl_loss_coef", False)):
        raise ValueError("Formal Direct-OPD requires Initial Student KL and Adaptive KL")
    if config.data.get("shuffle", False) and type(config.data.get("seed")) is not int:
        raise ValueError("Direct-OPD needs an explicit data seed when shuffling")
    if (config.data.get("sampler") or {}).get("class_path") or (config.data.get("datagen") or {}).get("path"):
        raise ValueError("Direct-OPD requires the approved static dataset and sampler")
    engine = (rollout.get("engine_kwargs") or {}).get("vllm") or {}
    teacher = config.reward_model.get("model") or {}
    if (
        rollout.get("skip_rollout", False)
        or not rollout.get("do_sample", True)
        or actor.get("use_rollout_log_probs", False)
        or model.get("lora_rank", 0)
        or model.get("lora_adapter_path")
        or model.get("custom_chat_template")
        or model.get("trust_remote_code", False)
        or model.get("override_config")
        or model.get("external_lib")
        or teacher.get("trust_remote_code", False)
        or teacher.get("external_lib")
        or any(
            engine.get(key) is not None
            for key in (
                "tokenizer",
                "tokenizer_revision",
                "model",
                "revision",
                "generation_config",
                "override_generation_config",
            )
        )
        or config.data.get("trust_remote_code", False)
        or (config.data.get("custom_cls") or {}).get("path")
        or config.reward_model.get("enable_resource_pool", False)
        or config.reward_model.get("reward_manager", "naive") != "naive"
    ):
        raise ValueError("Direct-OPD requires the pinned Student and native on-policy rollout without adapters")


def _json_with_hash(path, expected_hash):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return json.loads(payload)


def verify_evaluation_manifest(filename, sha256, split, files, seed):
    if not filename or not sha256 or split not in ("validation", "heldout"):
        raise ValueError("Official evaluation requires a pinned manifest and registered split")
    record = _json_with_hash(Path(filename), sha256)
    splits = record.get("splits")
    if record.get("schema") != 1 or not isinstance(splits, dict) or set(splits) != {"validation", "heldout"}:
        raise ValueError("Official evaluation requires one manifest for validation and heldout")
    declared = splits[split]
    if isinstance(files, (str, Path)):
        files = [files]
    if (
        type(seed) is not int or seed != declared.get("base_seed")
        or not files or [_sha256_file(Path(file)) for file in files] != declared.get("dataset_sha256")
    ):
        raise ValueError("Official evaluation files or base seed differ from the registered split")
    keys = declared.get("prompt_keys")
    seeds = declared.get("request_seeds")
    if (
        not isinstance(keys, list) or not keys or not all(
            isinstance(key, str) and len(key) == 64 and all(char in "0123456789abcdef" for char in key)
            for key in keys
        ) or len(set(keys)) != len(keys)
        or not isinstance(seeds, list) or len(seeds) != 32
        or any(type(value) is not int or not 0 <= value < 2**31 for value in seeds)
        or len(set(seeds)) != 32
    ):
        raise ValueError("Invalid registered evaluation prompt universe or request seeds")
    return frozenset(keys), tuple(seeds)


def _snapshot_files(root):
    if not root.is_dir():
        raise ValueError(f"Snapshot directory is missing: {root}")
    return {path.relative_to(root).as_posix(): path for path in sorted(root.rglob("*")) if path.is_file()}


def _tokenizer_files(files):
    return {
        name: path
        for name, path in files.items()
        if Path(name).name.startswith(
            (
                "tokenizer",
                "special_tokens",
                "added_tokens",
                "vocab",
                "merges",
                "chat_template",
                "sentencepiece",
                "spiece",
            )
        )
        or name.startswith("additional_chat_templates/")
    }


def snapshot_identity(section, *, require_revision_dir=True):
    model, tokenizer = Path(section["model"]), Path(section["tokenizer"])
    revision = section["revision"]
    if require_revision_dir and (model.name != revision or tokenizer.name != revision):
        raise ValueError("Snapshot paths must end in the registered revision")
    model_files = _snapshot_files(model)
    loaded_vocab = _tokenizer_files(model_files)
    scoring_vocab = (
        loaded_vocab if model.resolve() == tokenizer.resolve() else _tokenizer_files(_snapshot_files(tokenizer))
    )
    if (
        not {"tokenizer.json", "tokenizer_config.json"} <= loaded_vocab.keys()
        or loaded_vocab.keys() != scoring_vocab.keys()
    ):
        raise ValueError("Model tokenizer and scoring tokenizer file sets differ")
    if "config.json" not in model_files:
        raise ValueError("Snapshot model config is missing")
    weight_files = {
        name
        for name in model_files
        if name.endswith(".safetensors") or (Path(name).name.startswith("pytorch_model") and name.endswith(".bin"))
    }
    if not weight_files:
        raise ValueError("Snapshot weight files are missing")
    for name, index in model_files.items():
        if name.endswith((".safetensors.index.json", ".bin.index.json")):
            shards = set(json.loads(index.read_bytes())["weight_map"].values())
            if not shards or not shards <= weight_files:
                raise ValueError(f"Snapshot weight index references missing shards: {name}")
    model_hashes = {name: _sha256_file(path) for name, path in model_files.items()}
    if loaded_vocab is not scoring_vocab:
        for name, path in scoring_vocab.items():
            if _sha256_file(path) != model_hashes[name]:
                raise ValueError(f"Model tokenizer and scoring tokenizer content differ: {name}")
    template_files = {
        name: model_hashes[name]
        for name in loaded_vocab
        if Path(name).name.startswith("chat_template") or name.startswith("additional_chat_templates/")
    }
    tokenizer_config = json.loads(model_files["tokenizer_config.json"].read_bytes())
    return {
        "revision": revision,
        "snapshot_sha256": _hash_json(model_hashes),
        "weights_sha256": _hash_json({name: model_hashes[name] for name in weight_files}),
        "tokenizer_sha256": _hash_json({name: model_hashes[name] for name in loaded_vocab}),
        "config_sha256": model_hashes["config.json"],
        "chat_template_sha256": _hash_json([template_files, tokenizer_config.get("chat_template")]),
        "generation_config_sha256": model_hashes.get("generation_config.json"),
    }


def verify_student_load_directory(local_path, expected):
    """Check bytes in the actual rank-local directory passed to the model loader."""
    actual = snapshot_identity(
        {"model": local_path, "tokenizer": local_path, "revision": expected["revision"]},
        require_revision_dir=False,
    )
    if actual != expected:
        raise ValueError(f"Rank-local Student/Ref snapshot differs from approved artifacts: {local_path}")
    return actual["snapshot_sha256"]


def student_load_receipt(rank, snapshot_hash, tokenizer, model_config, loading_info):
    if any(loading_info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Student/Ref checkpoint did not load cleanly on rank {rank}: {loading_info}")
    config = model_config.to_dict()
    # Loading locations and the configured FSDP model precision are role-specific.
    for key in ("_name_or_path", "torch_dtype", "dtype"):
        config.pop(key, None)
    return (
        rank,
        snapshot_hash,
        _hash_json(
            {
                "backend": json.loads(tokenizer.backend_tokenizer.to_str()),
                "chat_template": tokenizer.chat_template,
                "special_tokens": tokenizer.special_tokens_map,
                "ids": [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id],
            }
        ),
        _hash_json(config),
    )


def verify_student_load_receipts(actor, reference, expected, world_size):
    for receipts in (actor, reference):
        verify_load_receipts(receipts, expected, world_size)
    if len({tuple(receipt[2:]) for receipt in (*actor, *reference)}) != 1:
        raise ValueError("Loaded Actor and Ref tokenizer or model configuration differs")


def verify_load_receipts(receipts, expected, world_size):
    if (
        type(world_size) is not int or world_size < 1
        or not isinstance(receipts, (list, tuple)) or len(receipts) != world_size
        or any(
            not isinstance(row, (list, tuple)) or len(row) != 4 or type(row[0]) is not int
            or row[1] != expected["snapshot_sha256"]
            or any(not isinstance(value, str) or not value for value in row[2:])
            for row in receipts
        )
        or {row[0] for row in receipts} != set(range(world_size))
    ):
        raise ValueError("Missing or invalid runtime model snapshot receipts")
    if len({tuple(row[2:]) for row in receipts}) != 1:
        raise ValueError("Loaded tokenizer or model configuration differs across ranks")


def model_identities(student, pairs):
    return {
        "student": snapshot_identity(student),
        **{
            f"pair_{pair}_{side}": snapshot_identity(section[side])
            for pair, section in pairs.items()
            for side in ("pre", "post")
        },
    }


def source_identity():
    root = Path(__file__).resolve().parents[4]
    files = [
        path
        for path in (root / "verl" / "verl").rglob("*")
        if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".jinja", ".json"}
    ]
    files.extend((root / "scripts").glob("*.sh"))
    return _hash_json({path.relative_to(root).as_posix(): _sha256_file(path) for path in files})


def verify_tokenizer_binding(section):
    model, tokenizer = Path(section["model"]), Path(section["tokenizer"])
    loaded = _tokenizer_files(_snapshot_files(model))
    scoring = loaded if model.resolve() == tokenizer.resolve() else _tokenizer_files(_snapshot_files(tokenizer))
    if not {"tokenizer.json", "tokenizer_config.json"} <= loaded.keys() or loaded.keys() != scoring.keys():
        raise ValueError("Model tokenizer and scoring tokenizer file sets differ")
    if loaded is not scoring and any(
        _sha256_file(path) != _sha256_file(scoring[name]) for name, path in loaded.items()
    ):
        raise ValueError("Model tokenizer and scoring tokenizer content differ")


def training_settings(config):
    """Parameters that must be shared by the paired E1–E3 arms."""
    actor_cfg = config.actor_rollout_ref
    teacher_cfg = getattr(config, "reward_model", None) or {}
    groups = {
        "data": (
            config.data,
            (
                "shuffle",
                "seed",
                "train_prompt_offset",
                "train_max_samples",
                "prompt_key",
                "max_prompt_length",
                "max_response_length",
                "truncation",
                "filter_overlong_prompts",
                "apply_chat_template_kwargs",
                "sampler",
                "tool_config_path",
            ),
        ),
        "actor": (
            actor_cfg.actor,
            (
                "strategy",
                "ppo_epochs",
                "ppo_mini_batch_size",
                "ppo_micro_batch_size_per_gpu",
                "clip_ratio",
                "clip_ratio_low",
                "clip_ratio_high",
                "clip_ratio_c",
                "entropy_coeff",
                "kl_loss_coef",
                "kl_loss_type",
                "use_kl_loss",
                "adaptive_kl_loss_coef",
                "adaptive_kl_loss_eps",
                "adaptive_kl_loss_min_coef",
                "adaptive_kl_loss_max_coef",
                "adaptive_kl_loss_reward_key",
                "grad_clip",
                "use_dynamic_bsz",
                "ppo_max_token_len_per_gpu",
                "fsdp_config",
            ),
        ),
        "ref": (getattr(actor_cfg, "ref", None) or {}, ("fsdp_config",)),
        "optimizer": (
            actor_cfg.actor.optim,
            (
                "optimizer",
                "lr",
                "betas",
                "weight_decay",
                "lr_scheduler_type",
                "lr_warmup_steps",
                "lr_warmup_steps_ratio",
                "override_optimizer_config",
            ),
        ),
        # vLLM consumes matching SamplingParams from arbitrary rollout keys.
        # Seed is validated separately by the paired seed budget.
        "rollout": (actor_cfg.rollout, tuple(key for key in actor_cfg.rollout if key not in ("seed", "reward_mode"))),
        "kl": (getattr(config, "algorithm", {}), ("use_kl_in_reward", "kl_penalty", "kl_ctrl")),
        "trainer": (
            config.trainer,
            ("total_epochs", "n_gpus_per_node", "balance_batch", "save_freq", "test_freq", "val_before_train"),
        ),
        "teacher": (teacher_cfg.get("model") or {}, ("dtype", "fsdp_config")),
        "teacher_worker": (teacher_cfg, ("strategy",)),
    }
    from omegaconf import OmegaConf

    return OmegaConf.to_container(
        OmegaConf.create({group: {name: obj.get(name) for name in names} for group, (obj, names) in groups.items()}),
        resolve=True,
    )


def training_domain_sha256(dataset, sampler, prompt_batch_size):
    """Hash the first epoch's actual ordered, drop-last rows without advancing the live sampler."""
    if prompt_batch_size < 1 or len(sampler) < prompt_batch_size:
        raise ValueError("The approved training domain must contain a complete prompt batch")
    probe = copy(sampler)
    generator = getattr(sampler, "generator", None)
    if generator is not None:
        probe.generator = generator.clone_state()
    rows = len(sampler) // prompt_batch_size * prompt_batch_size
    digest = hashlib.sha256()
    for index in islice(probe, rows):
        row = dataset[index]
        record = {
            "index": int(index),
            "messages": row["raw_prompt"],
            "source": row.get("data_source"),
            "rollout_ids": row["raw_prompt_ids"],
            "input_ids": row["input_ids"].tolist(),
            "attention_mask": row["attention_mask"].tolist(),
        }
        digest.update((_hash_json(record) + "\n").encode("ascii"))
    return digest.hexdigest()


def _pilot_record(stream, kind):
    line = stream.readline()
    record = json.loads(line) if line else {}
    if not isinstance(record, dict) or record.get("kind") != kind:
        raise ValueError(f"Fixed-domain Pilot expected an ordered {kind} record")
    return record


def _finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def _pilot_coverage(path, arm, approval):
    """Recount the approved arm directly from original rollout and candidate records."""
    scopes = {"E1": ("1", ("1",)), "E2": ("2", ("2",)), "E3": ("joint", ("1", "2"))}
    scope, required_pairs = scopes[arm]
    prompts = Counter()
    sample_indices = set()
    responses = []
    with path.open(encoding="utf-8") as stream:
        run = _pilot_record(stream, "run")
        settings = (
            "contract",
            "tokenizer_audit_sha256",
            "max_input_tokens",
            "teacher_micro_batch_size",
            "source_sha256",
            "pilot_dataset_sha256",
        )
        if (
            any(run.get(key) != approval[key] for key in settings)
            or type(run.get("seed")) is not int
            or not run.get("pilot_dataset_sha256")
        ):
            raise ValueError("Fixed-domain Pilot identity differs from the approved configuration")
        pilot = approval.get("pilot_run") or {}
        artifacts = approval["artifacts"]
        receipts = run.get("load_receipts")
        rank_counts = pilot.get("rank_counts")
        if (
            run["seed"] != pilot.get("seed")
            or not isinstance(run.get("generation_settings"), dict)
            or run["generation_settings"].get("n") != 1
            or run["generation_settings"] != pilot["generation_settings"]
            or not isinstance(receipts, dict)
            or receipts.keys() != artifacts.keys()
            or not isinstance(rank_counts, dict) or rank_counts.keys() != artifacts.keys()
        ):
            raise ValueError("Fixed-domain Pilot runtime evidence differs from the approved run")
        for name, expected in artifacts.items():
            verify_load_receipts(receipts[name], expected, rank_counts[name])
        eos = run.get("eos_token_ids")
        if (
            not isinstance(eos, list) or not eos or any(type(token) is not int or token < 0 for token in eos)
            or eos != pilot.get("eos_token_ids")
        ):
            raise ValueError("Fixed-domain Pilot lacks valid rollout EOS IDs")
        eos = set(eos)
        for b in range(200):
            row = _pilot_record(stream, "student_response")
            sequence = row["response_ids"]
            topk = row["student_top_k_ids"]
            logps = row["student_top_k_log_probs"]
            sample = row.get("sample_index")
            generated = row.get("generated_token_ids")
            if (
                not isinstance(generated, list)
                or row.get("generated_token_count") != len(generated)
                or any(type(token) is not int or token < 0 for token in generated)
            ):
                raise ValueError(f"Invalid original Pilot generation at row {b}")
            valid_length = next((i + 1 for i, token in enumerate(generated) if token in eos), len(generated))
            if (
                row.get("batch_row") != b
                or not sequence
                or sequence != generated[:valid_length]
                or not all(type(token) is int and token >= 0 for token in sequence)
                or len(sequence) != len(topk)
                or len(topk) != len(logps)
                or type(sample) is not int
                or not 0 <= sample < 200
                or sample in sample_indices
                or type(row.get("request_seed")) is not int
                or row["request_seed"] != (pilot["seed"] + sample) % (2**31)
                or row.get("prompt") != stable_prompt_key(row["data_source"], row["messages"])
            ):
                raise ValueError(f"Invalid or duplicate fixed-domain Pilot response at row {b}")
            for ids, values in zip(topk, logps, strict=True):
                if (
                    len(ids) != TOP_K
                    or len(set(ids)) != TOP_K
                    or len(values) != TOP_K
                    or not all(type(token) is int and token >= 0 for token in ids)
                    or not all(_finite_number(value) for value in values)
                ):
                    raise ValueError(f"Invalid original Top-{TOP_K} at Pilot response {b}")
            prompts[row["prompt"]] += 1
            sample_indices.add(sample)
            responses.append((row["prompt"], topk, logps))
        if len(prompts) != 50 or any(count != 4 for count in prompts.values()):
            raise ValueError("Fixed-domain Pilot must contain 50 prompts with four original responses each")

        observed_states = 0
        for b, (prompt, topk, logps) in enumerate(responses):
            for t, (ids, values) in enumerate(zip(topk, logps, strict=True)):
                observed_states += 1
                max_logp = max(values)
                weights = [exp(value - max_logp) for value in values]
                total_weight = sum(weights)
                prefixes = {}
                seen_teacher_ids = {pair: set() for pair in required_pairs}
                for j, (token, logp) in enumerate(zip(ids, values, strict=True)):
                    row = _pilot_record(stream, "candidate")
                    coordinate = [b, t, j, token]
                    if (
                        row.get("coordinate") != coordinate
                        or row.get("prompt") != prompt
                        or row.get("student_log_prob") != logp
                        or not _finite_number(row.get("q"))
                        or not isclose(row["q"], weights[j] / total_weight, rel_tol=2e-6, abs_tol=2**-149)
                    ):
                        raise ValueError(f"Missing, duplicate or reordered Pilot candidate at {coordinate}")
                    for pair in required_pairs:
                        score = row.get("pairs", {}).get(pair) or {}
                        teacher_id, prefix = score.get("teacher_id"), score.get("prefix_hash")
                        if (
                            score.get("supported") is not True
                            or type(teacher_id) is not int
                            or teacher_id < 0
                            or teacher_id in seen_teacher_ids[pair]
                            or not isinstance(prefix, str)
                            or not prefix
                            or prefixes.setdefault(pair, prefix) != prefix
                            or any(score.get(key) is not None for key in ("failure", "pre_failure", "post_failure"))
                            or not all(_finite_number(score.get(key)) for key in ("pre", "post", "shift"))
                            or score["shift"] != c_float(score["post"] - score["pre"]).value
                        ):
                            raise ValueError(f"Incomplete Pilot score for Pair {pair} at {coordinate}")
                        seen_teacher_ids[pair].add(teacher_id)

        coverage = _pilot_record(stream, "summary")["summary"]["coverage"][scope]
        terminal = _pilot_record(stream, "terminal")
        expected = {
            "planned_prompts": 50,
            "complete_prompts": 50,
            "planned_responses": 200,
            "complete_responses": 200,
            "observed_states": observed_states,
            "complete_states": observed_states,
            "expected_candidates": observed_states * TOP_K,
            "complete_candidates": observed_states * TOP_K,
        }
        if (
            any(coverage.get(key) != value for key, value in expected.items())
            or terminal.get("status") != "complete"
            or stream.readline()
        ):
            raise ValueError("Fixed-domain Pilot summary or terminal disagrees with original records")
    return coverage


def verify_operational_evidence(kind, result, record, arm):
    measured = result.get("measurements")
    if (
        result.get("arm") != arm
        or result.get("source_sha256") != record["source_sha256"]
        or result.get("training_settings") != record["training_settings"]
        or result.get("pilot_run") != record["pilot_run"]
        or not isinstance(measured, dict)
    ):
        raise ValueError(f"Acceptance evidence is not bound to the approved run: {kind}")
    if kind == "resources":
        peak, limit = measured.get("peak_gpu_bytes"), measured.get("gpu_budget_bytes")
        if type(peak) is int and type(limit) is int and 0 < peak <= limit:
            return
    else:
        from .direct_opd_pilot import TRAINING_PAIRS

        if set(measured) == {f"pair_{pair}_{side}" for pair in TRAINING_PAIRS[arm] for side in ("pre", "post")}:
            if all(
                isinstance(side, dict)
                and type(side.get("compared_candidates")) is int and side["compared_candidates"] > 0
                and _finite_number(side.get("max_abs_error")) and _finite_number(side.get("atol"))
                and 0 <= side["max_abs_error"] <= side["atol"]
                for side in measured.values()
            ):
                return
    raise ValueError(f"Acceptance measurements failed: {kind}")


def verify_training_admission(config, arm, *, training_seed, training_steps, dataset, resolved_settings=None):
    declaration = config.get("admission")
    if not isinstance(declaration, dict) or not declaration.get("manifest") or not declaration.get("sha256"):
        raise ValueError("Formal training requires a pinned approved fixed-domain acceptance manifest")
    path = Path(declaration["manifest"])
    record = _json_with_hash(path, declaration["sha256"])
    if (
        record.get("schema") != 4
        or record.get("arm") != arm
        or record.get("approved") is not True
        or record.get("contract") != CONTRACT
        or record.get("tokenizer_audit_sha256") != (config.get("tokenizer_audit") or {}).get("sha256")
        or record.get("top_k") != TOP_K
        or not record.get("pilot_dataset_sha256")
        or not record.get("training_domain_sha256")
        or not isinstance(record.get("training_settings"), dict)
        or not isinstance(record.get("pilot_run"), dict)
        or record["pilot_run"].get("seed") != config.get("pilot_seed")
        or not isinstance(record.get("evaluation_manifest_sha256"), str)
        or len(record["evaluation_manifest_sha256"]) != 64
        or any(char not in "0123456789abcdef" for char in record["evaluation_manifest_sha256"])
        or (resolved_settings is not None and resolved_settings != record["training_settings"])
        or record.get("max_input_tokens") != config["max_input_tokens"]
        or record.get("teacher_micro_batch_size") != config["teacher_micro_batch_size"]
    ):
        raise ValueError("Acceptance manifest does not approve the arm or Student-Vocabulary scoring configuration")

    sources = [Path(value).resolve() for value in dataset]
    registered = Path(config["dataset"]).resolve()
    if sources != [registered] or record["dataset_sha256"] != _sha256_file(registered):
        raise ValueError("Training dataset does not match the accepted content")
    budget = record["budget"]
    seeds = budget.get("training_seeds", [])
    max_tokens = budget.get("max_effective_student_tokens")
    if (
        type(training_steps) is not int
        or training_steps < 1
        or budget.get("training_steps") != training_steps
        or type(training_seed) is not int
        or training_seed not in seeds
        or len(set(seeds)) < 3
        or any(type(seed) is not int for seed in seeds)
        or type(max_tokens) is not int
        or max_tokens < 1
        or budget.get("prompts_per_step") != config["prompts"]
        or budget.get("responses") != config["responses"]
    ):
        raise ValueError("Training budget or paired seeds do not match the acceptance manifest")

    evidence = record["evidence"]
    domain = record["fixed_domain"]
    domain_path = path.parent / domain["path"]
    if _sha256_file(domain_path) != domain["sha256"]:
        raise ValueError("Fixed-domain rollout content differs from the acceptance manifest")
    coverage = _pilot_coverage(domain_path, arm, record)
    for key in ("fixed_domain_coverage", "numerical_parity", "resources", "pairing"):
        entry = evidence[key]
        result = _json_with_hash(path.parent / entry["path"], entry["sha256"])
        if result.get("passed") is not True or result.get("fixed_domain_sha256") != domain["sha256"]:
            raise ValueError(f"Acceptance evidence failed: {key}")
        if key == "pairing" and any(
            result.get(name) != record[name]
            for name in (
                "dataset_sha256", "training_domain_sha256", "budget", "training_settings", "evaluation_manifest_sha256",
            )
        ):
            raise ValueError("Pairing evidence differs from the approved shared training domain or settings")
        if key in ("numerical_parity", "resources"):
            verify_operational_evidence(key, result, record, arm)
        if key == "fixed_domain_coverage" and (
            result.get("arm") != arm
            or result.get("contract") != CONTRACT
            or result.get("tokenizer_audit_sha256") != record["tokenizer_audit_sha256"]
            or type(result.get("expected_candidates")) is not int
            or result["expected_candidates"] != coverage["expected_candidates"]
            or result.get("complete_candidates") != result["expected_candidates"]
        ):
            raise ValueError("Fixed-domain evidence lacks complete coverage for this arm")

    if not record["training_settings"]:
        raise ValueError("Register the shared resolved training settings")
    actual = model_identities(config["student"], config.get("registered_pairs", config["pairs"]))
    if record["artifacts"] != actual:
        raise ValueError("Model or tokenizer content differs from the acceptance manifest")
    if record["source_sha256"] != source_identity():
        raise ValueError("Training code differs from the acceptance manifest")
    return {
        "manifest_sha256": declaration["sha256"],
        "tokenizer_audit_sha256": record["tokenizer_audit_sha256"],
        "dataset_sha256": record["dataset_sha256"],
        "max_effective_student_tokens": max_tokens,
        "source_sha256": record["source_sha256"],
        "training_seed": training_seed,
        "student_identity": actual["student"],
        "model_identities": actual,
        "training_domain_sha256": record["training_domain_sha256"],
    }


def launcher_admission(config, arm):
    return verify_training_admission(
        config,
        arm,
        training_seed=int(os.environ["TRAINING_SEED"]),
        training_steps=int(os.environ["TOTAL_TRAINING_STEPS"]),
        dataset=[config["dataset"]],
    )
