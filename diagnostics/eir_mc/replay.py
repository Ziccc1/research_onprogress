"""Render exactly once. Transfer byte-level BPE pieces, never candidate ranks."""

import json
from collections import Counter
from pathlib import Path

from .common import (
    MC,
    ROLES,
    ROOT,
    TokenMapping,
    Vocabulary,
    digest,
    module,
    read,
    require,
    seed,
)
from .selection import budget, candidates


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def render(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = encode(tok, text)
    require(
        text.endswith(("<|im_start|>assistant\n", "<|im_start|>assistant\n<think>\n")),
        "unexpected S17 assistant boundary",
    )
    require(ids and decode(tok, ids) == text, "S17 prompt roundtrip")
    return text, ids


def vocabulary(path, tok):
    backend = read(Path(path) / "tokenizer.json")
    model = read(Path(path) / "config.json")
    declared = Vocabulary.from_artifacts(backend, meta={}, model=model, generation={}, bindings=[])
    runtime = json.loads(tok.backend_tokenizer.to_str())
    v = Vocabulary.from_artifacts(runtime, meta={}, model=model, generation={}, bindings=[])
    require(
        all(v.pieces.get(i) == s for i, s in declared.pieces.items()) and v.ordinary == declared.ordinary,
        "runtime remapped BPE pieces",
    )
    require(tok.is_fast and tok.get_vocab() == {s: i for i, s in v.pieces.items()}, "tokenizer vocabulary mismatch")
    require(v.semantics["decoder"]["type"] == "ByteLevel", "requires byte-level BPE")
    return v


def mappings(paths, toks):
    student = vocabulary(paths["S17"], toks["S17"])
    ordinary = set(student.ordinary) - set(toks["S17"].all_special_ids) - student.padding
    maps = {}
    for name in ROLES:
        v = student if name == "S17" else vocabulary(paths[name], toks[name])
        identity = TokenMapping.build(student, v).ordinary_ids
        lookup = {piece: i for i, piece in v.ordinary.items()}
        excluded = set(toks[name].all_special_ids) | v.padding
        require(v.semantics == student.semantics, "incompatible BPE semantics")
        # A permutation is safe only if the literal byte-piece is identical.
        mapping = {i: i if i in identity else lookup.get(student.ordinary[i]) for i in ordinary}
        maps[name] = {i: j for i, j in mapping.items() if j is not None and j not in excluded}
    return ordinary, maps


def prepare(item, rollout, stats, toks, ordinary, maps, c):
    text, student = render(toks["S17"], item["prompt"])
    require(student == item["ids"] and len(stats) == len(rollout), "rollout/state alignment")
    seqs = {m: encode(toks[m], text) for m in ROLES}
    lengths = {m: len(s) for m, s in seqs.items()}
    counts = Counter(response=len(rollout))
    if any(decode(toks[m], s) != text for m, s in seqs.items()):
        counts["prompt_mismatch"] = len(rollout)
        return [], {}, counts
    states = []
    for pos, (sample, row) in enumerate(zip(rollout, stats)):
        require(row["index"] == len(student) + pos - 1, "off-by-one predictor")
        pair, reason = candidates(row["top"], ordinary)
        # Deduct any additional pieces used for mapped history (e.g., </think>).
        overhead = {m: len(seqs[m]) - pos for m in MC}
        remaining = budget(pos, overhead, c["limits"], c["response"])
        remaining = min(remaining, *(c["response"] + 2048 - len(seqs[m]) - 1 for m in MC))
        remaining = min(remaining, *(c["response"] - (len(seqs[m]) - lengths[m]) - 1 for m in MC))
        if sample not in ordinary:
            counts["special_position"] += 1
        else:
            counts["valid"] += 1
            if reason:
                counts[reason] += 1
            elif remaining <= 0 or any(len(s) > c["limits"][m] for m, s in seqs.items()):
                counts["context"] += 1
            elif any(i not in maps[m] for i, _ in pair for m in ROLES):
                counts["action_mapping"] += 1
            elif (
                any("\ufffd" in decode(toks["S17"], [i]) for i, _ in pair)
                or "\ufffd" in decode(toks["S17"], rollout[max(0, pos - 3) : pos])[-1:]
            ):
                counts["partial_utf8"] += 1
            else:
                (i, p1), (j, p2) = pair
                if remaining != c["response"] - pos - 1:
                    counts["reduced_budget"] += 1
                states.append(
                    {
                        "id": item["id"],
                        "pos": pos,
                        "p1": p1,
                        "p2": p2,
                        "entropy": row["entropy"],
                        "new": remaining,
                        "ij": [i, j],
                        "indices": {m: len(s) - 1 for m, s in seqs.items()},
                        "actions": {m: [maps[m][i], maps[m][j]] for m in ROLES},
                    }
                )
        if sample not in ordinary:
            # An emitted end-of-thinking marker can have multiple target pieces.
            piece = decode(toks["S17"], [sample])
            if piece != "</think>":
                counts["unsupported_history"] += len(rollout) - pos - 1
                break
            chunks = {m: encode(tok, piece) for m, tok in toks.items()}
            if chunks["S17"] != [sample] or any(decode(toks[m], v) != piece for m, v in chunks.items()):
                counts["control_mapping"] += len(rollout) - pos - 1
                break
            for m, s in seqs.items():
                s.extend(chunks[m])
        elif any(sample not in maps[m] for m in ROLES):
            counts["history_mapping"] += len(rollout) - pos - 1
            break
        else:
            for m, s in seqs.items():
                s.append(maps[m][sample])
    return states, {"seqs": seqs, "lengths": lengths}, counts


def lock_point(p, data, toks, item, rollout):
    """Replay the exact predictor input used for scoring and check both concatenations."""
    pos = p["pos"]
    expected = item["ids"] + rollout[:pos]
    source = toks["S17"]
    text = decode(source, expected)
    require(
        expected == data["seqs"]["S17"][: len(expected)] and p["pos"] == len(expected) - len(item["ids"]),
        "invalid source position",
    )
    require("\ufffd" not in text, "invalid prefix bytes")
    actions = p["ij"][:: 1 if p["a_rank"] == 1 else -1]
    replay = {}
    for m, tok in toks.items():
        ids = data["seqs"][m][: p["indices"][m] + 1]
        offset = data["lengths"][m]
        ab = p["actions"][m][:: 1 if p["a_rank"] == 1 else -1]
        require(
            len(ids) == p["indices"][m] + 1
            and (m != "S17" or ids == expected)
            and decode(tok, ids) == text
            and decode(tok, ids[:offset]) == decode(source, item["ids"]),
            "prefix drift",
        )
        for v, w in zip(actions, ab):
            delta = decode(source, [v])
            require(delta and decode(tok, [w]) == delta and decode(tok, ids + [w]) == text + delta, "action drift")
        replay[m] = {"ids": ids, "offset": offset, "A": ab[0], "B": ab[1]}
    return dict(p, replay=replay, prefix_hash=digest(text), truth=item["truth"])


def dataset(c, tok):
    import pyarrow.parquet as pq

    prep = module("skywork", ROOT / "scripts/prepare_skywork_math.py")

    def qid(row):
        prompt = row["prompt"]
        require(len(prompt) == 1 and prompt[0]["role"] == "user", "unsupported dataset prompt")
        question = prompt[0]["content"].strip().removeprefix(prep.PROMPT_PREFIX).removesuffix(prep.PROMPT_SUFFIX)
        question = question.removesuffix(r" Please reason step by step, and put your final answer within \boxed{}.")
        require(question.strip(), "empty question")
        return digest("".join(question.split()))

    held = {qid(r) for path in c["held"] for r in pq.read_table(path, columns=["prompt"]).to_pylist()}
    seen = set()
    rows = []
    counts = Counter()
    for batch in pq.ParquetFile(c["train"]).iter_batches(columns=["prompt", "reward_model", "data_source"]):
        for row in batch.to_pylist():
            k = qid(row)
            if k in held:
                counts["heldout"] += 1
                continue
            if k in seen:
                counts["duplicate"] += 1
                continue
            seen.add(k)
            gt = row["reward_model"]["ground_truth"]
            require(
                row["data_source"] == "math_dapo" and isinstance(gt, str) and gt.strip(),
                "expected converted math_dapo",
            )
            rows.append({"id": k, "truth": gt, "prompt": row["prompt"]})
    result = {}
    for row in sorted(rows, key=lambda x: seed(c["seed"], "question", x["id"])):
        _, ids = render(tok, row["prompt"])
        if len(ids) > 1024:
            counts["overlong"] += 1
            continue
        result[row["id"]] = dict(row, ids=ids)
        if len(result) >= c["pool_max"]:
            break
    require(result, "no eligible training questions")
    return result, dict(counts)
