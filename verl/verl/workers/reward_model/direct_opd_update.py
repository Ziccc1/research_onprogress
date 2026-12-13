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


"""跨 Teacher 评分清单、全局更新门槛和本地检查点清单。"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from functools import cached_property
from math import isfinite
from pathlib import Path
from time import monotonic

import torch
from torch import Tensor

from .direct_opd_scoring import CandidateKey


@dataclass(frozen=True)
class ScoreSlot:
    pair: int
    side: str
    key: CandidateKey
    teacher_revision: str
    context_hash: str
    teacher_token_id: int


@dataclass(frozen=True)
class ScoreShard:
    update_id: str
    digest: str
    worker: str
    # 每个条目对应一个唯一且按原坐标有序的必要评分。
    scores: tuple[tuple[ScoreSlot, float | None, str | None], ...]


@dataclass(frozen=True)
class Vote:
    update_id: str
    digest: str
    rank: str
    commit: bool


@dataclass(frozen=True)
class ApplyReceipt:
    update_id: str
    digest: str
    rank: str


class UpdateRejected(RuntimeError):
    pass


class RecoveryRequired(RuntimeError):
    pass


def _hash_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


DIRECT_OPD_LOSS_MASK = "direct_opd_loss_mask"
SCORED_PAYLOAD_FIELDS = (
    "input_ids",
    "responses",
    "attention_mask",
    "position_ids",
    "response_mask",
    "student_top_k_ids",
    "old_log_probs",
    "student_top_k_log_probs",
    "rm_scores",
)


def dense_payload_digest(batch, fields=(*SCORED_PAYLOAD_FIELDS, "advantages", "ref_log_prob")):
    digest = hashlib.sha256()
    for name in fields:
        tensor = batch[name].detach().cpu().contiguous()
        digest.update(json.dumps((name, str(tensor.dtype), list(tensor.shape))).encode())
        digest.update(memoryview(tensor.view(torch.uint8).numpy()))
    return digest.hexdigest()


def scored_payload_digest(batch, *extra_fields):
    fields = (*SCORED_PAYLOAD_FIELDS, *extra_fields)
    if DIRECT_OPD_LOSS_MASK in batch:
        fields = (*fields, DIRECT_OPD_LOSS_MASK)
    return dense_payload_digest(batch, fields)


def actor_payload_digest(data):
    """Validate the loss inputs before voting or entering the Actor collective."""
    batch, meta = data.batch, data.meta_info
    temperature, kl_coef = (meta[key] for key in ("temperature", "actor_kl_loss_coef"))
    if (
        not all(type(value) in (float, int) and isfinite(value) for value in (temperature, kl_coef))
        or temperature <= 0
        or kl_coef < 0
    ):
        raise ValueError("Invalid Actor temperature or KL coefficient")
    mask = batch["response_mask"].bool()
    if DIRECT_OPD_LOSS_MASK in batch:
        loss_mask = batch[DIRECT_OPD_LOSS_MASK]
        if (
            loss_mask.dtype != torch.bool or loss_mask.shape != mask.shape
            or (loss_mask & ~mask.to(loss_mask.device)).any().item()
        ):
            raise ValueError("Expected a boolean Direct-OPD loss mask over valid response states")
    candidate_shape = batch["student_top_k_ids"].shape
    for name, shape in (
        ("old_log_probs", mask.shape),
        ("ref_log_prob", mask.shape),
        ("student_top_k_log_probs", candidate_shape),
    ):
        value = batch[name]
        if value.shape != shape or not value.isfinite()[mask.to(value.device)].all().item():
            raise ValueError(f"Invalid Actor loss input: {name}")
    return _hash_json((scored_payload_digest(batch, "advantages", "ref_log_prob"), temperature, kl_coef))


@dataclass(frozen=True)
class UpdateManifest:
    update_id: str
    coordinates: tuple[CandidateKey, ...]
    pairs: tuple[int, ...]
    ranks: tuple[str, ...]
    ownership: tuple[tuple[str, tuple[ScoreSlot, ...]], ...]

    def __post_init__(self):
        if not self.update_id:
            raise ValueError("Missing update ID")
        if not self.ranks or not all(self.ranks) or len(set(self.ranks)) != len(self.ranks):
            raise ValueError("Require a unique, nonempty training rank list")
        workers = [worker for worker, _ in self.ownership]
        if not workers or not all(workers) or len(set(workers)) != len(workers):
            raise ValueError("Require a unique, nonempty scorer worker list")
        slots = [slot for _, assigned in self.ownership for slot in assigned]
        coordinate_sides = {(slot.key, slot.pair, slot.side): slot for slot in slots}
        if not slots or len(coordinate_sides) != len(slots):
            raise ValueError("Require unique score slots")
        positions = {key: index for index, key in enumerate(self.coordinates)}
        locations = {(key.batch, key.state, key.rank) for key in self.coordinates}
        if len(locations) != len(self.coordinates) or sorted(locations) != [
            (key.batch, key.state, key.rank) for key in self.coordinates
        ]:
            raise ValueError("Student coordinates must be unique and in original order")
        pairs = set(self.pairs)
        if not pairs or len(pairs) != len(self.pairs) or not pairs <= {1, 2}:
            raise ValueError("Invalid active Teacher Pairs")
        expected = {(key, pair, side) for key in positions for pair in pairs for side in ("pre", "post")}
        if coordinate_sides.keys() != expected:
            raise ValueError("Wrong score slots for the original Student coordinates and required Pairs")
        versions = {}
        contexts = {}
        for slot in slots:
            version_key = (slot.pair, slot.side)
            version = slot.teacher_revision
            context_key = (slot.pair, slot.key.batch, slot.key.state)
            if versions.setdefault(version_key, version) != version:
                raise ValueError("Teacher revision changed within an update")
            if contexts.setdefault(context_key, slot.context_hash) != slot.context_hash:
                raise ValueError("Teacher prefix changed across candidates in the same state")
        for _, assigned in self.ownership:
            order = [(positions[slot.key], slot.pair, slot.side == "post") for slot in assigned]
            if order != sorted(order):
                raise ValueError("Shards must retain original Student order")
        for key in positions:
            for pair in pairs:
                pre = coordinate_sides.get((key, pair, "pre"))
                post = coordinate_sides.get((key, pair, "post"))
                if pre is None or post is None:
                    raise ValueError("Manifest requires both checkpoints for every enabled Pair and coordinate")
                if (
                    not all((pre.teacher_revision, post.teacher_revision, pre.context_hash))
                    or type(pre.teacher_token_id) is not int
                    or pre.teacher_token_id < 0
                    or (pre.context_hash, pre.teacher_token_id) != (post.context_hash, post.teacher_token_id)
                ):
                    raise ValueError("Pre/Post prefix or mapped event differs")

    @cached_property
    def digest(self) -> str:
        return _hash_json(asdict(self))


@dataclass(frozen=True)
class SequenceUpdateManifest:
    update_id: str
    ranks: tuple[str, ...]
    scored_input: str
    pairs: tuple[int, ...]
    # Logical pair sides attest to complete scores, including scores from shared physical routes.
    teacher_receipts: tuple[tuple[str, str], ...]

    def __post_init__(self):
        workers = [worker for worker, _ in self.teacher_receipts]
        expected = [f"direct_opd_pair_{pair}_{side}" for pair in self.pairs for side in ("pre", "post")]
        if (
            not self.update_id or not self.ranks or not all(self.ranks) or len(set(self.ranks)) != len(self.ranks)
            or not self.scored_input or not self.pairs
            or any(type(pair) is not int or pair < 1 for pair in self.pairs)
            or tuple(sorted(set(self.pairs))) != self.pairs
            or workers != expected or not all(digest for _, digest in self.teacher_receipts)
        ):
            raise ValueError("Invalid sequence update manifest")

    @cached_property
    def digest(self):
        return _hash_json(asdict(self))


def validate_shards(manifest, shards) -> None:
    if isinstance(manifest, SequenceUpdateManifest):
        if shards != manifest.teacher_receipts:
            raise UpdateRejected("Missing, duplicated or reordered sequence scoring receipts")
        return
    expected = dict(manifest.ownership)
    seen = set()
    digest = manifest.digest
    for shard in shards:
        if shard.worker in seen or shard.worker not in expected:
            raise UpdateRejected(f"Duplicate or unexpected scorer {shard.worker}")
        if (shard.update_id, shard.digest) != (manifest.update_id, digest):
            raise UpdateRejected(f"Wrong update/manifest from scorer {shard.worker}")
        if tuple(slot for slot, _, _ in shard.scores) != expected[shard.worker]:
            raise UpdateRejected(f"Missing, duplicated or reordered score slots from {shard.worker}")
        for slot, score, failure in shard.scores:
            if failure is not None or score is None or not isfinite(score):
                raise UpdateRejected(f"{shard.worker} rejected {slot}: {failure or 'MISSING_OR_NONFINITE'}")
        seen.add(shard.worker)
    if seen != expected.keys():
        raise UpdateRejected(f"Missing scorer shards: {sorted(expected.keys() - seen)}")


def validate_votes(manifest: UpdateManifest, votes: tuple[Vote, ...]) -> None:
    if len(votes) != len(manifest.ranks) or {vote.rank for vote in votes} != set(manifest.ranks):
        raise UpdateRejected("Missing, duplicate, or unexpected training rank votes")
    digest = manifest.digest
    if any(not v.commit or (v.update_id, v.digest) != (manifest.update_id, digest) for v in votes):
        raise UpdateRejected("Training ranks did not agree on one manifest")


def _validate_apply_receipts(manifest: UpdateManifest, receipts: tuple[ApplyReceipt, ...]) -> None:
    if len(receipts) != len(manifest.ranks) or {result.rank for result in receipts} != set(manifest.ranks):
        raise RecoveryRequired("Missing, duplicate, or unexpected apply acknowledgements")
    digest = manifest.digest
    if any((result.update_id, result.digest) != (manifest.update_id, digest) for result in receipts):
        raise RecoveryRequired("Apply acknowledgement differs from the committed manifest")


def require_collective_finite_gradient(grad_norm: Tensor, *, group) -> None:
    """Every optimizer participant calls this before the same optimizer step."""
    if group is None or not torch.distributed.is_initialized():
        raise RecoveryRequired("An explicit initialized training group is required")
    ready = grad_norm.detach().isfinite().all().to(torch.int32)
    torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN, group=group)
    if not ready.item():
        raise RecoveryRequired("At least one training rank has a non-finite gradient")


class UpdateCoordinator:
    """单次更新状态机。集群传输负责 deadline、中止和进程组隔离。"""

    def __init__(self, manifest: UpdateManifest | SequenceUpdateManifest, timeout: float):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be finite and positive")
        self.manifest = manifest
        self.timeout = timeout
        self.phase = "prepare"

    def execute(self, *, prepare, vote, apply, stop_group):
        if self.phase != "prepare":
            raise RuntimeError("An update coordinator cannot be reused")
        deadline = monotonic() + self.timeout
        try:
            validate_shards(self.manifest, prepare(self.manifest, deadline))
            if monotonic() >= deadline:
                raise TimeoutError("Teacher preparation deadline expired")
            self.phase = "global_validation"
            validate_votes(self.manifest, vote(self.manifest, deadline))
            if monotonic() >= deadline:
                raise TimeoutError("Rank validation deadline expired")
        except Exception as exc:
            self.phase = "abort"
            try:
                stop_group(self.manifest.update_id)
            finally:
                raise UpdateRejected(f"Pre-commit abort for {self.manifest.update_id}: {exc}") from exc

        self.phase = "apply"
        try:
            _validate_apply_receipts(self.manifest, apply(self.manifest, deadline))
            if monotonic() >= deadline:
                raise TimeoutError("Apply deadline expired")
        except Exception as exc:
            self.phase = "recovery"
            try:
                stop_group(self.manifest.update_id)
            finally:
                raise RecoveryRequired(
                    f"Stop all ranks and restore the previous verified checkpoint for {self.manifest.update_id}"
                ) from exc
        self.phase = "committed"


CHECKPOINT_MANIFEST = "committed_manifest.json"


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _shard_path(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or path == (root / CHECKPOINT_MANIFEST).resolve():
        raise ValueError("Invalid checkpoint shard path")
    return path


def publish_checkpoint_manifest(
    root: Path,
    coordinator: UpdateCoordinator,
    committed_step: int,
    expected_files: tuple[str, ...],
    *,
    config_digest: str,
) -> None:
    if coordinator.phase != "committed":
        raise RecoveryRequired("Cannot publish a partial checkpoint")
    _publish_checkpoint(
        root,
        committed_step,
        expected_files,
        config_digest=config_digest,
        update_id=coordinator.manifest.update_id,
        update_digest=coordinator.manifest.digest,
    )


def publish_initial_checkpoint(root: Path, expected_files: tuple[str, ...], *, config_digest: str) -> None:
    _publish_checkpoint(
        root, 0, expected_files, config_digest=config_digest, update_id="initial", update_digest=config_digest
    )


def _publish_checkpoint(root, committed_step, expected_files, *, config_digest, update_id, update_digest):
    if not expected_files or len(set(expected_files)) != len(expected_files) or not config_digest or committed_step < 0:
        raise ValueError("Checkpoint requires expected files, a step and a configuration digest")
    path = root / CHECKPOINT_MANIFEST
    if path.exists():
        raise FileExistsError(path)
    if len(expected_files) > 1 and os.environ.get("OPD_FAST_MANIFEST_HASH", "1") != "0":
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(8, len(expected_files))) as pool:
            hashes = list(pool.map(lambda name: _sha256_file(_shard_path(root, name)), expected_files))
        checksums = dict(zip(expected_files, hashes, strict=True))
    else:
        checksums = {name: _sha256_file(_shard_path(root, name)) for name in expected_files}
    payload = {
        "update_id": update_id,
        "update_digest": update_digest,
        "committed_step": committed_step,
        "config_digest": config_digest,
        "sha256": checksums,
    }
    temporary = path.with_suffix(".pending")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verify_checkpoint_manifest(root: Path, expected_files: tuple[str, ...], *, config_digest: str) -> dict:
    with (root / CHECKPOINT_MANIFEST).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if (
        payload["config_digest"] != config_digest
        or not expected_files
        or not payload["update_id"]
        or not payload["update_digest"]
        or type(payload["committed_step"]) is not int
        or payload["committed_step"] < 0
        or set(payload["sha256"]) != set(expected_files)
    ):
        raise RecoveryRequired("Configuration or expected checkpoint files differ")
    items = list(payload["sha256"].items())

    def _check_shard(item):
        name, expected = item
        try:
            actual = _sha256_file(_shard_path(root, name))
        except FileNotFoundError as exc:
            return f"missing:{name}", exc
        if actual != expected:
            return f"corrupt:{name}", None
        return None, None

    if len(items) > 1 and os.environ.get("OPD_FAST_MANIFEST_HASH", "1") != "0":
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
            results = list(pool.map(_check_shard, items))
    else:
        results = [_check_shard(item) for item in items]
    for err, exc in results:
        if err is not None:
            kind, name = err.split(":", 1)
            if kind == "missing":
                raise RecoveryRequired(f"Missing checkpoint shard: {name}") from exc
            raise RecoveryRequired(f"Corrupt checkpoint shard: {name}")
    return payload
