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

"""Map Student candidates onto a verified single-token Teacher vocabulary."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

CONTRACT = "student-vocabulary-v1"
TOP_K = 16

_THINK_PIECES = {"THINK_START": "<think>", "THINK_END": "</think>"}
_TURN_ROLES = {"EOT": "eot_token", "END_OF_TURN": "end_of_turn_token", "MESSAGE_END": "message_end_token"}
_TURN_ALIASES = {
    "EOT": {"<|eot|>", "<|eot_id|>"},
    "END_OF_TURN": {"<end_of_turn>", "<|end_of_turn|>"},
    "MESSAGE_END": {"<|message_end|>"},
}
_TERMINATORS = {"EOS", *_TURN_ROLES}


class MappingFailure(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _token_content(value):
    return value.get("content") if isinstance(value, dict) else value


def _ids(config, name):
    value = config.get(name)
    if value is None:
        return set()
    values = value if isinstance(value, list) else [value]
    if any(type(token_id) is not int or token_id < 0 for token_id in values):
        raise ValueError(f"Invalid tokenizer artifact role: {name}")
    return set(values)


@dataclass(frozen=True)
class Vocabulary:
    pieces: dict[int, str]
    ordinary: dict[int, str]
    controls: dict[int, str]
    semantics: dict
    padding: frozenset[int]

    @classmethod
    def from_artifacts(cls, backend, *, meta, model, generation, bindings):
        bpe = backend["model"]
        if bpe.get("type") != "BPE" or not isinstance(bpe.get("vocab"), dict):
            raise ValueError("Student-Vocabulary Direct-OPD requires a BPE tokenizer")

        ordinary = {index: piece for piece, index in bpe["vocab"].items()}
        added_rows = backend.get("added_tokens", [])
        added = {row["id"]: row["content"] for row in added_rows}
        if (
            len(ordinary) != len(bpe["vocab"])
            or len(added) != len(added_rows)
            or any(index in ordinary and ordinary[index] != piece for index, piece in added.items())
        ):
            raise ValueError("Tokenizer artifacts assign multiple pieces to one ID")
        pieces = ordinary | added
        if any(type(index) is not int or not 0 <= index < model["vocab_size"] for index in pieces):
            raise ValueError("Tokenizer ID falls outside the configured model vocabulary")
        by_piece = {piece: index for index, piece in pieces.items()}
        if len(by_piece) != len(pieces):
            raise ValueError("Tokenizer artifacts assign multiple IDs to one piece")
        ordinary = {index: piece for index, piece in ordinary.items() if index not in added}

        roles = {}
        for event, name in {"EOS": "eos_token", "BOS": "bos_token", "PAD": "pad_token", **_TURN_ROLES}.items():
            piece = _token_content(meta.get(name))
            declared = by_piece.get(piece)
            effective = _ids(generation, f"{name}_id") or _ids(model, f"{name}_id")
            if piece is not None and (declared is None or (effective and declared not in effective)):
                raise ValueError(f"Conflicting tokenizer artifact role: {name}")
            if declared is None and len(effective) == 1:
                declared = next(iter(effective))
            roles[event] = declared
        padding = frozenset({roles["PAD"]} - {None})
        known_eos = {roles["EOS"]} | _ids(generation, "eos_token_id") | _ids(model, "eos_token_id")

        controls = {}
        for binding in bindings:
            event, index, piece = binding["event"], binding["token_id"], binding["piece"]
            if (
                type(index) is not int
                or added.get(index) != piece
                or not isinstance(piece, str)
                or not isinstance(binding.get("evidence"), str)
                or not binding["evidence"].strip()
                or index in controls
                or event in controls.values()
            ):
                raise ValueError("Invalid tokenizer control binding")
            if event in _TURN_ROLES:
                declared = roles[event]
                elsewhere = {roles[name] for name in _TURN_ROLES if name != event}
                aliases = {name for name, names in _TURN_ALIASES.items() if piece.lower() in names}
                if (
                    index in known_eos | padding | {roles["BOS"]} | elsewhere
                    or (declared is None and event not in aliases)
                    or (declared is not None and declared != index)
                    or aliases - {event}
                ):
                    raise ValueError(f"Invalid turn terminator control binding: {event}")
            elif event in _THINK_PIECES:
                if piece != _THINK_PIECES[event] or index in known_eos | padding | set(roles.values()):
                    raise ValueError(f"Invalid tokenizer control binding: {event}")
            elif event not in roles or roles[event] != index:
                raise ValueError(f"Invalid tokenizer control binding: {event}")
            controls[index] = event

        semantics = {
            "decoder": backend.get("decoder"),
            "type": bpe["type"],
            "continuing_subword_prefix": bpe.get("continuing_subword_prefix") or "",
            "end_of_word_suffix": bpe.get("end_of_word_suffix") or "",
            "byte_fallback": bpe.get("byte_fallback", False),
        }
        return cls(pieces, ordinary, controls, semantics, padding)

    def event(self, index):
        return self.controls.get(index)


@dataclass(frozen=True)
class TokenMapping:
    student: Vocabulary
    ordinary_ids: frozenset[int]
    control_ids: dict[int, int]

    @classmethod
    def build(cls, student, teacher):
        ordinary_ids = frozenset()
        if student.semantics == teacher.semantics:
            ordinary_ids = frozenset(
                index for index, piece in student.ordinary.items() if teacher.ordinary.get(index) == piece
            )
        teacher_events = {event: index for index, event in teacher.controls.items()}
        transferable = _TERMINATORS | _THINK_PIECES.keys()
        control_ids = {
            index: teacher_events[event]
            for index, event in student.controls.items()
            if index not in student.padding and event in transferable and event in teacher_events
        }
        return cls(student, ordinary_ids - student.padding, control_ids)

    def map_token(self, index):
        if index in self.student.padding:
            raise MappingFailure("PAD_CANDIDATE")
        if index in self.ordinary_ids:
            return index
        if index in self.control_ids:
            return self.control_ids[index]
        if index in self.student.ordinary:
            raise MappingFailure("ORDINARY_IDENTITY_UNVERIFIED")
        if index in self.student.pieces:
            raise MappingFailure("UNMAPPED_CONTROL")
        raise MappingFailure("UNKNOWN_STUDENT_ID")

    def audit(self):
        unsupported = {}
        for index in self.student.pieces.keys() - self.ordinary_ids - self.control_ids.keys():
            try:
                self.map_token(index)
            except MappingFailure as exc:
                unsupported[str(index)] = exc.code
        return {
            "ordinary_identity_count": len(self.ordinary_ids),
            "ordinary_identity_sha256": _digest(sorted(self.ordinary_ids)),
            "control_mapping": {str(index): target for index, target in self.control_ids.items()},
            "unsupported": unsupported,
        }


@dataclass(frozen=True)
class TeacherPrefix:
    ids: tuple[int, ...]
    think_started: bool

    def digest(self):
        return _digest(self.ids)


@dataclass(frozen=True)
class TeacherContextAdapter:
    mapping: TokenMapping
    tokenizer: object

    def prompt(self, messages):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tuple(self.tokenizer.encode(text, add_special_tokens=False))
        if not ids:
            raise MappingFailure("EMPTY_TEACHER_PREFIX")
        return TeacherPrefix(ids, text.rstrip().endswith(_THINK_PIECES["THINK_START"]))

    def candidate(self, context, index):
        if self.mapping.student.event(index) == "THINK_START" and context.think_started:
            raise MappingFailure("DUPLICATE_THINK_START")
        return self.mapping.map_token(index)

    def append_history(self, context, index):
        event = self.mapping.student.event(index)
        if event in _TERMINATORS:
            raise MappingFailure("TERMINATOR_IN_HISTORY")
        teacher_index = self.candidate(context, index)
        return TeacherPrefix((*context.ids, teacher_index), context.think_started or event == "THINK_START")


def _artifacts(section, bindings):
    tokenizer, model = Path(section["tokenizer"]), Path(section["model"])

    def read(path, optional=False):
        if optional and not path.is_file():
            return {}
        return json.loads(path.read_bytes())

    meta = read(tokenizer / "tokenizer_config.json")
    for name, value in read(tokenizer / "special_tokens_map.json", optional=True).items():
        previous = meta.get(name)
        if name.endswith("_token") and previous is not None and _token_content(previous) != _token_content(value):
            raise ValueError(f"Conflicting tokenizer artifact role: {name}")
        if previous is None:
            meta[name] = value
    return Vocabulary.from_artifacts(
        read(tokenizer / "tokenizer.json"),
        meta=meta,
        model=read(model / "config.json"),
        generation=read(model / "generation_config.json", optional=True),
        bindings=bindings,
    )


def load_adapters(config, *, live_student=None):
    from transformers import AutoTokenizer

    from .direct_opd_admission import verify_tokenizer_binding

    def load(section, bindings):
        verify_tokenizer_binding(section)
        vocabulary = _artifacts(section, bindings)
        tokenizer = AutoTokenizer.from_pretrained(section["tokenizer"], local_files_only=True, trust_remote_code=False)
        expected_vocab = {piece: index for index, piece in vocabulary.pieces.items()}
        if not tokenizer.is_fast or tokenizer.get_vocab() != expected_vocab:
            raise ValueError("Runtime tokenizer vocabulary differs from the registered artifacts")
        return vocabulary, tokenizer

    def fingerprint(tokenizer):
        return (
            json.loads(tokenizer.backend_tokenizer.to_str()),
            tokenizer.chat_template,
            tokenizer.special_tokens_map,
        )

    student, student_tokenizer = load(config["student"], config["student"]["controls"])
    if live_student is not None and (
        not live_student.is_fast or fingerprint(live_student) != fingerprint(student_tokenizer)
    ):
        raise ValueError("Live Student tokenizer differs from the registered artifacts")

    adapters = {}
    for pair, section in config["pairs"].items():
        pre, pre_tokenizer = load(section["pre"], section["controls"])
        post, post_tokenizer = load(section["post"], section["controls"])
        if pre != post or fingerprint(pre_tokenizer) != fingerprint(post_tokenizer):
            raise ValueError(f"Pair {pair} Pre/Post tokenizer, template or control semantics differ")
        if not pre_tokenizer.chat_template:
            raise ValueError(f"Pair {pair} requires a native Teacher chat template")
        adapters[int(pair)] = TeacherContextAdapter(TokenMapping.build(student, pre), pre_tokenizer)
    return adapters
