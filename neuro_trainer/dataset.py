"""Transcript review, dialogue datasets, stream-level splits and manifests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .recordings import RecordingLibrary
from .storage import read_json, sha256_file, write_json
from .protocol import validate_protocol_example


SPEAKER_ROLES = ("unassigned", "neuro", "evil", "vedal", "guest", "viewer", "donation", "music", "game")
CONTEXT_ROLES = {"neuro", "evil", "vedal", "guest", "viewer"}
SPEAKER_NAMES = {
    "unassigned": "Speaker", "neuro": "Neuro", "evil": "Evil Neuro", "vedal": "Vedal",
    "guest": "Guest", "viewer": "USER", "donation": "Donation", "music": "Music", "game": "Game audio",
}
DEFAULT_SYSTEM = (
    "You are an unofficial fan-made AI VTuber. Follow the persona and conversational style demonstrated in training. "
    "Never claim to be the official Neuro-sama."
)


@dataclass
class Segment:
    id: str
    recording_id: str
    index: int
    start: float
    end: float
    text: str
    auto_speaker: str = ""
    speaker: str = "unassigned"
    verified: bool = False
    excluded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Segment":
        return cls(**{key: value for key, value in data.items() if key in cls.__dataclass_fields__})


class TranscriptStore:
    """Raw WhisperX JSON is preserved; corrections live in a separate review file."""

    def __init__(self, library: RecordingLibrary) -> None:
        self.library = library

    def review_path(self, recording_id: str) -> Path:
        return self.library.workspace.root / "transcripts" / f"{recording_id}.review.json"

    @staticmethod
    def _speaker_of(raw: dict[str, Any]) -> str:
        if isinstance(raw.get("speaker"), str):
            return raw["speaker"]
        counts: dict[str, int] = {}
        for word in raw.get("words") or []:
            speaker = word.get("speaker") if isinstance(word, dict) else None
            if isinstance(speaker, str):
                counts[speaker] = counts.get(speaker, 0) + 1
        return max(counts, key=counts.get) if counts else ""

    def load(self, recording_id: str) -> list[Segment]:
        review = read_json(self.review_path(recording_id), None)
        if isinstance(review, list):
            return [Segment.from_dict(item) for item in review]
        record = self.library.get(recording_id)
        if record is None or not record.transcript_path:
            raise ValueError("Сначала выполните расшифровку записи")
        raw_path = self.library.workspace.root / record.transcript_path
        raw = read_json(raw_path, {})
        segments = []
        for index, item in enumerate(raw.get("segments") or []):
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            segments.append(Segment(
                id=f"{recording_id}:{index}", recording_id=recording_id, index=index,
                start=float(item.get("start") or 0), end=float(item.get("end") or 0), text=text,
                auto_speaker=self._speaker_of(item),
            ))
        return segments

    def save(self, recording_id: str, segments: Iterable[Segment]) -> None:
        write_json(self.review_path(recording_id), [segment.to_dict() for segment in segments])

    def update(self, recording_id: str, segment_id: str, **changes: Any) -> Segment:
        if "speaker" in changes and changes["speaker"] not in SPEAKER_ROLES:
            raise ValueError("Неизвестная роль говорящего")
        segments = self.load(recording_id)
        for segment in segments:
            if segment.id == segment_id:
                for key, value in changes.items():
                    if key not in ("text", "speaker", "verified", "excluded"):
                        raise KeyError(key)
                    setattr(segment, key, value)
                self.save(recording_id, segments)
                return segment
        raise KeyError(segment_id)


@dataclass
class DialogueExample:
    recording_id: str
    segment_id: str
    messages: list[dict[str, str]]
    example_type: str = "dialogue"

    def to_dict(self) -> dict[str, Any]:
        return {"recording_id": self.recording_id, "segment_id": self.segment_id,
                "example_type": self.example_type, "messages": self.messages}


@dataclass
class BuildResult:
    output_dir: Path
    train_count: int
    eval_count: int
    skipped: int
    duplicates: int
    eval_recordings: list[str]
    warnings: list[str] = field(default_factory=list)


def anonymize(text: str) -> str:
    """Remove common viewer-handle forms while preserving the message itself."""
    text = re.sub(r"(?m)^\s*[A-Za-z0-9_\-]{2,32}:\s+", "USER: ", text)
    return re.sub(r"@[A-Za-z0-9_\-]{2,32}", "@USER", text)


def _context(segments: list[Segment], index: int, turns: int) -> str:
    if turns <= 0:
        return "Chat: no preceding context"
    selected = [item for item in segments[:index] if not item.excluded and item.speaker in CONTEXT_ROLES and item.text]
    lines = []
    for item in selected[-turns:]:
        text = anonymize(item.text) if item.speaker == "viewer" else item.text
        lines.append(f"{SPEAKER_NAMES[item.speaker]}: {text}")
    return "\n".join(lines) or "Chat: no preceding context"


def make_examples(segments: list[Segment], *, target: str = "neuro", context_turns: int = 3,
                  system_prompt: str = DEFAULT_SYSTEM) -> tuple[list[DialogueExample], int, int]:
    """Only reviewed, verified target responses become assistant output."""
    if target not in ("neuro", "evil"):
        raise ValueError("Целевой персонаж: neuro или evil")
    examples: list[DialogueExample] = []
    seen: set[str] = set()
    skipped = duplicates = 0
    for index, segment in enumerate(segments):
        if segment.excluded or segment.speaker != target or not segment.verified or not segment.text.strip():
            skipped += 1
            continue
        context = _context(segments, index, context_turns)
        key = re.sub(r"\s+", " ", context + "\n" + segment.text).strip().casefold()
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        examples.append(DialogueExample(
            recording_id=segment.recording_id,
            segment_id=segment.id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": context},
                {"role": "assistant", "content": segment.text.strip()},
            ],
        ))
    return examples, skipped, duplicates


def split_by_stream(examples: list[DialogueExample], eval_ratio: float = 0.05) -> tuple[list[DialogueExample], list[DialogueExample], list[str]]:
    """Hold out entire recordings, never adjacent fragments of one stream."""
    if not 0 <= eval_ratio < 1:
        raise ValueError("eval_ratio должен быть от 0 до меньше 1")
    groups: dict[str, list[DialogueExample]] = {}
    for example in examples:
        groups.setdefault(example.recording_id, []).append(example)
    if len(groups) < 2 or eval_ratio == 0:
        return examples, [], []
    ordered = sorted(groups, key=lambda rid: hashlib.sha256(rid.encode()).hexdigest())
    target = max(1, round(len(examples) * eval_ratio))
    eval_ids: list[str] = []
    eval_count = 0
    for recording_id in ordered:
        if len(eval_ids) >= len(groups) - 1:
            break
        eval_ids.append(recording_id)
        eval_count += len(groups[recording_id])
        if eval_count >= target:
            break
    train = [example for example in examples if example.recording_id not in eval_ids]
    evaluation = [example for example in examples if example.recording_id in eval_ids]
    return train, evaluation, eval_ids


def _read_general(path: Path) -> list[dict[str, Any]]:
    examples = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            messages = data.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path.name}:{line_number}: нет messages")
            if any(not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant")
                   or not isinstance(message.get("content"), str) for message in messages):
                raise ValueError(f"{path.name}:{line_number}: неверный формат messages")
            examples.append({"example_type": "general", "messages": messages})
    return examples


def export_dataset(workspace, examples: list[DialogueExample], *, name: str = "pilot", eval_ratio: float = 0.05,
                   general_path: Path | None = None, general_ratio: float = 0.10,
                   protocol_path: Path | None = None, skipped: int = 0, duplicates: int = 0) -> BuildResult:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip(".-") or "dataset"
    output = workspace.root / "datasets" / f"{safe_name}-{time.strftime('%Y%m%d-%H%M%S')}"
    train, evaluation, eval_ids = split_by_stream(examples, eval_ratio)
    warnings: list[str] = []
    if examples and not evaluation:
        warnings.append("Нужны записи минимум из двух стримов для отдельной eval-выборки; eval.jsonl пуст")
    general_count = 0
    if general_path is not None:
        if not 0 <= general_ratio < 1:
            raise ValueError("Доля general-примеров должна быть от 0 до меньше 1")
        general = _read_general(general_path)
        general_count = min(len(general), max(1, round(len(train) * general_ratio / (1 - general_ratio)))) if train and general else 0
        train = train + general[:general_count]
        if general_count == 0:
            warnings.append("General-файл указан, но примеры не добавлены")
    protocol_count = 0
    if protocol_path is not None:
        with protocol_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                data = json.loads(line)
                try:
                    validate_protocol_example(data)
                except Exception as exc:
                    raise ValueError(f"{protocol_path.name}:{line_number}: {exc}") from exc
                train.append(data)
                protocol_count += 1
    output.mkdir(parents=True, exist_ok=False)
    train_path = output / "train.jsonl"
    eval_path = output / "eval.jsonl"
    with train_path.open("w", encoding="utf-8") as handle:
        for example in train:
            handle.write(json.dumps(example.to_dict() if isinstance(example, DialogueExample) else example,
                                    ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as handle:
        for example in evaluation:
            handle.write(json.dumps(example.to_dict(), ensure_ascii=False) + "\n")
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model": "Qwen/Qwen3-8B",
        "train_examples": len(train), "eval_examples": len(evaluation),
        "personality_train_examples": len(train) - general_count,
        "general_examples": general_count, "protocol_examples": protocol_count,
        "eval_recordings": eval_ids, "eval_ratio_requested": eval_ratio,
        "skipped_segments": skipped, "duplicates_removed": duplicates,
        "train_sha256": sha256_file(train_path), "eval_sha256": sha256_file(eval_path),
        "split": "entire_recordings", "warnings": warnings,
    }
    write_json(output / "manifest.json", manifest)
    return BuildResult(output, len(train), len(evaluation), skipped, duplicates, eval_ids, warnings)
