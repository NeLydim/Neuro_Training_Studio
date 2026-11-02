"""Recording import and persistent library metadata."""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .storage import read_json, sha256_file, write_json
from .workspace import Workspace


MEDIA_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts",
    ".mp3", ".wav", ".ogg", ".oga", ".opus", ".flac", ".m4a", ".aac",
}


@dataclass
class Recording:
    id: str
    title: str
    source_name: str
    imported_name: str
    sha256: str
    size_bytes: int
    media_kind: str
    status: str = "imported"
    imported_at: float = field(default_factory=time.time)
    duration_s: float | None = None
    audio_path: str = ""
    transcript_path: str = ""
    error: str = ""
    source_url: str = ""
    uploader: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Recording":
        return cls(**{key: value for key, value in data.items() if key in cls.__dataclass_fields__})

    @property
    def path(self) -> Path:
        return Path(self.imported_name)


class RecordingLibrary:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace.ensure()
        self.path = workspace.state_dir / "recordings.json"

    def list(self) -> list[Recording]:
        raw = read_json(self.path, [])
        if not isinstance(raw, list):
            return []
        records = []
        for item in raw:
            if isinstance(item, dict):
                try:
                    records.append(Recording.from_dict(item))
                except TypeError:
                    continue
        return sorted(records, key=lambda record: record.imported_at)

    def get(self, recording_id: str) -> Recording | None:
        return next((record for record in self.list() if record.id == recording_id), None)

    def _save(self, records: list[Recording]) -> None:
        write_json(self.path, [record.to_dict() for record in records])

    def file_for(self, recording: Recording) -> Path:
        return self.workspace.root / "recordings" / recording.imported_name

    def add(self, sources: Iterable[Path]) -> list[Recording]:
        """Copy media into the workspace without altering or moving the originals."""
        records = self.list()
        known = {record.sha256: record for record in records}
        added: list[Recording] = []
        for source in sources:
            source = source.expanduser().resolve()
            extension = source.suffix.lower()
            if extension not in MEDIA_EXTENSIONS:
                raise ValueError(f"Формат {extension or 'без расширения'} не поддерживается: {source.name}")
            if not source.is_file() or source.stat().st_size == 0:
                raise ValueError(f"Файл не найден или пуст: {source}")
            digest = sha256_file(source)
            if digest in known:
                added.append(known[digest])
                continue
            recording_id = digest[:20]
            imported_name = recording_id + extension
            target = self.workspace.root / "recordings" / imported_name
            temporary = target.with_name(target.name + ".partial")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copyfile(source, temporary)
                if sha256_file(temporary) != digest:
                    raise OSError("контрольная сумма копии не совпадает с оригиналом")
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            kind = "audio" if extension in {".mp3", ".wav", ".ogg", ".oga", ".opus", ".flac", ".m4a", ".aac"} else "video"
            record = Recording(
                id=recording_id,
                title=source.stem[:200],
                source_name=source.name[:260],
                imported_name=imported_name,
                sha256=digest,
                size_bytes=source.stat().st_size,
                media_kind=kind,
            )
            records.append(record)
            known[digest] = record
            added.append(record)
        self._save(records)
        return added

    def update(self, recording_id: str, **changes: Any) -> Recording:
        records = self.list()
        for record in records:
            if record.id == recording_id:
                for key, value in changes.items():
                    if key not in Recording.__dataclass_fields__:
                        raise KeyError(key)
                    setattr(record, key, value)
                self._save(records)
                return record
        raise KeyError(recording_id)

    def remove(self, recording_id: str, *, confirmed: bool = False) -> None:
        """Delete only the imported copy and its row; derived work is retained for recovery."""
        if not confirmed:
            raise PermissionError("Удаление записи требует подтверждения пользователя")
        records = self.list()
        record = next((item for item in records if item.id == recording_id), None)
        if record is None:
            return
        self.file_for(record).unlink(missing_ok=True)
        self._save([item for item in records if item.id != recording_id])
