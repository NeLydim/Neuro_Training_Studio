"""Persistent local workspace without external dependencies."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class WorkspaceError(Exception):
    """A workspace cannot be created or its state cannot be written."""


@dataclass(frozen=True)
class Workspace:
    """Paths and small persistent state for one local training workspace."""

    root: Path

    SUBDIRECTORIES = (
        "recordings",
        "audio",
        "transcripts",
        "datasets",
        "checkpoints",
        "exports",
        "voice",
        "logs",
        "state",
    )

    @classmethod
    def default(cls) -> "Workspace":
        """Use an explicit environment override or a gitignored folder beside the code."""
        configured = os.environ.get("NEURO_TRAINER_WORKSPACE", "").strip()
        root = Path(configured).expanduser() if configured else Path(__file__).resolve().parent.parent / "workspace"
        return cls(root.resolve())

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    @property
    def state_path(self) -> Path:
        return self.state_dir / "app_state.json"

    def ensure(self) -> "Workspace":
        """Create only the selected workspace structure; never touch source recordings."""
        try:
            if self.root.exists() and not self.root.is_dir():
                raise WorkspaceError(f"Путь workspace занят файлом: {self.root}")
            self.root.mkdir(parents=True, exist_ok=True)
            for name in self.SUBDIRECTORIES:
                (self.root / name).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise WorkspaceError(f"Не удалось создать workspace «{self.root}»: {exc}") from exc
        return self

    def load_state(self) -> dict[str, Any]:
        """Read UI state; preserve a malformed file as evidence instead of overwriting it."""
        if not self.state_path.exists():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            backup = self.state_path.with_name(f"app_state.corrupt-{time.strftime('%Y%m%d-%H%M%S')}.json")
            try:
                os.replace(self.state_path, backup)
            except OSError:
                pass
            return {}
        return data if isinstance(data, dict) else {}

    def save_state(self, state: dict[str, Any]) -> None:
        """Atomically save small JSON state inside the workspace."""
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary")
        self.ensure()
        temporary = self.state_path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, self.state_path)
        except OSError as exc:
            raise WorkspaceError(f"Не удалось сохранить состояние приложения: {exc}") from exc
