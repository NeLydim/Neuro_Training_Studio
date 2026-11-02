"""One sequential background queue with persistent task status and cooperative cancellation."""

from __future__ import annotations

import queue
import subprocess
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .storage import new_task_id, read_json, write_json
from .workspace import Workspace


class TaskCancelled(Exception):
    pass


@dataclass
class TaskRecord:
    id: str
    kind: str
    title: str
    status: str = "queued"
    progress: float = 0.0
    message: str = "В очереди"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cancel_requested: bool = False
    result: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskContext:
    def __init__(self, manager: "TaskManager", record: TaskRecord) -> None:
        self.manager = manager
        self.record = record
        self.cancel_event = threading.Event()
        self._process: subprocess.Popen | None = None
        self._process_lock = threading.Lock()
        self._cancel_handler: Callable[[], None] | None = None

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise TaskCancelled()

    def progress(self, value: float, message: str = "") -> None:
        self.check_cancelled()
        self.manager._update(self.record.id, progress=max(0.0, min(1.0, value)), message=message)

    def log(self, message: str) -> None:
        self.manager._update(self.record.id, message=message[:500])

    def register_process(self, process: subprocess.Popen) -> None:
        with self._process_lock:
            self._process = process
            if self.cancelled:
                self._terminate_process()

    def unregister_process(self) -> None:
        with self._process_lock:
            self._process = None

    def set_cancel_handler(self, handler: Callable[[], None] | None) -> None:
        """Use cooperative cancellation instead of immediate process termination."""
        self._cancel_handler = handler

    def request_cancel(self) -> None:
        self.cancel_event.set()
        with self._process_lock:
            if self._cancel_handler is not None:
                self._cancel_handler()
            else:
                self._terminate_process()

    def _terminate_process(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass


class TaskManager:
    """Runs every job sequentially, preventing accidental GPU contention."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace.ensure()
        self.path = workspace.state_dir / "tasks.json"
        self._lock = threading.Lock()
        self._records: dict[str, TaskRecord] = {}
        self._contexts: dict[str, TaskContext] = {}
        self._queue: queue.Queue[tuple[str, Callable[[TaskContext], dict[str, Any] | None]]] = queue.Queue()
        self._closed = False
        self._load()
        self._thread = threading.Thread(target=self._worker, name="trainer-task-queue", daemon=True)
        self._thread.start()

    def _load(self) -> None:
        raw = read_json(self.path, [])
        if not isinstance(raw, list):
            raw = []
        for item in raw[-100:]:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            try:
                record = TaskRecord(**{key: value for key, value in item.items() if key in TaskRecord.__dataclass_fields__})
            except TypeError:
                continue
            if record.status in ("queued", "running", "cancelling"):
                record.status = "interrupted"
                record.message = "Приложение было закрыто; задачу можно повторить"
                record.updated_at = time.time()
            self._records[record.id] = record
        self._persist()

    def _persist(self) -> None:
        records = sorted(self._records.values(), key=lambda item: item.created_at)
        write_json(self.path, [record.to_dict() for record in records[-100:]])

    def _update(self, task_id: str, **changes: Any) -> None:
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return
            for key, value in changes.items():
                setattr(record, key, value)
            record.updated_at = time.time()
            self._persist()

    def submit(self, kind: str, title: str, work: Callable[[TaskContext], dict[str, Any] | None], *,
               payload: dict[str, Any] | None = None) -> str:
        if self._closed:
            raise RuntimeError("Диспетчер задач уже закрыт")
        task_id = new_task_id(kind)
        record = TaskRecord(id=task_id, kind=kind, title=title, payload=dict(payload or {}))
        with self._lock:
            self._records[task_id] = record
            self._persist()
        self._queue.put((task_id, work))
        return task_id

    def retry(self, task_id: str, work: Callable[[TaskContext], dict[str, Any] | None]) -> str:
        previous = self.get(task_id)
        if previous is None:
            raise KeyError(task_id)
        return self.submit(previous.kind, previous.title, work)

    def cancel(self, task_id: str) -> None:
        with self._lock:
            record = self._records.get(task_id)
            if record is None or record.status not in ("queued", "running"):
                return
            record.cancel_requested = True
            record.status = "cancelling" if record.status == "running" else "cancelled"
            record.message = "Останавливаю…" if record.status == "cancelling" else "Отменено до запуска"
            record.updated_at = time.time()
            self._persist()
            context = self._contexts.get(task_id)
        if context is not None:
            context.request_cancel()

    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            record = self._records.get(task_id)
            return TaskRecord(**record.to_dict()) if record is not None else None

    def list(self) -> list[TaskRecord]:
        with self._lock:
            return [TaskRecord(**record.to_dict()) for record in sorted(
                self._records.values(), key=lambda item: item.created_at, reverse=True)]

    def _worker(self) -> None:
        while not self._closed:
            try:
                task_id, work = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            record = self.get(task_id)
            if record is None or record.status == "cancelled" or record.cancel_requested:
                if record is not None and record.status != "cancelled":
                    status = "interrupted" if self._closed else "cancelled"
                    self._update(task_id, status=status, message="Остановлено до запуска")
                self._queue.task_done()
                continue
            context = TaskContext(self, record)
            self._contexts[task_id] = context
            self._update(task_id, status="running", message="Выполняется")
            try:
                result = work(context) or {}
                if context.cancelled:
                    raise TaskCancelled()
                self._update(task_id, status="done", progress=1.0, message="Готово", result=result)
            except TaskCancelled:
                status = "interrupted" if self._closed else "cancelled"
                message = "Остановлено при закрытии приложения" if self._closed else "Остановлено пользователем"
                self._update(task_id, status=status, message=message)
            except Exception as exc:
                self._update(task_id, status="failed", message=str(exc)[:500], error=traceback.format_exc(limit=8))
            finally:
                context.unregister_process()
                self._contexts.pop(task_id, None)
                self._queue.task_done()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for record in self.list():
            if record.status in ("queued", "running", "cancelling"):
                self.cancel(record.id)
        self._thread.join(timeout=5)
        with self._lock:
            for record in self._records.values():
                if record.status in ("queued", "running", "cancelling"):
                    record.status = "interrupted"
                    record.message = "Остановлено при закрытии приложения"
                    record.updated_at = time.time()
            self._persist()
