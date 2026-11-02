"""Sequential processing and task-queue view."""

from __future__ import annotations

import os
import sys
import tkinter as tk
from tkinter import messagebox, ttk

from ..transcription import WhisperXConfig, WhisperXRunner
from ..youtube import VideoMetadata, YtDlpRunner
from .common import card, header, tree


STATUS_RU = {
    "queued": "В очереди", "running": "Выполняется", "done": "Готово",
    "failed": "Ошибка", "cancelled": "Остановлено", "cancelling": "Останавливается",
    "interrupted": "Прервано перезапуском",
}


class ProcessingView:
    def __init__(self, app, parent: ttk.Frame) -> None:
        self.app = app
        self.parent = parent
        header(parent, "Этапы 3–4", "Обработка", "Одна задача за раз: аудио, затем WhisperX. Ничего не запускается автоматически.")
        controls = card(parent)
        ttk.Button(controls, text="Выбрать все записи", command=self.select_all).pack(side="left")
        ttk.Button(controls, text="Извлечь аудио", style="Accent.TButton", command=self.extract).pack(side="left", padx=(8, 0))
        ttk.Button(controls, text="WhisperX + говорящие", command=self.transcribe).pack(side="left", padx=(8, 0))
        ttk.Button(controls, text="Остановить задачу", command=self.cancel).pack(side="left", padx=(8, 0))
        ttk.Button(controls, text="Повторить", command=self.retry).pack(side="left", padx=(8, 0))

        config_card = card(parent)
        config_card.columnconfigure(1, weight=1)
        ttk.Label(config_card, text="Python WhisperX", style="PanelMuted.TLabel").grid(row=0, column=0, sticky="w")
        self.whisperx_python = tk.StringVar(value=self.app.state.get("whisperx_python") or os.environ.get("NEURO_WHISPERX_PYTHON") or sys.executable)
        ttk.Entry(config_card, textvariable=self.whisperx_python).grid(row=0, column=1, columnspan=3, sticky="ew", padx=(8, 0))
        ttk.Label(config_card, text="Устройство", style="PanelMuted.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.whisperx_device = tk.StringVar(value=self.app.state.get("whisperx_device", "cpu"))
        ttk.Combobox(config_card, textvariable=self.whisperx_device, values=("cpu", "cuda"), state="readonly", width=10).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(6, 0))
        ttk.Label(config_card, text="HF token для diarization", style="PanelMuted.TLabel").grid(row=1, column=2, sticky="e", padx=(12, 0), pady=(6, 0))
        self.hf_token = tk.StringVar()
        ttk.Entry(config_card, textvariable=self.hf_token, show="•", width=28).grid(row=1, column=3, sticky="ew", padx=(8, 0), pady=(6, 0))

        recordings_card = card(parent)
        ttk.Label(recordings_card, text="Записи (можно выбрать несколько)", style="Panel.TLabel").pack(anchor="w", pady=(0, 8))
        self.recordings = tree(recordings_card, {"title": ("Запись", 420), "status": ("Статус", 170)}, height=5)

        tasks_card = card(parent)
        ttk.Label(tasks_card, text="Задачи — двойной щелчок показывает подробности ошибки", style="Panel.TLabel").pack(anchor="w", pady=(0, 8))
        self.tasks = tree(tasks_card, {
            "title": ("Задача", 240), "kind": ("Тип", 90), "status": ("Статус", 150),
            "progress": ("Прогресс", 90), "message": ("Сообщение", 300),
        }, height=7)
        self.tasks.bind("<Double-1>", self.show_error)
        self.refresh_recordings()
        self.refresh_tasks()
        self._after_id = self.parent.after(500, self._poll)

    def refresh_recordings(self) -> None:
        selected = set(self.recordings.selection())
        self.recordings.delete(*self.recordings.get_children())
        for record in self.app.library.list():
            self.recordings.insert("", "end", iid=record.id, values=(record.title, record.status))
            if record.id in selected:
                self.recordings.selection_add(record.id)

    def refresh_tasks(self) -> None:
        selected = set(self.tasks.selection())
        self.tasks.delete(*self.tasks.get_children())
        for record in self.app.tasks.list():
            self.tasks.insert("", "end", iid=record.id, values=(
                record.title, record.kind, STATUS_RU.get(record.status, record.status),
                f"{record.progress * 100:.0f}%", record.message))
            if record.id in selected:
                self.tasks.selection_add(record.id)

    def _poll(self) -> None:
        try:
            self._poll_safe()
        except tk.TclError:
            return

    def _poll_safe(self) -> None:
        if not self.parent.winfo_exists():
            return
        try:
            self.refresh_tasks()
            self.refresh_recordings()
        except tk.TclError:
            return
        self._after_id = self.parent.after(700, self._poll)

    def select_all(self) -> None:
        self.recordings.selection_set(self.recordings.get_children())

    def extract(self) -> None:
        selected = self.recordings.selection()
        if not selected:
            messagebox.showinfo("Выберите записи", "Выберите одну или несколько записей.", parent=self.parent)
            return
        for recording_id in selected:
            self._submit_ffmpeg(recording_id)
        self.refresh_tasks()

    def _submit_ffmpeg(self, recording_id: str) -> str:
        record = self.app.library.get(recording_id)
        if record is None:
            raise ValueError("Запись не найдена")
        return self.app.tasks.submit(
            "ffmpeg", record.title,
            lambda context, rid=recording_id: self.app.ffmpeg.extract(self.app.library, rid, context),
            payload={"recording_id": recording_id},
        )

    def _whisperx_runner(self) -> WhisperXRunner:
        device = self.whisperx_device.get()
        self.app.state["whisperx_python"] = self.whisperx_python.get().strip()
        self.app.state["whisperx_device"] = device
        self.app._save_state()
        return WhisperXRunner(WhisperXConfig(
            python=self.whisperx_python.get().strip(),
            device=device,
            compute_type="float16" if device == "cuda" else "int8",
        ))

    def transcribe(self) -> None:
        selected = self.recordings.selection()
        if not selected:
            messagebox.showinfo("Выберите записи", "Выберите записи с уже извлечённой аудиодорожкой.", parent=self.parent)
            return
        if not messagebox.askokcancel(
                "Разрешить загрузку WhisperX?",
                "Если модели ещё не в кеше, WhisperX скачает их из Hugging Face. Точный объём зависит от выбранной модели и уже имеющихся файлов и может составлять несколько ГБ. HF token не сохраняется приложением.",
                parent=self.parent):
            return
        runner = self._whisperx_runner()
        for recording_id in selected:
            self._submit_whisperx(recording_id, runner)
        self.refresh_tasks()

    def _submit_whisperx(self, recording_id: str, runner: WhisperXRunner | None = None) -> str:
        record = self.app.library.get(recording_id)
        if record is None:
            raise ValueError("Запись не найдена")
        runner = runner or self._whisperx_runner()
        token = self.hf_token.get().strip()
        return self.app.tasks.submit(
            "whisperx", record.title,
            lambda context, rid=recording_id: runner.transcribe(self.app.library, rid, context, hf_token=token),
            payload={"recording_id": recording_id},
        )

    def cancel(self) -> None:
        for task_id in self.tasks.selection():
            self.app.tasks.cancel(task_id)

    def retry(self) -> None:
        selected = self.tasks.selection()
        if not selected:
            messagebox.showinfo("Выберите задачу", "Выберите неудачную или прерванную задачу.", parent=self.parent)
            return
        for task_id in selected:
            record = self.app.tasks.get(task_id)
            if record is None or record.status not in ("failed", "cancelled", "interrupted"):
                continue
            if record.kind == "ffmpeg" and record.payload.get("recording_id"):
                self._submit_ffmpeg(record.payload["recording_id"])
            elif record.kind == "whisperx" and record.payload.get("recording_id"):
                self._submit_whisperx(record.payload["recording_id"])
            elif record.kind == "youtube" and record.payload.get("metadata"):
                metadata = VideoMetadata(**record.payload["metadata"])
                runner = YtDlpRunner(self.app.state.get("ytdlp_executable") or "yt-dlp")
                self.app.tasks.submit("youtube", metadata.title,
                                      lambda context: runner.download(metadata, self.app.library, context),
                                      payload={"metadata": record.payload["metadata"]})
            else:
                messagebox.showinfo("Повтор пока недоступен", f"Тип задачи {record.kind} будет подключён на следующем этапе.",
                                    parent=self.parent)

    def show_error(self, _event=None) -> None:
        selected = self.tasks.selection()
        if not selected:
            return
        record = self.app.tasks.get(selected[0])
        if record is not None and record.error:
            messagebox.showerror("Подробности задачи", record.error[-5000:], parent=self.parent)

    def close(self) -> None:
        try:
            self.parent.after_cancel(self._after_id)
        except tk.TclError:
            pass


def build(app, parent: ttk.Frame) -> ProcessingView:
    return ProcessingView(app, parent)
