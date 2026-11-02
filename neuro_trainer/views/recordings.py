"""Recording library view."""

from __future__ import annotations

import shutil
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ..youtube import VideoMetadata, YtDlpRunner, validate_youtube_url
from .common import card, header, tree


class RecordingsView:
    def __init__(self, app, parent: ttk.Frame) -> None:
        self.app = app
        self.parent = parent
        header(parent, "Этап 3", "Записи", "Импорт копий; исходные файлы не изменяются и не перемещаются.")
        controls = card(parent)
        ttk.Button(controls, text="Добавить записи…", style="Accent.TButton", command=self.add).pack(side="left")
        ttk.Button(controls, text="Удалить из workspace…", command=self.remove).pack(side="left", padx=(8, 0))
        ttk.Label(controls, text="Производные аудио и расшифровки при удалении сохраняются.",
                  style="PanelMuted.TLabel").pack(side="left", padx=(16, 0))
        url_card = card(parent)
        url_card.columnconfigure(1, weight=1)
        ttk.Label(url_card, text="YouTube URL", style="PanelMuted.TLabel").grid(row=0, column=0, sticky="w")
        self.url = tk.StringVar()
        ttk.Entry(url_card, textvariable=self.url).grid(row=0, column=1, sticky="ew", padx=(8, 0))
        self.url_button = ttk.Button(url_card, text="Проверить и скачать", style="Accent.TButton", command=self.import_url)
        self.url_button.grid(row=0, column=2, padx=(8, 0))
        ttk.Label(url_card, text="yt-dlp", style="PanelMuted.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.ytdlp = tk.StringVar(value=self.app.state.get("ytdlp_executable") or shutil.which("yt-dlp") or "yt-dlp")
        ttk.Entry(url_card, textvariable=self.ytdlp).grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(6, 0))
        ttk.Button(url_card, text="Остановить URL-задачу", command=self.cancel_url).grid(row=1, column=2, padx=(8, 0), pady=(6, 0))
        self.url_status = ttk.Label(url_card, text="Одно публичное видео; без cookies и без плейлистов. Сначала будут показаны размер и подтверждение.",
                                    style="PanelMuted.TLabel", wraplength=760, justify="left")
        self.url_status.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self._url_task_id = ""
        self._url_task_kind = ""
        self._metadata: dict = {}

        body = card(parent)
        self.tree = tree(body, {
            "title": ("Название", 330),
            "kind": ("Тип", 70),
            "size": ("Размер", 100),
            "status": ("Статус", 150),
        }, height=14)
        self.tree.bind("<Double-1>", lambda _event: self.add())
        self.refresh()
        self._after_id = self.parent.after(500, self._poll)

    @staticmethod
    def _size(value: int) -> str:
        if value >= 1024 ** 3:
            return f"{value / 1024 ** 3:.2f} ГБ"
        if value >= 1024 ** 2:
            return f"{value / 1024 ** 2:.1f} МБ"
        return f"{value / 1024:.0f} КБ"

    def refresh(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for record in self.app.library.list():
            self.tree.insert("", "end", iid=record.id, values=(
                record.title, record.media_kind, self._size(record.size_bytes), record.status))

    def add(self) -> None:
        paths = filedialog.askopenfilenames(parent=self.parent, title="Добавить записи")
        if not paths:
            return
        try:
            self.app.library.add([Path(path) for path in paths])
        except (OSError, ValueError) as exc:
            messagebox.showerror("Не удалось добавить записи", str(exc), parent=self.parent)
        self.refresh()

    def remove(self) -> None:
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("Ничего не выбрано", "Выберите запись в списке.", parent=self.parent)
            return
        if not messagebox.askyesno(
                "Удалить выбранные копии?",
                "Будут удалены только импортированные копии и их строки из библиотеки. Оригиналы, извлечённое аудио и расшифровки останутся.",
                parent=self.parent):
            return
        for recording_id in selected:
            self.app.library.remove(recording_id, confirmed=True)
        self.refresh()

    def import_url(self) -> None:
        if self._url_task_id:
            messagebox.showinfo("URL-задача уже идёт", "Дождитесь завершения или остановите текущую URL-задачу.", parent=self.parent)
            return
        try:
            url = validate_youtube_url(self.url.get())
        except ValueError as exc:
            messagebox.showerror("Некорректная ссылка", str(exc), parent=self.parent)
            return
        self.app.state["ytdlp_executable"] = self.ytdlp.get().strip()
        self.app._save_state()
        runner = YtDlpRunner(self.ytdlp.get().strip())
        self.url_status.configure(text="Получаю название, длительность и оценку размера…")
        self._url_task_kind = "probe"
        self._url_task_id = self.app.tasks.submit(
            "youtube-probe", "Метаданные YouTube",
            lambda _context: {"metadata": runner.probe(url).to_dict()},
            payload={"url": url})

    def cancel_url(self) -> None:
        if self._url_task_id:
            self.app.tasks.cancel(self._url_task_id)
            self.url_status.configure(text="Останавливаю URL-задачу…")

    def _poll(self) -> None:
        try:
            self._poll_safe()
        except tk.TclError:
            return

    def _poll_safe(self) -> None:
        if not self.parent.winfo_exists():
            return
        if not self._url_task_id:
            self._after_id = self.parent.after(500, self._poll)
            return
        record = self.app.tasks.get(self._url_task_id)
        if record is None:
            self._url_task_id = ""
        elif record.status == "failed":
            self.url_status.configure(text=f"Ошибка: {record.message}")
            self._url_task_id = ""
        elif record.status in ("cancelled", "interrupted"):
            self.url_status.configure(text="URL-задача остановлена; частичные файлы можно продолжить повторным скачиванием.")
            self._url_task_id = ""
        elif record.status == "done" and self._url_task_kind == "probe":
            self._metadata = record.result["metadata"]
            estimated = self._metadata.get("estimated_bytes")
            size = self._size(estimated) if estimated else "неизвестно"
            duration = self._metadata.get("duration_s")
            duration_text = f"{duration / 60:.1f} мин" if duration else "неизвестно"
            if messagebox.askyesno(
                    "Подтвердите скачивание",
                    f"{self._metadata['title']}\n{self._metadata.get('uploader') or 'Канал не указан'}\n\n"
                    f"Длительность: {duration_text}\nПримерный размер: {size}\n\n"
                    "Скачивается одно видео без cookies и без плейлиста. Продолжайте только если у вас есть право сохранять и обрабатывать эту запись.",
                    parent=self.parent):
                runner = YtDlpRunner(self.ytdlp.get().strip())
                metadata = VideoMetadata(**self._metadata)
                self._url_task_kind = "download"
                self.url_status.configure(text="Скачиваю видео; прогресс виден здесь и в «Обработке».")
                self._url_task_id = self.app.tasks.submit(
                    "youtube", self._metadata["title"],
                    lambda context: runner.download(metadata, self.app.library, context),
                    payload={"metadata": self._metadata})
            else:
                self.url_status.configure(text="Скачивание отменено пользователем.")
                self._url_task_id = ""
        elif record.status == "done":
            self.url_status.configure(text=f"Готово: {record.result.get('title', 'видео импортировано')}")
            self._url_task_id = ""
            self._url_task_kind = ""
            self.refresh()
        self._after_id = self.parent.after(500, self._poll)

    def close(self) -> None:
        try:
            self.parent.after_cancel(self._after_id)
        except tk.TclError:
            pass


def build(app, parent: ttk.Frame) -> RecordingsView:
    return RecordingsView(app, parent)
