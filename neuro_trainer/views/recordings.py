"""Recording library view."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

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
        body = card(parent)
        self.tree = tree(body, {
            "title": ("Название", 330),
            "kind": ("Тип", 70),
            "size": ("Размер", 100),
            "status": ("Статус", 150),
        }, height=14)
        self.tree.bind("<Double-1>", lambda _event: self.add())
        self.refresh()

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


def build(app, parent: ttk.Frame) -> RecordingsView:
    return RecordingsView(app, parent)
