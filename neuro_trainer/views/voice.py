"""Optional F5-TTS zero-shot view."""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ..voice import F5Runner
from .common import card, header
from .processing import STATUS_RU


class VoiceView:
    def __init__(self, app, parent: ttk.Frame) -> None:
        self.app = app
        self.parent = parent
        header(parent, "Опционально · этап 9", "Голос", "Только F5-TTS zero-shot в отдельном окружении. Не требуется для LLM training; RVC и voice fine-tune не запускаются.")
        form = card(parent)
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Референс WAV/MP3", style="PanelMuted.TLabel").grid(row=0, column=0, sticky="w")
        self.reference = tk.StringVar()
        ttk.Entry(form, textvariable=self.reference).grid(row=0, column=1, sticky="ew", padx=(8, 0))
        ttk.Button(form, text="…", width=3, command=self.choose_reference).grid(row=0, column=2, padx=(6, 0))
        ttk.Label(form, text="Python F5-TTS", style="PanelMuted.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.python = tk.StringVar(value=app.state.get("f5_python", sys.executable))
        ttk.Entry(form, textvariable=self.python).grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(6, 0))

        reference_card = card(parent)
        ttk.Label(reference_card, text="Точная расшифровка референса", style="Panel.TLabel").pack(anchor="w")
        self.reference_text = self._text(reference_card, 3)
        generated_card = card(parent)
        ttk.Label(generated_card, text="Текст для генерации", style="Panel.TLabel").pack(anchor="w")
        self.generated_text = self._text(generated_card, 4)
        self.generated_text.insert("1.0", "This is an unofficial zero-shot voice test.")

        actions = card(parent)
        self.rights = tk.BooleanVar(value=False)
        ttk.Checkbutton(actions, variable=self.rights,
                        text="У меня есть права на запись и голос; использование некоммерческое; результат — неофициальный").pack(anchor="w")
        ttk.Button(actions, text="Сгенерировать zero-shot", style="Accent.TButton", command=self.generate).pack(anchor="w", pady=(10, 0))
        self.status = ttk.Label(actions, text="Предварительные веса F5-TTS: CC-BY-NC. Скачивание только после подтверждения.",
                                style="PanelMuted.TLabel", wraplength=780, justify="left")
        self.status.pack(anchor="w", pady=(8, 0))
        self._task_id = ""
        self._after_id = self.parent.after(500, self._poll)

    def _text(self, parent, height):
        widget = tk.Text(parent, height=height, wrap="word", bg="#10141c", fg="#edf1f7", insertbackground="#edf1f7",
                         relief="flat", font=("Segoe UI", 10))
        widget.pack(fill="x", pady=(6, 0))
        return widget

    def choose_reference(self) -> None:
        selected = filedialog.askopenfilename(parent=self.parent, title="Чистый референс 5–15 секунд")
        if selected:
            self.reference.set(selected)

    def generate(self) -> None:
        if not self.rights.get():
            messagebox.showerror("Нужно подтверждение прав", "Подтвердите права на исходную запись, голос и некоммерческое использование.",
                                 parent=self.parent)
            return
        if not messagebox.askokcancel(
                "Разрешить загрузку F5-TTS?",
                "F5-TTS и pretrained-веса могут потребовать скачивания нескольких ГБ. Закройте Neuro At Home и другие GPU-задачи. Голосовые зависимости остаются в отдельном Python-окружении.",
                parent=self.parent):
            return
        self.app.state["f5_python"] = self.python.get().strip()
        self.app._save_state()
        runner = F5Runner(self.app.workspace)
        self._task_id = self.app.tasks.submit(
            "voice", "F5-TTS zero-shot",
            lambda context: runner.generate(
                python=self.python.get().strip(), reference_audio=Path(self.reference.get().strip()),
                reference_text=self.reference_text.get("1.0", "end-1c"),
                generated_text=self.generated_text.get("1.0", "end-1c"),
                rights_confirmed=self.rights.get(), context=context))

    def _poll(self) -> None:
        try:
            self._poll_safe()
        except tk.TclError:
            return

    def _poll_safe(self) -> None:
        if not self.parent.winfo_exists():
            return
        if self._task_id:
            record = self.app.tasks.get(self._task_id)
            if record is not None:
                try:
                    self.status.configure(text=f"{STATUS_RU.get(record.status, record.status)}: {record.message}")
                except tk.TclError:
                    return
                if record.status == "done":
                    self.status.configure(text=f"Готово: {record.result.get('audio')}")
                    self._task_id = ""
        self._after_id = self.parent.after(600, self._poll)

    def close(self) -> None:
        try:
            self.parent.after_cancel(self._after_id)
        except tk.TclError:
            pass


def build(app, parent: ttk.Frame) -> VoiceView:
    return VoiceView(app, parent)
