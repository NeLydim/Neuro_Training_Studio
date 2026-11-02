"""Original-versus-tuned model comparison view."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ..inference import compare_models
from ..protocol_evaluation import evaluate_protocol_suite
from .common import card, header
from .processing import STATUS_RU


class TestingView:
    def __init__(self, app, parent: ttk.Frame) -> None:
        self.app = app
        self.parent = parent
        header(parent, "Этап 7", "Сравнение", "Один prompt → оригинал → выгрузка → fine-tuned → выгрузка. Две модели в VRAM одновременно не загружаются.")
        form = card(parent)
        form.columnconfigure(1, weight=1)
        self.server = self._row(form, 0, "llama-server.exe", app.state.get("llama_server", ""))
        self.original = self._row(form, 1, "Оригинальный GGUF", app.state.get("original_gguf", ""))
        self.tuned = self._row(form, 2, "Дообученный GGUF", app.state.get("tuned_gguf", ""))
        for row, command in ((0, self.choose_server), (1, self.choose_original), (2, self.choose_tuned)):
            ttk.Button(form, text="…", width=3, command=command).grid(row=row, column=2, padx=(6, 0))

        prompt_card = card(parent)
        ttk.Label(prompt_card, text="Prompt", style="Panel.TLabel").pack(anchor="w")
        self.prompt = tk.Text(prompt_card, height=5, wrap="word", bg="#10141c", fg="#edf1f7", insertbackground="#edf1f7",
                              relief="flat", font=("Segoe UI", 10))
        self.prompt.pack(fill="x", pady=(6, 6))
        self.prompt.insert("1.0", "Ответь коротко: что ты умеешь?")
        ttk.Button(prompt_card, text="Сравнить модели", style="Accent.TButton", command=self.compare).pack(anchor="w")
        ttk.Button(prompt_card, text="Protocol suite (без выполнения действий)…", command=self.protocol_suite).pack(anchor="w", pady=(6, 0))
        self.status = ttk.Label(prompt_card, text="Загрузка моделей происходит только после нажатия.", style="PanelMuted.TLabel",
                                wraplength=780, justify="left")
        self.status.pack(anchor="w", pady=(8, 0))

        results = card(parent)
        results.columnconfigure(0, weight=1)
        results.columnconfigure(1, weight=1)
        ttk.Label(results, text="Оригинал", style="Panel.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(results, text="Fine-tuned", style="Panel.TLabel").grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.original_text = self._text(results, 1, 0)
        self.tuned_text = self._text(results, 1, 1)
        self._task_id = ""
        self._after_id = self.parent.after(500, self._poll)

    def _row(self, parent, row, label, value):
        ttk.Label(parent, text=label, style="PanelMuted.TLabel").grid(row=row, column=0, sticky="w", pady=4)
        variable = tk.StringVar(value=value)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=4)
        return variable

    def _text(self, parent, row, column):
        widget = tk.Text(parent, height=12, wrap="word", bg="#10141c", fg="#edf1f7", relief="flat",
                         font=("Segoe UI", 10))
        widget.grid(row=row, column=column, sticky="nsew", padx=(0 if column == 0 else 10, 0))
        return widget

    def choose_server(self) -> None:
        selected = filedialog.askopenfilename(parent=self.parent, title="llama-server")
        if selected:
            self.server.set(selected)

    def choose_original(self) -> None:
        selected = filedialog.askopenfilename(parent=self.parent, title="Оригинальный GGUF", filetypes=[("GGUF", "*.gguf")])
        if selected:
            self.original.set(selected)

    def choose_tuned(self) -> None:
        selected = filedialog.askopenfilename(parent=self.parent, title="Дообученный GGUF", filetypes=[("GGUF", "*.gguf")])
        if selected:
            self.tuned.set(selected)

    def compare(self) -> None:
        if self._task_id and self.app.tasks.get(self._task_id).status in ("queued", "running"):
            messagebox.showinfo("Сравнение уже идёт", "Дождитесь завершения текущего сравнения.", parent=self.parent)
            return
        if not self.server.get().strip() or not self.original.get().strip() or not self.tuned.get().strip():
            messagebox.showerror("Не все файлы выбраны", "Укажите llama-server и оба GGUF.", parent=self.parent)
            return
        prompt = self.prompt.get("1.0", "end-1c").strip()
        if not prompt:
            return
        if not messagebox.askokcancel("Освободите VRAM", "Закройте Neuro At Home и другие GPU-задачи. Модели будут загружаться по очереди.", parent=self.parent):
            return
        self.app.state.update(llama_server=self.server.get().strip(), original_gguf=self.original.get().strip(),
                              tuned_gguf=self.tuned.get().strip())
        self.app._save_state()
        self.original_text.delete("1.0", "end")
        self.tuned_text.delete("1.0", "end")
        self.status.configure(text="Выполняется сравнение; не запускайте другие GPU-задачи.")
        self._task_id = self.app.tasks.submit(
            "comparison", "Сравнение моделей",
            lambda _context: {"evaluation": str(compare_models(
                self.app.workspace, self.server.get().strip(), self.original.get().strip(), self.tuned.get().strip(), prompt))},
            payload={"prompt": prompt},
        )

    def protocol_suite(self) -> None:
        if not self.server.get().strip() or not self.tuned.get().strip():
            messagebox.showerror("Не все файлы выбраны", "Укажите llama-server и GGUF для protocol suite.", parent=self.parent)
            return
        selected = filedialog.askopenfilename(parent=self.parent, title="Protocol examples JSONL",
                                              filetypes=[("JSONL", "*.jsonl"), ("All files", "*")])
        if not selected:
            return
        self.status.configure(text="Protocol suite: генерируем CALL и подставляем результат; действия не выполняются.")
        self._task_id = self.app.tasks.submit(
            "protocol", "Protocol suite",
            lambda _context: {"protocol": str(evaluate_protocol_suite(
                self.app.workspace, server_path=self.server.get().strip(), model_path=Path(self.tuned.get().strip()),
                examples_path=Path(selected)))})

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
                self.status.configure(text=f"{STATUS_RU.get(record.status, record.status)}: {record.message}")
                if record.status == "done" and record.result.get("evaluation"):
                    try:
                        data = json.loads(Path(record.result["evaluation"]).read_text(encoding="utf-8"))
                    except tk.TclError:
                        return
                    self.original_text.delete("1.0", "end")
                    self.original_text.insert("1.0", data["original"]["content"])
                    self.tuned_text.delete("1.0", "end")
                    self.tuned_text.insert("1.0", data["tuned"]["content"])
                    self.status.configure(text=f"Сохранено: {record.result['evaluation']}")
                    self._task_id = ""
                elif record.status == "done" and record.result.get("protocol"):
                    report = json.loads(Path(record.result["protocol"]).read_text(encoding="utf-8"))
                    self.status.configure(text=f"Protocol: {report['passed']}/{report['examples']} прошли; действия не выполнялись. {record.result['protocol']}")
                    self._task_id = ""
        self._after_id = self.parent.after(600, self._poll)

    def close(self) -> None:
        try:
            self.parent.after_cancel(self._after_id)
        except tk.TclError:
            pass


def build(app, parent: ttk.Frame) -> TestingView:
    return TestingView(app, parent)
