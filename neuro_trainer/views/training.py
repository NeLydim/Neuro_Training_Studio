"""QLoRA configuration and monitoring view."""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ..hardware import detect_hardware
from ..training import TrainingConfig, TrainingRunner, hardware_warnings, latest_checkpoint
from .common import card, header, tree
from .processing import STATUS_RU


class TrainingView:
    def __init__(self, app, parent: ttk.Frame) -> None:
        self.app = app
        self.parent = parent
        header(parent, "Этап 6", "Обучение", "Qwen3-8B + QLoRA. Скачивание и запуск — только после вашего подтверждения.")
        form = card(parent)
        form.columnconfigure(1, weight=1)
        self.dataset = self._row(form, 0, "Папка датасета", app.state.get("last_dataset", ""))
        ttk.Button(form, text="…", width=3, command=self.choose_dataset).grid(row=0, column=2, padx=(6, 0))
        default_output = str(app.workspace.root / "checkpoints" / "qwen3-8b-pilot")
        self.output = self._row(form, 1, "Output/checkpoints", app.state.get("training_output", default_output))
        self.python = self._row(form, 2, "Python Unsloth", app.state.get("training_python", sys.executable))
        self.base_model = self._row(form, 3, "Базовая модель", "Qwen/Qwen3-8B")
        self.resume = self._row(form, 4, "Resume checkpoint (необязательно)", "")

        advanced = card(parent)
        self.context = self._row(advanced, 0, "Контекст", "2048", width=12)
        self.accumulation = self._row(advanced, 1, "Gradient accumulation", "8", width=12)
        self.rank = self._row(advanced, 2, "LoRA rank", "16", width=12)
        self.alpha = self._row(advanced, 3, "LoRA alpha", "32", width=12)
        self.learning_rate = self._row(advanced, 4, "Learning rate", "1e-4", width=12)
        self.epochs = self._row(advanced, 5, "Эпохи", "1", width=12)
        self.max_examples = self._row(advanced, 6, "Max examples pilot", "2000", width=12)
        self.allow_large = tk.BooleanVar(value=False)
        ttk.Checkbutton(advanced, text="Подтверждаю большой запуск (>2000 примеров)", variable=self.allow_large).grid(row=7, column=0, columnspan=2, sticky="w", pady=(6, 0))

        actions = card(parent)
        ttk.Button(actions, text="Начать pilot", style="Accent.TButton", command=self.start).pack(side="left")
        ttk.Button(actions, text="Resume latest", command=self.resume_latest).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="Fallback 1024/r8", command=self.fallback).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="Остановить", command=self.stop).pack(side="left", padx=(8, 0))
        ttk.Label(actions, text="Остановка сначала просит worker завершить шаг и сохранить checkpoint; через 30 с процесс завершается принудительно.",
                  style="PanelMuted.TLabel", wraplength=780, justify="left").pack(anchor="w", pady=(8, 0))
        self.tasks = tree(actions, {
            "title": ("Задача", 170), "status": ("Статус", 120), "progress": ("Прогресс", 80), "message": ("Loss / ETA / сообщение", 430),
        }, height=4)
        self.app._build_hardware_card()
        self.refresh()
        self._after_id = self.parent.after(600, self._poll)

    def _row(self, parent, row: int, label: str, value: str, width: int | None = None) -> tk.StringVar:
        ttk.Label(parent, text=label, style="PanelMuted.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        variable = tk.StringVar(value=value)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=3)
        return variable

    def choose_dataset(self) -> None:
        selected = filedialog.askdirectory(parent=self.parent, title="Папка с train.jsonl")
        if selected:
            self.dataset.set(selected)

    def _config(self) -> TrainingConfig:
        try:
            return TrainingConfig(
                dataset_dir=self.dataset.get().strip(), output_dir=self.output.get().strip(),
                python=self.python.get().strip(), base_model=self.base_model.get().strip(),
                max_seq_length=int(self.context.get()), gradient_accumulation=int(self.accumulation.get()),
                lora_rank=int(self.rank.get()), lora_alpha=int(self.alpha.get()),
                learning_rate=float(self.learning_rate.get()), epochs=float(self.epochs.get()),
                max_examples=int(self.max_examples.get()), resume=self.resume.get().strip(),
            )
        except ValueError as exc:
            raise ValueError(f"Проверьте числовые параметры: {exc}") from exc

    def start(self, *, allow_large: bool | None = None) -> None:
        try:
            config = self._config()
            config.validate(allow_large=self.allow_large.get() if allow_large is None else allow_large)
        except ValueError as exc:
            messagebox.showerror("Проверьте конфигурацию", str(exc), parent=self.parent)
            return
        if not config.resume and (Path(config.output_dir) / "adapter").exists():
            messagebox.showerror("Output уже содержит adapter", "Выберите новую папку или Resume latest; базовую модель и прежний adapter не перезаписываем.",
                                 parent=self.parent)
            return
        info = self.app.hardware_info or detect_hardware(self.app.workspace.root)
        warnings = hardware_warnings(info, config)
        warning_text = "\n• " + "\n• ".join(warnings) if warnings else "Явных предупреждений нет, но отсутствие OOM не гарантируется."
        if not messagebox.askokcancel(
                "Подтвердите скачивание и обучение",
                f"Unsloth может скачать Qwen3-8B и зависимости; объём зависит от кеша и может составлять десятки ГБ.\n\n{warning_text}\n\nЗакройте Neuro At Home и другие GPU-задачи перед продолжением.",
                parent=self.parent):
            return
        self.app.state.update(training_python=config.python, training_output=config.output_dir)
        self.app._save_state()
        runner = TrainingRunner(self.app.workspace)
        self.app.tasks.submit(
            "training", "Qwen3-8B QLoRA", lambda context: runner.run(config, context, allow_large=self.allow_large.get()),
            payload={"output_dir": config.output_dir},
        )
        self.refresh()

    def resume_latest(self) -> None:
        checkpoint = latest_checkpoint(Path(self.output.get()))
        if not checkpoint:
            messagebox.showinfo("Checkpoint не найден", "В выбранной output-папке нет checkpoint-N.", parent=self.parent)
            return
        self.resume.set(checkpoint)
        self.start()

    def fallback(self) -> None:
        self.context.set("1024")
        self.accumulation.set("16")
        self.rank.set("8")

    def stop(self) -> None:
        for task_id in self.tasks.selection():
            self.app.tasks.cancel(task_id)

    def refresh(self) -> None:
        selected = set(self.tasks.selection())
        self.tasks.delete(*self.tasks.get_children())
        for record in self.app.tasks.list():
            if record.kind != "training":
                continue
            self.tasks.insert("", "end", iid=record.id, values=(
                record.title, STATUS_RU.get(record.status, record.status), f"{record.progress * 100:.0f}%", record.message))
            if record.id in selected:
                self.tasks.selection_add(record.id)
            if record.status == "done" and record.result.get("adapter_dir"):
                self.app.state["last_adapter"] = record.result["adapter_dir"]

    def _poll(self) -> None:
        try:
            self._poll_safe()
        except tk.TclError:
            return

    def _poll_safe(self) -> None:
        if not self.parent.winfo_exists():
            return
        try:
            self.refresh()
        except tk.TclError:
            return
        self._after_id = self.parent.after(700, self._poll)

    def close(self) -> None:
        try:
            self.parent.after_cancel(self._after_id)
        except tk.TclError:
            pass


def build(app, parent: ttk.Frame) -> TrainingView:
    return TrainingView(app, parent)
