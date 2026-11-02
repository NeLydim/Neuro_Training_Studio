"""Artifact export and compatibility-preparation view."""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ..export import ExportRunner, export_adapter, validate_gguf
from .common import card, header
from .processing import STATUS_RU


class ExportView:
    def __init__(self, app, parent: ttk.Frame) -> None:
        self.app = app
        self.parent = parent
        header(parent, "Этап 8", "Экспорт", "LoRA и GGUF с хешами и явным статусом проверок. Production-настройки Neuro не изменяются.")
        form = card(parent)
        form.columnconfigure(1, weight=1)
        self.adapter = self._row(form, 0, "Папка LoRA adapter", app.state.get("last_adapter", ""))
        self.base_model = self._row(form, 1, "Базовая модель", "Qwen/Qwen3-8B")
        self.revision = self._row(form, 2, "Revision (рекомендуется)", app.state.get("base_revision", ""))
        self.name = self._row(form, 3, "Имя артефакта", "neuro-qwen3-8b-pilot")
        self.python = self._row(form, 4, "Python Unsloth", app.state.get("training_python", sys.executable))
        self.server = self._row(form, 5, "llama-server для проверки", app.state.get("llama_server", ""))
        ttk.Button(form, text="…", width=3, command=self.choose_adapter).grid(row=0, column=2, padx=(6, 0))
        ttk.Button(form, text="…", width=3, command=self.choose_server).grid(row=5, column=2, padx=(6, 0))

        actions = card(parent)
        ttk.Button(actions, text="Экспортировать LoRA", style="Accent.TButton", command=self.export).pack(side="left")
        ttk.Button(actions, text="Merge + GGUF…", command=self.convert).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="Проверить GGUF…", command=self.validate).pack(side="left", padx=(8, 0))
        self.status = ttk.Label(actions, text="Статус: нет активной задачи", style="PanelMuted.TLabel",
                                wraplength=780, justify="left")
        self.status.pack(anchor="w", pady=(10, 0))
        self.output = ttk.Label(actions, text="Output: —", style="PanelMuted.TLabel", wraplength=780, justify="left")
        self.output.pack(anchor="w", pady=(6, 0))

        instructions = card(parent)
        ttk.Label(instructions, text="Подключение к Neuro At Home — только вручную и после проверок", style="Panel.TLabel",
                  font=("Segoe UI Semibold", 11)).pack(anchor="w")
        text = (
            "1. Выгрузите модель в Neuro At Home и сохраните резервную копию data/settings.json.\n"
            "2. Для Qwen3-8B используйте отдельный тестовый профиль с vision=false. Старый mmproj не подходит.\n"
            "3. Проверьте реальный ответ и отдельный reasoning_content; не отключайте reasoning.\n"
            "4. Отдельно проверьте ACT/DELAY, разрешённые inline CALL и web tool loop через существующий CapabilityExecutor.\n"
            "5. Откат: восстановите прежний model_path и settings, затем перезапустите модель.\n\n"
            "Статусы: not_tested → converted_not_tested → basic_inference_passed. Полная совместимость не проставляется этим приложением автоматически."
        )
        ttk.Label(instructions, text=text, style="PanelMuted.TLabel", wraplength=780, justify="left").pack(anchor="w", pady=(8, 0))
        self.current_export: Path | None = Path(app.state["last_export"]) if app.state.get("last_export") else None
        self._task_id = ""
        self._after_id = self.parent.after(500, self._poll)

    def _row(self, parent, row, label, value):
        ttk.Label(parent, text=label, style="PanelMuted.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        variable = tk.StringVar(value=value)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=3)
        return variable

    def choose_adapter(self) -> None:
        selected = filedialog.askdirectory(parent=self.parent, title="Папка LoRA adapter")
        if selected:
            self.adapter.set(selected)

    def choose_server(self) -> None:
        selected = filedialog.askopenfilename(parent=self.parent, title="llama-server")
        if selected:
            self.server.set(selected)

    def export(self) -> None:
        try:
            output = export_adapter(
                self.app.workspace, Path(self.adapter.get().strip()), name=self.name.get().strip(),
                base_model=self.base_model.get().strip(), base_revision=self.revision.get().strip(),
                dataset_dir=self.app.state.get("last_dataset", ""))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Не удалось экспортировать", str(exc), parent=self.parent)
            return
        self.current_export = output
        self.app.state["last_export"] = str(output)
        self.app.state["base_revision"] = self.revision.get().strip()
        self.app._save_state()
        self.output.configure(text=f"Output: {output}")
        self.status.configure(text="LoRA экспортирован; совместимость не проверена.")

    def convert(self) -> None:
        if self.current_export is None:
            messagebox.showinfo("Сначала экспортируйте LoRA", "Сначала создайте export с manifest.", parent=self.parent)
            return
        if not messagebox.askokcancel(
                "Merge потребует много ресурсов",
                "Для merge загружается полная базовая модель. Закройте Neuro At Home, подтвердите наличие RAM и десятков ГБ свободного диска. Исходная базовая модель не изменяется.",
                parent=self.parent):
            return
        runner = ExportRunner(self.app.workspace)
        export_dir = self.current_export
        self._task_id = self.app.tasks.submit(
            "export", "Merge + GGUF",
            lambda context: runner.convert(export_dir, python=self.python.get().strip(),
                                           base_model=self.base_model.get().strip(), base_revision=self.revision.get().strip(),
                                           quantization="q4_k_m", context=context))

    def validate(self) -> None:
        if self.current_export is None:
            messagebox.showinfo("Нет export", "Сначала экспортируйте LoRA и при необходимости создайте GGUF.", parent=self.parent)
            return
        gguf = filedialog.askopenfilename(parent=self.parent, title="GGUF для проверки", filetypes=[("GGUF", "*.gguf")])
        if not gguf:
            return
        if not self.server.get().strip():
            messagebox.showerror("Нет llama-server", "Укажите llama-server в поле выше.", parent=self.parent)
            return
        export_dir = self.current_export
        self._task_id = self.app.tasks.submit(
            "validation", "Проверка GGUF",
            lambda _context: {"validation": str(validate_gguf(
                self.app.workspace, export_dir, server_path=self.server.get().strip(), gguf_path=Path(gguf)))})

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
                    self.output.configure(text=f"Output: {self.current_export}")
                    self._task_id = ""
        self._after_id = self.parent.after(600, self._poll)

    def close(self) -> None:
        try:
            self.parent.after_cancel(self._after_id)
        except tk.TclError:
            pass


def build(app, parent: ttk.Frame) -> ExportView:
    return ExportView(app, parent)
