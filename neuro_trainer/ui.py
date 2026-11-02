"""Minimal Tkinter shell. ML and media work intentionally lives outside this module."""

from __future__ import annotations

import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .hardware import HardwareInfo, detect_hardware
from .workspace import Workspace, WorkspaceError
from .recordings import RecordingLibrary
from .tasks import TaskManager
from .ffmpeg import FFmpegTools
from .dataset import TranscriptStore


@dataclass(frozen=True)
class Section:
    key: str
    title: str
    stage: str
    description: str
    planned: str


SECTIONS = (
    Section("recordings", "Записи", "Этап 3", "Локальная библиотека исходных записей.",
            "Добавление аудио и видео, контрольные хеши, статусы и безопасное удаление только копий из workspace."),
    Section("processing", "Обработка", "Этапы 3–4", "FFmpeg, WhisperX и diarization — последовательно.",
            "Извлечение звука, расшифровка, timestamps, метки говорящих, реальный прогресс, повтор и остановка задач."),
    Section("dataset", "Датасет", "Этап 5", "Проверенные диалоги вместо сырых стенограмм.",
            "Редактор текста и говорящих, context → ответ, фильтры, дедупликация, разбиение по стримам и train.jsonl."),
    Section("training", "Обучение", "Этап 6", "Qwen3-8B + QLoRA, только после явного запуска.",
            "Пилотный датасет, проверка VRAM, параметры, checkpoints, resume, журнал, loss и безопасная остановка."),
    Section("testing", "Сравнение", "Этап 7", "Один и тот же prompt для двух моделей.",
            "Базовая и дообученная модель по очереди, сохранение ответов и отдельные проверки ACT/CALL и tool loop."),
    Section("export", "Экспорт", "Этап 8", "Артефакты и подготовка к Neuro At Home.",
            "LoRA, manifest, merged GGUF при поддержке, хеши и проверки совместимости без смены production-настроек."),
    Section("voice", "Голос", "Опционально · этап 9", "Изолированный F5-TTS zero-shot.",
            "Чистый референс и точный текст, подтверждение прав, отдельное окружение; без RVC и voice fine-tuning."),
)
SECTION_BY_KEY = {section.key: section for section in SECTIONS}


class TrainerApp(tk.Tk):
    """The independent desktop shell; no processing is simulated here."""

    BG = "#10141c"
    SIDEBAR = "#151b26"
    PANEL = "#1b2330"
    PANEL_ALT = "#202a38"
    BORDER = "#2c3848"
    TEXT = "#edf1f7"
    MUTED = "#9aa8ba"
    ACCENT = "#a88bea"
    ACCENT_DARK = "#8065c2"

    def __init__(self, workspace: Workspace | None = None, *, start_hardware_probe: bool = True) -> None:
        super().__init__()
        self.withdraw()
        self.title("Neuro Training Studio")
        self.geometry("1120x720")
        self.minsize(920, 620)
        self.configure(bg=self.BG)
        self.workspace = (workspace or Workspace.default()).ensure()
        self.state = self.workspace.load_state()
        requested = self.state.get("last_section")
        self.current_section = requested if requested in SECTION_BY_KEY else SECTIONS[0].key
        self.hardware_info: HardwareInfo | None = None
        self._hardware_generation = 0
        self._hardware_busy = False
        self._hardware_probe_enabled = start_hardware_probe
        self._hardware_details: ttk.Label | None = None
        self._hardware_button: ttk.Button | None = None
        self._closing = False
        self._current_view = None
        self.library = RecordingLibrary(self.workspace)
        self.tasks = TaskManager(self.workspace)
        self.ffmpeg = FFmpegTools()
        self.transcript_store = TranscriptStore(self.library)

        self._configure_styles()
        self._build_shell()
        self.show_section(self.current_section, save=False)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.deiconify()
        if start_hardware_probe:
            self.refresh_hardware()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background=self.BG)
        style.configure("Sidebar.TFrame", background=self.SIDEBAR)
        style.configure("Panel.TFrame", background=self.PANEL)
        style.configure("TLabel", background=self.BG, foreground=self.TEXT, font=("Segoe UI", 10))
        style.configure("Sidebar.TLabel", background=self.SIDEBAR, foreground=self.TEXT, font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=self.PANEL, foreground=self.TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=self.BG, foreground=self.MUTED, font=("Segoe UI", 9))
        style.configure("PanelMuted.TLabel", background=self.PANEL, foreground=self.MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=self.BG, foreground=self.TEXT,
                        font=("Segoe UI Semibold", 22))
        style.configure("SectionTitle.TLabel", background=self.BG, foreground=self.TEXT,
                        font=("Segoe UI Semibold", 20))
        style.configure("Stage.TLabel", background=self.BG, foreground=self.ACCENT,
                        font=("Segoe UI Semibold", 10))
        style.configure("TButton", padding=(12, 8), borderwidth=0, font=("Segoe UI", 10),
                        background=self.PANEL_ALT, foreground=self.TEXT)
        style.map("TButton", background=[("active", self.BORDER)])
        style.configure("Nav.TButton", anchor="w", padding=(16, 11), background=self.SIDEBAR,
                        foreground=self.MUTED, font=("Segoe UI", 10))
        style.map("Nav.TButton", background=[("active", self.PANEL_ALT)], foreground=[("active", self.TEXT)])
        style.configure("NavActive.TButton", anchor="w", padding=(16, 11), background=self.ACCENT_DARK,
                        foreground=self.TEXT, font=("Segoe UI Semibold", 10))
        style.map("NavActive.TButton", background=[("active", self.ACCENT)])
        style.configure("Accent.TButton", background=self.ACCENT_DARK, foreground=self.TEXT,
                        font=("Segoe UI Semibold", 10))
        style.map("Accent.TButton", background=[("active", self.ACCENT), ("disabled", self.PANEL_ALT)])

    def _build_shell(self) -> None:
        header = ttk.Frame(self, padding=(24, 18))
        header.pack(fill="x")
        ttk.Label(header, text="NEURO TRAINING STUDIO", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text=f"ЛОКАЛЬНО  •  v{__version__}", style="Muted.TLabel").pack(side="right", pady=(8, 0))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        sidebar = ttk.Frame(body, style="Sidebar.TFrame", width=220, padding=(12, 14))
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        ttk.Label(sidebar, text="РАБОЧИЙ ПРОЦЕСС", style="Sidebar.TLabel",
                  font=("Segoe UI Semibold", 9)).pack(anchor="w", padx=4, pady=(0, 10))
        self._nav_buttons: dict[str, ttk.Button] = {}
        for section in SECTIONS:
            button = ttk.Button(sidebar, text=section.title, style="Nav.TButton",
                                command=lambda key=section.key: self.show_section(key))
            button.pack(fill="x", pady=2)
            self._nav_buttons[section.key] = button

        sidebar_spacer = ttk.Frame(sidebar, style="Sidebar.TFrame")
        sidebar_spacer.pack(fill="both", expand=True)
        self._gpu_summary = ttk.Label(sidebar, text="GPU: ещё не проверен", style="Sidebar.TLabel",
                                      foreground=self.MUTED, wraplength=190, justify="left")
        self._gpu_summary.pack(anchor="w", padx=4, pady=(8, 4))
        ttk.Label(sidebar, text="Этапы 1–9 реализованы\nНужна проверка на ПК", style="Sidebar.TLabel",
                  foreground=self.MUTED).pack(anchor="w", padx=4, pady=(10, 0))

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        workspace_bar = ttk.Frame(right, padding=(24, 12))
        workspace_bar.pack(fill="x")
        ttk.Label(workspace_bar, text="Workspace", style="Muted.TLabel").pack(anchor="w")
        workspace_row = ttk.Frame(workspace_bar)
        workspace_row.pack(fill="x", pady=(4, 0))
        self._workspace_label = ttk.Label(workspace_row, text=str(self.workspace.root), style="Muted.TLabel")
        self._workspace_label.pack(side="left", fill="x", expand=True)
        ttk.Button(workspace_row, text="Выбрать workspace…", command=self.choose_workspace).pack(side="right")

        container = ttk.Frame(right)
        container.pack(fill="both", expand=True)
        self._canvas = tk.Canvas(container, bg=self.BG, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=self._canvas.yview)
        self._canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.content = ttk.Frame(self._canvas, padding=(28, 12, 28, 24))
        self._content_window = self._canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.content.bind("<Configure>", lambda _event: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>", lambda event: self._canvas.itemconfigure(self._content_window, width=event.width))
        self._canvas.bind("<MouseWheel>", self._on_mousewheel)
        self._canvas.bind("<Button-4>", lambda _event: self._canvas.yview_scroll(-1, "units"))
        self._canvas.bind("<Button-5>", lambda _event: self._canvas.yview_scroll(1, "units"))

    def _on_mousewheel(self, event: tk.Event) -> None:
        self._canvas.yview_scroll(-int(event.delta / 120), "units")

    def _reset_scroll(self) -> None:
        self._canvas.yview_moveto(0)

    def show_section(self, key: str, *, save: bool = True) -> None:
        """Navigate without starting any task."""
        if key not in SECTION_BY_KEY:
            raise ValueError(f"unknown section: {key}")
        self.current_section = key
        section = SECTION_BY_KEY[key]
        for name, button in self._nav_buttons.items():
            button.configure(style="NavActive.TButton" if name == key else "Nav.TButton")
        if self._current_view is not None and hasattr(self._current_view, "close"):
            self._current_view.close()
        for child in self.content.winfo_children():
            child.destroy()
        self._hardware_details = None
        self._hardware_button = None
        self._current_view = None

        if key in ("recordings", "processing", "dataset", "training", "testing", "export", "voice"):
            module = __import__(f"neuro_trainer.views.{key}", fromlist=["build"])
            self._current_view = module.build(self, self.content)
            self._reset_scroll()
            if save:
                self._save_state()
            return

        ttk.Label(self.content, text=section.stage.upper(), style="Stage.TLabel").pack(anchor="w")
        ttk.Label(self.content, text=section.title, style="SectionTitle.TLabel").pack(anchor="w", pady=(3, 8))
        ttk.Label(self.content, text=section.description, style="Muted.TLabel",
                  font=("Segoe UI", 11)).pack(anchor="w", pady=(0, 20))

        card = ttk.Frame(self.content, style="Panel.TFrame", padding=20)
        card.pack(fill="x")
        ttk.Label(card, text="ПОКА НЕ РЕАЛИЗОВАНО", style="Panel.TLabel",
                  font=("Segoe UI Semibold", 10), foreground=self.ACCENT).pack(anchor="w")
        ttk.Label(card, text=section.planned, style="PanelMuted.TLabel", wraplength=690,
                  justify="left").pack(anchor="w", pady=(8, 0))
        ttk.Label(card, text="Эта панель появится после завершения предыдущих этапов; сейчас никакие задачи не запускаются.",
                  style="PanelMuted.TLabel", wraplength=690, justify="left").pack(anchor="w", pady=(12, 0))

        if key == "training":
            self._build_hardware_card()
        if key == "export":
            note = ttk.Frame(self.content, style="Panel.TFrame", padding=20)
            note.pack(fill="x", pady=(14, 0))
            ttk.Label(note, text="Важно для совместимости", style="Panel.TLabel",
                      font=("Segoe UI Semibold", 11)).pack(anchor="w")
            ttk.Label(note,
                      text="Qwen3-8B — текстовая модель. Старый mmproj от Qwen3.8 использовать с ней нельзя. "
                           "Поэтому будущий экспорт сначала проверяется отдельно: inference, reasoning, ACT/DELAY и существующий CALL-протокол.",
                      style="PanelMuted.TLabel", wraplength=690, justify="left").pack(anchor="w", pady=(8, 0))
        self._reset_scroll()
        if save:
            self._save_state()

    def _build_hardware_card(self) -> None:
        card = ttk.Frame(self.content, style="Panel.TFrame", padding=20)
        card.pack(fill="x", pady=(14, 0))
        row = ttk.Frame(card, style="Panel.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Оборудование этого компьютера", style="Panel.TLabel",
                  font=("Segoe UI Semibold", 11)).pack(side="left")
        self._hardware_button = ttk.Button(row, text="Обновить", command=self.refresh_hardware)
        self._hardware_button.pack(side="right")
        self._hardware_details = ttk.Label(card, text=self._hardware_text(), style="PanelMuted.TLabel",
                                           justify="left", wraplength=690)
        self._hardware_details.pack(anchor="w", pady=(10, 0))
        ttk.Label(card,
                  text="Это только чтение информации. Проверка конкретной QLoRA-конфигурации будет добавлена на этапе 6.",
                  style="PanelMuted.TLabel", wraplength=690, justify="left").pack(anchor="w", pady=(12, 0))

    def _hardware_text(self) -> str:
        info = self.hardware_info
        if info is None:
            return "Сведения ещё не получены."
        gib = lambda value: "неизвестно" if value is None else f"{value / 1024:.1f} ГБ"
        lines = [
            f"ОС: {info.os_name} {info.os_version}",
            f"Python: {info.python_version}",
            f"RAM: всего {gib(info.ram_total_mib)}; доступно {gib(info.ram_available_mib)}",
            f"Свободно на диске workspace: {gib(info.disk_free_mib)}",
        ]
        if info.gpu is None:
            lines.append("NVIDIA GPU: не найдена или nvidia-smi недоступен")
        else:
            vram = "неизвестно" if info.gpu.vram_mib is None else f"{info.gpu.vram_mib} МиБ"
            lines.append(f"GPU: {info.gpu.name}; VRAM {vram}; драйвер {info.gpu.driver or 'неизвестен'}")
        return "\n".join(lines)

    def refresh_hardware(self) -> None:
        """Probe in a daemon thread so a slow nvidia-smi does not freeze the window."""
        if self._hardware_busy or self._closing:
            return
        self._hardware_busy = True
        self._hardware_generation += 1
        generation = self._hardware_generation
        if self._hardware_button is not None:
            self._hardware_button.state(["disabled"])
        if self._hardware_details is not None:
            self._hardware_details.configure(text="Определяю оборудование…")
        root = self.workspace.root

        def work() -> None:
            info = detect_hardware(root)
            try:
                self.after(0, lambda: self._apply_hardware(generation, info))
            except tk.TclError:
                pass

        threading.Thread(target=work, name="hardware-probe", daemon=True).start()

    def _apply_hardware(self, generation: int, info: HardwareInfo) -> None:
        if generation != self._hardware_generation or self._closing:
            return
        self.hardware_info = info
        self._hardware_busy = False
        if info.gpu is None:
            self._gpu_summary.configure(text="GPU: NVIDIA не найден\nили nvidia-smi недоступен")
        else:
            vram = "?" if info.gpu.vram_mib is None else f"{info.gpu.vram_mib / 1024:.1f} ГБ"
            self._gpu_summary.configure(text=f"GPU: {info.gpu.name}\nVRAM: {vram}")
        if self._hardware_details is not None:
            self._hardware_details.configure(text=self._hardware_text())
        if self._hardware_button is not None:
            self._hardware_button.state(["!disabled"])

    def set_workspace(self, root: Path) -> None:
        """Switch the destination without moving or deleting the old workspace."""
        new_workspace = Workspace(root.expanduser().resolve()).ensure()
        self.tasks.close()
        self.workspace = new_workspace
        self.library = RecordingLibrary(new_workspace)
        self.tasks = TaskManager(new_workspace)
        self.transcript_store = TranscriptStore(self.library)
        self._workspace_label.configure(text=str(new_workspace.root))
        self.hardware_info = None
        self._save_state()
        if self.current_section == "training":
            self.show_section("training", save=False)
        if self._hardware_probe_enabled:
            self.refresh_hardware()

    def choose_workspace(self) -> None:
        selected = filedialog.askdirectory(parent=self, title="Выберите папку workspace",
                                           initialdir=str(self.workspace.root))
        if not selected:
            return
        try:
            self.set_workspace(Path(selected))
        except WorkspaceError as exc:
            messagebox.showerror("Не удалось выбрать workspace", str(exc), parent=self)

    def _save_state(self) -> None:
        self.state["last_section"] = self.current_section
        self.state["workspace"] = str(self.workspace.root)
        self.workspace.save_state(self.state)

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._hardware_generation += 1
        try:
            self._save_state()
        except WorkspaceError:
            pass
        if self._current_view is not None and hasattr(self._current_view, "close"):
            self._current_view.close()
        self.tasks.close()
        self.destroy()


def main() -> None:
    app = TrainerApp()
    app.mainloop()
