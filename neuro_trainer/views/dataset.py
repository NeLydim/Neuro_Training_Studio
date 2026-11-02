"""Transcript correction and dataset export view."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ..dataset import SPEAKER_ROLES, export_dataset, make_examples
from ..protocol import validate_protocol_jsonl
from .common import card, header, tree


class DatasetView:
    def __init__(self, app, parent: ttk.Frame) -> None:
        self.app = app
        self.parent = parent
        self.segments = []
        self.recording_ids: dict[str, str] = {}
        header(parent, "Этап 5", "Датасет", "Сначала проверьте говорящих и текст. В assistant попадают только verified-реплики целевого персонажа.")

        controls = card(parent)
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="Запись", style="PanelMuted.TLabel").grid(row=0, column=0, sticky="w")
        self.recording = tk.StringVar()
        self.recording_box = ttk.Combobox(controls, textvariable=self.recording, state="readonly")
        self.recording_box.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        self.recording_box.bind("<<ComboboxSelected>>", lambda _event: self.load_segments())
        ttk.Label(controls, text="Персонаж", style="PanelMuted.TLabel").grid(row=0, column=2, sticky="e", padx=(12, 0))
        self.target = tk.StringVar(value="neuro")
        ttk.Combobox(controls, textvariable=self.target, values=("neuro", "evil"), state="readonly", width=10).grid(row=0, column=3, sticky="w", padx=(8, 0))
        ttk.Label(controls, text="Контекст, реплик", style="PanelMuted.TLabel").grid(row=0, column=4, sticky="e", padx=(12, 0))
        self.context_turns = tk.IntVar(value=3)
        ttk.Spinbox(controls, from_=0, to=5, textvariable=self.context_turns, width=5).grid(row=0, column=5, sticky="w", padx=(8, 0))

        body = card(parent)
        self.tree = tree(body, {
            "index": ("#", 45), "auto": ("ASR speaker", 110), "speaker": ("Назначено", 105),
            "verified": ("Verified", 75), "excluded": ("Exclude", 70), "text": ("Текст", 450),
        }, height=10)
        self.tree.bind("<<TreeviewSelect>>", lambda _event: self.select_segment())

        editor = card(parent)
        editor.columnconfigure(1, weight=1)
        ttk.Label(editor, text="Роль", style="PanelMuted.TLabel").grid(row=0, column=0, sticky="w")
        self.speaker = tk.StringVar()
        ttk.Combobox(editor, textvariable=self.speaker, values=SPEAKER_ROLES, state="readonly", width=14).grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.verified = tk.BooleanVar()
        self.excluded = tk.BooleanVar()
        ttk.Checkbutton(editor, text="Проверено вручную", variable=self.verified).grid(row=0, column=2, sticky="w", padx=(12, 0))
        ttk.Checkbutton(editor, text="Исключить", variable=self.excluded).grid(row=0, column=3, sticky="w", padx=(12, 0))
        self.text = tk.Text(editor, height=4, wrap="word", bg="#10141c", fg="#edf1f7", insertbackground="#edf1f7",
                            relief="flat", font=("Segoe UI", 10))
        self.text.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(8, 8))
        ttk.Button(editor, text="Сохранить исправление", style="Accent.TButton", command=self.save_segment).grid(row=2, column=0, columnspan=4, sticky="w")

        actions = card(parent)
        ttk.Button(actions, text="Посчитать примеры", command=self.preview).pack(side="left")
        ttk.Button(actions, text="Экспорт train.jsonl", style="Accent.TButton", command=self.export).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="Проверить protocol JSONL…", command=self.validate_protocol).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="General JSONL…", command=self.choose_general).pack(side="left", padx=(8, 0))
        self.general_path: Path | None = None
        self.protocol_path: Path | None = None
        self.summary = ttk.Label(actions, text="Общие instruct-примеры: не выбраны (0% по умолчанию)", style="PanelMuted.TLabel",
                                 wraplength=780, justify="left")
        self.summary.pack(anchor="w", pady=(10, 0))
        self.refresh_recordings()

    def refresh_recordings(self) -> None:
        records = [record for record in self.app.library.list() if record.transcript_path]
        self.recording_ids = {f"{record.title} — {record.id[:8]}": record.id for record in records}
        self.recording_box.configure(values=list(self.recording_ids))
        if records and self.recording.get() not in self.recording_ids:
            self.recording.set(next(iter(self.recording_ids)))
            self.load_segments()

    def load_segments(self) -> None:
        recording_id = self.recording_ids.get(self.recording.get())
        if not recording_id:
            return
        try:
            self.segments = self.app.transcript_store.load(recording_id)
        except ValueError as exc:
            messagebox.showerror("Не удалось открыть расшифровку", str(exc), parent=self.parent)
            return
        self.tree.delete(*self.tree.get_children())
        for segment in self.segments:
            self.tree.insert("", "end", iid=segment.id, values=(
                segment.index + 1, segment.auto_speaker, segment.speaker,
                "да" if segment.verified else "нет", "да" if segment.excluded else "нет", segment.text))

    def select_segment(self) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        segment = next((item for item in self.segments if item.id == selected[0]), None)
        if segment is None:
            return
        self.speaker.set(segment.speaker)
        self.verified.set(segment.verified)
        self.excluded.set(segment.excluded)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", segment.text)

    def save_segment(self) -> None:
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("Выберите реплику", "Выберите строку для исправления.", parent=self.parent)
            return
        recording_id = self.recording_ids[self.recording.get()]
        segment = self.app.transcript_store.update(
            recording_id, selected[0], text=self.text.get("1.0", "end-1c").strip(),
            speaker=self.speaker.get(), verified=self.verified.get(), excluded=self.excluded.get())
        self.tree.item(selected[0], values=(
            segment.index + 1, segment.auto_speaker, segment.speaker,
            "да" if segment.verified else "нет", "да" if segment.excluded else "нет", segment.text))
        self.segments = self.app.transcript_store.load(recording_id)

    def _all_examples(self):
        examples = []
        skipped = duplicates = 0
        for record in self.app.library.list():
            if not record.transcript_path:
                continue
            segments = self.app.transcript_store.load(record.id)
            made, skipped_now, duplicates_now = make_examples(
                segments, target=self.target.get(), context_turns=self.context_turns.get())
            examples.extend(made)
            skipped += skipped_now
            duplicates += duplicates_now
        return examples, skipped, duplicates

    def preview(self) -> None:
        examples, skipped, duplicates = self._all_examples()
        recordings = len({example.recording_id for example in examples})
        self.summary.configure(text=f"Готово к экспорту: {len(examples)} примеров из {recordings} стримов. "
                                    f"Пропущено: {skipped}; дубликаты: {duplicates}. "
                                    f"General: {self.general_path or 'не выбран'}")

    def choose_general(self) -> None:
        selected = filedialog.askopenfilename(parent=self.parent, title="General instruction JSONL",
                                              filetypes=[("JSONL", "*.jsonl"), ("All files", "*")])
        if selected:
            self.general_path = Path(selected)
            self.summary.configure(text=f"General: {self.general_path} (до 10% при экспорте)")

    def export(self) -> None:
        examples, skipped, duplicates = self._all_examples()
        if not examples:
            messagebox.showinfo("Нет проверенных примеров", "Назначьте целевого персонажа и отметьте его реплики как verified.",
                                parent=self.parent)
            return
        if len(examples) < 100 and not messagebox.askyesno(
                "Очень маленький датасет",
                f"Сейчас только {len(examples)} примеров. Для пилота рекомендовано 1000–2000. Экспортировать для технического теста?",
                parent=self.parent):
            return
        try:
            result = export_dataset(self.app.workspace, examples, name=f"{self.target.get()}-pilot",
                                    general_path=self.general_path, protocol_path=self.protocol_path,
                                    skipped=skipped, duplicates=duplicates)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Не удалось экспортировать датасет", str(exc), parent=self.parent)
            return
        warning = "\n".join(result.warnings)
        messagebox.showinfo("Датасет экспортирован",
                            f"Train: {result.train_count}\nEval: {result.eval_count}\n\n{result.output_dir}\n{warning}", parent=self.parent)
        self.app.state["last_dataset"] = str(result.output_dir)
        self.app._save_state()

    def validate_protocol(self) -> None:
        selected = filedialog.askopenfilename(parent=self.parent, title="Neuro protocol JSONL",
                                              filetypes=[("JSONL", "*.jsonl"), ("All files", "*")])
        if not selected:
            return
        try:
            count = validate_protocol_jsonl(Path(selected))
        except ValueError as exc:
            messagebox.showerror("Protocol JSONL не прошёл проверку", str(exc), parent=self.parent)
            return
        self.protocol_path = Path(selected)
        self.summary.configure(text=f"Protocol: {self.protocol_path} ({count} примеров будет добавлено в train)")
        messagebox.showinfo("Protocol JSONL проверен", f"Корректных Neuro protocol-примеров: {count}. Они будут добавлены в train при экспорте.", parent=self.parent)


def build(app, parent: ttk.Frame) -> DatasetView:
    return DatasetView(app, parent)
