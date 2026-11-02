"""Small shared view helpers."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


def header(parent: tk.Widget, stage: str, title: str, description: str) -> None:
    ttk.Label(parent, text=stage.upper(), style="Stage.TLabel").pack(anchor="w")
    ttk.Label(parent, text=title, style="SectionTitle.TLabel").pack(anchor="w", pady=(3, 8))
    ttk.Label(parent, text=description, style="Muted.TLabel", font=("Segoe UI", 11)).pack(anchor="w", pady=(0, 16))


def card(parent: tk.Widget, padding: int = 16) -> ttk.Frame:
    frame = ttk.Frame(parent, style="Panel.TFrame", padding=padding)
    frame.pack(fill="x", pady=(0, 12))
    return frame


def tree(parent: tk.Widget, columns: dict[str, tuple[str, int]], *, height: int = 10) -> ttk.Treeview:
    widget = ttk.Treeview(parent, columns=list(columns), show="headings", height=height, selectmode="extended")
    for key, (title, width) in columns.items():
        widget.heading(key, text=title)
        widget.column(key, width=width, anchor="w", stretch=True)
    widget.pack(fill="both", expand=True)
    return widget
