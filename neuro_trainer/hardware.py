"""Read-only hardware detection with no ML or WMI dependency."""

from __future__ import annotations

import csv
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class GPUInfo:
    name: str
    vram_mib: int | None
    driver: str


@dataclass(frozen=True)
class HardwareInfo:
    os_name: str
    os_version: str
    python_version: str
    ram_total_mib: int | None
    ram_available_mib: int | None
    disk_free_mib: int | None
    gpu: GPUInfo | None


def parse_nvidia_smi(text: str) -> GPUInfo | None:
    """Parse one CSV row from the bounded nvidia-smi query used by detect_gpu."""
    rows = list(csv.reader(text.strip().splitlines()))
    if len(rows) != 1 or len(rows[0]) != 3:
        return None
    name, memory, driver = (value.strip() for value in rows[0])
    try:
        vram_mib = int(float(memory))
    except ValueError:
        return None
    if not name:
        return None
    return GPUInfo(name=name, vram_mib=vram_mib, driver=driver)


def detect_gpu() -> GPUInfo | None:
    """Return the first NVIDIA GPU or None; never install or start anything."""
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=4, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return parse_nvidia_smi(result.stdout)


def _memory_windows() -> tuple[int | None, int | None]:
    """Read RAM through the small Win32 API, avoiding a slow WMI dependency."""
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("memory_load", ctypes.c_ulong),
            ("total_physical", ctypes.c_ulonglong),
            ("available_physical", ctypes.c_ulonglong),
            ("total_page_file", ctypes.c_ulonglong),
            ("available_page_file", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("available_virtual", ctypes.c_ulonglong),
            ("available_extended_virtual", ctypes.c_ulonglong),
        ]

    try:
        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None, None
        mib = 1024 * 1024
        return int(status.total_physical // mib), int(status.available_physical // mib)
    except (OSError, AttributeError, ValueError):
        return None, None


def _memory_posix() -> tuple[int | None, int | None]:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES")
        available = os.sysconf("SC_AVPHYS_PAGES")
        mib = 1024 * 1024
        return int(page_size * total // mib), int(page_size * available // mib)
    except (OSError, ValueError, AttributeError):
        return None, None


def memory_info() -> tuple[int | None, int | None]:
    return _memory_windows() if os.name == "nt" else _memory_posix()


def detect_hardware(root: Path | None = None, *, gpu_probe: Callable[[], GPUInfo | None] = detect_gpu) -> HardwareInfo:
    """Collect a best-effort snapshot; unknown values remain None, never fabricated."""
    total_ram, available_ram = memory_info()
    disk_free: int | None
    try:
        target = (root or Path.cwd()).resolve()
        existing = target if target.exists() else Path.cwd()
        disk_free = int(shutil.disk_usage(existing).free // (1024 * 1024))
    except OSError:
        disk_free = None
    try:
        gpu = gpu_probe()
    except Exception:
        gpu = None
    return HardwareInfo(
        os_name=platform.system() or os.name,
        os_version=platform.version(),
        python_version=sys.version.split()[0],
        ram_total_mib=total_ram,
        ram_available_mib=available_ram,
        disk_free_mib=disk_free,
        gpu=gpu,
    )
