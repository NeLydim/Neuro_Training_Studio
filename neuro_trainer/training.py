"""Qwen3-8B QLoRA configuration and child-process control."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .hardware import HardwareInfo
from .storage import sha256_file, write_json
from .tasks import TaskContext
from .workspace import Workspace


@dataclass
class TrainingConfig:
    dataset_dir: str
    output_dir: str
    python: str = sys.executable
    base_model: str = "Qwen/Qwen3-8B"
    base_revision: str = ""
    max_seq_length: int = 2048
    batch_size: int = 1
    gradient_accumulation: int = 8
    lora_rank: int = 16
    lora_alpha: int = 32
    learning_rate: float = 1e-4
    epochs: float = 1.0
    max_examples: int = 2000
    save_steps: int = 100
    bf16: bool = True
    resume: str = ""

    def validate(self, *, allow_large: bool = False) -> None:
        dataset = Path(self.dataset_dir)
        if not (dataset / "train.jsonl").is_file():
            raise ValueError("В выбранной папке нет train.jsonl")
        count = count_jsonl(dataset / "train.jsonl")
        if count == 0:
            raise ValueError("train.jsonl пуст")
        if count > 2000 and not allow_large:
            raise ValueError(f"В датасете {count} примеров. Для первого запуска разрешено до 2000; подтвердите большой запуск отдельно")
        if not Path(self.python).is_file():
            raise ValueError("Укажите python.exe изолированного Unsloth-окружения")
        if self.max_seq_length < 512 or self.batch_size != 1 or self.gradient_accumulation < 1:
            raise ValueError("Некорректные параметры контекста или batch")
        if self.lora_rank < 1 or self.lora_alpha < 1 or not 0 < self.learning_rate < 1 or not 0 < self.epochs <= 10:
            raise ValueError("Некорректные LoRA/learning rate/epochs")
        if self.resume and not Path(self.resume).is_dir():
            raise ValueError("Checkpoint для resume не найден")
        if not self.base_model.strip():
            raise ValueError("Не указана базовая модель")

    def fallback(self) -> "TrainingConfig":
        return replace(self, max_seq_length=1024, gradient_accumulation=16, lora_rank=8)

    def to_dict(self) -> dict:
        return asdict(self)


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def latest_checkpoint(output_dir: Path) -> str:
    candidates = []
    if output_dir.is_dir():
        for child in output_dir.iterdir():
            match = re.fullmatch(r"checkpoint-(\d+)", child.name)
            if match and child.is_dir():
                candidates.append((int(match.group(1)), str(child)))
    return max(candidates)[1] if candidates else ""


def hardware_warnings(info: HardwareInfo, config: TrainingConfig) -> list[str]:
    """Conservative warnings, never a guarantee that a configuration will fit."""
    warnings = []
    vram = info.gpu.vram_mib if info.gpu else None
    if info.gpu is None:
        warnings.append("NVIDIA GPU не обнаружена: QLoRA на CPU не предлагается")
    elif vram is None or vram < 12000:
        warnings.append("Свободная/общая VRAM не подтверждена или меньше 12 ГБ: используйте fallback 1024/rank 8")
    if info.ram_total_mib is not None and info.ram_total_mib < 24576:
        warnings.append("RAM меньше 24 ГБ: загрузка и merge могут не поместиться")
    if info.disk_free_mib is not None and info.disk_free_mib < 40960:
        warnings.append("Свободного диска меньше 40 ГБ: веса, кеш и checkpoints могут не поместиться")
    if config.max_seq_length > 2048:
        warnings.append("Контекст больше 2048 на 16 ГБ следует сначала проверить на pilot")
    return warnings


class TrainingRunner:
    def __init__(self, workspace: Workspace, *, module: str = "neuro_trainer.workers.train_worker") -> None:
        self.workspace = workspace
        self.module = module

    def run(self, config: TrainingConfig, context: TaskContext, *, allow_large: bool = False) -> dict:
        config.validate(allow_large=allow_large)
        output = Path(config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        resolved = output / "training_config.json"
        data = config.to_dict()
        data["train_sha256"] = sha256_file(Path(config.dataset_dir) / "train.jsonl")
        eval_path = Path(config.dataset_dir) / "eval.jsonl"
        data["eval_sha256"] = sha256_file(eval_path) if eval_path.is_file() else ""
        write_json(resolved, data)
        cancel_file = self.workspace.state_dir / f"cancel-{context.record.id}.request"
        cancel_file.unlink(missing_ok=True)
        command = [config.python, "-m", self.module, "--config", str(resolved), "--cancel-file", str(cancel_file)]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
        env["HF_HOME"] = str(self.workspace.root / "models" / "hf")
        env["TOKENIZERS_PARALLELISM"] = "false"
        log_path = self.workspace.root / "logs" / f"training-{context.record.id}.log"
        process = None
        force_timer: threading.Timer | None = None

        def cooperative_cancel() -> None:
            cancel_file.write_text("stop", encoding="utf-8")
            nonlocal force_timer
            if process is not None:
                force_timer = threading.Timer(30, lambda: process.poll() is None and process.terminate())
                force_timer.daemon = True
                force_timer.start()

        context.set_cancel_handler(cooperative_cancel)
        try:
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, env=env)
                context.register_process(process)
                assert process.stdout is not None
                for raw in process.stdout:
                    line = raw.decode("utf-8", errors="replace").strip()
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    kind = event.get("event")
                    if kind == "progress":
                        context.progress(float(event.get("value", 0)), str(event.get("message", "Обучение"))
                                         + (f"; loss {event['loss']}" if event.get("loss") is not None else ""))
                    elif kind == "error":
                        raise RuntimeError(str(event.get("message", "Ошибка обучения")))
                code = process.wait()
                context.unregister_process()
            context.check_cancelled()
            if code != 0:
                raise RuntimeError(f"Training worker завершился с ошибкой {code}. Подробности: {log_path}")
        finally:
            context.set_cancel_handler(None)
            context.unregister_process()
            if force_timer is not None:
                force_timer.cancel()
            if process is not None and process.stdout is not None:
                process.stdout.close()
            cancel_file.unlink(missing_ok=True)
        adapter = output / "adapter"
        if not adapter.is_dir():
            raise RuntimeError("Worker завершился, но папка adapter не создана")
        return {"output_dir": str(output), "adapter_dir": str(adapter), "resume": latest_checkpoint(output)}
