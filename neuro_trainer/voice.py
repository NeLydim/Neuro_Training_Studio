"""Optional isolated F5-TTS zero-shot generation; no RVC and no voice fine-tuning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .storage import write_json
from .tasks import TaskContext
from .workspace import Workspace


class F5Runner:
    def __init__(self, workspace: Workspace, *, module: str = "neuro_trainer.workers.f5_worker") -> None:
        self.workspace = workspace
        self.module = module

    def generate(self, *, python: str, reference_audio: Path, reference_text: str, generated_text: str,
                 rights_confirmed: bool, context: TaskContext) -> dict:
        if not rights_confirmed:
            raise PermissionError("Подтвердите права на исходную запись и некоммерческое использование")
        if not reference_audio.is_file():
            raise ValueError("Референсное аудио не найдено")
        if not reference_text.strip() or not generated_text.strip():
            raise ValueError("Нужны точная расшифровка референса и текст для генерации")
        if not Path(python).is_file():
            raise ValueError("Укажите python.exe изолированного F5-TTS окружения")
        output = self.workspace.root / "voice" / f"zero-shot-{time.strftime('%Y%m%d-%H%M%S')}.wav"
        output.parent.mkdir(parents=True, exist_ok=True)
        config = {
            "model": "F5TTS_v1_Base", "reference_audio": str(reference_audio),
            "reference_text": reference_text.strip(), "generated_text": generated_text.strip(),
            "output": str(output), "unofficial": True,
        }
        config_path = self.workspace.state_dir / f"f5-{context.record.id}.json"
        write_json(config_path, config)
        command = [python, "-m", self.module, "--config", str(config_path)]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
        env["HF_HOME"] = str(self.workspace.root / "models" / "hf")
        log_path = self.workspace.root / "logs" / f"f5-{context.record.id}.log"
        process = None
        try:
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, env=env)
                context.register_process(process)
                assert process.stdout is not None
                for raw in process.stdout:
                    context.check_cancelled()
                    try:
                        event = json.loads(raw.decode("utf-8", errors="replace"))
                    except ValueError:
                        continue
                    if event.get("event") == "progress":
                        context.progress(float(event.get("value", 0)), str(event.get("message", "F5-TTS")))
                    elif event.get("event") == "error":
                        raise RuntimeError(str(event.get("message", "F5-TTS failed")))
                code = process.wait()
                context.unregister_process()
            context.check_cancelled()
            if code != 0:
                raise RuntimeError(f"F5-TTS завершился с ошибкой {code}. Подробности: {log_path}")
        finally:
            context.unregister_process()
            if process is not None and process.stdout is not None:
                process.stdout.close()
            config_path.unlink(missing_ok=True)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("F5-TTS не создал WAV")
        write_json(output.with_suffix(".json"), {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "unofficial": True,
            "model": "F5TTS_v1_Base", "mode": "zero_shot", "reference_audio": str(reference_audio),
            "reference_text": reference_text, "generated_text": generated_text,
            "license_note": "F5-TTS pretrained weights: CC-BY-NC; check voice and recording permissions separately.",
        })
        context.progress(1.0, "WAV готов")
        return {"audio": str(output), "metadata": str(output.with_suffix(".json"))}
