"""WhisperX subprocess integration with no ML dependency in the desktop process."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .recordings import RecordingLibrary
from .tasks import TaskContext


@dataclass
class WhisperXConfig:
    python: str = sys.executable
    model: str = "large-v2"
    language: str = "en"
    device: str = "cpu"
    compute_type: str = "int8"
    batch_size: int = 8
    diarize: bool = True


class WhisperXRunner:
    def __init__(self, config: WhisperXConfig, *, module: str = "neuro_trainer.workers.whisperx_worker") -> None:
        self.config = config
        self.module = module

    def transcribe(self, library: RecordingLibrary, recording_id: str, context: TaskContext, *,
                   hf_token: str = "") -> dict:
        record = library.get(recording_id)
        if record is None:
            raise ValueError("Запись не найдена")
        if not record.audio_path:
            raise ValueError("Сначала извлеките аудиодорожку через FFmpeg")
        audio = library.workspace.root / record.audio_path
        if not audio.is_file():
            raise ValueError(f"Аудиодорожка не найдена: {audio}")
        if not Path(self.config.python).is_file():
            raise ValueError("Укажите python.exe изолированного окружения WhisperX")
        output = library.workspace.root / "transcripts" / f"{recording_id}.json"
        temporary = output.with_name(output.stem + ".partial.json")
        temporary.unlink(missing_ok=True)
        cancel_file = library.workspace.root / "state" / f"cancel-{recording_id}.request"
        cancel_file.unlink(missing_ok=True)
        command = [
            self.config.python, "-m", self.module,
            "--audio", str(audio), "--output", str(output),
            "--model", self.config.model, "--language", self.config.language,
            "--device", self.config.device, "--compute-type", self.config.compute_type,
            "--batch-size", str(self.config.batch_size), "--cancel-file", str(cancel_file),
        ]
        if self.config.diarize:
            command.append("--diarize")
        env = os.environ.copy()
        project_root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
        if hf_token:
            env["HF_TOKEN"] = hf_token
        log_path = library.workspace.root / "logs" / f"whisperx-{recording_id}.log"
        process = None
        try:
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, env=env)
                context.register_process(process)
                assert process.stdout is not None
                for raw in process.stdout:
                    context.check_cancelled()
                    line = raw.decode("utf-8", errors="replace").strip()
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get("event") == "progress":
                        context.progress(float(event.get("value", 0)), str(event.get("message", "WhisperX")))
                    elif event.get("event") == "error":
                        raise RuntimeError(str(event.get("message", "WhisperX failed")))
                code = process.wait()
                context.unregister_process()
            context.check_cancelled()
            if code != 0:
                raise RuntimeError(f"WhisperX завершился с ошибкой {code}. Подробности: {log_path}")
            if not output.is_file():
                raise RuntimeError("WhisperX не создал JSON с расшифровкой")
        finally:
            context.unregister_process()
            if process is not None and process.stdout is not None:
                process.stdout.close()
            temporary.unlink(missing_ok=True)
            cancel_file.unlink(missing_ok=True)
        relative = str(output.relative_to(library.workspace.root))
        library.update(recording_id, status="transcribed", transcript_path=relative, error="")
        context.progress(1.0, "Расшифровка сохранена")
        return {"recording_id": recording_id, "transcript_path": relative}
