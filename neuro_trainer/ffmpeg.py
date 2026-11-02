"""FFmpeg integration for real audio extraction with progress and cancellation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from .recordings import Recording, RecordingLibrary
from .tasks import TaskContext


class FFmpegTools:
    def __init__(self, ffmpeg: str | None = None, ffprobe: str | None = None) -> None:
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg") or "ffmpeg"
        self.ffprobe = ffprobe or shutil.which("ffprobe") or "ffprobe"

    def probe_duration(self, path: Path) -> float | None:
        try:
            result = subprocess.run(
                [self.ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if result.returncode != 0:
                return None
            duration = float(json.loads(result.stdout)["format"]["duration"])
            return duration if duration >= 0 else None
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            return None

    def extract(self, library: RecordingLibrary, recording_id: str, context: TaskContext) -> dict:
        """Create a 16 kHz mono PCM WAV, preserving the imported source."""
        recording = library.get(recording_id)
        if recording is None:
            raise ValueError("Запись не найдена")
        source = library.file_for(recording)
        if not source.is_file():
            raise ValueError("Импортированный файл записи отсутствует")
        duration = self.probe_duration(source)
        if duration is not None:
            library.update(recording_id, duration_s=duration)
        target = library.workspace.root / "audio" / f"{recording_id}.wav"
        temporary = target.with_name(target.stem + ".partial.wav")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary.unlink(missing_ok=True)
        log_path = library.workspace.root / "logs" / f"ffmpeg-{recording_id}.log"
        command = [
            self.ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(source),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            "-progress", "pipe:1", "-nostats", str(temporary),
        ]
        process = None
        try:
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
                context.register_process(process)
                assert process.stdout is not None
                for raw in process.stdout:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line.startswith("out_time_ms=") and duration:
                        try:
                            seconds = int(line.split("=", 1)[1]) / 1_000_000
                            context.progress(min(0.99, seconds / duration), f"Извлечение: {seconds:.0f} / {duration:.0f} с")
                        except ValueError:
                            pass
                    context.check_cancelled()
                code = process.wait()
                context.unregister_process()
            context.check_cancelled()
            if code != 0:
                raise RuntimeError(f"FFmpeg завершился с ошибкой {code}. Подробности: {log_path}")
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError("FFmpeg не создал аудиодорожку")
            os.replace(temporary, target)
        finally:
            context.unregister_process()
            if process is not None and process.stdout is not None:
                process.stdout.close()
            temporary.unlink(missing_ok=True)
        relative = str(target.relative_to(library.workspace.root))
        library.update(recording_id, status="audio_ready", audio_path=relative, error="")
        context.progress(1.0, "Аудиодорожка готова")
        return {"recording_id": recording_id, "audio_path": relative}
