"""Single public YouTube video import through an isolated yt-dlp executable."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .recordings import MEDIA_EXTENSIONS, RecordingLibrary
from .storage import write_json
from .tasks import TaskContext


_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def validate_youtube_url(value: str) -> str:
    """Accept one public YouTube video URL, never a channel or a generic downloader target."""
    url = value.strip()
    if not url:
        raise ValueError("Вставьте ссылку на видео YouTube")
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().removeprefix("www.")
    if parts.scheme not in ("https", "http") or host not in ("youtube.com", "m.youtube.com", "youtu.be"):
        raise ValueError("Поддерживаются только ссылки youtube.com и youtu.be")
    if parts.username or parts.password:
        raise ValueError("Ссылка не должна содержать логин или пароль")
    video_id = ""
    if host == "youtu.be":
        video_id = parts.path.strip("/").split("/")[0]
    elif parts.path == "/watch":
        video_id = parse_qs(parts.query).get("v", [""])[0]
    elif parts.path.startswith("/shorts/") or parts.path.startswith("/live/"):
        video_id = parts.path.strip("/").split("/")[1] if len(parts.path.strip("/").split("/")) > 1 else ""
    if not _VIDEO_ID.fullmatch(video_id or ""):
        raise ValueError("Нужна ссылка на одно видео, а не на канал или плейлист")
    return url


@dataclass
class VideoMetadata:
    url: str
    video_id: str
    title: str
    uploader: str
    duration_s: float | None
    estimated_bytes: int | None
    availability: str
    is_live: bool
    age_limit: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_download_bytes(info: dict[str, Any]) -> int | None:
    """Conservative rough estimate from the largest known separate video and audio streams."""
    direct = info.get("filesize") or info.get("filesize_approx")
    if isinstance(direct, (int, float)) and direct > 0:
        return int(direct)
    video_sizes = []
    audio_sizes = []
    for item in info.get("formats") or []:
        if not isinstance(item, dict):
            continue
        size = item.get("filesize") or item.get("filesize_approx")
        if not isinstance(size, (int, float)) or size <= 0:
            continue
        if item.get("vcodec") not in (None, "none"):
            video_sizes.append(int(size))
        elif item.get("acodec") not in (None, "none"):
            audio_sizes.append(int(size))
    if video_sizes or audio_sizes:
        return (max(video_sizes) if video_sizes else 0) + (max(audio_sizes) if audio_sizes else 0)
    return None


def metadata_from_dict(url: str, info: dict[str, Any]) -> VideoMetadata:
    if info.get("_type") == "playlist":
        raise ValueError("Плейлисты не скачиваются: вставьте ссылку на одно видео")
    availability = str(info.get("availability") or "public")
    if availability not in ("public", "unlisted"):
        raise ValueError(f"Видео недоступно без авторизации: {availability}")
    is_live = bool(info.get("is_live")) or info.get("live_status") in ("is_live", "is_upcoming")
    if is_live:
        raise ValueError("Прямой эфир или премьера не скачиваются; используйте завершённую запись")
    age_limit = int(info.get("age_limit") or 0)
    if age_limit > 0:
        raise ValueError("Возрастное ограничение не обходим; выберите другую запись")
    video_id = str(info.get("id") or "")
    if not _VIDEO_ID.fullmatch(video_id):
        raise ValueError("yt-dlp вернул некорректный ID видео")
    return VideoMetadata(
        url=url,
        video_id=video_id,
        title=str(info.get("title") or f"YouTube {video_id}")[:300],
        uploader=str(info.get("uploader") or info.get("channel") or "")[:200],
        duration_s=float(info["duration"]) if isinstance(info.get("duration"), (int, float)) else None,
        estimated_bytes=estimate_download_bytes(info),
        availability=availability,
        is_live=is_live,
        age_limit=age_limit,
    )


class YtDlpRunner:
    def __init__(self, executable: str | list[str] | None = None) -> None:
        self.executable = executable or shutil.which("yt-dlp") or "yt-dlp"

    def _prefix(self) -> list[str]:
        return self.executable if isinstance(self.executable, list) else [self.executable]

    @staticmethod
    def _safe_options() -> list[str]:
        return [
            "--ignore-config", "--no-update", "--no-cookies", "--no-cookies-from-browser",
            "--no-playlist", "--no-color",
        ]

    def probe(self, url: str) -> VideoMetadata:
        url = validate_youtube_url(url)
        command = [*self._prefix(), *self._safe_options(), "--dump-single-json", url]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        except FileNotFoundError as exc:
            raise RuntimeError("yt-dlp не найден. Установите его или укажите путь к исполняемому файлу") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("yt-dlp не ответил на запрос метаданных за 120 секунд") from exc
        if result.returncode != 0:
            raise RuntimeError("yt-dlp не смог прочитать видео: " + (result.stderr.strip()[-1200:] or "неизвестная ошибка"))
        lines = [line for line in result.stdout.strip().splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("yt-dlp не вернул метаданные")
        try:
            info = json.loads(lines[-1])
        except ValueError as exc:
            raise RuntimeError("Не удалось разобрать JSON метаданных yt-dlp") from exc
        return metadata_from_dict(url, info)

    def download(self, metadata: VideoMetadata, library: RecordingLibrary, context: TaskContext) -> dict:
        download_dir = library.workspace.root / "recordings" / "downloads"
        download_dir.mkdir(parents=True, exist_ok=True)
        template = str(download_dir / "%(id)s.%(ext)s")
        command = [
            *self._prefix(), *self._safe_options(),
            "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
            "--merge-output-format", "mp4", "--newline",
            "--progress-template", "download:BYTES:%(progress.downloaded_bytes)s/%(progress.total_bytes)s/%(progress.total_bytes_estimate)s",
            "--print", "after_move:filepath", "--no-simulate",
            "-o", template, metadata.url,
        ]
        log_path = library.workspace.root / "logs" / f"youtube-{metadata.video_id}.log"
        process = None
        downloaded_path: Path | None = None
        try:
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
                context.register_process(process)
                assert process.stdout is not None
                for raw in process.stdout:
                    context.check_cancelled()
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line.startswith("BYTES:"):
                        parts = line.removeprefix("BYTES:").split("/")
                        try:
                            downloaded = int(parts[0])
                            total = int(parts[1]) if parts[1].isdigit() else 0
                            estimate = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
                            size = total or estimate
                            if size > 0:
                                context.progress(min(0.95, downloaded / size), f"Скачано {downloaded / 1024 ** 2:.1f} из {size / 1024 ** 2:.1f} МБ")
                        except (ValueError, IndexError):
                            pass
                    elif line and not line.startswith("["):
                        candidate = Path(line)
                        if candidate.suffix.lower() in MEDIA_EXTENSIONS:
                            downloaded_path = candidate
                code = process.wait()
                context.unregister_process()
            context.check_cancelled()
            if code != 0:
                raise RuntimeError(f"yt-dlp завершился с ошибкой {code}. Подробности: {log_path}")
        finally:
            context.unregister_process()
            if process is not None and process.stdout is not None:
                process.stdout.close()
        if downloaded_path is None or not downloaded_path.is_file():
            candidates = [path for path in download_dir.glob(f"{metadata.video_id}.*") if path.suffix.lower() in MEDIA_EXTENSIONS]
            downloaded_path = max(candidates, key=lambda path: path.stat().st_size, default=None)
        if downloaded_path is None or not downloaded_path.is_file():
            raise RuntimeError("yt-dlp завершился, но медиафайл не найден")
        record = library.add([downloaded_path])[0]
        record = library.update(
            record.id,
            title=metadata.title,
            source_name=f"youtube-{metadata.video_id}",
            source_url=metadata.url,
            uploader=metadata.uploader,
            duration_s=metadata.duration_s,
        )
        write_json(library.workspace.root / "recordings" / f"{record.id}.source.json", metadata.to_dict())
        downloaded_path.unlink(missing_ok=True)
        context.progress(1.0, "Видео импортировано")
        return {"recording_id": record.id, "title": record.title, "source_url": metadata.url}
