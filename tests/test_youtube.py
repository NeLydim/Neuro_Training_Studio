from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from neuro_trainer.recordings import RecordingLibrary
from neuro_trainer.tasks import TaskManager
from neuro_trainer.workspace import Workspace
from neuro_trainer.youtube import YtDlpRunner, metadata_from_dict, validate_youtube_url


class YouTubeImportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.executable = [sys.executable, str(Path(__file__).parent / "fake_ytdlp.py")]
        self.runner = YtDlpRunner(self.executable)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_supported_urls(self) -> None:
        for url in (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
            "https://www.youtube.com/shorts/dQw4w9WgXcQ",
            "https://www.youtube.com/live/dQw4w9WgXcQ",
        ):
            self.assertEqual(validate_youtube_url(url), url)

    def test_invalid_or_non_video_urls_are_rejected(self) -> None:
        for url in (
            "https://www.youtube.com/playlist?list=abc",
            "https://vimeo.com/dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=short",
            "not a url",
        ):
            with self.assertRaises(ValueError):
                validate_youtube_url(url)

    def test_metadata_probe_uses_safe_cli_options(self) -> None:
        args_file = self.base / "args.json"
        os.environ["FAKE_YTDLP_ARGS"] = str(args_file)
        try:
            metadata = self.runner.probe("https://youtu.be/dQw4w9WgXcQ")
            args = json.loads(args_file.read_text(encoding="utf-8"))
        finally:
            os.environ.pop("FAKE_YTDLP_ARGS", None)
        self.assertEqual(metadata.title, "Tiny public video")
        self.assertEqual(metadata.estimated_bytes, 1200)
        self.assertIn("--ignore-config", args)
        self.assertIn("--no-cookies", args)
        self.assertIn("--no-cookies-from-browser", args)
        self.assertIn("--no-playlist", args)
        self.assertNotIn("--cookies-from-browser", args)

    def test_download_imports_media_and_preserves_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = RecordingLibrary(Workspace(Path(temporary) / "workspace"))
            manager = TaskManager(library.workspace)
            metadata = self.runner.probe("https://youtu.be/dQw4w9WgXcQ")
            try:
                task_id = manager.submit("youtube", "download", lambda context: self.runner.download(metadata, library, context))
                deadline = time.monotonic() + 10
                while manager.get(task_id).status not in ("done", "failed") and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(manager.get(task_id).status, "done", manager.get(task_id).error)
                record = library.get(manager.get(task_id).result["recording_id"])
                self.assertEqual(record.title, "Tiny public video")
                self.assertEqual(record.uploader, "Test channel")
                self.assertEqual(record.source_url, "https://youtu.be/dQw4w9WgXcQ")
                self.assertEqual(record.duration_s, 5.5)
                self.assertTrue(library.file_for(record).is_file())
                source = library.workspace.root / "recordings" / f"{record.id}.source.json"
                self.assertTrue(source.is_file())
            finally:
                manager.close()

    def test_restricted_content_is_rejected(self) -> None:
        base = {"id": "dQw4w9WgXcQ", "title": "x"}
        for changes in (
            {"availability": "private"},
            {"is_live": True},
            {"age_limit": 18},
            {"_type": "playlist"},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    metadata_from_dict("https://youtu.be/dQw4w9WgXcQ", {**base, **changes})


if __name__ == "__main__":
    unittest.main()
