from __future__ import annotations

import sys
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from neuro_trainer.ui import TrainerApp
from neuro_trainer.workspace import Workspace
from neuro_trainer.youtube import YtDlpRunner


class YouTubeDesktopImportTests(unittest.TestCase):
    def test_url_probe_confirmation_and_download_in_real_tk_window(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            try:
                app = TrainerApp(Workspace(Path(temporary) / "workspace"), start_hardware_probe=False)
            except tk.TclError as exc:
                self.skipTest(f"No display: {exc}")
            runner = YtDlpRunner([sys.executable, str(Path(__file__).parent / "fake_ytdlp.py")])
            try:
                app.show_section("recordings")
                view = app._current_view
                view.url.set("https://youtu.be/dQw4w9WgXcQ")
                with patch("neuro_trainer.views.recordings.YtDlpRunner", lambda _path: runner), \
                     patch("neuro_trainer.views.recordings.messagebox.askyesno", lambda *args, **kwargs: True):
                    view.import_url()
                    deadline = time.monotonic() + 10
                    while "Готово" not in view.url_status.cget("text") and time.monotonic() < deadline:
                        app.update()
                        time.sleep(0.02)
                    self.assertEqual(len(app.library.list()), 1)
                    record = app.library.list()[0]
                    self.assertEqual(record.title, "Tiny public video")
                    self.assertEqual(record.source_url, "https://youtu.be/dQw4w9WgXcQ")
                    self.assertIn("Готово", view.url_status.cget("text"))
            finally:
                app.close()


if __name__ == "__main__":
    unittest.main()
