from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import unittest
import wave
from pathlib import Path

from neuro_trainer.ffmpeg import FFmpegTools
from neuro_trainer.recordings import RecordingLibrary
from neuro_trainer.tasks import TaskManager
from neuro_trainer.workspace import Workspace


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class RealFFmpegTests(unittest.TestCase):
    def test_small_video_is_imported_and_extracted_to_real_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            video = base / "tiny.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.4",
                "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video),
            ], check=True, timeout=30)
            library = RecordingLibrary(Workspace(base / "workspace"))
            record = library.add([video])[0]
            manager = TaskManager(library.workspace)
            tools = FFmpegTools()
            try:
                task_id = manager.submit("ffmpeg", "tiny", lambda context: tools.extract(library, record.id, context))
                deadline = time.monotonic() + 20
                while manager.get(task_id).status not in ("done", "failed") and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(manager.get(task_id).status, "done", manager.get(task_id).error)
                output = library.workspace.root / "audio" / f"{record.id}.wav"
                with wave.open(str(output), "rb") as wav:
                    self.assertEqual(wav.getnchannels(), 1)
                    self.assertEqual(wav.getframerate(), 16000)
                    self.assertGreater(wav.getnframes(), 1000)
                self.assertTrue(library.file_for(record).exists())
                self.assertEqual(library.get(record.id).status, "audio_ready")
            finally:
                manager.close()


if __name__ == "__main__":
    unittest.main()
