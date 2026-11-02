from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from neuro_trainer.recordings import RecordingLibrary
from neuro_trainer.tasks import TaskManager
from neuro_trainer.transcription import WhisperXConfig, WhisperXRunner
from neuro_trainer.workspace import Workspace


class WhisperXAdapterTests(unittest.TestCase):
    def test_real_subprocess_contract_and_persistent_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            library = RecordingLibrary(Workspace(base / "workspace"))
            source = base / "sample.wav"
            source.write_bytes(b"audio")
            record = library.add([source])[0]
            library.update(record.id, audio_path=f"audio/{record.id}.wav")
            record = library.get(record.id)
            audio = library.workspace.root / record.audio_path
            audio.write_bytes(b"audio")
            manager = TaskManager(library.workspace)
            runner = WhisperXRunner(WhisperXConfig(python=sys.executable), module="tests.fake_whisperx_worker")
            try:
                task_id = manager.submit("whisperx", "test", lambda context: runner.transcribe(library, record.id, context))
                deadline = time.monotonic() + 10
                while manager.get(task_id).status not in ("done", "failed") and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(manager.get(task_id).status, "done", manager.get(task_id).error)
                output = library.workspace.root / "transcripts" / f"{record.id}.json"
                data = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(len(data["segments"]), 2)
                self.assertEqual(data["segments"][0]["speaker"], "SPEAKER_00")
                self.assertEqual(library.get(record.id).status, "transcribed")
            finally:
                manager.close()

    def test_transcription_requires_extracted_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            library = RecordingLibrary(Workspace(base / "workspace"))
            source = base / "sample.wav"
            source.write_bytes(b"audio")
            record = library.add([source])[0]
            manager = TaskManager(library.workspace)
            runner = WhisperXRunner(WhisperXConfig(python=sys.executable), module="tests.fake_whisperx_worker")
            try:
                task_id = manager.submit("whisperx", "test", lambda context: runner.transcribe(library, record.id, context))
                deadline = time.monotonic() + 5
                while manager.get(task_id).status != "failed" and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertIn("Сначала извлеките", manager.get(task_id).message)
            finally:
                manager.close()


if __name__ == "__main__":
    unittest.main()
