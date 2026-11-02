from __future__ import annotations

import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path

from neuro_trainer.tasks import TaskManager
from neuro_trainer.voice import F5Runner
from neuro_trainer.workspace import Workspace


class VoiceTests(unittest.TestCase):
    def test_zero_shot_requires_rights_and_produces_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            workspace = Workspace(base / "workspace").ensure()
            reference = base / "reference.wav"
            reference.write_bytes(b"audio")
            manager = TaskManager(workspace)
            runner = F5Runner(workspace, module="tests.fake_f5_worker")
            try:
                task_id = manager.submit("voice", "zero-shot", lambda context: runner.generate(
                    python=sys.executable, reference_audio=reference, reference_text="Reference.",
                    generated_text="Generated.", rights_confirmed=True, context=context))
                deadline = time.monotonic() + 10
                while manager.get(task_id).status not in ("done", "failed") and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(manager.get(task_id).status, "done", manager.get(task_id).error)
                output = Path(manager.get(task_id).result["audio"])
                with wave.open(str(output), "rb") as wav:
                    self.assertEqual(wav.getframerate(), 24000)
                self.assertTrue(output.with_suffix(".json").is_file())
            finally:
                manager.close()

    def test_rights_confirmation_is_mandatory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Workspace(Path(temporary) / "workspace").ensure()
            runner = F5Runner(workspace)
            with self.assertRaises(PermissionError):
                runner.generate(python=sys.executable, reference_audio=Path("missing.wav"), reference_text="x",
                                generated_text="y", rights_confirmed=False, context=None)


if __name__ == "__main__":
    unittest.main()
