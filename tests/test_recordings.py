from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neuro_trainer.recordings import RecordingLibrary
from neuro_trainer.workspace import Workspace


class RecordingLibraryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.library = RecordingLibrary(Workspace(self.base / "workspace"))
        self.source = self.base / "stream.mp4"
        self.source.write_bytes(b"small synthetic media")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_import_copies_and_deduplicates_without_touching_source(self) -> None:
        before = self.source.read_bytes()
        first = self.library.add([self.source])[0]
        second = self.library.add([self.source])[0]
        self.assertEqual(first.id, second.id)
        self.assertEqual(len(self.library.list()), 1)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertTrue(self.library.file_for(first).is_file())
        self.assertNotEqual(self.library.file_for(first), self.source)

    def test_unsupported_format_is_rejected(self) -> None:
        path = self.base / "notes.txt"
        path.write_text("not media", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "не поддерживается"):
            self.library.add([path])

    def test_remove_requires_confirmation_and_retains_derived_work(self) -> None:
        record = self.library.add([self.source])[0]
        audio = self.library.workspace.root / "audio" / f"{record.id}.wav"
        audio.write_bytes(b"derived")
        with self.assertRaises(PermissionError):
            self.library.remove(record.id)
        self.library.remove(record.id, confirmed=True)
        self.assertFalse(self.library.file_for(record).exists())
        self.assertTrue(audio.exists())
        self.assertEqual(self.library.list(), [])

    def test_metadata_survives_reload(self) -> None:
        record = self.library.add([self.source])[0]
        self.library.update(record.id, status="audio_ready", audio_path=f"audio/{record.id}.wav")
        reloaded = RecordingLibrary(self.library.workspace).get(record.id)
        self.assertEqual(reloaded.status, "audio_ready")
        self.assertEqual(reloaded.audio_path, f"audio/{record.id}.wav")


if __name__ == "__main__":
    unittest.main()
