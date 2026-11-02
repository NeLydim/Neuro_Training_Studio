from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from neuro_trainer.workspace import Workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "workspace"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_ensure_creates_all_persistent_directories(self) -> None:
        workspace = Workspace(self.root).ensure()
        for name in Workspace.SUBDIRECTORIES:
            self.assertTrue((self.root / name).is_dir(), name)
        self.assertEqual(workspace.state_path, self.root / "state" / "app_state.json")

    def test_state_round_trip_uses_valid_utf8_json(self) -> None:
        workspace = Workspace(self.root).ensure()
        state = {"last_section": "dataset", "workspace": str(self.root), "comment": "Нейро"}
        workspace.save_state(state)
        self.assertEqual(workspace.load_state(), state)
        raw = json.loads(workspace.state_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["comment"], "Нейро")
        self.assertFalse(workspace.state_path.with_suffix(".json.tmp").exists())

    def test_malformed_state_is_preserved_and_defaults_are_returned(self) -> None:
        workspace = Workspace(self.root).ensure()
        workspace.state_path.write_text("{broken", encoding="utf-8")
        self.assertEqual(workspace.load_state(), {})
        backups = list(workspace.state_dir.glob("app_state.corrupt-*.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), "{broken")

    def test_non_dictionary_state_file_is_ignored(self) -> None:
        workspace = Workspace(self.root).ensure()
        workspace.state_path.write_text("[]", encoding="utf-8")
        self.assertEqual(workspace.load_state(), {})


if __name__ == "__main__":
    unittest.main()
