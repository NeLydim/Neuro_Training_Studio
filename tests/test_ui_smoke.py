from __future__ import annotations

import tempfile
import tkinter as tk
import unittest
from pathlib import Path

from neuro_trainer.ui import SECTIONS, TrainerApp
from neuro_trainer.workspace import Workspace


class DesktopSmokeTests(unittest.TestCase):
    def test_real_tk_shell_navigation_and_restart_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "workspace"
            try:
                app = TrainerApp(Workspace(root), start_hardware_probe=False)
            except tk.TclError as exc:
                self.skipTest(f"No display is available: {exc}")
            try:
                app.withdraw()
                app.update_idletasks()
                self.assertEqual(app.current_section, "recordings")
                for section in SECTIONS:
                    app.show_section(section.key)
                    app.update_idletasks()
                    self.assertEqual(app.current_section, section.key)
                app.show_section("training")
                app.update_idletasks()
                bottom = app._canvas.bbox("all")[3]
                self.assertGreater(bottom, app._canvas.winfo_height())
                app._canvas.yview_moveto(1.0)
                self.assertGreater(app._canvas.yview()[0], 0)
                app._reset_scroll()
                for section in SECTIONS:
                    app.show_section(section.key)
                    app.update()
                app.show_section("export")
                second_root = Path(temporary) / "new-workspace"
                app.set_workspace(second_root)
                app.show_section("testing")
                app.close()
                restored = Workspace(second_root).ensure().load_state()
                self.assertEqual(restored["last_section"], "testing")
                self.assertEqual(restored["workspace"], str(second_root.resolve()))
                self.assertTrue((second_root / "datasets").is_dir())
            finally:
                if not app._closing:
                    app.destroy()


if __name__ == "__main__":
    unittest.main()
