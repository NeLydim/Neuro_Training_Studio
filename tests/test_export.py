from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from neuro_trainer.export import ExportRunner, export_adapter, validate_gguf
from neuro_trainer.tasks import TaskManager
from neuro_trainer.workspace import Workspace


class ExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.workspace = Workspace(self.base / "workspace").ensure()
        self.adapter = self.base / "trained-adapter"
        self.adapter.mkdir()
        (self.adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        (self.adapter / "adapter_model.safetensors").write_bytes(b"weights")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_adapter_export_contains_hashes_and_not_tested_status(self) -> None:
        output = export_adapter(self.workspace, self.adapter, name="pilot", base_model="Qwen/Qwen3-8B")
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["verification"]["status"], "not_tested")
        self.assertFalse(manifest["vision_compatible"])
        self.assertIn("adapter_model.safetensors", manifest["adapter_sha256"])

    def test_fake_gguf_worker_updates_manifest(self) -> None:
        output = export_adapter(self.workspace, self.adapter, name="pilot", base_model="Qwen/Qwen3-8B")
        manager = TaskManager(self.workspace)
        runner = ExportRunner(self.workspace, module="tests.fake_export_worker")
        try:
            task_id = manager.submit("export", "gguf", lambda context: runner.convert(
                output, python=sys.executable, base_model="Qwen/Qwen3-8B", base_revision="",
                quantization="q4_k_m", context=context))
            deadline = time.monotonic() + 10
            while manager.get(task_id).status not in ("done", "failed") and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(manager.get(task_id).status, "done", manager.get(task_id).error)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["verification"]["status"], "converted_not_tested")
            self.assertTrue(manifest["gguf_files"])
        finally:
            manager.close()

    def test_basic_gguf_validation_uses_real_http_process(self) -> None:
        output = export_adapter(self.workspace, self.adapter, name="pilot", base_model="Qwen/Qwen3-8B")
        gguf = output / "model.gguf"
        gguf.write_bytes(b"model")
        server = [sys.executable, str(Path(__file__).parent / "fake_llama_server.py")]
        validation = validate_gguf(self.workspace, output, server_path=server, gguf_path=gguf)
        checks = json.loads(validation.read_text(encoding="utf-8"))
        self.assertTrue(checks["inference"])
        self.assertTrue(checks["reasoning_separate"])
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["verification"]["status"], "basic_inference_passed")
        self.assertFalse(manifest["verification"]["web_tool_loop"])


if __name__ == "__main__":
    unittest.main()
