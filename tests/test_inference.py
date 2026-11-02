from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from neuro_trainer.inference import LlamaServer, compare_models
from neuro_trainer.workspace import Workspace


class InferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.workspace = Workspace(self.base / "workspace").ensure()
        self.server = [sys.executable, str(Path(__file__).parent / "fake_llama_server.py")]
        self.original = self.base / "original.gguf"
        self.tuned = self.base / "tuned.gguf"
        self.original.write_bytes(b"original")
        self.tuned.write_bytes(b"tuned")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_real_process_health_chat_and_shutdown(self) -> None:
        server = LlamaServer(self.server, str(self.original), self.workspace, startup_timeout_s=10)
        server.start()
        result = server.chat("Hello")
        self.assertEqual(result.content, "original: Hello")
        self.assertEqual(result.reasoning, "short test reasoning")
        process = server.process
        server.stop()
        self.assertIsNotNone(process.poll())
        self.assertIsNone(server.process)

    def test_comparison_is_sequential_and_saved(self) -> None:
        output = compare_models(self.workspace, self.server, str(self.original), str(self.tuned), "Same prompt")
        data = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(data["execution"], "sequential_one_model_at_a_time")
        self.assertEqual(data["original"]["content"], "original: Same prompt")
        self.assertEqual(data["tuned"]["content"], "tuned: Same prompt")

    def test_reasoning_budget_cannot_be_disabled(self) -> None:
        server = LlamaServer(self.server, str(self.original), self.workspace)
        with self.assertRaisesRegex(ValueError, "отключать"):
            server.chat("Hello", reasoning_budget=0)


if __name__ == "__main__":
    unittest.main()
