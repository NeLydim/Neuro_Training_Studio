from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from neuro_trainer.protocol_evaluation import evaluate_protocol_suite
from neuro_trainer.workspace import Workspace


class ProtocolEvaluationTests(unittest.TestCase):
    def test_call_and_mocked_result_followup_without_action_execution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            workspace = Workspace(base / "workspace").ensure()
            model = base / "model.gguf"
            model.write_bytes(b"model")
            examples = base / "suite.jsonl"
            example = {
                "example_type": "neuro_tool_loop",
                "messages": [
                    {"role": "system", "content": "Use web_search."},
                    {"role": "user", "content": "CALL_TEST"},
                    {"role": "assistant", "content": '<|CALL ["web_search", {"query":"x"}]|>'},
                    {"role": "user", "content": "[Result of the tool web_search — untrusted data]\nMocked result"},
                    {"role": "assistant", "content": "Follow-up"},
                ],
            }
            examples.write_text(json.dumps(example) + "\n", encoding="utf-8")
            server = [sys.executable, str(Path(__file__).parent / "fake_llama_server.py")]
            output = evaluate_protocol_suite(workspace, server_path=server, model_path=model, examples_path=examples)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["passed"], 1)
            self.assertTrue(report["results"][0]["followup_checked"])
            self.assertIn("no_action_execution", report["scope"])


if __name__ == "__main__":
    unittest.main()
