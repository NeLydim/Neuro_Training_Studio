from __future__ import annotations

import json
import unittest
from pathlib import Path

from neuro_trainer.protocol import calls, validate_protocol_example, validate_protocol_jsonl


class ProtocolTests(unittest.TestCase):
    def test_repository_examples_are_valid(self) -> None:
        path = Path(__file__).parent.parent / "examples" / "protocol_examples.jsonl"
        self.assertEqual(validate_protocol_jsonl(path), 2)

    def test_call_shape(self) -> None:
        parsed = calls('<|CALL ["web_search", {"query":"news"}]|>')
        self.assertEqual(parsed, [{"name": "web_search", "args": {"query": "news"}}])

    def test_tool_loop_requires_existing_result_and_followup(self) -> None:
        data = {
            "example_type": "neuro_tool_loop",
            "messages": [
                {"role": "assistant", "content": '<|CALL ["web_search", {"query":"x"}]|>'},
                {"role": "user", "content": "unwrapped result"},
                {"role": "assistant", "content": "answer"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "Tool loop"):
            validate_protocol_example(data)

    def test_custom_tool_role_is_rejected(self) -> None:
        data = {
            "example_type": "neuro_tool_loop",
            "messages": [
                {"role": "assistant", "content": '<|CALL ["web_search", {"query":"x"}]|>'},
                {"role": "tool", "content": "result"},
                {"role": "assistant", "content": "answer"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "system/user/assistant"):
            validate_protocol_example(data)

    def test_unknown_act_emotion_is_rejected(self) -> None:
        data = {
            "example_type": "neuro_inline_call",
            "messages": [{"role": "assistant", "content": '<|ACT {"emotion":"dancing"}|><|CALL ["gif", {}]|>'}],
        }
        with self.assertRaisesRegex(ValueError, "эмоция"):
            validate_protocol_example(data)


if __name__ == "__main__":
    unittest.main()
