"""Evaluate model-generated Neuro CALL sequences without executing any action."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .inference import LlamaServer
from .protocol import calls, validate_markers
from .storage import write_json
from .workspace import Workspace


def _first_call_index(messages: list[dict]) -> int:
    for index, message in enumerate(messages):
        if message["role"] == "assistant" and calls(message["content"]):
            return index
    raise ValueError("В примере нет assistant CALL")


def evaluate_protocol_suite(workspace: Workspace, *, server_path: str | list[str], model_path: Path,
                            examples_path: Path) -> Path:
    examples = []
    with examples_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                examples.append(json.loads(line))
    if not examples:
        raise ValueError("Protocol suite пуст")
    server = LlamaServer(server_path, str(model_path), workspace)
    results = []
    try:
        server.start()
        for number, example in enumerate(examples, 1):
            record = {"index": number, "example_type": example.get("example_type"), "passed": False,
                      "followup_checked": False, "error": ""}
            try:
                messages = example["messages"]
                index = _first_call_index(messages)
                initial = messages[:index]
                expected = calls(messages[index]["content"])
                first = server.chat_messages(initial)
                record["first_response"] = first.content
                validate_markers(first.content)
                actual = calls(first.content)
                record["expected_call"] = expected[0]["name"]
                record["actual_call"] = actual[0]["name"] if actual else ""
                if not actual or actual[0]["name"] != expected[0]["name"]:
                    raise ValueError("Модель не сгенерировала ожидаемый CALL")
                if example["example_type"] == "neuro_tool_loop":
                    result_message = messages[index + 1]
                    followup = server.chat_messages([
                        *initial,
                        {"role": "assistant", "content": first.content},
                        {"role": "user", "content": result_message["content"]},
                    ])
                    record["followup_checked"] = True
                    record["followup_response"] = followup.content
                    if not followup.content.strip():
                        raise ValueError("Пустой follow-up после tool result")
                record["passed"] = True
            except Exception as exc:
                record["error"] = str(exc)[:1000]
            results.append(record)
    finally:
        server.stop()
    output = workspace.root / "exports" / "evaluations" / f"protocol-{time.strftime('%Y%m%d-%H%M%S')}.json"
    write_json(output, {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": "generation_and_mocked_result_only_no_action_execution",
        "examples": len(results), "passed": sum(1 for item in results if item["passed"]),
        "results": results,
    })
    return output
