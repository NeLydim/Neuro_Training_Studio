"""Validation of exact Neuro ACT/DELAY/CALL protocol examples."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


CALL_PATTERN = re.compile(r"<\|CALL\s+(\[.*?\])\|>", re.DOTALL)
ACT_PATTERN = re.compile(r"<\|ACT\s+(\{.*?\})\|>", re.DOTALL)
DELAY_PATTERN = re.compile(r"<\|DELAY\s+(\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\|>")
EMOTIONS = {"happy", "sad", "angry", "think", "surprised", "awkward", "question", "curious", "neutral"}


def calls(text: str) -> list[dict[str, Any]]:
    result = []
    for match in CALL_PATTERN.finditer(text):
        if len(match.group(0)) > 512:
            raise ValueError("CALL длиннее 512 символов")
        value = json.loads(match.group(1))
        if not isinstance(value, list) or not 1 <= len(value) <= 2 or not isinstance(value[0], str) or not value[0]:
            raise ValueError("CALL должен быть [name] или [name, {args}]")
        args = value[1] if len(value) == 2 else {}
        if not isinstance(args, dict):
            raise ValueError("Аргументы CALL должны быть объектом")
        result.append({"name": value[0], "args": args})
    return result


def validate_markers(text: str) -> None:
    calls(text)
    for match in ACT_PATTERN.finditer(text):
        value = json.loads(match.group(1))
        if not isinstance(value, dict):
            raise ValueError("ACT должен содержать JSON-объект")
        if "emotion" in value and value["emotion"] not in EMOTIONS:
            raise ValueError(f"Неизвестная эмоция ACT: {value['emotion']}")
    for match in DELAY_PATTERN.finditer(text):
        if float(match.group(1)) <= 0:
            raise ValueError("DELAY должен быть положительным")


def validate_protocol_example(data: dict[str, Any]) -> None:
    """Check inline CALL and tool-loop shapes without inventing a tool role."""
    if data.get("example_type") not in ("neuro_inline_call", "neuro_tool_loop"):
        raise ValueError("example_type: neuro_inline_call или neuro_tool_loop")
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Нужен непустой messages")
    for message in messages:
        if message.get("role") not in ("system", "user", "assistant") or not isinstance(message.get("content"), str):
            raise ValueError("Допустимы только system/user/assistant сообщения с текстом")
        validate_markers(message["content"])
    assistants = [index for index, message in enumerate(messages) if message["role"] == "assistant"]
    call_positions = [index for index in assistants if calls(messages[index]["content"])]
    if not call_positions:
        raise ValueError("В примере нет CALL")
    if data["example_type"] == "neuro_inline_call":
        return
    found_loop = False
    for index in call_positions:
        if index + 2 < len(messages) and messages[index + 1]["role"] == "user" and messages[index + 2]["role"] == "assistant":
            result = messages[index + 1]["content"]
            if result.startswith("[Result of the tool ") or result.startswith("[Tool "):
                found_loop = True
                break
    if not found_loop:
        raise ValueError("Tool loop: assistant+CALL → user TOOL_RESULT/TOOL_NOTE → assistant")


def validate_protocol_jsonl(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                validate_protocol_example(data)
            except Exception as exc:
                raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
            count += 1
    return count
