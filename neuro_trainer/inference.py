"""Sequential llama.cpp inference and model comparison using only the standard library."""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .storage import write_json
from .workspace import Workspace


BUDGET_END_MESSAGE = (
    "\n\nTime for thinking is up. Now write the final reply in full, from its first word; "
    "do not continue or copy an unfinished draft.\n"
)


@dataclass
class InferenceResult:
    model_path: str
    content: str
    reasoning: str
    finish_reason: str = ""
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LlamaServer:
    """Own one llama-server process; never start a second model alongside it."""

    def __init__(self, server_path: str | list[str], model_path: str, workspace: Workspace, *,
                 ctx_size: int = 8192, gpu_layers: int = 99, startup_timeout_s: float = 120) -> None:
        self.server_path = server_path
        self.model_path = model_path
        self.workspace = workspace
        self.ctx_size = ctx_size
        self.gpu_layers = gpu_layers
        self.startup_timeout_s = startup_timeout_s
        self.process: subprocess.Popen | None = None
        self.port: int | None = None
        self.api_key = ""
        self.log_handle = None

    @staticmethod
    def free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def start(self) -> "LlamaServer":
        if self.process is not None and self.process.poll() is None:
            return self
        if not Path(self.model_path).is_file():
            raise ValueError(f"GGUF не найден: {self.model_path}")
        prefix = self.server_path if isinstance(self.server_path, list) else [self.server_path]
        if isinstance(self.server_path, str) and not Path(self.server_path).is_file():
            raise ValueError(f"llama-server не найден: {self.server_path}")
        self.port = self.free_port()
        self.api_key = secrets.token_hex(16)
        args = [
            "-m", self.model_path, "-ngl", str(self.gpu_layers), "-c", str(self.ctx_size), "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--no-reasoning-preserve",
            "--host", "127.0.0.1", "--port", str(self.port), "-a", "neuro-trainer",
        ]
        env = os.environ.copy()
        env["LLAMA_API_KEY"] = self.api_key
        log_path = self.workspace.root / "logs" / f"llama-{Path(self.model_path).stem}-{int(time.time())}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = log_path.open("wb")
        try:
            self.process = subprocess.Popen([*prefix, *args], stdin=subprocess.DEVNULL,
                                            stdout=self.log_handle, stderr=subprocess.STDOUT, env=env)
            deadline = time.monotonic() + self.startup_timeout_s
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server завершился при запуске ({self.process.returncode}). Журнал: {log_path}")
                try:
                    if self._request("/health", timeout=1) == 200:
                        return self
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(0.2)
            raise TimeoutError(f"llama-server не стал готов за {self.startup_timeout_s} с. Журнал: {log_path}")
        except Exception:
            self.stop()
            raise

    def _request(self, path: str, *, timeout: float = 10, payload: dict | None = None) -> int | dict:
        if self.port is None:
            raise RuntimeError("Сервер не запущен")
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(url, data=data, method="POST" if payload is not None else "GET")
        request.add_header("Authorization", f"Bearer {self.api_key}")
        if payload is not None:
            request.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if payload is None:
                return response.status
            return json.loads(response.read().decode("utf-8"))

    def chat(self, prompt: str, *, system: str = "You are a helpful AI assistant.", max_tokens: int = 512,
             reasoning_budget: int = 1024) -> InferenceResult:
        if not prompt.strip():
            raise ValueError("Пустой prompt")
        return self.chat_messages([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                  max_tokens=max_tokens, reasoning_budget=reasoning_budget)

    def chat_messages(self, messages: list[dict[str, str]], *, max_tokens: int = 512,
                      reasoning_budget: int = 1024) -> InferenceResult:
        """Send existing conversation history without a custom tool role or stored reasoning."""
        if not messages:
            raise ValueError("Пустой список messages")
        for message in messages:
            if message.get("role") not in ("system", "user", "assistant") or not isinstance(message.get("content"), str):
                raise ValueError("Допустимы только system/user/assistant сообщения с текстом")
            if "reasoning_content" in message or "reasoning" in message:
                raise ValueError("История reasoning в модель не отправляется")
        if reasoning_budget != -1 and reasoning_budget < 64:
            raise ValueError("Reasoning budget: -1 или минимум 64; отключать рассуждения нельзя")
        payload: dict[str, Any] = {"messages": messages, "stream": False, "max_tokens": max_tokens}
        if reasoning_budget != -1:
            payload["reasoning_budget_tokens"] = reasoning_budget
            payload["reasoning_budget_message"] = BUDGET_END_MESSAGE
        try:
            data = self._request("/v1/chat/completions", timeout=600, payload=payload)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"llama-server HTTP {exc.code}: {exc.read(500).decode('utf-8', errors='replace')}") from exc
        if not isinstance(data, dict):
            raise RuntimeError("Некорректный ответ llama-server")
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if not isinstance(content, str) or not isinstance(reasoning, str):
            raise RuntimeError("content/reasoning_content имеет неверный формат")
        if "<think>" in content or "</think>" in content:
            raise RuntimeError("Несовместимый chat template: reasoning попал в видимый текст; приложение не скрывает это фильтром")
        return InferenceResult(self.model_path, content, reasoning, str(choice.get("finish_reason") or ""),
                               data.get("usage"), data.get("timings"))

    def stop(self) -> None:
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(5)
            except OSError:
                pass
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None
        self.port = None


def compare_models(workspace: Workspace, server_path: str | list[str], original_model: str, tuned_model: str,
                   prompt: str, *, system: str = "You are a helpful AI assistant.") -> Path:
    """Run the same prompt sequentially and save the actual responses."""
    original = LlamaServer(server_path, original_model, workspace)
    tuned = LlamaServer(server_path, tuned_model, workspace)
    try:
        original.start()
        original_result = original.chat(prompt, system=system)
    finally:
        original.stop()
    try:
        tuned.start()
        tuned_result = tuned.chat(prompt, system=system)
    finally:
        tuned.stop()
    output = workspace.root / "exports" / "evaluations" / f"comparison-{time.strftime('%Y%m%d-%H%M%S')}.json"
    write_json(output, {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": prompt, "system": system,
        "original": original_result.to_dict(), "tuned": tuned_result.to_dict(),
        "execution": "sequential_one_model_at_a_time",
    })
    return output
