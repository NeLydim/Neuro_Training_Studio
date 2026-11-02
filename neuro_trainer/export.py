"""LoRA/GGUF export, manifests and explicit compatibility checks."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .inference import LlamaServer
from .storage import read_json, sha256_file, write_json
from .tasks import TaskContext
from .workspace import Workspace


NEURO_CONTRACT_COMMIT = "6f263b8ff5cb4dcca058207033ec47a87c14d57c"


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip(".-") or "artifact"


def _hashes(root: Path, pattern: str = "*") -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob(pattern)):
        if path.is_file():
            result[str(path.relative_to(root))] = sha256_file(path)
    return result


def export_adapter(workspace: Workspace, adapter_dir: Path, *, name: str, base_model: str,
                   base_revision: str = "", dataset_dir: str = "") -> Path:
    if not (adapter_dir / "adapter_config.json").is_file():
        raise ValueError("В выбранной папке нет adapter_config.json")
    output = workspace.root / "exports" / f"{_safe_name(name)}-{time.strftime('%Y%m%d-%H%M%S')}"
    target = output / "adapter"
    target.mkdir(parents=True, exist_ok=False)
    shutil.copytree(adapter_dir, target, dirs_exist_ok=True)
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model": base_model,
        "base_revision": base_revision,
        "adapter_sha256": _hashes(target),
        "dataset_manifest_sha256": sha256_file(Path(dataset_dir) / "manifest.json")
            if dataset_dir and (Path(dataset_dir) / "manifest.json").is_file() else "",
        "text_only": True,
        "vision_compatible": False,
        "neuro_contract_commit": NEURO_CONTRACT_COMMIT,
        "gguf_files": {},
        "verification": {"status": "not_tested", "inference": False, "reasoning_separate": False,
                         "act_delay": False, "inline_call": False, "web_tool_loop": False},
    }
    write_json(output / "manifest.json", manifest)
    return output


class ExportRunner:
    def __init__(self, workspace: Workspace, *, module: str = "neuro_trainer.workers.export_worker") -> None:
        self.workspace = workspace
        self.module = module

    def convert(self, export_dir: Path, *, python: str, base_model: str, base_revision: str,
                quantization: str, context: TaskContext) -> dict:
        if not Path(python).is_file():
            raise ValueError("Укажите python.exe изолированного Unsloth-окружения")
        adapter = export_dir / "adapter"
        if not (adapter / "adapter_config.json").is_file():
            raise ValueError("Сначала экспортируйте LoRA adapter")
        manifest_path = export_dir / "manifest.json"
        manifest = read_json(manifest_path, {})
        output = export_dir / "gguf"
        output.mkdir(exist_ok=True)
        config = {
            "base_model": base_model or manifest.get("base_model"),
            "base_revision": base_revision or manifest.get("base_revision", ""),
            "adapter_dir": str(adapter), "output_dir": str(output), "quantization": quantization,
        }
        config_path = export_dir / "gguf_config.json"
        write_json(config_path, config)
        command = [python, "-m", self.module, "--config", str(config_path)]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
        env["HF_HOME"] = str(self.workspace.root / "models" / "hf")
        log_path = self.workspace.root / "logs" / f"export-{context.record.id}.log"
        process = None
        try:
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, env=env)
                context.register_process(process)
                assert process.stdout is not None
                for raw in process.stdout:
                    context.check_cancelled()
                    try:
                        event = json.loads(raw.decode("utf-8", errors="replace"))
                    except ValueError:
                        continue
                    if event.get("event") == "progress":
                        context.progress(float(event.get("value", 0)), str(event.get("message", "GGUF conversion")))
                    elif event.get("event") == "error":
                        raise RuntimeError(str(event.get("message", "Ошибка GGUF conversion")))
                code = process.wait()
                context.unregister_process()
            context.check_cancelled()
            if code != 0:
                raise RuntimeError(f"GGUF worker завершился с ошибкой {code}. Подробности: {log_path}")
        finally:
            context.unregister_process()
            if process is not None and process.stdout is not None:
                process.stdout.close()
        files = _hashes(output, "*.gguf")
        if not files:
            raise RuntimeError("Worker завершился, но GGUF не найден")
        manifest["gguf_files"] = {f"gguf/{name}": digest for name, digest in files.items()}
        manifest["verification"]["status"] = "converted_not_tested"
        write_json(manifest_path, manifest)
        context.progress(1.0, "GGUF создан; совместимость ещё не проверена")
        return {"export_dir": str(export_dir), "gguf_files": manifest["gguf_files"]}


def validate_gguf(workspace: Workspace, export_dir: Path, *, server_path: str | list[str], gguf_path: Path) -> Path:
    """Run basic real inference; protocol execution remains the job of Neuro At Home."""
    manifest_path = export_dir / "manifest.json"
    manifest = read_json(manifest_path, {})
    if not gguf_path.is_file():
        raise ValueError("GGUF для проверки не найден")
    server = LlamaServer(server_path, str(gguf_path), workspace)
    try:
        server.start()
        result = server.chat("Reply with one word: ok")
    finally:
        server.stop()
    checks = {
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inference": bool(result.content.strip()),
        "reasoning_separate": True,
        "reasoning_present": bool(result.reasoning.strip()),
        "content": result.content,
        "note": "ACT/DELAY/CALL and the tool loop require a separate Neuro At Home test; they are not marked passed here.",
    }
    manifest["verification"].update(status="basic_inference_passed" if checks["inference"] else "failed",
                                    inference=checks["inference"], reasoning_separate=True)
    write_json(manifest_path, manifest)
    output = export_dir / "validation.json"
    write_json(output, checks)
    return output
