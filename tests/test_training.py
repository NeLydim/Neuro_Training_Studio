from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

from neuro_trainer.hardware import GPUInfo, HardwareInfo
from neuro_trainer.tasks import TaskManager
from neuro_trainer.training import TrainingConfig, TrainingRunner, hardware_warnings, latest_checkpoint
from neuro_trainer.workspace import Workspace


class TrainingTests(unittest.TestCase):
    def dataset(self, base: Path, count: int = 3) -> Path:
        dataset = base / "dataset"
        dataset.mkdir()
        (dataset / "train.jsonl").write_text("{\"messages\": []}\n" * count, encoding="utf-8")
        (dataset / "eval.jsonl").write_text("", encoding="utf-8")
        return dataset

    def test_default_config_validation_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            dataset = self.dataset(base)
            config = TrainingConfig(str(dataset), str(base / "out"), python=sys.executable)
            config.validate()
            fallback = config.fallback()
            self.assertEqual(fallback.max_seq_length, 1024)
            self.assertEqual(fallback.gradient_accumulation, 16)
            self.assertEqual(fallback.lora_rank, 8)

    def test_large_run_requires_explicit_permission(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            dataset = self.dataset(base, 2001)
            config = TrainingConfig(str(dataset), str(base / "out"), python=sys.executable)
            with self.assertRaisesRegex(ValueError, "2000"):
                config.validate()
            config.validate(allow_large=True)

    def test_fake_training_process_produces_adapter_and_resume_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            workspace = Workspace(base / "workspace").ensure()
            dataset = self.dataset(base)
            output = base / "out"
            manager = TaskManager(workspace)
            runner = TrainingRunner(workspace, module="tests.fake_train_worker")
            config = TrainingConfig(str(dataset), str(output), python=sys.executable)
            try:
                task_id = manager.submit("training", "pilot", lambda context: runner.run(config, context))
                deadline = time.monotonic() + 10
                while manager.get(task_id).status not in ("done", "failed") and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(manager.get(task_id).status, "done", manager.get(task_id).error)
                self.assertTrue((output / "adapter" / "adapter_config.json").is_file())
                self.assertEqual(manager.get(task_id).result["resume"], str(output / "checkpoint-3"))
                self.assertEqual(latest_checkpoint(output), str(output / "checkpoint-3"))
            finally:
                manager.close()

    def test_hardware_warnings_are_not_fit_guarantees(self) -> None:
        info = HardwareInfo("Windows", "11", "3.11", 16384, 8000, 20000,
                            GPUInfo("Small GPU", 8192, "driver"))
        warnings = hardware_warnings(info, TrainingConfig("data", "out"))
        self.assertGreaterEqual(len(warnings), 3)


if __name__ == "__main__":
    unittest.main()
