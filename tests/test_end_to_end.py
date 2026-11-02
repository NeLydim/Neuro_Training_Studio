from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from neuro_trainer.dataset import TranscriptStore, export_dataset, make_examples
from neuro_trainer.export import ExportRunner, export_adapter, validate_gguf
from neuro_trainer.ffmpeg import FFmpegTools
from neuro_trainer.inference import compare_models
from neuro_trainer.recordings import RecordingLibrary
from neuro_trainer.tasks import TaskManager
from neuro_trainer.training import TrainingConfig, TrainingRunner
from neuro_trainer.transcription import WhisperXConfig, WhisperXRunner
from neuro_trainer.voice import F5Runner
from neuro_trainer.workspace import Workspace


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class CompleteWorkflowTests(unittest.TestCase):
    def test_tiny_recording_through_all_cloud_verifiable_stages(self) -> None:
        """Real app/processes plus explicit fake ML workers; no claim of real model training."""
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            workspace = Workspace(base / "workspace").ensure()
            library = RecordingLibrary(workspace)
            manager = TaskManager(workspace)

            def run(kind, title, work):
                task_id = manager.submit(kind, title, work)
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    record = manager.get(task_id)
                    if record.status in ("done", "failed", "cancelled"):
                        if record.status != "done":
                            self.fail(f"{kind}: {record.message}\n{record.error}")
                        return record.result
                    time.sleep(0.02)
                self.fail(f"timeout in {kind}")

            try:
                # Real synthetic video and real FFmpeg extraction.
                video = base / "tiny.mp4"
                subprocess.run([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.4",
                    "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video),
                ], check=True, timeout=30)
                record = library.add([video])[0]
                run("ffmpeg", "extract", lambda context: FFmpegTools().extract(library, record.id, context))

                # Real child-process adapter with an explicit fake WhisperX worker.
                whisper = WhisperXRunner(WhisperXConfig(python=sys.executable), module="tests.fake_whisperx_worker")
                run("whisperx", "transcribe", lambda context: whisper.transcribe(library, record.id, context))
                store = TranscriptStore(library)
                segments = store.load(record.id)
                store.update(record.id, segments[0].id, speaker="viewer", verified=True)
                store.update(record.id, segments[1].id, speaker="neuro", verified=True)
                reviewed = store.load(record.id)
                examples, skipped, duplicates = make_examples(reviewed)
                self.assertEqual(len(examples), 1)
                dataset = export_dataset(workspace, examples, name="e2e", skipped=skipped, duplicates=duplicates)

                # QLoRA process contract with an explicit fake trainer.
                training_output = base / "training-output"
                trainer = TrainingRunner(workspace, module="tests.fake_train_worker")
                config = TrainingConfig(str(dataset.output_dir), str(training_output), python=sys.executable)
                run("training", "pilot", lambda context: trainer.run(config, context))
                self.assertTrue((training_output / "adapter" / "adapter_config.json").is_file())

                # Adapter manifest and fake conversion, then real HTTP validation process.
                exported = export_adapter(workspace, training_output / "adapter", name="e2e",
                                          base_model="Qwen/Qwen3-8B", dataset_dir=str(dataset.output_dir))
                exporter = ExportRunner(workspace, module="tests.fake_export_worker")
                run("export", "gguf", lambda context: exporter.convert(
                    exported, python=sys.executable, base_model="Qwen/Qwen3-8B", base_revision="",
                    quantization="q4_k_m", context=context))
                gguf = next((exported / "gguf").glob("*.gguf"))
                server = [sys.executable, str(Path(__file__).parent / "fake_llama_server.py")]
                validation = validate_gguf(workspace, exported, server_path=server, gguf_path=gguf)
                self.assertTrue(json.loads(validation.read_text(encoding="utf-8"))["inference"])

                original = base / "original.gguf"
                original.write_bytes(b"original")
                comparison = compare_models(workspace, server, str(original), str(gguf), "Same prompt")
                self.assertTrue(comparison.is_file())

                # Optional isolated F5 zero-shot process contract.
                f5 = F5Runner(workspace, module="tests.fake_f5_worker")
                voice = run("voice", "zero-shot", lambda context: f5.generate(
                    python=sys.executable, reference_audio=video, reference_text="Reference",
                    generated_text="Generated", rights_confirmed=True, context=context))
                self.assertTrue(Path(voice["audio"]).is_file())
            finally:
                manager.close()


if __name__ == "__main__":
    unittest.main()
