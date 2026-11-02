# Current implementation and verification status

Updated: 2026-11-02

## Implemented

Stages 1–9 are implemented in the standalone application:

- architecture audit and compatibility contract;
- standalone Tkinter UI with seven sections and scrollable pages;
- recording import, deduplication and real FFmpeg extraction;
- single public YouTube import with URL validation, metadata/size confirmation, safe yt-dlp options and provenance;
- sequential persistent task queue, retry, cancellation and restart recovery;
- isolated WhisperX transcription/diarization worker;
- transcript review, speaker correction, verified-only target output;
- context → response datasets, deduplication, anonymization and stream-level split;
- general instruction and validated Neuro protocol examples;
- real Unsloth/TRL QLoRA worker with pilot guard, checkpoints, resume and cooperative stop;
- sequential llama.cpp model comparison and saved evaluations;
- protocol suite: generated CALL → mocked result → follow-up, without action execution;
- LoRA export, merge/GGUF worker, artifact hashes and compatibility states;
- optional isolated F5-TTS zero-shot with a rights gate.

## Cloud verification

Command:

```bash
xvfb-run -a python3 -m unittest discover -s tests -v
```

Result: **53 tests ran, 53 passed**.

### Real components exercised

- Actual Tk windows, all sections, scrolling and rapid section switching.
- Real FFmpeg and ffprobe on a generated tiny video; WAV format verified.
- Real child-process lifecycle, logs, cancellation and persistent task records.
- Real JSONL creation, corrections, dataset manifests and SHA-256 hashes.
- Real HTTP health checks, chat requests and llama-server process shutdown using a small HTTP test double.
- Complete tiny workflow: video → WAV → transcript adapter → review → dataset → adapter → export → GGUF → validation → comparison → zero-shot WAV.

### Explicit test doubles, not real ML verification

- `tests.fake_whisperx_worker` verifies the transcription process contract, not recognition quality.
- `tests.fake_train_worker` verifies training progress, checkpoints and adapter output, not QLoRA training.
- `tests.fake_export_worker` verifies GGUF export bookkeeping, not conversion correctness.
- `tests.fake_llama_server` verifies process and HTTP behavior, not Qwen output quality.
- `tests.fake_f5_worker` verifies zero-shot process and WAV output, not voice similarity.
- `tests.fake_ytdlp` verifies URL import, safe CLI options and provenance, not actual YouTube availability or download success.

No real model quality, training speed, VRAM fit or voice similarity is claimed from these tests.

## Requires PC verification

- `NeuroTrainingStudio.cmd` on Windows 11 and the user's Python 3.11/Tkinter.
- Current WhisperX, Unsloth, PEFT, TRL, Transformers, F5-TTS APIs and dependency resolution.
- Actual RTX 5070 Ti VRAM, RAM and disk headroom.
- Real public YouTube metadata and download through the installed yt-dlp version.
- Real WhisperX transcription and diarization, including pyannote access.
- Real Qwen3-8B QLoRA, cancellation, checkpoint resume and GGUF merge/conversion.
- Original-versus-tuned response quality and protocol behavior.
- Optional F5-TTS zero-shot quality.
- Separate Neuro At Home integration profile, including reasoning and existing CALL/tool permissions.

## Known limitations

- Qwen3-8B is text-only; current Neuro vision cannot be preserved with the old projector.
- `basic_inference_passed` is not full Neuro compatibility.
- Protocol suite does not execute tools and therefore cannot prove production permission behavior.
- Actual third-party API changes may require small worker-specific fixes during PC verification.

The exact PC procedure is in `docs/PC_HANDOFF.md`.
