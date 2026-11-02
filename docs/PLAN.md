# Neuro Training Studio architecture and implementation status

Status: Stages 1–9 implemented. Stage 10 cloud verification complete; real hardware/model verification is assigned to the PC iteration.

## 1. Product boundary

Neuro Training Studio is an independent Windows desktop application:

```text
Open → Add recordings → Process → Review → Train → Test → Export
Optional: isolated F5-TTS zero-shot
```

Neuro At Home is needed only for the final manual integration test. The trainer never edits its production files, avatar, tools or settings.

## 2. Simple architecture

Choice: Python 3.11 + Tkinter/ttk, standard-library persistence and focused child processes for external ML tools.

- No Electron, browser, FastAPI, microservices or plugin framework.
- One sequential task queue prevents accidental GPU contention.
- Raw recordings and raw WhisperX output are preserved; corrections and state are separate JSON files.
- Heavy ML imports exist only in isolated workers.
- Every long task has persistent status, logs and error reporting.

## 3. Modules

```text
neuro_trainer/
├── ui.py                    # shell, navigation, scrolling, hardware panel
├── workspace.py             # local directory structure and UI state
├── storage.py               # atomic JSON and hashes
├── tasks.py                 # sequential jobs and cooperative cancellation
├── recordings.py            # import library
├── youtube.py               # single public YouTube import via yt-dlp
├── ffmpeg.py                # real audio extraction
├── transcription.py         # WhisperX process adapter
├── dataset.py               # review and dataset generation
├── protocol.py              # ACT/DELAY/CALL validation
├── training.py              # QLoRA config/process control
├── inference.py             # sequential llama.cpp inference
├── protocol_evaluation.py   # CALL + mocked result + follow-up, no execution
├── export.py                # LoRA/GGUF manifests and validation
├── voice.py                 # optional F5 zero-shot
├── views/                   # one small Tk view per section
└── workers/                 # real external-tool entry points
```

## 4. Implemented stages

1. **Audit:** actual Neuro At Home source and compatibility contract.
2. **Shell:** standalone UI and persistent workspace.
3. **Recordings:** copy import, single public YouTube download with metadata confirmation, and real FFmpeg extraction.
4. **WhisperX:** isolated transcription, alignment and diarization worker.
5. **Dataset:** corrections, verified targets, stream-level split, general and protocol examples.
6. **QLoRA:** real Unsloth/TRL worker, pilot guard, checkpoints, resume and cooperative stop.
7. **Testing:** sequential model comparison and protocol suite with no action execution.
8. **Export:** adapter, merge/GGUF worker, hashes and explicit verification states.
9. **Voice:** isolated F5 zero-shot with a rights gate.
10. **Verification:** unit, process, real Tk, real FFmpeg and complete tiny-workflow tests plus PC instructions.

## 5. Verification boundary

Cloud tests use real local processes and files. External ML tools are represented by explicit test doubles only where a model/GPU is unavailable. The project does not claim that these doubles prove real transcription, training, conversion or voice quality.

The PC iteration must verify Windows 11, RTX 5070 Ti, current library versions, actual model artifacts and the separate Neuro At Home integration profile.

## 6. Resource and safety rules

- Only one GPU-heavy job at a time.
- Ask before large downloads; never silently install dependencies.
- Do not start training automatically or overwrite the base model.
- Do not load two Qwen copies simultaneously.
- Do not delete originals or datasets without confirmation.
- Do not disable reasoning to force compatibility.
- Do not execute arbitrary model-generated code or actions.
- Do not train private viewer data or mix Neuro and Evil Neuro.
