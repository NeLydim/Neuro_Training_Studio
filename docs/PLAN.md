# Neuro Training Studio implementation plan

Status: Stage 2 application shell. Later stages are not represented as working features.

## 1. Product boundary

Neuro Training Studio is a standalone Windows desktop application for preparing data, fine-tuning Qwen3-8B, comparing models and exporting artifacts. Neuro At Home is required only for the final optional integration test, not for launching or using the trainer.

The user workflow is:

```text
Open → Add recordings → Process → Review → Train → Test → Export
```

## 2. Simple architecture

Choice: Python 3.11 + Tkinter/ttk for the desktop shell, standard-library persistence and small external worker processes for ML tools.

Why:

- Tkinter is included with the user's existing Windows Python; there is no large UI dependency.
- One language covers the UI, workspace, dataset validation and process control.
- No browser, Electron runtime, FastAPI server, microservices or plugin framework is needed.
- Training and transcription remain replaceable external tools, not custom reimplementations.

Rejected for this application:

- Electron + Python backend: unnecessary two-runtime architecture for a trainer with no Live2D overlay.
- PySide6: workable but adds a large UI dependency without a needed benefit.
- Web service or distributed workers: conflicts with the simplicity and local-first requirements.

## 3. Project structure

```text
Neuro_Training_Studio/
├── NeuroTrainingStudio.cmd       # Windows launcher
├── README.md                     # Russian user/developer entry point
├── neuro_trainer/
│   ├── __main__.py               # python -m neuro_trainer
│   ├── ui.py                     # Tkinter shell only
│   ├── workspace.py              # directories and atomic persistent state
│   └── hardware.py               # read-only hardware detection
├── tests/                        # standard-library unittest tests
├── docs/
│   ├── AUDIT.md                  # inspected Neuro At Home contract
│   ├── PLAN.md                   # this plan
│   └── NEURO_COMPATIBILITY.md    # export/integration checklist
└── workspace/                    # local data only; gitignored
    ├── recordings/
    ├── audio/
    ├── transcripts/
    ├── datasets/
    ├── checkpoints/
    ├── exports/
    ├── logs/
    └── state/
```

Later stages may add small focused modules such as `recordings.py`, `transcription.py`, `dataset.py`, `training.py` and `export.py`. They must remain independent of the Tkinter UI.

## 4. Persistent workspace

The default workspace is inside the trainer folder and is excluded from Git. The user may select another folder. Restarting the application preserves the selected section and workspace. State writes are atomic.

Later stages will store recordings, transcript corrections and task status persistently before starting long jobs. No whole-project in-memory-only state.

## 5. Implementation stages and acceptance gates

### Stage 1 — Audit and plan (complete)

- Inspect the current Neuro At Home source at the recorded commit.
- Read the supplied training plan.
- Record actual LLM, CALL, voice, avatar and hardware contracts.

### Stage 2 — Standalone shell (current)

- Launch independently with Python 3.11.
- Provide six navigation sections: Recordings, Processing, Dataset, Training, Testing and Export.
- Detect hardware read-only.
- Select and persist a workspace.
- Mark unimplemented stages explicitly; no simulated processing or training buttons.

Acceptance: unit tests pass and a real Tk window opens, navigates and restores state after restart.

### Stage 3 — Recording import and audio extraction

- Add common audio/video files without modifying originals.
- Import metadata and compute file hashes.
- Extract transcription audio with FFmpeg in a background process.
- Show real progress and errors; support retry and safe cancellation.

### Stage 4 — WhisperX and diarization

- Use an isolated WhisperX environment.
- Transcribe and diarize sequentially.
- Persist word timestamps and anonymous speaker labels.
- Never treat automatic labels as verified identities.

### Stage 5 — Transcript review and dataset generation

- Edit transcript text and speaker assignments.
- Separate Neuro, Evil Neuro, Vedal, guests and non-dialogue audio.
- Generate context → verified target-response examples.
- Deduplicate, anonymize viewers and split train/evaluation by entire streams.
- Add a separate verified path for exact Neuro ACT/CALL/tool-loop examples.

### Stage 6 — Qwen3-8B QLoRA

- Require an explicit pilot dataset and user confirmation before downloads/training.
- Initial settings: 4-bit QLoRA, context 2048, batch 1, accumulation 8, rank 16, alpha 32, LR 1e-4, one epoch.
- Validate hardware and provide fallbacks; never guarantee fit from model name alone.
- Stream actual logs, loss and checkpoints; support resume and graceful cancellation.

### Stage 7 — Model testing and comparison

- Load one model at a time.
- Compare original and tuned responses to identical prompts.
- Test ordinary responses and exact Neuro protocol examples separately.
- Save prompts, outputs and environment metadata as evaluation results.

### Stage 8 — Export and Neuro integration preparation

- Export the LoRA adapter and a manifest with hashes and base-model identity.
- Offer merged GGUF conversion only when supported and confirmed.
- Validate reasoning separation and the exact CALL loop before labeling an artifact compatible.
- Provide rollback instructions; do not modify production settings automatically.

### Stage 9 — Optional F5-TTS

- Isolate voice dependencies.
- Start with zero-shot after rights confirmation.
- Keep voice optional and outside the LLM completion path.

### Stage 10 — End-to-end verification and documentation

- Use a tiny recording and a 1,000–2,000-example pilot dataset.
- Test restart recovery, cancellation, resume and export.
- Clearly separate tests performed locally, tests requiring the user's RTX 5070 Ti, and untested features.

## 6. Resource and safety rules

- Only one GPU-heavy task at a time.
- Ask before large downloads and show expected size where available.
- Do not silently install dependencies.
- Do not start training automatically.
- Do not delete source recordings or datasets without explicit confirmation.
- Do not load two Qwen copies simultaneously.
- Do not run trainer GPU jobs while Neuro At Home's model is loaded.
- Do not train private viewer data or arbitrary executable actions.
