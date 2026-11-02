# Neuro At Home architecture audit

Audit date: 2026-11-02  
Audited upstream: `NeLydim/Neuro_At_Home`  
Audited branch: `claude/relaxed-meitner-g9rfcy`  
Audited commit: `6f263b8ff5cb4dcca058207033ec47a87c14d57c`

This document records facts found in source code. It does not authorize changes to Neuro At Home. The training application is a separate product and must not import or modify the production project.

## 1. Process and UI architecture

- The desktop shell is Electron 44.5.1 (`app/package.json`).
- The Python core runs FastAPI on `127.0.0.1:8182` and owns a separate llama-server, normally on `127.0.0.1:8181`.
- The core starts and stops its own llama-server, checks `/health`, performs a real chat self-check, watches crashes and video memory, and validates the server build and arguments.
- The production model is configured by `llm.model_path` in `data/settings.json`. Changing it triggers an llama-server restart.
- The default production model is a multimodal Qwen3.8-27B GGUF with a matching mmproj projector. This is not Qwen3-8B.

Primary source files:

- `core/neuro_core/config.py`
- `core/neuro_core/llama/manager.py`
- `core/neuro_core/app.py`
- `app/package.json`

## 2. Actual inference interface

Neuro communicates with llama-server through the OpenAI-compatible endpoint:

```text
POST /v1/chat/completions
```

Streaming uses SSE. `delta.content` is concatenated losslessly. `delta.reasoning_content` is a separate channel shown only in the Thoughts window. Reasoning is never stored in history, voice, memory or logs. The production rules prohibit disabling reasoning.

The prompt has one initial system message, stored dialogue history and dynamic context attached to the latest user message. The system message includes the editable persona, trait descriptions and program-generated marker rules.

The running configuration uses, among other options:

```text
-ngl 99 -c 24576 -np 1 -ctk q8_0 -ctv q8_0
--jinja --no-reasoning-preserve
```

Vision adds `--mmproj` and `--image-max-tokens`. Consequently, replacing only the GGUF with a text-only Qwen3-8B is not a compatible full-feature replacement: the old projector must not be paired with the new model.

Primary source files:

- `core/neuro_core/llm/client.py`
- `core/neuro_core/persona/prompt.py`
- `core/neuro_core/chat/engine.py`
- `core/neuro_core/llama/manager.py`

## 3. Exact ACT, DELAY and CALL grammar

The current parser recognizes case-sensitive markers with a maximum length of 512 characters:

```text
<|ACT {"emotion":"neutral"}|>
<|DELAY 1|>
<|CALL ["name", {"argument":"value"}]|>
```

The parser also accepts the production model's known malformed form `<CALL …|>` (missing the opening bar). Invalid known markers are removed from visible text but are not executed. Unfinished marker candidates become ordinary text at end of stream.

ACT emotions are limited to:

```text
happy, sad, angry, think, surprised, awkward, question, curious, neutral
```

Primary source files:

- `core/neuro_core/llm/markers.py`
- `core/neuro_core/llm/assembler.py`

## 4. Two different CALL flows

### 4.1 Inline actions without a model-visible result

The audited inline registry contains `gif` and `remember`. These actions produce attachments or side effects, not a tool result for the model. They run through `CapabilityExecutor`, including schema, settings and permission checks.

### 4.2 Tool loop with a result and follow-up response

`web_search`, `web_fetch` and `web_extract` return a result to the model. The engine stops the current request at the CALL, executes the tool through the existing permission system, then starts another request in the same attempt.

The continuation messages are:

```text
assistant: preceding visible text + the exact raw CALL marker
user:      TOOL_RESULT or TOOL_NOTE containing the tool result
assistant: follow-up response
```

At most three tool calls are allowed per turn. Tool results are not stored as dialogue history; only final visible answers and tool metadata are stored. Untrusted tool output is explicitly marked as data, not instructions.

The training application must preserve this distinction. It must not invent a generic tool role or a new CALL syntax.

Primary source files:

- `core/neuro_core/actions.py`
- `core/neuro_core/chat/engine.py`
- `core/neuro_core/web/tools.py`
- `core/neuro_core/capabilities/`

## 5. Avatar, voice, memory and external actions

- Avatar emotion changes are driven primarily by ACT markers. The training application does not need direct avatar control.
- Voice synthesis consumes the final visible text after marker removal. Voice is an independent subsystem and does not define the LLM interchange format.
- Persona, dynamic traits, long-term memory, conversation history and tool execution are separate from model weights. A LoRA adapter must not replace them.
- The current Minecraft module is a supervised lifecycle foundation. It does not justify inventing Minecraft CALL training examples. Tool examples should be added only from actual registered protocols and verified fixtures.
- No arbitrary model-generated code execution was found or is permitted.

## 6. Compatibility path for a fine-tuned model

The least invasive path is:

1. Train only a Qwen3-8B LoRA adapter while preserving its original base model.
2. Merge a copy of the adapter with the same base model and convert the result to GGUF.
3. In a separate test configuration of Neuro At Home, point `llm.model_path` to the merged GGUF and restart llama-server.
4. Verify startup, real inference, reasoning separation, ACT/DELAY, inline CALL and the web tool loop before considering replacement.
5. Keep the original model and settings untouched and provide a rollback path.

A raw LoRA adapter is not the currently documented `llm.model_path` interface. Exporting an adapter and declaring Neuro compatibility without conversion and testing would be incorrect.

### Vision limitation

Qwen3-8B in the supplied plan is a text model. The existing Qwen3.8 mmproj is not a valid projector for it. A Qwen3-8B test profile therefore needs vision disabled explicitly, with the limitation shown to the user. Full vision compatibility requires a separate compatible multimodal model/projector and is outside the initial training stage.

### Reasoning limitation

The training/export pipeline must test that the chosen GGUF and chat template produce `reasoning_content` separately. It must not use `enable_thinking=false`, `--reasoning off`, or an equivalent workaround to make the model fit Neuro.

### CALL training limitation

Normal Neuro history stores visible assistant text without markers. Therefore, protocol examples cannot be reconstructed reliably from stored history alone. The dataset editor needs a separate verified protocol-example path using exact marker text and actual tool-loop transcripts or fixtures.

## 7. Hardware evidence and current detection requirement

Historical measurements from the user's PC, dated 2026-10-06:

- Windows 11 Pro 10.0.26100;
- AMD Ryzen 7 7800X3D;
- 31.1 GiB RAM;
- NVIDIA GeForce RTX 5070 Ti, 16303 MiB VRAM;
- 577.4 GiB free on drive C at that time;
- llama.cpp build 11258 with CUDA 13.

These are historical records, not a live hardware check in this development environment. The desktop application must detect the current machine itself and must not claim that training fits solely because the GPU name matches.

The current production model occupies almost all available VRAM. Neuro At Home and its llama-server must be unloaded before transcription or training. Model merging and conversion may also require substantial RAM and disk space and must be confirmed separately.

## 8. Components to reuse rather than rebuild

- Existing FFmpeg installation, when present and validated.
- WhisperX for transcription and diarization.
- Unsloth, TRL, PEFT and Transformers for QLoRA.
- llama.cpp for GGUF conversion and inference validation.
- The existing Neuro At Home installation for final integration testing only, never as a runtime dependency of the trainer.
- Existing marker grammar and protocol fixtures as compatibility references, with source commit recorded.

The trainer will not rebuild WhisperX, Unsloth, F5-TTS, llama.cpp or Neuro At Home itself.

## 9. Safety and isolation decisions

- No changes to production Neuro At Home files or settings.
- No automatic training, large downloads, voice training or model distribution.
- No concurrent GPU-heavy tasks.
- No direct avatar control or arbitrary action execution by the trainer.
- No viewer private information in training data.
- No claim of an identical personality or full compatibility before real hardware tests.
