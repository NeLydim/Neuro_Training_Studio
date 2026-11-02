# Neuro At Home export and compatibility checklist

This checklist is based on `Neuro_At_Home` commit `6f263b8ff5cb4dcca058207033ec47a87c14d57c`.

## Artifact manifest

Every export should record:

- base model repository and exact revision;
- LoRA adapter files and SHA-256 hashes;
- merged model and GGUF hashes, when produced;
- conversion tool and version;
- chat template source;
- training dataset hash and example counts;
- whether the artifact is text-only;
- source commit of the Neuro compatibility contract;
- verification status: not tested, started, inference passed, reasoning passed, ACT/DELAY passed, inline CALL passed, web tool loop passed.

Do not mark an artifact compatible merely because a `.gguf` file exists.

## Required preflight

1. Close or unload Neuro At Home's current model through its own interface.
2. Preserve the original model and `data/settings.json`; make a separate backup before any manual test change.
3. Confirm sufficient VRAM, RAM and disk space for the selected artifact.
4. Use a merged GGUF made from the same Qwen3-8B base used for training.
5. For text-only Qwen3-8B, explicitly disable vision in the separate test profile. Never reuse the Qwen3.8 mmproj with it.

## Inference checks

- llama-server starts with Neuro's required arguments and `/health` succeeds.
- A real `/v1/chat/completions` request returns visible text.
- Reasoning arrives in `reasoning_content`, not as `<think>` inside visible content.
- No reasoning is disabled to force compatibility.
- Long prompts do not break the chat template or exceed the selected context.

## Protocol checks

ACT example:

```text
<|ACT {"emotion":"curious"}|> Хм, правда?
```

DELAY example:

```text
<|DELAY 1|>
```

Inline CALL example, only when the corresponding action is registered and allowed:

```text
<|CALL ["gif", {"tag":"happy"}]|>
```

Web tool-loop shape:

```text
assistant: optional visible text + exact raw CALL marker
user:      existing TOOL_RESULT or TOOL_NOTE with the result
assistant: follow-up response
```

The application must test that unknown or malformed calls are not executed and that all actual calls pass through Neuro's existing `CapabilityExecutor` and permission UI.

## Rollback

Restore the preserved model path and settings, then restart the model through Neuro At Home. Do not delete the exported artifact as part of rollback.

## Current known limitation

The initial Qwen3-8B artifact is text-only. Full compatibility with Neuro At Home vision is not claimed. A future multimodal artifact requires its own compatible projector and a new verification run.
