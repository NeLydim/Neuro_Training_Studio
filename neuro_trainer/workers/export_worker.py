"""Real LoRA merge and GGUF conversion worker; requires Unsloth in the child environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def emit(event: str, **data) -> None:
    print(json.dumps({"event": event, **data}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    try:
        emit("progress", value=0.05, message="Загружаю базовую модель для merge")
        from peft import PeftModel  # type: ignore
        from unsloth import FastLanguageModel  # type: ignore

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config["base_model"],
            max_seq_length=2048,
            load_in_4bit=False,
            full_finetuning=False,
            revision=config.get("base_revision") or None,
        )
        emit("progress", value=0.35, message="Объединяю LoRA с копией базовой модели")
        model = PeftModel.from_pretrained(model, config["adapter_dir"])
        model = model.merge_and_unload()
        emit("progress", value=0.65, message="Конвертирую в GGUF; это может занять много RAM")
        model.save_pretrained_gguf(config["output_dir"], tokenizer,
                                   quantization_method=config.get("quantization", "q4_k_m"))
        emit("progress", value=1.0, message="GGUF готов")
        emit("done", output_dir=config["output_dir"])
    except Exception as exc:
        emit("error", message=str(exc)[:1500])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
