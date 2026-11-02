"""Real Unsloth QLoRA worker. Heavy imports stay inside the training environment."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any


def emit(event: str, **data: Any) -> None:
    print(json.dumps({"event": event, **data}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--cancel-file", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cancel_file = Path(args.cancel_file)
    started = time.monotonic()
    try:
        from datasets import load_dataset  # type: ignore
        from trl import SFTConfig, SFTTrainer  # type: ignore
        from transformers import TrainerCallback  # type: ignore
        from unsloth import FastLanguageModel  # type: ignore

        dataset_dir = Path(config["dataset_dir"])
        train = load_dataset("json", data_files=str(dataset_dir / "train.jsonl"), split="train")
        if config.get("max_examples") and len(train) > int(config["max_examples"]):
            train = train.select(range(int(config["max_examples"])))
        eval_path = dataset_dir / "eval.jsonl"
        evaluation = load_dataset("json", data_files=str(eval_path), split="train") if eval_path.is_file() and eval_path.stat().st_size else None

        emit("progress", value=0.02, message="Загружаю Qwen3-8B в 4-bit")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config.get("base_model") or "Qwen/Qwen3-8B",
            max_seq_length=int(config["max_seq_length"]),
            load_in_4bit=True,
            full_finetuning=False,
            revision=config.get("base_revision") or None,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=int(config["lora_rank"]),
            lora_alpha=int(config["lora_alpha"]),
            lora_dropout=0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )

        def render(batch):
            texts = []
            for messages in batch["messages"]:
                # Reasoning is never disabled. No reasoning_content is inserted into training history.
                texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
            return {"text": texts}

        train = train.map(render, batched=True, remove_columns=train.column_names)
        if evaluation is not None:
            evaluation = evaluation.map(render, batched=True, remove_columns=evaluation.column_names)

        class ProgressCallback(TrainerCallback):
            def __init__(self) -> None:
                self.total = 0

            def on_train_begin(self, args, state, control, **kwargs):
                self.total = max(1, state.max_steps)

            def on_step_end(self, args, state, control, **kwargs):
                if cancel_file.exists():
                    control.should_training_stop = True
                    control.should_save = True
                elapsed = max(0.001, time.monotonic() - started)
                ratio = min(0.99, state.global_step / self.total)
                eta = elapsed * (1 - ratio) / max(ratio, 0.001)
                emit("progress", value=ratio, message=f"Шаг {state.global_step}/{self.total}; ETA {eta / 60:.1f} мин",
                     step=state.global_step, total_steps=self.total, elapsed_s=elapsed, eta_s=eta)
                return control

            def on_log(self, args, state, control, logs=None, **kwargs):
                logs = logs or {}
                if "loss" in logs:
                    emit("progress", value=min(0.99, state.global_step / self.total),
                         message=f"Шаг {state.global_step}/{self.total}", loss=logs["loss"])

        output = Path(config["output_dir"])
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train,
            eval_dataset=evaluation,
            args=SFTConfig(
                output_dir=str(output),
                max_seq_length=int(config["max_seq_length"]),
                per_device_train_batch_size=1,
                gradient_accumulation_steps=int(config["gradient_accumulation"]),
                learning_rate=float(config["learning_rate"]),
                num_train_epochs=float(config["epochs"]),
                warmup_ratio=0.03,
                optim="adamw_8bit",
                bf16=bool(config.get("bf16", True)),
                logging_steps=5,
                save_strategy="steps",
                save_steps=int(config["save_steps"]),
                report_to="none",
                dataset_num_proc=2,
            ),
            callbacks=[ProgressCallback()],
        )
        emit("progress", value=0.05, message="Начинаю QLoRA")
        trainer.train(resume_from_checkpoint=config.get("resume") or None)
        adapter = output / "adapter"
        model.save_pretrained(str(adapter))
        tokenizer.save_pretrained(str(adapter))
        emit("progress", value=1.0, message="Обучение завершено")
        emit("done", adapter_dir=str(adapter))
    except Exception as exc:
        emit("error", message=str(exc)[:1500])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
