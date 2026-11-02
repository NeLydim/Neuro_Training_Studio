"""Real F5-TTS zero-shot worker, isolated from the LLM environment."""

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
        emit("progress", value=0.05, message="Загружаю F5-TTS и веса")
        from f5_tts.api import F5TTS  # type: ignore
        import soundfile as sf  # type: ignore

        model = F5TTS(model=config.get("model", "F5TTS_v1_Base"))
        emit("progress", value=0.40, message="Синтезирую речь zero-shot")
        audio, sample_rate, _spectrogram = model.infer(
            config["reference_audio"], config["reference_text"], config["generated_text"])
        output = Path(config["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output), audio, sample_rate)
        emit("progress", value=1.0, message="Аудио готово")
        emit("done", output=str(output))
    except Exception as exc:
        emit("error", message=str(exc)[:1500])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
