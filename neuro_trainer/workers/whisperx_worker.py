"""Real WhisperX worker; run only inside the isolated WhisperX Python environment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def emit(event: str, **data: Any) -> None:
    print(json.dumps({"event": event, **data}, ensure_ascii=False), flush=True)


def json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def check_cancel(path: Path | None) -> None:
    if path is not None and path.exists():
        raise InterruptedError("Остановлено пользователем")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="large-v2")
    parser.add_argument("--language", default="en")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--diarize", action="store_true")
    parser.add_argument("--cancel-file")
    args = parser.parse_args()
    output = Path(args.output)
    cancel_file = Path(args.cancel_file) if args.cancel_file else None
    temporary = output.with_name(output.stem + ".partial.json")
    try:
        check_cancel(cancel_file)
        emit("progress", value=0.05, message="Загружаю WhisperX")
        import whisperx  # type: ignore

        device = args.device
        audio = whisperx.load_audio(args.audio)
        model = whisperx.load_model(args.model, device, compute_type=args.compute_type)
        check_cancel(cancel_file)
        emit("progress", value=0.20, message="Распознаю речь")
        result = model.transcribe(audio, batch_size=args.batch_size)
        del model

        check_cancel(cancel_file)
        emit("progress", value=0.55, message="Выровняю timestamps")
        language = result.get("language") or args.language
        align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
        result = whisperx.align(result["segments"], align_model, metadata, audio, device, return_char_alignments=False)
        del align_model

        if args.diarize:
            check_cancel(cancel_file)
            token = os.environ.get("HF_TOKEN", "").strip()
            if not token:
                raise RuntimeError("Для diarization нужен HF_TOKEN в окружении; он не сохраняется приложением")
            emit("progress", value=0.72, message="Разделяю говорящих")
            from whisperx.diarize import DiarizationPipeline  # type: ignore

            diarizer = DiarizationPipeline(token=token, device=device)
            diarized = diarizer(audio)
            result = whisperx.assign_word_speakers(diarized, result)

        check_cancel(cancel_file)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(result, ensure_ascii=False, default=json_default), encoding="utf-8")
        os.replace(temporary, output)
        emit("progress", value=1.0, message="Расшифровка готова")
        emit("done", output=str(output), segments=len(result.get("segments", [])))
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        emit("error", message=str(exc)[:1000])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
