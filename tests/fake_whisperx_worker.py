"""Test double for the WhisperX process contract; never used by the application."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--diarize", action="store_true")
    args, _ = parser.parse_known_args()
    print(json.dumps({"event": "progress", "value": 0.5, "message": "Fake transcription"}), flush=True)
    result = {
        "language": "en",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.2, "text": " Hello Neuro.", "speaker": "SPEAKER_00"},
            {"id": 1, "start": 1.3, "end": 2.6, "text": " Hello world.", "speaker": "SPEAKER_01"},
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps({"event": "done", "segments": 2}), flush=True)


if __name__ == "__main__":
    main()
