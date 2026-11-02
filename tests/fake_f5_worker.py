"""Test double for F5 zero-shot process contract."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    print(json.dumps({"event": "progress", "value": 0.5, "message": "fake TTS"}), flush=True)
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\0\0" * 2400)
    print(json.dumps({"event": "done"}), flush=True)


if __name__ == "__main__":
    main()
