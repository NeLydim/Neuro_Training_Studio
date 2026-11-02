"""Test double for GGUF conversion output contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    print(json.dumps({"event": "progress", "value": 0.5, "message": "fake merge"}), flush=True)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "model-q4_k_m.gguf").write_bytes(b"fake gguf")
    print(json.dumps({"event": "done"}), flush=True)


if __name__ == "__main__":
    main()
