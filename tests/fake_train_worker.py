"""Test double for training progress/checkpoint contract."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--cancel-file", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    output = Path(config["output_dir"])
    for step in range(1, 4):
        if Path(args.cancel_file).exists():
            checkpoint = output / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            print(json.dumps({"event": "error", "message": "cancelled by test"}), flush=True)
            raise SystemExit(1)
        time.sleep(0.02)
        print(json.dumps({"event": "progress", "value": step / 3, "message": f"step {step}", "loss": 1.0 / step}), flush=True)
    (output / "checkpoint-3").mkdir(parents=True, exist_ok=True)
    (output / "adapter").mkdir(parents=True, exist_ok=True)
    (output / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
    print(json.dumps({"event": "done"}), flush=True)


if __name__ == "__main__":
    main()
