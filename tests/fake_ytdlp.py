"""Test double for yt-dlp CLI; verifies the adapter without network access."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


args_path = os.environ.get("FAKE_YTDLP_ARGS")
if args_path:
    Path(args_path).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")

if "--dump-single-json" in sys.argv:
    info = {
        "id": "dQw4w9WgXcQ",
        "title": "Tiny public video",
        "uploader": "Test channel",
        "duration": 5.5,
        "availability": "public",
        "age_limit": 0,
        "is_live": False,
        "formats": [
            {"format_id": "video", "vcodec": "h264", "acodec": "none", "filesize": 1000},
            {"format_id": "audio", "vcodec": "none", "acodec": "aac", "filesize": 200},
        ],
    }
    print(json.dumps(info))
    raise SystemExit(0)

template = sys.argv[sys.argv.index("-o") + 1]
output = Path(template.replace("%(id)s", "dQw4w9WgXcQ").replace("%(ext)s", "mp4"))
output.parent.mkdir(parents=True, exist_ok=True)
print("BYTES:500/1200/1200", flush=True)
print("BYTES:1200/1200/1200", flush=True)
output.write_bytes(b"tiny downloaded media")
print(str(output), flush=True)
