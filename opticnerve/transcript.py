from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from . import paths


def transcript_path(camera: str) -> Path:
    paths.runtime_dir().mkdir(parents=True, exist_ok=True)
    return paths.transcript_file(camera)


def append_transcript(camera: str, text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    now = time.time()
    record = {"ts": now, "iso": datetime.fromtimestamp(now).isoformat(timespec="seconds"), "text": cleaned}
    with transcript_path(camera).open("a", encoding="utf-8") as file_obj:
        file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")
    return True


def read_transcript(camera: str, minutes: float) -> List[Dict[str, Any]]:
    path = paths.transcript_file(camera)
    if not path.exists():
        return []
    cutoff = time.time() - minutes * 60.0
    result: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        # Tolerate a malformed/partial line (e.g. a daemon killed mid-write): skip it instead
        # of raising, so one corrupt line cannot permanently kill the always-on listen-daemon.
        # The rolling store is self-healing — prune_transcript rewrites the file and drops it.
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if float(record.get("ts", 0.0)) >= cutoff:
            result.append(record)
    return result


def prune_transcript(camera: str, window_minutes: float) -> None:
    kept = read_transcript(camera, window_minutes)
    path = transcript_path(camera)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in kept),
        encoding="utf-8",
    )
