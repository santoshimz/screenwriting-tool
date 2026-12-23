"""Atomic JSON publication shared by project bundles and checkpoints."""
import json
import time
import uuid
from pathlib import Path
from typing import Any


def publish_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for attempt in range(5):
            try:
                temp.replace(path)
                return
            except PermissionError as exc:
                # Windows readers can briefly prevent an atomic rename.
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                    raise
                time.sleep(0.01 * 2**attempt)
    finally:
        temp.unlink(missing_ok=True)
