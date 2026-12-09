"""Subframe unit accounting that must survive a killed child.

``proc/<incarnation>/engine-log-truncated.json``: the host's log pump capped a
child's output and dropped bytes between the kept head and tail.
"""
from __future__ import annotations

import json
from pathlib import Path

LOG_TRUNCATION_FILE = "engine-log-truncated.json"


def log_truncations(run_dir: Path) -> list[dict[str, object]]:
    """Truncation receipts of every incarnation's engine.log, oldest first."""
    proc = Path(run_dir) / "proc"
    if not proc.is_dir():
        return []
    out = []
    for folder in sorted((p for p in proc.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
        path = folder / LOG_TRUNCATION_FILE
        if not path.is_file() or path.is_symlink():
            continue
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(item, dict) and type(item.get("dropped_bytes")) is int and item["dropped_bytes"] > 0:
            out.append({"incarnation": int(folder.name), "dropped_bytes": item["dropped_bytes"]})
    return out
