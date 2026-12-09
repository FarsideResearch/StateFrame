"""Subframe unit accounting that must survive a killed child.

Two durable facts live beside a unit's run directory:

* ``proc/<incarnation>/engine-log-truncated.json``: the host's log pump capped a
  child's output and dropped bytes between the kept head and tail.
* ``sends-killed.jsonl``: a request the child's send ledger authorized but the
  child never recorded in ``sends.jsonl`` because it was killed mid-request.
  These rows live in their own file so the replay tape built from ``sends.jsonl``
  and ``wire/`` stays untouched.

Readers treat an in-flight request with unknown tokens as making every token
total a lower bound, never as zero.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

LOG_TRUNCATION_FILE = "engine-log-truncated.json"
KILLED_SENDS_FILE = "sends-killed.jsonl"
SEND_LEDGER_FILE = "sends-ledger.jsonl"


def _jsonl(path: Path) -> list[dict]:
    """Complete object rows only; a torn final line from a killed writer is ignored."""
    if not path.is_file() or path.is_symlink():
        return []
    rows = []
    for line in path.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def recorded_send_indexes(run_dir: Path) -> set[int]:
    """Send indexes present in sends.jsonl of the current or any archived attempt."""
    paths = [run_dir / "sends.jsonl"]
    attempts = run_dir / "attempts"
    if attempts.is_dir():
        paths.extend(attempts.glob("[0-9]*/sends.jsonl"))
    return {row["send"] for path in paths for row in _jsonl(path)
            if type(row.get("send")) is int and row["send"] >= 1}


def _ledger_index(send_id: str) -> int | None:
    # send_id is "<incarnation>:<pid>:<send index>:<attempt>:<wire digest>".
    parts = send_id.split(":")
    if len(parts) != 5 or not parts[2].isdigit():
        return None
    index = int(parts[2])
    return index if index >= 1 else None


def _token(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def unrecorded_inflight(run_dir: Path) -> list[dict[str, object]]:
    """Rows for authorized sends that have no sends.jsonl record, one per send index.

    Tokens come from a settled ledger usage when the child died after settling but
    before recording; otherwise they are unknown (null).
    """
    run_dir = Path(run_dir)
    recorded = recorded_send_indexes(run_dir)
    groups: dict[int, dict[str, object]] = {}
    for row in _jsonl(run_dir / SEND_LEDGER_FILE):
        send_id = row.get("send_id")
        index = _ledger_index(send_id) if isinstance(send_id, str) else None
        if index is None or index in recorded:
            continue
        group = groups.setdefault(index, {"send_ids": [], "usage": None})
        if row.get("state") == "AUTHORIZED" and send_id not in group["send_ids"]:
            group["send_ids"].append(send_id)
        elif row.get("state") == "SETTLED" and isinstance(row.get("usage"), dict) and row["usage"]:
            group["usage"] = row["usage"]
    rows = []
    for index in sorted(groups):
        usage = groups[index]["usage"] or {}
        prompt, completion = _token(usage.get("prompt_tokens")), _token(usage.get("completion_tokens"))
        rows.append({"send": index, "killed": True, "send_ids": groups[index]["send_ids"],
                     "prompt_tokens": prompt, "completion_tokens": completion,
                     "tokens_unknown": prompt is None or completion is None})
    return rows


def killed_rows(run_dir: Path) -> list[dict[str, object]]:
    return [row for row in _jsonl(Path(run_dir) / KILLED_SENDS_FILE)
            if type(row.get("send")) is int and row.get("killed") is True]


def record_killed_inflight(run_dir: Path, *, reason: str) -> list[dict[str, object]]:
    """Durably append rows for unrecorded in-flight sends; idempotent per send index.

    Call only after the child family is gone: no concurrent sends.jsonl writer exists.
    """
    run_dir = Path(run_dir)
    existing = {row["send"] for row in killed_rows(run_dir)}
    new = [dict(row, reason=str(reason)[:300]) for row in unrecorded_inflight(run_dir)
           if row["send"] not in existing]
    if not new:
        return []
    path = run_dir / KILLED_SENDS_FILE
    if path.is_symlink():
        raise OSError(f"killed-send record is a symlink: {path}")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in new).encode("utf-8")
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return new


def inflight_usage(run_dir: Path) -> tuple[int, int, int, int]:
    """(requests, prompt_tokens, completion_tokens, unknown_token_requests) not in sends.jsonl.

    Durable killed rows and still-derivable ledger gaps are merged by send index,
    and indexes later recorded in sends.jsonl are excluded, so nothing counts twice.
    """
    run_dir = Path(run_dir)
    recorded = recorded_send_indexes(run_dir)
    by_index = {row["send"]: row for row in unrecorded_inflight(run_dir)}
    for row in killed_rows(run_dir):
        if row["send"] not in recorded:
            by_index.setdefault(row["send"], row)
    prompt = completion = unknown = 0
    for row in by_index.values():
        p, c = _token(row.get("prompt_tokens")), _token(row.get("completion_tokens"))
        prompt += p or 0
        completion += c or 0
        unknown += p is None or c is None
    return len(by_index), prompt, completion, unknown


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
