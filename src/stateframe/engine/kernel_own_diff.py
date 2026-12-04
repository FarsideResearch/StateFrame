"""Own-change diff: the model's product edits since the run started, rendered for one message to the model.

Created files are named with their line count (their text already reached the model through its own writes),
modified files are shown as unified diffs, and deleted files are named. Output is capped at ``max_bytes`` (UTF-8):
the header and the file list always come first, full diffs go to the smallest modified files that fit, and each
modified file that does not fit gets a one-line summary. If even the summaries do not fit, the list is cut and ends
with a "... (N more changed files)" line. Pure: compares two path -> text snapshots and never touches the filesystem.
"""
from __future__ import annotations

import difflib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

MAX_DIFF_BYTES = 8000
CREATED = "created"
MODIFIED = "modified"
DELETED = "deleted"
_KIND_ORDER = {CREATED: 0, DELETED: 1, MODIFIED: 2}
_OMITTED_MARK = "... ({dropped} more changed files)\n"


@dataclass(frozen=True)
class _Entry:
    kind: str
    path: str
    full: str  # the diff for a modified file, or the one line for created/deleted files
    summary: str  # the one-line stand-in used when ``full`` does not fit


def own_changes(initial: Mapping[str, str | None], current: Mapping[str, str | None]) -> dict[str, str]:
    """Path -> "created" | "modified" | "deleted" for every path whose value differs; None or missing is absent."""
    changes: dict[str, str] = {}
    for path in sorted(set(initial) | set(current)):
        before = initial.get(path)
        after = current.get(path)
        if before == after:
            continue
        if before is None:
            changes[path] = CREATED
        elif after is None:
            changes[path] = DELETED
        else:
            changes[path] = MODIFIED
    return changes


def render_own_diff(
    initial: Mapping[str, str | None],
    current: Mapping[str, str | None],
    max_bytes: int = MAX_DIFF_BYTES,
    context: int = 2,
) -> str:
    """The model's own changes as one message body, at most ``max_bytes`` UTF-8 bytes; "" when nothing changed."""
    if max_bytes < 0:
        raise ValueError("max_bytes must be >= 0")
    if context < 0:
        raise ValueError("context must be >= 0")
    changes = own_changes(initial, current)
    if not changes:
        return ""
    header = _header(changes)
    entries = _entries(initial, current, changes, context)
    summaries = [entry.summary for entry in entries]
    base = _size(header) + sum(_size(text) for text in summaries)
    if base > max_bytes:
        return _cut(header, summaries, max_bytes)
    rendered = list(summaries)
    budget = max_bytes - base
    # Smallest diffs get the room first. Each admitted diff costs its extra bytes over its summary, so the total
    # stays within max_bytes by construction.
    for index in sorted(range(len(entries)), key=lambda i: (_size(entries[i].full), entries[i].path)):
        entry = entries[index]
        extra = _size(entry.full) - _size(entry.summary)
        if extra <= budget:
            rendered[index] = entry.full
            budget -= extra
    return header + "".join(rendered)


def _header(changes: Mapping[str, str]) -> str:
    counts = Counter(changes.values())
    return (f"Changed files: {len(changes)} (created {counts[CREATED]}, modified {counts[MODIFIED]}, "
            f"deleted {counts[DELETED]})\n")


def _entries(
    initial: Mapping[str, str | None],
    current: Mapping[str, str | None],
    changes: Mapping[str, str],
    context: int,
) -> list[_Entry]:
    """Created files, then deleted, then modified; path order within each group."""
    entries: list[_Entry] = []
    for path, kind in sorted(changes.items(), key=lambda item: (_KIND_ORDER[item[1]], item[0])):
        if kind == CREATED:
            line = f"created {path} ({len(_text(current, path).splitlines())} lines)\n"
            entries.append(_Entry(kind, path, line, line))
        elif kind == DELETED:
            line = f"deleted {path}\n"
            entries.append(_Entry(kind, path, line, line))
        else:
            diff = _unified(path, _text(initial, path), _text(current, path), context)
            added, removed = _diff_stats(diff)
            summary = f"modified {path} (+{added} -{removed} lines; diff omitted for size)\n"
            entries.append(_Entry(kind, path, "".join(diff), summary))
    return entries


def _cut(header: str, pieces: list[str], max_bytes: int) -> str:
    """The longest prefix of ``pieces`` that fits after ``header``, followed by a count of the dropped entries."""
    total = len(pieces)
    best_kept: int | None = None
    used = _size(header)
    for kept in range(total + 1):
        if kept:
            used += _size(pieces[kept - 1])
        dropped = total - kept
        tail = _OMITTED_MARK.format(dropped=dropped) if dropped else ""
        if used + _size(tail) <= max_bytes:
            best_kept = kept
    if best_kept is None:
        # Only reachable with a cap smaller than the header plus the count line; keep the bytes that fit.
        return _hard_cut(header + _OMITTED_MARK.format(dropped=total), max_bytes)
    dropped = total - best_kept
    tail = _OMITTED_MARK.format(dropped=dropped) if dropped else ""
    return header + "".join(pieces[:best_kept]) + tail


def _unified(path: str, before: str, after: str, context: int) -> list[str]:
    diff = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        n=context,
    )
    return _ensure_newlines(list(diff))


def _diff_stats(diff: list[str]) -> tuple[int, int]:
    """Added and removed line counts of a unified diff, skipping the two ---/+++ header lines."""
    body = diff[2:]
    added = sum(1 for line in body if line.startswith("+"))
    removed = sum(1 for line in body if line.startswith("-"))
    return added, removed


def _ensure_newlines(lines: list[str]) -> list[str]:
    return [line if line.endswith("\n") else line + "\n" for line in lines]


def _text(snapshot: Mapping[str, str | None], path: str) -> str:
    return snapshot.get(path) or ""


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _hard_cut(text: str, max_bytes: int) -> str:
    return text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
