"""UTF-8 fitting for micrograph evidence and issue excerpts."""

from __future__ import annotations

import re
from hashlib import sha256

_ELLIPSIS = "…"
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")


def byte_len(text: str) -> int:
    return len(text.encode("utf-8"))


def clip(text: str, limit: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    if limit < byte_len(_ELLIPSIS):
        return encoded[:max(0, limit)].decode("utf-8", errors="ignore")
    head = encoded[:limit - byte_len(_ELLIPSIS)].decode("utf-8", errors="ignore")
    return head.rstrip() + _ELLIPSIS


def path_label(path: str, limit: int) -> str:
    """Keep a distinct marker and show both ends of an unusually long path."""
    encoded = path.encode("utf-8")
    if len(encoded) <= limit:
        return path
    stamp = f"…{sha256(encoded).hexdigest()[:12]}…"
    room = limit - byte_len(stamp)
    if room <= 0:
        return clip(path, limit)
    head = room // 2
    return (encoded[:head].decode("utf-8", errors="ignore") + stamp
            + encoded[len(encoded) - (room - head):].decode("utf-8", errors="ignore"))


def _clause_reference(number: str) -> str:
    return f" (issue clause {number}; re-read it in the task)"


def clause_room(number: str) -> int:
    """Reserve space for the reference and a readable start of the clause."""
    return byte_len(_clause_reference(number)) + 15


def fit_clause(clause: str, number: str, limit: int) -> str:
    clause = clause.rstrip()
    full = clause if clause.endswith((".", "!", "?")) else clause + "."
    if byte_len(full) <= limit:
        return full
    first = _SENTENCE_END.search(clause)
    if first and byte_len(clause[:first.end()]) <= limit:
        return clause[:first.end()]
    reference = _clause_reference(number)
    return clip(clause, limit - byte_len(reference)) + reference
