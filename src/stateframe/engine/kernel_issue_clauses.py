"""Issue clauses: parse an issue's own numbered list items and render them as a bounded checklist.

Pure and stdlib only. ``issue_clauses`` reads numbered items (``1.`` or ``1)``) outside fenced code, joins their
wrapped and lettered sub-lines into one line, and tags each with the nearest markdown heading. ``render_table``
prints them as ``Clause N: text`` lines under a byte budget: full text first, then first sentences, then as many
leading clauses as fit, with a footer that says how many were dropped.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

MAX_TABLE_BYTES = 9000
MAX_CLAUSE_CHARS = 1600
SHORT_CLAUSE_CHARS = 160
_ELLIPSIS = "..."
_ITEM_RE = re.compile(r"^\s{0,3}(\d{1,3})[.)]\s+(\S.*)$")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*```")


@dataclass(frozen=True)
class IssueClause:
    number: str
    text: str
    section: str


@dataclass
class _OpenItem:
    number: str
    section: str
    parts: list[str] = field(default_factory=list)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _finish(item: _OpenItem | None, found: list[IssueClause]) -> None:
    if item is not None:
        found.append(IssueClause(number=item.number, text=_collapse(" ".join(item.parts)), section=item.section))


def issue_clauses(text: str) -> list[IssueClause]:
    """The issue's numbered items in document order, with their wrapped and sub-lines joined in.

    An open item ends at the next item, a heading, a fence, or a blank line followed by an unindented line.
    Fenced code is never list text: opening a fence ends the open item and everything inside is skipped.
    """
    found: list[IssueClause] = []
    section = ""
    current: _OpenItem | None = None
    blank_pending = False
    in_fence = False
    for raw in text.splitlines():
        if _FENCE_RE.match(raw):
            if not in_fence:
                _finish(current, found)
                current = None
            in_fence = not in_fence
            blank_pending = False
            continue
        if in_fence:
            continue
        if not raw.strip():
            blank_pending = True
            continue
        heading = _HEADING_RE.match(raw)
        if heading:
            _finish(current, found)
            current = None
            section = heading.group(1)
            blank_pending = False
            continue
        item = _ITEM_RE.match(raw)
        if item:
            _finish(current, found)
            current = _OpenItem(number=str(int(item.group(1))), section=section, parts=[item.group(2)])
            blank_pending = False
            continue
        was_blank = blank_pending
        blank_pending = False
        if current is None:
            continue
        if was_blank and not raw[0].isspace():
            _finish(current, found)
            current = None
            continue
        current.parts.append(raw.strip())
    _finish(current, found)
    return found


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - len(_ELLIPSIS)] + _ELLIPSIS


def _first_sentence(text: str) -> str:
    end = text.find(". ")
    return text if end < 0 else text[: end + 1]


def _short_cut(limit: int) -> Callable[[str], str]:
    return lambda text: _cap(_first_sentence(text), limit)


def _footer(dropped: int) -> str:
    return f"{_ELLIPSIS} ({dropped} more clauses; re-read the issue)"


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _labelled_lines(items: Sequence[IssueClause], cut: Callable[[str], str]) -> list[str]:
    """One line per clause; a ``[Section]`` line precedes each clause that starts a new section, when 2+ sections exist."""
    labelled = len({item.section for item in items if item.section}) >= 2
    lines: list[str] = []
    last_section = ""
    for item in items:
        if labelled and item.section and item.section != last_section:
            lines.append(f"[{item.section}]")
        last_section = item.section
        lines.append(f"Clause {item.number}: {cut(item.text)}")
    return lines


def _drop_to_fit(items: Sequence[IssueClause], short_limit: int, max_bytes: int) -> str:
    """The longest leading run of clauses whose render plus footer fits in ``max_bytes``."""
    total = len(items)
    for kept in range(total - 1, -1, -1):
        body = _labelled_lines(items[:kept], _short_cut(short_limit))
        out = "\n".join([*body, _footer(total - kept)])
        if _size(out) <= max_bytes:
            return out
    return _footer(total).encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def render_table(
    items: Sequence[IssueClause],
    max_bytes: int = MAX_TABLE_BYTES,
    max_clause_chars: int = MAX_CLAUSE_CHARS,
) -> str:
    """Render clauses as ``Clause N: text`` lines, never longer than ``max_bytes`` in UTF-8."""
    if max_bytes < 1 or max_clause_chars < len(_ELLIPSIS) + 1:
        raise ValueError("max_bytes must be positive and max_clause_chars must allow an ellipsis")
    full = "\n".join(_labelled_lines(items, lambda text: _cap(text, max_clause_chars)))
    if _size(full) <= max_bytes:
        return full
    short_limit = min(SHORT_CLAUSE_CHARS, max_clause_chars)
    short = "\n".join(_labelled_lines(items, _short_cut(short_limit)))
    if _size(short) <= max_bytes:
        return short
    return _drop_to_fit(items, short_limit, max_bytes)
