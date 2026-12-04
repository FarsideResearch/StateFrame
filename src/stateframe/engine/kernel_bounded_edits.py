"""Bounded edits: refuse str_replace rewrites that regenerate large spans of Python code.

Mode (STATEFRAME_BOUNDED_EDITS; off by default, and off leaves dispatch unchanged):
  on    an edit to a .py file is refused when it replaces more than REWRITE_MAX_OLD_BYTES bytes, or several
        existing definitions (REWRITE_MAX_DEFS) in more than REWRITE_MIN_DEF_BYTES bytes. The model is told to
        split the change into small per-function edits. Refused at most REWRITE_MAX_REFUSALS times per run, so a
        model that insists is never blocked forever.
Deterministic: no model call; the decision reads only the old_str and the path label.
"""
from __future__ import annotations

import os
from collections.abc import Mapping

SWITCH = "STATEFRAME_BOUNDED_EDITS"
MODES = ("off", "on")
REASON_CODE = "BOUNDED_EDIT"
REWRITE_MAX_OLD_BYTES = 4000
REWRITE_MAX_DEFS = 3
REWRITE_MIN_DEF_BYTES = 1500
REWRITE_MAX_REFUSALS = 3
_COUNTER = "_bounded_edit_refusals"
_DEF_PREFIXES = ("def ", "async def ", "class ")
_SKELETON_MAX_LINES = 12
_SKELETON_HEADER_CHARS = 120
_SKELETON_PREAMBLE = ("\nTarget these one at a time (each its own str_replace whose old_str is only that definition "
                      "or the lines inside it that must change):\n")


def mode(environ: Mapping[str, str] | None = None) -> str:
    values = os.environ if environ is None else environ
    value = str(values.get(SWITCH, "off") or "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {', '.join(MODES)}")
    return value


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _is_def(line: str) -> bool:
    return line.lstrip().startswith(_DEF_PREFIXES)


def _skeleton_lines(old_str: str, source: str) -> list[str]:
    """One ``- lines start-end: header`` entry per definition in old_str that can be located in source.

    Pure string work (sources may not parse, so no ast). A header is searched from the line where old_str
    starts in source, or from the top of source when old_str is not found there. A definition ends on the
    line before the next definition at the same or lower indentation, or on the last line of source.
    """
    source_lines = source.splitlines()
    anchor = source.find(old_str)
    first = source.count("\n", 0, anchor) if anchor >= 0 else 0
    entries: list[str] = []
    for header_line in old_str.splitlines():
        if not _is_def(header_line):
            continue
        header = header_line.strip()
        index = next((i for i in range(first, len(source_lines)) if source_lines[i].strip() == header), None)
        if index is None:
            continue
        indent = _indent(source_lines[index])
        end = len(source_lines)
        for later in range(index + 1, len(source_lines)):
            candidate = source_lines[later]
            if candidate.strip() and _is_def(candidate) and _indent(candidate) <= indent:
                end = later  # 0-based index of the next definition == 1-based number of the line before it
                break
        entries.append(f"- lines {index + 1}-{end}: {header[:_SKELETON_HEADER_CHARS]}")
    if len(entries) > _SKELETON_MAX_LINES:
        overflow = len(entries) - _SKELETON_MAX_LINES
        entries = entries[:_SKELETON_MAX_LINES] + [f"- ... and {overflow} more"]
    return entries


def refusal(measurement: object, old_str: str, path_label: str,
            environ: Mapping[str, str] | None = None, *, source: str | None = None) -> str | None:
    """Refusal text for a too-broad str_replace on a .py file, or None to let the edit proceed.

    When ``source`` (the file's current text) is given, the refusal also carries a skeleton: the line range and
    header of each definition old_str touches, so the model can target them one at a time.
    """
    if mode(environ) != "on":
        return None
    if not isinstance(old_str, str) or not isinstance(path_label, str) or not path_label.endswith(".py"):
        return None
    nbytes = len(old_str.encode("utf-8"))
    defs = sum(1 for line in old_str.splitlines() if line.lstrip().startswith(_DEF_PREFIXES))
    too_broad = nbytes > REWRITE_MAX_OLD_BYTES or (defs >= REWRITE_MAX_DEFS and nbytes > REWRITE_MIN_DEF_BYTES)
    if not too_broad:
        return None
    try:
        refusals = int(getattr(measurement, _COUNTER, 0) or 0)
    except (TypeError, ValueError):
        refusals = 0
    if refusals >= REWRITE_MAX_REFUSALS:
        return None
    refusals += 1
    try:
        setattr(measurement, _COUNTER, refusals)
    except (AttributeError, TypeError):
        return None
    journal = getattr(measurement, "journal", None)
    if journal is not None and callable(getattr(journal, "emit", None)):
        journal.emit("bounded_edit_refused", dispatch=False, path=path_label, old_bytes=nbytes,
                     defs=defs, refusals=refusals)
    text = (f"str_replace REJECTED {REASON_CODE}: this edit replaces {nbytes} bytes spanning {defs} existing "
            f"definitions in {path_label}. Change existing code surgically: replace only the one function or the "
            "few lines that need it, or add a new function. Split this into small per-function edits. ")
    if isinstance(source, str):
        entries = _skeleton_lines(old_str, source)
        if entries:
            text += _SKELETON_PREAMBLE + "\n".join(entries) + "\n"
    return text + "Nothing was changed."
