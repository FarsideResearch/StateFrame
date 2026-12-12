"""Design-note clause matching shared by the untouched-module advisory, the testmaker and the mg kernels.

Paragraph splitting, numbered clause extraction and module/paragraph matching. Pure functions, no per-run state.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Final

EDIT_TOOLS: Final = frozenset({"edit", "str_replace", "file_create"})

_PARA_SPLIT: Final = re.compile(r"\n\s*\n")
_CLAUSE: Final = re.compile(r"(?ms)^(\d+)\. (.*?)(?=^\d+\. |^#|\Z)")
_CLAUSE_HEAD: Final = re.compile(r"\W*(?:clause|requirement)\s+(\d+)", re.I)
_NAME: Final = re.compile(r"^\s*(?:class|def)\s+([A-Za-z]\w{4,})", re.M)


def paragraphs(note: str) -> list[str]:
    """Split a design note on blank lines, dropping empty chunks."""
    return [p.strip() for p in _PARA_SPLIT.split(note) if p.strip()]


def clause_texts(issue: str) -> dict[str, str]:
    """Map clause number to its text from a numbered issue body. A later duplicate number wins, as in the reference."""
    return {m.group(1): m.group(2) for m in _CLAUSE.finditer(issue)}


def module_patterns(path: str, new_source: str, disk_source: str) -> list[str]:
    """Build the match patterns for a module: its stem (words joined loosely) plus each class/def name >= 5 chars."""
    stem = os.path.splitext(os.path.basename(path))[0]
    stem_pat = r"[_\s-]?".join(re.escape(w) for w in stem.split("_"))
    names = {n for n in _NAME.findall(new_source + disk_source) if not n.startswith("_")}
    return [stem_pat] + [r"\b" + re.escape(n) + r"\b" for n in sorted(names)]


def _text_for(paragraph: str, clauses: Mapping[str, str]) -> str:
    """Return the paragraph, plus the issue's clause text when the paragraph is headed 'Clause N' or 'Requirement N'."""
    head = _CLAUSE_HEAD.match(paragraph)
    if head is None:
        return paragraph
    return paragraph + "\n" + clauses.get(head.group(1), "")


def matched(note: str, issue: str, path: str, new_source: str, disk_source: str = "") -> list[str]:
    """Return the note paragraphs that concern the module at path, in note order.

    All patterns are OR-ed into one compiled alternation. Whether a paragraph matches any pattern is unchanged, and the
    per-paragraph cost stays flat as the number of class/def names grows.
    """
    paras = paragraphs(note)
    if not paras:
        return []
    clauses = clause_texts(issue)
    patterns = module_patterns(path, new_source, disk_source)
    combined = re.compile("|".join(f"(?:{p})" for p in patterns), re.I)
    return [p for p in paras if combined.search(_text_for(p, clauses))]


def eligible(tool: str, path: str) -> bool:
    """True for a product .py module edited or created by an edit tool. Tests, _witness trees and __init__ are skipped."""
    if tool not in EDIT_TOOLS or not path.endswith(".py"):
        return False
    parts = PurePosixPath(path).parts
    if not parts or parts[0] == "tests" or "_witness" in parts:
        return False
    return os.path.splitext(parts[-1])[0] != "__init__"
