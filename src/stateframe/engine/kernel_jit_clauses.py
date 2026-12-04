"""JIT clause splice: re-surface design-note paragraphs for a module at its first edit.

When the model first edits or creates a product module, the paragraphs of the design note that concern that module
are appended to the tail of that tool result, so the model checks what it just wrote against them before it runs the
tests. Each path fires at most once per run and each paragraph is sent at most once per run. Default off; enable with
STATEFRAME_JIT_CLAUSES=on.

Regexes, matching and the first-edit gate follow the measured reference implementation exactly.
Only the state (fired paths, sent paragraphs) is held per JitState instance, never at module level.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Final

SWITCH: Final = "STATEFRAME_JIT_CLAUSES"
BUDGET_ENV: Final = "STATEFRAME_JIT_CLAUSES_BYTES"
DEFAULT_BUDGET: Final = 12000
EDIT_TOOLS: Final = frozenset({"edit", "str_replace", "file_create"})
HEADER: Final = (
    "[CLAUSES FOR {path}] The parts of your design this module must satisfy. Check what you just wrote "
    "against each one and fix anything missing before you run the tests:"
)

TIMING_ENV: Final = "STATEFRAME_JIT_CLAUSES_TIMING"
TIMINGS: Final = ("after", "before")
# Hold text shown before the first edit, verbatim (the JIT block follows it unchanged).
HOLD_TEXT: Final = ("NOT APPLIED YET: nothing was written. Before you write this module, here is what your design "
                    "says it must do. Write it again with all of these covered.")

_ON: Final = frozenset({"on", "1", "true"})
_PARA_SPLIT: Final = re.compile(r"\n\s*\n")
_CLAUSE: Final = re.compile(r"(?ms)^(\d+)\. (.*?)(?=^\d+\. |^#|\Z)")
_CLAUSE_HEAD: Final = re.compile(r"\W*(?:clause|requirement)\s+(\d+)", re.I)
_NAME: Final = re.compile(r"^\s*(?:class|def)\s+([A-Za-z]\w{4,})", re.M)


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when the JIT clause switch is on. Reads os.environ when no mapping is given."""
    if environ is None:
        raw = os.environ.get("STATEFRAME_JIT_CLAUSES", "off")
    else:
        raw = environ.get(SWITCH, "off")
    return raw.strip().lower() in _ON


def budget(environ: Mapping[str, str] | None = None) -> int:
    """Return the per-block byte budget. Missing, non-integer or non-positive values fall back to the default."""
    if environ is None:
        raw = os.environ.get("STATEFRAME_JIT_CLAUSES_BYTES")
    else:
        raw = environ.get(BUDGET_ENV)
    if raw is None:
        return DEFAULT_BUDGET
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_BUDGET
    return value if value > 0 else DEFAULT_BUDGET


def timing(environ: Mapping[str, str] | None = None) -> str:
    """after (default): clauses ride the first applied write's result. before: that write is held."""
    if environ is None:
        raw = os.environ.get("STATEFRAME_JIT_CLAUSES_TIMING", "after")
    else:
        raw = environ.get(TIMING_ENV, "after")
    value = str(raw).strip().lower()
    return value if value in TIMINGS else "after"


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


def _disk_source(root: str | os.PathLike[str], path: str) -> str:
    """Read root/path when it is a file inside root. Anything resolving outside root yields ''."""
    try:
        root_resolved = Path(root).resolve()
        target = (root_resolved / path).resolve()
    except (OSError, RuntimeError, ValueError):
        return ""
    if target == root_resolved or not target.is_relative_to(root_resolved) or not target.is_file():
        return ""
    try:
        return target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _fit(candidates: list[str], path: str, budget_bytes: int) -> list[str]:
    """Keep the leading whole paragraphs whose rendered block stays within budget_bytes (UTF-8 bytes)."""
    size = len(("\n\n" + HEADER.format(path=path) + "\n\n").encode("utf-8"))
    kept: list[str] = []
    for paragraph in candidates:
        cost = len(paragraph.encode("utf-8")) + (2 if kept else 0)
        if size + cost > budget_bytes:
            break
        size += cost
        kept.append(paragraph)
    return kept


class JitState:
    """Per-run first-edit dedup: each path fires at most once, and the same paragraph is never sent twice in one run."""

    def __init__(self) -> None:
        self._fired: set[str] = set()
        self._sent: set[str] = set()

    def block(
        self,
        *,
        tool: str,
        path: str,
        new_source: str,
        root: str | os.PathLike[str],
        note: str,
        issue: str,
        budget_bytes: int,
    ) -> str:
        """Return the clause block to append to this tool result, or '' when nothing should be sent."""
        if not note or not eligible(tool, path) or path in self._fired:
            return ""
        # Mark on the first eligible call even when nothing matches, as the reference does.
        self._fired.add(path)
        disk_source = _disk_source(root, path)
        hits = matched(note, issue, path, new_source, disk_source)
        candidates = list(dict.fromkeys(p for p in hits if p not in self._sent))
        kept = _fit(candidates, path, budget_bytes)
        if not kept:
            return ""
        self._sent.update(kept)
        return "\n\n" + HEADER.format(path=path) + "\n\n" + "\n\n".join(kept)

    def hold(
        self,
        *,
        tool: str,
        path: str,
        new_source: str,
        root: str | os.PathLike[str],
        note: str,
        issue: str,
        budget_bytes: int,
    ) -> str:
        """before timing: the refusal text for the first write to a module that has matching clauses.

        '' means apply the write normally: no clauses, not eligible, or this module was already
        considered. Exactly one hold per module; the rewrite that follows applies.
        """
        block = self.block(tool=tool, path=path, new_source=new_source, root=root, note=note,
                           issue=issue, budget_bytes=budget_bytes)
        return HOLD_TEXT + block if block else ""


# --- wire delivery -------------------------------------------------------------------------
# StateFrame rebuilds each request from its frame: an after-write block appended to the edit's
# tool reply is folded away once the host's auto_verify exchange becomes the newest exchange.
# Pending blocks ride at the tail of the next solver request instead (like requirement recheck)
# and kernel_wire_delivery settles them against the serialized bytes.
WIRE_STATE: Final = "_jit_clauses_wire"


def wire_marker(block: str) -> str:
    """The block's [CLAUSES FOR <path>] header line: unique per module, present on the wire."""
    for line in block.splitlines():
        if line.startswith("[CLAUSES FOR ") or line.startswith("NOT APPLIED YET"):
            return line[:160]
    return block.strip()[:160]


def queue_on_wire(owner: object, block: str, *, hold: bool = False, **detail: object) -> None:
    """Register the held reply or carry the after-write block on the final wire."""
    from kernel_wire_delivery import carry, expect

    coverage = os.environ.get("STATEFRAME_JIT_COVERAGE", "off").strip().lower() == "on"
    # Coverage requires the entire block to survive. A header alone (especially the
    # shared hold preamble) cannot prove which paragraphs reached the model.
    marker = block.strip() if coverage else wire_marker(block)
    if hold:
        receipt = expect("jit_clauses", marker, content_bytes=len(block.encode("utf-8")), **detail)
    else:
        state = getattr(owner, WIRE_STATE, None)
        if not isinstance(state, dict):
            state = {"pending": [], "requests": {}}
            setattr(owner, WIRE_STATE, state)
        state["pending"].append(block.strip())
        receipt = carry("jit_clauses", block, marker=marker, **detail)
    if coverage:
        from kernel_jit_untouched import track_receipt

        # Track the body after the header line, with or without a preamble before it.
        lines = block.splitlines()
        head = next((i for i, line in enumerate(lines) if line.startswith("[CLAUSES FOR ")), None)
        if head is not None:
            track_receipt(owner, receipt, paragraphs("\n".join(lines[head + 1:])))
