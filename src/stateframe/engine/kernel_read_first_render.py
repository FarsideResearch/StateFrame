"""Render the stateframe-read-first/1 attach block (D11 wire contract).

Pure function: no I/O, no sibling engine imports. Inputs are duck-typed through the
Protocols below so the producer (plan builder, suite runner) can evolve separately.
Wire format: the exact text rendered below is the contract; tests pin it.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Protocol

INSTRUCTION = (
    "Below: every product module in import order (dependencies first), then the public tests, "
    "then one run of the public tests on the unchanged code. Read them and reconcile them with "
    "the task before your first edit."
)

SUMMARY_LIMIT = 60
_OUTLINE_NOTE = "outline only, over budget: read the file for bodies"
_OUTLINE_INDENT = "  "
_WARNING = " | warning=READ_FIRST_OVER_BUDGET"
_END_LINE = "[/READ FIRST]"


class PlanEntry(Protocol):
    """One file in the attach block. ``text is None`` means outline-only."""

    path: str
    role: str
    text: str | None
    source: str


class Plan(Protocol):
    scope: str
    entries: Sequence[PlanEntry]
    file_bytes: int
    budget: int
    over_budget: bool


class SuiteResult(Protocol):
    command: str
    exit: str
    passed: str
    failed: str
    errors: str
    seconds: float
    summary: tuple[str, ...]
    tail: str


def outline(source: str) -> str:
    """Return ``ast`` outline lines for classes and (async) functions, in source order.

    Nesting is shown with two spaces per level. Only direct statements of a module, class
    or function body are walked, so defs under ``if``/``try`` blocks are not listed.
    Unparseable source returns a single ``L1-<n> (unparsed)`` line.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return f"L1-{len(source.splitlines())} (unparsed)"
    lines: list[str] = []
    _collect_outline(tree.body, 0, lines)
    return "\n".join(lines)


def _collect_outline(body: Sequence[ast.stmt], depth: int, out: list[str]) -> None:
    for node in body:
        if isinstance(node, ast.ClassDef):
            if node.bases:
                bases = ", ".join(ast.unparse(base) for base in node.bases)
                head = f"class {node.name}({bases})"
            else:
                head = f"class {node.name}"
        elif isinstance(node, ast.AsyncFunctionDef):
            head = f"async def {node.name}({ast.unparse(node.args)})"
        elif isinstance(node, ast.FunctionDef):
            head = f"def {node.name}({ast.unparse(node.args)})"
        else:
            continue
        end = node.end_lineno if node.end_lineno is not None else node.lineno
        out.append(f"L{node.lineno}-{end} {_OUTLINE_INDENT * depth}{head}")
        _collect_outline(node.body, depth + 1, out)


def _ensure_newline(text: str) -> str:
    return text if text.endswith("\n") else text + "\n"


def _render_entry(entry: PlanEntry) -> str:
    if entry.text is None:
        body = outline(entry.source)
        return f"=== {entry.path} ({_OUTLINE_NOTE}) ===\n{body}\n\n"
    line_count = len(entry.text.splitlines())
    return (
        f"=== {entry.path} ({entry.role}, {line_count} lines) ===\n"
        f"{_ensure_newline(entry.text)}\n"
    )


def _render_suite(suite: SuiteResult | None) -> str:
    if suite is None:
        return "[READ FIRST SUITE | unavailable]\n"
    head = (
        f"[READ FIRST SUITE | {suite.command} | exit={suite.exit} passed={suite.passed} "
        f"failed={suite.failed} errors={suite.errors} seconds={suite.seconds:.1f}]\n"
    )
    summary = "".join(f"{line}\n" for line in suite.summary[:SUMMARY_LIMIT])
    return f"{head}{summary}--- output tail ---\n{_ensure_newline(suite.tail)}"


def render(plan: Plan, suite: SuiteResult | None) -> str:
    """Render the full read-first block for ``plan`` and an optional suite run."""
    n_whole = sum(1 for entry in plan.entries if entry.text is not None)
    n_outline = len(plan.entries) - n_whole
    warning = _WARNING if plan.over_budget else ""
    header = (
        f"[READ FIRST | stateframe-read-first/1 | scope={plan.scope} files={n_whole} "
        f"outlined={n_outline} bytes={plan.file_bytes} budget={plan.budget}{warning}]"
    )
    parts = [header, "\n", INSTRUCTION, "\n\n"]
    parts.extend(_render_entry(entry) for entry in plan.entries)
    parts.append(_render_suite(suite))
    parts.append(_END_LINE)
    return "".join(parts)
