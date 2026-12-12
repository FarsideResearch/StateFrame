"""Select the numbered issue clauses with a product owner."""

from __future__ import annotations

import os
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from pathlib import Path

from kernel_design_clauses import clause_texts, matched


_SKIP_DIRS = {"tests", "test", "backups", "_witness"}


def _product_modules(root: Path) -> Iterator[str]:
    """Yield product .py paths under root (posix, sorted walk), skipping tests, hidden and ignored trees."""
    from kernel_design_clauses import eligible
    from stateframe.workcopy import _ignored

    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name.casefold() not in _SKIP_DIRS
                         and not name.startswith(".") and not _ignored(name, True, Path(directory).name))
        for name in sorted(files):
            if name.startswith((".", "test_")) or name.endswith("_test.py") or name == "conftest.py":
                continue
            path = (Path(directory) / name).relative_to(root).as_posix()
            if path.isprintable() and eligible("edit", path) and not _ignored(name, False):
                yield path


def _read_source(root: Path, path: str) -> str | None:
    from kernel_host_done_facts import _open_regular_nofollow

    try:
        with os.fdopen(_open_regular_nofollow(root, path), encoding="utf-8", errors="replace") as source:
            return source.read()
    except OSError:
        return None


def select_clauses(
    workspace: Path, issue_text: str, *, attempted: AbstractSet[int] = frozenset(),
) -> list[tuple[int, str]]:
    """Return every owned, unattempted clause in clause-number order."""
    clauses = {int(number): body.strip() for number, body in clause_texts(issue_text).items()}
    by_body: dict[str, list[tuple[int, str]]] = {}
    for number, body in clauses.items():
        if body and number not in attempted:
            # Normalize for matching while preserving the original clause for generation.
            by_body.setdefault(" ".join(body.split()), []).append((number, body))
    if not by_body:
        return []

    note = "\n\n".join(by_body)
    owned = []
    for path in _product_modules(workspace):
        source = _read_source(workspace, path)
        if source is None:
            continue
        hits = matched(note, "", path, source)
        if hits:
            for hit in hits:
                owned.extend(by_body.pop(hit))
            if not by_body:
                break
            note = "\n\n".join(by_body)

    return sorted(owned)
