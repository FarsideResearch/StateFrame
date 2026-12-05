"""Select the numbered issue clauses with a product owner."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from pathlib import Path

from kernel_jit_clauses import clause_texts, matched
from kernel_jit_untouched import _product_modules, _read_source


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
