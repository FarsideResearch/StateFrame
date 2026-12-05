"""Issue order for spec obligations and the witnesses keyed by them.

Ids such as O10 compare before O2 as strings, which put late clauses first in any
inventory of ten or more. Every reader that orders obligations uses this one key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

_DIGITS = re.compile(r"(\d+)")
_CLAUSE_NUMBER = re.compile(r"^(?:clause\s+)?(\d+(?:\.\d+)*)(?:[.)]|\s*[:\-])?$", re.IGNORECASE)


def natural_key(value: object) -> tuple[tuple[int, int | str], ...]:
    """Digit runs compare as numbers: O2 < O10, c2 < c10."""
    return tuple((0, int(part)) if part.isdigit() else (1, part)
                 for part in _DIGITS.split(str(value or "")) if part)


def clause_key(clause: object) -> tuple[int, tuple[tuple[int, int | str], ...]]:
    """intro first, numbered clauses by number, anything unnumbered last."""
    text = str(clause or "").strip()
    if not text or text.casefold() == "intro":
        return (0, ())
    match = _CLAUSE_NUMBER.fullmatch(text) or _DIGITS.search(text)
    return (1, natural_key(match.group(1))) if match else (2, ())


def issue_order(items: Sequence[object]) -> tuple[object, ...]:
    """Order obligations (rows or mappings) by clause, then position within the clause;
    a natural id compare is only the stable tiebreak."""
    def field(item: object, name: str) -> object:
        return item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)

    indexed = list(enumerate(items))
    return tuple(item for _index, item in sorted(indexed, key=lambda pair: (
        clause_key(field(pair[1], "clause")), pair[0], natural_key(field(pair[1], "id")))))


__all__ = ["clause_key", "issue_order", "natural_key"]
