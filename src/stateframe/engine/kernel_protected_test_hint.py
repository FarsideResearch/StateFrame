"""One-time alternative hint appended to the first refusal of an edit to a protected original test.

A protected test that encodes behavior the task changes is expected to fail; the model should stop
trying to edit it and carry on with the product requirements. The refusal's leading code and wording are
never altered (refusal classification matches substrings), so the hint is only appended, and only on the
first refusal for a path in a run.
"""
from __future__ import annotations

import pathlib

PROTECTED_TEST_HINT = (
    "This test is protected. If the task changes the behavior this original test encodes, leave it as is: "
    "it is expected to fail for that reason. Continue implementing the remaining product requirements."
)


def _key(path: object) -> str:
    try:
        return str(pathlib.Path(str(path)).resolve())
    except (OSError, RuntimeError, ValueError):
        return str(path)


def first_refusal_hint(seen: set[str] | None, path: object) -> str:
    """The hint on the first refusal for ``path`` in the run that owns ``seen``; "" afterwards.

    ``seen`` is that run's own set (a caller without one gets no hint, so a legacy call is unchanged).
    """
    if seen is None:
        return ""
    key = _key(path)
    if key in seen:
        return ""
    seen.add(key)
    return PROTECTED_TEST_HINT


def with_first_refusal_hint(text: str, seen: set[str] | None, path: object) -> str:
    """``text`` with the hint appended after one space on a path's first refusal; otherwise ``text``."""
    hint = first_refusal_hint(seen, path)
    return f"{text} {hint}" if hint else text


__all__ = ["PROTECTED_TEST_HINT", "first_refusal_hint", "with_first_refusal_hint"]
