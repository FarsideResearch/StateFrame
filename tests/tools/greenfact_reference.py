"""Rewrite a reference wire recorded by an older tree for the intended GREENFACT wording change.

The older tree says "All tests pass on the current candidate." after a public-only green; today's
tree says the public check passed. The reference side is rewritten (the actual bytes never are), and
every rewrite is checked so nothing else can hide behind it.
"""
from __future__ import annotations

from collections.abc import Sequence

from kernel_greenfact import GREENFACT_TEXT_FULL, GREENFACT_TEXT_PUBLIC


def _claim(text: str) -> bytes:
    return text.split(" Calling done now", 1)[0].lstrip("\n").split("] ", 1)[1].encode("utf-8")


OLD_CLAIM = _claim(GREENFACT_TEXT_FULL)
NEW_CLAIM = _claim(GREENFACT_TEXT_PUBLIC)


def _first_difference(left: bytes, right: bytes) -> int:
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def rewrite_reference_wires(
        reference: Sequence[bytes], actual: Sequence[bytes], *, exact: bool = True) -> list[bytes]:
    """The reference requests with the old claim sentence replaced by the new one where they differ.

    A request that already equals the actual one is kept. A differing request must hold the old
    sentence exactly once. With ``exact`` the rewritten request must then equal the actual one, so the
    raw difference is exactly that one substitution; ``exact=False`` is for comparisons that tolerate
    other declared drift (the caller's own comparator checks the rest), and still needs at least one
    rewrite overall.
    """
    assert len(reference) == len(actual), f"reference sent {len(reference)} requests, actual {len(actual)}"
    rewritten: list[bytes] = []
    swaps = 0
    for send, (ref, act) in enumerate(zip(reference, actual), 1):
        if ref == act:
            rewritten.append(ref)
            continue
        count = ref.count(OLD_CLAIM)
        if count == 1:
            new = ref.replace(OLD_CLAIM, NEW_CLAIM)
            swaps += 1
        elif count == 0 and not exact:
            new = ref
        else:
            raise AssertionError(
                f"request {send}: the old claim sentence occurs {count} times in the reference, expected once")
        if exact and new != act:
            offset = _first_difference(new, act)
            raise AssertionError(
                f"request {send}: differs beyond the claim sentence at byte {offset}: "
                f"reference {new[max(0, offset - 60):offset + 60]!r}, actual {act[max(0, offset - 60):offset + 60]!r}")
        rewritten.append(new)
    if not exact:
        assert swaps, "no reference request held the old claim sentence; drop this rewrite"
    return rewritten
