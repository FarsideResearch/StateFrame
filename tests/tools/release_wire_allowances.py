"""Commit-cited wire changes accepted between a pinned release and this tree.

Off-path parity tests pin a released commit. An intended wire change that lands after that
release is replayed onto the pinned wire here, one cited rewrite per change, so the comparison
stays byte-exact for everything else. Drop an entry when the pin moves past its commit.
"""
from __future__ import annotations

import re

# Release the parity pins point at: v0.12.8.
RELEASE_PIN = "3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f"

# 62fb5c54: the front-door [contract] notice points at the task instead of restating it.
_CONTRACT_GOAL = re.compile(rb"(\[contract\] [A-Z_]+: goal=)(?:\\.|[^\\\"])*?(; )")


def _contract_goal(raw: bytes) -> bytes:
    return _CONTRACT_GOAL.sub(rb"\1the task above\2", raw)


ALLOWANCES = (("62fb5c54", _contract_goal),)


def apply_release_allowances(raw: bytes) -> bytes:
    """Rewrite one pinned-release request into the wire this tree intends to send."""
    for _commit, rewrite in ALLOWANCES:
        raw = rewrite(raw)
    return raw


# b1905e8c: the open-obligations done backstop also asks on the done-is-submit loop path, so a done
# with an open obligation is refused once ("call done again to submit as-is") and costs one request.
ONE_TIME_DONE_REFUSAL = b"call done again to submit as-is"

# Journal kinds this tree adds on the same path:
#   d170e7f2: the completion skeptic runs on the done-is-submit loop path (skeptic_fired).
#   b1905e8c: the open-obligations backstop journals every skip (done_open_obligations_skipped).
ADDED_EVENT_KINDS = frozenset({"skeptic_fired", "done_open_obligations_skipped"})


# b1905e8c: the refused done's own turn, one contiguous block of events marked by this kind.
REFUSED_DONE_KIND = "done_refused_open_obligations"


def assert_release_events(base: list[str], current: list[str], *, refused_once: bool) -> None:
    """Base kinds must be an ordered subsequence of current kinds; every extra must be cited.

    Extras are allowed only as ADDED_EVENT_KINDS anywhere, plus (when the one-time refusal ran)
    exactly one contiguous block holding REFUSED_DONE_KIND: the refused done's own turn.
    A dropped base event therefore fails even when an unrelated event keeps the count equal.
    """
    kept = [kind for kind in current if kind not in ADDED_EVENT_KINDS]
    extras: list[int] = []
    matched = 0
    for index, kind in enumerate(kept):
        if matched < len(base) and kind == base[matched]:
            matched += 1
        else:
            extras.append(index)
    assert matched == len(base), (
        f"release event {base[matched]!r} (#{matched}) is missing from this tree's ordered events")
    if not extras:
        assert not refused_once, "the one-time done refusal left no events"
        return
    assert refused_once, f"uncited extra events: {sorted({kept[index] for index in extras})}"
    assert extras == list(range(extras[0], extras[-1] + 1)), (
        f"extra events are not one contiguous refused-done block: "
        f"{sorted({kept[index] for index in extras})}")
    block = kept[extras[0]:extras[-1] + 1]
    assert REFUSED_DONE_KIND in block, f"extra event block lacks {REFUSED_DONE_KIND}: {sorted(set(block))}"


def release_request_count(current: list[bytes]) -> int:
    """How many of this tree's requests the release also sends: one fewer after a one-time refusal."""
    return len(current) - int(any(ONE_TIME_DONE_REFUSAL in raw for raw in current))
