"""Spec-first-on-red addendum: one constant instruction appended to the system message.

When a test fails the model must first write the governing spec line, the test's assertion,
the code's actual behavior, and which side disagrees, then act on that. The addendum is a
single constant string, so the system message is byte-identical on every turn and prompt
caching keeps hitting. Default off; ``STATEFRAME_SPEC_FIRST_RED=on`` turns it on.

The addendum sits before the project-instructions block, which stays last (see
kernel_project_instructions.split_block).
"""
from __future__ import annotations

import os
import weakref
from collections.abc import Mapping, Sequence

from kernel_project_instructions import split_block

MODE_ENV = "STATEFRAME_SPEC_FIRST_RED"
EVENT = "spec_first_red_applied"
PRODUCER = "kernel_spec_first_red"

ADDENDUM = (
    "[Spec-first on red] When a test fails, before your next edit write four short lines, then act on the last one:\n"
    "spec says: <the issue sentence that governs this behavior>\n"
    "assertion says: <what the failing test expects>\n"
    "code does: <what the product code actually does>\n"
    "fix side: <code | test> because <which of these disagrees with the spec>\n"
    "Tests you wrote yourself can be wrong; the issue text is the authority. "
    "Never weaken a test to match the code unless the spec line shows the test is the one that is wrong. "
    "Fix only the side that disagrees with the spec: keep every behavior that already passes, "
    "and re-run the full suite after the fix."
)

# Journals already credited with the applied event. Weak refs so a finished run's journal is not kept alive;
# id() fallback for the rare journal object that cannot be weakly referenced.
_emitted: "weakref.WeakSet[object]" = weakref.WeakSet()
_emitted_ids: set[int] = set()


def mode(environ: Mapping[str, str] | None = None) -> str:
    source = os.environ if environ is None else environ
    value = str(source.get(MODE_ENV, "off") or "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    return mode(environ) == "on"


def apply(messages: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Return a new message list with the addendum inserted into the first system message.

    Input dicts are never mutated. Idempotent: a system message already carrying the addendum
    is copied unchanged. With no system message the list is copied unchanged.
    """
    result: list[dict[str, object]] = [dict(message) for message in messages]
    for index, message in enumerate(result):
        if message.get("role") != "system":
            continue
        content = str(message.get("content") or "")
        if ADDENDUM in content:
            break
        # Project instructions (untrusted repository text) stay last, after every engine rule.
        engine_text, block = split_block(content)
        result[index] = {**message, "content": engine_text + "\n" + ADDENDUM + block}
        break
    return result


def emit_applied(journal: object) -> bool:
    """Emit ``spec_first_red_applied`` once per journal object. Returns True when emitted now."""
    emit = getattr(journal, "emit", None)
    if not callable(emit):
        return False
    try:
        if journal in _emitted:
            return False
        _emitted.add(journal)
    except TypeError:
        if id(journal) in _emitted_ids:
            return False
        _emitted_ids.add(id(journal))
    emit(EVENT, producer=PRODUCER, bytes=len(ADDENDUM), dispatch=False)
    return True


__all__ = ["ADDENDUM", "EVENT", "MODE_ENV", "apply", "emit_applied", "enabled", "mode"]
