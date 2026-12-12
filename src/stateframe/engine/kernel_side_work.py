"""One reader for in-flight side work that a terminal rule would cut.

``pending_side_work(runtime)`` returns sorted labels for work the engine has started or queued
that has not yet delivered its result to the solver; an empty tuple means nothing is pending.

* ``testmaker``: the generation worker thread is alive, or results it produced still sit in its
  ready queue (they reach the solver only at the next ``drain``). A finished worker whose queue
  is empty, or a run that never started one, is not pending.
* ``witness_authoring``: the run's authoring schedule still has queued or claimed clause groups
  while spec witnesses are enabled, or an authoring claim for this schedule is live.

Each source fails open on its own: an exception in one source means that source reports nothing,
so a broken reader can delay a stop only never prevent it forever. Errors go to ``on_error``.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable

TESTMAKER = "testmaker"
WITNESS_AUTHORING = "witness_authoring"


def _testmaker_pending(runtime: object) -> bool:
    worker = getattr(getattr(runtime, "_testmaker_run", None), "worker", None)
    if worker is None:
        return False
    thread = getattr(worker, "thread", None)
    if thread is not None and thread.is_alive():
        return True
    ready = getattr(worker, "ready", None)
    return ready is not None and not ready.empty()


def _witness_pending(runtime: object) -> bool:
    state = getattr(runtime, "_blind_witness_state", None)
    schedule = state.get("author_schedule") if isinstance(state, dict) else None
    if schedule is None:
        return False
    import kernel_blind_witness as witness

    if not witness.enabled():
        return False
    if witness.pending_witness_ids(schedule):
        return True
    digest = schedule.get("content_sha256") if isinstance(schedule, dict) else None
    with witness._WITNESS_AUTHOR_SCHEDULE_LOCK:
        return any(token[1] == digest for token in tuple(witness._ACTIVE_WITNESS_AUTHOR_CLAIMS))


_SOURCES: tuple[tuple[str, Callable[[object], bool]], ...] = (
    (TESTMAKER, _testmaker_pending),
    (WITNESS_AUTHORING, _witness_pending),
)


def pending_side_work(runtime: object, on_error: Callable[[Exception], None] | None = None) -> tuple[str, ...]:
    """Sorted labels of side work still in flight for ``runtime``; never raises."""
    found: list[str] = []
    for label, source in _SOURCES:
        try:
            if source(runtime):
                found.append(label)
        except Exception as error:  # noqa: BLE001 - an unreadable source is treated as idle
            if on_error is not None:
                with contextlib.suppress(Exception):  # reporting never escapes
                    on_error(error)
    return tuple(sorted(found))


__all__ = ["TESTMAKER", "WITNESS_AUTHORING", "pending_side_work"]
