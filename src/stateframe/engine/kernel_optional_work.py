"""Keep one real verify/submit request in hand before optional work after a green public check.

Two recorded rows reached a green public check, offered the submission tool, and then spent
their last affordable request on optional work (a generated-test retry, a decision side call).
The next required request was refused by the run's spending ceiling and the run ended without
submitting a green product.

What the engine can actually see of its budget:

* ``ParentMeter`` provider slots (``limits["model_calls"]`` minus ``used["model_calls"]``).
  Slots are charged at admission, so every request the meter admitted is already counted.
  Generated-test calls run on a worker thread with no parent meter bound, so this module counts
  them itself (``unmetered`` / in-flight) and subtracts them from the same headroom.
* A typed refusal of one call: ``ParentBudgetExhausted`` (local admission) or a provider quota
  429 (``quota_exhausted``).  A cost ceiling that lives outside the engine is only ever visible
  this way, so a refusal of an optional call latches "stop optional work, go to submission".

Policy: with a current public-green verdict and headroom of at most one ordinary request plus
the outstanding in-flight optional calls (or a latched refusal), optional work is deferred and
the next request is the verification / submission turn.  Required steps never consult this
module, no cap is raised, and with ample headroom or no green verdict nothing changes.
"""
from __future__ import annotations

import threading
from collections.abc import Mapping
from contextlib import contextmanager

EVENT = "optional_work_deferred_for_submission"
PRODUCER = "kernel_optional_work"
SCHEMA = "stateframe-optional-work/1"
# One ordinary request stays in hand for the verification-or-submission turn.
SUBMISSION_RESERVE = 1

_STATE = "_optional_work_state"
_LOCK = threading.Lock()


class OptionalWorkDeferred(RuntimeError):
    """An optional call was not sent so the last request can verify or submit.

    A local, typed decision: never a transport failure, never retried, never a run outcome.
    """

    budget_refusal = True
    transport_retryable = False
    certifiable = False

    def __init__(self, site: str, reason: str) -> None:
        self.site = site
        self.reason = reason
        super().__init__(f"optional work deferred for submission: {site}: {reason}")


def _state(runtime: object) -> dict[str, object]:
    state = getattr(runtime, _STATE, None)
    if not isinstance(state, dict):
        state = {"unmetered": 0, "in_flight": 0, "refused": None, "emitted": set()}
        try:
            setattr(runtime, _STATE, state)
        except (AttributeError, TypeError):
            pass
    return state


def is_budget_refusal(error: BaseException | None) -> bool:
    """True for a typed budget refusal, never for a transport error.

    Covers local admission refusals, this module's own deferral, and a provider quota 429.
    The cause chain is followed so a wrapped refusal is still recognised.
    """
    seen = 0
    while error is not None and seen < 8:
        if getattr(error, "budget_refusal", False) is True:
            return True
        if getattr(error, "quota_exhausted", False) is True:
            return True
        if (type(error).__name__ == "ParentBudgetExhausted"
                and getattr(error, "category", None) == "model_calls"):
            return True
        error = error.__cause__ or error.__context__
        seen += 1
    return False


def headroom(runtime: object) -> dict[str, object] | None:
    """Request headroom the engine can see, or None when it has no bounded provider meter."""
    parent = getattr(runtime, "parent", None)
    limits = getattr(parent, "limits", None)
    used = getattr(parent, "used", None)
    if not isinstance(limits, Mapping) or used is None:
        return None
    limit = limits.get("model_calls")
    if type(limit) is not int:
        return None
    try:
        metered = int(used["model_calls"])
    except (KeyError, TypeError, ValueError):
        return None
    state = _state(runtime)
    unmetered = int(state["unmetered"])
    outstanding = int(state["in_flight"])
    return {
        "limit": limit,
        "used": metered,
        "unmetered_optional_calls": unmetered,
        "outstanding": outstanding,
        "remaining": max(0, limit - metered - (unmetered - outstanding)),
        "reserve": SUBMISSION_RESERVE,
    }


def _journal_once(runtime: object, site: str, reason: str, fields: Mapping[str, object]) -> None:
    state = _state(runtime)
    key = (site, reason, fields.get("remaining"), fields.get("used"))
    with _LOCK:
        if key in state["emitted"]:
            return
        state["emitted"].add(key)
    emit = getattr(getattr(runtime, "journal", None), "emit", None)
    if not callable(emit):
        return
    try:
        emit(EVENT, producer=PRODUCER, payload_schema=SCHEMA, dispatch=False,
             site=site, reason=reason, **fields)
    except Exception:  # noqa: BLE001 - telemetry never changes the boundary
        return


def _green(runtime: object) -> bool:
    try:
        from kernel_green_lock import current_public_verdict_is_green
        return bool(current_public_verdict_is_green(runtime))
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def deferral_reason(runtime: object) -> tuple[str, dict[str, object]] | None:
    """The reason optional work must wait for submission, or None to proceed as before."""
    state = _state(runtime)
    figures = headroom(runtime)
    refused = state["refused"]
    if refused is None:
        if figures is None or figures["remaining"] > figures["reserve"] + figures["outstanding"]:
            return None
        reason = "headroom_at_submission_reserve"
    else:
        reason = "budget_refusal_latched"
    if not _green(runtime):
        return None
    detail: dict[str, object] = dict(figures or {})
    if refused is not None:
        detail["refused_site"] = refused
    return reason, detail


def optional_work_allowed(runtime: object, *, site: str = "optional") -> bool:
    """Shared predicate for every optional post-green call site; journals one deferral event."""
    deferred = deferral_reason(runtime)
    if deferred is None:
        return True
    reason, detail = deferred
    _journal_once(runtime, site, reason, detail)
    return False


def require_optional_work(runtime: object, site: str) -> None:
    """Raise the typed deferral before an optional provider call is built or sent."""
    deferred = deferral_reason(runtime)
    if deferred is None:
        return
    reason, detail = deferred
    _journal_once(runtime, site, reason, detail)
    raise OptionalWorkDeferred(site, reason)


def note_refusal(runtime: object, site: str, error: BaseException) -> bool:
    """Latch a typed budget refusal of an optional call; later optional work stops.

    The caller re-raises or fails open exactly as before: this only records the fact.
    """
    if not is_budget_refusal(error) or isinstance(error, OptionalWorkDeferred):
        return False
    state = _state(runtime)
    with _LOCK:
        if state["refused"] is None:
            state["refused"] = site
    return True


@contextmanager
def unmetered_call(runtime: object):
    """Count one optional provider call that the parent meter cannot see (worker thread)."""
    state = _state(runtime)
    with _LOCK:
        state["unmetered"] += 1
        state["in_flight"] += 1
    try:
        yield
    finally:
        with _LOCK:
            state["in_flight"] -= 1
