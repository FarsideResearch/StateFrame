"""Fit the task requirement block as the lowest-priority content of a main request.

The block must never change anything else in a request. Qualification builds
the request with the largest form of the block first; if that build needs any
capacity response (a frame-ceiling estimate over the limit, a trimmed working
note, a compacted tool surface, a degraded or omitted source, a cache-layout
fallback, a reduced output reserve, a shed carried block, or a capacity stop),
the build is abandoned before anything is published and repeated with the next
smaller form. The last form is no block at all, which is exactly the request
without this feature, so every capacity response the engine takes is one it
would take anyway.

The chosen form is kept per request id on the runtime, so every later fact
capture for the same request (seal checks, transport retries) renders the
same block.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import TypeVar

from kernel_requirement_accounting import NONE_RUNG, SOURCE_LIST, Plan, Rung, plan

FIT_ATTR = "_requirement_accounting_fit"
_T = TypeVar("_T")
_LOGGER = logging.getLogger(__name__)

# Journal events that mean the allocator gave something up for capacity.
PRESSURE_EVENTS = frozenset({
    "final_cache_layout_failed_open",
    "working_set_omission",
    "working_set_degrade_receipt",
    "working_set_optional_evidence_dropped",
    "working_set_blocked",
    "output_reserve_reduced",
    "guaranteed_floor_recovery",
    "frame_ceiling_exceeded_for_required_floor",
    "estimated_prompt_overage_advisory",
    "estimated_prompt_minimum_sent",
    "stateframe_page_log_failed_open",
    "stateframe_tool_stable_failed_open",
})


class AccountingPressure(Exception):
    """The block's form needed a capacity response: rebuild with a smaller form."""

    def __init__(self, reason: str, *, excess_chars: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.excess_chars = excess_chars


def pressure_reason(kind: str, fields: Mapping[str, object]) -> str | None:
    if kind in PRESSURE_EVENTS:
        return kind
    if fields.get("compact_tool_prose") is True:
        return f"{kind}:compact_tool_prose"
    if kind == "working_set_prepared" and (
            fields.get("fits_without_degrade") is False or fields.get("recovery_rank") is not None):
        return "working_set_prepared:degrade"
    if kind == "working_set_capacity" and fields.get("rejected_limits"):
        return "working_set_capacity:rejected_limits"
    return None


class PressureJournal:
    """Journal view that stops a block-carrying build at its first capacity event.

    The event itself is never written: the build is abandoned and repeated with
    a smaller block, and the final build writes its own events. Once the build
    ends the view is disarmed, so any object that kept a reference to it only
    forwards, and a checkpoint that reaches it stores a disarmed view of the
    same journal.
    """

    __slots__ = ("_journal", "armed", "tripped")

    def __init__(self, journal: object, *, armed: bool = True) -> None:
        object.__setattr__(self, "_journal", journal)
        object.__setattr__(self, "armed", armed)
        object.__setattr__(self, "tripped", None)

    def __getattr__(self, name: str) -> object:
        # Never forward slot or protocol lookups: an instance under construction
        # (unpickling, copying) has no journal yet.
        if name in PressureJournal.__slots__ or name.startswith("__"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_journal"), name)

    def __setattr__(self, name: str, value: object) -> None:
        if name in self.__slots__:
            object.__setattr__(self, name, value)
        else:
            setattr(self._journal, name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self._journal, name)

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return _disarmed, (self._journal,)

    def disarm(self) -> None:
        object.__setattr__(self, "armed", False)

    def emit(self, kind: str, **fields: object) -> object:
        reason = pressure_reason(kind, fields) if self.armed else None
        if reason is not None:
            object.__setattr__(self, "tripped", reason)
            raise AccountingPressure(reason)
        return self._journal.emit(kind, **fields)


def _disarmed(journal: object) -> PressureJournal:
    return PressureJournal(journal, armed=False)


def ladder(runtime: object) -> Plan:
    """This request's forms; a failure to compute them shows no block."""
    try:
        return plan(runtime)
    except (ImportError, AttributeError, KeyError, TypeError, ValueError) as error:
        _LOGGER.warning("requirement sentences unavailable (%s)", type(error).__name__)
        return Plan((NONE_RUNG,), None, None, None)


def select(runtime: object, request_id: object, rung: Rung) -> None:
    from kernel_requirement_accounting import enabled

    if not enabled():
        return
    try:
        setattr(runtime, FIT_ATTR, {"request_id": str(request_id), "rung": tuple(rung)})
    except (AttributeError, TypeError):
        pass


def selected(runtime: object, request_id: object) -> Rung | None:
    fit = getattr(runtime, FIT_ATTR, None)
    if isinstance(fit, Mapping) and fit.get("request_id") == str(request_id):
        rung = fit.get("rung")
        if isinstance(rung, tuple) and rung:
            return rung
    return None


def block_for(runtime: object, request_id: object) -> str | None:
    """The block this request carries: its selected form, else the largest."""
    current = ladder(runtime)
    rung = selected(runtime, request_id) or current.rungs[0]
    try:
        return current.render(rung)
    except (KeyError, TypeError, ValueError) as error:
        _LOGGER.warning("requirement sentences unavailable (%s)", type(error).__name__)
        return None


def shows_block(current: Plan, index: int) -> bool:
    return index < len(current.rungs) - 1 and current.render(current.rungs[index]) is not None


def next_index(current: Plan, index: int, pressure: AccountingPressure | None) -> int:
    """Always try the plain list before using pressure estimates to skip smaller forms."""
    last = len(current.rungs) - 1
    if pressure is None or pressure.excess_chars is None or current.rungs[index][0] == SOURCE_LIST:
        return min(index + 1, last)
    size = len(current.render(current.rungs[index]) or "")
    allowed = size - pressure.excess_chars
    for candidate in range(index + 1, last):
        if len(current.render(current.rungs[candidate]) or "") <= allowed:
            return candidate
    return last


def build_with_block(runtime: object, request_id: object, build: Callable[[int], _T], *,
                     carried_pressure: type[BaseException],
                     capacity_errors: tuple[type[BaseException], ...]) -> _T:
    """Run ``build(shed)`` from the largest block form down to none.

    A build that carries the block and meets any capacity response (an
    ``AccountingPressure``, a carried-block shed, or a capacity stop) is
    repeated with a smaller form before anything else gives way. Without a
    block every outcome is the build's own: carried blocks shed one at a time
    and capacity stops propagate, exactly as without this feature.
    """
    current = ladder(runtime)
    index = 0
    shed = 0
    while True:
        select(runtime, request_id, current.rungs[index])
        try:
            return build(shed)
        except AccountingPressure as pressure:
            if not shows_block(current, index):
                raise RuntimeError("requirement block pressure without a block") from pressure
            index = next_index(current, index, pressure)
        except carried_pressure:
            if shows_block(current, index):
                index = next_index(current, index, None)
            else:
                shed += 1
        except capacity_errors:
            if not shows_block(current, index):
                raise
            index = next_index(current, index, None)


__all__ = [
    "FIT_ATTR",
    "PRESSURE_EVENTS",
    "AccountingPressure",
    "PressureJournal",
    "block_for",
    "build_with_block",
    "ladder",
    "next_index",
    "pressure_reason",
    "select",
    "selected",
    "shows_block",
]
