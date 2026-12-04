"""Fit micrograph offers into one final-wire block per solver request."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Final

import kernel_wire_delivery as wire_delivery

BUDGET_ENV: Final = "STATEFRAME_MG_BYTES"
DEFAULT_BUDGET: Final = 1200
_STATE_ATTR: Final = "_mg_slot_state"
_SEPARATOR: Final = "\n\n"
_SEPARATOR_BYTES: Final = len(_SEPARATOR.encode("utf-8"))


def budget(environ: Mapping[str, str] | None = None) -> int:
    """Read the per-request UTF-8 byte limit, with the default for invalid values."""
    source = os.environ if environ is None else environ
    try:
        value = int(source.get(BUDGET_ENV, str(DEFAULT_BUDGET)))
    except ValueError:
        return DEFAULT_BUDGET
    return value if value > 0 else DEFAULT_BUDGET


def wire_marker(block: str) -> str:
    """Use the first item's full header line as the combined block's receipt marker."""
    return block.lstrip().partition("\n")[0].removesuffix("\r")


@dataclass(frozen=True)
class _Offer:
    name: str
    block: str
    marker: str
    priority: int
    node_key: str
    node_hash: str
    block_bytes: int

    @property
    def version(self) -> tuple[str, str]:
        return self.node_key, self.node_hash


@dataclass
class _State:
    pending: dict[_Offer, None] = field(default_factory=dict)  # Keep offer order for tied priorities.
    attached: set[tuple[str, str]] = field(default_factory=set)
    prepared_requests: set[str] = field(default_factory=set)

    def commit(self, versions: frozenset[tuple[str, str]], collisions: frozenset[_Offer]) -> None:
        self.attached.update(versions)
        self.pending = {item: None for item in self.pending
                        if item.version not in versions and item not in collisions}


def _emit(measurement: object, event: str, **detail: object) -> None:
    try:
        emit = getattr(getattr(measurement, "journal", None), "emit", None)
        if callable(emit):
            emit(event, dispatch=False, **detail)
    except Exception:  # noqa: BLE001 - advisory journal failures must not interrupt a request
        pass


def offer(name: str, block: str, marker: str, priority: int, node_key: str, node_hash: str,
          measurement: object) -> None:
    """Stage an edge block for the next solver request. Lower numbers have higher priority."""
    detail = {"name": name, "node_key": node_key, "node_hash": node_hash, "priority": priority}
    try:
        block = block.strip()  # Match the carrier's wire whitespace normalization.
        if not block or not marker or marker != wire_marker(block):
            _emit(measurement, "mg_slot_dropped", reason="invalid_marker", **detail)
            return
        item = _Offer(name, block, marker, priority, node_key, node_hash, len(block.encode("utf-8")))
        state = getattr(measurement, _STATE_ATTR, None)
        if state is None:
            state = _State()
            setattr(measurement, _STATE_ATTR, state)
        if item.version in state.attached:
            _record(measurement, item, None, "duplicate")
            return
        state.pending[item] = None
    except Exception as error:  # noqa: BLE001 - an advisory offer must fail open
        _emit(measurement, "mg_slot_dropped", reason="offer_error", error_type=type(error).__name__, **detail)


def _record(measurement: object, item: _Offer, request_id: str | None, reason: str = "",
            *, event: str | None = None, **detail: object) -> None:
    if reason:
        detail["reason"] = reason
    _emit(measurement, event or ("mg_slot_dropped" if reason else "mg_slot_fitted"), request_id=request_id,
          name=item.name, node_key=item.node_key, node_hash=item.node_hash, priority=item.priority,
          block_bytes=item.block_bytes, **detail)


def queue_on_wire(measurement: object, *, request_id: str, call_purpose: object = None,
                  fits_wire: Callable[[str], bool] | None = None) -> None:
    """Hand off the slot before the carrier appends content to a solver request.

    Freeze the fit for this logical request. Only its submitted wire can consume
    the fitted offers. Deferred and unsent offers remain eligible on later requests.
    """
    if not request_id or call_purpose not in wire_delivery.SOLVER_PURPOSES:
        return
    try:
        state = getattr(measurement, _STATE_ATTR, None)
        if state is None or request_id in state.prepared_requests:
            return
        state.prepared_requests.add(request_id)
        if not state.pending:
            return

        limit = budget()
        seen: set[tuple[str, str]] = set()
        markers: set[str] = set()
        fitted: list[_Offer] = []
        collisions: list[_Offer] = []
        total = 0
        for item in sorted(state.pending, key=lambda item: (item.priority, item.node_key, item.name)):
            if item.version in seen:
                _record(measurement, item, request_id, "duplicate")
                continue
            if item.marker in markers:
                collisions.append(item)
                _record(measurement, item, request_id, "marker_collision")
                continue
            seen.add(item.version)
            if item.block_bytes > limit:
                _record(measurement, item, request_id, "budget", event="mg_slot_deferred")
            else:
                markers.add(item.marker)
                total += item.block_bytes + (_SEPARATOR_BYTES if fitted else 0)
                fitted.append(item)

        while fitted:
            if total <= limit:
                block = _SEPARATOR.join(item.block for item in fitted)
                if fits_wire is None or fits_wire(block):
                    break
            deferred = fitted.pop()
            total -= deferred.block_bytes + (_SEPARATOR_BYTES if fitted else 0)
            _record(measurement, deferred, request_id, "budget", event="mg_slot_deferred")
        else:
            return

        versions = frozenset(item.version for item in fitted)
        fitted_markers = {item.marker for item in fitted}
        rejected = frozenset(item for item in collisions if item.marker in fitted_markers)
        try:
            # carry also registers the expectation against the exact serialized request.
            wire_delivery.carry("mg_slot", block, marker=wire_marker(block), request_id=request_id,
                                on_delivery=partial(state.commit, versions, rejected))
        except Exception as error:  # noqa: BLE001 - advisory content must fail open
            for item in fitted:
                _record(measurement, item, request_id, "carrier_error", error_type=type(error).__name__)
            return
        for item in fitted:
            _record(measurement, item, request_id)
    except Exception as error:  # noqa: BLE001 - a slot failure must allow the solver request to proceed
        _emit(measurement, "mg_slot_dropped", request_id=request_id, reason="slot_error",
              error_type=type(error).__name__)
