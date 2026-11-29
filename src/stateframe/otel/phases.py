"""Read timing boundaries from the existing journal protocols."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

from . import accounting
from .types import Family, Namespace, SourceOccurrence

FRAME_BUILD = "stateframe.phase.frame_build"
REQUEST_WAIT = "stateframe.phase.request_wait"
TOOL_EXECUTION = "stateframe.phase.tool_execution"
REVIEW_CHECK = "stateframe.phase.review_check"
PHASE_COVERAGE = "stateframe.phase.coverage"
SPAN_NAMES = frozenset({FRAME_BUILD, REQUEST_WAIT, TOOL_EXECUTION, REVIEW_CHECK, PHASE_COVERAGE})

_FRAME_SNAPSHOT = "snapshot_committed"
_FRAME_BUILD_START = "rich_state_committed"
_JOURNAL_PHASES = {
    "request_prepared": FRAME_BUILD,
    "request_final_wire_prepared": FRAME_BUILD,
    "request_submitted": REQUEST_WAIT,
    "response_received": REQUEST_WAIT,
    "transport_error": REQUEST_WAIT,
    "provider_malformed_response": REQUEST_WAIT,
    "step_dispatch_binding": TOOL_EXECUTION,
    "action_outcome_closed": TOOL_EXECUTION,
    "test_subprocess_completed": REVIEW_CHECK,
    "clause_review_episode_started": REVIEW_CHECK,
    "clause_review_assessed": REVIEW_CHECK,
    "clause_review_exhausted": REVIEW_CHECK,
    "clause_review_not_funded": REVIEW_CHECK,
}
_CHECK_TOOLS = frozenset({"check", "run_tests", "test"})
_WAIT_ERRORS = frozenset({"transport_error", "provider_malformed_response"})
_STARTS = frozenset({
    "request_prepared", "request_submitted", "step_dispatch_binding", "clause_review_episode_started",
})


@dataclass(frozen=True, slots=True)
class Boundary:
    name: str
    start: bool
    identity: tuple[str | int, ...]
    plain_request: int | None = None
    check_executions: tuple[str, ...] = ()
    frame_snapshot: tuple[str, ...] = ()
    error: bool = False
    event_kind: str | None = None


def journal_boundary(family: Family, row: dict[str, object], sequence: int) -> Boundary | None:
    """Keep only the fields needed to correlate a recorded phase."""
    kind = row.get("kind")
    if not isinstance(kind, str) or row.get("replayed") is True:
        return None
    if family is Family.PLAIN:
        if kind == "check_receipt":
            # The plain host records one check receipt per execution, but has
            # no pre-execution check boundary in this journal.
            return Boundary(REVIEW_CHECK, False, (sequence,),
                            check_executions=_text_key(row.get("execution_id")))
        # The plain loop writes its result immediately after its submission.
        # Errors have no ordinal and retries can reuse the request number.
        if kind not in {"request_submitted", "response", "transport_error"}:
            return None
        start = kind == "request_submitted"
        request = _ordinal(row.get("request"))
        recorded_sequence = _ordinal(row.get("sequence"))
        identity = ()
        if recorded_sequence == sequence and (request or kind == "transport_error"):
            identity = (sequence if start else sequence - 1,)
        return Boundary(REQUEST_WAIT, start, identity, plain_request=request,
                        error=kind in _WAIT_ERRORS, event_kind=kind)
    if family is not Family.JOURNAL:
        return None
    if kind == _FRAME_BUILD_START:
        return Boundary(_FRAME_BUILD_START, True, _text_key(row.get("event_id")))
    if kind == _FRAME_SNAPSHOT:
        return Boundary(_FRAME_SNAPSHOT, True, _text_key(row.get("snapshot_id")))
    if kind not in _JOURNAL_PHASES:
        return None

    name = _JOURNAL_PHASES[kind]
    start = kind in _STARTS
    if name == FRAME_BUILD:
        if row.get("provider_request") is False or row.get("body_artifact") == "internal_preparation":
            return None
        if not start and _ordinal(row.get("transport_attempt")) != 1:
            return None
        identity = _text_key(row.get("request_id"))
        if start:
            return Boundary(name, True, identity, frame_snapshot=_text_key(row.get("snapshot_id")))
    elif name == REQUEST_WAIT:
        if start and row.get("dispatch") is False:
            return None
        reference = row.get("event_id") if start else row.get("transport_attempt_id", row.get("transport_event_id"))
        identity = _text_key(row.get("request_id"), reference)
    elif kind == "test_subprocess_completed":
        identity = _text_key(row.get("request_id"), row.get("continuation_dispatch_ref"),
                             row.get("continuation_effect_id"))
        executions = row.get("canonical_check_execution_ids")
        execution_ids = (_text_key(*executions) if type(executions) is list and len(executions) <= 64 else ())
        return Boundary(REVIEW_CHECK, False, identity, check_executions=tuple(sorted(set(execution_ids))))
    elif name == TOOL_EXECUTION:
        if start:
            if row.get("accepted") is not True or row.get("continuation_effect_id") is None:
                return None
            action, reference = row, row.get("event_id")
        else:
            action = row.get("record")
            if type(action) is not dict or action.get("continuation_effect_id") is None:
                return None
            reference = action.get("continuation_dispatch_ref")
        tool = action.get("tool")
        if type(tool) is str and tool in _CHECK_TOOLS:
            # A test subprocess completion bounds the check itself. Tool
            # outcome closure can be deferred until the next frame is built.
            if not start:
                return None
            return Boundary(REVIEW_CHECK, True, _text_key(
                row.get("request_id"), reference, row.get("continuation_effect_id"),
            ))
        step = _ordinal(action.get("step"))
        identity = _text_key(reference, action.get("continuation_effect_id"), tool)
        identity = (*identity, step) if identity and step is not None else ()
    else:
        if kind == "clause_review_assessed" and row.get("disposition") not in (
            "REVIEW_COMPLETE", "REVIEW_INCOMPLETE",
        ):
            return None
        identity = _text_key(row.get("episode_id"))
    return Boundary(name, start, identity, error=kind in _WAIT_ERRORS, event_kind=kind)


def _text_key(*values: object) -> tuple[str, ...]:
    if all(type(value) is str and 0 < len(value) <= 256 for value in values):
        return cast(tuple[str, ...], values)
    return ()


def _ordinal(value: object) -> int | None:
    return value if type(value) is int and 0 <= value < (1 << 31) else None


@dataclass(slots=True)
class _Pair:
    first: SourceOccurrence | None = None
    last: SourceOccurrence | None = None
    first_request: int | None = None
    last_request: int | None = None
    ambiguous: bool = False
    check_finishes: int = 0
    frame_snapshot: tuple[str, ...] = ()
    error: bool = False
    last_kind: str | None = None
    paired_wait_errors: bool = False

    def add(self, source: SourceOccurrence, boundary: Boundary) -> None:
        if boundary.start:
            self.ambiguous |= self.first is not None
            self.first, self.first_request = source, boundary.plain_request
            self.frame_snapshot = boundary.frame_snapshot
        else:
            if self.last is not None:
                second_wait_diagnostic = (
                    boundary.name == REQUEST_WAIT
                    and not self.paired_wait_errors
                    and self.last_kind in _WAIT_ERRORS
                    and boundary.event_kind in _WAIT_ERRORS
                    and self.last_kind != boundary.event_kind
                )
                if second_wait_diagnostic:
                    self.paired_wait_errors = True
                else:
                    self.ambiguous = True
            self.last, self.last_request = source, boundary.plain_request
            self.check_finishes += bool(boundary.check_executions)
            self.error = boundary.error
            self.last_kind = boundary.event_kind

    def complete(self) -> tuple[SourceOccurrence, SourceOccurrence] | None:
        first, last = self.first, self.last
        if (self.ambiguous or first is None or last is None
                or self.last_request is not None and self.first_request != self.last_request
                or accounting.paired_bounds(first, last) is None):
            return None
        return first, last


class PhaseBoundaries:
    """Match boundaries within one source stream and report observable omissions."""

    def __init__(self) -> None:
        self._pairs: dict[tuple[Namespace, bytes, str, tuple[str | int, ...]], _Pair] = {}
        self._snapshots: dict[tuple[Namespace, bytes, tuple[str | int, ...]], SourceOccurrence | None] = {}
        self._frame_starts: dict[tuple[Namespace, bytes, tuple[str | int, ...]], SourceOccurrence | None] = {}
        self._pending_frame_starts: dict[tuple[Namespace, bytes], SourceOccurrence | None] = {}
        self._seen_checks: set[tuple[Namespace, bytes, tuple[str, ...]]] = set()
        self.missing: dict[Namespace, int] = {}

    def add(self, source: SourceOccurrence, boundary: Boundary) -> None:
        if boundary.name == _FRAME_BUILD_START:
            stream_key = source.space, source.cursor.stream
            self._pending_frame_starts[stream_key] = source if boundary.identity else None
            return
        if boundary.name == _FRAME_SNAPSHOT:
            stream_key = source.space, source.cursor.stream
            frame_start = self._pending_frame_starts.pop(stream_key, None)
            if boundary.identity:
                key = source.space, source.cursor.stream, boundary.identity
                if key in self._snapshots:
                    self._snapshots[key] = None
                    self._frame_starts[key] = None
                else:
                    self._snapshots[key] = source
                    self._frame_starts[key] = frame_start
            return
        if boundary.check_executions:
            # The subprocess can be published again with an enriched receipt.
            key = source.space, source.cursor.stream, boundary.check_executions
            if key in self._seen_checks:
                return
            self._seen_checks.add(key)
        if not boundary.identity:
            self._omit(source.space)
            return
        pair_key = source.space, source.cursor.stream, boundary.name, boundary.identity
        self._pairs.setdefault(pair_key, _Pair()).add(source, boundary)

    def pairs(self) -> Iterator[tuple[str, SourceOccurrence, SourceOccurrence, bool]]:
        for (space, stream, name, _), pair in self._pairs.items():
            complete = pair.complete()
            if complete is not None and name == FRAME_BUILD:
                draft, final_wire = complete
                snapshot_key = space, stream, pair.frame_snapshot
                snapshot = self._snapshots.get(snapshot_key)
                frame_start = self._frame_starts.get(snapshot_key)
                # In composed preparation rich_state_committed is emitted just
                # before _frame(); snapshot_committed follows the assembled frame.
                # The draft binds the request to that snapshot, so only this
                # recorded predecessor can bound the full frame build.
                if (snapshot is None or frame_start is None
                        or accounting.paired_bounds(frame_start, snapshot) is None
                        or accounting.paired_bounds(snapshot, draft) is None
                        or accounting.paired_bounds(snapshot, final_wire) is None):
                    complete = None
                else:
                    complete = frame_start, final_wire
            if complete is not None:
                yield name, *complete, pair.error
            else:
                self._omit(space, max(1, pair.check_finishes))
        self._pairs.clear()
        self._snapshots.clear()
        self._frame_starts.clear()
        self._pending_frame_starts.clear()

    def _omit(self, space: Namespace, count: int = 1) -> None:
        self.missing[space] = self.missing.get(space, 0) + count
