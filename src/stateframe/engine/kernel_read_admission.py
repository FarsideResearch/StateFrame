"""A1b read-time admission: shorten or refuse a fresh page before it is captured.

Gated by ``kernel_read_receipts.enabled()``.  OFF leaves the read path byte-identical.

With a provider envelope, admission uses the allocator's complete renderer and
minimum-completion domain. Allowance is cap minus the rendered floor (fixed and
protected minimum); pending pages are charged by re-rendering that floor with
FULL-only proposals. JSON escaping, source facts and carrier sharing are priced
by the same oracle used at preparation. Older callers without a composed body
retain the conservative envelope estimate, with serialized string costs.

A refusal closes ordinary full-page admission for the current batch. The
allocator can still price a paged representation. While a refused continuation
is pending, sibling refusals keep the batch open and the carried read is
priced against the whole allowance (see _record_continuation).
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kernel_working_set_snapshot import PreparationSnapshot, SourceSlot

from kernel_source_delivery import NormalizedReadRequest, SourceDelivery, deliver_source
from kernel_working_set_allocator import ADMIT_REFUSED, fresh_exposure_allowance
from kernel_working_set_cache import transaction

REFUSED_ADMISSION = ADMIT_REFUSED
FIXED_RESERVE_BYTES = 8_192
# Two frame-only protected pages: what a read may add when nothing about the request is known.
UNMEASURED_FRESH_ALLOWANCE_BYTES = 16_384
EVENT = "read_admission"
_SIBLING_REPLAN = "request capacity is needed for the selected read"
_STATE_ATTR = "_read_admission_state"
_SEALED_ATTR = "_read_admission_sealed_fixed_bytes"
# The one unresolved refused continuation. Survives request boundaries; see _record_continuation.
CARRY_ATTR = "_read_admission_continuation"


def request_byte_cap() -> int:
    """The existing request byte ceiling the next request must fit under."""
    from kernel_request_budget import HARD_MAX_REQUEST_BYTES
    return int(HARD_MAX_REQUEST_BYTES)


def _budget_wire_bytes(value: object) -> int:
    """Same serializer as kernel_request_budget._wire_bytes (escaped Unicode counts fully)."""
    return len(json.dumps(value).encode("utf-8"))


def note_sealed_request(runtime: object, messages: Sequence[Mapping[str, object]],
                        tools: Sequence[object] | None) -> int | None:
    """Record the measured non-fresh bytes of a sealed provider request on the runtime.

    Everything except tool-role replies is treated as mandatory envelope: schemas, system
    prompt, StateFrame, source windows and host facts are composed at request time and are
    invisible to the read boundary.  Returns the recorded value (None when unmeasurable).
    """
    try:
        total = _budget_wire_bytes({"messages": list(messages), "tools": list(tools or ())})
        fresh = sum(_budget_wire_bytes(message) for message in messages
                    if isinstance(message, Mapping) and message.get("role") == "tool")
    except (TypeError, ValueError):
        return None
    fixed = max(0, total - fresh)
    try:
        setattr(runtime, _SEALED_ATTR, fixed)
        # A sealed request ends the previous admission batch. Pending bytes never
        # survive into the next request, whatever the restored request clock says.
        if hasattr(runtime, _STATE_ATTR):
            delattr(runtime, _STATE_ATTR)
        body = {"messages": list(messages), "tools": list(tools or ())}
        active = getattr(runtime, "_active_capture", None)
        qualified = getattr(active, "qualified_request", None)
        if qualified is not None:
            body = qualified.body
        runtime._read_admission_provider_body = json.loads(json.dumps(body))
        certificate = getattr(active, "_working_set_certificate", None)
        authority = getattr(certificate, "snapshot", None)
        if authority is not None:
            runtime._read_admission_provider_authority = authority
    except (AttributeError, TypeError):
        return None
    return fixed


def sealed_fixed_bytes(runtime: object) -> int | None:
    value = getattr(runtime, _SEALED_ATTR, None)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def fixed_envelope_estimate(runtime: object,
                            visible_messages: Sequence[Mapping[str, object]] | None) -> int:
    """Conservative mandatory-envelope estimate; see the module docstring."""
    pinned = getattr(runtime, "working_set_fixed_bytes", None)
    if isinstance(pinned, int) and not isinstance(pinned, bool) and pinned >= 0:
        return pinned
    candidates: list[int] = []
    if visible_messages:
        try:
            serialized = _budget_wire_bytes(list(visible_messages))
            candidates.append(serialized + FIXED_RESERVE_BYTES)
        except (TypeError, ValueError):
            pass
    sealed = sealed_fixed_bytes(runtime)
    if sealed is not None:
        candidates.append(sealed)
    if not candidates:
        return max(0, request_byte_cap() - UNMEASURED_FRESH_ALLOWANCE_BYTES)
    return max(candidates)


@dataclass
class _RequestState:
    request_index: int
    allowance: int
    pending_bytes: int = 0
    admitted_count: int = 0
    truncated_count: int = 0
    refused_count: int = 0
    closed: bool = False
    batch_identity: object = None
    snapshot: PreparationSnapshot | None = None
    floor_bytes: int = 0
    # Typed reason when the complete floor is unavailable. No fresh exposure
    # may be promised using an estimate after a failed authoritative freeze.
    degraded_reason: str | None = None
    pages: list[tuple[SourceSlot | SourceDelivery, str | None]] = field(default_factory=list)
    # Cache exact floor results, including infeasibility, only for this request.
    # Whole immutable slots bind ranges, payloads and native carrier call IDs.
    # Value: (wire bytes or None when unmeasurable, violated limit names).
    floor_results: dict[tuple[str, tuple[tuple[SourceSlot | str, str | None], ...], bool],
                        tuple[int | None, tuple[str, ...]]] = field(default_factory=dict)
    # Preparation's live token meter (kernel_working_set_live.live_measure); None = offline ratio.
    measure: object = None
    # The base-request floor diagnosis is journaled once per request, at the first refusal.
    base_diagnosed: bool = False


def _request_index(runtime: object) -> int:
    return int(getattr(runtime, "_frame_budget_request_count", 0))


def _pending_carry_reserve(runtime: object, state: _RequestState) -> int:
    """Bytes reserved for a continuation refused in the previous request."""
    carry = getattr(runtime, CARRY_ATTR, None)
    if (not isinstance(carry, dict)
            or carry.get("request_index") != state.request_index - 1):
        return 0
    reserve = carry.get("reserve_bytes")
    return reserve if type(reserve) is int and reserve > 0 else 0


def _basis_measure(runtime, snapshot, calibrated_cap):
    from kernel_working_set_live import read_admission_measure

    if snapshot.byte_cap > calibrated_cap:
        return read_admission_measure(runtime, exact_above=calibrated_cap,
                                      tokenizer_identity=snapshot.tokenizer_identity)
    return read_admission_measure(runtime)


def _state(runtime: object, visible_messages: Sequence[Mapping[str, object]] | None) -> _RequestState:
    index = _request_index(runtime)
    state = getattr(runtime, _STATE_ATTR, None)
    batch = getattr(runtime, "native_batch", None)
    origin = (getattr(batch, "origin_response_event_id", None), getattr(batch, "origin", None))
    batch_identity = (batch, *origin) if any(value is not None for value in origin) else None
    if (not isinstance(state, _RequestState)
            or (batch_identity is None and state.request_index != index)
            or state.batch_identity != batch_identity):
        from kernel_request_seal import RequestSealError
        from kernel_working_set_live import (
            ReadAdmissionUnavailable,
            ReadAdmissionUnbounded,
            read_admission_basis,
            read_admission_snapshot,
        )
        degraded = None
        failure = None
        measure = None
        unbounded = False
        try:
            byte_cap = request_byte_cap()
            snapshot = read_admission_snapshot(runtime, visible_messages, byte_cap=byte_cap)
            floor_bytes = 0
            if snapshot is not None:
                snapshot, floor_bytes = read_admission_basis(snapshot, runtime=runtime)
                measure = _basis_measure(runtime, snapshot, byte_cap)
        except ReadAdmissionUnbounded:
            # Policy refusal is distinct from a failed freeze: no estimate can
            # reserve an output for which the host enforces no bound.
            snapshot, floor_bytes = None, 0
            unbounded = True
        except (RequestSealError, ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
            # A sealed envelope is not a bound on the next complete layout:
            # source carriers, notices and host facts can all grow. Without a
            # measured floor, refuse this batch before creating FULL-only debt.
            snapshot, floor_bytes, measure = None, 0, None
            degraded = (error.reason if isinstance(error, ReadAdmissionUnavailable)
                        else "PREPARATION_CONTRACT_FAILURE")
            trace = error.__traceback__
            while trace is not None and trace.tb_next is not None:
                trace = trace.tb_next
            # Only code coordinates and types: exception text can contain
            # private source. Keep failures diagnosable without logging it.
            failure = {"error_type": type(error).__name__,
                "failure_site": (f"{Path(trace.tb_frame.f_code.co_filename).name}:{trace.tb_lineno}"
                                 if trace is not None else None)}
        allowance = (max(0, snapshot.byte_cap - floor_bytes) if snapshot is not None else
            fresh_exposure_allowance(request_byte_cap(),
                                     fixed_envelope_estimate(runtime, visible_messages), ()))
        if unbounded or degraded is not None:
            allowance = 0
        state = _RequestState(request_index=index, allowance=allowance,
                              batch_identity=batch_identity, snapshot=snapshot, floor_bytes=floor_bytes,
                              closed=allowance == 0, degraded_reason=degraded, measure=measure)
        if degraded is not None:
            _journal(runtime, state, decision="DEGRADED", page_bytes=0, admitted_bytes=0,
                     admitted_lines=None, path="", reason=degraded, failure=failure)
        try:
            setattr(runtime, _STATE_ATTR, state)
        except (AttributeError, TypeError):
            pass
    return state


def remaining_allowance(runtime: object,
                        visible_messages: Sequence[Mapping[str, object]] | None) -> int:
    """Fresh bytes remaining after pending reads and a carried continuation's reserve."""
    state = _state(runtime, visible_messages)
    return max(0, state.allowance - state.pending_bytes
               - _pending_carry_reserve(runtime, state))


def _wire_bytes(text: str) -> int:
    # Transport uses json.dumps(...).encode(), including ASCII escapes and
    # surrogate pairs for non-BMP characters. Exclude only the string quotes.
    return len(json.dumps(text).encode("utf-8")) - 2


def _journal(runtime: object, state: _RequestState, *, decision: str, page_bytes: int,
             admitted_bytes: int, admitted_lines: int | None, path: str,
             reason: str | None = None, failure: Mapping[str, str | None] | None = None,
             diagnosis: Mapping[str, object] | None = None,
             refusal_cause: str | None = None, reason_code: str | None = None) -> None:
    journal = getattr(runtime, "journal", None)
    if journal is None:
        return
    try:
        evidence: dict[str, object] = dict(failure or {})
        evidence.update(diagnosis or {})
        if refusal_cause is not None:
            evidence["refusal_cause"] = refusal_cause
        if reason_code is not None:
            evidence["reason_code"] = reason_code
        journal.emit(
            EVENT, request_index=state.request_index, path=path, decision=decision,
            allowance=state.allowance, pending_before=state.pending_bytes - (
                admitted_bytes if decision != REFUSED_ADMISSION else 0),
            page_bytes=page_bytes, admitted_bytes=admitted_bytes, admitted_lines=admitted_lines,
            admitted_count=state.admitted_count, truncated_count=state.truncated_count,
            refused_count=state.refused_count, **({"reason": reason} if reason is not None else {}),
            **evidence)
    except Exception:  # audit only; never fail a delivery
        pass


def _floor_diagnosis(violations: Sequence[str]) -> dict[str, object]:
    """Typed journal fields for an infeasible floor: the violated limit names, not their values."""
    from kernel_working_set_stop import ReasonCode
    return {"refusal_cause": "floor_infeasible", "reason_code": ReasonCode.FLOOR_INFEASIBLE.value,
            "violations": list(violations)}


def _carry_for(runtime: object, state: _RequestState) -> dict[str, object] | None:
    """The carried continuation if it was recorded in this or the previous request; else clear it."""
    carry = getattr(runtime, CARRY_ATTR, None)
    if not isinstance(carry, dict):
        return None
    if carry.get("request_index") not in (state.request_index - 1, state.request_index):
        _clear_carry(runtime)
        return None
    return carry


def _clear_carry(runtime: object) -> None:
    try:
        delattr(runtime, CARRY_ATTR)
    except (AttributeError, TypeError):
        pass


def _record_continuation(runtime: object, state: _RequestState, *, display: str, cursor: str,
                         carried: bool, pending: bool, reserve_bytes: int) -> None:
    """Remember a refused continuation so the next request can admit it first.

    Only one continuation is carried at a time. A refusal that is not the carried read
    never overwrites an unresolved carry, and only the first refusal of a request is recorded.
    """
    existing = getattr(runtime, CARRY_ATTR, None)
    if carried and isinstance(existing, dict):
        refusals = int(existing.get("refusals", 0)) + 1
    elif pending or (isinstance(existing, dict) and existing.get("request_index") == state.request_index):
        return
    else:
        refusals = 1
    try:
        setattr(runtime, CARRY_ATTR, {"path": display, "cursor": cursor,
                                      "request_index": state.request_index, "refusals": refusals,
                                      "reserve_bytes": reserve_bytes})
    except (AttributeError, TypeError):
        pass


def _resume_cursor(raw: bytes, metadata: Mapping[str, object]) -> str:
    from kernel_source_delivery import _cursor
    scope_end = metadata.get("scope_end_line")
    return _cursor(raw, int(metadata.get("start_line", 1)), int(metadata.get("start_column", 0)),
                   int(scope_end) if isinstance(scope_end, int) else None)


REFUSAL_CAUSE_BUDGET = "budget"
REFUSAL_CAUSE_FLOOR_INFEASIBLE = "floor_infeasible"


def _refusal(raw: bytes, source: SourceDelivery, *, display: str,
             refusal_cause: str) -> SourceDelivery:
    """REFUSED_ADMISSION text states that nothing from the range was delivered."""
    metadata = dict(source.metadata)
    cursor = _resume_cursor(raw, metadata)
    total = int(metadata.get("total_lines", 0))
    start_line = int(metadata.get("start_line", 1))
    scope_end = metadata.get("scope_end_line")
    end_line = max(start_line, int(scope_end) if isinstance(scope_end, int) else total)
    remaining_lines = max(0, total - start_line + 1)
    if refusal_cause == REFUSAL_CAUSE_FLOOR_INFEASIBLE:
        cause_text = "the request is already at its size limit"
    else:
        cause_text = "did not fit in this request's source budget"
    text = (f"Not delivered: lines {start_line}-{end_line} of {display} {cause_text}. "
            f"Nothing from this range was shown. Resume with cursor={cursor}.")
    metadata.update({
        "result_class": REFUSED_ADMISSION, "shown_end_line": start_line,
        "shown_end_column": int(metadata.get("start_column", 0)), "shown_chars": 0,
        "truncated": True, "more_content_available": True, "more_lines_available": remaining_lines,
        "continuation": cursor, "next_cursor": cursor, "clip_reason": "admission",
        "effective_range": None, "byte_length": 0, "token_count": 1,
        "refusal_cause": refusal_cause,
    })
    for key in ("byte_start", "byte_end", "page_bytes_sha256"):
        metadata.pop(key, None)
    return SourceDelivery(result_class=REFUSED_ADMISSION, text=text, content="", metadata=metadata)


def fits(runtime: object, visible_messages: Sequence[Mapping[str, object]] | None,
         text: str) -> bool:
    """True when ``text`` fits the remaining allowance (used by the page-cache branch)."""
    state = _state(runtime, visible_messages)
    # A replay without metadata cannot establish a new complete-candidate
    # proposal. Re-render from source through admit(), including capture facts.
    return (not state.closed and state.snapshot is None
            and _wire_bytes(text) <= remaining_allowance(runtime, visible_messages))


def spend(runtime: object, visible_messages: Sequence[Mapping[str, object]] | None,
          text: str, *, path: str) -> None:
    """Charge a replayed cached page against the batch allowance (A1 accumulation).

    The page-cache branch replays without ``admit``; without this charge the next fresh read
    in the same request would be admitted against bytes the replay already spent.  The full
    observation is charged even when a shorter UNCHANGED_VISIBLE stub ends up on the wire.
    """
    state = _state(runtime, visible_messages)
    page_bytes = _wire_bytes(text)
    state.pending_bytes += page_bytes
    state.admitted_count += 1
    _journal(runtime, state, decision="CACHED", page_bytes=page_bytes,
             admitted_bytes=page_bytes, admitted_lines=None, path=path)


def _shared_prefix_counts(state: _RequestState, source: SourceDelivery,
                          path: str | None) -> tuple[int, ...]:
    """Known carrier-sharing dips are separate from growing prefix costs.

    An exact older page can share its FULL carrier with the new page. That
    one prefix can therefore be cheaper than either neighbor. Inspect frozen
    ranges, never every source line, to retain linear-search equivalence.
    """
    if state.snapshot is None:
        return ()
    bounds = source.metadata.get("effective_range")
    if not isinstance(bounds, Mapping):
        return ()
    first, last = bounds["start_line"], bounds["end_line"]
    sources = (*state.snapshot.sources, *(slot for slot, _ in state.pages))
    return tuple(sorted({slot.identity.last_line - first + 1 for slot in sources
        if not isinstance(slot, SourceDelivery) and slot.identity.path == path
        and slot.identity.revision == source.metadata.get("revision")
        and slot.identity.first_line == first and first <= slot.identity.last_line < last},
        reverse=True))


def _sibling_replan_state(runtime, visible_messages, state, replies):
    from kernel_request_seal import RequestSealError
    from kernel_working_set_live import read_admission_basis, read_admission_snapshot

    try:
        snapshot = state.snapshot
        if snapshot is None:
            snapshot = read_admission_snapshot(runtime, visible_messages,
                byte_cap=request_byte_cap(), deferred_replies=replies)
        else:
            # Preserve reservations for completed siblings and all captures
            # already promised in this batch. Change only still-pending replies.
            body = json.loads(snapshot.fixed_body)
            for row in body["messages"]:
                if row.get("role") == "tool" and row.get("tool_call_id") in replies:
                    row["content"] = replies[row["tool_call_id"]]
            snapshot = replace(snapshot, fixed_body=json.dumps(body).encode())
        if snapshot is not None:
            snapshot, floor_bytes = read_admission_basis(snapshot, runtime=runtime)
            return replace(state, snapshot=snapshot, floor_bytes=floor_bytes,
                allowance=max(0, snapshot.byte_cap - floor_bytes),
                closed=floor_bytes > snapshot.byte_cap, floor_results={},
                degraded_reason=None, measure=_basis_measure(runtime, snapshot, request_byte_cap()))
    except (RequestSealError, ValueError, TypeError, KeyError, OSError, RuntimeError):
        pass  # A replan without an authoritative floor must leave the queue alone.
    return None


def _pending_read_count(runtime) -> int:
    from kernel_native_tools import NativeToolBatch

    batch = getattr(runtime, "native_batch", None)
    scope = getattr(runtime, "_read_attempt_scope", None)
    if (not isinstance(batch, NativeToolBatch) or not batch.inflight
            or batch.inflight["id"] != getattr(scope, "call_id", None)):
        return 0
    return sum(call["function"]["name"] == "read" for call in batch.pending)


def _shared_read_quote(runtime, state, siblings):
    """Reserve a share of the remaining measured room for each pending native read."""
    snapshot = state.snapshot
    calibrated_cap = request_byte_cap()
    if not siblings or snapshot is None or snapshot.byte_cap <= calibrated_cap:
        return snapshot

    from kernel_request_seal import RequestSealError
    from kernel_working_set_live import read_admission_floor, read_admission_measure

    try:
        base = read_admission_floor(snapshot, state.pages)
        meter = read_admission_measure(runtime, exact_above=0,
                                       tokenizer_identity=snapshot.tokenizer_identity)
        measured = meter(base.wire)
    except (RequestSealError, OSError, ValueError, RuntimeError):
        return replace(snapshot, byte_cap=calibrated_cap)
    if (measured.method != "tokenize" or not measured.contract_valid
            or measured.tokenizer_identity != snapshot.tokenizer_identity):
        return replace(snapshot, byte_cap=calibrated_cap)

    # Account for all accepted pages and the reserved protocol replies. The
    # next sibling recalculates from actual spend and can use any spare room.
    members = siblings + 1
    used_bytes = len(base.wire)
    byte_limit = used_bytes + (snapshot.byte_cap - used_bytes) // members
    used_tokens = measured.prompt_tokens
    token_limit = used_tokens + (snapshot.prompt_limit - used_tokens) // members
    return replace(snapshot, byte_cap=min(snapshot.byte_cap, byte_limit),
                   prompt_limit=min(snapshot.prompt_limit, token_limit))


def _reprice_pending_reads(runtime, state):
    """Preserve already accepted siblings when a new member exhausts the byte proxy."""
    from kernel_request_seal import RequestSealError
    from kernel_working_set_live import measured_read_basis, read_admission_floor

    original = state.snapshot
    if original is None or original.byte_cap != request_byte_cap() or state.refused_count:
        return None
    exact = measured_read_basis(runtime, original, retry_proxy=True)
    if exact is None:
        return None
    snapshot, floor_bytes = exact
    measure = _basis_measure(runtime, snapshot, original.byte_cap)
    pending = state.pending_bytes
    if state.pages:
        try:
            previous = read_admission_floor(snapshot, state.pages, require_feasible=True, measure=measure)
        except (RequestSealError, OSError, TimeoutError):
            return None
        if previous is None:
            return None
        # Cached replies can be charged separately from captured page slots.
        pending = max(pending, len(previous.wire) - floor_bytes)
    return replace(state, snapshot=snapshot, floor_bytes=floor_bytes,
                   allowance=snapshot.byte_cap - floor_bytes, pending_bytes=pending,
                   closed=False, floor_results={}, measure=measure)


def _continue_partial_reread(runtime, raw, path, display, request, source):
    """Resume an identical read after the last accepted prefix at this revision."""
    from kernel_source_delivery import _cursor, normalize_read_request
    from kernel_working_set_recovery import _cursor_position

    state = getattr(runtime, "working_set_state", None)
    ledger = getattr(runtime, "read_capture_ledger", None)
    effective = source.metadata.get("effective_range")
    revision = source.metadata.get("revision")
    if state is None or ledger is None or not isinstance(effective, Mapping):
        return None
    arguments = {key: value for key, value in request.arguments.items() if key != "path"}
    start = effective["start_line"], effective["start_column"]
    end = effective["end_line"], effective["end_column"]
    frontier = start
    lines = None
    for obligation in state.active_obligations():
        identity = obligation.identity
        if identity.path != path or identity.revision != revision:
            continue
        if not any(
            {key: value for key, value in json.loads(capture.recovery_arguments).items() if key != "path"}
            == arguments for capture in ledger.by_identity(identity)
        ):
            continue
        if obligation.previous_mode == "F":
            if identity.lossy_span is not None:
                position = identity.last_line, identity.lossy_span.last_column
            else:
                if lines is None:
                    lines = raw.decode("utf-8").splitlines(keepends=True)
                line_start = sum(len(line.encode()) for line in lines[:identity.last_line - 1])
                position = identity.last_line, len(raw[line_start:identity.byte_end].decode())
        elif (cursor := _cursor_position(obligation.degraded_cursor, revision)) is not None:
            position = cursor[:2]
        else:
            continue
        frontier = max(frontier, position)
    if not start < frontier < end:
        return None
    line, column = frontier
    if lines is None:
        lines = raw.decode("utf-8", errors="replace").splitlines(keepends=True)
    if column == len(lines[line - 1]):
        line, column = line + 1, 0
    scope_end = source.metadata.get("scope_end_line")
    options = {
        "path": path,
        "cursor": _cursor(raw, line, column, scope_end),
        "max_lines": request.max_lines,
        "max_chars": request.max_chars,
    }
    continuation = replace(normalize_read_request(options), max_bytes=request.max_bytes)
    page = deliver_source(raw, display, line - 1, args=continuation)
    if page.result_class == "OK" and page.content:
        return continuation, page
    return None


@transaction
def admit(runtime: object, *, raw: bytes, display: str, start: int,
          request: NormalizedReadRequest, source: SourceDelivery,
          visible_messages: Sequence[Mapping[str, object]] | None,
          allow_shortening: bool = True, task_page: bool = False) -> SourceDelivery:
    """Admit an OK page before capture; opaque producers may require exact admission."""
    if source.result_class != "OK":
        return source
    state = _state(runtime, visible_messages)
    if task_page and state.snapshot is None:
        return _refusal(raw, source, display=display, refusal_cause=REFUSAL_CAUSE_BUDGET)
    page_bytes = _wire_bytes(source.text)
    paging = state.snapshot is not None and state.snapshot.paging_active
    path = display
    if not task_page:
        from kernel_read_receipts import relative_path
        root = getattr(getattr(runtime, "owner", None), "root", None)
        path = relative_path(root, Path(root) / display) if root is not None else display
    # A continuation refused in the previous request keeps its 1-line floor reserved.
    # Other fresh reads spend only the rest; the carried read itself sees the whole allowance.
    carry = _carry_for(runtime, state)
    pending = carry is not None and carry.get("request_index") == state.request_index - 1
    carried = (pending and display == carry.get("path")
               and request.arguments.get("cursor") == carry.get("cursor")
               and request.arguments.get("cursor") is not None)
    reserve = _pending_carry_reserve(runtime, state) if pending and not carried else 0
    remaining = max(0, state.allowance - state.pending_bytes - reserve)

    siblings = _pending_read_count(runtime) if allow_shortening and not task_page else 0
    shared_quote = _shared_read_quote(runtime, state, siblings)
    starting_state = state

    def price(candidate, *, alone=False, degrade=False):
        """(bytes the page adds to the floor or None if unmeasurable, violated limit names).

        ``alone`` prices the page on an empty batch: the reserve a carried continuation
        needs in the next request, where this batch's pending pages do not exist yet.
        """
        if state.snapshot is None:
            return _wire_bytes(candidate.text), ()
        if path is None:
            return None, ()
        from kernel_working_set_live import read_admission_floor, read_admission_slot
        ordinal = max((s.admission_ordinal for s in state.snapshot.sources), default=0) + len(state.pages) + 1
        slot = (candidate if task_page else
                read_admission_slot(candidate, path=path, arguments=page_request.arguments, ordinal=ordinal))
        call_id = getattr(getattr(runtime, "_read_attempt_scope", None), "call_id", None)
        pages = ((slot, call_id),) if alone else (*state.pages, (slot, call_id))
        quote = shared_quote if state is starting_state and not alone else state.snapshot
        key = (quote.snapshot_digest, tuple(
            (page.text if isinstance(page, SourceDelivery) else page, call)
            for page, call in pages), degrade)
        if key not in state.floor_results:
            proposed_violations: list[str] = []
            options = {}
            if degrade:
                from kernel_guaranteed_floor import floor_source_contents
                from kernel_working_set_snapshot import SourceSlot

                reserved = replace(state.snapshot, sources=(*state.snapshot.sources,
                    *(page for page, _ in pages if isinstance(page, SourceSlot))))
                sources = floor_source_contents(runtime, reserved, {})
                sources[path] = raw
                options["degradation_sources"] = sources
            try:
                floor = read_admission_floor(quote, pages, require_feasible=True,
                                             measure=state.measure,
                                             violations_out=proposed_violations,
                                             **options,
                                             **({"allow_degradation": True} if degrade else {}))
            except (TimeoutError, OSError, ValueError, RuntimeError):
                # The live meter failed: no feasibility proof and no diagnosis, so no admission.
                floor, proposed_violations = None, []
            state.floor_results[key] = (len(floor.wire) if floor is not None else None,
                                        tuple(proposed_violations))
        wire_bytes, violations = state.floor_results[key]
        if wire_bytes is None:
            return None, violations
        pending = 0 if alone else state.pending_bytes
        return max(0, wire_bytes - state.floor_bytes - pending), violations

    def cost(candidate):
        delta, violations = price(candidate)
        if delta is None or violations:
            return remaining + 1
        return delta

    def accept(candidate, charged):
        if state.snapshot is not None:
            from kernel_working_set_live import read_admission_slot
            ordinal = max((s.admission_ordinal for s in state.snapshot.sources), default=0) + len(state.pages) + 1
            slot = (candidate if task_page else
                    read_admission_slot(candidate, path=path, arguments=page_request.arguments, ordinal=ordinal))
            call_id = getattr(getattr(runtime, "_read_attempt_scope", None), "call_id", None)
            state.pages.append((slot, call_id))
        state.pending_bytes += charged

    # The original page can be cheaper than a shorter one: it may remove the
    # continuation footer or reuse an exact frozen native carrier. Check it
    # separately before searching prefixes that all retain continuation text.
    from kernel_working_set_exact import degrade_enabled

    working_set = getattr(runtime, "working_set_state", None)
    adopted = getattr(working_set, "accepted_exposure_id", None) is not None
    recovery_allowed = (state.snapshot is not None and state.snapshot.recovery_allowed
                        and state.snapshot.recovery_owner_allowed)
    can_degrade = recovery_allowed and (adopted or carried) and degrade_enabled()
    # A carried cursor already represents an explicit read request. A shorter
    # FULL page that fits the ordinary floor can advance it without degradation.
    allow_character_page = paging or can_degrade or (carried and recovery_allowed)
    if allow_character_page:
        from kernel_source_delivery import read_page_header_reserve
        from kernel_working_set_paging import _advances, _allows_read

    def advances(candidate):
        if candidate.result_class != "OK":
            return False
        if not paging:
            return True
        if not task_page and candidate.metadata.get("decoded_with_replacement"):
            # Native reads can carry a decoded span even when raw byte offsets
            # are unavailable. Pricing and capture preserve that limited authority.
            return bool(candidate.content)
        return _advances(raw, candidate)

    page_request = request
    if allow_shortening and not carried and not task_page:
        continuation = _continue_partial_reread(runtime, raw, path, display, request, source)
        if continuation is not None:
            page_request, source = continuation
            page_bytes = _wire_bytes(source.text)
    full_cost = (cost(source) if not state.closed and advances(source)
                 else remaining + 1)
    if not state.closed and full_cost <= remaining:
        accept(source, full_cost)
        state.admitted_count += 1
        _journal(runtime, state, decision="FULL", page_bytes=page_bytes,
                 admitted_bytes=full_cost, admitted_lines=None, path=display)
        if carried and len(source.content.splitlines()) >= 1:
            _clear_carry(runtime)
        return source
    # A proxy-truncated first member can receive very little source while
    # the exact retry later gives the next member the entire remaining budget.
    if siblings and not state.pages:
        extended = _reprice_pending_reads(runtime, state)
        if extended is not None:
            setattr(runtime, _STATE_ATTR, extended)
            return admit(runtime, raw=raw, display=display, start=start, request=page_request,
                         source=source, visible_messages=visible_messages, allow_shortening=True)
    shorter: SourceDelivery | None = None
    lines = 0
    admitted = 0
    total_lines = len(source.content.splitlines())
    # A fixed start/revision and increasing whole-line prefixes grow the fresh
    # FULL carrier. Price complete floors at logarithmically many boundaries,
    # retaining the largest feasible prefix. A 120-line page needs at most
    # one full-page evaluation plus seven prefix evaluations.
    if not state.closed and allow_shortening:
        # Progress bound: the search always reaches a 1-line page, including when total_lines <= 1.
        low, high = 1, max(1, total_lines - 1)
        while low <= high:
            count = (low + high) // 2
            candidate = deliver_source(raw, display, start, args=replace(page_request, max_lines=count))
            charged = cost(candidate) if advances(candidate) else remaining + 1
            if charged <= remaining:
                shorter, lines, admitted = candidate, count, charged
                low = count + 1
            else:
                high = count - 1
        # Exact sharing creates isolated cost dips in the otherwise growing
        # prefix family. Only frozen carrier boundaries need additional probes;
        # extra probes depend on matching frozen ranges, not the line count. No
        # carrier-equality precheck is needed: cost() prices each probe exactly.
        for count in _shared_prefix_counts(state, source, path):
            if count <= lines:
                break
            candidate = deliver_source(raw, display, start, args=replace(page_request, max_lines=count))
            if advances(candidate):
                charged = cost(candidate)
                if charged <= remaining:
                    shorter, lines, admitted = candidate, count, charged
                    break
    byte_floor = None
    if allow_character_page and allow_shortening and (paging or shorter is None):
        # A line can exceed the entire carry allowance. Keep its original
        # cursor/scope and search character boundaries before creating a capture.
        reserve_chars = read_page_header_reserve(display, source.metadata["revision"])
        low, high = min(reserve_chars, page_request.max_chars - 1) + 1, page_request.max_chars - 1
        byte_floor = deliver_source(raw, display, start, args=replace(page_request, max_chars=low))
        best_chars = len(shorter.content) if shorter is not None else 0
        while not state.closed and low <= high:
            count = (low + high) // 2
            candidate = deliver_source(raw, display, start, args=replace(page_request, max_chars=count))
            cursor = candidate.metadata.get("next_cursor")
            valid_prefix = (advances(candidate) and (paging or (
                cursor is not None and _advances(raw, candidate)
                and _allows_read(state.snapshot, {"path": path, "cursor": cursor}))))
            charged = cost(candidate) if valid_prefix else remaining + 1
            if charged <= remaining:
                if len(candidate.content) > best_chars:
                    shorter, admitted = candidate, charged
                    lines = len(candidate.content.splitlines())
                    best_chars = len(candidate.content)
                low = count + 1
            else:
                high = count - 1
    compact_menu = getattr(working_set, "compact_tool_prose", False)
    # A native prefix reserves each sibling's share and advances a requested
    # cursor by measured bytes. A quote for a degraded full capture proves
    # only its route fits; the next wire can carry a smaller excerpt.
    keep_native_prefix = shorter is not None and (siblings > 0 or bool(state.pages)
                                                  or page_request.mode == "cursor")
    compact_retry = (compact_menu and (carried or adopted) and not keep_native_prefix
                     and state.snapshot is not None and state.snapshot.recovery_schema)
    chain_degrade_retry = (shorter is None and can_degrade
                           and (state.refused_count == 0 or carried))
    if (not task_page and allow_shortening
            and (compact_retry or chain_degrade_retry)):
        # The read can still make progress if the actual next request has a
        # certified paged representation. For a fresh batch, require an
        # adopted working-set submission before preserving queued siblings.
        # With a compact menu already in use, let preparation spend any
        # further history savings on the original capture's exact excerpt.
        charged, violations = price(source, degrade=True)
        if charged is not None and not violations and charged <= remaining:
            accept(source, charged)
            state.admitted_count += 1
            _journal(runtime, state, decision="DEGRADE_FOR_PREPARATION", page_bytes=page_bytes,
                     admitted_bytes=charged, admitted_lines=None, path=display)
            if carried:
                _clear_carry(runtime)
            return source
    if shorter is None and allow_shortening:
        from kernel_native_tools import NativeToolBatch

        batch = getattr(runtime, "native_batch", None)
        scope = getattr(runtime, "_read_attempt_scope", None)
        if (isinstance(batch, NativeToolBatch) and batch.pending and batch.inflight
                and batch.inflight["id"] == getattr(scope, "call_id", None)):
            replies = batch.pending_replan_replies(_SIBLING_REPLAN)
            retry = _sibling_replan_state(runtime, visible_messages, state, replies)
            if retry is not None and not retry.closed:
                original, state = state, retry
                charged, violations = price(source, degrade=True)
                available = max(0, state.allowance - state.pending_bytes - reserve)
                if charged is not None and not violations and charged <= available:
                    batch.discard_pending(_SIBLING_REPLAN, receipt_prefix="REQUEST_CAPACITY_REPLAN")
                    setattr(runtime, _STATE_ATTR, state)
                    accept(source, charged)
                    state.admitted_count += 1
                    _journal(runtime, state, decision="REPLAN_SIBLINGS", page_bytes=page_bytes,
                             admitted_bytes=charged, admitted_lines=None, path=display)
                    if carried:
                        _clear_carry(runtime)
                    return source
                state = original
    if (shorter is None and allow_shortening and not task_page
            and (state.pages or request.arguments.get("cursor"))):
        extended = _reprice_pending_reads(runtime, state)
        if extended is not None:
            setattr(runtime, _STATE_ATTR, extended)
            return admit(runtime, raw=raw, display=display, start=start, request=page_request,
                         source=source, visible_messages=visible_messages, allow_shortening=True)
    if shorter is None:
        # Diagnose the smallest page: an infeasible 1-line floor names the violated limits.
        one_line = byte_floor or deliver_source(
            raw, display, start, args=replace(page_request, max_lines=1))
        one_ok = advances(one_line)
        _, violations = price(one_line) if one_ok else (None, ())
        # The reserve is the 1-line cost alone. It is kept only if that line can fit this
        # request's allowance at all; an impossible reserve would starve siblings for nothing.
        alone_bytes, alone_violations = price(one_line, alone=True) if one_ok else (None, ())
        refusal_cause = (REFUSAL_CAUSE_FLOOR_INFEASIBLE if violations
                         else REFUSAL_CAUSE_BUDGET)
        reason_code = None
        if violations:
            from kernel_working_set_stop import ReasonCode
            reason_code = ReasonCode.FLOOR_INFEASIBLE.value
        # While a carry is pending, a sibling refusal must not close the batch before the carried read.
        if not (pending and not carried):
            state.closed = True
        state.refused_count += 1
        if not state.base_diagnosed:
            state.base_diagnosed = True
            base_violations = _base_violations(state)
            if base_violations:
                _journal(runtime, state, decision=REFUSED_ADMISSION, page_bytes=0,
                         admitted_bytes=0, admitted_lines=0, path="",
                         diagnosis=_floor_diagnosis(base_violations))
        _journal(runtime, state, decision=REFUSED_ADMISSION, page_bytes=page_bytes,
                 admitted_bytes=0, admitted_lines=0, path=display,
                 diagnosis=_floor_diagnosis(violations) if violations else None,
                 refusal_cause=refusal_cause, reason_code=reason_code)
        _record_continuation(
            runtime, state, display=display, cursor=_resume_cursor(raw, source.metadata),
            carried=carried, pending=pending,
            reserve_bytes=(alone_bytes if alone_bytes is not None and not alone_violations
                           and alone_bytes <= state.allowance else 0))
        return _refusal(raw, source, display=display, refusal_cause=refusal_cause)
    accept(shorter, admitted)
    state.truncated_count += 1
    _journal(runtime, state, decision="TRUNCATE", page_bytes=page_bytes,
             admitted_bytes=admitted, admitted_lines=lines, path=display)
    if carried and lines >= 1:
        _clear_carry(runtime)
    return shorter


def _base_violations(state: _RequestState) -> tuple[str, ...]:
    """Limits the base request alone violates; empty when feasible or unmeasurable."""
    if state.snapshot is None:
        return ()
    from kernel_working_set_live import read_admission_floor
    violations: list[str] = []
    try:
        read_admission_floor(state.snapshot, (), measure=state.measure, violations_out=violations)
    except (TimeoutError, OSError, ValueError, RuntimeError):
        return ()
    return tuple(violations)


__all__ = ["EVENT", "FIXED_RESERVE_BYTES", "REFUSED_ADMISSION", "UNMEASURED_FRESH_ALLOWANCE_BYTES",
           "admit", "fits", "fixed_envelope_estimate", "note_sealed_request",
           "remaining_allowance", "request_byte_cap", "sealed_fixed_bytes", "spend"]
