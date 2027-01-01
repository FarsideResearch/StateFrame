"""Atomic allocator preparation and read-only proof of its exact provider wire."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from typing import NoReturn

from kernel_reason_log import emit_reason, emit_refusal
from kernel_request_seal import RequestSealError
from kernel_working_set_cache import transaction


STABLE_FIRST_ENV = "STATEFRAME_WORKING_SET_STABLE_FIRST"
_SIBLING_CUE_PREFIX = "Convention evidence from "


def _without_optional_sibling_cue(body):
    """Return a copy without the single generated cue, if one is present."""
    messages = body.get("messages") if isinstance(body, Mapping) else None
    if not isinstance(messages, list):
        return None
    cue_indexes = [
        index for index, message in enumerate(messages)
        if (isinstance(message, Mapping)
            and message.get("role") == "user"
            and message.get("_request_budget_section") == "optional"
            and isinstance(message.get("content"), str)
            and message["content"].startswith(_SIBLING_CUE_PREFIX))
    ]
    if len(cue_indexes) != 1:
        return None
    result = copy.deepcopy(dict(body))
    result["messages"].pop(cue_indexes[0])
    return result


def assert_certified_body(body, prepared) -> None:
    """Reject even equal-length validator rewrites before publishing authority."""
    if json.dumps(body).encode() != prepared.wire:
        emit_refusal("working_set_live", what="certified working-set body refused",
                     why="validator changed certified body", journal=False)
        raise RequestSealError("validator changed certified working-set body")
    from kernel_working_set_proof import verify_certificate
    verify_certificate(prepared.wire, prepared.rendered.certificate)


def certified_source_frame_fits(body, prepared, ceiling):
    """Use a successful exact trial of this physical whole-source request as its frame upper bound."""
    certificate = prepared.rendered.certificate
    snapshot = certificate.snapshot
    measured = prepared.measurement
    # A snapshot wider than the frame ceiling exists only for an admitted required
    # floor (see _frame_ceiling_floor_room); its bound is that verified room.
    floor_room = snapshot.prompt_limit > ceiling
    exact = measured.method == "tokenize" and bool(measured.tokenizer_identity)
    if (not snapshot.source_first or snapshot.frame_limit is not None
            or not (exact or (floor_room and measured.method == "calibrated_bytes"))
            or not 0 < measured.prompt_tokens <= (snapshot.prompt_limit if floor_room
                                                  else min(ceiling, snapshot.prompt_limit))):
        return False
    if not any(trial.body_sha256 == certificate.body_sha256
               and trial.assignment_digest == certificate.assignment_digest
               and trial.total_bytes == len(prepared.wire)
               and trial.measurement == measured and not trial.violated_limits
               for trial in reversed(prepared.trials)):
        return False
    assert_certified_body(body, prepared)
    return True


def _reconcile_coverage_before_certification(body, runtime, capture) -> bool:
    """Run the coverage writer on the final candidate before publishing its certificate.

    The final product validator may record missing action-ledger coverage in
    a FRAME_ONLY request. This pass runs after allocator transforms; a write
    sends the exact updated body through a fresh allocation and certification.
    """
    messages = body.get("messages") if isinstance(body, Mapping) else None
    if not isinstance(messages, list):
        return False
    from kernel_stateframe_framefit5 import PRODUCT_MODE, _serialize_state_message
    from kernel_host_authorship import ledger_of, row_kinds, structural_class
    from kernel_stateframe_capacity import (
        COVERAGE_OMISSION_FIELD, COVERAGE_VALIDATOR, validate_coverage,
    )

    ledger = ledger_of(capture) or ledger_of(runtime)
    kinds = row_kinds(ledger, messages, capture=capture)
    state_indexes = [index for index, message in enumerate(messages)
                     if kinds[index] == "state"
                     or message.get("_stateframe_host_state") is True]
    if not state_indexes:
        state_indexes = [index for index in range(len(messages))
                         if structural_class(messages, index, capture=capture) == "frame"]
    state_rows = []
    for index in state_indexes:
        # Only the structurally positioned frame row is reconciled; a ledger-kind match elsewhere is never rewritten.
        if structural_class(messages, index, capture=capture) != "frame":
            continue
        message = messages[index]
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str):
            continue
        _header, separator, serialized = content.partition("\n")
        if not separator:
            continue
        try:
            payload = json.loads(serialized)
        except (TypeError, ValueError, RecursionError):
            continue
        state = payload.get("state") if isinstance(payload, dict) else None
        frame = state.get("framefit5") if isinstance(state, Mapping) else None
        if (isinstance(frame, dict) and frame.get("mode") == PRODUCT_MODE
                and isinstance(frame.get("action_ledger"), dict)):
            state_rows.append((message, payload, state, frame))
    if len(state_rows) != 1:
        return False

    message, payload, state, frame = state_rows[0]
    before_wire = json.dumps(body).encode()
    before_frame = copy.deepcopy(frame)
    validate_coverage(frame, getattr(runtime, "_framefit_action_context", None))
    if frame == before_frame:
        return False
    payload["state"] = state
    message["content"] = _serialize_state_message(payload)
    after_wire = json.dumps(body).encode()
    prefix = 0
    limit = min(len(before_wire), len(after_wire))
    while prefix < limit and before_wire[prefix] == after_wire[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < limit - prefix
           and before_wire[len(before_wire) - suffix - 1]
           == after_wire[len(after_wire) - suffix - 1]):
        suffix += 1
    journal = getattr(capture, "journal", None)
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit("working_set_recertified",
             event_schema="stateframe-working-set-recertified/1",
             producer="kernel_working_set_live", request_id=str(capture.request_id),
             validator=COVERAGE_VALIDATOR,
             changed_fields=[COVERAGE_OMISSION_FIELD],
             changed_bytes=len(before_wire) + len(after_wire) - 2 * (prefix + suffix),
             before_body_sha256="sha256:" + hashlib.sha256(before_wire).hexdigest(),
             after_body_sha256="sha256:" + hashlib.sha256(after_wire).hexdigest(),
             dispatch=False)
    return True


def certified_visibility(prepared):
    """Receipt-scoped visibility, without path forgiveness or a repair pass."""
    from kernel_working_set_proof import verify_certificate
    certificate = prepared.rendered.certificate
    verify_certificate(prepared.wire, certificate)
    selected = dict(certificate.assignment)
    ranges = [{"path": slot.identity.path, "revision": slot.identity.revision,
               "start_line": slot.identity.first_line, "end_line": slot.identity.last_line}
              for slot in certificate.snapshot.sources if selected[slot.key] == "FULL"]
    check = {"candidates": ranges, "missing_ranges": [], "pins_added": 0}
    receipt = {"result": True, "missing_ranges": [], "delivered_sources": ranges,
               "body_sha256": "sha256:" + certificate.body_sha256}
    return check, receipt


class ReadAdmissionUnbounded(RequestSealError):
    """A pending producer has no host-enforced result bound; end admission."""


class ReadAdmissionUnavailable(RequestSealError):
    """Read admission could not freeze its allocator snapshot; ``reason`` is typed.

    Callers refuse fresh exposure for this batch with this reason. A new
    request retries the freeze; refusal cursors preserve the requested ranges.
    """
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__("read admission lacks a complete allocator snapshot: " + reason)


def _snapshot_failure_reason(failure):
    from kernel_working_set_stop import ReasonCode
    # A failed freeze has no measured floor. Unknown or misplaced solver
    # reasons cannot grant floor authority or bypass the non-floor contract.
    reasons = {reason.value: reason for reason in (
        ReasonCode.ACTIVE_OBLIGATION_LIMIT, ReasonCode.SOURCE_SNAPSHOT_UNSTABLE,
        ReasonCode.CAPTURE_BLOB_UNAVAILABLE, ReasonCode.PREPARATION_CONTRACT_FAILURE)}
    return reasons.get(getattr(failure, "reason", None), ReasonCode.PREPARATION_CONTRACT_FAILURE)


def _recovery_conditions():
    from kernel_working_set_stop import ReasonCode
    # All refusals stop durably. Search exhaustion is not infeasibility and
    # has neither a mandatory proof nor a fabricated minimum candidate.
    return {
        ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED: "replan the read as a smaller revision-bound page",
        ReasonCode.HERO_REQUIRED_SOURCE_OVER_CAP: "increase capacity for the required whole files",
        ReasonCode.NO_PROGRESS: "no certified request representation can advance this run",
        ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED: "retry token admission with more search budget or capacity",
        ReasonCode.RECOVERY_ROUTE_UNAVAILABLE: "restore an authorized recovery route and retry",
        ReasonCode.ACTIVE_OBLIGATION_LIMIT: "reduce active obligations or increase the active limit",
        ReasonCode.SOURCE_SNAPSHOT_UNSTABLE: "stabilize source revisions and retry preparation",
        ReasonCode.CAPTURE_BLOB_UNAVAILABLE: "restore the captured source blobs and retry preparation",
        ReasonCode.PREPARATION_CONTRACT_FAILURE: "repair the preparation contract and retry",
    }


def _allocator_floor_detail(result):
    proof = getattr(result, "proof", None)
    measured_tokens = getattr(proof, "measured_tokens", None)
    detail = {"request_bytes": result.floor_bytes, "prompt_tokens": measured_tokens,
              "measure_method": "tokenize" if measured_tokens is not None else "calibrated_bytes",
              "allocator_floor": True}
    if proof is not None:
        detail["mandatory_envelope_proof"] = proof.document()
    return detail


def allocator_context_floor(snapshot, result, *, size=None):
    """Return the normal small-context terminal only for a proven allocator floor."""
    from kernel_working_set_stop import ReasonCode
    if getattr(result, "reason", None) is not ReasonCode.FLOOR_INFEASIBLE:
        return None
    from kernel_endpoint_size import ENDPOINT_SIZE, DEFAULT_CONTEXT_TOKENS
    endpoint_size = ENDPOINT_SIZE if size is None else size
    if (snapshot.context_limit is None
            or snapshot.context_limit != endpoint_size.context_tokens
            or endpoint_size.context_tokens >= DEFAULT_CONTEXT_TOKENS):
        return None
    from kernel_context_floor import context_floor
    return context_floor(_allocator_floor_detail(result), size=endpoint_size)


def _snapshot_failed(runtime, failure, *, request_id: str):
    """Snapshot construction failed: a durable, typed, non-floor suspension.

    No snapshot exists, so there is no measured floor, no proof and no trials.
    The digest binds the typed diagnostic only; nothing fabricates infeasibility.
    """
    from kernel_read_receipts import _blob
    from kernel_working_set_state import state_for
    from kernel_working_set_stop import Suspension, suspend
    reason = _snapshot_failure_reason(failure)
    error_type = getattr(failure, "error_type", "missing")
    detail = getattr(failure, "detail", "")
    state = state_for(runtime)
    diagnostic = {"request_id": request_id, "reason": reason.value, "error_type": error_type}
    if detail:
        diagnostic["detail"] = detail
    suspend(runtime, Suspension(reason, request_id, state.next_due_ordinal,
        hashlib.sha256(json.dumps(diagnostic, sort_keys=True).encode()).hexdigest(),
        hashlib.sha256(json.dumps(state.checkpoint(), sort_keys=True).encode()).hexdigest(),
        (), None, None, _blob(runtime, "[]"), _recovery_conditions()[reason],
        detail=detail or f"snapshot construction failed: {error_type}: {reason.value}"))


def _blocked(runtime, snapshot, result, *, cap_provenance: tuple[str, ...] = ()) -> NoReturn:
    if allocator_context_floor(snapshot, result) is not None:
        # The worker records this as CONTEXT_TOO_SMALL. A resumable allocator
        # suspension in the same journal would contradict that terminal state.
        from kernel_frame_allocation_capture import FrameFit5ImpossibleMinimum
        raise FrameFit5ImpossibleMinimum(_allocator_floor_detail(result))
    from kernel_read_receipts import _blob
    from kernel_working_set_state import state_for
    from kernel_working_set_stop import SUSPENSION_REASON_OVERRIDES, Suspension, suspend
    recovery = _recovery_conditions()
    state = state_for(runtime)
    reason = SUSPENSION_REASON_OVERRIDES.get(result.reason, result.reason)
    detail = result.detail
    trials = _blob(runtime, json.dumps([asdict(t) for t in result.trials]))
    minimum = (_blob(runtime, result.proof.mandatory_wire.decode())
               if result.proof is not None else None)
    floor = result.proof is not None
    limits = ((("prompt_tokens",) if result.proof.token_cap is not None else ("serialized_bytes",)) if floor else
              result.trials[-1].violated_limits if result.trials else ())
    suspension = Suspension(reason, snapshot.request_id, snapshot.due_ordinal,
        snapshot.snapshot_digest, hashlib.sha256(json.dumps(state.checkpoint(),
            sort_keys=True).encode()).hexdigest(), limits, result.proof,
        minimum, trials, ("reduce the mandatory envelope or increase capacity" if floor
                         else recovery[result.reason]), floor_bytes=result.floor_bytes,
        cap=result.cap, section_breakdown=result.section_breakdown, detail=detail,
        cap_provenance=cap_provenance,
        preparation_reason=result.reason if reason is not result.reason else None,
        prompt_limit_diagnostic=result.prompt_limit_diagnostic if "prompt_tokens" in limits else None)
    suspend(runtime, suspension)
    raise AssertionError("working-set suspension requires an enabled allocator")


def live_measure(meter, *, stable_exact=False, tokenize_limits=None):
    """The one token authority: preparation and read admission measure alike."""
    from kernel_context import token_estimate
    from kernel_frame_allocation_capture import calibrated_estimate, _remember_exact_pair
    from kernel_request_diet import provider_bytes_per_token
    from kernel_working_set_prepare import Measurement

    def measure(wire):
        value = json.loads(wire)
        before = meter.tokenizer_identity(value) if stable_exact else None
        tokens, method = (meter.measure(value) if tokenize_limits is None else
                          meter._measure_with_wire_bytes(value, len(wire), tokenize_limits=tokenize_limits))
        identity = meter.tokenizer_identity(value)
        provider_usage = False
        if method == "calibrated_bytes":
            provider_usage = provider_bytes_per_token(meter) is not None
            if not provider_usage:
                tokens = calibrated_estimate(value, meter)
        elif method == "tokenize":
            if stable_exact and (not identity or before != identity or meter._namespace != identity):
                meter.discard_candidate_count()
                method = "tokenizer_identity_changed"
            else:
                _remember_exact_pair(value, meter, tokens)
        measured = Measurement(tokens, token_estimate(value), method, identity)
        return replace(measured, provider_usage_calibrated=True) if provider_usage else measured

    return measure


def capacity_advice(*, narrowing: bool, ceiling: bool = False) -> str:
    """What a user can do about a request that cannot be built. Names the setting that limits it."""
    first = "Source files are already left out" if narrowing else "Every editable and check file is sent whole"
    setting = "STATEFRAME_CEILING" if ceiling else "context_tokens"
    return (first + ". Name fewer files with --target/--edit, use a smaller --repo, shorten the "
            f"task, or raise {setting} if the model has room")


def limiting_ceiling(prompt_limit: int, frame_ceiling: object) -> int | None:
    """The frame ceiling when it, and not the context, sets the prompt limit; otherwise None."""
    from kernel_request_budget import ENDPOINT_SIZE

    if type(frame_ceiling) is not int or frame_ceiling <= 0:
        return None
    # The budget can already have been lowered to the ceiling. Both are equal then, and only the
    # budget before that shows that the context had more room.
    uncapped = ENDPOINT_SIZE.uncapped_prompt_budget
    lowered = frame_ceiling == prompt_limit and uncapped is not None and uncapped > frame_ceiling
    return frame_ceiling if frame_ceiling < prompt_limit or lowered else None


def too_large_message(result, *, narrowing: bool, frame_ceiling: int | None = None):
    """The refused request in the user's words: (text, measured, limit) in the unit that is over.

    ``frame_ceiling`` is what ``limiting_ceiling`` returned: None when the context sets the limit.
    """
    proof, estimate = result.proof, result.prompt_limit_diagnostic
    counted = bool(result.trials) and result.trials[-1].measurement.method == "tokenize"
    note = ""
    if proof is not None and proof.token_cap is not None:
        measured, limit, unit = proof.measured_tokens, proof.token_cap, "prompt tokens"
        ceiling = limit == frame_ceiling
    elif result.total_bytes > result.cap:
        measured, limit, unit = result.total_bytes, result.cap, "bytes"
        # Without a tokenizer the prompt token limit is held in bytes.
        note = "" if counted else " (the prompt token limit, estimated in bytes)"
        ceiling = frame_ceiling is not None and not counted
    elif estimate is not None:
        measured, limit, unit = estimate.measured_tokens, estimate.token_limit, "prompt tokens"
        note = "" if estimate.method == "tokenize" else " (estimated)"
        ceiling = limit == frame_ceiling
    else:
        return "the smallest request does not fit. " + capacity_advice(narrowing=narrowing), None, None
    return (f"the smallest request needs {measured:,} {unit}, limit {limit:,}{note}. "
            + capacity_advice(narrowing=narrowing, ceiling=ceiling)), measured, limit


TASK_PAGED_MARK = "\n\n[Task continuation] Retrieve the complete task with read(path=\""


def note_paged_task(capture, body) -> None:
    """Tell the user, once per run, that the task did not fit a request. Never touches the request."""
    try:
        from kernel_guaranteed_floor import original_task_text

        shown = next((row.get("content") for row in body.get("messages", ())
                      if isinstance(row, dict) and row.get("role") == "user"), None)
        if not isinstance(shown, str) or TASK_PAGED_MARK not in shown:
            return
        task = original_task_text(capture)
        if isinstance(task, str) and task in shown:
            return  # The whole task is there; it only quotes the marker.
        kept = shown.rindex(TASK_PAGED_MARK)
        size = f"the first {kept:,} of {len(task):,} characters" if isinstance(task, str) and len(task) > kept \
            else f"the first {kept:,} characters"
        emit_reason("degrade", "task_paged", "working_set_live", "the task is too long for one request",
                    f"each request holds {size} of the task; the model can read the rest page by page and "
                    "may miss part of it. Shorten the task, or put the detail in a project file and "
                    "name it in the task", journal=False)
    except (AttributeError, LookupError, TypeError, ValueError):
        # A notice for the user never stops or changes a request.
        return


def hero_frame_ceiling_for_capture(capture, snapshot=None):
    """Find the frame-only ceiling that will validate this sealed request."""
    for owner in (capture, getattr(capture, "_wire_truth_runtime", None),
                  getattr(capture, "completion_owner_runtime", None)):
        ceiling = getattr(owner, "frame_ceiling", None)
        if type(ceiling) is int and ceiling > 0:
            return ceiling
    ceiling = getattr(snapshot, "frame_limit", None)
    return ceiling if type(ceiling) is int and ceiling > 0 else None


def hero_output_reserve_limits(snapshot, *, frame_ceiling=None):
    """Return the ordinary and minimum-output prompt ceilings for implicit HERO."""
    if (not getattr(snapshot, "source_first", False)
            or type(getattr(snapshot, "context_limit", None)) is not int
            or type(getattr(snapshot, "expected_output_tokens", None)) is not int):
        return None
    from kernel_request_budget import ENDPOINT_SIZE
    from kernel_endpoint_size import (
        DEFAULT_HERO_MIN_OUTPUT_TOKENS, hero_reduced_prompt_limit,
    )

    if ENDPOINT_SIZE.budget_explicit:
        return None
    minimum = ENDPOINT_SIZE.minimum_output_tokens
    if type(minimum) is not int or minimum < 1:
        minimum = DEFAULT_HERO_MIN_OUTPUT_TOKENS
    margin = snapshot.output_reserve + snapshot.safety_reserve
    normal = snapshot.context_limit - snapshot.expected_output_tokens - margin
    if type(frame_ceiling) is not int or frame_ceiling <= 0:
        frame_ceiling = getattr(snapshot, "frame_limit", None)
    reduced = hero_reduced_prompt_limit(
        snapshot.context_limit, minimum, margin, frame_ceiling,
    )
    if normal < 1 or reduced <= normal:
        return None
    return {"expected_prompt_limit": normal, "reduced_prompt_limit": reduced,
            "minimum_output_tokens": minimum, "margin_tokens": margin}


def frame_ceiling_floor_limit(snapshot):
    """Prompt limit of a certified required-floor request that rides above a frame ceiling.

    The certificate is the witness: ordinary preparation certifies at the
    ceiling-bound budget, so a snapshot certified at exactly the context-derived
    budget can only come from the floor exception.
    """
    from kernel_request_budget import ENDPOINT_SIZE

    uncapped = ENDPOINT_SIZE.uncapped_prompt_budget
    if (uncapped is None or not getattr(snapshot, "source_first", False)
            or type(getattr(snapshot, "context_limit", None)) is not int
            or type(getattr(snapshot, "expected_output_tokens", None)) is not int):
        return None
    reserve = snapshot.output_reserve + snapshot.safety_reserve
    if not ENDPOINT_SIZE.budget_explicit:
        reserve += snapshot.expected_output_tokens
    wide = min(uncapped, snapshot.context_limit - reserve)
    if wide > ENDPOINT_SIZE.prompt_budget and snapshot.prompt_limit == wide:
        return wide
    return None


def hero_send_prompt_limit(capture, ordinary_limit, candidate_limit=None, *, output_tokens=None,
                           marker=None, require_marker=False, frame_ceiling=None):
    """Select the single certified HERO prompt ceiling shared by seal and retries."""
    certificate = getattr(capture, "_working_set_certificate", None)
    snapshot = getattr(certificate, "snapshot", None)
    if type(frame_ceiling) is not int or frame_ceiling <= 0:
        frame_ceiling = hero_frame_ceiling_for_capture(capture, snapshot)
    limits = hero_output_reserve_limits(snapshot, frame_ceiling=frame_ceiling)
    fitted = candidate_limit if type(candidate_limit) is int and candidate_limit >= 0 else None
    selected = min(ordinary_limit, fitted) if fitted is not None else ordinary_limit
    floor_limit = frame_ceiling_floor_limit(snapshot)
    if floor_limit is not None:
        return min(fitted, floor_limit) if fitted is not None else floor_limit
    capture_marker = getattr(capture, "_hero_output_reserve_reduced", None)
    if marker is None and not require_marker:
        marker = capture_marker
    if (limits is None or not isinstance(marker, Mapping)
            or not isinstance(capture_marker, Mapping)
            or dict(marker) != dict(capture_marker)):
        return selected
    marker_expected = marker.get("expected_prompt_limit")
    marker_reduced = marker.get("reduced_prompt_limit")
    marker_tokens = marker.get("prompt_tokens")
    if (marker.get("request_id") != getattr(capture, "request_id", None)
            or type(marker_expected) is not int
            or type(marker_reduced) is not int
            or type(marker_tokens) is not int
            or marker_expected < 1
            or marker_expected > limits["expected_prompt_limit"]
            or marker_reduced != snapshot.prompt_limit
            or marker_reduced > limits["reduced_prompt_limit"]
            or marker.get("window_tokens") != snapshot.context_limit
            or marker.get("minimum_output_tokens") != limits["minimum_output_tokens"]
            or marker.get("margin_tokens") != limits["margin_tokens"]
            or (output_tokens is not None and marker.get("output_tokens") != output_tokens)
            or marker_tokens <= marker_expected or marker_tokens > marker_reduced):
        return selected
    return min(fitted, marker_reduced) if fitted is not None else marker_reduced


def _emit_output_reserve_reduced_once(capture, event):
    """Journal one successful reduced-reserve decision for this logical request."""
    journal = capture.journal
    request_id = event["request_id"]
    emitted = getattr(journal, "_hero_output_reserve_reduced_requests", None)
    if not isinstance(emitted, set):
        emitted = set()
        try:
            journal._hero_output_reserve_reduced_requests = emitted
        except (AttributeError, TypeError):
            emitted = None
    if emitted is not None:
        if request_id in emitted:
            return
        emitted.add(request_id)
    journal.emit("output_reserve_reduced", **event)


def _emit_ceiling_floor_exceeded_once(capture, event):
    """Journal one frame-ceiling override per distinct certified request body."""
    journal = capture.journal
    seen = getattr(journal, "_frame_ceiling_floor_exceeded", None)
    if not isinstance(seen, set):
        seen = set()
        try:
            journal._frame_ceiling_floor_exceeded = seen
        except (AttributeError, TypeError):
            seen = None
    key = (event["request_id"], event["body_sha256"])
    if seen is not None:
        if key in seen:
            return
        seen.add(key)
    journal.emit("frame_ceiling_exceeded_for_required_floor", **event)


def read_admission_measure(runtime, *, exact_above=None, tokenizer_identity=None):
    """Measure admission floors, requiring stable exact counts above the proxy cap."""
    from kernel_request_budget import _request_token_meter

    capture = getattr(runtime, "_active_capture", None)
    try:
        meter = _request_token_meter(runtime, capture)
    except Exception:
        meter = None
    measure = live_measure(meter) if meter is not None else None
    if exact_above is None:
        return measure
    exact_measure = live_measure(meter, stable_exact=True) if meter is not None else None

    def measure_floor(wire):
        if measure is not None and len(wire) <= exact_above:
            return measure(wire)
        if exact_measure is not None:
            measured = exact_measure(wire)
            if measured.method == "tokenize" and measured.tokenizer_identity == tokenizer_identity:
                return measured
            if measured.method == "tokenizer_identity_changed":
                why = (
                    "tokenizer identity changed during exact read admission measurement "
                    "above the calibrated byte cap"
                )
            elif measured.method == "tokenize":
                why = (
                    "exact tokenizer measurement identity did not match the required "
                    "identity above the calibrated byte cap"
                )
            else:
                why = "exact tokenizer count was unavailable above the calibrated byte cap"
        else:
            why = (
                "no tokenizer meter was available to produce an exact token count "
                "above the calibrated byte cap"
            )
        emit_refusal("working_set_live", what="read admission refused",
                     why=why,
                     journal=False)
        raise RequestSealError("read admission above the calibrated byte cap requires exact tokens")

    return measure_floor


# Admitted pages replace a pending read's row; the placeholder only reserves protocol bytes.
PENDING_READ_PLACEHOLDER = " " * 192


def pending_result_reserve(call):
    """Wire bytes a not-yet-executed non-read call may still add to the next frame.

    Returns None when no host bound exists for that result.  Only LEAN mode
    bounds tool replies at the append boundary (kernel_lean.BoundedToolMessages),
    so the enforceable ceiling is the largest bounded reply, escaped on the wire.
    """
    from kernel_lean import MAX_TOOL_RESULT_CHARS, bound_tool_result, enabled as lean_enabled

    if not lean_enabled():
        return None
    # Two-byte UTF-8 characters satisfy the byte bound and escape at six wire bytes each.
    return bound_tool_result("é" * MAX_TOOL_RESULT_CHARS)


def _source_plan_with_deferred_omissions(plan):
    """Add bounded read evidence for deferred paths with no selected units."""
    if not isinstance(plan, Mapping):
        return plan
    units = plan.get("units")
    deferred = plan.get("deferred_paths")
    omissions = plan.get("omissions")
    if not (
        isinstance(units, list)
        and isinstance(deferred, Sequence) and not isinstance(deferred, (str, bytes, bytearray))
        and isinstance(omissions, Sequence) and not isinstance(omissions, (str, bytes, bytearray))
    ):
        return plan

    from kernel_request_source_window import _normalized_deferred_paths

    selected = {unit["path"] for unit in units if isinstance(unit, Mapping)
                and isinstance(unit.get("path"), str)}
    unselected = set(_normalized_deferred_paths(deferred)) - selected
    if not unselected:
        return plan
    relevant = [row for row in omissions if isinstance(row, Mapping)
                and str(row.get("path", "")).replace("\\", "/").strip() in unselected]
    if not relevant:
        return plan

    from kernel_request_budget import _materialize_bounded_omission_units

    # Only the detached units list changes. Keep all original omission rows for
    # the final verifier and spend the recovery cap solely on unselected paths.
    recovered = units.copy()
    _materialize_bounded_omission_units(dict(plan, units=recovered, omissions=relevant))
    return dict(plan, units=recovered) if len(recovered) > len(units) else plan


def _price_enclosing_guard(control, guards, measure, *, closure, receipt):
    from kernel_working_set_prepare import Trial, _violations
    from kernel_working_set_render import render_enclosing_guard

    revisions = closure.get("revisions", {})
    delivered_ranges = {(path, revisions.get(path)): row.get("ranges", ())
                        for path, row in receipt.get("paths", {}).items()}
    rendered = render_enclosing_guard(control.rendered, guards, delivered_ranges)
    if rendered is None or len(rendered.wire) > control.cap:
        return None
    certificate = rendered.certificate
    measured = measure(rendered.wire)
    if (not measured.contract_valid
            or measured.method != control.measurement.method
            or measured.tokenizer_identity != control.measurement.tokenizer_identity
            # An optional guard should never spend past the prompt budget,
            # including when the required control uses the offline byte bound.
            or measured.prompt_tokens > certificate.snapshot.prompt_limit
            or _violations(certificate.snapshot, rendered, measured)):
        return None
    trial = Trial(certificate.assignment_digest, certificate.body_sha256,
                  len(rendered.wire), measured, ())
    return replace(control, rendered=rendered, measurement=measured, trials=control.trials + (trial,))


def _validate_enclosing_guard(capture, runtime, body, prepared, optional_inputs):
    from kernel_stateframe_framefit5 import validate_final_product_boundary

    # The validator authenticates source carriers against the active certificate.
    control = capture._working_set_certificate
    capture._working_set_certificate = prepared.rendered.certificate
    try:
        validate_final_product_boundary(
            runtime, body["messages"], body.get("tools"), refresh_sources=False,
            refresh_headcarry=False, optional_inputs=optional_inputs,
            certified_working_set=(body, prepared),
        )
        assert_certified_body(body, prepared)
    finally:
        capture._working_set_certificate = control

def _report_closure_refusal(plan, receipt, prepared) -> None:
    from kernel_request_source_window import _safe_framefit_path

    status = receipt.get("status")
    reason = ("WORKING_SET_CLOSURE_PARTIAL" if status == "PARTIAL"
              else "WORKING_SET_CLOSURE_UNVERIFIED")
    authorization = receipt.get("workspace_authorization", {})
    authorized = authorization.get("status") == "VERIFIED"
    category = "source_closure" if authorized else "workspace_authorization"
    revisions = plan.get("revisions", {})
    rejected = (row.get("path") for rows in (receipt.get("proof_failures", ()),
                                             plan.get("omissions", ()))
                for row in rows if isinstance(row, Mapping))
    paths = sorted({path for value in rejected
                    if (path := _safe_framefit_path(value)) is not None and path == value and path in revisions})
    hint = ("Retry with a narrower task and workspace-relative sources." if authorized
            else "Refresh workspace access and retry.")
    dropped = plan.get("optional_evidence_drop", {}).get("dropped_bytes", 0)
    emit_reason("refusal", reason, "working_set_live", "working-set closure proof refused",
                "source evidence did not satisfy final closure proof", journal=False,
                reason_code=reason, evidence_category=category,
                source_path=paths[0] if paths else "unknown",
                measured=len(prepared.wire), limit=prepared.cap, bounds_unit="serialized_bytes",
                dropped=dropped, dropped_unit="ticket_utf8_bytes", recovery_hint=hint)


class _OutputRefit(Exception):
    def __init__(self, body, snapshot, plan, original_plan):
        self.body = body
        self.snapshot = snapshot
        self.plan = plan
        self.original_plan = original_plan


def source_request_context(body, runtime, detected_context_tokens):
    """Resolve the source profile and provider window for fitting a live request."""
    from kernel_endpoint_size import CONTEXT_ENV
    from kernel_read_receipts import source_first_enabled
    from kernel_request_budget import ENDPOINT_CONTEXT_TOKENS

    output = body.get("max_completion_tokens", body.get("max_tokens"))
    active = (type(output) is int and output > 0 and source_first_enabled()
              and getattr(runtime, "_active_capture", None) is not None
              and getattr(runtime, "owner", None) is not None)
    context = (min(ENDPOINT_CONTEXT_TOKENS, detected_context_tokens)
               if active and detected_context_tokens is not None and CONTEXT_ENV not in os.environ
               else None)
    return active, context


def working_set_limits(body, meter, *, source_first=False, context_tokens=None, prompt_budget=None):
    from kernel_request_budget import FREE_STAGE, _lean_request_limits

    options = {"source_first": source_first, "context_tokens": context_tokens}
    if prompt_budget is not None:
        options["prompt_budget"] = prompt_budget
    offline, prompt = _lean_request_limits(body, FREE_STAGE, meter=meter, **options)
    exact, _ = _lean_request_limits(body, FREE_STAGE, exact_tokenizer=True, **options)
    return offline, exact, prompt


def _frame_ceiling_floor_room(body, meter, source_first, context_tokens, prompt_limit,
                              calibrated):
    """Room above a frame ceiling that only a REQUIRED floor may use, else None.

    The ceiling caps optional content. When the ceiling lowered the budget, the
    context-derived budget (or the explicit one) bounds the required floor alone.
    """
    from kernel_request_budget import ENDPOINT_SIZE

    uncapped = ENDPOINT_SIZE.uncapped_prompt_budget
    if not source_first or uncapped is None or ENDPOINT_SIZE.expected_output_tokens is None:
        return None
    offline, exact, tokens = working_set_limits(
        body, meter, source_first=True, context_tokens=context_tokens, prompt_budget=uncapped)
    # Same byte authority the ordinary snapshot uses (see with_source_request_budget), but never
    # above the request byte cap the final seal enforces: a floor that cannot fit takes the refusal.
    import kernel_request_budget as request_budget
    byte_room = min(offline if calibrated else exact, request_budget.HARD_MAX_REQUEST_BYTES,
                    request_budget.DEFAULT_MAX_REQUEST_BYTES)
    return (tokens, byte_room) if tokens > prompt_limit else None


def with_source_request_budget(snapshot, *, byte_cap, prompt_limit, context_tokens):
    from kernel_endpoint_size import hero_expected_output_for_context, hero_margin_for_context
    from kernel_request_budget import ENDPOINT_SIZE

    context = context_tokens or snapshot.context_limit
    result = replace(snapshot, byte_cap=byte_cap, prompt_limit=prompt_limit,
                     context_limit=context, frame_limit=None)
    expected = ENDPOINT_SIZE.expected_output_tokens
    if expected is not None:
        result = replace(result, output_reserve=0, safety_reserve=hero_margin_for_context(context),
                         expected_output_tokens=hero_expected_output_for_context(expected, context))
    return result


def prepare_live(capture, runtime, body, *, dialect, reasoning_mode, recovery=None,
                 detected_context_tokens=None, recover_capacity=False, final_check=None,
                 _fit_output_for_seal=False):
    """Prepare a request, recertifying a fitted output limit before any dispatch."""
    refit = None
    for attempt in range(3):
        try:
            prepared = _prepare_live(
                capture, runtime, body if refit is None else refit.body,
                dialect=dialect, reasoning_mode=reasoning_mode, recovery=recovery,
                detected_context_tokens=detected_context_tokens, recover_capacity=recover_capacity,
                final_check=final_check, _fit_output_for_seal=_fit_output_for_seal,
                _context_fit_passes=attempt, _fitted_snapshot=refit.snapshot if refit else None,
                _fitted_plan=refit.plan if refit else None, _original_plan=refit.original_plan if refit else None,
            )
            note_paged_task(capture, prepared[0])
            return prepared
        except _OutputRefit as retry:
            refit = retry
    emit_refusal("working_set_live", what="working-set certification refused",
                 why="output limit changed on all three preparation attempts", journal=False)
    raise RequestSealError("working-set output did not stabilize before certification")


def _certified_control_frame(body, capture):
    """Read the allocator's frame from the host-owned slot in its semantic wire."""
    from kernel_cache_layout_view import semantic_messages
    from kernel_stable_wire_ownership import request_frame_index
    from kernel_stateframe_framefit5 import _state_payload

    messages = semantic_messages(body["messages"])
    frame_index = request_frame_index(messages, capture=capture)
    return _state_payload(messages[frame_index])[1]["framefit5"]


def _coverage_refit_snapshot(snapshot, updated_body, capture):
    """Apply the validator's ledger write to the original allocation inputs."""
    from kernel_stable_wire_ownership import request_frame_index
    from kernel_stateframe_framefit5 import _serialize_state_message, _state_payload

    fixed = json.loads(snapshot.fixed_body)
    messages = fixed["messages"]
    index = request_frame_index(messages, capture=capture)
    payload, state = _state_payload(messages[index])
    updated = _certified_control_frame(updated_body, capture)
    state["framefit5"]["action_ledger"]["coverage_omission"] = updated["action_ledger"]["coverage_omission"]
    payload["state"] = state
    messages[index]["content"] = _serialize_state_message(payload)
    return replace(snapshot, fixed_body=json.dumps(fixed).encode())


def _answer_reserve_in_certified_wire(capture, dialect) -> bool:
    """True when the answer reserve belongs in the certified body (llama.cpp, reasoning not off)."""
    from kernel_answer_reserve import answer_reserve_on
    from kernel_launch_identity_cost import reasoning_profile

    if dialect != "llama.cpp" or not answer_reserve_on():
        return False
    profile = reasoning_profile(manifest=getattr(getattr(capture, "journal", None), "manifest", None))
    return not profile.off


def _prepare_live(capture, runtime, body, *, dialect, reasoning_mode, recovery=None,
                 detected_context_tokens=None, recover_capacity=False, final_check=None,
                 _fit_output_for_seal=False,
                 _context_fit_passes=0, _fitted_snapshot=None, _fitted_plan=None,
                 _original_plan=None, _protect_task=False):
    """Prepare a certified wire, retrying plain if its cache-layout proof fails."""
    from kernel_frame_allocation_capture import (
        FrozenRequestCounter, normalize_framefit5_candidate_body,
    )
    from kernel_frame_optional_allocation import snapshot_optional_inputs
    from kernel_frame_source_snapshot import frame_source_snapshot
    from kernel_request_budget import _request_token_meter
    from kernel_request_candidate import candidate_source_plan
    from kernel_request_diet import provider_bytes_per_token
    from kernel_request_source_window import (
        source_delivery_satisfied, verify_final_source_delivery, zero_byte_source_path,
    )
    from kernel_final_wire_budget import capture_source_witness_binding
    from kernel_stateframe_framefit5 import FrameFit5Error, _workspace_root
    from kernel_working_set_prepare import (
        Blocked, PreparedCandidate, prepare_candidate, prepare_reclaimed_candidate,
        qualify_recovery_candidate, recovery_exact_cap, richest_release_candidate,
    )
    from kernel_working_set_proof import full_capture_witnesses
    from kernel_working_set_shadow import freeze_shadow, SnapshotFailure
    from kernel_working_set_stop import ReasonCode
    from kernel_guaranteed_floor import (
        FloorRequired, original_task_text, prepare_floor, whole_task_candidate,
    )
    from kernel_working_set_omission import (
        message_omissions, prepare_omission, request_loss, slot_bytes,
        source_omissions, with_notice,
    )
    import kernel_scoped_required as scoped_required
    from kernel_stable_wire_ownership import request_frame_index
    from kernel_read_receipts import (
        enabled as working_set_enabled, hero_source_evidence_enabled,
    )
    from kernel_working_set_exact import (
        byte_wall_degrade_enabled, collect_byte_ceilings, recovery_enabled, trial_measurement,
    )


    chain_recovery = recovery_enabled()
    capture._hero_output_reserve_reduced = None
    original_body = copy.deepcopy(body)
    body = normalize_framefit5_candidate_body(body, capture=capture, runtime=runtime)
    if _fitted_snapshot is None and _answer_reserve_in_certified_wire(capture, dialect):
        # The reserve is part of the certified bytes. Applying it at the seal would
        # change them after fingerprinting (validator refusal, see assert_certified_body).
        from kernel_answer_reserve import apply_answer_reserve

        body = apply_answer_reserve(dict(body), journal=getattr(capture, "journal", None),
                                      request_id=getattr(capture, "request_id", None))

    output = body.get("max_completion_tokens", body.get("max_tokens"))
    source_first, context_tokens = source_request_context(body, runtime, detected_context_tokens)
    meter = _request_token_meter(runtime, capture)
    provider_ratio = provider_bytes_per_token(meter, body)
    offline_bytes, exact_bytes, prompt_limit = working_set_limits(
        body, meter, source_first=source_first, context_tokens=context_tokens)

    # A provider-reported context limit (capacity retry) is a measured wall: the floor
    # may not ride above it, so a floor that cannot fit takes the resumable refusal.
    floor_exception = (None if getattr(capture, "_capacity_retry_limits", None) is not None
                       else _frame_ceiling_floor_room(
                           body, meter, source_first, context_tokens, prompt_limit,
                           provider_ratio is not None))

    original_plan = (candidate_source_plan(capture, runtime)
                     if _original_plan is None else _original_plan)
    plan = (_source_plan_with_deferred_omissions(copy.deepcopy(original_plan))
            if _fitted_plan is None else copy.deepcopy(_fitted_plan))
    missing_plan = object()
    prior_plan = getattr(runtime, "_request_source_closure", missing_plan)
    runtime._request_source_closure = plan
    snapshot_options = {"request_id": capture.request_id, "dialect": dialect,
                        "reasoning_mode": reasoning_mode}
    if source_first:
        snapshot_options["source_first"] = True
    try:
        if _fitted_snapshot is None:
            # Resolve stable coverage omissions before fitting. The final pass on
            # the prepared body below catches coverage completed during preparation.
            _reconcile_coverage_before_certification(body, runtime, capture)
            snapshot = freeze_shadow(body, runtime, **snapshot_options)
        else:
            # Output fitting changes the envelope after qualification. Reuse the
            # same source snapshot and plan while preparing its fitted body.
            snapshot = _fitted_snapshot
    finally:
        if chain_recovery:
            if prior_plan is missing_plan:
                del runtime._request_source_closure
            else:
                runtime._request_source_closure = prior_plan
    if isinstance(snapshot, SnapshotFailure) or snapshot is None:
        if recovery == "normal" and getattr(snapshot, "reason", "") == "SOURCE_SNAPSHOT_UNSTABLE":
            raise FloorRequired("working-set source snapshot changed")
        # Persist an orderly, resumable stop before publishing any request.
        _snapshot_failed(runtime, snapshot, request_id=capture.request_id)
        emit_refusal("working_set_live", what="working-set snapshot refused",
                     why="snapshot unavailable before publish", journal=False)
        raise RequestSealError("working-set snapshot: " + getattr(snapshot, "reason", "missing"))
    from kernel_cache_layout_candidate import final_layout_mode
    limits = getattr(capture, "_capacity_retry_limits", None)

    def apply_live_limits(value, *, include_capacity_retry=True):
        ceiling = getattr(runtime, "frame_ceiling", None)
        value = replace(
            value,
            frame_limit=ceiling if type(ceiling) is int and ceiling > 0 else None,
            layouts=("plain", "final_cache") if final_layout_mode() == "on" else ("plain",),
        )
        if source_first:
            byte_cap = offline_bytes if provider_ratio is not None else exact_bytes
            value = with_source_request_budget(value, byte_cap=byte_cap, prompt_limit=prompt_limit,
                                               context_tokens=context_tokens)
        if include_capacity_retry and limits is not None:
            value = replace(
                value,
                byte_cap=min(value.byte_cap, limits.max_request_bytes),
                prompt_limit=min(value.prompt_limit, limits.max_prompt_tokens),
            )
        retry_prompt_limit = getattr(capture, "_hero_output_reserve_retry_prompt_limit", None)
        if source_first and type(retry_prompt_limit) is int and retry_prompt_limit > 0:
            reserve_limits = hero_output_reserve_limits(
                value, frame_ceiling=getattr(runtime, "frame_ceiling", None))
            if reserve_limits is not None:
                value = replace(value, prompt_limit=min(
                    retry_prompt_limit, reserve_limits["reduced_prompt_limit"]))
        return value

    # Preserve the original byte policy supplied to the allocator. In
    # source-first mode the exact-token domain may expand the live snapshot,
    # but that expansion is a trial ceiling, never calibrated provenance.
    if provider_ratio is not None and _fitted_snapshot is None:
        snapshot = replace(snapshot, byte_cap=offline_bytes, prompt_limit=prompt_limit,
                           bytes_per_token=provider_ratio)
    elif provider_ratio is None and source_first:
        offline_bytes = min(offline_bytes, snapshot.byte_cap)
    calibrated_cap = offline_bytes if chain_recovery and source_first else None
    if _fitted_snapshot is None:
        snapshot = apply_live_limits(snapshot, include_capacity_retry=False)
    if calibrated_cap is None:
        calibrated_cap = snapshot.byte_cap
    chain_degrade = byte_wall_degrade_enabled()
    ceilings = collect_byte_ceilings(capture, calibrated=calibrated_cap)
    if chain_recovery or (chain_degrade and ceilings.release_cap < snapshot.byte_cap):
        capture._working_set_byte_ceilings = ceilings
        snapshot = replace(snapshot, byte_cap=ceilings.release_cap)
    paging_layout = getattr(getattr(runtime, "working_set_state", None), "paging_layout", None)
    if chain_recovery and paging_layout is not None:
        snapshot = replace(snapshot, layouts=(paging_layout,))
    if limits is not None:
        snapshot = replace(snapshot, byte_cap=min(snapshot.byte_cap, limits.max_request_bytes),
                           prompt_limit=min(snapshot.prompt_limit, limits.max_prompt_tokens))
    if scoped_required.enabled() and snapshot.hero_source_evidence:
        # Later turns start from the selection an earlier block produced.
        snapshot = scoped_required.apply_memo(runtime, snapshot, capture, plan)
    from kernel_working_set_windows import frozen_enclosing_guards
    guards = frozen_enclosing_guards(snapshot, plan,
                                     getattr(runtime, "_empirical_frame_sources", {}))
    rejected_limits = set()

    measure = live_measure(meter)
    if source_first:
        measure_candidate = measure
        def floor_room_holds(measured, wire):
            # A required floor admitted above the frame ceiling stays calibrated
            # only while the exception can actually admit it (tokens and bytes
            # within its verified room). Anything else keeps the byte-bound
            # fallback exactly as before.
            return (floor_exception is not None
                    and 0 < measured.prompt_tokens <= floor_exception[0]
                    and len(wire) <= floor_exception[1])

        def measure(wire):
            measured = measure_candidate(wire)
            if (measured.method == "calibrated_bytes" and len(wire) > offline_bytes
                    and not floor_room_holds(measured, wire)):
                rejected_limits.add("calibrated_bytes")
                return replace(measured, method="verified_byte_bound")
            if measured.prompt_tokens > snapshot.prompt_limit:
                rejected_limits.add("prompt_tokens")
            return measured

    def retry_exact(snapshot):
        if limits is not None:
            ceiling = min(exact_bytes, limits.max_request_bytes)
        else:
            ceiling = exact_bytes
        if ceiling <= snapshot.byte_cap:
            return snapshot, None

        def exact_or_offline(wire):
            measured = measure(wire)
            if measured.method != "tokenize" and len(wire) > snapshot.byte_cap:
                return replace(measured, method="verified_byte_bound")
            return measured

        expanded = replace(snapshot, byte_cap=ceiling)
        return expanded, prepare_candidate(
            expanded, measure=exact_or_offline)

    omissions = []
    reasons = []
    owner_loss = getattr(capture, "request_source_delivery_regression", None)
    if isinstance(owner_loss, Mapping) and owner_loss.get("genuine_loss"):
        reasons.append("FINAL_SOURCE_DELIVERY_LOST")
        for path in sorted(set(owner_loss["lost_paths"]) | set(owner_loss["undeclared_deferred_paths"])):
            sizes = [len(slot.payload.encode()) for slot in snapshot.sources
                     if slot.identity.path == path]
            size = owner_loss.get("lost_path_bytes", {}).get(path, sum(sizes) if sizes else None)
            omissions.append(slot_bytes("owner-source:" + path, "source_delivery", size, path=path))

    chain_recovered = None

    def qualify(prepared, source_plan=plan, *, omitted=False, detached=False,
                frozen_sources=None):
        """Bind the closure proof to this certified body and its assignment."""
        if chain_recovered is not None and prepared is chain_recovered[0] and not detached:
            return chain_recovered[1]
        body = json.loads(prepared.wire)
        assert_certified_body(body, prepared)
        certificate = prepared.rendered.certificate
        if not chain_recovery and not detached:
            capture._working_set_certificate = certificate
        selected = dict(certificate.assignment)
        closure = copy.deepcopy(dict(source_plan))
        if source_plan is not plan and "workspace_authorization" in original_plan:
            closure["workspace_authorization"] = copy.deepcopy(original_plan["workspace_authorization"])
        # CARRY-NOTE: bind closure proof to this certified assignment, never a legacy selector.
        from kernel_working_set_facts import _covered
        full = [slot for slot in certificate.snapshot.sources if selected[slot.key] == "FULL"]
        verified_capture_witnesses = full_capture_witnesses(certificate)
        # Every plan unit not covered FULL by whole lines is deferred. The
        # renderer declares the same set via uncovered_plan_unit_paths, so
        # late-deferral reconciliation finds each notice on re-verification.
        deferred = set(closure.get("deferred_paths", ()))
        revisions = dict(certificate.snapshot.current_revisions)
        for unit in closure.get("units", ()):
            path = unit["path"]
            if not _covered(full, path, revisions.get(path), unit["start_line"], unit["end_line"]):
                deferred.add(path)
        closure["deferred_paths"] = sorted(deferred)
        if omitted:
            # The omitted scope has no source-delivery authority on this wire.
            # Keep the exact proof for covered paths and leave the omitted debt
            # available in the original source plan and capture ledger.
            closure["units"] = [unit for unit in closure.get("units", ()) if unit["path"] not in deferred]
            kept_paths = {unit["path"] for unit in closure["units"]}
            declared = set(closure.get("paths", ())) | set(closure.get("revisions", {}))
            kept_paths.update(path for path in declared - deferred if zero_byte_source_path(closure, path))
            deferred.update(declared - kept_paths)
            closure["paths"] = sorted(kept_paths)
            closure["revisions"] = {path: revision for path, revision in closure.get("revisions", {}).items()
                                    if path in kept_paths}
            closure["omissions"] = [row for row in closure.get("omissions", ())
                                    if row.get("path") not in deferred]
            closure["deferred_paths"] = []
            closure["working_set_omitted_paths"] = sorted(deferred)
        sources = (frame_source_snapshot(runtime, closure) if frozen_sources is None
                   else frozen_sources)
        closure["source_contents"] = sources
        if not chain_recovery and not detached:
            capture._request_source_closure_override = closure
        receipt = verify_final_source_delivery(closure, body["messages"], sources=sources,
                                               payload=prepared.wire,
                                               verified_capture_witnesses=verified_capture_witnesses)
        binding = (capture_source_witness_binding(
            certificate, closure, sources, verified_capture_witnesses,
        ) if source_delivery_satisfied(receipt) else None)
        if frozen_sources is not None:
            note = certificate.snapshot.enclosing_guard.message()
            location = f"$.messages[{body['messages'].index(note)}].content"
            if any(location in rows for rows in receipt.get("final_message_locations", {}).values()):
                raise ValueError("enclosing guard was interpreted as source delivery")
        return body, closure, sources, receipt, binding

    def bind_inputs(prepared, proof):
        body, closure, sources, receipt, witness_binding = proof
        certificate = prepared.rendered.certificate
        measured = prepared.measurement
        frame = _certified_control_frame(body, capture)
        optional = snapshot_optional_inputs(frame, _workspace_root(runtime))
        capture._frame_candidate_counter = FrozenRequestCounter.capture(
            body, meter, measured.prompt_tokens, measured.method, str(capture.request_id))
        capture._frame_candidate_fallback_fit = measured.method == "calibrated_bytes"
        capture._frame_candidate_inputs = {
            "source_plan": closure, "sources": sources, "receipt": copy.deepcopy(receipt),
            "optional_inputs": optional, "byte_ceiling": certificate.snapshot.byte_cap,
            "token_ceiling": certificate.snapshot.prompt_limit, "measurement_identity": measured.method,
        }
        if witness_binding is not None:
            capture._frame_candidate_inputs["source_delivery_witness_binding"] = witness_binding

    def check_output_fit(prepared, proposed_body):
        if not _fit_output_for_seal:
            return
        from kernel_request_seal import assert_context_fit, context_window_and_margin, fit_output_to_context

        fitted = dict(proposed_body)
        key = next((key for key in ("max_completion_tokens", "max_tokens", "n_predict") if key in fitted), None)
        if key is None:
            return
        prompt = prepared.measurement.prompt_tokens
        receipt = fit_output_to_context(capture, fitted, prompt_tokens=prompt)
        if receipt is None or fitted[key] == proposed_body[key]:
            return
        if _context_fit_passes >= 2:
            window, margin = context_window_and_margin(capture)
            assert_context_fit(prompt, proposed_body[key], window, margin, capture=capture)
        if _answer_reserve_in_certified_wire(capture, dialect):
            # A smaller output limit shrinks the reserve-capped thinking budget. Re-cap
            # the refit body without a second journal event (one applied event per request).
            from kernel_answer_reserve import apply_answer_reserve

            fitted = dict(apply_answer_reserve(fitted))
        fixed = json.loads(snapshot.fixed_body)
        fixed[key] = fitted[key]
        if _answer_reserve_in_certified_wire(capture, dialect):
            from kernel_answer_reserve import apply_answer_reserve

            fixed = dict(apply_answer_reserve(fixed))
        raise _OutputRefit(fitted, replace(snapshot, fixed_body=json.dumps(fixed).encode()), plan, original_plan)

    def passes_final_check(prepared, proof):
        if final_check is None:
            return True
        # The seal runs on a detached copy of this capture. Give it the exact
        # same source proofs, policy ceilings and count as ordinary publication.
        prior = vars(capture).copy()
        try:
            bind_inputs(prepared, proof)
            capture._working_set_certificate = prepared.rendered.certificate
            capture._request_source_closure_override = proof[1]
            capture.request_source_final_delivery = proof[3]
            capture._working_set_byte_ceilings = ceilings
            capture._working_set_recovery_exact = prepared.measurement.method == "tokenize"
            check_output_fit(prepared, proof[0])
            return final_check(prepared, proof[1])
        finally:
            vars(capture).clear()
            vars(capture).update(prior)

    def required_source_over_limit(candidate_snapshot):
        """True when the mandatory whole files alone break the prompt limit.

        Every assignment carries them, so the search below could only reject its candidates one
        by one, which takes minutes for a large file. An exact tokenizer keeps the full search:
        its count can widen the byte room.
        """
        if (chain_recovery or chain_degrade or not scoped_required.enabled()
                or not has_mandatory_source(candidate_snapshot)):
            return None
        pages = [slot.page for slot in candidate_snapshot.sources if slot.kind == "task_source"]
        if sum(map(len, pages)) <= min(offline_bytes, candidate_snapshot.byte_cap):
            return None
        fixed = json.loads(candidate_snapshot.fixed_body)
        wire = json.dumps({**{key: value for key, value in fixed.items() if key != "tools"},
                           "messages": [{"role": "user", "content": page} for page in pages]}).encode()
        measured = measure(wire)
        if measured.method == "tokenize" or measured.prompt_tokens <= candidate_snapshot.prompt_limit:
            return None
        return Blocked(ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED, 0, len(wire),
                       candidate_snapshot.byte_cap, (("fixed", len(wire)),),
                       detail="required source files alone exceed the prompt limit")

    def prepare_candidate_attempt(candidate_snapshot):
        impossible = required_source_over_limit(candidate_snapshot)
        if impossible is not None:
            return impossible, None, None
        if not chain_recovery:
            candidate = prepare_candidate(
                candidate_snapshot, measure=measure)
            return candidate, None, None
        with trial_measurement(meter) as candidate_trial:
            def count(wire):
                measured_candidate = candidate_trial.measure(wire)
                if (source_first and measured_candidate.method == "calibrated_bytes"
                        and len(wire) > offline_bytes):
                    rejected_limits.add("calibrated_bytes")
                    measured_candidate = replace(measured_candidate,
                                                 method="verified_byte_bound")
                if measured_candidate.prompt_tokens > candidate_snapshot.prompt_limit:
                    rejected_limits.add("prompt_tokens")
                return measured_candidate

            candidate = prepare_candidate(
                candidate_snapshot, measure=count)
            proof = qualify(candidate) if isinstance(candidate, PreparedCandidate) else None
            if proof is not None and source_delivery_satisfied(proof[3]):
                candidate_trial.select(candidate.wire)
            return candidate, proof, candidate_trial

    def proof_failures(receipt):
        return sorted({str(row.get("kind", "unknown")) for row in
                       receipt.get("proof_failures", ()) if isinstance(row, dict)})

    def offer_recovery(rendered, rank, baseline, source_plan):
        from collections import Counter
        measured = None
        prepared = None
        proof = None
        result = "capacity_refused"
        certificate = rendered.certificate
        try:
            with trial_measurement(meter) as candidate_trial:
                candidate_trial.stable_identity = True

                def count(wire):
                    nonlocal measured
                    measured = candidate_trial.measure(wire)
                    return measured

                prepared = qualify_recovery_candidate(
                    rendered, ceilings=ceilings, measure=count, require_exact=rank == 1,
                    floor_bytes=baseline.floor_bytes)
                if prepared is not None:
                    if any(page.degrade_read for page in certificate.snapshot.source_pages):
                        prepared = replace(prepared, fits_without_degrade=False)
                    proof = qualify(prepared, source_plan, detached=True)
                    result = "closure_refused"
                    if source_delivery_satisfied(proof[3]):
                        prior = vars(capture).copy()
                        accepted = False
                        try:
                            candidate_trial.select(prepared.wire)
                            result = "final_refused"
                            if passes_final_check(prepared, proof):
                                accepted = True
                                result = "accepted"
                                capture._working_set_certificate = prepared.rendered.certificate
                                capture._request_source_closure_override = proof[1]
                                capture.request_source_final_delivery = proof[3]
                                capture._working_set_byte_ceilings = ceilings
                                capture._working_set_recovery_exact = (
                                    prepared.measurement.method == "tokenize")
                                capture._working_set_measurement_trial = candidate_trial
                        finally:
                            if not accepted:
                                vars(capture).clear()
                                vars(capture).update(prior)
        except Exception as error:
            from kernel_frame_optional_allocation import FrameAllocationReplanNeeded
            from kernel_working_set_proof import CertificateError
            from kernel_working_set_recovery import RecoveryRouteUnavailable
            if isinstance(error, CertificateError):
                result = "certificate_refused"
            elif isinstance(error, (FrameAllocationReplanNeeded, RequestSealError,
                                    RecoveryRouteUnavailable, ValueError)):
                result = "closure_refused"
            else:
                raise
        capture.journal.emit(
            "working_set_prepared", request_id=capture.request_id, dispatch=False,
            recovery_rank=rank, recovery_result=result, original_cap=baseline.cap,
            cap_provenance=ceilings.binding_sources(baseline.cap), exact_cap=recovery_exact_cap(rendered, ceilings),
            body_sha256=certificate.body_sha256, total=len(rendered.wire),
            assignment_digest=prepared.assignment_digest if prepared else certificate.assignment_digest,
            floor=baseline.floor_bytes, cap=prepared.cap if prepared else baseline.cap,
            fits_without_degrade=bool(prepared and prepared.fits_without_degrade),
            prompt_tokens=measured.prompt_tokens if measured is not None else None,
            measurement_method=measured.method if measured is not None else None,
            source_modes=dict(Counter(name for _, name in certificate.assignment)),
            section_breakdown=dict(rendered.section_breakdown), proof_passed=result == "accepted")
        if result == "accepted":
            return prepared, proof, candidate_trial
        return None

    def chain_recovery_attempt(frozen, blocked):
        """Use chain's opt-in capacity routes before HERO's omission fallback."""
        from kernel_working_set_stop import MANDATORY_ENVELOPE_REASONS, MandatoryEnvelopeProof

        recoverable = {ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED, *MANDATORY_ENVELOPE_REASONS}
        if chain_degrade:
            recoverable.add(ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED)
        if (not (chain_recovery or chain_degrade)
                or (not chain_degrade and allocator_context_floor(frozen, blocked) is not None)
                or blocked.reason not in recoverable):
            return None
        byte_wall_trigger = chain_degrade and blocked.reason in {
            ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED, ReasonCode.FLOOR_INFEASIBLE,
            ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED,
        }

        def offer(rendered, rank, source_plan=plan):
            return offer_recovery(rendered, rank, blocked, source_plan)


        from kernel_working_set_proof import CertificateError
        from kernel_working_set_recovery import RecoveryRouteUnavailable

        try:
            rich = richest_release_candidate(frozen)
        except (CertificateError, RecoveryRouteUnavailable, ValueError):
            rich = None
        reclaimed = None
        if rich is not None:
            accepted = offer(rich, 1)
            if accepted is not None:
                return accepted
            from kernel_working_set_reclaim import project_duplicate_envelope
            reclaimed = project_duplicate_envelope(rich)
            if reclaimed is not None:
                accepted = offer(reclaimed, 2)
                if accepted is not None:
                    return accepted

        if chain_degrade and blocked.reason is ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED:
            with trial_measurement(meter) as search:
                reduced = prepare_reclaimed_candidate(frozen, search.measure)
            if isinstance(reduced, PreparedCandidate) and (
                    reclaimed is None or reduced.wire != reclaimed.wire):
                accepted = offer(reduced.rendered, 2)
                if accepted is not None:
                    return accepted

        from kernel_obligation_assess import UnavailableEvidence
        from kernel_request_evidence_closure import ticket_identity_for_runtime
        from kernel_request_source_window import _parent_sources, _path_from_runtime, editable_product_paths
        from kernel_working_set_paging import ClosureInputs, iter_paged_candidates

        ticket = ticket_identity_for_runtime(runtime)
        if ticket is not None:
            paths = editable_product_paths(runtime)
            if not isinstance(paths, UnavailableEvidence):
                revisions = original_plan.get("revisions", {})
                target_path = _path_from_runtime(runtime)
                inputs = ClosureInputs(root=_workspace_root(runtime), paths=tuple(paths),
                    ticket=ticket, target_path=target_path if isinstance(target_path, str) else None,
                    parent_sources=_parent_sources(runtime), revisions=tuple(sorted(revisions.items())))
                paging_inputs = ((reclaimed.certificate.snapshot, frozen)
                                 if reclaimed is not None else (frozen,))
                for paging_input in paging_inputs:
                    for proposal in iter_paged_candidates(
                            paging_input, original_task=ticket.text.encode(), closure_inputs=inputs):
                        if isinstance(proposal, Blocked):
                            if (proposal.reason in MANDATORY_ENVELOPE_REASONS
                                    and isinstance(proposal.proof, MandatoryEnvelopeProof)
                                    and proposal.proof.byte_cap == proposal.cap == frozen.byte_cap):
                                proposal.proof.validate()
                                blocked = proposal
                            continue
                        accepted = offer(proposal.rendered, 3, proposal.closure)
                        if accepted is not None:
                            return accepted
        if byte_wall_trigger:
            from kernel_working_set_paging import iter_byte_wall_degraded_candidates
            for rendered in iter_byte_wall_degraded_candidates(frozen, root=_workspace_root(runtime)):
                accepted = offer(rendered, 4)
                if accepted is not None:
                    return accepted
        if chain_degrade:
            from kernel_guaranteed_floor import floor_source_contents, iter_degraded_floors
            sources = floor_source_contents(runtime, frozen, frame_source_snapshot(runtime, plan))
            paging_inputs = ((reclaimed.certificate.snapshot, frozen)
                             if reclaimed is not None else (frozen,))
            for paging_input in paging_inputs:
                for rendered in iter_degraded_floors(paging_input, sources):
                    accepted = offer(rendered, 4)
                    if accepted is not None:
                        return accepted
            if limits is not None and blocked.proof is not None:
                from kernel_frame_allocation_capture import FrameFit5ImpossibleMinimum
                raise FrameFit5ImpossibleMinimum(_allocator_floor_detail(blocked))
        return None

    def has_mandatory_source(frozen):
        return (source_first and frozen.hero_source_evidence
                and any(slot.kind == "task_source" for slot in frozen.sources))

    def fail_open(reason, *, blocked=None):
        nonlocal chain_recovered, snapshot
        mandatory_source = has_mandatory_source(snapshot)
        frame_ceiling = getattr(runtime, "frame_ceiling", None)
        reserve_limits = hero_output_reserve_limits(snapshot, frame_ceiling=frame_ceiling)
        # Try the measured whole-source envelope before paying for alternate
        # page assignments that cannot reduce its mandatory sources.
        retry_source_tokens = (mandatory_source and limits is None and reserve_limits is not None
                               and blocked is not None and blocked.proof is None
                               and blocked.reason is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED)
        if blocked is not None and not retry_source_tokens:
            chain_recovered = chain_recovery_attempt(snapshot, blocked)
            if chain_recovered is not None:
                return chain_recovered[0]
            if (chain_recovery or chain_degrade
                    or (recovery == "floor" and blocked.proof is not None
                        and working_set_enabled())):
                _blocked(runtime, snapshot, blocked,
                         cap_provenance=ceilings.binding_sources(blocked.cap))
        reasons.append(reason)
        reduced_prompt_limit = (reserve_limits["reduced_prompt_limit"]
                                if limits is None and reserve_limits is not None else None)
        omission_snapshot = snapshot
        if (source_first and snapshot.hero_source_evidence
                and type(frame_ceiling) is int and frame_ceiling > 0):
            omission_snapshot = replace(snapshot, prompt_limit=min(snapshot.prompt_limit, frame_ceiling))
        fixed_messages = json.loads(snapshot.fixed_body)["messages"]
        try:
            frame_index = request_frame_index(fixed_messages, capture=capture)
        except ValueError:
            frame_index = None
        omission_measure = measure
        if mandatory_source:
            cap = ceilings.exact_cap(min(exact_bytes, snapshot.byte_cap))

            def omission_measure(wire):
                count = measure(wire)
                # The ordinary meter sizes its preflight from the provisional
                # output field. Whole-file fitting has its own verified byte
                # domain and may reduce that output after an exact count.
                if count.method == "verified_byte_bound" and len(wire) <= cap:
                    exact = live_measure(meter, stable_exact=True,
                                         tokenize_limits=(cap, omission_snapshot.prompt_limit))(wire)
                    if exact.method == "tokenize" and exact.tokenizer_identity == count.tokenizer_identity:
                        return exact
                return count
        def ordinary_measure(wire):
            # Without the floor exception a calibrated estimate above the ordinary byte room
            # is not trusted (the live measure keeps it only for an exception floor).
            count = omission_measure(wire)
            if count.method == "calibrated_bytes" and len(wire) > offline_bytes:
                return replace(count, method="verified_byte_bound")
            return count

        def omission_trial(candidate, *, exception=floor_exception, exchange_in_exception=False,
                           keep_task=False):
            return prepare_omission(
                candidate, measure=omission_measure if exception is not None else ordinary_measure,
                frame_index=frame_index,
                newest_suffix=getattr(capture, "_framefit5_newest_user_suffix", ()),
                original_task=original_task_text(capture), strict_prompt_limit=limits is not None,
                offline_byte_limit=offline_bytes,
                reduced_prompt_limit=reduced_prompt_limit,
                done_dispatch_outcome=getattr(capture, "wire_truth_done_disposition", None),
                floor_exception=exception, exchange_in_exception=exchange_in_exception,
                keep_task=keep_task)

        def careful_trial(candidate, *, exception=floor_exception):
            """Keep the whole task and useful replies; page the task only when that cannot fit."""
            if exception is not None:
                # Dropping host text may be enough: stay inside the ordinary ceiling if it is.
                ordinary = omission_trial(candidate, exception=None, keep_task=True)
                # The results of the newest reply may use the wider room instead of being left out.
                if (not isinstance(ordinary[0], Blocked)
                        and not (lost := request_loss(candidate, ordinary[1])).harmful and not lost.results_missing):
                    return ordinary
            whole = omission_trial(candidate, exception=exception,
                                   exchange_in_exception=exception is not None, keep_task=True)
            if not isinstance(whole[0], Blocked) and not request_loss(candidate, whole[1]).harmful:
                return whole
            paged = omission_trial(candidate, exception=exception)
            if isinstance(paged[0], Blocked):
                return whole
            if isinstance(whole[0], Blocked):
                return paged
            # The task leaves no useful reply either way: keep the task unless paging helps.
            return paged if (request_loss(candidate, paged[1]).starved
                             < request_loss(candidate, whole[1]).starved) else whole

        result, dropped, suffix = omission_trial(omission_snapshot)
        harmful = False
        if isinstance(result, PreparedCandidate):
            loss = request_loss(omission_snapshot, dropped)
            # An exact tokenizer can still restore a cut task below (whole_task_candidate). When
            # it could not, _protect_task repeats this preparation once.
            harmful = loss.starved > 0 or (loss.task_cut and (
                _protect_task or result.measurement.method != "tokenize"))
        if harmful:
            # Fitting cut the user's task, or left a reply the model asked for without a useful
            # page. Whole source files give way before either of those.
            careful = careful_trial(omission_snapshot)
            if (not isinstance(careful[0], Blocked)
                    and not request_loss(omission_snapshot, careful[1]).harmful):
                (result, dropped, suffix), harmful = careful, False
        refused = (isinstance(result, Blocked)
                   and result.reason is ReasonCode.HERO_REQUIRED_SOURCE_OVER_CAP)
        loss = request_loss(omission_snapshot, dropped) if isinstance(result, PreparedCandidate) else None
        held = loss is not None and scoped_required.costs_held_text(
            omission_snapshot, loss, wider_room=floor_exception is not None)
        if ((refused or harmful or held) and scoped_required.enabled() and has_mandatory_source(snapshot)):
            narrowed = scoped_required.narrow(
                runtime, capture, snapshot, omission_snapshot,
                careful_trial,
                is_blocked=lambda value: isinstance(value, Blocked),
                # The task row of this request: the host's file listing is a separate message, and
                # ranking by a text that names every file would rank them all alike.
                task_text=next((row["content"] for row in fixed_messages if row.get("role") == "user"
                                and isinstance(row.get("content"), str)), original_task_text(capture)),
                # A narrowed floor is ours to size: fit it inside the ordinary ceiling first.
                ordinary_trial=(lambda candidate: careful_trial(candidate, exception=None))
                if floor_exception is not None else None,
                exception_byte_cap=floor_exception[1] if floor_exception is not None else None,
                ordinary_bytes=offline_bytes, for_results=held and (loss.results_missing or loss.commands_missing),
                price_key=(offline_bytes, exact_bytes, floor_exception, frame_index, provider_ratio,
                           reduced_prompt_limit, limits is not None,
                           getattr(capture, "wire_truth_done_disposition", None),
                           json.dumps(getattr(capture, "_framefit5_newest_user_suffix", ()), default=str)))
            if narrowed is not None:
                snapshot, (result, dropped, suffix) = narrowed
        if isinstance(result, Blocked):
            retry_original = retry_source_tokens and result.proof is None
            if (blocked is None or retry_original) and (chain_recovery or chain_degrade):
                # Try paging at the original search wall, or at the first
                # measured wall when the omission notice itself caused it.
                chain_recovered = chain_recovery_attempt(snapshot, blocked if retry_original else result)
                if chain_recovered is not None:
                    return chain_recovered[0]
            if (result.reason is ReasonCode.HERO_REQUIRED_SOURCE_OVER_CAP
                    or (snapshot.hero_source_evidence
                        and result.reason is ReasonCode.PREPARATION_CONTRACT_FAILURE)):
                why, measured, limit = too_large_message(
                    result, narrowing=scoped_required.enabled(),
                    frame_ceiling=limiting_ceiling(snapshot.prompt_limit, frame_ceiling))
                if result.reason is ReasonCode.HERO_REQUIRED_SOURCE_OVER_CAP:
                    result = replace(result, detail=why)
                emit_refusal("working_set_live", what="the request is too large to send", why=why,
                             measured=measured, limit=limit, journal=False,
                             cause_key="request_too_large")
                _blocked(runtime, snapshot, result)
            if result.reason is ReasonCode.SYSTEM_TOOL_SURFACE_OVER_CAP:
                proof = result.proof
                measured = proof.measured_tokens if proof.token_cap is not None else result.total_bytes
                limit = proof.token_cap if proof.token_cap is not None else result.cap
                emit_reason("refusal", result.reason.value, "working_set_live",
                    "provider surface exceeds request capacity", "system and tools exceed the limit",
                    measured=measured, limit=limit, journal=False)
                _blocked(runtime, snapshot, result)
            if (recovery == "floor" or recover_capacity) and working_set_enabled():
                _blocked(runtime, snapshot, result,
                         cap_provenance=ceilings.binding_sources(result.cap))
            emit_refusal("working_set_live", what="required request exceeds capacity",
                         why=result.detail, journal=False)
            raise FloorRequired(result.detail)
        capture._framefit5_newest_user_suffix = suffix
        omissions.extend(dropped)
        return result

    abbreviated = False
    prepared = None
    prepared_trial = None
    prepared_trial_wire = None
    attempt_proof = None
    attempt_trial = None
    attempt_trial_wire = None
    if (not recover_capacity and recovery != "floor"
            and os.environ.get(STABLE_FIRST_ENV, "off").strip().lower() == "on"
            and "final_cache" in snapshot.layouts
            and (not chain_recovery or paging_layout is None)):
        # Measure and certify the preferred layout separately from the legacy search.
        stable_snapshot = replace(snapshot, layouts=("stable_first",))
        stable, stable_proof, stable_trial = prepare_candidate_attempt(stable_snapshot)
        if isinstance(stable, Blocked):
            capture.journal.emit("final_cache_layout_failed_open", request_id=capture.request_id,
                                 reason="stable_first_preparation_failed",
                                 allocator_reason=stable.reason.value, vital=True)
        else:
            proof = stable_proof if stable_proof is not None else qualify(stable)
            if source_delivery_satisfied(proof[3]):
                snapshot, prepared = stable_snapshot, stable
                prepared_trial = stable_trial
                prepared_trial_wire = stable.wire if stable_trial is not None else None
                body, closure, sources, receipt, witness_binding = proof
            else:
                capture.journal.emit("final_cache_layout_failed_open", request_id=capture.request_id,
                                     reason="stable_first_closure_proof_failed",
                                     failures=proof_failures(proof[3]), vital=True)
    if recovery == "floor" and any(slot.kind == "task_source" for slot in snapshot.sources):
        prepared = fail_open("WORKING_SET_ALLOCATION_BLOCKED")
        abbreviated = True
        body, closure, sources, receipt, witness_binding = qualify(prepared, omitted=True)
    elif recovery == "floor":
        floor_byte_limit = min(exact_bytes, limits.max_request_bytes) if limits is not None else exact_bytes
        floor_snapshot = snapshot
        floor_measure = measure
        if working_set_enabled():
            floor_snapshot = replace(snapshot, byte_cap=min(snapshot.byte_cap, offline_bytes))

            def measure_floor(wire):
                measured = measure(wire)
                # A verified-byte rejection is not an exact token count. Keep
                # the conservative byte ceiling so an overflow retains its proof.
                if measured.method == "verified_byte_bound":
                    return replace(measured, method="calibrated_bytes")
                return measured

            floor_measure = measure_floor
        try:
            prepared = prepare_floor(
                floor_snapshot, measure=floor_measure, exact_bytes=floor_byte_limit,
                original_task=original_task_text(capture),
                qualifies=lambda option: source_delivery_satisfied(qualify(option)[3]))
        except FloorRequired:
            prepared = fail_open("WORKING_SET_ALLOCATION_BLOCKED")
            abbreviated = True
        if isinstance(prepared, Blocked):
            prepared = fail_open(prepared.reason.value, blocked=prepared)
            abbreviated = True
        body, closure, sources, receipt, witness_binding = qualify(prepared, omitted=abbreviated)
    elif prepared is None:
        prepared, attempt_proof, attempt_trial = prepare_candidate_attempt(snapshot)
        attempt_trial_wire = prepared.wire if isinstance(prepared, PreparedCandidate) else None
        if (isinstance(prepared, Blocked)
                and ((recovery == "normal" and prepared.reason is ReasonCode.FLOOR_INFEASIBLE)
                     or (prepared.reason is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED
                         and prepared.trials
                         and all(trial.measurement.method == "tokenize"
                                 and trial.violated_limits == ("serialized_bytes",)
                                 for trial in prepared.trials)))):
            # A serialized-byte proxy can reject before the search measures a
            # single candidate. Only an exact count can expand its ceiling.
            expanded, exact = retry_exact(snapshot)
            if exact is not None and not isinstance(exact, Blocked):
                snapshot, prepared = expanded, exact
                attempt_proof = attempt_trial = attempt_trial_wire = None
        cue_retry = (prepared.reason in {ReasonCode.FLOOR_INFEASIBLE,
                        ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED,
                        ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED}
                     if isinstance(prepared, Blocked) else
                     limits is not None and prepared.measurement.prompt_tokens > limits.max_prompt_tokens)
        if cue_retry:
            cue_free_body = _without_optional_sibling_cue(body)
            if cue_free_body is not None:
                cue_free_snapshot = freeze_shadow(cue_free_body, runtime, **snapshot_options)
                if not isinstance(cue_free_snapshot, SnapshotFailure) and cue_free_snapshot is not None:
                    body = cue_free_body
                    snapshot = apply_live_limits(cue_free_snapshot)
                    if chain_recovery or (chain_degrade and ceilings.release_cap < snapshot.byte_cap):
                        snapshot = replace(snapshot, byte_cap=min(snapshot.byte_cap, ceilings.release_cap))
                    prepared, attempt_proof, attempt_trial = prepare_candidate_attempt(snapshot)
                    attempt_trial_wire = (prepared.wire if isinstance(prepared, PreparedCandidate)
                                          else None)
        if isinstance(prepared, Blocked):
            blocked = prepared
            prepared = fail_open(blocked.reason.value, blocked=blocked)
            abbreviated = chain_recovered is None or chain_recovered[0] is not prepared
            attempt_proof = attempt_trial = attempt_trial_wire = None
        proof = (attempt_proof if attempt_proof is not None and not abbreviated
                 and attempt_trial_wire == prepared.wire
                 else qualify(prepared, omitted=abbreviated))
        body, closure, sources, receipt, witness_binding = proof
        if (attempt_trial is not None and attempt_trial_wire == prepared.wire
                and source_delivery_satisfied(receipt)):
            prepared_trial, prepared_trial_wire = attempt_trial, attempt_trial_wire
    retried_plain = False
    if (not source_delivery_satisfied(receipt)
            and prepared.rendered.certificate.layout == "final_cache"
            and "plain" in snapshot.layouts):
        # Match the legacy cache-layout fail-open without invoking its selectors.
        # Narrow the search so the failed cache layout cannot win again; the plain
        # wire needs its own budget measurement, certificate and closure proof.
        retried_plain = True
        capture.journal.emit("final_cache_layout_failed_open", request_id=capture.request_id,
            reason="closure_proof_failed", vital=True, status=str(receipt.get("status")),
            failures=proof_failures(receipt))
        snapshot = replace(snapshot, layouts=("plain",))
        prepared, attempt_proof, attempt_trial = prepare_candidate_attempt(snapshot)
        attempt_trial_wire = prepared.wire if isinstance(prepared, PreparedCandidate) else None
        if isinstance(prepared, Blocked):
            blocked = prepared
            prepared = fail_open(blocked.reason.value, blocked=blocked)
            abbreviated = chain_recovered is None or chain_recovered[0] is not prepared
            attempt_proof = attempt_trial = attempt_trial_wire = None
        proof = (attempt_proof if attempt_proof is not None and not abbreviated
                 and attempt_trial_wire == prepared.wire
                 else qualify(prepared, omitted=abbreviated))
        body, closure, sources, receipt, witness_binding = proof
        if (attempt_trial is not None and attempt_trial_wire == prepared.wire
                and source_delivery_satisfied(receipt)):
            prepared_trial, prepared_trial_wire = attempt_trial, attempt_trial_wire
    if (chain_recovered is None and not abbreviated and limits is not None
            and prepared.measurement.prompt_tokens > limits.max_prompt_tokens):
        # A learned retry ceiling also bounds calibrated offline estimates.
        # Transport checks this same prompt count before it retries.
        prepared = fail_open(ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED.value)
        abbreviated = True
        body, closure, sources, receipt, witness_binding = qualify(prepared, omitted=True)
    if chain_recovery and not abbreviated and chain_recovered is None:
        # A legal lower-resolution assignment may now fit the calibrated domain.
        # Reprice the full requested sources before committing an omission.
        from kernel_working_set_proof import CertificateError
        from kernel_working_set_recovery import RecoveryRouteUnavailable

        modes = dict(prepared.rendered.certificate.assignment)
        reduced = {slot.key for slot in snapshot.sources if slot.payload and modes.get(slot.key) != "FULL"}
        if reduced:
            try:
                rich = richest_release_candidate(snapshot)
            except (CertificateError, RecoveryRouteUnavailable, ValueError):
                rich = None
            if (rich is not None and ceilings.release_cap < len(rich.wire) <= recovery_exact_cap(rich, ceilings)
                    and any(key in reduced and mode == "FULL" for key, mode in rich.certificate.assignment)):
                chain_recovered = offer_recovery(rich, 1, prepared, plan)
                if chain_recovered is not None:
                    prepared, proof, _trial = chain_recovered
                    body, closure, sources, receipt, witness_binding = proof
    # The legacy fitter already supplies per-page retrieval routes. Preserve its
    # qualified assignment unless an owner lost evidence or a newer policy applies.
    report_omissions = hero_source_evidence_enabled() or chain_recovery or chain_degrade or bool(reasons)
    if not abbreviated and chain_recovered is None and report_omissions:
        dropped = source_omissions(snapshot, prepared)
        shortened = message_omissions(snapshot, prepared.rendered.certificate.snapshot)
        recently_used = set(snapshot.recent_source_keys)
        requested = {slot.key for slot in snapshot.sources if slot.capture_ids}
        needs_priority = any(slot["slot_id"] in recently_used | (requested if source_first else set())
                             and slot["original_bytes"] for slot in dropped)
        if (reasons or dropped or shortened) and source_delivery_satisfied(receipt):
            with_omissions = None if needs_priority else with_notice(
                prepared, measure, strict_prompt_limit=limits is not None)
            if with_omissions is None:
                prepared = fail_open("WORKING_SET_ALLOCATION_BLOCKED")
                abbreviated = True
            else:
                prepared = with_omissions
                omissions.extend(dropped + shortened)
                if dropped or shortened:
                    reasons.append("WORKING_SET_ALLOCATION_BLOCKED")
            body, closure, sources, receipt, witness_binding = qualify(prepared, omitted=abbreviated)
        elif reasons and not source_delivery_satisfied(receipt):
            prepared = fail_open("FINAL_SOURCE_DELIVERY_LOST")
            abbreviated = True
            body, closure, sources, receipt, witness_binding = qualify(prepared, omitted=True)
    if ((chain_recovery or (chain_degrade and has_mandatory_source(snapshot))) and chain_recovered is None
            and prepared.measurement.method == "tokenize"):
        # Omission and guaranteed-floor writers may create a fresh snapshot
        # after the ordinary allocation bound its count. Certify that snapshot
        # with the exact measurement before freezing the final validation inputs.
        certificate = prepared.rendered.certificate
        identity = prepared.measurement.tokenizer_identity
        if identity and not certificate.snapshot.tokenizer_identity:
            from kernel_working_set_prepare import render_fixed_assignment

            rebound = render_fixed_assignment(replace(certificate.snapshot, tokenizer_identity=identity),
                                              assignment=certificate.assignment, layout=certificate.layout)
            if rebound.wire != prepared.wire:
                raise RequestSealError("binding the measured tokenizer changed the working-set wire")
            prepared = replace(prepared, rendered=rebound)
            body, closure, sources, receipt, witness_binding = qualify(prepared, omitted=abbreviated)
    if not source_delivery_satisfied(receipt):
        _report_closure_refusal(closure, receipt, prepared)
        if recovery == "normal":
            raise FloorRequired("working-set closure proof")
        raise RequestSealError(("cache_layout_refused: " if retried_plain else "") +
                               "certified working-set failed closure proof: " +
                               str(receipt.get("status")) + ":" + ",".join(proof_failures(receipt)))
    if chain_recovery and chain_recovered is None:
        capture._working_set_certificate = prepared.rendered.certificate
        capture._request_source_closure_override = closure
        capture.request_source_final_delivery = receipt
        capture._working_set_byte_ceilings = ceilings
        capture._working_set_recovery_exact = prepared.measurement.method == "tokenize"

    # Detached recovery already ran final_check before committing its trial.
    if chain_recovered is None and (
            recover_capacity or not passes_final_check(
                prepared, (body, closure, sources, receipt, witness_binding))):
        rejected = Blocked(ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED,
            prepared.floor_bytes, prepared.total_bytes, prepared.cap,
            prepared.rendered.section_breakdown, prepared.trials,
            detail="ordinary allocation failed final capacity proof")
        chain_recovered = chain_recovery_attempt(snapshot, rejected)
        if chain_recovered is None:
            _blocked(runtime, snapshot, rejected,
                     cap_provenance=ceilings.binding_sources(rejected.cap))
        prepared, proof, trial = chain_recovered
        body, closure, sources, receipt, witness_binding = proof
        snapshot = prepared.rendered.certificate.snapshot

    guard_firing = {}
    if guards and chain_recovered is None:
        control = prepared
        control_body, control_closure, control_sources, control_receipt, _binding = qualify(control)
        frame = _certified_control_frame(control_body, capture)
        optional = snapshot_optional_inputs(frame, _workspace_root(runtime))
        try:
            with trial_measurement(meter) as guard_trial:
                guarded = _price_enclosing_guard(control, guards, guard_trial.measure,
                    closure=control_closure, receipt=control_receipt)
                if guarded is not None:
                    guarded_proof = qualify(guarded, detached=True, frozen_sources=control_sources)
                    if source_delivery_satisfied(guarded_proof[3]):
                        _validate_enclosing_guard(capture, runtime, guarded_proof[0], guarded, optional)
                        if passes_final_check(guarded, guarded_proof):
                            guard_trial.select(guarded.wire)
                            prepared_trial, prepared_trial_wire = guard_trial, guarded.wire
                            prepared, proof = guarded, guarded_proof
                            body, closure, sources, receipt, witness_binding = guarded_proof
                            guard = prepared.rendered.certificate.snapshot.enclosing_guard
                            guard_firing["enclosing_guard"] = {
                                "path": guard.path, "revision": guard.revision, "arm": guard.arm,
                                "range": [guard.first_line, guard.last_line],
                                "headers": [[header.first_line, header.last_line]
                                            for header in guard.headers],
                            }
        except (ValueError, RequestSealError, FrameFit5Error, AssertionError):
            # Optional context never invalidates the already qualified control.
            pass
    selected_snapshot = prepared.rendered.certificate.snapshot
    scoped_required.emit_fitting(runtime, capture, selected_snapshot)
    if working_set_enabled() and chain_recovered is None and selected_snapshot.guaranteed_floor:
        reserve = (hero_output_reserve_limits(snapshot, frame_ceiling=getattr(runtime, "frame_ceiling", None))
                   if _fit_output_for_seal and limits is None else None)
        whole_prompt_limit = selected_snapshot.prompt_limit
        if reserve is not None:
            from kernel_request_seal import context_window_and_margin

            window, margin = context_window_and_margin(capture)
            available = window - reserve["minimum_output_tokens"] - margin
            whole_prompt_limit = max(
                0, min(max(whole_prompt_limit, reserve["reduced_prompt_limit"]), available),
            )
        with trial_measurement(meter) as task_trial:
            task_trial.stable_identity = True
            whole = whole_task_candidate(
                prepared, original_task=original_task_text(capture), measure=task_trial.measure,
                prompt_limit=whole_prompt_limit, byte_cap=ceilings.exact_cap(exact_bytes),
                fit_output=_fit_output_for_seal,
            )
            if whole is not None:
                whole_proof = qualify(whole, omitted=abbreviated, detached=True)
                if source_delivery_satisfied(whole_proof[3]) and passes_final_check(whole, whole_proof):
                    prepared = whole
                    body, closure, sources, receipt, witness_binding = whole_proof
                    prepared_trial, prepared_trial_wire = task_trial, whole.wire
                    capture._working_set_certificate = whole.rendered.certificate
                    capture._request_source_closure_override = closure
                    capture.request_source_final_delivery = receipt
                    capture._working_set_measurement_trial = task_trial
            # Failed optional trials publish no count for the rejected body.
            task_trial.select(prepared.wire)
        if (whole is None and abbreviated and not _protect_task and scoped_required.enabled()
                and prepared.measurement.method == "tokenize" and has_mandatory_source(snapshot)):
            # The task stayed cut under an exact count: let whole source files give way instead.
            capture._working_set_certificate = None
            return _prepare_live(
                capture, runtime, original_body, dialect=dialect,
                reasoning_mode=reasoning_mode, recovery=recovery,
                detected_context_tokens=detected_context_tokens,
                recover_capacity=recover_capacity, final_check=final_check,
                _fit_output_for_seal=_fit_output_for_seal,
                _context_fit_passes=_context_fit_passes, _fitted_snapshot=_fitted_snapshot,
                _fitted_plan=_fitted_plan, _original_plan=original_plan, _protect_task=True,
            )

    if chain_recovery and chain_recovered is None:
        if (prepared_trial is not None and prepared_trial_wire == prepared.wire
                and source_delivery_satisfied(receipt)):
            capture._working_set_measurement_trial = prepared_trial
        else:
            with trial_measurement(meter) as publication_trial:
                publication_measurement = publication_trial.measure(prepared.wire)
                if (source_first and publication_measurement.method == "calibrated_bytes"
                        and len(prepared.wire) > offline_bytes):
                    publication_measurement = replace(publication_measurement,
                                                      method="verified_byte_bound")
                if (publication_measurement.prompt_tokens != prepared.measurement.prompt_tokens
                        or publication_measurement.tokenizer_identity !=
                           prepared.measurement.tokenizer_identity):
                    raise RequestSealError("working-set measurement changed before publication")
                publication_trial.select(prepared.wire)
            capture._working_set_measurement_trial = publication_trial

    certified_body = json.loads(prepared.wire)
    # Check against the exact candidate after every allocator transform. A
    # producer-coverage context can become complete during preparation; if its
    # validator writes an omission, refit from this candidate's source slots
    # and page authority. A new snapshot of its rendered text would turn a
    # previously authorized task handle into an ordinary user message.
    if _reconcile_coverage_before_certification(certified_body, runtime, capture):
        amended = _coverage_refit_snapshot(prepared.rendered.certificate.snapshot, certified_body, capture)
        capture._working_set_certificate = None
        return _prepare_live(
            capture, runtime, certified_body, dialect=dialect,
            reasoning_mode=reasoning_mode, recovery=recovery,
            detected_context_tokens=detected_context_tokens,
            recover_capacity=recover_capacity, final_check=final_check,
            _fit_output_for_seal=_fit_output_for_seal,
            _context_fit_passes=_context_fit_passes,
            _fitted_snapshot=amended, _fitted_plan=plan, _original_plan=original_plan,
        )
    measured = prepared.measurement
    check_output_fit(prepared, certified_body)
    certificate = prepared.rendered.certificate
    capture._working_set_certificate = certificate
    if chain_recovery and chain_recovered is None:
        capture._request_source_closure_override = closure
        capture._working_set_byte_ceilings = ceilings
        capture._working_set_recovery_exact = prepared.measurement.method == "tokenize"
    capture.request_source_final_delivery = receipt
    bind_inputs(prepared, (body, closure, sources, receipt, witness_binding))
    output = body.get("max_completion_tokens", body.get("max_tokens", output))
    tokenized = measured.method == "tokenize"
    measured_byte_limit = exact_bytes if tokenized else offline_bytes
    byte_limit = certificate.snapshot.byte_cap
    if source_first:
        byte_limit = min(byte_limit, measured_byte_limit)
        reserve_limits = hero_output_reserve_limits(
            snapshot, frame_ceiling=getattr(runtime, "frame_ceiling", None))
        # A recertified snapshot may already carry the larger fitted ceiling.
        # Compare its measured body to the ordinary policy for this request.
        ordinary_prompt_limit = min(prompt_limit, snapshot.prompt_limit)
        if (tokenized and reserve_limits is not None
                and ordinary_prompt_limit < measured.prompt_tokens <= certificate.snapshot.prompt_limit
                and certificate.snapshot.prompt_limit <= reserve_limits["reduced_prompt_limit"]):
            reduced_event = {
                "event_schema": "stateframe-output-reserve-reduced/1",
                "producer": "kernel_working_set_live", "fact_owner": "HOST",
                "request_id": capture.request_id, "step": capture.step,
                "window_tokens": certificate.snapshot.context_limit,
                "expected_prompt_limit": ordinary_prompt_limit,
                "prompt_limit": certificate.snapshot.prompt_limit,
                "prompt_tokens": measured.prompt_tokens,
                "expected_output_tokens": snapshot.expected_output_tokens,
                "minimum_output_tokens": reserve_limits["minimum_output_tokens"],
                "margin_tokens": reserve_limits["margin_tokens"],
                "output_tokens": output, "dispatch": False,
            }
            capture._hero_output_reserve_reduced = {
                "request_id": capture.request_id,
                "window_tokens": certificate.snapshot.context_limit,
                "prompt_tokens": measured.prompt_tokens,
                "expected_prompt_limit": ordinary_prompt_limit,
                "reduced_prompt_limit": certificate.snapshot.prompt_limit,
                "minimum_output_tokens": reserve_limits["minimum_output_tokens"],
                "margin_tokens": reserve_limits["margin_tokens"],
                "output_tokens": output,
            }
            _emit_output_reserve_reduced_once(capture, reduced_event)
    if (source_first and floor_exception is not None and chain_recovered is None
            and certificate.snapshot.prompt_limit == floor_exception[0]
            and measured.prompt_tokens > min(prompt_limit, snapshot.prompt_limit)):
        _emit_ceiling_floor_exceeded_once(capture, {
            "request_id": capture.request_id, "step": capture.step,
            "body_sha256": certificate.body_sha256, "floor_tokens": measured.prompt_tokens,
            "ceiling_tokens": prompt_limit, "context_budget_tokens": floor_exception[0],
            "measurement_method": measured.method, "dispatch": False,
        })
    retry_binds = (limits is not None and (limits.max_prompt_tokens < prompt_limit
                   or limits.max_request_bytes < measured_byte_limit))
    capture.journal.emit("working_set_capacity", request_id=capture.request_id,
        producer="kernel_working_set_live", dispatch=False,
        body_sha256=certificate.body_sha256,
        window_tokens=snapshot.context_limit,
        detected_window_tokens=detected_context_tokens,
        retry_window_tokens=getattr(limits, "provider_limit_tokens", None),
        output_tokens=output,
        **({"expected_output_tokens": snapshot.expected_output_tokens}
           if snapshot.expected_output_tokens is not None else {}),
        margin_tokens=snapshot.output_reserve + snapshot.safety_reserve,
        prompt_tokens=measured.prompt_tokens, prompt_limit=certificate.snapshot.prompt_limit,
        byte_limit=byte_limit,
        measurement_method=measured.method, layout=certificate.layout,
        capacity_retry=limits is not None,
        active_limit=("capacity_retry" if retry_binds else
                      "prompt_tokens" if tokenized else "calibrated_bytes"),
        rejected_limits=sorted(rejected_limits | {limit for trial in prepared.trials
                                                  for limit in trial.violated_limits}))
    if chain_recovered is None:
        capture.journal.emit("working_set_prepared", request_id=capture.request_id,
            body_sha256=certificate.body_sha256, assignment_digest=prepared.assignment_digest,
            proof_passed=True, floor=prepared.floor_bytes, total=prepared.total_bytes,
            cap=prepared.cap, fits_without_degrade=prepared.fits_without_degrade,
            measurement_method=measured.method, dispatch=False, **guard_firing)
    if reasons or omissions:
        capture.journal.emit("working_set_omission", request_id=capture.request_id,
            disposition="degrade", reasons=sorted(set(reasons)), slots=omissions, total=prepared.total_bytes,
            cap=prepared.cap, body_sha256=certificate.body_sha256, dispatch=False)
    for degrade in degradation_receipts(prepared):
        capture.journal.emit("working_set_degrade_receipt", **degrade)
    evidence_drop = closure.get("optional_evidence_drop")
    if evidence_drop:
        capture.journal.emit("working_set_optional_evidence_dropped",
                            request_id=capture.request_id, body_sha256=certificate.body_sha256,
                            **evidence_drop)
    return body, prepared


def degradation_receipts(prepared):
    certificate = prepared.rendered.certificate
    slots = {slot.key: slot for slot in certificate.snapshot.sources}
    for witness in certificate.witnesses:
        if witness.mode != "DEGRADED":
            continue
        slot = slots[witness.slot_id]
        count = dict(certificate.snapshot.degrade_excerpts).get(slot.key, 0)
        excerpt = slot.payload[:count]
        yield {"request_id": certificate.snapshot.request_id, "slot_id": slot.key,
               "path": slot.identity.path, "revision": slot.identity.revision,
               "reason": "byte_cap", "read_arguments": json.loads(witness.recovery_arguments),
               "page_lines": len(excerpt.splitlines()), "page_chars": count,
               "page_bytes": len(excerpt.encode()),
               "floor": prepared.floor_bytes, "total": prepared.total_bytes,
               "cap": prepared.cap, "body_sha256": certificate.body_sha256}


def read_admission_snapshot(runtime, visible_messages, *, byte_cap, deferred_replies=None):
    """Freeze the same renderer inputs as preparation, before fresh capture.

    Owner-visible history is often missing schemas and the typed frame. Prefer
    the last sealed provider envelope in that case. Fresh batch pages are priced
    separately against its exact minimum completion, never raw payload lengths.
    """
    from kernel_cache_layout_candidate import final_layout_mode
    from kernel_stateframe_framefit5 import (
        _REPORT_PANEL,
        _is_volatile_tail_message,
        _report_denominators_enabled,
        _strip_report_denominators_panel,
    )
    from kernel_working_set_shadow import SnapshotFailure, freeze_shadow
    from kernel_working_set_snapshot_compat import snapshot_semantic_messages

    body = getattr(runtime, "_read_admission_provider_body", None)
    capture = getattr(runtime, "_active_capture", None)
    qualified = getattr(capture, "qualified_request", None)
    if qualified is not None:
        body = qualified.body
    elif visible_messages and any(str(m.get("content", "")).startswith("[StateFrame]\n")
                                for m in visible_messages):
        body = {**(body or {}), "messages": list(visible_messages)}
    if not isinstance(body, dict) or not any(
            str(row.get("content", "")).startswith("[StateFrame]\n")
            for row in body.get("messages", ())):
        return None
    body = copy.deepcopy(body)
    if qualified is not None:
        # Qualification already owns the full fixed layout. Re-composition
        # from owner-visible history can discard mandatory menus/facts and
        # manufacture fresh allowance. Decode overlays losslessly before
        # replacing the exchange, while their physical references still bind.
        body["messages"] = snapshot_semantic_messages(body["messages"])
    elif capture is not None and getattr(capture, "owner_presentation", None) is not None:
        from kernel_request_candidate import detached_context, render_candidate
        candidate, context = detached_context(capture, runtime)
        body = render_candidate(candidate, context, body)
    if _report_denominators_enabled():
        tail = body["messages"][-1]
        content = tail.get("content")
        if (isinstance(content, str) and _REPORT_PANEL in content
                and _is_volatile_tail_message(tail)):
            # The next request fits this optional panel after reserving its reads.
            # Decode any retained cache overlay before changing its tail offsets.
            if qualified is None:
                body["messages"] = snapshot_semantic_messages(body["messages"])
                tail = body["messages"][-1]
            tail["content"] = _strip_report_denominators_panel(tail["content"])
    # The next exchange replaces the previous one. Retained capture obligations
    # are independently hydrated by freeze_shadow and cannot disappear here.
    body["messages"] = [m for m in body["messages"] if m.get("role") not in {"assistant", "tool"}]
    batch = getattr(runtime, "native_batch", None)
    pending = list(getattr(batch, "pending", ()))
    inflight = getattr(batch, "inflight", None)
    if isinstance(inflight, dict):
        pending.insert(0, inflight)
    calls = [{"id": call["id"], "type": call.get("type", "function"),
              "function": copy.deepcopy(call["function"])}
             for call in pending if isinstance(call, dict)]
    if calls:
        # Refused reads still occupy protocol bytes. Reserve their cursor replies
        # before spending any fresh allowance; admitted pages replace these rows.
        # Every other pending call reserves its enforceable result bound: an
        # admitted page cannot be dropped once a later shell/check result lands.
        exchange = []
        for call in calls:
            name = call["function"]["name"]
            if deferred_replies is not None and call["id"] in deferred_replies:
                content = deferred_replies[call["id"]]
            elif name == "read":
                content = PENDING_READ_PLACEHOLDER
            else:
                content = pending_result_reserve(call)
                if content is None:
                    raise ReadAdmissionUnbounded(
                        f"read admission cannot bound the pending {name} result")
            # NativeBatch normalizes execution as individual assistant/tool
            # pairs; one grouped assistant would underprice repeated shells.
            exchange.extend([
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "name": name, "content": content}])
        end = len(body["messages"]) - 1
        body["messages"][end:end] = exchange
    certificate = getattr(capture, "_working_set_certificate", None)
    authority = getattr(certificate, "snapshot", None) or getattr(
        runtime, "_read_admission_provider_authority", None)
    plan = getattr(runtime, "_request_source_closure", None)
    admission_plan = _source_plan_with_deferred_omissions(plan)
    snapshot_runtime = runtime
    if admission_plan is not plan:
        snapshot_runtime = copy.copy(runtime)
        snapshot_runtime._request_source_closure = admission_plan
    snapshot = freeze_shadow(body, snapshot_runtime, request_id="read-admission", read_reservation=True,
                             dialect=getattr(authority, "dialect", "llama.cpp"),
                             reasoning_mode=getattr(authority, "reasoning_mode", "on"))
    if snapshot is None or isinstance(snapshot, SnapshotFailure):
        # A known envelope that cannot be frozen is not permission to expose
        # unaccounted bytes. The caller closes this batch under the typed reason
        # rather than treating the previous envelope as a future wire bound.
        raise ReadAdmissionUnavailable(_snapshot_failure_reason(snapshot).value)
    limits = getattr(capture, "_capacity_retry_limits", None)
    ceiling = getattr(runtime, "frame_ceiling", None)
    # Multiple pending calls reserve separate assistant/tool shells, including
    # replies that canonical assembly may later fold out of the newest exchange.
    # The cache projector accepts only that canonical exchange. Price this
    # conservative reservation as plain, a layout final preparation also admits,
    # instead of letting an inapplicable cache projection destroy floor authority.
    layouts = (("plain", "final_cache") if final_layout_mode() == "on" and len(calls) <= 1
               else ("plain",))
    paging = {}
    state = getattr(runtime, "working_set_state", None)
    wall_layout = getattr(state, "paging_layout", None)
    prompt_limit = snapshot.prompt_limit
    if wall_layout is not None:
        # Multi-call reservations use extra protocol rows and may not have a
        # valid cache projection. Their plain floor is still conservative.
        if len(calls) <= 1:
            layouts = (wall_layout,)
        byte_cap = min(byte_cap, getattr(authority, "byte_cap", byte_cap))
        prompt_limit = min(prompt_limit, getattr(authority, "prompt_limit", prompt_limit))
        from kernel_working_set_paging import source_page_carrier, verify_task_carrier
        slots = {slot.key: slot for slot in snapshot.sources}
        pages = []
        for material in getattr(authority, "source_pages", ()):
            slot = slots.get(material.witness.parent_slot_id)
            if slot is not None:
                try:
                    source_page_carrier(snapshot, slot, material)
                except ValueError:
                    continue
                pages.append(material)
        paging = {"paging_active": True, "source_pages": tuple(pages),
                  "page_witnesses": tuple(material.witness for material in pages)}
        if getattr(authority, "task_page", None) is not None:
            task = replace(snapshot, **paging, task_page=authority.task_page)
            try:
                verify_task_carrier(task, json.loads(task.fixed_body))
            except ValueError:
                pass
            else:
                paging["task_page"] = authority.task_page
                if (authority.byte_cap > byte_cap and qualified is not None and certificate is not None
                        and getattr(capture, "_working_set_recovery_exact", False)):
                    # The certified cap already includes the sealed request's hard limits.
                    byte_cap = authority.byte_cap
                    snapshot = replace(snapshot, tokenizer_identity=authority.tokenizer_identity)
    return replace(snapshot,
        byte_cap=min(byte_cap, limits.max_request_bytes) if limits is not None else byte_cap,
        prompt_limit=min(prompt_limit, limits.max_prompt_tokens) if limits is not None
                     else prompt_limit,
        frame_limit=ceiling if type(ceiling) is int and ceiling > 0 else None,
        layouts=layouts, **paging)


@transaction
def read_admission_basis(snapshot, *, runtime=None):
    """Keep one certified envelope for the base quote and all reads in its batch."""
    from kernel_working_set_prepare import compact_menu_snapshot, enable_overcap_degradation

    cost = len(read_admission_floor(snapshot).wire)
    if cost < snapshot.byte_cap:
        return snapshot, cost

    # A source plan can span more than one read. Preparation can defer it
    # with a revision-bound page route. Pending edits, recovery pins and
    # captured reads retain their ordinary admission domains.
    pageable = {slot.key for slot in snapshot.sources
                if slot.state in {"CLOSURE", "PLAN"} and not slot.capture_ids
                and slot.previous_mode is None and not slot.recovery_pin
                and slot.kind != "task_source" and slot.identity.path not in snapshot.protected_paths}
    if pageable:
        pressure = enable_overcap_degradation(snapshot, measured_pressure=True)
        extra = tuple(key for key in pressure.degrade_due_keys
                      if key in pageable and key not in snapshot.degrade_due_keys)
        if extra:
            snapshot = replace(snapshot, degrade_due_keys=(*snapshot.degrade_due_keys, *extra))
            cost = len(read_admission_floor(snapshot).wire)
    if cost >= snapshot.byte_cap:
        compact = compact_menu_snapshot(snapshot)
        if compact is not snapshot:
            compact_cost = len(read_admission_floor(compact).wire)
            if compact_cost < cost:
                snapshot, cost = compact, compact_cost
    if runtime is not None and cost >= snapshot.byte_cap:
        exact = measured_read_basis(runtime, snapshot)
        if exact is not None:
            return exact
    return snapshot, cost


def measured_read_basis(runtime, snapshot, *, retry_proxy=False):
    """Reprice the complete read envelope using its sealed tokenizer and hard limits."""
    from kernel_request_budget import (
        ENDPOINT_MAX_REQUEST_BYTES, FREE_STAGE, HARD_MAX_REQUEST_BYTES, _lean_request_limits,
    )
    from kernel_request_measurement import RequestMeasurement
    from kernel_working_set_exact import collect_byte_ceilings

    if (snapshot.byte_cap != HARD_MAX_REQUEST_BYTES
            or HARD_MAX_REQUEST_BYTES != ENDPOINT_MAX_REQUEST_BYTES):
        return None
    capture = getattr(runtime, "_active_capture", None)
    record = getattr(capture, "qualified_request", None)
    certificate = getattr(capture, "_working_set_certificate", None)
    bound = getattr(record, "measurement", None)
    if record is not None and (
            not isinstance(bound, RequestMeasurement) or bound.method != "tokenize"
            or not bound.tokenizer_identity or bound.request_id != record.request_id
            or bound.body_sha256 != "sha256:" + record.body_digest
            or bound.request_bytes != len(record.wire)
            or (certificate is not None and certificate.body_sha256 != record.body_digest)):
        return None
    prompt_limit = snapshot.prompt_limit
    if bound is not None:
        prompt_limit = min(prompt_limit, bound.max_prompt_tokens)
    if (bound is not None and certificate is not None and certificate.snapshot.guaranteed_floor
            and bound.request_bytes > snapshot.byte_cap):
        maximum = min(certificate.snapshot.byte_cap, bound.max_request_bytes)
        identity = bound.tokenizer_identity
    elif retry_proxy:
        # Before the first native batch there may be no retained certificate.
        # Reopen only the allocator's generated proxy. The active tokenizer
        # must independently prove the new full envelope and every later page.
        body = json.loads(snapshot.fixed_body)
        options = {"source_first": snapshot.source_first,
                   "context_tokens": snapshot.context_limit if snapshot.source_first else None}
        offline, _ = _lean_request_limits(body, FREE_STAGE, **options)
        if (offline != snapshot.byte_cap or (bound is not None and bound.max_request_bytes != offline)
                or (certificate is not None and certificate.snapshot.byte_cap != offline)):
            return None
        maximum, tokens = _lean_request_limits(body, FREE_STAGE, exact_tokenizer=True, **options)
        prompt_limit = min(prompt_limit, tokens)
        if bound is not None:
            identity = bound.tokenizer_identity
        else:
            from kernel_request_budget import _request_token_meter
            try:
                meter = _request_token_meter(runtime, capture)
                identity = meter.tokenizer_identity(body) if meter is not None else None
            except (ValueError, OSError, RuntimeError):
                return None
            if not identity:
                return None
    else:
        return None
    ceilings = collect_byte_ceilings(capture, calibrated=snapshot.byte_cap)
    limit = ceilings.exact_cap(maximum)
    if limit <= snapshot.byte_cap:
        return None
    trial = replace(snapshot, byte_cap=limit, prompt_limit=prompt_limit, tokenizer_identity=identity)
    measure = read_admission_measure(runtime, exact_above=0, tokenizer_identity=identity)
    try:
        floor = read_admission_floor(trial, require_feasible=True, measure=measure)
    except (RequestSealError, OSError, RuntimeError):
        return None
    return (trial, len(floor.wire)) if floor is not None else None


@transaction
def read_admission_floor(snapshot, pages=(), *, require_feasible=False, measure=None,
                         violations_out=None, degradation_sources=None,
                         allow_degradation=False):
    """Price the allocator floor, with optional revision-bound degradation routes.

    ``measure`` is preparation's live meter (see ``live_measure``); without it
    feasibility falls back to the frozen offline ratio. ``violations_out``, when a
    list is given, receives the violated limit names for this floor; the return
    value is unchanged for every caller.
    """
    from kernel_working_set_prepare import (
        MAX_MEASUREMENTS,
        Measurement,
        _minimum_completion,
        _offline_measure,
        _violations,
        compact_menu_snapshot,
        enable_overcap_degradation,
    )
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_render import propose_slots
    from kernel_source_delivery import SourceDelivery

    body = json.loads(snapshot.fixed_body)
    sources = list(snapshot.sources)
    protected = set(snapshot.protected_paths)
    protected_ranges = set(snapshot.protected_ranges)
    revisions = dict(snapshot.current_revisions)
    for slot, call_id in pages:
        carrier = next((row for row in body["messages"]
                        if row.get("role") == "tool" and row.get("tool_call_id") == call_id), None)
        if isinstance(slot, SourceDelivery):
            if carrier is None or snapshot.task_page is None:
                raise ValueError("task continuation lacks a reserved native carrier")
            carrier["content"] = slot.text
            continue
        sources.append(slot)
        identity = slot.identity
        if identity.path not in protected:
            protected_ranges.add((identity.path, identity.first_line, identity.last_line))
        # A proposed page is a positive current-revision observation, including
        # paths absent from the snapshot's original source plan.
        revisions[identity.path] = identity.revision
        if carrier is not None:
            carrier["content"] = slot.page

    trial = replace(snapshot, fixed_body=json.dumps(body).encode(), sources=tuple(sources),
                    protected_ranges=tuple(sorted(protected_ranges)),
                    current_revisions=tuple(sorted(revisions.items())))
    if allow_degradation:
        trial = enable_overcap_degradation(trial, extend_existing=True)
    _, floor = _minimum_completion(trial, tuple(propose_slots(trial)))
    verify_certificate(floor.wire, floor.certificate)
    if allow_degradation and len(floor.wire) > trial.byte_cap:
        compact = compact_menu_snapshot(trial)
        if compact is not trial:
            trial = enable_overcap_degradation(compact, extend_existing=True)
            _, floor = _minimum_completion(trial, tuple(propose_slots(trial)))
            verify_certificate(floor.wire, floor.certificate)

    # This floor is a size quote, never the dispatch candidate. The complete
    # candidate is independently verified by preparation before it can be sent.
    if require_feasible or violations_out is not None:
        if measure is None:
            raw = _offline_measure(trial, floor.wire)
            # Without a live meter, the frozen ratio supplies the byte ceiling
            # for the prompt limit. A live outage already has its own hard cap.
            offline_cap = math.floor(trial.prompt_limit * trial.bytes_per_token)
            trial = replace(trial, byte_cap=min(trial.byte_cap, offline_cap))
        else:
            raw = measure(floor.wire)
        measured = raw if isinstance(raw, Measurement) else Measurement(*raw)
        if not measured.contract_valid:
            violations = ("measurement_contract",)
        else:
            violations = _violations(trial, floor, measured)
        if violations and degradation_sources is not None:
            from itertools import islice
            from kernel_guaranteed_floor import iter_degraded_floors

            proposals = (proposal for proposal in iter_degraded_floors(trial, degradation_sources)
                         if len(proposal.wire) <= trial.byte_cap)
            for proposal in islice(proposals, MAX_MEASUREMENTS):
                verify_certificate(proposal.wire, proposal.certificate)
                proposed_raw = (measure(proposal.wire) if measure is not None
                                else _offline_measure(trial, proposal.wire))
                proposed_measurement = (proposed_raw if isinstance(proposed_raw, Measurement)
                                        else Measurement(*proposed_raw))
                if not proposed_measurement.contract_valid:
                    continue
                if not _violations(trial, proposal, proposed_measurement):
                    return proposal
        if violations_out is not None:
            violations_out.extend(violations)
        if require_feasible and violations:
            return None
    return floor

def read_admission_slot(source, *, path, arguments, ordinal):
    """Create a detached proposal with capture-identical byte/line authority."""
    from kernel_read_receipts import (
        DecodedSpan,
        ReceiptIdentity,
        line_digests_with_numbers,
    )
    from kernel_working_set_snapshot import SourceSlot

    metadata = source.metadata
    effective = metadata["effective_range"]
    lossy = bool(metadata.get("decoded_with_replacement"))
    span = (DecodedSpan(effective["start_column"], effective["end_column"],
                        str(metadata["presentation_version"])) if lossy else None)
    identity = ReceiptIdentity(path, str(metadata["revision"]), effective["start_line"],
        effective["end_line"], None if lossy else metadata.get("byte_start"),
        None if lossy else metadata.get("byte_end"),
        hashlib.sha256(source.content.encode()).hexdigest(), span)
    digests, numbers = line_digests_with_numbers(source.content, identity.first_line)
    key = f"admission-{ordinal}"
    return SourceSlot(key, (key,), identity, source.content, source.text, digests, numbers,
                      json.dumps({**arguments, "path": path}).encode(), ordinal, ordinal, "DUE",
                      payload_start=source.text.encode().find(source.content.encode()))
