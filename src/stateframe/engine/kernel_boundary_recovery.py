"""Bounded, owner-authorized recovery for provider-bound request contracts."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
from collections.abc import Mapping, Sequence


ENV = "STATEFRAME_BOUNDARY_RECOVERY"
# live benchmark run (prior run) recovered 8/8 then died on this cap alone; recovery is already
# limited to one per request, so the run cap is only a runaway guard. Env-tunable, default 64.
RUN_CAP_ENV = "STATEFRAME_BOUNDARY_RECOVERY_RUN_CAP"
DEFAULT_RECOVERIES_PER_RUN = 64


def max_recoveries_per_run() -> int:
    raw = os.environ.get(RUN_CAP_ENV, str(DEFAULT_RECOVERIES_PER_RUN)).strip()
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{RUN_CAP_ENV} must be a positive integer") from error
    if value < 1:
        raise ValueError(f"{RUN_CAP_ENV} must be a positive integer")
    return value


MAX_RECOVERIES_PER_RUN = DEFAULT_RECOVERIES_PER_RUN  # back-compat name; live cap is max_recoveries_per_run()
CAPABILITY_FLOOR = frozenset({
    "read", "grep", "edit", "str_replace", "run_tests", "authored_check",
    "read_check_receipt", "done",
})
_LOCK = threading.RLock()

_SAFE_ERROR_MESSAGES = frozenset({
    # Complete-envelope preparation/allocation failures are fixed host text.
    # Keep source paths and arbitrary exception metadata outside this authority.
    "final FrameFit5 recovery lost its shared frame state",
    "replacement did not publish a qualified request",
    "request preparation has an invalid frame request allocation",
    "replacement deadline must be finite",
    "immutable request preparation has no message list",
    "request preparation frame allocation failed integrity validation",
    "request frame allocation changed during recovery",
    "replacement qualification requires the provider endpoint",
    "cannot persist unverified complete source plan",
    "immutable request preparation body is unavailable",
    "qualified request changed during recovery",
    "captured frame allocation failed integrity validation",
    "final source delivery failed after frame-only wire ordering",
    # Added at earlier run merge: SUBMIT's fixed deferred-source boundary messages (no paths/secrets).
    "final boundary body retained an unrouted deferred-source notice",
    "final boundary menu cannot dispatch deferred source reads",
    "hard host completion violation has no callable current recovery",
    "refused done has no callable run_tests/edit recovery",
    "green readiness lacks a receipt and callable run_tests recovery",
    "verified source delivery omitted its deferred path set",
    "verified source delivery changed the request's deferred path set",
    "final request source delivery is not wire-verified",
    "final request source delivery remained unqualified after bounded recovery",
    "final request surface failed authoritative validation",
    "request pre-wire preparation failed before provider dispatch",
    "wire-truth validation remained blocked without an eligible replacement",
    "bounded wire-truth recovery could not prepare a qualified replacement",
    "replacement preparation did not commit the active capture",
    "final request preparation failed after bounded recovery",
    "final authority changed qualified serialized request",
    "final request wire remained blocked after bounded recovery",
    "request preparation identity changed before send",
    "request preparation binding changed before send",
    "request preparation binding changed during recovery",
    "original source closure changed during recovery",
    "boundary recovery could not render owner evidence pin",
    "replacement requires the original active unsent preparation",
    "replacement owner identity changed",
    "boundary recovery has no frozen owner contract",
    "boundary recovery owner contract identity changed",
    "boundary recovery could not stabilize newest user suffix",
    "replacement input lacks prepared messages/tools",
    "boundary source deferral produced invalid messages",
    "boundary source deferral did not retain its verified paths",
    "boundary source deferral lost its dispatchable read route",
    "boundary capability floor is not a tool list",
    "fresh owner contract removed the read route for deferred sources",
    "wire truth retry did not pass strict qualification",
    "wire truth validation rejected the prepared request",
    "serialized request failed wire string hygiene",
    "transport body differs from qualified serialized request",
    "retry authority changed qualified serialized request",
})
_SAFE_FAILURE_CODES = frozenset({
    "source_deferred_path_set_omitted",
    "source_deferred_path_set_mismatch",
    "source_delivery_unqualified",
    "request_pre_wire_preparation_failed",
    "wire_truth_recovery_unavailable",
    "wire_truth_recovery_failed",
    "wire_truth_recovery_uncommitted",
    "final_request_preparation_failed",
    "final_request_bytes_changed",
    "final_request_surface_unqualified",
    "final_wire_truth_unqualified",
    "final_request_source_unqualified",
    "request_bytes_exceed_max_request_bytes",
    "deferred_source_notice_unverified",
    "deferred_source_path_unselected",
    "workspace_authorization_unverified",
    "final_wire_proof_missing",
    "final_wire_proof_incomplete",
    "delivery_proof_bytes",
    "delivery_proof_handle",
    "delivery_range_invalid",
    "final_message_location_unavailable",
    "source_explicit_absence",
    "source_revision_mismatch",
    "source_projection_bytes_mismatch",
    "source_bytes_unavailable",
    "source_window_bytes_mismatch",
    "source_body_blank",
    "candidate_proof_unqualified",
    "request_receipt_reentry",
    "replacement_capture_reentry",
    "current_body_digest_mismatch",
    "transport_body_wire_mismatch",
    "request_contract_violation",
    "request_boundary_contract_violation",
    "boundary_recovery_failed",
    "boundary_recovery_suffix_unstable",
    "boundary_unrecoverable",
    "wire_string_hygiene_violation",
    "retry_authority_wire_mismatch",
    "unclassified_failure",
    "RequestPreparationContractError",
    "RequestActionContractError",
    "ProviderBoundaryContractError",
    "WireTruthBlocked",
    "BoundaryRecoveryMenuConflict",
    "greenlock_menu_excludes_required_read",
    "owner_menu_excludes_required_read",
    "dropped_source_claim_still_visible",
})
_SAFE_ERROR_CLASSES = frozenset({
    "RequestPreparationContractError",
    "RequestActionContractError",
    "ProviderBoundaryContractError",
    "RuntimeError",
    "WireTruthBlocked",
    "BoundaryRecoveryMenuConflict",
    "BoundaryRecoveryStop",
    "BoundaryRecoverySuffixReplanExhausted",
})
_BEARER_SECRET = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]+")
_KEY_SECRET = re.compile(r"(?i)\b(sk-[A-Za-z0-9_-]{12,})\b")
_URL_CREDENTIALS = re.compile(r"(https?://)[^/@\s]+@")
_SAFE_OBLIGATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")


def _safe_failure_code(value: object) -> str:
    candidate = value.get("kind", value.get("code", "")) if isinstance(value, Mapping) else value
    if not isinstance(candidate, str):
        return "unclassified_failure"
    candidate = candidate.strip().split(":", 1)[0]
    return candidate if candidate in _SAFE_FAILURE_CODES else "unclassified_failure"


def safe_failure_codes(values: object, *, fallback: object = ()) -> list[str]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)) or not values:
        values = fallback
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        values = ()
    safe = list(dict.fromkeys(_safe_failure_code(item) for item in values[:16]))
    return safe or ["unclassified_failure"]


def safe_proof_failure_kinds(value: object) -> list[str]:
    if isinstance(value, Mapping):
        value = value.get("proof_failures", ())
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    kinds = []
    for item in value[:32]:
        kind = _safe_failure_code(item)
        if kind != "unclassified_failure" and kind not in kinds:
            kinds.append(kind)
    return kinds


def safe_obligation_ids(value: object, *, limit: int = 16) -> list[str]:
    """Keep bounded opaque IDs while excluding paths and free-form source text."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    bounded = max(0, min(int(limit), 32))
    result: list[str] = []
    for item in value[:bounded]:
        if not isinstance(item, str):
            continue
        candidate = item.strip()
        if candidate and _SAFE_OBLIGATION_ID.fullmatch(candidate) and candidate not in result:
            result.append(candidate)
    return result


def safe_error_class(error: BaseException) -> str:
    error_class = type(error).__name__
    return error_class if error_class in _SAFE_ERROR_CLASSES else "ContractError"


def safe_error_detail(error: BaseException) -> str:
    message = " ".join(str(error).split())
    if message in _SAFE_ERROR_MESSAGES:
        return message[:320]
    error_class = safe_error_class(error)
    return f"{error_class} (message redacted)"


class BoundaryRecoveryStop(RuntimeError):
    """A request contract could not be recovered; the worker must stop normally."""

    boundary_recovery_stop = True
    stop_code = "boundary_recovery_failed"

    def __init__(self, detail: str = "request boundary recovery was unavailable", *,
                 configuration_error: bool = False,
                 recovery_attempted: bool = False) -> None:
        super().__init__(detail)
        self.boundary_configuration_error = bool(configuration_error)
        self.boundary_recovery_attempted = bool(recovery_attempted)
        if self.boundary_configuration_error and self.boundary_recovery_attempted:
            self.stop_code = "boundary_unrecoverable"


class BoundaryRecoverySuffixReplanExhausted(BoundaryRecoveryStop):
    """A fresh recovery frame kept changing its newest user suffix."""

    stop_code = "boundary_recovery_suffix_unstable"

    def __init__(self, *, replans: int) -> None:
        super().__init__("boundary recovery could not stabilize newest user suffix")
        self.stop_code = type(self).stop_code
        self.replan_count = replans


class BoundaryRecoveryAttemptFailed(RuntimeError):
    """A live request failed after its single fail-open boundary recovery."""

    harness_contract = True
    outcome = "HARNESS_CONTRACT"
    failure_origin = "harness"


def boundary_error_fields(error: BaseException) -> dict[str, object]:
    """Return the concrete, bounded cause behind a boundary stop."""
    detail = " ".join(str(error).split())
    detail = _BEARER_SECRET.sub(r"\1[redacted]", detail)
    detail = _KEY_SECRET.sub("[redacted]", detail)
    detail = _URL_CREDENTIALS.sub(r"\1[redacted]@", detail)
    fields: dict[str, object] = {
        "error_class": type(error).__name__[:80],
        "error_detail": detail[:600] or type(error).__name__,
        "boundary_stop_code": str(getattr(error, "boundary_recovery_stop_code", None)
                                   or getattr(error, "stop_code", "boundary_recovery_failed"))[:120],
        "configuration_error": bool(getattr(error, "boundary_configuration_error", False)),
        "recovery_attempted": bool(getattr(error, "boundary_recovery_attempted", False)),
    }
    underlying = getattr(error, "boundary_recovery_stop_error", None)
    if isinstance(underlying, BaseException) and underlying is not error:
        underlying_detail = " ".join(str(underlying).split())
        underlying_detail = _BEARER_SECRET.sub(r"\1[redacted]", underlying_detail)
        underlying_detail = _KEY_SECRET.sub("[redacted]", underlying_detail)
        underlying_detail = _URL_CREDENTIALS.sub(r"\1[redacted]@", underlying_detail)
        fields.update({
            "recovery_stop_class": type(underlying).__name__[:80],
            "recovery_stop_detail": underlying_detail[:600] or type(underlying).__name__,
        })
    recovery_failure = getattr(error, "boundary_recovery_failure_error", None)
    if isinstance(recovery_failure, BaseException) and recovery_failure is not error:
        recovery_detail = " ".join(str(recovery_failure).split())
        recovery_detail = _BEARER_SECRET.sub(r"\1[redacted]", recovery_detail)
        recovery_detail = _KEY_SECRET.sub("[redacted]", recovery_detail)
        recovery_detail = _URL_CREDENTIALS.sub(r"\1[redacted]@", recovery_detail)
        fields.update({
            "recovery_error_class": type(recovery_failure).__name__[:80],
            "recovery_error_detail": recovery_detail[:600] or type(recovery_failure).__name__,
        })
    cause = error.__cause__
    if isinstance(cause, BaseException) and cause is not underlying:
        cause_detail = " ".join(str(cause).split())
        cause_detail = _BEARER_SECRET.sub(r"\1[redacted]", cause_detail)
        cause_detail = _KEY_SECRET.sub("[redacted]", cause_detail)
        cause_detail = _URL_CREDENTIALS.sub(r"\1[redacted]@", cause_detail)
        fields.update({
            "cause_class": type(cause).__name__[:80],
            "cause_detail": cause_detail[:600] or type(cause).__name__,
        })
    return fields


def journal_boundary_failure(journal: object, error: BaseException, *,
                             request_id: str | None, step: int | None,
                             phase: str, submitted: bool,
                             response_received: bool = False) -> object:
    """Persist a typed boundary failure before control reaches recovery or terminal handling."""
    if getattr(error, "boundary_failure_journaled", False):
        return None
    fields = boundary_error_fields(error)
    failure_origin = getattr(error, "failure_origin", None)
    if failure_origin not in {"harness", "provider"}:
        failure_origin = "harness"
    outcome = getattr(error, "outcome", None)
    if not isinstance(outcome, str) or not outcome:
        outcome = "HARNESS_CONTRACT"
    record = journal.emit(
        "boundary_failure", producer="kernel_boundary_recovery",
        event_schema="stateframe-boundary-failure/1",
        request_id=request_id, step=step, phase=str(phase)[:80],
        submitted=bool(submitted), response_received=bool(response_received),
        outcome=outcome[:80], failure_origin=failure_origin,
        dispatch=False, **fields,
    )
    try:
        setattr(error, "boundary_failure_journaled", True)
    except (AttributeError, TypeError):
        pass
    return record


class BoundaryRecoveryMenuConflict(RuntimeError):
    """The active request menu cannot safely carry a required read deferral."""

    harness_contract = True
    outcome = "HARNESS_CONTRACT"
    failure_origin = "harness"
    boundary_recovery_stop = True
    boundary_configuration_error = True
    boundary_recovery_attempted = False
    stop_code = "boundary_recovery_failed"

    def __init__(self, detail: str, *, code: str) -> None:
        super().__init__(detail)
        self.code = code
        self.stop_code = code


def enabled() -> bool:
    value = os.environ.get(ENV, "on").strip().lower()
    if value not in {"on", "off"}:
        raise ValueError(f"{ENV} must be on or off")
    return value == "on"


def _state(journal: object) -> dict[str, object]:
    current = getattr(journal, "_stateframe_boundary_recovery", None)
    if current is not None:
        if (isinstance(current, dict)
                and isinstance(current.get("request_ids"), set)
                and type(current.get("count")) is int):
            current.setdefault("suffix_replans", {})
            return current
        return {}
    current = {"count": 0, "request_ids": set(), "suffix_replans": {}}
    try:
        setattr(journal, "_stateframe_boundary_recovery", current)
    except (AttributeError, TypeError):
        # Journal implementations used by the runtime are mutable. An immutable
        # journal cannot safely provide the run-wide cap, so fail closed below.
        return {}
    return current


def replan_changed_newest_user_suffix(
        capture: object, messages: Sequence[Mapping[str, object]], *,
        exchange_start: int, task_index: int,
) -> bool:
    """Refresh a recovery allocation's changed suffix and bound its replans.

    The final-wire floor fit may rewrite the tail after a fresh recovery frame
    captured its original suffix. Rebind only the current recovery allocation;
    ordinary sends retain the strict source-revision replan behavior.
    """
    context = getattr(capture, "_boundary_recovery_refit", None)
    if not isinstance(context, Mapping):
        runtime = getattr(capture, "completion_owner_runtime", None)
        context = getattr(runtime, "_boundary_live_recovery_frame_pending", None)
    if not isinstance(context, Mapping):
        return False

    failed_request_id = context.get("failed_request_id")
    attempt_id = context.get("attempt_id")
    key = failed_request_id if isinstance(failed_request_id, str) else attempt_id
    journal = getattr(capture, "journal", None)
    state = _state(journal) if journal is not None else {}
    counts = state.get("suffix_replans")
    if not isinstance(key, str) or not isinstance(counts, dict):
        raise BoundaryRecoverySuffixReplanExhausted(replans=0)

    reason = "newest_user_suffix_changed_during_allocation"
    captured_suffix_count = len(getattr(capture, "_framefit5_newest_user_suffix", ()))
    with _LOCK:
        completed = counts.get(key, 0)
        if type(completed) is not int or completed < 0:
            raise BoundaryRecoverySuffixReplanExhausted(replans=0)
        next_count = completed + 1
        if next_count > 2:
            journal.emit(
                "boundary_recovery_replanned", producer="kernel_boundary_recovery",
                request_id=getattr(capture, "request_id", None),
                failed_request_id=failed_request_id, attempt_id=attempt_id,
                step=getattr(capture, "step", None), reason=reason,
                replan_count=next_count, suffix_message_count=captured_suffix_count,
                outcome="exhausted", dispatch=False,
            )
            raise BoundaryRecoverySuffixReplanExhausted(replans=completed)

        from kernel_stateframe_framefit5 import _task_and_latest_turn

        try:
            from kernel_stable_wire_ownership import request_frame_index

            frame_index = request_frame_index(
                list(messages), exchange_start=exchange_start, newest_count=0,
            )
            task_message = messages[task_index]
            _task, current_suffix, _current_task_index, _last_action_index = (
                _task_and_latest_turn((
                    task_message, *messages[frame_index + 1:exchange_start],
                ))
            )
            from kernel_stateframe_framefit5 import _wire_messages

            current_suffix = _wire_messages(current_suffix)
        except (TypeError, ValueError, RuntimeError):
            raise BoundaryRecoverySuffixReplanExhausted(replans=completed) from None
        snapshot = [copy.deepcopy(dict(message)) for message in current_suffix]
        start = exchange_start - len(snapshot)
        capture._framefit5_newest_user_suffix = copy.deepcopy(snapshot)
        try:
            from kernel_measurement import ACTIVE_REQUEST

            active_capture = ACTIVE_REQUEST.get()
        except (ImportError, LookupError):
            active_capture = None
        if (active_capture is not None and active_capture is not capture
                and getattr(active_capture, "request_id", None)
                == getattr(capture, "request_id", None)
                and isinstance(getattr(active_capture, "_boundary_recovery_refit", None), Mapping)):
            active_capture._framefit5_newest_user_suffix = copy.deepcopy(snapshot)
        counts[key] = next_count

    journal.emit(
        "boundary_recovery_replanned", producer="kernel_boundary_recovery",
        request_id=getattr(capture, "request_id", None),
        failed_request_id=failed_request_id, attempt_id=attempt_id,
        step=getattr(capture, "step", None), reason=reason,
        replan_count=next_count, suffix_message_count=len(snapshot),
        suffix_start=start, exchange_start=exchange_start, task_index=task_index,
        outcome="replanned", dispatch=False,
    )
    return True


def reserve(journal: object, request_id: str) -> tuple[bool, str]:
    """Atomically claim at most one recovery per request and max_recoveries_per_run() per run."""
    with _LOCK:
        state = _state(journal)
        request_ids = state.get("request_ids")
        count = state.get("count")
        if not isinstance(request_ids, set) or type(count) is not int:
            return False, "recovery_cap_state_unavailable"
        if request_id in request_ids:
            return False, "request_recovery_already_used"
        if count >= max_recoveries_per_run():
            return False, "run_recovery_limit_reached"
        request_ids.add(request_id)
        state["count"] = count + 1
        return True, "reserved"


def refresh_recovery_allocation_binding(
        runtime: object, allocation: object,
) -> bool:
    """Bind a freshly captured allocation to the one frame authorized by recovery.

    Normal allocation validation remains strict. Boundary recovery is the only
    path allowed to replace a missing or stale active binding, and only when
    the allocation belongs to the newly prepared request itself.
    """
    from kernel_frame_request_allocation import FrameRequestAllocation

    active_capture = getattr(runtime, "_active_capture", None)
    if not isinstance(allocation, FrameRequestAllocation):
        return False
    request_id = getattr(active_capture, "request_id", None)
    if (not isinstance(request_id, str) or request_id != getattr(
            runtime, "current_request_id", None)):
        return False
    context = getattr(active_capture, "_boundary_recovery_refit", None)
    if not isinstance(context, Mapping):
        context = getattr(runtime, "_boundary_live_recovery_frame_pending", None)
    if not isinstance(context, Mapping):
        return False
    try:
        allocation.validate()
        identity = allocation.identity
    except (AttributeError, TypeError, ValueError):
        return False
    if not isinstance(identity, Mapping) or identity.get("request_lineage") != request_id:
        return False
    active_capture.frame_request_allocation = allocation
    return True


def boundary_recovery_refit_fields(
        capture: object, *, expected_prompt_limit: int | None = None,
) -> tuple[dict[str, object], str]:
    """Read the final frozen request's prompt/output fit for recovery journaling."""
    qualified = getattr(capture, "qualified_request", None)
    measurement = getattr(qualified, "measurement", None)
    body = None
    try:
        body = qualified.body if qualified is not None else None
    except (AttributeError, TypeError, ValueError):
        body = None
    if not isinstance(body, Mapping):
        body = {}
    if measurement is None:
        measurement = getattr(capture, "_request_measurement", None)
    allocation = getattr(qualified, "allocation", None)
    try:
        allocation.validate()
        allocation_identity = allocation.identity
        allocation_request_lineage = allocation_identity.get("request_lineage")
        allocation_binding_fresh = (
            getattr(capture, "frame_request_allocation", None) is allocation
            and allocation_request_lineage == getattr(capture, "request_id", None)
        )
    except (AttributeError, TypeError, ValueError):
        allocation_request_lineage = None
        allocation_binding_fresh = False
    output = next((body.get(key) for key in (
        "max_completion_tokens", "max_tokens", "n_predict",
    ) if key in body), None)
    prompt_tokens = getattr(measurement, "prompt_tokens", None)
    prompt_limit = getattr(measurement, "max_prompt_tokens", None)
    try:
        from kernel_request_seal import context_window_and_margin

        n_ctx, margin = context_window_and_margin(capture)
    except (ImportError, AttributeError, TypeError, ValueError):
        n_ctx, margin = None, None
    marker = getattr(capture, "_hero_output_reserve_reduced", None)
    reduced_prompt_limit = (marker.get("reduced_prompt_limit")
                            if isinstance(marker, Mapping) else None)
    effective_expected_limit = expected_prompt_limit
    if type(effective_expected_limit) is not int and type(reduced_prompt_limit) is int:
        effective_expected_limit = reduced_prompt_limit
    fits = (
        type(prompt_tokens) is int and prompt_tokens >= 0
        and type(output) is int and output > 0
        and type(prompt_limit) is int and prompt_limit > 0
        and prompt_tokens <= prompt_limit
        and (type(effective_expected_limit) is not int
             or prompt_limit == effective_expected_limit)
        and type(n_ctx) is int and n_ctx > 0
        and type(margin) is int and margin >= 0
        and allocation_binding_fresh
        and prompt_tokens + output + margin <= n_ctx
    )
    fields: dict[str, object] = {
        "prompt_tokens": prompt_tokens if type(prompt_tokens) is int else None,
        "max_tokens": output if type(output) is int else None,
        "prompt_limit": prompt_limit if type(prompt_limit) is int else None,
        "reduced_prompt_limit": (effective_expected_limit
                                 if type(effective_expected_limit) is int else None),
        "n_ctx": n_ctx if type(n_ctx) is int else None,
        "margin": margin if type(margin) is int else None,
        "allocation_request_lineage": (
            allocation_request_lineage
            if isinstance(allocation_request_lineage, str) else None),
        "allocation_binding_fresh": allocation_binding_fresh,
    }
    return fields, "fit" if fits else "fit_failed"


def journal_boundary_recovery_refit(
        journal: object, capture: object, recovery: object,
) -> dict[str, object]:
    """Journal one typed record for the single fresh-frame recovery fit."""
    if isinstance(recovery, dict) and recovery.get("refit_journaled") is True:
        return {"outcome": recovery.get("refit_outcome")}
    context = getattr(capture, "_boundary_recovery_refit", None)
    expected = context.get("reduced_prompt_limit") if isinstance(context, Mapping) else None
    fields, outcome = boundary_recovery_refit_fields(
        capture, expected_prompt_limit=(expected if type(expected) is int else None),
    )
    request_id = getattr(capture, "request_id", None)
    failed_request_id = (recovery.get("request_id")
                         if isinstance(recovery, Mapping) else None)
    context_attempt_id = context.get("attempt_id") if isinstance(context, Mapping) else None
    attempt_id = context_attempt_id if isinstance(context_attempt_id, str) else request_id
    response_event_id = getattr(capture, "response_event_id", None)
    response_received = isinstance(response_event_id, str) and bool(response_event_id)
    transport_attempt_id = getattr(capture, "transport_attempt_id", None)
    submitted = bool(getattr(capture, "_transport_submission_started", False))
    if not submitted and isinstance(request_id, str):
        request_records = getattr(journal, "request_records", None)
        if callable(request_records):
            try:
                records = request_records(request_id)
            except (OSError, TypeError, ValueError):
                records = ()
            submitted_records = [row for row in records
                                 if isinstance(row, Mapping)
                                 and row.get("kind") == "request_submitted"]
            submitted = bool(submitted_records)
            if transport_attempt_id is None and submitted_records:
                candidate = submitted_records[-1].get("event_id")
                if isinstance(candidate, str):
                    transport_attempt_id = candidate
    dispatch_outcome = (
        "response_received" if response_received else
        "submitted_without_response" if submitted else "not_submitted"
    )
    event = journal.emit(
        "boundary_recovery_refit",
        event_schema="stateframe-boundary-recovery-refit/1",
        producer="kernel_boundary_recovery",
        request_id=request_id,
        failed_request_id=failed_request_id,
        attempt_id=attempt_id,
        transport_attempt_id=(transport_attempt_id
                              if isinstance(transport_attempt_id, str) else None),
        dispatch_outcome=dispatch_outcome,
        step=getattr(capture, "step", None),
        outcome=outcome,
        dispatch=False,
        **fields,
    )
    if isinstance(recovery, dict):
        recovery["refit_journaled"] = True
        recovery["refit_outcome"] = outcome
    return event


def digest_bytes(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def error_fields(error: BaseException, *, phase: str) -> dict[str, object]:
    failures = getattr(error, "failures", getattr(error, "failed", ()))
    failure_codes = safe_failure_codes(failures, fallback=(type(error).__name__,))
    code = safe_failure_codes((
        getattr(error, "stop_code", getattr(error, "code", "request_contract_violation")),
    ))[0]
    detail = safe_error_detail(error)
    proof_kinds = safe_proof_failure_kinds(
        getattr(error, "proof_failures", getattr(error, "proof_failure_kinds", ())),
    )
    return {
        "phase": str(phase)[:80],
        "invariant": detail,
        "error_detail": detail,
        "error_class": safe_error_class(error),
        "code": code,
        "failures": failure_codes,
        "proof_failure_kinds": proof_kinds,
    }


def _frozen_greenlock_menu(runtime: object) -> tuple[list[dict[str, object]], list[str]]:
    frozen = getattr(runtime, "_greenlock_frozen_menu", None)
    if not isinstance(frozen, Mapping):
        raise BoundaryRecoveryMenuConflict(
            "active Greenlock authority has no frozen admitted request menu",
            code="greenlock_frozen_menu_unavailable",
        )
    tools = frozen.get("tools")
    allow_set = frozen.get("allow_set")
    if (frozen.get("schema") != "stateframe-greenlock-final-menu/1"
            or not isinstance(tools, list) or not isinstance(allow_set, list)
            or any(not isinstance(name, str) or not name for name in allow_set)
            or len(allow_set) != len(set(allow_set))):
        raise BoundaryRecoveryMenuConflict(
            "active Greenlock frozen request menu is malformed",
            code="greenlock_frozen_menu_malformed",
        )
    from kernel_completion_owner import _tool_name

    names: list[str] = []
    for tool in tools:
        if not isinstance(tool, Mapping) or not _tool_name(tool):
            raise BoundaryRecoveryMenuConflict(
                "active Greenlock frozen request menu contains a malformed tool schema",
                code="greenlock_frozen_menu_malformed",
            )
        names.append(_tool_name(tool))
    if names != allow_set or len(names) != len(set(names)):
        raise BoundaryRecoveryMenuConflict(
            "active Greenlock frozen allow-set does not match its admitted tool schemas",
            code="greenlock_frozen_menu_schema_mismatch",
        )
    payload = {
        "schema": frozen["schema"],
        "allow_set": allow_set,
        "tools": tools,
    }
    try:
        encoded = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise BoundaryRecoveryMenuConflict(
            "active Greenlock frozen request menu is not serializable",
            code="greenlock_frozen_menu_malformed",
        ) from error
    expected_digest = "sha256:" + hashlib.sha256(encoded).hexdigest()
    if frozen.get("digest") != expected_digest:
        raise BoundaryRecoveryMenuConflict(
            "active Greenlock frozen request menu failed its digest check",
            code="greenlock_frozen_menu_digest_mismatch",
        )
    return copy.deepcopy([dict(tool) for tool in tools]), names


def recovery_request_menu(
        runtime: object, *, require_read: bool = False,
) -> tuple[list[dict[str, object]], str]:
    """Select the exact active menu authority used by request wire validation."""
    from kernel_greenlock_menu_authority import applies

    if applies(getattr(runtime, "green_lock", None)):
        tools, names = _frozen_greenlock_menu(runtime)
        if require_read and "read" not in names:
            raise BoundaryRecoveryMenuConflict(
                "Greenlock frozen menu excludes the read route required by deferred sources",
                code="greenlock_menu_excludes_required_read",
            )
        return tools, "greenlock_frozen_menu"
    try:
        return recovery_capability_floor(runtime, require_read=require_read), "owner_capability_floor"
    except ValueError as error:
        if require_read:
            raise BoundaryRecoveryMenuConflict(
                "owner recovery menu excludes the read route required by deferred sources",
                code="owner_menu_excludes_required_read",
            ) from error
        raise


def recovery_capability_floor(runtime: object, *, require_read: bool = False) -> list[dict[str, object]]:
    """Return registered, currently dispatchable schemas in the recovery floor."""
    from kernel_completion_owner import _action_dispatch_admissible, _tool_name

    full = getattr(runtime, "_completion_owner_full_tools", ())
    if not isinstance(full, Sequence) or isinstance(full, (str, bytes, bytearray)):
        raise ValueError("owner registered tool surface is unavailable")
    floor: list[dict[str, object]] = []
    seen: set[str] = set()
    for tool in full:
        if not isinstance(tool, Mapping):
            continue
        name = _tool_name(tool)
        if name not in CAPABILITY_FLOOR or name in seen:
            continue
        if not _action_dispatch_admissible(runtime, name, {}):
            continue
        floor.append(copy.deepcopy(dict(tool)))
        seen.add(name)
    if not floor:
        raise ValueError("owner capability floor has no dispatchable tools")
    if require_read and "read" not in seen:
        raise ValueError("deferred source recovery requires a dispatchable read tool")
    return floor
