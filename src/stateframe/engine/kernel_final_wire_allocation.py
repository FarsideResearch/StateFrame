"""The common complete-envelope builder and atomic request seal."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from typing import TypeVar

import kernel_frame_routes as _frame_routes

from kernel_request_seal import QualifiedRequest, OwnerPresentation, RequestSealError, log_seal_violation, freeze

_BuildResult = TypeVar("_BuildResult")


class _CarryNormalPressure(Exception):
    """A normal fit that sends fine dropped carried text: shed a whole block and refit.

    Carried text is optional. Losing it must never turn a sendable normal request
    into a guaranteed-floor attempt that can block the run.
    """


def _accounting_capacity_response(allocated, tools_changed: bool) -> str | None:
    """Why a certified build that carries the requirement block gave something up, if it did."""
    if tools_changed:
        return "tool_surface_compacted"
    if allocated is None:
        return None
    if getattr(allocated, "fits_without_degrade", True) is not True:
        return "sources_degraded"
    snapshot = allocated.rendered.certificate.snapshot
    for name in ("omission_notice", "guaranteed_floor", "omitted_wire_facts"):
        if getattr(snapshot, name, None):
            return name
    return None


class _CarryFloorPressure(Exception):
    """Retry the guaranteed floor with one fewer optional carrier block."""


class _CarryFloorJournal:
    """Defer a proven capacity stop while the draft still has optional carry."""

    def __init__(self, journal):
        self._journal = journal

    def __getattr__(self, name):
        return getattr(self._journal, name)

    def emit(self, kind, **fields):
        if kind == "working_set_blocked":
            suspension = fields["suspension"]
            reason = suspension.get("preparation_reason", suspension.get("reason_code"))
            if suspension.get("proof") is not None and reason in {
                    "FLOOR_INFEASIBLE", "MANDATORY_ENVELOPE_OVER_CAP"}:
                raise _CarryFloorPressure
        return self._journal.emit(kind, **fields)


def _final_cache_message_label(message):
    from kernel_cache_layout_view import FINAL_LAYOUT_NAME

    content = str(message.get("content") or "")
    if message.get("name") == FINAL_LAYOUT_NAME:
        return "final_authority"
    if content.startswith("[StateFrame]\n"):
        return "state"
    if content.startswith("Task:"):
        return "task"
    if content.startswith(("[Current source:", "[Working source:", "[Retained source:",
                           "[Observed source:", "[read page]", "[read reuse]", "CURRENT_SOURCE ")):
        return "source"
    if message.get("role") == "user":
        return "host"
    return str(message.get("role"))


def publishes_runtime_token_meter(candidate) -> bool:
    """Whether sealing copies the context meter back onto the runtime.

    A routed request's meter lives on its capture only (kernel_request_budget._request_token_meter):
    publishing it would hand the next request this route's tokenizer, and the routed context has none.
    """
    return not (_frame_routes.ROUTES_ACTIVE and getattr(candidate, "frame_route", None) is not None)


def routed_tokenize_endpoint(capture) -> str | None:
    """The tokenizer a routed capture was bound to at preparation (its route's tokenizer or endpoint).

    Sealing must keep it: the chat endpoint differs whenever the route names its own tokenizer.
    """
    if not (_frame_routes.ROUTES_ACTIVE and getattr(capture, "frame_route", None) is not None):
        return None
    bound = getattr(capture, "_tokenize_endpoint", None)
    return bound if isinstance(bound, str) and bound else None


def _prepare_qualified_hook_body(context, body, request_id):
    """Preserve typed classification until the qualified wire is ready to seal."""
    wiring = getattr(context, "_hook_wiring", None)
    if wiring is None:
        return body
    from kernel_measurement import _without_private_message_keys

    wire_body = _without_private_message_keys(body)
    wiring.admit_panel(body, json.dumps(wire_body).encode(), request_id)
    return wire_body


def _stable_wire_record_for_publication(candidate, body):
    """Publish trim authority only for the stable layout that survived qualification."""
    value = getattr(candidate, "_stable_wire_reserves_record", None)
    if value is None:
        return None
    from kernel_stable_wire import recorded_window_layout
    from kernel_stable_wire_record import validate_reserves_record
    from kernel_request_seal import RequestSealError

    layout = recorded_window_layout(body.get("messages"))
    if layout is None:  # a later recovery discarded the optional stable projection
        return None
    record = validate_reserves_record(value)
    if record["epoch"] != layout[1]:
        log_seal_violation("stable wire trim epoch changed before publication",
                           f"trim record epoch {record['epoch']}, qualified layout epoch {layout[1]}")
        raise RequestSealError("stable wire trim epoch changed before publication")
    return record


def allocation_keywords(candidate):
    """Candidate inputs that capture_candidate takes; the witness binding is for the final check only."""
    return {name: value for name, value in candidate._frame_candidate_inputs.items()
            if name != "source_delivery_witness_binding"}


def _build_with_capacity_replan(build: Callable[[], _BuildResult]) -> _BuildResult:
    """Rebuild once when live capacity changes during qualification.

    The first candidate is rejected before dispatch by the request seal. A
    fresh build re-reads the current capacity owner and binds a new allocation;
    all other replan reasons remain fail-closed.
    """
    from kernel_frame_optional_allocation import FrameAllocationReplanNeeded

    try:
        return build()
    except FrameAllocationReplanNeeded as error:
        if str(error) != "allocation capacity authority changed":
            raise
    return build()


def _allow_calibrated_prompt_overage(receipt, capture):
    """Keep a calibrated estimate overage advisory after final trimming/refitting."""
    failures = receipt.get("final_validation_failures")
    if (receipt.get("measure_method") != "calibrated_bytes"
            or not isinstance(failures, list)
            or "request_tokens_exceed_max_prompt_tokens" not in failures):
        return receipt
    measurement = receipt.get("measurement")
    measured_tokens = measurement.get("prompt_tokens") if isinstance(measurement, Mapping) else None
    token_limit = receipt.get("max_prompt_tokens")
    if (type(measured_tokens) is not int or type(token_limit) is not int
            or measured_tokens <= token_limit):
        return receipt
    rejection_method = receipt.get("fallback_rejection_method")
    rejection_bound = receipt.get("fallback_rejection_bound")
    if (rejection_method in {"tokenize", "verified_byte_bound"}
            and type(rejection_bound) is int and rejection_bound > token_limit):
        return receipt
    receipt["estimated_prompt_overage"] = {
        "prompt_tokens": measured_tokens, "max_prompt_tokens": token_limit,
        "measure_method": "calibrated_bytes",
    }
    receipt["final_validation_failures"] = [
        failure for failure in failures
        if failure != "request_tokens_exceed_max_prompt_tokens"
    ]
    receipt["status"] = "HOST_BLOCKED" if receipt["final_validation_failures"] else "READY"
    capture.request_budget_final_wire = receipt
    journal = getattr(capture, "journal", None)
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit("estimated_prompt_overage_advisory",
             producer="kernel_final_wire_allocation",
             request_id=getattr(capture, "request_id", None),
             prompt_tokens=measured_tokens, max_prompt_tokens=token_limit,
             dispatch=False)
    return receipt


def _recover_post_fit_growth(candidate, context, body, fitted_body, fitted_counter,
                             fitted_inputs, fitted_delivery, *, meter, endpoint, key):
    """Fit the final transport body before its budget proof can reject growth."""
    from kernel_context import token_estimate
    from kernel_context_capacity import enforce_context_capacity
    from kernel_frame_allocation_capture import (
        FrameFit5ImpossibleMinimum, carry_final_request_tokens,
        final_request_tokens, finalize_frame_candidate,
    )
    from kernel_working_set_live import (
        hero_frame_ceiling_for_capture, hero_output_reserve_limits,
        hero_send_prompt_limit,
    )
    from kernel_cache_layout_candidate import (
        replay_stable_wire_decision, replay_stable_wire_windows,
    )
    from kernel_stable_wire import recorded_window_layout, replay_mismatch

    replay_mismatched = False
    if replay_stable_wire_decision() == "applied":
        projected_layout = recorded_window_layout(body.get("messages"))
        if projected_layout is not None:
            recorded_layout = replay_stable_wire_windows()
            if recorded_layout is not None:
                if projected_layout == recorded_layout:
                    # The renderer already proved these recorded windows and epoch.
                    # Today's meter cannot revoke that admission. Carry its fitted
                    # counter onto the rebuilt body for the later frozen proof;
                    # transport still compares the entire request byte for byte.
                    carry_final_request_tokens(body, candidate, fitted_counter.tokens)
                    return body, False
                replay_mismatch(candidate, body, reason="qualification_layout_mismatch")
                replay_mismatched = True

    bounded = os.environ.get("STATEFRAME_TURN_BOUNDED_QUALIFICATION") == "on"

    def prompt_ceiling():
        inputs = candidate._frame_candidate_inputs
        fitted_ceiling = inputs["token_ceiling"]
        certificate = getattr(candidate, "_working_set_certificate", None)
        snapshot = getattr(certificate, "snapshot", None)
        frame_ceiling = hero_frame_ceiling_for_capture(candidate, snapshot)
        reserve_limits = hero_output_reserve_limits(
            snapshot, frame_ceiling=frame_ceiling)
        ordinary_limit = (reserve_limits["expected_prompt_limit"]
                          if reserve_limits is not None else fitted_ceiling)
        return hero_send_prompt_limit(
            candidate, ordinary_limit, fitted_ceiling, frame_ceiling=frame_ceiling)

    def measure_fit(value):
        if bounded:
            size = len(json.dumps(value).encode())
            tokens, method = final_request_tokens(value, meter, candidate, wire_bytes=size)
        else:
            tokens, method = final_request_tokens(value, meter, candidate)
            size = None
        inputs = candidate._frame_candidate_inputs
        token_ceiling = prompt_ceiling()
        prompt_fits = tokens <= token_ceiling or (
            method == "calibrated_bytes" and value == fitted_body)
        if size is None and prompt_fits:
            size = len(json.dumps(value).encode())
        return (size is not None and prompt_fits and size <= inputs["byte_ceiling"],
                tokens, method, size)

    def is_exact(result):
        # A frozen counter can report its original method during an outage.
        # Keep the legacy reprobe behavior if the live meter lacks an exact count.
        return (bounded and result[2] == "tokenize"
                and getattr(meter, "measure_method", None) == "tokenize")

    if not replay_mismatched and measure_fit(body)[0]:
        return body, False

    # A projection is optional. Restore the fully fitted canonical candidate
    # and its measurement authority, then apply the same send-time transforms.
    candidate._frame_candidate_counter = fitted_counter
    # The trim callback belongs to the optional projection, not the fitted
    # allocation contract. A recovered candidate can be captured again.
    candidate._frame_candidate_inputs = {
        name: copy.deepcopy(value) for name, value in fitted_inputs.items()
        if name != "_final_layout_trim"
    }
    if "source_plan" in fitted_inputs:
        candidate._request_source_closure_override = copy.deepcopy(fitted_inputs["source_plan"])
    candidate._frame_candidate_fallback_fit = fitted_counter.method == "calibrated_bytes"
    candidate.request_source_final_delivery = copy.deepcopy(fitted_delivery)
    candidate._stateframe_page_log_pending = None
    recovered = copy.deepcopy(fitted_body)
    enforce_context_capacity(candidate, recovered, endpoint=endpoint, key=key)
    recovered = _prepare_qualified_hook_body(context, recovered, candidate.request_id)
    result = measure_fit(recovered)
    if not result[0]:
        # A later body rewrite may itself consume capacity. Refit its changed
        # bytes instead of handing an over-budget candidate to the final proof.
        recovered = finalize_frame_candidate(
            context, candidate, recovered, frame_counter=token_estimate)
        enforce_context_capacity(candidate, recovered, endpoint=endpoint, key=key)
        recovered = _prepare_qualified_hook_body(context, recovered, candidate.request_id)
        result = measure_fit(recovered)
    elif not is_exact(result):
        result = measure_fit(recovered)
    fits, tokens, method, size = result
    if not fits:
        if not is_exact(result):
            tokens, method = final_request_tokens(recovered, meter, candidate)
            size = len(json.dumps(recovered).encode())
            if (method == "calibrated_bytes"
                    and size <= candidate._frame_candidate_inputs["byte_ceiling"]):
                # The final wire proof checks a recovered tokenizer on the send body.
                return recovered, True
        raise FrameFit5ImpossibleMinimum({
            "request_bytes": size,
            "prompt_tokens": tokens, "measure_method": method,
            "max_request_bytes": candidate._frame_candidate_inputs["byte_ceiling"],
            "max_prompt_tokens": prompt_ceiling(),
        })
    return recovered, True


def _finalize_provider_request_body(capture, body, capabilities, *, answer_reserve_certified=False):
    """Apply feature refusals and dialect filtering at the final serialization seam.

    answer_reserve_certified: the body was certified after _prepare_live applied the answer
    reserve (kernel_working_set_live). Reapplying it here would edit certified bytes.
    """
    from kernel_launch_identity_cost import (
        assert_openai_chat_body, enforce_provider_body, reasoning_profile,
    )
    from kernel_provider_dialect import require_selected_request_features

    route = getattr(capture, "frame_route", None)
    route_settings = getattr(route, "settings", None)
    route_slot = (route_settings.get("slot") if isinstance(route_settings, Mapping)
                  and type(route_settings.get("slot")) is int else None)
    call_purpose = (getattr(capture, "call_purpose", None)
                    or getattr(capture, "model_router_call_purpose", None)
                    or getattr(capture, "model_router_child_purpose", None))
    require_selected_request_features(
        capabilities, body, route_slot=route_slot, call_purpose=call_purpose,
    )
    # These auxiliary builders historically delegated a missing budget to the wire.
    # Install an explicit override before the provider profile and answer reserve.
    request_kind = getattr(capture, "request_kind", None)
    if request_kind in {"summary", "turtle", "public_identifier_slot"}:
        from stateframe.config.resolver import apply_optional_reasoning_budget

        body = dict(body)
        apply_optional_reasoning_budget(body, key=f"{request_kind}_reasoning_budget_tokens")
    selected = enforce_provider_body(
        body,
        profile=reasoning_profile(
            manifest=getattr(getattr(capture, "journal", None), "manifest", None),
        ),
        dialect=capabilities.dialect,
    )
    if capabilities.dialect == "openai-strict":
        assert_openai_chat_body(selected)
    elif capabilities.dialect == "llama.cpp":
        # Uncertified bodies only: certified bodies already carry the answer reserve
        # (kernel_working_set_live._prepare_live), so this seam must not edit them.
        if not answer_reserve_certified:
            from kernel_answer_reserve import apply_answer_reserve
            selected = apply_answer_reserve(
                selected, journal=getattr(capture, "journal", None),
                request_id=getattr(capture, "request_id", None),
            )
    return selected


def _validate_qualified_product_body(runtime, candidate, body, *, reuse, allocated):
    from kernel_stateframe_framefit5 import validate_final_product_boundary

    optional_inputs = candidate._frame_candidate_inputs["optional_inputs"]
    if reuse:
        selection = {"optional_inputs": optional_inputs}
    else:
        from kernel_cache_layout_view import semantic_messages
        from kernel_frame_optional_allocation import selection_from_frame
        from kernel_host_authorship import ledger_of, row_kinds, structural_class
        from kernel_request_seal import FrameSelectionProposal
        from kernel_stateframe_framefit5 import _state_payload

        messages = semantic_messages(body["messages"])
        ledger = ledger_of(candidate) or ledger_of(runtime)
        authored_kinds = row_kinds(ledger, messages, capture=candidate)
        state_rows = [message for message, kind in zip(messages, authored_kinds, strict=True)
                      if kind == "state"]
        if not state_rows:
            from kernel_stable_wire_ownership import request_frame_index

            frame_index = request_frame_index(messages, capture=candidate)
            if structural_class(messages, frame_index, capture=candidate) == "frame":
                state_rows = [messages[frame_index]]
        framefit5 = None
        if state_rows:
            payload = _state_payload(state_rows[0])[1]
            framefit5 = payload.get("framefit5")
        if isinstance(framefit5, Mapping):
            optional, inventory = selection_from_frame(*optional_inputs, framefit5)
            selection = {"frame_selection": FrameSelectionProposal(
                freeze(optional), freeze(inventory), b"{}")}
        else:
            # Some terminal/recovery requests have no product frame to select
            # optional inputs from. Validate them against the frozen candidate
            # inputs rather than indexing an absent frame row.
            selection = {"optional_inputs": optional_inputs}
    if allocated is not None:
        selection["certified_working_set"] = (body, allocated)
    return validate_final_product_boundary(
        runtime, body["messages"], body.get("tools"), refresh_sources=False,
        refresh_headcarry=False, **selection,
    )


def build_qualified_request(capture, runtime, body, *, endpoint, key, deadline=None,
                            provider_capabilities=None):
    """Complete, fit and prove detached state, then publish one coherent record."""
    from kernel_request_kind import classify, gate_required, validate_adapter, RequestKindError
    if not classify(capture, runtime, body):
        raise RequestKindError("builder_requires_primary_request")
    validate_adapter(capture)

    input_digest = hashlib.sha256(freeze({"body": body, "endpoint": endpoint})).hexdigest()
    previous = getattr(capture, "qualified_request", None)
    if previous is not None:
        if getattr(capture, "_working_set_certificate", None) is not None:
            from kernel_working_set_proof import discard_qualification_proof
            discard_qualification_proof(capture.request_id)
        if input_digest != previous.input_digest:
            log_seal_violation("retry input differs from sealed request")
            raise RequestSealError("retry input differs from sealed request")
        previous.validate(capture, runtime)
        if gate_required(capture) and not capture._qualified_request_gate_passed:
            log_seal_violation("sealed request did not pass its bound host gate")
            raise RequestSealError("sealed request did not pass its bound host gate")
        return previous
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("request deadline expired before qualification")
    from kernel_length_stop_budget import apply_budget as apply_length_stop_budget

    # After a main reply cut at the length limit with no tool call, give this request more room.
    body = apply_length_stop_budget(capture, body)
    if provider_capabilities is not None:
        from kernel_length_cutoff import prepare_reasoning_recovery
        from kernel_provider_dialect import origin_of

        body = prepare_reasoning_recovery(
            capture, body, dialect=provider_capabilities.dialect, origin=origin_of(endpoint),
        )
    from kernel_read_receipts import enabled as working_set_enabled
    if working_set_enabled():
        from kernel_stable_wire import require_allocator_compatibility
        require_allocator_compatibility(capture)
    from kernel_body_serialization_memo import qualification_reuse_enabled

    reuse = qualification_reuse_enabled()
    from kernel_requirement_accounting import NONE_RUNG
    from kernel_requirement_accounting import enabled as requirement_accounting_enabled
    from kernel_requirement_budget import select as select_accounting

    def build_floor():
        shed = 0
        # The guaranteed floor never carries the task requirement block.
        select_accounting(runtime, getattr(capture, "request_id", None), NONE_RUNG)
        # With no carrier left, qualification reports its real capacity stop.
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("request deadline expired before guaranteed floor qualification")
            try:
                return _build_qualified_request(
                    capture, runtime, body, endpoint=endpoint, key=key, deadline=deadline,
                    reuse=reuse, input_digest=input_digest, recovery="floor", shed_carried=shed)
            except _CarryFloorPressure:
                shed += 1

    def build_candidate():
        from kernel_frame_allocation_capture import FrameFit5ImpossibleMinimum
        from kernel_guaranteed_floor import FloorRequired
        from kernel_requirement_budget import build_with_block
        from kernel_wire_truth_gate import WireTruthBlocked

        use_floor = working_set_enabled() and getattr(capture, "_qualified_adapter", None) is not None
        if use_floor and getattr(capture, "_guaranteed_floor_requested", False):
            return build_floor()

        def normal_build(shed):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("request deadline expired before normal qualification")
            return _build_qualified_request(
                capture, runtime, body, endpoint=endpoint, key=key, deadline=deadline,
                reuse=reuse, input_digest=input_digest,
                recovery="normal" if use_floor else None, shed_carried=shed)

        def earlier_build():
            shed = 0
            while True:
                try:
                    return normal_build(shed)
                except _CarryNormalPressure:
                    shed += 1

        try:
            if not requirement_accounting_enabled():
                return earlier_build()
            # The task requirement block gives way before every other capacity
            # response, including shedding carried blocks.
            return build_with_block(
                runtime, getattr(capture, "request_id", None), normal_build,
                carried_pressure=_CarryNormalPressure,
                capacity_errors=(FrameFit5ImpossibleMinimum, FloorRequired, WireTruthBlocked))
        except FrameFit5ImpossibleMinimum:
            if (working_set_enabled() or getattr(capture, "_capacity_retry_compact_tool_prose", False)
                    or not body.get("tools")):
                raise
            # Rebind the full owner menu and remeasure the same evidence before refusing
            # a legacy request. This pass only shortens descriptive tool prose.
            return _build_qualified_request(
                capture, runtime, body, endpoint=endpoint, key=key, deadline=deadline,
                reuse=reuse, input_digest=input_digest, recovery="compact_tool_prose")
        except (FloorRequired, WireTruthBlocked) as error:
            if not use_floor:
                if isinstance(error, FloorRequired):
                    return _build_qualified_request(
                        capture, runtime, body, endpoint=endpoint, key=key, deadline=deadline,
                        reuse=reuse, input_digest=input_digest, recover_capacity=True)
                raise
            if (capture.qualified_request is not None
                    or (isinstance(error, WireTruthBlocked)
                        and set(error.failed) != {"source_delivery_incomplete"})):
                raise
            capture.journal.emit("guaranteed_floor_recovery", request_id=capture.request_id,
                                 step=capture.step, cause=type(error).__name__, dispatch=False)
        return build_floor()

    if reuse and working_set_enabled():
        from kernel_working_set_proof import qualification_proof
        old_allocation = (getattr(capture, "_replacement_allocation", None)
                          or getattr(capture, "frame_request_allocation", None))
        if old_allocation is None:
            lineage = str(getattr(capture, "_replacement_lineage", None) or capture.request_id)
            generation = 0
        else:
            identity = old_allocation.identity
            lineage = identity["request_lineage"]
            generation = identity["generation"] + 1
        with qualification_proof(capture.request_id, lineage, generation):
            return _build_with_capacity_replan(build_candidate)
    return _build_with_capacity_replan(build_candidate)


def _build_qualified_request(capture, runtime, body, *, endpoint, key, deadline, reuse, input_digest,
                             recovery=None, recover_capacity=False, shed_carried=0):
    from kernel_context import token_estimate
    from kernel_context_capacity import enforce_context_capacity, verify_context_setting
    from kernel_frame_allocation_capture import finalize_frame_candidate, capture_candidate
    from kernel_final_wire_budget import (
        capacity_failures_only, reconcile_frozen_budget, snapshot_revalidation_inputs,
    )
    from kernel_launch_identity_cost import enforce_provider_body, reasoning_profile
    from kernel_read_receipts import enabled as working_set_enabled
    from kernel_read_reuse_visibility import prepare_final_visibility
    from kernel_request_candidate import (
        detached_context, render_candidate, stabilize_host_fields,
        render_visibility_sources,
    )
    from kernel_request_visibility import qualify_visibility
    from kernel_requirement_budget import AccountingPressure, PressureJournal
    from kernel_request_reprepare import PreparationInput, replacement_wire_layout
    from kernel_request_tool_surface import author_final_tool_surface
    from kernel_tool_schema_lint import lint_tools, ToolSchemaContractError
    from kernel_wire_truth_gate import (
        WireTruthBlocked, capture_context, add_fact_messages, assembly_reuse_enabled,
        check_wire, enabled,
    )

    # Availability is a logical-request service, not detached candidate
    # authority. Even a failed first candidate must consume the same retries.
    from kernel_request_budget import _request_token_meter
    _request_token_meter(runtime, capture, tokenizer_endpoint=endpoint)
    candidate, context = detached_context(capture, runtime)
    candidate._tokenize_deadline = deadline
    candidate._tokenize_endpoint = routed_tokenize_endpoint(capture) or endpoint
    from kernel_working_set_exact import collect_byte_ceilings, degrade_enabled, recovery_enabled
    recovery_exact = recovery_enabled()
    if recovery_exact:
        from kernel_request_budget import HARD_MAX_REQUEST_BYTES

        candidate._working_set_recovery_exact = False
        candidate._working_set_byte_ceilings = collect_byte_ceilings(
            candidate, calibrated=HARD_MAX_REQUEST_BYTES)
    body = copy.deepcopy(body)
    if recovery == "floor":
        # Previous proposals describe placement. The floor takes fresh proofs
        # and retains the prior allocation's lineage when captured below.
        candidate._frame_request_allocation_candidate = None
        candidate._replacement_allocation = None
        from kernel_boundary_recovery import recovery_request_menu

        body["tools"], _ = recovery_request_menu(context, require_read=True)
    truth = capture_context(candidate, context, body, side_call=False)
    from kernel_wire_truth_facts import require_fact_context
    truth = require_fact_context(truth)
    from kernel_wire_truth_facts import REQUIREMENT_ACCOUNTING_KEY
    accounting_shown = enabled() and bool(truth.get(REQUIREMENT_ACCOUNTING_KEY))
    if enabled():
        body = add_fact_messages(body, truth, append_only=False)
        from kernel_release_wire_claims import READ_PREFIX, read_contract_capsule
        capsule, fields = read_contract_capsule(context)
        previous_capsule = getattr(candidate, "read_contract_wire_capsule", None)
        candidate.read_contract_wire_capsule = capsule
        candidate.read_contract_wire_fields = fields
        if capsule is not None:
            row = {"role": "user", "content": capsule}
            if assembly_reuse_enabled():
                # Preserve evidence that quotes the rendered contract's header.
                previous_rows = [row]
                if previous_capsule is not None and previous_capsule != capsule:
                    previous_rows.append({"role": "user", "content": previous_capsule})
                body["messages"] = [message for message in body["messages"]
                                    if message not in previous_rows]
            else:
                body["messages"] = [message for message in body["messages"]
                                    if not str(message.get("content", "")).startswith(READ_PREFIX)]
            body["messages"].append(row)
    from kernel_read_once import append_final_message
    body["messages"] = append_final_message(context, body["messages"])
    # Edit protocol (handles only): this request's [CURRENT SOURCE] map, placed before
    # fit and seal so its bytes are budgeted and sealed; the transcript never holds it.
    from kernel_edit_request_map import apply as edit_request_map
    body["messages"] = edit_request_map(context, body["messages"], request_ordinal=capture.step,
                                        journal=candidate.journal)
    if working_set_enabled():
        # Receipt witnesses replace the path-based legacy pin/forgiveness loop.
        visibility = {"candidates": [], "missing_ranges": [], "pins_added": 0}
    else:
        body, visibility = prepare_final_visibility(candidate, context, body, preserve_deferred=True)
        body = render_visibility_sources(candidate, context, body, visibility)
    body = candidate._ensure_final_wire_ticket(body)
    from kernel_provider_dialect import RUN_CAPABILITY_CACHE, capabilities_for
    provider_capabilities = capabilities_for(endpoint, key, cache=RUN_CAPABILITY_CACHE)
    if working_set_enabled():
        # Certified requests bypass the wire-mutating capacity preflight.
        verify_context_setting(capture, endpoint, key, model=body.get("model"),
                               endpoint_state=provider_capabilities)
    body = enforce_provider_body(
        body,
        profile=reasoning_profile(manifest=capture.journal.manifest),
        dialect=provider_capabilities.dialect,
    )
    from kernel_stateframe_tool_stable import tool_mode

    if working_set_enabled():
        from kernel_working_set_state import state_for

        if state_for(context).compact_tool_prose:
            candidate._capacity_retry_compact_tool_prose = True
    elif recovery == "compact_tool_prose":
        candidate._capacity_retry_compact_tool_prose = True
    author_final_tool_surface(candidate, context, body, request_id=candidate.request_id,
                              stabilize_cache_tools=True,
                              bind_current_surface=(recovery in {"compact_tool_prose", "floor"}
                                                    or tool_mode() in {"on", "shadow"}),
                              final_fit_pending=True)
    if not isinstance(candidate.request_action_contract, Mapping):
        log_seal_violation("qualified request lacks owner authority")
        raise RequestSealError("qualified request lacks owner authority")
    # Freeze from admitted owner input before any semantic filtering. A final
    # menu rebind may change contract identity, but may not change its limits.
    candidate.owner_presentation = OwnerPresentation.capture(context, candidate.request_action_contract, body["messages"])
    host_preparer = getattr(candidate, "_qualified_host_text_preparer", None)
    if callable(host_preparer) and not getattr(candidate, "release_precomposed_host_text", None):
        from capability_request_preflight import PRECOMPOSED_HOST_TEXT_SCHEMA
        from kernel_frame_source_snapshot import frame_source_snapshot
        from kernel_request_candidate import candidate_source_plan
        plan = candidate_source_plan(candidate, context)
        body["messages"], host_receipt = host_preparer(
            body["messages"], runtime=context, tools=body.get("tools", []),
            frame_request_allocation=replacement_wire_layout(candidate),
            framefit5_inputs={
                "source_messages": getattr(candidate, "_framefit5_semantic_messages", body["messages"]),
                "task_message": candidate._framefit5_task_message,
                "source_plan": plan, "sources": frame_source_snapshot(context, plan),
                "owner_contract": candidate.request_action_contract,
                "owner_presentation": candidate.owner_presentation,
            },
        )
        candidate.release_precomposed_host_text = {
            "schema": PRECOMPOSED_HOST_TEXT_SCHEMA, "request_id": candidate.request_id,
            "receipt": copy.deepcopy(host_receipt),
        }
    from kernel_greenfact import maybe_append_greenfact
    # Canonicalize the tail first: host-fact producers may have appended a
    # user carrier after an existing GREENFACT. Appending before normalization
    # would produce two generated tails.
    stable = stabilize_host_fields(body, semantic_messages=getattr(candidate, "_framefit5_semantic_messages", body["messages"]))
    candidate.journal.emit("wire_stability_applied", producer="kernel_request_candidate",
                           request_id=candidate.request_id, step=candidate.step,
                           changed=stable != body, scope="host_fields", dispatch=False)
    body = render_candidate(candidate, context, stable)
    if recovery == "floor":
        from kernel_stateframe_framefit5 import _task_and_latest_turn, _wire_messages

        semantic = getattr(candidate, "_framefit5_semantic_messages", body["messages"])
        _, suffix, _, _ = _task_and_latest_turn(semantic)
        # Bind to the same canonical escaping the assembler applied. Old
        # optional source layouts can index these messages differently.
        candidate._framefit5_newest_user_suffix = _wire_messages(suffix)
    from kernel_cache_layout_candidate import compose_stable_guidance
    body = compose_stable_guidance(candidate, body)
    maybe_append_greenfact(body["messages"], context, journal=candidate.journal,
                           turn=candidate.step, request_id=candidate.request_id)
    call_purpose = (getattr(candidate, "call_purpose", None)
                    or getattr(candidate, "model_router_call_purpose", None))
    from kernel_wire_delivery import (
        SOLVER_PURPOSES,
        append_carried,
        carried_fits,
        has_carried_blocks,
    )

    if call_purpose in SOLVER_PURPOSES:
        from kernel_requirement_recheck import WIRE_TEXT as requirement_recheck_notice

        notice = getattr(runtime, requirement_recheck_notice, None)
        if notice is not None:
            notice.queue("requirement_recheck", request_id=candidate.request_id, journal=candidate.journal)

        from kernel_length_stop_budget import queue_note as queue_length_stop_note

        # Carried blocks land before the newest user suffix, never inside it.
        queue_length_stop_note(candidate.journal, request_id=candidate.request_id)
        if getattr(runtime, "_retained_example", None) is not None:
            from kernel_retained_example import advisory, queue

            advisory(queue, runtime, candidate.request_id)

    if (call_purpose in SOLVER_PURPOSES
            and getattr(runtime, "stateframe_refusal_compact_mode", "off") == "on"):
        from kernel_refusal_compact import queue_on_wire as queue_refusal

        queue_refusal(runtime, body.get("tools"), request_id=candidate.request_id)

    if getattr(runtime, "_mg_slot_state", None) is not None and call_purpose in SOLVER_PURPOSES:
        from kernel_mg_slot import queue_on_wire

        # The allocator measures the complete request after compacting tool output.
        # Give it the slot's bounded block so it can price both together.
        queue_on_wire(runtime, request_id=candidate.request_id, call_purpose=call_purpose)
    # Every carried block must stay outside the captured newest user turn.
    append_carried(
        body["messages"], request_id=candidate.request_id, call_purpose=call_purpose,
        newest_suffix=getattr(candidate, "_framefit5_newest_user_suffix", ()),
        shed=shed_carried)
    carried = (call_purpose in SOLVER_PURPOSES
               and has_carried_blocks(request_id=candidate.request_id, shed=shed_carried))
    from kernel_original_tests import contested_notices_for_request
    body["messages"].extend(contested_notices_for_request(context, candidate.request_id))
    if getattr(candidate, "_early_witness_observation", None) is not None:
        from kernel_early_witness_wire import attach_witness

        body["messages"] = attach_witness(candidate, context, body["messages"])
    from kernel_first_green_disclosure import carry_witness_reds

    witness_reds = carry_witness_reds(runtime, body["messages"], call_purpose=call_purpose)
    allocated = None
    from kernel_cache_layout_candidate import pending_publication
    from kernel_cache_layout_view import semantic_messages
    before_fit_bytes = len(json.dumps(body).encode())
    from kernel_working_set_live import assert_certified_body

    def publish_layout_record(candidate):
        layout_record = getattr(candidate, "_final_cache_layout_record", None)
        if isinstance(layout_record, Mapping):
            try:
                capture._final_cache_layout_record = dict(layout_record)
            except (AttributeError, TypeError):
                pass
    def emit_source_qualification(candidate, visibility, visibility_receipt, digest, allocated):
        from kernel_continuation_journal import journal_safe_fields
        candidate.journal.emit("request_source_final_wire", request_id=candidate.request_id,
                               original_request_id=getattr(capture, "_replacement_lineage", candidate.request_id),
                               body_sha256="sha256:" + digest,
                               source_delivery=journal_safe_fields(candidate.request_source_final_delivery),
                               dispatch=False)
        candidate.journal.emit("read_reuse_visibility_checked", producer="kernel_read_reuse_visibility",
                               request_id=candidate.request_id, step=candidate.step,
                               result=visibility_receipt["result"],
                               missing_range_count=len(visibility_receipt["missing_ranges"]),
                               pins_added=visibility.get("pins_added", 0),
                               body_sha256=visibility_receipt["body_sha256"], dispatch=False)
        if visibility_receipt["result"] is True:
            receipt = candidate.request_source_final_delivery
            deferred = set(receipt.get("deferred_paths", ()))
            notice_present = bool(receipt.get("deferred_notice_verified"))
            if allocated is not None and allocated.rendered.certificate.body_sha256 == digest:
                # Omission can narrow source-delivery authority while the exact
                # submitted menu still declares routes for deferred source.
                declared = allocated.rendered.certificate.declared_deferred_paths
                deferred.update(declared)
                notice_present = notice_present or bool(declared)
            candidate.journal.emit("boundary_recovery_final_source_menu_checked",
                                   producer="kernel_final_wire_allocation", request_id=candidate.request_id,
                                   step=candidate.step, phase="candidate_qualification",
                                   body_sha256="sha256:" + digest,
                                   read_available=bool(receipt.get("read_tool_available")),
                                   deferred_path_count=len(deferred),
                                   deferred_notice_present=notice_present,
                                   dispatch=False)

    def qualify_wire(candidate, context, body, allocated, *,
                     initial_visibility=visibility, projection_recovered=False, recovery_trial=False):
        """Run the provider, source, product and seal checks for this body."""
        candidate.journal.emit("final_wire_rebudgeted", producer="kernel_final_wire_allocation",
                               request_id=candidate.request_id, step=candidate.step,
                               before=before_fit_bytes, after=len(json.dumps(body).encode()),
                               phase="complete_envelope_fit", dispatch=False)
        problems = lint_tools(body.get("tools"))
        if problems:
            raise ToolSchemaContractError(problems)
        extensions = candidate._request_capture_pre_wire_extensions(
            body, endpoint, key, deadline=deadline, runtime=context, read_only=True,
        )
        product_validation = _validate_qualified_product_body(
            context, candidate, body, reuse=reuse, allocated=allocated,
        )
        # Output normalization can change body identity and prompt reserves. It
        # precedes the final receipt, whose measurement is carried into the seal.
        if allocated is None:
            enforce_context_capacity(candidate, body, endpoint=endpoint, key=key,
                                     endpoint_state=provider_capabilities)
            # The qualified path seals its own wire and bypasses RequestCapture's final
            # serializer. Keep typed panel metadata through classification and fitting,
            # then remove private fields from the body that final measurement seals.
            body = _prepare_qualified_hook_body(context, body, candidate.request_id)
            body, refitted = _recover_post_fit_growth(
                candidate, context, body, fitted_body, fitted_counter,
                fitted_inputs, fitted_delivery,
                meter=_request_token_meter(context, candidate), endpoint=endpoint, key=key,
            )
        else:
            assert_certified_body(body, allocated)
            # Hook admission is validation only; private metadata was stripped by
            # the oracle before costing. Any rewrite violates the certificate.
            checked_body = _prepare_qualified_hook_body(context, body, candidate.request_id)
            assert_certified_body(checked_body, allocated)
            refitted = False
        if projection_recovered or refitted:
            # The earlier extension and product receipts described the rejected
            # projection. Rebind both against the canonical recovered body.
            extensions = candidate._request_capture_pre_wire_extensions(
                body, endpoint, key, deadline=deadline, runtime=context, read_only=True)
            product_validation = _validate_qualified_product_body(
                context, candidate, body, reuse=reuse, allocated=allocated,
            )
        budget = dict(getattr(candidate, "request_budget_final_wire", None) or {})
        budget["max_request_bytes"] = candidate._frame_candidate_inputs["byte_ceiling"]
        candidate.request_budget_final_wire = budget
        if allocated is not None:
            from kernel_frame_source_snapshot import verify_source_coverage_claims
            # Freeze removes owned legacy coverage panels; the allocator generates
            # its own facts. Any remaining marker belongs to an opaque fixed owner.
            # This seam is read-only even in production: never heal certified bytes.
            verify_source_coverage_claims(body["messages"], strict=True, owned_indexes=(),
                                          journal=candidate.journal, request_id=candidate.request_id)
        # Keep classification metadata on the candidate for allocation readers, but
        # prove capacity and bind the seal against the exact provider wire copy.
        wire_body = _finalize_provider_request_body(
            capture, body, provider_capabilities, answer_reserve_certified=allocated is not None)
        if recovery_trial:
            assert_certified_body(wire_body, allocated)
        frozen_inputs = snapshot_revalidation_inputs(candidate, context, wire_body)
        budget = reconcile_frozen_budget(candidate, context, wire_body,
                                        frozen_inputs=frozen_inputs, allow_estimated_overage=True)
        if budget.get("final_validation_failures"):
            failures = set(budget["final_validation_failures"])
            if (recovery == "floor" and carried and not recovery_trial
                    and capacity_failures_only(budget["final_validation_failures"])):
                raise _CarryFloorPressure
            floor_retry = (recovery == "normal" and failures <= {
                "request_bytes_exceed_max_request_bytes", "request_tokens_exceed_max_prompt_tokens",
                "source_delivery_unqualified",
            })
            capacity_retry = (
                allocated is not None and not recovery_trial and not recover_capacity
                and degrade_enabled() and capacity_failures_only(budget["final_validation_failures"])
            )
            if floor_retry or capacity_retry:
                from kernel_guaranteed_floor import FloorRequired

                raise FloorRequired("final wire exceeds request capacity or source proof")
            log_seal_violation("candidate failed final budget/source/menu proof",
                               ",".join(budget["final_validation_failures"]))
            raise RequestSealError("candidate failed final budget/source/menu proof: " +
                                   ",".join(budget["final_validation_failures"]))
        if recovery_trial:
            from kernel_capacity_retry import RETRY_DENOMINATOR, RETRY_NUMERATOR, RetryLimits

            retry = getattr(candidate, "_capacity_retry_limits", None)
            measured = candidate._request_measurement
            if isinstance(retry, RetryLimits) and (
                (retry.max_output_tokens is not None
                 and measured.output_tokens > retry.max_output_tokens)
                or (retry.provider_limit_tokens is not None
                    and measured.prompt_tokens + measured.output_tokens
                    > retry.provider_limit_tokens * RETRY_NUMERATOR // RETRY_DENOMINATOR)
            ):
                raise RequestSealError("recovered request exceeds provider retry capacity")
        candidate._frame_candidate_inputs.update(
            byte_ceiling=budget["max_request_bytes"], token_ceiling=budget["max_prompt_tokens"],
            measurement_identity=budget["measure_method"],
        )
        body = wire_body
        if reuse:
            from kernel_body_serialization_memo import plain_wire
            wire, wire_digest = plain_wire(body, snapshot=True)
        else:
            wire = json.dumps(body).encode()
            wire_digest = None
        if (getattr(candidate, "_capacity_retry_compact_tool_prose", False)
                and candidate._request_measurement.body_sha256
                != "sha256:" + (wire_digest or hashlib.sha256(wire).hexdigest())):
            frozen_inputs = snapshot_revalidation_inputs(candidate, context, body)
            budget = reconcile_frozen_budget(
                candidate, context, body, frozen_inputs=frozen_inputs, allow_estimated_overage=True,
            )
            if budget.get("final_validation_failures"):
                log_seal_violation("capacity retry failed final provider budget proof",
                                   ",".join(budget["final_validation_failures"]))
                raise RequestSealError("capacity retry failed final provider budget proof: " +
                                       ",".join(budget["final_validation_failures"]))
            candidate._frame_candidate_inputs.update(
                byte_ceiling=budget["max_request_bytes"],
                token_ceiling=budget["max_prompt_tokens"],
                measurement_identity=budget["measure_method"],
            )
        if allocated is not None:
            assert_certified_body(body, allocated)
            if wire != allocated.wire:
                wire_digest = None
            wire = allocated.wire
        candidate._assert_wire_string_hygiene(wire)
        if allocated is not None:
            from kernel_working_set_live import certified_visibility
            visibility, visibility_receipt = certified_visibility(allocated)
        else:
            visibility, visibility_receipt = qualify_visibility(
                candidate, context, wire, initial_visibility, candidate.request_source_final_delivery,
                candidate._frame_candidate_inputs["sources"],
            )
        if not recovery_trial:
            emit_source_qualification(candidate, visibility, visibility_receipt,
                                      wire_digest or hashlib.sha256(wire).hexdigest(), allocated)
        if visibility_receipt["result"] is not True:
            from kernel_request_visibility import SourceVisibilityRecoveryError

            raise SourceVisibilityRecoveryError(visibility, visibility_receipt)
        candidate._wire_truth_runtime = context
        candidate._wire_truth_side_call = False
        candidate._wire_truth_context = require_fact_context(
            capture_context(candidate, context, body, side_call=False))
        if (allocated is not None
                and allocated.rendered.certificate.snapshot.omitted_wire_facts):
            # The certified budget fit removed optional facts. The typed spec
            # or witness disposition still governs the advertised done tool.
            required_facts = candidate._wire_truth_context.get("required_facts")
            dispatch = required_facts.get("done_dispatch_outcome") if isinstance(required_facts, Mapping) else None
            candidate._wire_truth_context["required_facts"] = (
                {"done_dispatch_outcome": dispatch} if dispatch is not None else {}
            )
        try:
            check = check_wire(wire, candidate._wire_truth_context, emit=candidate.journal.emit,
                               attempt=1, allow_done_repair=False, capture=candidate,
                               frozen_inputs=frozen_inputs)
        except WireTruthBlocked as blocked:
            if recovery_trial:
                raise
            # Preserve source placement from the rejected, unsent candidate. The
            # repair path must reassemble and seal a new request before dispatch.
            blocked.source_layout_proposal = capture_candidate(
                runtime=context, capture=candidate, body=body,
                previous_allocation=getattr(capture, "_replacement_allocation", None),
                request_lineage=getattr(capture, "_replacement_lineage", None),
                **allocation_keywords(candidate),
            ).to_bytes()
            raise
        if check.wire != wire or check.verdict not in {"PASS", "DISABLED"}:
            log_seal_violation("candidate wire truth changed or rejected the proven bytes")
            raise RequestSealError("candidate wire truth changed or rejected the proven bytes")
        if allocated is not None:
            assert_certified_body(body, allocated)
        # Every body producer and proof above precedes the sole allocation capture.
        allocation = capture_candidate(runtime=context, capture=candidate, body=body,
                                       previous_allocation=getattr(capture, "_replacement_allocation", None),
                                       request_lineage=getattr(capture, "_replacement_lineage", None),
                                       **allocation_keywords(candidate))
        if allocated is not None:
            assert_certified_body(body, allocated)
        metadata = {
            "request_kind": getattr(capture, "request_kind", None),
            "adapter": getattr(capture, "_qualified_adapter", None),
            "request_action_contract": candidate.request_action_contract,
            "_request_source_closure_override": candidate._request_source_closure_override,
            "request_source_final_delivery": candidate.request_source_final_delivery,
            "request_budget_final_wire": candidate.request_budget_final_wire,
            "final_tool_surface": candidate.final_tool_surface,
            "framefit5_product_validation": product_validation,
            "runtime_authority": {name: copy.deepcopy(getattr(context, name, None))
                                  for name in ("_completion_owner_request_contract",
                                               "_completion_owner_dispatch_tools",
                                               "completion_menu", "offered_tools")},
            "request_extensions": extensions, "visibility_check": visibility,
            "visibility_receipt": visibility_receipt,
            "host_contribution": getattr(candidate, "release_precomposed_host_text", None),
        }
        if allocated is not None:
            metadata["working_set_assignment_digest"] = allocated.assignment_digest
        record = QualifiedRequest(
            request_id=capture.request_id, wire=wire,
            body_digest=wire_digest or hashlib.sha256(wire).hexdigest(), allocation=allocation,
            metadata=freeze(metadata), binding=freeze(runtime.binding()),
            input_digest=input_digest, owner_presentation=candidate.owner_presentation,
            deadline=deadline, lineage=allocation.identity["request_lineage"],
            measurement=candidate._request_measurement,
        )
        candidate.frame_request_allocation = allocation
        candidate.framefit5_product_validation = product_validation
        record.validate(candidate, context, body)
        # Snapshot can fail on identity drift, so construct it before publication.
        candidate.qualified_request = record
        preparation = PreparationInput.capture(candidate, context, body)
        return record, body, metadata, allocation, check, preparation


    def reconcile_suffix(candidate, body):
        from kernel_frame_source_snapshot import reconciled_source_coverage_suffix

        candidate._framefit5_newest_user_suffix = reconciled_source_coverage_suffix(
            semantic_messages(body["messages"]),
            getattr(candidate, "_framefit5_newest_user_suffix", ()))

    recovered_wire = None

    def final_check(proposal, closure):
        from stateframe.startup_cache_writes import collect_deferred_writes
        from kernel_completion_owner import RequestActionContractError
        from kernel_frame_request_allocation import FrameRequestAllocationError
        from kernel_frame_source_snapshot import SourceCoverageClaimError
        from kernel_provider_dialect import ProviderBoundaryContractError
        from kernel_request_reprepare import RequestPreparationContractError
        from kernel_stateframe_framefit5 import FrameFit5Error
        from kernel_working_set_proof import CertificateError

        nonlocal recovered_wire
        trial_capture, trial_context = detached_context(candidate, context)
        trial_body = json.loads(proposal.wire)
        trial_capture._request_source_closure_override = copy.deepcopy(dict(closure))
        reconcile_suffix(trial_capture, trial_body)
        try:
            with collect_deferred_writes("exact-token-count"):
                result = qualify_wire(trial_capture, trial_context, trial_body, proposal,
                                      recovery_trial=True)
                record = result[0]
                gate = getattr(trial_capture, "_qualified_request_gate", None)
                if callable(gate):
                    gate(record, trial_capture, trial_context)
                record.validate(trial_capture, trial_context, result[1])
                assert_certified_body(result[1], proposal)
        except (CertificateError, FrameRequestAllocationError, FrameFit5Error,
                ProviderBoundaryContractError, RequestActionContractError,
                RequestPreparationContractError, RequestSealError, SourceCoverageClaimError, ToolSchemaContractError, WireTruthBlocked):
            return False
        emit_source_qualification(trial_capture, result[2]["visibility_check"],
                                  result[2]["visibility_receipt"], record.body_digest, proposal)
        recovered_wire = trial_capture, trial_context, result
        return True

    if working_set_enabled():
        # Stable wire was explicitly refused before candidate construction: its
        # append-only source placement is not certified by the allocator yet.
        # CARRY-NOTE: legacy cache-layout fail-open and _recover_post_fit_growth
        # remain in the 0.6.23 OFF branch; ON keeps the allocator authoritative.
        # Fit recovery notes before certification so they cannot displace source evidence.
        frame_ceiling = getattr(context, "frame_ceiling", None)
        if (type(frame_ceiling) is int and frame_ceiling > 0
                and isinstance(body.get("messages"), list)):
            from kernel_length_cutoff import fit_working_note_tail

            # Leave room for typed owner fields added during certified rendering.
            note_fit_ceiling = max(1, frame_ceiling - min(256, frame_ceiling // 16))
            def working_note_fits() -> bool:
                return token_estimate({
                    "messages": body["messages"], "tools": body.get("tools", []),
                }) <= note_fit_ceiling

            if accounting_shown:
                # The requirement block is budgeted first: over the ceiling it
                # shrinks before any working note is trimmed.
                excess = token_estimate({
                    "messages": body["messages"], "tools": body.get("tools", []),
                }) - note_fit_ceiling
                if excess > 0:
                    raise AccountingPressure("frame_ceiling_estimate", excess_chars=4 * excess + 4)
            fit_working_note_tail(body["messages"], working_note_fits)
        from kernel_frame_allocation_capture import FrameFit5ImpossibleMinimum
        from kernel_working_set_live import prepare_live
        from kernel_working_set_stop import WorkingSetSuspended
        original_tools = body.get("tools")
        carry_recovery = carried and recovery in {"normal", "floor"}
        journal = context.journal
        candidate_journal = candidate.journal
        if carry_recovery:
            context.journal = _CarryFloorJournal(journal)
        watches = ()
        if accounting_shown:
            watches = (PressureJournal(context.journal), PressureJournal(candidate_journal))
            context.journal, candidate.journal = watches
        try:
            body, allocated = prepare_live(candidate, context, body,
                dialect=provider_capabilities.dialect,
                reasoning_mode=reasoning_profile(manifest=capture.journal.manifest).mode,
                final_check=final_check if recovery_exact or degrade_enabled() else None,
                recover_capacity=recover_capacity,
                recovery=recovery,
                detected_context_tokens=getattr(provider_capabilities, "context_tokens", None),
                _fit_output_for_seal=True)
            if carry_recovery and not carried_fits(
                    allocated.wire, request_id=candidate.request_id, shed=shed_carried):
                # A fitting omission dropped carried text. On the normal path, shed
                # whole blocks and refit; with every block shed this is the plain
                # normal request. Absent blocks settle as content_delivery_missed.
                if recovery == "normal":
                    raise _CarryNormalPressure
                raise _CarryFloorPressure
        except (_CarryFloorPressure, FrameFit5ImpossibleMinimum) as error:
            if not carry_recovery or (isinstance(error, FrameFit5ImpossibleMinimum)
                                      and not error.detail.get("allocator_floor")):
                raise
            if recovery == "normal":
                from kernel_guaranteed_floor import FloorRequired

                raise FloorRequired("working-set capacity with carried text") from error
            if isinstance(error, _CarryFloorPressure):
                raise
            raise _CarryFloorPressure from error
        except WorkingSetSuspended:
            # The blocked event is already durable. Preserve its checkpoint
            # authority without publishing any unsent source/layout changes.
            runtime.working_set_state = copy.deepcopy(context.working_set_state)
            raise
        finally:
            if carry_recovery or accounting_shown:
                context.journal = journal
            candidate.journal = candidate_journal
            for watch in watches:
                watch.disarm()
        if accounting_shown:
            # A watched event may have been swallowed by a fail-open handler.
            pressure = (next((watch.tripped for watch in watches if watch.tripped), None)
                        or _accounting_capacity_response(allocated, body.get("tools") != original_tools))
            if pressure is not None:
                raise AccountingPressure(pressure)
        if body.get("tools") != original_tools:
            # Tool prose is part of the owner seal. Rebind it through the same
            # author that owns compact capacity-retry surfaces.
            from kernel_working_set_live import assert_certified_body

            candidate._capacity_retry_compact_tool_prose = True
            author_final_tool_surface(candidate, context, body, request_id=candidate.request_id,
                                      stabilize_cache_tools=True, bind_current_surface=True,
                                      final_fit_pending=True, rebind_certified_surface=True)
            assert_certified_body(body, allocated)
        if recovered_wire is None:
            reconcile_suffix(candidate, body)
        projection_recovered = False
    else:
        legacy_journals = (context.journal, candidate.journal)
        legacy_tools = body.get("tools")
        watches = ()
        if accounting_shown:
            # The detached candidate is discarded if the watch stops this build.
            watches = (PressureJournal(legacy_journals[0]), PressureJournal(legacy_journals[1]))
            context.journal, candidate.journal = watches
        if not reuse:
            before_fit_bytes = len(json.dumps(body).encode())
        body = finalize_frame_candidate(context, candidate, body, frame_counter=token_estimate)
        fitted_body = copy.deepcopy(body)
        fitted_counter = candidate._frame_candidate_counter
        # Snapshot only allocation inputs. The projection consumes its trim callback
        # below; recovery must never pass it to capture_candidate as a keyword.
        fitted_inputs = {
            name: copy.deepcopy(value)
            for name, value in candidate._frame_candidate_inputs.items()
            if name != "_final_layout_trim"
        }
        fitted_delivery = copy.deepcopy(candidate.request_source_final_delivery)
        from kernel_cache_layout_candidate import (
            render_cache_candidate, render_final_cache_candidate, pending_publication,
        )
        from kernel_cache_layout_view import semantic_messages
        from kernel_request_budget import _request_token_meter
        body = render_cache_candidate(
            candidate, context, body, meter=_request_token_meter(context, candidate),
            inputs=candidate._frame_candidate_inputs)
        body = render_final_cache_candidate(
            candidate, context, body, meter=_request_token_meter(context, candidate),
            inputs=candidate._frame_candidate_inputs)
        body, projection_recovered = _recover_post_fit_growth(
            candidate, context, body, fitted_body, fitted_counter,
            fitted_inputs, fitted_delivery,
            meter=_request_token_meter(context, candidate), endpoint=endpoint, key=key,
        )
        context.journal, candidate.journal = legacy_journals
        for watch in watches:
            watch.disarm()
        if accounting_shown and (projection_recovered or body.get("tools") != legacy_tools
                                 or any(watch.tripped for watch in watches)):
            raise AccountingPressure("legacy_capacity_response")
    measurement_trial = getattr(candidate, "_working_set_measurement_trial", None)
    if recovered_wire is None:
        publish_layout_record(candidate)
        if measurement_trial is None:
            result = qualify_wire(candidate, context, body, allocated,
                                  projection_recovered=projection_recovered)
        else:
            with measurement_trial.validation_scope():
                result = qualify_wire(candidate, context, body, allocated)
    else:
        candidate, context, result = recovered_wire
        publish_layout_record(candidate)
    record, body, metadata, allocation, check, preparation = result
    from kernel_request_candidate import runtime_authority_fields
    runtime_updates = {name: copy.deepcopy(getattr(context, name))
                       for name in runtime_authority_fields(context) if hasattr(context, name)}
    if publishes_runtime_token_meter(candidate):
        runtime_updates["_request_token_meter"] = context._request_token_meter
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("request deadline expired during qualification")
    capture_updates = {
        **pending_publication(candidate, runtime),
        "_stable_wire_reserves_record": _stable_wire_record_for_publication(candidate, body),
        **{name: copy.deepcopy(metadata[name]) for name in (
            "request_action_contract", "_request_source_closure_override",
            "request_source_final_delivery", "request_budget_final_wire", "final_tool_surface",
            "framefit5_product_validation")},
        "frame_request_allocation": allocation, "qualified_request": record,
        "owner_presentation": candidate.owner_presentation,
        "_frame_request_allocation_candidate": None,
        "_framefit5_pending_qualification": False, "request_budget_exceeded": False,
        "_wire_truth_context": candidate._wire_truth_context, "_wire_truth_check": check,
        "_wire_truth_runtime": runtime, "_wire_truth_side_call": False,
        "_expected_witness_reds": witness_reds,
        "read_contract_wire_capsule": getattr(candidate, "read_contract_wire_capsule", None),
        "read_contract_wire_fields": getattr(candidate, "read_contract_wire_fields", None),
        "release_precomposed_host_text": copy.deepcopy(metadata["host_contribution"]),
        "_request_preparation_input": preparation,
        "_qualified_request_gate_passed": False,
        "final_submitted_bytes_hash": "sha256:" + record.body_digest,
        "_request_measurement": record.measurement,
        "_frame_candidate_counter": candidate._frame_candidate_counter,
        "_frame_candidate_fallback_fit": candidate._frame_candidate_fallback_fit,
        "_frame_candidate_inputs": copy.deepcopy(candidate._frame_candidate_inputs),
        "_hero_output_reserve_reduced": copy.deepcopy(
            getattr(candidate, "_hero_output_reserve_reduced", None)),
        "_code_bookmark_transition": copy.deepcopy(
            getattr(candidate, "_code_bookmark_transition", (False, []))),
        "_tokenize_endpoint": candidate._tokenize_endpoint,
        "_tokenize_deadline": candidate._tokenize_deadline,
    }
    if allocated is not None:
        capture_updates["_working_set_certificate"] = allocated.rendered.certificate
        if getattr(candidate, "_working_set_byte_ceilings", None) is not None:
            capture_updates["_working_set_byte_ceilings"] = candidate._working_set_byte_ceilings
            capture_updates["_working_set_recovery_exact"] = getattr(
                candidate, "_working_set_recovery_exact", False)
        if recovery == "floor" or allocated.rendered.certificate.snapshot.guaranteed_floor:
            capture_updates["_guaranteed_floor_used"] = True
        if recovery == "floor" or allocated.rendered.certificate.snapshot.omission_notice:
            capture_updates["_framefit5_newest_user_suffix"] = copy.deepcopy(
                candidate._framefit5_newest_user_suffix)
        # A normal allocator choice remains the working set's menu on later
        # sends. Compacting a rejected legacy request before a bounded provider
        # retry is a one-request normalization, not a new run-wide choice.
        retry_normalization = (getattr(candidate, "_capacity_retry_limits", None) is not None
                               and not allocated.rendered.certificate.snapshot.source_first)
        capture_updates["_working_set_compact_tool_prose"] = (
            getattr(candidate, "_capacity_retry_compact_tool_prose", False) and not retry_normalization)
    # A subframe's sealed frame carries the owner protocol of the final (rebound)
    # contract; the live host frame must project that same protocol, or every
    # later validation of this sealed request replans forever. Allocator-ON only.
    sealed_owner_protocol = None
    if working_set_enabled():
        from kernel_stateframe_framefit5 import (
            publish_scoped_owner_protocol, sealed_scoped_owner_protocol,
        )
        sealed_owner_protocol = sealed_scoped_owner_protocol(context)
    # Finish all fallible copies before publishing. The record is the sole
    # request authority; allocation and its body/proof aliases move together.
    if sealed_owner_protocol is not None:
        publish_scoped_owner_protocol(runtime, sealed_owner_protocol)
    runtime.__dict__.update(runtime_updates)
    capture.__dict__.update(capture_updates)
    capture.journal.emit("qualified_request_sealed", request_id=capture.request_id,
                         body_sha256="sha256:" + record.body_digest,
                         allocation_digest=allocation.digest,
                         generation=allocation.identity["generation"], dispatch=False)
    gate = getattr(capture, "_qualified_request_gate", None)
    if callable(gate) and recovered_wire is None:
        gate(record, capture, runtime)
    record.validate(capture, runtime, body)
    if allocated is not None:
        assert_certified_body(body, allocated)
    if measurement_trial is not None:
        measurement_trial.commit()
    # Internal candidate construction may have no enclosing adapter. It does
    # not grant transport admission; physical send requires a bound gate.
    capture._qualified_request_gate_passed = callable(gate)
    if capture._qualified_request_gate_passed:
        from kernel_skills import service as skills_service
        skills = skills_service()
        if skills is not None:
            skills.commit_delivery(body["messages"])
        from kernel_cache_layout_view import FINAL_LAYOUT_NAME
        if body["messages"][-1].get("name") == FINAL_LAYOUT_NAME:
            capture.journal.emit(
                "cache_layout_final_wire", producer="kernel_final_wire_allocation",
                request_id=capture.request_id, body_sha256="sha256:" + record.body_digest,
                message_order=[_final_cache_message_label(row) for row in body["messages"]],
                authority_message_index=len(body["messages"]) - 1, dispatch=False)
    publish_code_bookmark_transition(runtime, capture._code_bookmark_transition)
    return record


def publish_code_bookmark_transition(runtime, transition) -> None:
    """Publish only the bookmarks sealed with the qualified request."""
    active, carry = transition
    runtime._code_bookmarks_active = active
    runtime._code_bookmark_carry = carry


def qualify_final_wire_allocation(capture, runtime, body, preparation, *, deadline=None):
    """Compatibility boundary: validate the existing seal, never reconstruct it."""
    from kernel_request_seal import RequestSealError, log_seal_violation
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("request deadline expired before final wire binding")
    record = getattr(capture, "qualified_request", None)
    if record is None:
        log_seal_violation("final wire has no qualified request")
        raise RequestSealError("final wire has no qualified request")
    record.validate(capture, runtime, body)
    return body
