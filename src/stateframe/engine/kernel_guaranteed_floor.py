"""Last-resort request preparation on the ordinary allocation and proof seam."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
import hashlib
import json

from kernel_request_seal import RequestSealError
from kernel_working_set_allocator import DEGRADED, DEFERRED, FULL
from kernel_working_set_paging import _source_proposals
from kernel_working_set_prepare import (
    Blocked, Measurement, PreparedCandidate, Trial, _envelope_variants, _minimum_completion,
    _violations, compact_menu_snapshot, enable_overcap_degradation, grow_degraded_pages,
    render_fixed_assignment,
)
from kernel_working_set_render import (
    RenderedCandidate, domain, propose_slots, render_assignment,
)
from kernel_working_set_snapshot import PreparationSnapshot
from kernel_working_set_stop import MandatoryEnvelopeProof, ReasonCode


class FloorRequired(RequestSealError):
    """An unsent candidate exhausted its ordinary source or capacity search."""


TASK_HEAD_CHARS = 1024
_TASK_PATH_PREFIX = "@stateframe-task-"
_TASK_CONTINUATION_REFERENCE = "See the task and its continuation."


def _task_path(task: str) -> str:
    return _TASK_PATH_PREFIX + hashlib.sha256(task.encode("utf-8")).hexdigest()


def original_task_text(capture: object) -> str | None:
    task = getattr(capture, "_framefit5_task_message", None)
    task = task.get("content") if isinstance(task, Mapping) else None
    if not isinstance(task, str):
        return None
    ticket = getattr(capture, "ticket_identity", None)
    ticket = ticket.get("text") if isinstance(ticket, Mapping) else None
    return f"{task}\n\n{ticket}" if isinstance(ticket, str) and ticket not in task else task


def _task_page_notice(path: str) -> str:
    return ("\n\n[Task continuation] Retrieve the complete "
            + f'task with read(path="{path}"). Follow its page cursor.')


def certified_floor_task(capture: object, path: object) -> str | None:
    """Return the task only when its floor handle was issued on the current request."""
    if getattr(capture, "_guaranteed_floor_used", False) is not True:
        return None
    task = original_task_text(capture)
    if not isinstance(task, str) or not isinstance(path, str) or path != _task_path(task):
        return None
    record = getattr(capture, "qualified_request", None)
    if record is None or verified_task_page_path(capture, record.body, record.wire, "") != path:
        return None
    return task


def read_task_page(capture: object, arguments: Mapping[str, object]) -> str | None:
    """Serve one bounded page of the original task after its handle was sent."""
    path = arguments.get("path")
    task = certified_floor_task(capture, path)
    if task is None:
        return None
    from kernel_source_delivery import MAX_READ_CHARS, ReadArgumentError, deliver_source

    from kernel_source_delivery import DEFAULT_MAX_CHARS

    # An implicit page read gets the same default size as any other read. The
    # inline task head stays TASK_HEAD_CHARS; paging the rest must not be smaller.
    requested = arguments.get("max_chars", DEFAULT_MAX_CHARS)
    maximum = min(requested, MAX_READ_CHARS) if type(requested) is int else requested
    try:
        result = deliver_source(task.encode("utf-8"), path, 0,
                                args={**arguments, "max_chars": maximum})
    except ReadArgumentError as error:
        # A malformed model read (e.g. cursor + start_line) is a tool error, never a crash;
        # the task-page dispatch renders the same repair with its receipt.
        return json.dumps(error.as_dict(path=str(path)), sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"))
    return result.text.replace("[read page]", "[Task page]", 1)


def verified_task_page_path(capture: object, body: Mapping[str, object], wire: bytes,
                            ticket: str) -> str | None:
    """Verify the actual sealed task carrier and callable route for the ticket."""
    if not getattr(capture, "_guaranteed_floor_used", False):
        return None
    if getattr(getattr(capture, "qualified_request", None), "wire", None) != wire:
        return None
    task = original_task_text(capture)
    if task is None or ticket not in task:
        return None
    from kernel_completion_owner import validate_json_schema
    from kernel_stateframe_framefit5 import _state_payload
    from kernel_stateframe_message_layout import validate_stateframe_message_order

    messages = body["messages"]
    layout = validate_stateframe_message_order(
        messages, require_task_label=True, allow_native_exchange=True,
        allow_user_context_before_stateframe=True)
    path = _task_path(task)
    head = messages[layout.task_index]["content"]
    _, state = _state_payload(messages[layout.state_index])
    identity = state.get("framefit5", {}).get("task", {})
    if (not head.endswith(_task_page_notice(path))
            or path != _TASK_PATH_PREFIX + str(identity.get("original_sha256"))
            or identity.get("sha256") != hashlib.sha256(head.encode()).hexdigest()):
        return None
    for tool in body.get("tools", ()):
        function = tool.get("function", {})
        if function.get("name") == "read" and not validate_json_schema(
                function.get("parameters", {}), {"path": path}):
            return path
    return None


def _with_task_page(snapshot: PreparationSnapshot, original_task: str | None) -> PreparationSnapshot:
    from kernel_completion_owner import validate_json_schema
    from kernel_stateframe_framefit5 import _serialize_state_message, _state_payload
    from kernel_stateframe_message_layout import validate_stateframe_message_order

    body = json.loads(snapshot.fixed_body)
    layout = validate_stateframe_message_order(
        body["messages"], require_task_label=False, allow_native_exchange=True)
    task = body["messages"][layout.task_index].get("content")
    if not isinstance(task, str):
        return snapshot
    original_task = original_task if isinstance(original_task, str) else task
    if len(original_task) <= TASK_HEAD_CHARS:
        return snapshot
    route = {"path": _task_path(original_task)}
    if validate_json_schema(json.loads(snapshot.recovery_schema), route):
        return snapshot
    head = original_task[:TASK_HEAD_CHARS] + _task_page_notice(route["path"])
    body["messages"][layout.task_index]["content"] = head

    ticket = None
    task_separator = task + "\n\n"
    if original_task.startswith(task_separator):
        ticket = original_task[len(task_separator):]

    def without_task_copy(value: object) -> object:
        if isinstance(value, str):
            if ticket and ticket in value:
                value = value.replace(ticket, _TASK_CONTINUATION_REFERENCE)
            if original_task in value:
                value = value.replace(original_task, _TASK_CONTINUATION_REFERENCE)
            return value
        if isinstance(value, dict):
            return {key: without_task_copy(item) for key, item in value.items()}
        if isinstance(value, list):
            return [without_task_copy(item) for item in value]
        return value

    # Remove duplicate task text from context while preserving native tool replies.
    # A full task page must retain the bytes bound to its read receipt.
    for index, message in enumerate(body["messages"]):
        if (index in {layout.task_index, layout.state_index}
                or not isinstance(message, dict) or message.get("role") == "tool"):
            continue
        message["content"] = without_task_copy(message.get("content"))

    # Structured copies point to the same task without repeating its prose.
    # Clause IDs and hashes keep their original meaning.
    payload, state = _state_payload(body["messages"][layout.state_index])
    objective = state.get("objective")
    if isinstance(objective, dict):
        requirements = objective.get("public_requirements")
        if isinstance(requirements, str) and requirements in original_task:
            objective["public_requirements"] = _TASK_CONTINUATION_REFERENCE
    frame = state.get("framefit5", {})
    task_identity = frame.get("task")
    if isinstance(task_identity, dict):
        task_identity["original_sha256"] = hashlib.sha256(original_task.encode()).hexdigest()
        task_identity["sha256"] = hashlib.sha256(head.encode()).hexdigest()
    clauses = frame.get("open_work", {}).get("ticket_clauses", ())
    for clause in clauses:
        text = clause.get("text")
        if isinstance(text, str) and text in original_task:
            clause.pop("text")
            clause["delivery"] = "task_continuation"
    sanitized_state = without_task_copy(state)
    if isinstance(sanitized_state, dict):
        owner = frame.get("owner_protocol")
        if isinstance(owner, dict) and "evidence_pin" in owner:
            sanitized_state["framefit5"]["owner_protocol"]["evidence_pin"] = owner["evidence_pin"]
        state.clear()
        state.update(sanitized_state)
    body["messages"][layout.state_index]["content"] = _serialize_state_message(payload)
    return replace(snapshot, fixed_body=json.dumps(body).encode())


def _restore_task_message(
        snapshot: PreparationSnapshot, original_task: str) -> PreparationSnapshot | None:
    from kernel_stateframe_framefit5 import _serialize_state_message, _state_payload
    from kernel_stateframe_message_layout import validate_stateframe_message_order

    body = json.loads(snapshot.fixed_body)
    messages = body["messages"]
    layout = validate_stateframe_message_order(
        messages, require_task_label=True, allow_native_exchange=True,
        allow_user_context_before_stateframe=True,
    )
    head = messages[layout.task_index].get("content")
    path = _task_path(original_task)
    if head != original_task[:TASK_HEAD_CHARS] + _task_page_notice(path):
        return None
    payload, state = _state_payload(messages[layout.state_index])
    frame = state["framefit5"]
    identity = frame.get("task", {})
    digest = path.removeprefix(_TASK_PATH_PREFIX)
    if (identity.get("original_sha256") != digest
            or identity.get("sha256") != hashlib.sha256(head.encode()).hexdigest()):
        return None

    messages[layout.task_index]["content"] = original_task
    identity["sha256"] = digest
    del identity["original_sha256"]
    objective = state.get("objective", {})
    if objective.get("public_requirements") == _TASK_CONTINUATION_REFERENCE:
        objective["public_requirements"] = "See the complete task message."
    for clause in frame.get("open_work", {}).get("ticket_clauses", ()):
        if clause.get("delivery") == "task_continuation":
            clause["delivery"] = "task_message"
    messages[layout.state_index]["content"] = _serialize_state_message(payload)
    return replace(snapshot, fixed_body=json.dumps(body).encode())


def whole_task_candidate(
        prepared: PreparedCandidate, *, original_task: str | None,
        measure: Callable[[bytes], Measurement], prompt_limit: int | None = None,
        byte_cap: int | None = None, fit_output: bool = False,
) -> PreparedCandidate | None:
    """Replace a certified task page without trading away any selected source or check."""
    certificate = prepared.rendered.certificate
    snapshot = certificate.snapshot
    if not snapshot.guaranteed_floor or not original_task or len(original_task) <= TASK_HEAD_CHARS:
        return None
    try:
        whole = _restore_task_message(snapshot, original_task)
    except ValueError:
        return None
    if whole is None:
        return None
    whole = replace(
        whole, prompt_limit=prompt_limit if prompt_limit is not None else whole.prompt_limit,
        byte_cap=byte_cap if byte_cap is not None else whole.byte_cap,
    )
    candidate = render_fixed_assignment(whole, assignment=certificate.assignment,
                                        layout=certificate.layout)
    if len(candidate.wire) > whole.byte_cap:
        return None
    measured = measure(candidate.wire)
    if (measured.method != "tokenize" or not measured.contract_valid
            or not measured.tokenizer_identity
            or (prepared.measurement.method == "tokenize"
                and prepared.measurement.tokenizer_identity != measured.tokenizer_identity)
            or _violations(whole, candidate, measured)):
        return None
    if not fit_output and whole.context_limit is not None:
        body = json.loads(candidate.wire)
        output = body.get("max_completion_tokens", body.get("max_tokens", body.get("n_predict", 0)))
        if measured.prompt_tokens + output + whole.output_reserve + whole.safety_reserve > whole.context_limit:
            return None
    rebound = render_fixed_assignment(
        replace(whole, tokenizer_identity=measured.tokenizer_identity),
        assignment=certificate.assignment, layout=certificate.layout,
    )
    if rebound.wire != candidate.wire:
        raise FloorRequired("task capacity binding changed the measured wire")
    trial = Trial(rebound.certificate.assignment_digest, rebound.certificate.body_sha256,
                  len(rebound.wire), measured, ())
    return replace(prepared, rendered=rebound, measurement=measured, cap=whole.byte_cap,
                   trials=(*prepared.trials, trial))


def prepare_floor(
        snapshot: PreparationSnapshot, *, measure: Callable[[bytes], Measurement], exact_bytes: int,
        original_task: str | None = None,
        qualifies: Callable[[PreparedCandidate], bool],
) -> PreparedCandidate | Blocked:
    """Certify the smallest representation first, then add fitting source carriers."""
    from kernel_working_set_prepare import without_working_notes

    snapshot = without_working_notes(snapshot)
    body = compact_menu_snapshot(snapshot)
    if not (body.recovery_allowed and body.recovery_owner_allowed):
        raise FloorRequired("guaranteed floor requires a dispatchable read")
    # Price the ordinary allocator's revision-bound paging routes before
    # declaring source mandatory. One discovery window can span many read pages.
    body = enable_overcap_degradation(replace(body, degrade_due_keys=(), degrade_excerpts=()),
                                      measured_pressure=True)
    body = replace(body, guaranteed_floor=True, layouts=("plain",))
    body = _with_task_page(body, original_task)
    modes = {}
    slots = sorted(body.sources, key=lambda slot: (
        slot.state != "DUE", -slot.last_use_ordinal, slot.key))
    for slot in slots:
        allowed = domain(body, slot)
        modes[slot.key] = next((mode for mode in (DEGRADED, DEFERRED, FULL)
                                if mode in allowed), FULL)
    variants = _envelope_variants(body)
    # Compare complete renderings because notices, index shifts and source
    # coverage affect the price of otherwise identical fixed variants.
    floor = min((render_assignment(variant, modes) for variant in variants),
                key=lambda candidate: len(candidate.wire))
    body = floor.certificate.snapshot
    trials = []

    def admit(candidate, assignment):
        measured = measure(candidate.wire)
        frozen = candidate.certificate.snapshot
        checked = replace(frozen, byte_cap=exact_bytes) if measured.method in {
            "tokenize", "verified_byte_bound"} else frozen
        if checked.byte_cap != frozen.byte_cap:
            # Publish the actual capacity authority with the certificate.
            rebound = render_assignment(checked, assignment)
            if rebound.wire != candidate.wire:
                raise FloorRequired("capacity binding changed the measured floor")
            candidate = rebound
        failed = _violations(checked, candidate, measured)
        if not measured.contract_valid:
            raise FloorRequired("guaranteed floor measurement contract failed")
        trials.append(Trial(candidate.certificate.assignment_digest,
                            hashlib.sha256(candidate.wire).hexdigest(),
                            len(candidate.wire), measured, failed))
        return candidate, measured, failed

    best, measurement, failed = admit(floor, modes)
    floor_bytes = len(best.wire)
    if failed:
        proof = None
        cap = best.certificate.snapshot.byte_cap
        if "serialized_bytes" in failed:
            proof = MandatoryEnvelopeProof(best.wire, cap, (("fixed", floor_bytes),))
        elif measurement.method == "tokenize" and "prompt_tokens" in failed:
            proof = MandatoryEnvelopeProof(
                best.wire, cap, (("fixed", floor_bytes),),
                measured_tokens=measurement.prompt_tokens, token_cap=body.prompt_limit)
        if proof is None:
            raise FloorRequired("guaranteed floor has no valid infeasibility proof")
        proof.validate()
        return Blocked(ReasonCode.FLOOR_INFEASIBLE, floor_bytes, floor_bytes, cap,
                       best.section_breakdown, tuple(trials), proof,
                       assignment_digest=best.certificate.assignment_digest)

    def prepared(candidate, measured, assignment):
        return PreparedCandidate(candidate, measured, floor_bytes,
                                 candidate.certificate.snapshot.byte_cap, tuple(trials),
                                 fits_without_degrade=all(mode == FULL for mode in assignment.values()))

    if not qualifies(prepared(best, measurement, modes)):
        raise FloorRequired("guaranteed floor has no verified source delivery")
    for slot in slots:
        if modes[slot.key] == FULL or FULL not in domain(body, slot):
            continue
        upgrade = {**modes, slot.key: FULL}
        candidate, measured, failed = admit(render_assignment(body, upgrade), upgrade)
        if not failed and qualifies(prepared(candidate, measured, upgrade)):
            modes, best, measurement = upgrade, candidate, measured
    if DEGRADED in modes.values():
        # A fresh read can be too large in full and still have room to advance.
        # Price its native prefix, cursor and siblings together on each trial.
        def qualify_prefix(candidate):
            candidate, measured, failed = admit(candidate, modes)
            if not failed and qualifies(prepared(candidate, measured, modes)):
                return candidate
            return None

        best = grow_degraded_pages(body, best, max(body.byte_cap, exact_bytes), qualify=qualify_prefix)
        measurement = next(trial.measurement for trial in reversed(trials)
                           if trial.body_sha256 == best.certificate.body_sha256)
    result = prepared(best, measurement, modes)
    whole = whole_task_candidate(result, original_task=original_task, measure=measure)
    return whole if whole is not None and qualifies(whole) else result


def floor_source_contents(
        runtime: object, snapshot: PreparationSnapshot, known: Mapping[str, str],
) -> dict[str, bytes]:
    """Read authorized frozen paths through the bounded workspace source reader."""
    from kernel_stateframe_framefit5 import _workspace_root
    from kernel_stateframe_headcarry import _read_optional_source
    from kernel_request_source_window import _safe_framefit_path

    contents = {path: value.encode() for path, value in known.items()}
    root = _workspace_root(runtime)
    policy = getattr(runtime, "_unit_policy", None)
    for slot in snapshot.sources:
        path = slot.identity.path
        if (path not in contents and _safe_framefit_path(path) == path
                and (policy is None or policy.visible(path))):
            raw = _read_optional_source(root, path)
            if raw is not None:
                contents[path] = raw
    return contents


def iter_degraded_floors(
        snapshot: PreparationSnapshot, sources: Mapping[str, bytes],
) -> Iterator[RenderedCandidate]:
    """Keep the richest prefix that can pass the ordinary wire qualification.

    Continue with the smallest representation of each slot when a single page
    cannot make the entire request fit. Each proposal has a revision-bound
    witness and preserves every other slot's assignment.
    """
    if not (snapshot.recovery_allowed and snapshot.recovery_owner_allowed):
        return
    modes, minimum = _minimum_completion(snapshot, propose_slots(snapshot))
    base = minimum.certificate.snapshot
    reference = len(minimum.wire)
    existing = {page.witness.parent_slot_id for page in base.source_pages}
    # Smaller savings later in the search must never evict a page already
    # needed to reach the floor. Prefer paging the largest carrier first.
    eligible = sorted((slot for slot in base.sources
                       if slot.key not in existing and slot.identity.path in sources
                       and (modes[slot.key] != DEFERRED or slot.capture_ids)),
                      key=lambda slot: (-len(slot.payload), slot.admission_ordinal, slot.key))
    for slot in eligible:
        next_modes = {**modes, slot.key: DEFERRED}
        best = None
        raw = sources[slot.identity.path]
        for material in _source_proposals(base, slot, raw, (), degrade_read=True):
            pages = (*base.source_pages, material)
            trial = replace(base, paging_active=True, source_pages=pages,
                            page_witnesses=tuple(page.witness for page in pages))
            proposal = render_assignment(trial, next_modes, minimum.certificate.layout)
            if len(proposal.wire) >= reference:
                continue
            if best is None or len(proposal.wire) < len(best.wire):
                best = proposal
            yield proposal
        if best is not None:
            base = best.certificate.snapshot
            modes = next_modes
            reference = len(best.wire)
