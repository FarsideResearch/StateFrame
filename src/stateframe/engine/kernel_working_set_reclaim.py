"""Duplicate-only envelope projection for a certified release assignment."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json

if __package__:
    from .kernel_cache_layout_view import semantic_messages
    from .kernel_stateframe_capacity import ledger_ids, row_ids
    from .kernel_stateframe_message_layout import TASK_MESSAGE_REFERENCE, TASK_PREFIX
    from .kernel_working_set_facts import _whole_lines
    from .kernel_working_set_proof import verify_certificate
    from .kernel_working_set_render import AssignmentCertificate, RenderedCandidate
    from .kernel_working_set_snapshot import _canonical_truth_indexes
else:
    from kernel_cache_layout_view import semantic_messages
    from kernel_stateframe_capacity import ledger_ids, row_ids
    from kernel_stateframe_message_layout import TASK_MESSAGE_REFERENCE, TASK_PREFIX
    from kernel_working_set_facts import _whole_lines
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_render import AssignmentCertificate, RenderedCandidate
    from kernel_working_set_snapshot import _canonical_truth_indexes



_ReadIntervals = dict[tuple[str, str, int, int, str], set[tuple[int, int]]]


def _duplicate_requirement(requirement: object, task: str, frame: dict) -> bool:
    body = task.removeprefix(TASK_PREFIX + " ")
    if body == task or not isinstance(requirement, str) or not requirement:
        return False
    # LiveProjection can carry the entire original task message as its brief.
    if requirement in (task, body):
        return True
    # Operational prompts can append host context after the ticket. A prefix
    # match alone cannot distinguish that context from another task clause.
    ticket = frame.get("task")
    return (isinstance(ticket, dict)
            and ticket.get("source") == "original_task_message"
            and ticket.get("sha256") == sha256(task.encode()).hexdigest()
            and ticket.get("ticket_sha256") == sha256(requirement.encode()).hexdigest()
            and body.startswith(requirement + "\n\n"))


def _carried_intervals(certificate: AssignmentCertificate) -> _ReadIntervals:
    full = {w.slot_id for w in certificate.witnesses if w.mode == "FULL"}
    intervals = {}
    for slot in certificate.snapshot.sources:
        identity = slot.identity
        if (slot.key in full and slot.capture_ids and identity.lossy_span is None
                and identity.byte_end - identity.byte_start == len(slot.payload.encode())
                and _whole_lines(slot)):
            key = (identity.path, identity.revision, identity.first_line, identity.last_line,
                   identity.payload_sha256)
            intervals.setdefault(key, set()).add((identity.byte_start, identity.byte_end))
    return intervals


def _covered_read(row: dict, intervals: _ReadIntervals) -> bool:
    lines = row.get("lines")
    if row.get("kind") != "read" or not isinstance(lines, dict) or not row_ids(row):
        return False
    path, revision, payload = (row.get(k) for k in ("path", "revision", "content_sha256"))
    start, end = lines.get("start"), lines.get("end")
    if (not all(isinstance(value, str) for value in (path, revision, payload))
            or type(start) is not int or type(end) is not int):
        return False
    carried = intervals.get((path, revision, start, end, payload), ())
    if "byte_start" not in row and "byte_end" not in row:
        # The release ledger describes complete lines. At an exact raw
        # revision those lines and their digest must resolve to one interval.
        return len(carried) == 1
    first, last = row.get("byte_start"), row.get("byte_end")
    return type(first) is int and type(last) is int and (first, last) in carried


def _remove_duplicate_reads(frame: dict, intervals: _ReadIntervals) -> bool:
    # A subframe's seal compares its full ledger with a fresh host projection.
    # Coalescing even identical rows would break that equality.
    if isinstance(frame.get("subframe_scope"), dict):
        return False
    ledger = frame.get("action_ledger")
    reads = ledger.get("reads") if isinstance(ledger, dict) else None
    if not intervals or not isinstance(reads, list):
        return False

    # Keep the newest position for a receipt and retain its call IDs in ledger
    # order. Every field other than the host's call_ids list must match.
    retained = {}
    for index, row in enumerate(reads):
        key = index
        call_ids = ()
        if isinstance(row, dict) and _covered_read(row, intervals):
            ids = row.get("call_ids")
            if (isinstance(ids, list) and ids
                    and all(isinstance(item, str) and item for item in ids)
                    and len(set(ids)) == len(ids)):
                call_ids = ids
            metadata = {k: v for k, v in row.items() if k != "call_ids"} if call_ids else row
            key = (bool(call_ids), json.dumps(metadata, sort_keys=True))
        _, combined_ids = retained.pop(key, (None, {}))
        combined_ids.update(dict.fromkeys(call_ids))
        retained[key] = (row, combined_ids)
    if len(retained) == len(reads):
        return False
    updated = {**ledger, "reads": [
        {**row, "call_ids": list(ids)} if ids else row for row, ids in retained.values()
    ]}
    if ledger_ids(updated) != ledger_ids(ledger):
        return False
    frame["action_ledger"] = updated
    return True


def _project_state(payload: dict, task: str, intervals: _ReadIntervals, *, proven_reference=False) -> bool:
    state = payload.get("state", payload)
    if not isinstance(state, dict):
        return False
    frame = state.get("framefit5")
    frame = frame if isinstance(frame, dict) else {}
    objective = state.get("objective")
    changed = (isinstance(objective, dict)
               and (_duplicate_requirement(objective.get("public_requirements"), task, frame)
                    or (proven_reference and objective.get("public_requirements") == TASK_MESSAGE_REFERENCE)))
    if changed:
        del objective["public_requirements"]
    return _remove_duplicate_reads(frame, intervals) or changed


def _envelope_matches(
    original: bytes, projected: bytes, task: str, intervals: _ReadIntervals, frame_index: int,
    *, proven_reference: bool,
) -> bool:
    before, after = json.loads(original), json.loads(projected)
    old = semantic_messages(before.pop("messages"))
    new = semantic_messages(after.pop("messages"))
    # Includes the whole callable menu, schemas and provider settings.
    if before != after or len(old) != len(new):
        return False
    edits = [(index, left, right) for index, (left, right) in enumerate(zip(old, new))
             if left != right]
    if len(edits) != 1 or edits[0][0] != frame_index:
        return False
    _index, left, right = edits[0]
    text = left.get("content")
    if left.get("role") != "user" or not isinstance(text, str):
        return False
    if __package__:
        from .kernel_stateframe_framefit5 import FrameFit5Error, _state_payload
    else:
        from kernel_stateframe_framefit5 import FrameFit5Error, _state_payload
    try:
        expected, _state = _state_payload(left)
    except (FrameFit5Error, TypeError, ValueError):
        return False
    header, separator, _encoded = text.partition("\n")
    if not separator:
        return False
    # All non-frame messages and all other frame fields are unchanged,
    # including coverage panels, read facts and the journal proof.
    return (_project_state(expected, task, intervals, proven_reference=proven_reference)
            and right == {**left, "content": header + "\n" + json.dumps(
                expected, ensure_ascii=False, sort_keys=True, separators=(",", ":"))})


def project_duplicate_envelope(candidate: RenderedCandidate) -> RenderedCandidate | None:
    """Reprice byte-identical redundancies while retaining every source mode."""
    certificate = candidate.certificate
    snapshot = certificate.snapshot
    body = json.loads(snapshot.fixed_body)
    messages = body["messages"]
    indexes = _canonical_truth_indexes(messages)
    if not indexes or indexes[0] == 0 or indexes[0] not in snapshot.truth_message_indexes:
        return None
    index = indexes[0]
    task = messages[index - 1]["content"]
    frame_message = messages[index]
    if __package__:
        from .kernel_stateframe_framefit5 import FrameFit5Error, _state_payload
    else:
        from kernel_stateframe_framefit5 import FrameFit5Error, _state_payload
    try:
        payload, _state = _state_payload(frame_message)
    except (FrameFit5Error, TypeError, ValueError):
        return None
    header, separator, _encoded = frame_message["content"].partition("\n")
    if not separator:
        return None
    intervals = _carried_intervals(certificate)
    if not isinstance(payload, dict):
        return None
    state = payload.get("state", payload)
    objective = state.get("objective") if isinstance(state, dict) else None
    had_requirement = isinstance(objective, dict) and "public_requirements" in objective
    if not _project_state(payload, task, intervals):
        return None
    # The renderer abbreviates a duplicated requirement on source-first wires.
    # Authorize removing that marker only if the original field was proven redundant.
    proven_reference = had_requirement and "public_requirements" not in objective
    frame_message["content"] = header + "\n" + json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    projected_snapshot = replace(snapshot, fixed_body=json.dumps(body).encode())

    # Exactq owns rendering and admission. Keep the import local to its
    # recovery path so the release allocator does not load this module.
    if __package__:
        from .kernel_working_set_prepare import render_fixed_assignment
    else:
        from kernel_working_set_prepare import render_fixed_assignment
    try:
        projected = render_fixed_assignment(projected_snapshot, assignment=certificate.assignment,
                                            layout=certificate.layout)
        if len(projected.wire) >= len(candidate.wire):
            return None
        proof = projected.certificate
        if (proof.snapshot != projected_snapshot
                or proof.assignment != certificate.assignment or proof.layout != certificate.layout
                or proof.witnesses != certificate.witnesses
                or proof.deferred_plan_witness != certificate.deferred_plan_witness
                or not _envelope_matches(candidate.wire, projected.wire, task, intervals, index,
                                         proven_reference=proven_reference)):
            return None
        verify_certificate(projected.wire, proof)
    except ValueError:
        return None
    return projected
