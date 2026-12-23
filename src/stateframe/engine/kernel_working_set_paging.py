"""Detached paging proposals for a terminal working-set byte refusal."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING

from kernel_completion_owner import validate_json_schema
from kernel_paged_source import page_window_args
from kernel_request_evidence_closure import TicketIdentity, build_source_closure
from kernel_source_delivery import (
    MAX_READ_CHARS, SourceDelivery, _cursor, _position_from_cursor, deliver_source,
    normalize_read_request, read_page_header_reserve, read_regular_file,
)
from kernel_working_set_allocator import DEFERRED
from kernel_working_set_prepare import Blocked
from kernel_working_set_render import RenderedCandidate, render_assignment
from kernel_working_set_stop import MandatoryEnvelopeProof, ReasonCode

if TYPE_CHECKING:
    from kernel_working_set_snapshot import PreparationSnapshot


@dataclass(frozen=True)
class ClosureInputs:
    root: Path
    paths: tuple[str, ...]
    ticket: TicketIdentity
    target_path: str | None
    parent_sources: Mapping[str, str]
    revisions: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PagedCandidate:
    rendered: RenderedCandidate
    closure: Mapping[str, object]
    task_handle: str | None


@dataclass(frozen=True)
class PageWitness:
    parent_slot_id: str
    path: str
    revision: str
    payload_sha256: str
    byte_start: int
    byte_end: int
    next_cursor: str | None

    def __post_init__(self):
        if (not all(isinstance(value, str) and value for value in
                    (self.parent_slot_id, self.path, self.revision, self.payload_sha256))
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", self.revision)
                or not re.fullmatch(r"[0-9a-f]{64}", self.payload_sha256)
                or type(self.byte_start) is not int or type(self.byte_end) is not int
                or not 0 <= self.byte_start < self.byte_end
                or (self.next_cursor is not None and not isinstance(self.next_cursor, str))):
            raise ValueError("invalid page witness")


@dataclass(frozen=True)
class SourcePage:
    witness: PageWitness
    raw: bytes = field(repr=False)
    start: tuple[int, int]
    scope_end: int | None
    max_chars: int
    degrade_read: bool = False


_TASK_PREFIX = "@stateframe-task-"


def is_task_page(path: str) -> bool:
    """Whether a source is a page of the user's own task. No project file has such a path."""
    return path.startswith(_TASK_PREFIX)
_TASK_MARKER = "[Authorized task page]"


@dataclass(frozen=True)
class TaskPage:
    original: bytes = field(repr=False)
    max_chars: int

    @property
    def path(self):
        return _TASK_PREFIX + _sha(self.original)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _task_carrier(task: TaskPage) -> str:
    page = deliver_source(task.original, task.path, 0, args={"max_chars": task.max_chars})
    if not _advances(task.original, page) or page.metadata["next_cursor"] is None:
        raise ValueError("task page has no advancing continuation")
    cursor = page.metadata["next_cursor"]
    return (f"{_TASK_MARKER}\n"
            f"Read the rest of the task with read(path={json.dumps(task.path)}, "
            f"cursor={json.dumps(cursor)}).\n{page.text}")


def _task_index(messages):
    index = next((i for i, row in enumerate(messages) if row.get("role") != "system"),
                 len(messages))
    if (index < len(messages) and messages[index].get("role") == "user"
            and isinstance(messages[index].get("content"), str)):
        return index
    return None


def _has_task_frame(snapshot, messages, task_index):
    if task_index is None or task_index < 0:
        return False
    frame_index = task_index + 1
    if (frame_index >= len(messages) or frame_index not in snapshot.truth_message_indexes
            or not isinstance(messages[frame_index], Mapping)
            or messages[frame_index].get("role") != "user"
            or not isinstance(messages[frame_index].get("content"), str)):
        return False
    return True


def _allows_read(snapshot, arguments, *, body=None):
    if not (snapshot.recovery_allowed and snapshot.recovery_owner_allowed):
        return False
    tools = (json.loads(snapshot.fixed_body) if body is None else body).get("tools")
    if not isinstance(tools, list):
        return False
    reads = [row.get("function", {}) for row in tools
             if isinstance(row, dict) and row.get("type") == "function"]
    schemas = [tool.get("parameters") for tool in reads
               if isinstance(tool, dict) and tool.get("name") == "read"]
    return (len(schemas) == 1 and isinstance(schemas[0], dict)
            and not validate_json_schema(schemas[0], arguments))


def _offset(raw, line, column):
    lines = raw.decode().splitlines(keepends=True)
    if not 1 <= line <= len(lines) or not 0 <= column <= len(lines[line - 1]):
        raise ValueError("page coordinate is outside its revision")
    return (sum(len(item.encode()) for item in lines[:line - 1])
            + len(lines[line - 1][:column].encode()))


def _position(raw, offset):
    start = 0
    for number, line in enumerate(raw.decode().splitlines(keepends=True), 1):
        stop = start + len(line.encode())
        if start <= offset < stop:
            return number, len(raw[start:offset].decode())
        start = stop
    raise ValueError("page offset is outside its revision")


def _advances(raw, page: SourceDelivery):
    if page.result_class != "OK" or page.metadata.get("decoded_with_replacement"):
        return False
    start, end = page.metadata.get("byte_start"), page.metadata.get("byte_end")
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(raw)
            or raw[start:end] != page.content.encode()):
        return False
    cursor = page.metadata.get("next_cursor")
    if cursor is None:
        scope_end = page.metadata.get("scope_end_line")
        if type(scope_end) is not int:
            return end == len(raw)
        lines = raw.decode().splitlines(keepends=True)
        return end == sum(len(item.encode()) for item in lines[:scope_end])
    line, column, error, scope = _position_from_cursor(raw, cursor, 1, 0)
    return (error is None and scope == page.metadata.get("scope_end_line")
            and cursor == _cursor(raw, line, column, scope)
            and _offset(raw, line, column) == end)


def _parent_bounds(parent, raw):
    identity = parent.identity
    if identity.revision != "sha256:" + _sha(raw):
        raise ValueError("page source revision differs from receipt")
    if identity.byte_start is not None and identity.byte_end is not None:
        first, last = identity.byte_start, identity.byte_end
    else:
        span = identity.lossy_span
        if span is None or span.presentation_version != "model-source-window/1":
            raise ValueError("page source has no exact byte provenance")
        first = _offset(raw, identity.first_line, span.first_column)
        last = first + len(parent.payload.encode())
    if (not 0 <= first < last <= len(raw) or raw[first:last] != parent.payload.encode()
            or _sha(raw[first:last]) != identity.payload_sha256):
        raise ValueError("page source differs from its parent receipt")
    return first, last


def _deliver_source_page(raw, path, start, scope_end, max_chars):
    return deliver_source(raw, path, 0, args={
        "cursor": _cursor(raw, *start, scope_end), "max_chars": max_chars})


def _degraded_scope(parent, raw):
    request = normalize_read_request(json.loads(parent.recovery_arguments))
    if request.mode == "cursor":
        _, _, error, scope = _position_from_cursor(raw, request.arguments.get("cursor"), 1, 0)
        if error is not None:
            raise ValueError("captured read cursor differs from the source revision")
        return scope
    if request.mode == "symbol":
        _, scope, error = page_window_args(request.arguments, raw.decode())
        if error is not None or scope is None:
            raise ValueError("captured read symbol is absent from the source revision")
        return scope
    return request.requested_end_line if request.end_line_explicit else None


def source_page_carrier(snapshot, parent, material, *, body=None):
    """Rebuild a page and both recovery routes from the immutable parent receipt."""
    witness, raw = material.witness, material.raw
    first, last = _parent_bounds(parent, raw)
    if (type(material.degrade_read) is not bool
            or ((parent.state == "DUE" or parent.recovery_pin) and not material.degrade_read)
            or (material.degrade_read and (witness.byte_start != first
                                          or witness.next_cursor is None))
            or witness.parent_slot_id != parent.key or witness.path != parent.identity.path
            or witness.revision != parent.identity.revision
            or dict(snapshot.current_revisions).get(witness.path) != witness.revision
            or not first <= witness.byte_start < witness.byte_end <= last
            or (witness.byte_start, witness.byte_end) == (first, last)
            or material.scope_end != (_degraded_scope(parent, raw) if material.degrade_read
                                      else parent.identity.last_line)):
        raise ValueError("page witness differs from its parent authority")
    page = _deliver_source_page(raw, witness.path, material.start,
                                material.scope_end, material.max_chars)
    if (not _advances(raw, page)
            or (page.metadata["byte_start"], page.metadata["byte_end"],
                _sha(page.content.encode()), page.metadata["next_cursor"]) != (
                    witness.byte_start, witness.byte_end, witness.payload_sha256, witness.next_cursor)):
        raise ValueError("page witness differs from native delivery")
    recovery = {"path": witness.path,
                "cursor": _cursor(raw, *_position(raw, first), material.scope_end)}
    if (not _allows_read(snapshot, recovery, body=body)
            or (witness.next_cursor is not None and not _allows_read(
                snapshot, {"path": witness.path, "cursor": witness.next_cursor}, body=body))):
        raise ValueError("page continuation is outside the callable read contract")
    prefix = ("[Source read degraded for request size]\n" if material.degrade_read
              else "[Source page deferred]\n")
    if witness.byte_start != first:
        prefix += (f"Read from the start of the original interval with read(path={json.dumps(witness.path)}, "
                   f"cursor={json.dumps(recovery['cursor'])}).\n")
    return prefix + page.text, recovery


def byte_wall_degraded_source_page_carrier(snapshot, parent, material, *, body=None):
    """Render an exact prefix of fresh read debt with its advancing cursor."""
    witness, raw = material.witness, material.raw
    first, last = _parent_bounds(parent, raw)
    if (parent.state != "DUE" or parent.recovery_pin
            or witness.parent_slot_id != parent.key or witness.path != parent.identity.path
            or witness.revision != parent.identity.revision
            or witness.byte_start != first or not first < witness.byte_end < last
            or dict(snapshot.current_revisions).get(witness.path, witness.revision) != witness.revision
            or material.scope_end != _degraded_scope(parent, raw)):
        raise ValueError("byte-wall page differs from its fresh parent receipt")
    page = _deliver_source_page(raw, witness.path, material.start,
                                material.scope_end, material.max_chars)
    if (not _advances(raw, page)
            or page.metadata.get("next_cursor") is None
            or (page.metadata["byte_start"], page.metadata["byte_end"],
                _sha(page.content.encode()), page.metadata["next_cursor"]) != (
                    witness.byte_start, witness.byte_end, witness.payload_sha256,
                    witness.next_cursor)):
        raise ValueError("byte-wall page does not advance exactly through source bytes")
    arguments = {"path": witness.path, "cursor": witness.next_cursor}
    if not _allows_read(snapshot, arguments, body=body):
        raise ValueError("byte-wall continuation is outside the callable read contract")
    call = "read(" + ", ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}"
        for key, value in sorted(arguments.items())) + ")"
    return ("[Source read degraded for request size]\n"
            f"Continue the exact page with {call}.\n"
            "Captured source prefix:\n" + page.content), arguments


def _byte_wall_source_proposals(slot, raw: bytes):
    """Offer smaller exact pages within a fresh capture's original requested scope."""
    first, last = _parent_bounds(slot, raw)
    scope_end = _degraded_scope(slot, raw)
    start = _position(raw, first)
    reserve = read_page_header_reserve(slot.identity.path, slot.identity.revision)
    try:
        payload = raw[first:last].decode()
    except UnicodeError:
        return
    maximum = min(MAX_READ_CHARS - reserve, len(payload))
    for size in _sizes(maximum, 1):
        chars = reserve + size
        page = _deliver_source_page(raw, slot.identity.path, start, scope_end, chars)
        if (not _advances(raw, page) or page.metadata.get("next_cursor") is None
                or page.metadata.get("byte_start") != first
                or page.metadata.get("byte_end", last) >= last):
            continue
        witness = PageWitness(slot.key, slot.identity.path, slot.identity.revision,
            _sha(page.content.encode()), page.metadata["byte_start"], page.metadata["byte_end"],
            page.metadata["next_cursor"])
        yield SourcePage(witness, raw, start, scope_end, chars)


def iter_byte_wall_degraded_candidates(snapshot, *, root: Path) -> Iterator[RenderedCandidate]:
    """Build certified page candidates for fresh native reads after a byte-wall refusal."""
    from kernel_working_set_prepare import _minimum_completion
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_render import _fixed_tool_carrier, propose_slots

    if snapshot.paging_active or not (snapshot.recovery_allowed and snapshot.recovery_owner_allowed):
        return
    original_messages = json.loads(snapshot.fixed_body)["messages"]
    selected_pages = ()
    for slot in sorted(snapshot.sources,
                       key=lambda item: (item.admission_ordinal, item.key)):
        if slot.state != "DUE" or slot.recovery_pin or not slot.capture_ids:
            continue
        if _fixed_tool_carrier(original_messages, slot.page) is None:
            continue
        relative = Path(slot.identity.path)
        if relative.is_absolute() or ".." in relative.parts:
            continue
        source_path = root.joinpath(*relative.parts)
        try:
            resolved_root = root.resolve()
            resolved_source = source_path.resolve(strict=True)
            if not resolved_source.is_relative_to(resolved_root):
                continue
            raw, _signature = read_regular_file(resolved_source)
            materials = list(_byte_wall_source_proposals(slot, raw))
        except (OSError, TypeError, ValueError, RuntimeError):
            continue
        # Rendering owns the native reply replacement. Keep the captured envelope
        # intact so every layout and the certificate can locate the same carrier.
        smallest = None
        for material in materials:  # richest prefix first
            pages = (*selected_pages, material)
            witnesses = tuple(page.witness for page in pages)
            trial = replace(snapshot, paging_active=True, source_pages=pages,
                            page_witnesses=witnesses,
                            byte_wall_degraded_slots=tuple(w.parent_slot_id for w in witnesses))
            try:
                minimum, _floor = _minimum_completion(trial, propose_slots(trial))
            except (TypeError, ValueError, RuntimeError):
                continue
            for layout in trial.layouts:
                try:
                    rendered = render_assignment(trial, minimum, layout)
                    verify_certificate(rendered.wire, rendered.certificate)
                except (TypeError, ValueError, RuntimeError):
                    continue
                smallest = material
                yield rendered
        if smallest is not None:
            selected_pages = (*selected_pages, smallest)


def verify_task_carrier(snapshot, body):
    task = snapshot.task_page
    if task is None:
        return
    from kernel_cache_layout_view import semantic_messages
    messages = semantic_messages(body["messages"])
    index = _task_index(messages)
    content = messages[index]["content"] if index is not None else ""
    carrier = _task_carrier(task)
    page = deliver_source(task.original, task.path, 0, args={"max_chars": task.max_chars})
    if (not any(content.startswith(prefix + carrier) for prefix in ("Task: ", "Task:\n"))
            or not _allows_read(snapshot, {"path": task.path,
                                          "cursor": page.metadata["next_cursor"]}, body=body)):
        raise ValueError("sealed task carrier or recovery route differs")
    fixed = json.loads(snapshot.fixed_body)["messages"]
    fixed_task_index = _task_index(fixed)
    if _has_task_frame(snapshot, fixed, fixed_task_index):
        if not _has_task_frame(snapshot, messages, index):
            raise ValueError("sealed task frame is absent")
        from kernel_stateframe_framefit5 import FrameFit5Error, _state_payload
        try:
            _payload, state = _state_payload(messages[index + 1])
        except (FrameFit5Error, TypeError, ValueError) as error:
            raise ValueError("sealed task frame is invalid") from error
        task_state = state["framefit5"]["task"]
        if (task_state.get("source") != "authorized_task_page"
                or task_state.get("sha256") != _sha(content.encode())
                or task_state.get("ticket_sha256") != _sha(task.original)):
            raise ValueError("sealed frame task binding differs")


def _bind_task_frame(messages, index, task):
    """Rebind the owned frame's presentation identity and preserve the ticket hash."""
    from kernel_stateframe_framefit5 import _serialize_state_message

    payload = json.loads(messages[index + 1]["content"].split("\n", 1)[1])
    task_state = payload["state"]["framefit5"]["task"]
    task_state.update(source="authorized_task_page",
                      sha256=_sha(messages[index]["content"].encode()),
                      ticket_sha256=_sha(task.original))
    messages[index + 1] = {**messages[index + 1], "content": _serialize_state_message(payload)}


def verified_task_page_path(capture: object, body: Mapping[str, object], wire: bytes,
                            ticket: str) -> str | None:
    from kernel_working_set_proof import verify_certificate

    certificate = getattr(capture, "_working_set_certificate", None)
    snapshot = getattr(certificate, "snapshot", None)
    task = getattr(snapshot, "task_page", None)
    if (task is None or not getattr(snapshot, "paging_active", False)
            or task.original != ticket.encode()
            or snapshot.request_id != getattr(capture, "request_id", None)
            or json.dumps(body).encode() != wire):
        return None
    try:
        verify_certificate(wire, certificate)
    except ValueError:
        return None
    return task.path


def _certified_task_ticket(capture: object, path: object) -> str | None:
    qualified = getattr(capture, "qualified_request", None)
    identity = getattr(capture, "ticket_identity", None)
    ticket = identity.get("text") if isinstance(identity, Mapping) else None
    if (qualified is None or not isinstance(ticket, str) or not isinstance(path, str)
            or path != _TASK_PREFIX + _sha(ticket.encode())
            or verified_task_page_path(capture, qualified.body, qualified.wire, ticket) != path):
        return None
    return ticket


def has_certified_task_page(runtime: object, path: object) -> bool:
    """Authorize the virtual read path from the current request's accepted paging state."""
    return (getattr(getattr(runtime, "working_set_state", None), "paging_layout", None) is not None
            and _certified_task_ticket(getattr(runtime, "_active_capture", None), path) is not None)


def read_task_page(capture: object, arguments: Mapping[str, object]) -> SourceDelivery | None:
    path = arguments.get("path")
    ticket = _certified_task_ticket(capture, path)
    if ticket is None:
        return None
    try:
        request = normalize_read_request(arguments)
    except ValueError as error:
        return SourceDelivery("INVALID_ARGUMENT", str(error), "", {"task_page": True})
    raw = ticket.encode()
    expected = arguments.get("expected_revision")
    if expected and expected != "sha256:" + _sha(raw):
        return SourceDelivery("STALE_REVISION", "STALE_REVISION: task revision differs.",
                              "", {"task_page": True})
    page = deliver_source(raw, path, 0, args=request)
    if page.result_class == "OK" and not _advances(raw, page):
        return SourceDelivery("OUT_OF_RANGE", "No task bytes at this offset.", "",
                              {"task_page": True})
    return page


def _sizes(maximum, minimum):
    """Deterministic richness ladder with a final one-character boundary."""
    size = maximum
    while size > minimum:
        yield size
        size = max(minimum, size // 2)
    yield minimum


def _source_proposals(snapshot, slot, raw, literals, *, degrade_read=False):
    try:
        first, last = _parent_bounds(slot, raw)
        scope_end = _degraded_scope(slot, raw) if degrade_read else slot.identity.last_line
    except (UnicodeError, ValueError):
        return
    payload = raw[first:last]
    anchors = sorted((offset, -len(literal), literal)
                     for literal in literals if (offset := payload.find(literal)) >= 0)
    if not degrade_read and anchors and anchors[0][0]:
        offset, _, literal = anchors[0]
        starts = ((first + offset, len(literal.decode())), (first, 1))
    else:
        starts = ((first, 1),)
    reserve = read_page_header_reserve(slot.identity.path, slot.identity.revision)
    for offset, minimum in starts:
        start = _position(raw, offset)
        for size in _sizes(min(MAX_READ_CHARS - reserve, len(raw[offset:last].decode())),
                           minimum):
            chars = reserve + size
            page = _deliver_source_page(raw, slot.identity.path, start, scope_end, chars)
            if not _advances(raw, page):
                continue
            metadata = page.metadata
            witness = PageWitness(slot.key, slot.identity.path, slot.identity.revision,
                _sha(page.content.encode()), metadata["byte_start"], metadata["byte_end"],
                metadata["next_cursor"])
            material = SourcePage(witness, raw, start, scope_end, chars,
                                  degrade_read=degrade_read)
            try:
                source_page_carrier(snapshot, slot, material)
            except ValueError:
                continue
            yield material


def _task_variants(snapshot, original):
    if not original or b"\0" in original:
        return
    try:
        text = original.decode()
    except UnicodeError:
        return
    body = json.loads(snapshot.fixed_body)
    messages = body["messages"]
    index = _task_index(messages)
    if index is None:
        return
    content = messages[index]["content"]
    prefix = next((prefix for prefix in ("Task: ", "Task:\n")
                   if content.startswith(prefix + text)
                   and (len(content) == len(prefix + text)
                        or content[len(prefix + text):].startswith("\n"))), None)
    if prefix is None:
        return
    suffix = content[len(prefix) + len(text):]
    reserve = read_page_header_reserve(_TASK_PREFIX + _sha(original), "sha256:" + _sha(original))
    for length in _sizes(max(1, min(MAX_READ_CHARS - reserve, len(text) // 2)), 1):
        task = TaskPage(original, reserve + length)
        try:
            messages[index] = {**messages[index], "content": prefix + _task_carrier(task) + suffix}
            if _has_task_frame(snapshot, messages, index):
                _bind_task_frame(messages, index, task)
            trial = replace(snapshot, fixed_body=json.dumps(body).encode(),
                            paging_active=True, task_page=task)
            verify_task_carrier(trial, body)
        except (AttributeError, KeyError, TypeError, UnicodeError, ValueError):
            continue
        yield trial


def _immutable_floor(snapshot):
    """Lower bound made of physically invariant system and callable menu bytes."""
    from kernel_working_set_render import _normalize

    body = json.loads(snapshot.fixed_body)
    # Cache projection leaves these rows physically intact. The frame, source,
    # output tuning and every representation of the task can vary.
    body["messages"] = [row for row in body["messages"] if row.get("role") == "system"]
    body = _normalize(body, snapshot)
    floor = {key: body[key] for key in ("messages", "tools") if key in body}
    wire = json.dumps(floor).encode()
    if len(wire) > snapshot.byte_cap:
        proof = MandatoryEnvelopeProof(wire, snapshot.byte_cap, (("fixed", len(wire)),))
        proof.validate()
        return Blocked(ReasonCode.MANDATORY_ENVELOPE_OVER_CAP, len(wire), len(wire),
                       snapshot.byte_cap, proof.breakdown, proof=proof)
    return None


def iter_paged_candidates(snapshot: PreparationSnapshot, *, original_task: bytes,
                          closure_inputs: ClosureInputs) -> Iterator[PagedCandidate | Blocked]:
    """Offer only complete, smaller certified bodies built from the original closure query."""
    from kernel_working_set_prepare import _minimum_completion
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_render import propose_slots
    from kernel_working_set_snapshot import _merge_source
    from kernel_working_set_windows import frozen_plan_windows

    if original_task != closure_inputs.ticket.text.encode():
        return
    closure = build_source_closure(
        closure_inputs.root, closure_inputs.paths, closure_inputs.ticket,
        target_path=(closure_inputs.target_path if isinstance(closure_inputs.target_path, str) else ""),
        parent_sources=closure_inputs.parent_sources,
        join_revisions=tuple(sorted({(slot.identity.path, slot.identity.revision)
                                    for slot in snapshot.sources if slot.capture_ids})),
    ).as_dict()
    if any(path in closure["revisions"] and closure["revisions"][path] != revision
           for path, revision in (*closure_inputs.revisions, *snapshot.current_revisions)):
        return
    # The live source owner binds units before final delivery. Reproduce that
    # binding on the rebuilt plan so a deferral names a real recoverable unit.
    for unit in closure["units"]:
        unit["revision"] = closure["revisions"][unit["path"]]
        unit["unit_handle"] = "unit:" + _sha(json.dumps({
            "path": unit["path"], "start": unit["start_line"], "end": unit["end_line"],
            "revision": unit["revision"], "role": unit.get("role", "statement"),
        }, sort_keys=True).encode())[:32]
    try:
        minimum_modes, release = _minimum_completion(snapshot, propose_slots(snapshot))
        original = release.certificate.snapshot
        joined_slots = list(original.sources)
        proposed, revisions = frozen_plan_windows(SimpleNamespace(_request_source_closure=closure),
            tuple(slot for slot in joined_slots if not slot.capture_ids), dict(original.current_revisions))
        ordinal = max((entry.admission_ordinal for entry in joined_slots), default=0)
        for i, slot in enumerate(proposed, start=ordinal + 1):
            _merge_source(joined_slots, replace(slot, admission_ordinal=i))
        if tuple(joined_slots) != original.sources:
            original = replace(original, sources=tuple(joined_slots), current_revisions=tuple(
                sorted({**dict(original.current_revisions), **revisions}.items())))
            minimum_modes, joined = _minimum_completion(original, propose_slots(original))
            original = joined.certificate.snapshot
    except ValueError:
        # An inapplicable join or renderer cannot prove impossibility.
        return
    source_contents = closure["source_contents"]
    literals = tuple(dict.fromkeys(
        row["token"].encode() for row in closure["lexical_sites"]
        if isinstance(row.get("token"), str) and row["token"]))
    eligible = sorted((slot for slot in original.sources if slot.state != "DUE"
        and not slot.recovery_pin and slot.identity.path in source_contents
        and len(slot.payload) > 1),
        key=lambda slot: (slot.identity.path != closure_inputs.target_path,
                          -len(slot.payload), slot.admission_ordinal))
    seen = set()

    def render(trial, modes, reference):
        candidates = []
        for layout in trial.layouts:
            try:
                proposal = render_assignment(trial, modes, layout)
                if len(proposal.wire) >= reference or proposal.certificate.body_sha256 in seen:
                    continue
                verify_certificate(proposal.wire, proposal.certificate)
            except (TypeError, ValueError, RuntimeError):
                continue
            seen.add(proposal.certificate.body_sha256)
            candidates.append(proposal)
        for proposal in sorted(candidates, key=lambda value: len(value.wire)):
            yield PagedCandidate(proposal, closure, trial.task_page.path if trial.task_page else None)

    base = original
    reference = len(release.wire)
    modes = minimum_modes
    for slot in eligible:
        raw = source_contents[slot.identity.path].encode()
        best = None
        for material in _source_proposals(base, slot, raw, literals):
            pages = (*base.source_pages, material)
            trial = replace(base, paging_active=True, source_pages=pages,
                            page_witnesses=tuple(page.witness for page in pages))
            paged_modes = {**modes, slot.key: DEFERRED}
            for proposal in render(trial, paged_modes, reference):
                if best is None or len(proposal.rendered.wire) < len(best.rendered.wire):
                    best = proposal
                yield proposal
        if best is not None:
            base = best.rendered.certificate.snapshot
            modes = {**modes, slot.key: DEFERRED}
            reference = len(best.rendered.wire)

    for trial_base in (original, base) if base is not original else (original,):
        trial_modes = minimum_modes if trial_base is original else modes
        trial_reference = len(release.wire) if trial_base is original else reference
        for trial in _task_variants(trial_base, original_task):
            yield from render(trial, trial_modes, trial_reference)
    floor = _immutable_floor(snapshot)
    if floor is not None:
        yield floor
