"""Replay HERO-shaped read pressure through the production request seal."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import re
from types import SimpleNamespace

import pytest
from kernel_completion_owner import establish_lean_request_action_contract
from kernel_final_wire_allocation import build_qualified_request
from kernel_measurement import RequestCapture, _read_journal_blob
from kernel_read_admission import note_sealed_request
from kernel_read_receipts import begin_read_attempt, capture_read
from kernel_request_budget import HARD_MAX_REQUEST_BYTES
from kernel_request_evidence_closure import TicketIdentity, build_source_closure
from kernel_request_seal import OwnerPresentation
from kernel_source_delivery import deliver_source
from kernel_stateframe_action_ledger import build_action_context
from kernel_stateframe_framefit5 import _serialize_state_message, build_typed_state
from kernel_working_set_state import observe_response, observe_submission
from kernel_working_set_exact import byte_wall_degrade_enabled
from kernel_working_set_stop import Suspension, WorkingSetSuspended
from probes.react_repair import TOOLS

from test_read_admission_qualification import seal_fixture

SOURCE = "catalog.py"
SIBLING = "dispatch.py"
TASK = 'Task: Review dispatch in anchor.py. Keep the public API stable. Preserve "0" and Unicode λ.'
DEGRADED = "[Source read degraded for request size]\n"
PREFIX = "\nCaptured source prefix:\n"
CURSOR = r"read1:([0-9a-f]{64}):(\d+):(\d+)(?::\d+)?"
BYTE_CAP = HARD_MAX_REQUEST_BYTES
READ_LIMITS = {"max_lines": 1000, "max_chars": 5_000}


class ByteWallRegression(AssertionError):
    """The certified policy search stopped a replay with a fitting mandatory floor."""


def _source(label):
    return "".join(f'# {label} {line:04d} "λ" \\path ' + "abcdefghijklmnop" * 7 + "\n"
                   for line in range(1, 1501)).encode("utf-8")


def _read(path=SOURCE, **arguments):
    return {"path": path, **arguments}


@dataclass
class Replay:
    runtime: SimpleNamespace
    template: dict
    ordinal: int = 0

    def send(self, exchange=()):
        self.ordinal += 1
        rt = self.runtime
        capture = RequestCapture(rt.journal, self.ordinal, f"snapshot-{self.ordinal}")
        rt._frame_budget_request_count = self.ordinal
        rt._active_capture = capture
        rt.current_request_id = rt.owner.current_request_id = capture.request_id
        body = deepcopy(self.template)
        task = body["messages"][1]
        capture._framefit5_task_message = task
        capture._request_source_closure_override = rt._request_source_closure
        frame = build_typed_state([task], rt._framefit_action_context, rt)
        body["messages"][2]["content"] = _serialize_state_message({"state": {"framefit5": frame}})
        body["messages"][-1:-1] = exchange
        tools = body["tools"]
        capture.request_action_contract = establish_lean_request_action_contract(
            rt, body["messages"], tools, request_id=capture.request_id)
        capture.owner_presentation = OwnerPresentation.capture(rt, capture.request_action_contract,
                                                               body["messages"])
        record = build_qualified_request(capture, rt, body, endpoint="http://local/v1", key="")
        observe_submission(rt, capture, record.wire)
        observe_response(rt, capture, disposition="accepted", response_id=f"response-{self.ordinal}")
        note_sealed_request(rt, record.body["messages"], record.body["tools"])
        return record.wire

    def read(self, *requests):
        # Replay captured native results at the post-admission boundary.
        rt = self.runtime
        calls, replies = [], []
        for index, arguments in enumerate(requests):
            path = arguments["path"]
            call_id = f"read-{self.ordinal}-{index}"
            calls.append({"id": call_id, "type": "function", "function": {
                "name": "read", "arguments": json.dumps(arguments)}})
            raw = (rt.owner.root / path).read_bytes()
            page = deliver_source(raw, path, 0, args=arguments)
            attempt = begin_read_attempt(rt, arguments, call_id=call_id, batch_index=index)
            try:
                capture_read(rt, path=path, metadata=page.metadata, payload=page.content,
                             original_page=page.text, source="disk", arguments=arguments)
            finally:
                attempt.finish(page.result_class)
            replies.append({"role": "tool", "tool_call_id": call_id, "content": page.text})
        return [{"role": "assistant", "content": None, "tool_calls": calls}, *replies]


def test_byte_wall_degradation_is_an_explicit_allocator_opt_in():
    assert not byte_wall_degrade_enabled({})
    assert not byte_wall_degrade_enabled({"STATEFRAME_BYTE_WALL_DEGRADE": "off",
                                          "STATEFRAME_WORKING_SET_ALLOCATOR": "on"})
    assert not byte_wall_degrade_enabled({"STATEFRAME_BYTE_WALL_DEGRADE": "on"})
    assert byte_wall_degrade_enabled({"STATEFRAME_BYTE_WALL_DEGRADE": "on",
                                     "STATEFRAME_WORKING_SET_ALLOCATOR": "on"})
    with pytest.raises(ValueError, match="STATEFRAME_BYTE_WALL_DEGRADE"):
        byte_wall_degrade_enabled({"STATEFRAME_BYTE_WALL_DEGRADE": "yes",
                                   "STATEFRAME_WORKING_SET_ALLOCATOR": "on"})


@pytest.fixture
def replay(tmp_path, monkeypatch):
    _, runtime, body, _, _, _ = seal_fixture(tmp_path, monkeypatch, wire_truth=True)
    monkeypatch.setenv("STATEFRAME_A9_BYTE_WALL_RECOVERY", "on")
    monkeypatch.setattr("kernel_request_budget.HARD_MAX_REQUEST_BYTES", BYTE_CAP)
    monkeypatch.setattr("kernel_read_admission.request_byte_cap", lambda: BYTE_CAP)
    body["messages"][1]["content"] = TASK
    body["tools"] = deepcopy(TOOLS)
    (tmp_path / "anchor.py").write_bytes(b"RETRY_LIMIT = 3\n")
    ticket = TicketIdentity("task:bw96", TASK.removeprefix("Task: "))
    plan = build_source_closure(tmp_path, ("anchor.py",), ticket, target_path="anchor.py").as_dict()
    for unit in plan["units"]:
        unit["unit_handle"] = f'anchor:{unit["start_line"]}-{unit["end_line"]}'
    runtime._request_source_closure = plan
    runtime._framefit_action_context = build_action_context(body["messages"][1:2], workspace_root=tmp_path)
    runtime._framefit_action_context["journal_receipt_records"] = []
    return Replay(runtime, body)


def _menu(body):
    # Tool and parameter descriptions can be compacted. Callable schemas must survive.
    def schema(value):
        if isinstance(value, dict):
            return {key: ({name: schema(child) for name, child in item.items()}
                          if key == "properties" else schema(item))
                    for key, item in value.items() if key != "description"}
        if isinstance(value, list):
            return [schema(item) for item in value]
        return value

    return [(tool["function"]["name"], schema(tool["function"]["parameters"]))
            for tool in body["tools"]]


def _check_wire(wire, menu):
    assert len(wire) <= BYTE_CAP
    body = json.loads(wire)
    assert any(message.get("content") == TASK for message in body["messages"] if message["role"] == "user")
    actual_menu = _menu(body)
    read = dict(actual_menu).get("read", {})
    # Continuation must be callable even if every sealed request has the same schema defect.
    assert read.get("properties", {}).get("cursor", {}).get("type") == "string", (
        "Sealed read.cursor must accept a revision-bound cursor string."
    )
    assert actual_menu == menu
    return body


def _offset(raw, line, column):
    lines = raw.decode("utf-8").splitlines(keepends=True)
    assert 1 <= line <= len(lines) and 0 <= column <= len(lines[line - 1])
    return len(("".join(lines[:line - 1]) + lines[line - 1][:column]).encode("utf-8"))


def _cursor_offset(raw, cursor):
    match = re.fullmatch(CURSOR, cursor)
    assert match is not None, cursor
    assert match[1] == hashlib.sha256(raw).hexdigest()
    return _offset(raw, int(match[2]), int(match[3]))


def _route(content, path):
    if content.startswith(DEGRADED):
        notice = content.partition(PREFIX)[0]
        call = re.search(r"read\(([^\n]+)\)\.", notice)
        assert call is not None, notice
        fields = re.findall(r'(\w+)=("(?:[^"\\]|\\.)*"|\d+)', call[1])
        arguments = {name: json.loads(value) for name, value in fields}
        assert arguments["path"] == path
        return arguments
    assert content.startswith(f"[read page] path={path} ")
    match = re.search(r"\bcursor=(" + CURSOR + ")", content.split("\n", 2)[1])
    assert match is not None, content[:400]
    return _read(path, cursor=match[1], **READ_LIMITS)


def _page(content, path, raw, start):
    arguments = _route(content, path)
    end = _cursor_offset(raw, arguments["cursor"])
    if content.startswith(DEGRADED):
        _, marker, payload = content.partition(PREFIX)
        assert marker and payload
    else:
        header, _, payload = content.split("\n", 2)
        match = re.search(r"effective=lines:(\d+)-\d+@(\d+):\d+.*\bbytes=(\d+)", header)
        assert match is not None, header
        line, column, size = map(int, match.groups())
        assert _offset(raw, line, column) == start and len(payload.encode("utf-8")) == size
    assert start < end
    assert payload.encode("utf-8") == raw[start:end]
    return arguments, end


def _reply(body, call_id):
    replies = [message["content"] for message in body["messages"]
               if message.get("role") == "tool" and message.get("tool_call_id") == call_id]
    assert len(replies) == 1, f"Expected one sealed tool reply for {call_id}, got {len(replies)}"
    return replies[0]


def test_estimated_source_first_receipt_keeps_its_certified_ceiling(replay, monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    # A short output reservation leaves ample token headroom. A fallback count
    # must still bind the original byte ceiling in the actual sealed allocation.
    wire = replay.send()
    rt = replay.runtime
    capture = rt._active_capture
    snapshot = capture._working_set_certificate.snapshot
    assert snapshot.source_first and len(wire) <= snapshot.byte_cap
    events = list(map(json.loads, rt.journal.path.read_text().splitlines()))
    budget = next(event for event in reversed(events) if event["kind"] == "request_budget_final_wire"
                  and "max_request_bytes" in event)
    assert budget["measure_method"] == "calibrated_bytes"
    assert budget["max_request_bytes"] == snapshot.byte_cap == BYTE_CAP


@pytest.mark.parametrize("warmup", [2, 7], ids=["after-two-sends", "after-seven-sends"])
def test_over_cap_pages_preserve_exact_wire_and_cursor(replay, tmp_path, warmup, monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    sources = {SOURCE: _source("catalog"), SIBLING: _source("dispatch")}
    for path, raw in sources.items():
        (tmp_path / path).write_bytes(raw)
    # A large authorized envelope followed by a batch of fresh read results
    # reproduces the fixed-envelope and mandatory-source split of the HERO wall.
    replay.template["messages"][0]["content"] += "\n" + "Keep public contracts. " * 2400
    initial = replay.send()
    menu = _menu(json.loads(initial))
    assert [name for name, _ in menu] == [name for name, _ in _menu(replay.template)]
    _check_wire(initial, menu)
    for line in range(1, warmup):
        _check_wire(replay.send(replay.read(_read(SIBLING, start_line=line, end_line=line))), menu)

    batch = replay.read(_read(SOURCE, **READ_LIMITS), _read(SIBLING, start_line=100, **READ_LIMITS))
    # The first sealed body has no native exchange. Conservatively price its
    # actual envelope with the two full tool replies before asking it to fit.
    full = json.loads(initial)
    full["messages"].extend(batch)
    assert len(json.dumps(full).encode("utf-8")) > BYTE_CAP
    try:
        wire = replay.send(batch)
    except WorkingSetSuspended as error:
        suspension = error.suspension
        assert suspension.reason_code.value == "BYTE_POLICY_DOMAIN_EXHAUSTED", suspension.document()
        assert suspension.due_ordinal == warmup + 1
        assert suspension.floor_bytes > suspension.cap == BYTE_CAP and suspension.proof is None
        raise ByteWallRegression(suspension.document()) from error

    body = _check_wire(wire, menu)
    starts = {SOURCE: 0, SIBLING: _offset(sources[SIBLING], 100, 0)}
    sibling_call_id = batch[0]["tool_calls"][1]["id"]
    _page(_reply(body, sibling_call_id), SIBLING, sources[SIBLING], starts[SIBLING])
    for send in range(warmup, warmup + 3):
        pages = [m["content"] for m in body["messages"]
                 if str(m.get("content", "")).startswith(DEGRADED)]
        if send == warmup:
            assert pages, "The over-cap batch must produce an exact degraded page on the sealed wire."
        for content in pages:
            match = re.search(r'\bpath="([^"]+)"', content.partition(PREFIX)[0])
            assert match is not None and match[1] in sources
            path = match[1]
            _page(content, path, sources[path], starts[path])

        reply = _reply(body, f"read-{send}-0")
        arguments, starts[SOURCE] = _page(reply, SOURCE, sources[SOURCE], starts[SOURCE])
        if send < warmup + 2:
            body = _check_wire(replay.send(replay.read(arguments)), menu)
    assert {path: (tmp_path / path).read_bytes() for path in sources} == sources
    _check_revision_reset(replay, tmp_path / SOURCE, sources[SOURCE], arguments, menu)


def test_single_over_cap_fresh_read_reaches_exact_page_recovery(replay, tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    import kernel_endpoint_size
    import kernel_request_budget
    import kernel_working_set_prepare
    from kernel_working_set_prepare import Blocked
    from kernel_working_set_stop import ReasonCode
    fresh_snapshots = []
    prepare = kernel_working_set_prepare.prepare_candidate

    def record_prepare(*args, **kwargs):
        snapshot = args[0]
        if any(slot.state == "DUE" for slot in snapshot.sources):
            fresh_snapshots.append(snapshot)
        return prepare(*args, **kwargs)
    monkeypatch.setattr(kernel_working_set_prepare, "prepare_candidate", record_prepare)
    size = kernel_endpoint_size.resolve_endpoint_size({"STATEFRAME_CONTEXT_TOKENS": "55000"})
    monkeypatch.setattr(kernel_endpoint_size, "ENDPOINT_SIZE", size)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_CONTEXT_TOKENS", size.context_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_PROMPT_TOKEN_BUDGET", size.prompt_budget)
    raw = _source("catalog")
    (tmp_path / SOURCE).write_bytes(raw)
    replay.template["messages"][0]["content"] += "\n" + "Keep public contracts. " * 2475
    initial = replay.send()
    menu = _menu(json.loads(initial))
    _check_wire(initial, menu)

    batch = replay.read(_read(SOURCE, max_lines=1000, max_chars=8_000))
    full = json.loads(initial)
    full["messages"].extend(batch)
    assert len(json.dumps(full).encode("utf-8")) > BYTE_CAP

    # Keep the initial send valid, then make a FULL fresh page too large.
    monkeypatch.setattr(kernel_request_budget, "HARD_MAX_REQUEST_BYTES", 76_800)
    wire = replay.send(batch)
    body = _check_wire(wire, menu)
    call_id = batch[0]["tool_calls"][0]["id"]
    reply = _reply(body, call_id)
    assert reply.startswith(DEGRADED), "The single over-cap read must recover as an exact page."
    _page(reply, SOURCE, raw, 0)
    # The ordinary allocator may now recover before producing a refusal. Reprice
    # the same admitted read with owner permission withheld: then a FULL carrier
    # is mandatory and the small-context stop must carry a real byte proof.
    from dataclasses import replace
    from kernel_working_set_live import allocator_context_floor
    snapshot = fresh_snapshots[0]
    assert snapshot.recovery_allowed and snapshot.recovery_owner_allowed
    frozen = replace(snapshot, recovery_owner_allowed=False)
    blocked = prepare(frozen)
    assert isinstance(blocked, Blocked)
    assert blocked.reason is ReasonCode.FLOOR_INFEASIBLE
    assert blocked.floor_bytes > blocked.cap
    assert frozen.context_limit == size.context_tokens
    assert allocator_context_floor(frozen, blocked, size=size) is not None
    assert blocked.proof is not None
    blocked.proof.validate()
    assert blocked.proof.evidence().mandatory_bytes > blocked.proof.byte_cap == blocked.cap


def _check_revision_reset(replay, path, raw, old_arguments, menu):
    # Change only the test workspace. A stale cursor must reach the model as a
    # typed observation before the next read starts the new revision at byte 0.
    revised = b"# New revision\n" + raw
    path.write_bytes(revised)
    stale_call = f"read-{replay.ordinal}-0"
    stale = _check_wire(replay.send(replay.read(old_arguments)), menu)
    assert _reply(stale, stale_call).startswith("READ_CURSOR_STALE:")
    fresh_call = f"read-{replay.ordinal}-0"
    fresh = _check_wire(replay.send(replay.read(_read(**READ_LIMITS))), menu)
    arguments, end = _page(_reply(fresh, fresh_call), SOURCE, revised, 0)
    assert arguments["cursor"] != old_arguments["cursor"]
    next_call = f"read-{replay.ordinal}-0"
    following = _check_wire(replay.send(replay.read(arguments)), menu)
    _page(_reply(following, next_call), SOURCE, revised, end)


def test_revision_change_restarts_exact_wire_pages(replay, tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    path = tmp_path / SOURCE
    raw = _source("catalog")
    path.write_bytes(raw)
    menu = _menu(json.loads(replay.send()))
    first_call = f"read-{replay.ordinal}-0"
    first = _check_wire(replay.send(replay.read(_read(**READ_LIMITS))), menu)
    arguments, end = _page(_reply(first, first_call), SOURCE, raw, 0)
    second_call = f"read-{replay.ordinal}-0"
    second = _check_wire(replay.send(replay.read(arguments)), menu)
    arguments, _ = _page(_reply(second, second_call), SOURCE, raw, end)
    _check_revision_reset(replay, path, raw, arguments, menu)


def test_mandatory_floor_overflow_returns_exact_typed_evidence(replay, monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "off")
    system = replay.template["messages"][0]
    system["content"] += "mandatory runtime rules " * 4000
    with pytest.raises(WorkingSetSuspended) as caught:
        replay.send()
    assert replay.runtime._active_capture.qualified_request is None
    outcome = caught.value.outcome()
    assert outcome["result"] == "BLOCKED" and outcome["resumable"] is True
    assert outcome["accepted"] is outcome["certified"] is False
    suspension = Suspension.from_document(outcome["suspension"])
    assert suspension.violated_limits == ("serialized_bytes",)
    proof = suspension.proof
    assert proof is not None and suspension.minimum_policy_candidate_ref
    blob = _read_journal_blob(replay.runtime.journal.path, suspension.minimum_policy_candidate_ref)
    wire = json.loads(blob).encode("utf-8")
    assert len(wire) == proof.mandatory_bytes > proof.byte_cap == BYTE_CAP
    assert hashlib.sha256(wire).hexdigest() == proof.body_sha256
    body = json.loads(wire)
    assert system in body["messages"]
    assert any(message.get("content") == TASK for message in body["messages"] if message["role"] == "user")
    assert [name for name, _ in _menu(body)] == [name for name, _ in _menu(replay.template)]
