"""The rank-three seam, native continuation dispatch, and durable paging authority."""
import ast
import inspect
import json
import sys
import textwrap
from dataclasses import replace
from types import SimpleNamespace

import pytest
from kernel_read_admission import note_sealed_request, remaining_allowance
from kernel_read_exec import dispatch_live_read, dispatch_certified_task_page_read
from kernel_read_receipts import begin_read_attempt, capture_read, finish_pending
from kernel_request_evidence_closure import (
    TicketIdentity,
    build_source_closure,
    source_revision,
)
from kernel_request_source_window import (
    source_delivery_satisfied,
    verify_final_source_delivery,
)
from kernel_source_delivery import deliver_source, read_page_header_reserve
from kernel_working_set_live import (
    read_admission_floor,
    read_admission_slot,
    read_admission_snapshot,
)
from kernel_working_set_paging import (
    ClosureInputs,
    PagedCandidate,
    iter_paged_candidates,
)
from kernel_working_set_prepare import Blocked, prepare_candidate
from kernel_working_set_proof import CertificateError, verify_certificate
from kernel_working_set_snapshot import freeze_preparation
from kernel_working_set_state import (
    WorkingSetState,
    observe_response,
    observe_submission,
    reconstruct,
    record_response,
    record_submission,
)
from test_read_admission_qualification import seal_fixture


def _context(tmp_path, monkeypatch, text, paths, *, stub_admission_measure=True):
    capture, runtime, body, _, _, tools = seal_fixture(tmp_path, monkeypatch)
    ticket = TicketIdentity("task:a9-paging", text)
    capture.ticket_identity = {**ticket.as_dict(),
        "retrieval_ticket_sha256": ticket.sha256, "model_brief_ticket_sha256": ticket.sha256}
    runtime.owner.task_row["_authorized_ticket"] = text
    body["messages"][1]["content"] = "Task: " + text
    from kernel_stateframe_framefit5 import _serialize_state_message, _state_payload
    payload, state = _state_payload(body["messages"][2])
    state["framefit5"]["owner_protocol"] = {"admitted_actions": ["read"]}
    body["messages"][2]["content"] = _serialize_state_message(payload)
    tools[0]["function"]["parameters"]["properties"].update({
        "cursor": {"type": "string"}, "max_chars": {"type": "integer"},
        "start_line": {"type": "integer"}, "end_line": {"type": "integer"}})
    inputs = ClosureInputs(tmp_path, paths, ticket, paths[0] if paths else None, {}, ())
    closure = build_source_closure(tmp_path, paths, ticket, target_path=paths[0] if paths else "").as_dict()
    runtime._request_source_closure = closure
    # Exact-token authority is the upstream writer's interface. The fixture
    # supplies a deterministic measure for both preparation and native reads.
    if stub_admission_measure:
        from kernel_working_set_prepare import Measurement
        monkeypatch.setattr("kernel_working_set_live.read_admission_measure",
                            lambda _: lambda wire: Measurement(20, 20, "tokenize", "fixture"))
    return capture, runtime, body, tools, inputs


def _choose(snapshot, inputs, *, wire_limit=None):
    wire_limit = snapshot.byte_cap if wire_limit is None else wire_limit
    return next(proposal for proposal in iter_paged_candidates(
        snapshot, original_task=inputs.ticket.text.encode(), closure_inputs=inputs)
        if isinstance(proposal, PagedCandidate) and len(proposal.rendered.wire) <= wire_limit)


def _submit(capture, runtime, proposal):
    rendered = proposal.rendered
    capture._working_set_certificate = rendered.certificate
    body = json.loads(rendered.wire)
    capture.qualified_request = SimpleNamespace(body=body, wire=rendered.wire)
    runtime._request_source_closure = dict(proposal.closure)
    note_sealed_request(runtime, body["messages"], body["tools"])
    observe_submission(runtime, capture, rendered.wire, transport_attempt_id="attempt")


def _inflight(runtime, arguments, *, call="read-page"):
    runtime.native_batch = SimpleNamespace(inflight={"id": call, "type": "function",
        "function": {"name": "read", "arguments": json.dumps(arguments)}}, origin=call)
    return begin_read_attempt(runtime, arguments, call_id=call)


@pytest.fixture
def certified_task_read(tmp_path, monkeypatch):
    (tmp_path / "source.py").write_text("x = 1\n")
    task = "Review the task. " + "a" * 14_000
    capture, runtime, body, _, inputs = _context(tmp_path, monkeypatch, task, ("source.py",))
    snapshot = freeze_preparation(body, runtime, request_id=capture.request_id, byte_cap=9000)
    assert isinstance(prepare_candidate(snapshot), Blocked)
    chosen = _choose(snapshot, inputs)
    _submit(capture, runtime, chosen)
    observe_response(runtime, capture, response_id="accepted", disposition="accepted",
                     transport_attempt_id="attempt")
    carrier = capture.qualified_request.body["messages"][1]["content"]
    assert carrier.startswith("Task: [Authorized task page]")
    cursor = carrier.split("cursor=", 1)[1].split('"')[1]
    return runtime, {"path": chosen.task_handle, "cursor": cursor, "max_chars": 750}


def test_recovery_keeps_the_accepted_working_set_page_cursor(tmp_path, certified_task_read):
    from kernel_read_exec import execute_read

    runtime, arguments = certified_task_read
    canonical = arguments["path"]
    bare = canonical[1:]
    result, text, content = execute_read(
        tmp_path, tmp_path / bare, bare, bare, 0, args={**arguments, "path": bare},
        measurement=runtime, step=1,
    )
    assert result == "MISSING" and content is None
    assert f'path="{canonical}" and the same read arguments' in text


def _run_native_read_route(runtime, args, *, wiring=None, tool="read"):
    """Run the work loop's native visibility check, gate, and read branch."""
    from probes import react_repair

    tree = ast.parse(textwrap.dedent(inspect.getsource(react_repair.work)))
    gates = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
             and node.name in {"_hook_gate", "_hook_gate_route", "_hook_gate_current"}]
    unit_check, = (node for node in ast.walk(tree) if isinstance(node, ast.If)
        and ast.unparse(node.test) == "_unit is not None"
        and ast.unparse(node.body[0]) == "_unit_refusal = _unit.authorize_tool(_name)")
    read_route, = (node for node in ast.walk(tree) if isinstance(node, ast.If)
        and ast.unparse(node.test) == "line.startswith('read ')"
        and any(isinstance(statement, ast.Try) for statement in node.body))
    route = ast.parse(
        "def run_route(_pending_hook_action=None):\n"
        "    for _ in (0,):\n"
        "        _unit_module = sys.modules.get('kernel_unit_policy')\n"
        "        _unit = _unit_module.active() if _unit_module is not None else None\n"
        "        msgs.append(_tool_reply_for_call(msgs, tool_call_id, obs))\n"
    ).body[0]
    loop = route.body[0]
    loop.body[2:2] = [unit_check, *read_route.body]
    route.body[:0] = gates
    call_id = "read-page"
    _inflight(runtime, args, call=call_id)
    messages = [{"role": "assistant", "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": tool, "arguments": json.dumps(args)},
    }]}]
    runtime.observe = lambda *_: None
    scope = {**vars(react_repair), "_hook_wiring_for_run": wiring,
             "_name": tool, "_args": args, "tool_call_id": call_id, "toolcall_mode": True,
             "root": runtime.owner.root, "measurement": runtime, "msgs": messages,
             "bolt": SimpleNamespace(receipt=lambda *a, **k: None),
             "begin_read_attempt": begin_read_attempt, "_finish_read_attempt": finish_pending,
             "line": f"read {args['path']}"}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[route], type_ignores=[])),  # noqa: S102
                 react_repair.__file__, "exec"), scope)
    scope["run_route"]()
    assert messages[-1]["role"] == "tool"
    return messages[-1]["content"]


def test_certified_task_continuation_obeys_read_hook(
        tmp_path, monkeypatch, certified_task_read):
    from kernel_hook_exec import EventResult, HookRunner
    from kernel_hook_wiring import HookWiring
    from kernel_hooks import create_bundle, load_hook_files

    runtime, args = certified_task_read
    config = tmp_path / "hooks.json"
    config.write_text(json.dumps({"schema": "stateframe-hooks/1", "hooks": [{
        "name": "read_guard", "event": "pre_tool", "tools": ["read"],
        "argv": [sys.executable, "-c", "raise SystemExit(2)"],
    }]}))
    hooks = load_hook_files([config], shell_network="none", repo=tmp_path)
    create_bundle(hooks, tmp_path / "hook-bundle")
    wiring = HookWiring(tmp_path, hooks, {"repo": str(tmp_path), "run_identity_seed": "seed",
        "tool_settings": {"shell_network": "none"}, "hooks": {"start_context": []}},
        replay=lambda: False)
    wiring.bind(tmp_path, {"files": {"source.py": "x = 1\n"}}, set(), None, runtime)
    calls = []

    def deny(self, event, **kwargs):
        calls.append((event, kwargs["data"]))
        return EventResult("deny", "read_guard", "HOOK_DENIED", "blocked", (), ())

    monkeypatch.setattr(HookRunner, "run_event", deny)
    try:
        reply = _run_native_read_route(runtime, args, wiring=wiring)
        assert reply == "REFUSED HOOK_DENIED: read_guard: blocked"
        assert len(calls) == 1
        event, data = calls[0]
        assert event == "pre_tool"
        assert data["tool"] == "read" and data["args"] == args
        assert not hasattr(runtime, "_read_admission_state")
    finally:
        wiring.close()
        (tmp_path / "hook-bundle/0").chmod(0o700)
        (tmp_path / "hook-bundle").chmod(0o700)


def test_subframe_can_read_certified_task_continuation(monkeypatch, certified_task_read):
    import kernel_unit_policy
    from test_unit_policy import make_spec

    runtime, args = certified_task_read
    policy = kernel_unit_policy.UnitPolicy(make_spec())
    monkeypatch.setattr(kernel_unit_policy, "active", lambda: policy)
    assert not policy.visible(args["path"])
    reply = _run_native_read_route(runtime, args)
    assert reply.startswith(f"[read page] path={args['path']} "), reply
    assert reply.split("\n", 2)[-1].startswith("aaaa")
    fake = "@stateframe-task-" + "0" * 64
    assert _run_native_read_route(runtime, {**args, "path": fake}).startswith("REFUSED HIDDEN_PATH")
    assert _run_native_read_route(runtime, args, tool="grep").startswith("REFUSED HIDDEN_PATH")
    monkeypatch.setattr(runtime._active_capture, "_working_set_certificate", None)
    assert _run_native_read_route(runtime, args).startswith("REFUSED HIDDEN_PATH")
    assert getattr(runtime, "read_capture_ledger", None) is None


@pytest.mark.parametrize("paging", [False, True])
def test_read_ascii_line_from_latin1_file(tmp_path, monkeypatch, paging):
    cap = 100_000
    task = "Inspect the source. " + "a" * 105_000
    capture, runtime, body, tools, inputs = _context(tmp_path, monkeypatch, task, ())
    if paging:
        snapshot = freeze_preparation(body, runtime, request_id=capture.request_id, byte_cap=cap)
        assert isinstance(prepare_candidate(snapshot), Blocked)
        _submit(capture, runtime, _choose(snapshot, inputs, wire_limit=9000))
        observe_response(runtime, capture, response_id="accepted", disposition="accepted",
                         transport_attempt_id="attempt")
        body = capture.qualified_request.body
    else:
        body["messages"][1]["content"] = "Task: inspect the source."
        note_sealed_request(runtime, body["messages"], tools)
    monkeypatch.setattr("kernel_read_admission.request_byte_cap", lambda: cap)
    path = "latin1.py"
    (tmp_path / path).write_bytes(b"# coding: latin-1\n# caf\xe9\nVALUE = 7\n")
    args = {"path": path, "start_line": 3, "end_line": 3}
    _inflight(runtime, args)
    assert read_admission_snapshot(runtime, body["messages"], byte_cap=cap).paging_active is paging
    assert remaining_allowance(runtime, body["messages"]) >= 81_000

    outcome, reply, _, delivery = dispatch_live_read(
        tmp_path, tmp_path / path, path, path, 2, args=args, measurement=runtime,
        step=2, bolt=SimpleNamespace(receipt=lambda *a, **k: None), policy=None,
        resolved_path=path, visible_messages=body["messages"])

    assert outcome == "OK", (reply, delivery)
    assert reply.split("\n", 2)[-1].startswith("VALUE = 7\n")
    identity = runtime.read_capture_ledger.all()[-1].identity
    assert identity.lossy_span is not None
    assert identity.byte_start is identity.byte_end is None


def test_paged_admission_can_shorten_a_lossy_line(tmp_path, monkeypatch, certified_task_read):
    runtime, _ = certified_task_read
    messages = runtime._active_capture.qualified_request.body["messages"]
    path = "latin1.py"
    raw = b"# coding: latin-1\n# caf\xe9 " + b"x" * 6000 + b"\n"
    (tmp_path / path).write_bytes(raw)
    args = {"path": path, "start_line": 2, "end_line": 2}
    _inflight(runtime, args)
    floor = read_admission_snapshot(runtime, messages, byte_cap=9000)
    cap = len(read_admission_floor(floor).wire) + 1200
    assert cap < floor.byte_cap
    monkeypatch.setattr("kernel_read_admission.request_byte_cap", lambda: cap)

    outcome, reply, _, delivery = dispatch_live_read(
        tmp_path, tmp_path / path, path, path, 1, args=args, measurement=runtime,
        step=2, bolt=SimpleNamespace(receipt=lambda *a, **k: None), policy=None,
        resolved_path=path, visible_messages=messages)

    assert outcome == "OK", (reply, delivery)
    cursor = delivery["next_cursor"]
    assert cursor
    identity = runtime.read_capture_ledger.all()[-1].identity
    assert identity.lossy_span is not None and identity.lossy_span.last_column > 0
    assert identity.byte_start is identity.byte_end is None
    clipped = reply.split("\n", 2)[-1][:delivery["shown_chars"]]
    rest = deliver_source(raw, path, 0, args={"cursor": cursor})
    assert rest.result_class == "OK"
    assert clipped + rest.content == raw.decode("utf-8", errors="replace").splitlines(True)[1]


def test_paged_recovery_advances_and_preserves_edit_authority(tmp_path, monkeypatch):
    from kernel_edit_admission import admit_unit_edit

    prefix = "text = '" + "λ" * 2000 + " "
    raw = (prefix + "TARGET_LITERAL " + "é" * 3200 + "'\n").encode()
    path = "source.py"
    (tmp_path / path).write_bytes(raw)
    capture, runtime, body, tools, inputs = _context(
        tmp_path, monkeypatch, "Update `TARGET_LITERAL` in source.py.", (path,))
    args = {"path": path}
    native = deliver_source(raw, path, 0, args=args)
    resident = capture_read(runtime, path=path, metadata=native.metadata,
                            payload=native.content, original_page=native.text,
                            source="disk", arguments=args)
    obligation, = runtime.working_set_state.active_obligations()
    record_submission(runtime, request_id="seed", body_sha256="a" * 64,
                      modes={obligation.obligation_id: "F"})
    record_response(runtime, request_id="seed", response_id="seed-response",
                    body_sha256="a" * 64, disposition="accepted")
    snapshot = freeze_preparation(body, runtime, request_id=capture.request_id, byte_cap=12_000)
    snapshot = replace(snapshot, protected_paths=(path,))
    refused = prepare_candidate(snapshot)
    assert isinstance(refused, Blocked)
    chosen = _choose(snapshot, inputs)
    rendered = chosen.rendered
    witness = next(w for w in rendered.certificate.page_witnesses
                   if w.parent_slot_id == obligation.obligation_id)
    assert witness.byte_start == len(prefix.encode())
    assert witness.next_cursor and witness.byte_start < witness.byte_end
    assert b"TARGET_LITERAL" in raw[witness.byte_start:witness.byte_end]
    assert verify_certificate(rendered.wire, rendered.certificate)
    assert sum(dict(rendered.section_breakdown).values()) == len(rendered.wire)
    with pytest.raises(CertificateError):
        verify_certificate(rendered.wire, replace(rendered.certificate,
            page_witnesses=(replace(witness, byte_end=witness.byte_end + 1),)))

    # Partial pages carry independent byte witnesses. The normal closure
    # still declares missing whole-line evidence and supplies a real read.
    wire_body = json.loads(rendered.wire)
    carrier = next(w for w in rendered.certificate.witnesses if w.slot_id == witness.parent_slot_id)
    physical_page = wire_body["messages"][carrier.message_index]["content"].split("\n", 4)[-1]
    assert physical_page.encode() == raw[witness.byte_start:witness.byte_end]
    closure = {**chosen.closure, "deferred_paths": [path]}
    receipt = verify_final_source_delivery(closure, wire_body["messages"], payload=rendered.wire)
    assert source_delivery_satisfied(receipt), json.dumps(receipt, indent=2)
    assert not receipt["delivery_proofs"].get(path)
    admitted, reason, _ = admit_unit_edit(wire_body["messages"], path=path, source=raw,
        request_id=capture.request_id, legacy_complete=lambda _: False)
    assert not admitted and reason == "incomplete_view"
    _submit(capture, runtime, chosen)
    assert runtime.working_set_state.paging_layout is None
    observe_response(runtime, capture, response_id="wrong", disposition="accepted",
                     transport_attempt_id="other-attempt")
    assert runtime.working_set_state.paging_layout is None
    observe_response(runtime, capture, response_id="adopted", disposition="accepted",
                     transport_attempt_id="attempt")
    assert runtime.working_set_state.paging_layout == rendered.certificate.layout
    assert runtime.working_set_state.active_obligations()[0].capture_ids == (resident.capture_id,)
    assert runtime.working_set_state.active_obligations()[0].state == "RESIDENT"

    # Replay the accepted layout before the live continuation is dispatched.
    checkpoint = json.loads(json.dumps(runtime.working_set_state.checkpoint()))
    rows = map(json.loads, runtime.journal.path.read_text().splitlines())
    assert reconstruct(rows).checkpoint() == checkpoint
    runtime.working_set_state = WorkingSetState.from_checkpoint(checkpoint)
    read_args = {"path": path, "cursor": witness.next_cursor}
    scope = _inflight(runtime, read_args)
    floor = read_admission_snapshot(runtime, wire_body["messages"], byte_cap=12_000)
    assert floor.paging_active and len(read_admission_floor(floor).wire) <= 12_000
    unbounded = deliver_source(raw, path, 0, args=read_args)
    assert unbounded.metadata["byte_length"] > 3000
    max_chars = read_page_header_reserve(path, witness.revision) + 354
    expected = deliver_source(raw, path, 0, args={**read_args, "max_chars": max_chars})
    assert expected.metadata["byte_length"] == 708
    slot = read_admission_slot(expected, path=path, arguments=read_args,
                               ordinal=max(s.admission_ordinal for s in floor.sources) + 1)
    carry_cap = len(read_admission_floor(floor, ((slot, "read-page"),)).wire)
    monkeypatch.setattr("kernel_read_admission.request_byte_cap", lambda: carry_cap)
    bolt = SimpleNamespace(receipt=lambda *args, **kwargs: None)
    outcome, observation, _, delivery = dispatch_live_read(
        tmp_path, tmp_path / path, path, path, 0, args=read_args, measurement=runtime,
        step=2, bolt=bolt, policy=None, resolved_path=path, visible_messages=wire_body["messages"])
    assert outcome == "OK", (observation, delivery)
    scope.finish(outcome)
    actual = runtime.read_capture_ledger.all()[-1].identity
    assert actual.byte_start == witness.byte_end < actual.byte_end
    assert actual.byte_end - actual.byte_start == 708
    assert actual.revision == resident.identity.revision
    assert actual.payload_sha256 == source_revision(raw[actual.byte_start:actual.byte_end]).split(":")[1]
    assert actual != resident.identity
    remaining = raw[actual.byte_end:]
    if remaining:
        next_page = deliver_source(raw, path, 0, args={"path": path, "cursor": delivery["next_cursor"]})
        assert next_page.content.encode() == remaining
    head_page = deliver_source(raw, path, 0, args={
        "path": path, "max_chars": read_page_header_reserve(path, witness.revision) + len(prefix)})
    actual_page = observation.split("\n", 2)[-1].encode()
    assert head_page.content.encode() + physical_page.encode() + actual_page + remaining == raw

    count = len(runtime.read_capture_ledger.all())
    (tmp_path / path).write_bytes(raw + b"\n")
    stale_scope = _inflight(runtime, read_args, call="stale")
    stale, _, _, _ = dispatch_live_read(
        tmp_path, tmp_path / path, path, path, 0, args=read_args, measurement=runtime,
        step=3, bolt=bolt, policy=None, resolved_path=path, visible_messages=wire_body["messages"])
    stale_scope.finish(stale)
    assert stale == "READ_CURSOR_STALE"
    assert len(runtime.read_capture_ledger.all()) == count


def test_task_handle_dispatches_from_certified_wire_and_guarantees_only_immutable_floor(
        tmp_path, monkeypatch):
    task = "Keep the ticket verbatim. " + "é" * 5000 + " end"
    (tmp_path / "source.py").write_text("x = 1\n")
    capture, runtime, body, _, inputs = _context(tmp_path, monkeypatch, task, ("source.py",))
    snapshot = freeze_preparation(body, runtime, request_id=capture.request_id, byte_cap=9000)
    assert isinstance(prepare_candidate(snapshot), Blocked)
    chosen = _choose(snapshot, inputs)
    assert chosen.task_handle is not None
    _submit(capture, runtime, chosen)
    assert dispatch_certified_task_page_read(capture, {"path": chosen.task_handle}, runtime=runtime) is None
    observe_response(runtime, capture, response_id="adopted", disposition="accepted",
                     transport_attempt_id="attempt")
    rendered = chosen.rendered
    wire_body = json.loads(rendered.wire)
    native = next(row["content"] for row in wire_body["messages"]
                  if "[Authorized task page]" in str(row.get("content")))
    cursor = native.split("cursor=", 1)[1].split('"')[1]
    args = {"path": chosen.task_handle, "cursor": cursor, "max_chars": 750}
    _inflight(runtime, args)
    result = dispatch_certified_task_page_read(capture, args, runtime=runtime)
    assert result is not None
    status, observation, metadata = result
    assert status == "OK", result
    start, end = metadata["byte_start"], metadata["byte_end"]
    assert 0 < start < end
    assert observation.endswith(task.encode()[start:end].decode())
    assert getattr(runtime, "read_capture_ledger", None) is None
    assert not runtime.working_set_state.active_obligations()

    from kernel_working_set_paging import verified_task_page_path
    assert verified_task_page_path(capture, wire_body, rendered.wire, task) == chosen.task_handle
    assert verified_task_page_path(capture, wire_body, rendered.wire, task + "!") is None
    wire_body["messages"][0]["content"] += " changed"
    assert verified_task_page_path(capture, wire_body, json.dumps(wire_body).encode(), task) is None

    floor, = (proposal for proposal in iter_paged_candidates(
        replace(snapshot, byte_cap=12), original_task=task.encode(), closure_inputs=inputs)
        if isinstance(proposal, Blocked))
    assert isinstance(floor, Blocked)
    floor.proof.validate()
    stripped = json.loads(floor.proof.mandatory_wire)
    assert stripped["messages"] == [body["messages"][0]]
    assert stripped["tools"] == body["tools"]


def test_join_rebuilds_from_original_scope_and_binds_revisions(tmp_path):
    paths = tuple(f"{i:02}.py" for i in range(13))
    for path in paths:
        (tmp_path / path).write_text(f"value = {int(path[:2])}\n")
    ticket = TicketIdentity("task:join", "Check the selected files.")
    baseline = build_source_closure(tmp_path, paths, ticket, target_path=paths[0]).as_dict()
    last = paths[-1]
    current = source_revision((tmp_path / last).read_bytes())
    assert last not in baseline["paths"]
    joined = build_source_closure(tmp_path, paths, ticket, target_path=paths[0],
                                  join_revisions=((last, current),)).as_dict()
    assert joined["paths"][:2] == [paths[0], last]
    stale = build_source_closure(tmp_path, paths, ticket, target_path=paths[0],
                                  join_revisions=((last, current + "0"),)).as_dict()
    assert stale == baseline


def test_join_consumes_three_live_reads_and_partitions_release_plan(tmp_path, monkeypatch):
    from kernel_request_source_window import bound_runtime_sources

    paths = tuple(f"mod_{i:02}.py" for i in range(13))
    for i, path in enumerate(paths):
        (tmp_path / path).write_text(f"def item_{i}():\n    return {i}\n")
    capture, runtime, body, tools, inputs = _context(
        tmp_path, monkeypatch, "Check the selected files.", paths)
    runtime.target = tmp_path / paths[0]
    monkeypatch.setattr("kernel_request_source_window.editable_product_paths", lambda _: paths)
    baseline = bound_runtime_sources(json.loads(json.dumps(body["messages"])), runtime,
                                     max_request_bytes=12_000, tools=tools)["closure"]
    assert paths[-1] not in baseline["paths"]
    assert set(baseline["revisions"]) == set(baseline["paths"])
    record_submission(runtime, request_id="wall", body_sha256="b" * 64, modes={},
                      transport_attempt_id="page-attempt", paging_layout="plain")
    record_response(runtime, request_id="wall", response_id="page-response", body_sha256="b" * 64,
                    disposition="accepted", transport_attempt_id="page-attempt")
    capture.qualified_request = SimpleNamespace(body=body, wire=json.dumps(body).encode())
    note_sealed_request(runtime, body["messages"], tools)
    calls = [{"id": path, "type": "function", "function": {"name": "read",
              "arguments": json.dumps({"path": path})}} for path in paths[-3:]]
    runtime.native_batch = SimpleNamespace(origin="join")
    bolt = SimpleNamespace(receipt=lambda *a, **k: None)
    for i, call in enumerate(calls):
        path = call["id"]
        runtime.native_batch.inflight = call
        runtime.native_batch.pending = calls[i + 1:]
        args = json.loads(call["function"]["arguments"])
        scope = begin_read_attempt(runtime, args, call_id=path)
        result, _, _, _ = dispatch_live_read(
            tmp_path, tmp_path / path, path, path, 0, args=args, measurement=runtime,
            step=2, bolt=bolt, policy=None, resolved_path=path, visible_messages=body["messages"])
        assert result == "OK", (path, result)
        scope.finish(result)
    assert [item.identity.path for item in runtime.read_capture_ledger.all()] == list(paths[-3:])
    joined = bound_runtime_sources(json.loads(json.dumps(body["messages"])), runtime,
                                   max_request_bytes=12_000, tools=tools)["closure"]
    assert tuple(joined["paths"][:4]) == (inputs.target_path, *paths[-3:])
    assert len(runtime._request_source_closure_cache) == 2


def test_checkpoint_restores_accepted_paging_and_rebuilds_same_wire(tmp_path, monkeypatch):
    import contextvars
    import kernel_checkpoint as checkpoint
    from kernel_working_set_allocator import DEFERRED, FULL
    from kernel_working_set_render import render_assignment

    task = "Read the task continuation. " + "λ" * 5000
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "source.py").write_text("x = 1\n")
    capture, runtime, body, _, inputs = _context(fixture, monkeypatch, task, ("source.py",))
    snapshot = freeze_preparation(body, runtime, request_id=capture.request_id, byte_cap=9000)
    proposal = _choose(snapshot, inputs)
    _submit(capture, runtime, proposal)
    observe_response(runtime, capture, response_id="answer", disposition="accepted",
                     transport_attempt_id="attempt")
    certificate = proposal.rendered.certificate
    run = tmp_path / "run"
    run.mkdir()
    frame = SimpleNamespace(f_code=test_checkpoint_restores_accepted_paging_and_rebuilds_same_wire.__code__,
                            f_lineno=1, f_locals={
                                "step": 2, "certificate": certificate,
                                "working_set": runtime.working_set_state,
                            })
    monkeypatch.setenv("STATEFRAME_CHECKPOINT_LEGACY_DIRECT_ENGINE", "1")
    monkeypatch.delenv(checkpoint.RESTORE_ENV, raising=False)
    monkeypatch.setattr(checkpoint, "_is_state_module", lambda *_: False)
    monkeypatch.setattr(checkpoint, "_context_items", lambda: [])
    monkeypatch.setattr(checkpoint.contextvars, "copy_context", contextvars.Context)
    monkeypatch.setattr(checkpoint, "install_continuous_clock", lambda _: None)
    monkeypatch.setattr(checkpoint, "_STATE", {})
    monkeypatch.setattr(checkpoint, "_SIGNING_KEY", [])
    monkeypatch.setattr(checkpoint, "_SECRETS", [])
    monkeypatch.setattr(checkpoint, "_SCANS", {})
    checkpoint.register_signing_key(b"a9-test-checkpoint-key-0123456789")
    launch = run / "task.json"
    assert not checkpoint.restore_point(frame, launch)
    saved = checkpoint.save(frame, 2, run)
    frame.f_locals["working_set"] = WorkingSetState()
    frame.f_locals["certificate"] = None
    monkeypatch.setenv(checkpoint.RESTORE_ENV, str(saved))
    assert checkpoint.restore_point(frame, launch)
    events = [json.loads(line) for line in (run / "checkpoints/events.jsonl").read_text().splitlines()]
    assert any(event["event"] == "checkpoint_restored" for event in events)
    assert frame.f_locals["working_set"].checkpoint() == runtime.working_set_state.checkpoint()
    restored = frame.f_locals["certificate"]
    modes = {"FULL": FULL, "DEFERRED": DEFERRED}
    resumed = render_assignment(restored.snapshot,
                                {key: modes[mode] for key, mode in restored.assignment},
                                restored.layout)
    assert resumed.wire == proposal.rendered.wire
    assert verify_certificate(resumed.wire, restored)


@pytest.mark.parametrize(("duplicate_task", "over_proxy", "tokenizer_unavailable"), [
    (False, False, False), (True, False, False),
    (False, True, False), (False, True, True),
], ids=[
    "hard-cap", "hard-cap-duplicate", "exact-over-proxy", "exact-over-proxy-tokenizer-unavailable",
])
def test_stitched_rank_three_seals_and_dispatches_task_page(
        tmp_path, monkeypatch, duplicate_task, over_proxy, tokenizer_unavailable):
    from kernel_completion_owner import establish_lean_request_action_contract
    from kernel_final_wire_allocation import build_qualified_request
    from kernel_request_diet import RequestTokenMeter
    from kernel_request_seal import OwnerPresentation
    from kernel_working_set_stop import WorkingSetSuspended

    (tmp_path / "source.py").write_text("x = 1\n")
    task = "Read the task continuation. " + ("😀" * 16_384 if over_proxy else "λ" * 5000)
    capture, runtime, body, tools, inputs = _context(
        tmp_path, monkeypatch, task, ("source.py",), stub_admission_measure=not over_proxy)
    if duplicate_task:
        from kernel_stateframe_framefit5 import _serialize_state_message, _state_payload

        payload, state = _state_payload(body["messages"][2])
        state["objective"] = {"public_requirements": task, "unique": "Keep the existing check."}
        body["messages"][2]["content"] = _serialize_state_message(payload)
    runtime.target = tmp_path / "source.py"
    capture._request_source_closure_override = runtime._request_source_closure
    capture.request_action_contract = establish_lean_request_action_contract(
        runtime, body["messages"], tools, request_id=capture.request_id)
    capture.owner_presentation = OwnerPresentation.capture(
        runtime, capture.request_action_contract, body["messages"])
    byte_cap = 82_026 if over_proxy else 9000
    monkeypatch.setattr("kernel_request_source_window.editable_product_paths", lambda _: inputs.paths)
    from kernel_working_set_shadow import freeze_shadow

    def freeze_with_test_cap(*args, **kwargs):
        if kwargs["request_id"] == "read-admission":
            return freeze_shadow(*args, **kwargs)
        return freeze_preparation(body, runtime, request_id=capture.request_id, byte_cap=byte_cap,
                                  source_first=kwargs.get("source_first", False))

    monkeypatch.setattr("kernel_working_set_shadow.freeze_shadow", freeze_with_test_cap)
    monkeypatch.setenv("STATEFRAME_A9_BYTE_WALL_RECOVERY", "on")
    if over_proxy:
        monkeypatch.setattr("kernel_read_admission.request_byte_cap", lambda: byte_cap)
        monkeypatch.setattr("kernel_request_budget.HARD_MAX_REQUEST_BYTES", byte_cap)
    else:
        capture._transport_byte_ceiling = byte_cap

    def tokenize(content):
        count = 40_000 if over_proxy and "[Authorized task page]" not in content else 100
        return [1] * count

    meter = RequestTokenMeter(tokenizer=tokenize, template_overhead_tokens=0)
    meter.bind_request(capture.request_id, capture.request_id)
    runtime._request_token_meter = meter

    with monkeypatch.context() as mutation:
        mutation.setattr("kernel_working_set_paging.iter_paged_candidates", lambda *a, **k: iter(()))
        with pytest.raises(WorkingSetSuspended):
            build_qualified_request(capture, runtime, body, endpoint="http://local/v1", key="")
    assert capture.qualified_request is None
    assert runtime.working_set_state.paging_layout is None
    qualified = build_qualified_request(capture, runtime, body, endpoint="http://local/v1", key="")
    assert qualified is capture.qualified_request
    certificate = capture._working_set_certificate
    if over_proxy:
        assert byte_cap < len(qualified.wire) <= certificate.snapshot.byte_cap
        assert capture._working_set_recovery_exact
    else:
        assert len(qualified.wire) <= byte_cap
    assert verify_certificate(qualified.wire, certificate)
    assert certificate.paging_active and certificate.snapshot.task_page is not None
    if duplicate_task:
        assert b"Keep the existing check." in qualified.wire
        assert b"public_requirements" not in qualified.wire
    note_sealed_request(runtime, qualified.body["messages"], qualified.body["tools"])
    observe_submission(runtime, capture, qualified.wire, transport_attempt_id="attempt")
    observe_response(runtime, capture, response_id="answer", disposition="accepted",
                     transport_attempt_id="attempt")
    path = certificate.snapshot.task_page.path
    carrier = qualified.body["messages"][1]["content"]
    cursor = carrier.split("cursor=", 1)[1].split('"')[1]
    args = {"path": path, "cursor": cursor, "max_chars": 750}
    if tokenizer_unavailable:
        runtime._request_token_meter = RequestTokenMeter(disabled=True)
    _inflight(runtime, args)
    result = dispatch_certified_task_page_read(capture, args, runtime=runtime)
    assert result is not None
    status, observation, metadata = result
    if tokenizer_unavailable:
        assert status == "REFUSED_ADMISSION", result
        assert metadata["next_cursor"] == cursor
        return
    assert status == "OK", result
    if over_proxy:
        start, end = metadata["byte_start"], metadata["byte_end"]
        assert start == len(task[:len(task) // 2].encode()) < end
        assert metadata["next_cursor"] != cursor
        assert observation.endswith(task.encode()[start:end].decode())
