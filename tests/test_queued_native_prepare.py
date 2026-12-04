"""A queued native sibling is an action boundary, not a model request."""

from __future__ import annotations

import json
import sys
import tempfile
from types import SimpleNamespace

import pytest

from kernel_measurement import ACTIVE_REQUEST, RequestCapture, digest
from kernel_native_tools import NativeToolBatch
from kernel_obligation_ledger import OBLIGATIONS_TOOL
from kernel_pilot import ACTIVE_RUNTIME
from kernel_stateframe_runtime import PreparedRequest, StateFrameRuntime


class Journal:
    task_id = "three-call-native-batch"

    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, kind: str, **fields: object) -> dict:
        event = {"kind": kind, "event_id": f"event-{len(self.events) + 1}", **fields}
        self.events.append(event)
        return event


def test_three_call_batch_prepares_only_the_sent_request():
    journal = Journal()
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.journal = journal
    runtime.owner = SimpleNamespace(current_step=1, current_request_id=None)
    runtime.snapshot_id = "snapshot"
    runtime.endpoint_profile = None
    runtime.prepared_binding = {"product_revision": "revision"}
    runtime.binding = lambda: {"product_revision": "revision"}
    runtime._active_capture = None
    runtime.stateframe_f4_mode = "off"
    runtime.stateframe_hybrid_mode = "off"
    runtime.self_plan_state = None
    runtime.unified_lifecycle = None
    runtime.projector_kind = "legacy"
    runtime.continuation = None
    runtime.latest_exchange_mode = "off"
    runtime.step_ledger = None
    runtime.memory_isolation = None
    runtime._last_capture = None
    runtime._deliver_auto_verify = lambda *_args: None
    runtime._record_passive_retention_capture = lambda *_args: None
    runtime._prepare_continuation_boundary = lambda *_args: None
    runtime._frame = lambda: ({}, "", "")
    runtime._sync_work_carry = lambda *_args: None
    runtime._configure_probe_gate = lambda *_args: None
    runtime._bind_long_horizon_capture = lambda *_args, **_kwargs: None

    sent = PreparedRequest(
        ({"role": "user", "content": "task"},),
        RequestCapture(journal, 1, "snapshot"),
        tools=({"type": "function", "function": {"name": "read"}},),
    )
    wire = json.dumps({"messages": list(sent.messages), "tools": list(sent.tools)}).encode()
    assert wire == (b'{"messages": [{"role": "user", "content": "task"}], '
                    b'"tools": [{"type": "function", "function": {"name": "read"}}]}')
    journal.emit("request_prepared", request_id=sent.capture.request_id)
    batch = NativeToolBatch()
    runtime.native_batch = batch
    runtime._active_capture = sent.capture
    sent.capture.response_event_id = "response-1"
    calls = [{"id": f"call-{index}", "type": "function",
              "function": {"name": "read", "arguments": "{}"}}
             for index in range(3)]
    runtime_token = ACTIVE_RUNTIME.set(runtime)
    try:
        for index in range(3):
            prepared = sent if index == 0 else runtime.prepare_queued_native_action(
                [], uncapped=[], tools=sent.tools)
            capture_token = ACTIVE_REQUEST.set(prepared.capture)
            try:
                content, selected = batch.next(
                    lambda *_args, **_kwargs: ("", calls), list(prepared.messages),
                    tools=list(sent.tools))
            finally:
                ACTIVE_REQUEST.reset(capture_token)
            assert content == ""
            assert len(selected) == 1
            assert selected[0]["id"] == f"native_{sent.capture.request_id}_{index}"
            batch.action_closed({"step_record_id": f"step-{index}", "result": "OK",
                                 "after_binding": runtime.binding()})
            runtime.owner.current_step += 1
    finally:
        ACTIVE_RUNTIME.reset(runtime_token)
    assert len([event for event in journal.events
                if event["kind"] == "request_prepared"]) == 1
    assert len([event for event in journal.events
                if event["kind"] == "native_batch_action_selected"]) == 3


class StopAfterSecondSend(BaseException):
    """Leave the real worker after observing the next model request."""


def _tool(name, **parameters):
    return {"type": "function", "function": {
        "name": name, "parameters": {"type": "object", **parameters},
    }}


def _call(name, **arguments):
    return {"id": name, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments),
    }}


def _projected_menu_digest(runtime):
    return digest({tool["function"]["name"]: tool["function"]["parameters"]
                   for tool in runtime._greenlock_frozen_menu["tools"]})


@pytest.fixture
def queue(monkeypatch):
    from kernel_greenlock_menu_authority import project_request_menu

    monkeypatch.setenv("STATEFRAME_GREENLOCK_MENU_AUTHORITY", "on")
    journal = Journal()
    runtime = SimpleNamespace(
        journal=journal, stateframe_spec_obligations_mode="on",
        stateframe_greenlock_menu_authority_mode="on",
    )
    lock = runtime.green_lock = SimpleNamespace(
        mode="terminal", runtime=runtime, terminal_engaged=False,
        sync=lambda: None, _coherence_enabled=lambda: False,
        _repair_enabled=lambda: False, _repair_blocks_done_refusal=lambda: None,
    )
    runtime_token = ACTIVE_RUNTIME.set(runtime)

    def select(batch, tools, calls=None):
        projected = project_request_menu(runtime, tools, tools)
        token = ACTIVE_REQUEST.set(RequestCapture(journal, len(journal.events), "snapshot"))
        try:
            def ask(*_args, **_kwargs):
                assert calls is not None, "queued siblings must not ask for another response"
                return "", calls

            return batch.next(ask, [], tools=projected)
        finally:
            ACTIVE_REQUEST.reset(token)

    try:
        yield select, runtime, lock
    finally:
        ACTIVE_RUNTIME.reset(runtime_token)


@pytest.mark.parametrize("result", ["OK", "REFUSED_PREDISPATCH"])
def test_menu_change_keeps_queued_obligations_callable(queue, result):
    select, runtime, lock = queue
    batch = NativeToolBatch()
    original_tools = [OBLIGATIONS_TOOL, _tool("done"), _tool("run_tests")]
    calls = [_call("obligations"), _call("obligations")]
    assert select(batch, original_tools, calls)[1]
    original_digest = _projected_menu_digest(runtime)
    batch.action_closed({"step_record_id": "first", "result": "OK"})
    lock.terminal_engaged = True

    content, selected = select(batch, original_tools[:-1])
    assert content == ""
    assert selected[0]["function"]["name"] == "obligations"
    current_digest = _projected_menu_digest(runtime)
    assert original_digest != current_digest
    batch.action_closed({"step_record_id": "second", "result": result})
    events = [row for row in runtime.journal.events
              if row["kind"] == "authority_menu_changed_executed"]
    if result == "REFUSED_PREDISPATCH":
        assert not events
        return
    event, = events
    assert event["old_digest"] == original_digest
    assert event["new_digest"] == current_digest
    assert event["tool_call_id"] == selected[0]["id"]
    from kernel_continuation_restart import resume_tail_rejection_reason

    assert resume_tail_rejection_reason([event]) is None


def test_removed_tool_names_current_alternatives(queue):
    from kernel_tokens_row6_runtime import _unexecuted_batch_panel

    select, runtime, _ = queue
    batch = NativeToolBatch()
    original_tools = [OBLIGATIONS_TOOL, _tool("run_tests")]
    assert select(batch, original_tools, [_call("obligations"), _call("run_tests")])[1]
    batch.action_closed({"step_record_id": "first", "result": "OK"})

    content, selected = select(batch, [OBLIGATIONS_TOOL])
    assert selected == []
    assert "run_tests" in content and "removed" in content
    assert "Choose" in content and "obligations" in content
    messages = []
    assert batch.append_unexecuted_tool_results(messages) == 1
    reply = messages[-1]["content"]
    assert "run_tests" in reply and "removed" in reply
    assert "Choose" in reply and "obligations" in reply
    assert "re-issue" not in reply
    assert "`run_tests` was removed" in _unexecuted_batch_panel(runtime)


@pytest.mark.parametrize(("mode", "changed", "offered", "summary", "refusal"), [
    ("on", True, True, "Updated the product.", None),
    ("off", True, True, "Updated the product.", "removed from the current menu"),
    ("on", False, True, "Updated the product.", "removed from the current menu"),
    ("on", True, False, "Updated the product.", "absent from the originating request menu"),
    ("on", True, True, 1, "arguments no longer meet the current schema"),
])
def test_queued_done_uses_candidate_submission_schema(queue, monkeypatch, mode, changed, offered, summary, refusal):
    import kernel_done_is_submit_authority as submission

    select, runtime, _ = queue
    runtime.stateframe_done_is_submit_mode = mode
    runtime._candidate_exists = True
    done = _tool("done", properties={"summary": {"type": "string"}}, required=["summary"])
    runtime._completion_owner_full_tools = [OBLIGATIONS_TOOL, done]
    monkeypatch.setattr(submission, "candidate_changed", lambda _runtime: changed)

    batch = NativeToolBatch()
    origin = [OBLIGATIONS_TOOL, done] if offered else [OBLIGATIONS_TOOL]
    assert select(batch, origin, [_call("obligations"), _call("done", summary=summary)])[1]
    batch.action_closed({"step_record_id": "first", "result": "OK"})

    content, selected = select(batch, [OBLIGATIONS_TOOL])
    if refusal is None:
        call, = selected
        assert call["function"]["name"] == "done"
        assert content == ""
    else:
        assert selected == []
        assert refusal in content


def test_row6_retained_refusal_explains_which_tool_was_removed():
    from kernel_tokens_row6_runtime import _unexecuted_batch_panel

    journal = Journal()
    journal.emit("native_batch_discarded", origin_request_id="origin",
                 calls=[_call("run_tests")], reason="authority_menu_changed",
                 menu_change="`run_tests` was removed from the current menu.")
    panel = _unexecuted_batch_panel(SimpleNamespace(journal=journal))
    assert "`run_tests` was removed" in panel
    assert "choose from the current menu" in panel
    assert "reissue" not in panel


def test_changed_argument_constraint_names_the_precondition(queue):
    select, _, _ = queue
    batch = NativeToolBatch()
    original_tools = [OBLIGATIONS_TOOL, _tool("run_tests")]
    assert select(batch, original_tools, [
        _call("obligations"), _call("run_tests", target="tests/old.py"),
    ])[1]
    batch.action_closed({"step_record_id": "first", "result": "OK"})
    current_tools = [
        OBLIGATIONS_TOOL, _tool("run_tests", properties={"target": {
            "type": "string", "enum": ["tests/current.py"],
        }}),
    ]

    content, selected = select(batch, current_tools)
    assert selected == []
    assert "arguments" in content and "tests/current.py" in content
    assert "obligations" in content


def test_retrying_ledger_batches_after_terminal_lock_does_not_repeat_refusal(queue):
    select, _, lock = queue
    lock.terminal_engaged = True
    tools = [OBLIGATIONS_TOOL, _tool("done")]
    batch = NativeToolBatch()
    dispatches = 0
    replies = []
    for _ in range(2):
        assert select(batch, tools, [_call("obligations"), _call("obligations")])[1]
        batch.action_closed({"step_record_id": "first", "result": "OK"})
        _, selected = select(batch, tools)
        if selected:
            dispatches += 1
            batch.action_closed({"step_record_id": "second", "result": "OK"})
        batch.append_unexecuted_tool_results(replies)
    assert dispatches == 2, [row["content"] for row in replies if row["role"] == "tool"]
    assert replies == []
    assert not any(row["kind"] == "authority_menu_changed_executed"
                   for row in lock.runtime.journal.events)


@pytest.mark.parametrize("ledger_transition", [False, True])
def test_real_worker_three_call_batch_has_one_prepare_per_send(tmp_path, monkeypatch, ledger_transition):
    from stateframe.engine.probes import react_repair
    from stateframe.scripted_endpoint import Script, serve
    from test_intake_orientation_fail_loud import _fixture_row
    from _journal import measurement_events

    journal_parent = tmp_path / "run" / "worker" / "measurement-runs"
    journal_parent.mkdir(parents=True)
    private_temp = tmp_path / "worker-tmp"
    private_temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(private_temp))
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "stateframe-home"))
    monkeypatch.setenv("REACT_NATIVE_TOOL_BATCHES", "1")
    monkeypatch.setenv("STATEFRAME_VIEW", "operational")
    monkeypatch.setenv("STATEFRAME_PROJECTOR", "rich")
    monkeypatch.setenv("STATEFRAME_IDEALPATH", "off")
    if ledger_transition:
        monkeypatch.setenv("STATEFRAME_GREEN_LOCK", "terminal")
        monkeypatch.setenv("STATEFRAME_GREENLOCK_MENU_AUTHORITY", "on")
        monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
        monkeypatch.setenv("STATEFRAME_EMPIRICAL_FIXES", "on")
        # Keep the separate task-intake call out of the native worker transcript.
        monkeypatch.setattr(react_repair, "_spec_side_call", lambda *_args, **_kwargs: json.dumps([
            {"id": "O1", "clause": "1", "obligation": "Return the integer 2.",
             "check": "Assert that answer() returns 2."},
            {"id": "O2", "clause": "2", "obligation": "Keep answer callable without arguments.",
             "check": "Call answer() without arguments."},
        ]))
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    original_init = StateFrameRuntime.__init__

    def scoped_init(self, owner, **kwargs):
        kwargs["output"] = journal_parent
        original_init(self, owner, **kwargs)
        if ledger_transition:
            # Advance terminal authority between the first action and its siblings.
            def sync(*_args, **_kwargs):
                if self.native_batch is not None and self.native_batch.pending:
                    self.green_lock._green = True
            monkeypatch.setattr(self.green_lock, "sync", sync)

    monkeypatch.setattr(StateFrameRuntime, "__init__", scoped_init)
    monkeypatch.setattr(react_repair, "MAX_STEPS", 5)
    script = Script({"model": "scripted", "steps": [], "tokenize": {"mode": "ok"}})
    def next_call(offered):
        if ledger_transition:
            assert "obligations" in offered
            return {"tool": "obligations", "arguments": {}}
        for name, arguments in (
            ("list_files", {}), ("read", {"path": "app/answer.py"}),
            ("grep", {"pattern": "answer"}), ("shell", {"command": "pwd"}),
        ):
            if name in offered:
                return {"tool": name, "arguments": arguments}
        assert False, f"no safe read tool offered: {offered}"
    script.next_call = next_call
    server = serve(script)
    monkeypatch.setattr(react_repair, "API", f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
    monkeypatch.setattr(react_repair, "MODEL", "scripted")
    monkeypatch.setattr(react_repair, "KEY", "")
    original_ask = react_repair.ask_tools
    sends = 0

    def ask_with_batch(*args, **kwargs):
        nonlocal sends
        content, calls = original_ask(*args, **kwargs)
        sends += 1
        if sends == 2:
            raise StopAfterSecondSend
        assert len(calls) == 1
        assert calls[0]["function"]["name"] != "done", script.requests[0].get("tools")
        return content, [{**calls[0], "id": f"batch-{index}"} for index in range(3)]

    monkeypatch.setattr(react_repair, "ask_tools", ask_with_batch)
    from kernel_verdict_identity import _ACTIVE_PROVIDER
    from kernel_pilot import ACTIVE_PARENT
    for context in (ACTIVE_PARENT, ACTIVE_RUNTIME, ACTIVE_REQUEST, _ACTIVE_PROVIDER):
        context.set(None)
    row = _fixture_row(tmp_path, "queued-native-s1")
    if ledger_transition:
        row["msg"] = "1. Return the integer 2 from answer().\n2. Keep answer callable without arguments."
    try:
        with pytest.raises(StopAfterSecondSend):
            react_repair.work(row)
    finally:
        server.shutdown()
        server.server_close()
        for context in (ACTIVE_PARENT, ACTIVE_RUNTIME, ACTIVE_REQUEST, _ACTIVE_PROVIDER):
            context.set(None)
    assert sends == 2
    assert len(script.requests) == 2
    import os
    if os.environ.get("S1_DUMP_WIRE"):
        with open(os.environ["S1_DUMP_WIRE"], "w") as handle:
            json.dump(script.requests, handle, sort_keys=True)
    events = measurement_events(tmp_path / "run")
    assert len([event for event in events if event["kind"] == "request_prepared"]) == 2
    assert len([event for event in events if event["kind"] == "native_batch_action_selected"]) == 3
    if ledger_transition:
        closed = [event["result"] for event in events if event["kind"] == "native_batch_action_closed"]
        assert closed == ["OK", "OK", "OK"]
        changed = [event for event in events if event["kind"] == "authority_menu_changed_executed"]
        assert len(changed) == 2
        wire_menu = digest({tool["function"]["name"]: tool["function"].get("parameters", {})
                            for tool in script.requests[0]["tools"]})
        assert all(event["old_digest"] == wire_menu for event in changed)
        assert all(event["old_digest"] != event["new_digest"] for event in changed)


def test_queued_action_consumes_pending_advisories_like_a_full_prepare():
    """A card a discarded body used to swallow must not reappear on the next send."""
    from kernel_terminal_policy import _state

    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.native_batch = NativeToolBatch()
    runtime.native_batch.pending = [{"id": "c"}]
    runtime.memory_isolation = None
    state = _state(runtime)
    state["pending"] = [{"message": "advisory"}]
    runtime._active_capture = None
    runtime._record_passive_retention_capture = lambda *_a: None
    runtime._deliver_auto_verify = lambda *_a: None
    runtime.close_step = lambda *_a: None
    runtime.projector_kind = "legacy"
    runtime.continuation = None
    runtime._prepare_continuation_boundary = lambda *_a: "stop"
    runtime.self_plan_state = None
    runtime.unified_lifecycle = None
    assert runtime.prepare_queued_native_action([], uncapped=[], tools=()) == "stop"
    assert state["pending"] == []
