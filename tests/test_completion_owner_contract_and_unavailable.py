"""Completion-owner fallback boundaries preserve contracts and typed gaps."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

import kernel_agent_tools
import kernel_completion_owner as owner
from kernel_completion_owner import RequestActionContractError
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_request_seal import OwnerPresentation, RequestSealError, freeze


def _journal():
    events = []
    journal = SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields)))
    return SimpleNamespace(journal=journal), events


def _tool(name: str) -> dict[str, object]:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}


def _raise(error: BaseException):
    def raised(*_args, **_kwargs):
        raise error
    return raised


# Offered by the host, but refused by the run, by the unit, or not defined at all.
_CUT_COMMANDS = (
    "mcp_fixture__run_refuses_read", "mcp_fixture__run_refuses_write",
    "mcp_fixture__unit_refuses_read", "mcp_fixture__unit_refuses_write", "mcp_fixture__unknown",
)


@pytest.mark.parametrize("green_open", [False, True])
@pytest.mark.parametrize("has_job", [False, True])
def test_stall_and_route_keep_only_current_user_selected_host_tools(monkeypatch, green_open, has_job):
    read_only = _tool("mcp_fixture__echo")
    read_only["function"]["parameters"] = {
        "type": "object", "properties": {"value": {"type": "string"}},
    }
    recovery = _tool("read")
    job = _tool("job_wait")
    definitions = {
        "mcp_fixture__echo": SimpleNamespace(writes="none"),
        "mcp_fixture__write": SimpleNamespace(writes="workspace"),
        **{name: SimpleNamespace(writes="workspace" if name.endswith("write") else "none")
           for name in _CUT_COMMANDS if name != "mcp_fixture__unknown"},
    }
    host = SimpleNamespace(
        custom=definitions, names={*definitions, "job_wait"},
        offered=lambda name: name in definitions or (name == "job_wait" and has_job),
    )
    runtime, _ = _journal()
    runtime.tool_surface_allows = lambda name: "__run_refuses_" not in name
    runtime._completion_owner_full_tools = [recovery]
    runtime._unit_policy = SimpleNamespace(allowed_tools={
        "read", "job_wait", "mcp_fixture__echo", "mcp_fixture__write",
        *(name for name in _CUT_COMMANDS if "__unit_refuses_" not in name),
    })
    monkeypatch.setattr(kernel_agent_tools, "_active", host)
    monkeypatch.setattr(owner, "_green_current", lambda _: green_open)
    monkeypatch.setattr(owner, "open_ids", lambda _: ("r1",))
    monkeypatch.setattr(owner, "stall_open_work_actions", lambda *_: ({"tool": "read"},))
    monkeypatch.setattr(owner, "legal_next_actions",
                        lambda *_args, **_kwargs: ({"tool": "read", "arguments": {}},))
    writing = _tool("mcp_fixture__write")
    offered = [recovery, read_only, job, writing, *(_tool(name) for name in _CUT_COMMANDS)]
    expected = [recovery]
    if green_open:
        expected.append(read_only)
        if has_job:
            expected.append(job)
        # The user configured this command. Its write effect is judged on the call, not here.
        expected.append(writing)

    live = owner.project_stall_open_work(runtime, offered)
    assert live == expected
    assert owner.align_tools_to_completion_route(runtime, live) == expected
    assert runtime._completion_owner_dispatch_tools == expected
    names = [tool["function"]["name"] for tool in expected]
    assert owner._completion_route_surface_error_uncached(runtime, names) is None
    if green_open:
        for refused in _CUT_COMMANDS:
            error = owner._completion_route_surface_error_uncached(runtime, [*names, refused])
            assert error is not None and "completion route invariant failed" in error
        host.offered = lambda name: name in definitions
        route = owner.completion_route_decision(runtime, offered_host_tools=live)
        assert route.tool_schemas == (recovery, read_only, writing)


@pytest.mark.parametrize(("green_open", "holder", "allowed", "keep_recall"), [
    pytest.param(True, True, True, True, id="live"),
    pytest.param(True, False, True, False, id="absent-holder"),
    pytest.param(True, True, False, False, id="dispatch-denied"),
    pytest.param(False, True, True, False, id="red"),
])
def test_stall_and_route_keep_live_generated_recall(monkeypatch, green_open, holder, allowed, keep_recall):
    from kernel_generated_context import tool_surface

    monkeypatch.setenv("KERNEL_GENERATED_ARTIFACTS", "1")
    recovery = _tool("read")
    offered = tool_surface([recovery])
    runtime, _ = _journal()
    runtime.generated = object() if holder else None
    runtime.tool_surface_allows = lambda name: name == "read" or allowed
    monkeypatch.setattr(kernel_agent_tools, "_active", None)
    monkeypatch.setattr(owner, "_green_current", lambda _: green_open)
    monkeypatch.setattr(owner, "open_ids", lambda _: ("r1",))
    monkeypatch.setattr(owner, "stall_open_work_actions", lambda *_: ({"tool": "read"},))
    monkeypatch.setattr(owner, "legal_next_actions",
                        lambda *_args, **_kwargs: ({"tool": "read", "arguments": {}},))

    expected = offered[:] if keep_recall else [recovery]
    projected = owner.project_stall_open_work(runtime, offered)
    assert projected == expected
    assert owner.align_tools_to_completion_route(runtime, projected) == expected
    assert runtime._completion_owner_dispatch_tools == expected


def _bind_inputs():
    tool = _tool("read")
    contract = {
        "contract_kind": owner.LEAN_REQUEST_CONTRACT_KIND,
        "route": "lean",
        "request_id": "request-1",
        "admitted_tool_schemas": [tool],
        "advertised_actions": ["read"],
        "owner_blocks": {},
    }
    contract["decision_digest"] = owner._contract_decision_digest(contract)
    capture = SimpleNamespace(request_action_contract=contract)
    surface = {
        "request_id": "request-1",
        "tools": [tool],
        "names": ["read"],
        "tool_schema_digest": owner._digest([tool]),
    }
    return capture, surface


def test_owner_presentation_uses_only_the_current_request_contract():
    capture, _ = _bind_inputs()
    frozen = capture.request_action_contract
    runtime = SimpleNamespace(_completion_owner_request_contract=owner._freeze_contract(frozen))
    tools = frozen["admitted_tool_schemas"]

    assert owner.request_action_presentation_contract(
        runtime, tools, request_id="request-1") == frozen
    assert owner.request_action_presentation_contract(
        runtime, tools, request_id="request-2") is None
    assert owner.request_action_contract(runtime) == frozen

    pending = owner.initial_state()
    pending.update(final_submit_reserved=True, final_submit_request_pending=True)
    runtime._completion_owner_state = pending
    current = owner.request_action_presentation_contract(
        runtime, [_tool("done")], request_id="request-2")
    assert current["route"] == "submit"
    assert current["advertised_actions"] == ["done"]
    assert owner.request_action_contract(runtime) == frozen


def test_continuation_preview_binds_fresh_evidence_without_reusing_previous_budget():
    capture, _ = _bind_inputs()
    previous = {**capture.request_action_contract, "budget_wire_digest": "previous-budget"}
    runtime = SimpleNamespace(_completion_owner_request_contract=owner._freeze_contract(previous))
    runtime._completion_owner_dispatch_tools = [_tool("read")]
    owner.record_owner_block(runtime, "menu", [_tool("read")], request_id="request-1")
    current_tools = [_tool("run_tests")]
    owner.record_owner_block(runtime, "evidence_pin", "[EVIDENCEPIN]current[/EVIDENCEPIN]",
                             request_id="request-2")
    view = owner.request_action_presentation_contract(runtime, current_tools, request_id="request-2")
    assert view["request_id"] == "request-2"
    assert view["route"] == "verify"
    assert view["advertised_actions"] == ["run_tests"]
    assert view["owner_blocks"]["evidence_pin"]["request_id"] == "request-2"
    assert "menu" not in view["owner_blocks"]
    assert "budget_wire_digest" not in view
    assert owner.request_action_presentation_contract(
        runtime, current_tools, request_id="request-3") is None
    assert owner.request_action_contract(runtime) == previous


def test_live_submit_preview_keeps_the_current_menu_and_host_terminal_line():
    capture, _ = _bind_inputs()
    previous = {**capture.request_action_contract, "budget_wire_digest": "previous-budget"}
    runtime = SimpleNamespace(_completion_owner_request_contract=owner._freeze_contract(previous))
    tools = [_tool("done"), _tool("grep")]
    owner.record_owner_block(runtime, "evidence_pin", "current evidence", request_id="request-2")
    owner.record_owner_block(runtime, "terminal_line", "Final step: call done now to submit this revision.")
    view = owner.request_action_presentation_contract(runtime, tools, request_id="request-2")
    assert view["route"] == "submit" and view["terminal_text"]
    assert view["terminal_line"] == "Final step: call done now to submit this revision."
    assert view["advertised_actions"] == ["done", "grep"]
    assert "budget_wire_digest" not in view
    owner.record_owner_block(runtime, "terminal_line", "stale", request_id="request-1")
    assert owner.request_action_presentation_contract(runtime, tools, request_id="request-2") is None
    owner.record_owner_block(runtime, "terminal_line", "")
    assert owner.request_action_presentation_contract(runtime, tools, request_id="request-2") is None
    assert owner.request_action_contract(runtime) == previous


def _terminal_menu_inputs(monkeypatch, error):
    import kernel_done_is_submit_authority as done_authority
    import kernel_greenlock_menu_authority as menu_authority

    monkeypatch.setattr(done_authority, "enabled", lambda _runtime: True)
    monkeypatch.setattr(done_authority, "candidate_exists", lambda _runtime: True)
    monkeypatch.setattr(
        done_authority, "project_candidate_tools",
        lambda _runtime, tools, *, full_tools: list(tools),
    )
    monkeypatch.setattr(menu_authority, "finalize_wire_menu_authority", _raise(error))
    runtime, events = _journal()
    return runtime, [_tool("done")], events


def _invoke_boundary(monkeypatch, boundary, error):
    runtime, events = _journal()
    if boundary == "route_alignment":
        monkeypatch.setattr(owner, "completion_route_decision", _raise(error))
        return lambda: owner.align_tools_to_completion_route(runtime, [_tool("edit")]), events
    if boundary == "final_surface_binding":
        capture, surface = _bind_inputs()
        monkeypatch.setattr(owner, "_request_contract_revision_rebind_mode", lambda *_args: "off")
        monkeypatch.setattr(owner, "_contract_revision", _raise(error))
        return lambda: owner.bind_final_tool_surface(
            runtime, capture, surface, messages=[],
        ), events
    if boundary == "terminal_menu_authority":
        runtime, tools, events = _terminal_menu_inputs(monkeypatch, error)
        return lambda: owner.terminal_tool_menu(runtime, tools), events
    raise AssertionError(f"unknown boundary: {boundary}")


@pytest.mark.parametrize(
    "boundary", ["route_alignment", "final_surface_binding", "terminal_menu_authority"],
)
def test_request_contract_errors_propagate_at_each_boundary(monkeypatch, boundary):
    error = RequestActionContractError("contract must remain visible")
    invoke, events = _invoke_boundary(monkeypatch, boundary, error)

    with pytest.raises(RequestActionContractError, match="contract must remain visible"):
        invoke()

    assert events == []


@pytest.mark.parametrize("error_type", [MemoryError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize(
    "boundary", ["route_alignment", "final_surface_binding", "terminal_menu_authority"],
)
def test_process_control_exceptions_propagate_at_each_boundary(
        monkeypatch, boundary, error_type):
    invoke, events = _invoke_boundary(monkeypatch, boundary, error_type("must propagate"))

    with pytest.raises(error_type, match="must propagate"):
        invoke()

    assert events == []


@pytest.mark.parametrize(
    ("failure", "error_type", "reason_code"),
    [
        ("binding_key", KeyError, "COMPLETION_ROUTE_ALIGNMENT_UNAVAILABLE"),
        ("tool_schema", StopIteration, "COMPLETION_ROUTE_ALIGNMENT_UNAVAILABLE"),
        ("owner_state", OverflowError, "COMPLETION_ROUTE_ALIGNMENT_UNAVAILABLE"),
    ],
)
def test_route_alignment_records_real_unavailable_failures_once(
        monkeypatch, failure, error_type, reason_code):
    runtime_base, events = _journal()
    journal = runtime_base.journal
    if failure == "binding_key":
        binding_runtime = SimpleNamespace(
            projector_kind="basic",
            _binding_cache=None,
            _binding_epoch=0,
            _host_step_budget2_cache_enabled=lambda: False,
            target=None,
            journal=SimpleNamespace(manifest={}),
        )
        runtime = SimpleNamespace(
            journal=journal,
            binding=lambda: StateFrameRuntime.binding(binding_runtime),
        )
        def trigger(current):
            return owner._revision(current)
    elif failure == "tool_schema":
        malformed_host_tools = SimpleNamespace(
            custom=frozenset({"private_custom"}), custom_schemas=(), names=frozenset(),
        )
        monkeypatch.setattr(kernel_agent_tools, "service", lambda: malformed_host_tools)
        custom_tool = _tool("private_custom")
        runtime = SimpleNamespace(journal=journal)
        def trigger(_current):
            return owner.validate_tool_arguments(
                [custom_tool], "private_custom", {},
            )
    else:
        runtime = SimpleNamespace(
            journal=journal,
            _completion_owner_state={
                **owner.initial_state(), "done_only_offer_count": float("inf"),
            },
        )
        def trigger(current):
            return owner._state(current)

    if failure == "tool_schema":
        monkeypatch.setattr(
            owner, "completion_route_decision",
            lambda current, *_args, **_kwargs: trigger(current),
        )
    original = [_tool("edit")]

    assert owner.align_tools_to_completion_route(runtime, original) == original
    alignment_events = [event for event in events if event[0] == "completion_owner_unavailable"]
    assert alignment_events == [("completion_owner_unavailable", {
        "producer": "kernel_completion_owner",
        "event_schema": owner.SCHEMA,
        "dispatch": False,
        "operation": "completion_route_alignment",
        "reason_code": reason_code,
        "reason": f"completion route alignment unavailable: {error_type.__name__}",
        "error_type": error_type.__name__,
    })]


def test_final_surface_revision_rebind_records_unavailability_and_keeps_legacy_contract(monkeypatch):
    runtime, events = _journal()
    capture, surface = _bind_inputs()
    monkeypatch.setattr(owner, "_request_contract_revision_rebind_mode", lambda *_args: "off")
    monkeypatch.setattr(owner, "_contract_revision", _raise(RuntimeError("private detail")))

    assert owner.bind_final_tool_surface(runtime, capture, surface, messages=[])
    assert events == [("completion_owner_unavailable", {
        "producer": "kernel_completion_owner",
        "event_schema": owner.SCHEMA,
        "dispatch": False,
        "operation": "final_surface_revision_rebind",
        "reason_code": "FINAL_SURFACE_REVISION_REBIND_UNAVAILABLE",
        "reason": "final-surface revision rebind unavailable: RuntimeError",
        "error_type": "RuntimeError",
    })]
    assert "private detail" not in repr(events)


def test_final_surface_rebinds_owner_presentation_with_its_contract():
    runtime, _events = _journal()
    capture, surface = _bind_inputs()
    original_contract = capture.request_action_contract
    presentation = OwnerPresentation(
        hashlib.sha256(freeze(original_contract)).hexdigest(), None, None,
    )
    capture.owner_presentation = presentation

    assert owner.bind_final_tool_surface(runtime, capture, surface, messages=[])

    assert capture.request_action_contract != original_contract
    capture.owner_presentation.validate(capture.request_action_contract)
    with pytest.raises(RequestSealError, match="another contract"):
        presentation.validate(capture.request_action_contract)


@pytest.mark.parametrize("changed_field", [
    "budget_wire_digest", "evidence_pin_wire_digest",
])
def test_owner_presentation_rebind_refuses_changed_owner_proof(changed_field):
    previous = {
        "budget_wire_digest": owner._digest("saved limits"),
        "evidence_pin_wire_digest": owner._digest(["saved pin"]),
    }
    presentation = OwnerPresentation(
        hashlib.sha256(freeze(previous)).hexdigest(), "saved limits", "saved pin",
    )
    current = dict(previous)
    current[changed_field] = owner._digest("different owner proof")

    with pytest.raises(RequestSealError, match="differ.* from rebound contract"):
        presentation.rebind(previous, current)
    presentation.validate(previous)


@pytest.mark.parametrize("removed_field", [
    "budget_wire_digest", "evidence_pin_wire_digest",
])
def test_owner_presentation_rebind_refuses_removed_owner_proof(removed_field):
    previous = {
        "budget_wire_digest": owner._digest("saved limits"),
        "evidence_pin_wire_digest": owner._digest(["saved pin"]),
    }
    presentation = OwnerPresentation(
        hashlib.sha256(freeze(previous)).hexdigest(), "saved limits", "saved pin",
    )
    current = dict(previous)
    del current[removed_field]

    with pytest.raises(RequestSealError, match="removed from rebound contract"):
        presentation.rebind(previous, current)
    presentation.validate(previous)


def test_owner_presentation_rebind_refuses_unrelated_previous_contract():
    presentation = OwnerPresentation(
        hashlib.sha256(freeze({"route": "edit"})).hexdigest(), None, None,
    )

    with pytest.raises(RequestSealError, match="another contract"):
        presentation.rebind({"route": "submit"}, {"route": "submit"})


def test_final_surface_binding_records_typed_unavailability_once(monkeypatch):
    runtime, events = _journal()
    capture, surface = _bind_inputs()
    monkeypatch.setattr(owner, "_verify_contract_integrity", _raise(KeyError("private detail")))

    assert not owner.bind_final_tool_surface(runtime, capture, surface, messages=[])
    assert events == [("completion_owner_unavailable", {
        "producer": "kernel_completion_owner",
        "event_schema": owner.SCHEMA,
        "dispatch": False,
        "operation": "final_tool_surface_binding",
        "reason_code": "FINAL_TOOL_SURFACE_BINDING_UNAVAILABLE",
        "reason": "final tool-surface binding unavailable: KeyError",
        "error_type": "KeyError",
    })]
    assert "private detail" not in repr(events)


def test_terminal_menu_authority_records_unavailability_and_preserves_menu(monkeypatch):
    error = RuntimeError("private detail")
    runtime, tools, events = _terminal_menu_inputs(monkeypatch, error)

    assert owner.terminal_tool_menu(runtime, tools) == tools
    assert events == [("completion_owner_unavailable", {
        "producer": "kernel_completion_owner",
        "event_schema": owner.SCHEMA,
        "dispatch": False,
        "operation": "terminal_menu_authority",
        "reason_code": "TERMINAL_MENU_AUTHORITY_UNAVAILABLE",
        "reason": "terminal menu authority unavailable: RuntimeError",
        "error_type": "RuntimeError",
    })]
    assert "private detail" not in repr(events)


@pytest.mark.parametrize("editor", ["str_replace", "edit_source", "rewrite_source"])
def test_evidence_gap_does_not_admit_product_repair(monkeypatch, editor):
    runtime = SimpleNamespace(stateframe_next_action_owner_mode="on")
    # Isolate the evidence gate from optional governors and tool runner admission.
    monkeypatch.setattr(owner, "_common_sense_decision", lambda *_: None)
    monkeypatch.setattr(owner, "_premature_frame", lambda *_: None)
    monkeypatch.setattr(owner, "_current_tool_admission", lambda *_: (True, None))
    monkeypatch.setattr(owner, "_greenlock_predispatch", lambda *_: (True, None, False))
    repair_action = {"tool": editor}
    tools = [_tool(editor), _tool("read")]

    actions = owner.legal_next_actions(runtime, decision={"repair_action": repair_action}, tools=tools)
    assert [action["tool"] for action in actions] == [editor]

    actions = owner.legal_next_actions(
        runtime, decision={"reason_codes": ["LOW_COVERAGE_UNVERIFIED"], "repair_action": repair_action},
        tools=tools,
    )
    assert [action["tool"] for action in actions] == ["read"]


@pytest.mark.parametrize(
    ("tool", "expected_route"),
    [("str_replace", "repair"), ("edit_source", "repair"), ("rewrite_source", "repair"),
     ("file_create", "submit")],
)
def test_green_open_work_recognizes_source_repair_on_terminal_surface(
        monkeypatch, tool, expected_route):
    runtime = SimpleNamespace()
    monkeypatch.setattr(owner, "_green_open_work", lambda _: True)
    owner.record_owner_block(runtime, "terminal_line", owner.GREEN_TERMINAL_LINE,
                             block_id="terminal:green")

    assert owner._contract_route(runtime, [], ["done", tool], provider_request=True) == (
        expected_route, None,
    )


@pytest.mark.parametrize(
    ("tool", "expected_route"),
    [("str_replace", "repair"), ("edit_source", "repair"), ("rewrite_source", "repair"),
     ("file_create", "verify")],
)
def test_contract_distinguishes_source_repair_from_verification(tool, expected_route):
    assert owner._contract_route(
        SimpleNamespace(), [], [tool, "run_tests"], provider_request=True,
    ) == (expected_route, None)


@pytest.mark.parametrize("editor", ["str_replace", "edit_source", "rewrite_source"])
def test_green_open_repair_contract_records_retained_source_edit(monkeypatch, editor):
    runtime, events = _journal()
    monkeypatch.setattr(owner, "_green_open_work", lambda _: True)
    monkeypatch.setattr(owner, "open_ids", lambda _: ("R1",))
    runtime.completion_menu = (editor,)
    runtime._completion_owner_dispatch_tools = [_tool(editor)]

    contract = owner.establish_request_action_contract(
        runtime, [], [_tool(editor)], request_id="request-1", preserve_input_surface=True,
    )

    assert contract["route"] == "repair"
    assert contract["advertised_actions"] == [editor]
    kept = [fields for kind, fields in events if kind == "owner_green_open_repair_kept"]
    assert [(event["open_ids"], event["advertised_actions"], event["dispatch_actions"])
            for event in kept] == [(["R1"], [editor], [editor])]
