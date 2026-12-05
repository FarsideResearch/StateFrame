"""The composed wire menu must describe the run's dispatchable tools."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from enginecheck import Scenario, run
from kernel_frame_budget import compact_system_prompt, generic_system_prompt
from kernel_obligation_ledger import Ledger
from kernel_request_tool_surface import (
    ToolDispatchContractError,
    author_final_tool_surface,
)
from kernel_stable_tool_head import listed_tools, remember_offerable_tools
from kernel_tool_surface import (
    OBLIGATIONS_GUIDANCE_GATE_ENV,
    SPEC_TASK_OBLIGATIONS,
    composed_dispatchable,
)
from kernel_wire_stability import VOLATILE_TAIL_MARKER
from probes import react_repair

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "src/stateframe/profiles/r2hc3.json"
SPEC_SWITCH = "STATEFRAME_SPEC_OBLIGATIONS"


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append({"kind": kind, **fields})


def _tool(name):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}


def _main_request(runtime, tools, request_id="first", *, strict=True):
    body = {"tools": tools, "messages": [
        {"role": "system", "content": "Task"},
        {"role": "user", "content": VOLATILE_TAIL_MARKER + "\nCurrent state"},
    ]}
    capture = SimpleNamespace(journal=runtime.journal)
    surface = author_final_tool_surface(
        capture, runtime, body, request_id=request_id, bind_current_surface=True,
        strict_dispatch_contract=strict,
    )
    assert surface is not None
    return body, surface


@pytest.mark.parametrize("profile", ["default", "shipped", "witness-only", "ledger-on"])
def test_main_request_tools_have_live_handlers(profile, monkeypatch, tmp_path):
    if profile == "shipped":
        for name, value in json.loads(PROFILE.read_text())["switches"].items():
            if isinstance(value, str):
                monkeypatch.setenv(name, value)
    else:
        monkeypatch.delenv(SPEC_SWITCH, raising=False)
    if profile == "witness-only":
        monkeypatch.setenv(SPEC_SWITCH, "off")
    elif profile == "ledger-on":
        monkeypatch.setenv(SPEC_SWITCH, "on")

    spec_enabled = react_repair._spec_obligations_enabled()
    runtime = SimpleNamespace(
        journal=Journal(), _composed_dispatch_decoys=frozenset(),
        stateframe_spec_obligations_mode="on" if spec_enabled else "off",
        spec_obligations=Ledger(),
    )
    # Witness-only initialization uses the same extraction and storage path.
    react_repair._initialize_spec_obligations({}, tmp_path, runtime, None, enabled=True)
    native_tools = react_repair._spec_obligation_tool_surface(
        [_tool("read"), _tool("done")], enabled=spec_enabled)
    from kernel_greenlock_menu_authority import _with_spec_obligations_tool

    remember_offerable_tools(runtime, _with_spec_obligations_tool(runtime, native_tools))
    body, _ = _main_request(runtime, native_tools)
    live_names = {"read", "done"} | ({"obligations"} if spec_enabled else set())
    offered = {tool["function"]["name"] for tool in body["tools"]}
    assert offered == live_names
    assert all(composed_dispatchable(name, runtime) for name in offered)
    assert composed_dispatchable("obligations", runtime) == spec_enabled


@pytest.mark.parametrize("witness", [False, True])
def test_obligations_off_guidance_uses_receipts_and_task(monkeypatch, witness):
    monkeypatch.setenv(SPEC_SWITCH, "off")
    monkeypatch.setenv("STATEFRAME_HARNESS_CARD", "on")
    refusal = react_repair._public_requirement_refusal(
        SimpleNamespace(feedback="FINAL_ONLY"), "private detail", witness=witness,
    )
    assert "keep receipts in view" in generic_system_prompt("g0")
    assert "obligations" not in compact_system_prompt("g0").lower()
    assert "obligations" not in refusal
    assert "private detail" not in refusal


def test_configured_ledger_guidance_is_hidden_for_inapplicable_task(monkeypatch):
    monkeypatch.setenv(SPEC_SWITCH, "on")
    monkeypatch.setenv("STATEFRAME_HARNESS_CARD", "on")
    token = SPEC_TASK_OBLIGATIONS.set(False)
    try:
        assert "obligations" not in compact_system_prompt("g0").lower()
    finally:
        SPEC_TASK_OBLIGATIONS.reset(token)


def test_historical_guidance_leaves_dispatch_guard_active(monkeypatch):
    monkeypatch.setenv(SPEC_SWITCH, "off")
    monkeypatch.setenv("STATEFRAME_HARNESS_CARD", "on")
    monkeypatch.setenv(OBLIGATIONS_GUIDANCE_GATE_ENV, "off")
    assert "Obligations are requirements awaiting evidence" in compact_system_prompt("g0")
    assert "keep open obligations and receipts in view" in generic_system_prompt("g0")

    runtime = SimpleNamespace(journal=Journal(), _composed_dispatch_decoys=frozenset())
    with pytest.raises(ToolDispatchContractError) as caught:
        _main_request(runtime, [_tool("read"), _tool("obligations")])
    assert caught.value.names == ("obligations",)


@pytest.mark.parametrize("origin", ["callable", "seed", "cached"])
def test_unhandled_schema_raises_typed_contract_error(origin, monkeypatch):
    monkeypatch.setenv("STATEFRAME_STABLE_TOOL_HEAD", "on")
    runtime = SimpleNamespace(journal=Journal(), _composed_dispatch_decoys=frozenset())
    tools = [_tool("read")]
    if origin == "callable":
        tools.append(_tool("unregistered"))
    elif origin == "seed":
        remember_offerable_tools(runtime, [_tool("unregistered")])
    else:
        listed_tools(runtime, [_tool("unregistered")])

    with pytest.raises(ToolDispatchContractError) as caught:
        _main_request(runtime, tools)
    assert caught.value.names == ("unregistered",)


@pytest.mark.parametrize("stable", ["off", "on"])
@pytest.mark.parametrize("availability", ["off", "on"])
def test_production_drops_unhandled_names_and_journals_once(stable, availability, monkeypatch):
    monkeypatch.setenv("STATEFRAME_STABLE_TOOL_HEAD", stable)
    monkeypatch.setenv("STATEFRAME_MENU_AVAILABILITY_TAIL", availability)
    runtime = SimpleNamespace(journal=Journal(), _composed_dispatch_decoys=frozenset())
    if stable == "on":
        # A live route absent from this turn's callable set stays in the stable head.
        remember_offerable_tools(runtime, [_tool("done"), _tool("unregistered")])
    for request_id in ("first", "second"):
        body, surface = _main_request(
            runtime, [_tool("read"), _tool("unregistered")], request_id, strict=False,
        )
        assert [tool["function"]["name"] for tool in body["tools"]] == (
            ["read", "done"] if stable == "on" else ["read"])
        assert surface["names"] == ["read"]
        tail = body["messages"][-1]["content"]
        assert tail.count("[Tool menu | this turn]") == 1
        assert tail.startswith(VOLATILE_TAIL_MARKER) == (availability == "on")
        assert "Unavailable in this run (no dispatch handler): unregistered." in tail
        gated_notice = ("Temporarily unavailable under this turn's authority" if availability == "on"
                        else "Listed but not callable this turn (a call is refused)")
        assert (f"{gated_notice}: done." in tail) == (stable == "on")
    events = [row for row in runtime.journal.events if row["kind"] == "tool_dispatch_contract_mismatch"]
    assert len(events) == 1
    assert events[0]["tool_names"] == ["unregistered"]


def test_production_explains_a_mismatch_even_when_surface_projection_fails(monkeypatch):
    import kernel_cache_layout_candidate

    monkeypatch.setattr(kernel_cache_layout_candidate, "prepare_stable_tools",
                        lambda *_args: [_tool("unregistered")])
    runtime = SimpleNamespace(journal=Journal(), _composed_dispatch_decoys=frozenset())
    body = {"tools": [_tool("read")], "messages": [
        {"role": "user", "content": VOLATILE_TAIL_MARKER + "\nCurrent state"},
    ]}
    capture = SimpleNamespace(journal=runtime.journal)

    surface = author_final_tool_surface(
        capture, runtime, body, request_id="first", bind_current_surface=True,
        stabilize_cache_tools=True,
    )

    assert surface is None
    assert [tool["function"]["name"] for tool in body["tools"]] == ["read"]
    assert "Unavailable in this run (no dispatch handler): unregistered." in body["messages"][-1]["content"]


@pytest.mark.host_sandbox
def test_witness_only_run_does_not_offer_the_ledger(tmp_path):
    document = json.loads(PROFILE.read_text())
    document["switches"].update({
        SPEC_SWITCH: "off",
        "STATEFRAME_SPEC_WITNESSES": "on",
        "STATEFRAME_REQUIREMENT_RECHECK": "off",
    })
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(document))

    def call(name, **arguments):
        return {"tool": name, "arguments": arguments, "required": True}

    trace = run(Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": b"VALUE = 1\n",
            "tests/test_value.py": b"from pkg.value import VALUE\n\ndef test_value():\n    assert VALUE == 3\n",
        },
        task="Set VALUE to three in pkg/value.py. Keep the module importable. Make the tests pass.",
        steps=[
            call("str_replace", path="pkg/value.py", old_str="VALUE = 1", new_str="VALUE = 3"),
            call("run_tests", target="tests/test_value.py"),
            call("done", summary="The public check passes."),
        ],
        cli_args=("--profile", str(profile)),
        max_turns=8,
    ), tmp_path)

    assert trace.exit_code == 0, trace.output
    menus = [{tool["function"]["name"] for tool in request.get("tools", ())}
             for request in trace.request_json]
    assert sum("str_replace" in names for names in menus) >= 2
    assert all("obligations" not in names for names in menus)
    assert not any(event["kind"] == "tool_dispatch_contract_mismatch" for event in trace.events)
    main_system_messages = [message["content"] for request, names in zip(trace.request_json, menus)
                            if "str_replace" in names for message in request["messages"]
                            if message["role"] == "system"]
    assert main_system_messages
    assert all("obligations" not in message.lower() for message in main_system_messages)
