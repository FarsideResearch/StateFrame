"""Bounded delivery keeps refusal decisions and honors subframe admission."""
from __future__ import annotations

import json
from types import SimpleNamespace

import kernel_behavior_witness as witness
import kernel_unit_policy
import pytest
from kernel_bolt import KernelBolt
from kernel_execution_reply_budget import fit_execution_replies
from kernel_parallel_records import CheckRecipe, ParallelLimits, UnitContract, UnitSpec
from kernel_tool_reply import tool_reply_for_call
from probes.react_repair import _tools_for_probe_modes


@pytest.mark.parametrize("typed_reply", ["off", "on"])
def test_refusal_stays_complete_when_adjacent_batch_output_is_clipped(tmp_path, monkeypatch, typed_reply):
    monkeypatch.setenv("STATEFRAME_TOOL_REPLY_CONSTRUCTOR", typed_reply)
    monkeypatch.setenv(witness.REFUSAL_SETTLE_ENV, "on")
    marker = "only-in-settlement"
    revision = {"verification_note": marker * 1000}
    runtime = SimpleNamespace(binding=lambda: revision, behavior_witness_records=[])
    record = witness.record_refused_probe(
        runtime, {"input": {"word": "oak"}}, reason="vacuous_input", clause_id="count",
        bolt=KernelBolt(tmp_path, "", "test", defer_symbols=True),
    )
    assert record["settled"] and marker in record["receipt"]["before_binding"]["verification_note"]

    calls = [{"id": "first", "type": "function", "function": {"name": "probe", "arguments": "{}"}},
             {"id": "second", "type": "function", "function": {"name": "shell", "arguments": "{}"}}]
    assistant = {"role": "assistant", "content": "", "tool_calls": calls}
    refusal = tool_reply_for_call([assistant], "first", witness.public_probe_refusal_reply(record))
    execution = {"role": "tool", "tool_call_id": "second", "content": "exit 0\n" + "x" * 12000}
    body = {"messages": [assistant, dict(refusal), execution]}
    limit = 1800

    def measure():
        return len(json.dumps(body).encode())

    assert measure() > limit
    assert fit_execution_replies(body, max_request_bytes=limit, measure_bytes=measure) == ("second",)
    assert measure() <= limit
    assert "observation bytes omitted" in execution["content"]
    assert body["messages"][1] == refusal
    assert refusal["tool_call_id"] == "first"
    assert marker not in refusal["content"]
    prefix = "behavior witness UNRUNNABLE "
    assert json.loads(refusal["content"].partition(prefix)[2]) == {
        "admitted": False, "certifies_clause": False, "clause_id": "count",
        "executed": False, "reason": "vacuous_input", "result": "UNRUNNABLE",
    }
    assert marker in runtime.behavior_witness_records[0]["revision"]["verification_note"]


@pytest.mark.parametrize("with_check", [False, True])
def test_probe_remains_outside_subframe_tool_authority(monkeypatch, with_check):
    monkeypatch.setenv(witness.MODE_ENV, "on")
    monkeypatch.setattr(kernel_unit_policy, "_installed", None)
    check = (CheckRecipe(("tests/test_counter.py",), ("tests/test_counter.py",), "pytest")
             if with_check else CheckRecipe((), (), "none"))
    contract = UnitContract("counter", "Count words.", ("counter.py",),
                            (), (), (), (), (), check)
    spec = UnitSpec("call", "counter", "execution", "seed", contract, (), (),
                    ("counter.py",), (), "", 0, 0, "manifest", "policy", ParallelLimits())
    policy = kernel_unit_policy.UnitPolicy(spec)

    def names():
        tools = _tools_for_probe_modes(probe_gate_on=False, observation_probe_on=True)
        return {tool["function"]["name"] for tool in tools}

    assert "probe" in names()
    kernel_unit_policy.install(policy)
    subframe_tools = names()
    assert "probe" not in subframe_tools
    assert ("run_tests" in subframe_tools) is with_check
    assert policy.authorize_tool("probe").reason == "SCOPE_VIOLATION"
