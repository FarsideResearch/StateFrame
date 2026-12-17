"""Rejected edit followed by siblings, driven through the real worker loop with a real journal.

The engine runs as a child process against a scripted local endpoint (no provider). Each test
asserts on the journal the engine wrote and on the receipts the next built request carries.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from enginecheck import Scenario, Trace, run

pytestmark = pytest.mark.host_sandbox

FILES = {
    "pkg/__init__.py": b"",
    "pkg/alpha.py": b"ALPHA = 1\n",
    "pkg/beta.py": b"BETA = 1\n",
    "pkg/gamma.py": b"GAMMA = 1\n",
    "tests/test_pkg.py": b"from pkg.beta import BETA\n\n\ndef test_beta():\n    assert BETA in (1, 2)\n",
}
TASK = "Update ALPHA, BETA and GAMMA to 2 in their modules."
CLI = ("--shell", "off", "--no-web", "--no-project-hooks", "--no-run-environment")
SWITCH = "STATEFRAME_BATCH_INDEPENDENT_EDITS"


def replace(path: str, old: str, new: str) -> dict:
    return {"tool": "str_replace", "arguments": {"path": path, "old_str": old, "new_str": new}}


BAD_ALPHA = replace("pkg/alpha.py", "ALPHA = 99", "ALPHA = 2")
GOOD_BETA = replace("pkg/beta.py", "BETA = 1", "BETA = 2")
GOOD_GAMMA = replace("pkg/gamma.py", "GAMMA = 1", "GAMMA = 2")
READS = {"tool": "read", "arguments": {"path": "pkg/alpha.py"},
         "also": [{"tool": "read", "arguments": {"path": "pkg/beta.py"}},
                  {"tool": "read", "arguments": {"path": "pkg/gamma.py"}}]}


def drive(tmp_path: Path, batch: list[dict], *, switch: str = "on", tail: list[dict] | None = None) -> Trace:
    head, *rest = batch
    steps = [READS, {**head, "also": rest}, *(tail or [{"tool": "read", "arguments": {"path": "pkg/alpha.py"}}])]
    scenario = Scenario(files=FILES, task=TASK, steps=steps, switches={SWITCH: switch},
                        max_turns=8, cli_args=CLI)
    return run(scenario, tmp_path)


NOOP_ALPHA = replace("pkg/alpha.py", "ALPHA = 1", "ALPHA = 1")
HOLD_BATCH = [BAD_ALPHA, replace("pkg/alpha.py", "ALPHA = 1", "ALPHA = 3"),
              {"tool": "run_tests", "arguments": {"target": "tests/test_pkg.py"}},
              replace("pkg/gamma.py", "GAMMA = 1", "from pkg.alpha import ALPHA\nGAMMA = 2"), GOOD_BETA]


def summarize(trace):
    rows = []
    for event in trace.events:
        k = event["kind"]
        if k in {"native_batch_action_selected", "native_batch_action_closed", "native_batch_calls_held", "native_batch_discarded"}:
            rows.append((k, event.get("batch_index"), event.get("result"), [c["id"] for c in event.get("calls", [])], (event.get("tool_call") or {}).get("function", {}).get("name")))
        if k == "native_batch_call_receipt":
            rows.append(("receipt", event.get("batch_index"), event.get("tool"), event.get("receipt_status"), str(event.get("receipt_reason"))[:120]))
        if k == "action_outcome_closed":
            r = event["record"]; rows.append(("outcome", r.get("tool"), r.get("result")))
    return rows


NOOP_ALPHA = replace("pkg/alpha.py", "ALPHA = 1", "ALPHA = 1")
SAME_FILE = replace("pkg/alpha.py", "ALPHA = 1", "ALPHA = 3")
CHECK = {"tool": "run_tests", "arguments": {"target": "tests/test_pkg.py"}}
GAMMA_IMPORTS_ALPHA = replace("pkg/gamma.py", "GAMMA = 1", "from pkg.alpha import ALPHA\nGAMMA = 2")


def batch_events(trace: Trace, kind: str, origin: str | None = None) -> list[dict]:
    return [e for e in trace.events if e["kind"] == kind and (origin is None or e.get("origin_request_id") == origin)]


def edit_batch(trace: Trace) -> str:
    """Origin request id of the batch that carries the edits."""
    origins = {e["origin_request_id"] for e in trace.events if e["kind"] == "native_batch_action_selected"
               and e["tool_call"]["function"]["name"] == "str_replace"}
    assert len(origins) == 1
    return origins.pop()


def positions(trace: Trace, kind: str, origin: str) -> list[int]:
    return [e["batch_index"] for e in batch_events(trace, kind, origin)]


def outcomes(trace: Trace) -> list[str]:
    return [e["record"]["result"] for e in trace.events
            if e["kind"] == "action_outcome_closed" and e["record"].get("tool") == "str_replace"]


def message_lines(trace: Trace) -> list[str]:
    lines = []
    for body in trace.request_json:
        for message in body["messages"]:
            content = message.get("content")
            lines.extend(str(content if isinstance(content, str) else json.dumps(content)).splitlines())
    return lines


def workspace_text(trace: Trace, path: str) -> str:
    return (trace.run_dir / "workspace" / path).read_text()


def test_rejected_first_edit_keeps_the_independent_second_edit(tmp_path):
    trace = drive(tmp_path, [BAD_ALPHA, GOOD_BETA, GOOD_GAMMA])
    origin = edit_batch(trace)
    # Journal: every call selected and closed in proposal order; nothing held or discarded.
    assert positions(trace, "native_batch_action_selected", origin) == [0, 1, 2]
    assert positions(trace, "native_batch_action_closed", origin) == [0, 1, 2]
    assert not batch_events(trace, "native_batch_calls_held", origin)
    assert not batch_events(trace, "native_batch_discarded", origin)
    assert outcomes(trace) == ["REJECTED", "APPLIED", "APPLIED"]
    assert workspace_text(trace, "pkg/alpha.py") == "ALPHA = 1\n"
    assert workspace_text(trace, "pkg/beta.py") == "BETA = 2\n"
    assert workspace_text(trace, "pkg/gamma.py") == "GAMMA = 2\n"
    # Receipts of the next built request name the rejected path; nothing says the batch stopped.
    lines = message_lines(trace)
    assert any(line.startswith("call 0 str_replace pkg/alpha.py: REJECTED(reason=RESULT_REJECTED") for line in lines)
    assert not any("BATCH_STOPPED_AFTER_REJECTION" in line or "HELD_AFTER_REJECTION" in line for line in lines)
    receipts = {e["batch_index"]: e["receipt_status"] for e in batch_events(trace, "native_batch_call_receipt", origin)}
    assert receipts == {0: "REJECTED", 1: "APPLIED", 2: "APPLIED"}


def test_rejected_first_edit_holds_dependent_calls_and_keeps_the_rest(tmp_path):
    trace = drive(tmp_path, [BAD_ALPHA, SAME_FILE, CHECK, GAMMA_IMPORTS_ALPHA, GOOD_BETA])
    origin = edit_batch(trace)
    held, = batch_events(trace, "native_batch_calls_held", origin)
    assert [call["id"].rsplit("_", 1)[1] for call in held["calls"]] == ["1", "2", "3"]
    # Held calls are never selected; the independent edit still ran, after the hold was journaled.
    assert positions(trace, "native_batch_action_selected", origin) == [0, 4]
    selected_beta = next(e for e in batch_events(trace, "native_batch_action_selected", origin) if e["batch_index"] == 4)
    assert held["sequence"] < selected_beta["sequence"]
    assert not batch_events(trace, "native_batch_discarded", origin)
    assert outcomes(trace) == ["REJECTED", "APPLIED"]
    assert workspace_text(trace, "pkg/alpha.py") == "ALPHA = 1\n"
    assert workspace_text(trace, "pkg/gamma.py") == "GAMMA = 1\n"
    assert workspace_text(trace, "pkg/beta.py") == "BETA = 2\n"
    # No check ran for the held run_tests call.
    assert not [e for e in trace.events if e["kind"] == "action_outcome_closed"
                and e["record"].get("tool") == "run_tests"]
    # The receipts in the next built request say what was held, for which reason, and why.
    lines = message_lines(trace)
    prefix = "NOT_RUN(reason=NOT EXECUTED: HELD_AFTER_REJECTION: call 0 (str_replace pkg/alpha.py) was not applied; "
    assert f"call 1 str_replace pkg/alpha.py: {prefix}this call edits the same file)" in lines
    assert f"call 2 run_tests tests/test_pkg.py: {prefix}this call may depend on it)" in lines
    assert (f"call 3 str_replace pkg/gamma.py: {prefix}"
            "this call refers to the file that edit was meant to change)") in lines


def test_a_no_op_edit_does_not_stop_or_hold_the_batch(tmp_path):
    # The no-op edit is followed by an edit of the SAME file: nothing failed, so it must still run.
    trace = drive(tmp_path, [NOOP_ALPHA, SAME_FILE, GOOD_BETA])
    origin = edit_batch(trace)
    # The kept edits pass the real native-prefix proof: they ran, they were not refused predispatch.
    assert outcomes(trace) == ["NO_OP", "APPLIED", "APPLIED"]
    assert positions(trace, "native_batch_action_selected", origin) == [0, 1, 2]
    assert not batch_events(trace, "native_batch_calls_held", origin)
    assert not batch_events(trace, "native_batch_discarded", origin)
    assert workspace_text(trace, "pkg/alpha.py") == "ALPHA = 3\n"
    assert workspace_text(trace, "pkg/beta.py") == "BETA = 2\n"
    receipts = {e["batch_index"]: e["receipt_status"] for e in batch_events(trace, "native_batch_call_receipt", origin)}
    assert receipts == {0: "APPLIED", 1: "APPLIED", 2: "APPLIED"}
    lines = message_lines(trace)
    assert not any("HELD_AFTER_REJECTION" in line or "REJECTED(" in line and line.startswith("call 0") for line in lines)


def test_switch_off_keeps_the_old_stop_after_a_rejected_edit(tmp_path):
    trace = drive(tmp_path, [BAD_ALPHA, GOOD_BETA, GOOD_GAMMA], switch="off")
    origin = edit_batch(trace)
    assert positions(trace, "native_batch_action_selected", origin) == [0]
    assert not batch_events(trace, "native_batch_calls_held", origin)
    discarded, = batch_events(trace, "native_batch_discarded", origin)
    assert [call["id"].rsplit("_", 1)[1] for call in discarded["calls"]] == ["1", "2"]
    assert workspace_text(trace, "pkg/beta.py") == "BETA = 1\n"
    lines = message_lines(trace)
    # Old receipt text: no path on the rejected call, generic reason on the stopped ones.
    assert any(line.startswith("call 0 str_replace: REJECTED(reason=RESULT_REJECTED") for line in lines)
    stopped = ("NOT_RUN(reason=NOT EXECUTED: BATCH_STOPPED_AFTER_REJECTION: "
               "mutation failed; request a fresh model decision)")
    assert f"call 1 str_replace: {stopped}" in lines and f"call 2 str_replace: {stopped}" in lines
    assert not any("HELD_AFTER_REJECTION" in line for line in lines)
