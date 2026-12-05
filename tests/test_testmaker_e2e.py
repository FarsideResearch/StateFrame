"""Generate, run, and admit a test for an untouched owner module."""
from __future__ import annotations

import hashlib
import json
import sys
from threading import Event
from time import monotonic
from types import SimpleNamespace

import enginecheck
import kernel_measurement
import kernel_requirement_recheck
import pytest
from kernel_decomp_atoms import atom_witness_path, bind_receipt
from kernel_first_green_disclosure import carry_witness_reds, settle_witness_reds
from kernel_witness_execution import execute_current
from test_witness_visible_no_break import _visible_scenario
from tools.pinned_tree import pinned_tree

from stateframe.engine.probes import react_repair


@pytest.mark.host_sandbox
@pytest.mark.parametrize("base_commit", ["c2e85b82", "ad51055e"])
def test_testmaker_off_preserves_integration_solver_request_bytes(tmp_path, tmp_path_factory, base_commit):
    scenario = _visible_scenario(tmp_path, profile_switches={
        "STATEFRAME_TESTMAKER": "off",
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_WITNESS_DECOUPLED": "off",
        "STATEFRAME_WITNESS_EXECUTION": "off",
        "STATEFRAME_HOST_AUTOPILOT": "off",
    })
    baseline = enginecheck.run(scenario, tmp_path / "baseline", source_root=pinned_tree(base_commit, tmp_path_factory))
    current = enginecheck.run(scenario, tmp_path / "current")
    assert baseline.exit_code == current.exit_code == 0, baseline.output + current.output
    assert current.requests == baseline.requests
    if base_commit == "ad51055e":
        # Independent runs assign their own journal IDs, timestamps and hashes.
        # Compare the event stream and the exact producer payload bytes.
        assert [row["kind"] for row in current.events] == [row["kind"] for row in baseline.events]
        for trace in (current, baseline):
            producer_rows = [row for row in trace.events if row["kind"].startswith("testmaker_")]
            assert json.dumps(producer_rows).encode() == b"[]"


@pytest.mark.host_sandbox
@pytest.mark.parametrize("failure", ["blocked", "crashed"])
def test_ready_red_reaches_delivery_when_next_clause_stalls(tmp_path, monkeypatch, failure):
    workspace = tmp_path / "workspace"
    (workspace / "tests").mkdir(parents=True)
    owner = "def increment(value):\n    return value\n"
    (workspace / "counter.py").write_text(owner, encoding="utf-8")
    visible = "from counter import increment\n\ndef test_zero():\n    assert increment(0) == 0\n"
    unrelated = "def test_unrelated():\n    assert True\n"
    public = {"tests/test_counter.py": visible, "tests/test_other.py": unrelated}
    for path, content in public.items():
        (workspace / path).write_text(content, encoding="utf-8")
    clause = "\n1. `counter.py` must increment positive values, returning 3 for input 2.\n"
    issue = f"Réviser le compteur\n{clause}\n2. `counter.py` must increment negative values.\n"
    row = {"msg": issue, "python": sys.executable, "original_test_hashes": {
        path: hashlib.sha256(content.encode()).hexdigest() for path, content in public.items()
    }}
    calls, events = [], []
    entered, released = Event(), Event()
    obligations = {"obligations": [{"behavior": "Increment positive values", "entry": "increment",
                                    "inputs": "a positive integer", "expected": "input plus one"}]}
    samples = iter([
        {"filename": "test_tm_first.py", "code": "from counter import increment\n\n"
         "def test_o1_positive():\n    assert increment(2) == 3\n\n"
         "def test_o1_zero():\n    assert increment(0) == 0\n"},
        {"filename": "test_tm_second.py", "code": "from counter import increment\n\n"
         "def test_o1_conflicting_zero():\n    assert increment(0) == 1\n"},
    ])

    class Capture:
        def __init__(self, *args, **kwargs):
            pass

        def send(self, body, endpoint, key):
            purpose = body["response_format"]["json_schema"]["name"]
            calls.append(purpose)
            if purpose == "obligations":
                if calls.count(purpose) > 1:
                    entered.set()
                    if failure == "crashed":
                        raise SystemExit
                    released.wait()
                result = obligations
            elif purpose == "test":
                data = json.loads(body["messages"][-1]["content"])
                assert "def test_zero" in data["visible_tests"]
                assert "def test_unrelated" not in data["visible_tests"]
                result = next(samples)
            else:
                assert purpose == "consistency"
                data = json.loads(body["messages"][-1]["content"])
                red, = data["red_tests"]
                result = {"contradicts": []}
                if red["test"] == "test_o1_conflicting_zero":
                    result["contradicts"].append({"test": red["test"], "visible_test": "test_zero",
                                                  "reason": "expects a different result for zero"})
            return {"message": {"content": json.dumps(result)}}

    state = SimpleNamespace(
        journal=SimpleNamespace(path=tmp_path / "events.jsonl",
                                emit=lambda kind, **fields: events.append((kind, fields))),
        owner=SimpleNamespace(_receipts=[], current_step=1),
        snapshot_id="snapshot",
        messages=[{"role": "user", "content": issue}],
    )

    monkeypatch.setattr(kernel_measurement, "RequestCapture", Capture)
    monkeypatch.setattr(kernel_requirement_recheck, "_green_now", lambda state: True)
    monkeypatch.setenv("STATEFRAME_TESTMAKER_MAX_TOKENS", "4000")
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on")

    react_repair._run_testmaker(state, row, issue, workspace, "endpoint", "key", trigger="green")
    worker = state._testmaker_run.worker
    try:
        assert entered.wait(15)
        if failure == "crashed":
            worker.thread.join(timeout=2)
            assert not worker.thread.is_alive()
        assert not hasattr(state, "_blind_witness_state")
        started = monotonic()
        react_repair._run_testmaker(state, row, issue, workspace, "endpoint", "key", trigger="limit")
        assert monotonic() - started < 0.5
        assert [kind for kind, _ in events if kind != "testmaker_failed"][:8] == [
            "testmaker_started", "testmaker_clause_started", "testmaker_clause_generated", "testmaker_clause_kept",
            "testmaker_clause_started", "decomp_atom_refused", "decomp_atom_refused", "testmaker_clause_admitted",
        ]
        assert calls == ["obligations", "test", "test", "consistency", "consistency", "obligations"]
        rail = state._blind_witness_state
        evidence, = rail["testmaker_admission"]["reds"].values()
        assert evidence["owner"] == "module:counter.py"
        assert evidence["failure"].startswith("E ")
        verdict, = execute_current(workspace, rail, state.journal)
        receipt = bind_receipt(rail, verdict)
        path = atom_witness_path(receipt.atom_id)
        assert receipt.validity is not None and receipt.validity.kept is True
        assert receipt.node_id == f"{path}::test_o1_positive"
        assert receipt.outcome == "product_red"
        body = {"messages": []}
        reds = carry_witness_reds(state, body["messages"], call_purpose="ORDINARY")
        (carried, block), = reds
        assert carried == verdict
        assert f"node={receipt.node_id}\n" in block
        settle_witness_reds(state, state.journal, reds, json.dumps(body).encode(), body, "request")
        assert [fields["receipt_id"] for kind, fields in events if kind == "witness_red_delivered"] == [
            verdict.receipt_id,
        ]
        assert (workspace / "counter.py").read_text(encoding="utf-8") == owner
        assert not (workspace / path).exists()
        started = monotonic()
        react_repair._finish_testmaker(state)
        assert monotonic() - started < 2
        assert worker.thread.is_alive() is (failure == "blocked")
    finally:
        released.set()
        worker.thread.join(timeout=2)
    before = json.dumps(state.messages).encode()
    before_events = list(events)
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "off")
    calls.clear()
    for trigger in ("green", "limit", "done"):
        react_repair._run_testmaker(state, row, issue, workspace, "endpoint", "key", trigger=trigger)
    assert not calls and events == before_events
    assert json.dumps(state.messages).encode() == before
