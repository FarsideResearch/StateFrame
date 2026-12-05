"""Exercise the testmaker boundary, auxiliary capture, and atom admission."""
from __future__ import annotations

import ast
import builtins
import hashlib
import inspect
import json
import sys
import threading
from types import SimpleNamespace

import kernel_measurement
import kernel_requirement_recheck
import kernel_testmaker_worker
import pytest
from kernel_pilot import ACTIVE_RUNTIME
from kernel_testmaker_atoms import clause_span
from kernel_testmaker_select import select_clauses

from stateframe import runner
from stateframe.engine.probes import react_repair


class Journal:
    def __init__(self, path):
        self.path = path
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))


@pytest.fixture
def run(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "adapter.py").write_text("def convert(value):\n    return value\n", encoding="utf-8")
    (workspace / "tests").mkdir()
    public = "from adapter import convert\n\ndef test_visible():\n    assert convert(0) == 0\n"
    (workspace / "tests/test_visible.py").write_text(public, encoding="utf-8")
    row = {"msg": "Example task\n\n7. `adapter.py` must advance positive inputs to `convert`, returning 2 for input 1.\n",
           "original_test_hashes": {"tests/test_visible.py": hashlib.sha256(public.encode()).hexdigest()}}
    state = SimpleNamespace(journal=Journal(tmp_path / "events.jsonl"), owner=SimpleNamespace(_receipts=[], current_step=4),
                            snapshot_id="snapshot", model=object(), green=False)
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on")
    monkeypatch.setattr(kernel_requirement_recheck, "_green_now", lambda state: state.green)
    return workspace, row, state


def _call(run, trigger):
    root, row, state = run
    react_repair._run_testmaker(state, row, "", root, "endpoint", "key", trigger=trigger)


@pytest.mark.parametrize("switch", [None, "off"])
def test_off_preserves_existing_bytes_and_has_no_side_effects(run, switch, monkeypatch):
    _, _, state = run
    if switch is None:
        monkeypatch.delenv("STATEFRAME_TESTMAKER")
    else:
        monkeypatch.setenv("STATEFRAME_TESTMAKER", switch)
    original_import = builtins.__import__

    def import_without_producer(name, *args, **kwargs):
        assert not name.startswith(("kernel_testmaker", "kernel_decomp_atoms"))
        return original_import(name, *args, **kwargs)

    def unexpected_call(*args, **kwargs):
        pytest.fail("disabled feature triggered a model call")

    state.green = True
    body = {"messages": [{"role": "user", "content": "Existing request"}]}
    state.pending_body = body
    before = json.dumps(body).encode()
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", import_without_producer)
        patch.setattr(kernel_measurement, "RequestCapture", unexpected_call)
        patch.setattr(threading.Thread, "start", unexpected_call)
        for trigger in ("green", "limit", "done"):
            _call(run, trigger)
    assert json.dumps(state.pending_body).encode() == before
    assert state.journal.events == []
    assert not hasattr(state, "_testmaker_run")


def test_unnumbered_issue_does_not_start_a_worker_or_consume_a_trigger(run, monkeypatch):
    _, row, state = run
    row["msg"] = "Make the adapter handle positive inputs."

    def unexpected_call(*args, **kwargs):
        pytest.fail("an issue without numbered clauses started generation")

    monkeypatch.setattr(kernel_measurement, "RequestCapture", unexpected_call)
    monkeypatch.setattr(threading.Thread, "start", unexpected_call)
    _call(run, "done")

    assert state.journal.events == []
    assert not hasattr(state, "_testmaker_run")
    assert not hasattr(state, "_testmaker_trigger")


def test_solver_hooks_are_switch_guarded_before_producer_import():
    source = ast.parse(inspect.getsource(react_repair))
    work = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "work")
    helper = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "_run_testmaker")
    imports = [node for node in ast.walk(source) if isinstance(node, ast.ImportFrom)
               and (node.module or "").startswith("kernel_testmaker")]
    producer_import = next(node for node in helper.body if node in imports)
    guard = next(node for node in helper.body if isinstance(node, ast.If))
    assert ast.unparse(guard.test) == "not _testmaker_enabled()"
    assert isinstance(guard.body[0], ast.Return)
    assert helper.body.index(guard) < helper.body.index(producer_import)

    calls = {node for node in ast.walk(work) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "_run_testmaker"}
    guarded = set()
    for node in ast.walk(work):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            test = test.values[0]
        if isinstance(test, ast.Name) and test.id == "_testmaker_on":
            guarded.update(child for statement in node.body for child in ast.walk(statement) if child in calls)
    assert len(calls) == 4
    assert calls == guarded
    assignments = [node for node in ast.walk(work) if isinstance(node, ast.Name)
                   and node.id == "_testmaker_on" and isinstance(node.ctx, ast.Store)]
    assignment, = assignments
    assert any(isinstance(node, ast.Assign) and assignment in node.targets
               and ast.unparse(node.value) == "_testmaker_enabled()" for node in ast.walk(work))


def test_solver_fail_open_logging_uses_the_module_binding():
    from kernel_reason_log import emit_reason

    assert react_repair.work.__globals__["emit_reason"] is emit_reason
    assert "emit_reason" not in react_repair.work.__code__.co_varnames


def test_repaired_generation_cannot_agree_on_an_out_of_range_obligation(run, monkeypatch):
    from kernel_testmaker_chain import ChainResult, Generation
    from kernel_testmaker_exec import ExecResult, TestOutcome

    monkeypatch.setenv("STATEFRAME_TESTMAKER_FILTER", "strict")
    root, row, _ = run
    code = "def test_o2_result():\n    assert False\n"
    chain = ChainResult([{"entry": "convert"}], {gen: Generation("test_tm_result.py", code) for gen in "ab"})
    execution = ExecResult("RED", [TestOutcome("test_o2_result", 2, "RED", "AssertionError")])
    monkeypatch.setattr("kernel_testmaker_chain.run_chain", lambda *args, **kwargs: chain)
    monkeypatch.setattr("kernel_testmaker_exec.execute", lambda *args, **kwargs: execution)

    def provider(_body):
        pytest.fail("the fixture replaces the generation chain")

    atoms = kernel_testmaker_worker._generate_atoms(root, row["msg"], (7, "Advance a value"), "", provider,
                                            seed=1, max_tokens=1000, python=sys.executable,
                                            check_stop=lambda: None, refusals=[],
                                            retry=lambda: pytest.fail("RED must not trigger another round"))
    assert len(atoms) == 2
    assert all(not atom["validity"]["kept"] for atom in atoms)
    assert all(atom["validity"]["labels"]["f_agree"] == "UNKNOWN" for atom in atoms)


@pytest.mark.host_sandbox
def test_first_green_executes_two_generations_and_admits_once(run, monkeypatch):
    root, row, state = run
    captured, admitted = [], []
    monkeypatch.setenv("STATEFRAME_TESTMAKER_MAX_TOKENS", "4000")
    monkeypatch.setenv("REACT_SLOT_ID", "9")
    monkeypatch.setenv("STATEFRAME_PROMPT_CACHE", "on")
    monkeypatch.delenv("STATEFRAME_PROMPT_CACHE_UNPINNED", raising=False)

    class FakeCapture:
        def __init__(self, journal, step, snapshot_id, *, call_purpose, endpoint_profile):
            assert (step, snapshot_id, call_purpose) == (4, "snapshot", "testmaker")
            assert journal is not state.journal
            assert journal.path.is_relative_to(state.journal.path.parent / "testmaker-requests")

        def send(self, body, endpoint, key):
            assert self.request_kind == self._request_protocol.kind == "testmaker"
            assert kernel_measurement.ACTIVE_REQUEST.get() is self
            assert ACTIVE_RUNTIME.get() is None
            assert threading.current_thread() is not threading.main_thread()
            assert (endpoint, key) == ("endpoint", "key")
            assert body["id_slot"] == 9
            assert body["cache_prompt"] is True
            assert body["model"] is state.model
            assert body["max_tokens"] == 4000
            assert body["temperature"] == 0.6
            assert "tools" not in body
            kind = body["response_format"]["json_schema"]["name"]
            captured.append((kind, body["seed"]))
            if kind == "obligations":
                reply = {"obligations": [{"behavior": "Advance a value", "entry": "convert",
                                          "inputs": "one", "expected": "two"}]}
            elif kind == "test":
                reply = {"filename": "test_tm_example.py", "code": "from adapter import convert\n\n"
                         "def test_o1_advance():\n    assert convert(1) == 2\n"}
            else:
                data = json.loads(body["messages"][-1]["content"])
                assert kind == "consistency" and "def test_visible" in data["visible_tests"]
                assert data["red_tests"][0]["source"].startswith("def test_o1_advance")
                reply = {"contradicts": [] if len(captured) == 4 else [
                    {"test": "test_o1_advance", "visible_test": "test_visible", "reason": "example response"}]}
            return {"message": {"content": json.dumps(reply)}}

    rail = state._blind_witness_state = {}

    def fake_admit(witness_state, records, sources, *, journal):
        assert threading.current_thread() is threading.main_thread()
        assert witness_state is rail and sources == {"issue": row["msg"]} and journal is state.journal
        admitted.append(records)
        return SimpleNamespace(registered=[records[0]["atom_id"]])

    monkeypatch.setattr(kernel_measurement, "RequestCapture", FakeCapture)
    monkeypatch.setitem(sys.modules, "kernel_decomp_atoms", SimpleNamespace(admit_atoms=fake_admit))
    _call(run, "green")
    assert not captured
    state.green = True
    runtime_token = ACTIVE_RUNTIME.set(state)
    capture_token = kernel_measurement.ACTIVE_REQUEST.set(object())
    try:
        _call(run, "green")
        thread = state._testmaker_run.worker.thread
        assert thread.daemon
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert not admitted
        for trigger in ("green", "limit", "done"):
            _call(run, trigger)
        assert ACTIVE_RUNTIME.get() is state
    finally:
        kernel_measurement.ACTIVE_REQUEST.reset(capture_token)
        ACTIVE_RUNTIME.reset(runtime_token)
    assert [name for name, _ in captured] == ["obligations", "test", "test", "consistency", "consistency"]
    assert len({seed for _, seed in captured}) == len(captured)
    assert len(admitted) == 1
    assert [item["validity"]["kept"] for item in admitted[0]] == [True, False]
    paths = [item["test_source"]["path"] for item in admitted[0]]
    assert len(set(paths)) == 2
    assert all(not (root / path).exists() for path in paths)
    assert [kind for kind, _ in state.journal.events] == [
        "testmaker_started", "testmaker_clause_started", "testmaker_clause_generated",
        "testmaker_clause_kept", "testmaker_clause_admitted",
    ]
    assert [fields["n"] for _, fields in state.journal.events[-3:]] == [2, 1, 1]
    react_repair._finish_testmaker(state)


def test_missing_admission_is_reported_without_a_provider_attempt(run, monkeypatch):
    _, _, state = run
    monkeypatch.setitem(sys.modules, "kernel_decomp_atoms", None)
    _call(run, "limit")
    state._testmaker_run.worker.thread.join(timeout=2)
    _call(run, "done")
    assert state.journal.events == [
        ("testmaker_skipped", {"trigger": "limit", "dispatch": False, "reason": "ADMIT_UNAVAILABLE"}),
    ]


def test_visible_sources_are_bound_to_the_starter_inventory(run):
    workspace, row, _ = run
    (workspace / "tests/test_added.py").write_text("def test_added(): pass", encoding="utf-8")
    assert "def test_visible" in kernel_testmaker_worker._visible_tests(workspace, row)
    assert "def test_added" not in kernel_testmaker_worker._visible_tests(workspace, row)
    (workspace / "tests/test_visible.py").write_text("def test_changed(): pass", encoding="utf-8")
    assert kernel_testmaker_worker._visible_tests(workspace, row) == ""


def test_owner_selection_and_span_use_the_same_duplicate_clause(run):
    root, _, _ = run
    issue = "Example task\n\n1. `adapter.py` must return the current value.\n\n" \
            "1. `adapter.py` must return the next value.\n"
    (number, body), = select_clauses(root, issue)
    span = clause_span(issue, number)
    assert span is not None
    assert span.quote.strip() == f"{number}. {body}" == "1. `adapter.py` must return the next value."


def test_runner_recognizes_settings(monkeypatch):
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on")
    monkeypatch.setenv("STATEFRAME_TESTMAKER_FILTER", "strict")
    monkeypatch.setenv("STATEFRAME_TESTMAKER_GROUNDING", "off")
    monkeypatch.setenv("STATEFRAME_TESTMAKER_MAX_TOKENS", "4_000")
    assert runner.engine_switches() >= {
        "STATEFRAME_TESTMAKER", "STATEFRAME_TESTMAKER_FILTER", "STATEFRAME_TESTMAKER_MAX_TOKENS",
        "STATEFRAME_TESTMAKER_GROUNDING",
    }
    switches = runner.resolve_opt_in_switches()
    assert switches["STATEFRAME_TESTMAKER"] == "on"
    assert switches["STATEFRAME_TESTMAKER_FILTER"] == "strict"
    assert switches["STATEFRAME_TESTMAKER_GROUNDING"] == "off"
    assert switches["STATEFRAME_TESTMAKER_MAX_TOKENS"] == "4000"


def test_runner_ships_testmaker_and_its_exact_node_routing_by_default(monkeypatch):
    monkeypatch.delenv("STATEFRAME_TESTMAKER", raising=False)
    monkeypatch.delenv("STATEFRAME_DECOMP_ATOMS", raising=False)
    defaults = runner.resolve_opt_in_switches()
    assert defaults["STATEFRAME_TESTMAKER"] == defaults["STATEFRAME_DECOMP_ATOMS"] == "on"
    assert "STATEFRAME_DECOMP_ATOMS" not in runner.resolve_opt_in_switches(
        profile={"STATEFRAME_TESTMAKER": "off"}
    )
    assert "STATEFRAME_DECOMP_ATOMS" not in runner.resolve_opt_in_switches(
        profile={"STATEFRAME_DECOMP_ATOMS": "off"}
    )
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "off")
    disabled = runner.resolve_opt_in_switches()
    assert disabled["STATEFRAME_TESTMAKER"] == "off"
    assert "STATEFRAME_DECOMP_ATOMS" not in disabled


def test_runner_respects_disabled_witness_execution_for_implicit_atom_routing(monkeypatch):
    monkeypatch.delenv("STATEFRAME_TESTMAKER", raising=False)
    monkeypatch.delenv("STATEFRAME_DECOMP_ATOMS", raising=False)
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    default = runner.resolve_opt_in_switches()
    assert default["STATEFRAME_TESTMAKER"] == "on"
    assert "STATEFRAME_DECOMP_ATOMS" not in default
    assert runner.resolve_opt_in_switches(profile={
        "STATEFRAME_WITNESS_DECOUPLED": "on", "STATEFRAME_SPEC_WITNESSES": "on",
    })["STATEFRAME_DECOMP_ATOMS"] == "on"

    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on")
    assert runner.resolve_opt_in_switches()["STATEFRAME_DECOMP_ATOMS"] == "on"


def test_runner_only_implies_atom_routing_for_work_the_generator_can_take(monkeypatch):
    monkeypatch.delenv("STATEFRAME_TESTMAKER", raising=False)
    monkeypatch.delenv("STATEFRAME_DECOMP_ATOMS", raising=False)
    monkeypatch.delenv("STATEFRAME_WITNESS_EXECUTION", raising=False)
    assert "STATEFRAME_DECOMP_ATOMS" not in runner.resolve_opt_in_switches(task="Update the adapter.")
    numbered = "1. Update the adapter."
    assert runner.resolve_opt_in_switches(task=numbered)["STATEFRAME_DECOMP_ATOMS"] == "on"
    assert "STATEFRAME_DECOMP_ATOMS" not in runner.resolve_opt_in_switches(
        task=numbered, overrides={"STATEFRAME_TESTMAKER": "off"},
    )
