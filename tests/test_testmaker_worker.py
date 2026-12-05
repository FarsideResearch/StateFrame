"""Exercise scheduling independently of provider speed and the live solver workspace."""
from __future__ import annotations

import json
import pickle
import sys
from threading import Event, get_ident
from time import monotonic
from types import SimpleNamespace

import kernel_requirement_recheck
import kernel_testmaker
import kernel_testmaker_worker
import pytest


@pytest.fixture
def worker_run(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "adapter.py").write_text("initial\n", encoding="utf-8")
    events = []
    state = SimpleNamespace(
        green=True,
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))),
    )
    issue = "1. adapter updates the value.\n2. adapter returns the value.\n3. adapter reads the value."
    row = {"msg": issue, "python": sys.executable}
    monkeypatch.setattr(kernel_requirement_recheck, "_green_now", lambda state: state.green)
    return workspace, state, row, events


def _start(run, provider, trigger="green"):
    workspace, state, row, _ = run
    kernel_testmaker.fire(state, row, "", workspace, provider=lambda: provider, trigger=trigger, max_tokens="1")
    return state._testmaker_run.worker


def _atom(number):
    return {"atom_id": str(number), "validity": {"kept": True}}


@pytest.mark.parametrize("fallback", ["limit", "done"])
def test_fallback_returns_when_provider_is_stuck(worker_run, monkeypatch, fallback):
    _, state, _, events = worker_run
    state.green = False
    entered, release = Event(), Event()
    attempts = []

    def provider(_body):
        entered.set()
        release.wait()
        return "{}"

    def generate(_workspace, _issue, clause, _visible, call, **_options):
        attempts.append(clause[0])
        call({})
        return [_atom(clause[0])]

    monkeypatch.setattr(kernel_testmaker_worker, "_generate_atoms", generate)
    worker = None
    try:
        started = monotonic()
        worker = _start(worker_run, provider, fallback)
        assert entered.wait(2)
        assert monotonic() - started < 1
        started = monotonic()
        assert _start(worker_run, provider, "done") is worker
        assert _start(worker_run, provider, "limit") is worker
        assert monotonic() - started < 0.2
        assert not hasattr(state, "_blind_witness_state")
        assert attempts == [1]
        assert not any(kind == "testmaker_clause_generated" for kind, _ in events)
        started = monotonic()
        kernel_testmaker.finish(state)
        assert monotonic() - started < 2
        assert worker.thread.is_alive()
    finally:
        release.set()
        if worker is not None:
            worker.thread.join(timeout=2)
    assert not worker.thread.is_alive()
    assert worker.ready.empty()


@pytest.mark.parametrize("crash", [False, True])
def test_completed_clause_survives_blocked_or_crashed_worker(worker_run, monkeypatch, crash):
    _, state, row, events = worker_run
    entered, release = Event(), Event()
    solver = get_ident()
    admissions = []

    def provider(_body):
        entered.set()
        release.wait()
        return "{}"

    def generate(_workspace, _issue, clause, _visible, call, **_options):
        assert get_ident() != solver
        if clause[0] == 2:
            if crash:
                raise SystemExit
            call({})
        return [_atom(clause[0])]

    def admit(rail, records, sources, *, journal):
        assert get_ident() == solver
        assert sources == {"issue": row["msg"]} and journal is state.journal
        admissions.extend(record["atom_id"] for record in records)
        return SimpleNamespace(registered=admissions.copy())

    monkeypatch.setattr(kernel_testmaker_worker, "_generate_atoms", generate)
    monkeypatch.setattr("kernel_decomp_atoms.admit_atoms", admit)
    worker = _start(worker_run, provider)
    try:
        if crash:
            worker.thread.join(timeout=2)
            assert not worker.thread.is_alive()
        else:
            assert entered.wait(2)
        assert not admissions
        started = monotonic()
        kernel_testmaker.drain(state)
        assert monotonic() - started < 0.2
        assert admissions == ["1"]
        started = monotonic()
        kernel_testmaker.finish(state)
        assert monotonic() - started < 2
        assert state._testmaker_attempted == ({1, 2} if crash else {1})
        assert [fields["reason"] for kind, fields in events if kind == "testmaker_failed"] == (
            ["TESTMAKER_ERROR"] if crash else []
        )
    finally:
        release.set()
        worker.thread.join(timeout=2)


def test_worker_uses_private_snapshot_and_resume_skips_attempted(worker_run, monkeypatch):
    workspace, state, row, events = worker_run
    entered, release = Event(), Event()
    observed = []
    clause = 1

    def generate(snapshot, _issue, selected, _visible, _provider, **_options):
        assert snapshot != workspace and not snapshot.is_relative_to(workspace)
        if selected[0] == clause:
            entered.set()
            assert release.wait(2)
        observed.append((selected[0], (snapshot / "adapter.py").read_text(encoding="utf-8")))
        if selected[0] == 1:
            raise RuntimeError("generation stopped")
        return []

    monkeypatch.setattr(kernel_testmaker_worker, "_generate_atoms", generate)
    worker = _start(worker_run, None)
    try:
        assert entered.wait(2)
        (workspace / "adapter.py").write_text("updated\n", encoding="utf-8")
    finally:
        release.set()
        worker.thread.join(timeout=2)
    assert not worker.thread.is_alive()
    kernel_testmaker.drain(state)
    assert observed == [(1, "initial\n")]
    assert state._testmaker_attempted == {1}

    # Checkpoint the producer's durable cursor and process-local handle while it
    # is still installed. A resumed process has no reference to the old daemon.
    attempted, handle = pickle.loads(pickle.dumps((state._testmaker_attempted, state._testmaker_run)))
    restored = SimpleNamespace(green=False, journal=state.journal, _testmaker_attempted=attempted,
                               _testmaker_trigger=state._testmaker_trigger,
                               _testmaker_run=handle)
    resumed = (workspace, restored, row, events)
    resumed_worker = _start(resumed, None)
    resumed_worker.thread.join(timeout=2)
    kernel_testmaker.finish(restored)
    assert observed == [(1, "initial\n"), (2, "updated\n"), (3, "updated\n")]
    assert restored._testmaker_attempted == {1, 2, 3}
    assert [fields["selected"] for kind, fields in events if kind == "testmaker_started"] == [[1, 2, 3], [2, 3]]
    kernel_testmaker.finish(state)


def test_precision_refusal_receives_exact_node_and_prevents_admission(worker_run, monkeypatch):
    from kernel_testmaker_chain import ChainResult, Generation
    from kernel_testmaker_exec import ExecResult, TestOutcome

    workspace, state, row, events = worker_run
    row["msg"] = "1. The adapter updates the value."
    code = "def test_o1_update():\n    assert False\n\ndef test_o1_existing():\n    assert True\n"
    generated = ChainResult([{}], {"a": Generation("test_tm_example.py", code)})
    executed = ExecResult("RED", [TestOutcome("test_o1_update", 1, "RED", "AssertionError")])
    refused = []
    monkeypatch.setattr("kernel_testmaker_chain.run_chain", lambda *args, **kwargs: generated)
    monkeypatch.setattr("kernel_testmaker_exec.execute", lambda *args, **kwargs: executed)

    def refuse(candidate, snapshot, issue):
        assert snapshot != workspace
        assert issue == row["msg"]
        assert candidate["source"]["quote"] == issue
        assert candidate["validity"]["kept"] is True
        assert candidate["operands"][0]["symbol"].endswith("::test_o1_update")
        assert "test_o1_update" in candidate["test_source"]["code"]
        assert "test_o1_existing" not in candidate["test_source"]["code"]
        refused.append(candidate)
        return "wrong_operation"

    def admit(_rail, records, _sources, *, journal):
        pytest.fail("a refused candidate must never reach admission")

    monkeypatch.setattr("kernel_testmaker_filters.precision_refusal", refuse, raising=False)
    monkeypatch.setattr("kernel_decomp_atoms.admit_atoms", admit)
    worker = _start(worker_run, None)
    worker.thread.join(timeout=2)
    kernel_testmaker.finish(state)
    assert len(refused) == 1
    assert [fields["reason"] for kind, fields in events if kind == "testmaker_precision_refused"] == ["wrong_operation"]
    assert [fields["n"] for kind, fields in events if kind in {
        "testmaker_clause_generated", "testmaker_clause_kept", "testmaker_clause_admitted",
    }] == [1, 0, 0]


def test_resume_folds_the_attempted_cursor_from_the_continuation_journal(worker_run, monkeypatch):
    _, state, _, events = worker_run
    state.green = False
    state.resume_worker_state = {}
    state.journal.records = lambda: iter((
        {"kind": "testmaker_started", "trigger": "green", "selected": [1, 2, 3]},
        {"kind": "testmaker_clause_generated", "clause": 1},
        {"kind": "testmaker_clause_started", "clause": 2},
        {"kind": "testmaker_clause_retry", "clause": 2},
    ))
    monkeypatch.setattr(kernel_testmaker_worker, "_generate_atoms", lambda *args, **kwargs: [])
    worker = _start(worker_run, None)
    worker.thread.join(timeout=2)
    kernel_testmaker.finish(state)
    assert state._testmaker_attempted == {1, 2, 3}
    assert [(fields["selected"], fields["trigger"]) for kind, fields in events if kind == "testmaker_started"] == [
        ([2, 3], "green")
    ]


def test_scratch_configuration_cannot_point_into_the_live_workspace(worker_run, monkeypatch):
    workspace, state, _, events = worker_run
    monkeypatch.setenv("TMPDIR", str(workspace / "scratch"))
    assert _start(worker_run, None) is None
    assert not (workspace / "scratch").exists()
    assert events == [("testmaker_failed", {
        "trigger": "green", "dispatch": False, "reason": "TESTMAKER_ERROR",
    })]
    kernel_testmaker.finish(state)


def test_snapshot_runs_in_worker_and_rejects_a_file_edited_during_copy(worker_run, monkeypatch):
    from stateframe.workcopy import _Copies

    workspace, state, _, events = worker_run
    source = workspace / "adapter.py"
    copying, release = Event(), Event()
    copy = _Copies.file
    solver = get_ident()

    def gated_copy(self, *args, **kwargs):
        assert get_ident() != solver
        copying.set()
        assert release.wait(2)
        return copy(self, *args, **kwargs)

    monkeypatch.setattr(_Copies, "file", gated_copy)
    worker = _start(worker_run, lambda body: pytest.fail("unstable snapshot reached provider"))
    try:
        assert copying.wait(2)
        source.write_text("changed\n", encoding="utf-8")
    finally:
        release.set()
        worker.thread.join(timeout=2)
        kernel_testmaker.finish(state)
    assert not worker.thread.is_alive()
    assert source.read_text(encoding="utf-8") == "changed\n"
    assert [kind for kind, _ in events] == ["testmaker_failed"]


@pytest.mark.parametrize(
    ("first_pair", "extra_verdict", "retry_expected"),
    [
        (("GREEN", "GREEN"), "GREEN", True),
        (("GREEN", "GREEN"), "RED", True),
        (("GREEN", "UNKNOWN"), "GREEN", False),
        (("GREEN", "RED"), "GREEN", False),
    ],
)
def test_retries_exactly_one_pair_only_after_two_green_generations(
    worker_run, monkeypatch, first_pair, extra_verdict, retry_expected,
):
    from kernel_testmaker_exec import ExecResult, TestOutcome

    _, state, row, events = worker_run
    row["msg"] = "1. The adapter updates the value."
    started, release = Event(), Event()
    calls, executions = [], []
    verdicts = iter((*first_pair, extra_verdict, extra_verdict))

    def provider(body):
        kind = body["response_format"]["json_schema"]["name"]
        calls.append((kind, body["seed"]))
        if kind == "obligations":
            response = {"obligations": [{"behavior": "Update", "entry": "adapter",
                                         "inputs": "value", "expected": "updated value"}]}
        else:
            assert kind == "test"
            if body["seed"] % 100 == 3:
                started.set()
                assert release.wait(2)
            response = {"filename": "test_tm_update.py", "code": "def test_o1_update():\n    assert True\n"}
        return json.dumps(response)

    def execute(_workspace, filename, _code, **_kwargs):
        executions.append(filename)
        verdict = next(verdicts)
        return ExecResult(verdict, [TestOutcome("test_o1_update", 1, verdict, "AssertionError")])

    monkeypatch.setattr("kernel_testmaker_exec.execute", execute)
    worker = _start(worker_run, provider)
    try:
        if retry_expected:
            assert started.wait(2)
            kernel_testmaker.drain(state)
            assert state._testmaker_attempted == set()
            assert [fields["clause"] for kind, fields in events if kind == "testmaker_clause_retry"] == [1]
    finally:
        release.set()
        worker.thread.join(timeout=2)
        kernel_testmaker.finish(state)

    kind, seed = calls[0]
    assert kind == "obligations"
    rounds = 4 if retry_expected else 2
    assert calls[1:] == [("test", seed * 100 + index) for index in range(1, rounds + 1)]
    assert len(set(executions)) == rounds
    assert state._testmaker_attempted == {1}
    assert [fields["clause"] for kind, fields in events if kind == "testmaker_clause_retry"] == (
        [1] if retry_expected else []
    )
