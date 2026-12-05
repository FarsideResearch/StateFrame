"""Exercise clause slots against registered atoms, request clocks and replay."""
from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import kernel_done_deferral as done_deferral
import kernel_testmaker as producer
import kernel_witness_execution as execution
import pytest
from kernel_blind_witness import witness_paths
from kernel_decomp_atoms import admit_atoms, bind_receipt
from kernel_first_green_disclosure import (
    RED_BYTES_PER_REQUEST,
    carry_witness_reds,
    settle_witness_reds,
)
from kernel_red_group import frame_group
from kernel_testmaker_atoms import build_atoms
from kernel_testmaker_worker import Completed, Worker
from stateframe.engine.probes import react_repair
from test_testmaker_atoms import _Label

ISSUE = "\n".join(f"{number}. Expect the stated outcome." for number in range(1, 41))


def _runtime():
    return SimpleNamespace(journal=Mock(), decision_budget=SimpleNamespace(model_decisions_used=0))


def _queue(runtime, counts=(2, 2, 2, 1)):
    worker = Worker()
    runtime._testmaker_run = producer._Run("limit", ISSUE, worker)
    for number, count in enumerate(counts, 1):
        worker.ready.put(_completed(number, count))
    return worker


def _completed(number, count, *, locations=(), owner="", failure="E   AssertionError: sample"):
    names = [f"test_o1_sample_{index}" for index in range(count)]
    code = "\n\n".join(f"def {name}():\n    assert False\n" for name in names)
    records = build_atoms(ISSUE, number, [_Label("a", name) for name in names],
                          {"a": ("test_sample.py", code)})
    reds = {
        record["atom_id"]: {
            "node": record["operands"][0]["symbol"], "failure": failure, "owner": owner,
            "group": frame_group(locations[index]) if index < len(locations) else owner,
        }
        for index, record in enumerate(records)
    }
    return Completed(number, records, [], reds)


def _observe(runtime, passing=(), *, revision="tree", visible=(), observations=None):
    rail = runtime._blind_witness_state
    bindings = execution.atom_checks(rail)
    rows = [
        execution._verdict(atom, item["node"], revision,
                           "pass" if atom in passing else "product_red",
                           (observations or {}).get(atom, "Check result"))
        for atom, item in bindings.items()
    ]
    rail["witness_execution"] = {
        "revision": revision, "sources": dict(bindings), "decomp_atoms": True,
        "receipts": [asdict(row) for row in (*rows, *visible)],
        "delivered": rail.get("witness_execution", {}).get("delivered", {}),
    }


def _admission(runtime):
    return runtime._blind_witness_state[producer.ADMISSION_KEY]


def _advance(runtime, requests):
    runtime.decision_budget.model_decisions_used = requests
    return producer.drain(runtime)


def _pending(runtime):
    return {row.obligation_id for row in execution.pending_product_reds(runtime)}


def _journal(runtime, kind):
    return [call.kwargs for call in runtime.journal.emit.call_args_list if call.args == (kind,)]


def _ordinary(runtime):
    body = {"messages": []}
    reds = carry_witness_reds(runtime, body["messages"], call_purpose="ORDINARY")
    return reds, body


def _deliver(runtime, reds, body, request):
    settle_witness_reds(runtime, runtime.journal, reds, json.dumps(body).encode(), body, request)


def _write_value(root, clause, expression):
    (root / f"sample_{clause}.py").write_text(f"def value():\n    return {expression}\n", encoding="utf-8")


def _frozen_case(tmp_path, clauses=1):
    runtime = _runtime()
    runtime.journal = Mock(spec=["emit", "path"], path=tmp_path / "events.jsonl")
    root = tmp_path / "workspace"
    root.mkdir()
    issue = "\n".join(f"{clause}. `value` in `sample_{clause}.py` returns 2."
                      for clause in range(1, clauses + 1))
    worker = Worker()
    runtime._testmaker_run = producer._Run("limit", issue, worker)
    atoms = {}
    for clause in range(1, clauses + 1):
        _write_value(root, clause, "0")
        name = "test_o1_value"
        code = f"from sample_{clause} import value\n\ndef {name}():\n    assert value() == 2\n"
        records = build_atoms(issue, clause, [_Label("a", name)], {"a": ("test_sample.py", code)})
        record, = records
        atoms[clause] = atom = record["atom_id"]
        owner = f"module:sample_{clause}.py"
        worker.ready.put(Completed(clause, records, [], {atom: {
            "node": record["operands"][0]["symbol"], "failure": "AssertionError: assert 0 == 2",
            "owner": owner, "group": owner,
        }}))
    return runtime, root, atoms


def _execute_frozen(runtime, root):
    return execution.execute_current(
        root, runtime._blind_witness_state, runtime.journal, visible_check=lambda: True,
    )


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "on")
    monkeypatch.setattr(execution, "_EXECUTED_ROOTS", {})


@pytest.fixture
def frozen_green(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
    runtime, root, atoms = _frozen_case(tmp_path)
    assert producer.drain(runtime) == 1
    red, = _execute_frozen(runtime, root)
    assert red.obligation_id == atoms[1] and red.outcome == "product_red"
    reds, body = _ordinary(runtime)
    assert [row for row, _ in reds] == [red]
    _deliver(runtime, reds, body, "initial-red")
    assert _pending(runtime) == set()
    assert execution.open_product_reds(runtime) == (red,)

    _write_value(root, 1, "2")
    green, = _execute_frozen(runtime, root)
    assert green.outcome == "pass" and green.node_id == red.node_id
    assert green.revision != red.revision
    repair, = _journal(runtime, "witness_repair_verified")
    assert (repair["red_receipt"], repair["pass_receipt"]) == (red.receipt_id, green.receipt_id)
    _advance(runtime, 1)
    assert not _admission(runtime)["live"]
    assert [(row["clause"], row["reason"]) for row in _journal(runtime, "testmaker_clause_released")] == [
        (1, "green"),
    ]
    return runtime, root, green


@pytest.mark.host_sandbox
@pytest.mark.parametrize("cold_resume", [False, True], ids=["live", "cold-resume"])
def test_frozen_green_release_reopens_and_next_repair_clears(frozen_green, cold_resume):
    before, root, green = frozen_green
    rail = before._blind_witness_state
    original = bind_receipt(rail, green)
    bindings = json.loads(json.dumps(execution.atom_checks(before)))
    paths = witness_paths(rail)
    sealed = rail["witness_frozen"][green.obligation_id]
    frozen_path = Path(sealed["frozen"])
    frozen_source = frozen_path.read_bytes()
    assert not (root / sealed["path"]).exists()
    runtime = before
    if cold_resume:
        runtime = _runtime()
        runtime.journal = Mock(spec=["emit", "path"], path=before.journal.path)
        runtime._blind_witness_state = json.loads(json.dumps(rail))
        assert execution.current_verdicts(runtime) == (green,)
        assert not _admission(runtime)["live"]
    issue = before._testmaker_run.issue

    def advance(request):
        if cold_resume:
            runtime.decision_budget.model_decisions_used = request
            return producer.fire(
                runtime, {"msg": issue}, "", root, trigger="limit", max_tokens="1", replaying=True,
                provider=lambda: pytest.fail("Restoring a released clause must reuse its frozen source"),
            )
        return _advance(runtime, request)

    _write_value(root, 1, "3")
    regressed, = _execute_frozen(runtime, root)
    rebound = bind_receipt(runtime._blind_witness_state, regressed)
    assert (rebound.atom_id, rebound.node_id, rebound.source_digest) == (
        original.atom_id, original.node_id, original.source_digest,
    )
    assert rebound.outcome == "product_red"
    assert regressed.revision != green.revision and regressed.receipt_id != green.receipt_id
    assert regressed.receipt_id in execution.regressed_receipts(runtime)
    assert execution.reds_are_current(runtime)

    advance(2)
    advance(3)
    assert execution.atom_checks(runtime) == bindings
    assert witness_paths(runtime._blind_witness_state) == paths
    reds, body = _ordinary(runtime)
    assert [row for row, _ in reds] == [regressed]
    assert regressed.node_id in body["messages"][0]["content"]
    react_repair._record_decoupled_witness_done(runtime._blind_witness_state, runtime.journal)
    report, = _journal(runtime, "witness_done_open")
    assert report["pending_reds"] == [regressed.receipt_id]
    _deliver(runtime, reds, body, "regressed-red")
    assert not _pending(runtime)
    deferred = done_deferral.decide(runtime, runtime.journal)
    assert deferred and deferred["reds"] == [regressed.receipt_id]

    _write_value(root, 1, "1 + 1")
    repaired, = _execute_frozen(runtime, root)
    assert repaired.outcome == "pass" and repaired.node_id == original.node_id
    assert repaired.revision not in {green.revision, regressed.revision}
    advance(4)
    assert not _admission(runtime)["live"]
    assert not _ordinary(runtime)[0]
    assert execution.open_product_reds(runtime) == ()
    assert done_deferral.decide(runtime, runtime.journal) is None
    assert execution.atom_checks(runtime) == bindings
    assert witness_paths(runtime._blind_witness_state) == paths
    assert _admission(runtime)["atom_clauses"] == {green.obligation_id: "1"}
    assert frozen_path.read_bytes() == frozen_source
    repairs = _journal(runtime, "witness_repair_verified")
    assert (repairs[-1]["red_receipt"], repairs[-1]["pass_receipt"]) == (
        regressed.receipt_id, repaired.receipt_id,
    )


@pytest.mark.host_sandbox
def test_frozen_regression_makes_progress_without_evicting_delivered_red(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")
    runtime, root, atoms = _frozen_case(tmp_path, clauses=4)
    assert producer.drain(runtime) == 2
    initial = _execute_frozen(runtime, root)
    reds, body = _ordinary(runtime)
    assert {row for row, _ in reds} == set(initial)
    assert {row.obligation_id for row in initial if row.outcome == "product_red"} == {atoms[1], atoms[2]}
    _deliver(runtime, reds, body, "original-reds")

    _write_value(root, 1, "2")
    _execute_frozen(runtime, root)
    _advance(runtime, 1)
    assert set(_admission(runtime)["live"]) == {"2", "3"}
    assert any(entry["number"] == 4 for entry in _admission(runtime)["held"])

    def boundary(request):
        _execute_frozen(runtime, root)
        _advance(runtime, request)
        _execute_frozen(runtime, root)
        live = _admission(runtime)["live"]
        assert len({entry.get("group", clause) for clause, entry in live.items()}) <= 2
        assert "2" in live
        assert atoms[2] in {row.obligation_id for row in execution.open_product_reds(runtime)}
        return {row.obligation_id for row, _ in _ordinary(runtime)[0]}

    _write_value(root, 1, "3")
    assert atoms[1] not in boundary(2)
    returned, = [row for row in execution.current_verdicts(runtime)
                 if row.obligation_id == atoms[1] and row.outcome == "product_red"]
    refusal = done_deferral.decide(runtime, runtime.journal)
    assert refusal and returned.receipt_id in refusal["reds"]
    reshow, body = _ordinary(runtime)
    assert returned not in [row for row, _ in reshow]
    assert any(returned.node_id in message["content"] for message in body["messages"])
    execution.settle_red_reshow(runtime)

    # Either normal waiter can use the available window. On subsequent boundaries
    # both can pass, so neither can keep the regression from an admission slot.
    _write_value(root, 3, "2")
    _write_value(root, 4, "2")
    ordinary_atoms = set()
    for request in (3, 9, 15, 21):
        ordinary_atoms.update(boundary(request))
        if atoms[1] in ordinary_atoms:
            break
    assert atoms[1] in ordinary_atoms

    _write_value(root, 1, "1 + 1")
    for request in (22, 28, 34):
        boundary(request)
        if atoms[4] in execution.atom_checks(runtime):
            break
    assert atoms[4] in execution.atom_checks(runtime)
    assert not any(row["clause"] == 2 for row in _journal(runtime, "testmaker_clause_deferred"))
    assert not any(row["clause"] == 2 for row in _journal(runtime, "testmaker_clause_retired"))


@pytest.mark.host_sandbox
def test_cold_returned_red_waits_for_current_tree_execution(frozen_green):
    runtime, root, green = frozen_green
    _write_value(root, 1, "3")
    current_red, = _execute_frozen(runtime, root)
    _advance(runtime, 2)
    assert current_red in execution.open_product_reds(runtime)
    restored = json.loads(json.dumps(runtime._blind_witness_state))
    _write_value(root, 1, "1 + 1")
    assert execution.current_verdicts(restored) == (current_red,)
    assert execution.open_product_reds(restored) == ()
    cold = _runtime()
    cold._blind_witness_state = restored
    fresh, = _execute_frozen(cold, root)
    assert fresh.outcome == "pass" and fresh.node_id == green.node_id
    assert not done_deferral.has_open_reds(cold)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("control", ["stale-tree", "foreign-source", "foreign-node"])
def test_frozen_release_ignores_stale_and_foreign_evidence(frozen_green, control):
    runtime, root, green = frozen_green
    _write_value(root, 1, "3")
    red, = _execute_frozen(runtime, root)
    assert red.outcome == "product_red" and red.node_id == green.node_id
    assert red.receipt_id in execution.regressed_receipts(runtime)
    observed = runtime._blind_witness_state["witness_execution"]
    if control == "stale-tree":
        _write_value(root, 1, "1 + 1")
        assert not execution.reds_are_current(runtime)
    elif control == "foreign-source":
        atom = red.obligation_id
        observed["sources"][atom] = {**observed["sources"][atom], "sha256": "0" * 64}
    else:
        observed["receipts"][0]["node_id"] = "tests/_witness/test_W_O1.py::test_foreign"

    _advance(runtime, 2)
    assert not _admission(runtime)["live"]
    assert not _ordinary(runtime)[0]
    assert not done_deferral.has_open_reds(runtime)


@pytest.mark.parametrize("status", ["deferred", "retired"], ids=["dormant", "retired"])
def test_dormant_or_retired_clause_does_not_reopen(monkeypatch, status):
    monkeypatch.setattr(producer, "TESTMAKER_LIVE_CLAUSES", 1)
    runtime = _runtime()
    _queue(runtime, (1, 1))
    assert producer.drain(runtime) == 1
    first, = _admission(runtime)["live"]["1"]["outcomes"]
    _observe(runtime)
    _advance(runtime, 6)
    other, = _admission(runtime)["live"]["2"]["outcomes"]
    if status == "retired":
        _observe(runtime)
        _advance(runtime, 12)
        _advance(runtime, 18)
        assert "1" in _admission(runtime)["retired"]
        request = 19
    else:
        assert [entry["clause"] for entry in _admission(runtime)["deferred"]] == ["1"]
        _observe(runtime)
        reds, body = _ordinary(runtime)
        assert [row.obligation_id for row, _ in reds] == [other]
        _deliver(runtime, reds, body, "active-red")
        request = 7

    _observe(runtime, (first,), revision="nonlive-green")
    passing = next(row for row in execution.current_verdicts(runtime) if row.obligation_id == first)
    _advance(runtime, request)
    _observe(runtime, (other,) if status == "retired" else (), revision="nonlive-regression")
    red = next(row for row in execution.current_verdicts(runtime) if row.obligation_id == first)
    observed = runtime._blind_witness_state["witness_execution"]
    observed["passed"] = {passing.node_id: passing.receipt_id}
    observed["regressed"] = {red.receipt_id: passing.receipt_id}
    _advance(runtime, request + 1)
    assert "1" not in _admission(runtime)["live"]
    assert first not in {row.obligation_id for row in execution.open_product_reds(runtime)}
    assert first not in {row.obligation_id for row, _ in _ordinary(runtime)[0]}


@pytest.mark.host_sandbox
@pytest.mark.parametrize("switch", [None, "off"], ids=["unset", "off"])
def test_testmaker_off_leaves_released_state_and_atom_carrier_unchanged(frozen_green, monkeypatch, switch):
    runtime, root, _ = frozen_green
    if switch is None:
        monkeypatch.delenv("STATEFRAME_TESTMAKER")
    else:
        monkeypatch.setenv("STATEFRAME_TESTMAKER", switch)

    def unexpected_provider(*args, **kwargs):
        pytest.fail("Disabled TESTMAKER attempted to create a provider")

    monkeypatch.setattr(react_repair, "_testmaker_provider", unexpected_provider)
    _write_value(root, 1, "3")
    red, = _execute_frozen(runtime, root)
    assert red.outcome == "product_red"
    rail = runtime._blind_witness_state
    before = json.dumps(rail)
    ordinary, body = _ordinary(runtime)
    assert [row for row, _ in ordinary] == [red]
    wire = json.dumps(body).encode()

    issue = runtime._testmaker_run.issue
    for trigger in ("green", "done", "limit"):
        assert react_repair._run_testmaker(runtime, {"msg": issue}, "", root, "", "", trigger=trigger) == 0
    after, body = _ordinary(runtime)
    assert after == ordinary and json.dumps(body).encode() == wire
    assert json.dumps(rail) == before
    assert not _admission(runtime)["live"]


@pytest.mark.parametrize("first_kept", [True, False])
def test_one_binding_for_a_generated_node_across_admission_and_replay(tmp_path, first_kept):
    name = "test_o1_sample"
    records = build_atoms(
        ISSUE,
        1,
        [_Label("a", name, kept=first_kept), _Label("b", name)],
        {
            "a": ("test_sample_a.py", f"def {name}():\n    assert 1 == 2\n"),
            "b": ("test_sample_b.py", f"def {name}():\n    actual = 1\n    assert actual == 2\n"),
        },
    )
    first, second = records
    assert first["atom_id"] != second["atom_id"]
    winner = first if first_kept else second
    atom = winner["atom_id"]
    source = winner["test_source"]
    boundary = tmp_path / "ready.json"
    live = _runtime()
    worker = Worker()
    run = producer._Run("limit", ISSUE)
    worker.ready.put(Completed(1, records, [], {}))
    live._testmaker_run = producer._Run(run.trigger, run.issue, worker)

    assert producer.drain(live, ready_path=boundary) == 1
    replay = _runtime()
    assert producer.drain(replay, run=run, ready_path=boundary, replaying=True) == 1
    assert _journal(replay, "testmaker_clause_admitted") == _journal(live, "testmaker_clause_admitted")

    for runtime in (live, replay):
        state = runtime._blind_witness_state
        assert list(execution.atom_checks(state)) == [atom]
        assert list(witness_paths(state).values()) == [source["path"]]
        assert _admission(runtime)["atom_clauses"] == {atom: "1"}

    restored = json.loads(json.dumps(live._blind_witness_state))
    result = admit_atoms(restored, records, {"issue": ISSUE}, journal=None)
    assert result.registered == []
    assert restored == live._blind_witness_state


def test_green_releases_and_stall_defers_without_removing_witness_state():
    runtime = _runtime()
    _queue(runtime)
    assert producer.drain(runtime) == 4
    live = _admission(runtime)["live"]
    assert list(live) == ["1", "2"]
    assert producer.held_atom_count(runtime) == 3
    _observe(runtime)
    messages = []
    reds = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    assert len(reds) == 4
    assert len({block for _, block in reds}) == 2
    assert messages[0]["content"].count("\n- held: ") == 2

    repaired = tuple(live["1"]["outcomes"])
    _observe(runtime, repaired[:1], revision="partial")
    assert _advance(runtime, 1) == 0
    _observe(runtime, repaired, revision="repaired")
    assert _advance(runtime, 2) == 2
    assert list(live) == ["2", "3"]
    assert producer.held_atom_count(runtime) == 1

    stalled = set(live["2"]["outcomes"])
    _observe(runtime, repaired, revision="later")
    assert _advance(runtime, 5) == 0
    assert _advance(runtime, 6) == 1
    assert list(live) == ["3", "4"]
    assert producer.held_atom_count(runtime) == 2
    assert [(row["clause"], row["reason"]) for row in _journal(runtime, "testmaker_clause_released")] == [
        (1, "green"),
    ]
    assert [row["clause"] for row in _journal(runtime, "testmaker_clause_deferred")] == [2]
    assert [row["n"] for row in _journal(runtime, "testmaker_clause_admitted")] == [2, 2, 2, 1]
    _observe(runtime, repaired, revision="new")
    assert _pending(runtime).isdisjoint(stalled | set(repaired))
    messages = []
    assert len(carry_witness_reds(runtime, messages, call_purpose="ORDINARY")) == 3
    assert messages[0]["content"].count("\n- held: ") == 1
    assert messages[0]["content"].endswith(": Check result")
    assert stalled <= {row.obligation_id for row in execution.current_verdicts(runtime)}
    assert len(execution.atom_checks(runtime)) == 7


def test_single_stalled_clause_keeps_its_slot_without_waiters():
    runtime = _runtime()
    _queue(runtime, (1,))
    assert producer.drain(runtime) == 1
    _observe(runtime)
    for requests in (6, 12, 24):
        assert _advance(runtime, requests) == 0
    assert list(_admission(runtime)["live"]) == ["1"]
    assert [row["clause"] for row in _journal(runtime, "testmaker_clause_admitted")] == [1]
    for kind in ("testmaker_clause_deferred", "testmaker_clause_readmitted", "testmaker_clause_retired"):
        assert not _journal(runtime, kind)


def test_green_release_fills_waiter_without_deferring_a_stalled_clause():
    runtime = _runtime()
    _queue(runtime, (1, 1, 1))
    assert producer.drain(runtime) == 2
    first, = _admission(runtime)["live"]["1"]["outcomes"]
    _observe(runtime, (first,))
    assert _advance(runtime, 6) == 1
    assert list(_admission(runtime)["live"]) == ["2", "3"]
    assert not _journal(runtime, "testmaker_clause_deferred")


def test_waiting_clause_forces_rotation_and_readmission(monkeypatch):
    monkeypatch.setattr(producer, "TESTMAKER_LIVE_CLAUSES", 1)
    runtime = _runtime()
    _queue(runtime, (1, 1))
    assert producer.drain(runtime) == 1
    first, = _admission(runtime)["live"]["1"]["outcomes"]
    _observe(runtime)
    assert _advance(runtime, 6) == 1
    assert list(_admission(runtime)["live"]) == ["2"]
    assert [row["clause"] for row in _admission(runtime)["deferred"]] == ["1"]
    _observe(runtime)
    assert first not in _pending(runtime)

    assert _advance(runtime, 12) == 0
    assert list(_admission(runtime)["live"]) == ["1"]
    assert _pending(runtime) == {first}
    assert [row["clause"] for row in _journal(runtime, "testmaker_clause_admitted")] == [1, 2]
    assert _journal(runtime, "testmaker_clause_readmitted") == [
        {"trigger": "limit", "dispatch": False, "clause": 1, "group": "clause:1", "cycle": 2},
    ]

    assert _advance(runtime, 18) == 0
    assert _admission(runtime)["retired"] == ["1"]
    assert list(_admission(runtime)["live"]) == ["2"]
    assert first not in _pending(runtime)
    assert first in execution.atom_checks(runtime)


def test_delivered_red_keeps_its_slot_across_revision_and_checkpoint(monkeypatch):
    monkeypatch.setattr(producer, "TESTMAKER_LIVE_CLAUSES", 1)
    runtime = _runtime()
    _queue(runtime, (1, 1))
    assert producer.drain(runtime) == 1
    _observe(runtime)
    assert _advance(runtime, 6) == 1
    _observe(runtime)
    assert _advance(runtime, 12) == 0
    delivered, = execution.pending_product_reds(runtime)
    execution.mark_delivered(runtime, (delivered,), "request")
    assert execution.open_product_reds(runtime) == (delivered,)
    assert not execution.pending_product_reds(runtime)
    assert _advance(runtime, 18) == 0
    assert list(_admission(runtime)["live"]) == ["1"]

    restored = _runtime()
    restored._testmaker_run = producer._Run("limit", ISSUE)
    restored._blind_witness_state = json.loads(json.dumps(runtime._blind_witness_state))
    _observe(restored, revision="unrelated edit")
    assert _advance(restored, 24) == 0
    current, = execution.open_product_reds(restored)
    assert current.obligation_id == delivered.obligation_id
    assert current.receipt_id != delivered.receipt_id
    assert _admission(restored)["retired"] == []
    assert list(_admission(restored)["live"]) == ["1"]
    assert [row["clause"] for row in _admission(restored)["deferred"]] == ["2"]
    assert not _journal(restored, "testmaker_clause_retired")

    _observe(restored, (delivered.obligation_id,), revision="repaired")
    assert _advance(restored, 25) == 0
    assert list(_admission(restored)["live"]) == ["2"]
    assert [row["clause"] for row in _journal(restored, "testmaker_clause_released")] == [1]


def test_restored_delivery_history_protects_a_clause_with_a_waiter(monkeypatch):
    monkeypatch.setattr(producer, "TESTMAKER_LIVE_CLAUSES", 1)
    runtime = _runtime()
    _queue(runtime, (1, 1))
    assert producer.drain(runtime) == 1
    del _admission(runtime)["delivered_clauses"]
    atom, = _admission(runtime)["live"]["1"]["outcomes"]
    runtime.journal.records.return_value = [{"kind": "witness_red_delivered", "obligation_id": atom}]
    _observe(runtime, revision="unrelated edit")
    assert _advance(runtime, 6) == 0
    assert list(_admission(runtime)["live"]) == ["1"]
    assert [row["number"] for row in _admission(runtime)["held"]] == [2]
    assert {red.obligation_id for red in execution.open_product_reds(runtime)} == {atom}


def test_reshow_keeps_a_unique_first_delivery_and_a_request_specific_receipt():
    runtime = _runtime()
    _queue(runtime, (1,))
    assert producer.drain(runtime) == 1
    _observe(runtime)
    body = {"messages": []}
    reds = carry_witness_reds(runtime, body["messages"], call_purpose="ORDINARY")
    settle_witness_reds(runtime, runtime.journal, reds, json.dumps(body).encode(), body, "delivery")
    execution.queue_red_reshow(runtime)
    body = {"messages": []}
    reshown = carry_witness_reds(runtime, body["messages"], call_purpose="ORDINARY")
    assert reshown == reds

    empty = {"messages": []}
    settle_witness_reds(runtime, runtime.journal, reshown, json.dumps(empty).encode(), empty, "shed")
    assert execution.red_reshow_pending(runtime)
    settle_witness_reds(runtime, runtime.journal, reshown, json.dumps(body).encode(), body, "reshow")
    assert not execution.red_reshow_pending(runtime)

    delivered, = _journal(runtime, "witness_red_delivered")
    shed, = _journal(runtime, "witness_red_reshow_shed")
    shown, = _journal(runtime, "witness_red_reshown")
    assert not _journal(runtime, "witness_red_shed")
    assert [row["wire_request_id"] for row in (delivered, shed, shown)] == ["delivery", "shed", "reshow"]
    assert {row["receipt_id"] for row in (delivered, shed, shown)} == {reds[0][0].receipt_id}
    assert not execution.pending_product_reds(runtime)


def test_visible_regressions_bypass_clause_slots_and_held_count(monkeypatch):
    monkeypatch.setenv("STATEFRAME_VISIBLE_NO_BREAK", "on")
    runtime = _runtime()
    _queue(runtime, (1, 1, 2, 2))
    assert producer.drain(runtime) == 2
    _observe(runtime)
    assert _advance(runtime, 6) == 4
    visible = [
        execution._visible_verdict(
            f"tests/test_sample.py::test_public_{index}", "tree", "product_red", ("Check result", ""),
        )
        for index in range(8)
    ]
    _observe(runtime, visible=visible)
    # Both kinds of regression can be pending on the same revision. The public
    # block must make it through even if generated red blocks could fill the budget.
    receipt_state = runtime._blind_witness_state["witness_execution"]
    receipt_state["regressed"] = dict.fromkeys((row["receipt_id"] for row in receipt_state["receipts"]), "prior")
    messages = []
    reds = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    assert {row for row, _ in reds if row.source == "visible_regression"} == set(visible)
    assert len(reds) == len(visible) + 4
    assert [row for row, _ in reds[:len(visible)]] == visible
    assert len({block for _, block in reds}) == 3
    assert messages[0]["content"].count("\n- held: ") == 2


@pytest.mark.parametrize("by_frame", [True, False])
def test_corooted_clauses_share_a_slot_and_all_nodes_reach_one_request(by_frame):
    runtime = _runtime()
    worker = _queue(runtime, ())
    first = _completed(
        1, 3, locations=("src/value.py:7 in Rule.apply", "src/value.py:10 in Rule.other") if by_frame else (),
        owner="module:src/value.py",
    )
    second = _completed(
        2, 1, locations=("src/value.py:8 in Rule.apply",) if by_frame else (), owner="module:src/value.py",
    )
    unrelated = _completed(3, 1, locations=("src/value.py:8 in Other.apply",))
    for event in (first, second, unrelated, _completed(4, 1)):
        worker.ready.put(event)
    assert producer.drain(runtime) == 5
    live = _admission(runtime)["live"]
    assert live["1"]["group"] == live["2"]["group"] != live["3"]["group"]
    assert list(live) == ["1", "2", "3"]
    admitted = _journal(runtime, "testmaker_clause_admitted")
    assert [row["co_admitted"] for row in admitted] == [[2], [1], []]
    assert admitted[0]["group"] == admitted[1]["group"]

    _observe(runtime)
    messages = []
    reds = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    assert _pending(runtime) == {row.obligation_id for row, _ in reds}
    assert len(reds) == 5
    assert len({block for _, block in reds}) == 2
    first_block = reds[0][1]
    for node in first.reds.values():
        assert node["node"] in first_block.split("\n\n")[0]
    assert first_block.split("\n\n")[0].count("Check result") == 1
    assert next(iter(second.reds.values()))["node"] in first_block
    body = {"messages": messages}
    settle_witness_reds(runtime, runtime.journal, reds, json.dumps(body).encode(), body, "request")
    assert not _pending(runtime)


def test_held_summary_is_sorted_truncated_and_budgeted_after_all_live_nodes(monkeypatch):
    runtime = _runtime()
    worker = _queue(runtime, (3, 1))
    failure = "E   AssertionError: " + "é" * 180
    for number in range(3, 13):
        worker.ready.put(_completed(number, 2, failure=failure))
    assert producer.drain(runtime) == 4
    _observe(runtime)
    messages = []
    reds = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    live = "\n\n".join(dict.fromkeys(block for _, block in reds))
    held = producer.held_clause_failures(runtime)
    assert len(held) == 10
    lines = [f"- held: {node}: {failure[:120]}" for node, _ in held]
    # Leave exactly enough room for eight lines, including the omission count.
    expected = "\n".join([live, *lines[:8], "(+2 more held)"])
    monkeypatch.setattr("kernel_first_green_disclosure.RED_BYTES_PER_REQUEST", len(expected.encode("utf-8")))
    messages = []
    assert carry_witness_reds(runtime, messages, call_purpose="ORDINARY") == reds
    assert messages == [{"role": "user", "content": expected}]
    assert len(reds) == 4

    shorter = "\n".join([live, *lines[:2], "(+8 more held)"])
    monkeypatch.setattr("kernel_first_green_disclosure.RED_BYTES_PER_REQUEST", len(shorter.encode("utf-8")))
    messages = []
    assert carry_witness_reds(runtime, messages, call_purpose="ORDINARY") == reds
    assert messages == [{"role": "user", "content": shorter}]
    assert len(shorter.encode("utf-8")) <= RED_BYTES_PER_REQUEST


def test_queued_clause_joins_live_group_from_current_red_and_defers_with_it():
    runtime = _runtime()
    worker = _queue(runtime, (1, 1))
    assert producer.drain(runtime) == 2
    first = next(iter(_admission(runtime)["live"]["1"]["outcomes"]))
    worker.ready.put(_completed(3, 1, locations=("product.py:12 in apply",)))
    worker.ready.put(_completed(4, 1))
    _observe(runtime, observations={first: "ValueError: invalid [product.py:11 in apply]"})
    assert _advance(runtime, 2) == 1
    assert list(_admission(runtime)["live"]) == ["1", "2", "3"]
    _observe(runtime)
    assert _advance(runtime, 8) == 1
    assert [row["clause"] for row in _journal(runtime, "testmaker_clause_deferred")] == [1, 3]
    assert list(_admission(runtime)["live"]) == ["2", "4"]
    assert not _journal(runtime, "testmaker_clause_readmitted")
    assert _advance(runtime, 9) == 0
    assert [row["clause"] for row in _journal(runtime, "testmaker_clause_deferred")] == [1, 3, 2]
    assert [row["clause"] for row in _journal(runtime, "testmaker_clause_admitted")] == [1, 2, 3, 4]
    assert [row["clause"] for row in _journal(runtime, "testmaker_clause_readmitted")] == [1, 3]
    assert list(_admission(runtime)["live"]) == ["4", "1", "3"]
    assert _admission(runtime)["live"]["1"]["group"] == _admission(runtime)["live"]["3"]["group"]
    _observe(runtime)
    _advance(runtime, 14)
    _advance(runtime, 15)
    assert [row["clause"] for row in _journal(runtime, "testmaker_clause_retired")] == [1, 3]


def test_group_admission_matches_after_replay_and_checkpoint(tmp_path):
    boundary = tmp_path / "ready.json"
    before = _runtime()
    worker = _queue(before, (1,))
    for clause in (2, 3):
        worker.ready.put(_completed(clause, 1, locations=(f"core.py:{clause} in _call",)))
    assert producer.drain(before, ready_path=boundary) == 3
    _observe(before)
    replay = _runtime()
    assert producer.drain(replay, run=producer._Run("limit", ISSUE), ready_path=boundary, replaying=True) == 3
    _observe(replay)
    restored = _runtime()
    restored._blind_witness_state = pickle.loads(pickle.dumps(before._blind_witness_state))
    wires = []
    for state in (before, replay, restored):
        assert _admission(state) == _admission(before)
        assert _admission(state)["live"]["2"]["group"] == _admission(state)["live"]["3"]["group"]
        messages = []
        assert len(carry_witness_reds(state, messages, call_purpose="ORDINARY")) == 3
        wires.append(json.dumps(messages).encode())
    assert wires[0] == wires[1] == wires[2]


def test_long_random_sequence_never_exposes_more_than_two_generated_clauses():
    random = Random(731)
    runtime = _runtime()
    worker = _queue(runtime, (2, 2))
    assert producer.drain(runtime) == 4
    next_clause = 3
    passing = set()
    for requests in range(1, 601):
        if next_clause <= 40 and random.random() < 0.35:
            worker.ready.put(_completed(next_clause, random.randint(1, 4)))
            next_clause += 1
        bindings = tuple(execution.atom_checks(runtime))
        if random.random() < 0.18:
            passing.symmetric_difference_update(random.sample(bindings, 2))
        _observe(runtime, passing, revision=str(requests))
        _advance(runtime, requests)
        _observe(runtime, passing, revision=str(requests))
        admission = _admission(runtime)
        live = set(admission["live"])
        owners = admission["atom_clauses"]
        expected = {atom for atom, clause in owners.items() if clause in live and atom not in passing}
        assert len(live) <= 2
        assert _pending(runtime) == expected
        assert {owners[atom] for atom in expected} <= live
    assert not admission["held"] and not admission["deferred"]
    _observe(runtime, execution.atom_checks(runtime), revision="repaired")
    _advance(runtime, 601)
    assert not admission["live"]
    deferred = [row["clause"] for row in _journal(runtime, "testmaker_clause_deferred")]
    retired = [row["clause"] for row in _journal(runtime, "testmaker_clause_retired")]
    assert len(deferred) == len(set(deferred)) > 0
    assert len(retired) == len(set(retired)) > 0
    assert set(retired) <= set(deferred)


def test_resume_replays_ready_queue_and_restores_checkpointed_slots(tmp_path):
    boundary = tmp_path / "ready.json"
    before = _runtime()
    _queue(before)
    assert producer.drain(before, ready_path=boundary) == 4
    _observe(before)
    first_wire = []
    carry_witness_reds(before, first_wire, call_purpose="ORDINARY")

    replay = _runtime()
    def resume(runtime, requests, ready_path=None):
        runtime.decision_budget.model_decisions_used = requests
        return producer.fire(
            runtime, {"msg": ISSUE}, "", tmp_path, trigger="limit", max_tokens="1",
            provider=lambda: pytest.fail("Replay must reuse ready results"),
            ready_path=ready_path, replaying=True,
        )

    assert resume(replay, 0, boundary) == 4
    _observe(replay)
    replay_wire = []
    carry_witness_reds(replay, replay_wire, call_purpose="ORDINARY")
    assert replay_wire == first_wire

    assert _advance(before, 6) == resume(replay, 6) == 3
    assert _admission(before) == _admission(replay)
    assert [row["number"] for row in _admission(before)["held"]] == []
    assert [row["clause"] for row in _admission(before)["deferred"]] == ["1", "2"]
    assert producer.held_atom_count(before) == 4
    _observe(before)
    _observe(replay)

    restored = _runtime()
    restored._testmaker_run = pickle.loads(pickle.dumps(before._testmaker_run))
    assert restored._testmaker_run is None
    restored._blind_witness_state = json.loads(json.dumps(before._blind_witness_state))
    assert resume(restored, 11) == 0
    assert list(_admission(restored)["live"]) == ["3", "4"]
    assert _pending(restored) == _pending(before)
    for requests in (12, 17, 18):
        assert _advance(before, requests) == resume(replay, requests) == resume(restored, requests) == 0
        assert _admission(restored) == _admission(replay) == _admission(before)
        assert _pending(restored) == _pending(replay) == _pending(before)
    assert list(_admission(restored)["live"]) == ["3", "4"]
    assert _admission(restored)["retired"] == ["1", "2"]
    assert not _journal(restored, "testmaker_clause_admitted")
    assert [row["clause"] for row in _journal(restored, "testmaker_clause_readmitted")] == [1, 2, 3, 4]
    assert _journal(restored, "testmaker_clause_readmitted") == _journal(replay, "testmaker_clause_readmitted")
    assert [row["clause"] for row in _journal(restored, "testmaker_clause_retired")] == [1, 2]

    after_retirement = _runtime()
    after_retirement._blind_witness_state = json.loads(json.dumps(restored._blind_witness_state))
    assert resume(after_retirement, 24) == 0
    assert _admission(after_retirement)["retired"] == ["1", "2"]
    assert _pending(after_retirement) == _pending(restored)


def test_live_slots_go_to_clauses_in_issue_order_whatever_the_completion_order():
    runtime = _runtime()
    worker = Worker()
    runtime._testmaker_run = producer._Run("limit", ISSUE, worker)
    for number in (12, 10, 3, 2):
        worker.ready.put(_completed(number, 1))
    producer.drain(runtime)
    assert list(_admission(runtime)["live"]) == ["2", "3"]
    assert [entry["number"] for entry in _admission(runtime)["held"]] == [10, 12]


def test_held_failures_order_obligation_numbers_naturally():
    runtime = SimpleNamespace(_blind_witness_state={producer.ADMISSION_KEY: {
        "live": {}, "deferred": [], "retired": [], "atom_clauses": {}, "held": [
            {"number": number, "refusals": [], "records": [
                {"atom_id": f"a{number}", "validity": {"kept": True}, "operands": []}],
             "reds": {f"a{number}": {"node": f"tests/_witness/test_W_O{number}.py::t",
                                     "failure": "E   AssertionError"}}}
            for number in (10, 2, 1)]}})
    nodes = [node for node, _ in producer.held_clause_failures(runtime)]
    assert nodes == [f"tests/_witness/test_W_O{n}.py::t" for n in (1, 2, 10)]
