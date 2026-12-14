"""Mutation resume reconciliation runs before generic pending-intent refusal."""

from pathlib import Path
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.mark.parametrize("event,tail,verified", [
    (None, 1, False), ({"kind": "replay_done", "send": 5, "replayed": 1}, 1, False),
    ({"kind": "checkpoint_verified", "send": 4, "replayed": 1}, 1, False),
    ({"kind": "checkpoint_verified", "send": 5, "replayed": 0}, 1, False),
    ({"kind": "checkpoint_verified", "send": 5, "replayed": 1}, 0, False),
    ({"kind": "checkpoint_verified", "send": 5, "replayed": 1}, 1, True),
])
def test_resume_credits_only_verified_checkpoint_prefix(tmp_path, event, tail, verified):
    from stateframe import runner

    checkpoint = {"dir": "saved", "sends": 4, "tail": tail}
    resume = {"tape": [1, 2, 3, 4, 5], "checkpoint": checkpoint}
    if event:
        (tmp_path / "engine.log").write_text("[sf] {\n" + runner.LOG_PREFIX + json.dumps(event) + "\n")
    summary = {"replayed_sends": 1}
    receipt = runner._resume_record(tmp_path, resume, summary)
    assert receipt["faithful"] is verified
    assert receipt.get("restored_exchanges", 0) == (4 if verified else 0)
    assert receipt["recorded_exchanges"] == 5 and receipt["replayed"] == 1
    checkpoint["status"] = "skipped"
    assert not runner._resume_record(tmp_path, resume, summary)["faithful"]
    assert runner._resume_record(tmp_path, resume, {"replayed_sends": 5})["faithful"]


def test_checkpoint_pending_verification_and_divergence(tmp_path):
    from stateframe import runner

    checkpoint = {"dir": "saved", "sends": 4, "tail": 0, "pending": {"send": 5}}
    resume = {"tape": [1, 2, 3, 4], "checkpoint": checkpoint}
    assert not runner._resume_record(tmp_path, resume, {})["faithful"]
    event = {"kind": "checkpoint_verified", "send": 5, "replayed": 0}
    (tmp_path / "engine.log").write_text(runner.LOG_PREFIX + json.dumps(event) + "\n")
    assert runner._resume_record(tmp_path, resume, {})["faithful"]
    (tmp_path / "resume-divergence.json").write_text('{"tape_position": 5}')
    assert not runner._resume_record(tmp_path, resume, {})["faithful"]


@pytest.mark.parametrize("marker,verified", [(6, False), (7, True), (8, False)])
def test_checkpoint_pending_round_requires_final_send(tmp_path, marker, verified):
    from stateframe import replay_tape, runner

    pending = replay_tape.pending_batch([{"send": 6}, {"send": 7}])
    checkpoint = {"dir": "saved", "sends": 4, "tail": 1, "pending": pending}
    resume = {"tape": [1, 2, 3, 4, 5], "checkpoint": checkpoint}
    event = {"kind": "checkpoint_verified", "send": marker, "replayed": 1}
    (tmp_path / "engine.log").write_text(runner.LOG_PREFIX + json.dumps(event) + "\n")
    receipt = runner._resume_record(tmp_path, resume, {"replayed_sends": 1})
    assert receipt["faithful"] is verified
    assert receipt.get("restored_exchanges", 0) == (4 if verified else 0)
    assert receipt["recorded_exchanges"] == 5 and receipt["replayed"] == 1


@pytest.mark.parametrize("pending,marker", [
    ([], 5), ({}, None), ({"send": True}, 1), ({"send": 6.0}, 6), ({"send": 6}, 6.0),
    ({"send": 7}, 7), ({"send": 6, "following": {}}, 6), ({"send": 6, "following": [None]}, 6),
    ({"send": 6, "following": [{"send": 6}]}, 6), ({"send": 6, "following": [{"send": 8}]}, 8),
    ({"send": 7, "following": [{"send": 6}]}, 6),
    ({"send": 6, "following": [{"send": 7, "following": [{"send": 8}]}]}, 7),
])
def test_checkpoint_rejects_invalid_pending_sequence(tmp_path, pending, marker):
    from stateframe import runner

    checkpoint = {"dir": "saved", "sends": 4, "tail": 1, "pending": pending}
    event = {"kind": "checkpoint_verified", "send": marker, "replayed": 1}
    (tmp_path / "engine.log").write_text(runner.LOG_PREFIX + json.dumps(event) + "\n")
    assert runner._verified_checkpoint_prefix(tmp_path, checkpoint, 5, 1) == 0


@pytest.mark.parametrize("tail,count,marker", [(True, 1, 1), (1, True, 1), (1, 1, True)])
def test_checkpoint_rejects_boolean_counts(tmp_path, tail, count, marker):
    from stateframe import runner

    checkpoint = {"dir": "saved", "sends": 4, "tail": tail}
    resume = {"tape": [1, 2, 3, 4, 5], "checkpoint": checkpoint}
    event = {"kind": "checkpoint_verified", "send": 5, "replayed": marker}
    (tmp_path / "engine.log").write_text(runner.LOG_PREFIX + json.dumps(event) + "\n")
    receipt = runner._resume_record(tmp_path, resume, {"replayed_sends": count})
    assert not receipt["faithful"] and "restored_exchanges" not in receipt


def test_resume_reconciles_mutation_pending_before_refusal(tmp_path, monkeypatch):
    from stateframe import resume

    run = tmp_path / "run"
    run.mkdir()
    calls = []
    monkeypatch.setattr(resume, "_reconcile_mutations", lambda path, **_kw: calls.append(path))

    class Tape:
        def __init__(self, path):
            assert path == run

        def pending(self):
            assert calls == [run]
            return []

        def records(self):
            return []

    monkeypatch.setattr(resume, "ToolTape", Tape)
    assert resume._tool_safety(run, {"mutations": {"level": "prebuilt"}},
                               replay_external=True) == []


def test_reconcile_receives_launch_ledger_rows(tmp_path, monkeypatch):
    from stateframe import resume

    run = tmp_path / "run"
    run.mkdir()
    home = tmp_path / "home"
    seed = "a" * 32
    ledger = home / "rt" / "mutations" / seed
    ledger.mkdir(parents=True)
    (ledger / "launches.jsonl").write_text(json.dumps({"launch": "l1", "state": "REAPED"}) + "\n")
    (run / "spec.json").write_text(json.dumps({"run_identity_seed": seed,
                                                "environment": {"STATEFRAME_HOME": str(home)}}))
    monkeypatch.setattr(resume, "ToolTape", lambda _run: SimpleNamespace(records=lambda: []))
    captured = []
    module = ModuleType("stateframe.engine.kernel_mutate_records")
    module.Journal = lambda _run: object()
    module.reconcile = lambda _rows, _journal, ledger_rows, **_kw: (
        captured.extend(ledger_rows) or SimpleNamespace(refuse=None, actions=[]))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    resume._reconcile_mutations(run)
    assert captured == [{"launch": "l1", "state": "REAPED"}]


def test_corrupt_mutation_evidence_refuses_resume(tmp_path, monkeypatch):
    from stateframe import resume

    run = tmp_path / "run"
    run.mkdir()
    (run / "spec.json").write_text(json.dumps({"run_identity_seed": "a" * 32,
                                                "environment": {"STATEFRAME_HOME": str(tmp_path)}}))
    monkeypatch.setattr(resume, "ToolTape", lambda _run: SimpleNamespace(records=lambda: []))
    module = ModuleType("stateframe.engine.kernel_mutate_records")
    module.Journal = lambda _run: object()
    module.reconcile = lambda *_args, **_kw: (_ for _ in ()).throw(ValueError("bad journal hash"))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(resume.ResumeRefused, match="bad journal hash"):
        resume._reconcile_mutations(run)


def test_effect_free_pending_mutation_is_completed_as_interrupted(tmp_path):
    from stateframe import resume
    from stateframe.engine.kernel_tool_tape import ToolTape

    run = tmp_path / "run"
    run.mkdir()
    (run / "spec.json").write_text(json.dumps({
        "run_identity_seed": "a" * 32,
        "environment": {"STATEFRAME_HOME": str(tmp_path / "home")}}))
    tape = ToolTape(run)
    tape.intent(call_id="call-pending", tool="mutate", args={"op": "catalog"},
                replay_class="observation", capability_digest="cap", definition_digest=None,
                env_identity="mutation-runtime/1", pre_manifest_digest="mutation-runtime/1")
    resume._reconcile_mutations(run)
    completed = ToolTape(run).lookup("call-pending")
    assert completed.completed
    assert completed.observation.startswith("REFUSED MUTATION_INTERRUPTED")


def test_mac_resume_waits_for_owner_before_settling_prepared_call(tmp_path: Path, monkeypatch):
    from stateframe import resume
    from stateframe.engine import kernel_mutate_records as records
    from stateframe.engine import kernel_mutate_sweep as sweep

    home = tmp_path / "home"
    seed = "a" * 32
    root = home / "rt" / "mutations" / seed
    root.mkdir(parents=True)
    (root / "launches.jsonl").write_text(json.dumps({"launch": "launch-1", "state": "PREPARED"}) + "\n")
    (tmp_path / "spec.json").write_text(json.dumps({"run_identity_seed": seed,
                                                   "environment": {"STATEFRAME_HOME": str(home)}}))
    monkeypatch.setattr(resume, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(resume, "_lock_holder", lambda _: None)
    monkeypatch.setattr(resume, "ToolTape", lambda _: SimpleNamespace())
    monkeypatch.setattr(records, "reconcile", lambda *a, **kw: SimpleNamespace(
        refuse=None, actions=[SimpleNamespace(kind="interrupt", call_id="pending")]))

    def deny(parent, *, run_locks, guest_wait_s):
        assert parent == root.parent and not run_locks(seed) and run_locks("unrelated")
        assert 0 < guest_wait_s <= 5
        return SimpleNamespace(unresolved=(seed,))

    monkeypatch.setattr(sweep, "sweep", deny)
    with pytest.raises(resume.ResumeRefused, match="MUTATION_CONTAINMENT"):
        resume._reconcile_mutations(tmp_path)
    assert not records.Journal(tmp_path).events()


def test_resume_sweeps_interrupted_launch_before_completing_intent(tmp_path, monkeypatch):
    from stateframe import resume

    run = tmp_path / "run"
    run.mkdir()
    home = tmp_path / "home"
    seed = "a" * 32
    root = home / "rt" / "mutations" / seed
    root.mkdir(parents=True)
    (root / "launches.jsonl").write_text(json.dumps({"launch": "launch-1",
                                                       "state": "STARTED"}) + "\n")
    (run / "spec.json").write_text(json.dumps({"run_identity_seed": seed,
                                                "environment": {"STATEFRAME_HOME": str(home)}}))
    completed = []
    events = []

    class Tape:
        def __init__(self, path):
            assert path == run

        def lookup(self, call):
            assert call == "pending-call"
            return SimpleNamespace(completed=False)

        def complete(self, **fields):
            completed.append(fields)

    monkeypatch.setattr(resume, "ToolTape", Tape)
    records = ModuleType("stateframe.engine.kernel_mutate_records")
    records.Journal = lambda _run: SimpleNamespace(append=lambda *args, **kw: events.append((args, kw)))
    calls = []

    def reconcile(_rows, _journal, ledger_rows, **_kw):
        calls.append(ledger_rows)
        action = "cleanup" if ledger_rows else "interrupt"
        return SimpleNamespace(refuse=None, actions=[SimpleNamespace(
            kind=action, call_id="pending-call", detail="", evidence=None)])

    records.reconcile = reconcile
    monkeypatch.setitem(sys.modules, records.__name__, records)
    sweep_module = ModuleType("stateframe.engine.kernel_mutate_sweep")

    def sweep(parent, *, run_locks):
        assert parent == root.parent
        assert not run_locks(seed)
        assert run_locks("other-run")
        (root / "launches.jsonl").unlink()
        root.rmdir()
        return SimpleNamespace(cleaned=(seed,), unresolved=())

    sweep_module.sweep = sweep
    monkeypatch.setitem(sys.modules, sweep_module.__name__, sweep_module)
    resume._reconcile_mutations(run)
    assert len(calls) == 2 and calls[0] and calls[1] == []
    assert events[0][0] == ("INTERRUPTED",)
    assert completed[0]["call_id"] == "pending-call"
