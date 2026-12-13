"""Admission, accounting and durable Mac owner receipts, runnable on Linux."""
import fcntl
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import kernel_mutate_exec as execution
from kernel_mutate_policy import Budget
from kernel_mutate_records import Journal
from kernel_mutate_runtime import MutationRuntime
import kernel_mutate_sweep as sweep
import kernel_mutate_vz as vz


@pytest.mark.parametrize("gib,free,status,capacity", [
    (16, 55, 0, 1), (24, 30, 0, 2), (36, 29, 0, 1), (36, 14, 0, 0), (64, 55, 1, 0),
])
def test_capacity_respects_host_headroom(monkeypatch, gib, free, status, capacity):
    monkeypatch.setattr(vz.platform, "system", lambda: "Darwin")
    output = f"System-wide memory free percentage: {free}%\n".encode()
    monkeypatch.setattr(vz.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=status, stdout=output))
    monkeypatch.setattr(vz.subprocess, "check_output", lambda *a, **k: str(gib << 30).encode())
    assert vz._capacity() == capacity


def test_slots_exclude_old_owners_and_share_a_hard_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(vz, "installation", lambda: tmp_path / "engine-a")
    monkeypatch.setattr(vz, "_capacity", lambda: 2)
    with vz.slot() as first:
        monkeypatch.setattr(vz, "installation", lambda: tmp_path / "engine-b")
        with vz.slot() as second:
            assert os.path.samestat(os.fstat(first[0]), os.fstat(second[0]))
            assert not os.path.samestat(os.fstat(first[1]), os.fstat(second[1]))
            with pytest.raises(execution.MutationAdmissionBusy), vz.slot():
                pytest.fail("admitted third guest")
            with (tmp_path / "macos-vz.lock").open("rb") as old, pytest.raises(BlockingIOError):
                fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(vz, "_capacity", lambda: 1)
        with pytest.raises(execution.MutationAdmissionBusy), vz.slot():
            pytest.fail("admitted during pressure")
    with vz.slot():
        pass


def test_wait_releases_guard_and_observes_returning_capacity(tmp_path, monkeypatch):
    monkeypatch.setattr(vz, "installation", lambda: tmp_path / "engine")
    monkeypatch.setattr(vz, "_capacity", Mock(side_effect=[0, 1]))
    monkeypatch.setattr(vz, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda _: None))
    with vz.slot(wait_s=1):
        assert vz._capacity.call_count == 2


def test_prelaunch_contention_refunds_only_unstarted_work(tmp_path):
    runtime = MutationRuntime.__new__(MutationRuntime)
    runtime.journal = Journal(tmp_path)
    runtime.executor = Mock()
    runtime.executor.run.side_effect = execution.MutationAdmissionBusy("busy")
    spec = execution.LaunchSpec("payload", "call", "d" * 32, None, {}, {}, b"{}", execution.MutationLimits())
    with pytest.raises(execution.MutationAdmissionBusy):
        runtime._launch(spec)
    assert Budget().fold(runtime.journal.events()).remaining() == Budget().fold([]).remaining()
    runtime.executor.run.side_effect = execution.MutationContainmentError("unknown")
    with pytest.raises(execution.MutationContainmentError):
        runtime._launch(execution.LaunchSpec("payload", "call", "c" * 32, None, {}, {}, b"{}", spec.limits))
    assert Budget().fold(runtime.journal.events()).remaining()["invocations"] == 39


def _row(state, *, role="payload", call="call"):
    return {"schema": "stateframe-mutation-launch/1", "launch": "a" * 32,
            "call": call, "role": role, "state": state}


@pytest.mark.parametrize("states", [
    ["PREPARED"], ["PREPARED", "STARTED", "EXITED"], ["PREPARED", "STARTED", "RELEASED", "EXITED"],
    ["PREPARED", "STARTED", "RELEASED", "EXITED", "REAPED"],
])
def test_unlocked_verified_stop_or_never_started(states):
    sweep._verify_guest_stops([_row(state) for state in states], "owner-ledger")


@pytest.mark.parametrize("states", [
    ["PREPARED", "STARTED"], ["PREPARED", "STARTED", "RELEASED"], ["PREPARED", "REAPED"],
    ["PREPARED", "EXITED"], ["EXITED"], ["PREPARED", "PREPARED"],
    ["PREPARED", "STARTED", "CLEANUP_FAILED"], ["PREPARED", "STARTED", "EXITED", "STARTED"],
])
def test_sweep_requires_complete_ordered_proof(states):
    with pytest.raises(ValueError):
        sweep._verify_guest_stops([_row(state) for state in states], "owner-ledger")


def test_mismatched_stop_or_protocol_cannot_certify_an_orphan():
    for end in (_row("EXITED", call="other"), _row("EXITED", role="smoke")):
        with pytest.raises(ValueError):
            sweep._verify_guest_stops([_row("PREPARED"), _row("STARTED"), end], "owner-ledger")
    for proof in (None, "unknown"):
        with pytest.raises(ValueError):
            sweep._verify_guest_stops([_row("PREPARED")], proof)


def test_broker_lifetime_extends_beyond_python_host(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(sweep, "ProcessTable", lambda: None)
    root = tmp_path / "run"
    root.mkdir()
    owner = root / "owner.json"
    owner.write_text(json.dumps({"backend": "macos-vz", "run_uuid": "run", "boot_id": "boot",
                                 "stop_proof": "owner-ledger"}))
    (root / "launches.jsonl").write_text(json.dumps(_row("PREPARED", role="broker")) + "\n")
    with owner.open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        assert sweep.sweep(tmp_path, run_locks=lambda _: False, boot_id="boot").unresolved == ("run",)
        assert root.exists()
    assert sweep.sweep(tmp_path, run_locks=lambda _: False, boot_id="boot").cleaned == ("run",)
