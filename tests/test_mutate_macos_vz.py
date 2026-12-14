"""Portable tests for the macOS mutation adapter and its dispatch boundary."""
import base64
import ctypes
import json
import os
import struct
from types import SimpleNamespace

import pytest

import kernel_mutate_edits as edits
import kernel_mutate_inputs as inputs
import kernel_mutate_qualify as qualify
import kernel_mutate_vz as vz
from kernel_mutate_exec import LaunchSpec, MutationLimits


def _spec(tmp_path):
    unit = tmp_path / ("a" * 64)
    unit.mkdir()
    return LaunchSpec("payload", "call", "b" * 32, unit, {}, {}, b"{}", MutationLimits(output_bytes=12))


def _frame(spec, **changes):
    row = {"launch": spec.launch, "exit": 0, "timeout": False, "overflow": False,
           "output": "b2s=", "cpu": None, "wall": 0.3}
    row.update(changes)
    data = json.dumps(row).encode()
    return struct.pack(">I", len(data)) + data


@pytest.mark.parametrize("level,enabled", [("off", False), ("prebuilt", True), ("authored", True)])
def test_live_menu_and_runner_agree_without_widening_pending_authority(monkeypatch, level, enabled):
    from kernel_continuation_menu_authority import state_allow_set
    from kernel_tool_surface import composed_dispatchable, dispatch_admissible

    monkeypatch.setenv("STATEFRAME_MUTATIONS", level)
    state = SimpleNamespace(active_id="task", intentions={"task": SimpleNamespace(phase="active")}, effects={})
    assert composed_dispatchable("mutate", state) is enabled
    assert dispatch_admissible("mutate") is enabled
    assert ("mutate" in state_allow_set(state)) is enabled
    state.effects["a"] = SimpleNamespace(status="pending", intention_id="task")
    assert "mutate" not in state_allow_set(state)
    state.effects.clear()
    state.active_id = None
    assert "mutate" not in state_allow_set(state)


@pytest.mark.parametrize("observation,invalid,result,closed", [
    ("[untrusted mutation observation unit]\nprivate", False, "HOST_OBSERVED", "APPLIED"),
    ("REFUSED private", False, "REFUSED", "REJECTED"),
    ("private", True, "REJECTED_CONTRACT", "REJECTED"),
    ("private", False, "REFUSED", "REJECTED"),
])
def test_observation_receipt(observation, invalid, result, closed):
    from kernel_continuation_evidence import result_class_disposition
    from kernel_mutate_projection import publish_mutation_receipt
    from kernel_native_tools import closed_receipt_status

    calls = []
    bolt = SimpleNamespace(receipt=lambda *args: calls.append(args))
    publish_mutation_receipt(bolt, "call", observation, invalid=invalid)
    assert len(calls) == 1 and calls[0][:4] == ("mutate", "mutate", "call", result)
    assert "private" not in calls[0][4]
    assert closed_receipt_status("mutate", result) == closed
    assert result_class_disposition("mutate", result) == (
        "settled_applied" if closed == "APPLIED" else "settled_not_applied")
    assert result_class_disposition("mutate", "forged") == "unknown"


def test_guest_envelope_has_only_snapshot_bytes(tmp_path):
    spec = _spec(tmp_path)
    for name in ("unit", "in", "resp"):
        (tmp_path / name).mkdir()
    (tmp_path / "in/in0").write_bytes(b"test")
    request = vz._request(spec, tmp_path)
    assert struct.unpack_from(">I", request)[0] == len(request) - 4
    assert str(tmp_path).encode() not in request
    assert base64.b64decode(json.loads(request[4:])["inputs"]["in0"]) == b"test"
    (tmp_path / "in/in1").symlink_to(tmp_path / "in/in0")
    with pytest.raises(OSError):
        vz._request(spec, tmp_path)


def test_guest_framing_and_launch_binding(tmp_path):
    spec = _spec(tmp_path)
    data = _frame(spec)
    assert vz._reply(data, spec)[1] == b"ok"
    for bad in (data[:-1], data + b"!", _frame(spec, launch="other"), _frame(spec, overflow=0),
                _frame(spec, wall=-1), _frame(spec, output="?"), _frame(spec, exit=False),
                _frame(spec, output="a" * 24), _frame(spec, extra="untrusted")):
        with pytest.raises(ValueError):
            vz._reply(bad, spec)


def test_binding_change_stops_before_sending_bytes(tmp_path, monkeypatch):
    from kernel_mutate_exec import MutationContainmentError

    monkeypatch.setattr(vz, "binding", lambda: {"owner": "changed"})
    monkeypatch.setattr(vz, "_request", lambda *_: pytest.fail("sent bytes before validating owner"))
    with pytest.raises(MutationContainmentError):
        vz.launch(_spec(tmp_path), tmp_path, 0, {"owner": "qualified"})


def test_installed_guest_requires_explicit_shell_network_ceiling(monkeypatch):
    from stateframe import mutate_host
    from stateframe.engine import kernel_mutate_vz

    monkeypatch.setattr(kernel_mutate_vz, "installed", lambda: True)
    monkeypatch.setattr(mutate_host, "sys", SimpleNamespace(platform="darwin"))
    assert mutate_host.mutation_platform_error("darwin", requested=True) is None
    for ceiling in ("none", "loopback", None):
        with pytest.raises(ValueError, match="--shell-network full"):
            mutate_host.validate_ceiling({"network": "public-web"}, {"shell_network": ceiling})
    mutate_host.validate_ceiling({"network": "public-web"}, {"shell_network": "full"})


def test_guest_recipe_pin_covers_build_inputs():
    import hashlib
    from pathlib import Path
    import runpy

    tools = Path(__file__).resolve().parents[1] / "tools/macos-mutations"
    sources = runpy.run_path(str(tools / "build.py"))["RECIPE"]
    assert hashlib.sha256(b"".join((tools / s).read_bytes() for s in sources)).hexdigest() == vz.RECIPE_SHA256


def test_slot_shared_between_guest_versions(tmp_path, monkeypatch):
    from kernel_mutate_exec import MutationStartupTimeout

    monkeypatch.setattr(vz, "_capacity", lambda: 1)
    monkeypatch.setattr(vz, "installation", lambda: tmp_path / "a")
    with vz.slot():
        monkeypatch.setattr(vz, "installation", lambda: tmp_path / "b")
        with pytest.raises(MutationStartupTimeout), vz.slot():
            pytest.fail("two guests admitted")
    with vz.slot() as leases:
        assert all(not os.get_inheritable(fd) for fd in leases)


@pytest.mark.parametrize("failed", ["PREPARED", "REAPED"])
def test_ledger_failure_cannot_be_retried_as_clean(tmp_path, monkeypatch, failed):
    import kernel_mutate_exec as execution

    spec = _spec(tmp_path)
    executor = execution.MutationExecutor.__new__(execution.MutationExecutor)
    executor._closed = executor._vz_failed = False
    executor._ledger = (tmp_path / "ledger").open("xb")
    executor._vz = SimpleNamespace(launch=lambda *args: SimpleNamespace(cleanup=SimpleNamespace(ok=True)))
    executor._vz_binding = {}
    monkeypatch.setattr(execution, "_verify_unit_bytes", lambda *args: None)
    monkeypatch.setattr(execution, "_remove_tree", lambda *args: None)

    def record(spec, state):
        if state == failed:
            raise OSError("disk full")

    executor._record = record
    with pytest.raises(execution.MutationContainmentError):
        executor._run_vz(spec, tmp_path, (1, 2))
    for operation in (executor.close, executor.close, lambda: executor.run(spec)):
        with pytest.raises(execution.MutationContainmentError):
            operation()
    assert executor._ledger.closed


def test_qualification_requires_all_guest_checks():
    units = json.loads((qualify._ENGINE.parent / "mutations_prebuilt/manifest.json").read_bytes())["units"]
    names = ["runtime_exclusions", "positive", *qualify._GUEST_PROBES]
    names.extend("prebuilt:" + name for name in units)
    checks = [{"name": name, "ok": True} for name in names]
    report = dict(ok=True, platform="macos", network="none", backend="macos-vz", checks=checks)
    assert qualify._guest_qualified(report)
    assert not qualify._guest_qualified(dict(report, checks=checks[:-1]))
    assert not qualify._guest_qualified(dict(report, checks=checks[:-1] + [checks[0]]))
    checks[-1]["ok"] = False
    assert not qualify._guest_qualified(report)


def test_guest_reservations_settle_from_host_time(tmp_path, monkeypatch):
    spec = _spec(tmp_path)
    monkeypatch.setattr(vz, "installation", lambda: tmp_path)
    monkeypatch.setattr(vz, "binding", lambda: {})
    monkeypatch.setattr(vz, "_request", lambda *_: b"job")
    clock = iter([1.0, 3.5])
    monkeypatch.setattr(vz, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(vz.subprocess, "run", lambda *args, **kwargs: vz.subprocess.CompletedProcess(
        args, 0, _frame(spec, wall=0.0)))
    outcome = vz.launch(spec, tmp_path, (3, 4), {})
    assert outcome.cpu_s == outcome.wall_s == 2.5


def test_owner_deadline_requires_confirmed_stop(tmp_path, monkeypatch):
    from kernel_mutate_exec import MutationContainmentError

    spec = _spec(tmp_path)
    monkeypatch.setattr(vz, "installation", lambda: tmp_path)
    monkeypatch.setattr(vz, "binding", lambda: {})
    monkeypatch.setattr(vz, "_request", lambda *_: b"job")
    status = 76

    def run(argv, **kwargs):
        assert int(argv[-1]) < kwargs["timeout"]
        assert kwargs["pass_fds"] == (3, 4)
        return vz.subprocess.CompletedProcess(argv, status, b"")

    monkeypatch.setattr(vz.subprocess, "run", run)
    outcome = vz.launch(spec, tmp_path, (3, 4), {})
    assert outcome.cleanup.ok and outcome.timed_out and not outcome.stdout
    status = 71
    with pytest.raises(MutationContainmentError):
        vz.launch(spec, tmp_path, (3, 4), {})


def test_exact_probe_receipt_and_denial_reason():
    malformed = SimpleNamespace(exit_code=0, stdout=b'{"denied":true}')
    assert not qualify._guest_probe_passed(malformed, {"denied": True})
    body = qualify._guest_denial("fork", "raise OSError(2, 'missing')")
    namespace = {}
    exec(body, namespace)
    assert namespace["handle"]({}, None) == {"denied": False}
    exec(qualify._guest_denial("fork", "raise PermissionError(1, 'blocked')"), namespace)
    assert namespace["handle"]({}, None) == {"denied": True}


def test_snapshot_rejects_spelling_aliases(tmp_path, monkeypatch):
    monkeypatch.setattr(inputs, "sys", SimpleNamespace(platform="darwin"))
    (tmp_path / "name").write_bytes(b"private")
    root = os.open(tmp_path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        with pytest.raises(ValueError, match="noncanonical"):
            inputs._open_at(root, ("NAME",))
    finally:
        os.close(root)


def test_darwin_rename_flags_and_metadata_fail_closed(monkeypatch):
    flags = []

    def rename(*args):
        flags.append(args[-1])
        return 0

    def metadata(fd, buf, size, options):
        if fd == 12:
            return -1
        data = {10: b"", 11: b"com.apple.quarantine\0", 13: b"com.apple.provenance\0",
                14: b"com.apple.provenance\0other\0"}[fd]
        buf[:len(data)] = data
        return len(data)

    monkeypatch.setattr(edits, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(ctypes, "CDLL", lambda *_a, **_k: SimpleNamespace(
        renameatx_np=rename, flistxattr=metadata))
    for flag in (edits._RENAME_NOREPLACE, edits._RENAME_EXCHANGE):
        edits._rename_at2(7, "from", 8, "to", flag)
    assert flags == [4, 2]
    assert not edits._darwin_has_metadata(10)
    assert edits._darwin_has_metadata(11)
    assert edits._darwin_has_metadata(12)
    assert not edits._darwin_has_metadata(13)
    assert edits._darwin_has_metadata(14)


def test_guest_sweep_requires_terminal_stop_and_unlocked_lease(tmp_path, monkeypatch):
    import fcntl
    import kernel_mutate_sweep as sweep

    monkeypatch.setattr(sweep, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(sweep, "ProcessTable", lambda: None)
    root = tmp_path / "run"
    root.mkdir()
    (root / "owner.json").write_text(json.dumps(
        {"backend": "macos-vz", "boot_id": "boot", "run_uuid": "run"}))
    ledger = root / "launches.jsonl"
    record = {"schema": "stateframe-mutation-launch/1", "launch": "abc"}

    def cleanup():
        return sweep.sweep(tmp_path, run_locks=lambda _: False, boot_id="boot")

    with ledger.open("x") as stream:
        stream.write(json.dumps(dict(record, state="PREPARED")) + "\n")
    assert cleanup().unresolved == ("run",)
    with ledger.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(dict(record, state="REAPED")) + "\n")
        stream.flush()
        assert cleanup().unresolved == ("run",)
    assert cleanup().cleaned == ("run",)
    assert not root.exists()


def test_large_rendered_result_cannot_commit_even_with_valid_proposals(tmp_path, monkeypatch):
    import kernel_mutate_build as build
    import kernel_mutate_wire as wire
    from kernel_mutate_policy import MutationPolicy
    from kernel_mutate_runtime import MutationRuntime

    events = []
    policy = MutationPolicy(level="authored", write_globs=("note.txt",))
    journal = SimpleNamespace(append=lambda kind, **kw: events.append(kind))
    runtime = MutationRuntime(level="authored", journal=journal, policy=policy, repo=tmp_path)
    manifest = {"name": "large", "requires": {"network": False, "writes": True},
                "limits": {"wall_s": 3, "cpu_s": 1, "mem_mb": 64},
                "input_schema": {"type": "object"}, "output_schema": {"type": "object"}}
    monkeypatch.setattr(runtime, "_prebuilt", lambda name: (manifest, {}, None))
    monkeypatch.setattr(runtime, "_ensure_executor", lambda: SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(runtime, "_check_launch_budget", lambda *_: None)
    monkeypatch.setattr(runtime, "_launch", lambda spec: SimpleNamespace(
        cleanup=SimpleNamespace(ok=True), exit_code=0, timed_out=False, stdout_overflow=False, stdout=b""))
    monkeypatch.setattr(build, "stage_unit", lambda *a, **kw: SimpleNamespace(
        dir=tmp_path, source_digest="digest"))
    monkeypatch.setattr(build, "admit", lambda *a, **kw: SimpleNamespace(admission_digest="a"))
    monkeypatch.setattr(qualify, "_binding", lambda: {"closure_digest": "d", "sdk_digest": "s"})
    monkeypatch.setattr(wire, "parse_stdout", lambda *a, **kw: SimpleNamespace(
        kind="result", result={"value": "x" * (64 << 10)}, edits=[{"op": "create", "path": "note.txt"}]))
    monkeypatch.setattr(runtime, "apply_edit_proposals", lambda *a, **kw: pytest.fail("applied before cap"))
    reply = runtime._use("large", {"input": {}}, "sample",
                         snapshots=SimpleNamespace(descriptors=[], files={}))
    assert "observation output exceeds limit" in reply
    assert events == ["ADMISSION"]
