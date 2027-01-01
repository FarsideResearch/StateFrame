"""Per-run environment clones: isolation, shared seed root, free-space preflight, dead-run scratch sweep."""
from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from stateframe import scratch_sweep, shell_host
from stateframe.engine import kernel_env_seed, kernel_run_env
from stateframe.engine.kernel_run_env import RunEnvError, RunEnvSpaceError, create_run_env

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="hardlink and /proc behaviour is Linux specific")
PACKAGE = "lib/python3.11/site-packages/demo.py"
NATIVE = "lib/python3.11/site-packages/native.so"


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    site = source / "lib/python3.11/site-packages/demo-1.0.dist-info"
    site.mkdir(parents=True)
    (site / "METADATA").write_text("Name: demo\nVersion: 1.0\n")
    (site / "RECORD").write_text("demo.py,,\n")
    (site.parent / "demo.py").write_text("value = 1\n")
    (site.parent / "native.so").write_bytes(b"\x7fELF" + bytes(range(256)) * 80)
    (source / "bin").mkdir()
    (source / "bin/python").symlink_to(sys.executable)
    (source / "bin/tool").write_text(f"#!{source}/bin/python\n")
    (source / "pyvenv.cfg").write_text(f"home = {source}\n")
    return source


@pytest.fixture
def linked(tmp_path, monkeypatch):
    """Home + a source env on a filesystem without reflinks, so hardlinks are the path under test."""
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("STATEFRAME_ENV_SEED_ROOT", raising=False)
    monkeypatch.setattr(kernel_env_seed, "_reflink", lambda *_args: False)
    return _source(tmp_path)


def _clone(source, destination, **kwargs):
    return kernel_env_seed.clone(source, destination, source / "bin/python", None, (), **kwargs)


def test_pip_style_install_in_one_run_is_invisible_to_another_and_seed_is_unchanged(linked, tmp_path):
    seed = _clone(linked, tmp_path / "a")
    _clone(linked, tmp_path / "b")
    site_a = tmp_path / "a/lib/python3.11/site-packages"
    # pip replaces files (unlink + create) and adds new distributions.
    (site_a / "demo.py").unlink()
    (site_a / "demo.py").write_text("value = 2\n")
    (site_a / "newpkg").mkdir()
    (site_a / "newpkg/__init__.py").write_text("x = 1\n")
    site_b = tmp_path / "b/lib/python3.11/site-packages"
    assert (site_b / "demo.py").read_text() == "value = 1\n"
    assert not (site_b / "newpkg").exists()
    assert (seed / PACKAGE).read_text() == "value = 1\n"
    assert kernel_env_seed._valid(seed, seed.name)


def test_source_files_are_private_copies_so_chmod_and_write_cannot_reach_the_seed(linked, tmp_path):
    seed = _clone(linked, tmp_path / "a")
    shared = tmp_path / "a" / PACKAGE
    assert shared.stat().st_ino != (seed / PACKAGE).stat().st_ino
    shared.chmod(0o644)
    shared.write_text("edited\n")
    assert (seed / PACKAGE).read_text() == "value = 1\n"
    assert kernel_env_seed._valid(seed, seed.name)


def _assert_no_shared_inodes(seed: Path, env: Path) -> None:
    seeded = {(i.st_dev, i.st_ino) for i in (p.lstat() for p in seed.rglob("*") if not p.is_dir())}
    shared = [str(p) for p in env.rglob("*") if not p.is_dir() and not p.is_symlink() and
              (p.lstat().st_dev, p.lstat().st_ino) in seeded]
    assert shared == []


def test_no_file_shares_an_inode_with_the_seed_in_copy_mode(linked, tmp_path):
    stats: dict = {}
    seed = _clone(linked, tmp_path / "a", stats=stats)
    assert stats["mode"] == "copy" and stats["copied"] >= 4
    _assert_no_shared_inodes(seed, tmp_path / "a")


def test_no_file_shares_an_inode_with_the_seed_in_reflink_mode(linked, tmp_path, monkeypatch):
    # A reflink gives the clone its own inode; model it with a byte copy through the same hook.
    monkeypatch.setattr(kernel_env_seed, "_reflink", lambda source, target: (
        kernel_env_seed.shutil.copy2(source, target), True)[1])
    stats: dict = {}
    seed = _clone(linked, tmp_path / "a", stats=stats)
    assert stats["mode"] == "reflink"
    _assert_no_shared_inodes(seed, tmp_path / "a")


def test_every_clone_path_is_free_of_hardlinks(linked, tmp_path):
    assert not hasattr(kernel_env_seed, "_link") and not hasattr(kernel_env_seed, "_linkable")
    seed = _clone(linked, tmp_path / "a")
    for path in (tmp_path / "a").rglob("*"):
        if path.is_file() and not path.is_symlink():
            assert path.stat().st_nlink == 1
    assert kernel_env_seed._valid(seed, seed.name)


def test_chmod_and_write_on_a_cloned_file_never_reaches_the_seed(linked, tmp_path):
    seed = _clone(linked, tmp_path / "a")
    for relative in (NATIVE, PACKAGE):
        target = tmp_path / "a" / relative
        target.chmod(0o644)
        target.write_bytes(b"edited")
    assert kernel_env_seed._valid(seed, seed.name)


def test_seed_directories_are_read_only(linked, tmp_path):
    seed = _clone(linked, tmp_path / "a")
    assert not (seed / "lib").stat().st_mode & 0o222
    assert not (seed / "lib/python3.11/site-packages").stat().st_mode & 0o222


def test_tampered_shared_seed_is_quarantined_and_rebuilt(linked, tmp_path):
    seed = _clone(linked, tmp_path / "a")
    (seed / "lib").chmod(0o755)
    (seed / "lib/extra.py").write_text("planted\n")
    events: list[dict] = []
    _clone(linked, tmp_path / "b", event=events.append)
    assert not (tmp_path / "b/lib/extra.py").exists()
    assert [e["event"] for e in events if e["event"] == "env_seed_quarantined"]


def test_reflink_refusal_falls_back_to_copies_and_stops_retrying(linked, tmp_path, monkeypatch):
    calls = {"reflink": 0}

    def refuse_reflink(*_args):
        calls["reflink"] += 1
        return False

    monkeypatch.setattr(kernel_env_seed, "_reflink", refuse_reflink)
    stats: dict = {}
    seed = _clone(linked, tmp_path / "a", stats=stats)
    cloned = stats
    assert (tmp_path / "a" / PACKAGE).read_text() == "value = 1\n"
    assert (tmp_path / "a" / PACKAGE).stat().st_ino != (seed / PACKAGE).stat().st_ino
    assert cloned["reflinked"] == 0 and cloned["copied"] >= 4
    assert calls == {"reflink": 1}


@pytest.mark.parametrize("code", [errno.ENOTSUP, errno.EXDEV, errno.EINVAL])
def test_reflink_ioctl_errors_fall_back(linked, tmp_path, monkeypatch, code):
    monkeypatch.undo()  # use the real _reflink with a failing ioctl
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))

    def refuse(*_args):
        raise OSError(code, "ioctl refused")

    monkeypatch.setattr(kernel_env_seed.fcntl, "ioctl", refuse)
    stats: dict = {}
    _clone(linked, tmp_path / "a", stats=stats)
    assert (tmp_path / "a" / PACKAGE).read_text() == "value = 1\n"
    assert stats["reflinked"] == 0


def test_enospc_during_clone_is_a_space_failure_not_a_partial_env(linked, tmp_path, monkeypatch):
    monkeypatch.setattr(kernel_run_env, "_run", lambda *_a, **_k: "pip fixture")
    real = kernel_env_seed.shutil.copy2

    def full(source, target, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(kernel_env_seed.shutil, "copy2", full)
    with pytest.raises(RunEnvSpaceError):
        create_run_env(tmp_path / "run", linked / "bin/python")
    assert not (tmp_path / "run/env").exists()
    monkeypatch.setattr(kernel_env_seed.shutil, "copy2", real)


def test_low_free_space_aborts_before_cloning(linked, tmp_path, monkeypatch):
    monkeypatch.setattr(kernel_run_env, "_run", lambda *_a, **_k: "pip fixture")
    seed = _clone(linked, tmp_path / "warm")
    size = kernel_env_seed._seed_bytes(seed)
    usage = type("Usage", (), {"total": 10**12, "used": 10**12, "free": int(size * 1.2) // 2})
    monkeypatch.setattr(kernel_env_seed.shutil, "disk_usage", lambda _path: usage)
    with pytest.raises(RunEnvSpaceError) as caught:
        create_run_env(tmp_path / "run", linked / "bin/python")
    message = str(caught.value)
    assert "need" in message and "free" in message and str(tmp_path / "run") in message
    assert not (tmp_path / "run/env").exists()


def test_provision_fails_closed_on_low_space_and_journals_a_vital_event(linked, tmp_path, monkeypatch):
    from stateframe.engine.kernel_tool_settings import ToolSettings
    from stateframe.runner import RunOptions

    monkeypatch.setattr(kernel_run_env, "_run", lambda *_a, **_k: "pip fixture")
    monkeypatch.setattr(shell_host, "path_authority", lambda: ([], []))
    usage = type("Usage", (), {"total": 10**12, "used": 10**12, "free": 1024})
    monkeypatch.setattr(kernel_env_seed.shutil, "disk_usage", lambda _path: usage)
    repo = tmp_path / "repo"
    repo.mkdir()
    run = tmp_path / "run"
    options = RunOptions(repo, "test", None, tool_settings=ToolSettings())
    options._test_python = str(linked / "bin/python")
    with pytest.raises(RunEnvSpaceError):
        shell_host.provision(options, run, {"repo": str(repo), "capabilities": {}, "environment": {}})
    events = [json.loads(line) for line in (run / "vital-events.jsonl").read_text().splitlines()]
    assert events[0]["vital"] is True and events[0]["event"] == "run_env_start_aborted"
    assert options.tool_settings.run_env  # not silently turned off


def test_other_run_env_errors_turn_the_env_off_loudly(linked, tmp_path, monkeypatch):
    from stateframe.engine.kernel_tool_settings import ToolSettings
    from stateframe.runner import RunOptions

    def refuse(*_args, **_kwargs):
        raise RunEnvError("simulated refusal")

    monkeypatch.setattr(shell_host, "create_run_env", refuse)
    monkeypatch.setattr(shell_host, "path_authority", lambda: ([], []))
    repo = tmp_path / "repo"
    repo.mkdir()
    run = tmp_path / "run"
    options = RunOptions(repo, "test", None, tool_settings=ToolSettings())
    options._test_python = str(linked / "bin/python")
    shell_host.provision(options, run, {"repo": str(repo), "capabilities": {}, "environment": {}})
    events = [json.loads(line) for line in (run / "vital-events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "run_env_off" and events[0]["vital"] is True
    assert not options.tool_settings.run_env


@pytest.mark.parametrize("workspace_objects", ["on", "off"])
def test_env_never_shares_inodes_with_the_seed_under_either_workspace_objects_setting(linked, tmp_path, monkeypatch, workspace_objects):
    from stateframe.engine.kernel_tool_settings import ToolSettings
    from stateframe.runner import RunOptions

    monkeypatch.setattr(kernel_run_env, "_run", lambda *_a, **_k: "pip fixture")
    monkeypatch.setattr(shell_host, "path_authority", lambda: ([], []))
    repo = tmp_path / "repo"
    repo.mkdir()
    options = RunOptions(repo, "test", None, tool_settings=ToolSettings())
    options._test_python = str(linked / "bin/python")
    environment = {"STATEFRAME_WORKSPACE_OBJECTS": workspace_objects}
    run = tmp_path / "run"
    shell_host.provision(options, run, {"repo": str(repo), "capabilities": {}, "environment": environment})
    seed = Path(json.loads((run / "env-seed.json").read_text())["path"])
    _assert_no_shared_inodes(seed, run / "env")
    record = json.loads((run / "env-seed.json").read_text())
    assert record["clone"]["mode"] == "copy" and set(record["settings"]) == set(shell_host.ENV_CLONE_SETTINGS)


def test_object_checkpoint_copy_never_links_or_mutates_the_seed(linked, tmp_path):
    """Why the old coupling is unnecessary: an object-backed snapshot copies live bytes into its own store."""
    from stateframe.engine import kernel_checkpoint

    (tmp_path / "run").mkdir()
    seed = _clone(linked, tmp_path / "run" / "env")
    live = tmp_path / "run/env" / NATIVE
    before = (seed / NATIVE).stat()
    objects = tmp_path / "objects"
    objects.mkdir()
    kernel_checkpoint._copy_tree(tmp_path / "run/env", tmp_path / "snap", None, set(), objects=objects)
    after = (seed / NATIVE).stat()
    assert (after.st_ino, after.st_nlink, after.st_mtime_ns) == (before.st_ino, before.st_nlink, before.st_mtime_ns)
    assert live.stat().st_nlink == before.st_nlink == 1
    stored = [p for p in objects.rglob("*") if p.is_file()]
    assert stored and all(p.stat().st_ino != before.st_ino for p in stored)


def test_rehydrate_clone_helper_never_hardlinks(linked, tmp_path):
    seed = _clone(linked, tmp_path / "warm")
    stage = tmp_path / "stage"
    counts = kernel_env_seed.clone_seed_tree(seed, stage)
    assert counts["mode"] == "copy"
    assert (stage / PACKAGE).read_text() == "value = 1\n"
    assert (stage / PACKAGE).stat().st_ino != (seed / PACKAGE).stat().st_ino
    assert not (stage / "seed.json").exists()


# ----- shared seed root ---------------------------------------------------------------------

def test_shared_seed_root_is_used_across_different_homes(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o700)
    monkeypatch.setenv("STATEFRAME_ENV_SEED_ROOT", str(shared))
    source = _source(tmp_path)
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home-a"))
    one = _clone(source, tmp_path / "a")
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home-b"))
    stats: dict = {}
    two = _clone(source, tmp_path / "b", stats=stats)
    assert one == two and one.parent == shared / "env-seeds"
    assert stats["built"] is False
    assert not (tmp_path / "home-a/env-seeds").exists() and not (tmp_path / "home-b/env-seeds").exists()


def test_unsafe_shared_seed_root_is_rejected_and_the_home_store_is_used(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    monkeypatch.setenv("STATEFRAME_ENV_SEED_ROOT", str(shared))
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    events: list[dict] = []
    seed = _clone(_source(tmp_path), tmp_path / "a", event=events.append)
    assert seed.parent == tmp_path / "home/env-seeds"
    assert any(e["event"] == "env_seed_root_rejected" for e in events)


def test_unset_seed_root_keeps_the_home_store(linked, tmp_path):
    assert _clone(linked, tmp_path / "a").parent == tmp_path / "home/env-seeds"


def test_two_processes_starting_together_build_the_seed_once(tmp_path):
    source = _source(tmp_path)
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o700)
    gate = tmp_path / "go"
    script = textwrap.dedent("""
        import json, sys, time
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        from stateframe.engine import kernel_env_seed as ks
        source, dest, gate = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
        while not gate.exists():
            time.sleep(0.005)
        stats = {}
        ks.clone(source, dest, source / "bin/python", None, (), stats=stats)
        print(json.dumps(stats["built"]))
    """)
    env = {**os.environ, "STATEFRAME_ENV_SEED_ROOT": str(shared), "STATEFRAME_HOME": str(tmp_path / "home")}
    src_dir = str(Path(kernel_env_seed.__file__).resolve().parents[2])
    procs = [subprocess.Popen([sys.executable, "-c", script, src_dir, str(source), str(tmp_path / f"r{i}"),
                               str(gate)], env=env, stdout=subprocess.PIPE, text=True) for i in range(2)]
    gate.write_text("go")
    outputs = [json.loads(p.communicate(timeout=120)[0]) for p in procs]
    assert all(p.returncode == 0 for p in procs)
    assert sum(outputs) == 1
    assert len(list((shared / "env-seeds").glob("[0-9a-f]" * 64))) == 1
    assert (tmp_path / "r0" / PACKAGE).read_text() == (tmp_path / "r1" / PACKAGE).read_text()


def test_system_python_without_a_venv_never_touches_the_seed_store(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(kernel_env_seed, "clone", lambda *a, **k: called.append(1))
    monkeypatch.setattr(kernel_run_env, "_run", lambda *a, **k: (_ for _ in ()).throw(RunEnvError("stop")))
    with pytest.raises(RunEnvError):
        create_run_env(tmp_path / "run", Path("/usr/bin/python3"))
    assert not called


# ----- dead-run scratch sweep -----------------------------------------------------------------

def _run_dir(root: Path, name: str, *, age_hours: float, now: float) -> Path:
    run = root / name
    for relative in ("env/lib", "home/env-seeds/key", "worker/repo-intel-cache", "worker/measurement-runs",
                     "checkpoints", "requests", "workspace"):
        (run / relative).mkdir(parents=True)
    (run / "env/lib/x.py").write_text("x" * 100)
    (run / "env/pyvenv.cfg").write_text("version = 3.11.0\nimplementation = CPython\n")
    (run / "home/env-seeds/key/seed.json").write_text("{}")
    (run / "worker/repo-intel-cache/c.bin").write_text("c" * 50)
    (run / "worker/measurement-runs/events.jsonl").write_text("journal")
    (run / "checkpoints/c.bin").write_text("checkpoint")
    (run / "final.diff").write_text("diff")
    (run / "spec.json").write_text(json.dumps({"schema": "stateframe-run/1"}))
    stamp = now - age_hours * 3600
    for path in [*run.rglob("*"), run]:
        os.utime(path, (stamp, stamp), follow_symlinks=False)
    return run


def _survivors(run: Path) -> bool:
    return all((run / name).exists() for name in
               ("worker/measurement-runs/events.jsonl", "checkpoints/c.bin", "final.diff", "spec.json"))


def test_sweep_is_dry_run_by_default_and_removes_only_the_allowlist(tmp_path):
    now = time.time()
    run = _run_dir(tmp_path / "runs", "dead", age_hours=100, now=now)
    result = scratch_sweep.sweep_scratch([tmp_path / "runs"], home=tmp_path / "home", now=now, printer=lambda _m: None)
    assert result["applied"] is False and result["bytes"] > 0
    assert (run / "env").exists() and not (tmp_path / "home/scratch-sweep.jsonl").exists()
    result = scratch_sweep.sweep_scratch([tmp_path / "runs"], apply=True, home=tmp_path / "home", now=now,
                                         printer=lambda _m: None)
    assert not (run / "env").exists()
    assert not (run / "home/env-seeds").exists() and not (run / "worker/repo-intel-cache").exists()
    assert _survivors(run)
    assert (run / "env-manifest.json").exists()
    records = [json.loads(line) for line in (tmp_path / "home/scratch-sweep.jsonl").read_text().splitlines()]
    assert {Path(r["path"]).name for r in records} >= {"env", "env-seeds", "repo-intel-cache"}
    assert all(r["run_id"] == "dead" and r["bytes"] >= 0 and r["reason"] for r in records)


@pytest.mark.parametrize("new_env", [False, True])
def test_sweep_finishes_an_environment_removal_that_was_cut_off(tmp_path, new_env):
    now = time.time()
    run = _run_dir(tmp_path / "runs", "cut", age_hours=100, now=now)
    (run / "env").rename(run / ".env-removing")
    if new_env:
        shutil.copytree(run / ".env-removing", run / "env")
    _stamp_old(run, now)
    warnings = []
    result = scratch_sweep.sweep_scratch([tmp_path / "runs"], apply=True, home=tmp_path / "home", now=now,
                                         printer=warnings.append)
    assert result["runs"][0]["status"] == "swept"
    assert not (run / ".env-removing").exists() and not (run / "env").exists()
    assert not [line for line in warnings if line.startswith("warning")]


def test_sweep_never_touches_runs_younger_than_48_hours(tmp_path):
    now = time.time()
    run = _run_dir(tmp_path / "runs", "young", age_hours=47, now=now)
    scratch_sweep.sweep_scratch([tmp_path / "runs"], apply=True, min_idle_hours=1, home=tmp_path / "home", now=now,
                                printer=lambda _m: None)
    assert (run / "env").exists() and _survivors(run)


def test_sweep_never_touches_a_run_whose_engine_lock_is_held(tmp_path):
    import fcntl

    now = time.time()
    run = _run_dir(tmp_path / "runs", "live", age_hours=100, now=now)
    handle = (run / ".engine.lock").open("a+")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    _stamp_old(run, now)
    try:
        result = scratch_sweep.sweep_scratch([tmp_path / "runs"], apply=True, home=tmp_path / "home", now=now,
                                             printer=lambda _m: None)
    finally:
        handle.close()
    assert (run / "env").exists()
    assert result["runs"][0]["status"] == "live_or_unverified"


def _stamp_old(run: Path, now: float) -> None:
    for name in (".", ".engine.identity.json", ".engine.lock"):
        if (run / name).exists():
            os.utime(run / name, (now - 360000, now - 360000))


def test_pid_reuse_cannot_keep_a_dead_run_alive_but_a_matching_start_time_does(tmp_path):
    from stateframe.engine.kernel_pid_liveness import start_time

    now = time.time()
    me = os.getpid()
    reused = _run_dir(tmp_path / "runs", "reused", age_hours=100, now=now)
    (reused / ".engine.identity.json").write_text(json.dumps({"pid": me, "start_time": start_time(me) + 12345}))
    live = _run_dir(tmp_path / "runs", "live-identity", age_hours=100, now=now)
    (live / ".engine.identity.json").write_text(json.dumps({"pid": me, "start_time": start_time(me)}))
    for run in (reused, live):
        _stamp_old(run, now)
    scratch_sweep.sweep_scratch([tmp_path / "runs"], apply=True, home=tmp_path / "home", now=now,
                                printer=lambda _m: None)
    assert not (reused / "env").exists()
    assert (live / "env").exists()


def test_legacy_run_with_a_present_pid_or_unreadable_identity_is_kept(tmp_path):
    now = time.time()
    legacy = _run_dir(tmp_path / "runs", "legacy", age_hours=100, now=now)
    (legacy / ".engine.lock").write_text(f"{os.getpid()}\n")
    broken = _run_dir(tmp_path / "runs", "broken", age_hours=100, now=now)
    (broken / ".engine.identity.json").write_text("{not json")
    for run in (legacy, broken):
        _stamp_old(run, now)
    scratch_sweep.sweep_scratch([tmp_path / "runs"], apply=True, home=tmp_path / "home", now=now,
                                printer=lambda _m: None)
    assert (legacy / "env").exists() and (broken / "env").exists()


def test_sweep_ignores_symlinked_scratch_and_keeps_its_target(tmp_path):
    now = time.time()
    run = _run_dir(tmp_path / "runs", "linked", age_hours=100, now=now)
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "keep").write_text("keep")
    import shutil
    shutil.rmtree(run / "env")
    (run / "env").symlink_to(precious)
    _stamp_old(run, now)
    scratch_sweep.sweep_scratch([tmp_path / "runs"], apply=True, home=tmp_path / "home", now=now,
                                printer=lambda _m: None)
    assert (precious / "keep").read_text() == "keep"


def test_engine_records_its_pid_and_start_time(tmp_path):
    from stateframe import _child
    from stateframe.engine.kernel_pid_liveness import start_time

    handle = _child.hold_engine_lock(tmp_path)
    try:
        record = json.loads((tmp_path / ".engine.identity.json").read_text())
        assert record == {"pid": os.getpid(), "start_time": start_time(os.getpid())}
    finally:
        handle.close()
