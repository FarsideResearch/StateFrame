from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

import kernel_challenge_budget as budget
import kernel_live_projection as projection
from kernel_green_lock import GreenLock, product_revision_change_from_parent
from kernel_host_done_facts import workspace_snapshot
from stateframe import _child, workcopy
from stateframe import workspace_start_snapshot as snapshot


@pytest.fixture(autouse=True)
def fresh_attempt(monkeypatch):
    monkeypatch.setattr(snapshot, "_worker", None)
    monkeypatch.setattr(snapshot, "_worker_revoked", False)
    monkeypatch.setattr(_child, "HOST_STATE", {})
    monkeypatch.delenv("STATEFRAME_WORKSPACE_OBJECTS", raising=False)


@pytest.fixture
def original(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    for path, data in {
        "app.py": b"VALUE = 0\r\n",
        "config/tool.sh": b"#!/bin/sh\n",
        "tests/test_app.py": b"assert False\n",
        ".visible-to-notices": b"one\n",
        ".test-tmp/ignored.txt": b"old output\n",
        "deleted.py": b"DELETE = True\n",
        ".env": b"SECRET=never-copy\n",
        "skip.pyc": b"cached",
    }.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (root / "config/tool.sh").chmod(0o751)
    (root / "tests/test_app.py").chmod(0o444)
    (root / "empty").mkdir()
    (root / "alias").symlink_to("app.py")
    (root / "dir-link").symlink_to("config", target_is_directory=True)
    return root


def _create(root, run, *, admitted):
    work = workcopy.create(root, run / "workspace", admit_snapshot=admitted)
    if admitted:
        snapshot.pin_parent(work, run / "parent")
    else:
        work.snapshot = workcopy.copy_tree(work.copy, run / "parent", work._copies)
    return work


def _inventory(root):
    members = {}
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        members[path.relative_to(root).as_posix()] = (
            mode, path.read_bytes() if stat.S_ISREG(mode) else None)
    return members


def _worker(work, root, *, admitted, declared=b"VALUE = 1\r\n", public="assert True\n"):
    root.mkdir()
    (root / "app.py").write_bytes(declared)
    (root / "generated").mkdir()
    (root / "generated/value").write_bytes(b"generated data\n")

    def public_materializer(path, fileset, row):
        assert (path / "tests/test_app.py").read_text() == "assert False\n"
        assert stat.S_IMODE((path / "tests/test_app.py").stat().st_mode) == 0o644
        (path / "tests/test_app.py").write_text(public, encoding="utf-8")
        (path / "tests/test_app.py").chmod(0o640)
        return ("tests/test_app.py",)

    rr = SimpleNamespace(_materialize_public_tests=public_materializer)
    _child.install_repo_context(rr, work.snapshot, admitted=admitted)
    assert rr._materialize_public_tests(root, None, {}) == ("tests/test_app.py",)
    return root


def _runtime(root, **kwargs):
    return SimpleNamespace(
        owner=SimpleNamespace(root=root, task_row={"editable_paths": ["app.py", "new.py"]}),
        binding=partial(projection.workspace_binding, root, "environment"),
        **kwargs,
    )


@pytest.mark.parametrize("clone_error", [errno.EXDEV, errno.ENOTSUP, errno.EIO])
def test_membership_modes_and_independent_copies(original, tmp_path, monkeypatch, clone_error):
    def failed_clone(source, target):
        os.write(target, b"partial clone with excess bytes\n")
        raise OSError(clone_error, os.strerror(clone_error))

    monkeypatch.setattr(workcopy, "_reflink", failed_clone)
    eager = _create(original, tmp_path / "off", admitted=False)
    admitted = _create(original, tmp_path / "on", admitted=True)
    assert admitted.baseline == eager.baseline
    assert admitted.skipped == eager.skipped
    assert _inventory(admitted.copy) == _inventory(admitted.snapshot) == _inventory(eager.copy)
    worker = _worker(admitted, tmp_path / "worker", admitted=True)
    eager_worker = _worker(eager, tmp_path / "eager", admitted=False)
    assert _inventory(worker) == _inventory(eager_worker)
    for path in ("config/tool.sh", "deleted.py"):
        assert (admitted.copy / path).stat().st_mtime_ns == (admitted.snapshot / path).stat().st_mtime_ns
        assert (worker / path).stat().st_mtime_ns == (admitted.snapshot / path).stat().st_mtime_ns
        assert len({(root / path).stat().st_ino
                    for root in (admitted.copy, admitted.snapshot, worker)}) == 3
    (worker / "config/tool.sh").write_bytes(b"changed")
    (worker / "config/tool.sh").chmod(0o644)
    (admitted.copy / "config/tool.sh").write_bytes(b"changed in workspace")
    (admitted.copy / "config/tool.sh").chmod(0o700)
    assert _inventory(admitted.snapshot) == _inventory(eager.snapshot)


def test_admission_detects_source_change_during_copy(original, tmp_path, monkeypatch, coarse_clock):
    original_file = original / "app.py"
    original_bytes = original_file.read_bytes()
    # The retry must encounter another real edit. Rewriting the same value
    # twice could instead leave a correct second copy on a coarse clock.
    versions = [original_bytes.replace(b"0", digit) for digit in (b"2", b"3")]
    assert len({original_bytes, *versions}) == 3
    assert all(len(data) == len(original_bytes) for data in versions)
    attempts = _same_tick_writes(original_file, monkeypatch, versions)
    destination = tmp_path / "run" / "workspace"
    with pytest.raises(workcopy.WorkCopyError, match="changed during"):
        workcopy.create(original, destination, admit_snapshot=True)
    assert len(attempts) == 2
    assert not destination.exists()


def test_clone_refusal_mid_start_disables_further_clone_attempts(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.bin").write_bytes(b"first payload")
    (source / "b.bin").write_bytes(b"second payload")
    calls = []

    def copy_bytes(source_fd, target_fd):
        os.lseek(source_fd, 0, os.SEEK_SET)
        while block := os.read(source_fd, 1 << 20):
            os.write(target_fd, block)

    def clone(source_fd, target_fd):
        calls.append((os.fstat(source_fd).st_ino, os.fstat(target_fd).st_ino))
        if len(calls) == 3:
            os.write(target_fd, b"partial clone")
            raise OSError(errno.EIO, "clone refused midway")
        if len(calls) > 3:
            pytest.fail("cloning continued after a clone error")
        copy_bytes(source_fd, target_fd)

    monkeypatch.setattr(workcopy, "_reflink", clone)
    work = workcopy.create(source, tmp_path / "run" / "workspace", admit_snapshot=True)
    snapshot.pin_parent(work, tmp_path / "run" / "parent")

    assert len(calls) == 3  # probe, first workspace file, then the refused parent clone
    for path in ("a.bin", "b.bin"):
        assert (work.copy / path).read_bytes() == (work.snapshot / path).read_bytes()
        assert not (work.copy / path).samefile(source / path)
        assert not (work.snapshot / path).samefile(source / path)


def test_file_growth_during_start_copy_is_detected(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    original = source / "large.bin"
    original.write_bytes(b"original payload")
    calls = 0

    def clone(source_fd, target_fd):
        nonlocal calls
        calls += 1
        os.lseek(source_fd, 0, os.SEEK_SET)
        os.write(target_fd, os.read(source_fd, 1 << 20))
        if calls >= 2:  # a single change is copied again
            with original.open("ab") as stream:
                stream.write(b" grew")

    monkeypatch.setattr(workcopy, "_reflink", clone)
    with pytest.raises(workcopy.WorkCopyError, match="changed during"):
        workcopy.create(source, tmp_path / "run" / "workspace", admit_snapshot=True)


def test_unreadable_regular_file_is_reported_as_skipped(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "unreadable.bin").write_bytes(b"secretly unreadable")
    (source / "readable.bin").write_bytes(b"readable")
    real_open = os.open

    def deny_unreadable(path, flags, *args, **kwargs):
        if path == "unreadable.bin" and kwargs.get("dir_fd") is not None:
            raise PermissionError(errno.EACCES, "permission denied", path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny_unreadable)
    work = workcopy.create(source, tmp_path / "run" / "workspace", admit_snapshot=True)

    assert "unreadable.bin" in work.skipped
    assert "unreadable" in work.skip_reasons["unreadable.bin"]


def test_path_replaced_with_symlink_during_admission(original, tmp_path, monkeypatch):
    external = tmp_path / "outside"
    external.write_bytes(b"outside")
    real_open = os.open

    def replace_at_open(path, flags, *args, **kwargs):
        if path == "app.py" and kwargs.get("dir_fd") is not None:
            victim = original / path
            victim.unlink()
            victim.symlink_to(external)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace_at_open)
    work = _create(original, tmp_path / "run", admitted=True)
    assert "app.py" in work.skipped
    assert "app.py" not in work.baseline
    assert not (work.copy / "app.py").exists()
    assert not (work.snapshot / "app.py").exists()


def test_start_admission_copies_files_above_configured_limit(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "kept.bin").write_bytes(b"x")
    (source / "oversized.bin").write_bytes(b"xx")

    work = workcopy.create(source, tmp_path / "run" / "workspace",
                           workcopy.Limits(max_file_bytes=1), admit_snapshot=True)

    assert work.baseline == {"kept.bin": hashlib.sha256(b"x").hexdigest(),
                             "oversized.bin": hashlib.sha256(b"xx").hexdigest()}
    assert work.skipped == []
    assert (work.copy / "kept.bin").read_bytes() == b"x"
    assert (work.copy / "oversized.bin").read_bytes() == b"xx"


@pytest.mark.parametrize("admitted", [False, True])
def test_enospc_cleans_partial_start_copy(tmp_path, monkeypatch, admitted):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.bin").write_bytes(b"first")
    (source / "b.bin").write_bytes(b"second")
    run = tmp_path / "run"
    destination = run / "workspace"
    monkeypatch.setattr(workcopy.os, "statvfs",
                        lambda _path: SimpleNamespace(f_bavail=1 << 30, f_frsize=1))

    def fail_after_partial(_self, _source, target, _info, **_kwargs):
        if target.name == "a.bin":
            with target.open("xb") as stream:
                stream.write(b"x")
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(snapshot._Copies, "file", fail_after_partial)

    with pytest.raises(workcopy.WorkCopyError, match=r"needs 22 bytes; .* bytes are free"):
        workcopy.create(source, destination, admit_snapshot=admitted)

    assert run.is_dir()
    assert list(run.iterdir()) == []


def test_admission_preserves_empty_and_exact_limit_bytes(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    exact = b"\xef\xbb\xbf" + "# café\r\n".encode() + b"\x00\xff"
    files = {"empty.txt": b"", "café.bin": exact}
    for name, data in {**files, "oversize.bin": exact + b"\x00"}.items():
        (source / name).write_bytes(data)

    limits = workcopy.Limits(max_file_bytes=len(exact))
    files["oversize.bin"] = exact + b"\x00"
    expected = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    for admitted in (False, True):
        run = tmp_path / str(admitted)
        work = workcopy.create(source, run / "workspace", limits, admit_snapshot=admitted)
        assert work.baseline == expected
        assert work.skipped == []
        copies = [work.copy]
        if admitted:
            copies.append(snapshot.pin_parent(work, run / "parent"))
        for root in copies:
            assert {path.name: path.read_bytes() for path in root.iterdir()} == files


@pytest.mark.parametrize("admitted", [False, True])
def test_start_copy_accepts_more_than_64_mib(tmp_path, admitted):
    source = tmp_path / "source"
    source.mkdir()
    payload = b"x" * (1024 * 1024)
    for index in range(65):
        (source / f"part-{index:02d}.bin").write_bytes(payload)

    work = workcopy.create(source, tmp_path / "run" / "workspace", admit_snapshot=admitted)

    assert len(work.baseline) == 65
    assert sum((work.copy / path).stat().st_size for path in work.baseline) == 65 * len(payload)


@pytest.mark.parametrize("platform", ["native", "darwin"])
def test_workspace_admission_uses_portable_copy_at_a_relocated_root(tmp_path, monkeypatch, platform):
    if platform == "darwin":
        monkeypatch.setattr(workcopy, "sys", SimpleNamespace(platform="darwin"))

        def unexpected_ioctl(*_args):
            pytest.fail("the macOS copy attempted the Linux clone ioctl")

        monkeypatch.setattr(fcntl, "ioctl", unexpected_ioctl)
    root = tmp_path / "source with spaces é"
    root.mkdir()
    original = root / "entry.sh"
    original.write_bytes(b"#!/bin/sh\nprintf '%s\\n' portable\n")
    original.chmod(0o751)
    work = _create(root, tmp_path / "run with spaces é", admitted=True)

    expected_mtime = (work.copy / original.name).stat().st_mtime_ns
    for copy in (work.copy, work.snapshot):
        path = copy / original.name
        assert path.read_bytes() == original.read_bytes()
        assert stat.S_IMODE(path.stat().st_mode) == 0o751
        assert path.stat().st_mtime_ns == expected_mtime
        assert not path.samefile(original)


@pytest.mark.parametrize("corruption", ["missing", "malformed", "membership"])
def test_manifest_miss_uses_the_ordinary_overlay(original, tmp_path, corruption):
    work = _create(original, tmp_path / "run", admitted=True)
    if corruption == "missing":
        (work.copy.parent / snapshot._MANIFEST).unlink()
    elif corruption == "malformed":
        (work.copy.parent / snapshot._MANIFEST).write_text("[]")
    else:
        (work.snapshot / "added").write_bytes(b"parent membership changed")
    root = _worker(work, tmp_path / "worker", admitted=True)
    assert _inventory(root) == _inventory(_worker(work, tmp_path / "eager", admitted=False))
    assert snapshot.startup_observation(root, "binding") is None


def test_projections_reuse_copy_hashes_then_read_live_facts(original, tmp_path, monkeypatch):
    work = _create(original, tmp_path / "run", admitted=True)
    root = _worker(work, tmp_path / "worker", admitted=True)
    eager = _worker(work, tmp_path / "eager", admitted=False)
    runtime = _runtime(
        root, workspace=SimpleNamespace(directory=root / "generated"),
        journal=SimpleNamespace(path=root / "deleted.py"),
    )
    eager_runtime = _runtime(
        eager, workspace=SimpleNamespace(directory=eager / "generated"),
        journal=SimpleNamespace(path=eager / "deleted.py"),
    )
    expected_binding = eager_runtime.binding()
    expected_revision = budget.artifact_revision(eager_runtime)
    calls = {"binding": 0, "artifact": 0}
    real_file_value, real_artifact_files = projection._file_value, budget._artifact_files

    def file_value(path):
        calls["binding"] += 1
        return real_file_value(path)

    def artifact_files(runtime, path):
        calls["artifact"] += 1
        return real_artifact_files(runtime, path)

    monkeypatch.setattr(projection, "_file_value", file_value)
    monkeypatch.setattr(budget, "_artifact_files", artifact_files)
    store = projection.WorkspaceViewStore(root, "environment")
    assert store.current_view().as_binding() == expected_binding
    assert budget.artifact_revision(runtime) == expected_revision
    assert calls == {"binding": 0, "artifact": 0}
    binding = snapshot.startup_observation(root, "binding")
    notice = snapshot.startup_observation(root, "notice")
    assert binding.identity != notice.identity
    assert binding.membership_digest == notice.membership_digest
    assert binding.validate_for_use("binding")
    assert not binding.validate_for_use("notice")
    assert binding.files["app.py"] == hashlib.sha256(b"VALUE = 1\r\n").hexdigest()
    assert stat.S_IMODE(binding.modes["tests/test_app.py"]) == 0o640

    # This path contributes to the notice, but not to the binding.
    (root / ".visible-to-notices").write_text("two\n")
    assert snapshot.startup_observation(root, "notice") is None
    assert not notice.validate_for_use("notice")
    assert budget.artifact_revision(runtime) != expected_revision
    assert store.current_view().as_binding() == expected_binding
    assert calls["binding"] > 0
    assert calls["artifact"] == 1


def test_unsafe_boundary_retains_the_live_view_epoch(original, tmp_path):
    work = _create(original, tmp_path / "run", admitted=True)
    root = _worker(work, tmp_path / "worker", admitted=True)
    eager = _worker(work, tmp_path / "eager", admitted=False)
    observed = projection.WorkspaceViewStore(root, "environment")
    ordinary = projection.WorkspaceViewStore(eager, "environment")
    assert observed.current_view().as_binding() == ordinary.current_view().as_binding()
    for path in (root, eager):
        (path / ".visible-to-notices").write_text("two\n")
    current, expected = observed.current_view("external"), ordinary.current_view("external")
    assert current.as_binding() == expected.as_binding()
    assert current.mutation_epoch == expected.mutation_epoch == 1
    assert snapshot.startup_observation(root, "notice") is None


@pytest.mark.parametrize("phase", ["materialization", "observation"])
def test_revocation_rejects_in_flight_workspace_reuse(original, tmp_path, monkeypatch, phase):
    work = _create(original, tmp_path / "run", admitted=True)
    root = tmp_path / "worker"
    if phase == "materialization":
        root.mkdir()
        context = snapshot.materialize_worker(work.snapshot, root, None, {})
        assert context is not None
        operation = partial(snapshot.finalize_worker, context, ())
    else:
        _worker(work, root, admitted=True)
        operation = partial(snapshot.startup_observation, root, "workspace-binding")

    scanned, proceed = Event(), Event()
    inventory = snapshot._inventory

    def pause_after_scan(path):
        result = inventory(path)
        scanned.set()
        assert proceed.wait(10)
        return result

    monkeypatch.setattr(snapshot, "_inventory", pause_after_scan)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(operation)
        try:
            assert scanned.wait(10)
            snapshot.revoke_startup_observation()
        finally:
            proceed.set()
        assert pending.result() is None
    assert snapshot.startup_observation(root, "workspace-binding") is None


@pytest.mark.parametrize("action", ["edit", "shell", "harness"])
def test_before_first_consumer_mutation_uses_eager_facts(original, tmp_path, action):
    work = _create(original, tmp_path / "run", admitted=True)
    root = _worker(work, tmp_path / "worker", admitted=True)
    if action == "edit":
        workcopy.apply_files(workcopy.WorkCopy(original, root), {"app.py": b"VALUE = 2\r\n"},
                             declared={"app.py"})
    elif action == "shell":
        subprocess.run([sys.executable, "-c", "from pathlib import Path; "
                        "Path('app.py').write_bytes(b'VALUE = 2\\r\\n'); "
                        "Path('new.py').write_bytes(b'new'); Path('deleted.py').unlink()"],
                       cwd=root, check=True)
    else:
        (root / "tests/test_app.py").write_text("assert None\n")
    assert snapshot.startup_observation(root, "artifact") is None
    expected = projection.workspace_binding(root, "environment")
    assert projection.WorkspaceViewStore(root, "environment").current_view().as_binding() == expected
    runtime = _runtime(root)
    assert budget.artifact_revision(runtime) == budget._digest({"files": budget._artifact_files(runtime, root)})


@pytest.fixture
def coarse_clock(monkeypatch):
    # A whole materialization and the next write fit in one filesystem tick.
    stamp = snapshot._stamp

    def same_tick(info):
        saved = stamp(info)
        return (*saved[:4], 1234567890, 1234567890, *saved[6:])

    monkeypatch.setattr(snapshot, "_stamp", same_tick)
    monkeypatch.setattr(workcopy, "_stamp", same_tick)


@pytest.mark.parametrize(("relative", "replacement"), [
    ("tests/test_app.py", b"assert None\n"),
    ("app.py", b"VALUE = 2\r\n"),
    (".visible-to-notices", b"two\n"),
])
def test_same_tick_write_revokes_generation(original, tmp_path, coarse_clock, relative, replacement):
    work = _create(original, tmp_path / "run", admitted=True)
    root = _worker(work, tmp_path / "worker", admitted=True)
    first = snapshot.startup_observation(root, "artifact")
    assert first is not None
    file = root / relative
    before = file.read_bytes()
    assert replacement != before and len(replacement) == len(before)
    file.write_bytes(replacement)
    assert snapshot._stamp(file.stat()) == first.stamps[relative]
    assert not first.validate_for_use("artifact")
    assert snapshot.startup_observation(root, "binding") is None


def test_same_tick_public_overlay_supersedes_copy_digest(original, tmp_path, coarse_clock):
    work = _create(original, tmp_path / "run", admitted=True)
    root = tmp_path / "worker"
    root.mkdir()
    context = snapshot.materialize_worker(work.snapshot, root, None, {})
    assert context is not None
    relative = "tests/test_app.py"
    effective = b"assert True \n"
    (root / relative).write_bytes(effective)
    assert snapshot._stamp((root / relative).stat()) == context.copied[relative][1]
    snapshot.finalize_worker(context, (relative,))
    observed = snapshot.startup_observation(root, "binding")
    assert observed is not None
    assert observed.files[relative] == hashlib.sha256(effective).hexdigest()


@pytest.mark.parametrize("limit", ["_MAX_RECHECK_BYTES", "_MAX_RECHECK_FILES"])
def test_same_tick_recheck_over_budget_uses_eager_facts(original, tmp_path, coarse_clock, monkeypatch, limit):
    monkeypatch.setattr(snapshot, limit, 1)
    work = _create(original, tmp_path / "run", admitted=True)
    root = _worker(work, tmp_path / "worker", admitted=True)
    assert snapshot.startup_observation(root, "binding") is None


def test_recheck_reads_only_newest_tick_and_revokes_on_error(original, tmp_path, monkeypatch):
    work = _create(original, tmp_path / "run", admitted=True)
    root = tmp_path / "worker"
    root.mkdir()
    context = snapshot.materialize_worker(work.snapshot, root, None, {})
    assert context is not None
    latest = root / "overlay"
    latest.write_bytes(b"abc")
    inode = latest.stat().st_ino
    tick = max(value[5] for value in snapshot._inventory(root).values()) + 1
    stamp = snapshot._stamp

    def distinct_tick(info):
        saved = stamp(info)
        return (*saved[:5], tick, *saved[6:]) if info.st_ino == inode else saved

    monkeypatch.setattr(snapshot, "_stamp", distinct_tick)
    snapshot.finalize_worker(context, ("overlay",))
    reads = []
    original_digest = snapshot._observed_digest

    def measured_digest(path, signature):
        reads.append(path)
        if len(reads) > 1:
            raise PermissionError("became unreadable")
        return original_digest(path, signature)

    monkeypatch.setattr(snapshot, "_observed_digest", measured_digest)
    observed = snapshot.startup_observation(root, "artifact")
    assert observed is not None and reads == [latest]
    assert not observed.validate_for_use("artifact")
    assert reads == [latest, latest]
    assert snapshot.startup_observation(root, "artifact") is None
    assert reads == [latest, latest]


@pytest.mark.parametrize("consumer", ["binding", "view", "artifact"])
def test_workspace_consumers_recheck_files_changed_after_admission(original, tmp_path, monkeypatch, consumer):
    work = _create(original, tmp_path / "run", admitted=True)
    root = _worker(work, tmp_path / "worker", admitted=True)
    runtime = _runtime(root)
    observe = snapshot.startup_observation
    changed = False
    updated = b"VALUE = 2\r\n"

    def observe_then_change(path, purpose):
        nonlocal changed
        observed = observe(path, purpose)
        if observed is not None and not changed:
            changed = True
            (root / "app.py").write_bytes(updated)
        return observed

    monkeypatch.setattr(snapshot, "startup_observation", observe_then_change)
    if consumer == "artifact":
        actual = budget.artifact_revision(runtime)
        expected = budget._digest({"files": budget._artifact_files(runtime, root)})
    else:
        binding = (runtime.binding() if consumer == "binding"
                   else projection.WorkspaceViewStore(root, "environment").current_view().as_binding())
        actual = binding["product_files"]["app.py"]
        expected = "sha256:" + hashlib.sha256(updated).hexdigest()
    assert changed
    assert actual == expected


def test_terminal_diff_uses_effective_start_after_notice_preparation(original, tmp_path):
    work = _create(original, tmp_path / "run", admitted=True)
    root = _worker(work, tmp_path / "worker", admitted=True)
    eager = _worker(work, tmp_path / "eager", admitted=False)
    runtime = _runtime(root, _host_done_facts_baseline=workspace_snapshot(root))
    eager_runtime = _runtime(eager, _host_done_facts_baseline=workspace_snapshot(eager))
    lock, eager_lock = GreenLock(runtime, mode="terminal"), GreenLock(eager_runtime, mode="terminal")
    assert lock._starting_binding == eager_lock._starting_binding
    planned = budget.artifact_revision(runtime)
    assert planned == budget.artifact_revision(eager_runtime)
    for path in (root, eager):
        (path / "app.py").write_bytes(b"VALUE = 2\r\n")
        (path / "new.py").write_text("NEW = 1\n")
        (path / "deleted.py").unlink()
    assert budget.artifact_revision(runtime) != planned
    assert budget.artifact_revision(runtime) == budget.artifact_revision(eager_runtime)
    assert lock._terminal_change_diff() == eager_lock._terminal_change_diff()
    assert "-VALUE = 1\n+VALUE = 2" in lock._terminal_change_diff()
    assert product_revision_change_from_parent(runtime)[0]
    binding = runtime.binding()
    runtime.test_receipts = [{
        "producer": "test_subprocess", "selectors": ["check"], "exit_code": 0,
        "binding": binding, "after_binding": binding, "binding_stable": True,
    }]
    runtime.owner.f2p_ids = ["check"]
    lock.applied_product_edit("app.py")
    assert lock.sync()
    assert lock.before_mutation("app.py").startswith("GREEN LOCK:")


def test_recorded_choice_is_host_only(monkeypatch):
    active = []

    @contextmanager
    def child_scope():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setitem(sys.modules, "stateframe.send1_probe_cache",
                        SimpleNamespace(child_scope=child_scope))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(_child, "_RUNNER_HOME_IDENTITY_CAPTURED", False)
    monkeypatch.setattr(_child, "_RUNNER_HOME_IDENTITY_PIN", None)
    monkeypatch.setenv("STATEFRAME_SEND1_WAVE4", "on")
    spec = {"environment": {"STATEFRAME_SEND1_WAVE4": "on"}}
    with ExitStack() as lifetime:
        _child.install_environment(spec, lifetime)
        assert "STATEFRAME_SEND1_WAVE4" not in os.environ
        assert not active
    with ExitStack() as lifetime:
        _child.install_environment({**spec, "send1_wave4": True}, lifetime)
        assert "STATEFRAME_SEND1_WAVE4" not in os.environ
        assert active == [True]
    assert not active


def test_copy_window_matches_digest_memo_without_importing_it():
    # Other tests load the engine at collection time. Check a fresh host process.
    probe = """
import sys
sys.path.insert(0, sys.argv[1])
from stateframe import workcopy
assert "stateframe.engine.kernel_file_digest_memo" not in sys.modules
from stateframe.engine import kernel_file_digest_memo
assert workcopy.RACY_NS == kernel_file_digest_memo.RACY_NS == 2_000_000_000
"""
    source = Path(workcopy.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-IB", "-c", probe, str(source)], check=True, timeout=30)


def _same_tick_writes(path, monkeypatch, versions):
    # Metadata cannot distinguish these writes. Keep the source in the copy's
    # timestamp window even if the test process is descheduled.
    now = path.stat().st_ctime_ns
    monkeypatch.setattr(time, "time_ns", lambda: now)
    copy_file = snapshot._Copies.file
    attempts = []

    def replace_during_copy(self, source, target, info, **kwargs):
        result = copy_file(self, source, target, info, **kwargs)
        if target.name == path.name and target.parent.name == "workspace":
            assert info.st_size == len(versions[len(attempts)])
            path.write_bytes(versions[len(attempts)])
            attempts.append(target)
        return result

    monkeypatch.setattr(snapshot._Copies, "file", replace_during_copy)
    return attempts


@pytest.mark.parametrize("admitted", [False, True])
def test_same_tick_copy_retries_then_keeps_stable_bytes(original, tmp_path, monkeypatch, coarse_clock, admitted):
    path = original / "app.py"
    fresh = path.read_bytes().replace(b"0", b"2")
    assert fresh != path.read_bytes()
    attempts = _same_tick_writes(path, monkeypatch, [fresh, fresh])
    work = _create(original, tmp_path / "run", admitted=admitted)
    assert len(attempts) == 2
    assert (work.copy / path.name).read_bytes() == (work.snapshot / path.name).read_bytes() == fresh
    assert work.baseline[path.name] == hashlib.sha256(fresh).hexdigest()


@pytest.mark.parametrize("admitted", [False, True])
def test_same_tick_copy_skips_unstable_large_file(tmp_path, monkeypatch, coarse_clock, admitted):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "data.bin"
    prefix = b"x" * (1 << 20)
    path.write_bytes(prefix + b"a")
    attempts = _same_tick_writes(path, monkeypatch, [prefix + b"b", prefix + b"c"])
    work = _create(root, tmp_path / "run", admitted=admitted)
    assert len(attempts) == 2
    assert work.skip_reasons == {path.name: "changed while copying"}
    assert path.name not in work.baseline
    assert not (work.copy / path.name).exists() and not (work.snapshot / path.name).exists()


def test_settled_copy_has_no_payload_recheck(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "data.txt"
    path.write_bytes(b"stable")
    future = path.stat().st_ctime_ns + 10_000_000_000
    monkeypatch.setattr(time, "time_ns", lambda: future)

    def unexpected_read(*args):
        raise AssertionError("settled file was read again")

    monkeypatch.setattr(os, "pread", unexpected_read)
    work = _create(root, tmp_path / "run", admitted=True)
    assert (work.copy / path.name).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("fault", ["short", "io", "symlink"])
def test_copy_recheck_refuses_uncertain_bytes(tmp_path, monkeypatch, fault):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "app.py"
    path.write_bytes(b"payload")
    now = path.stat().st_ctime_ns
    monkeypatch.setattr(time, "time_ns", lambda: now)
    calls = []
    real_open = os.open
    real_pread = os.pread
    link = tmp_path / "link"
    link.symlink_to(path)

    def redirected(target, flags, *args, **kwargs):
        if Path(target).name == path.name and Path(target).parent.name == "workspace":
            calls.append(flags)
            return real_open(link, flags, *args, **kwargs)
        return real_open(target, flags, *args, **kwargs)

    def bad_read(fd, count, offset):
        calls.append(count)
        if fault == "io":
            raise OSError(errno.EIO, "cannot verify bytes")
        return real_pread(fd, count - 1, offset)

    if fault == "symlink":
        monkeypatch.setattr(os, "open", redirected)
    else:
        monkeypatch.setattr(os, "pread", bad_read)
    expected = workcopy.WorkCopyError if fault == "short" else workcopy.WorkCopyScanError
    with pytest.raises(expected):
        workcopy.create(root, tmp_path / "run" / "workspace", admit_snapshot=False)
    assert len(calls) == (2 if fault == "short" else 1)
    if fault == "symlink":
        assert calls[0] & os.O_NOFOLLOW
