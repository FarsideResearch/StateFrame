"""Seed trees are fsynced from a bounded pool with the serial walk's coverage and error choice."""
import errno
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from stateframe.engine import kernel_env_seed

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/fd")


def _serial_fsync_tree(root: Path) -> None:
    """The 0.12.36 implementation, verbatim: the oracle for coverage and error choice."""
    for directory, _, names in os.walk(root):
        for name in names:
            path = Path(directory) / name
            if path.is_symlink():
                continue
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "seed"
    for index in range(40):
        folder = root / f"pkg{index % 7}" / f"sub{index % 3}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"mod{index}.py").write_text(f"value = {index}\n")
    (root / "empty").mkdir()
    (root / "bin").mkdir()
    (root / "bin" / "python").symlink_to(sys.executable)
    (root / "bin" / "tool").write_text("#!/bin/sh\n")
    (root / "linked-dir").symlink_to(root / "pkg1")
    (root / "dangling").symlink_to(root / "missing")
    return root


class _Recorder:
    """Replaces os.fsync: records the synced path, optionally failing or sleeping."""

    def __init__(self, real, *, fail=(), delay=0.0, error=None):
        self.real = real
        self.fail = {str(path) for path in fail}
        self.delay = delay
        self.error = error
        self.synced: list[str] = []
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def __call__(self, fd):
        name = os.readlink(f"/proc/self/fd/{fd}")
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if name in self.fail:
                if self.error is not None:
                    raise self.error
                raise OSError(errno.EIO, f"injected failure for {name}")
            self.real(fd)
            with self.lock:
                self.synced.append(name)
        finally:
            with self.lock:
                self.active -= 1


def _run(function, root, monkeypatch, **options):
    recorder = _Recorder(os.fsync, **options)
    monkeypatch.setattr(os, "fsync", recorder)
    try:
        function(root)
        outcome = None
    except BaseException as error:  # noqa: BLE001 - the oracle comparison covers every exception
        outcome = error
    finally:
        monkeypatch.setattr(os, "fsync", recorder.real)
    return recorder, outcome


def test_syncs_exactly_the_entries_of_the_serial_walk(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    serial, error = _run(_serial_fsync_tree, root, monkeypatch)
    assert error is None
    pooled, error = _run(kernel_env_seed._fsync_tree, root, monkeypatch)
    assert error is None
    assert sorted(pooled.synced) == sorted(serial.synced)
    assert len(pooled.synced) == len(set(pooled.synced))
    # Every regular file and every real directory, never a symlink or its target through the link.
    assert str(root / "bin" / "tool") in pooled.synced
    assert str(root / "empty") in pooled.synced
    assert str(root / "linked-dir") not in pooled.synced
    assert sys.executable not in pooled.synced


def test_every_sync_has_finished_when_it_returns_and_syncs_overlap(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    expected, _ = _run(_serial_fsync_tree, root, monkeypatch)
    pooled, error = _run(kernel_env_seed._fsync_tree, root, monkeypatch, delay=0.01)
    assert error is None
    assert len(pooled.synced) == len(expected.synced)
    assert pooled.active == 0
    assert pooled.peak > 1
    assert pooled.peak <= kernel_env_seed._FSYNC_WORKERS
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("env-seed-fsync")]


def _walk_order(root):
    order = []
    for directory, _, names in os.walk(root):
        for name in names:
            path = Path(directory) / name
            if not path.is_symlink():
                order.append(str(path))
        order.append(directory)
    return order


@pytest.mark.parametrize("picks", [(3, 25), (25, 3), (0,), (-1,), (5, 6, 7)])
def test_raises_the_serial_walks_first_failure(tmp_path, monkeypatch, picks):
    root = _tree(tmp_path)
    order = _walk_order(root)
    fail = [order[index] for index in picks]
    _, expected = _run(_serial_fsync_tree, root, monkeypatch, fail=fail)
    _, actual = _run(kernel_env_seed._fsync_tree, root, monkeypatch, fail=fail)
    assert type(actual) is type(expected) is OSError
    assert (actual.errno, actual.strerror) == (expected.errno, expected.strerror)
    assert str(actual) == str(expected)


def test_directory_failure_matches_serial_walk(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    fail = [str(root / "empty")]
    _, expected = _run(_serial_fsync_tree, root, monkeypatch, fail=fail)
    _, actual = _run(kernel_env_seed._fsync_tree, root, monkeypatch, fail=fail)
    assert str(actual) == str(expected)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads mode 000 files")
def test_unreadable_file_raises_the_same_open_error(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    order = [path for path in _walk_order(root) if Path(path).is_file()]
    locked = [Path(order[4]), Path(order[9])]
    for path in locked:
        path.chmod(0)
    try:
        _, expected = _run(_serial_fsync_tree, root, monkeypatch)
        _, actual = _run(kernel_env_seed._fsync_tree, root, monkeypatch)
    finally:
        for path in locked:
            path.chmod(0o644)
    assert type(actual) is type(expected) is PermissionError
    assert str(actual) == str(expected)
    assert str(locked[0]) in str(actual)


def test_base_exception_in_a_sync_propagates_and_leaves_no_worker(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    order = _walk_order(root)
    _, actual = _run(kernel_env_seed._fsync_tree, root, monkeypatch, fail=[order[10]],
                     error=KeyboardInterrupt())
    assert isinstance(actual, KeyboardInterrupt)
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("env-seed-fsync")]


def test_tiny_trees_sync_inline(tmp_path, monkeypatch):
    root = tmp_path / "only-dir"
    root.mkdir()
    started = threading.active_count()
    recorder, error = _run(kernel_env_seed._fsync_tree, root, monkeypatch)
    assert error is None
    assert recorder.synced == [str(root)]
    assert threading.active_count() == started


def test_seed_build_publishes_a_valid_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = tmp_path / "source"
    site = source / "lib/python3.11/site-packages/demo-1.0.dist-info"
    site.mkdir(parents=True)
    (site / "METADATA").write_text("Name: demo\nVersion: 1.0\n")
    (site / "RECORD").write_text("demo.py,,\n")
    for index in range(30):
        (site.parent / f"mod{index}.py").write_text(f"value = {index}\n")
    (source / "bin").mkdir()
    (source / "bin/python").symlink_to(sys.executable)
    (source / "pyvenv.cfg").write_text(f"home = {source}\n")
    recorder = _Recorder(os.fsync)
    monkeypatch.setattr(os, "fsync", recorder)
    stats: dict = {}
    seed = kernel_env_seed.clone(source, tmp_path / "clone", source / "bin/python", None, (), stats=stats)
    monkeypatch.setattr(os, "fsync", recorder.real)
    assert stats["built"] is True
    key = seed.name
    assert kernel_env_seed._valid(seed, key)
    # Every seed file was synced (under its temporary name) before the seed was renamed into place.
    synced_names = {Path(name).name for name in recorder.synced}
    assert {f"mod{index}.py" for index in range(30)} <= synced_names
    assert "seed.json" in synced_names
    kernel_env_seed._make_tree_writable(seed)  # seeds are read-only; let tmp_path cleanup remove it


_CRASH_CHILD = """
import os, sys
from pathlib import Path
from stateframe.engine import kernel_env_seed
limit = int(sys.argv[3])
real = os.fsync
count = [0]
def dying_fsync(fd):
    count[0] += 1
    if count[0] > limit:
        os._exit(9)
    real(fd)
os.fsync = dying_fsync
source = Path(sys.argv[1])
kernel_env_seed.clone(source, Path(sys.argv[2]), source / "bin/python", None, ())
os._exit(0)
"""


def _crash_source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    site = source / "lib/python3.11/site-packages/demo-1.0.dist-info"
    site.mkdir(parents=True)
    (site / "METADATA").write_text("Name: demo\nVersion: 1.0\n")
    (site / "RECORD").write_text("demo.py,,\n")
    for index in range(40):
        (site.parent / f"mod{index}.py").write_text(f"value = {index}\n")
    (source / "bin").mkdir()
    (source / "bin/python").symlink_to(sys.executable)
    (source / "pyvenv.cfg").write_text(f"home = {source}\n")
    return source


@pytest.mark.parametrize("survive", [0, 1, 20, 45])
def test_a_kill_during_the_seed_fsyncs_publishes_nothing_and_the_next_build_recovers(tmp_path, survive):
    home = tmp_path / "home"
    source = _crash_source(tmp_path)
    env = {**os.environ, "STATEFRAME_HOME": str(home),
           "PYTHONPATH": str(Path(kernel_env_seed.__file__).resolve().parents[2])}
    try:
        _crash_and_rebuild(tmp_path, home, source, env, survive)
    finally:
        # Seeds are read-only; make them removable for tmp_path cleanup even when an assertion failed.
        store = home / "env-seeds"
        for path in [*store.iterdir()] if store.is_dir() else []:
            if path.is_dir():
                kernel_env_seed._make_tree_writable(path)


def _crash_and_rebuild(tmp_path, home, source, env, survive):
    import subprocess

    crashed = subprocess.run([sys.executable, "-c", _CRASH_CHILD, str(source), str(tmp_path / "first"),
                              str(survive)], env=env, timeout=120, check=False)
    assert crashed.returncode == 9
    store = home / "env-seeds"
    # The kill landed before the rename: no published seed, at most an orphan temporary.
    assert not [path for path in store.iterdir() if kernel_env_seed._SEED_KEY.fullmatch(path.name)]
    assert all(kernel_env_seed._TEMPORARY.fullmatch(path.name) or path.name.endswith((".lock", ".bytes"))
               for path in store.iterdir())
    rebuilt = subprocess.run([sys.executable, "-c", _CRASH_CHILD, str(source), str(tmp_path / "second"),
                              "1000000"], env=env, timeout=120, check=False)
    assert rebuilt.returncode == 0
    seeds = [path for path in store.iterdir() if kernel_env_seed._SEED_KEY.fullmatch(path.name)]
    assert len(seeds) == 1 and kernel_env_seed._valid(seeds[0], seeds[0].name)
    # The dead build leaves at most one temporary whose owner pid is gone; the store's gc reclaims it.
    orphans = [path for path in store.iterdir() if kernel_env_seed._TEMPORARY.fullmatch(path.name)]
    assert len(orphans) <= 1
    assert all(not kernel_env_seed.pid_alive(int(kernel_env_seed._TEMPORARY.fullmatch(path.name).group(1)))
               for path in orphans)
    assert (tmp_path / "second" / "pyvenv.cfg").read_text() == (source / "pyvenv.cfg").read_text()
