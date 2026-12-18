"""The seed fsync pool falls back to the serial walk when it cannot get threads or descriptors.

The pool needs up to one open descriptor per worker and its own threads. The serial walk of
0.12.36 needs neither, so under a low open-file limit or a thread cap it succeeds where a pool
would fail. In those cases the outcome must be the serial walk's: the same entries synced, each
once, and the first failure in walk order raised.
"""
import errno
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from stateframe.engine import kernel_env_seed

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/fd")

# The 0.12.36 implementation, verbatim: the oracle for coverage and error choice. Kept as text so
# the child processes below run exactly the same code.
_SERIAL_SOURCE = textwrap.dedent('''
    def serial_fsync_tree(root):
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
''')
_namespace: dict = {"os": os, "Path": Path}
exec(_SERIAL_SOURCE, _namespace)  # noqa: S102 - fixed source defined above
_serial_fsync_tree = _namespace["serial_fsync_tree"]


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "seed"
    for index in range(120):
        folder = root / f"pkg{index % 9}" / f"sub{index % 4}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"mod{index}.py").write_text(f"value = {index}\n")
    (root / "empty").mkdir()
    (root / "bin").mkdir()
    (root / "bin" / "python").symlink_to(sys.executable)
    (root / "bin" / "tool").write_text("#!/bin/sh\n")
    return root


def _walk_order(root: Path) -> list[str]:
    order = []
    for directory, _, names in os.walk(root):
        for name in names:
            path = Path(directory) / name
            if not path.is_symlink():
                order.append(str(path))
        order.append(directory)
    return order


class _Recorder:
    """Replaces os.fsync: records each synced path; fails the named paths with ``error``."""

    def __init__(self, real, *, fail=(), error=None):
        self.real = real
        self.fail = {str(path) for path in fail}
        self.error = error
        self.synced: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, fd):
        name = os.readlink(f"/proc/self/fd/{fd}")
        if name in self.fail:
            raise self.error or OSError(errno.EIO, f"injected failure for {name}")
        self.real(fd)
        with self.lock:
            self.synced.append(name)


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


def _no_pool_threads() -> bool:
    return not [thread for thread in threading.enumerate()
                if thread.name.startswith("env-seed-fsync")]


@pytest.fixture
def thread_cap(monkeypatch):
    """Let only the first ``allowed`` pool threads start; later starts fail like a thread cap."""
    real_start = threading.Thread.start
    state = {"allowed": 0, "started": 0, "refused": 0}

    def start(self):
        if self.name.startswith("env-seed-fsync"):
            if state["started"] >= state["allowed"]:
                state["refused"] += 1
                raise RuntimeError("can't start new thread")
            state["started"] += 1
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    return state


@pytest.mark.parametrize("allowed", [0, 1, 3])
def test_thread_start_failure_syncs_every_entry_once(tmp_path, monkeypatch, thread_cap, allowed):
    root = _tree(tmp_path)
    serial, error = _run(_serial_fsync_tree, root, monkeypatch)
    assert error is None
    thread_cap["allowed"] = allowed
    pooled, error = _run(kernel_env_seed._fsync_tree, root, monkeypatch)
    assert error is None
    assert thread_cap["refused"] >= 1
    assert sorted(pooled.synced) == sorted(serial.synced)
    assert len(pooled.synced) == len(set(pooled.synced))
    assert _no_pool_threads()


@pytest.mark.parametrize("allowed", [0, 2])
def test_thread_start_failure_raises_the_serial_walks_first_failure(tmp_path, monkeypatch,
                                                                    thread_cap, allowed):
    root = _tree(tmp_path)
    order = _walk_order(root)
    picks = [order[len(order) // 3], order[len(order) // 2], order[-5]]
    serial, expected = _run(_serial_fsync_tree, root, monkeypatch, fail=picks)
    thread_cap["allowed"] = allowed
    pooled, error = _run(kernel_env_seed._fsync_tree, root, monkeypatch, fail=picks)
    assert type(error) is type(expected)
    assert (error.errno, str(error)) == (expected.errno, str(expected))
    assert str(order[len(order) // 3]) in str(error)
    # Everything the serial walk synced before its failure is synced here too.
    assert set(serial.synced) <= set(pooled.synced)
    assert _no_pool_threads()


def test_descriptor_pressure_in_workers_finishes_serially(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    serial, error = _run(_serial_fsync_tree, root, monkeypatch)
    assert error is None
    real_file = kernel_env_seed._fsync_file
    main = threading.main_thread()
    refused = []

    def crowded(path):
        # Opens from pool threads find the descriptor table full; one at a time they fit.
        if threading.current_thread() is not main and len(refused) < 40:
            refused.append(str(path))
            raise OSError(errno.EMFILE, "Too many open files", str(path))
        real_file(path)

    monkeypatch.setattr(kernel_env_seed, "_fsync_file", crowded)
    pooled, error = _run(kernel_env_seed._fsync_tree, root, monkeypatch)
    assert error is None
    assert refused
    assert sorted(pooled.synced) == sorted(serial.synced)
    assert len(pooled.synced) == len(set(pooled.synced))
    assert _no_pool_threads()


@pytest.mark.parametrize("code", [errno.EMFILE, errno.ENFILE])
def test_descriptor_error_the_serial_walk_also_hits_is_raised_as_serial(tmp_path, monkeypatch, code):
    root = _tree(tmp_path)
    order = _walk_order(root)
    pick = order[len(order) // 2]
    failure = OSError(code, os.strerror(code), pick)
    serial, expected = _run(_serial_fsync_tree, root, monkeypatch, fail=[pick], error=failure)
    pooled, error = _run(kernel_env_seed._fsync_tree, root, monkeypatch, fail=[pick], error=failure)
    assert error is expected
    assert set(serial.synced) <= set(pooled.synced)
    assert _no_pool_threads()


def test_other_worker_errors_do_not_trigger_the_serial_retry(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    order = _walk_order(root)
    calls = []
    real_file = kernel_env_seed._fsync_file

    def counted(path):
        calls.append(str(path))
        real_file(path)

    monkeypatch.setattr(kernel_env_seed, "_fsync_file", counted)
    _, error = _run(kernel_env_seed._fsync_tree, root, monkeypatch, fail=[order[3]])
    assert isinstance(error, OSError) and error.errno == errno.EIO
    # One attempt per file: a non-descriptor failure is reported, not retried.
    assert len(calls) == len(set(calls))


_CHILD = textwrap.dedent('''
    import json, os, resource, sys, threading, time
    from pathlib import Path
    from stateframe.engine import kernel_env_seed
    exec(sys.argv[3], globals())
    root, mode = Path(sys.argv[1]), sys.argv[2]
    synced = []
    real = os.fsync
    def recording(fd):
        name = os.readlink(f"/proc/self/fd/{fd}")
        time.sleep(0.002)
        real(fd)
        synced.append(name)
    os.fsync = recording
    if mode.startswith("nofile"):
        spare = int(mode.split(":")[1])
        base = len(os.listdir("/proc/self/fd"))
        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        resource.setrlimit(resource.RLIMIT_NOFILE, (base + spare, hard))
    else:
        hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
        resource.setrlimit(resource.RLIMIT_NPROC, (1, hard))
        try:
            threading.Thread(target=lambda: None).start()
        except RuntimeError:
            pass
        else:
            print(json.dumps({"skip": "thread cap not enforced for this user"}))
            raise SystemExit(0)
    function = serial_fsync_tree if sys.argv[4] == "serial" else kernel_env_seed._fsync_tree
    try:
        function(root)
        error = None
    except OSError as exc:
        error = [exc.errno, str(exc)]
    print(json.dumps({"synced": synced, "error": error}))
''')


def _child(root: Path, mode: str, which: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, str(root), mode, _SERIAL_SOURCE, which],
        capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_low_open_file_limit_matches_the_serial_walk(tmp_path):
    root = _tree(tmp_path)
    serial = _child(root, "nofile:3", "serial")
    assert serial["error"] is None, "the serial walk itself must fit in the lowered limit"
    pooled = _child(root, "nofile:3", "pooled")
    assert pooled["error"] is None
    assert sorted(pooled["synced"]) == sorted(serial["synced"])
    assert len(pooled["synced"]) == len(set(pooled["synced"]))


@pytest.mark.parametrize("spare", [-1, 0, 1])
def test_tightest_open_file_limits_match_the_serial_walk(tmp_path, spare):
    # At these limits the walk itself may not fit; whatever the serial walk does, so does the pool.
    root = _tree(tmp_path)
    serial = _child(root, f"nofile:{spare}", "serial")
    pooled = _child(root, f"nofile:{spare}", "pooled")
    assert pooled["error"] == serial["error"]
    assert sorted(pooled["synced"]) == sorted(serial["synced"])
    assert len(pooled["synced"]) == len(set(pooled["synced"]))


@pytest.mark.skipif(os.geteuid() == 0, reason="the process cap does not apply to root")
def test_real_thread_cap_matches_the_serial_walk(tmp_path):
    root = _tree(tmp_path)
    pooled = _child(root, "nproc", "pooled")
    if "skip" in pooled:
        pytest.skip(pooled["skip"])
    serial = _child(root, "nproc", "serial")
    assert serial["error"] is None and pooled["error"] is None
    assert sorted(pooled["synced"]) == sorted(serial["synced"])
    assert len(pooled["synced"]) == len(set(pooled["synced"]))
