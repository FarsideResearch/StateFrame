"""Reap orphaned workers the engine adopted as a child subreaper, during the run.

A sandboxed command whose own parent exits first is re-parented to the engine.
Nobody waits for it, so it stays a zombie until stop and counts against the
user's process limit. This module reaps those adopted zombies while the run is
live, without ever consuming an exit status a real owner will wait for:

* every child the engine itself starts (``subprocess.Popen``, ``os.fork``,
  ``os.posix_spawn``) is recorded with its kernel start time as *owned*;
* a scan never runs while such a spawn is in flight, so a child that exits
  before its pid is recorded cannot be mistaken for an orphan;
* only a specific pid that ``/proc`` shows as a zombie and that is not owned is
  waited for, with ``WNOHANG``; never ``waitpid(-1)``.

Owned entries are dropped once the pid is no longer our child (its owner
waited) or its start time changed (pid reuse). Linux only; elsewhere
``start`` does nothing and stop-time reaping keeps the old behaviour.
"""
from __future__ import annotations

import functools
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

POLL_SECONDS = 0.1

_lock = threading.Lock()
_in_flight = 0
_owned: dict[int, int | None] = {}
_owner_pid: int | None = None
_stop = threading.Event()
_thread: threading.Thread | None = None


def _stat(pid: int) -> tuple[str, int, int] | None:
    """(state, ppid, start time) from /proc, or None when the pid is gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            fields = handle.read().rsplit(b")", 1)[1].split()
        return fields[0].decode(), int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _children(me: int) -> set[int]:
    """Direct children of this process (any thread), falling back to a /proc scan."""
    found: set[int] = set()
    listed = False
    try:
        tasks = os.listdir(f"/proc/{me}/task")
    except OSError:
        tasks = []
    for task in tasks:
        try:
            with open(f"/proc/{me}/task/{task}/children", "rb") as handle:
                found.update(int(pid) for pid in handle.read().split())
            listed = True
        except (OSError, ValueError):
            continue
    if listed:
        return found
    for entry in os.listdir("/proc"):
        if entry.isdigit() and (row := _stat(int(entry))) is not None and row[1] == me:
            found.add(int(entry))
    return found


@contextmanager
def _spawning() -> Iterator[Callable[[object], None]]:
    """Hold scans off until the spawned pid is recorded as owned."""
    global _in_flight
    with _lock:
        _in_flight += 1
    recorded: list[int] = []
    try:
        yield lambda pid: recorded.append(pid) if isinstance(pid, int) and pid > 0 else None
    finally:
        with _lock:
            for pid in recorded:
                row = _stat(pid)
                _owned[pid] = row[2] if row is not None else None
            _in_flight = max(0, _in_flight - 1)


def _is_owned(pid: int, start: int) -> bool:
    recorded = _owned.get(pid, -1)
    return recorded != -1 and (recorded is None or recorded == start)


def reap_adopted() -> int:
    """Reap adopted zombie children once; return how many were reaped."""
    if _owner_pid != os.getpid():
        return 0
    me = os.getpid()
    reaped = 0
    with _lock:
        if _in_flight:
            return 0
        children = _children(me)
        for pid in list(_owned):
            row = _stat(pid) if pid in children else None
            recorded = _owned[pid]
            if row is None or row[1] != me or (recorded is not None and row[2] != recorded):
                del _owned[pid]
        for pid in children:
            row = _stat(pid)
            if row is None or row[0] != "Z" or row[1] != me or _is_owned(pid, row[2]):
                continue
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                continue
            reaped += done == pid
    return reaped


def _wrap_returning_pid(function: Callable[..., int]) -> Callable[..., int]:
    @functools.wraps(function)
    def spawn(*args: object, **kwargs: object) -> int:
        with _spawning() as record:
            pid = function(*args, **kwargs)
            if pid != 0:  # os.fork returns 0 in the child
                record(pid)
            return pid
    spawn.__stateframe_orphan_reaper__ = True  # type: ignore[attr-defined]
    return spawn


def _install_hooks() -> None:
    original_execute = subprocess.Popen._execute_child
    if not getattr(original_execute, "__stateframe_orphan_reaper__", False):
        @functools.wraps(original_execute)
        def execute_child(self: subprocess.Popen, *args: object, **kwargs: object) -> None:
            with _spawning() as record:
                try:
                    original_execute(self, *args, **kwargs)
                finally:
                    record(getattr(self, "pid", None))
        execute_child.__stateframe_orphan_reaper__ = True  # type: ignore[attr-defined]
        subprocess.Popen._execute_child = execute_child  # type: ignore[method-assign]
    spawners = (
        ("fork", getattr(os, "fork", None)),
        ("posix_spawn", getattr(os, "posix_spawn", None)),
        ("posix_spawnp", getattr(os, "posix_spawnp", None)),
    )
    for name, current in spawners:
        if current is not None and not getattr(current, "__stateframe_orphan_reaper__", False):
            setattr(os, name, _wrap_returning_pid(current))


def _after_fork_in_child() -> None:
    # The forked child is not the subreaper; drop inherited state, including a
    # lock another thread may have held at fork time.
    global _lock, _in_flight, _owner_pid, _thread
    _lock = threading.Lock()
    _in_flight = 0
    _owned.clear()
    _owner_pid = None
    _thread = None


def start(on_error: Callable[[BaseException], None] | None = None) -> bool:
    """Start in-run reaping for this (subreaper) process. Idempotent; Linux only."""
    global _owner_pid, _thread
    if sys.platform != "linux":
        return False
    with _lock:
        if _owner_pid == os.getpid() and _thread is not None and _thread.is_alive():
            return True
        _install_hooks()
        _owner_pid = os.getpid()
        _stop.clear()

    def loop() -> None:
        reported = False
        while not _stop.wait(POLL_SECONDS):
            try:
                reap_adopted()
            except Exception as error:  # noqa: BLE001 - a scan failure must not end the run
                if on_error is not None and not reported:
                    reported = True
                    on_error(error)

    _thread = threading.Thread(target=loop, name="stateframe-orphan-reaper", daemon=True)
    _thread.start()
    return True


def stop() -> None:
    """Stop the reaper thread before stop-time teardown takes over."""
    _stop.set()
    thread = _thread
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=1.0)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
