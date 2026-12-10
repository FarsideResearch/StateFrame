"""One supervised execution lifetime per run, with explicit cleanup results."""
from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass, replace
import errno
import json
import logging
import math
import os
from pathlib import Path
import platform
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

if __package__:
    from .kernel_safe_paths import container_active
    from .kernel_exec_capability import ExecCapability
    from .kernel_exec_tracker import (Descendants, ProcessTable, capture_launch_identity, kill_launch_unit,
                                      process_cmdline_digest, recorded_launch_identity)
    from .kernel_reason_log import emit_timeout
    from .kernel_test_isolation import sandbox_executable
    from .kernel_turn_work_counters import count_work
    from .sf_launch import _current_cgroup
else:
    from kernel_safe_paths import container_active
    from kernel_exec_capability import ExecCapability
    from kernel_exec_tracker import (Descendants, ProcessTable, capture_launch_identity, kill_launch_unit,
                                     process_cmdline_digest, recorded_launch_identity)
    from kernel_reason_log import emit_timeout
    from kernel_test_isolation import sandbox_executable
    from kernel_turn_work_counters import count_work
    from sf_launch import _current_cgroup


_OWNER_PIPE_WRITES: set[int] = set()


def _close_owner_pipe_writers_after_fork() -> None:
    """Prevent forked engine helpers from extending execution-session lifetime."""
    descriptors = tuple(_OWNER_PIPE_WRITES)
    _OWNER_PIPE_WRITES.clear()
    for descriptor in descriptors:
        try:
            os.close(descriptor)
        except OSError as error:
            if error.errno != errno.EBADF:
                # A child that cannot close this end must not survive holding EOF open.
                os._exit(127)


def close_owner_pipe_writers_after_fork() -> None:
    """Explicitly close registered owner ends in known fork-child paths."""
    _close_owner_pipe_writers_after_fork()


os.register_at_fork(after_in_child=_close_owner_pipe_writers_after_fork)


def _owner_pipe() -> tuple[int, int]:
    """Create close-on-exec descriptors on platforms with and without pipe2."""
    if hasattr(os, "pipe2"):
        return os.pipe2(os.O_CLOEXEC)
    read_fd, write_fd = os.pipe()
    os.set_inheritable(read_fd, False)
    os.set_inheritable(write_fd, False)
    return read_fd, write_fd


class ExecSessionError(RuntimeError):
    """The execution boundary could not be established or maintained."""

    supervisor_lost = False
    probe_retry_forbidden = False
    probe_containment_verified = False


@dataclass(frozen=True)
class ProbeFailure:
    attempt: int
    classification: str
    error: str

    def as_dict(self) -> dict[str, object]:
        return {"attempt": self.attempt, "classification": self.classification,
                "error": self.error, "status": "INVALID"}


@dataclass(frozen=True)
class CleanupReport:
    ok: bool
    killed: int
    survivors: tuple[int, ...]
    detail: str


@dataclass(frozen=True)
class ExecResult:
    exit_code: int | None
    timed_out: bool
    output: bytes
    output_truncated: bool
    output_total_bytes: int
    wall_seconds: float
    cleanup: CleanupReport
    memory_limit_mechanism: str | None = None
    cgroup_leaf_pattern: str | None = None
    probe_failures: tuple[ProbeFailure, ...] = ()


def _cleanup(value: dict) -> CleanupReport:
    return CleanupReport(value["ok"], value["killed"], tuple(value["survivors"]), value["detail"])


def _supervisor_diagnostics(process: subprocess.Popen | None, log_path: Path | None,
                            process_role: str | None = None) -> str:
    if process is None:
        status = "execution process status unknown"
    else:
        role = process_role or "execution process"
        try:
            exit_code = process.poll()
        except OSError:
            exit_code = None
        status = (f"{role} exit status: {exit_code}" if exit_code is not None
                  else f"{role} status unknown")

    log_diagnostic = "supervisor.log absent"
    if (log_path is not None and hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_DIRECTORY")):
        flags = (os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
                 | getattr(os, "O_NONBLOCK", 0))
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        try:
            directory = os.open(log_path.parent, directory_flags)
            descriptor = None
            try:
                descriptor = os.open(log_path.name, flags, dir_fd=directory)
            finally:
                try:
                    os.close(directory)
                except OSError:
                    if descriptor is not None:
                        os.close(descriptor)
                    raise
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    return f"{status}\n{log_diagnostic}"
                end = os.lseek(descriptor, 0, os.SEEK_END)
                os.lseek(descriptor, max(0, end - 8192), os.SEEK_SET)
                tail = bytearray()
                while len(tail) < 8192:
                    chunk = os.read(descriptor, 8192 - len(tail))
                    if not chunk:
                        break
                    tail.extend(chunk)
                log_diagnostic = "supervisor.log tail (up to 8192 bytes):\n" + tail.decode(
                    "utf-8", "replace")
            finally:
                os.close(descriptor)
        except OSError:
            # Missing, linked, non-regular, or unreadable logs are not followed or trusted.
            log_diagnostic = "supervisor.log absent"
    return f"{status}\n{log_diagnostic}"


def _grace(value: float) -> float:
    if not math.isfinite(value) or not 0 <= value <= 10:
        raise ValueError("cleanup grace must be finite and between 0 and 10 seconds")
    return value


def _host_load() -> tuple[float, int]:
    cpus = os.cpu_count() or 1
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        load = 0.0
    return (load if math.isfinite(load) else 0.0), cpus


def rpc_timeout_seconds() -> float:
    """Allow longer supervisor waits when the host's runnable load exceeds its CPU count."""
    try:
        base = float(os.environ.get("STATEFRAME_EXEC_RPC_SECONDS", "15"))
    except ValueError:
        base = 15.0
    if not math.isfinite(base) or base <= 0:
        base = 15.0
    load, cpus = _host_load()
    return base * min(8.0, max(1.0, load / cpus))


logger = logging.getLogger(__name__)
# close() samples a slow supervisor this often; it is killed only after a load-scaled run of
# samples in which its launch unit showed no progress at all.
CLOSE_SAMPLE_SECONDS = 0.5


def _launch_unit_progress(process, table: ProcessTable) -> tuple | None:
    """Fingerprint of a live supervisor's launch unit, or None when it cannot be read.

    CPU ticks, the member set and the zombie count all move while cleanup is working. A
    vanished or unreadable process is unknown, never evidence of a stall.
    """
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int):
        return None
    try:
        root = table.identity(pid)
        recorded = recorded_launch_identity(process)
        if (root is None or root.zombie or root.start is None
                or (recorded is not None and recorded.start is not None
                    and recorded.start != root.start)):
            return None
        members = table.refresh_members({pid: root})
        if sys.platform == "darwin" and any(row.start is None for row in members.values()):
            observed = Descendants(pid, table, recorded).update(members)
            if any(row.start is None for row in observed):
                return None
            members = {pid: row for pid, row in members.items() if row.start is not None}
        ticks = [table.cpu_ticks(row) for row in members.values()]
    except (OSError, RuntimeError, ValueError, IndexError):
        return None
    if pid not in members:
        return None
    return (sum(tick or 0 for tick in ticks),
            frozenset((row.pid, row.start) for row in members.values()),
            sum(row.zombie for row in members.values()))


class NoProgressWindow:
    """Continuously observed no-progress time of a process's launch unit.

    Same evidence rules as the check watchdog: a changed fingerprint (CPU ticks, member
    set, zombies) or an explicit note_progress() resets the window; only short intervals
    between two valid, unchanged samples count as inactivity; unknown samples and late
    gaps neither count nor erase it. A PID whose start identity no longer matches reads
    as unknown, and the next valid sample restarts the window from scratch.
    """

    def __init__(self, process, *, max_gap: float = 3 * CLOSE_SAMPLE_SECONDS,
                 clock=time.monotonic) -> None:
        self._process = process
        self._table = ProcessTable()
        self._clock = clock
        self._max_gap = max_gap
        self._previous: tuple | None = None
        self._valid_at: float | None = None
        self.idle = 0.0
        self.samples = 0
        self.unknown_since: float | None = None
        self.last: tuple | None = None

    @property
    def observable(self) -> bool:
        return isinstance(getattr(self._process, "pid", None), int)

    def note_progress(self) -> None:
        self.idle = 0.0
        self.samples = 0

    def observe(self) -> tuple | None:
        now = self._clock()
        current = _launch_unit_progress(self._process, self._table) if self.observable else None
        if current is None:
            if self.unknown_since is None:
                self.unknown_since = now
            return None
        self.unknown_since = None
        previous, self._previous = self._previous, current
        valid_at, self._valid_at = self._valid_at, now
        self.last = current
        if previous is None or current != previous:
            self.note_progress()
        elif valid_at is not None and 0 <= now - valid_at <= self._max_gap:
            self.idle += now - valid_at
            self.samples += 1
        return current

    def stalled(self, window: float) -> bool:
        """True after a full window of observed inactivity, or of nothing but unknowns."""
        if self.idle >= window:
            return True
        return (self.unknown_since is not None
                and self._clock() - self.unknown_since >= window)


def _await_supervisor_progress(process) -> tuple[int, tuple] | None:
    """Wait for the supervisor to exit while its launch unit keeps making progress.

    Returns None once it is reaped, or (samples, fingerprint) when it made no progress for a
    load-scaled run of samples. Elapsed time alone never ends the wait.
    """
    table = ProcessTable()
    previous = None
    stalled = 0
    while True:
        try:
            process.wait(timeout=CLOSE_SAMPLE_SECONDS)
            return None
        except subprocess.TimeoutExpired:
            pass
        current = _launch_unit_progress(process, table)
        if current is None or current != previous:
            stalled = 0
        else:
            stalled += 1
            window = max(2, math.ceil(rpc_timeout_seconds() / CLOSE_SAMPLE_SECONDS))
            if stalled >= window:
                return stalled, current
        previous = current


def _host_mutation_identity(identity: dict, *, launcher=None) -> dict:
    """Translate the supervisor PID namespace's child identity to a host PID."""
    if not sys.platform.startswith("linux"):
        return identity
    expected_cmdline = identity.get("cmdline_sha256")
    if (not isinstance(expected_cmdline, str) or len(expected_cmdline) != 64
            or any(char not in "0123456789abcdef" for char in expected_cmdline)):
        raise ExecSessionError("mutation command identity could not be proven")
    table = ProcessTable()
    def matching(rows):
        candidates = []
        for row in rows:
            if list(row.start) != identity.get("start") or row.zombie:
                continue
            try:
                namespace = table.pid_namespace(row.pid)
            except OSError:
                # Another user's process can share the start tick; it cannot be our payload.
                continue
            if namespace != identity.get("ns"):
                continue
            try:
                if process_cmdline_digest(row.pid) != expected_cmdline:
                    continue
            except (OSError, RuntimeError, ValueError):
                continue
            try:
                status = (Path("/proc") / str(row.pid) / "status").read_text()
                line = next(line for line in status.splitlines() if line.startswith("NSpid:"))
                namespace_pids = [int(value) for value in line.split()[1:]]
            except (OSError, StopIteration, ValueError):
                continue
            if identity.get("pid") in namespace_pids[1:]:
                candidates.append((row, namespace_pids))
        return candidates

    candidates = []
    if launcher is not None:
        recorded = recorded_launch_identity(launcher)
        root = table.identity(launcher.pid) if recorded is not None else None
        if root is not None and root.start == recorded.start and not root.zombie:
            # The supervised child is in this verified tree. Avoid an expensive host-wide
            # procfs scan while a short-lived mutation is waiting for identity registration.
            candidates = matching(table.refresh_members({root.pid: root}).values())
    if not candidates:
        candidates = matching(table.snapshot().values())
    if len(candidates) != 1:
        raise ExecSessionError("mutation host PID identity could not be proven")
    row, namespace_pids = candidates[0]
    return {**identity, "pid": row.pid, "pgid": row.pgid, "sid": row.sid,
            "ns_pid": identity["pid"], "pid_ns_pid": namespace_pids[-1]}


class JobHandle:
    def __init__(self, ident: str, session: ExecSession,
                 memory_limit_mechanism: str | None = None,
                 cgroup_leaf_pattern: str | None = None,
                 identity: dict | None = None):
        self.id = ident
        self._session = session
        self.identity = identity
        self.lost_bytes = 0
        self.memory_limit_mechanism = memory_limit_mechanism
        self.cgroup_leaf_pattern = cgroup_leaf_pattern

    def _status(self, consume=False):
        return self._session._rpc({"op": "status", "id": self.id, "consume": consume})

    def poll(self) -> int | None:
        return self._status()["exit_code"]

    def read_available(self) -> bytes:
        result = self._status(True)
        self.lost_bytes += result["lost_bytes"]
        return base64.b64decode(result["output"])

    def stop(self, grace_seconds=2.0) -> CleanupReport:
        self._session._rpc({"op": "stop", "id": self.id, "grace": _grace(grace_seconds)})
        deadline = time.monotonic() + grace_seconds + 4
        probe = getattr(self._session, "_probe_family", None) is not None
        while probe or time.monotonic() < deadline:
            status = self._status()
            if status["finished"]:
                return _cleanup(status["cleanup"])
            time.sleep(0.02)
        return CleanupReport(False, 0, (), "supervisor did not establish quiescence before deadline")

    def wait(self, timeout: float) -> int | None:
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("wait timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout
        while True:
            status = self._status()
            if status["finished"]:
                if not status["cleanup"]["ok"]:
                    raise ExecSessionError(status["cleanup"]["detail"])
                return status["exit_code"]
            if time.monotonic() >= deadline:
                return None
            time.sleep(min(0.02, max(0, deadline - time.monotonic())))


class RestoredJobHandle:
    """A job handle restored from a checkpoint. Checkpoints refuse live jobs, so the job had
    already finished in the saving process; nothing is left to read, poll or stop."""

    def __init__(self, ident: str, lost_bytes: int):
        self.id = ident
        self.lost_bytes = lost_bytes

    def poll(self) -> int | None:
        raise ExecSessionError("job finished before the checkpoint; it has no live process")

    def read_available(self) -> bytes:
        return b""

    def stop(self, grace_seconds=2.0) -> CleanupReport:
        return CleanupReport(True, 0, (), "job finished before the checkpoint")

    def wait(self, timeout: float) -> int | None:
        raise ExecSessionError("job finished before the checkpoint; it has no live process")


class ExecSession:
    def __init__(self, run_dir: Path, *, platform_backend: str | None = None):
        self.run_dir = Path(run_dir).resolve(strict=True)
        self.backend = platform_backend or ("container" if sys.platform.startswith("linux")
            and container_active() else "sandbox-exec" if platform.system() == "Darwin" else "bwrap")
        if self.backend not in {"sandbox-exec", "bwrap", "container"}:
            raise ValueError("platform_backend must be sandbox-exec or bwrap")
        # Replay deliberately repeats the UUID stream, but a previous attempt's
        # supervisor artifacts must remain intact. Allocate a fresh physical directory.
        self._directory = Path(tempfile.mkdtemp(
            prefix="exec-" + uuid.uuid4().hex + "-", dir=self.run_dir))
        self._process = None
        self._process_role: str | None = None
        self._control = None
        self._owner_write_fd: int | None = None
        self._receive = bytearray()
        self._next_rid = 0
        self._log = None
        self._lock = threading.RLock()
        self._closed = False
        self._sandboxed = None
        self._write_envelope: tuple[Path, ...] = ()
        self._handles: list[JobHandle] = []
        self._initial_capability: ExecCapability | None = None
        self._network_envelope: str | None = None
        self._read_envelope: tuple[Path, ...] = ()
        self._probe_family: Descendants | None = None

    def configure(self, capability: ExecCapability) -> None:
        """Pin the run namespace envelope before any purpose launches a command."""
        if self._process is not None or self._initial_capability is not None:
            raise ExecSessionError("execution session authority is already configured")
        self._initial_capability = capability
        self._network_envelope = capability.network
        self._read_envelope = (*capability.read_roots, capability.workspace)

    def startup_diagnostics(self) -> str:
        """Describe only retained execution-process state and the private supervisor log."""
        return _supervisor_diagnostics(
            self._process, self._directory / "supervisor.log", self._process_role)

    @property
    def containment_verified(self) -> bool:
        """Positive close-time proof, never inferred from a dead launcher alone."""
        return getattr(self, "_containment_verified", False)

    def _supervisor_error(self, message: str, *, lost: bool = False) -> ExecSessionError:
        error = ExecSessionError(
            f"{message}\nstartup supervisor diagnostics:\n{self.startup_diagnostics()}")
        error.supervisor_lost = lost
        return error

    def _start(self, cap: ExecCapability) -> None:
        if self._closed:
            raise ExecSessionError("execution session is closed")
        # Capabilities may be duck-typed (probes, tests); only mutation ones carry purpose.
        purposes = {getattr(cap, "purpose", None),
                    getattr(getattr(self, "_initial_capability", None), "purpose", None)}
        mutation_session = bool(purposes & {"mutation", "mutation_broker"})
        if self.backend == "container" and mutation_session:
            raise ExecSessionError("CONTAINER_UNSUPPORTED:mutations")
        if self.backend == "container" and cap.network != "full":
            raise ExecSessionError("CONTAINER_NETWORK")
        if mutation_session and self._network_envelope is None:
            self._network_envelope = cap.network
            self._read_envelope = (*cap.read_roots, cap.workspace)
        elif mutation_session:
            levels = {"none": 0, "loopback": 1, "full": 2}
            if levels[cap.network] > levels[self._network_envelope]:
                raise ExecSessionError("network authority exceeds configured session envelope")
            requested = (*cap.read_roots, cap.workspace)
            if any(not any(p == root or root in p.parents for root in self._read_envelope)
                   for p in requested):
                raise ExecSessionError("read authority exceeds configured session envelope")
        if self._process is not None:
            if cap.sandboxed != self._sandboxed:
                raise ExecSessionError("cannot mix host and sandboxed execution in one session")
            if cap.sandboxed and self.backend == "bwrap":
                requested = (*cap.write_roots, *((cap.workspace,) if cap.workspace_writable else ()))
                if any(not any(p == root or root in p.parents for root in self._write_envelope) for p in requested):
                    raise ExecSessionError("write authority exceeds initial Linux session mount envelope")
            return
        if sys.platform.startswith("linux") and os.getuid() == 0:
            raise ExecSessionError("Linux execution requires a non-root host UID")
        if threading.current_thread() is not threading.main_thread():
            # bwrap --die-with-parent fires when the forking THREAD exits, which would
            # SIGKILL this session's whole sandbox the moment a worker thread finished.
            raise ExecSessionError("an execution session must be started from the main thread")
        self._sandboxed = cap.sandboxed
        bwrap_executable = None
        if cap.sandboxed and self.backend == "bwrap":
            bwrap_executable = sandbox_executable("bwrap")
            if bwrap_executable is None:
                raise ExecSessionError("execution capability requires bwrap; no unsandboxed fallback")
            network = "full" if cap.network == "full" else "loopback"
            self._write_envelope = (*cap.write_roots, cap.workspace, self.run_dir)
        else:
            network = "host"
        parent, child = socket.socketpair()
        self._log = (self._directory / "supervisor.log").open("xb", buffering=0)
        owner_read_fd = owner_write_fd = None
        try:
            owner_read_fd, owner_write_fd = _owner_pipe()
            self._owner_write_fd = owner_write_fd
            _OWNER_PIPE_WRITES.add(owner_write_fd)
            command = [sys.executable, "-I", str(Path(__file__).with_name("kernel_exec_supervisor.py")),
                       str(self._directory), self.backend, network, str(owner_read_fd)]
            if bwrap_executable is not None:
                # bwrap closes unlisted descriptors during setup. --sync-fd keeps this
                # owner channel through its monitor; --as-pid-1 passes it to the command.
                wrapper = [bwrap_executable, "--unshare-all", "--die-with-parent", "--new-session",
                           "--as-pid-1", "--sync-fd", str(owner_read_fd),
                           "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
                           "--bind", str(self.run_dir), str(self.run_dir)]
                cgroup = _current_cgroup()
                try:
                    pids_delegated = (cgroup is not None
                                      and "pids" in (cgroup / "cgroup.subtree_control").read_text().split())
                except OSError:
                    pids_delegated = False
                if pids_delegated and os.access(cgroup, os.W_OK):
                    # Only the trusted supervisor can write this delegated subtree.
                    # The nested command's mount envelope does not include it.
                    wrapper += ["--bind", str(cgroup), "/sys/fs/cgroup"]
                if network == "full":
                    wrapper += ["--share-net"]
                for root in sorted(set(self._write_envelope), key=lambda p: (len(p.parts), str(p))):
                    wrapper += ["--bind", str(root), str(root)]
                command = [*wrapper, "--", *command]
            self._process = subprocess.Popen(command, stdin=child, stdout=subprocess.DEVNULL,
                                             stderr=self._log, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                                             close_fds=True, start_new_session=True,
                                             pass_fds=(owner_read_fd,))
            count_work("subprocess_launches")
            self._process_role = "launcher (bwrap)" if bwrap_executable is not None else "supervisor"
            capture_launch_identity(self._process, session_leader=True)
            if getattr(cap, "purpose", None) == "probe":
                # Diagnostics may reap a killed launcher before close(). Retain its
                # stamped family now; never reconstruct authority from a dead PID.
                table = ProcessTable()
                table.require_complete = True
                self._probe_family = Descendants(
                    self._process.pid, table, recorded_launch_identity(self._process))
        except BaseException as error:  # noqa: BLE001 - release every owner fd on launch failure
            parent.close()
            self._log.close()
            self._close_owner_write_end()
            if isinstance(error, OSError):
                raise ExecSessionError(f"cannot launch execution supervisor: {error}") from error
            raise
        finally:
            child.close()
            if owner_read_fd is not None:
                os.close(owner_read_fd)
        parent.settimeout(rpc_timeout_seconds())
        self._control = parent

    def _close_owner_write_end(self) -> None:
        descriptor = self._owner_write_fd
        self._owner_write_fd = None
        if descriptor is None:
            return
        _OWNER_PIPE_WRITES.discard(descriptor)
        os.close(descriptor)

    def _rpc(self, request: dict) -> dict:
        with self._lock:
            if self._closed or self._control is None:
                raise ExecSessionError("execution session is not open")
            family = getattr(self, "_probe_family", None)
            if family is not None:
                try:
                    family.update(family.table.refresh_members(family.members))
                except (OSError, RuntimeError, ValueError) as error:
                    raise ExecSessionError("cannot observe probe launch unit: " + str(error)) from error
            self._next_rid += 1
            payload = json.dumps({**request, "rid": self._next_rid}, separators=(",", ":")).encode() + b"\n"
            if len(payload) > 1 << 20:
                raise ValueError("execution control request exceeds 1 MiB")
            gettimeout = getattr(self._control, "gettimeout", None)
            window = gettimeout() if gettimeout is not None else None
            progress = NoProgressWindow(self._process)
            try:
                self._control.sendall(payload)
                while True:
                    if b"\n" not in self._receive:
                        part = self._recv_with_progress(window, progress)
                        if not part:
                            raise self._supervisor_error(
                                f"execution supervisor exited; inspect {self._directory / 'supervisor.log'}",
                                lost=True)
                        self._receive.extend(part)
                        if len(self._receive) > 6 << 20:
                            raise ExecSessionError("execution supervisor response exceeds bound")
                    if b"\n" not in self._receive:
                        continue
                    line, _, rest = self._receive.partition(b"\n")
                    self._receive = bytearray(rest)
                    value = json.loads(line)
                    if value.get("rid") != self._next_rid:
                        continue
                    if "error" in value:
                        raise ExecSessionError(value["error"])
                    return value
            except OSError as error:
                raise self._supervisor_error(
                    f"execution supervisor communication failed: {error}",
                    lost=error.errno in {errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED}) from error

    def _rpc_timeout_error(self, window: float | None) -> ExecSessionError:
        load, cpus = _host_load()
        emit_timeout("exec_session", what="supervisor rpc",
                     why="execution supervisor did not answer",
                     deadline_s=window, cause_key="rpc_timeout")
        seconds = "an unbounded wait" if window is None else f"{window:g} s"
        return self._supervisor_error(
            f"execution supervisor did not answer within {seconds} "
            f"(host load {load:g} on {cpus} CPUs); retry when the machine is less busy "
            "or raise STATEFRAME_EXEC_RPC_SECONDS")

    def _recv_with_progress(self, window: float | None, progress: NoProgressWindow) -> bytes:
        """Receive control bytes; give up only on a lost supervisor or a no-progress window.

        A slow supervisor on a starved host still burns CPU or changes its launch unit; it
        is never declared dead on elapsed time. Without an observable supervisor PID the
        wait falls back to one fixed window of silence, and that fallback is journaled.
        """
        settimeout = getattr(self._control, "settimeout", None)
        if window is None or settimeout is None:
            try:
                return self._control.recv(65536)
            except socket.timeout as error:
                raise self._rpc_timeout_error(window) from error
        if not progress.observable:
            emit_timeout("exec_session", what="supervisor rpc",
                         why="supervisor pid unknown; fixed rpc window",
                         deadline_s=window, level="INFO", cause_key="rpc_timeout_unobserved")
        slice_seconds = max(0.01, min(window, CLOSE_SAMPLE_SECONDS))
        started = time.monotonic()
        try:
            while True:
                settimeout(slice_seconds)
                try:
                    part = self._control.recv(65536)
                except socket.timeout:
                    part = None
                if part is not None:
                    return part
                if progress.observable:
                    # A launcher can exit while its supervisor still owns the peer.
                    # Only a socket EOF can establish that the peer has closed.
                    progress.observe()
                    if not progress.stalled(window):
                        continue
                elif time.monotonic() - started < window:
                    continue
                raise self._rpc_timeout_error(window)
        finally:
            settimeout(window)

    def _spawn(self, argv, cap, *, cwd=None, stdin=None, mounts=None,
               armable_wall_s=None) -> JobHandle:
        if isinstance(argv, (str, bytes)):
            raise TypeError("argv must be a sequence, not shell text")
        with self._lock:
            self._start(self._initial_capability or cap)
            self._start(cap)
            value = self._rpc({"op": "start", "argv": list(argv), "cap": cap.as_dict(),
                               "cwd": str(cwd) if cwd is not None else None,
                               "stdin": base64.b64encode(stdin).decode() if stdin is not None else None,
                               **({"mounts": mounts} if mounts is not None else {}),
                               **({"armable_wall_s": armable_wall_s}
                                  if armable_wall_s is not None else {})})
            identity = value.get("identity")
            if identity is not None and getattr(cap, "purpose", None) in {"mutation", "mutation_broker"}:
                launcher = getattr(self, "_process", None)
                identity = (_host_mutation_identity(identity, launcher=launcher)
                            if launcher is not None else _host_mutation_identity(identity))
            handle = JobHandle(value["id"], self, value.get("memory_limit_mechanism"),
                               value.get("cgroup_leaf_pattern"), identity)
            self._handles.append(handle)
            return handle

    def spawn(self, argv, cap, *, cwd=None) -> JobHandle:
        if container_active(): raise ExecSessionError("CONTAINER_UNSUPPORTED:persistent-jobs")
        if cap.workspace_writable:
            raise ValueError("background jobs require read-only workspace")
        if sum(handle.poll() is None for handle in self._handles) >= 4:
            raise ExecSessionError("at most four running background jobs")
        return self._spawn(argv, cap, cwd=cwd)

    def run(self, argv: Sequence[str], cap: ExecCapability, *, stdin: bytes | None = None,
            cwd: Path | None = None) -> ExecResult:
        handle = self._spawn(argv, cap, cwd=cwd, stdin=stdin)
        return self._collect(handle, cap)

    def _collect(self, handle: JobHandle, cap: ExecCapability, *, on_first_byte=None,
                 on_timeout=None) -> ExecResult:
        head = bytearray()
        tail = bytearray()
        half = cap.limits.output_bytes // 2
        total_received = 0
        lost = 0
        saw_output = False
        saw_timeout = False
        saw_terminal_failure = False
        try:
            while True:
                status = handle._status(True)
                saw_terminal_failure = bool(
                    saw_terminal_failure or status.get("probe_retry_forbidden", False)
                    or status.get("exit_code") not in (None, 0)
                    or status.get("output_total_bytes", 0) > cap.limits.output_bytes)
                if status["timed_out"] and not saw_timeout:
                    saw_timeout = True
                    if on_timeout is not None:
                        on_timeout(status.get("timeout_at"))
                chunk = base64.b64decode(status["output"])
                if chunk and not saw_output:
                    saw_output = True
                    if on_first_byte is not None:
                        on_first_byte()
                lost += status["lost_bytes"]
                total_received += len(chunk)
                need = max(0, half - len(head))
                head.extend(chunk[:need])
                tail.extend(chunk[need:])
                if len(tail) > cap.limits.output_bytes - half:
                    del tail[:len(tail) - (cap.limits.output_bytes - half)]
                if status["finished"]:
                    return ExecResult(status["exit_code"], status["timed_out"], bytes(head + tail),
                                      bool(lost or total_received > cap.limits.output_bytes),
                                      status["output_total_bytes"], status["wall_seconds"],
                                      _cleanup(status["cleanup"]),
                                      status.get("memory_limit_mechanism"),
                                      getattr(handle, "cgroup_leaf_pattern", None))
                time.sleep(0.01)
        except BaseException as error:
            if isinstance(error, ExecSessionError):
                # A lost channel cannot erase limits already observed for this job.
                error.probe_retry_forbidden = bool(error.probe_retry_forbidden or saw_timeout
                                                   or saw_terminal_failure or lost
                                                   or total_received > cap.limits.output_bytes)
            try:
                handle.stop(0.1)
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    def stop_all(self, grace_seconds: float = 2.0) -> CleanupReport:
        _grace(grace_seconds)
        if self._process is None:
            return CleanupReport(True, 0, (), "")
        self._rpc({"op": "stop_all", "grace": grace_seconds})
        deadline = time.monotonic() + grace_seconds + 4
        # Probe cleanup bounds stagnant supervisor samples, including while the
        # caller is closing. Each status RPC still has a transport timeout.
        probe = getattr(self, "_probe_family", None) is not None
        while probe or time.monotonic() < deadline:
            statuses = self._rpc({"op": "all"})["jobs"].values()
            if all(status["finished"] for status in statuses):
                reports = [_cleanup(status["cleanup"]) for status in statuses]
                return CleanupReport(all(r.ok for r in reports), sum(r.killed for r in reports),
                                     tuple(sorted({p for r in reports for p in r.survivors})),
                                     "; ".join(r.detail for r in reports if r.detail))
            time.sleep(0.02)
        emit_timeout("exec_session", what="session cleanup", why="cleanup deadline exceeded",
                     deadline_s=grace_seconds + 4, cause_key="cleanup_deadline")
        return CleanupReport(False, 0, (), "session cleanup deadline exceeded")

    def close(self) -> None:
        if self._closed:
            return
        errors: list[BaseException] = []

        def attempt(action) -> bool:
            try:
                action()
                return True
            except BaseException as error:
                errors.append(error)
                return False

        stop_error: BaseException | None = None
        if (self._control is not None and not getattr(self, "_close_control_done", False)
                and not getattr(self, "_close_stop_done", False)):
            try:
                report = self.stop_all()
                if report.ok:
                    self._close_stop_done = True
                else:
                    stop_error = ExecSessionError(f"execution cleanup failed: {report.detail}")
            except BaseException as error:
                stop_error = error
        if stop_error is not None:
            self._close_force_kill = True
        if (self._process is not None and self._control is not None
                and not getattr(self, "_close_control_done", False)
                and not getattr(self, "_close_rpc_done", False) and stop_error is None):
            if attempt(lambda: self._rpc({"op": "close", "grace": 0})):
                self._close_rpc_done = True
        attempt(self._close_owner_write_end)
        released = True
        if (self._process is not None and self._control is not None
                and not getattr(self, "_close_control_done", False)
                and not getattr(self, "_close_force_kill", False)
                and getattr(self, "_close_stop_done", False)):
            # Control-socket EOF is the supervisor's evidence that its cleanup finished.
            released = self._await_control_eof()
        if self._control is not None and not getattr(self, "_close_control_done", False):
            if attempt(self._control.close):
                self._close_control_done = True
        if self._process is not None and not getattr(self, "_close_process_reaped", False):
            try:
                verified = (not getattr(self, "_close_force_kill", False)
                            and getattr(self, "_close_stop_done", False))
                # Every path first lets the supervisor exit on its own: with the control
                # socket closed it stops its jobs and exits. It is killed only when its launch
                # unit shows no progress; an elapsed-time kill SIGKILLed healthy sandboxes
                # on a loaded host (exit 137). A retry after a kill only re-verifies the unit.
                exited = getattr(self, "_close_unit_killed", False)
                stall = None
                if not exited:
                    stall = _await_supervisor_progress(self._process)
                    exited = stall is None
                    if stall is not None:
                        samples, (ticks, members, _zombies) = stall
                        logger.warning(
                            "[stateframe] execution supervisor %s made no progress for %d "
                            "samples (cpu ticks %d, members %d); killing launch unit",
                            getattr(self._process, "pid", "?"), samples, ticks, len(members))
                if verified and exited:
                    self._close_process_reaped = True
                    self._containment_verified = True
                else:
                    # A refused or lost control reply cannot attest to descendants, and a
                    # supervisor that did not exit is unresponsive: verify the whole launch
                    # unit before allowing artifact removal.
                    self._close_force_kill = True
                    survivors = kill_launch_unit(
                        self._process, deadline_seconds=5,
                        **({"family": self._probe_family}
                           if getattr(self, "_probe_family", None) is not None else {}),
                        launch_identity=recorded_launch_identity(self._process),
                        reason=("session_close_unattested" if exited
                                else "session_close_deadline"))
                    self._close_unit_killed = True
                    self._close_process_reaped = not survivors
                    self._containment_verified = survivors == ()
                    if not survivors:
                        self._close_stop_done = True
                    if survivors or not exited:
                        # Killing a live supervisor is always reported; without survivors a
                        # later close finds it reaped and can finish removing artifacts.
                        state = ("closed its control socket but did not exit" if released
                                 else "stopped answering and did not exit")
                        detail = f"; survivors {', '.join(map(str, survivors))}" if survivors else ""
                        stalled = (f" and made no progress for "
                                   f"{stall[0] * CLOSE_SAMPLE_SECONDS:g} s"
                                   if stall is not None else "")
                        raise ExecSessionError(
                            f"execution supervisor did not terminate after cleanup: it {state}"
                            + stalled + detail)
            except BaseException as error:
                errors.append(error)
        if self._process is not None and not getattr(self, "_close_pidfd_done", False):
            finalizer = getattr(self._process, "_stateframe_pidfd_finalizer", None)
            if finalizer is not None:
                if attempt(finalizer):
                    self._close_pidfd_done = True
                    identity = recorded_launch_identity(self._process)
                    if identity is not None and identity.pidfd is not None:
                        self._process._stateframe_launch_identity = replace(identity, pidfd=None)
        if self._log is not None and not self._log.closed:
            attempt(self._log.close)
        family = getattr(self, "_probe_family", None)
        if self.containment_verified and family is not None:
            if family.private_pid_namespace_pin is not None:
                attempt(family.private_pid_namespace_pin.close)
        if errors:
            if stop_error is not None:
                # Lead with the failure that made cleanup unverified, as callers did
                # before close became retryable; keep the verification failure too.
                raise ExecSessionError(
                    f"{stop_error}; cleanup verification failed: "
                    f"{type(errors[0]).__name__}: {errors[0]}") from errors[0]
            raise errors[0]
        self._closed = True

    def _await_control_eof(self) -> bool:
        """Wait, load-scaled, for the supervisor to close its control socket.

        EOF is positive evidence that the supervisor finished its cleanup and is exiting.
        """
        if self._control is None:
            return True
        window = rpc_timeout_seconds()
        progress = NoProgressWindow(self._process)
        started = time.monotonic()
        while True:
            if self._process.poll() is not None:
                return True
            if progress.observable:
                progress.observe()
                if progress.stalled(window):
                    return False
            elif time.monotonic() - started >= window:
                return False
            try:
                self._control.settimeout(CLOSE_SAMPLE_SECONDS)
                if not self._control.recv(65536):
                    return True
                progress.note_progress()
            except socket.timeout:
                continue
            except OSError:
                return True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
