"""Decide whether a running engine is stalled, from the evidence of its own work.

The watchdog stops the engine at the run deadline. It stops it earlier, at the stall point (the
engine's own wall), only when the engine is stalled there, so the host keeps time to deliver. A
working engine (finalizing, running its done gate, receiving reply bytes, running a check) is never
stopped early: it keeps running to the run deadline, exactly as before.

Work evidence, any of which restarts the idle clock:
- a line on the engine's output (noted by the caller as it reads them);
- a change in the run directory (a new or grown record, request, checkpoint or journal file);
- the engine process using at least ENGINE_BUSY_SHARE of a CPU between two samples (waiting on a
  reply costs far less: a few polls every second), or writing anything (its write counter, so
  work on files in any subtree counts, not only the watched run-directory entries);
- a process below the engine (a provider transport child, a check, a shell command) that is new,
  used CPU, or moved bytes through read or write calls. A transport child reading reply bytes is
  work; one blocked on a silent socket is not. Provider liveness probe children are not work: a
  live provider answers them even when the request itself is dead.

A sample that cannot be read (no /proc, a vanished engine) or comes late is never counted as
inactivity: the observed stretch restarts. So an engine is judged stalled only after a full window
of observed inactivity, and where /proc is unavailable it is only ever stopped at the deadline.

Known limit: any descendant counts, including a background process the model started through the
shell, so a live background process keeps a stalled engine running to the deadline (as before).

Provider requests in flight at the stall point (send-starts.jsonl rows without an end row): a
main-loop reply that arrives after the engine wall is discarded (every tool call is refused past
the wall), so the early stop still applies and the stop record says a request was in flight. An
auxiliary request (decision, check-authoring or validator side call) has no wall check on its
reply and may still be consumed by a tool call already running, such as the done gate, so while
one is in flight the early stop is withheld and the engine runs to the deadline as before.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .cache_metrics import unrecorded_requests

ENGINE_BUSY_SHARE = 0.10
SAMPLE_SECONDS = 5.0
# A sample later than this after the previous one does not count as observed inactivity.
MAX_SAMPLE_GAP_SECONDS = 3 * SAMPLE_SECONDS
# Inactivity that marks a stall. A healthy engine can wait minutes without a byte: a non-streamed
# reply arrives only when it is complete (healthy check-authoring waits were 328-343 s), and an
# engine check is stopped only after 300 s without progress (outer_checks.CHECK_TIMEOUT). The
# window is well beyond both, so only an engine that has done nothing for ten minutes is stalled.
STALL_WINDOW_S = 600.0
PROBE_CHILD_ARG = b"--probe-child"
# Run subdirectories whose own entries change when the engine records a request or a checkpoint.
WATCHED_SUBDIRS = ("wire", "requests", "checkpoints", "worker", "testmaker-tape")
WATCHED_FILES = ("checkpoints/events.jsonl",)


def requests_in_flight(run_dir: Path) -> dict[str, object]:
    """Provider requests started and not ended, split by whether a late reply could be used."""
    try:
        rows = [row for row in unrecorded_requests(run_dir) if row["state"] == "in_flight"]
    except OSError:
        rows = []
    main = [row for row in rows if row.get("auxiliary") is False]
    other = [row for row in rows if row.get("auxiliary") is not False]  # auxiliary or unknown
    return {"main": len(main), "auxiliary": len(other),
            "call_kinds": sorted({str(row.get("call_kind")) for row in rows})}


def _clock_ticks() -> int:
    try:
        return int(os.sysconf("SC_CLK_TCK"))
    except (AttributeError, OSError, ValueError):
        return 100


class ProcReader:
    """Process readings from /proc; None (unknown) wherever they cannot be read."""

    def __init__(self, root: Path = Path("/proc")) -> None:
        self.root = root

    def table(self) -> dict[int, tuple[int, int, int]] | None:
        """{pid: (start_ticks, ppid, cpu_ticks)} for every readable process."""
        try:
            names = os.listdir(self.root)
        except OSError:
            return None
        rows: dict[int, tuple[int, int, int]] = {}
        for name in names:
            if not name.isdigit():
                continue
            try:
                data = (self.root / name / "stat").read_bytes()
            except OSError:
                continue
            # The command name may hold spaces or parentheses: fields start after the last ")".
            _, separator, rest = data.rpartition(b")")
            fields = rest.split()
            if not separator or len(fields) < 20:
                continue
            try:
                rows[int(name)] = (int(fields[19]), int(fields[1]), int(fields[11]) + int(fields[12]))
            except ValueError:
                continue
        return rows or None

    def io(self, pid: int) -> tuple[int, int] | None:
        try:
            values = {}
            for line in (self.root / str(pid) / "io").read_bytes().splitlines():
                key, _, value = line.partition(b":")
                values[key] = value
            return int(values[b"rchar"]), int(values[b"wchar"])
        except (OSError, KeyError, ValueError):
            return None

    def is_probe(self, pid: int) -> bool:
        try:
            return PROBE_CHILD_ARG in (self.root / str(pid) / "cmdline").read_bytes().split(b"\0")
        except OSError:
            return False


class StallMonitor:
    """Idle clock of an engine process, its descendants and its run directory.

    observe() runs on the watchdog thread; note_activity() may be called from any thread.
    """

    def __init__(self, pid: int, run_dir: Path, *, clock: Callable[[], float] = time.monotonic,
                 proc: ProcReader | None = None) -> None:
        self.pid = pid
        self.run_dir = Path(run_dir)
        self._clock = clock
        self._proc = proc or ProcReader()
        self._ticks = _clock_ticks()
        self._lock = threading.Lock()
        self._previous: dict[tuple[int, int], tuple[int, tuple[int, int] | None]] | None = None
        self._previous_at: float | None = None
        self._files: dict[str, tuple[int, int]] | None = None
        self._idle_since: float | None = None
        self._last_activity_at = float("-inf")
        self.last_evidence: str | None = None

    def note_activity(self, evidence: str = "engine output") -> None:
        with self._lock:
            self._idle_since = None
            self._last_activity_at = self._clock()
            self.last_evidence = evidence

    def _file_state(self) -> dict[str, tuple[int, int]]:
        state: dict[str, tuple[int, int]] = {}
        paths = [self.run_dir, *(self.run_dir / name for name in WATCHED_SUBDIRS),
                 *(self.run_dir / name for name in WATCHED_FILES)]
        try:
            paths.extend(entry for entry in self.run_dir.iterdir())
        except OSError:
            pass
        for path in paths:
            try:
                info = path.lstat()
            except OSError:
                continue
            state[str(path)] = (info.st_size, info.st_mtime_ns)
        return state

    def _descendants(self, table: dict[int, tuple[int, int, int]]) -> set[int]:
        children: dict[int, list[int]] = {}
        for pid, (_, ppid, _) in table.items():
            children.setdefault(ppid, []).append(pid)
        found: set[int] = set()
        stack = [self.pid]
        while stack:
            pid = stack.pop()
            if pid in found or pid not in table:
                continue
            found.add(pid)
            stack.extend(children.get(pid, ()))
        return found

    def observe(self) -> str | None:
        """Take one sample; return the work evidence found, or None."""
        now = self._clock()
        files = self._file_state()
        evidence = "run directory changed" if self._files is not None and files != self._files else None
        self._files = files
        table = self._proc.table()
        if table is None or self.pid not in table:
            self._previous = self._previous_at = None
            self._mark(evidence, observed=False, since=now)
            return evidence
        current: dict[tuple[int, int], tuple[int, tuple[int, int] | None]] = {}
        for pid in self._descendants(table):
            if pid != self.pid and self._proc.is_probe(pid):
                continue
            start, _, cpu = table[pid]
            io = self._proc.io(pid)
            if pid == self.pid and io is not None:
                io = (0, io[1])  # the engine's reads include its own polling; writes are work
            current[(pid, start)] = (cpu, io)
        previous, previous_at = self._previous, self._previous_at
        self._previous, self._previous_at = current, now
        observed = (previous is not None and previous_at is not None
                    and 0 <= now - previous_at <= MAX_SAMPLE_GAP_SECONDS)
        if observed and evidence is None:
            assert previous is not None and previous_at is not None
            for key, (cpu, io) in current.items():
                if key not in previous:
                    evidence = "new process"
                    break
                old_cpu, old_io = previous[key]
                if key[0] == self.pid:
                    if cpu - old_cpu >= ENGINE_BUSY_SHARE * self._ticks * (now - previous_at):
                        evidence = "engine busy"
                        break
                    if io is not None and old_io is not None and io != old_io:
                        evidence = "engine wrote"
                        break
                elif cpu != old_cpu or (io is not None and io != old_io):
                    evidence = "child working"
                    break
        self._mark(evidence, observed=observed, since=previous_at if previous_at is not None else now)
        return evidence

    def _mark(self, evidence: str | None, *, observed: bool, since: float) -> None:
        with self._lock:
            if evidence is not None:
                self._idle_since = None
                self.last_evidence = evidence
            elif not observed:
                self._idle_since = None  # unknown or late: neither inactivity nor progress
            elif self._idle_since is None:
                # The stretch starts at the previous sample, never before the last noted output.
                self._idle_since = max(since, self._last_activity_at)

    def idle_seconds(self) -> float:
        with self._lock:
            return 0.0 if self._idle_since is None else max(0.0, self._clock() - self._idle_since)

    def stalled(self, window: float) -> bool:
        return self.idle_seconds() >= window


class EngineWatchdog:
    """Stop the engine at the deadline, or from the stall point on once it is stalled.

    on_kill(cause, idle_seconds, in_flight) runs at most once, on the watchdog thread; cause is
    "no_work" (stopped early) or "deadline". in_flight is requests_in_flight() at the early stop,
    or at the deadline the in-flight state that withheld an early stop (else None). Without a
    monitor only the deadline kill exists.
    """

    def __init__(self, monitor: StallMonitor | None, *, stall_point: float, deadline: float,
                 on_kill: Callable[[str, float, dict[str, object] | None], None],
                 window: float | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.monitor = monitor
        self.stall_point = stall_point
        self.deadline = deadline
        self.window = STALL_WINDOW_S if window is None else window
        self._on_kill = on_kill
        self._clock = clock
        self.withheld: dict[str, object] | None = None
        self._cancelled = threading.Event()
        self._thread = threading.Thread(target=self._run, name="engine-watchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        self._cancelled.set()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def _sleep_until(self, moment: float) -> bool:
        """False when cancelled first."""
        return not self._cancelled.wait(max(0.0, moment - self._clock()))

    def _run(self) -> None:
        if self.monitor is not None and self.stall_point < self.deadline:
            # Watch for one window (plus two samples) before the stall point, so a stall that is
            # already a full window old there is recognized at once.
            if not self._sleep_until(self.stall_point - self.window - 2 * SAMPLE_SECONDS):
                return
            while self._clock() < self.deadline:
                self.monitor.observe()
                if self._clock() >= self.stall_point and self.monitor.stalled(self.window):
                    in_flight = requests_in_flight(self.monitor.run_dir)
                    if not in_flight["auxiliary"]:
                        if not self._cancelled.is_set():
                            self._on_kill("no_work", self.monitor.idle_seconds(), in_flight)
                        return
                    self.withheld = in_flight  # a late auxiliary reply could still be used
                if not self._sleep_until(min(self._clock() + SAMPLE_SECONDS, self.deadline)):
                    return
        if self._sleep_until(self.deadline):
            self._on_kill("deadline", 0.0, self.withheld)
