"""The engine watchdog stops a working engine only at the run deadline, a stalled one at its wall.

Stalled means a full window without any work evidence: no output line, no change in the run
directory, no engine CPU above the waiting level, and no descendant (transport child, check, shell
command) that is new, used CPU or moved bytes. Provider liveness probes are not work.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

from stateframe import engine_watchdog as ew


class FakeProc:
    """A scripted /proc: {pid: (start, ppid, cpu)} tables, io counters and probe pids."""

    def __init__(self):
        self.rows = {100: (1, 1, 0), 101: (2, 100, 0)}
        self.io_rows = {101: (10, 10)}
        self.probes = set()
        self.readable = True

    def table(self):
        return dict(self.rows) if self.readable else None

    def io(self, pid):
        return self.io_rows.get(pid)

    def is_probe(self, pid):
        return pid in self.probes


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def monitor(tmp_path):
    clock, proc = Clock(), FakeProc()
    return ew.StallMonitor(100, tmp_path, clock=clock, proc=proc), clock, proc


def _run(monitor, clock, seconds, step=ew.SAMPLE_SECONDS, change=None):
    for _ in range(int(seconds / step)):
        clock.now += step
        if change is not None:
            change()
        monitor.observe()


def test_a_silent_engine_and_transport_child_are_stalled_after_the_window(monitor):
    monitor, clock, _ = monitor
    _run(monitor, clock, 600 + 2 * ew.SAMPLE_SECONDS)
    assert monitor.stalled(600.0)
    assert monitor.idle_seconds() >= 600.0


@pytest.mark.parametrize("kind", ["child_cpu", "child_io", "new_process", "engine_busy", "run_file",
                                  "output_line"])
def test_any_work_evidence_restarts_the_idle_clock(monitor, tmp_path, kind):
    monitor, clock, proc = monitor
    _run(monitor, clock, 500)
    assert monitor.idle_seconds() >= 490

    def work():
        if kind == "child_cpu":
            start, ppid, cpu = proc.rows[101]
            proc.rows[101] = (start, ppid, cpu + 1)
        elif kind == "child_io":
            read, written = proc.io_rows[101]
            proc.io_rows[101] = (read + 1, written)  # a reply byte arrived
        elif kind == "new_process":
            proc.rows[200 + int(clock.now)] = (int(clock.now), 101, 0)
        elif kind == "engine_busy":
            start, ppid, cpu = proc.rows[100]
            proc.rows[100] = (start, ppid, cpu + int(ew._clock_ticks() * ew.SAMPLE_SECONDS))
        elif kind == "run_file":
            with open(tmp_path / "sends.jsonl", "a") as stream:
                stream.write("{}\n")
        else:
            monitor.note_activity()

    _run(monitor, clock, 200, change=work)
    assert monitor.idle_seconds() <= ew.SAMPLE_SECONDS
    assert not monitor.stalled(600.0)


def test_the_waiting_engine_cpu_is_not_work(monitor):
    monitor, clock, proc = monitor

    def poll():
        start, ppid, cpu = proc.rows[100]
        proc.rows[100] = (start, ppid, cpu + 1)  # 1 tick per 5 s: polling while it waits

    _run(monitor, clock, 620, change=poll)
    assert monitor.stalled(600.0)


def test_provider_liveness_probes_are_not_work(monitor):
    monitor, clock, proc = monitor
    proc.probes.add(300)

    def probe():
        proc.rows[300] = (int(clock.now), 101, int(clock.now))  # a fresh, busy probe every sample

    _run(monitor, clock, 620, change=probe)
    assert monitor.stalled(600.0)


def test_unreadable_or_late_samples_never_count_as_inactivity(monitor):
    monitor, clock, proc = monitor
    proc.readable = False
    _run(monitor, clock, 1200)
    assert monitor.idle_seconds() == 0.0
    proc.readable = True
    _run(monitor, clock, 300)
    _run(monitor, clock, 2 * ew.MAX_SAMPLE_GAP_SECONDS, step=2 * ew.MAX_SAMPLE_GAP_SECONDS)  # one late sample
    assert monitor.idle_seconds() == 0.0


def test_the_idle_stretch_never_starts_before_the_last_output_line(monitor):
    monitor, clock, _ = monitor
    _run(monitor, clock, 100)
    clock.now += 1
    monitor.note_activity()
    clock.now += 1
    monitor.observe()
    assert monitor.idle_seconds() == pytest.approx(1.0)


def _watch(monkeypatch, monitor, *, stall_in, deadline_in, window):
    monkeypatch.setattr(ew, "SAMPLE_SECONDS", 0.02)
    monkeypatch.setattr(ew, "MAX_SAMPLE_GAP_SECONDS", 0.5)
    kills = []
    start = time.monotonic()
    watchdog = ew.EngineWatchdog(monitor, stall_point=start + stall_in, deadline=start + deadline_in,
                                 window=window, on_kill=lambda cause, idle, in_flight: kills.append(
                                     (cause, idle, time.monotonic() - start, in_flight)))
    return watchdog, kills


def test_a_stalled_engine_is_stopped_at_its_wall_not_before(monkeypatch, tmp_path):
    monitor = ew.StallMonitor(100, tmp_path, proc=FakeProc())
    watchdog, kills = _watch(monkeypatch, monitor, stall_in=0.6, deadline_in=5.0, window=0.3)
    watchdog.start()
    watchdog.join(10)
    (cause, idle, at, in_flight), = kills
    assert cause == "no_work" and idle >= 0.3
    assert 0.6 <= at < 1.5
    assert in_flight == {"main": 0, "auxiliary": 0, "call_kinds": []}


def test_a_working_engine_runs_to_the_deadline(monkeypatch, tmp_path):
    """The engine keeps working through its wall (done gate, finalize): stopped only at the deadline."""
    monitor = ew.StallMonitor(100, tmp_path, proc=FakeProc())
    watchdog, kills = _watch(monkeypatch, monitor, stall_in=0.3, deadline_in=1.2, window=0.3)
    stop = threading.Event()

    def work():
        while not stop.is_set():
            monitor.note_activity()
            time.sleep(0.05)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    watchdog.start()
    watchdog.join(10)
    stop.set()
    (cause, _, at, withheld), = kills
    assert cause == "deadline" and at >= 1.2 and withheld is None


def test_a_cancelled_watchdog_never_kills(monkeypatch, tmp_path):
    monitor = ew.StallMonitor(100, tmp_path, proc=FakeProc())
    watchdog, kills = _watch(monkeypatch, monitor, stall_in=0.2, deadline_in=0.5, window=0.1)
    watchdog.start()
    watchdog.cancel()
    watchdog.join(10)
    time.sleep(0.6)
    assert kills == []


def test_without_a_monitor_only_the_deadline_kills(monkeypatch):
    watchdog, kills = _watch(monkeypatch, None, stall_in=0.0, deadline_in=0.3, window=0.0)
    watchdog.start()
    watchdog.join(10)
    assert [kill[0] for kill in kills] == ["deadline"]


def _start_row(run_dir, request_id, *, auxiliary, call_kind):
    from stateframe import cache_metrics
    cache_metrics.append_send_event(run_dir, {"event": "start", "id": request_id, "send": 4,
                                              "auxiliary": auxiliary, "call_kind": call_kind})


def test_a_main_request_in_flight_is_stopped_and_named(monkeypatch, tmp_path):
    """A main-loop reply after the wall is discarded, so the early stop applies and says so."""
    _start_row(tmp_path, "7:1", auxiliary=False, call_kind="framefit5_primary")
    monitor = ew.StallMonitor(100, tmp_path, proc=FakeProc())
    watchdog, kills = _watch(monkeypatch, monitor, stall_in=0.6, deadline_in=5.0, window=0.3)
    watchdog.start()
    watchdog.join(10)
    (cause, _, at, in_flight), = kills
    assert cause == "no_work" and at < 1.5
    assert in_flight == {"main": 1, "auxiliary": 0, "call_kinds": ["framefit5_primary"]}


@pytest.mark.parametrize("auxiliary", [True, None])
def test_an_auxiliary_request_in_flight_withholds_the_early_stop(monkeypatch, tmp_path, auxiliary):
    """A side-call reply could still be used after the wall: run to the deadline, as before."""
    _start_row(tmp_path, "7:1", auxiliary=auxiliary, call_kind="decide2_answer")
    monitor = ew.StallMonitor(100, tmp_path, proc=FakeProc())
    watchdog, kills = _watch(monkeypatch, monitor, stall_in=0.3, deadline_in=1.0, window=0.2)
    watchdog.start()
    watchdog.join(10)
    (cause, _, at, withheld), = kills
    assert cause == "deadline" and at >= 1.0
    assert withheld == {"main": 0, "auxiliary": 1, "call_kinds": ["decide2_answer"]}


def test_ended_requests_are_not_in_flight(tmp_path):
    from stateframe import cache_metrics
    _start_row(tmp_path, "7:1", auxiliary=True, call_kind="decide2_answer")
    cache_metrics.append_send_event(tmp_path, {"event": "end", "id": "7:1", "recorded": True,
                                               "outcome": "response"})
    assert ew.requests_in_flight(tmp_path) == {"main": 0, "auxiliary": 0, "call_kinds": []}


def test_engine_writes_are_work(monitor):
    monitor, clock, proc = monitor
    proc.io_rows[100] = (0, 0)

    def write():
        read, written = proc.io_rows[100]
        proc.io_rows[100] = (read, written + 1)

    _run(monitor, clock, 620, change=write)
    assert monitor.idle_seconds() <= ew.SAMPLE_SECONDS


def test_engine_reads_are_not_work(monitor):
    """The waiting engine reads /proc and pipes all the time; only its writes count."""
    monitor, clock, proc = monitor
    proc.io_rows[100] = (0, 0)

    def read():
        old, written = proc.io_rows[100]
        proc.io_rows[100] = (old + 4096, written)

    _run(monitor, clock, 620, change=read)
    assert monitor.stalled(600.0)


def test_the_shipped_stall_window_is_ten_minutes():
    """Healthy engines wait up to 343 s without a byte and checks are stopped after 300 s
    without progress; the shipped window must stay well beyond both."""
    assert ew.STALL_WINDOW_S == 600.0
    watchdog = ew.EngineWatchdog(None, stall_point=0.0, deadline=1.0, on_kill=lambda *_: None)
    assert watchdog.window == 600.0


@pytest.mark.parametrize(("idle", "stopped"), [(590.0, False), (610.0, True)])
def test_the_shipped_window_with_an_injected_clock(tmp_path, idle, stopped):
    """Just under the default window an idle engine keeps running; just over it is stopped."""
    clock, kills = Clock(), []
    monitor = ew.StallMonitor(100, tmp_path, clock=clock, proc=FakeProc())
    watchdog = ew.EngineWatchdog(monitor, stall_point=0.0, deadline=10_000.0, clock=clock,
                                 on_kill=lambda cause, idle_s, _flight: kills.append(cause))
    monitor.observe()
    while clock.now < idle:
        clock.now += ew.SAMPLE_SECONDS
        monitor.observe()
    assert monitor.stalled(watchdog.window) is stopped
    assert (monitor.idle_seconds() >= ew.STALL_WINDOW_S) is stopped


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_real_processes(tmp_path):
    """A sleeping process tree is idle; a busy descendant is work."""
    # Both processes end on their own: the engine when its stdin closes, its child when the
    # engine (the only writer of the child's stdin) exits.
    code = ("import subprocess, sys\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'],"
            " stdin=subprocess.PIPE)\n"
            "print(child.pid, flush=True)\nsys.stdin.read()\n")
    engine = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        child = int(engine.stdout.readline())
        monitor = ew.StallMonitor(engine.pid, tmp_path)
        time.sleep(0.3)  # let interpreter start-up finish
        assert monitor.observe() is None
        time.sleep(0.5)
        assert monitor.observe() is None and monitor.idle_seconds() > 0
        spin = "import time\nend = time.monotonic() + 1.5\nwhile time.monotonic() < end: pass\n"
        busy = subprocess.Popen([sys.executable, "-c", spin])
        try:
            assert busy.pid not in monitor._descendants(monitor._proc.table())
            time.sleep(0.3)
            assert monitor.observe() is None  # not a descendant: not the engine's work
        finally:
            busy.wait(timeout=30)
        assert child in monitor._descendants(monitor._proc.table())
    finally:
        engine.stdin.close()
        engine.wait(timeout=30)
