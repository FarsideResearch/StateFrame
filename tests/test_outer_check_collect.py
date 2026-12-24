"""Collection keeps launch identity available through normal cleanup."""

import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from _timeouts import scaled
import kernel_exec_tracker as tracker
import kernel_execution_policy as policy


def test_collect_cleans_normal_process_before_reaping(tmp_path, monkeypatch):
    (tmp_path / "check.py").write_text("print('check-value=0')\n", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "check.py"], cwd=tmp_path, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    assert tracker.capture_launch_identity(process, session_leader=True) is not None
    observed = []

    def sweep(child, identity, sent_signal):
        observed.append((child is process, identity.pid, sent_signal,
                         tracker.child_exited_unreaped(child), child.returncode))
        return True

    monkeypatch.setattr(policy, "signal_launch_group", sweep)

    stdout, stderr, timed_out, truncated, cleaned = policy._collect(
        process, None, time.monotonic() + scaled(5), 4096,
    )

    assert (stdout, stderr, timed_out, truncated, cleaned, process.returncode) == (
        "check-value=0\n", "", False, False, True, 0,
    )
    assert observed == [(True, process.pid, policy.signal.SIGKILL, True, None)]


def test_collect_accepts_empty_group_after_real_signal_attempt(tmp_path):
    (tmp_path / "check.py").write_text("print('check-value=0')\n", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "check.py"], cwd=tmp_path, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    assert tracker.capture_launch_identity(process, session_leader=True) is not None

    stdout, stderr, timed_out, truncated, cleaned = policy._collect(
        process, None, time.monotonic() + scaled(5), 4096,
    )

    assert (stdout, stderr, timed_out, truncated, cleaned, process.returncode) == (
        "check-value=0\n", "", False, False, True, 0,
    )


@pytest.mark.parametrize("signalled", [False, True])
def test_collect_refuses_unverified_normal_sweep(tmp_path, monkeypatch, signalled):
    (tmp_path / "check.py").write_text("print('check-value=0')\n", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "check.py"], cwd=tmp_path, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    assert tracker.capture_launch_identity(process, session_leader=True) is not None
    monkeypatch.setattr(policy, "signal_launch_group", lambda *_args: signalled)
    monkeypatch.setattr(policy, "ProcessTable", lambda: SimpleNamespace(
        snapshot=lambda: {process.pid + 1: SimpleNamespace(pgid=process.pid, zombie=False)}))

    try:
        with pytest.raises(tracker.ContainmentUnverified,
                           match="cannot sweep completed check process group"):
            policy._collect(process, None, time.monotonic() + scaled(5), 4096)
        assert process.returncode is None
    finally:
        process.wait(timeout=scaled(2))


def _finished_check(tmp_path):
    (tmp_path / "check.py").write_text("print('check-value=0')\n", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "check.py"], cwd=tmp_path, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    assert tracker.capture_launch_identity(process, session_leader=True) is not None
    until = time.monotonic() + scaled(20)
    while not tracker.child_exited_unreaped(process) and time.monotonic() < until:
        time.sleep(.02)
    return process


def _slow_table(process, seconds):
    """A killed member of the check's group that stays visible for a while, as on a busy machine."""
    started = time.monotonic()
    member = SimpleNamespace(pgid=process.pid, zombie=False)
    return lambda: SimpleNamespace(
        snapshot=lambda: {1: member} if time.monotonic() - started < seconds else {})


def test_collect_keeps_the_result_when_a_killed_process_goes_away_late(tmp_path, monkeypatch):
    process = _finished_check(tmp_path)
    monkeypatch.setattr(policy, "ProcessTable", _slow_table(process, 5))

    stdout, _stderr, timed_out, _truncated, cleaned = policy._collect(process, None, None, 4096)

    assert (stdout, timed_out, cleaned, process.returncode) == ("check-value=0\n", False, True, 0)


def test_collect_refuses_and_names_a_process_that_never_goes_away(tmp_path, monkeypatch):
    process = _finished_check(tmp_path)
    monkeypatch.setattr(policy, "ProcessTable", _slow_table(process, 10_000))
    monkeypatch.setattr(policy, "FINISHED_CLEANUP_SECONDS", 1.0)
    try:
        with pytest.raises(tracker.ContainmentUnverified, match=r"still running: \S.* \(pid 1\)"):
            policy._collect(process, None, None, 4096)
    finally:
        process.wait(timeout=scaled(2))


def test_a_stop_ends_the_wait_at_once(tmp_path, monkeypatch):
    # A test run started in the background inherits an ignored SIGINT, and Python then never raises for it.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    process = _finished_check(tmp_path)
    monkeypatch.setattr(policy, "ProcessTable", _slow_table(process, 10_000))
    main = threading.main_thread().ident
    timer = threading.Timer(1.5, lambda: signal.pthread_kill(main, signal.SIGINT))
    started = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            policy._collect(process, None, None, 4096)
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)
        process.wait(timeout=scaled(2))
    assert time.monotonic() - started < scaled(5)


def test_a_time_limit_keeps_the_short_wait(tmp_path, monkeypatch):
    process = _finished_check(tmp_path)
    monkeypatch.setattr(policy, "ProcessTable", _slow_table(process, 10_000))
    started = time.monotonic()
    try:
        with pytest.raises(tracker.ContainmentUnverified):
            policy._collect(process, None, time.monotonic() + 0.5, 4096)
    finally:
        process.wait(timeout=scaled(2))
    assert time.monotonic() - started < scaled(10)


@pytest.mark.parametrize("deadline,expected", ((None, tracker.FINISHED_CLEANUP_SECONDS), (scaled(30), 2.0)))
def test_a_check_that_ended_with_open_pipes_gets_the_long_wait(tmp_path, monkeypatch, deadline, expected):
    """A leftover child holds the output open, which is the usual shape on a busy machine."""
    process = subprocess.Popen(
        [sys.executable, "-c", "import subprocess, sys; print('value', flush=True); "
         "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])"],
        cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    assert tracker.capture_launch_identity(process, session_leader=True) is not None
    waits = []
    kill = policy.kill_launch_unit

    def recorded(child, family=None, seconds=2.0, **options):
        waits.append(seconds)
        return kill(child, family, seconds, **options)

    monkeypatch.setattr(policy, "kill_launch_unit", recorded)
    result = policy._collect(process, None, None if deadline is None else time.monotonic() + deadline, 4096,
                             check_watchdog=policy.CheckWatchdogConfig(scaled(60)))
    assert result[0] == "value\n" and result[4] is True and process.returncode == 0
    assert waits == [expected]
