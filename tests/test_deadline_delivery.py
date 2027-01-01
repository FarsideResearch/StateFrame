"""Delivery after the watchdog stops a stalled engine early, and the run deadline that bounds it.

The watchdog stops the engine at the run deadline, as before. Only an engine that is stalled at
its own wall is stopped there instead (engine_watchdog), so the host keeps the finalize reserve to
deliver. That delivery runs under the run alarm, which stays armed for the run deadline. Its host
check ends at the delivery deadline (the run deadline minus a record margin), and is recorded as
not started, cut at the deadline after N s, or passed/failed, never as "not run" once it ran.
"""
from __future__ import annotations

import base64
import json
import signal
import sys
import time
from types import SimpleNamespace

import pytest
from _journal import delivery_events

from stateframe import best_checkpoint, outcomes, runner
from stateframe.endpoint import Endpoint

BUDGETS = [1, 5, 30, 60, 600, 1199, 1200, 1201, 1800, 2400, 5400, 86400]
STALL_STOP = {"cause": "no_work", "fired_after_s": 1.0, "before_run_deadline_s": 30.0,
              "idle_s": 600.0, "stall_window_s": 600.0}


@pytest.mark.parametrize("remaining", BUDGETS)
def test_the_watchdog_kill_stays_at_the_run_deadline(remaining):
    now = 1000.0
    engine_deadline, kill_at = runner._engine_wall(now, float(remaining), now + remaining)
    assert kill_at == pytest.approx(now + remaining)
    assert engine_deadline == pytest.approx(now + remaining - min(120.0, 0.1 * remaining))


@pytest.fixture
def stopped_run(tmp_path, monkeypatch):
    """A run whose engine the watchdog stopped (124) after capturing an edit, with a host check."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "value.py").write_text("VALUE = 'starter'\n")
    options = runner.RunOptions(
        repo=repo, task="Update value.py.", run_dir=tmp_path / "run",
        endpoint=Endpoint.from_args("http://127.0.0.1:8080/v1", "scripted", None),
        target="value.py", edit_paths=["value.py"], runner_kind="generic", test_cmd="python -c pass",
        check_source="none", protect_tests="all", keep_checkpoints=True, keep_run_env=True,
        no_project_hooks=True,
    )
    options._test_python = sys.executable
    run, work, spec = runner.prepare(options, printer=lambda _line: None)
    spec["best_checkpoint"] = "off"
    monkeypatch.setattr(best_checkpoint, "select_delivery",
                        lambda captures, exit_reason: ("0001.json", "latest_collecting"), raising=False)
    state = SimpleNamespace(stop=dict(STALL_STOP), checks=[], after=None)

    def drive(*_args):
        folder = run / "worker" / "candidates"
        folder.mkdir(parents=True, exist_ok=True)
        for index, value in enumerate(("starter", "selected")):
            encoded = base64.b64encode(f"VALUE = {value!r}\n".encode()).decode()
            (folder / f"{index:04d}.json").write_text(json.dumps({"files_base64": {"value.py": encoded}}))
        options._engine_stop = state.stop
        return 124

    def run_test_cmd(command, copy, **kwargs):
        state.checks.append({"deadline": kwargs.get("deadline"), "itimer": signal.getitimer(signal.ITIMER_REAL)[0],
                             "at": time.monotonic()})
        if len(state.checks) == 1:  # the check before the engine starts
            return {"command": command, "exit_code": 0, "passed": True, "tail": "ok", "execution_stop": None}
        return state.after(command, kwargs.get("deadline"))

    monkeypatch.setattr(runner, "drive", drive)
    monkeypatch.setattr(runner, "run_test_cmd", run_test_cmd)

    def execute():
        return runner._execute(options, 0.0, lambda _line: None, run, work, spec)

    return options, run, state, execute


def _passing(command, _deadline):
    return {"command": command, "exit_code": 0, "passed": True, "tail": "1 passed", "execution_stop": None}


def test_a_stalled_stop_checks_by_the_delivery_deadline_and_keeps_the_alarm(stopped_run):
    options, run, state, execute = stopped_run
    options.timeout_s = 60.0
    options._deadline = time.monotonic() + 60.0
    state.after = _passing
    with runner._wall_deadline(options):
        summary = execute()
    _, check = state.checks
    assert check["deadline"] == pytest.approx(options._deadline - runner.DELIVERY_RECORD_MARGIN_S)
    assert check["itimer"] > 0  # the run alarm stays armed while the host delivers
    assert summary["check_outcome"] == "pass"
    assert summary["engine_stop"] == STALL_STOP
    receipt, = delivery_events(run)
    assert receipt["exit_reason"] == "deadline"


def test_a_check_cut_at_the_delivery_deadline_is_recorded_as_cut(stopped_run):
    """The check's helper was killed at the deadline (an error, no result): recorded as cut."""
    options, run, state, execute = stopped_run
    options._deadline = time.monotonic() + runner.DELIVERY_RECORD_MARGIN_S + 3.0

    def cut(_command, deadline):
        time.sleep(max(0.0, deadline - time.monotonic()) + 0.05)
        raise runner.RunError("outer check containment unverified: helper did not acknowledge cleanup")

    state.after = cut
    summary = execute()
    after = summary["tests_after"]
    assert after["execution_complete"] is False and after["termination_reason"] == "user_deadline"
    assert after["cut_at_deadline_after_s"] >= 0.3
    assert after["passed"] is False and after["exit_code"] is None
    assert summary["check_outcome"] == "incomplete"
    text = (run / "tests-after.txt").read_text()
    assert text.startswith("check cut at the delivery deadline (10 s before the run deadline) after ")
    assert "not run" not in text
    assert not summary.get("applied_in_place")


def test_a_check_stopped_by_its_own_deadline_is_recorded_as_cut(stopped_run):
    options, run, state, execute = stopped_run
    options._deadline = time.monotonic() + 60.0

    def stopped(command, _deadline):
        return {"command": command, "exit_code": None, "passed": False, "tail": "partial output",
                "execution_stop": None, "execution_complete": False, "termination_reason": "user_deadline"}

    state.after = stopped
    summary = execute()
    assert summary["check_outcome"] == "incomplete"
    assert summary["tests_after"]["cut_at_deadline_after_s"] >= 0
    text = (run / "tests-after.txt").read_text()
    assert text.startswith("check cut at the delivery deadline (10 s before the run deadline) after ") and text.endswith("partial output")


def test_a_check_error_before_the_delivery_deadline_still_ends_the_run(stopped_run):
    options, _, state, execute = stopped_run
    options._deadline = time.monotonic() + 60.0

    def broken(_command, _deadline):
        raise runner.RunError("outer check refused: broken helper")

    state.after = broken
    with pytest.raises(runner.RunError, match="broken helper"):
        execute()


def test_the_run_alarm_inside_the_check_is_never_recorded_as_a_cut(stopped_run):
    options, _, state, execute = stopped_run
    options._deadline = time.monotonic() + runner.DELIVERY_RECORD_MARGIN_S + 3.0

    def alarm(_command, deadline):
        time.sleep(max(0.0, deadline - time.monotonic()) + 0.05)
        raise runner.RunDeadlineExceeded("run deadline exhausted")

    state.after = alarm
    with pytest.raises(runner.RunDeadlineExceeded):
        execute()


def test_a_final_check_that_hangs_is_stopped_by_the_run_limit(stopped_run):
    """Only the summary and storage work are outside the limit, not the check before them."""
    options, run, state, execute = stopped_run
    options.timeout_s = 60.0
    options._deadline = time.monotonic() + 60.0

    def hang(_command, _deadline):
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0 and not options._run_limit_ended
        options._deadline = time.monotonic() + 0.3  # the limit arrives while the check hangs
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        time.sleep(30)
        pytest.fail("the run limit did not stop the check")

    state.after = hang
    with pytest.raises(runner.RunDeadlineExceeded), runner._wall_deadline(options):
        execute()
    assert time.monotonic() - options._deadline < 20
    assert not (run / "summary.json").exists()


def test_the_run_limit_ends_with_the_summary_and_not_before(stopped_run, monkeypatch):
    options, run, state, execute = stopped_run
    options.timeout_s = 60.0
    options._deadline = time.monotonic() + 60.0
    state.after = _passing
    armed = []
    real = runner._write_json_atomic

    def write(path, *args, **kwargs):
        if path == run / "summary.json":
            armed.append(signal.getitimer(signal.ITIMER_REAL)[0] > 0)
        return real(path, *args, **kwargs)

    def past_the_limit(*_args, **_kwargs):
        options._deadline = time.monotonic() - 5
        return {"checkpoints": None, "env": None}

    monkeypatch.setattr(runner, "_write_json_atomic", write)
    monkeypatch.setattr(runner, "finish_run_storage", past_the_limit)
    with runner._wall_deadline(options):
        summary = execute()
    assert armed == [False]
    assert summary["check_outcome"] == "pass"


@pytest.mark.parametrize("left", [60.0, 0.0])
def test_a_second_attempt_runs_under_the_run_limit_again(stopped_run, left):
    """A resume replays the run after a refused checkpoint, also when that attempt wrote a full summary."""
    options, run, state, execute = stopped_run
    options.timeout_s = 60.0
    options._deadline = time.monotonic() + 60.0
    state.after = _passing
    if left:
        with runner._wall_deadline(options):
            execute()
            assert options._run_limit_ended and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
            execute()
        assert len(state.checks) == 4
        assert 0 < state.checks[3]["itimer"] <= 60
        return
    with pytest.raises(runner.RunDeadlineExceeded), runner._wall_deadline(options):
        execute()
        options._deadline = time.monotonic() - 1  # nothing is left for the second attempt
        execute()
    assert len(state.checks) == 2


def test_no_check_starts_without_time_before_the_delivery_deadline(stopped_run):
    options, run, state, execute = stopped_run
    options._deadline = time.monotonic() + runner.DELIVERY_RECORD_MARGIN_S - 2
    state.after = _passing
    summary = execute()
    assert len(state.checks) == 1  # only the check before the engine started
    after = summary["tests_after"]
    assert after["not_started"] is True and after["exit_code"] is None
    assert summary["check_outcome"] == "not_run"
    assert (run / "tests-after.txt").read_text().startswith("check not started: ")


def test_no_check_runs_after_a_kill_at_the_run_deadline(stopped_run):
    """A kill at the run deadline is delivered as before: no host check runs."""
    options, _, state, execute = stopped_run
    options._deadline = time.monotonic() + 60.0
    state.stop = {"cause": "deadline", "fired_after_s": 1.0, "before_run_deadline_s": 0.0,
                  "run_budget_s": 1.0}
    state.after = _passing
    summary = execute()
    assert len(state.checks) == 1
    assert summary["check_outcome"] == "not_run"
    assert summary["engine_stop"]["cause"] == "deadline"


def test_check_records_reach_the_summary():
    cut = runner._check_cut(None, "python -m pytest", 12.34, "a" * 64)
    summary = runner._check_summary(cut)
    assert summary["cut_at_deadline_after_s"] == 12.3
    assert summary["execution_complete"] is False and summary["termination_reason"] == "user_deadline"
    projected = outcomes.project({"candidate_sha256": "a" * 64, "tests_after": summary,
                                  "child_exit_code": 124, "engine_terminal": None})
    assert projected["check_outcome"] == "incomplete"
    started = runner._check_summary(runner._check_not_started("python -m pytest", 3.0))
    assert started["not_started"] is True
    assert "cut_at_deadline_after_s" not in started


class _Hooks:
    def __init__(self, timeouts):
        self.timeouts = timeouts

    def for_event(self, event):
        assert event == "session_end"
        return tuple(SimpleNamespace(timeout=value) for value in self.timeouts)


@pytest.mark.parametrize(("stop", "timeouts", "left", "skipped"), [
    (STALL_STOP, [30, 30], 30.0, True),       # 80 s needed, 20 s left before the delivery deadline
    (STALL_STOP, [5], 60.0, False),           # 15 s needed, 50 s left
    (STALL_STOP, [], 15.0, False),            # no session_end hooks
    (None, [300], 15.0, False),               # the engine ended on its own: unchanged
    ({"cause": "deadline"}, [300], 15.0, False),
])
def test_session_end_hooks_are_skipped_only_when_they_could_outlast_an_early_stop(
        tmp_path, monkeypatch, stop, timeouts, left, skipped):
    from stateframe import hook_host

    monkeypatch.setattr(hook_host, "hooks_from_spec", lambda _spec: (_Hooks(timeouts), []))
    options = runner.RunOptions(repo=tmp_path, task="t", endpoint=None, timeout_s=100.0)
    options._deadline = time.monotonic() + left
    options._engine_stop = stop
    result = runner._session_end_skip(options, {})
    assert (result is not None) is skipped
    if skipped:
        assert result["needed_s"] == sum(value + 10 for value in timeouts)
        assert result["left_s"] <= left - runner.DELIVERY_RECORD_MARGIN_S


def test_the_engine_stop_is_reset_for_every_attempt(tmp_path, monkeypatch):
    options = runner.RunOptions(repo=tmp_path, task="t", endpoint=None, timeout_s=1.0)
    options._engine_stop = dict(STALL_STOP)
    options._deadline = time.monotonic() - 1
    with pytest.raises(runner.RunDeadlineExceeded):
        runner.drive(tmp_path, options)
    assert options._engine_stop is None
    assert runner._stopped_stalled(options) is False
