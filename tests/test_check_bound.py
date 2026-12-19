"""The per-process CPU, tree CPU and engine-deadline bound on checks that execute model-written code."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

import kernel_check_bound as bound
import kernel_check_watchdog as watchdog
import kernel_execution_policy as policy


@pytest.fixture(autouse=True)
def fresh_ledger(monkeypatch):
    bound.LEDGER.clear()
    bound.use_outer_limits(False)
    monkeypatch.delenv(bound.DEADLINE_ENV, raising=False)
    monkeypatch.delenv("STATEFRAME_PUBLIC_CHECK_CPU_SECONDS", raising=False)
    yield
    bound.LEDGER.clear()
    bound.use_outer_limits(False)
    bound.install_run_log(None)


def _bound(cpu=60.0, *, deadline=None, basis="history", prior=None, started=0.0, prior_wall=None):
    return bound.CheckBound(key="k", label="tests/test_x.py", cpu_seconds=cpu, basis=basis,
                            prior_cpu_seconds=prior, deadline_monotonic=deadline,
                            started_monotonic=started, prior_wall_seconds=prior_wall)


def _drive(check_bound, cpu_per_second, seconds, *, processes=1, peak_hint=None):
    """Feed a watchdog snapshots of `processes` members, each gaining cpu_per_second.

    Returns (time it stopped or None, watchdog). The members are not live pids, so the
    watchdog's accumulated deltas are the tree reading and `peak_hint` stands in for the
    supervisor's per-process reading.
    """
    watch = watchdog.CheckWatchdog(watchdog.CheckWatchdogConfig(300, bound=check_bound))
    identities = [(999_999_001 + index, (12345 + index, 0)) for index in range(processes)]
    ticks = 0.0
    for step in range(int(seconds * 2) + 1):
        now = step / 2
        snapshot = watchdog.ProgressSnapshot({identity: int(ticks) for identity in identities})
        hint = peak_hint(now) if callable(peak_hint) else None
        if watch.observe(now, snapshot, process_cpu_peak=hint):
            return now, watch
        ticks += cpu_per_second * bound.TICKS_PER_SECOND / 2
    return None, watch


# ---------------------------------------------------------------- the rule

def test_first_execution_of_a_check_gets_the_first_limit_per_process():
    rule = bound.derive_bound("a", "tests", now=10.0, environ={})
    assert (rule.cpu_seconds, rule.basis, rule.prior_cpu_seconds) == (300.0, "first", None)
    assert bound.FIRST_CPU_SECONDS == 300.0
    assert rule.tree_cpu_seconds == 8 * 300.0
    assert rule.deadline_monotonic is None


def test_history_is_twenty_times_the_same_checks_longest_process_with_a_60_s_floor():
    bound.LEDGER.record_completed("a", 0.4, 0.6)
    rule = bound.derive_bound("a", "t", now=0, environ={})
    assert (rule.cpu_seconds, rule.basis) == (60.0, "history")
    bound.LEDGER.record_completed("a", 5.0, 5.5)
    bound.LEDGER.record_completed("a", 2.0, 9.0)
    rule = bound.derive_bound("a", "t", now=0, environ={})
    assert rule.cpu_seconds == 20 * 5.0 and rule.tree_cpu_seconds == 8 * 100.0
    assert (rule.prior_cpu_seconds, rule.prior_wall_seconds) == (5.0, 9.0)


def test_a_limit_is_never_derived_from_another_checks_history():
    bound.LEDGER.record_completed("pinning-collection", 0.45, 0.5)
    bound.LEDGER.record_completed("other", 7.0, 8.0)
    rule = bound.derive_bound("new", "t", now=0, environ={})
    assert (rule.cpu_seconds, rule.basis, rule.prior_cpu_seconds) == (300.0, "first", None)


def test_explicit_profile_value_selects_the_per_process_limit():
    bound.LEDGER.record_completed("a", 50.0, 50.0)
    rule = bound.derive_bound("a", "t", now=0, environ={}, profile_cpu_seconds=42.0)
    assert (rule.cpu_seconds, rule.basis, rule.tree_cpu_seconds) == (42.0, "profile", 336.0)
    assert bound.derive_bound("a", "t", now=0, environ={}, profile_cpu_seconds=0).basis == "history"


def test_outer_checks_get_3600_s_per_process_unless_a_value_is_selected():
    bound.LEDGER.record_completed("a", 0.1, 0.1)
    bound.use_outer_limits()
    rule = bound.derive_bound("a", "t", now=0, environ={})
    assert (rule.cpu_seconds, rule.basis) == (3600.0, "outer")
    assert bound.derive_bound("a", "t", now=0, environ={}, profile_cpu_seconds=9.0).basis == "profile"


def test_engine_deadline_comes_from_the_attempt_deadline():
    rule = bound.derive_bound("a", "t", now=0, environ={bound.DEADLINE_ENV: "1234.5"})
    assert rule.deadline_monotonic == 1234.5
    for bad in ("nan", "inf", "soon"):
        assert bound.derive_bound("a", "t", now=0, environ={bound.DEADLINE_ENV: bad}).deadline_monotonic is None


def test_numbers_hold_a_wide_margin_over_the_recorded_runs():
    # The slowest of 2415 recorded executions took 0.93 s; the same check grew at most 5.5x.
    assert bound.FLOOR_CPU_SECONDS >= 60 * 0.93
    assert bound.MULTIPLIER > 10 >= 5.5
    assert bound.FIRST_CPU_SECONDS > bound.FLOOR_CPU_SECONDS
    assert bound.TREE_FACTOR == 8.0 and bound.OUTER_CPU_SECONDS == 3600.0


# ---------------------------------------------------------------- the watchdog applies it

def test_busy_process_is_stopped_at_its_per_process_limit_although_it_makes_progress():
    stopped, watch = _drive(_bound(5.0), cpu_per_second=1.0, seconds=60, peak_hint=lambda now: now)
    assert stopped is not None and 5.0 <= stopped <= 6.0
    assert watch.stop_cause == bound.CAUSE and watch.bound_trigger == "process"
    payload = watch.stop_payload(cleanup_ok=True, cause=watch.stop_cause)
    assert watchdog.validate_execution_stop(payload) == payload
    assert payload["resource"] == "cpu_seconds" and payload["mechanism"] == bound.MECHANISM_CPU
    assert payload["requested"] == payload["bound"]["limit_cpu_seconds"] == 5.0
    assert payload["observed"] == payload["bound"]["process_cpu_seconds"] >= 5.0


def test_honest_parallel_suite_far_above_the_limit_in_tree_cpu_is_not_cut():
    # Six workers at 1 CPU-s/s for 10 s: 60 s of tree CPU against a 12 s per-process limit.
    stopped, watch = _drive(_bound(12.0), cpu_per_second=1.0, seconds=10, processes=6,
                            peak_hint=lambda now: now)
    assert stopped is None and watch.stop_cause is None
    assert watch.bound_cpu_seconds >= 5 * 12.0 > 12.0 > watch.bound_process_cpu_seconds


def test_fork_storm_meets_the_tree_backstop_at_eight_times_the_limit():
    stopped, watch = _drive(_bound(2.0), cpu_per_second=1.0, seconds=30, processes=10,
                            peak_hint=lambda now: min(now, 1.5))
    assert stopped is not None and watch.bound_trigger == "tree"
    payload = watch.stop_payload(cleanup_ok=True, cause=watch.stop_cause)
    assert payload["requested"] == payload["bound"]["tree_limit_cpu_seconds"] == 16.0
    assert payload["observed"] == payload["bound"]["cpu_seconds"] >= 16.0
    assert "across all its processes" in watchdog.incomplete_label(payload)


def test_deadline_is_the_reason_when_cpu_and_deadline_are_both_over():
    stopped, watch = _drive(_bound(1.0, deadline=3.0), cpu_per_second=1.0, seconds=30,
                            peak_hint=lambda now: 0.0 if now < 3.0 else 50.0)
    assert stopped == 3.0 and watch.bound_trigger == "deadline"
    assert watch.bound_process_cpu_seconds >= 1.0
    payload = watch.stop_payload(cleanup_ok=True, cause=watch.stop_cause)
    assert payload["mechanism"] == bound.MECHANISM_DEADLINE


def test_a_check_ten_times_slower_than_before_but_honest_is_not_stopped():
    bound.LEDGER.record_completed("k", 4.0, 4.2)
    rule = bound.derive_bound("k", "t", now=0, environ={})
    stopped, watch = _drive(rule, cpu_per_second=1.0, seconds=40.5, peak_hint=lambda now: now)
    assert stopped is None and watch.stop_cause is None
    assert watch.bound_process_cpu_seconds == pytest.approx(40.5, abs=0.6)


def test_check_near_the_engine_deadline_stops_there_even_when_idle_on_cpu():
    stopped, watch = _drive(_bound(600.0, deadline=3.0), cpu_per_second=0.0, seconds=30)
    assert stopped == 3.0 and watch.bound_trigger == "deadline"
    payload = watch.stop_payload(cleanup_ok=True, cause=watch.stop_cause)
    assert payload["mechanism"] == bound.MECHANISM_DEADLINE and payload["resource"] is None
    text = watchdog.incomplete_label(payload)
    assert "must stop to deliver" in text and text.startswith("did not complete:")


def test_check_started_after_the_engine_deadline_stops_at_its_first_sample():
    stopped, watch = _drive(_bound(600.0, deadline=-1.0), cpu_per_second=2.0, seconds=10)
    assert stopped == 0.0 and watch.bound_trigger == "deadline"


def test_without_a_bound_cpu_progress_still_renews_as_before():
    watch = watchdog.CheckWatchdog(watchdog.CheckWatchdogConfig(2))
    identity = (999_999_002, (1, 0))
    for step in range(400):
        assert not watch.observe(step / 2, watchdog.ProgressSnapshot({identity: step * 50}))
    assert watch.stop_cause is None


def test_idle_check_with_a_bound_still_meets_the_zero_progress_watchdog():
    watch = watchdog.CheckWatchdog(watchdog.CheckWatchdogConfig(2, bound=_bound(600.0)))
    identity = (999_999_003, (1, 0))
    for step in range(40):
        if watch.observe(step / 2, watchdog.ProgressSnapshot({identity: 7})):
            break
    assert watch.stop_cause == "no_progress"


# ---------------------------------------------------------------- measurement

def test_tree_meter_never_counts_a_single_racy_reading(monkeypatch):
    meter = bound.CheckCpuMeter()
    readings = iter([1.0, 50.0, 1.2, 1.3, 1.4])
    monkeypatch.setattr(bound, "member_cpu_seconds", lambda identities: (next(readings), {}))
    assert meter.take_reading(())[0] == 0.0
    assert meter.take_reading(())[0] == 1.0   # min(50, 1.0): the spike alone is not counted
    assert meter.take_reading(())[0] == 1.2   # min(1.2, 50)
    assert meter.take_reading(())[0] == 1.2   # min(1.3, 1.2): one sample behind, never ahead
    assert meter.take_reading(())[0] == 1.3


def test_member_readings_skip_a_reused_pid_and_split_own_from_reaped_time():
    child = subprocess.run([sys.executable, "-c",
                            "import time\nt=time.process_time()\nwhile time.process_time()-t<0.4: pass"])
    assert child.returncode == 0
    me = os.getpid()
    with open(f"/proc/{me}/stat") as handle:
        start = int(handle.read().rsplit(")", 1)[1].split()[19])
    times = os.times()
    tree, own = bound.member_cpu_seconds([(me, (start, 0))])
    children = times.children_user + times.children_system
    assert children >= 0.3
    assert tree is not None and tree >= times.user + times.system + children - 0.05
    assert own[(me, start)] == pytest.approx(times.user + times.system, abs=0.05)
    assert own[(me, start)] < tree - 0.25  # reaped children are tree CPU, never one process's
    assert bound.member_cpu_seconds([(me, (start + 1, 0))]) == (None, {})


def test_cgroup_total_is_read_and_short_runs_never_record_zero(tmp_path):
    (tmp_path / "cpu.stat").write_text("usage_usec 400000\nuser_usec 1\n")
    meter = bound.CheckCpuMeter(str(tmp_path))
    assert meter.completed() == (0.4, 0.4)            # never sampled: the exact total
    tree, peak = meter.take_reading((), 0.0)
    assert (tree, peak) == (0.4, 0.0)
    (tmp_path / "cpu.stat").write_text("usage_usec 1000000\n")
    peak, tree = meter.completed(process_peak_hint=0.3)
    assert tree == 1.0 and peak == pytest.approx(0.9)  # 0.3 seen + 0.6 unsampled, capped at the total


def test_without_a_cgroup_the_supervisor_reading_is_the_history():
    meter = bound.CheckCpuMeter()
    assert meter.completed(process_peak_hint=0.31) == (0.31, 0.31)
    assert meter.completed(process_peak_hint=float("nan")) == (0.0, 0.0)


# ---------------------------------------------------------------- identity

def test_check_identity_ignores_temp_names_root_and_random_ids(tmp_path):
    one, two = tmp_path / "ws-1", tmp_path / "ws-2"
    one.mkdir()
    two.mkdir()
    def command(root, token):
        return [sys.executable, "-c", f"_execution_id = 'check-execution:{token}'\nreport = '.test-tmp/r-{token * 2}'",
                "pytest", "-q", "--", "tests/test_a.py", str(root / "x")]
    first = bound.check_key(command(one, "dab2b9a04e1200f463dd"), one)
    second = bound.check_key(command(two, "2de5466c4e5656e94c24"), two)
    assert first == second
    other = bound.check_key([*command(one, "dab2b9a04e1200f463dd")[:-2], "tests/test_b.py", str(one / "x")], one)
    assert other != first


def test_check_identity_masks_per_run_temp_directories_without_hex_names(tmp_path):
    base = tempfile.gettempdir()
    first = bound.check_key(["python", "-m", "pytest", f"--basetemp={base}/run-alpha/x"], tmp_path)
    second = bound.check_key(["python", "-m", "pytest", f"--basetemp={base}/run-beta/x"], tmp_path)
    assert first == second
    assert first != bound.check_key(["python", "-m", "pytest", "--basetemp=/srv/run-alpha/x"], tmp_path)


def test_check_identity_reads_selectors_from_an_argument_file(tmp_path):
    settings = tmp_path / "selection.json"
    settings.write_text('[["--", "tests/test_a.py"], null]')
    first = bound.check_key(["python", "-c", "run", str(settings)], tmp_path)
    settings.write_text('[["--", "tests/test_b.py"], null]')
    assert bound.check_key(["python", "-c", "run", str(settings)], tmp_path) != first


def test_editing_a_relative_selector_file_keeps_the_same_check(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text("def test_a(): pass\n")
    command = ["python", "-m", "pytest", "tests/test_a.py"]
    first = bound.check_key(command, tmp_path)
    (tmp_path / "tests/test_a.py").write_text("def test_a(): assert 1\n")
    assert bound.check_key(command, tmp_path) == first


def test_check_identity_includes_the_environment(tmp_path):
    command = ["python", "-m", "pytest"]
    assert (bound.check_key(command, tmp_path, {"PYTEST_ADDOPTS": "-x"})
            != bound.check_key(command, tmp_path, {}))


def test_label_never_shows_an_engine_path(tmp_path):
    scratch = str(tmp_path / ".test-tmp" / "selection.json")
    assert bound.check_label([sys.executable, "-c", "run()", scratch], tmp_path) == "the check"
    assert bound.check_label(["python", "-m", "pytest", str(tmp_path / "tests/test_a.py")],
                             tmp_path) == "tests/test_a.py"
    assert bound.check_label(["python", "-m", "pytest", "tests/test_a.py::test_one"],
                             tmp_path) == "tests/test_a.py::test_one"


def test_tree_digest_tracks_every_write_and_skips_engine_scratch(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/a.py").write_text("x = 1\n")
    first = bound.tree_digest(tmp_path)
    (tmp_path / ".test-tmp").mkdir()
    (tmp_path / ".test-tmp/.stateframe-pytest-0123456789abcdef").write_text("report")
    (tmp_path / "pkg/__pycache__").mkdir()
    (tmp_path / "pkg/__pycache__/a.pyc").write_bytes(b"\0")
    assert bound.tree_digest(tmp_path) == first
    before = (tmp_path / "pkg/a.py").stat()
    time.sleep(0.01)
    (tmp_path / "pkg/a.py").write_text("x = 2\n")   # same size, same inode, new content
    assert bound.tree_digest(tmp_path) != first
    # Modification time forged back to its old value: the change time, which no process can set, still moved.
    os.utime(tmp_path / "pkg/a.py", ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (tmp_path / "pkg/a.py").stat().st_mtime_ns == before.st_mtime_ns
    assert bound.tree_digest(tmp_path) != first


def test_workspace_too_large_to_digest_keeps_no_record(tmp_path, monkeypatch):
    for index in range(3):
        (tmp_path / f"f{index}.py").write_text("x\n")
    monkeypatch.setattr(bound, "_MAX_TREE_ENTRIES", 2)
    assert bound.tree_digest(tmp_path) is None


def test_ledger_is_bounded_and_a_completion_clears_a_stop_memo():
    for index in range(bound._MAX_COSTS + 10):
        bound.LEDGER.record_completed(f"k{index}", 1.0, 1.0)
    assert len(bound.LEDGER.costs) == bound._MAX_COSTS
    memo = bound.StopMemo("tree", {}, -9, "", "", None)
    bound.LEDGER.record_stop("k1", memo)
    assert bound.LEDGER.stop_for("k1") is memo
    bound.LEDGER.record_completed("k1", 1.0, 1.0)
    assert bound.LEDGER.stop_for("k1") is None
    bound.LEDGER.record_completed("bad", float("nan"), 1.0)
    assert bound.LEDGER.longest("bad") is None


# ---------------------------------------------------------------- what the model is told

def _stop(trigger="process", basis="history", prior=0.4, prior_wall=0.62, **changes):
    watch = watchdog.CheckWatchdog(watchdog.CheckWatchdogConfig(
        300, bound=_bound(60.0, basis=basis, prior=prior, prior_wall=prior_wall)))
    watch.bound_trigger, watch.bound_stopped_at = trigger, 61.0
    watch.bound_cpu_seconds, watch.bound_process_cpu_seconds = 64.0, 60.3
    payload = watch.stop_payload(cleanup_ok=True, cause=bound.CAUSE, output=changes.pop("output", ""))
    payload["bound"].update(changes)
    return payload


def test_model_text_says_one_process_its_limit_and_why():
    text = watchdog.incomplete_label(_stop(remembered=True), selector="tests/test_sample.py")
    assert text.splitlines()[0] == (
        "did not complete: tests/test_sample.py was stopped by the engine after 60 s of CPU in one "
        "process (61 s elapsed), its per-process CPU limit of 60 s (20 times the CPU of the busiest "
        "process in this check's longest earlier completed run (0.4 s), at least 60 s). "
        "The check has no pass or fail result: this is not a test failure.")
    assert ("Earlier completed runs of the same check in this run used at most 0.4 s of CPU in one "
            "process (0.6 s elapsed).") in text
    assert "not re-run on unchanged files" in text
    for wrong in ("failed", "error", "broken", "assert", "exit"):
        assert wrong not in text.lower()


@pytest.mark.parametrize(("basis", "phrase"), [
    ("first", "a check that has not completed earlier in this run"),
    ("profile", "the per-process CPU limit this run was configured with"),
    ("outer", "the final check of the delivered work"),
])
def test_model_text_names_the_basis_of_the_limit(basis, phrase):
    text = watchdog.incomplete_label(_stop(basis=basis, prior=None, prior_wall=None))
    assert phrase in text.splitlines()[0]
    assert ("had not completed earlier" in text) is (basis != "outer")


def test_model_text_names_the_test_that_was_running_and_never_a_finished_one():
    verbose = ("collecting ... collected 3 items\n\ntests/test_a.py::test_one PASSED  [ 33%]\n"
               "tests/test_a.py::test_spin ")
    assert bound.where_it_was(verbose) == ("tests/test_a.py::test_spin", 1)
    finished = "tests/test_a.py::test_one \ntests/test_a.py::test_one PASSED  [ 33%]\n"
    assert bound.where_it_was(finished) == (None, 1)
    assert bound.where_it_was("..F.\n") == (None, 4)
    assert bound.where_it_was("") == (None, None)
    text = watchdog.incomplete_label(_stop(output=verbose))
    assert "Test running when it was stopped: tests/test_a.py::test_spin" in text
    text = watchdog.incomplete_label(_stop(output=finished))
    assert "Test running" not in text and "Tests that reported a result before the stop: 1." in text


def test_rerun_claim_only_when_a_stop_record_was_kept():
    assert "Not executed again: the files are unchanged" in watchdog.incomplete_label(
        _stop(not_rerun=True, remembered=True))
    assert "not re-run on unchanged files" in watchdog.incomplete_label(_stop(remembered=True))
    unkept = watchdog.incomplete_label(_stop(remembered=False))
    assert "re-run" not in unkept and "unchanged" not in unkept
    old = watchdog.CheckWatchdog(watchdog.CheckWatchdogConfig(2)).stop_payload(cleanup_ok=True)
    assert watchdog.incomplete_label(old) == "check incomplete: no progress"


def test_stop_validation_requires_a_well_formed_bound_report():
    payload = _stop()
    assert watchdog.execution_stop_outcome(payload) == "INCOMPLETE"
    missing = dict(payload)
    del missing["bound"]
    with pytest.raises(ValueError):
        watchdog.validate_execution_stop(missing)
    for field, bad in (("trigger", "cpu"), ("cpu_seconds", -1), ("basis", "run_history"),
                       ("finished_tests", 1.5), ("not_rerun", "no"), ("remembered", 1),
                       ("process_cpu_seconds", float("inf"))):
        broken = {**payload, "bound": {**payload["bound"], field: bad}}
        with pytest.raises(ValueError):
            watchdog.validate_execution_stop(broken)
    stray = {**watchdog.CheckWatchdog(watchdog.CheckWatchdogConfig(2)).stop_payload(cleanup_ok=True),
             "bound": payload["bound"]}
    with pytest.raises(ValueError):
        watchdog.validate_execution_stop(stray)


def test_receipts_report_did_not_complete_not_a_failure():
    from kernel_check_receipts import record_check_output
    from kernel_verdict import execution_stop_cause

    runtime = SimpleNamespace(test_receipts=[])
    stop = _stop()
    public = record_check_output(runtime, execution_id="one", selector="tests", status="UNKNOWN",
                                 exit_code=-9, typed_observation={"execution_stop": stop})
    assert public["execution_complete"] is False
    assert public["termination_reason"] == "CHECK_BOUND"
    assert public["outcome"] == "INCOMPLETE" and public["status"] == "UNKNOWN"
    assert not public["counts"].get("failed")
    assert execution_stop_cause({"execution_stop": stop}) == "check_bound"


def test_run_level_records_reach_the_engine_log_and_never_raise():
    seen = []
    bound.install_run_log(lambda kind, **fields: seen.append((kind, fields)))
    bound.publish(bound.STARTED_EVENT, check="tests", limit_cpu_seconds=60.0)
    assert seen == [(bound.STARTED_EVENT, {"check": "tests", "limit_cpu_seconds": 60.0})]
    bound.install_run_log(lambda kind, **fields: 1 / 0)
    bound.publish(bound.STOPPED_EVENT, check="tests")


# ---------------------------------------------------------------- wrappers around a stop

def test_coverage_line_says_stopped_never_not_run_or_partial():
    from kernel_public_evidence import project_scoped_run, render_scoped_check_truth

    line = render_scoped_check_truth(["tests/test_work.py"], [], {}, stopped=["tests/test_work.py"])
    assert line == ("[kernel] 0 of 1 required selectors completed; 1 stopped by the engine before "
                    "completing: tests/test_work.py. The stopped selectors have no pass or fail result.")
    line, complete = project_scoped_run(["tests/a.py", "tests/b.py", "tests/c.py"],
                                        ["tests/a.py", "tests/b.py"], [0, -1],
                                        stopped=["tests/b.py"])
    assert complete is False
    assert "PASS tests/a.py" in line and "1 stopped by the engine before completing: tests/b.py" in line
    assert "1 not run: tests/c.py" in line and "This is not a full pass." in line
    assert "partial check" not in line
    legacy = render_scoped_check_truth(["tests/a.py"], [], {})
    assert "1 required selector not run" in legacy


def test_run_tests_text_after_a_stop_has_no_exit_code_and_no_not_run(monkeypatch):
    from probes import react_repair as rr

    stop_text = watchdog.incomplete_label(_stop(remembered=True), selector="tests/test_work.py")
    monkeypatch.setattr(rr, "_loaded_unit_policy_module", lambda: None)
    monkeypatch.setattr(rr, "run_tests", lambda root, fn, selector, rel_hint, row=None: stop_text)
    observation, codes = rr.run_tests_for_selectors(None, "fn", ("tests/test_work.py",), None)
    text = str(observation)
    assert text.splitlines()[0] == stop_text.splitlines()[0]
    assert "pytest exit" not in text and codes == (-1,)
    bolt = SimpleNamespace(task_row={"public_selectors": ["tests/test_work.py"]},
                           f2p_ids=("tests/test_work.py",))
    line, complete = rr._scoped_check_truth_for_run(None, bolt, text, ("tests/test_work.py",), codes)
    assert complete is False and "stopped by the engine" in line and "not run" not in line
    single, _ = rr._scoped_check_truth_for_run(None, bolt, stop_text, ("tests/test_work.py",))
    assert "stopped by the engine" in single and "not run" not in single


def test_a_real_failure_among_selectors_still_reads_as_a_failure(monkeypatch):
    from probes import react_repair as rr

    stop_text = watchdog.incomplete_label(_stop())
    outputs = {"tests/a.py": stop_text, "tests/b.py": "pytest exit 1\n1 failed"}
    monkeypatch.setattr(rr, "_loaded_unit_policy_module", lambda: None)
    monkeypatch.setattr(rr, "run_tests", lambda root, fn, selector, rel_hint, row=None: outputs[selector])
    observation, codes = rr.run_tests_for_selectors(None, "fn", ("tests/a.py", "tests/b.py"), None)
    assert str(observation).startswith("pytest exit 1") and codes == (-1, 1)


def test_pivot_files_a_stopped_check_under_no_verdict_not_product_failure():
    import kernel_pivot as pivot

    assert "INCOMPLETE" in pivot._NON_PRODUCT_RESULTS
    assert "INCOMPLETE" not in pivot._FAILURE_RESULTS


def test_batch_receipt_gives_the_stop_reason_not_a_bare_no_verdict():
    from kernel_native_tools import NativeToolBatch

    stop_text = watchdog.incomplete_label(_stop())
    reason = NativeToolBatch._failure_reason({"observation": stop_text}, "NO_VERDICT")
    assert reason == "CHECK_STOPPED_BY_ENGINE: " + stop_text.splitlines()[0]
    spoof = NativeToolBatch._failure_reason({"observation": "pytest exit 1\n" + stop_text}, "RED")
    assert spoof.startswith("RESULT_RED")


# ---------------------------------------------------------------- callers

def _bound_result(*, not_rerun=False):
    stop = _stop(not_rerun=not_rerun, remembered=True)
    return policy.PolicyResult(
        completed=subprocess.CompletedProcess(["python"], -9, "..", ""), timed_out=False,
        process_group_killed=True, output_truncated=False, capabilities=None,
        pid=None if not_rerun else 4242, execution_stop=stop)


def test_policy_not_executed_only_for_a_remembered_stop():
    assert policy.policy_not_executed(_bound_result(not_rerun=True))
    assert not policy.policy_not_executed(_bound_result())
    assert not policy.policy_not_executed(SimpleNamespace(execution_stop=None))


@pytest.mark.parametrize("not_rerun", [False, True])
def test_unit_check_reports_incomplete_and_reaps_only_what_ran(tmp_path, monkeypatch, not_rerun):
    import kernel_unit_policy as unit

    reaped = []
    monkeypatch.setattr(policy, "run_sandboxed", lambda *a, **k: _bound_result(not_rerun=not_rerun))
    monkeypatch.setattr(unit, "reap_check_group", lambda pid, token=None: reaped.append(pid))
    monkeypatch.setattr(unit, "new_check_token", lambda: "0" * 32)
    text = unit.run_check_command(tmp_path, "python -m pytest tests/test_a.py")
    assert isinstance(text, watchdog.IncompleteCheck)
    assert bound.is_stop_text(text) and text.execution_stop["cause"] == bound.CAUSE
    assert reaped == ([] if not_rerun else [4242])


@pytest.mark.parametrize("not_rerun", [False, True])
def test_parallel_frozen_check_reports_the_stop_and_reaps_only_what_ran(tmp_path, monkeypatch, not_rerun):
    import kernel_parallel as parallel
    import kernel_unit_policy as unit

    reaped, seen = [], []
    monkeypatch.setattr(policy, "run_sandboxed", lambda *a, **k: _bound_result(not_rerun=not_rerun))
    monkeypatch.setattr(unit, "reap_check_group", lambda pid, token=None: reaped.append(pid))
    monkeypatch.setattr(unit, "new_check_token", lambda: "0" * 32)
    monkeypatch.setattr(unit, "UnitPolicy", lambda spec: spec)
    monkeypatch.setattr(unit, "run_frozen_check",
                        lambda policy_, candidate, *, execute, evidence_dir: seen.append(
                            execute(candidate, "tests/test_a.py")) or seen[-1])
    spec = SimpleNamespace(contract=SimpleNamespace(check=SimpleNamespace(command_kind="pytest")))
    text = parallel._check(spec, tmp_path, tmp_path, test_python=sys.executable)
    assert isinstance(text, watchdog.IncompleteCheck) and bound.is_stop_text(text)
    assert reaped == ([] if not_rerun else [4242])


def test_plain_host_leads_with_the_stop_statement(tmp_path, monkeypatch):
    import contextlib

    import capability_study_support
    import kernel_plain_host as plain

    monkeypatch.setattr(policy, "run_sandboxed", lambda *a, **k: _bound_result())
    monkeypatch.setattr(capability_study_support, "locked_test_process",
                        lambda lock, audit: contextlib.nullcontext())
    run = plain.sandboxed_check_runner(tmp_path / "lock", tmp_path / "audit")
    outcome = run(["python", "-m", "pytest", "tests/test_a.py"], tmp_path, {})
    assert outcome.exit_code is None and bound.is_stop_text(outcome.output)
    assert "check stopped: check_bound" not in outcome.output


def test_generic_check_labels_a_bound_stop_as_incomplete():
    import kernel_generic_check as generic

    assert bound.is_stop_text(generic.incomplete_label(_stop()))


@pytest.mark.parametrize("module", ["kernel_authored_check", "kernel_agent_authored_check"])
def test_authored_checks_record_no_verdict_rather_than_unrunnable(module, tmp_path, monkeypatch):
    import kernel_authored_check as authored

    stop = _stop()
    normalized = authored._normalize_execution(
        {"status": "UNKNOWN", "execution_stop": stop}, check=None, revision="r", side="candidate",
        snapshot_digest="d")
    assert normalized["status"] == "UNKNOWN" and normalized["execution_complete"] is False
    old = watchdog.CheckWatchdog(watchdog.CheckWatchdogConfig(2)).stop_payload(cleanup_ok=True)
    legacy = authored._normalize_execution(
        {"status": "UNKNOWN", "execution_stop": old}, check=None, revision="r", side="candidate",
        snapshot_digest="d")
    assert legacy["status"] == "UNRUNNABLE"
    if module == "kernel_agent_authored_check":
        import kernel_agent_authored_check as agent

        monkeypatch.setattr(agent, "run_sandboxed", lambda *a, **k: _bound_result(), raising=False)
        monkeypatch.setattr(policy, "run_sandboxed", lambda *a, **k: _bound_result())
        side = agent._run_side({"revision": "r1", "files": {}}, "scratch/authored-check/a.py", b"print(1)", "id",
                               "MARK", "candidate", tmp_path)
        assert side["status"] == "UNKNOWN" and bound.is_stop_text(side["reason"])
        assert "scratch/authored-check/a.py was stopped by the engine" in side["reason"]


def test_required_tests_report_a_bound_stop_as_unverified_with_its_facts(tmp_path, monkeypatch):
    import kernel_required_tests as required

    workspace = tmp_path / "ws"
    (workspace / "tests").mkdir(parents=True)
    (workspace / "tests/test_a.py").write_text("def test_a():\n    pass\n")
    monkeypatch.setattr(policy, "run_sandboxed", lambda *a, **k: _bound_result())
    with pytest.raises(ValueError) as stopped:
        required.run_visible_pytest(workspace, required._visible_manifest(workspace), ["tests/test_a.py::test_a"])
    message = str(stopped.value)
    assert message.startswith("did not complete: tests/test_a.py::test_a was stopped by the engine after 60 s "
                              "of CPU in one process")
    assert "\n" not in message


def test_resume_treats_a_bound_stop_on_both_sides_as_the_same_termination():
    from stateframe._child import same_execution_stop

    first, again = _stop(), _stop()
    again["bound"] = {**again["bound"], "cpu_seconds": 99.0, "limit_cpu_seconds": 61.0}
    again.update(observed=99.0, requested=61.0, effective=61.0, progress_sequence=7)
    assert same_execution_stop(again, first)
    other = watchdog.CheckWatchdog(watchdog.CheckWatchdogConfig(2)).stop_payload(cleanup_ok=True)
    assert not same_execution_stop(other, first) and not same_execution_stop(first, other)
    assert not same_execution_stop({**first, "cleanup_ok": False}, first)
    assert not same_execution_stop(None, first)


def test_stop_record_answer_carries_the_original_grants_and_capabilities(tmp_path):
    (tmp_path / "spin.py").write_text("while True:\n    pass\n")
    command = [sys.executable, "spin.py"]
    key = bound.check_key(command, tmp_path)
    grants, capabilities = object(), object()
    bound.LEDGER.record_stop(key, bound.StopMemo(
        tree=bound.tree_digest(tmp_path), stop=_stop(remembered=True), returncode=-9, stdout="", stderr="",
        capabilities=capabilities, read_grants=grants))
    answered = policy._not_rerun_result(key, "spin.py", tmp_path, command)
    assert answered.read_grants is grants and answered.capabilities is capabilities
    assert answered.pid is None and answered.execution_stop["bound"]["not_rerun"] is True
    (tmp_path / "spin.py").write_text("while True:\n    pass  # edited\n")
    assert policy._not_rerun_result(key, "spin.py", tmp_path, command) is None


# ---------------------------------------------------------------- real sandbox

_SPIN_CHILD = "import os, time\nif os.fork() == 0:\n    while True: pass\ntime.sleep(1000)\n"
_SPIN_GRANDCHILD = ("import os, time\nif os.fork() == 0:\n    os.setsid()\n    if os.fork() == 0:\n"
                    "        while True: pass\n    os._exit(0)\ntime.sleep(1000)\n")
# N forked workers, each burning `per` CPU-s, then `after` ("exit" or "hold": sleep as members).
_WORKERS = ("import os, sys, time\nn, per, after = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]\n"
            "pids = []\nfor _ in range(n):\n    pid = os.fork()\n    if pid == 0:\n"
            "        t = time.process_time()\n        while time.process_time() - t < per: pass\n"
            "        if after == 'hold':\n            time.sleep(1000)\n        os._exit(0)\n"
            "    pids.append(pid)\nfor pid in pids:\n    os.waitpid(pid, 0)\nprint('done', n)\n")


def _survivors(marker: str) -> list[str]:
    rows = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
    return [row for row in rows if marker in row and "ps -eo" not in row]


def _sandbox_or_skip():
    if not policy.available():
        pytest.skip("check sandbox unavailable")


@pytest.mark.host_sandbox
@pytest.mark.parametrize("code", [_SPIN_CHILD, _SPIN_GRANDCHILD], ids=["forked-child", "double-fork"])
def test_spinning_descendant_is_stopped_and_nothing_survives(tmp_path, monkeypatch, code):
    _sandbox_or_skip()
    monkeypatch.setattr(bound, "FIRST_CPU_SECONDS", 2.0)
    marker = f"# checkbound-{os.getpid()}-{len(code)}"
    result = policy.run_sandboxed([sys.executable, "-c", code + marker], tmp_path, timeout=None,
                                  check_watchdog=watchdog.check_watchdog_config())
    stop = result.execution_stop
    assert stop["cause"] == bound.CAUSE and stop["bound"]["trigger"] == "process", stop
    assert stop["cleanup_ok"] is True and stop["observed"] >= 2.0
    time.sleep(0.5)
    assert _survivors(marker) == []


@pytest.mark.host_sandbox
def test_honest_six_worker_suite_above_the_limit_in_tree_cpu_completes(tmp_path, monkeypatch):
    # The heavy-suite false stop, scaled down: tree CPU 6 x 1.2 s = 7.2 s, far above the 2 s
    # per-process limit; no single process reaches it; the check completes.
    _sandbox_or_skip()
    monkeypatch.setattr(bound, "FIRST_CPU_SECONDS", 2.0)
    command = [sys.executable, "-c", _WORKERS, "6", "1.2", "exit"]
    result = policy.run_sandboxed(command, tmp_path, timeout=None,
                                  check_watchdog=watchdog.check_watchdog_config())
    assert result.execution_stop is None and result.completed.returncode == 0
    assert result.completed.stdout.strip() == "done 6"
    cpu, wall = bound.LEDGER.longest(bound.check_key(command, tmp_path))
    # One worker's CPU, plus at most what the tree used after the last sample: never the tree's 7.2 s.
    assert 1.0 <= cpu < 4.0 and wall > 0


@pytest.mark.host_sandbox
def test_fork_storm_is_stopped_by_the_tree_backstop(tmp_path, monkeypatch):
    _sandbox_or_skip()
    monkeypatch.setattr(bound, "FIRST_CPU_SECONDS", 1.5)   # tree backstop 12 s
    marker = f"# storm-{os.getpid()}"
    result = policy.run_sandboxed([sys.executable, "-c", _WORKERS + marker, "10", "1.4", "hold"],
                                  tmp_path, timeout=None, check_watchdog=watchdog.check_watchdog_config())
    stop = result.execution_stop
    assert stop["cause"] == bound.CAUSE and stop["bound"]["trigger"] == "tree", stop
    assert stop["bound"]["process_cpu_seconds"] < 1.5
    assert stop["bound"]["cpu_seconds"] >= stop["bound"]["tree_limit_cpu_seconds"] == 12.0
    time.sleep(0.5)
    assert _survivors(marker) == []


@pytest.mark.host_sandbox
def test_a_sub_second_check_records_its_real_cost(tmp_path):
    _sandbox_or_skip()
    code = "import time\nt = time.process_time()\nwhile time.process_time() - t < 0.3: pass\n"
    command = [sys.executable, "-c", code]
    result = policy.run_sandboxed(command, tmp_path, timeout=None,
                                  check_watchdog=watchdog.check_watchdog_config())
    assert result.execution_stop is None
    cpu, _wall = bound.LEDGER.longest(bound.check_key(command, tmp_path))
    assert cpu >= 0.2


@pytest.mark.host_sandbox
def test_same_check_on_unchanged_files_is_not_executed_again(tmp_path, monkeypatch):
    _sandbox_or_skip()
    monkeypatch.setattr(bound, "FIRST_CPU_SECONDS", 1.5)
    (tmp_path / "spin.py").write_text("while True:\n    pass\n")
    command = [sys.executable, "spin.py"]
    events = []
    bound.install_run_log(lambda kind, **fields: events.append(kind))
    first = policy.run_sandboxed(command, tmp_path, timeout=None, check_watchdog=watchdog.check_watchdog_config())
    assert first.execution_stop["cause"] == bound.CAUSE and first.pid is not None
    assert first.execution_stop["bound"]["remembered"] is True
    again = policy.run_sandboxed(command, tmp_path, timeout=None, check_watchdog=watchdog.check_watchdog_config())
    assert again.pid is None and again.execution_stop["bound"]["not_rerun"] is True
    assert again.read_grants == first.read_grants and again.capabilities == first.capabilities
    assert events == [bound.STARTED_EVENT, bound.STOPPED_EVENT, bound.NOT_RERUN_EVENT]
    (tmp_path / "spin.py").write_text("while True:\n    pass  # changed\n")
    third = policy.run_sandboxed(command, tmp_path, timeout=None, check_watchdog=watchdog.check_watchdog_config())
    assert third.pid is not None and third.execution_stop["bound"]["not_rerun"] is False


@pytest.mark.host_sandbox
def test_too_large_a_workspace_is_re_executed_and_never_claimed_otherwise(tmp_path, monkeypatch):
    _sandbox_or_skip()
    monkeypatch.setattr(bound, "FIRST_CPU_SECONDS", 1.5)
    monkeypatch.setattr(bound, "_MAX_TREE_ENTRIES", 0)
    (tmp_path / "spin.py").write_text("while True:\n    pass\n")
    command = [sys.executable, "spin.py"]
    first = policy.run_sandboxed(command, tmp_path, timeout=None, check_watchdog=watchdog.check_watchdog_config())
    assert first.execution_stop["bound"]["remembered"] is False
    text = watchdog.incomplete_label(first.execution_stop)
    assert "unchanged" not in text and "re-run" not in text
    again = policy.run_sandboxed(command, tmp_path, timeout=None, check_watchdog=watchdog.check_watchdog_config())
    assert again.pid is not None


@pytest.mark.host_sandbox
def test_outer_check_helper_applies_the_selected_value_per_process_with_the_tree_backstop(tmp_path):
    _sandbox_or_skip()
    from stateframe import outer_checks

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "storm.py").write_text(_WORKERS)
    # Each worker stays under the 3 s per-process value (and its RLIMIT_CPU, whose soft limit is one
    # second lower); the tree passes 8 x 3 = 24 s.
    result = outer_checks.run(f"{sys.executable} storm.py 16 1.7 hold", repo, python=sys.executable,
                              runner_kind="generic", test_python=sys.executable,
                              check_settings={"STATEFRAME_PUBLIC_CHECK_CPU_SECONDS": "3"})
    stop = result["execution_stop"]
    assert stop is not None and stop["cause"] == bound.CAUSE, result
    assert stop["bound"]["basis"] == "profile", stop
    assert stop["bound"]["trigger"] == "tree" and stop["bound"]["limit_cpu_seconds"] == 3.0
    assert stop["cleanup_ok"] is True
    assert result["passed"] is False and result["outcome"] == "INCOMPLETE"


def test_outer_check_helper_selects_the_outer_limit_and_the_run_settings(monkeypatch):
    from stateframe import outer_checks

    # The helper writes os.environ directly: register both names so the test restores them.
    monkeypatch.setenv(bound.DEADLINE_ENV, "unset")
    monkeypatch.setenv(watchdog.CPU_ENV, "0")
    monkeypatch.delenv(watchdog.CPU_ENV)
    outer_checks._select_check_limits({"cpu_seconds": None, "deadline": 1234.5})
    assert os.environ[bound.DEADLINE_ENV] == "1234.5" and watchdog.CPU_ENV not in os.environ
    rule = bound.derive_bound("k", "t", now=0)
    assert (rule.cpu_seconds, rule.basis, rule.deadline_monotonic) == (3600.0, "outer", 1234.5)
    outer_checks._select_check_limits({"cpu_seconds": 7, "deadline": None})
    assert os.environ[watchdog.CPU_ENV] == "7"


def test_pivot_input_for_a_stopped_check_is_incomplete_not_product_red():
    from probes import react_repair as rr

    assert rr._stopped_by_engine(watchdog.incomplete_label(_stop()) + "\n[kernel] 0 of 1 required")
    assert not rr._stopped_by_engine("pytest exit 1\n" + watchdog.incomplete_label(_stop()))


def test_batch_receipt_status_for_a_stopped_check_is_unknown_not_rejected():
    from kernel_native_tools import check_stop_receipt_status

    stop_text = watchdog.incomplete_label(_stop())
    assert check_stop_receipt_status("run_tests", {"observation": stop_text}, "REJECTED") == "UNKNOWN"
    assert check_stop_receipt_status("run_tests", {"observation": "pytest exit 1\n" + stop_text}, "RED") == "RED"
    assert check_stop_receipt_status("read", {"observation": stop_text}, "APPLIED") == "APPLIED"


def test_automatic_verification_names_a_stopped_selector_as_stopped():
    from kernel_stateframe_runtime import StateFrameRuntime

    owner = SimpleNamespace(task_row={"public_selectors": ["tests/test_work.py"]}, f2p_ids=("tests/test_work.py",))
    runtime = SimpleNamespace(owner=owner, required_public_selectors=lambda: ("tests/test_work.py",))
    receipt = {"execution_complete": False, "outcome": "INCOMPLETE", "termination_reason": "CHECK_BOUND",
               "selector": "tests/test_work.py", "selector_scope": ["tests/test_work.py"]}
    line, complete = StateFrameRuntime._scoped_auto_verify_truth(
        runtime, ("tests/test_work.py",), None, [receipt])
    assert complete is False and "1 stopped by the engine before completing: tests/test_work.py" in line
    assert "not run" not in line


def test_generic_runner_stop_is_named_as_its_declared_check():
    from kernel_generic_check import CHECK_ID
    from kernel_public_evidence import project_scoped_run, render_scoped_check_truth

    line, complete = project_scoped_run([CHECK_ID], ["tests/test_core.py"], [None],
                                        {"runner_kind": "generic"}, stopped=["tests/test_core.py"])
    assert complete is False
    assert f"1 stopped by the engine before completing: {CHECK_ID}" in line and "not run" not in line
    # A stop that covers no missing selector never renders an empty "0 stopped" clause.
    legacy = render_scoped_check_truth(["tests/a.py"], [], {}, stopped=["tests/other.py"])
    assert "0 stopped" not in legacy and "1 required selector not run" in legacy


def test_unittest_authored_check_adapter_reports_the_stop_in_words():
    import kernel_authored_check as authored

    adapter = authored.PythonUnittestAdapter(runner=lambda *a, **k: _bound_result())
    out = adapter.run({"path": "scratch/authored-check/c.py", "source": b"print(1)\n",
                       "selector": "scratch/authored-check/c.py"},
                      {"revision": "r1", "files": {}}, revision="r1", side="candidate")
    assert out["status"] == authored.UNKNOWN and bound.is_stop_text(out["reason"])
