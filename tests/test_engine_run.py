"""Real-child controls for the test subprocess progress watcher."""
from __future__ import annotations

import ast
import inspect
import os
import shlex
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from _timeouts import scaled
import engine_run
from engine_run import (
    GROUP_VERIFY_SECONDS,
    TERMINATE_GRACE_SECONDS,
    EngineRunTimeout,
    deadline_windows,
    run_monitored,
    sandbox_test_python,
    start_monitored,
)
from fixtures.process_signals import signal_run_owned

TESTS_ROOT = Path(__file__).resolve().parent
SUBPROCESS_APIS = {"call", "check_call", "check_output", "Popen", "run"}
# (file, function) -> (exact number of engine calls the scan sees, reason). More or fewer fail.
# The engine stops itself when its runner is gone, so a kill of the runner ends both.
# Starts through a launcher script or with a command passed in are not seen, for example in
# test_hook_wiring_parity.py, test_checkpoint_b_resume_fidelity.py and
# test_mutation_linux_regressions.py.
REAL_ENGINE_ALLOWLIST = {
    ("config/test_redaction_cli_startup.py",
     "test_run_reports_endpoint_key_environment_error"): (
        1, "The helper returns text; this compares exact output bytes of a start that must fail "
           "before any request. Limit 30 s."),
    ("config/test_resolver.py",
     "test_shipped_configuration_resumes_replay_with_unchanged_turn_limit"): (
        1, "Not moved to the helper yet. Waits at most 360 s for the request. Open: cleanup "
           "sends SIGTERM and waits 120 s, with no forced kill after that."),
    ("test_check_tool_root.py",
     "test_full_run_mounts_the_root_and_no_request_names_it"): (
        1, "Not moved to the helper yet. Open: this complete run has no time limit at all, so a "
           "hang holds the test."),
    ("test_checkpoint_b_load_version.py",
     "_interrupted_checkpoint"): (
        1, "Not moved to the helper yet. The waits have limits and cleanup kills the runner."),
    ("test_checkpoint_b_resume_fidelity.py",
     "_run_interrupted"): (
        1, "Not moved to the helper yet. The waits have limits and cleanup ends with a kill of "
           "the runner."),
    ("test_contract.py",
     "_resume_case"): (
        1, "Not moved to the helper yet. The waits before the kill have limits. Open: the waits "
           "for the runner to end afterwards have none."),
    ("test_discovery_no_change_completion.py",
     "test_discovery_no_change_candidate_answer_is_accepted_once"): (
        1, "Not moved to the helper yet. A resume that must be refused at start, with a fixed "
           "limit of 60 s."),
    ("test_edit_scope_widen.py",
     "test_acceptance_widened_run_resumes_by_replay"): (
        1, "Not moved to the helper yet. The waits have limits and cleanup kills the runner."),
    ("test_final_cache_layout_host.py",
     "test_scripted_final_sealed_wire_and_planted_violation"): (
        1, "Not moved to the helper yet. Ordinary call with a limit of 600 s, scaled for slow "
           "hosts."),
    ("test_framefit5_incomplete_tool_result.py",
     "test_cli_bad_grep_scope_gets_a_result_before_the_next_request"): (
        1, "Not moved to the helper yet. The waits have limits and cleanup kills the process "
           "group of the runner."),
    ("test_framefit5_incomplete_tool_result.py",
     "_unique_call_request_bytes"): (
        1, "Not moved to the helper yet. The waits have limits and cleanup kills the process "
           "group of the runner."),
    ("test_framefit5_incomplete_tool_result.py",
     "test_cli_resume_after_kill_keeps_reused_call_groups_settled"): (
        2, "Not moved to the helper yet. For the run and its resume the waits have limits and "
           "cleanup kills the process group of the runner."),
    ("test_generated_check_disclosure_e2e.py",
     "_continue"): (
        1, "Not moved to the helper yet. Ordinary call with a fixed limit of 600 s."),
    ("test_mutate_e2e.py",
     "test_scripted_run_catalog_file_facts_authored_reader_and_cleanup"): (
        1, "Not moved to the helper yet. Ordinary call with a fixed limit of 420 s."),
    ("test_mutate_e2e.py",
     "test_scripted_failed_check_then_authoring_reentry_seals_and_finishes"): (
        1, "Not moved to the helper yet. Ordinary call with a fixed limit of 420 s."),
    ("test_mutate_e2e.py",
     "test_stale_parallel_tool_call_during_authoring_refused_through_work"): (
        1, "Not moved to the helper yet. Ordinary call with a fixed limit of 240 s."),
    ("test_mutate_e2e.py",
     "test_scripted_run_sqlite_input_survives_sigkill_resume_and_cleans_mutation_runtime"): (
        2, "The run merges error output into standard output, which the helper refuses; its "
           "waits have limits and cleanup kills the runner. The resume is not moved to the "
           "helper yet: ordinary call with a fixed limit of 420 s."),
    ("test_mutate_resume_e2e.py",
     "test_mutation_run_checkpoints_and_resumes_after_engine_sigkill"): (
        2, "The run merges error output into standard output, which the helper refuses; its "
           "waits have limits and cleanup kills the runner. The resume is not moved to the "
           "helper yet: ordinary call with a fixed limit of 420 s."),
    ("test_mutate_resume_e2e.py",
     "_crash_after"): (
        2, "The run merges error output into standard output, which the helper refuses; its "
           "waits have limits and cleanup kills the runner. The resume is not moved to the "
           "helper yet: ordinary call with a fixed limit of 420 s."),
    ("test_mutate_unbounded_steps.py",
     "test_prebuilt_run_without_step_limit_submits"): (
        1, "Not moved to the helper yet. Ordinary call with a fixed limit of 600 s."),
    ("test_mutation_linux_regressions.py",
     "_interrupt_and_resume"): (
        1, "Not moved to the helper yet. The resume is an ordinary call with a fixed limit of "
           "420 s."),
    ("test_pytest_expectations_wiring.py",
     "test_scripted_native_pass_then_submit"): (
        2, "Not moved to the helper yet. All waits have limits. Open: cleanup of the interrupted "
           "run sends SIGTERM and waits 30 s, with no forced kill after that."),
    ("test_r200_r015_edit_depends_choice.py",
     "_provider_run"): (
        2, "Not moved to the helper yet. The waits for the interrupted run have limits; the "
           "complete call has a limit of 300 s, scaled for slow hosts. Open: with a checkpoint, "
           "cleanup first waits up to 30 s, scaled, for a saved checkpoint and does not kill the "
           "runner if none comes."),
    ("test_request_seal_wire_form.py",
     "_run_scripted"): (
        1, "Not moved to the helper yet. The waits have limits. Open: an error before the "
           "planned kill can leave the run behind, because no cleanup stops it."),
    ("test_run_continuation_killed.py",
     "test_a_run_killed_during_a_command_continues_after_an_upgrade"): (
        1, "Discards all output, which the helper refuses. Waits at most 400 s, and cleanup "
           "kills the runner."),
    ("test_scoped_check_truth.py",
     "test_work_delivers_scoped_truth_for_one_of_two_declared_checks"): (
        1, "Not moved to the helper yet. Ordinary call with a fixed limit of 600 s."),
    ("tools/macos_mutation_recovery.py",
     "verify"): (
        2, "Both calls write to an open log file, which the helper refuses. The waits have "
           "limits. Open: cleanup of the run sends SIGTERM and waits 30 s, with no forced kill "
           "after that."),
}


def _child(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "child.py"
    path.write_text(body)
    return path


@pytest.mark.parametrize("indirect", [False, True], ids=["direct", "existing-version-alias"])
def test_sandbox_test_python_preserves_shared_venv_during_overlap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, indirect: bool,
) -> None:
    monkeypatch.setattr(engine_run.sys, "platform", "linux")
    venv = tmp_path / "venv"
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    target = tmp_path / "python3.14"
    target.write_text("interpreter\n")
    executable = bin_dir / "python"
    if indirect:
        direct = bin_dir / target.name
        direct.symlink_to(target)
        executable.symlink_to(direct.name)
    else:
        direct = executable
        executable.symlink_to(target)
    original = set(bin_dir.iterdir())

    with sandbox_test_python(executable) as first:
        with sandbox_test_python(executable) as second:
            assert first == second == str(direct)
            inventory = tuple(bin_dir.iterdir())
        for entry in inventory:
            entry.lstat()
        assert direct.readlink() == target

    assert set(bin_dir.iterdir()) == original


def test_sandbox_test_python_uses_independent_private_venvs_for_external_links(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(engine_run.sys, "platform", "linux")
    venv = tmp_path / "venv"
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True)
    target = Path(sys._base_executable).resolve(strict=True)
    (venv / "pyvenv.cfg").write_text(f"home = {target.parent}\ninclude-system-site-packages = false\n")
    packages = venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    packages.mkdir(parents=True)
    (packages / "private_fixture.py").write_text("sentinel = 'installed'\n")
    intermediate = tmp_path / "external-link"
    intermediate.symlink_to(target)
    executable = bin_dir / "python"
    executable.symlink_to(intermediate)

    with sandbox_test_python(executable) as first:
        with sandbox_test_python(executable) as second:
            assert first != second
            for path in (first, second):
                assert Path(path).is_symlink()
                assert Path(path).readlink() == target
                assert not Path(path).is_relative_to(venv)
            assert set(bin_dir.iterdir()) == {executable}
        assert not Path(second).is_symlink()
        observed = subprocess.check_output([
            first, "-I", "-B", "-c", "import private_fixture; print(private_fixture.sentinel)",
        ], text=True)
        assert observed.strip() == "installed"
    assert not Path(first).is_symlink()
    assert set(bin_dir.iterdir()) == {executable}


@pytest.mark.parametrize("venv", [False, True], ids=["non-venv-symlink", "venv-regular-file"])
def test_sandbox_test_python_passes_through_resolved_path(
    tmp_path: Path, venv: bool,
) -> None:
    directory = tmp_path / ("venv/bin" if venv else "bin")
    directory.mkdir(parents=True)
    if venv:
        (directory.parent / "pyvenv.cfg").write_text("home = /usr/bin\n")
    target = directory / "python-real"
    target.write_text("interpreter\n")
    executable = directory / "python"
    if venv:
        executable.write_text("interpreter\n")
        expected = executable.resolve(strict=True)
    else:
        executable.symlink_to(target.name)
        expected = directory.resolve(strict=True) / executable.name

    with sandbox_test_python(executable) as test_python:
        assert test_python == str(expected)


def test_slow_progress_beats_old_fixed_limit_and_preserves_result(tmp_path):
    run_dir = tmp_path / "run"
    child = _child(tmp_path, """
from pathlib import Path
import sys
import time

run_dir = Path(sys.argv[1])
run_dir.mkdir(parents=True, exist_ok=True)
for index in range(8):
    with (run_dir / "sends.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(f'{index}\\n')
        stream.flush()
    print(f"progress-{index}", flush=True)
    print(f"warning-{index}", file=sys.stderr, flush=True)
    time.sleep(0.9)
print("finished", flush=True)
raise SystemExit(7)
""")
    command = [sys.executable, str(child), str(run_dir)]

    old_limit = 3
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(command, capture_output=True, text=True, timeout=old_limit, check=False)

    started = time.monotonic()
    result = run_monitored(command, expected_seconds=old_limit, run_dir=run_dir,
                           step="slow fake engine run")
    elapsed = time.monotonic() - started

    assert elapsed > old_limit
    assert result.returncode == 7
    assert "finished" in result.stdout
    assert "warning-7" in result.stderr


def test_stalled_child_reports_progress_and_kills_its_process_group(tmp_path):
    run_dir = tmp_path / "run"
    child = _child(tmp_path, """
from pathlib import Path
import sys
import time

run_dir = Path(sys.argv[1])
run_dir.mkdir(parents=True, exist_ok=True)
with (run_dir / "sends.jsonl").open("a", encoding="utf-8") as stream:
    stream.write("started\\n")
    stream.flush()
print("stalled child stdout", flush=True)
print("stalled child stderr", file=sys.stderr, flush=True)
time.sleep(60)
""")
    expected = 2
    started = time.monotonic()

    with pytest.raises(EngineRunTimeout) as caught:
        run_monitored([sys.executable, str(child), str(run_dir)], expected_seconds=expected,
                      run_dir=run_dir, step="stalled fake engine run")

    elapsed = time.monotonic() - started
    error = caught.value
    assert elapsed <= error.idle_window + TERMINATE_GRACE_SECONDS + 2.0
    assert error.stage == "send 1 in flight"
    assert error.seconds_since_progress >= error.idle_window
    assert "sends.jsonl:lines=1" in error.last_progress
    assert "stalled child stderr" in error.stderr_tail
    assert "stalled child stdout" in error.stdout_tail
    assert "send 1 in flight" in str(error)
    assert "sends.jsonl:lines=1" in str(error)
    assert "stalled child stderr" in str(error)
    assert "stalled child stdout" in str(error)
    assert error.group_gone
    with pytest.raises(ProcessLookupError):
        os.killpg(error.process_group_id, 0)


def test_timeout_kills_group_after_leader_exits_with_live_grandchild(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_run, "host_load_factor", lambda: 1.0)
    marker = tmp_path / "grandchild.pid"
    child = _child(tmp_path, """
from pathlib import Path
import subprocess
import sys

grandchild = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
Path(sys.argv[1]).write_text(str(grandchild.pid), encoding="utf-8")
""")
    original_killpg = os.killpg

    with start_monitored([sys.executable, str(child), str(marker)], expected_seconds=1,
                         step="exited leader with live grandchild") as process:
        process_group_id = process.process_group_id
        group_gone = False
        try:
            assert process.wait(timeout=scaled(5)) == 0
            assert marker.is_file()
            original_killpg(process_group_id, 0)
            process.started_at -= process.hard_ceiling

            with pytest.raises(EngineRunTimeout) as caught:
                process.poll()

            assert caught.value.group_gone
            with pytest.raises(ProcessLookupError):
                original_killpg(process_group_id, 0)
            group_gone = True
        finally:
            # The test owns this group and must not strand its grandchild on failure.
            if not group_gone:
                try:
                    original_killpg(process_group_id, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_signal_owned_uses_monitored_process_group(monkeypatch, tmp_path):
    child = _child(tmp_path, "import time\ntime.sleep(60)\n")
    original_killpg = os.killpg
    group_signals = []

    def record_group_signal(process_group_id, signal_number):
        group_signals.append((process_group_id, signal_number))
        return original_killpg(process_group_id, signal_number)

    monkeypatch.setattr(engine_run.os, "killpg", record_group_signal)
    with start_monitored([sys.executable, str(child)], expected_seconds=30,
                         step="owned monitored process") as process:
        process_group_id = process.process_group_id
        # This fake child has no checkpoint journal; exercise the group path directly.
        signal_run_owned(tmp_path / "run", process, signal.SIGKILL,
                         deadline=time.monotonic(), what="monitored group signal",
                         require_checkpoint_saved=False, group=True)
        process.communicate(timeout=scaled(5))

    assert group_signals == [(process_group_id, signal.SIGKILL)]
    assert process.returncode == -signal.SIGKILL


def test_signal_run_owned_signals_only_monitored_runner(monkeypatch, tmp_path):
    child = _child(tmp_path, "import time\ntime.sleep(60)\n")
    original_kill = os.kill
    signalled = []

    def record_signal(pid, signal_number):
        if signal_number != 0:
            signalled.append((pid, signal_number))
        return original_kill(pid, signal_number)

    monkeypatch.setattr(os, "kill", record_signal)
    with start_monitored([sys.executable, str(child)], expected_seconds=30,
                         step="owned monitored runner") as process:
        # This fake child has no checkpoint journal; verify the single-process adapter.
        signal_run_owned(tmp_path / "run", process, signal.SIGKILL,
                         deadline=time.monotonic(), what="monitored runner signal",
                         require_checkpoint_saved=False)
        process.communicate(timeout=scaled(5))

    # Signal 0 is the fixture's liveness probe; it does not deliver a signal.
    assert signalled == [(process.pid, signal.SIGKILL)]
    assert process.returncode == -signal.SIGKILL


def test_permission_error_checking_process_group_keeps_polling(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_run, "host_load_factor", lambda: 1.0)
    run_dir = tmp_path / "run"
    child = _child(tmp_path, """
from pathlib import Path
import sys
import time

run_dir = Path(sys.argv[1])
run_dir.mkdir(parents=True, exist_ok=True)
with (run_dir / "sends.jsonl").open("a", encoding="utf-8") as stream:
    stream.write("started\\n")
    stream.flush()
print("permission-control child", flush=True)
time.sleep(60)
    """)
    original_killpg = os.killpg
    group_checks = 0

    def permission_error_for_existence_checks(process_group_id, signal_number):
        nonlocal group_checks
        if signal_number == 0:
            group_checks += 1
            raise PermissionError("process-group probe denial")
        return original_killpg(process_group_id, signal_number)

    monkeypatch.setattr(engine_run.os, "killpg", permission_error_for_existence_checks)
    started = time.monotonic()
    with pytest.raises(EngineRunTimeout) as caught:
        run_monitored([sys.executable, str(child), str(run_dir)], expected_seconds=1,
                      run_dir=run_dir, step="permission-control run")

    elapsed = time.monotonic() - started
    error = caught.value
    assert group_checks >= 2
    assert not error.group_gone
    assert error.stage == "send 1 in flight"
    assert "sends.jsonl:lines=1" in error.last_progress
    assert "idle window expired" in str(error)
    assert "permission-control child" in error.stdout_tail
    assert elapsed <= error.idle_window + TERMINATE_GRACE_SECONDS + 2 * GROUP_VERIFY_SECONDS + 2.0
    with pytest.raises(ProcessLookupError):
        original_killpg(error.process_group_id, 0)


def test_permission_error_signalling_keeps_timeout_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_run, "host_load_factor", lambda: 1.0)
    run_dir = tmp_path / "run"
    child = _child(tmp_path, """
from pathlib import Path
import sys
import time

run_dir = Path(sys.argv[1])
run_dir.mkdir(parents=True, exist_ok=True)
with (run_dir / "sends.jsonl").open("a", encoding="utf-8") as stream:
    stream.write("started\\n")
    stream.flush()
print("permission-denied signal evidence", flush=True)
time.sleep(60)
""")
    original_killpg = os.killpg
    attempted_signals = []

    def deny_process_group_signals(process_group_id, signal_number):
        if signal_number in (signal.SIGTERM, signal.SIGKILL):
            attempted_signals.append(signal_number)
            raise PermissionError("planted process-group signal denial")
        return original_killpg(process_group_id, signal_number)

    monkeypatch.setattr(engine_run.os, "killpg", deny_process_group_signals)
    processes: list[engine_run.EngineProcess] = []
    started = time.monotonic()
    try:
        with pytest.raises(EngineRunTimeout) as caught:
            with start_monitored([sys.executable, str(child), str(run_dir)], expected_seconds=1,
                                 run_dir=run_dir, step="permission-denied signal run") as process:
                processes.append(process)
                process.wait()
    finally:
        if processes:
            process = processes[0]
            if process._process.poll() is None:
                try:
                    original_killpg(process.process_group_id, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process._process.wait(timeout=scaled(5))

    elapsed = time.monotonic() - started
    assert attempted_signals.count(signal.SIGTERM) >= 1
    assert attempted_signals.count(signal.SIGKILL) >= 1
    caught_error = caught.value
    assert type(caught_error) is EngineRunTimeout
    assert not caught_error.group_gone
    assert caught_error.stage == "send 1 in flight"
    assert "sends.jsonl:lines=1" in caught_error.last_progress
    assert "permission-denied signal evidence" in caught_error.stdout_tail
    assert "idle window expired" in str(caught_error)
    assert "group_gone=False" in str(caught_error)
    assert elapsed <= 1 + TERMINATE_GRACE_SECONDS + 2 * GROUP_VERIFY_SECONDS + 2.0


def test_current_send_stage_takes_precedence_over_old_check_artifacts(tmp_path):
    run_dir = tmp_path / "run"
    child = _child(tmp_path, """
from pathlib import Path
import sys
import time

run_dir = Path(sys.argv[1])
(run_dir / "checks").mkdir(parents=True, exist_ok=True)
(run_dir / "checks" / "previous-check.json").write_text("{}", encoding="utf-8")
with (run_dir / "sends.jsonl").open("a", encoding="utf-8") as stream:
    stream.write("send started\\n")
    stream.flush()
time.sleep(60)
""")

    with pytest.raises(EngineRunTimeout) as caught:
        run_monitored([sys.executable, str(child), str(run_dir)], expected_seconds=1,
                      run_dir=run_dir, step="send after prior check")

    assert caught.value.stage == "send 1 in flight"


def test_progressing_child_is_bounded_by_fixed_hard_ceiling(tmp_path):
    run_dir = tmp_path / "run"
    child = _child(tmp_path, """
from pathlib import Path
import sys
import time

run_dir = Path(sys.argv[1])
run_dir.mkdir(parents=True, exist_ok=True)
index = 0
while True:
    with (run_dir / "sends.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(f'{index}\\n')
        stream.flush()
    print(f"tick-{index}", flush=True)
    index += 1
    time.sleep(0.1)
""")
    expected = 1
    started = time.monotonic()

    with pytest.raises(EngineRunTimeout) as caught:
        run_monitored([sys.executable, str(child), str(run_dir)], expected_seconds=expected,
                      run_dir=run_dir, step="ceiling fake engine run")

    elapsed = time.monotonic() - started
    error = caught.value
    assert elapsed >= error.hard_ceiling - 0.5
    assert elapsed <= error.hard_ceiling + TERMINATE_GRACE_SECONDS + 2.0
    assert "hard ceiling reached" in str(error)
    assert error.hard_ceiling >= expected * 3
    assert "sends.jsonl:lines=" in str(error)
    assert error.group_gone


def test_output_growth_alone_resets_non_run_idle_window(tmp_path):
    child = _child(tmp_path, """
import sys
import time

for index in range(4):
    print(f"install-output-{index}", flush=True)
    print(f"install-warning-{index}", file=sys.stderr, flush=True)
    time.sleep(0.8)
""")
    result = run_monitored([sys.executable, str(child)], expected_seconds=2,
                           step="pip install")

    assert result.returncode == 0
    assert "install-output-3" in result.stdout
    assert "install-warning-3" in result.stderr


def test_caller_progress_probe_resets_idle_window(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_run, "host_load_factor", lambda: 1.0)
    child = _child(tmp_path, """
from pathlib import Path
import sys
import time

marker = Path(sys.argv[1])
for index in range(4):
    marker.write_text(str(index + 1), encoding="utf-8")
    time.sleep(0.4)
""")

    no_probe_marker = tmp_path / "without-probe.txt"
    with pytest.raises(EngineRunTimeout) as no_probe_timeout:
        run_monitored([sys.executable, str(child), str(no_probe_marker)], expected_seconds=1,
                      step="silent child without probe")
    assert "progress idle window expired" in str(no_probe_timeout.value)
    assert no_probe_timeout.value.seconds_since_progress >= no_probe_timeout.value.idle_window

    marker = tmp_path / "served-count.txt"

    def served_requests():
        return marker.read_text(encoding="utf-8") if marker.exists() else "0"

    started = time.monotonic()
    result = run_monitored([sys.executable, str(child), str(marker)], expected_seconds=1,
                           step="tape child", progress_probe=served_requests)
    elapsed = time.monotonic() - started

    assert result.returncode == 0
    assert served_requests() == "4"
    assert elapsed > no_probe_timeout.value.idle_window


def test_constant_progress_probe_expires_at_idle_window_with_value_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_run, "host_load_factor", lambda: 1.0)
    child = _child(tmp_path, "import time\ntime.sleep(60)\n")
    constant_value = "probe-value-" + "x" * 300
    started = time.monotonic()

    with pytest.raises(EngineRunTimeout) as caught:
        run_monitored([sys.executable, str(child)], expected_seconds=1, step="constant probe",
                      progress_probe=lambda: constant_value)

    elapsed = time.monotonic() - started
    error = caught.value
    assert error.stage == "constant probe"
    assert error.seconds_since_progress >= error.idle_window
    assert elapsed <= error.idle_window + TERMINATE_GRACE_SECONDS + 2.0
    assert error.last_probe_value == repr(constant_value)[:200]
    assert len(error.last_probe_value) == 200
    assert error.last_probe_value in str(error)
    assert error.progress_probe_error_type is None
    assert "progress idle window expired" in str(error)


def test_raising_progress_probe_is_evidence_not_a_monitor_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_run, "host_load_factor", lambda: 1.0)
    child = _child(tmp_path, "import time\ntime.sleep(60)\n")

    def raising_probe():
        raise ValueError("sensitive probe detail")

    with pytest.raises(EngineRunTimeout) as caught:
        run_monitored([sys.executable, str(child)], expected_seconds=1, step="raising probe",
                      progress_probe=raising_probe)

    error = caught.value
    assert error.stage == "progress_probe"
    assert error.progress_probe_error_type == "ValueError"
    assert error.last_probe_value is None
    assert "progress_probe_error_type=ValueError" in str(error)
    assert "sensitive probe detail" not in str(error)
    assert error.group_gone


def test_changing_progress_probe_cannot_extend_hard_ceiling(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_run, "host_load_factor", lambda: 1.0)
    child = _child(tmp_path, "import time\nwhile True:\n    time.sleep(0.01)\n")
    probe_calls = 0

    def changing_probe():
        nonlocal probe_calls
        probe_calls += 1
        return probe_calls

    started = time.monotonic()
    with pytest.raises(EngineRunTimeout) as caught:
        run_monitored([sys.executable, str(child)], expected_seconds=1, step="probe hard ceiling",
                      progress_probe=changing_probe)

    elapsed = time.monotonic() - started
    error = caught.value
    assert error.stage == "probe hard ceiling"
    assert error.hard_ceiling == 3.0
    assert elapsed >= error.hard_ceiling - 0.5
    assert elapsed <= error.hard_ceiling + TERMINATE_GRACE_SECONDS + 2.0
    assert error.seconds_since_progress < error.idle_window
    assert probe_calls > error.hard_ceiling
    assert "hard ceiling reached" in str(error)
    assert error.group_gone


def test_progress_probe_is_keyword_only_on_public_monitor_interfaces():
    for callable_object in (engine_run.EngineProcess.__init__, engine_run.start_monitored,
                            engine_run.run_monitored):
        parameter = inspect.signature(callable_object).parameters["progress_probe"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is None


def test_deadline_windows_scale_only_from_the_measured_expectation():
    assert deadline_windows(10, 1) == (10.0, 30.0)
    assert deadline_windows(10, 2) == (20.0, 60.0)


def _subprocess_aliases(tree: ast.AST) -> tuple[set[str], set[str]]:
    module_aliases = {"subprocess"}
    function_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            function_aliases.update(alias.asname or alias.name for alias in node.names
                                    if alias.name in SUBPROCESS_APIS)
    return module_aliases, function_aliases


def _scope_bindings(scope: ast.AST) -> dict[str, ast.AST]:
    body = getattr(scope, "body", ())
    pending = list(body) if isinstance(body, list) else []
    found: dict[str, ast.AST] = {}
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            targets = [node.target]
            value = node.value
        else:
            targets = []
            value = None
        for target in targets:
            if isinstance(target, ast.Name) and value is not None:
                found[target.id] = value
        pending.extend(ast.iter_child_nodes(node))
    return found


def _function_returns(function: ast.AST) -> list[ast.AST]:
    pending = list(getattr(function, "body", ()))
    returns = []
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Return) and node.value is not None:
            returns.append(node.value)
        pending.extend(ast.iter_child_nodes(node))
    return returns


def _command_tokens(node: ast.AST, scopes: list[ast.AST],
                    functions: dict[str, list[ast.AST]], seen: set[str] | None = None,
                    *, shell_text: bool = True) -> list[str | None]:
    seen = set() if seen is None else seen
    if isinstance(node, ast.Name):
        if node.id in seen:
            return []
        for scope in reversed(scopes):
            value = _scope_bindings(scope).get(node.id)
            if value is not None:
                return _command_tokens(value, scopes, functions, seen | {node.id},
                                       shell_text=shell_text)
        return [None]
    if isinstance(node, (ast.List, ast.Tuple)):
        tokens: list[str | None] = []
        for item in node.elts:
            if isinstance(item, ast.Starred):
                tokens.extend(_command_tokens(item.value, scopes, functions, seen, shell_text=False))
            elif isinstance(item, ast.Constant) and isinstance(item.value, str):
                tokens.append(item.value)
            elif isinstance(item, ast.Name):
                tokens.extend(_command_tokens(item, scopes, functions, seen, shell_text=False))
            else:
                tokens.append(None)
        return tokens
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if not shell_text:
            return [node.value]
        try:
            return shlex.split(node.value)
        except ValueError:
            return []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return (_command_tokens(node.left, scopes, functions, seen, shell_text=shell_text) +
                _command_tokens(node.right, scopes, functions, seen, shell_text=shell_text))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        function_key = f"function:{node.func.id}"
        if function_key in seen:
            return [None]
        expressions = [expression for function in functions.get(node.func.id, [])
                       for expression in _function_returns(function)]
        tokens: list[str | None] = []
        for expression in expressions:
            if tokens:
                tokens.append(None)
            tokens.extend(_command_tokens(expression, scopes, functions, seen | {function_key},
                                          shell_text=shell_text))
        if tokens:
            return tokens
    return [None]


def _is_subprocess_call(call: ast.Call, module_aliases: set[str],
                        function_aliases: set[str]) -> bool:
    function = call.func
    if isinstance(function, ast.Attribute):
        return (function.attr in SUBPROCESS_APIS and isinstance(function.value, ast.Name) and
                function.value.id in module_aliases)
    return isinstance(function, ast.Name) and function.id in function_aliases


def _starts_engine_run(tokens: list[str | None]) -> bool:
    for index, token in enumerate(tokens):
        if token == "-m" and tokens[index + 1:index + 3] == ["stateframe", "run"]:
            return True
        if token == "-m" and tokens[index + 1:index + 3] == ["stateframe", "resume"]:
            return True
        if token == "stateframe" and tokens[index + 1:index + 2] in (["run"], ["resume"]):
            return True
    return False


def _engine_subprocess_calls(source: str, relative_path: str) -> list[tuple[str, str]]:
    """Return the function and the place ("file:line") of each engine call."""
    tree = ast.parse(source, filename=relative_path)
    module_aliases, function_aliases = _subprocess_aliases(tree)
    functions: dict[str, list[ast.AST]] = {}
    for candidate in ast.walk(tree):
        if isinstance(candidate, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.setdefault(candidate.name, []).append(candidate)
    calls: list[tuple[str, str]] = []
    scopes: list[ast.AST] = [tree]

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            for decorator in node.decorator_list:
                self.visit(decorator)
            scopes.append(node)
            for statement in node.body:
                self.visit(statement)
            scopes.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            if _is_subprocess_call(node, module_aliases, function_aliases):
                argument = node.args[0] if node.args else next(
                    (keyword.value for keyword in node.keywords if keyword.arg in {"args", "command"}),
                    None,
                )
                if argument is not None and _starts_engine_run(
                    _command_tokens(argument, scopes, functions)
                ):
                    function = ".".join(scope.name for scope in scopes[1:]) or "<module>"
                    calls.append((function, f"{relative_path}:{node.lineno}"))
            self.generic_visit(node)

    Visitor().visit(tree)
    return calls


def _guard_scan(sources: dict[str, str], allowlist: dict[tuple[str, str], tuple[int, str]]):
    """Return all engine calls, the calls beyond the listed number, and entries with too few."""
    engine_calls: list[str] = []
    violations: list[str] = []
    found: Counter[tuple[str, str]] = Counter()
    for relative_path, source in sources.items():
        for function, place in _engine_subprocess_calls(source, relative_path):
            key = (relative_path, function)
            found[key] += 1
            engine_calls.append(place)
            if found[key] > allowlist.get(key, (0, ""))[0]:
                violations.append(place)
    missing = [f"{path}::{function} has {found[path, function]} of {count}"
               for (path, function), (count, _) in allowlist.items()
               if found[path, function] < count]
    return engine_calls, violations, missing


def test_real_engine_cli_subprocesses_use_the_shared_helper(capsys):
    sources = {
        path.relative_to(TESTS_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in TESTS_ROOT.rglob("*.py")
    }
    engine_calls, violations, missing = _guard_scan(sources, REAL_ENGINE_ALLOWLIST)
    scanned_files = len(sources)
    print(f"engine subprocess guard: expected=0 violations, scanned={scanned_files} files, "
          f"engine_calls={len(engine_calls)}, violated={len(violations)}")
    assert scanned_files > 0
    assert all(count > 0 and reason.strip() for count, reason in REAL_ENGINE_ALLOWLIST.values())
    assert not violations, "real engine subprocess bypasses helper: " + ", ".join(violations)
    assert not missing, "listed engine subprocess not found: " + ", ".join(missing)
    assert "expected=0 violations" in capsys.readouterr().out


def test_guard_flags_a_planted_bare_subprocess_run():
    source = '''
import subprocess
subprocess.run(["python", "-m", "stateframe", "run", "--repo", "repo"], timeout=240)
'''
    engine_calls, violations, _ = _guard_scan({"planted_violation.py": source}, {})

    assert len(engine_calls) == 1
    assert violations == engine_calls


def test_guard_resolves_a_local_command_factory():
    source = '''
import subprocess
def command():
    return ["python", "-m", "stateframe", "resume", "run-dir"]
subprocess.Popen(command())
'''
    engine_calls, violations, _ = _guard_scan({"command_factory.py": source}, {})

    assert len(engine_calls) == 1
    assert violations == engine_calls


LISTED_CALL = '''
import subprocess
def test_listed():
    subprocess.run(["python", "-m", "stateframe", "run", "--repo", "repo"], timeout=240)
'''
LISTED_ENTRY = {("listed.py", "test_listed"): (1, "ordinary call with a fixed limit")}


@pytest.mark.parametrize(("added", "line"), [
    ('    subprocess.Popen(["stateframe", "resume", "run-dir"])\n', 5),
    ('def test_new():\n    subprocess.run(["stateframe", "run", "--repo", "repo"])\n', 6),
], ids=["same_function", "other_function"])
def test_guard_flags_a_further_call_in_a_listed_file(added, line):
    assert _guard_scan({"listed.py": LISTED_CALL}, LISTED_ENTRY) == (["listed.py:4"], [], [])

    _, violations, missing = _guard_scan({"listed.py": LISTED_CALL + added}, LISTED_ENTRY)

    assert violations == [f"listed.py:{line}"]
    assert missing == []


@pytest.mark.parametrize("sources", [{"listed.py": "import subprocess\n"}, {}],
                         ids=["call_gone", "file_gone"])
def test_guard_flags_an_entry_without_its_call(sources):
    assert _guard_scan(sources, LISTED_ENTRY) == ([], [], ["listed.py::test_listed has 0 of 1"])


def test_line_counter_survives_a_resume_moving_the_journal_while_it_samples(monkeypatch, tmp_path):
    """A resume archives sends.jsonl; the monitor must report it gone, not stop the run."""
    journal = tmp_path / "sends.jsonl"
    journal.write_bytes(b"one\ntwo\n")
    counter = engine_run._LineCounter()
    assert counter.count(journal) == 2

    real_open = Path.open

    def open_after_the_move(self, *args, **kwargs):
        if self == journal and journal.exists():
            os.replace(journal, tmp_path / "archived.jsonl")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_after_the_move)
    assert counter.count(journal) == -1
    monkeypatch.undo()

    # The next attempt starts its own journal: counted from its first line, then only what is appended.
    journal.write_bytes(b"new\n")
    assert counter.count(journal) == 1
    with journal.open("ab") as stream:
        stream.write(b"more\npartial")
    assert counter.count(journal) == 2
