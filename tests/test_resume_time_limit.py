"""A run with --timeout resumes faithfully and keeps its time limit.

Model-facing limits contain only the declared allowance, so replayed requests remain byte
identical. The live seconds left are recorded privately beside each request and resume uses
that sidecar once replay ends.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from _journal import measurement_events, measurement_journal_paths
from _timeouts import scaled
import kernel_countdown_slot as countdown
from stateframe.replay_tape import (
    Replayer, recorded_countdown_seconds, recorded_time_left, with_recorded_countdown)
from stateframe.request_records import list_request_records, read_request_record
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, serve
from engine_run import run_monitored, start_monitored
from fixtures.process_signals import record_identity, signal_run_owned, signal_run_verified

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "src" / "stateframe" / "engine"


def _limits(seconds: str, decisions: int = 7) -> bytes:
    return json.dumps({"messages": [{"role": "user", "content": (
        "[CONTINUATION LIMITS | stateframe-continuation-limits/1] "
        f"model_decisions_remaining={decisions}; sandbox_seconds_remaining={seconds}; "
        "next_action_admission=allowed")}]}).encode()


RECORDED = _limits("10737.6 (about 179 minutes left, ~12 turns at your pace)")


def test_countdown_swap_moves_only_the_countdown():
    rebuilt = _limits("unbounded")
    assert rebuilt != RECORDED
    assert with_recorded_countdown(rebuilt, RECORDED) == RECORDED
    # Planted: any other difference stays visible after the swap.
    other = _limits("unbounded", decisions=6)
    assert with_recorded_countdown(other, RECORDED) != RECORDED
    # A different number of countdowns is not a countdown-only difference.
    assert with_recorded_countdown(rebuilt + rebuilt, RECORDED) is None
    assert with_recorded_countdown(b"no limits line", RECORDED) is None


def test_recorded_countdown_seconds_reads_the_last_finite_value():
    assert recorded_countdown_seconds(RECORDED) == 10737.6
    assert recorded_countdown_seconds(_limits("unbounded")) is None
    assert recorded_countdown_seconds(b"{}") is None


@pytest.mark.parametrize(("seconds", "now", "used", "expected_seconds", "expected_note"), (
    (0, 100.0, 0, 0.0, "about 0000 minutes left, ~---- turns"),
    (10**1000, 100.0, 0, 99999.9, "about 999+ minutes left, ~---- turns"),
    (60, 60.0, 1, 60.0, "about 0001 minutes left, ~0001 turns"),
    (60, 0.01, 1, 60.0, "about 0001 minutes left, ~999+ turns"),
))
def test_rendered_countdown_is_read_and_swapped(
    monkeypatch, seconds, now, used, expected_seconds, expected_note,
):
    monkeypatch.setattr(countdown.time, "monotonic", lambda: now)
    limits = SimpleNamespace(model_decisions_used=used, _time_left_clock_start=0.0,
                             _time_left_decisions_at_start=0)
    slot = countdown.render_time_slot(limits, seconds)
    assert expected_note in slot
    recorded = _limits(slot)
    assert recorded_countdown_seconds(recorded) == expected_seconds
    assert with_recorded_countdown(_limits("unbounded"), recorded) == recorded


def _tape(tmp_path: Path, request: bytes) -> list[dict]:
    request_path, response_path = tmp_path / "0001.request.json", tmp_path / "0001.response.json"
    request_path.write_bytes(request)
    response = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
    response_path.write_bytes(response)
    import hashlib
    return [{"send": 1, "request": str(request_path), "response": str(response_path),
             "response_sha256": hashlib.sha256(response).hexdigest()}]


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("recorded", (
    RECORDED,
    _limits("00060.0 (about 0001 minutes left, ~---- turns at your pace)"),
))
def test_replay_answers_a_rebuilt_request_whose_only_difference_is_the_countdown(
    tmp_path, strict, recorded,
):
    replayer = Replayer(_tape(tmp_path, recorded), strict=strict)
    assert replayer.answer(_limits("unbounded")) is not None
    assert replayer.diverged is None and replayer.cursor == 1


@pytest.mark.parametrize("strict", [False, True])
def test_replay_still_diverges_on_any_other_difference(tmp_path, strict):
    replayer = Replayer(_tape(tmp_path, RECORDED), strict=strict)
    assert replayer.answer(_limits("unbounded", decisions=6)) is None
    assert replayer.diverged is not None


@pytest.mark.parametrize("recorded", (
    RECORDED,
    _limits("99999.9 (about 999+ minutes left, ~999+ turns at your pace)"),
))
def test_pending_request_check_takes_the_recorded_countdown(tmp_path, recorded):
    pending = tmp_path / "0002.request.json"
    pending.write_bytes(recorded)
    replayer = Replayer([], pending={"send": 2, "request": str(pending)})
    assert replayer.answer(_limits("4000.0 (about 67 minutes left)")) is None
    assert replayer.diverged is None and replayer.pending_verified is not None
    planted = Replayer([], pending={"send": 2, "request": str(pending)})
    planted.answer(_limits("unbounded", decisions=6))
    assert planted.pending_mismatch


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("model_swap", [False, True])
@pytest.mark.parametrize("with_identity", [False, True])
def test_countdown_replay_accepts_only_permitted_normalization(
    tmp_path, strict, pending, model_swap, with_identity,
):
    recorded = json.dumps({"model": "original", **json.loads(RECORDED)}).encode()
    rebuilt = json.dumps({"model": "renamed" if model_swap else "original",
                          **json.loads(_limits("unbounded"))}).encode()
    item = _tape(tmp_path, recorded)[0]
    identity = {"url": "http://unit.invalid/v1/chat/completions", "model": "original"}
    if with_identity:
        item["endpoint_identity"] = identity
    replayer = Replayer(
        [] if pending else [item], strict=strict, pending=item if pending else None,
        model_swap={"served": "renamed", "recorded": ["original"]} if model_swap else None,
    )
    response = replayer.answer(rebuilt, endpoint_identity=identity if with_identity else None)
    assert replayer.diverged is None
    assert not replayer.pending_mismatch
    if pending:
        assert response is None
        assert replayer.pending_verified is not None
        assert replayer.pending_verified["send"] == item["send"]
    else:
        assert response == Path(item["response"]).read_bytes()
        assert replayer.cursor == 1


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("difference", ["url", "model", "missing_identity", "content", "unapproved_model"])
def test_countdown_replay_keeps_endpoint_model_and_content_guards(
    tmp_path, strict, pending, difference,
):
    recorded = json.dumps({"model": "original", **json.loads(RECORDED)}).encode()
    rebuilt = json.dumps({
        "model": "unapproved" if difference == "unapproved_model" else "renamed",
        **json.loads(_limits("unbounded", decisions=6 if difference == "content" else 7)),
    }).encode()
    item = _tape(tmp_path, recorded)[0]
    identity = {"url": "http://unit.invalid/v1/chat/completions", "model": "original"}
    item["endpoint_identity"] = identity
    actual_identity = dict(identity)
    if difference in {"url", "model"}:
        actual_identity[difference] = "different"
    replayer = Replayer(
        [] if pending else [item], strict=strict, pending=item if pending else None,
        model_swap={"served": "renamed", "recorded": ["original"]},
    )
    assert replayer.answer(
        rebuilt, endpoint_identity=None if difference == "missing_identity" else actual_identity,
    ) is None
    assert replayer.diverged is not None
    assert replayer.pending_verified is None
    if pending:
        assert replayer.pending_mismatch
    else:
        assert replayer.cursor == 0 and not replayer.active


def test_resumed_time_prefers_the_in_flight_request(tmp_path):
    from stateframe.resume import _resumed_time

    first, last, in_flight = (tmp_path / name for name in ("1.json", "2.json", "3.json"))
    first.write_bytes(_limits("600.0 (about 10 minutes left)"))
    last.write_bytes(_limits("420.0 (about 7 minutes left)"))
    in_flight.write_bytes(_limits("400.0 (about 7 minutes left)"))
    tape = [{"request": str(first)}, {"request": str(last)}]
    assert _resumed_time(tape, {"request": str(in_flight)}, tmp_path) == {
        "seconds_left": 400.0, "time_allowance_seconds": 600.0}
    assert _resumed_time(tape, None, tmp_path)["seconds_left"] == 420.0
    unbounded = tmp_path / "u.json"
    unbounded.write_bytes(_limits("unbounded"))
    assert _resumed_time([{"request": str(unbounded)}], None, tmp_path) == {}


def test_resumed_deadline_overrides_every_budget(monkeypatch):
    sys.path.insert(0, str(ENGINE))
    import kernel_read_fixes

    monkeypatch.setattr(kernel_read_fixes, "_RESUMED_DEADLINE_MONOTONIC", None)
    budget = kernel_read_fixes.ContinuationLimits(10, sandbox_deadline_monotonic=None)
    assert budget._sandbox_seconds_remaining(now=100.0) is None
    kernel_read_fixes.resume_sandbox_deadline(250.0, now=100.0)
    assert budget._sandbox_seconds_remaining(now=150.0) == 200.0
    with pytest.raises(ValueError):
        kernel_read_fixes.resume_sandbox_deadline(float("nan"))


def test_resume_keeps_the_run_time_limit_unless_one_is_given():
    from stateframe.runner import RunOptions, _apply_resumed_time_limit

    def options():
        return RunOptions(repo=Path("."), task="t", endpoint=None)  # type: ignore[arg-type]

    lines: list[str] = []
    kept = options()
    resume = {"seconds_left": 400.0, "time_allowance_seconds": 600.0}
    _apply_resumed_time_limit(kept, resume, 1000.0, None, lines.append)
    assert kept.timeout_s == 600.0 and kept._deadline == 1600.0
    assert "400s left" in lines[0] and resume["seconds_left"] == 400.0
    given = options()
    resume = {"seconds_left": 400.0, "time_allowance_seconds": 600.0}
    _apply_resumed_time_limit(given, resume, 1000.0, 90.0, lines.append)
    assert "seconds_left" not in resume and given._deadline is None


@pytest.mark.parametrize(("override", "expected"), [(None, 12), (5.0, 5)])
def test_resume_enforces_configuration_deadline_before_first_request(tmp_path, monkeypatch, override, expected):
    from stateframe import runner
    from stateframe.config.resolver import resolve
    from stateframe.engine import kernel_request_auth_identity

    repo, run_dir = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    run_dir.mkdir()
    path = tmp_path / "operator.toml"
    path.write_text("run_timeout_seconds = 12\n")
    record = json.loads(json.dumps(runner._configuration_record(
        resolve({}, {}, repo, tmp_path, path, library=True))))
    spec = {"repo": str(repo), "chat_url": "http://localhost/v1/chat/completions", "model": "test",
            "environment": {}, "configuration": record, "public_row": {}}
    (run_dir / "spec.json").write_text(json.dumps(spec))
    monkeypatch.setattr(runner.resume_module, "assess", lambda *args, **kwargs: {"max_turns": 1, "spec": spec})
    monkeypatch.setattr(kernel_request_auth_identity, "protected_home_identity", lambda *a, **kw: {})
    monkeypatch.setattr(runner.time, "monotonic", lambda: 100.0)

    class ReachedDeadlineSetup(Exception):
        pass

    def check_deadline(options):
        assert options.timeout_s == expected
        assert options._deadline == 100 + expected
        raise ReachedDeadlineSetup

    monkeypatch.setattr(runner, "_wall_deadline", check_deadline)
    with pytest.raises(ReachedDeadlineSetup):
        runner.resume_run(run_dir, timeout_s=override)


@pytest.mark.parametrize("last_send", ["completed", "pending", "failed", "archived"])
def test_resume_uses_newer_countdown_before_arming_deadline(tmp_path, monkeypatch, last_send):
    from stateframe import profiles, runner
    from stateframe.config.resolver import resolve
    from stateframe.engine import kernel_request_auth_identity

    run = tmp_path / "run"
    parent = run / "parent"
    parent.mkdir(parents=True)
    config = tmp_path / "operator.toml"
    config.write_text("run_timeout_seconds = 12\n")
    record = runner._configuration_record(resolve({}, {}, tmp_path, tmp_path, config, library=True))
    spec = {"schema": "stateframe-run/1", "repo": str(tmp_path), "parent_snapshot": str(parent),
            "chat_url": "http://localhost/v1/chat/completions", "model": "test", "max_turns": 10,
            "environment": {}, "engine_source": profiles.engine_source_summary(), "public_row": {},
            "configuration": record}
    (run / "spec.json").write_text(json.dumps(spec))
    wire = run / "wire"
    wire.mkdir()
    # A resume with --timeout 120 recorded a sidecar with 100 seconds left.
    (wire / "0001.request.json").write_bytes(_limits("12.0 (about 0 minutes left)"))
    (wire / "0001.time-left.json").write_text(json.dumps({"seconds_left": 100, "time_allowance_seconds": 120}))
    if last_send == "completed":
        (wire / "0001.response.json").write_text(json.dumps({"choices": [{"message": {"content": "ok"}}]}))
    elif last_send in ("failed", "archived"):
        (wire / "0001.error.txt").write_text("provider request failed\n")
    assess = runner.resume_module.assess
    if last_send == "archived":
        runner.resume_module.archive_attempt(assess(run), ENGINE, use_checkpoint=False)

    now = 100.0

    def assess_with_elapsed_setup(*args, **kwargs):
        nonlocal now
        state = assess(*args, **kwargs)
        now += 13
        return state

    class ReachedEndpointSetup(Exception):
        pass

    def check_deadline(options):
        assert options.timeout_s == 120
        assert runner._remaining(options) == 107
        raise ReachedEndpointSetup

    monkeypatch.setattr(runner.resume_module, "assess", assess_with_elapsed_setup)
    monkeypatch.setattr(kernel_request_auth_identity, "protected_home_identity", lambda *a, **kw: {})
    monkeypatch.setattr(runner.time, "monotonic", lambda: now)
    monkeypatch.setattr(runner, "_check_engine_python", check_deadline)
    with pytest.raises(ReachedEndpointSetup):
        runner.resume_run(run)


@pytest.mark.parametrize("stop_at_archive", [False, True], ids=["before-provisioning", "after-archive"])
@pytest.mark.parametrize("had_request", [False, True], ids=["empty-run", "prior-countdown"])
def test_resume_persists_timeout_override_before_first_request(
    tmp_path, monkeypatch, stop_at_archive, had_request,
):
    from stateframe import profiles, runner, shell_host
    from stateframe.config.resolver import resolve
    from stateframe.engine import kernel_checkpoint, kernel_request_auth_identity

    run = tmp_path / "run"
    parent = run / "parent"
    parent.mkdir(parents=True)
    config = tmp_path / "operator.toml"
    config.write_text("run_timeout_seconds = 12\n")
    record = runner._configuration_record(resolve({}, {}, tmp_path, tmp_path, config, library=True))
    spec = {"schema": "stateframe-run/1", "repo": str(tmp_path), "parent_snapshot": str(parent),
            "chat_url": "http://localhost/v1/chat/completions", "model": "test", "max_turns": 10,
            "environment": {}, "engine_source": profiles.engine_source_summary(), "public_row": {},
            "configuration": record, "run_identity_seed": "a" * 32}
    spec_path = run / "spec.json"
    spec_path.write_text(json.dumps(spec))
    if had_request:
        wire = run / "wire"
        wire.mkdir()
        _tape(wire, _limits("8.0 (about 0 minutes left)"))
        (wire / "0001.time-left.json").write_text(json.dumps({"seconds_left": 8, "time_allowance_seconds": 12}))

    archive_attempt = runner.resume_module.archive_attempt

    def interrupt_before_request(*args, **kwargs):
        raise InterruptedError("stopped before writing a request")

    def interrupt_after_archive(*args, **kwargs):
        archive_attempt(*args, **kwargs)
        interrupt_before_request()

    monkeypatch.setattr(kernel_checkpoint, "recorded_home_identity", lambda spec: {})
    monkeypatch.setattr(kernel_request_auth_identity, "protected_home_identity", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "_check_engine_python", lambda options: None)
    monkeypatch.setattr(runner, "_provider_model", lambda *args: {})
    monkeypatch.setattr(runner, "check_slot_context", lambda *args: None)
    monkeypatch.setattr(shell_host, "provision", interrupt_before_request)
    if stop_at_archive:
        monkeypatch.setattr(runner.resume_module, "archive_attempt", interrupt_after_archive)
    with pytest.raises(InterruptedError, match="stopped before writing a request"):
        runner.resume_run(run, timeout_s=120)
    assert json.loads(spec_path.read_bytes())["resume"]["attempt"] == 2
    assert not (run / "wire").exists()

    now = 100.0
    assess = runner.resume_module.assess

    def assess_with_elapsed_setup(*args, **kwargs):
        nonlocal now
        state = assess(*args, **kwargs)
        now += 13
        return state

    def check_deadline(options):
        assert options.timeout_s == 120
        assert runner._remaining(options) == 107

    monkeypatch.setattr(runner.resume_module, "assess", assess_with_elapsed_setup)
    monkeypatch.setattr(runner.time, "monotonic", lambda: now)
    monkeypatch.setattr(runner, "_check_engine_python", check_deadline)
    for attempt in (3, 4):
        with pytest.raises(InterruptedError, match="stopped before writing a request"):
            runner.resume_run(run)
        saved = json.loads(spec_path.read_bytes())
        assert saved["resume"]["attempt"] == attempt
        assert saved["resume"]["time_allowance_seconds"] == 120
        assert "seconds_left" not in saved["resume"]
        assert saved["configuration"]["values"]["run_timeout_seconds"] == 12


def test_resume_keeps_configured_timeout_after_first_send_fails(tmp_path):
    from stateframe import profiles, resume

    run = tmp_path / "run"
    parent = run / "parent"
    parent.mkdir(parents=True)
    spec = {"schema": "stateframe-run/1", "repo": str(tmp_path), "parent_snapshot": str(parent),
            "chat_url": "http://localhost/v1/chat/completions", "model": "test", "max_turns": 10,
            "environment": {}, "engine_source": profiles.engine_source_summary(), "public_row": {},
            "configuration": {"values": {"run_timeout_seconds": 12}}}
    (run / "spec.json").write_text(json.dumps(spec))
    wire = run / "wire"
    wire.mkdir()
    (wire / "0001.request.json").write_bytes(_limits("00012.0 (about 0000 minutes left, ~---- turns)"))
    (wire / "0001.time-left.json").write_text(json.dumps({"seconds_left": 8, "time_allowance_seconds": 12}))
    (wire / "0001.error.txt").write_text("provider request failed\n")

    for attempt in (1, 2):
        state = resume.assess(run)
        assert state["tape_count"] == 0
        assert resume.archive_attempt(state, ENGINE, use_checkpoint=False) == run / "attempts" / str(attempt)
        saved = json.loads((run / "spec.json").read_bytes())["resume"]
        assert saved["tape"] == [] and "pending" not in saved
        assert saved["seconds_left"] == 8
        assert saved["time_allowance_seconds"] == 12


class _StopAtThirdRequest(Script):
    """Answers two requests, then holds the third until the test kills the engine."""

    def __init__(self):
        super().__init__(json.loads((ROOT / "examples/discount_bug.script.json").read_text()))
        self.waiting = threading.Event()
        self.release = threading.Event()

    def next_call(self, offered):
        if self.position == 2 and not self.release.is_set():
            self.waiting.set()
            if not self.release.wait(scaled(120)):
                raise TimeoutError("held request was not released")
            raise ScriptStepUnavailable("request interrupted before a response")
        return super().next_call(offered)


def _events(run: Path) -> list[dict]:
    return measurement_events(run)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("checkpoint", ["on", "off"])
def test_timeout_run_killed_mid_run_resumes_faithfully(tmp_path, checkpoint):
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    run = tmp_path / "run"
    script = _StopAtThirdRequest()
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "STATEFRAME_CHECKPOINT": checkpoint}
    process = None
    try:
        launched_after = time.time()
        process = start_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Fix the pricing code so the tests pass.", "--profile", "r2hc3", "--endpoint", endpoint,
             "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
             "--max-turns", "16", "--timeout", "3600", "--quiet"],
            env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            run_dir=run, expected_seconds=scaled(600), step="time-limit interrupted run",
            watch_paths=(run / "checkpoints",))
        while not script.waiting.wait(0.5):
            assert process.poll() is None, "run ended before its third request"
        original_paths = sorted((run / "wire").glob("*.request.json"))
        original = [path.read_bytes() for path in original_paths]
        assert len(original) == 3  # two answered, the third in flight
        original_time_left = [recorded_time_left(path) for path in original_paths]
        assert all(value is not None and 0 < value <= 3600 for value in original_time_left)
        assert all(b"sandbox_seconds_remaining=limited (wall allowance 3600s);" in body
                   for body in original)
        assert all(recorded_countdown_seconds(body) is None for body in original)
        children = subprocess.check_output(["pgrep", "-P", str(process.pid)], text=True).split()
        assert len(children) == 1, children
        child = int(children[0])
        identity = record_identity(child, launched_after=launched_after,
                                   command_fragment="_child.py")
        # Checkpoint-off runs have no save event to wait for.
        signal_run_verified(run, child, identity, signal.SIGKILL,
                            deadline=time.monotonic() + scaled(120),
                            what="time-limit resume interruption",
                            require_checkpoint_saved=checkpoint == "on")
        script.release.set()
        process.communicate(timeout=scaled(120))
        # The stopped run keeps its resume state, but its records are already sealed; the resume
        # below must rebuild every request byte for byte from that layout.
        stopped = run / "worker/measurement-runs"
        assert [path.name for path in measurement_journal_paths(run)] == ["events.jsonl.xz"]
        assert not list(stopped.glob("*/blobs/*.zlib"))
        stopped_requests = {name: read_request_record(run, name) for name in list_request_records(run)}
        assert stopped_requests and not list((run / "requests").glob("*.json"))
        assert (run / "checkpoints/LATEST").is_file() == (checkpoint == "on")
        resumed = run_monitored([sys.executable, "-m", "stateframe", "resume", str(run),
                                 "--endpoint", endpoint], env=environment,
                                capture_output=True, text=True, expected_seconds=scaled(600))
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        script.assert_consumed()
    finally:
        script.release.set()
        if process is not None and process.poll() is None:
            # Failure cleanup may precede any completed checkpoint.
            signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic(),
                             what="time-limit run cleanup", require_checkpoint_saved=False,
                             group=True)
            process.communicate(timeout=scaled(10))
        server.shutdown()
        server.server_close()

    assert "time limit: this run's --timeout continues" in resumed.stdout
    assert "time limit: none" not in resumed.stdout
    assert not (run / "checkpoint-refused.json").exists()
    assert not (run / "resume-divergence.json").exists()
    # The stopped attempt's sealed records move to its archive and never mix with the new attempt's.
    archive = run / "attempts/1"
    assert {name: read_request_record(archive, name)
            for name in list_request_records(archive)} == stopped_requests
    assert len(list_request_records(run)) == len(list((run / "wire").glob("*.request.json")))
    rebuilt = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
    # Every recorded request, including the in-flight one, is rebuilt byte for byte. Timing is
    # available in the sidecar and never needs to be inserted into model-facing bytes.
    # Both resume paths number the new attempt's sends from 1, so send N pairs with send N.
    replayed = rebuilt[:len(original)]
    assert len(replayed) == len(original)
    for before, after in zip(original, replayed):
        assert after == before
    spec = json.loads((run / "spec.json").read_text())
    seconds_left = spec["resume"]["seconds_left"]
    assert 0 < seconds_left <= 3600
    kinds = [event.get("kind") for event in _events(run)]
    assert "checkpoint_unfaithful" not in kinds and "replay_diverged" not in kinds
    # Requests built after replay show the resumed time, never more than what was left.
    live_paths = sorted((run / "wire").glob("*.request.json"))[len(replayed):]
    live = [recorded_time_left(path) for path in live_paths]
    assert live and all(value is not None and value <= seconds_left for value in live)


class _StopTwice(Script):
    """Holds the third request, then after a resume the fourth, until the test stops the engine."""

    def __init__(self):
        super().__init__(json.loads((ROOT / "examples/discount_bug.script.json").read_text()))
        self.holds = {position: (threading.Event(), threading.Event()) for position in (2, 3)}

    def next_call(self, offered):
        waiting, release = self.holds.get(self.position, (None, None))
        if waiting is not None and not release.is_set():
            waiting.set()
            if not release.wait(scaled(120)):
                raise TimeoutError("held request was not released")
            raise ScriptStepUnavailable("request interrupted before a response")
        return super().next_call(offered)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("checkpoint", ["on", "off"])
def test_a_run_stopped_twice_resumes_from_sealed_records_each_time(tmp_path, checkpoint):
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    run = tmp_path / "run"
    script = _StopTwice()
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "STATEFRAME_CHECKPOINT": checkpoint}
    program = [sys.executable, "-m", "stateframe"]
    resume_command = [*program, "resume", str(run), "--endpoint", endpoint]
    commands = ([*program, "run", "--repo", str(repo), "--task", "Fix the pricing code so the tests pass.",
                 "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted", "--run-dir", str(run),
                 "--test-python", sys.executable, "--max-turns", "16", "--quiet"], resume_command)
    process, stopped = None, []
    try:
        for command, (waiting, release) in zip(commands, script.holds.values(), strict=True):
            launched_after = time.time()
            process = start_monitored(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, run_dir=run, expected_seconds=scaled(600), step="run stopped twice",
                                      watch_paths=(run / "checkpoints",))
            while not waiting.wait(0.5):
                assert process.poll() is None, "run ended before the held request"
            wire = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
            child, = subprocess.check_output(["pgrep", "-P", str(process.pid)], text=True).split()
            identity = record_identity(int(child), launched_after=launched_after, command_fragment="_child.py")
            signal_run_verified(run, int(child), identity, signal.SIGKILL,
                                deadline=time.monotonic() + scaled(120), what="repeated stop",
                                require_checkpoint_saved=checkpoint == "on")
            release.set()
            process.communicate(timeout=scaled(120))
            assert [path.name for path in measurement_journal_paths(run)] == ["events.jsonl.xz"]
            records = {name: read_request_record(run, name) for name in list_request_records(run)}
            assert records and not list((run / "requests").glob("*.json"))
            stopped.append((wire, records))
        resumed = run_monitored(resume_command, env=environment, capture_output=True, text=True,
                                expected_seconds=scaled(600))
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        script.assert_consumed()
    finally:
        for _waiting, release in script.holds.values():
            release.set()
        if process is not None and process.poll() is None:
            signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic(),
                             what="repeated stop cleanup", require_checkpoint_saved=False, group=True)
            process.communicate(timeout=scaled(10))
        server.shutdown()
        server.server_close()

    assert not (run / "checkpoint-refused.json").exists()
    assert not (run / "resume-divergence.json").exists()
    first, second = stopped
    final = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
    assert len(first[0]) == 3 and len(second[0]) == 4
    assert second[0][:3] == first[0] and final == second[0]  # the script ends with the fourth request
    for attempt, (_wire, records) in enumerate(stopped, 1):
        archive = run / f"attempts/{attempt}"
        assert {name: read_request_record(archive, name) for name in list_request_records(archive)} == records
