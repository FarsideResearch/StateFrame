"""A shell call among several calls of one reply, driven through the real worker loop on both shipped profiles.

The engine runs as a child process against a scripted local endpoint (no provider). Each test asserts on the
journal, the workspace and the receipts that the next built request carries.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import enginecheck
import pytest
from _journal import measurement_events
from _timeouts import scaled
from engine_run import run_monitored
from enginecheck import Scenario, Trace, _engine_environment, _write_repo, run
from enginecheck.resume import (
    _document,
    _engine_arguments,
    _Progress,
    interrupt_in_flight,
)

from stateframe import scripted_endpoint
from stateframe.scripted_endpoint import Script, serve

pytestmark = pytest.mark.host_sandbox

FILES = {
    "pkg/__init__.py": b"",
    "pkg/alpha.py": b"ALPHA = 1\n",
    "pkg/beta.py": b"BETA = 1\n",
    "tests/test_pkg.py": b"from pkg.beta import BETA\n\n\ndef test_beta():\n    assert BETA in (1, 2)\n",
}
TASK = "Update ALPHA and BETA to 2 in their modules."
CLI = ("--no-web", "--no-project-hooks", "--no-run-environment")


@pytest.fixture(params=["hosted", "r2hc3"])
def profile(request, monkeypatch) -> str:
    if request.param == "hosted":
        base = scripted_endpoint.make_handler

        def with_large_slot(script):
            class Handler(base(script)):
                def do_GET(self):  # http.server API
                    # The hosted profile verifies its 262144-token setting against the live slot.
                    if self.path.rstrip("/") != "/props":
                        return super().do_GET()
                    return self._send(200, {"default_generation_settings": {"n_ctx": 262144},
                                            "model_path": "scripted-endpoint"})
            return Handler

        monkeypatch.setattr(scripted_endpoint, "make_handler", with_large_slot)
    return request.param


def call(tool: str, **arguments) -> dict:
    return {"tool": tool, "arguments": arguments}


def shell(command: str, **arguments) -> dict:
    return call("shell", command=command, **arguments)


def replace(path: str, old: str, new: str) -> dict:
    return call("str_replace", path=path, old_str=old, new_str=new)


GOOD_ALPHA = replace("pkg/alpha.py", "ALPHA = 1", "ALPHA = 2")
GOOD_BETA = replace("pkg/beta.py", "BETA = 1", "BETA = 2")
BAD_ALPHA = replace("pkg/alpha.py", "ALPHA = 99", "ALPHA = 2")
LAST_READ = call("read", path="pkg/alpha.py")
MARK = shell("cat pkg/alpha.py; echo second-$((40+2))")


def batch(*calls: dict) -> dict:
    head, *rest = calls
    return {**head, "also": rest}


READS = batch(LAST_READ, call("read", path="pkg/beta.py"))


def scenario(profile: str, *calls: dict, flags: tuple[str, ...] = ()) -> Scenario:
    # The later --profile wins over the one the driver passes first.
    return Scenario(files=FILES, task=TASK, steps=[READS, batch(*calls), LAST_READ],
                    max_turns=2 + len(calls) + 1,  # stop once the last read is answered
                    cli_args=("--profile", profile, *CLI, *flags))


def drive(tmp_path: Path, profile: str, *calls: dict, flags: tuple[str, ...] = ()) -> Trace:
    return run(scenario(profile, *calls, flags=flags), tmp_path)


def closed(events: list[dict]) -> list[tuple[str, str, str]]:
    """(tool, result, observation) of the calls after the two opening reads."""
    rows = [event["record"] for event in events
            if event["kind"] == "action_outcome_closed" and "tool" in event["record"]]
    return [(row["tool"], row["result"], row["observation"]) for row in rows][2:]


def ran(events: list[dict]) -> list[str]:
    """Tools of the closed calls after the two opening reads, in order; a long check record has no tool name."""
    names = {event["tool_call"]["id"]: event["tool_call"]["function"]["name"] for event in events
             if event["kind"] == "native_batch_action_selected"}
    return [names[event["tool_call_id"]] for event in events if event["kind"] == "native_batch_action_closed"][2:]


def results(trace: Trace, count: int) -> list[tuple[str, str]]:
    return [(tool, result) for tool, result, _text in closed(trace.events)[:count]]


def source(trace: Trace, path: str) -> str:
    return (trace.run_dir / "workspace" / path).read_text()


def receipt(trace: Trace, number: int, tool: str) -> str:
    """The line of the batch receipt panel for one call of the second reply."""
    lines = [line for message in trace.request_json[2]["messages"]
             for line in str(message.get("content")).splitlines() if line.startswith(f"call {number} {tool}")]
    assert lines, [message.get("content") for message in trace.request_json[2]["messages"]][-3:]
    return lines[-1]


def assert_no_refusal(trace: Trace) -> None:
    """Every call of the second reply was selected in order, with no model call in between."""
    assert not [event for event in trace.events if event["kind"] in {
        "continuation_transition_rejected", "native_batch_calls_held", "native_batch_discarded"}]
    received = [event for event in trace.events if event["kind"] == "native_batch_received"]
    chosen = [event["batch_index"] for event in trace.events if event["kind"] == "native_batch_action_selected"
              and event["origin_request_id"] == received[1]["request_id"]]
    assert chosen == list(range(received[1]["batch_size"]))


def test_shell_after_a_read_runs(tmp_path, profile):
    trace = drive(tmp_path, profile, LAST_READ, MARK)
    assert closed(trace.events)[1][0] == "shell"
    assert "ALPHA = 1\nsecond-42" in closed(trace.events)[1][2]
    assert_no_refusal(trace)


def test_shell_after_an_edit_sees_the_edit(tmp_path, profile):
    trace = drive(tmp_path, profile, GOOD_ALPHA, MARK)
    assert results(trace, 2) == [("str_replace", "APPLIED"), ("shell", "NO_OP")]
    assert "ALPHA = 2\nsecond-42" in closed(trace.events)[1][2]
    assert "second-42" in json.dumps(trace.request_json[2]["messages"])
    assert_no_refusal(trace)


def test_two_shell_calls_run_in_order(tmp_path, profile):
    trace = drive(tmp_path, profile, shell("echo one > made.txt"), shell("cat made.txt; echo two"))
    assert results(trace, 2) == [("shell", "APPLIED"), ("shell", "NO_OP")]
    assert "one\ntwo" in closed(trace.events)[1][2]
    assert_no_refusal(trace)


def test_edits_after_a_shell_call_run(tmp_path, profile):
    trace = drive(tmp_path, profile, shell("echo one > made.txt"), GOOD_ALPHA, MARK, GOOD_BETA)
    assert results(trace, 4) == [("shell", "APPLIED"), ("str_replace", "APPLIED"), ("shell", "NO_OP"),
                                 ("str_replace", "APPLIED")]
    assert source(trace, "pkg/alpha.py") == "ALPHA = 2\n" and source(trace, "pkg/beta.py") == "BETA = 2\n"
    assert_no_refusal(trace)


def test_edit_of_a_file_the_shell_changed_applies_when_its_text_is_there_once(tmp_path, profile):
    trace = drive(tmp_path, profile, shell("echo '# note' >> pkg/alpha.py"), GOOD_ALPHA, GOOD_BETA, MARK,
                  shell("echo '# more' >> pkg/alpha.py"),
                  call("str_replace", path="pkg/alpha.py", old_str="# note", new_str="# NOTE"))
    assert [row[1] for row in results(trace, 6)] == ["APPLIED", "APPLIED", "APPLIED", "NO_OP", "APPLIED", "APPLIED"]
    assert source(trace, "pkg/alpha.py") == "ALPHA = 2\n# NOTE\n# more\n"
    assert source(trace, "pkg/beta.py") == "BETA = 2\n"
    assert "pkg/alpha.py had changed since your last read" in closed(trace.events)[1][2]
    assert_no_refusal(trace)


@pytest.mark.parametrize("command", ["echo 'ALPHA = 7' > pkg/alpha.py", "echo 'ALPHA = 1' >> pkg/alpha.py"],
                         ids=["old-text-gone", "old-text-twice"])
def test_edit_of_a_file_the_shell_changed_is_refused_when_its_text_is_not_there_once(tmp_path, profile, command):
    trace = drive(tmp_path, profile, shell(command), GOOD_BETA, GOOD_ALPHA)
    assert closed(trace.events)[1][:2] == ("str_replace", "APPLIED")
    assert closed(trace.events)[2][1] != "APPLIED"
    assert source(trace, "pkg/beta.py") == "BETA = 2\n" and "ALPHA = 2" not in source(trace, "pkg/alpha.py")
    assert "pkg/alpha.py changed since your last read" in closed(trace.events)[2][2]


def test_shell_after_a_rejected_edit_is_held(tmp_path, profile):
    trace = drive(tmp_path, profile, BAD_ALPHA, MARK)
    assert "shell" not in [row[0] for row in closed(trace.events)]
    line = receipt(trace, 1, "shell")
    assert "NOT_RUN(" in line and "call 0 (str_replace pkg/alpha.py) was not applied" in line


@pytest.mark.parametrize("first", [
    call("run_tests", target="tests/test_pkg.py"),
    call("run_tests", target="tests/test_pkg.py::test_gone"),
    call("read", path="pkg/alpha.py", start_line=900, end_line=910),
    call("git", args=["push"]),
], ids=["check", "unknown-check", "read-out-of-range", "refused-git"])
def test_shell_after_a_call_that_cannot_change_files_runs_even_if_that_call_failed(tmp_path, profile, first):
    trace = drive(tmp_path, profile, first, MARK)
    assert ran(trace.events)[:2] == [first["tool"], "shell"]
    text, = [row[2] for row in closed(trace.events) if row[0] == "shell"]
    assert "second-42" in text
    assert_no_refusal(trace)


# --- what an earlier shell call left behind decides ---------------------------------------------------

@pytest.mark.parametrize("command", ["grep nothing pkg/alpha.py", "echo checked; exit 3"])
def test_nonzero_exit_without_a_changed_file_does_not_hold(tmp_path, profile, command):
    trace = drive(tmp_path, profile, shell(command), MARK, GOOD_ALPHA)
    assert results(trace, 3) == [("shell", "NO_OP"), ("shell", "NO_OP"), ("str_replace", "APPLIED")]
    assert ("exit 1 |" if command.startswith("grep") else "exit 3 |") in closed(trace.events)[0][2]
    assert_no_refusal(trace)


def assert_held(trace: Trace, *reason: str) -> None:
    """Only the first shell call of [shell, shell, edit] ran, and both receipts say why."""
    assert [row[0] for row in closed(trace.events)[:2]] == ["shell", "read"]  # the read is the next reply
    assert source(trace, "pkg/beta.py") == "BETA = 1\n"
    for line in (receipt(trace, 1, "shell"), receipt(trace, 2, "str_replace pkg/beta.py")):
        assert "NOT_RUN(" in line and "call 0 (shell)" in line
        for part in reason:
            assert part in line, line


def test_nonzero_exit_with_a_changed_file_holds(tmp_path, profile):
    trace = drive(tmp_path, profile, shell("echo half > made.txt; exit 3"), MARK, GOOD_BETA)
    assert_held(trace, "exit code 3", "changed")
    assert source(trace, "made.txt") == "half\n"


def test_time_limit_holds(tmp_path, profile):
    trace = drive(tmp_path, profile, shell("sleep 60", timeout_seconds=1), MARK, GOOD_BETA)
    assert_held(trace, "time limit")


def test_time_limit_with_a_changed_file_holds(tmp_path, profile):
    trace = drive(tmp_path, profile, shell("echo half > made.txt; sleep 60", timeout_seconds=1), MARK, GOOD_BETA)
    assert_held(trace, "time limit")


def test_killed_command_holds(tmp_path, profile):
    trace = drive(tmp_path, profile, shell("kill -9 $$"), MARK, GOOD_BETA)
    assert_held(trace, "killed", "exit code")


@pytest.mark.parametrize("command,flags", [
    ("touch made.txt", ("--shell", "read-only")), ("touch made.txt", ("--shell-deny", "touch"))],
    ids=["read-only", "denied-program"])
def test_refused_command_holds(tmp_path, profile, command, flags):
    trace = drive(tmp_path, profile, shell(command), MARK, GOOD_BETA, flags=flags)
    assert_held(trace, "refused")
    assert not (trace.run_dir / "workspace/made.txt").exists()


def test_read_and_check_after_a_failed_shell_call_still_run(tmp_path, profile):
    trace = drive(tmp_path, profile, shell("echo half > made.txt; exit 3"), MARK,
                  call("run_tests", target="tests/test_pkg.py"), call("read", path="made.txt"))
    assert ran(trace.events)[:3] == ["shell", "run_tests", "read"]


# --- permissions, done, resume ------------------------------------------------------------------------

def test_queued_shell_keeps_its_own_permission_check(tmp_path, profile):
    trace = drive(tmp_path, profile, LAST_READ, shell("touch made.txt"), flags=("--shell", "read-only"))
    assert closed(trace.events)[1][:2] == ("shell", "REFUSED")
    assert "READ_ONLY_POLICY" in closed(trace.events)[1][2]
    assert not (trace.run_dir / "workspace/made.txt").exists()


def test_shell_switched_off_stays_off_in_a_batch(tmp_path, profile, monkeypatch):
    class OffersShell(Script):
        """A model can name a tool that is not offered; the script must be able to do so too."""

        def next_call(self, offered):
            return super().next_call([*offered, "shell"])

    monkeypatch.setattr(enginecheck, "Script", OffersShell)
    trace = drive(tmp_path, profile, LAST_READ, shell("touch made.txt"), flags=("--shell", "off"))
    assert not [row for row in closed(trace.events) if row[0] == "shell" and row[1] in {"APPLIED", "NO_OP"}]
    assert not (trace.run_dir / "workspace/made.txt").exists()


def test_done_after_shell_ends_the_run(tmp_path, profile):
    steps = [READS, batch(GOOD_ALPHA, GOOD_BETA, shell("cat pkg/alpha.py"),
                          call("run_tests", target="tests/test_pkg.py"),
                          call("done", summary="Both constants are 2."))]
    trace = run(Scenario(files=FILES, task=TASK, steps=steps, max_turns=8,
                         cli_args=("--profile", profile, *CLI)), tmp_path)
    assert ran(trace.events)[:4] == ["str_replace", "str_replace", "shell", "run_tests"]
    assert "ALPHA = 2" in closed(trace.events)[2][2]
    assert trace.exit_code == 0, trace.output[-2000:]


def resume(run_dir: Path, environment: dict[str, str], steps: list[dict]) -> subprocess.CompletedProcess:
    endpoint = serve(Script(_document(steps)))
    try:
        return run_monitored(
            [sys.executable, "-m", "stateframe", "resume", str(run_dir), "--endpoint",
             f"http://127.0.0.1:{endpoint.server_port}/v1", "--quiet"],
            env=environment, expected_seconds=600, run_dir=run_dir, step="resume inside a batch", check=False)
    finally:
        endpoint.shutdown()
        endpoint.server_close()


def test_resume_after_a_batch_with_shell_sends_the_same_request(tmp_path, profile):
    steps = [READS, batch(shell("echo one > made.txt"), GOOD_ALPHA, MARK, GOOD_BETA),
             call("run_tests", target="tests/test_pkg.py"), call("done", summary="Both constants are 2.")]
    plan = Scenario(files=FILES, task=TASK, steps=steps, max_turns=8, cli_args=("--profile", profile, *CLI))
    repo, run_dir = tmp_path / "repo", tmp_path / "run"
    _write_repo(repo, plan.files)
    environment = _engine_environment(plan.switches)
    # Compared within one run: a shell result contains its elapsed time, so two runs differ there.
    _stopped, rest = interrupt_in_flight(_engine_arguments(plan, repo, run_dir, "{endpoint}"), environment, run_dir,
                                         _document(steps), stop_after=2)
    resumed = resume(run_dir, environment, rest)
    assert resumed.returncode == 0, (resumed.stdout + resumed.stderr)[-3000:]
    before = (run_dir / "attempts/1/wire/0003.request.json").read_bytes()
    assert b"second-42" in before
    assert (run_dir / "wire/0003.request.json").read_bytes() == before


def stop_and_resume(tmp_path, profile, files, calls, started, stop=signal.SIGTERM) -> tuple[Path, subprocess.CompletedProcess]:
    """Stop the run once ``started(run_dir)`` holds inside the second reply, then resume it."""
    steps = [READS, batch(*calls), call("run_tests", target="tests/test_pkg.py"),
             call("done", summary="Both constants are 2.")]
    plan = Scenario(files=files, task=TASK, steps=steps, max_turns=8, cli_args=("--profile", profile, *CLI))
    repo, run_dir = tmp_path / "repo", tmp_path / "run"
    _write_repo(repo, plan.files)
    environment = _engine_environment(plan.switches)
    endpoint = serve(Script(_document(steps)))
    url = f"http://127.0.0.1:{endpoint.server_port}/v1"
    engine = subprocess.Popen(_engine_arguments(plan, repo, run_dir, url), env=environment,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        _Progress(run_dir, engine).wait(lambda: started(run_dir), "the call to interrupt started")
        os.kill(engine.pid, stop)
        engine.wait(scaled(120))
    finally:
        if engine.poll() is None:
            os.killpg(engine.pid, signal.SIGKILL)
            engine.wait()
        endpoint.shutdown()
        endpoint.server_close()
    return run_dir, resume(run_dir, environment, steps[2:])


SLOW_CHECK = (b"import time\nfrom pkg.alpha import ALPHA\n\n\ndef test_alpha():\n"
              b"    time.sleep(15 if ALPHA == 2 else 0)\n    assert ALPHA in (1, 2)\n")


def check_selected(run_dir: Path) -> bool:
    try:
        events = measurement_events(run_dir)
    except (OSError, ValueError):
        return False  # the journal is being written
    return any(event["kind"] == "native_batch_action_selected"
               and event["tool_call"]["function"]["name"] == "run_tests" for event in events)


@pytest.mark.parametrize("queued", [[MARK, GOOD_BETA], [call("git", action="status"), GOOD_BETA]],
                         ids=["shell", "git"])
def test_resume_from_the_middle_of_a_batch_runs_every_call_once(tmp_path, profile, queued):
    first = [GOOD_ALPHA, *([shell("echo ran >> log.txt")] if queued[0] is MARK else [])]
    run_dir, resumed = stop_and_resume(
        tmp_path, profile, {**FILES, "tests/test_slow.py": SLOW_CHECK},
        [*first, call("run_tests", target="tests/test_slow.py"), *queued], check_selected)
    assert resumed.returncode == 0, (resumed.stdout + resumed.stderr)[-3000:]
    if queued[0] is MARK:
        assert (run_dir / "workspace/log.txt").read_text() == "ran\n"
    assert (run_dir / "workspace/pkg/beta.py").read_text() == "BETA = 2\n"
    expected = [*(item["tool"] for item in first), "run_tests", queued[0]["tool"], "str_replace"]
    assert ran(measurement_events(run_dir))[:len(expected)] == expected


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGKILL], ids=["term", "kill"])
def test_stop_inside_a_queued_command_resumes_like_a_stop_inside_a_single_one(tmp_path, profile, stop):
    slow = shell("echo ran >> log.txt; sleep 30")

    def command_started(run_dir: Path) -> bool:
        tape = run_dir / "tool-tape.jsonl"
        return tape.exists() and "sleep 30" in tape.read_text()

    answers = []
    for name, calls in (("single", [slow]), ("queued", [GOOD_ALPHA, slow, GOOD_BETA])):
        run_dir, resumed = stop_and_resume(tmp_path / name, profile, FILES, calls, command_started, stop)
        starts = [line for line in (run_dir / "tool-tape.jsonl").read_text().splitlines()
                  if json.loads(line)["kind"] == "intent" and "sleep 30" in line]
        assert resumed.returncode != 0 and len(starts) == 1  # refused, and not run a second time
        text = (resumed.stdout + resumed.stderr).replace(str(tmp_path / name), "")
        answers.append((resumed.returncode, re.sub(r"(operation native_[0-9a-f]+)_\d", r"\1", text)))
    assert answers[0] == answers[1]
