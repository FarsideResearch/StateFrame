"""A run whose source did not fit resumes with the same request bytes it would have sent."""
from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored, start_monitored
from fixtures.process_signals import (
    record_identity,
    signal_run_owned,
    signal_run_verified,
)
from test_checkpoint_b_resume_fidelity import _wait_for_pause
from test_task_text_first import _module, _task

from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, serve
from _separate_runs import separate_runs  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


class _PausingScript(Script):
    """Holds the third request until the test has killed the run."""

    def __init__(self, document: dict, *, pause: bool) -> None:
        super().__init__(document)
        self.waiting, self.release = threading.Event(), threading.Event()
        self._pause = pause

    def next_call(self, offered: list[str]) -> dict:
        if self._pause and len(self.requests) == 3 and not self.release.is_set():
            self.waiting.set()
            self.release.wait(scaled(600))
            raise ScriptStepUnavailable("the run was killed before a response")
        return super().next_call(offered)


def _script(*, pause: bool) -> _PausingScript:
    return _PausingScript({"model": "scripted", "steps": [
        {"tool": "read", "arguments": {"path": "app/mod001.py"}},
        {"tool": "str_replace", "arguments": {
            "path": "app/answer.py", "old_str": "return 1", "new_str": "return 2"}},
        {"tool": "read", "arguments": {"path": "app/mod002.py"}, "required": False},
        {"tool": "done", "arguments": {"summary": "answer returns 2"}, "required": False},
    ]}, pause=pause)


def _solver_requests(folder: Path) -> dict[str, bytes]:
    wires = {path.name: path.read_bytes() for path in sorted(folder.glob("*.request.json"))}
    return {name: wire for name, wire in wires.items() if b"[StateFrame]" in wire}


def _run(tmp_path: Path, repo: Path, *, interrupt: bool) -> list[bytes]:
    base = tmp_path / ("interrupted" if interrupt else "control")
    base.mkdir()
    task_file = base / "task.txt"
    task_file.write_text(_task(2_300), encoding="utf-8")
    run_dir = base / "run"
    script = _script(pause=interrupt)
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    command = [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", f"@{task_file}",
               "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted", "--run-dir", str(run_dir),
               "--test-python", sys.executable, "--check", "tests/test_answer.py", "--max-turns", "8",
               "--no-run-environment", "--quiet"]
    process = None
    launched_after = time.time()
    try:
        if not interrupt:
            completed = run_monitored(command, env=environment, run_dir=run_dir, expected_seconds=scaled(900))
        else:
            process = start_monitored(
                command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                run_dir=run_dir, expected_seconds=scaled(900), step="narrowed source interrupted run")
            _wait_for_pause(script.waiting, process, scaled(900), "narrowed source interrupt")
            child, = map(int, subprocess.check_output(["pgrep", "-P", str(process.pid)], text=True).split())
            identity = record_identity(child, launched_after=launched_after, command_fragment="_child.py")
            signal_run_verified(run_dir, child, identity, signal.SIGKILL,
                                deadline=time.monotonic() + scaled(120), what="narrowed source resume",
                                require_checkpoint_saved=False)
            script.release.set()
            process.communicate(timeout=scaled(120))
            completed = run_monitored(
                [sys.executable, "-m", "stateframe", "resume", str(run_dir), "--endpoint", endpoint],
                env=environment, run_dir=run_dir, expected_seconds=scaled(900))
        assert completed.returncode == 0, completed.stdout + completed.stderr
    finally:
        script.release.set()
        if process is not None and process.poll() is None:
            signal_run_owned(run_dir, process, signal.SIGKILL, deadline=time.monotonic(),
                             what="narrowed source cleanup", require_checkpoint_saved=False, group=True)
            process.communicate(timeout=scaled(10))
        server.shutdown()
        server.server_close()
    if interrupt:
        # The request in flight at the kill is kept apart; the resume must send the same bytes.
        before = _solver_requests(run_dir / "attempts/1/wire")
        after = _solver_requests(run_dir / "wire")
        assert list(before) == ["0003.request.json"]
        for name, sent in before.items():
            assert after[name] == sent, (name, _first_difference(sent.decode(), after[name].decode()))
    return list(_solver_requests(run_dir / "wire").values())


def _stable(wire: bytes) -> str:
    """The request without what differs between any two runs: content ids and measured seconds."""
    text = re.sub(r"[0-9a-f]{12,64}", "ID", wire.decode())
    return re.sub(r"\b\d+\.\d+s\b", "SECONDS", text)


def _first_difference(left: str, right: str) -> str:
    at = next((index for index, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
              min(len(left), len(right)))
    return "" if left == right else f"at {at}: {left[max(0, at - 80):at + 80]!r} != {right[max(0, at - 80):at + 80]!r}"


@pytest.mark.host_sandbox
def test_a_killed_run_resumes_with_the_same_narrowed_requests(tmp_path):
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app/__init__.py").write_text("", encoding="utf-8")
    (repo / "app/answer.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    for index in range(20):
        (repo / f"app/mod{index:03d}.py").write_text(_module(index, 25_000), encoding="utf-8")
    (repo / "tests/test_answer.py").write_text(
        "from app.answer import answer\n\n\ndef test_answer():\n    assert answer() == 2\n", encoding="utf-8")

    control = _run(tmp_path, repo, interrupt=False)
    resumed = _run(tmp_path, repo, interrupt=True)

    assert len(control) >= 3
    assert all(b"[Scoped source index]" in wire for wire in control[:2])
    assert len(resumed) == len(control)
    for number, (sent, expected) in enumerate(zip(resumed, control)):
        difference = _first_difference(_stable(sent), _stable(expected))
        assert not difference, (number, difference)
