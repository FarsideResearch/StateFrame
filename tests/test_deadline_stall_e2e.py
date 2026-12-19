"""A model request that never answers, through the real CLI under the hosted profile.

The request is accepted and then left silent, so the engine waits until the watchdog stops it.
The run used to end with only "run deadline exhausted" (exit 2): the host had selected the last
green revision and written final.diff, but the run alarm fired at the same instant as the kill and
aborted the apply. Now the watchdog sees no engine work at its own wall and stops it there, the
delivery completes before the run deadline, the checked revision is applied, the output is a full
summary, and the silent request is recorded in flight.

The stall window is shortened in the CLI process only, so the test needs minutes, not ten.
"""
from __future__ import annotations

import io
import json
import os
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest
from _journal import delivery_events
from engine_run import run_monitored

from stateframe.scripted_endpoint import Script, make_handler

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.host_sandbox
TIMEOUT_S = 200
STALL_WINDOW_S = 30.0
# Runs the CLI exactly as `python -m stateframe`, with the stall window shortened.
CLI = ("import runpy, sys\n"
       "from stateframe import engine_watchdog\n"
       f"engine_watchdog.STALL_WINDOW_S = {STALL_WINDOW_S!r}\n"
       "runpy.run_module('stateframe', run_name='__main__', alter_sys=True)\n")


def _repo(root: Path) -> None:
    (root / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "core.py").write_text("FLAG = 0\n\n\ndef value():\n    return 42\n")
    (root / "tests" / "test_core.py").write_text(
        "from pkg.core import value\n\n\ndef test_value():\n    assert value() == 42\n")


STEPS = [
    {"tool": "read", "arguments": {"path": "pkg/core.py"}, "required": False},
    {"tool": "str_replace", "arguments": {"path": "pkg/core.py", "old_str": "FLAG = 0",
                                          "new_str": "FLAG = 1"}, "required": False},
    {"tool": "run_tests", "arguments": {}, "required": False},
    # The next main request is held silent by the handler below; this step is never answered.
    {"tool": "read", "arguments": {"path": "pkg/core.py"}, "required": False},
    {"tool": "done", "arguments": {"summary": "Set FLAG."}, "required": False},
]


def test_a_silent_request_at_the_deadline_still_applies_the_green_revision(tmp_path):
    repo = tmp_path / "repo"
    _repo(repo)
    script = Script({"model": "scripted", "steps": STEPS, "tokenize": {"mode": "ok"}})
    release = Event()
    main_requests = []

    class Handler(make_handler(script)):
        def do_GET(self):  # http.server API
            # The hosted profile verifies its 262144-token setting against the live slot.
            if self.path.rstrip("/") == "/props":
                self._send(200, {"default_generation_settings": {"n_ctx": 262144},
                                 "model_path": "scripted-endpoint"})
            else:
                super().do_GET()

        def do_POST(self):  # http.server API
            if self.path.rstrip("/") == "/v1/chat/completions" and script.position >= 3 and not main_requests:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                choice = json.loads(raw).get("tool_choice")
                if not (isinstance(choice, dict) and choice.get("type") == "function"):
                    main_requests.append(raw)
                    release.wait(TIMEOUT_S * 2)  # accept the request, then never answer it
                    return
                self.rfile = io.BytesIO(raw)
            super().do_POST()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    run_dir = tmp_path / "run"
    home = tmp_path / "home"
    home.mkdir()
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(("STATEFRAME_", "REACT_"))}
    environment.update({"PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
                        "HOME": str(home), "STATEFRAME_HOME": str(home / "stateframe")})
    try:
        process = run_monitored(
            [sys.executable, "-c", CLI, "run", "--repo", str(repo),
             "--task", "Set FLAG in pkg/core.py to 1 and keep the tests passing.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run_dir), "--max-turns", "30", "--test-python", sys.executable,
             "--apply-changes", "--run-timeout-seconds", str(TIMEOUT_S), "--json"],
            cwd=repo, env=environment, capture_output=True, text=True,
            expected_seconds=TIMEOUT_S * 3, run_dir=run_dir, check=False)
    finally:
        release.set()
        server.shutdown()
        server.server_close()
    assert main_requests, process.stdout + process.stderr
    summary = json.loads(process.stdout)
    assert "error" not in summary, summary
    assert summary["child_exit_code"] == 124
    assert summary["runtime_outcome"] == "budget_stop"
    stop = summary["engine_stop"]
    assert stop["cause"] == "no_work" and stop["idle_s"] >= STALL_WINDOW_S
    # The held request is a main-loop request: its reply after the wall would be discarded.
    assert stop["provider_requests_in_flight"] == 1
    # Stopped at its wall (the finalize reserve, 10% of the budget), well before the run deadline.
    assert stop["before_run_deadline_s"] >= 0.1 * TIMEOUT_S - 6
    assert summary["check_outcome"] == "pass" and summary["tests_after"]["passed"] is True
    assert summary["applied_in_place"] == ["pkg/core.py"]
    assert (repo / "pkg" / "core.py").read_text().startswith("FLAG = 1\n")
    receipt = [event for event in delivery_events(run_dir) if event.get("kind") == "delivery_receipt"][-1]
    assert receipt["exit_reason"] == "deadline"
    # The silent request is visible and counted with unknown cost, not dropped.
    unrecorded = summary["unrecorded_requests"]
    assert unrecorded["in_flight"] == 1 and unrecorded["failed_unrecorded"] == 0
    row, = unrecorded["requests"]
    assert row["auxiliary"] is False and row["state"] == "in_flight"
    recorded = {json.loads(line)["send"] for line in (run_dir / "sends.jsonl").read_text().splitlines()}
    assert row["send"] not in recorded
    coverage = summary["provider_cost_coverage"]
    assert coverage["n_sends"] == summary["provider_sends"] + 1
