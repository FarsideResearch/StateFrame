"""A run that was killed in the middle of a command goes on from its last saved step, on the real engine."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import test_resume_keeps_saved_work as stopped
from test_jit_wire_delivery_e2e import _step
from test_run_continuation_e2e import DONE, continued, other_release

from stateframe.scripted_endpoint import Script, make_handler

pytestmark = pytest.mark.host_sandbox


@pytest.mark.parametrize("in_place", [False, True], ids=["copy", "in_place"])
def test_a_run_killed_during_a_command_continues_after_an_upgrade(tmp_path, in_place):
    """SF_OLD_RELEASE names the source tree of an older release to start the run with; without it the record is changed."""
    old_release = os.environ.get("SF_OLD_RELEASE")
    repo, run = tmp_path / "case/repo", tmp_path / "case/run"
    stopped.enginecheck._write_repo(repo, stopped.FILES)
    command = _step("shell", command="printf half > pkg/half.py; sleep 300", why="Write a file slowly")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Script(
        {"model": "scripted", "steps": [stopped.FIRST, command], "tokenize": {"mode": "ok"}})))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    process = subprocess.Popen(
        [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", "Fix add and mul in pkg/core.py.",
         "--profile", "r2hc3", "--run-dir", str(run), "--test-python", sys.executable, "--model", "scripted",
         "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--quiet",
         *(["--in-place"] if in_place else [])], start_new_session=True,
        env=stopped.enginecheck._engine_environment({}, source_root=Path(old_release) if old_release else None),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 400
        while not list(run.rglob("pkg/half.py")):
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        engine = int((run / ".engine.lock").read_text().split()[0])
        os.kill(process.pid, signal.SIGKILL)
        os.kill(engine, signal.SIGKILL)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        server.shutdown()
        server.server_close()
    project = {path.relative_to(repo).as_posix(): path.read_bytes() for path in repo.rglob("*.py")}
    assert project == stopped.FILES, "a run works in its own copy, so the kill left the project as it was"
    if not old_release:
        other_release(run)
    output = stopped.resume(stopped.enginecheck.Trace([], [], [], -9, {}, run, repo), [stopped.SECOND, *DONE], 20)
    after = continued(run)
    assert "stopped in the middle of a step" in output, output[-3000:]
    assert json.loads((after / "summary.json").read_text())["engine_result"] == "SUBMITTED", output[-3000:]
    tree = (after / "workspace/pkg/core.py").read_bytes()
    assert b"return a + b\n\n\ndef mul" in tree and b"return a * b" in tree, output[-3000:]
    assert not (after / "workspace/pkg/half.py").exists(), "a step that never ended is not part of the work"
    assert not (repo / "pkg/half.py").exists()
    assert (repo / "pkg/core.py").read_bytes() == (tree if in_place else stopped.STARTER)
