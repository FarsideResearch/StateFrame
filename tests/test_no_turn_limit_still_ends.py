"""--max-turns 0: a model that keeps reading new things and changes nothing is stopped.

The documented stop is the plateau stop (docs/guide/configuration.md, ``plateau_stop``): a window of
main requests with no product change and no new red check ends the run and delivers the workspace.
The window is 40 by default; the test shortens it through its documented setting, so that a loaded
host does not spend its time on 40 requests.
"""
import json
import os
import sys
from pathlib import Path

import pytest

from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, serve

ROOT = Path(__file__).resolve().parents[1]
_WINDOW = 8
_LAST_REQUEST = 3 * _WINDOW  # a run still going after three windows has no stop


class _ReadsForever(Script):
    """One edit, then a different read on every turn."""

    def __init__(self):
        super().__init__({"model": "scripted", "tokenize": {"mode": "ok"},
                          "steps": [{"tool": "done", "arguments": {"summary": "unused"}}]})
        self.turns = 0

    def next_call(self, offered):
        self.turns += 1
        if self.turns == 1:
            return {"tool": "str_replace", "arguments": {
                "path": "app.py", "old_str": "VALUE = 1", "new_str": "VALUE = 2"}}
        if self.turns > _LAST_REQUEST + 20:
            raise ScriptStepUnavailable("the run ignored done as well")
        if self.turns > _LAST_REQUEST or "read" not in offered:
            # Finish the run ourselves, so a product with no stop fails the test instead of looping.
            return {"tool": "done", "arguments": {"summary": "the run did not stop by itself"}}
        return {"tool": "read", "arguments": {"path": f"notes/note_{self.turns:03d}.txt"}}


@pytest.mark.host_sandbox
def test_endless_new_reads_without_a_turn_limit_end_in_a_stall(tmp_path):
    repo = tmp_path / "repo"
    (repo / "notes").mkdir(parents=True)
    (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    for number in range(2, _LAST_REQUEST + 1):
        (repo / f"notes/note_{number:03d}.txt").write_text(f"Note {number}: item {number * 7}.\n")
    run_dir = tmp_path / "run"
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_bytes())
    assert profile["switches"]["STATEFRAME_PLATEAU_STOP"] == "on"  # shipped on, not forced by the test
    profile["switches"]["STATEFRAME_PLATEAU_STOP_WINDOW"] = str(_WINDOW)
    profile_path = tmp_path / "short-window-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    environment.pop("LLAMA_CPP_TOKENIZE_URL", None)
    script = _ReadsForever()
    server = serve(script)
    try:
        completed = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Set VALUE in app.py to 2.", "--profile", str(profile_path),
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run_dir), "--test-python", sys.executable, "--max-turns", "0",
             "--timeout", "1800", "--no-run-env", "--quiet"],
            env=environment, run_dir=run_dir, expected_seconds=scaled(300), check=False)
    finally:
        server.shutdown()
        server.server_close()

    output = completed.stdout + completed.stderr
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["runtime_outcome"] == "stalled", output
    assert completed.returncode == 1, output
    # One edit, then a full window of requests that moved nothing.
    assert _WINDOW <= script.turns <= _WINDOW + 5, (script.turns, output)
    assert (run_dir / "workspace/app.py").read_text() == "VALUE = 2\n"
    assert "+VALUE = 2" in (run_dir / "final.diff").read_text()
