"""A project whose tests already pass is not submitted by the host before the model says done.

This guards the readiness boundary the host crosses before every request (kernel_submit_at_readiness,
shipped on), which once submitted before the first request. The other boundaries are covered in
test_host_never_submits_for_the_model.py.
"""
import json
import os
import sys
from pathlib import Path

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored
from stateframe.scripted_endpoint import Script, serve

ROOT = Path(__file__).resolve().parents[1]
_DONE = {"tool": "done", "arguments": {"summary": "Renamed both labels."}}


@pytest.mark.host_sandbox
def test_green_project_is_not_submitted_before_the_models_done(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "notes").mkdir()
    (repo / "first.py").write_text('FIRST = "old"\n', encoding="utf-8")
    (repo / "second.py").write_text('SECOND = "old"\n', encoding="utf-8")
    (repo / "tests/test_labels.py").write_text(
        "from first import FIRST\nfrom second import SECOND\n\n\n"
        "def test_labels():\n    assert FIRST and SECOND\n", encoding="utf-8")
    for number in range(8):
        (repo / f"notes/note_{number}.txt").write_text(f"Note {number}.\n", encoding="utf-8")

    def edit(path, name):
        return {"tool": "str_replace", "arguments": {
            "path": path, "old_str": f'{name} = "old"', "new_str": f'{name} = "new"'}}

    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [
        *({"tool": "read", "arguments": {"path": f"notes/note_{number}.txt"}} for number in range(8)),
        edit("first.py", "FIRST"),
        {"tool": "run_tests", "arguments": {"target": "tests/test_labels.py"}},
        edit("second.py", "SECOND"),
        _DONE,
        # The shipped profile may challenge the first done of a run once.
        {**_DONE, "required": False},
    ]})
    run_dir = tmp_path / "run"
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    environment.pop("LLAMA_CPP_TOKENIZE_URL", None)
    server = serve(script)
    try:
        completed = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Set the label in first.py and in second.py to new.", "--profile", "r2hc3",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run_dir), "--test-python", sys.executable, "--max-turns", "20",
             "--no-run-env", "--quiet"],
            env=environment, run_dir=run_dir, expected_seconds=scaled(200), check=False)
    finally:
        server.shutdown()
        server.server_close()

    output = completed.stdout + completed.stderr
    host_submits = [event for event in measurement_events(run_dir)
                    if event.get("kind") in {"green_then_exhaust_submission", "readiness_submit_committed"}]
    assert not host_submits, host_submits
    # Every scripted turn, the model's done included, was asked for and answered.
    script.assert_consumed()
    assert completed.returncode == 0, output
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["succeeded"] and summary["check_outcome"] == "pass", output
    assert sorted(summary["files_changed"]) == ["first.py", "second.py"]
    assert (run_dir / "workspace/second.py").read_text() == 'SECOND = "new"\n'
