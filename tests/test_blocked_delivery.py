"""A run that ends CONTINUATION_BLOCKED keeps checked work, and always says why work was not applied."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from engine_run import run_monitored
from test_best_checkpoint import _e2e_profile

from stateframe import runner
from stateframe.scripted_endpoint import Script, serve

SRC = Path(__file__).resolve().parents[1] / "src"
STARTER = "VALUE = 1\n"
CHECKED = "VALUE = 3\n"


def _step(tool: str, **arguments: object) -> dict:
    return {"tool": tool, "required": True, "arguments": arguments}


def _edit(old: str, new: str) -> dict:
    return _step("str_replace", path="pkg/value.py", old_str=old, new_str=new)


def _blocked_run(tmp_path: Path, steps: list[dict]) -> tuple[Path, Path, dict]:
    """A test stopped at the memory limit leaves an unsettled action, which blocks continuation."""
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("from .value import VALUE\n")
    (repo / "pkg/value.py").write_text(STARTER)
    (repo / "tests/test_value.py").write_text(
        "from pkg.value import VALUE\ndef test_value():\n    assert VALUE == 3\n")
    # Not collected by the full check; only the targeted run below loads it.
    (repo / "tests/hog_probe.py").write_text(
        "import time\ndef test_hog():\n    held = bytearray(b'x') * (900 * 1024 * 1024)\n"
        "    time.sleep(20)\n    assert held\n")
    script = Script({"model": "scripted", "tokenize": {"mode": "ok"},
                     "steps": [*steps, _step("run_tests", target="tests/hog_probe.py")]})
    run = tmp_path / "run"
    server = serve(script)
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task",
             "Set VALUE to three in pkg/value.py. Keep the package importable.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "12",
             "--protect-tests", "all",
             "--apply-changes", "--profile", str(_e2e_profile(tmp_path)), "--json"],
            env={**os.environ, "PYTHONPATH": str(SRC)}, expected_seconds=240)
    finally:
        server.shutdown()
        server.server_close()
    assert (run / "summary.json").exists(), result.stdout[-4000:] + result.stderr[-4000:]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["engine_result"] == "CONTINUATION_BLOCKED", summary
    assert summary["runtime_outcome"] == "continuation_blocked"
    assert result.returncode == summary["exit_code"] == 1
    assert summary["succeeded"] is False
    return repo, run, summary


@pytest.mark.host_sandbox
def test_blocked_run_applies_checked_work(tmp_path):
    repo, run, summary = _blocked_run(
        tmp_path, [_edit("VALUE = 1", "VALUE = 3"), _step("run_tests", target="tests/test_value.py")])
    assert summary.get("applied_incomplete") is True, summary.get("in_place_skipped")
    assert summary["applied_in_place"] == ["pkg/value.py"]
    assert (repo / "pkg/value.py").read_text() == CHECKED
    receipt = json.loads((run / "apply-receipt.json").read_text())
    assert receipt["runtime_outcome"] == "continuation_blocked"
    assert receipt["candidate_sha256"] == runner.candidate_digest(repo)


@pytest.mark.host_sandbox
def test_blocked_run_applies_only_the_checked_state_after_a_later_bad_edit(tmp_path):
    repo, run, summary = _blocked_run(
        tmp_path, [_edit("VALUE = 1", "VALUE = 3"), _step("run_tests", target="tests/test_value.py"),
                   _edit("VALUE = 3", "VALUE = 4")])
    assert summary.get("applied_incomplete") is True, summary.get("in_place_skipped")
    assert (repo / "pkg/value.py").read_text() == CHECKED
    assert runner.candidate_digest(repo) == summary["tests_after"]["candidate_sha256"]


@pytest.mark.host_sandbox
def test_blocked_run_with_nothing_done_says_so(tmp_path):
    repo, run, summary = _blocked_run(tmp_path, [])
    assert summary["applied_in_place"] == []
    assert summary["in_place_skipped"] == "nothing to apply: no files were changed"
    assert (repo / "pkg/value.py").read_text() == STARTER
    assert not (run / "apply-receipt.json").exists()
