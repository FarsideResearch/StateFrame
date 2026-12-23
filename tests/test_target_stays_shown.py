"""A small target file stays whole in the request while a large page the model read is being cut."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from _timeouts import scaled
from engine_run import run_monitored
from test_framefit_blank_read_site import (
    _isolate_profile_environment,
    _run_events,
    _scripted_read_repo,
)

from stateframe.scripted_endpoint import Script, serve

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.host_sandbox


def _shown_whole(request) -> bool:
    return any("[Current source: app.py]" in (text := str(row.get("content") or "")) and "VALUE = 1" in text
               for row in request["messages"])


def test_small_target_stays_whole_beside_a_page_that_is_cut(tmp_path, monkeypatch):
    repo, read_page = _scripted_read_repo(tmp_path, "long_line")
    script = Script({"tokenize": {}, "steps": [
        read_page,
        {"tool": "grep", "arguments": {"pattern": "NOT_THERE", "path": "app.py"}},
        {"tool": "done", "arguments": {"summary": "Read completed."}},
    ]})
    endpoint = serve(script)
    _isolate_profile_environment(monkeypatch, tmp_path)
    try:
        result = run_monitored([
            sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
            "--task", "Inspect app.py and report VALUE.", "--target", "app.py", "--profile", "r2hc3",
            "--endpoint", f"http://127.0.0.1:{endpoint.server_port}/v1", "--model", script.model,
            "--run-dir", str(tmp_path / "run"), "--max-turns", "3", "--runner-kind", "generic",
            "--test-cmd", "true", "--test-python", sys.executable, "--quiet", "--json",
        ], env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, cwd=tmp_path,
            capture_output=True, text=True, expected_seconds=scaled(180))
    finally:
        endpoint.shutdown()
        endpoint.server_close()
    assert len(script.requests) == 3, result.stdout + result.stderr
    selected = [(row["admitted"], row["navigable"]) for row in _run_events(tmp_path / "run")
                if row["kind"] == "scoped_required_selected"]
    shown = [_shown_whole(request) for request in script.requests]
    assert shown == [True, True, True], f"app.py whole per request: {shown}; selections: {selected}"
