"""Shipped-profile liveness: blind witnesses ON + an endpoint that cannot author still SUBMITS (12-01 P1)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/stateframe/engine"))

from engine_run import run_monitored  # noqa: E402


def _step(tool: str, **arguments: object) -> dict:
    return {"tool": tool, "required": True, "arguments": arguments}


@pytest.mark.host_sandbox
def test_e2e_witnesses_on_author_failure_still_submits(tmp_path: Path) -> None:
    from stateframe.scripted_endpoint import Script, serve

    document = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
    # Pinned to the shipped witness defaults, independent of future profile edits.
    document["switches"]["STATEFRAME_SPEC_OBLIGATIONS"] = "on"
    document["switches"]["STATEFRAME_SPEC_WITNESSES"] = "on"
    document["switches"]["STATEFRAME_REQUIREMENT_RECHECK"] = "off"
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(document))
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("")
    (repo / "pkg/value.py").write_text("VALUE = 1\n")
    (repo / "tests/test_value.py").write_text("from pkg.value import VALUE\ndef test_value():\n    assert VALUE == 3\n")
    steps = [_step("str_replace", path="pkg/value.py", old_str="VALUE = 1", new_str="VALUE = 3"),
             _step("run_tests", target="tests/test_value.py"), _step("done", summary="Done.")]
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})
    server = serve(script)
    run = tmp_path / "run"
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Set VALUE to three in pkg/value.py. Keep the module importable. Make the tests pass.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "8",
             "--profile", str(profile), "--quiet"],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True,
            expected_seconds=240)
    finally:
        server.shutdown()
        server.server_close()
    wire = b"".join(path.read_bytes() for path in sorted((run / "wire").glob("*.request.json")))
    assert b"blind acceptance witnesses are incomplete" not in wire, result.stdout + result.stderr
    assert json.loads((run / "engine-result.json").read_text())["result"]["result"] == "SUBMITTED"
