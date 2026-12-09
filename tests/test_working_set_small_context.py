"""A 16k mock-provider run must stop through the typed engine boundary."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored

from stateframe.scripted_endpoint import Script, serve

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("max_turns", [1, 8])
def test_allocator_on_16k_context_runs_or_stops_typed(tmp_path, max_turns):
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    document = json.loads((ROOT / "examples/discount_bug.script.json").read_text())
    document["slots"] = [16_384]
    script = Script(document)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("STATEFRAME_")}
    environment.update(
        PYTHONPATH=str(ROOT / "src"),
        STATEFRAME_HOME=isolated_stateframe_home(),
        STATEFRAME_WORKING_SET_ALLOCATOR="on",
        STATEFRAME_CONTEXT_TOKENS="16384",
    )
    if max_turns == 8:
        # The complete scripted sequence exercises paging through the small slot.
        environment["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    run = tmp_path / "run"
    server = serve(script)
    try:
        completed = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Fix the pricing code so the tests pass.",
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
             "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
             "--max-turns", str(max_turns), "--quiet", "--json"],
            env=environment, run_dir=run, expected_seconds=600, step="16k working-set run")
    finally:
        server.shutdown()
        server.server_close()
    spec = json.loads((run / "spec.json").read_text())
    assert spec["environment"]["STATEFRAME_WORKING_SET_ALLOCATOR"] == "on"
    assert spec["environment"]["STATEFRAME_CONTEXT_TOKENS"] == "16384"
    output = completed.stdout + completed.stderr + (run / "engine.log").read_text()
    # Allocation failures must reach the typed stop boundary, never escape it.
    for error in ("FrameRequestAllocationError", "FrameFit5ImpossibleMinimum"):
        assert error not in output, output[-12000:]
    summary = json.loads(completed.stdout)
    assert summary["runtime_outcome"] in {
        "completed", "incomplete", "budget_stop", "suspended", "context_too_small",
    }, summary
    assert summary["engine_result"] and not summary["engine_result"].startswith("ERR"), summary
    if summary["runtime_outcome"] == "context_too_small":
        terminal = summary["engine_terminal"]
        assert completed.returncode == 2, summary
        assert summary["engine_result"] != "BLOCKED", summary
        assert terminal["reason_code"] == "CONTEXT_TOO_SMALL", terminal
        assert terminal.get("resumable") is not True, terminal
        assert "suspension" not in terminal, terminal
        assert terminal["configured_context_tokens"] == 16_384
        assert terminal["minimum_context_tokens"] > 16_384
        assert not script.requests
        assert summary["provider_sends"] == 0
    elif summary["engine_result"] == "BLOCKED":
        assert completed.returncode == 1, summary
        terminal = summary["engine_terminal"]
        assert summary["runtime_outcome"] == "suspended"
        assert terminal["resumable"] is True
        assert terminal["reason_code"] in {"SYSTEM_TOOL_SURFACE_OVER_CAP",
                                           "HERO_REQUIRED_SOURCE_OVER_CAP"}
        proof = terminal["suspension"]["proof"]
        assert proof["verified"] is True
        if proof["measurement_method"] == "serialized_bytes":
            assert proof["mandatory_bytes"] > proof["byte_cap"]
        else:
            assert proof["measured_tokens"] > proof["token_cap"]
    elif max_turns == 1 and summary["runtime_outcome"] == "budget_stop":
        assert completed.returncode == 1, summary
        assert summary["engine_result"] == "RESPONSE_BUDGET_EXHAUSTED", summary
        assert script.requests
    else:
        assert completed.returncode == 0, summary
        assert script.requests, "run neither reached the provider nor returned a typed capacity stop"
    if max_turns == 8:
        assert summary["engine_result"] == "SUBMITTED", summary
