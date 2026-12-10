"""A final-delivery repair turn is never planned past the run's last turn.

Under a response budget ``runtime.step_limit`` is the tool-call cap (responses times the tool
multiplier) while checkpoint steps count responses. bb9846fb made a hang before done a red with a
repair turn, so a hang on the last turn journaled a repair turn that could never run.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored
import kernel_final_delivery_import as final_delivery
from stateframe.scripted_endpoint import Script, serve
from test_final_delivery_import_e2e import _GuardRuntime, _check_tree

ROOT = Path(__file__).resolve().parents[1]
MAX_TURNS = 2


def _repair_steps(rows: list[dict[str, object]]) -> list[int]:
    return [int(row["repair_step"]) for row in rows if row.get("repair_step") is not None]


def test_last_turn_import_hang_journals_no_repair_step_past_the_turn_limit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe-distribution'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("VISIBLE = True\n", encoding="utf-8")
    (package / "sleeping.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "import stateframe\n\n"
        "def test_package_is_visible():\n"
        "    assert stateframe.VISIBLE\n", encoding="utf-8")
    script = Script({
        "model": "scripted", "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/sleeping.py", "old_str": "VALUE = 1",
                "new_str": "VALUE = 2", "why": "Apply a passing edit first"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/sleeping.py", "old_str": "VALUE = 2",
                "new_str": "import time\ntime.sleep(30)\nVALUE = 2",
                "why": "Hang the import on the last turn"}},
        ],
    })
    server = serve(script)
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    profile = json.loads((ROOT / "src" / "stateframe" / "profiles" / "r2hc3.json").read_text(
        encoding="utf-8"))
    profile["switches"]["STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S"] = "3"
    profile["sources"]["STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S"] = "env"
    profile_path = tmp_path / "turn-limit-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "on",
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Update the module, then stop at the two-turn limit.",
        "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", str(MAX_TURNS), "--test-python", sys.executable,
        "--profile", str(profile_path), "--in-place", "--quiet",
    ]
    try:
        result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                               text=True, expected_seconds=scaled(240), check=False)
        assert result.returncode == 1, result.stdout[-2_000:] + result.stderr[-4_000:]
        script.assert_consumed()
        events = measurement_events(run_dir)
        hung = [row for row in events if row.get("kind") == "final_delivery_import_checkpoint"
                and row.get("status") == "timeout"]
        assert [row.get("step") for row in hung] == [MAX_TURNS - 1], hung
        planned = _repair_steps([row for row in events
                                 if str(row.get("kind", "")).startswith("final_delivery_import")])
        assert all(step < MAX_TURNS for step in planned), planned
        assert not [row for row in events if row.get("kind") == "final_delivery_import_repair_turn"]
    finally:
        server.shutdown()
        server.server_close()


def _response_budget_runtime(tmp_path: Path) -> _GuardRuntime:
    root = tmp_path / "repo"
    package, _ = _check_tree(root)
    (package / "broken.py").write_text("raise RuntimeError('broken at import')\n", encoding="utf-8")
    runtime = _GuardRuntime(
        root, tmp_path / "run" / "j.jsonl",
        {"entry": {"path": "src/stateframe/broken.py"}, "test_file_paths": []})
    # Two responses; the tool-call cap (step_limit) is larger, as under the shipped multiplier.
    runtime.step_limit = 2 * 4
    runtime.decision_budget = SimpleNamespace(mode="response", limit=2)
    return runtime


def test_response_budget_last_step_failure_plans_no_repair_turn(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    runtime = _response_budget_runtime(tmp_path)
    record = {"step": 1, "tool": "str_replace", "result": "APPLIED",
              "changes": [{"path": "src/stateframe/broken.py", "role": "product"}]}
    final_delivery.observe_closed_action(runtime, record, [])
    state = final_delivery._state(runtime)
    assert state["latest_failure"] is not None
    assert state["repair_step"] is None


def test_response_budget_earlier_step_failure_still_plans_repair_turn(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    runtime = _response_budget_runtime(tmp_path)
    record = {"step": 0, "tool": "str_replace", "result": "APPLIED",
              "changes": [{"path": "src/stateframe/broken.py", "role": "product"}]}
    final_delivery.observe_closed_action(runtime, record, [])
    assert final_delivery._state(runtime)["repair_step"] == 1


def test_decision_budget_falls_back_to_step_limit():
    runtime = SimpleNamespace(step_limit=5, decision_budget=SimpleNamespace(mode="decision", limit=9))
    assert final_delivery._turn_limit(runtime) == 5
    assert final_delivery._turn_limit(SimpleNamespace(step_limit=None)) is None
