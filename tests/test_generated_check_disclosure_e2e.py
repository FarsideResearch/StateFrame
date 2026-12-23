"""Real engine runs: what the summary says about generated checks, and what the model never sees."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace

import enginecheck
import pytest
from engine_run import run_monitored
from enginecheck.resume import _document, _engine_arguments, interrupt_in_flight
from test_done_deferral import SIDE_TOOLS, _exercise_scenario, independent_side_calls  # noqa: F401
from test_jit_wire_delivery_e2e import _step

from stateframe.scripted_endpoint import Script, serve

pytestmark = [pytest.mark.host_sandbox, pytest.mark.usefixtures("independent_side_calls")]
HEADING = "=== generated checks to review ==="


def run(tmp_path, variant: str, **changes: object):
    scenario = replace(_exercise_scenario(tmp_path, variant, "on", counts=(1, 1)), **changes)
    trace = enginecheck.run(scenario, tmp_path)
    return trace, json.loads((trace.run_dir / "summary.json").read_text())


def test_budget_stopped_partial_run_lists_the_failing_check(tmp_path):
    trace, summary = run(tmp_path, "budget")
    report = summary["generated_checks"]
    assert report["status"] == "known" and report["total"] == 1 and report["omitted"] == 0
    row, = report["checks"]
    assert (row["check_id"], row["state"]) == ("O1", "failing")
    assert "first operand of -1" in row["requirement"] and row["failure"]
    assert not summary["succeeded"] and summary["exit_code"] != 0
    assert all(HEADING.encode() not in body for body in trace.requests)


def test_submitted_run_with_passing_checks_lists_nothing(tmp_path):
    _, summary = run(tmp_path, "delivered_repaired")
    assert summary["engine_result"] == "SUBMITTED" and summary["exit_code"] == 0
    assert summary["generated_checks"] == {"status": "known", "total": 0, "omitted": 0, "checks": []}


def _resume_with_larger_limit(trace) -> subprocess.CompletedProcess:
    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": []})
    server = serve(script)
    try:
        return subprocess.run(
            [sys.executable, "-m", "stateframe", "resume", str(trace.run_dir), "--quiet",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--max-turns", str(len(trace.requests) + 3)],
            env=enginecheck._engine_environment(trace.switches), capture_output=True, text=True, timeout=600, check=False)
    finally:
        server.shutdown()
        server.server_close()


def test_refused_resume_keeps_the_report_of_the_stopped_run(tmp_path):
    trace, before = run(tmp_path, "budget")
    assert before["files_changed"] and [(row["check_id"], row["state"]) for row in
                                        before["generated_checks"]["checks"]] == [("O1", "failing")]
    recorded = (trace.run_dir / "summary.json").read_bytes()
    completed = _resume_with_larger_limit(trace)
    assert completed.returncode != 0
    assert "cannot resume with a larger step limit" in completed.stdout + completed.stderr
    assert (trace.run_dir / "summary.json").read_bytes() == recorded


def _states(summary: dict) -> list[tuple[str, str]]:
    return [(row["check_id"], row["state"]) for row in summary["generated_checks"]["checks"]]


def test_interrupted_run_resumed_and_repaired_drops_the_old_failure(tmp_path):
    scenario = _exercise_scenario(tmp_path, "delivered_repaired", "on", counts=(1, 1))
    main = [step for step in scenario.steps if step["tool"] not in SIDE_TOOLS]
    # Stop with the breaking edit and the read after it answered, and the repair still in flight.
    stop_after = next(index for index, step in enumerate(main)
                      if step["tool"] == "str_replace" and "a in (-1,)" in step["arguments"]["new_str"]) + 2
    assert main[stop_after]["tool"] == "str_replace" and main[stop_after]["arguments"]["new_str"] == "return a + b"
    repo, run_dir = tmp_path / "case/repo", tmp_path / "case/run"
    enginecheck._write_repo(repo, scenario.files)
    environment = enginecheck._engine_environment(scenario.switches)
    stopped, remaining = interrupt_in_flight(
        _engine_arguments(scenario, repo, run_dir, "{endpoint}"), environment, run_dir, _document(scenario.steps),
        stop_after=stop_after, script_class=enginecheck.Script)
    assert stopped.returncode != 0, stopped.stdout + stopped.stderr
    interrupted = json.loads((run_dir / "summary.json").read_text())
    assert _states(interrupted) == [("O1", "failing")], interrupted["generated_checks"]

    script = enginecheck.Script(_document(remaining))
    server = serve(script)
    try:
        resumed = run_monitored(
            [sys.executable, "-m", "stateframe", "resume", str(run_dir), "--quiet",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted"],
            env=environment, capture_output=True, text=True, expected_seconds=600, run_dir=run_dir,
            step="generated checks: resumed run", check=False)
    finally:
        server.shutdown()
        server.server_close()
    output = resumed.stdout + resumed.stderr
    assert resumed.returncode == 0, output[-4000:]
    script.assert_consumed()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["resume"]["attempt"] == 2 and summary["engine_result"] == "SUBMITTED", output[-4000:]
    assert "return a + b" in (run_dir / "workspace/pkg/core.py").read_text()
    # The failure belonged to the tree the resume repaired, so the delivered report has nothing to review.
    assert summary["generated_checks"] == {"status": "known", "total": 0, "omitted": 0, "checks": []}
    assert HEADING not in output


def test_stalled_run_lists_the_failing_check(tmp_path):
    scenario = _exercise_scenario(tmp_path, "budget", "on", counts=(1, 1))
    steps = [*scenario.steps, *[_step("read", path="pkg/core.py")] * 2]
    switches = {**scenario.switches, "STATEFRAME_PLATEAU_STOP": "on", "STATEFRAME_PLATEAU_STOP_WINDOW": "4"}
    trace = enginecheck.run(replace(scenario, steps=steps, switches=switches,
                                    max_turns=scenario.max_turns + 8), tmp_path)
    summary = json.loads((trace.run_dir / "summary.json").read_text())
    assert summary["runtime_outcome"] == "stalled", summary["engine_result"]
    assert [(row["check_id"], row["state"]) for row in summary["generated_checks"]["checks"]] == [("O1", "failing")]


def test_run_without_generated_checks_keeps_its_output(tmp_path):
    scenario = _exercise_scenario(tmp_path, "budget", "on", counts=(1, 1))
    steps = [step for step in scenario.steps if step["tool"] not in ("spec_obligations_answer", "decide2_answer")]
    steps = [step for step in steps if step["tool"] != "done"]
    switches = {**scenario.switches, "STATEFRAME_SPEC_WITNESSES": "off", "STATEFRAME_TESTMAKER": "off"}
    trace = enginecheck.run(replace(scenario, steps=steps, switches=switches), tmp_path)
    assert "generated_checks" not in json.loads((trace.run_dir / "summary.json").read_text())
