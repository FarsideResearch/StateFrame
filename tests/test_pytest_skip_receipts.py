"""Exit-zero pytest runs report test calls separately from process success."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored
from kernel_check_receipts import classify_check_outcome, record_check_output
from kernel_test_run_spans import CHILD_PROFILE_SCHEMA, profiled_pytest_command
from kernel_vacuity_sentinel import (
    certificate_from_output,
    current_view,
    render_certificate,
)

from stateframe.scripted_endpoint import Script, serve


@pytest.mark.parametrize("flags", [("-qq",), ("-p", "no:terminal")], ids=["quiet", "no-terminal"])
@pytest.mark.parametrize(("source", "outcome", "calls", "setup_skips", "passed"), [
    ('@pytest.mark.skip\ndef test_case(): assert False', "skipped", 0, 1, 0),
    ('def test_case(): pytest.skip("late")', "skipped", 1, 0, 0),
    ('@pytest.mark.xfail(run=False)\ndef test_case(): assert False', "xfailed", 0, 1, 0),
    ('@pytest.mark.xfail\ndef test_case(): assert False', "xfailed", 1, 0, 0),
    ('@pytest.mark.xfail\ndef test_case(): assert True', "xpassed", 1, 0, 0),
    ('@pytest.mark.skip\ndef test_case(): assert False\ndef test_other(): assert True', "skipped", 1, 1, 1),
])
def test_exceptional_child_outcome(tmp_path, source, outcome, calls, setup_skips, passed, flags):
    from kernel_test_run_spans import exceptional_pytest_counts, parse_child_report

    (tmp_path / "test_sample.py").write_text("import pytest\n" + source + "\n")
    command = profiled_pytest_command(
        [sys.executable, "-I", "-m", "pytest", *flags, "test_sample.py"], "run-1")
    with (tmp_path / "report").open("w+b") as report:
        env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
               "STATEFRAME_TEST_RUN_SPANS_FD": str(report.fileno())}
        completed = subprocess.run(command, check=False, env=env, cwd=tmp_path, pass_fds=(report.fileno(),),
                                   capture_output=True, text=True, timeout=scaled(60))
        assert completed.returncode == 0, completed.stderr
        report.seek(0)
        payload = report.read()
    counts = exceptional_pytest_counts(payload, "run-1")
    assert counts["pytest_calls"] == calls
    assert counts["setup_skips"] == setup_skips
    assert counts[outcome] == 1
    assert counts["passed"] == passed
    # Terminal statistics may repair the counts while the hook's digest still
    # records an ordinary pass or skip for a bare xfail marker.
    rows = [f"test_sample.py::test_case\0{outcome.upper()}"]
    if passed:
        rows.append("test_sample.py::test_other\0PASSED")
    assert parse_child_report(payload)["outcomes_sha256"] == sha256("\0".join(rows).encode()).hexdigest()
    assert not exceptional_pytest_counts(payload, "another-run")
    runtime = SimpleNamespace(owner=SimpleNamespace(current_step=1), revision="r")
    receipt = record_check_output(
        runtime, selector="test_sample.py", execution_id="run-1", exit_code=0, status="PASS",
        typed_observation={"counts": counts}, reached_observation=None if calls else False,
        stdout=completed.stdout)
    assert receipt["status"] == receipt["outcome"] == "PASS"
    assert receipt["reached_observation"] is bool(calls)
    assert receipt["counts"] == counts
    certificate = certificate_from_output("", exit_code=0, check_receipts=[receipt])
    assert certificate.observed == (passed if outcome == "skipped" else calls)
    assert certificate.observed + certificate.excluded == certificate.eligible


def test_generic_success_cannot_infer_pre_call_skip_from_text_or_a_counter():
    result = classify_check_outcome(
        "PASS", exit_code=0, counts={"pytest_calls": 0}, stdout="1 skipped in 0.01s")
    assert result == ("PASS", "NONE", True)


def test_expected_failure_in_setup_never_supplies_a_call_to_verification(monkeypatch):
    monkeypatch.setenv("STATEFRAME_VACUITY_TRUTH", "on")
    counts = {"collected": 1, "passed": 0, "failed": 0, "skipped": 0, "xfailed": 1}
    disabled = {"kind": "check_receipt", "status": "PASS", "outcome": "PASS",
                "execution_id": "a", "revision": "r", "selector": "test_a.py",
                "execution_complete": True, "reached_observation": False,
                "counts": {**counts, "pytest_calls": 0, "setup_skips": 1, "setup_xfailed": 1}}
    single = certificate_from_output("", exit_code=0, check_receipts=[disabled])
    assert (single.observed, single.excluded, single.status) == (0, 1, "UNKNOWN")
    projected = current_view(single, {"revision": "r"}, journal_records=[disabled])
    assert projected.last_status == "PASS"
    assert "observed=UNAVAILABLE" in render_certificate(projected)
    executed = {**disabled, "execution_id": "b", "selector": "test_b.py",
                "reached_observation": True, "counts": {**counts, "pytest_calls": 1, "setup_skips": 0}}
    pair = certificate_from_output("", exit_code=0, check_receipts=[disabled, executed])
    assert (pair.observed, pair.excluded, pair.eligible) == (1, 1, 2)


@pytest.mark.parametrize("payload", [None, b"", b"{", b"{}", b"0" * 16385])
def test_missing_or_malformed_reports_do_not_enrich(payload):
    from kernel_test_run_spans import exceptional_pytest_counts

    assert exceptional_pytest_counts(payload, "run-1") == {}


@pytest.mark.parametrize("changes", [
    {"execution_id": ""}, {"pytest_exit_code": 1}, {"failure_phases": ["SETUP"]},
    {"selected_count": 2}, {"finished_count": 0}, {"deselected_count": 1},
    {"pytest_calls": True}, {"setup_skips": None}, {"setup_skips": 0},
    {"setup_xfailed": 1}, {"setup_xfailed": False}, {"counts": {"collected": 2}},
    {"counts": {"passed": None}}, {"counts": {"failed": 1}}, {"counts": {"errored": 1}},
    {"counts": {"skipped": 0, "passed": 1}, "pytest_calls": 1, "setup_skips": 0},
    {"counts": {"skipped": 0, "xpassed": 1}},
])
def test_unverified_or_ordinary_runs_do_not_enrich(changes):
    from kernel_test_run_spans import exceptional_pytest_counts

    counts = {"collected": 1, "passed": 0, "failed": 0, "errored": 0, "skipped": 1,
              "xfailed": 0, "xpassed": 0, "deselected": 0}
    row = {"schema": CHILD_PROFILE_SCHEMA, "execution_id": "run-1", "pytest_exit_code": 0,
           "selected_count": 1, "finished_count": 1, "deselected_count": 0, "failure_phases": [],
           "pytest_calls": 0, "setup_skips": 1, "setup_xfailed": 0, **changes}
    row["counts"] = {**counts, **changes.get("counts", {})}
    assert exceptional_pytest_counts(json.dumps(row).encode(), "run-1") == {}


@pytest.mark.host_sandbox
def test_selected_skip_is_visible_on_the_next_native_request_without_timing(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def answer(): return 42\n")
    (repo / "test_app.py").write_text(
        "import pytest\nfrom app import answer\n"
        "@pytest.mark.skip\ndef test_feature(): assert answer() == 99\n"
        "def test_control(): assert answer() == 42\n")
    (repo / "pytest.ini").write_text("[pytest]\naddopts = -qq\n")
    target = "test_app.py::test_feature"
    src = Path(__file__).resolve().parents[1] / "src"
    profile = json.loads((src / "stateframe/profiles/r2hc3.json").read_text())
    profile["switches"]["STATEFRAME_TEST_RUN_SPANS"] = "off"
    settings = tmp_path / "profile.json"
    settings.write_text(json.dumps(profile))
    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [
        {"tool": "run_tests", "required": True, "arguments": {"target": target}},
        {"tool": "read", "required": True, "arguments": {"path": "app.py"}},
    ]})
    server = serve(script)
    run = tmp_path / "run"
    env = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    env.update(PYTHONPATH=str(src), STATEFRAME_HOME=isolated_stateframe_home())
    try:
        result = run_monitored([
            sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--run-dir", str(run),
            "--task", "Inspect app.py and its tests without editing.", "--check", "test_app.py",
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--profile", str(settings), "--max-turns", "2", "--test-python", sys.executable,
            "--no-run-environment", "--quiet",
        ], env=env, capture_output=True, text=True, expected_seconds=scaled(240))
        assert len(script.requests) == 2, result.stdout + result.stderr
        script.assert_consumed()
    finally:
        server.shutdown()
        server.server_close()
    events = measurement_events(run)
    assert not any(row["kind"] == "test_run_profile" for row in events)
    receipt = next(row for row in reversed(events)
                   if row["kind"] == "check_receipt" and row["selector"] == target)
    assert receipt["status"] == receipt["outcome"] == "PASS"
    assert receipt["reached_observation"] is False
    assert receipt["counts"]["skipped"] == receipt["counts"]["setup_skips"] == 1
    assert receipt["counts"]["passed"] == receipt["counts"]["pytest_calls"] == 0
    tool, = [msg["content"] for msg in script.requests[1]["messages"] if msg["role"] == "tool"]
    assert receipt["summary"] in tool
    assert "pytest exit 0" in tool and "ALL TESTS PASSED" not in tool
    assert "PASSED (partial check)" not in tool
