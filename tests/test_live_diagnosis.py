"""Failure attribution through the runtime's test action and observation projection."""
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from detreason.diagnosis import attribute
from engine_run import run_monitored
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_v46_mechanism_wiring import after_observation

from stateframe.scripted_endpoint import Script, serve

_SETUP_TEST = '''\
import pytest


@pytest.fixture
def value_fixture():
    raise ImportError("fixture dependency is unavailable")


def test_setup(value_fixture):
    assert value_fixture == 0
'''
_CALL_TEST = "def test_value():\n    assert 0 == 1\n"
_MIXED_TEST = _SETUP_TEST + "\n\n" + _CALL_TEST
_SETUP_NOTICE = (
    "[diagnosis] fix.setup; next=Inspect the test setup or collection error "
    "and re-run the check once it can execute."
)
_ASSERTION_NOTICE = (
    "pytest exit 1 — TESTS FAILED — the traceback below names the assertion; "
    "your patch is wrong or incomplete."
)


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("source", "phase", "outcome", "phases", "cause", "hide_traceback"), [
    pytest.param(_SETUP_TEST, "SETUP", "INVALID_CHECK", ["SETUP"], "fix.setup", False, id="setup"),
    pytest.param(_SETUP_TEST, "SETUP", "INVALID_CHECK", ["SETUP"], "fix.setup", True, id="setup-no-traceback"),
    pytest.param('raise ImportError("test dependency is unavailable")\n',
                 "COLLECTION", "INVALID_CHECK", ["COLLECTION"], "fix.setup", False, id="collection"),
    pytest.param(_CALL_TEST, "OBSERVATION", "BEHAVIOR_FAIL", None, "fix.pick.model", False, id="call"),
    pytest.param(_MIXED_TEST,
                 "OBSERVATION", "BEHAVIOR_FAIL", ["CALL", "SETUP"], "fix.pick.model", False, id="mixed"),
])
def test_pytest_action_receipt_and_diagnosis(tmp_path, source, phase, outcome, phases, cause, hide_traceback):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "example.py").write_text("VALUE = 0\n")
    target = "tests/test_example.py"
    (repo / target).write_text(source)
    if hide_traceback:
        (repo / "pytest.ini").write_text("[pytest]\naddopts = --tb=no\n")
    elif source == _CALL_TEST:
        # Keep the assertion and traceback, but suppress pytest's wall-clock summary.
        (repo / "pytest.ini").write_text("[pytest]\naddopts = -qq\n")
    if source == _MIXED_TEST:
        # The normal runner stops on the first failure. Exercise two failed phases
        # within the same subprocess by letting pytest run the whole file.
        (repo / "tests/conftest.py").write_text(
            "def pytest_configure(config):\n    config.option.maxfail = 0\n")

    # The child reads these switches from the run profile.
    product_source = Path(__file__).resolve().parents[1] / "src"
    profile = json.loads((product_source / "stateframe/profiles/r2hc3.json").read_text())
    profile["switches"].update(
        STATEFRAME_DETREASON_DIAGNOSIS="on",
        STATEFRAME_AUTO_VERIFY="off",
        STATEFRAME_TEST_RUN_SPANS="off",
    )
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))

    script = Script({"model": "scripted", "steps": [
        *([{"tool": "run_tests", "required": True, "arguments": {"target": target}}] * 2),
        {"tool": "done", "required": False, "arguments": {"summary": "Reviewed the test result."}},
    ], "tokenize": {"mode": "ok"}})
    server = serve(script)
    run = tmp_path / "run"
    env = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    env.pop("PYTEST_ADDOPTS", None)
    env.update(
        PYTHONPATH=str(product_source),
        STATEFRAME_HOME=isolated_stateframe_home(),
    )
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Run and inspect the public check.", "--endpoint",
             f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable,
             "--profile", str(profile_path), "--max-turns", "3", "--quiet"],
            env=env, capture_output=True, text=True, expected_seconds=scaled(240),
        )
        script.assert_consumed()
        assert len(script.requests) >= 3, result.stdout + result.stderr
    finally:
        server.shutdown()
        server.server_close()

    events = measurement_events(run)
    assert not any(e.get("kind") == "test_run_profile" for e in events)
    receipts = {e["execution_id"]: e for e in events if e.get("kind") == "check_receipt"
                and e.get("selector") == target}
    observations = [e["observation"]["observation"] for e in events
                    if e.get("kind") == "observation_committed"
                    and e["observation"]["action"] == f"test {target}"]
    findings = [e["payload"]["primary"] for e in events if e.get("kind") == "diagnosis_fired"]
    actions = [e["receipt"] for e in events if e.get("kind") == "action_receipt"
               and e["receipt"].get("kind") == "test" and e["receipt"].get("intent") == target]
    recorded = [(e["failure_phase"], e["outcome"], e.get("failure_phases"))
                for e in receipts.values()]
    # Host checks can run the same selector between the two explicit actions.
    assert len(recorded) >= 2
    assert all(row == (phase, outcome, phases) for row in recorded), (recorded, observations, findings)
    assert len(observations) == 2
    assert all(f"outcome={outcome} " in obs and f"failure_phase={phase} " in obs for obs in observations)
    assert findings == [cause], (recorded, observations, findings)
    assert [action.get("failure_phases") for action in actions] == [phases] * 2
    user_messages = [m["content"] for request in script.requests[2:]
                     for m in request["messages"] if m["role"] == "user"]
    if cause == "fix.setup":
        marker = _SETUP_NOTICE.encode()
        assert sum(body.count(marker) for body in script.request_bytes) == 1
        solver_wire = [body for request, body in zip(script.requests, script.request_bytes, strict=True)
                       if request.get("tools")]
        assert solver_wire[-1].count(marker) == 1
        receipt, = [e for e in events
                    if e["kind"] == "v46_mechanism_notice_delivered" and e["notice"] == _SETUP_NOTICE]
        assert receipt["content_bytes"] == len(marker)
        carried, = [e for e in events if e["kind"] == "carried_content_on_wire"
                    and e["request_id"] == receipt["request_id"]
                    and "v46_mechanism_notice" in e["contents"]]
        assert carried["body_sha256"] == "sha256:" + sha256(solver_wire[-1]).hexdigest()
        assert all("[diagnosis] fix.pick.model" not in message for message in user_messages)
        assert all("your patch is wrong" not in observation for observation in observations)
        assert all(f"{phase} ERROR" in observation for observation in observations)
        assert all(row["reached_observation"] is False and row["counts"]["errored"] == 1
                   for row in receipts.values())
    else:
        assert all(_SETUP_NOTICE not in message for message in user_messages)
        assert any(f"[diagnosis] {cause}; next=" in message for message in user_messages)
        assert all(_ASSERTION_NOTICE in observation.splitlines() for observation in observations)


def test_mixed_selector_receipts_keep_the_call_failure(monkeypatch):
    from kernel_check_receipts import check_failure_phases

    phases = check_failure_phases([
        {"outcome": "PASS", "failure_phase": "NONE"},
        {"outcome": "INVALID_CHECK", "failure_phase": "SETUP", "failure_phases": ["SETUP"]},
        {"outcome": "BEHAVIOR_FAIL", "failure_phase": "OBSERVATION"},
    ])
    assert phases == ["OBSERVATION", "SETUP"]
    monkeypatch.setenv("STATEFRAME_DETREASON_DIAGNOSIS", "on")
    monkeypatch.setenv("STATEFRAME_QGATES", "off")
    events = []
    runtime = SimpleNamespace(
        owner=SimpleNamespace(current_step=1),
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))),
        last_completed_receipt={"kind": "test", "failure_phases": phases},
    )
    for _ in range(2):
        after_observation(runtime, "test tests", "________ ERROR at setup of test_value ________")
    finding, = [fields["payload"] for kind, fields in events if kind == "diagnosis_fired"]
    assert finding["primary"] == "fix.pick.model"


def test_counts_and_phase_timing_recover_setup_without_node_reports():
    from kernel_check_receipts import pytest_failure_evidence

    report = {"pytest_exit_code": 1, "counts": {"collected": 1, "errored": 1, "failed": 0},
              "phase_ns": {"setup": 100, "call": 0, "teardown": 50}}
    assert pytest_failure_evidence(report, "1 error in 0.10s", 1) == {
        "outcome": "INVALID_CHECK", "failure_phase": "SETUP", "failure_phases": ["SETUP"],
        "counts": report["counts"], "reached_observation": False,
    }


@pytest.mark.parametrize(("observation", "cause"), [
    pytest.param(
        (
            "________ ERROR collecting tests/test_example.py ________\n"
            "ImportError while importing test module 'tests/test_example.py'.\n"
            "tests/conftest.py:4: in <module>\n"
            "E   ModuleNotFoundError: No module named 'fixture_support'\n"
            "======== 1 error in 0.10s ========"
        ),
        "fix.setup",
        id="collection-import-error",
    ),
    pytest.param(
        (
            "________ ERROR at setup of test_value ________\n"
            "E   RuntimeError: fixture failed\n"
            "ERROR tests/test_example.py::test_value"
        ),
        "fix.setup",
        id="fixture-setup-error",
    ),
    pytest.param(
        (
            "________ ERROR at setup of test_value ________\n"
            "E       fixture 'missing_fixture' not found\n"
            "ERROR tests/test_example.py::test_value"
        ),
        "fix.setup",
        id="fixture-not-found",
    ),
    pytest.param(
        (
            "E   AssertionError: assert 0 == 1\n"
            "FAILED tests/test_example.py::test_value - AssertionError"
        ),
        "fix.pick.model",
        id="call-assertion",
    ),
])
def test_repeated_test_observation(monkeypatch, observation, cause):
    monkeypatch.setenv("STATEFRAME_DETREASON_DIAGNOSIS", "on")
    monkeypatch.setenv("STATEFRAME_QGATES", "off")
    events = []
    runtime = SimpleNamespace(
        owner=SimpleNamespace(current_step=1),
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))),
    )
    for _ in range(2):
        after_observation(runtime, "test tests/test_example.py", observation)

    finding, = [fields["payload"] for kind, fields in events if kind == "diagnosis_fired"]
    assert finding["primary"] == cause
    if cause == "fix.setup":
        assert runtime._v46_mechanism_notice == _SETUP_NOTICE
    else:
        assert runtime._v46_mechanism_notice.startswith("[diagnosis] fix.pick.model; next=")


def test_legacy_line_number_echo_is_a_harness_failure():
    finding = attribute({
        "score": {"located": 1, "tests_pass": 0},
        "attempts": [{"n": 0, "gate": "syntax_error", "raw": "12: return value\n13: end"}],
    })
    assert finding["primary"] == "fix.harness"


@pytest.mark.parametrize(("receipt", "cause"), [
    pytest.param({"failure_phase": "SETUP", "result_class": "FAIL"},
                 "fix.setup", id="receipt-setup-phase"),
    pytest.param({"failure_phase": "UNKNOWN", "result_class": "COLLECTION_ERROR"},
                 "fix.setup", id="receipt-collection-class"),
    pytest.param({"failure_phase": "ASSERTION", "result_class": "FAIL"},
                 "fix.pick.model", id="receipt-assertion-phase"),
])
def test_host_phase_does_not_depend_on_traceback_text(monkeypatch, receipt, cause):
    monkeypatch.setenv("STATEFRAME_DETREASON_DIAGNOSIS", "on")
    monkeypatch.setenv("STATEFRAME_QGATES", "off")
    events = []
    runtime = SimpleNamespace(
        owner=SimpleNamespace(current_step=1),
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))),
        step_ledger=None,
        last_completed_receipt={"kind": "test", **receipt},
        observations=[],
        _idealpath_owner=lambda: None,
    )
    for _ in range(2):
        StateFrameRuntime.observe(runtime, "run_tests", "Check failed.")
    finding, = [fields["payload"] for kind, fields in events if kind == "diagnosis_fired"]
    assert finding["primary"] == cause
    if cause == "fix.setup":
        assert finding["evidence"]["result_class"] == "SETUP_ERROR"
