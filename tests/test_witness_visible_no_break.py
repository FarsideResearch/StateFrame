"""Prove public regression checks reach the solver through ordinary wire delivery."""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, replace
from types import SimpleNamespace

import enginecheck
import pytest
from test_jit_wire_delivery_e2e import _step
from test_witness_decoupled_loop import _events, _scenario
from tools.pinned_tree import pinned_tree

SWITCH = "STATEFRAME_VISIBLE_NO_BREAK"
BEFORE_VISIBLE_NO_BREAK = "899f84bcc4256069c75afd07897f80a7c738ff62"
NODE = "tests/test_core.py::test_add[original case]"
CARRIED = (
    "Executed check: these visible tests PASSED before your last edits and FAIL now (regression):\n"
    f"{NODE}"
).replace("\n", "\\n").encode()


def _visible_scenario(tmp_path, *, verify_repair=True, profile_switches=None):
    def edit(before, after):
        return _step("str_replace", path="pkg/core.py", old_str=before, new_str=after)

    check = _step("run_tests", target="tests/test_core.py")
    read = _step("read", path="pkg/core.py")
    steps = [check, edit("return a + b", "return a - b"), read, edit("return a - b", "return b + a")]
    if verify_repair:
        steps.append(check)
    steps.append(_step("done", summary="Verified the behavior."))
    scenario = _scenario(tmp_path, steps, starter="return a + b", obligations="off",
                         profile_switches=profile_switches)
    files = {**scenario.files, "tests/test_core.py": b"""
import pytest
from pkg.core import add

@pytest.mark.parametrize("value", [2], ids=["original case"])
def test_add(value):
    assert add(value, 3) == 5

def test_outside_scope():
    if add(2, 3) == 5:
        pytest.skip("Inactive while the public case is passing")
    pytest.fail("Outside the recorded node set")
"""}
    return replace(scenario, files=files)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("testmaker", ["off", "on"])
def test_visible_regression_reaches_next_solver_without_witnesses(tmp_path, testmaker):
    scenario = _visible_scenario(tmp_path, profile_switches={
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_WITNESS_DECOUPLED": "off",
        "STATEFRAME_WITNESS_EXECUTION": "off",
        "STATEFRAME_HOST_AUTOPILOT": "off",
        "STATEFRAME_TESTMAKER": testmaker,
    })
    trace = enginecheck.run(scenario, tmp_path / "enabled")

    assert trace.exit_code == 0, trace.output
    assert not _events(trace, "auto_verify_started")
    checked = _events(trace, "visible_no_break_checked")
    assert [row["n_nodes"] for row in checked] == [1, 1]
    assert checked[0]["revision"] != checked[1]["revision"]
    regressed, = _events(trace, "visible_no_break_regressed")
    assert regressed["n"] == 1
    red, cleared = [row for row in _events(trace, "witness_executed")
                    if row.get("source") == "visible_regression"]
    assert [red["outcome"], cleared["outcome"]] == ["product_red", "pass"]
    assert red["node_id"] == cleared["node_id"] == NODE
    assert [red["revision"], cleared["revision"]] == [row["revision"] for row in checked]
    assert "assert -1 == 5" in red["observation"]
    assert red["failure_location"].startswith("tests/test_core.py:")
    delivery, = _events(trace, "witness_red_delivered")
    assert delivery["receipt_id"] == red["receipt_id"]
    assert [index for index, body in enumerate(trace.requests) if CARRIED in body] == [2]
    assert not any(row.get("selector") == NODE for row in _events(trace, "check_receipt"))


@pytest.mark.host_sandbox
def test_visible_check_arms_only_passing_nodes_in_a_failing_suite(tmp_path):
    scenario = _visible_scenario(tmp_path, profile_switches={
        SWITCH: "on",
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_WITNESS_DECOUPLED": "off",
        "STATEFRAME_WITNESS_EXECUTION": "off",
        "STATEFRAME_HOST_AUTOPILOT": "off",
    })
    path = "tests/test_core.py"
    existing_red = "test_already_failing"
    files = {**scenario.files, path: scenario.files[path] + f"""
def {existing_red}():
    pytest.fail("Fails on every revision")
""".encode()}
    trace = enginecheck.run(replace(scenario, files=files), tmp_path / "mixed")

    assert not any(row["outcome"] == "PASS" for row in _events(trace, "check_receipt"))
    red, = [row for row in _events(trace, "witness_executed") if row["outcome"] == "product_red"]
    assert red["node_id"] == NODE
    delivery, = _events(trace, "witness_red_delivered")
    assert delivery["node_id"] == NODE
    regression_request, = [raw for raw in trace.requests if CARRIED in raw]
    tail = next(row["content"] for row in json.loads(regression_request)["messages"]
                if isinstance(row["content"], str) and "FAIL now (regression)" in row["content"])
    listed_nodes = tail.split("FAIL now (regression):\n", 1)[1].split("\n\n", 1)[0]
    assert listed_nodes.splitlines() == [NODE]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("auto_switch", ["STATEFRAME_AUTO_VERIFY", "STATEFRAME_HOST_AUTOPILOT"])
def test_auto_verify_reuses_exact_nodes_even_after_fail_fast(tmp_path, monkeypatch, auto_switch):
    package = tmp_path / "instrumented"
    shutil.copytree(enginecheck.ROOT / "src/stateframe", package / "src/stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    module = package / "src/stateframe/engine/kernel_pytest_expectations.py"
    with module.open("a", encoding="utf-8") as stream:
        stream.write("""
_original_run_reported = run_reported

def run_reported(*args, **kwargs):
    from kernel_pilot import ACTIVE_RUNTIME
    from probes.react_repair import _VISIBLE_RECHECK

    result, report = _original_run_reported(*args, **kwargs)
    runtime = ACTIVE_RUNTIME.get()
    if (runtime is not None and report and kwargs.get("visible")
            and (runtime._auto_verify_running or _VISIBLE_RECHECK.get() is not None)):
        runtime.journal.emit("fixture_observed_nodes", dispatch=False,
                             automatic=runtime._auto_verify_running,
                             outcomes=report["outcomes"], partial=report.get("partial", False))
    return result, report
""")
    monkeypatch.setattr(enginecheck, "ROOT", package)
    scenario = _visible_scenario(tmp_path, verify_repair=False, profile_switches={
        SWITCH: "on",
        "STATEFRAME_HOST_AUTOPILOT": "off",
        auto_switch: "on",
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_WITNESS_DECOUPLED": "off",
        "STATEFRAME_WITNESS_EXECUTION": "off",
        "STATEFRAME_TESTMAKER": "off",
    })
    early = "tests/test_core.py::test_early"
    later = "tests/test_core.py::test_later"
    path = "tests/test_core.py"
    files = {**scenario.files, path: scenario.files[path].replace(
        b"@pytest.mark.parametrize", b"def test_early():\n    assert add(2, 0) == 2\n\n"
        b"@pytest.mark.parametrize",
    ) + b"\ndef test_later():\n    assert add(1, 2) == 3, 'later failure'\n"}
    trace = enginecheck.run(replace(scenario, files=files), tmp_path / "both")

    assert trace.exit_code == 0, trace.output
    environment = json.loads((trace.run_dir / "spec.json").read_text())["environment"]
    for switch in ("STATEFRAME_AUTO_VERIFY", "STATEFRAME_HOST_AUTOPILOT"):
        assert environment[switch] == ("on" if switch == auto_switch else "off")
    executions = _events(trace, "fixture_observed_nodes")
    assert [(row["automatic"], row["partial"]) for row in executions] == [
        (True, True), (False, False), (True, False),
    ]
    assert executions[0]["outcomes"] == {early: "passed", NODE: "failed"}
    assert executions[1]["outcomes"] == {later: "failed"}
    assert all(executions[2]["outcomes"][node] == "passed" for node in (early, NODE, later))
    completed = _events(trace, "auto_verify_completed")
    assert [row["exit_code"] for row in completed] == [1, 0]
    receipt_ids = completed[0]["canonical_check_receipt_ids"]
    assert any(row["receipt_id"] in receipt_ids and row["outcome"] == "BEHAVIOR_FAIL"
               for row in _events(trace, "check_receipt"))
    red, = [row for row in _events(trace, "witness_executed") if row["outcome"] == "product_red"]
    assert red["node_id"] == later
    assert red["observation"] == "AssertionError: later failure"
    delivered, = _events(trace, "witness_red_delivered")
    assert delivered["node_id"] == later
    regression_request, = [raw for raw in trace.requests if b"FAIL now (regression)" in raw]
    assert CARRIED not in regression_request
    assert later.encode() in regression_request and b"AssertionError: later failure" in regression_request


@pytest.mark.host_sandbox
def test_visible_no_break_off_preserves_solver_request_bytes(tmp_path, tmp_path_factory):
    from test_done_deferral import _keep_base_switches

    scenario = _visible_scenario(tmp_path)
    switches = {
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_WITNESS_DECOUPLED": "off",
    }
    base = pinned_tree(BEFORE_VISIBLE_NO_BREAK, tmp_path_factory)
    profile_flag, profile, *other_args = scenario.cli_args
    base_profile = tmp_path / "before-profile.json"
    shutil.copyfile(profile, base_profile)
    base_scenario = replace(scenario, switches=switches,
                            cli_args=(profile_flag, str(base_profile), *other_args))
    _keep_base_switches(base_scenario, base)
    before = enginecheck.run(base_scenario, tmp_path / "before", source_root=base)
    trace = enginecheck.run(
        replace(scenario, switches={**switches, "STATEFRAME_TESTMAKER": "off", SWITCH: "off"}),
        tmp_path / "disabled")

    assert trace.exit_code == before.exit_code == 0, trace.output + before.output
    assert trace.requests == before.requests
    assert not any(row["kind"].startswith("visible_no_break_") for row in trace.events)
    assert not _events(trace, "witness_executed")
    assert not any(CARRIED in body for body in trace.requests)
    assert len(_events(trace, "check_receipt")) == len(_events(before, "check_receipt"))


def test_visible_recheck_shares_a_deadline_across_batches(tmp_path, monkeypatch):
    from stateframe.engine.probes import react_repair

    nodes = tuple(f"tests/test_check.py::test_check[{index}]" for index in range(97))
    calls = []
    now = 10.0

    def run_tests(_root, _fn, _explicit, _rel, *, row):
        nonlocal now
        batch, deadline = react_repair._VISIBLE_RECHECK.get()
        calls.append((batch, deadline))
        react_repair._VISIBLE_CHECK_CAPTURE.get()[0].update(dict.fromkeys(batch, "passed"))
        now = deadline
        return "pytest exit 0"

    monkeypatch.setattr(react_repair, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(react_repair, "run_tests", run_tests)
    result = react_repair._check_visible_nodes(tmp_path, "", {"rel": "checks.py"}, nodes, "revision")

    assert calls == [(nodes[:96], 130.0)]
    assert not result.passed
    assert result.outcomes == dict.fromkeys(nodes[:96], "passed")


def test_visible_no_break_default_preserves_an_explicit_profile_setting(monkeypatch):
    from stateframe import runner

    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setattr(runner, "engine_switches", lambda _engine_dir: {SWITCH})
    assert runner.resolve_opt_in_switches()[SWITCH] == "on"
    assert SWITCH not in runner.resolve_opt_in_switches(profile={SWITCH: "off"})

    monkeypatch.setenv(SWITCH, "off")
    assert runner.resolve_opt_in_switches(profile={SWITCH: "on"})[SWITCH] == "off"


def test_outcomes_are_reusable_only_on_the_observed_tree():
    from unittest.mock import Mock

    from kernel_visible_regression import recheck_nodes, record_automatic_outcomes
    from kernel_witness_execution import VisibleCheckResult

    passed, uncovered = "tests/test_check.py::test_pass", "tests/test_check.py::test_remaining"
    nodes = (NODE, passed, uncovered)
    baseline = {"nodes": nodes}
    check = {"outcome": "BEHAVIOR_FAIL", "receipt_id": "failed-check"}
    record_automatic_outcomes(baseline, "old", {
        "outcomes": {NODE: "failed", passed: "passed", "unrelated": "failed"},
        "failures": {NODE: ["AssertionError: result", "tests/test_core.py", 9]},
    }, check)
    runtime = SimpleNamespace(
        _blind_witness_state={"visible_no_break": baseline},
        host_check_receipts=[check],
    )
    rerun = Mock(return_value=VisibleCheckResult(True, {uncovered: "passed"}))
    reused = recheck_nodes(runtime, nodes, "old", rerun)
    rerun.assert_called_once_with([uncovered])
    assert reused == VisibleCheckResult(
        False, {NODE: "failed", passed: "passed", uncovered: "passed"},
        {NODE: ("AssertionError: result", "tests/test_core.py:9")}, frozenset({NODE}),
    )

    rerun.reset_mock()
    runtime.host_check_receipts = [{"outcome": "UNKNOWN", "receipt_id": check["receipt_id"]}]
    no_receipt = recheck_nodes(runtime, nodes, "old", rerun)
    rerun.assert_called_once_with([uncovered])
    assert no_receipt.outcomes == reused.outcomes
    assert not no_receipt.carried_failures

    rerun.reset_mock()
    assert recheck_nodes(runtime, nodes, "new", rerun) == rerun.return_value
    rerun.assert_called_once_with(nodes)


def test_normal_check_rearms_fully_covered_baseline_without_skipping_open_red(tmp_path):
    from kernel_witness_execution import arm_visible_nodes

    runtime = SimpleNamespace()
    other = "tests/test_core.py::test_other"
    both_pass = {NODE: "passed", other: "passed"}
    arm_visible_nodes(tmp_path, runtime, {"product_revision": "initial"}, both_pass)
    state = runtime._blind_witness_state
    baseline = state["visible_no_break"]

    arm_visible_nodes(tmp_path, runtime, {"product_revision": "next"}, {NODE: "passed"})
    assert baseline["product_revision"] == "initial"
    arm_visible_nodes(tmp_path, runtime, {"product_revision": "next"}, both_pass)
    assert baseline["product_revision"] == "next"

    state["witness_execution"] = {"visible_reds": {NODE: "red-receipt"}}
    arm_visible_nodes(tmp_path, runtime, {"product_revision": "repaired"}, both_pass)
    assert baseline["product_revision"] == "next"


def test_removing_the_last_witness_preserves_current_visible_red(tmp_path, monkeypatch):
    from kernel_witness_execution import (
        _tree_revision,
        _verdict,
        _visible_verdict,
        execute_current,
    )

    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    revision = _tree_revision(tmp_path)
    red = _visible_verdict(NODE, revision, "product_red")
    retired = _verdict("O1", "tests/test_check.py::test_check", revision, "pass", "passed")
    state = {
        "visible_no_break": {"nodes": [NODE], "revision": revision, "product_revision": "current"},
        "witness_execution": {
            "revision": revision, "sources": {"O1": {}}, "delivered": {},
            "receipts": [asdict(retired), asdict(red)],
            "visible_passes": {}, "visible_reds": {NODE: red.receipt_id},
        },
    }

    assert execute_current(tmp_path, state, None) == (red,)
