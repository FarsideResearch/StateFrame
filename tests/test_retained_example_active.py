"""Scope and settlement of automatic reruns for an authored example."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import kernel_retained_example as example
import pytest
from kernel_measurement import digest
from kernel_pilot import ACTIVE_RUNTIME, ParentBudgetExhausted
from kernel_read_fixes import ContinuationLimits
from probes import react_repair
from test_retained_example import FAIL, GREEN, NODE, PATH, RED, completion, make_runtime

EXECUTION = "retained-example:active-check"
EDIT = {"result_class": "APPLIED"}


def child_report(code=1):
    outcome = "passed" if code == 0 else "failed"
    return {
        "execution_id": EXECUTION, "pytest_exit_code": code,
        "selected_count": 1, "finished_count": 1, "pytest_calls": 1, "deselected_count": 0,
        "selected_nodeids_sha256": hashlib.sha256(NODE.encode()).hexdigest(),
        "outcomes_sha256": hashlib.sha256((NODE + "\0" + outcome.upper()).encode()).hexdigest(),
        "counts": dict.fromkeys(("passed", "failed", "errored", "skipped", "xfailed", "xpassed"), 0)
        | {"collected": 1, "deselected": 0, outcome: 1},
        "failure_phases": [] if code == 0 else ["CALL"],
    }


@pytest.fixture
def active(tmp_path):
    runtime, binding = make_runtime()
    original = tmp_path / PATH
    original.parent.mkdir()
    original.write_text("def test_merge():\n    assert 7 == 0\n", encoding="utf-8")
    binding["harness_files"][PATH] = "sha256:" + hashlib.sha256(original.read_bytes()).hexdigest()
    runtime.test_receipts = [completion(binding)]
    runtime.owner = SimpleNamespace(root=tmp_path, fn="merge", task_row={"rel": "prefs.py"},
                                    f2p_ids=[NODE], current_step=1)
    runtime.required_public_selectors = lambda: runtime.owner.f2p_ids
    runtime._is_product_edit = lambda receipt: receipt["result_class"] == "APPLIED"
    runtime.decision_budget = ContinuationLimits(limit=20, automatic_check_limit=5)
    runtime.journal.emit.return_value = {"event_id": "retained-active-result"}
    example.observe(runtime, NODE, binding, RED, FAIL)
    binding["product_revision"] = digest("edited product")
    token = ACTIVE_RUNTIME.set(runtime)
    try:
        yield runtime
    finally:
        ACTIVE_RUNTIME.reset(token)


@pytest.mark.parametrize("selectors", [[NODE], [PATH], ["tests"], ["."]])
def test_verified_caller_selection_charges_exactly_one_check(active, monkeypatch, selectors):
    active.owner.f2p_ids = selectors

    def native(root, _fn, _row, targets, _deadline):
        assert example.admit_recheck(active, root, targets)
        assert not example.admit_recheck(active, root, targets)
        example.capture(active, RED, active.binding(), code=1, child=child_report(),
                        execution_id=EXECUTION)

    runner = Mock(side_effect=native)
    monkeypatch.setattr(react_repair, "_run_visible_node_batches", runner)
    example.after_edit(active, EDIT)
    example.after_edit(active, EDIT)
    assert runner.call_count == 1
    assert active.decision_budget.automatic_checks_used == 1
    assert len(active.test_receipts) == 1
    assert active._retained_example.revision == active.binding()["product_revision"]
    assert active._retained_example.recheck_event_id == "retained-active-result"


@pytest.mark.parametrize("denial", [
    "pinned_file", "sibling_node", "earlier_file_run", "earlier_node_run",
    "model_scope", "custom_command", "generic", "shadow", "pinned_view", "budget", "deferred",
])
def test_declined_recheck_has_no_dispatch_fact_or_charge(active, monkeypatch, denial):
    if denial == "pinned_file":
        active.owner.task_row["public_check_paths"] = ["tests/test_other.py"]
    elif denial == "sibling_node":
        active.owner.f2p_ids = [PATH + "::test_other"]
    elif denial in {"earlier_file_run", "earlier_node_run"}:
        prior = completion(active.binding())
        prior["selector_scope"] = [PATH if denial == "earlier_file_run" else NODE]
        active.test_receipts.append(prior)
    elif denial == "model_scope":
        active.owner.f2p_ids = []
        active.required_public_selectors = lambda: [NODE]
    elif denial == "custom_command":
        active.owner.task_row["test_command"] = ["pytest", "-k", "other"]
    elif denial == "generic":
        active.owner.task_row["runner_kind"] = "generic"
    elif denial == "shadow":
        monkeypatch.setenv("STATEFRAME_EFFECT_BOUNDARY", "shadow")
    elif denial == "pinned_view":
        active.owner.task_row.update(original_test_hashes={"tests/conftest.py": "1" * 64},
                                     protect_tests="off")
    elif denial == "budget":
        active.decision_budget = ContinuationLimits(limit=20, automatic_check_limit=2)
    elif denial == "deferred":
        active._auto_verify_pending_edit = EDIT
    original = active._retained_example
    active.journal.emit.reset_mock()
    runner = Mock()
    monkeypatch.setattr(react_repair, "_run_visible_node_batches", runner)
    example.after_edit(active, EDIT)
    runner.assert_not_called()
    active.journal.emit.assert_not_called()
    assert active.decision_budget.automatic_checks_used == 0
    assert active._retained_example == original


@pytest.mark.parametrize("change", [
    {"execution_id": "wrong"}, {"selected_count": 2}, {"pytest_calls": 2},
    {"finished_count": 0}, {"failure_phases": ["SETUP"]}, {"pytest_exit_code": 0},
    {"selected_nodeids_sha256": "a" * 64}, {"outcomes_sha256": "b" * 64}, {"counts": {}},
])
def test_partial_or_contradictory_child_cannot_refresh_a_red(active, change):
    active._example_recheck = example.Recheck(
        NODE, deepcopy(active.binding()), time.monotonic() + 1, active.owner.root, admitted=True)
    example.capture(active, RED, active.binding(), code=1,
                    child={**child_report(), **change}, execution_id=EXECUTION)
    assert not hasattr(active, "_example_result")


def test_ordinary_edit_survives_optional_parent_refusal(active, monkeypatch):
    original = active._retained_example
    active.journal.emit.reset_mock()
    monkeypatch.setattr(react_repair, "_run_visible_node_batches",
                        Mock(side_effect=ParentBudgetExhausted("tool_work")))
    example.after_edit(active, EDIT)
    assert active._example_recheck is None
    assert active._example_result is None
    assert active._retained_example == original
    active.journal.emit.assert_not_called()


@pytest.mark.parametrize("status", ["passed", "failed", "effect_shadow"])
def test_native_exact_recheck_is_private(active, monkeypatch, status):
    import kernel_execution_policy
    import kernel_pytest_expectations

    original = active._retained_example
    code = int(status == "failed")
    report = RED if code else GREEN
    active.journal.emit.reset_mock()
    if status == "effect_shadow":
        monkeypatch.setattr(react_repair, "_effect_test_subprocess",
                            lambda *_args, **_kwargs: (None, "check shadowed"))

    def reported(command, *, execution_id, run, visible, **_kwargs):
        assert visible
        assert execution_id.startswith("retained-example:")
        return run(command), report

    def run(command, _root, *, readonly_workspace, observe_pytest, **_kwargs):
        assert readonly_workspace and observe_pytest
        assert active._example_recheck.admitted
        assert command[-1] == NODE
        payload = {**child_report(code), "schema": "stateframe-pytest-child-profile/1"}
        payload["execution_id"] = "retained-example:" + digest(
            {"binding": active.binding(), "nodes": [NODE]})
        return kernel_execution_policy.PolicyResult(
            completed=subprocess.CompletedProcess(command, code, "", ""),
            timed_out=False,
            process_group_killed=False,
            output_truncated=False,
            capabilities=Mock(spec=kernel_execution_policy.CapabilityReport),
            profile_payload=json.dumps(payload).encode(),
        )

    sandbox = Mock(side_effect=run)
    monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", sandbox)
    monkeypatch.setattr(kernel_pytest_expectations, "run_reported", reported)
    example.after_edit(active, EDIT)
    assert len(active.test_receipts) == 1
    if status == "effect_shadow":
        sandbox.assert_not_called()
        active.journal.emit.assert_not_called()
        assert active._retained_example == original
        assert active.decision_budget.automatic_checks_used == 0
    else:
        sandbox.assert_called_once()
        active.journal.emit.assert_called_once()
        assert active.journal.emit.call_args.args == ("retained_example_rechecked",)
        assert active.journal.emit.call_args.kwargs["status"] == status
        if status == "passed":
            assert active._retained_example is None
        else:
            assert active._retained_example.revision == active.binding()["product_revision"]
