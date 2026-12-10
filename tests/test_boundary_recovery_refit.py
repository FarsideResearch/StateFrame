"""Live boundary recovery must rebind and refit its one fresh provider frame."""
from __future__ import annotations

import json

import pytest

from _journal import measurement_events
from test_boundary_unrecoverable_live import _run_case

_REFIT_TASK = (
    "Task: Create vaultdocs/permissions.py containing exactly the module "
    "docstring 'Policy-based permissions for Vaultdocs.'"
)
_REFIT_STEPS = (
    {"tool": "file_create", "arguments": {
        "path": "vaultdocs/permissions.py",
        "content": '"""Policy-based permissions for Vaultdocs."""\n',
    }},
    {"tool": "done", "arguments": {}},
)


@pytest.fixture(scope="module")
def refitted_recovery(tmp_path_factory):
    return _run_case(
        tmp_path_factory.mktemp("boundary-recovery-refit"),
        initial_output_tokens=4000,
        fault_steps=(1,),
        expected_output_tokens=45_000,
        prompt_budget=None,
        task_text=_REFIT_TASK,
        check_requested_docstring=True,
        script_steps=_REFIT_STEPS,
    )


@pytest.mark.host_sandbox
def test_two_output_reserve_reductions_recover_with_one_fitted_fresh_frame(
        refitted_recovery):
    run, requests, _task_result_path = refitted_recovery
    events = measurement_events(run)
    reductions = [row for row in events if row.get("kind") == "output_reserve_reduced"]
    failures = [row for row in events if row.get("kind") == "boundary_failure"]
    recoveries = [row for row in events if row.get("kind") == "boundary_live_recovery"]
    refits = [row for row in events if row.get("kind") == "boundary_recovery_refit"]

    assert len(reductions) >= 2
    assert len(failures) == 1
    assert sum(row.get("sequence", 0) < failures[0].get("sequence", 0)
               for row in reductions) >= 2
    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "continued"]
    assert len(refits) == 1
    refit, = refits
    assert refit["outcome"] == "fit"
    assert type(refit.get("prompt_tokens")) is int
    assert type(refit.get("max_tokens")) is int
    assert type(refit.get("prompt_limit")) is int
    assert type(refit.get("reduced_prompt_limit")) is int
    assert refit["allocation_binding_fresh"] is True
    assert refit["allocation_request_lineage"] == refit["request_id"]
    assert refit["prompt_limit"] == refit["reduced_prompt_limit"]
    assert refit["prompt_tokens"] <= refit["prompt_limit"]
    assert refit["prompt_tokens"] + refit["max_tokens"] + refit["margin"] <= refit["n_ctx"]
    assert refit["margin"] == 1024

    resumed = next(row for row in recoveries if row.get("outcome") == "continued")
    assert resumed["resumed_request_id"] != failures[0]["request_id"]
    assert any(row.get("kind") == "request_submitted"
               and row.get("request_id") == resumed["resumed_request_id"] for row in events)
    assert any(row.get("kind") == "response_received"
               and row.get("request_id") == resumed["resumed_request_id"] for row in events)
    submitted = next(row for row in events
                     if row.get("kind") == "request_submitted"
                     and row.get("request_id") == resumed["resumed_request_id"])
    assert submitted["sequence"] < refit["sequence"]
    assert len(requests) == 2


@pytest.mark.host_sandbox
def test_second_consecutive_boundary_failure_keeps_typed_terminal_reason(tmp_path):
    run, _requests, _task_result_path = _run_case(
        tmp_path,
        initial_output_tokens=4000,
        fault_steps=(1, 2),
        expected_output_tokens=45_000,
        prompt_budget=None,
        task_text=_REFIT_TASK,
        check_requested_docstring=True,
        script_steps=_REFIT_STEPS,
        max_turns=4,
        assert_consumed=False,
    )
    events = measurement_events(run)
    recoveries = [row for row in events if row.get("kind") == "boundary_live_recovery"]
    result = json.loads((run / "engine-result.json").read_text())["result"]

    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "failed"]
    assert result["result"] == "HARNESS_CONTRACT"
    assert result["error_type"] == "BoundaryRecoveryAttemptFailed"
    assert result["failure_origin"] == "harness"
    assert result["error_message"] == (
        "live request boundary recovery failed after one fresh-frame attempt")
