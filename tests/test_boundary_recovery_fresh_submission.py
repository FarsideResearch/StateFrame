"""Boundary recovery dispatches a refit through a fresh capture submission."""
from __future__ import annotations

import json
import time

import pytest

from _journal import journal_bytes, measurement_events
from _timeouts import scaled
from kernel_boundary_recovery import BoundaryRecoveryStop
from test_transport_recovery import BODY, WIRE, _server
from stateframe.engine.kernel_measurement import (
    AuditJournal, HarnessTransportError, RequestCapture,
)

import test_boundary_unrecoverable_live as live_case


_TASK = (
    "Task: Create vaultdocs/permissions.py containing exactly the module "
    "docstring 'Policy-based permissions for Vaultdocs.'"
)
_SCRIPT_STEPS = (
    {"tool": "file_create", "arguments": {
        "path": "vaultdocs/permissions.py",
        "content": '"""Policy-based permissions for Vaultdocs."""\n',
    }},
    {"tool": "done", "arguments": {}},
)


def _run_frozen_case(monkeypatch, tmp_path, *, fault_steps=(1,), max_turns=5):
    original_environment = live_case._scripted_environment

    def frozen_environment(checkout):
        environment = original_environment(checkout)
        environment.update({
            "STATEFRAME_PER_REQUEST_TIMEOUT_S": "5400",
            "STATEFRAME_TIMEOUT_RETRY_FROZEN": "on",
        })
        return environment

    monkeypatch.setattr(live_case, "_scripted_environment", frozen_environment)
    return live_case._run_case(
        tmp_path,
        initial_output_tokens=4000,
        fault_steps=fault_steps,
        expected_output_tokens=45_000,
        prompt_budget=None,
        task_text=_TASK,
        check_requested_docstring=True,
        script_steps=_SCRIPT_STEPS,
        max_turns=max_turns,
        assert_consumed=not (len(fault_steps) > 1),
    )


@pytest.mark.host_sandbox
def test_submitted_boundary_failure_recovers_with_a_fresh_submission_and_turn(
        monkeypatch, tmp_path):
    run, requests, _task_result_path = _run_frozen_case(monkeypatch, tmp_path)
    events = measurement_events(run)
    failures = [row for row in events if row.get("kind") == "boundary_failure"]
    recoveries = [row for row in events if row.get("kind") == "boundary_live_recovery"]
    refits = [row for row in events if row.get("kind") == "boundary_recovery_refit"]

    assert len(failures) == 1
    failed_id = failures[0]["request_id"]
    assert failures[0]["error_class"] == "RequestKindError"
    assert failures[0]["phase"] == "post_submission_guard"
    assert failures[0]["submitted"] is True
    assert failures[0]["response_received"] is False
    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "continued"]

    assert len(refits) == 1
    refit, = refits
    recovery_request_id = refit["request_id"]
    assert recovery_request_id != failed_id
    assert refit["attempt_id"] == recovery_request_id
    assert refit["dispatch_outcome"] == "response_received"
    submission = next(row for row in events
                     if row.get("kind") == "request_submitted"
                     and row.get("request_id") == recovery_request_id)
    response = next(row for row in events
                    if row.get("kind") == "response_received"
                    and row.get("request_id") == recovery_request_id)
    assert refit["transport_attempt_id"] == submission["event_id"]
    assert response["transport_attempt_id"] == submission["event_id"]
    assert submission["sequence"] < response["sequence"] < refit["sequence"]

    # The recovery response created the file; its tool result is present in the
    # following provider request and the scripted done response completes the run.
    assert len(requests) == 2
    assert any(
        "applied_edits" in str(message.get("content"))
        and "vaultdocs/permissions.py" in str(message.get("content"))
        for message in requests[1]["messages"]
    )


@pytest.mark.host_sandbox
def test_frozen_retry_guard_still_rejects_a_submitted_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_PER_REQUEST_TIMEOUT_S", "30")
    monkeypatch.setenv("STATEFRAME_TIMEOUT_RETRY_FROZEN", "on")
    journal = AuditJournal(tmp_path, "frozen-retry-guard", {})
    capture = RequestCapture(journal, 1, "snapshot")
    capture._transport_submission_started = True

    with _server(drops=1) as (endpoint, received, _connections):
        with pytest.raises(HarnessTransportError):
            capture._send_transport_with_retries(
                BODY, WIRE, endpoint, "", admission=None,
                socket_timeout=scaled(3), deadline=time.monotonic() + scaled(10),
                wall_timeout=scaled(3), backend_identity={}, request_extensions={},
                transport_attempt_limit=1, journal_timeouts=False,
                frozen_retry_only=True,
            )
        assert received == [WIRE]

    events = [json.loads(line) for line in journal_bytes(journal.path).splitlines()]
    assert any(row.get("kind") == "request_submitted"
               and row.get("request_id") == capture.request_id for row in events)
    assert not any(row.get("kind") == "response_received"
                   and row.get("request_id") == capture.request_id for row in events)
    with pytest.raises(
            BoundaryRecoveryStop,
            match="frozen transport retry requires an unsubmitted capture entrypoint"):
        capture.send_with_frozen_timeout_retry(
            {"messages": [{"role": "user", "content": "retry"}]}, endpoint, "",
        )


@pytest.mark.host_sandbox
def test_second_consecutive_boundary_failure_keeps_typed_terminal_reason(
        monkeypatch, tmp_path):
    run, _requests, _task_result_path = _run_frozen_case(
        monkeypatch, tmp_path, fault_steps=(1, 2), max_turns=4)
    events = measurement_events(run)
    recoveries = [row for row in events if row.get("kind") == "boundary_live_recovery"]
    result = json.loads((run / "engine-result.json").read_text())["result"]

    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "failed"]
    assert result["result"] == "HARNESS_CONTRACT"
    assert result["error_type"] == "BoundaryRecoveryAttemptFailed"
    assert result["failure_origin"] == "harness"
    assert result["error_message"] == (
        "live request boundary recovery failed after one fresh-frame attempt")


@pytest.mark.parametrize("prefix", ["", "stateframe.engine."], ids=["flat", "package"])
def test_rebuilt_turn_preserves_its_journal_and_original_error(prefix, monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    from kernel_frame_optional_allocation import FrameAllocationReplanNeeded

    measurement = import_module(prefix + "kernel_measurement")
    recovery = import_module(prefix + "kernel_boundary_recovery")
    events = []
    opposite = import_module(("" if prefix else "stateframe.engine.") + "kernel_boundary_recovery")
    monkeypatch.setattr(opposite, "journal_boundary_failure",
                        lambda *args, **kwargs: pytest.fail("used the other import mode's journal"))
    journal = SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields)))
    capture = SimpleNamespace(_turn_contract_rebuilt=True, journal=journal, request_id="rebuilt",
                              step=2, _durable_response_received=lambda: False)
    state = SimpleNamespace(phase="post_submission_guard", submitted=True)
    failure = FrameAllocationReplanNeeded("source revision changed")
    with pytest.raises(FrameAllocationReplanNeeded) as stopped:
        measurement.RequestCapture._handle_boundary_contract_error(capture, failure, state, True)
    assert stopped.value is failure
    assert failure.boundary_failure_journaled
    assert len(events) == 1
    kind, fields = events[0]
    assert (kind, fields["producer"], fields["request_id"], fields["dispatch"]) == (
        "boundary_failure", "kernel_boundary_recovery", "rebuilt", False)
    assert recovery.journal_boundary_failure(journal, failure, request_id="rebuilt", step=2,
                                             phase=state.phase, submitted=True) is None
    assert len(events) == 1
