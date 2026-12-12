"""A captured recovery dispatch is entered once and then settled or terminal."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from _journal import measurement_events
import test_boundary_unrecoverable_live as live_case


_TASK = (
    "Task: Create vaultdocs/permissions.py containing exactly the module "
    "docstring 'Policy-based permissions for Vaultdocs.'"
)
_STEPS = (
    {"tool": "file_create", "arguments": {
        "path": "vaultdocs/permissions.py",
        "content": '"""Policy-based permissions for Vaultdocs."""\n',
    }},
    {"tool": "done", "arguments": {}},
)
_TAMPER_MARKER = "injected post-seal recovery mutation"


def _enable_frozen_timeout_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    original_environment = live_case._scripted_environment

    def environment(checkout):
        values = original_environment(checkout)
        values.update({
            "STATEFRAME_PER_REQUEST_TIMEOUT_S": "5400",
            "STATEFRAME_TIMEOUT_RETRY_FROZEN": "on",
        })
        return values

    monkeypatch.setattr(live_case, "_scripted_environment", environment)


def _inject_worker_source(monkeypatch: pytest.MonkeyPatch, snippet: str) -> None:
    original_run = live_case.subprocess.run

    def run_with_injection(command, *args, **kwargs):
        wrapper = Path(command[2])
        source = wrapper.read_text()
        marker = "sys.argv = [child, run]\n"
        assert marker in source
        wrapper.write_text(source.replace(marker, snippet + marker, 1))
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(live_case.subprocess, "run", run_with_injection)


def _inject_recovery_handoff_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _inject_worker_source(monkeypatch, '''\
from collections.abc import Mapping as _Mapping
import kernel_working_set_state as _working_set_state
_original_observe_submission = _working_set_state.observe_submission
_recovery_handoff_faulted = False
def _fail_recovery_handoff(runtime, capture, wire, **kwargs):
    global _recovery_handoff_faulted
    context = getattr(capture, "_boundary_recovery_refit", None)
    if (isinstance(context, _Mapping)
            and getattr(capture, "_transport_submission_started", False)
            and not _recovery_handoff_faulted):
        _recovery_handoff_faulted = True
        raise RuntimeError("injected recovery handoff failure")
    return _original_observe_submission(runtime, capture, wire, **kwargs)
_working_set_state.observe_submission = _fail_recovery_handoff
''')


def _inject_recovery_body_tamper(monkeypatch: pytest.MonkeyPatch) -> None:
    _inject_worker_source(monkeypatch, f'''\
from collections.abc import Mapping as _Mapping
import kernel_request_kind as _request_kind
_original_recovery_guard = _request_kind.guard_physical_send
_recovery_body_tampered = False
def _tamper_recovery_after_submission(capture, runtime, body, wire, **kwargs):
    global _recovery_body_tampered
    context = getattr(capture, "_boundary_recovery_refit", None)
    if (isinstance(context, _Mapping)
            and getattr(capture, "_transport_submission_started", False)
            and not _recovery_body_tampered):
        messages = body.get("messages") if isinstance(body, dict) else None
        if isinstance(messages, list) and messages and isinstance(messages[0], dict):
            messages[0]["content"] = str(messages[0].get("content") or "") + " {_TAMPER_MARKER}"
            _recovery_body_tampered = True
    return _original_recovery_guard(capture, runtime, body, wire, **kwargs)
_request_kind.guard_physical_send = _tamper_recovery_after_submission
''')


def _force_recovery_length_response(monkeypatch: pytest.MonkeyPatch) -> None:
    original_factory = live_case.make_handler

    def make_handler(script):
        handler = original_factory(script)
        original_send = handler._send

        def send(self, status, payload):
            if (status == 200 and self.path.rstrip("/") == "/v1/chat/completions"
                    and len(script.requests) == 2
                    and isinstance(payload, dict) and payload.get("choices")):
                payload = json.loads(json.dumps(payload))
                choice = payload["choices"][0]
                choice["finish_reason"] = "length"
                message = choice.get("message")
                if isinstance(message, dict):
                    message["content"] = ""
                    message["tool_calls"] = []
                payload["usage"]["completion_tokens"] = 9000
            return original_send(self, status, payload)

        handler._send = send
        return handler

    monkeypatch.setattr(live_case, "make_handler", make_handler)


def _inject_rebuilt_boundary_replan(monkeypatch: pytest.MonkeyPatch) -> None:
    _inject_worker_source(monkeypatch, '''\
import json as _b1_json
from pathlib import Path as _b1_Path
import kernel_stateframe_runtime as _b1_runtime
_b1_original_prepare = _b1_runtime.StateFrameRuntime.prepare
_b1_prepare_faulted = False
def _b1_fail_first_prepare(self, *args, **kwargs):
    global _b1_prepare_faulted
    prepared = _b1_original_prepare(self, *args, **kwargs)
    if kwargs.get("provider_request", True) and not _b1_prepare_faulted:
        _b1_prepare_faulted = True
        from kernel_stateframe_framefit5 import FrameFit5Error
        raise FrameFit5Error("injected first turn preparation failure")
    return prepared
_b1_runtime.StateFrameRuntime.prepare = _b1_fail_first_prepare

import kernel_final_wire_allocation as _b1_allocation
_b1_original_build = _b1_allocation.build_qualified_request
_b1_boundary_faulted = False
def _b1_fail_rebuilt_boundary(capture, runtime, body, **kwargs):
    global _b1_boundary_faulted
    if (getattr(capture, "_turn_contract_rebuilt", False)
            and not _b1_boundary_faulted):
        _b1_boundary_faulted = True
        from kernel_frame_optional_allocation import FrameAllocationReplanNeeded
        raise FrameAllocationReplanNeeded("injected rebuilt boundary contract failure")
    return _b1_original_build(capture, runtime, body, **kwargs)
_b1_allocation.build_qualified_request = _b1_fail_rebuilt_boundary

import kernel_measurement as _b1_measurement
_b1_original_send_once = _b1_measurement.RequestCapture._send_once
_b1_capture_log = _b1_Path(run) / "b1-send-captures.jsonl"
def _b1_record_send_capture(self, *args, **kwargs):
    with _b1_capture_log.open("a", encoding="utf-8") as _stream:
        _stream.write(_b1_json.dumps({
            "request_id": self.request_id,
            "capture_object_id": id(self),
        }) + "\\n")
    return _b1_original_send_once(self, *args, **kwargs)
_b1_measurement.RequestCapture._send_once = _b1_record_send_capture
''')


def _run_case(monkeypatch, tmp_path, *, mode: str):
    fault_steps = (1,)
    if mode == "handoff_failure":
        _enable_frozen_timeout_retry(monkeypatch)
        _inject_recovery_handoff_failure(monkeypatch)
        steps = _STEPS
    elif mode == "tamper":
        _inject_recovery_body_tamper(monkeypatch)
        steps = _STEPS
    elif mode == "cutoff":
        _force_recovery_length_response(monkeypatch)
        steps = _STEPS
    elif mode == "rebuilt_boundary_replan":
        _enable_frozen_timeout_retry(monkeypatch)
        _inject_rebuilt_boundary_replan(monkeypatch)
        fault_steps = ()
        steps = _STEPS
    else:  # pragma: no cover - test helper contract
        raise AssertionError(mode)
    return live_case._run_case(
        tmp_path,
        initial_output_tokens=4000,
        fault_steps=fault_steps,
        prompt_budget=26_000,
        max_turns=7,
        assert_consumed=False,
        task_text=_TASK,
        check_requested_docstring=True,
        script_steps=steps,
    )


def _rows(events, kind):
    return [row for row in events if row.get("kind") == kind]


def _assert_no_unsubmitted_provider_charge(events) -> None:
    model_charges = [row for row in _rows(events, "parent_budget")
                     if row.get("category") == "model_calls"
                     and row.get("reason") == "transport submission including internal retry"]
    submitted_permits = [row.get("provider_permit_id")
                         for row in _rows(events, "request_submitted")]
    charged_permits = [row.get("permit_id") for row in model_charges]
    assert all(isinstance(permit, str) and permit for permit in submitted_permits)
    assert all(isinstance(permit, str) and permit for permit in charged_permits)
    assert Counter(charged_permits) == Counter(submitted_permits)


@pytest.mark.host_sandbox
def test_wire_truth_replacement_reproves_request_and_dispatches_once(monkeypatch, tmp_path):
    from kernel_request_diet import TEMPLATE_OVERHEAD_TOKENS, _tokenization_content

    checked_wires = tmp_path / "checked-wires"
    checked_wires.mkdir()
    _enable_frozen_timeout_retry(monkeypatch)
    _inject_worker_source(monkeypatch, """\
import hashlib as _wire_hash
from pathlib import Path as _WirePath
import kernel_measurement as _measurement
import kernel_final_wire_allocation as _allocation
import kernel_wire_truth_gate as _truth
_build_qualified_request = _allocation.build_qualified_request
_check_wire = _truth.check_wire
_injected_rejected_wire = False
def _bind_prepared_fields(capture, runtime, body, *, endpoint, **kwargs):
    if not _injected_rejected_wire:
        assert isinstance(capture._capacity_retry_original_body, dict)
        capture.linked_keep_first = ("vaultdocs/errors.py",)
        _measurement._record_probe_destination_provenance(capture, endpoint)
    return _build_qualified_request(capture, runtime, body, endpoint=endpoint, **kwargs)
_allocation.build_qualified_request = _bind_prepared_fields
def _reject_first_draft(wire, context, **kwargs):
    global _injected_rejected_wire
    (_WirePath(CHECKED_WIRES_DIR) / _wire_hash.sha256(wire).hexdigest()).write_bytes(wire)
    if not _injected_rejected_wire:
        _injected_rejected_wire = True
        facts = {**context.get("required_facts", {}), "candidate_revision": "planted-wrong-revision"}
        context = {**context, "required_facts": facts}
    return _check_wire(wire, context, **kwargs)
_truth.check_wire = _reject_first_draft
""".replace("CHECKED_WIRES_DIR", repr(str(checked_wires))))
    run, requests, _ = live_case._run_case(
        tmp_path, fault_steps=(), prompt_budget=None, task_text=_TASK,
        check_requested_docstring=True, script_steps=_STEPS,
    )
    events = measurement_events(run)
    rejected, = _rows(events, "WIRE_TRUTH_BLOCKED")
    assert "fact_missing_or_mismatched:candidate_revision" in rejected["failed"]
    replacement, = _rows(events, "request_reprepared")
    assert replacement["request_id"] == rejected["request_id"]
    fresh_id = replacement["replacement_request_id"]
    assert fresh_id != rejected["request_id"]
    submitted = _rows(events, "request_submitted")
    assert sum(row["request_id"] == fresh_id for row in submitted) == 1
    assert all(row["request_id"] != rejected["request_id"] for row in submitted)
    capacity = [row for row in _rows(events, "working_set_capacity")
                if row["request_id"] in {rejected["request_id"], fresh_id}]
    original_fit, replacement_fit = capacity
    fields = ("prompt_limit", "output_tokens", "margin_tokens", "detected_window_tokens")
    assert tuple(original_fit[field] for field in fields) == tuple(
        replacement_fit[field] for field in fields)
    assert [row["request_id"] for row in capacity] == [rejected["request_id"], fresh_id]
    for row in capacity:
        body = json.loads((checked_wires / row["body_sha256"]).read_bytes())
        # The scripted provider counts four characters per token. Each draft must
        # be priced against its own bytes, even when the capacity policy is identical.
        expected_prompt = max(1, len(_tokenization_content(body)) // 4) + TEMPLATE_OVERHEAD_TOKENS
        assert row["measurement_method"] == "tokenize"
        assert row["prompt_tokens"] == expected_prompt
        assert expected_prompt <= row["prompt_limit"]
        assert expected_prompt + row["output_tokens"] + row["margin_tokens"] <= row["detected_window_tokens"]

    assert any(row["request_id"] == fresh_id and row["verdict"] == "PASS"
               for row in _rows(events, "wire_truth_checked"))
    assert len(requests) == 2
    assert any("applied_edits" in str(message.get("content"))
               and "vaultdocs/permissions.py" in str(message.get("content"))
               for message in requests[1]["messages"])
    assert json.loads((run / "engine-result.json").read_text())["result"]["result"] == "SUBMITTED"


@pytest.mark.host_sandbox
def test_frozen_then_fresh_dispatch_preserves_the_first_error(monkeypatch, tmp_path):
    run, requests, _task_result_path = _run_case(
        monkeypatch, tmp_path, mode="handoff_failure")
    events = measurement_events(run)
    failures = _rows(events, "boundary_failure")
    recoveries = _rows(events, "boundary_live_recovery")
    refits = _rows(events, "boundary_recovery_refit")

    assert len(requests) == 1  # The clean first turn only; neither fault reached HTTP.
    assert len(failures) == 1
    assert failures[0]["error_class"] == "RequestKindError"
    assert failures[0]["phase"] == "post_submission_guard"
    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "failed"]
    assert recoveries[-1]["failure"]["error_class"] == "RuntimeError"
    assert recoveries[-1]["failure"]["error_detail"] == "injected recovery handoff failure"
    assert len(refits) == 1
    recovery_id = refits[0]["request_id"]
    assert refits[0]["dispatch_outcome"] == "submitted_without_response"
    assert recovery_id != failures[0]["request_id"]

    injected_ids = {failures[0]["request_id"], recovery_id}
    submissions = [row for row in _rows(events, "request_submitted")
                   if row.get("request_id") in injected_ids]
    assert len(submissions) == 2
    assert all(row.get("transport_attempt") == 1 for row in submissions)
    assert len({row.get("request_id") for row in submissions}) == 2
    permits = [row.get("provider_permit_id") for row in submissions]
    assert all(isinstance(permit, str) and permit for permit in permits)
    assert len(set(permits)) == 2

    _assert_no_unsubmitted_provider_charge(events)
    assert not any(row.get("phase") in {
        "frozen_timeout_retry_entry", "fresh_frame_recovery_entry",
    } for row in failures)
    assert sum(row.get("outcome") == "retry_scheduled" for row in recoveries) == 1

    result = json.loads((run / "engine-result.json").read_text())["result"]
    assert result["error_type"] == "BoundaryRecoveryAttemptFailed"
    assert result["result"] == "HARNESS_CONTRACT"


@pytest.mark.host_sandbox
def test_rebuilt_boundary_retry_uses_a_new_capture(monkeypatch, tmp_path):
    run, requests, _task_result_path = _run_case(
        monkeypatch, tmp_path, mode="rebuilt_boundary_replan")
    events = measurement_events(run)
    rebuilt = _rows(events, "turn_contract_rebuilt")
    failures = _rows(events, "boundary_failure")
    recoveries = _rows(events, "boundary_live_recovery")
    refits = _rows(events, "boundary_recovery_refit")

    assert len(rebuilt) == 1
    assert rebuilt[0]["phase"] == "prepare"
    assert len(failures) == 1
    assert rebuilt[0]["sequence"] < failures[0]["sequence"]
    failed_id = failures[0]["request_id"]
    assert failed_id == rebuilt[0]["rebuilt_request_id"]
    assert failures[0]["error_class"] == "FrameAllocationReplanNeeded"
    assert failures[0]["submitted"] is False
    assert failures[0]["error_class"] != "RequestSealError"

    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "continued"]
    assert len(refits) == 1
    recovery_id = refits[0]["request_id"]
    assert recovery_id != failed_id
    assert recovery_id == refits[0]["attempt_id"]
    assert refits[0]["dispatch_outcome"] == "response_received"

    capture_log = run / "b1-send-captures.jsonl"
    attempts = [json.loads(line) for line in capture_log.read_text().splitlines()]
    assert len(attempts) >= 2
    assert attempts[0]["request_id"] == failed_id
    assert attempts[1]["request_id"] == recovery_id
    assert all(attempt["request_id"] != failed_id for attempt in attempts[1:])
    assert attempts[0]["capture_object_id"] != attempts[1]["capture_object_id"]

    submitted = [row for row in _rows(events, "request_submitted")
                 if row.get("request_id") == recovery_id]
    received = [row for row in _rows(events, "response_received")
                if row.get("request_id") == recovery_id]
    assert len(submitted) == 1
    assert isinstance(submitted[0].get("provider_permit_id"), str)
    assert len(received) == 1
    assert len(requests) == 2  # One HTTP response for the recovery, then the scripted done turn.


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", ["cutoff", "tamper"])
def test_recovery_seal_blocks_tampering_and_cutoff_builds_a_successor(
        mode, monkeypatch, tmp_path):
    run, requests, _task_result_path = _run_case(monkeypatch, tmp_path, mode=mode)
    events = measurement_events(run)
    recoveries = _rows(events, "boundary_live_recovery")
    refits = _rows(events, "boundary_recovery_refit")
    assert [row.get("outcome") for row in recoveries] == [
        "retry_scheduled", "continued" if mode == "cutoff" else "failed",
    ]
    assert len(refits) == 1
    recovery_id = refits[0]["request_id"]
    recovery_submissions = [row for row in _rows(events, "request_submitted")
                            if row.get("request_id") == recovery_id]
    assert len(recovery_submissions) == 1
    assert recovery_submissions[0].get("transport_attempt") == 1
    _assert_no_unsubmitted_provider_charge(events)

    if mode == "cutoff":
        from kernel_length_cutoff import LENGTH_CUTOFF_FACT

        assert refits[0]["dispatch_outcome"] == "response_received"
        assert len(requests) == 3
        successor_submissions = [row for row in _rows(events, "request_submitted")
                                 if row.get("sequence", 0) > recoveries[-1].get("sequence", 0)]
        assert successor_submissions
        successor_id = successor_submissions[0]["request_id"]
        assert successor_id != recovery_id
        assert LENGTH_CUTOFF_FACT in json.dumps(requests[-1], ensure_ascii=False)
        assert not _rows(events, "boundary_failure") or all(
            row.get("error_detail") != "fresh-frame recovery requires a new unsubmitted capture entrypoint"
            for row in _rows(events, "boundary_failure"))
        result = json.loads((run / "engine-result.json").read_text())["result"]
        assert result["result"] != "HARNESS_CONTRACT"
    else:
        assert refits[0]["dispatch_outcome"] == "submitted_without_response"
        assert len(requests) == 1
        seal_failures = [row for row in _rows(events, "boundary_failure")
                         if row.get("error_class") == "RequestSealError"]
        assert len(seal_failures) == 1
        assert "body changed after seal" in seal_failures[0]["error_detail"]
        assert all(_TAMPER_MARKER not in json.dumps(request) for request in requests)
        assert not any(row.get("phase") == "fresh_frame_recovery_entry"
                       for row in _rows(events, "boundary_failure"))
        result = json.loads((run / "engine-result.json").read_text())["result"]
        assert result["result"] == "HARNESS_CONTRACT"
        assert result["error_type"] == "BoundaryRecoveryAttemptFailed"
