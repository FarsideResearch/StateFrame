"""Omission recovery preserves the frame's binding to a paged task."""
import json
from types import SimpleNamespace

from kernel_completion_owner import _registry_schemas
from kernel_frame_optional_allocation import snapshot_optional_inputs
from kernel_guaranteed_floor import _task_path, certified_floor_task, prepare_floor
from kernel_read_exec import dispatch_task_page_read
from kernel_stateframe_framefit5 import (
    _serialize_state_message, _state_payload, validate_final_product_boundary,
)
from kernel_working_set_omission import prepare_omission
from kernel_working_set_prepare import Measurement, PreparedCandidate
from kernel_working_set_snapshot import freeze_preparation
from kernel_working_set_state import record_response, record_submission
from test_read_admission_qualification import seal_fixture


def _measure(wire):
    return Measurement(len(wire), 0, "tokenize", "byte-counter")


def test_floor_recovery_keeps_task_identity_when_refitting_earlier_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HERO_SOURCE_EVIDENCE", "on")
    capture, runtime, draft, _, _, _ = seal_fixture(
        tmp_path, monkeypatch, task_text="Inspect the request.\n" + "Keep this requirement.\n" * 700,
    )
    read = draft["tools"][0]["function"]
    read["parameters"] = dict(_registry_schemas())["read"]
    task = draft["messages"][1]["content"]
    frame_message = draft["messages"][2]
    payload, state = _state_payload(frame_message)
    state["framefit5"]["owner_protocol"] = {"admitted_actions": ["read"]}
    frame_message["content"] = _serialize_state_message(payload)
    initial = freeze_preparation(draft, runtime, request_id=capture.request_id, byte_cap=6_000,
                                 prompt_limit=6_000)
    floor = prepare_floor(initial, measure=_measure, exact_bytes=6_000, original_task=task,
                          qualifies=lambda _: True)
    assert isinstance(floor, PreparedCandidate), floor
    capture._guaranteed_floor_used = True
    capture.qualified_request = SimpleNamespace(wire=floor.wire, body=json.loads(floor.wire))
    path = _task_path(task)
    assert certified_floor_task(capture, path) == task

    # Keep both pages small enough for this refit scenario. Since 2c38eeff,
    # an implicit task-page read uses the larger ordinary read default.
    page_options = {"path": path, "max_chars": 1_024}
    arguments = page_options
    bolt = SimpleNamespace(receipt=lambda *args, **kwargs: None)
    for page_number in (1, 2):
        status, reply, delivery = dispatch_task_page_read(
            tmp_path, task, path, arguments, measurement=runtime, bolt=bolt,
        )
        assert status == "OK", reply
        assert reply.startswith("[Task page]")
        call = {"id": f"read-{page_number}", "type": "function", "function": {
            "name": "read", "arguments": json.dumps(arguments),
        }}
        arguments = {**page_options, "cursor": delivery["next_cursor"]}

    obligations = runtime.working_set_state.active_obligations()
    assert len(obligations) == 2
    floor_digest = floor.rendered.certificate.body_sha256
    record_submission(runtime, request_id="previous-pages", body_sha256=floor_digest,
                      modes={obligation.obligation_id: "F" for obligation in obligations})
    record_response(runtime, request_id="previous-pages", response_id="accepted-pages",
                    body_sha256=floor_digest, disposition="accepted")

    draft["messages"][-1:-1] = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": reply},
    ]
    draft["messages"][-1]["content"] += "\n" + "Old status entry.\n" * 120
    # The paged task and newest reply fit with the old status, but adding
    # the earlier page makes the allocator retry with a smaller frame and tail.
    snapshot = freeze_preparation(draft, runtime, request_id="after-task-page-reads",
                                  byte_cap=7_100, prompt_limit=7_100, source_first=True)
    recovered, _, _ = prepare_omission(snapshot, measure=_measure, frame_index=2,
                                      newest_suffix=(), original_task=task)
    assert isinstance(recovered, PreparedCandidate), recovered
    certificate = recovered.rendered.certificate
    assert certificate.snapshot.guaranteed_floor
    capture._working_set_certificate = certificate
    body = json.loads(recovered.wire)
    _, state = _state_payload(body["messages"][2])
    validation = validate_final_product_boundary(
        runtime, body["messages"], body["tools"], refresh_sources=False, refresh_headcarry=False,
        optional_inputs=snapshot_optional_inputs(state["framefit5"], tmp_path),
        certified_working_set=(body, recovered),
    )
    assert validation["checked_before_provider"]
    assert dict(certificate.assignment) == {slot.key: "FULL" for slot in snapshot.sources}
    assert "Old status entry." not in body["messages"][-1]["content"]
    capture.qualified_request = SimpleNamespace(wire=recovered.wire, body=body)
    assert certified_floor_task(capture, path) == task
