"""Coverage validation must finish its body write before the live certificate."""
from __future__ import annotations

import json

import pytest

from _journal import journal_bytes
from stateframe.engine.kernel_journal_store import journal_paths
from kernel_measurement import ACTIVE_REQUEST
from kernel_request_seal import RequestSealError
from test_read_admission_qualification import seal_fixture


# The 35 historical call IDs missing from the webhook HERO send 14 frame.
SEND14_MISSING_IDS = (
    "native_073da04c258e0b13576d_0",
    "native_2073ab34ab4c0043d71c_0",
    "native_5d738e696e8854796200_0",
    "native_66b6768ee300d26c5bdf_0",
    "native_66b6768ee300d26c5bdf_1",
    "native_66b6768ee300d26c5bdf_2",
    "native_66b6768ee300d26c5bdf_3",
    "native_66b6768ee300d26c5bdf_4",
    "native_767fabe12a479d58046a_0",
    "native_767fabe12a479d58046a_1",
    "native_767fabe12a479d58046a_2",
    "native_767fabe12a479d58046a_3",
    "native_7e42d15978eec8a0075e_0",
    "native_7e42d15978eec8a0075e_1",
    "native_7e42d15978eec8a0075e_2",
    "native_7e42d15978eec8a0075e_3",
    "native_7e42d15978eec8a0075e_4",
    "native_8dd699b2826b5dbf4b90_0",
    "native_8dd699b2826b5dbf4b90_1",
    "native_8dd699b2826b5dbf4b90_2",
    "native_8dd699b2826b5dbf4b90_3",
    "native_8dd699b2826b5dbf4b90_4",
    "native_8ea81964078b3c3a38ce_0",
    "native_8ea81964078b3c3a38ce_1",
    "native_98ba50c746068b997a3c_0",
    "native_b07047e9833dfb4780c5_0",
    "native_b07047e9833dfb4780c5_1",
    "native_b07047e9833dfb4780c5_2",
    "native_b07047e9833dfb4780c5_3",
    "native_b07047e9833dfb4780c5_4",
    "native_b5454f1d00e3062c4c26_0",
    "native_b5454f1d00e3062c4c26_1",
    "native_c6215708834fd85129ed_0",
    "native_c6215708834fd85129ed_1",
    "native_efb61a5b2243255bcdfa_0",
)


class _CoverageJournal:
    """In-memory coverage cursor whose events also reach the live journal."""

    def __init__(self, target):
        self.target = target
        self.run_id = target.run_id
        self.path = target.path
        self.records = []

    def receipt_cursor(self):
        return type("Cursor", (), {"sequence": len(self.records)})()

    def cached_records_since(self, sequence):
        return tuple(row for row in self.records if row["sequence"] > sequence)

    def emit(self, kind, **fields):
        row = {"sequence": len(self.records) + 1, "kind": kind, **fields}
        self.records.append(row)
        return self.target.emit(kind, **fields)


def _send_request(tmp_path, monkeypatch, *, coverage_ids: tuple[str, ...], tamper=False,
                  defer_coverage_write=False, ticket=None, on_sealed=None):
    from kernel_request_evidence_closure import TicketIdentity

    capture, runtime, body, _plan, journal, _tools = seal_fixture(
        tmp_path, monkeypatch, task_text=ticket or "inspect source")
    if ticket:
        identity = TicketIdentity("late-coverage-ticket", ticket)
        capture.ticket_identity = {**identity.as_dict(), "retrieval_ticket_sha256": identity.sha256,
                                   "model_brief_ticket_sha256": identity.sha256}
    from kernel_stateframe_call_coverage import bind_index, context_index

    monkeypatch.setattr(
        "kernel_request_source_window.verify_final_source_delivery",
        lambda closure, *args, **kwargs: {
            "status": "COMPLETE", "proof_status": "VERIFIED",
            "workspace_authorization": closure.get("workspace_authorization", {}),
        })
    coverage_journal = _CoverageJournal(journal)
    context = dict(runtime._framefit_action_context)
    context["covered_call_ids"] = coverage_ids
    context["uncovered_call_ids"] = ()
    context["superseded_test_call_ids"] = ()
    context = bind_index(context, coverage_journal)
    index = context_index(context)
    assert index is not None
    # Recreate the host-index state that authorizes checking the historical IDs.
    index.proofs.add("send14-replay-proof")
    runtime._framefit_action_context = context
    if defer_coverage_write:
        import kernel_stateframe_capacity as capacity

        original_coverage_validator = capacity.validate_coverage
        calls = 0

        def defer_first_coverage_write(frame, action_context):
            nonlocal calls
            calls += 1
            if calls == 1:
                return set()
            return original_coverage_validator(frame, action_context)

        monkeypatch.setattr(capacity, "validate_coverage", defer_first_coverage_write)

    # The fixture builds a real FrameFit request. Bind it through the same
    # primary adapter contract that guards physical sends in the run loop.
    import kernel_request_kind

    kernel_request_kind.bind_primary(capture, runtime)
    kernel_request_kind.require_adapter(
        capture, runtime, body["messages"],
        gate=lambda record, bound_capture, bound_runtime: record.validate(
            bound_capture, bound_runtime),
        host_preparer=lambda messages, **_kwargs: (messages, {}),
        adapter="working-set-replay",
    )

    sent: list[dict[str, object]] = []

    def fake_provider(_capture, wire, _endpoint, _key, **_kwargs):
        if tamper:
            pytest.fail("post-certification tamper reached the provider")
        sent.append(json.loads(wire))
        return json.dumps({"choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "{}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                      "total_tokens": 15}}).encode()

    monkeypatch.setattr("kernel_measurement._request_bytes_for_capture", fake_provider)
    if tamper:
        import kernel_final_wire_allocation as final_wire

        original_finalize = final_wire._finalize_provider_request_body

        def tamper_after_certification(validator_capture, validator_body, capabilities, **kwargs):
            result = original_finalize(validator_capture, validator_body, capabilities, **kwargs)
            result["messages"][0]["content"] += " tampered after final certification"
            return result

        monkeypatch.setattr(
            final_wire, "_finalize_provider_request_body", tamper_after_certification)

    import kernel_pilot

    runtime_token = kernel_pilot.ACTIVE_RUNTIME.set(runtime)
    request_token = ACTIVE_REQUEST.set(capture)
    try:
        result = capture.send(body, "http://local/v1/chat/completions", "")
    finally:
        ACTIVE_REQUEST.reset(request_token)
        kernel_pilot.ACTIVE_RUNTIME.reset(runtime_token)
    events = [json.loads(line) for line in journal_bytes(journal.path, decompress=True).splitlines()]
    if on_sealed is not None:
        on_sealed(capture)
    return result, events, sent


def _state_frame(messages):
    message = next(row for row in messages
                   if str(row.get("content") or "").startswith("[StateFrame]\n"))
    return json.loads(message["content"].split("\n", 1)[1])["state"]["framefit5"]


def _assert_coverage_change_was_certified(events, requests):
    assert len(requests) == 1
    rows = [event for event in events
            if event.get("kind") == "working_set_recertified"]
    assert len(rows) == 1
    changed, = rows
    assert changed["event_schema"] == "stateframe-working-set-recertified/1"
    assert changed["validator"] == "kernel_stateframe_capacity.validate_coverage"
    assert changed["changed_fields"] == ["framefit5.action_ledger.coverage_omission"]
    assert changed["changed_bytes"] > 0
    assert changed["before_body_sha256"] != changed["after_body_sha256"]

    kinds = [event.get("kind") for event in events]
    assert kinds.index("working_set_recertified") < kinds.index("working_set_prepared")
    assert kinds.index("working_set_prepared") < kinds.index("qualified_request_sealed")
    assert kinds.index("qualified_request_sealed") < kinds.index("request_submitted")
    prepared = next(event for event in events if event.get("kind") == "working_set_prepared")
    sealed = next(event for event in events if event.get("kind") == "qualified_request_sealed")
    assert prepared["body_sha256"] == sealed["body_sha256"].removeprefix("sha256:")
    assert prepared["body_sha256"] == changed["after_body_sha256"].removeprefix("sha256:")
    frame = _state_frame(requests[0]["messages"])
    assert isinstance(frame["action_ledger"]["coverage_omission"], dict)
    assert "turn_contract_rebuilt" not in kinds


def test_webhook_send14_replay_seals_and_dispatches_after_coverage_write(
        tmp_path, monkeypatch):
    assert len(SEND14_MISSING_IDS) == 35
    assert sum(len(call_id.encode()) for call_id in SEND14_MISSING_IDS) == 1015
    from kernel_stateframe_capacity import _sha

    assert _sha(list(SEND14_MISSING_IDS)) == (
        "80763d587eb4f79ab5324c71dbf8da697f609092499b6ecb920bfc89eaa1a0f6")
    _result, events, requests = _send_request(
        tmp_path, monkeypatch, coverage_ids=SEND14_MISSING_IDS)
    degraded, = [event for event in events
                 if event.get("kind") == "framefit_action_coverage_degraded"]
    assert degraded["missing_id_count"] == 35
    assert degraded["bytes"] == 1015
    assert degraded["missing_ids_sha256"] == (
        "80763d587eb4f79ab5324c71dbf8da697f609092499b6ecb920bfc89eaa1a0f6")
    _assert_coverage_change_was_certified(events, requests)


def test_legitimate_coverage_field_change_is_certified_and_dispatched(
        tmp_path, monkeypatch):
    _result, events, requests = _send_request(
        tmp_path, monkeypatch, coverage_ids=("legitimate-missing-call",),
        defer_coverage_write=True)
    degraded, = [event for event in events
                 if event.get("kind") == "framefit_action_coverage_degraded"]
    assert degraded["missing_id_count"] == 1
    _assert_coverage_change_was_certified(events, requests)


def test_late_coverage_preserves_retrievable_long_ticket(tmp_path, monkeypatch):
    from kernel_guaranteed_floor import read_task_page, verified_task_page_path

    ticket = ("Inspect the public interface and preserve its existing behavior.\n" * 300
              + "The last requirement applies to the public parser.")
    captures = []
    _, events, requests = _send_request(tmp_path, monkeypatch, coverage_ids=("late-read",),
                                      defer_coverage_write=True, ticket=ticket, on_sealed=captures.append)
    capture, = captures
    _assert_coverage_change_was_certified(events, requests)
    receipt, = [row for row in events if row["kind"] == "ticket_final_wire_receipt"]
    assert receipt["status"] == "DEFERRED"
    path = receipt["task_page_path"]
    assert path in requests[0]["messages"][1]["content"]
    page = read_task_page(capture, {"path": path, "start_line": 301, "end_line": 301})
    assert page.startswith("[Task page]") and "The last requirement applies to the public parser." in page
    assert read_task_page(capture, {"path": path + "x"}) is None
    record = capture.qualified_request
    assert verified_task_page_path(capture, record.body, record.wire, "different task") is None
    assert verified_task_page_path(capture, record.body, record.wire + b" ", ticket) is None


def test_tamper_after_final_working_set_certificate_still_refuses(
        tmp_path, monkeypatch):
    with pytest.raises(RequestSealError, match="changed certified working-set body"):
        _send_request(tmp_path, monkeypatch, coverage_ids=("late-tamper",), tamper=True)
    journal_path, = journal_paths(tmp_path)
    events = [json.loads(line) for line in journal_bytes(journal_path, decompress=True).splitlines()]
    assert any(event.get("kind") == "working_set_prepared" for event in events)
    assert not any(event.get("kind") == "request_submitted" for event in events)


def test_late_host_fact_moves_before_newest_exchange_and_volatile_tail():
    from kernel_frame_allocation_capture import normalize_framefit5_candidate_body
    from kernel_stateframe_framefit5 import VOLATILE_TAIL_MARKER

    cue = "Visible test tests/test_pricing.py::test_no_discount failed."
    assistant = {
        "role": "assistant",
        "tool_calls": [{"id": "call-1", "type": "function",
                        "function": {"name": "read", "arguments": "{}"}}],
    }
    tool = {"role": "tool", "tool_call_id": "call-1", "name": "read", "content": "ok"}
    body = {"messages": [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Task: repair pricing"},
        {"role": "user", "content": '[StateFrame]\n{"framefit5":{}}',
         "_stateframe_host_state": True},
        assistant,
        tool,
        {"role": "user", "content": VOLATILE_TAIL_MARKER},
        {"role": "user", "content": cue},
    ]}

    normalized = normalize_framefit5_candidate_body(body)
    messages = normalized["messages"]

    assert messages[-1]["content"] == VOLATILE_TAIL_MARKER
    assert messages[-3:-1] == [assistant, tool]
    assert any(message.get("content") == cue for message in messages[:-3])


def test_late_host_fact_moves_before_volatile_tail_on_initial_request():
    from kernel_frame_allocation_capture import normalize_framefit5_candidate_body
    from kernel_stateframe_framefit5 import VOLATILE_TAIL_MARKER

    cue = "Visible test tests/test_pricing.py::test_no_discount failed."
    body = {"messages": [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Task: repair pricing"},
        {"role": "user", "content": '[StateFrame]\n{"framefit5":{}}',
         "_stateframe_host_state": True},
        {"role": "user", "content": VOLATILE_TAIL_MARKER},
        {"role": "user", "content": cue},
    ]}

    normalized = normalize_framefit5_candidate_body(body)
    messages = normalized["messages"]

    assert messages[-1]["content"] == VOLATILE_TAIL_MARKER
    assert messages[-2]["content"] == cue
