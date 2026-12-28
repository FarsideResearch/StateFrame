"""Physical replies that only close transport cannot settle a witness."""

from __future__ import annotations

import json

import kernel_measurement as measurement
import kernel_retained_example as example
import kernel_witness_execution as execution
import pytest
import test_witness_accepted_delivery as transport

attempt = transport.attempt


@pytest.mark.parametrize("attempt", ["continuation"], indirect=True)
@pytest.mark.parametrize(
    "reply_kind", ["missing-message", "invalid-message", "greedy-replan", "capped"]
)
def test_witness_requires_an_accepted_chat_reply(attempt, monkeypatch, reply_kind):
    _verify_disposition(attempt, monkeypatch, reply_kind, offered=False)


@pytest.mark.parametrize("attempt", ["continuation"], indirect=True)
@pytest.mark.parametrize(
    "reply_kind", ["missing-message", "invalid-message", "greedy-replan", "capped"]
)
def test_retained_offer_requires_an_accepted_chat_reply(attempt, monkeypatch, reply_kind):
    _verify_disposition(attempt, monkeypatch, reply_kind, offered=True)


def _verify_disposition(attempt, monkeypatch, reply_kind, *, offered):
    capture, runtime, body, journal, state, _, verdict = attempt
    if offered:
        # Isolate the dispatcher's response disposition. Offer construction
        # and credit are separately tested with an armed worker.
        runtime._retained_example = object()
        monkeypatch.setattr(example, "mark_submission", lambda *_: {"example": "sample"})
        monkeypatch.setattr(example, "queue", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(example, "accept_response", lambda *_: None)
    monkeypatch.setenv("STATEFRAME_DEGENERATION_GUARD", "on")
    monkeypatch.setenv("STATEFRAME_DEGENERATION_REPLAN", "on")
    body["temperature"] = 0
    capture.degeneration_output_ceiling = body["max_tokens"]
    choice = {"finish_reason": "length"}
    if reply_kind == "invalid-message":
        choice["message"] = "invalid message envelope"
    elif reply_kind in {"greedy-replan", "capped"}:
        content = (
            "same phrase in a capped output " * 40
            if reply_kind == "greedy-replan"
            else "Checking."
        )
        choice["message"] = {"role": "assistant", "content": content}

    calls = []

    def reply(_capture, wire, *_args, **_kwargs):
        assert not calls and state["delivered"] == {}
        calls.append(wire)
        body_on_wire = json.loads(wire)
        assert body_on_wire["temperature"] == 0
        assert body_on_wire["max_tokens"] == capture.degeneration_output_ceiling
        assert any(
            "This check fails on the current tree" in str(row.get("content"))
            for row in body_on_wire["messages"]
            if row["role"] == "user"
        )
        return json.dumps({"choices": [choice]}).encode()

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    assert transport._send(attempt) == choice
    (submitted,) = transport._events(journal, "request_submitted")
    (response,) = transport._events(journal, "response_received")
    assert response["transport_attempt_id"] == submitted["event_id"]
    assert (example.SUBMISSION_KEY in submitted) is offered
    if offered:
        assert response["retained_example_accepted"] is (reply_kind == "capped")
    else:
        assert "retained_example_accepted" not in response
    assert journal.has_response_received(capture.request_id)
    discarded = transport._events(journal, "degeneration_detected")
    deliveries = transport._events(journal, "witness_red_delivered")
    if reply_kind == "greedy-replan":
        (marker,) = discarded
        assert (
            marker["discarded_response"] is True and marker["retry_scheduled"] is False
        )
        assert marker["sequence"] < response["sequence"]
    else:
        assert not discarded
    if reply_kind == "capped":
        (delivered,) = deliveries
        assert delivered["response_event_id"] == response["event_id"]
        assert delivered["transport_attempt_id"] == submitted["event_id"]
        assert state["delivered"] == {verdict.receipt_id: capture.request_id}
        assert set(state["pending_repairs"]) == {verdict.receipt_id}
    else:
        assert (
            not deliveries
            and not state["delivered"]
            and not state.get("pending_repairs")
        )
        assert execution.pending_product_reds(runtime, scheduled=True) == (verdict,)

    with pytest.raises(
        measurement.HarnessTransportError, match="ResponseAlreadyReceived"
    ):
        transport._send(attempt)
    assert len(calls) == len(transport._events(journal, "request_submitted")) == 1
    assert transport._events(journal, "witness_red_delivered") == deliveries
