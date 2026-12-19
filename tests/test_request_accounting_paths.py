"""Start/end rows on every request path of the wire recorder, and what they claim.

An end row says whether a usage receipt exists ("recorded"). It is written only after that receipt
(sends.jsonl or the side-send record) is durable, it is written even when the receipt write fails,
and requests outside any engine capture, transport retries and replays are accounted truthfully.
"""
from __future__ import annotations

import hashlib
import json
import types

import kernel_bounded_http
import pytest
from kernel_measurement import ACTIVE_REQUEST

from stateframe import _child, cache_metrics, replay_tape, resume
from stateframe.engine import kernel_checkpoint

CHAT = "http://127.0.0.1:1/v1/chat/completions"
SIDE = "http://127.0.0.1:2/v1/chat/completions"
WIRE = b'{"model": "scripted", "messages": []}'
REPLY = b'{"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}'


def _events(run):
    path = run / cache_metrics.SEND_STARTS
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    monkeypatch.setattr(_child, "HOST_STATE", dict(_child.HOST_STATE))

    def install(physical, replayer=None):
        monkeypatch.setattr(kernel_bounded_http, "request_bytes", physical)
        _child.install_wire_recorder(tmp_path, CHAT, replayer)
        return kernel_bounded_http.request_bytes

    return tmp_path, install


def test_a_main_send_failing_before_any_receipt_is_recorded_false(recorder):
    run, install = recorder

    def physical(*_args, **_kwargs):
        raise TimeoutError("no response")

    send = install(physical)
    with pytest.raises(TimeoutError):
        send(WIRE, CHAT, "")
    start, end = _events(run)
    assert start["event"] == "start" and start["send"] == 1 and start["attempt"] == 1
    assert end == {"event": "end", "id": start["id"], "outcome": "error", "recorded": False,
                   "error": "TimeoutError"}
    assert [row["state"] for row in cache_metrics.unrecorded_requests(run)] == ["failed_unrecorded"]


def test_a_failed_send_with_a_failure_row_is_recorded(recorder):
    run, install = recorder

    def physical(wire, endpoint, key, *, record_attempts=None, **_kwargs):
        record_attempts([{"body_bytes": len(wire), "body_sha256": "b" * 64, "http_status": 503}])
        raise TimeoutError("no response")

    send = install(physical)
    with pytest.raises(TimeoutError):
        send(WIRE, CHAT, "")
    assert (run / "sends.jsonl").read_text().strip()
    _, end = _events(run)
    assert end["recorded"] is True
    assert cache_metrics.unrecorded_requests(run) == []


def test_the_request_is_closed_when_its_failure_row_cannot_be_written(recorder):
    run, install = recorder
    (run / "sends.jsonl").mkdir()  # the failure-row write raises

    def physical(wire, endpoint, key, *, record_attempts=None, **_kwargs):
        record_attempts([{"body_bytes": len(wire), "body_sha256": "b" * 64, "http_status": 503}])
        raise TimeoutError("no response")

    send = install(physical)
    with pytest.raises(OSError):
        send(WIRE, CHAT, "")
    _, end = _events(run)
    assert end["outcome"] == "error" and end["recorded"] is False  # ended, not left in flight
    assert [row["state"] for row in cache_metrics.unrecorded_requests(run)] == ["failed_unrecorded"]


def test_an_answered_send_whose_receipt_cannot_be_written_is_not_claimed(recorder):
    run, install = recorder
    (run / "sends.jsonl").mkdir()
    send = install(lambda *_args, **_kwargs: REPLY)
    with pytest.raises(OSError):
        send(WIRE, CHAT, "")
    _, end = _events(run)
    assert end["outcome"] == "response" and end["recorded"] is False
    assert [row["state"] for row in cache_metrics.unrecorded_requests(run)] == ["unreceipted_response"]


def test_every_transport_attempt_gets_a_row(recorder):
    """A compressed body refused and resent plain: two physical attempts, two start rows."""
    run, install = recorder

    def physical(wire, endpoint, key, *, record_attempts=None, **_kwargs):
        record_attempts([{"body_bytes": 20, "body_sha256": "c" * 64, "http_status": 415},
                         {"body_bytes": len(wire), "body_sha256": "d" * 64, "http_status": 200}])
        return REPLY

    send = install(physical)
    assert send(WIRE, CHAT, "") == REPLY
    rows = _events(run)
    starts = [row for row in rows if row["event"] == "start"]
    assert [row["attempt"] for row in starts] == [1, 2]
    second = starts[1]
    assert second["parent"] == starts[0]["id"] and second["id"] == starts[0]["id"] + "/2"
    assert second["request_sha256"] == "d" * 64 and second["reported_after"] is True
    ends = {row["id"]: row for row in rows if row["event"] == "end"}
    assert set(ends) == {row["id"] for row in starts}
    assert all(row["recorded"] is True for row in ends.values())


def test_replayed_sends_make_no_rows(recorder):
    """A replayed send makes no physical request: only the live send gets start/end rows."""
    run, install = recorder
    recorded = b'{"model": "scripted", "task": "original"}'
    request, response = run / "old-request.json", run / "old-response.json"
    request.write_bytes(recorded)
    response.write_bytes(REPLY)
    player = replay_tape.Replayer([{
        "send": 1, "request": str(request), "response": str(response),
        "request_digest": replay_tape.normalized_digest(recorded),
        "response_sha256": hashlib.sha256(REPLY).hexdigest(),
    }])
    live = []
    send = install(lambda wire, *_args, **_kwargs: live.append(wire) or REPLY, player)
    token = ACTIVE_REQUEST.set(types.SimpleNamespace(journal=types.SimpleNamespace(emit=lambda *a, **k: None)))
    try:
        assert send(recorded, CHAT, "") == REPLY
        assert send(WIRE, CHAT, "") == REPLY
    finally:
        ACTIVE_REQUEST.reset(token)
    assert live == [WIRE]
    starts = [row for row in _events(run) if row["event"] == "start"]
    assert [row["send"] for row in starts] == [2]


def test_a_request_outside_any_engine_capture_is_visible(recorder):
    run, install = recorder
    send = install(lambda *_args, **_kwargs: REPLY)
    assert send(WIRE, SIDE, "") == REPLY
    start, end = _events(run)
    assert start["call_kind"] is None and start["send"] is None
    assert end["outcome"] == "response" and end["recorded"] is False
    assert [row["state"] for row in cache_metrics.unrecorded_requests(run)] == ["unreceipted_response"]


def test_a_side_request_ends_only_after_its_receipt(recorder):
    run, install = recorder
    (run / cache_metrics.SIDE_SENDS).mkdir()  # the side-send receipt write raises
    send = install(lambda *_args, **_kwargs: REPLY)
    token = ACTIVE_REQUEST.set(types.SimpleNamespace(request_kind="decide2"))
    try:
        with pytest.raises(OSError):
            send(WIRE, SIDE, "")
    finally:
        ACTIVE_REQUEST.reset(token)
    start, end = _events(run)
    assert start["auxiliary"] is True and start["call_kind"] == "decide2"
    assert end["recorded"] is False  # never claims the receipt that was not written


def test_a_side_request_with_its_receipt_is_recorded(recorder):
    run, install = recorder
    send = install(lambda *_args, **_kwargs: REPLY)
    token = ACTIVE_REQUEST.set(types.SimpleNamespace(request_kind="decide2"))
    try:
        assert send(WIRE, SIDE, "") == REPLY
    finally:
        ACTIVE_REQUEST.reset(token)
    assert (run / cache_metrics.SIDE_SENDS).read_text().strip()
    _, end = _events(run)
    assert end["recorded"] is True and cache_metrics.unrecorded_requests(run) == []


def test_send_rows_are_fsynced(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(cache_metrics.os, "fsync", lambda descriptor: synced.append(descriptor))
    cache_metrics.append_send_event(tmp_path, {"id": "1:1", "event": "start"})
    assert len(synced) == 1


def test_send_rows_follow_the_attempt_and_survive_checkpoint_restores():
    # Archived per resume attempt with sends.jsonl: an attempt's summary counts only its requests.
    assert "send-starts.jsonl" in resume.ATTEMPT_FILES
    # Never rolled back by a checkpoint restore inside an attempt: a request made after the
    # checkpoint was still made.
    assert "send-starts.jsonl" in kernel_checkpoint.SKIP_RUN_ENTRIES
