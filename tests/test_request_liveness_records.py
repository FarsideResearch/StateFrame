"""Every physical model request is visible while in flight, and provider sockets probe their path.

A request that never answered used to leave no record at all until it completed (sends are
journaled on completion), and a request that failed before any usage receipt vanished from the
cost coverage. Start/end rows close both gaps. TCP keepalive ends a request whose network path
died (no ACKs) instead of letting it wait silently for the rest of the run.
"""
from __future__ import annotations

import json
import socket
import threading

import pytest

from stateframe import cache_metrics
from stateframe.engine import kernel_bounded_http


def _rows(path, rows, torn=b""):
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows) + torn)


def test_unrecorded_requests_lists_in_flight_and_failed_without_receipt(tmp_path):
    start = {"event": "start", "call_kind": "framefit5_primary", "auxiliary": False,
             "request_bytes": 10, "request_sha256": "aa", "max_output_tokens": 24000,
             "started_unix": 1.0}
    _rows(tmp_path / cache_metrics.SEND_STARTS, [
        {**start, "id": "7:1", "send": 1}, {"event": "end", "id": "7:1", "outcome": "response",
                                             "recorded": True},
        {**start, "id": "7:2", "send": 2}, {"event": "end", "id": "7:2", "outcome": "error",
                                             "recorded": False, "error": "StreamIdleGap"},
        {**start, "id": "7:3", "send": 3}, {"event": "end", "id": "7:3", "outcome": "error",
                                             "recorded": True, "error": "StreamIdleGap"},
        {**start, "id": "7:side:1", "send": None, "auxiliary": True, "call_kind": "testmaker"},
        {**start, "id": "7:4", "send": 4},
    ], torn=b'{"event": "end", "id": "7:4"')
    rows = cache_metrics.unrecorded_requests(tmp_path)
    assert [(row["id"], row["state"]) for row in rows] == [
        ("7:2", "failed_unrecorded"), ("7:side:1", "in_flight"), ("7:4", "in_flight")]
    assert rows[0]["error"] == "StreamIdleGap"
    assert rows[2]["max_output_tokens"] == 24000 and "error" not in rows[2]


def test_unrecorded_requests_without_records_is_empty(tmp_path):
    assert cache_metrics.unrecorded_requests(tmp_path) == []


def test_append_send_event_is_one_sorted_line_per_call(tmp_path):
    cache_metrics.append_send_event(tmp_path, {"id": "1:1", "event": "start", "send": 1})
    cache_metrics.append_send_event(tmp_path, {"id": "1:1", "event": "end", "recorded": True})
    lines = (tmp_path / cache_metrics.SEND_STARTS).read_text().splitlines()
    assert lines == ['{"event":"start","id":"1:1","send":1}', '{"event":"end","id":"1:1","recorded":true}']
    assert (tmp_path / cache_metrics.SEND_STARTS).stat().st_mode & 0o777 == 0o600


@pytest.fixture
def listener():
    server = socket.create_server(("127.0.0.1", 0))
    accepted = []
    thread = threading.Thread(target=lambda: accepted.append(server.accept()), daemon=True)
    thread.start()
    yield server.getsockname()[1]
    server.close()
    for connection, _ in accepted:
        connection.close()


@pytest.mark.skipif(not hasattr(socket, "TCP_KEEPIDLE"), reason="Linux keepalive options")
def test_provider_connections_probe_their_path(listener):
    """The child's real connection class turns keepalive on with the documented timings."""
    tracker = kernel_bounded_http._AbortiveConnectionTracker()
    tracker.request_deadline = float("inf")
    connection = kernel_bounded_http._AbortiveHTTPConnection("127.0.0.1", listener, timeout=5,
                                                             tracker=tracker)
    connection.connect()
    try:
        sock = connection.sock
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 30
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL) == 10
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT) == 6
    finally:
        connection.abort()
    # A dead path is declared after at most this long without an ACK, well inside any run.
    limit = (kernel_bounded_http.TCP_KEEPALIVE_IDLE_S
             + kernel_bounded_http.TCP_KEEPALIVE_INTERVAL_S * kernel_bounded_http.TCP_KEEPALIVE_COUNT)
    assert limit == 90


def test_keepalive_refusal_does_not_stop_the_request():
    class Refusing:
        def setsockopt(self, *_args):
            raise OSError("not supported")

    assert kernel_bounded_http.enable_tcp_keepalive(Refusing()) is False
