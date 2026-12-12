"""Transient TLS/connection/gateway failures retry the identical frozen wire, boundedly."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import http.client
import json
import ssl
import threading
import time

import pytest

from _timeouts import scaled
from stateframe.engine import kernel_bounded_http, kernel_measurement
from stateframe.engine.kernel_run_vitals import RunVitalsAccumulator

REPLY = b'{"choices":[{"message":{"role":"assistant","content":"second"}}]}'
BODY = {"messages": [{"role": "user", "content": "hello"}], "tools": []}
WIRE = json.dumps(BODY).encode()
ENDPOINT = "http://127.0.0.1:1/v1/chat/completions"


@contextmanager
def _server(statuses, *, headers=None):
    """Answer each POST with the next status in `statuses`, then 200 forever."""
    received: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            index = len(received) - 1
            status = statuses[index] if index < len(statuses) else 200
            body = REPLY if status == 200 else b'{"error":"upstream"}'
            self.send_response(status)
            for name, value in (headers or {}).items():
                if status != 200:
                    self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=scaled(5))


def _events(journal):
    return [json.loads(line) for line in journal.path.read_text().splitlines()]


def _send(tmp_path, endpoint, *, deadline_s=10, dialect="llama.cpp"):
    journal = kernel_measurement.AuditJournal(tmp_path, "transport-classes", {})
    capture = kernel_measurement.RequestCapture(journal, 1, "snapshot")
    try:
        result = capture._send_transport_with_retries(
            BODY, WIRE, endpoint, "", admission=None, socket_timeout=scaled(3),
            deadline=time.monotonic() + scaled(deadline_s), wall_timeout=scaled(3),
            backend_identity={}, request_extensions={}, frozen_retry_only=True,
            provider_dialect=dialect)
        return result, _events(journal)
    except kernel_measurement.HarnessTransportError as error:
        error.events = _events(journal)
        raise


@pytest.fixture(autouse=True)
def _fast_backoff(monkeypatch):
    monkeypatch.setenv("STATEFRAME_TRANSPORT_BACKOFF_S", "0.01")
    monkeypatch.delenv("STATEFRAME_TRANSPORT_MAX_ATTEMPTS", raising=False)


def _retry_events(events):
    return [e for e in events if e["kind"] == "provider_transport_retry"]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("status,error_class", [
    (502, "http_502"), (503, "http_503"), (504, "http_504"), (408, "http_408"),
])
def test_gateway_statuses_retry_identical_wire_and_journal_class(
        tmp_path, status, error_class):
    with _server([status]) as (endpoint, received):
        (response, _, _), events = _send(tmp_path, endpoint)
    assert response["choices"][0]["message"]["content"] == "second"
    assert received == [WIRE, WIRE]
    retries = _retry_events(events)
    assert [r["error_class"] for r in retries] == [error_class]
    assert retries[0]["transport_attempt"] == 1
    assert retries[0]["backoff_s"] == pytest.approx(0.01)


@pytest.mark.host_sandbox
def test_429_with_retry_after_retries_and_honors_header(tmp_path):
    with _server([429], headers={"Retry-After": "0"}) as (endpoint, received):
        (response, _, _), events = _send(tmp_path, endpoint)
    assert response["choices"][0]["message"]["content"] == "second"
    assert received == [WIRE, WIRE]
    assert _retry_events(events)[0]["error_class"] == "http_429"


@pytest.mark.host_sandbox
@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_other_4xx_are_never_retried(tmp_path, status):
    with _server([status, status, status]) as (endpoint, received):
        with pytest.raises(kernel_measurement.HarnessTransportError) as caught:
            _send(tmp_path, endpoint)
    assert received == [WIRE]
    assert not _retry_events(caught.value.events)


@pytest.mark.host_sandbox
def test_persistent_503_stops_at_bound_with_standard_message(tmp_path):
    with _server([503] * 10) as (endpoint, received):
        with pytest.raises(kernel_measurement.HarnessTransportError) as caught:
            _send(tmp_path, endpoint)
    assert received == [WIRE] * 3
    assert caught.value.attempts == 3
    assert "transport failed after 3 attempt(s)" in str(caught.value)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("status", [503, 429])
def test_retry_after_beyond_deadline_fails_without_sleeping_past_it(tmp_path, status):
    started = time.monotonic()
    with _server([status] * 5, headers={"Retry-After": "300"}) as (endpoint, received):
        with pytest.raises(kernel_measurement.HarnessTransportError) as caught:
            _send(tmp_path, endpoint, deadline_s=2)
    assert time.monotonic() - started < scaled(2) + 2
    assert received == [WIRE]
    assert not _retry_events(caught.value.events)


@pytest.mark.host_sandbox
def test_truncated_body_after_headers_is_retried_and_partial_discarded(tmp_path):
    """A real mid-body close (IncompleteRead) resends; the partial bytes never surface."""
    received: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            if len(received) == 1:
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 400\r\n\r\n"
                                 b'{"choices":[{"message":{"content":"PARTIAL')
                self.wfile.flush()
                self.connection.close()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(REPLY)))
            self.end_headers()
            self.wfile.write(REPLY)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        (response, _, _), events = _send(
            tmp_path, f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
    finally:
        server.shutdown()
        server.server_close()
    assert received == [WIRE, WIRE]
    assert response["choices"][0]["message"]["content"] == "second"
    assert "PARTIAL" not in json.dumps(events)
    assert _retry_events(events)[0]["error_class"] == "incomplete_read"


def _scripted_send(monkeypatch, failures):
    """Fail the first sends with `failures`, then return REPLY; records every wire."""
    wires: list[bytes] = []

    def send(_capture, wire, *_args, **_kwargs):
        wires.append(wire)
        if len(wires) <= len(failures):
            raise failures[len(wires) - 1]
        return REPLY

    monkeypatch.setattr(kernel_measurement, "_request_bytes_for_capture", send)
    return wires


def _mid_stream(error):
    error.response_bytes_received = True
    return error


@pytest.mark.parametrize("make,error_class", [
    (lambda: ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] bad record mac"), "tls_record"),
    (lambda: ssl.SSLEOFError(8, "EOF occurred in violation of protocol"), "tls_record"),
    (lambda: ssl.SSLError(1, "[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC]"), "tls_record"),
    (lambda: ConnectionResetError(104, "reset"), "connection_reset"),
    (lambda: ConnectionAbortedError(103, "aborted"), "connection_reset"),
    (lambda: BrokenPipeError(32, "pipe"), "connection_reset"),
    (lambda: http.client.IncompleteRead(b"par", 10), "incomplete_read"),
    (lambda: http.client.RemoteDisconnected("closed"), "connection_reset"),
])
def test_midstream_transport_errors_retry_identical_wire(
        monkeypatch, tmp_path, make, error_class):
    wires = _scripted_send(monkeypatch, [_mid_stream(make())])
    (response, _, _), events = _send(tmp_path, ENDPOINT)
    assert response["choices"][0]["message"]["content"] == "second"
    assert wires == [WIRE, WIRE]
    retries = _retry_events(events)
    assert [r["error_class"] for r in retries] == [error_class]
    assert retries[0]["transport_attempt"] == 1 and retries[0]["next_transport_attempt"] == 2
    errors = [e for e in events if e["kind"] == "transport_error"]
    assert errors[0]["error_class"] == error_class and errors[0]["retry_scheduled"] is True


def test_certificate_verification_failure_is_not_retried(monkeypatch, tmp_path):
    wires = _scripted_send(monkeypatch, [
        ssl.SSLCertVerificationError(1, "certificate verify failed")] * 3)
    with pytest.raises(kernel_measurement.HarnessTransportError):
        _send(tmp_path, ENDPOINT)
    assert wires == [WIRE]


def test_persistent_tls_error_stops_at_three_with_standard_message(monkeypatch, tmp_path):
    wires = _scripted_send(monkeypatch, [
        _mid_stream(ssl.SSLError(1, "bad record mac")) for _ in range(6)])
    with pytest.raises(kernel_measurement.HarnessTransportError) as caught:
        _send(tmp_path, ENDPOINT)
    assert wires == [WIRE] * 3
    assert "transport failed after 3 attempt(s): SSLError" in str(caught.value)


def test_unclassified_midstream_error_stays_terminal(monkeypatch, tmp_path):
    wires = _scripted_send(monkeypatch, [_mid_stream(ValueError("weird"))] * 3)
    with pytest.raises(kernel_measurement.HarnessTransportError):
        _send(tmp_path, ENDPOINT)
    assert wires == [WIRE]


def test_mid_stream_retry_cannot_pass_the_deadline(monkeypatch, tmp_path):
    monkeypatch.setenv("STATEFRAME_TRANSPORT_BACKOFF_S", "30")
    wires = _scripted_send(monkeypatch, [_mid_stream(ssl.SSLError(1, "bad record mac"))])
    started = time.monotonic()
    with pytest.raises(kernel_measurement.HarnessTransportError):
        _send(tmp_path, ENDPOINT, deadline_s=2)
    assert time.monotonic() - started < 10
    assert wires == [WIRE]


def test_discarded_attempt_usage_is_journaled_and_counted(monkeypatch, tmp_path):
    usage = {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107,
             "cost": 0.25}
    failure = _mid_stream(ssl.SSLError(1, "bad record mac"))
    failure.partial_usage = usage
    _scripted_send(monkeypatch, [failure])
    (response, _, _), events = _send(tmp_path, ENDPOINT)
    assert response["choices"][0]["message"]["content"] == "second"
    discarded = [e for e in events if e["kind"] == "transport_error"
                 and isinstance(e.get("accounting"), dict)]
    assert len(discarded) == 1 and discarded[0]["discarded_response"] is True
    assert discarded[0]["accounting"]["provider_cost"] == 0.25
    assert "PARTIAL" not in json.dumps(events)

    vitals = RunVitalsAccumulator()
    for event in events:
        vitals.observe(event)
    assert vitals._provider_cost.known == 1
    assert float(vitals._provider_cost.total) == 0.25


def test_salvaged_usage_from_partial_body_is_sanitized():
    partial = (b'{"choices":[{"message":{"content":"x"}}],"usage":{"prompt_tokens":5,'
               b'"completion_tokens":2,"cost":0.5,"evil":"text"},"tail":')
    assert kernel_bounded_http.salvage_partial_usage(partial) == {
        "prompt_tokens": 5, "completion_tokens": 2, "cost": 0.5}
    assert kernel_bounded_http.salvage_partial_usage(b'{"usage":{"prompt_tokens":5,') is None
    assert kernel_bounded_http.salvage_partial_usage(b"not json") is None


def test_strict_provider_retries_tls_after_reply_bytes_and_pre_reply_once(monkeypatch, tmp_path):
    """Reply bytes prove the POST was accepted and billed, so the resend bills it again: it is
    journaled as possibly double-billed and the discarded attempt's usage stays in spend.
    Without reply bytes the POST may have been billed; one resend is still cheaper than a
    voided run, and it is journaled."""
    usage = {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107, "cost": 0.25}
    failure = _mid_stream(ssl.SSLError(1, "bad record mac"))
    failure.partial_usage = usage
    wires = _scripted_send(monkeypatch, [failure])
    (response, _, _), events = _send(tmp_path, ENDPOINT, dialect="openai-strict")
    assert response["choices"][0]["message"]["content"] == "second"
    assert wires == [WIRE, WIRE]
    flagged = [e for e in events if e.get("possible_double_bill")]
    assert flagged and all(
        e["request_sha256"] == hashlib.sha256(WIRE).hexdigest() for e in flagged)
    assert [r.get("possible_double_bill") for r in _retry_events(events)] == [True]
    vitals = RunVitalsAccumulator()
    for event in events:
        vitals.observe(event)
    assert vitals._provider_cost.known == 1
    assert float(vitals._provider_cost.total) == 0.25

    (tmp_path / "once").mkdir()
    (tmp_path / "twice").mkdir()
    wires = _scripted_send(monkeypatch, [ssl.SSLError(1, "bad record mac")])
    (response, _, _), events = _send(tmp_path / "once", ENDPOINT, dialect="openai-strict")
    assert response["choices"][0]["message"]["content"] == "second"
    assert wires == [WIRE, WIRE]
    assert [r.get("possible_double_bill") for r in _retry_events(events)] == [True]

    wires = _scripted_send(monkeypatch, [ssl.SSLError(1, "bad record mac")] * 3)
    with pytest.raises(kernel_measurement.HarnessTransportError):
        _send(tmp_path / "twice", ENDPOINT, dialect="openai-strict")
    assert wires == [WIRE, WIRE]


@pytest.mark.parametrize("make", [
    lambda: ConnectionResetError(104, "reset"),
    lambda: http.client.IncompleteRead(b"par", 10),
])
def test_strict_resend_after_reply_bytes_is_flagged_for_reset_and_incomplete_read(
        monkeypatch, tmp_path, make):
    wires = _scripted_send(monkeypatch, [_mid_stream(make())])
    (response, _, _), events = _send(tmp_path, ENDPOINT, dialect="openai-strict")
    assert wires == [WIRE, WIRE]
    assert [r.get("possible_double_bill") for r in _retry_events(events)] == [True]


def test_non_strict_resend_after_reply_bytes_is_not_flagged(monkeypatch, tmp_path):
    _scripted_send(monkeypatch, [_mid_stream(ConnectionResetError(104, "reset"))])
    (_, _, _), events = _send(tmp_path, ENDPOINT)
    assert not any(e.get("possible_double_bill") for e in events)


def _connect_time(reason):
    import urllib.error

    error = urllib.error.URLError(reason)
    error.pre_response_failure = kernel_bounded_http._transient_tls(reason)
    return error


@pytest.mark.parametrize("dialect", ["llama.cpp", "openai-strict"])
def test_connect_time_tls_failure_is_retried(monkeypatch, tmp_path, dialect):
    wires = _scripted_send(monkeypatch, [_connect_time(ssl.SSLEOFError(8, "EOF in handshake"))] * 2)
    (response, _, _), events = _send(tmp_path, ENDPOINT, dialect=dialect)
    assert response["choices"][0]["message"]["content"] == "second"
    assert wires == [WIRE] * 3
    assert [r["error_class"] for r in _retry_events(events)] == ["tls_record"] * 2
    assert not any(e.get("possible_double_bill") for e in events)


@pytest.mark.parametrize("reason", [
    ssl.SSLCertVerificationError(1, "certificate verify failed"),
    ssl.SSLError(1, "[SSL: WRONG_VERSION_NUMBER] wrong version number"),
])
def test_connect_time_permanent_tls_failure_is_not_retried(monkeypatch, tmp_path, reason):
    assert kernel_bounded_http._transient_tls(reason) is False
    wires = _scripted_send(monkeypatch, [_connect_time(reason)] * 3)
    with pytest.raises(kernel_measurement.HarnessTransportError):
        _send(tmp_path, ENDPOINT)
    assert wires == [WIRE]


def _dns_failure(errno_name):
    import socket
    return socket.gaierror(getattr(socket, errno_name), "Temporary failure in name resolution")


def test_transient_dns_classifier_accepts_only_eai_again():
    import socket
    assert kernel_bounded_http._transient_dns(_dns_failure("EAI_AGAIN")) is True
    assert kernel_bounded_http._transient_dns(_dns_failure("EAI_NONAME")) is False
    assert kernel_bounded_http._transient_dns(ConnectionError("x")) is False
    assert kernel_measurement._wire_failure_class(
        _dns_failure("EAI_AGAIN"), http_status=None, error_type="gaierror") == "dns_temporary"
    assert kernel_measurement._wire_failure_class(
        _dns_failure("EAI_NONAME"), http_status=None, error_type="gaierror") is None
    del socket


@pytest.mark.parametrize("dialect", ["llama.cpp", "openai-strict"])
def test_temporary_dns_failure_is_retried(monkeypatch, tmp_path, dialect):
    import urllib.error
    reason = _dns_failure("EAI_AGAIN")
    error = urllib.error.URLError(reason)
    error.pre_response_failure = kernel_bounded_http._transient_dns(reason)
    wires = _scripted_send(monkeypatch, [error] * 2)
    (response, _, _), events = _send(tmp_path, ENDPOINT, dialect=dialect)
    assert response["choices"][0]["message"]["content"] == "second"
    assert wires == [WIRE] * 3
    assert not any(e.get("possible_double_bill") for e in events)


def test_permanent_dns_failure_is_not_retried(monkeypatch, tmp_path):
    import urllib.error
    reason = _dns_failure("EAI_NONAME")
    error = urllib.error.URLError(reason)
    error.pre_response_failure = kernel_bounded_http._transient_dns(reason)
    wires = _scripted_send(monkeypatch, [error] * 3)
    with pytest.raises(kernel_measurement.HarnessTransportError):
        _send(tmp_path, ENDPOINT)
    assert wires == [WIRE]


def test_child_marks_temporary_dns_as_pre_response(monkeypatch):
    """The real child path: urlopen raising URLError(gaierror EAI_AGAIN) sets the flag."""
    import inspect
    src = inspect.getsource(kernel_bounded_http)
    assert "_transient_dns(reason)" in src.split("error.pre_response_failure = (", 1)[1].split("error.response_bytes_received", 1)[0]


def test_child_reported_dns_failure_is_retried(monkeypatch, tmp_path):
    """Live shape (send 76): the child's URLError(gaierror) arrives as BoundedTransportError."""
    error = kernel_bounded_http.BoundedTransportError(
        error_type="URLError", http_status=None, relay_error=None,
        error_detail="[Errno -3] Temporary failure in name resolution",
        pre_response_failure=True)
    wires = _scripted_send(monkeypatch, [error])
    (response, _, _), _events = _send(tmp_path, ENDPOINT, dialect="openai-strict")
    assert response["choices"][0]["message"]["content"] == "second"
    assert wires == [WIRE, WIRE]


@contextmanager
def _silent_server(silent_posts):
    """Read each POST fully, stay silent on the first `silent_posts`, then answer REPLY."""
    received: list[bytes] = []
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            if len(received) <= silent_posts:
                release.wait(scaled(30))
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(REPLY)))
            self.end_headers()
            self.wfile.write(REPLY)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions", received
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=scaled(5))


def _send_remote_capped(tmp_path, endpoint, *, dialect, cap):
    """What send() passes for a hosted endpoint: timeouts clamped to the remote cap."""
    journal = kernel_measurement.AuditJournal(tmp_path, "transport-silent", {})
    capture = kernel_measurement.RequestCapture(journal, 1, "snapshot")
    try:
        result = capture._send_transport_with_retries(
            BODY, WIRE, endpoint, "", admission=None, socket_timeout=cap,
            deadline=time.monotonic() + scaled(20), wall_timeout=cap,
            backend_identity={}, request_extensions={}, frozen_retry_only=True,
            provider_dialect=dialect, remote_request_timeout=cap)
        return result, _events(journal)
    except kernel_measurement.HarnessTransportError as error:
        error.events = _events(journal)
        raise


@pytest.mark.parametrize("dialect", ["llama.cpp", "openai-strict"])
def test_silent_hosted_request_is_resent_within_the_remote_cap(tmp_path, dialect, monkeypatch):
    monkeypatch.delenv("STATEFRAME_PER_REQUEST_TIMEOUT_S", raising=False)
    monkeypatch.delenv("REACT_REQUEST_TIMEOUT_S", raising=False)
    cap = scaled(1)
    with _silent_server(1) as (endpoint, received):
        started = time.monotonic()
        (response, _, _), events = _send_remote_capped(
            tmp_path, endpoint, dialect=dialect, cap=cap)
        elapsed = time.monotonic() - started
    assert response["choices"][0]["message"]["content"] == "second"
    assert received == [WIRE, WIRE]
    assert elapsed < cap + scaled(5)
    retries = _retry_events(events)
    assert len(retries) == 1
    flagged = [e for e in events if e.get("possible_double_bill")]
    assert bool(flagged) is (dialect == "openai-strict")
    import hashlib
    assert all(e["request_sha256"] == hashlib.sha256(WIRE).hexdigest() for e in flagged)


def test_strict_hosted_silence_resends_only_once(tmp_path, monkeypatch):
    monkeypatch.delenv("STATEFRAME_PER_REQUEST_TIMEOUT_S", raising=False)
    monkeypatch.delenv("REACT_REQUEST_TIMEOUT_S", raising=False)
    with _silent_server(5) as (endpoint, received):
        with pytest.raises(kernel_measurement.HarnessTransportError):
            _send_remote_capped(tmp_path, endpoint, dialect="openai-strict", cap=scaled(1))
    assert received == [WIRE, WIRE]


@pytest.mark.parametrize("raw,expected", [(None, None), ("900", 900.0), ("300", 300.0)])
def test_remote_silence_cap_setting(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(kernel_measurement.REMOTE_SILENCE_CAP_ENV, raising=False)
    else:
        monkeypatch.setenv(kernel_measurement.REMOTE_SILENCE_CAP_ENV, raw)
    assert kernel_measurement.remote_silence_cap_seconds() == expected


@pytest.mark.parametrize("raw", ["0", "-1", "nan", "soon"])
def test_remote_silence_cap_rejects_bad_values(monkeypatch, raw):
    monkeypatch.setenv(kernel_measurement.REMOTE_SILENCE_CAP_ENV, raw)
    with pytest.raises(ValueError):
        kernel_measurement.remote_silence_cap_seconds()


def test_r2hc3_keeps_its_request_timeouts_against_a_non_loopback_endpoint(monkeypatch):
    """A LAN or rented GPU box is non-loopback; r2hc3's long local caps must stay intact."""
    from stateframe import profiles
    switches = profiles.load("r2hc3")
    assert kernel_measurement.REMOTE_SILENCE_CAP_ENV not in switches
    for name in (kernel_measurement.REMOTE_SILENCE_CAP_ENV, "STATEFRAME_PER_REQUEST_TIMEOUT_S",
                 "REACT_REQUEST_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    for name, value in switches.items():
        monkeypatch.setenv(name, value)
    assert kernel_measurement.remote_silence_cap_seconds() is None
    expected = float(switches["STATEFRAME_PER_REQUEST_TIMEOUT_S"])
    assert kernel_measurement.request_timeouts() == (expected, expected)


def test_strict_mid_stream_tls_failure_resends_once_then_terminal(monkeypatch, tmp_path):
    wires = _scripted_send(monkeypatch, [
        _mid_stream(ssl.SSLError(1, "bad record mac")) for _ in range(2)])
    with pytest.raises(kernel_measurement.HarnessTransportError) as caught:
        _send(tmp_path, ENDPOINT, dialect="openai-strict")
    assert wires == [WIRE, WIRE]
    flagged = [e for e in caught.value.events
               if e["kind"] == "provider_transport_retry" and e.get("possible_double_bill")]
    assert len(flagged) == 1


def test_non_strict_mid_stream_reset_keeps_three_attempts(monkeypatch, tmp_path):
    wires = _scripted_send(monkeypatch, [
        _mid_stream(ConnectionResetError(104, "reset")) for _ in range(6)])
    with pytest.raises(kernel_measurement.HarnessTransportError):
        _send(tmp_path, ENDPOINT, dialect="llama.cpp")
    assert wires == [WIRE] * 3
