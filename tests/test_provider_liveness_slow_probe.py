"""Slow HTTP liveness probes must not kill a healthy non-streaming generation."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import subprocess
import threading
import time

import pytest

from _stateframe_home import isolated_stateframe_home
from stateframe import profiles
from stateframe.engine import kernel_bounded_http as transport


WIRE = b'{"model":"scripted","messages":[{"role":"user","content":"slow"}]}'
REPLY = b'{"choices":[{"message":{"content":"done"}}]}'


@contextmanager
def _provider(*, health_delay: float = 0.0, silent_probes: bool = False,
              generation_delay: float = 0.0):
    posts: list[bytes] = []
    health_probes: list[float] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802
            posts.append(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(generation_delay)
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(REPLY)))
                self.end_headers()
                self.wfile.write(REPLY)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):  # noqa: N802
            if silent_probes:
                # Keep the accepted socket open without sending an HTTP status.
                self.close_connection = True
                time.sleep(2)
                return
            if self.path == "/slots":
                # Let the liveness probe fall through to /health.
                self.close_connection = True
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                self.connection.close()
                return
            if self.path == "/health":
                health_probes.append(time.monotonic())
                time.sleep(health_delay)
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions", posts, health_probes
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive(), "fake provider did not stop serving after shutdown"


@pytest.mark.host_sandbox
def test_slow_health_status_keeps_long_non_streaming_generation_alive(monkeypatch):
    liveness = 0.24
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_PROVIDER_LIVENESS_S", str(liveness))
    with _provider(health_delay=0.12, generation_delay=0.72) as (endpoint, posts, health_probes):
        started = time.monotonic()
        reply = transport.request_bytes(
            WIRE, endpoint, "", deadline=started + 3, socket_timeout=2)

    assert reply == REPLY
    assert posts == [WIRE]
    assert health_probes
    assert time.monotonic() - started > liveness


@pytest.mark.host_sandbox
def test_open_silent_origin_still_times_out_after_liveness_window(monkeypatch):
    liveness = 0.24
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_PROVIDER_LIVENESS_S", str(liveness))
    monkeypatch.setattr(transport, "_provider_liveness_probe_timeout", lambda _timeout: 0.1)
    with _provider(silent_probes=True, generation_delay=2) as (endpoint, _posts, _health_probes):
        started = time.monotonic()
        with pytest.raises(transport.ProviderLivenessTimeout):
            transport.request_bytes(
                WIRE, endpoint, "", deadline=started + 2, socket_timeout=2)
    assert time.monotonic() - started >= liveness
    assert time.monotonic() - started < 1.5


@pytest.mark.parametrize(("liveness", "expected"), [(16.0, 10.0), (80.0, 20.0)])
def test_probe_timeout_is_maximum_of_ten_seconds_and_quarter_liveness(
        monkeypatch, liveness, expected):
    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

    class Process:
        stdin = None
        returncode = 0

        def __init__(self):
            self.calls = 0

        def communicate(self, input=None, timeout=None):
            assert input in (None, b"packet")
            self.calls += 1
            if self.calls == 1:
                clock.now += float(timeout)
                raise subprocess.TimeoutExpired("child", timeout)
            return b"complete", b""

    clock = Clock()
    process = Process()
    probe_timeouts: list[float] = []
    monkeypatch.setattr(transport, "time", clock)
    monkeypatch.setattr(transport, "_probe_liveness",
                        lambda _endpoint, _key, timeout: probe_timeouts.append(timeout) or 503)

    assert transport._communicate_with_liveness(
        process, b"packet", "http://127.0.0.1:8080/v1", "", deadline=None,
        hard_deadline=None, liveness_timeout=liveness,
        probe_state={"status": None, "body_attempt": 0, "completed_at": None}) == (
            b"complete", b"")
    assert probe_timeouts == [expected]


def test_r2hc3_sets_provider_liveness_window_to_900_seconds():
    assert profiles.load("r2hc3")["STATEFRAME_PROVIDER_LIVENESS_S"] == "900"


def test_unanswered_probe_cannot_extend_request_deadline(monkeypatch):
    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

    class Process:
        stdin = None
        returncode = 0

        def communicate(self, input=None, *, timeout):
            assert input in (None, b"packet")
            clock.now = min(75.0, clock.now + timeout)
            if clock.now >= 75.0:
                return REPLY, diagnostic
            raise subprocess.TimeoutExpired("child", timeout, stderr=diagnostic)

    clock = Clock()
    process = Process()
    diagnostic = b'{"body_attempt":1,"body_fully_sent":true,"completed_at":1.0}'
    probe_started = threading.Event()
    release_probe = threading.Event()
    probe_exited = threading.Event()
    terminated = []

    def silent_probe(*_args):
        probe_started.set()
        try:
            assert release_probe.wait(timeout=5), "silent probe was never released"
        finally:
            probe_exited.set()

    monkeypatch.setattr(transport, "time", clock)
    monkeypatch.setattr(transport, "_probe_liveness", silent_probe)
    monkeypatch.setattr(transport, "_terminate_child", terminated.append)
    try:
        with pytest.raises(TimeoutError, match="request deadline"):
            transport._communicate_with_liveness(
                process, b"packet", "http://127.0.0.1:8080/v1", "", deadline=60.0,
                hard_deadline=120.0, liveness_timeout=900.0,
                probe_state={"status": None, "body_attempt": 0, "completed_at": None})
    finally:
        release_probe.set()
        assert probe_started.wait(timeout=5), "liveness probe never began"
        assert probe_exited.wait(timeout=5), "liveness probe never exited"

    assert clock.now == 60.0
    assert terminated == [process]


@pytest.mark.host_sandbox
def test_chat_completion_is_collected_during_a_silent_probe(monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_PROVIDER_LIVENESS_S", "0.45")
    with _provider(silent_probes=True, generation_delay=0.35) as (endpoint, posts, _):
        started = time.monotonic()
        # Start the probe early to scale the shipped window's polling interval.
        # Its real timeout still exceeds the entire request deadline.
        original_probe = transport._probe_liveness
        probe_started = threading.Event()

        def probe(*args):
            probe_started.set()
            return original_probe(*args)

        monkeypatch.setattr(transport, "_probe_liveness", probe)
        reply = transport.request_bytes(
            WIRE, endpoint, "", deadline=None, run_deadline=started + 1, socket_timeout=2)

    assert posts == [WIRE]
    assert probe_started.is_set(), "liveness probe did not start before the chat completed"
    assert reply == REPLY
