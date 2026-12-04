"""A slow or large /slots answer from a loaded llama.cpp server still proves the capability.

Only a definite answer (an HTTP refusal or a malformed body) may prove /slots missing.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import kernel_bounded_http
import kernel_provider_dialect as dialect


def _slot(index: int) -> dict[str, object]:
    # A loaded server reports per-slot state; the padding makes the list exceed 64 KiB.
    return {"id": index, "n_ctx": 32768, "is_processing": index % 2 == 0, "prompt": "x" * 1200}


class _Server:
    def __init__(self, *, slots_delay: float, slots_status: int = 200,
                 slots_body: bytes | None = None, slot_count: int = 64):
        body = slots_body if slots_body is not None else json.dumps(
            [_slot(index) for index in range(slot_count)]).encode()
        self.slots_body_size = len(body)
        self.slots_requests = 0
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_GET(self):
                if self.path == "/slots":
                    owner.slots_requests += 1
                    time.sleep(slots_delay)
                    status, payload = slots_status, body
                else:
                    status, payload = 404, b"{}"
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server_factory():
    servers: list[_Server] = []

    def make(**kwargs) -> _Server:
        server = _Server(**kwargs)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


def test_slots_answering_in_eight_seconds_with_a_large_list_proves_llama_slots(
        server_factory, monkeypatch):
    monkeypatch.delenv(kernel_bounded_http.PROBE_TIMEOUT_ENV, raising=False)
    server = server_factory(slots_delay=8.0)
    assert server.slots_body_size > 65536
    capabilities = dialect.capabilities_for(server.url, "", cache={}, environ={})
    assert capabilities.dialect == dialect.LLAMA_CPP
    assert capabilities.slots is True
    assert capabilities.slot_ids == frozenset(range(64))
    assert capabilities.reason == "proven by /slots"
    # Slow is healthy: one attempt, no timeout-driven retry.
    assert server.slots_requests == 1


def test_short_configured_timeout_reproduces_the_unproven_slot_capability(server_factory, monkeypatch):
    monkeypatch.setenv(kernel_bounded_http.PROBE_TIMEOUT_ENV, "1")
    server = server_factory(slots_delay=8.0)
    capabilities = dialect.capabilities_for(server.url, "", cache={}, environ={})
    assert capabilities.slots is False
    # Timeouts are retried with backoff before the probe gives up.
    assert server.slots_requests >= 2


@pytest.mark.parametrize(("status", "body"), [(404, b"{}"), (200, b"not json"), (200, b'{"slots": 1}')])
def test_refused_or_malformed_slots_answer_proves_the_capability_missing(
        server_factory, monkeypatch, status, body):
    monkeypatch.delenv(kernel_bounded_http.PROBE_TIMEOUT_ENV, raising=False)
    server = server_factory(slots_delay=0.0, slots_status=status, slots_body=body)
    started = time.monotonic()
    capabilities = dialect.capabilities_for(server.url, "", cache={}, environ={})
    assert capabilities.slots is False
    assert time.monotonic() - started < 10
    assert server.slots_requests == 1


@pytest.mark.parametrize(("raw", "expected"), [
    (None, 30.0), ("", 30.0), ("45", 45.0), ("2.5", 2.5),
    ("0", 30.0), ("-3", 30.0), ("nan", 30.0), ("abc", 30.0), ("601", 30.0),
])
def test_probe_timeout_setting(raw, expected):
    environ = {} if raw is None else {kernel_bounded_http.PROBE_TIMEOUT_ENV: raw}
    assert kernel_bounded_http.probe_timeout_s(environ) == expected
    assert kernel_bounded_http.DEFAULT_PROBE_TIMEOUT_S >= 30
