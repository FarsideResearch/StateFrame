"""Native strict-provider controls for an ambiguous completion deadline."""
from __future__ import annotations

import hashlib
import json
import os
import ssl
import sys
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest
from _journal import measurement_events
from engine_run import run_monitored
from test_transport_recovery import BODY, REPLY, WIRE, _events

from stateframe.engine import kernel_measurement
from stateframe.scripted_endpoint import Script, make_handler

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.host_sandbox


@contextmanager
def strict_provider(*, stall_after=None):
    script = Script({
        "model": "strict-mock",
        "strict_openai": True,
        "steps": [
            {"tool": "read", "arguments": {"path": "app.py"}},
            {"tool": "done", "arguments": {"summary": "VALUE is seven."}},
        ],
    })
    handler = make_handler(script)
    release = Event()
    stalled = []

    class Provider(handler):
        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                super().do_POST()
                return
            if stall_after is None or len(script.requests) < stall_after:
                super().do_POST()
                return
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            stalled.append(json.loads(payload))
            release.wait(20)
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", script, stalled
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(5)


def assert_terminal_attempt(events, error_type):
    errors = [event for event in events if event["kind"] == "transport_error"]
    assert len(errors) == 1
    error = errors[0]
    assert error["error_type"] == error_type
    assert error["transport_class"] == "upstream"
    assert error["http_status"] is None
    assert error["outcome"] == "HARNESS_TRANSPORT"
    assert error["submission_state"] == error["usage_state"] == "unknown"
    assert error["ordinary_attempt_limit"] == 3
    assert error["transport_attempt"] == 1
    assert error["retry_scheduled"] is False
    assert error["retry_blocked_reason"] == "ambiguous_submission"
    attempts = [event for event in events if event["kind"] == "request_submitted"
                and event["request_id"] == error["request_id"]]
    assert [event["transport_attempt"] for event in attempts] == [1]
    assert not any(event["kind"] == "response_received" and
                   event["request_id"] == error["request_id"] for event in events)
    assert not any(event["kind"] == "transport_liveness_probe" for event in events)


def send(journal, endpoint, *, dialect="openai-strict"):
    capture = kernel_measurement.RequestCapture(journal, 1, "snapshot")
    return capture._send_transport_with_retries(
        BODY, WIRE, endpoint, "", admission=None, socket_timeout=6,
        deadline=time.monotonic() + 15, wall_timeout=8, backend_identity={},
        request_extensions={}, frozen_retry_only=True, provider_dialect=dialect,
    )


@pytest.mark.parametrize("per_request_cap", [None, "8"], ids=["no-call-cap", "call-cap"])
def test_completion_deadline_does_not_resend_accepted_post(monkeypatch, tmp_path, per_request_cap):
    if per_request_cap is not None:
        monkeypatch.setenv("STATEFRAME_PER_REQUEST_TIMEOUT_S", per_request_cap)
    monkeypatch.setenv("STATEFRAME_QUEUE_WAIT_MAX_S", "2")
    monkeypatch.setenv("STATEFRAME_TRANSPORT_MAX_ATTEMPTS", "3")
    journal = kernel_measurement.AuditJournal(tmp_path, "flash-timeout", {})
    with strict_provider(stall_after=0) as (endpoint, script, stalled):
        with pytest.raises(kernel_measurement.HarnessTransportError):
            send(journal, endpoint + "/chat/completions")
        assert stalled == [BODY]
        assert not script.requests
    assert_terminal_attempt(_events(journal), "TimeoutError")


@pytest.mark.parametrize(("dialect", "submission_state"), [
    ("openai-strict", "not_submitted"),
    ("openai-strict", "not_sent"),
    ("llama.cpp", "unknown"),
], ids=["strict-not-submitted", "strict-not-sent", "local-ambiguous"])
def test_existing_timeout_retry_uses_same_wire_when_permitted(
        monkeypatch, tmp_path, dialect, submission_state):
    monkeypatch.setenv("STATEFRAME_PER_REQUEST_TIMEOUT_S", "8")
    monkeypatch.setenv("STATEFRAME_TRANSPORT_MAX_ATTEMPTS", "3")
    calls = []

    def send_with_timeout(_capture, wire, *_args, **_kwargs):
        calls.append(wire)
        if len(calls) == 1:
            error = TimeoutError("synthetic timeout")
            error.submission_state = submission_state
            raise error
        return REPLY

    monkeypatch.setattr(kernel_measurement, "_request_bytes_for_capture", send_with_timeout)
    journal = kernel_measurement.AuditJournal(tmp_path, "verified-timeout-retry", {})
    response, _, _ = send(journal, "http://127.0.0.1:1/v1/chat/completions", dialect=dialect)
    assert response["choices"][0]["message"]["content"] == "ok"
    assert calls == [WIRE, WIRE]
    errors = [event for event in _events(journal) if event["kind"] == "transport_error"]
    assert [event["retry_scheduled"] for event in errors] == [True]


def test_ssl_error_with_unknown_submission_resends_once_then_is_terminal(monkeypatch, tmp_path):
    """Ruled 0.12.8: a strict pre-reply TLS failure resends once, journaled as possibly billed."""
    monkeypatch.setenv("STATEFRAME_TRANSPORT_MAX_ATTEMPTS", "3")
    calls = []

    def ssl_failure(_capture, wire, *_args, **_kwargs):
        calls.append(wire)
        raise ssl.SSLError("synthetic TLS-layer failure")

    monkeypatch.setattr(kernel_measurement, "_request_bytes_for_capture", ssl_failure)
    journal = kernel_measurement.AuditJournal(tmp_path, "flash-ssl", {})
    with pytest.raises(kernel_measurement.HarnessTransportError):
        send(journal, "https://127.0.0.1:1/v1/chat/completions")
    assert calls == [WIRE, WIRE]
    events = _events(journal)
    retries = [e for e in events if e["kind"] == "provider_transport_retry"]
    assert len(retries) == 1 and retries[0].get("possible_double_bill") is True


@pytest.mark.parametrize("stall_after", [None, 1], ids=["healthy", "deadline"])
def test_strict_normal_cli_reports_completion_or_transport_fault(tmp_path, stall_after):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 7\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(("STATEFRAME_", "REACT_"))}
    environment.update({
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "STATEFRAME_HOME": str(tmp_path / "stateframe-home"),
        "STATEFRAME_QUEUE_WAIT_MAX_S": "3",
        "STATEFRAME_TRANSPORT_MAX_ATTEMPTS": "3",
    })
    with strict_provider(stall_after=stall_after) as (endpoint, script, stalled):
        process = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Read app.py and report VALUE without changing files.",
             "--profile", "r2hc3", "--endpoint", endpoint, "--model", "strict-mock", "--run-dir", str(run_dir),
             "--max-turns", "8", "--quiet"],
            cwd=ROOT, env=environment, capture_output=True, text=True,
            expected_seconds=60, run_dir=run_dir, check=False,
        )
        assert "provider dialect: openai-strict" in process.stdout, process.stdout + process.stderr
        assert not script.strict_openai_errors
        assert script.requests[0]["tools"]
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        if stall_after is None:
            assert process.returncode == 0, process.stdout + process.stderr
            assert not stalled
            script.assert_consumed()
            return
        events = measurement_events(run_dir)
        fields = ('kind', 'step', 'request_id', 'transport_attempt', 'http_status', 'error_type',
                  'retry_scheduled', 'retry_blocked_reason', 'submission_state', 'outcome')
        receipt = {
            'terminal': summary.get('engine_result'),
            'provider_sends': summary.get('provider_sends'),
            'transport_failure': summary.get('provider_transport_failure'),
            'stalled_post_digests': [hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
                                     for row in stalled],
            'events': [{key: event[key] for key in fields if key in event}
                       for event in events if event['kind'] in {'request_submitted', 'transport_error',
                                                               'worker_exception', 'response_received'}],
        }
        print(json.dumps(receipt, sort_keys=True))
        assert process.returncode != 0
        assert len(script.requests) == 1
        assert len(stalled) == 1, receipt
        assert stalled[0]["tools"]
        assert summary["engine_result"] == "HARNESS_TRANSPORT"
        assert summary["succeeded"] is False
        assert summary["provider_sends"] == 1
        assert summary["provider_transport_failure"] == {
            "status": None, "last_error": "TimeoutError", "request_sent": "unknown",
        }
        assert_terminal_attempt(events, "TimeoutError")
