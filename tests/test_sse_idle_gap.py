"""Streamed hosted requests: SSE assembly, idle-gap deadline, retry classes and accounting."""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from _timeouts import scaled

from stateframe.engine import (
    kernel_bounded_http,
    kernel_launch_identity_cost,
    kernel_measurement,
    kernel_provider_dialect,
    kernel_sse_reply,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sse_hosted_tool_call.sse"
BODY = {"messages": [{"role": "user", "content": "hello"}], "tools": [],
        "stream": True, "stream_options": {"include_usage": True}}
WIRE = json.dumps(BODY).encode()
USAGE = {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14,
         "estimated_cost": 0.5}
HOSTED = {kernel_provider_dialect.HOSTED_PROFILE_ENV: "900"}


def _frame(payload: object) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


def _chunk(delta: dict, *, finish=None, usage=None, choices=True) -> dict:
    chunk = {"id": "chatcmpl-a", "object": "chat.completion.chunk", "created": 7,
             "model": "hosted-model",
             "choices": ([{"index": 0, "delta": delta, "finish_reason": finish}]
                         if choices else []),
             "usage": usage}
    return chunk


def _reply_frames(text: str = "second", *, usage: dict | None = USAGE) -> bytes:
    frames = [_frame(_chunk({"role": "assistant", "content": ""})),
              _frame(_chunk({"content": text}, finish="stop"))]
    if usage is not None:
        frames.append(_frame(_chunk({}, usage=usage, choices=False)))
    return b"".join(frames) + b"data: [DONE]\n\n"


@contextmanager
def _sse_server(scripts):
    """Each POST runs the next script: a list of (bytes | float sleep | "hold") steps."""
    received: list[bytes] = []
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            script = scripts[min(len(received), len(scripts)) - 1]
            if script and script[0] == "silent":
                release.wait(scaled(30))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()
            try:
                for step in script:
                    if step == "hold":
                        release.wait(scaled(30))
                        return
                    if isinstance(step, float):
                        time.sleep(step)
                        continue
                    self.wfile.write(step)
                    self.wfile.flush()
            except OSError:
                return
            self.close_connection = True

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


def _events(journal):
    return [json.loads(line) for line in journal.path.read_text().splitlines()]


def _send_streamed(tmp_path, endpoint, *, idle_gap):
    """What send() passes for a streamed hosted request (900 s cap env, idle gap instead)."""
    journal = kernel_measurement.AuditJournal(tmp_path, "sse-idle", {})
    capture = kernel_measurement.RequestCapture(journal, 1, "snapshot")
    try:
        result = capture._send_transport_with_retries(
            BODY, WIRE, endpoint, "", admission=None, socket_timeout=scaled(20),
            deadline=None, wall_timeout=scaled(20),
            backend_identity={}, request_extensions={}, frozen_retry_only=True,
            provider_dialect="openai-strict", remote_request_timeout=scaled(20),
            stream_idle_gap=idle_gap)
        return result, _events(journal)
    except kernel_measurement.HarnessTransportError as error:
        error.events = _events(journal)
        raise


@pytest.fixture(autouse=True)
def _no_request_caps(monkeypatch):
    monkeypatch.delenv("STATEFRAME_PER_REQUEST_TIMEOUT_S", raising=False)
    monkeypatch.delenv("REACT_REQUEST_TIMEOUT_S", raising=False)


# --- idle gap deadline -------------------------------------------------------------------

def test_keepalives_past_the_idle_gap_never_cut_a_live_stream(tmp_path):
    gap = scaled(0.5)
    keepalives = [b": keepalive\n\n", 0.05] * int(scaled(1.5) / 0.05)
    with _sse_server([keepalives + [_reply_frames()]]) as (endpoint, received):
        started = time.monotonic()
        (response, _, _), events = _send_streamed(tmp_path, endpoint, idle_gap=gap)
    assert time.monotonic() - started > 2 * gap
    assert response["choices"][0]["message"]["content"] == "second"
    assert received == [WIRE]
    assert not [e for e in events if e["kind"] == "provider_transport_retry"]


def test_mid_stream_idle_gap_resends_once_with_double_bill_and_discarded_usage(tmp_path):
    partial = [_frame(_chunk({"role": "assistant", "content": "fir"})),
               _frame(_chunk({"content": "st"}, usage=USAGE)), "hold"]
    with _sse_server([partial, [_reply_frames()]]) as (endpoint, received):
        (response, _, _), events = _send_streamed(tmp_path, endpoint, idle_gap=scaled(0.5))
    assert response["choices"][0]["message"]["content"] == "second"
    assert received == [WIRE, WIRE]
    flagged = [e for e in events if e.get("possible_double_bill")]
    assert flagged and all(e["request_sha256"] == kernel_measurement.hashlib.sha256(
        WIRE).hexdigest() for e in flagged)
    discarded = [e for e in events if e["kind"] == "transport_error"
                 and isinstance(e.get("accounting"), dict)]
    assert len(discarded) == 1 and discarded[0]["discarded_response"] is True
    assert discarded[0]["error_type"] == "StreamIdleGap"
    assert discarded[0]["accounting"]["raw_usage"]["prompt_tokens"] == 11
    assert len([e for e in events if e["kind"] == "provider_transport_retry"]) == 1


def test_mid_stream_idle_gap_resends_only_once(tmp_path):
    partial = [_frame(_chunk({"role": "assistant", "content": "fir"})), "hold"]
    with (_sse_server([partial]) as (endpoint, received),
          pytest.raises(kernel_measurement.HarnessTransportError) as caught):
        _send_streamed(tmp_path, endpoint, idle_gap=scaled(0.5))
    assert received == [WIRE, WIRE]
    assert caught.value.error_type == "StreamIdleGap"


@pytest.mark.parametrize("first", [["silent"], ["hold"], [b": keepalive\n\n", "hold"]],
                         ids=["no-headers", "headers-only", "keepalive-only"])
def test_silence_before_any_frame_is_a_pre_response_retry(tmp_path, first):
    with _sse_server([first, [_reply_frames()]]) as (endpoint, received):
        started = time.monotonic()
        (response, _, _), events = _send_streamed(tmp_path, endpoint, idle_gap=scaled(0.5))
    assert time.monotonic() - started < scaled(10)
    assert response["choices"][0]["message"]["content"] == "second"
    assert received == [WIRE, WIRE]
    flagged = [e for e in events if e.get("possible_double_bill")]
    # Strict: a silent or frameless POST may still be billed (0.12.8 silence ruling), so the
    # one resend is always journaled as possibly billed, with the request sha.
    assert flagged and all(e["request_sha256"] == kernel_measurement.hashlib.sha256(
        WIRE).hexdigest() for e in flagged)
    errors = [e for e in events if e["kind"] == "transport_error"]
    assert [e["error_type"] for e in errors] == ["StreamIdleGap"]


def test_missing_usage_chunk_is_usage_unknown_not_zero(tmp_path):
    with _sse_server([[_reply_frames(usage=None)]]) as (endpoint, _received):
        (response, _, _), events = _send_streamed(tmp_path, endpoint, idle_gap=scaled(2))
    assert "usage" not in response
    unknown = [e for e in events if e["kind"] == "provider_usage_unknown"]
    assert len(unknown) == 1 and unknown[0]["reason"] == "stream_usage_chunk_missing"
    accounting = kernel_measurement.backend_accounting(response)
    assert accounting["usage_prompt_tokens"] == kernel_measurement.MISSING
    assert accounting["usage_prompt_tokens"] != 0


def test_streamed_usage_totals_equal_the_non_streamed_path(tmp_path):
    with _sse_server([[_reply_frames()]]) as (endpoint, _received):
        (response, _, _), _ = _send_streamed(tmp_path, endpoint, idle_gap=scaled(2))
    plain = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "second"},
                          "finish_reason": "stop"}], "usage": dict(USAGE)}
    assert (kernel_measurement.backend_accounting(response)
            == kernel_measurement.backend_accounting(plain))


def test_non_sse_reply_to_a_streamed_request_is_read_as_json(tmp_path):
    plain = b'{"choices":[{"message":{"role":"assistant","content":"second"}}]}'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(plain)))
            self.end_headers()
            self.wfile.write(plain)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        (response, _, _), _ = _send_streamed(tmp_path, endpoint, idle_gap=scaled(2))
    finally:
        server.shutdown()
        server.server_close()
    assert response["choices"][0]["message"]["content"] == "second"


def test_idle_gap_setting(monkeypatch):
    monkeypatch.delenv(kernel_measurement.REMOTE_IDLE_GAP_ENV, raising=False)
    assert kernel_measurement.remote_idle_gap_seconds() == 120.0
    monkeypatch.setenv(kernel_measurement.REMOTE_IDLE_GAP_ENV, "45")
    assert kernel_measurement.remote_idle_gap_seconds() == 45.0
    for raw in ("0", "-1", "nan", "soon"):
        monkeypatch.setenv(kernel_measurement.REMOTE_IDLE_GAP_ENV, raw)
        with pytest.raises(ValueError):
            kernel_measurement.remote_idle_gap_seconds()


# --- SSE assembly ------------------------------------------------------------------------

def _canonical(value):
    return kernel_measurement.canonical_bytes(value)


def test_fragmented_tool_call_deltas_assemble_to_the_non_stream_reply():
    frames = [
        b": keepalive\r\n\r\n",
        _frame(_chunk({"role": "assistant", "content": None, "reasoning_content": None,
                       "tool_calls": None})),
        _frame(_chunk({"reasoning_content": "think "})),
        _frame(_chunk({"reasoning_content": "more"})),
        _frame(_chunk({"tool_calls": [{"index": 0, "id": "call_a", "type": "function",
                                       "function": {"name": "add", "arguments": "{\"a\""}}]})),
        _frame(_chunk({"tool_calls": [{"index": 1, "id": "call_b", "type": "function",
                                       "function": {"name": "sub", "arguments": ""}}]})),
        _frame(_chunk({"tool_calls": [{"index": 0, "function": {"arguments": ":2}"}}]})),
        _frame(_chunk({"tool_calls": [{"index": 1, "function": {"arguments": "{}"}}]})),
        _frame(_chunk({}, finish="tool_calls")),
        _frame(_chunk({}, usage=USAGE, choices=False)),
        b"data: [DONE]\n\n",
    ]
    non_stream = {
        "id": "chatcmpl-a", "object": "chat.completion", "created": 7, "model": "hosted-model",
        "choices": [{"index": 0, "message": {
            "role": "assistant", "content": None, "reasoning_content": "think more",
            "tool_calls": [
                {"id": "call_a", "type": "function",
                 "function": {"name": "add", "arguments": "{\"a\":2}"}},
                {"id": "call_b", "type": "function",
                 "function": {"name": "sub", "arguments": "{}"}}]},
            "finish_reason": "tool_calls"}],
        "usage": USAGE}
    assembled = kernel_sse_reply.assemble_sse_reply(b"".join(frames))
    assert _canonical(assembled) == _canonical(non_stream)
    assert json.dumps(assembled).encode() == json.dumps(non_stream).encode()


def test_captured_hosted_stream_assembles_to_the_non_stream_reply():
    assembled = kernel_sse_reply.assemble_sse_reply(FIXTURE.read_bytes())
    message = assembled["choices"][0]["message"]
    assert assembled["id"] == "chatcmpl-RzTqHoXEPCsvVEdGQ1pkK3ym"  # first chunk's id
    assert message["content"] == "\n\n"
    assert "reasoning_content" not in message  # explicit nulls are absent
    assert message["tool_calls"] == [{"id": "call_01e788b128164c2ca22a72ac", "type": "function",
                                      "function": {"name": "add", "arguments": "{\"a\":2,\"b\":3}"}}]
    assert assembled["choices"][0]["finish_reason"] == "tool_calls"
    assert assembled["usage"] == {
        "prompt_tokens": 295, "total_tokens": 354, "completion_tokens": 59,
        "estimated_cost": 0.000028320000000000003,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": None}}


def test_sse_framing_multiline_crlf_and_comments():
    raw = (b":comment\r\ndata: {\"choices\":[{\"index\":0,\r\ndata: \"delta\":{\"content\":\"x\"},"
           b"\"finish_reason\":\"stop\"}]}\r\n\r\n\r\ndata:[DONE]\r\n\r\n")
    assembled = kernel_sse_reply.assemble_sse_reply(raw)
    assert assembled["choices"][0]["message"]["content"] == "x"
    assert kernel_sse_reply.has_data_frame(b": keepalive\n\n") is False
    assert kernel_sse_reply.has_data_frame(b"data: {}\n\n") is True


def test_stream_without_finish_or_done_is_a_protocol_error():
    with pytest.raises(kernel_sse_reply.SseProtocolError):
        kernel_sse_reply.assemble_sse_reply(_frame(_chunk({"content": "x"})))


# --- request bytes -----------------------------------------------------------------------

def _strict_body(environ):
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 9}
    return kernel_launch_identity_cost.apply_stream_request(
        dict(body), "openai-strict", environ=environ), body


def test_hosted_stream_request_differs_only_by_the_two_stream_keys():
    streamed, body = _strict_body(HOSTED)
    assert streamed["stream"] is True
    assert streamed["stream_options"] == {"include_usage": True}
    stripped = json.loads(json.dumps(streamed))
    del stripped["stream"], stripped["stream_options"]
    assert json.dumps(stripped).encode() == json.dumps(body).encode()
    # Idempotent: a second enforcement keeps the sealed bytes.
    again = kernel_launch_identity_cost.apply_stream_request(
        json.loads(json.dumps(streamed)), "openai-strict", environ=HOSTED)
    assert json.dumps(again).encode() == json.dumps(streamed).encode()


def test_local_profile_and_llama_dialect_are_never_streamed():
    local, body = _strict_body({})
    assert json.dumps(local).encode() == json.dumps(body).encode()
    llama = kernel_launch_identity_cost.apply_stream_request(dict(body), "llama.cpp", environ=HOSTED)
    assert json.dumps(llama).encode() == json.dumps(body).encode()
    assert kernel_provider_dialect.supports_streaming("openai-strict")
    assert not kernel_provider_dialect.supports_streaming("llama.cpp")
    assert kernel_provider_dialect.ProviderCapabilities(dialect="llama.cpp").streaming is False


def test_llama_enforced_body_bytes_are_pinned_on_a_hosted_profile(monkeypatch):
    monkeypatch.setenv(kernel_provider_dialect.HOSTED_PROFILE_ENV, "900")
    body = {"messages": [{"role": "user", "content": "hi"}], "n_predict": 9, "cache_prompt": True}
    enforced = kernel_launch_identity_cost.enforce_provider_body(
        body, profile=kernel_launch_identity_cost.reasoning_profile(
            environ={"STATEFRAME_REASONING_PROFILE": "off"}), dialect="llama.cpp")
    assert "stream" not in enforced and "stream_options" not in enforced


def test_non_stream_hosted_dialect_keeps_the_silence_cap(monkeypatch):
    monkeypatch.setenv(kernel_measurement.REMOTE_SILENCE_CAP_ENV, "900")
    assert kernel_measurement.remote_silence_cap_seconds() == 900.0
    assert not kernel_provider_dialect.streams_replies("llama.cpp")
    assert kernel_provider_dialect.streams_replies("openai-strict")


def test_bounded_http_child_assembles_a_streamed_reply_end_to_end():
    with _sse_server([[_reply_frames("hello")]]) as (endpoint, _received):
        raw = kernel_bounded_http.request_bytes(
            WIRE, endpoint, "", deadline=time.monotonic() + scaled(20),
            socket_timeout=scaled(2), stream=True,
            first_byte_gap=scaled(2))
    reply = json.loads(raw)
    assert reply["object"] == "chat.completion"
    assert reply["choices"][0]["message"] == {"role": "assistant", "content": "hello"}
    assert reply["usage"] == USAGE


@pytest.mark.parametrize("first", [["hold"], [b": keepalive\n\n", "hold"]],
                         ids=["headers-only", "keepalive-only"])
def test_flagged_pre_frame_idle_resends_once_then_terminal(tmp_path, first):
    with (_sse_server([first]) as (endpoint, received),
          pytest.raises(kernel_measurement.HarnessTransportError) as caught):
        _send_streamed(tmp_path, endpoint, idle_gap=scaled(0.5))
    assert received == [WIRE, WIRE]
    assert caught.value.error_type == "StreamIdleGap"
    flagged = [e for e in caught.value.events
               if e["kind"] == "provider_transport_retry" and e.get("possible_double_bill")]
    assert len(flagged) == 1


def test_two_silent_pre_frame_gaps_resend_once_flagged_then_terminal(tmp_path):
    with (_sse_server([["silent"]]) as (endpoint, received),
          pytest.raises(kernel_measurement.HarnessTransportError) as caught):
        _send_streamed(tmp_path, endpoint, idle_gap=scaled(0.5))
    assert received == [WIRE, WIRE]
    assert caught.value.error_type == "StreamIdleGap"
    retries = [e for e in caught.value.events if e["kind"] == "provider_transport_retry"]
    assert len(retries) == 1 and retries[0]["possible_double_bill"] is True
    assert retries[0]["request_sha256"] == kernel_measurement.hashlib.sha256(WIRE).hexdigest()
