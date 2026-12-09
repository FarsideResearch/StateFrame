"""Exercise capped tool-call parse failures through the live worker loop."""
from __future__ import annotations

import gzip
import json
import shutil
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from stateframe import cli
from stateframe.scripted_endpoint import Script, make_handler


TRUNCATED_FACT = (
    "your last tool call was cut off by the output limit mid-argument; write large "
    "files in smaller pieces (create a short file, then append or str_replace the rest)"
)
TRUNCATED_BODY = (
    b'{"error":{"message":"Failed to parse tool call arguments as JSON: '
    b'unexpected end of input, missing closing quote","type":"server_error"}}'
)
FORMAT_BODY = (
    b'{"error":{"message":"Failed to apply chat template: unsupported marker",'
    b'"type":"server_error"}}'
)


def _response(number: int, *, tool: tuple[str, dict[str, object]]) -> dict[str, object]:
    name, arguments = tool
    return {
        "id": f"chatcmpl-{number}",
        "object": "chat.completion",
        "model": "scripted",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call-{number}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }],
            },
        }],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
    }


def _run_case(tmp_path: Path, monkeypatch, *, failure_body: bytes) -> tuple[Path, list[bytes]]:
    examples = Path(__file__).resolve().parents[1] / "examples"
    repo = tmp_path / "repo"
    shutil.copytree(examples / "discount_bug", repo)
    run = tmp_path / "run"
    sent: list[bytes] = []
    base_handler = make_handler(Script({"model": "scripted", "steps": []}))

    class Provider(base_handler):
        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                return super().do_POST()
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            sent.append(raw)
            number = len(sent)
            if number == 2:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(failure_body)))
                self.end_headers()
                self.wfile.write(failure_body)
                return
            response = (_response(number, tool=("read", {"path": "shop/pricing.py"}))
                        if number == 1 else
                        _response(number, tool=("done", {"summary": "Recovery completed."})))
            self._send(200, response)

    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_PROVIDER", "llama.cpp")
    monkeypatch.setenv("STATEFRAME_CHECKPOINT", "off")
    monkeypatch.setenv("REACT_TOOLCALL", "1")
    monkeypatch.setenv("REACT_NATIVE_TOOL_BATCHES", "1")
    monkeypatch.setenv("REACT_INITIAL_OUTPUT_TOKENS", "4000")
    monkeypatch.setenv("REACT_MAX_OUTPUT_TOKENS", "4000")
    monkeypatch.setenv("STATEFRAME_RESPONSE_TRUNCATION", "on")
    monkeypatch.delenv("STATEFRAME_HERO_OUTPUT_TOKENS", raising=False)
    monkeypatch.delenv("STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS", raising=False)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cli.main([
            "run", "--repo", str(repo), "--task", "Fix the pricing code so the tests pass.",
            "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--run-dir", str(run), "--quiet", "--test-python", sys.executable,
            "--no-run-env", "--shell", "read-only", "--max-turns", "4", "--timeout", "240",
        ])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "fake provider did not shut down"
    assert (run / "summary.json").is_file()
    return run, sent


@pytest.mark.host_sandbox
def test_tool_call_argument_cutoff_recovers_with_changed_request_and_journal(tmp_path, monkeypatch):
    run, sent = _run_case(tmp_path, monkeypatch, failure_body=TRUNCATED_BODY)

    assert len(sent) >= 3
    failed_request = json.loads(sent[1])
    recovered_request = json.loads(sent[2])
    assert type(failed_request.get("max_tokens")) is int
    assert sent.count(sent[1]) == 1
    assert all(request != sent[1] for request in sent[2:])
    assert any(message.get("content") == TRUNCATED_FACT
               for message in recovered_request.get("messages", ()))

    events = measurement_events(run)
    truncations = [event for event in events
                   if event.get("kind") == "tool_call_truncated_by_limit"]
    assert len(truncations) == 1
    truncation = truncations[0]
    assert truncation["http_status"] == 500
    assert truncation["matched_marker"] == "failed to parse tool call arguments"
    assert truncation["max_tokens"] == failed_request["max_tokens"]
    assert truncation["request_id"]

    transport_errors = [event for event in events if event.get("kind") == "transport_error"]
    assert len(transport_errors) == 1
    assert transport_errors[0]["retry_scheduled"] is False
    assert transport_errors[0]["retry_blocked_reason"] == "tool_call_truncated_by_limit"
    recoveries = [event for event in events if event.get("kind") == "empty_turn_recovery"]
    assert len(recoveries) == 1
    assert recoveries[0]["finish_reason"] == "length"


@pytest.mark.host_sandbox
def test_other_model_format_500_keeps_terminal_behavior(tmp_path, monkeypatch):
    run, sent = _run_case(tmp_path, monkeypatch, failure_body=FORMAT_BODY)

    assert len(sent) == 2
    events = measurement_events(run)
    assert not any(event.get("kind") == "tool_call_truncated_by_limit" for event in events)
    assert any(event.get("kind") == "provider_malformed_response" for event in events)
    transport_errors = [event for event in events if event.get("kind") == "transport_error"]
    assert len(transport_errors) == 1
    assert transport_errors[0]["retry_scheduled"] is False
    assert transport_errors[0]["retry_blocked_reason"] == "model_format_outcome"
