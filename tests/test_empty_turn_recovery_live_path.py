"""Exercise empty-turn recovery through the provider-facing worker loop."""
from __future__ import annotations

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


REASONING = "I should start by turning this plan into the first concrete edit. " * 900
FACTS = {
    "stop": (
        "your last turn planned without acting; make the first edit for the "
        "next 2-3 requirements now, with tool calls."
    ),
    "length": (
        "your last turn hit the output limit while planning; make the first edit "
        "for the next 2-3 requirements now, with tool calls."
    ),
}


def _response(number: int, *, finish_reason: str, content: str = "",
              reasoning: str = "", completion_tokens: int = 12,
              tool: tuple[str, dict[str, object]] | None = None) -> dict[str, object]:
    message: dict[str, object] = {
        "role": "assistant", "content": content, "reasoning_content": reasoning,
    }
    if tool is not None:
        name, arguments = tool
        message["tool_calls"] = [{
            "id": f"call-{number}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]
    return {
        "id": f"chatcmpl-{number}", "object": "chat.completion", "model": "scripted",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
        "usage": {"prompt_tokens": 50, "completion_tokens": completion_tokens,
                  "total_tokens": 50 + completion_tokens},
    }


def _run_live_case(tmp_path: Path, monkeypatch, *, kind: str) -> tuple[Path, list[bytes]]:
    examples = Path(__file__).resolve().parents[1] / "examples"
    repo = tmp_path / "repo"
    shutil.copytree(examples / "discount_bug", repo)
    run = tmp_path / "run"
    script = Script({"model": "scripted", "steps": [
        {"tool": "read", "arguments": {"path": "shop/pricing.py"}},
    ]})
    sent: list[bytes] = []
    base_handler = make_handler(script)

    class Provider(base_handler):
        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                return super().do_POST()
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.headers.get("Content-Encoding") == "gzip":
                import gzip
                raw = gzip.decompress(raw)
            sent.append(raw)
            body = json.loads(raw)
            number = len(sent)
            if number == 1:
                script.requests.append(body)
                offered = [tool.get("function", {}).get("name")
                           for tool in body.get("tools", ())
                           if isinstance(tool, dict)]
                step = script.next_call(offered)
                result = _response(number, finish_reason="tool_calls", tool=(
                    step["tool"], step.get("arguments") or {}))
            elif number == 2 and kind == "short":
                result = _response(number, finish_reason="stop", content="I will start with a plan.")
            elif number == 2 and kind == "stop":
                result = _response(number, finish_reason="stop", reasoning=REASONING,
                                   completion_tokens=38_514)
            elif number == 2:
                result = _response(number, finish_reason="length", reasoning="partial plan",
                                   completion_tokens=120)
            else:
                result = _response(number, finish_reason="tool_calls",
                                   tool=("done", {"summary": "Scripted turn-loop check."}))
            self._send(200, result)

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
        assert not thread.is_alive(), "scripted live-path provider did not shut down"
    script.assert_consumed()
    assert (run / "summary.json").is_file()
    return run, sent


@pytest.mark.host_sandbox
@pytest.mark.parametrize("kind", ["stop", "length"])
def test_large_empty_turn_recovery_reaches_next_live_request(tmp_path, monkeypatch, kind):
    from kernel_length_cutoff import MAX_WORKING_NOTE_BYTES, WORKING_NOTE_HEADER

    run, sent = _run_live_case(tmp_path, monkeypatch, kind=kind)
    assert len(sent) >= 3
    assert sent[1] != sent[2]
    next_request = json.loads(sent[2])
    messages = next_request["messages"]
    assert any(str(message.get("content") or "").startswith(FACTS[kind])
               for message in messages)
    notes = [message for message in messages
             if str(message.get("content") or "").startswith(WORKING_NOTE_HEADER)]
    assert len(notes) == 1
    assert len(notes[0]["content"].encode("utf-8")) <= MAX_WORKING_NOTE_BYTES
    assert notes[0]["content"].endswith(REASONING[-250:] if kind == "stop" else "partial plan")

    events = measurement_events(run)
    recoveries = [event for event in events if event.get("kind") == "empty_turn_recovery"]
    assert len(recoveries) == 1
    assert recoveries[0]["finish_reason"] == kind
    assert recoveries[0]["completion_tokens"] == (38_514 if kind == "stop" else 120)
    assert recoveries[0]["notes_bytes"] > 0


@pytest.mark.host_sandbox
def test_short_no_tool_reply_does_not_trigger_empty_turn_recovery(tmp_path, monkeypatch):
    from kernel_length_cutoff import WORKING_NOTE_HEADER

    run, sent = _run_live_case(tmp_path, monkeypatch, kind="short")
    assert len(sent) >= 3
    next_request = json.loads(sent[2])
    messages = next_request["messages"]
    assert not any(str(message.get("content") or "").startswith(tuple(FACTS.values()))
                   for message in messages)
    assert not any(str(message.get("content") or "").startswith(WORKING_NOTE_HEADER)
                   for message in messages)
    assert not any(event.get("kind") == "empty_turn_recovery"
                   for event in measurement_events(run))
