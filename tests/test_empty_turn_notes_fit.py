"""FRAMEFIT5 recovery notes yield capacity to current source and the host fact."""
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


REASONING = "Plan the first edit, then verify the visible requirements. " * 1200
FACT = (
    "your last turn planned without acting; make the first edit for the "
    "next 2-3 requirements now, with tool calls."
)


def _response(number: int, *, finish_reason: str, content: str = "",
              reasoning: str = "", completion_tokens: int = 16,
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


def _run_case(tmp_path: Path, monkeypatch, *, near_ceiling: bool):
    examples = Path(__file__).resolve().parents[1] / "examples"
    repo = tmp_path / "repo"
    shutil.copytree(examples / "discount_bug", repo)
    run = tmp_path / "run"
    script = Script({
        "model": "scripted",
        "tokenize": {"mode": "ok"},
        "steps": [{"tool": "read", "arguments": {"path": "shop/pricing.py"}}],
    })
    profile = tmp_path / "profile.json"
    profile_source = Path(__file__).resolve().parents[1] / "src/stateframe/profiles/r2hc3.json"
    profile_document = json.loads(profile_source.read_text(encoding="utf-8"))
    switches = profile_document["switches"]
    switches["STATEFRAME_CHECKPOINT"] = "off"
    switches["STATEFRAME_CACHE_LAYOUT"] = "off"
    switches["STATEFRAME_FINAL_CACHE_LAYOUT"] = "off"
    if near_ceiling:
        switches["STATEFRAME_TARGET"] = "15000"
        switches["STATEFRAME_CEILING"] = "18000"
    else:
        switches.pop("STATEFRAME_PROMPT_BUDGET", None)
    profile_document["name"] = "empty-turn-notes-fit-test"
    profile.write_text(json.dumps(profile_document))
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
            number = len(sent)
            if number == 1:
                script.requests.append(json.loads(raw))
                offered = [tool.get("function", {}).get("name")
                           for tool in json.loads(raw).get("tools", ())
                           if isinstance(tool, dict)]
                step = script.next_call(offered)
                result = _response(number, finish_reason="tool_calls", tool=(
                    step["tool"], step.get("arguments") or {}))
            elif number == 2:
                result = _response(number, finish_reason="stop", reasoning=REASONING,
                                   completion_tokens=25_700)
            else:
                result = _response(number, finish_reason="tool_calls", tool=(
                    "done", {"summary": "Recovery request was dispatched."}))
            self._send(200, result)

    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_PROVIDER", "llama.cpp")
    monkeypatch.setenv("STATEFRAME_CHECKPOINT", "off")
    monkeypatch.setenv("STATEFRAME_HERO_OUTPUT_TOKENS", "48000")
    monkeypatch.setenv("STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS", "16000")
    monkeypatch.setenv("REACT_TOOLCALL", "1")
    monkeypatch.setenv("REACT_NATIVE_TOOL_BATCHES", "1")
    monkeypatch.setenv("REACT_INITIAL_OUTPUT_TOKENS", "4000")
    monkeypatch.setenv("REACT_MAX_OUTPUT_TOKENS", "4000")
    monkeypatch.setenv("STATEFRAME_RESPONSE_TRUNCATION", "on")

    task = "Fix the pricing code so the tests pass."
    if near_ceiling:
        task += "\n\n" + ("Context note. " * 1200)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cli.main([
            "run", "--repo", str(repo), "--task", task,
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--profile", str(profile), "--run-dir", str(run), "--quiet", "--test-python", sys.executable,
            "--no-run-env", "--shell", "read-only", "--max-turns", "3", "--timeout", "240",
        ])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "scripted FRAMEFIT5 provider did not shut down"
    script.assert_consumed()
    assert (run / "summary.json").is_file()
    return run, sent


@pytest.mark.host_sandbox
@pytest.mark.parametrize("near_ceiling", [True, False], ids=["trim-notes", "keep-full-notes"])
def test_empty_turn_notes_fit_through_live_framefit_loop(tmp_path, monkeypatch, near_ceiling):
    from kernel_length_cutoff import MAX_WORKING_NOTE_BYTES, WORKING_NOTE_HEADER

    run, sent = _run_case(tmp_path, monkeypatch, near_ceiling=near_ceiling)
    assert len(sent) >= 3
    request = json.loads(sent[2])
    messages = request["messages"]
    assert any(str(message.get("content") or "").startswith(FACT) for message in messages)
    notes = [message for message in messages
             if str(message.get("content") or "").startswith(WORKING_NOTE_HEADER)]
    assert len(notes) == 1
    note_bytes = len(notes[0]["content"].encode("utf-8"))
    assert 0 < note_bytes <= MAX_WORKING_NOTE_BYTES
    assert any("shop/pricing.py" in str(message.get("content") or "")
               for message in messages)
    assert any("tests/test_pricing.py" in str(message.get("content") or "")
               for message in messages)

    events = measurement_events(run)
    recoveries = [event for event in events if event.get("kind") == "empty_turn_recovery"]
    assert len(recoveries) == 1
    recovery = recoveries[0]
    assert any(
        event.get("kind") == "request_submitted"
        and event.get("request_id") == recovery.get("fitted_request_id")
        for event in events
    )
    assert recovery["notes_bytes_kept"] == note_bytes
    assert recovery["notes_bytes_dropped"] == recovery["notes_bytes"] - note_bytes
    if near_ceiling:
        assert 0 < recovery["notes_bytes_dropped"] < recovery["notes_bytes"]
    else:
        assert recovery["notes_bytes_dropped"] == 0
    assert not any(event.get("kind") == "turn_contract_rebuilt" for event in events)
    assert not any(
        event.get("error_type") == "FrameFit5Error"
        or "FrameFit5Error" in str(event.get("error") or "")
        for event in events
    )
