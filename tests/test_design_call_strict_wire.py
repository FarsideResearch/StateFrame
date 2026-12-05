"""Validate the actual design-call transport on a strict, slotless endpoint."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import kernel_design_call as design_call
import pytest
from kernel_measurement import AuditJournal

from stateframe.engine.probes import react_repair

MODEL = "configured-design-model"
NOTE = "Clause 1: Keep the publicly specified output intact."


@pytest.mark.parametrize("mode", ("accept", "wrong_model", "workspace_reply"))
def test_design_call_strict_transport(tmp_path, monkeypatch, mode):
    posts = []
    statuses = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, status, value):
            payload = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/v1/models":
                self.reply(200, {"data": [{"id": MODEL, "context_length": 262_144}]})
            else:
                self.reply(404, {"error": {"message": "Unsupported probing endpoint"}})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            posts.append(body)
            if (self.path != "/v1/chat/completions" or body.get("model") != MODEL
                    or body.get("tools") != []
                    or {"functions", "tool_choice", "cache_prompt", "id_slot"} & body.keys()):
                statuses.append(400)
                self.reply(400, {"error": {"message": "Invalid strict design body"}})
                return
            message = {"role": "assistant", "content": NOTE}
            if mode == "workspace_reply":
                message["tool_calls"] = [{
                    "id": "forbidden", "type": "function",
                    "function": {"name": "str_replace", "arguments": "{}"},
                }]
            statuses.append(200)
            self.reply(200, {"model": MODEL, "choices": [{"message": message, "finish_reason": "stop"}]})

    selected_model = "unlisted-design-model" if mode == "wrong_model" else MODEL
    monkeypatch.setattr(react_repair, "MODEL", selected_model)
    monkeypatch.setenv(design_call.SWITCH, "on")
    monkeypatch.setenv("STATEFRAME_WIRE_TRUTH_GATE", "on")
    monkeypatch.setenv("STATEFRAME_REQUEST_BUDGET", "on")
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "state-home"))
    monkeypatch.delenv("REACT_SLOT_ID", raising=False)
    original = {"role": "user", "content": "Task: Hold the public contract."}
    messages = [dict(original)]
    baseline = [dict(original)]

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        server_thread = Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            journal = AuditJournal(tmp_path / "audit", "design-role", {"model": selected_model})
            measurement = SimpleNamespace(journal=journal, owner=None, snapshot_id="snapshot")
            result = react_repair._run_design_call({}, tmp_path, "Hold the public contract.",
                                                   messages, baseline, measurement, endpoint, "")
        finally:
            server.shutdown()
            server_thread.join(timeout=2)

    request, = posts
    assert request["model"] == selected_model
    assert request["tools"] == []
    assert {"functions", "tool_choice", "cache_prompt", "id_slot"}.isdisjoint(request)
    if mode == "accept":
        assert result == NOTE and statuses == [200]
        assert messages == baseline and NOTE in messages[0]["content"]
    else:
        assert result is None
        assert messages == baseline == [original]
        assert statuses == ([400] if mode == "wrong_model" else [200])
