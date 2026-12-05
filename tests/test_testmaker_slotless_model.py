"""Exercise TestMaker's native HTTP sender with endpoint-bound context evidence."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from _journal import journal_events
import kernel_context_capacity as capacity
import kernel_endpoint_size as endpoint_size
import kernel_provider_dialect as dialect
import pytest
from kernel_testmaker_chain import _sample
from kernel_wire_truth_gate import WireTruthBlocked
from probes import react_repair

from stateframe.endpoint import Endpoint
from stateframe.engine.kernel_journal_store import journal_paths

MODEL = "testmaker-fixture-model"
CONTEXT = 262_144
PUBLIC = {"clause": "Return only readable documents", "selector": "test_readable"}
ANSWER = {"obligations": []}


@pytest.fixture
def provider(monkeypatch):
    server_options = {"limit": 2 * CONTEXT, "local": False}
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, code, payload):
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self.reply(200, {"data": [{"id": MODEL, "context_length": server_options["limit"]}]})
            elif self.path == "/slots" and server_options["local"]:
                self.reply(200, [{"id": 9, "n_ctx": CONTEXT, "is_processing": False}])
            else:
                self.reply(404, {"error": {"code": "unknown_path"}})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize" and server_options["local"]:
                self.reply(200, {"tokens": [1]})
                return
            has_credential = self.headers.get("Authorization", "").strip() not in {"", "Bearer"}
            posts.append((self.path, has_credential, body))
            if not server_options["local"] and (
                body.get("model") != MODEL or {"tools", "id_slot", "cache_prompt"} & body.keys()
            ):
                self.reply(400, {"error": {"code": "invalid_slotless_body"}})
                return
            self.reply(200, {"model": MODEL, "choices": [{
                "message": {"role": "assistant", "content": json.dumps(ANSWER)}, "finish_reason": "stop",
            }], "usage": {"prompt_tokens": 1500, "completion_tokens": 8}})

    monkeypatch.setenv(endpoint_size.CONTEXT_ENV, str(CONTEXT))
    monkeypatch.setenv("REACT_REASONING_EFFORT", "low")
    monkeypatch.setenv("REACT_SIDE_CALL_REASONING_EFFORT", "none")
    monkeypatch.delenv("REACT_SLOT_ID", raising=False)
    monkeypatch.delenv("STATEFRAME_PROMPT_CACHE", raising=False)
    monkeypatch.delenv("STATEFRAME_PROMPT_CACHE_UNPINNED", raising=False)
    monkeypatch.setenv("STATEFRAME_WIRE_TRUTH_GATE", "on")
    monkeypatch.delenv(dialect.PROVIDER_OVERRIDE_ENV, raising=False)
    monkeypatch.setattr(endpoint_size, "ENDPOINT_SIZE", endpoint_size.resolve_endpoint_size())
    monkeypatch.setattr(capacity, "_cache", {})
    monkeypatch.setattr(capacity, "_model_context", None)
    monkeypatch.setattr(dialect, "RUN_CAPABILITY_CACHE", {})
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield Endpoint(f"http://127.0.0.1:{server.server_port}/v1", MODEL), posts, server_options
        finally:
            server.shutdown()
            worker.join(timeout=2)


def _install_context(endpoint):
    listing = endpoint.probe()
    assert listing["model_found"] is True
    context = listing["provider_context"]
    capacity.install_model_context(endpoint.chat_url, endpoint.model, {
        **context, "effective": min(CONTEXT, context["value"]),
        "operator_sizing": {endpoint_size.CONTEXT_ENV: CONTEXT},
    })


def _invoke(tmp_path, api, monkeypatch, model=MODEL, *, body_fields=None):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(react_repair, "_testmaker_audit_root", tmp_path / "witness-audit")
    monkeypatch.setattr(react_repair, "MODEL", model)
    measurement = SimpleNamespace(
        journal=SimpleNamespace(path=tmp_path / "main" / "events.jsonl", task_id="public-contract", manifest={}),
        owner=SimpleNamespace(current_step=10), snapshot_id="original-public-snapshot",
    )
    # The host probes capabilities before spawning the child and installs these facts there.
    dialect.capabilities_for(api, "")
    # The native solver Measure has no separate model attribute.
    call = react_repair._testmaker_provider(measurement, workspace, api, "")

    def sample_provider(body):
        return call(body | (body_fields or {}))

    return _sample(sample_provider, "obligations", "Classify public behavior.", PUBLIC, {
        "type": "object", "properties": {"obligations": {"type": "array"}},
        "required": ["obligations"], "additionalProperties": False,
    }, seed=8001, max_tokens=16_000)


def _context_rows(tmp_path, kind):
    journal, = journal_paths(tmp_path / "witness-audit")
    return [row for row in journal_events(journal) if row["kind"] == kind]


@pytest.mark.parametrize("routing_schema", ("1", "2"))
def test_slotless_testmaker_uses_the_selected_model_and_public_data(tmp_path, monkeypatch, provider, routing_schema):
    endpoint, posts, _options = provider
    monkeypatch.setenv("STATEFRAME_ROUTING_SCHEMA", routing_schema)
    monkeypatch.setenv("STATEFRAME_REQUEST_BUDGET", "on")
    _install_context(endpoint)

    assert _invoke(tmp_path, endpoint.chat_url, monkeypatch) == ANSWER

    (path, has_credential, body), = posts
    assert path == "/v1/chat/completions"
    assert has_credential is False
    assert body["model"] == MODEL
    assert json.loads(body["messages"][-1]["content"]) == PUBLIC
    assert body["response_format"]["type"] == "json_schema"
    assert {"tools", "id_slot", "cache_prompt"}.isdisjoint(body)
    assert body["reasoning_effort"] == "low"
    assert {row["source"] for row in _context_rows(tmp_path, "context_verified")} == {"provider_models"}
    assert {row["verdict"] for row in _context_rows(tmp_path, "wire_truth_checked")} == {"PASS"}
    budget, = _context_rows(tmp_path, "request_budget_final_wire")
    assert budget["status"] == "READY" and budget["tools"] is False


@pytest.mark.parametrize("mismatch", ("model", "endpoint", "limit"))
def test_slotless_testmaker_refuses_unproven_context(tmp_path, monkeypatch, provider, mismatch):
    endpoint, posts, options = provider
    if mismatch == "limit":
        options["limit"] = CONTEXT // 2
    _install_context(endpoint)
    api = endpoint.chat_url if mismatch != "endpoint" else endpoint.base_url + "/unverified/chat/completions"
    model = MODEL if mismatch != "model" else "unlisted-testmaker-model"
    exceeded = mismatch == "limit"

    with pytest.raises(capacity.ContextCapacityError, match="provider context limit" if exceeded else "live server slot"):
        _invoke(tmp_path, api, monkeypatch, model)

    assert posts == []
    assert {row["source"] for row in _context_rows(tmp_path, "context_verified")} == {
        "provider_models" if exceeded else "none",
    }
    failure, = _context_rows(tmp_path, "context_capacity_refused")
    assert failure["reason"] == ("context_setting_provider_limit_exceeded" if exceeded else
                                 "context_setting_slot_mismatch")
    assert failure["dispatch"] is False


@pytest.mark.parametrize("tool_surface", (
    {"tools": []},
    {"functions": [{"name": "unexpected_tool", "parameters": {"type": "object"}}]},
))
def test_strict_testmaker_refuses_an_unexpected_tool_surface(tmp_path, monkeypatch, provider, tool_surface):
    endpoint, posts, _options = provider
    monkeypatch.setenv("STATEFRAME_REQUEST_BUDGET", "on")
    _install_context(endpoint)

    with pytest.raises(WireTruthBlocked) as stopped:
        _invoke(tmp_path, endpoint.chat_url, monkeypatch, body_fields=tool_surface)

    assert stopped.value.failed == ("wire_testmaker_tool_surface_present",)
    assert posts == []


def test_local_testmaker_keeps_the_native_slot_and_existing_shape(tmp_path, monkeypatch, provider):
    endpoint, posts, options = provider
    options["local"] = True
    monkeypatch.setenv("REACT_SLOT_ID", "9")
    monkeypatch.setenv("STATEFRAME_PROMPT_CACHE", "on")
    monkeypatch.setenv("STATEFRAME_WIRE_TRUTH_GATE", "off")

    assert _invoke(tmp_path, endpoint.chat_url, monkeypatch) == ANSWER

    (path, has_credential, body), = posts
    assert path == "/v1/chat/completions"
    assert has_credential is False
    assert body["id_slot"] == 9 and body["cache_prompt"] is True
    assert {"model", "tools"}.isdisjoint(body)
    assert {row["source"] for row in _context_rows(tmp_path, "context_verified")} == {"slot"}
