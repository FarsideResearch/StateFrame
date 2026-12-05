"""Tokenizer-less capacity uses observations from the actual provider wire."""
from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import kernel_checkpoint as checkpoint
import kernel_context_capacity as context_capacity
import kernel_measurement as measurement
import kernel_prompt_accounting as accounting
import kernel_request_diet as diet
import kernel_working_set_live as live
import pytest
from kernel_working_set_prepare import Blocked, PreparedCandidate, prepare_candidate
from test_working_set_capacity_retry import retry_case, transport
from test_working_set_render import snapshot

from stateframe import _child, runner
from stateframe.endpoint import Endpoint


def request(body_text="ordinary words " * 6100):
    return {"model": "selected", "max_tokens": 24_000, "messages": [
        {"role": "system", "content": body_text},
        {"role": "user", "content": "Task: examine the supplied material"},
    ]}


def provider_usage(tokens):
    return accounting.normalize_provider_usage({"usage": {
        "prompt_tokens": tokens,
        "prompt_tokens_details": {"cached_tokens": 19},
    }})


def observe(meter, size, tokens, journal=None):
    return meter.observe_provider_usage(size, provider_usage(tokens), journal=journal)


def test_provider_calibration_is_bounded_and_uses_prompt_total():
    meter = diet.RequestTokenMeter(disabled=True)
    assert meter._fallback_ratio() == (diet.INITIAL_BYTES_PER_TOKEN, 0)
    rows = []
    journal = SimpleNamespace(emit=lambda kind, **fields: rows.append((kind, fields)))

    observe(meter, 5000, 1000, journal)
    assert meter._fallback_ratio() == pytest.approx((4.5, 0.1))
    observe(meter, 50_000, 1000, journal)
    assert meter._fallback_ratio() == pytest.approx((4.5, 0.1))
    observe(meter, 1000, 1000, journal)
    assert meter._fallback_ratio() == pytest.approx((0.9, 0.1))
    for _ in range(20):
        observe(meter, 5000, 1000, journal)
    assert meter._fallback_ratio() == pytest.approx((4.5, 0.1))
    assert len(meter._provider_usage_samples) == 16
    observe(meter, 5000, True, journal)
    observe(meter, 5000, 0, journal)
    assert len(meter._provider_usage_samples) == 16
    assert rows == [
        ("token_calibration_updated", {"ratio": 4.5, "n": 1, "source": "provider_usage"}),
        ("token_calibration_updated", {"ratio": 0.9, "n": 3, "source": "provider_usage"}),
        ("token_calibration_updated", {"ratio": 4.5, "n": 5, "source": "provider_usage"}),
    ]


def test_live_allocator_admits_only_within_calibrated_capacity():
    body = request()
    meter = diet.RequestTokenMeter(disabled=True)
    cold_bytes, _, prompt_limit = live.working_set_limits(body, meter)
    assert isinstance(prepare_candidate(
        snapshot(body=body, cap=cold_bytes, prompt_limit=prompt_limit),
        measure=live.live_measure(meter)), Blocked)

    observe(meter, 70_000, 20_000)
    byte_cap, _, calibrated_prompt = live.working_set_limits(body, meter)
    assert prompt_limit == calibrated_prompt
    assert cold_bytes < len(diet.plain_wire(body)) < byte_cap
    assert isinstance(prepare_candidate(
        snapshot(body=body, cap=byte_cap, prompt_limit=prompt_limit),
        measure=live.live_measure(meter)), PreparedCandidate)
    oversized = request("ordinary words " * 8500)
    assert isinstance(prepare_candidate(
        snapshot(body=oversized, cap=byte_cap, prompt_limit=prompt_limit),
        measure=live.live_measure(meter)), Blocked)
    dense = request("1" * 90_000)
    assert len(diet.plain_wire(dense)) < byte_cap
    assert isinstance(prepare_candidate(
        snapshot(body=dense, cap=byte_cap, prompt_limit=prompt_limit),
        measure=live.live_measure(meter)), Blocked)


def test_provider_response_calibrates_the_transport_wire(tmp_path, monkeypatch):
    send = measurement._request_bytes_for_capture
    runtime, capture, full, _, _, _ = retry_case(tmp_path, monkeypatch)
    meter = diet.RequestTokenMeter(disabled=True)
    runtime._request_token_meter = meter
    tokens = max(1, len(full.wire) // 4)
    response = {"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": tokens, "estimated_cost": 0.001}}
    monkeypatch.setattr(measurement, "_request_bytes_for_capture", send)
    monkeypatch.setattr("kernel_bounded_http.request_bytes", lambda *_a, **_k: json.dumps(response).encode())
    monkeypatch.setattr(_child, "emit", lambda *_a, **_k: None)
    monkeypatch.setattr(_child, "HOST_STATE", {})
    normalize = accounting.normalize_provider_usage
    normalizations = []

    def normalized(reply):
        normalizations.append(reply)
        return normalize(reply)

    monkeypatch.setattr(accounting, "normalize_provider_usage", normalized)
    _child.install_wire_recorder(tmp_path, "http://127.0.0.1:1/v1/chat/completions")

    transport(capture, full, provider_dialect="openai-strict")

    assert normalizations == [response]
    send_record = json.loads((tmp_path / "sends.jsonl").read_text())
    assert send_record["prompt_tokens"] == tokens
    assert send_record["provider_cost"] == 0.001
    assert meter._provider_usage_samples == ((len(full.wire), tokens),)
    rows = [json.loads(line) for line in runtime.journal.path.read_text().splitlines()]
    update, = [row for row in rows if row["kind"] == "token_calibration_updated"]
    assert update["source"] == "provider_usage"
    assert update["ratio"] == pytest.approx(len(full.wire) / tokens * 0.9)


def test_legacy_timing_response_does_not_calibrate_provider_usage(tmp_path, monkeypatch):
    runtime, capture, full, _, _, _ = retry_case(tmp_path, monkeypatch)
    meter = diet.RequestTokenMeter(disabled=True)
    runtime._request_token_meter = meter
    monkeypatch.setattr("kernel_measurement._request_bytes_for_capture", lambda *_a, **_k:
                        json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                    "usage": {"prompt_tokens": 100},
                                    "timings": {"prompt_n": 80, "cache_n": 20}}).encode())

    transport(capture, full, provider_dialect="openai-strict")

    assert meter._provider_usage_samples == ()


def test_transport_retry_uses_the_answering_attempt_usage(tmp_path, monkeypatch):
    send = measurement._request_bytes_for_capture
    runtime, capture, full, _, _, _ = retry_case(tmp_path, monkeypatch)
    meter = diet.RequestTokenMeter(disabled=True)
    runtime._request_token_meter = meter
    tokens = iter((1000, 1200))

    def reply(*_args, **_kwargs):
        return json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": next(tokens)},
        }).encode()

    def emit(kind, **fields):
        if kind == "send" and fields["send"] == 1:
            raise ConnectionResetError("the first reply lost its progress channel")

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", send)
    monkeypatch.setattr("kernel_bounded_http.request_bytes", reply)
    monkeypatch.setattr(_child, "emit", emit)
    monkeypatch.setattr(_child, "HOST_STATE", {})
    _child.install_wire_recorder(tmp_path, "http://127.0.0.1:1/v1/chat/completions")

    transport(capture, full, provider_dialect="openai-strict")

    sends = [json.loads(line) for line in (tmp_path / "sends.jsonl").read_text().splitlines()]
    assert [row["prompt_tokens"] for row in sends] == [1000, 1200]
    assert meter._provider_usage_samples == ((len(full.wire), 1200),)


def test_schema_measurement_uses_the_same_provider_calibration():
    from kernel_agent_schemas import _measure_schemas, schema

    meter = diet.RequestTokenMeter(disabled=True, template_overhead_tokens=0)
    tools = [schema("lookup", "Search records and return matching rows. " * 50, {}, [])]
    cold = _measure_schemas(tools, [], meter.measure, configured=False, overlap=None)
    observe(meter, 6000, 1000)
    calibrated = _measure_schemas(tools, [], meter.measure, configured=False, overlap=None)
    wire = diet.plain_wire({"messages": [], "tools": tools})
    live_count = live.live_measure(meter)(wire)
    assert calibrated["lookup"]["tokens"] < cold["lookup"]["tokens"]
    assert live_count.prompt_tokens == calibrated["lookup"]["tokens"]


def test_provider_calibration_survives_namespace_changes_within_the_same_model():
    meter = diet.RequestTokenMeter(disabled=True)
    body = request()
    meter.measure(body)
    meter.observe_provider_usage(5000, provider_usage(1000), body=body)

    # System/tool floor probes can omit envelope fields and tokenizer arguments.
    meter.measure({"messages": [], "tools": []})
    meter.measure({**body, "chat_template_kwargs": {"an_option": True}})
    assert meter._fallback_ratio() == pytest.approx((4.5, 0.1))

    other = {**body, "model": "different"}
    assert diet.provider_bytes_per_token(meter, other) is None
    meter.measure(other)
    assert meter._fallback_ratio() == (diet.INITIAL_BYTES_PER_TOKEN, 0)
    assert diet.provider_bytes_per_token(meter, body) == pytest.approx(4.5)
    meter.bind_tokenizer_auth(None, "http://127.0.0.1:1/v1/chat/completions")
    assert diet.provider_bytes_per_token(meter, body) is None


def test_calibration_survives_engine_checkpoint():
    meter = diet.RequestTokenMeter(disabled=True, template_overhead_tokens=0)
    body = request()
    meter.measure(body)
    meter.observe_provider_usage(5000, provider_usage(1000), body=body)
    saved = io.BytesIO()
    checkpoint._Pickler(saved, {
        "framecells": {}, "framefuncs": {}, "hostfns": {}, "participants": {},
    }, protocol=5).dump(meter)
    restored = checkpoint._Unpickler(
        io.BytesIO(saved.getvalue()), {"framecells": {}, "framefuncs": {}}).load()
    assert restored._provider_usage_samples == ((5000, 1000),)
    assert restored.measure(body) == meter.measure(body)
    restored.observe_provider_usage(2000, provider_usage(1000), body=body)
    assert restored._provider_usage_samples == ((5000, 1000), (2000, 1000))
    assert restored._fallback_ratio() == pytest.approx((1.8, 0.1))


@pytest.mark.parametrize(("entry", "value", "status"), [
    ({"metadata": {"context_length": 1_048_576}}, 1_048_576, "reported"),
    ({"max_model_len": 32_768.0}, 32_768, "reported"),
    ({"metadata": {"context_window": 24_000}}, 24_000, "reported"),
    ({}, None, "missing"),
    ({"metadata": {"context_length": True}, "max_model_len": "32768",
      "context_window": 42.5}, None, "malformed"),
])
def test_models_probe_uses_only_selected_model(monkeypatch, entry, value, status):
    def get_json(_endpoint, path):
        assert path == "/models"
        return {"data": [
            {"id": "different", "metadata": {"context_length": 8192}},
            {"id": "selected", **entry},
        ]}

    monkeypatch.setattr(Endpoint, "get_json", get_json)
    probe = Endpoint("http://127.0.0.1:1/v1", "selected").probe()
    assert probe["provider_context"] == {"value": value, "source": "models", "status": status}


def test_models_context_discovery_falls_back_on_missing_route(monkeypatch):
    def get_json(_endpoint, path):
        raise HTTPError(path, 404, "missing", {}, None)

    monkeypatch.setattr(Endpoint, "get_json", get_json)
    probe = Endpoint("http://127.0.0.1:1/v1", "selected").probe()
    assert probe["provider_context"] == {"value": None, "source": "models", "status": "http_404"}


def test_primary_models_http_error_leaves_context_unchanged(monkeypatch, tmp_path):
    def get_json(_endpoint, path):
        raise HTTPError(path, 503, "busy", {}, None)

    monkeypatch.setattr(Endpoint, "get_json", get_json)
    endpoint = Endpoint("http://127.0.0.1:1/v1", "selected")
    options = runner.RunOptions(tmp_path, "inspect", endpoint)
    probe, error = runner._primary_model_probe(options, endpoint)
    runner._apply_model_context(options, probe, error)
    assert options._context_env == {}
    assert options._provider_context == {"value": None, "source": "models", "status": "http_503"}


def test_model_context_clamps_startup_sizing_and_binds_only_selected_route(monkeypatch, tmp_path):
    endpoint = Endpoint("http://127.0.0.1:1/v1", "selected")
    options = runner.RunOptions(tmp_path, "inspect", endpoint)
    original = {runner.CONTEXT_TOKENS_ENV: "65536", runner.PROMPT_BUDGET_ENV: "30000"}
    options._context_env = original
    monkeypatch.setattr(runner, "_configured_profile", lambda _options: {})
    monkeypatch.delenv(runner.FRAME_CEILING_ENV, raising=False)
    runner._apply_model_context(options, {"provider_context": {
        "value": 32_768, "source": "models", "status": "reported",
    }})
    assert options._context_tokens == 32_768
    assert options._prompt_budget == 16_672
    assert options._context_env[runner.PROMPT_BUDGET_ENV] == "16672"
    assert options._provider_context["operator_sizing"] == original
    monkeypatch.setattr(context_capacity, "_model_context", None)
    context_capacity.install_model_context(endpoint.chat_url, endpoint.model, options._provider_context)
    assert context_capacity.provider_model_context(endpoint.chat_url, endpoint.model)["effective"] == 32_768
    assert context_capacity.provider_model_context(endpoint.chat_url, "different") is None
    assert context_capacity.provider_model_context("http://127.0.0.1:1/other/chat/completions", endpoint.model) is None


def test_resume_cannot_rebind_model_capacity_to_an_unverified_endpoint():
    saved = {"source": "models", "status": "reported", "value": 1_048_576,
             "effective": 131_072, "operator_sizing": {runner.CONTEXT_TOKENS_ENV: "131072"}}

    with pytest.raises(runner.RunError, match="cannot verify the recorded context window"):
        runner._resume_model_context(saved, {}, changed=True)
    assert runner._resume_model_context(saved, {}, changed=False) == saved
    live_slot = runner._resume_model_context(saved, {}, changed=True, slot_authority=True)
    assert live_slot["value"] is None
    assert live_slot["operator_sizing"] == saved["operator_sizing"]


@pytest.mark.parametrize("limit", [65_536, 262_144])
def test_resume_verifies_fresh_capacity_without_resizing_the_replay(limit):
    saved = {"source": "models", "status": "reported", "value": 1_048_576,
             "effective": 131_072, "operator_sizing": {}}
    probe = {"provider_context": {"source": "models", "status": "reported", "value": limit}}

    if limit < saved["effective"]:
        with pytest.raises(runner.RunError, match="cannot resume with the recorded context window"):
            runner._resume_model_context(saved, probe, changed=True)
    else:
        record = runner._resume_model_context(saved, probe, changed=True)
        assert record["value"] == limit
        assert record["effective"] == saved["effective"]


@pytest.mark.parametrize(("configured", "ceiling", "advertised", "expected"), [
    (65_536, 131_072, 1_048_576, 65_536),
    (65_536, 131_072, 32_768, 32_768),
    (None, 131_072, 1_048_576, 131_072),
    (None, 131_072, 32_768, 32_768),
    (65_536, 32_768, 1_048_576, 65_536),
])
def test_provider_context_respects_operator_and_discovery_ceiling(configured, ceiling, advertised, expected):
    assert runner._effective_provider_context(advertised, configured, ceiling) == expected


def test_tokenizer_and_local_allocator_wire_parity():
    fixture = Path(__file__).parent / "fixtures" / "allocator_parity_8cdbb401.json"
    captures = json.loads(fixture.read_text(encoding="utf-8"))["cases"]

    for case, tokenizer in (("tokenizer", lambda _text: [0] * 25), ("local_allocator", None)):
        expected = captures[case]
        meter = diet.RequestTokenMeter(tokenizer=tokenizer, disabled=tokenizer is None)
        body = request("ordinary words " * 8)
        assert meter.measure(body) == tuple(expected["measurement"]), case
        if tokenizer is not None:
            observe(meter, 9000, 10)
            assert not meter._provider_usage_samples
        else:
            meter.observe_response(9000, 3000, 0)
            meter.observe_response(10_000, 3000, 0)
        byte_cap, _, token_cap = live.working_set_limits(body, meter)
        candidate = replace(snapshot(body=body, cap=byte_cap), prompt_limit=token_cap)
        prepared = prepare_candidate(candidate, measure=live.live_measure(meter))
        assert isinstance(prepared, PreparedCandidate), case
        fitted = json.loads(prepared.rendered.wire)
        diet.apply_diet(fitted, stage="FREE", max_request_bytes=byte_cap,
                        token_budget=token_cap, token_meter=meter)
        assert diet.plain_wire(fitted) == expected["wire"].encode("ascii"), case
