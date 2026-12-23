"""HERO keeps whole required inputs when a smaller completion reserve fits."""
from __future__ import annotations

import copy
import json
import time
from types import SimpleNamespace

import pytest

from test_hero_fail_open import MIGRATION, _request, replay as hero_replay
from _separate_runs import separate_runs  # noqa: F401


def _hero_size(monkeypatch):
    import kernel_endpoint_size
    import kernel_request_budget

    size = kernel_endpoint_size.resolve_endpoint_size({
        "STATEFRAME_CONTEXT_TOKENS": "65536",
        "STATEFRAME_HERO_OUTPUT_TOKENS": "48000",
        "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS": "36000",
        "STATEFRAME_HERO_MIN_OUTPUT_TOKENS": "16000",
    })
    monkeypatch.setattr(kernel_endpoint_size, "ENDPOINT_SIZE", size)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_SIZE", size)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_CONTEXT_TOKENS", size.context_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_PROMPT_TOKEN_BUDGET", size.prompt_budget)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_THINKING_BUDGET_TOKENS", size.thinking_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_SAFETY_HEADROOM_TOKENS", size.safety_tokens)
    return size


def _measure_tokens(monkeypatch, tokens):
    from kernel_working_set_prepare import Measurement

    def measure(wire):
        body = json.loads(wire)
        prompt = tokens
        if all(row.get("role") in {"system", "developer"}
               for row in body.get("messages", ())):
            prompt = min(tokens, 1_000)
        return Measurement(prompt, prompt, "tokenize")

    monkeypatch.setattr(
        "kernel_working_set_live.live_measure",
        lambda _meter: measure,
    )


def _required_files(runtime):
    product = "migration/store.py"
    visible_test = "tests/visible/test_migration.py"
    for path, content in ((product, "class Store:\n    pass\n"),
                          (visible_test, "def test_migration_shape():\n    assert True\n")):
        target = runtime.owner.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    runtime.owner.task_row = {"files": [product]}
    runtime.owner.f2p_ids = [visible_test]


def test_required_product_and_test_set_uses_reduced_output_reserve(
        hero_replay, monkeypatch):
    from kernel_working_set_live import prepare_live

    size = _hero_size(monkeypatch)
    _prepare, runtime, capture, events = hero_replay
    _required_files(runtime)
    events.clear()
    _measure_tokens(monkeypatch, 33_603)
    body = _request(MIGRATION, 19, output=48_000)

    fitted, prepared = prepare_live(
        capture, runtime, body, dialect="llama.cpp", reasoning_mode="on",
    )

    assert fitted["max_tokens"] == 48_000
    assert prepared.measurement.prompt_tokens == 33_603
    assert prepared.rendered.certificate.snapshot.prompt_limit == (
        size.context_tokens - 16_000 - size.safety_tokens)
    event, = [fields for kind, fields in events if kind == "output_reserve_reduced"]
    assert event["prompt_tokens"] == 33_603
    assert event["prompt_limit"] == size.context_tokens - 16_000 - size.safety_tokens
    capacity, = [fields for kind, fields in events if kind == "working_set_capacity"]
    assert capacity["prompt_tokens"] == 33_603
    assert capacity["prompt_limit"] == event["prompt_limit"]


def test_required_set_beyond_reduced_reserve_stops_with_token_proof(
        hero_replay, monkeypatch):
    from kernel_working_set_live import prepare_live
    from kernel_working_set_stop import WorkingSetSuspended

    size = _hero_size(monkeypatch)
    _prepare, runtime, capture, _events = hero_replay
    _required_files(runtime)
    _measure_tokens(monkeypatch, 50_000)

    with pytest.raises(WorkingSetSuspended) as stopped:
        prepare_live(capture, runtime, _request(MIGRATION, 19, output=48_000),
                     dialect="llama.cpp", reasoning_mode="on")

    outcome = stopped.value.outcome()
    proof = outcome["suspension"]["proof"]
    assert outcome["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    assert proof["verified"] is True
    assert proof["measured_tokens"] == 50_000
    assert proof["token_cap"] == size.context_tokens - 16_000 - size.safety_tokens
    # The user reads the limit that is exceeded: prompt tokens, not the 16 MB byte limit.
    limit = proof["token_cap"]
    assert outcome["suspension"]["detail"].startswith(
        f"the smallest request needs 50,000 prompt tokens, limit {limit:,}. ")
    assert "bytes" not in outcome["suspension"]["detail"]


def test_minimum_output_reserve_is_resolved_and_defaults_to_16000():
    from kernel_endpoint_size import resolve_endpoint_size

    defaulted = resolve_endpoint_size({"STATEFRAME_HERO_OUTPUT_TOKENS": "48000"})
    configured = resolve_endpoint_size({
        "STATEFRAME_HERO_OUTPUT_TOKENS": "48000",
        "STATEFRAME_HERO_MIN_OUTPUT_TOKENS": "12000",
    })

    assert defaulted.minimum_output_tokens == 16_000
    assert configured.minimum_output_tokens == 12_000


def test_minimum_output_reserve_is_handed_to_the_engine(monkeypatch):
    from stateframe import runner

    monkeypatch.setattr(runner, "_ENGINE_SWITCHES", {})
    for name in (
        "STATEFRAME_CONTEXT_TOKENS", "STATEFRAME_PROMPT_BUDGET",
        "STATEFRAME_HERO_OUTPUT_TOKENS", "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS",
        "STATEFRAME_HERO_MIN_OUTPUT_TOKENS", "STATEFRAME_HERO_SOURCE_EVIDENCE",
        "STATEFRAME_WORKING_SET_ALLOCATOR", "STATEFRAME_SOURCE_WORKING_SET",
        "STATEFRAME_DELIVER_REQUESTED_BYTES", "STATEFRAME_AGENT_LOOP", "STATEFRAME_LEAN",
    ):
        monkeypatch.delenv(name, raising=False)
    profile = {
        "STATEFRAME_WORKING_SET_ALLOCATOR": "on",
        "STATEFRAME_SOURCE_WORKING_SET": "on",
        "STATEFRAME_DELIVER_REQUESTED_BYTES": "on",
        "STATEFRAME_HERO_SOURCE_EVIDENCE": "on",
        "STATEFRAME_AGENT_LOOP": "full",
        "STATEFRAME_LEAN": "off",
    }
    _context, _budget, _how, engine_env = runner.resolve_context(profile)

    assert engine_env["STATEFRAME_HERO_MIN_OUTPUT_TOKENS"] == "16000"


def test_output_reserve_retry_requalifies_same_size_wire(monkeypatch, tmp_path):
    import kernel_measurement
    from kernel_capacity_retry import RetryLimits

    journal = kernel_measurement.AuditJournal(tmp_path, "same-size-output-retry", {})
    capture = kernel_measurement.RequestCapture(journal, 1, "snapshot")
    runtime = SimpleNamespace(_active_capture=capture)
    capture.qualified_request = object()
    capture.completion_owner_runtime = runtime
    body = {"model": "model", "messages": [], "tools": [], "max_tokens": 48_000}
    original_wire = json.dumps(body).encode()
    retry_body = {**body, "max_tokens": 30_909}
    retry_wire = json.dumps(retry_body).encode()
    assert len(retry_wire) == len(original_wire)
    measurement = SimpleNamespace(prompt_tokens=33_603, output_tokens=30_909)
    record = SimpleNamespace(body=retry_body, wire=retry_wire, measurement=measurement)
    limits = RetryLimits(len(original_wire), 33_603, None, 30_909)

    def build(candidate, owner, submitted, **_kwargs):
        assert owner._active_capture is candidate
        assert candidate.qualified_request is None
        assert candidate._capacity_retry_limits == limits
        assert submitted["max_tokens"] == 30_909
        candidate._request_measurement = measurement
        candidate.qualified_request = record
        return record

    monkeypatch.setattr("kernel_final_wire_allocation.build_qualified_request", build)

    fitted, fitted_wire, fitted_limits = capture._reseal_output_reserve_retry(
        retry_body, "http://127.0.0.1:1/v1/chat/completions", "", None, limits,
    )

    assert fitted == retry_body
    assert fitted_wire == retry_wire
    assert fitted_limits == limits
    assert capture.qualified_request is record
    assert runtime._active_capture is capture


def test_context_400_on_reduced_reserve_send_retries_with_context_fit(
        tmp_path, monkeypatch):
    import kernel_measurement
    from kernel_bounded_http import BoundedTransportError

    monkeypatch.setenv("STATEFRAME_TRANSPORT_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("STATEFRAME_TRANSPORT_BACKOFF_S", "0")
    journal = kernel_measurement.AuditJournal(tmp_path, "reduced-output-retry", {})
    capture = kernel_measurement.RequestCapture(journal, 1, "snapshot")
    body = {"model": "model", "messages": [], "tools": [], "max_tokens": 48_000}
    wire = json.dumps(body).encode()
    capture._request_measurement = SimpleNamespace(prompt_tokens=33_603, output_tokens=48_000)
    capture._capacity_retry_original_body = copy.deepcopy(body)
    capture._hero_output_reserve_reduced = {
        "window_tokens": 65_536,
        "prompt_tokens": 33_603,
        "margin_tokens": 1_024,
        "minimum_output_tokens": 16_000,
        "reduced_prompt_limit": 48_512,
    }
    calls = []

    def reseal(request, original, _endpoint, _key, _deadline, limits):
        calls.append((original, limits))
        fitted = copy.deepcopy(original)
        fitted["max_tokens"] = limits.max_output_tokens
        fitted_wire = json.dumps(fitted).encode()
        request._request_measurement = SimpleNamespace(
            prompt_tokens=33_603, output_tokens=limits.max_output_tokens,
        )
        return fitted, fitted_wire, limits

    monkeypatch.setattr(kernel_measurement.RequestCapture,
                        "_reseal_output_reserve_retry", reseal)
    monkeypatch.setattr("kernel_request_kind.guard_physical_send", lambda *a, **k: None)
    submissions = []

    def send(_capture, submitted, *args, **kwargs):
        submissions.append(submitted)
        if len(submissions) == 1:
            raise BoundedTransportError(
                error_type="HTTPError", http_status=400, relay_error=None,
                server_error='{"error":{"code":"context_length_exceeded",'
                             '"message":"maximum context length is 65536 tokens"}}',
            )
        return (b'{"choices":[{"message":{"role":"assistant","content":"ok"},'
                b'"finish_reason":"stop"}],"usage":{"prompt_tokens":33603,'
                b'"completion_tokens":1}}')

    monkeypatch.setattr(kernel_measurement, "_request_bytes_for_capture", send)

    response, _sent, _started = capture._send_transport_with_retries(
        body, wire, "http://127.0.0.1:1/v1/chat/completions", "", admission=None,
        socket_timeout=2, deadline=time.monotonic() + 20, wall_timeout=2,
        backend_identity={}, request_extensions={}, transport_attempt_limit=2,
    )

    assert response["choices"][0]["finish_reason"] == "stop"
    assert len(calls) == 1
    assert calls[0][1].max_output_tokens == 65_536 - 33_603 - 1_024
    assert json.loads(submissions[1])["max_tokens"] == 30_909
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    retry, = [event for event in events if event["kind"] == "output_reserve_retry"]
    assert retry["before_output_tokens"] == 48_000
    assert retry["after_output_tokens"] == 30_909
