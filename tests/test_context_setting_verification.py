"""Verify configured context against recorded endpoint evidence without network I/O."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import kernel_context_capacity as capacity
import kernel_endpoint_size as sizing
import kernel_provider_dialect as provider
import pytest
import test_read_admission_qualification as qualification
from kernel_continuation_restart import resume_event_rejection_reason
from kernel_final_wire_allocation import build_qualified_request
from test_read_admission_qualification import seal_fixture

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://provider.invalid/v1/chat/completions"
OVERRIDE = 131_072
BODY = {"model": "local", "messages": [{"role": "user", "content": "Inspect the source."}],
        "max_tokens": 4_096}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject_network(*_args, **_kwargs):
        pytest.fail("context verification must use the supplied endpoint evidence")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_network)
    monkeypatch.setattr(socket, "getaddrinfo", reject_network)


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setattr(sizing, "ENDPOINT_SIZE",
                        sizing.resolve_endpoint_size({sizing.CONTEXT_ENV: str(OVERRIDE)}))
    monkeypatch.setenv("STATEFRAME_CONTEXT_PREFLIGHT", "on")
    monkeypatch.setattr(capacity, "_cache", {})
    monkeypatch.setattr(capacity, "_model_context", None)
    monkeypatch.setattr(provider, "RUN_CAPABILITY_CACHE", {})
    rows, problems = [], []
    capture = SimpleNamespace(request_id="request-1", step=1,
                              journal=SimpleNamespace(emit=lambda kind, **fields:
                                                      rows.append({"kind": kind, **fields})))
    monkeypatch.setattr(capacity, "emit_refusal", lambda _component, **fields: problems.append(fields))
    return capture, rows, problems


def observe_endpoint(monkeypatch, *, limit=None, slot=None, props=None, slots_present=False):
    endpoint_state = provider.ProviderCapabilities(
        dialect=provider.LLAMA_CPP if slot is not None or props is not None else provider.OPENAI_STRICT,
        slots=slots_present or slot is not None,
    )
    monkeypatch.setitem(provider.RUN_CAPABILITY_CACHE, provider.origin_of(ENDPOINT), endpoint_state)
    if limit is not None:
        capacity.install_model_context(ENDPOINT, BODY["model"], {
            "source": "models", "status": "reported", "value": limit,
            "effective": min(OVERRIDE, limit),
        })
    payloads = {"/slots": [{"n_ctx": slot}] if slot is not None else None,
                "/props": {"default_generation_settings": {"n_ctx": props}} if props else None}
    monkeypatch.setattr(capacity, "_get_json", lambda _base, path, _key: payloads[path])
    return endpoint_state


def verification(rows):
    row, = [row for row in rows if row["kind"] == "context_verified"]
    return row["source"], row["value"]


def test_verification_receipt_is_safe_to_replay():
    assert resume_event_rejection_reason("context_verified") is None


def test_live_slot_verifies_exact_match(monkeypatch, configured):
    capture, rows, problems = configured
    observe_endpoint(monkeypatch, slot=OVERRIDE)
    body = dict(BODY)

    capacity.enforce_context_capacity(capture, body, endpoint=ENDPOINT)

    assert json.dumps(body) == json.dumps(BODY)
    assert verification(rows) == ("slot", OVERRIDE)
    assert not problems


def test_live_slot_mismatch_cannot_fall_back_to_provider(monkeypatch, configured):
    capture, rows, problems = configured
    observe_endpoint(monkeypatch, limit=OVERRIDE)
    # A live slot can supersede an older, slotless capability record.
    monkeypatch.setattr(capacity, "_get_json", lambda *_args: [{"n_ctx": 2 * OVERRIDE}])

    with pytest.raises(capacity.ContextCapacityError, match="requires a live server slot"):
        capacity.enforce_context_capacity(capture, dict(BODY), endpoint=ENDPOINT)

    assert verification(rows) == ("slot", 2 * OVERRIDE)
    assert problems[0]["cause_key"] == "context_setting_slot_mismatch"
    assert rows[-1]["reason"] == "context_setting_slot_mismatch"


def test_llama_props_fallback_keeps_exact_match(monkeypatch, configured):
    capture, rows, problems = configured
    observe_endpoint(monkeypatch, props=OVERRIDE)

    capacity.enforce_context_capacity(capture, dict(BODY), endpoint=ENDPOINT)

    assert verification(rows) == ("slot", OVERRIDE)
    assert not problems


@pytest.mark.parametrize("limit", [OVERRIDE, 2 * OVERRIDE], ids=["equal", "below"])
def test_provider_limit_accepts_override_and_uses_its_budget(monkeypatch, configured, limit):
    capture, rows, problems = configured
    observe_endpoint(monkeypatch, limit=limit)
    # This fits the configured window but would overflow the historical default.
    monkeypatch.setattr("kernel_measurement._prompt_token_estimate", lambda _: 90_000)
    body = dict(BODY)

    capacity.enforce_context_capacity(capture, body, endpoint=ENDPOINT)

    assert json.dumps(body) == json.dumps(BODY)
    assert verification(rows) == ("provider_models", limit)
    assert not problems


def test_larger_provider_limit_does_not_expand_operator_window(monkeypatch, configured):
    capture, rows, problems = configured
    observe_endpoint(monkeypatch, limit=2 * OVERRIDE)
    monkeypatch.setattr("kernel_measurement._prompt_token_estimate", lambda _: 126_000)
    body = dict(BODY)

    capacity.enforce_context_capacity(capture, body, endpoint=ENDPOINT)

    assert body["max_tokens"] == 2_552
    assert rows[-1]["kind"] == "context_capacity_shrunk"
    assert rows[-1]["n_ctx"] == OVERRIDE
    assert verification(rows) == ("provider_models", 2 * OVERRIDE)
    assert not problems


def test_override_above_provider_limit_is_refused(monkeypatch, configured):
    capture, rows, problems = configured
    observe_endpoint(monkeypatch, limit=OVERRIDE - 1)

    with pytest.raises(capacity.ContextCapacityError, match="provider context limit"):
        capacity.enforce_context_capacity(capture, dict(BODY), endpoint=ENDPOINT)

    assert verification(rows) == ("provider_models", OVERRIDE - 1)
    assert problems[0]["cause_key"] == "context_setting_slot_mismatch"
    assert rows[-1]["reason"] == "context_setting_provider_limit_exceeded"


@pytest.mark.parametrize("limit", [1_048_576, OVERRIDE - 1])
def test_selected_model_listing_verifies_original_operator_setting(monkeypatch, configured, limit):
    capture, rows, problems = configured
    # The dialect probe does not read the model listing. Startup sends its
    # evidence and effective settings to the worker separately.
    observe_endpoint(monkeypatch)
    effective = min(OVERRIDE, limit)
    capacity.install_model_context(ENDPOINT, "selected", {
        "source": "models", "status": "reported", "value": limit, "effective": effective,
        "operator_sizing": {sizing.CONTEXT_ENV: str(OVERRIDE)},
    })
    monkeypatch.setattr(sizing, "ENDPOINT_SIZE",
                        sizing.resolve_endpoint_size({sizing.CONTEXT_ENV: str(effective)}))
    body = {**BODY, "model": "selected"}

    if limit >= OVERRIDE:
        capacity.enforce_context_capacity(capture, body, endpoint=ENDPOINT)
        assert not problems
    else:
        with pytest.raises(capacity.ContextCapacityError, match=f"{OVERRIDE} exceeds"):
            capacity.enforce_context_capacity(capture, body, endpoint=ENDPOINT)
        assert problems[0]["cause_key"] == "context_setting_slot_mismatch"
        assert rows[-1]["reason"] == "context_setting_provider_limit_exceeded"
    assert verification(rows) == ("provider_models", limit)


def test_another_model_cannot_use_the_listed_context(monkeypatch, configured):
    capture, rows, problems = configured
    observe_endpoint(monkeypatch, limit=2 * OVERRIDE)

    with pytest.raises(capacity.ContextCapacityError, match="requires a live server slot"):
        capacity.enforce_context_capacity(capture, {**BODY, "model": "other"}, endpoint=ENDPOINT)

    assert verification(rows) == ("none", None)
    assert problems[0]["cause_key"] == "context_setting_slot_mismatch"


@pytest.mark.parametrize("slots_present", [False, True])
def test_missing_verifier_keeps_original_refusal(monkeypatch, configured, slots_present):
    capture, rows, problems = configured
    observe_endpoint(monkeypatch, limit=OVERRIDE if slots_present else None, slots_present=slots_present)
    monkeypatch.setenv("STATEFRAME_N_CTX", str(OVERRIDE))

    with pytest.raises(capacity.ContextCapacityError, match="requires a live server slot"):
        capacity.enforce_context_capacity(capture, dict(BODY), endpoint=ENDPOINT)

    assert verification(rows) == ("none", None)
    assert problems[0]["cause_key"] == "context_setting_slot_mismatch"
    assert rows[-1]["reason"] == "context_setting_slot_mismatch"


def test_working_set_refuses_override_before_sealing(tmp_path, monkeypatch, configured):
    capture, runtime, body, _, journal, _ = seal_fixture(tmp_path, monkeypatch)
    state = observe_endpoint(monkeypatch, limit=OVERRIDE - 1)
    monkeypatch.setattr(provider, "capabilities_for", lambda *_args, **_kwargs: state)

    def unexpected_fit(*_args, **_kwargs):
        pytest.fail("an invalid override reached the working-set allocator")

    monkeypatch.setattr("kernel_working_set_live.prepare_live", unexpected_fit)
    with pytest.raises(capacity.ContextCapacityError, match="provider context limit"):
        build_qualified_request(capture, runtime, body, endpoint=ENDPOINT, key="")

    assert capture.qualified_request is None
    rows = [json.loads(line) for line in journal.path.read_bytes().splitlines()]
    assert verification(rows) == ("provider_models", OVERRIDE - 1)


def test_working_set_seals_a_verified_remote_request(tmp_path, monkeypatch, configured):
    state = observe_endpoint(monkeypatch, limit=2 * OVERRIDE)

    def seal_remote(capture, runtime, body, *, endpoint, key):
        monkeypatch.setattr(provider, "capabilities_for", lambda *_args, **_kwargs: state)
        return build_qualified_request(capture, runtime, body, endpoint=ENDPOINT, key=key)

    monkeypatch.setattr(qualification, "build_qualified_request", seal_remote)
    record, capture, _ = qualification.seal_case(tmp_path, monkeypatch, "K1")

    assert capture.qualified_request is record
    rows = [json.loads(line) for line in capture.journal.path.read_bytes().splitlines()]
    assert verification(rows) == ("provider_models", 2 * OVERRIDE)


_SEALED_WIRE = """
import socket, sys
from pathlib import Path
from pytest import MonkeyPatch

def reject_network(*args, **kwargs):
    raise AssertionError("unexpected connection")

socket.socket.connect = reject_network
socket.socket.connect_ex = reject_network
socket.getaddrinfo = reject_network

import kernel_context_capacity as capacity
from test_read_admission_qualification import seal_case

work = Path(sys.argv[1])
with MonkeyPatch.context() as patch:
    patch.setattr(capacity, "_get_json", lambda _base, path, _key:
                  [{"n_ctx": 65536}] if path == "/slots" else None)
    record, *_ = seal_case(work, patch, "K1")
sys.stdout.buffer.write(record.wire)
"""


@pytest.mark.parametrize("override", [None, "65536"], ids=["release-default", "live-slot"])
def test_local_llama_sealed_bytes_match_base(tmp_path, override):
    # Both settings emitted these exact bytes from an archive of the historical
    # commit 8cdbb401bdb2b985822270bd0ec8356e93102d49 using the probe above.
    expected = Path(__file__).with_name("fixtures") / "context_setting_llama_8cdbb401.request.json"
    work = tmp_path / "current"
    work.mkdir()
    env = {
        "HOME": str(work),
        "PATH": os.defpath,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": os.pathsep.join(str(ROOT / path) for path in
                                     ("src", "src/stateframe/engine", "tests")),
        "STATEFRAME_HOME": str(work / "stateframe"),
    }
    if override is not None:
        env[sizing.CONTEXT_ENV] = override
    result = subprocess.run([sys.executable, "-c", _SEALED_WIRE, str(work)],
                            cwd=ROOT, env=env, capture_output=True, timeout=90, check=False)
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout)["messages"]
    assert result.stdout == expected.read_bytes()
