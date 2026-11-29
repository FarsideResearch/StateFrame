"""The HERO fitter and final frame-only guard share one request ceiling."""
from __future__ import annotations

import json

import pytest

from test_hero_fail_open import MIGRATION, _request, replay as hero_replay
from test_turn_rebuild_fresh_allocation import (
    _contract_events, _run_live_turn, _work_copy,
)


@pytest.mark.parametrize(
    ("expected_output_tokens", "prompt_limit"),
    [(16_000, 40_000), (36_000, 28_512)],
    ids=["small-reserve-uses-frame-ceiling", "default-reserve-keeps-hero-budget"],
)
def test_contract_rebuild_fits_to_shared_ceiling_and_dispatches(
        tmp_path, monkeypatch,
        expected_output_tokens: int, prompt_limit: int):
    import kernel_endpoint_size
    monkeypatch.setenv("STATEFRAME_CEILING", "40000")
    monkeypatch.setenv("STATEFRAME_DELIVER_REQUESTED_BYTES", "on")

    _outcome, events, requests, captures, wires = _run_live_turn(
        tmp_path, monkeypatch, _work_copy(tmp_path),
        task_id="fresh-fit-over-ceiling",
        dispatch_failures=1,
        expected_output_tokens=expected_output_tokens,
    )

    assert kernel_endpoint_size.ENDPOINT_SIZE.prompt_budget == prompt_limit
    rebuilt, = _contract_events(events)
    assert rebuilt["phase"] == "dispatch"
    assert rebuilt["fresh_allocation"] is True
    assert len(captures) >= 2

    assert len(requests) == 1
    assert len(wires) == 2
    assert rebuilt["rebuilt_request_id"] == captures[-1].request_id
    from kernel_context import token_estimate

    prepared_estimates = [token_estimate(json.loads(wire)) for wire in wires]
    assert all(tokens <= prompt_limit for tokens in prepared_estimates)
    body = requests[0].get("body", requests[0])
    fitted_tokens = token_estimate({
        "messages": body.get("messages", []), "tools": body.get("tools", []),
    })
    assert fitted_tokens <= prompt_limit


def test_runner_reports_profile_frame_ceiling_for_small_reserve(monkeypatch):
    from stateframe import profiles, runner

    monkeypatch.delenv("STATEFRAME_CEILING", raising=False)
    for name in (*runner.CONTEXT_ENV_NAMES, *runner.HERO_SIZING_ENV):
        monkeypatch.delenv(name, raising=False)
    profile = profiles.load(profiles.DEFAULT)
    profile["STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS"] = "16000"

    context, prompt, _how, engine_env = runner.resolve_context(profile)

    assert context == 65_536
    assert prompt == 40_000
    assert engine_env["STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS"] == "16000"


def test_hero_fitter_cuts_optional_scaffolding_to_frame_ceiling(hero_replay, monkeypatch):
    import kernel_endpoint_size
    import kernel_request_budget
    from kernel_context import token_estimate
    from kernel_working_set_live import prepare_live
    from kernel_working_set_prepare import Measurement
    from test_hero_reduced_output_reserve import _required_files

    size = kernel_endpoint_size.resolve_endpoint_size({
        "STATEFRAME_CONTEXT_TOKENS": "65536",
        "STATEFRAME_HERO_OUTPUT_TOKENS": "48000",
        "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS": "16000",
        "STATEFRAME_HERO_MIN_OUTPUT_TOKENS": "16000",
        "STATEFRAME_CEILING": "40000",
    })
    assert size.prompt_budget == 40_000
    monkeypatch.setattr(kernel_endpoint_size, "ENDPOINT_SIZE", size)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_SIZE", size)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_CONTEXT_TOKENS", size.context_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_PROMPT_TOKEN_BUDGET", size.prompt_budget)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_THINKING_BUDGET_TOKENS", size.thinking_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_SAFETY_HEADROOM_TOKENS", size.safety_tokens)

    _prepare, runtime, capture, events = hero_replay
    _required_files(runtime)
    body = _request(MIGRATION, 19, output=48_000)
    frame_index = next(i for i, row in enumerate(body["messages"])
                       if str(row.get("content") or "").startswith("[StateFrame]\n"))
    scaffold = {"role": "user", "content": "[optional]\n" + "scaffold " * 10_000,
                "_request_budget_section": "optional"}
    body["messages"].insert(frame_index, scaffold)
    raw_tokens = token_estimate({"messages": body["messages"], "tools": body["tools"]})
    assert 40_000 < raw_tokens < 48_512

    def measure(wire):
        measured_body = json.loads(wire)
        tokens = token_estimate({
            "messages": measured_body.get("messages", []),
            "tools": measured_body.get("tools", []),
        })
        return Measurement(tokens, tokens, "tokenize")

    monkeypatch.setattr("kernel_working_set_live.live_measure", lambda _meter: measure)
    fitted, prepared = prepare_live(
        capture, runtime, body, dialect="llama.cpp", reasoning_mode="on",
    )

    assert prepared.rendered.certificate.snapshot.prompt_limit == 40_000
    assert prepared.measurement.prompt_tokens <= 40_000
    assert not any("scaffold" in str(row.get("content", ""))
                   for row in fitted["messages"])
    capacity, = [fields for kind, fields in events if kind == "working_set_capacity"]
    assert capacity["prompt_limit"] == 40_000
    assert capacity["prompt_tokens"] <= 40_000
