"""A frame ceiling caps optional content but never blocks a floor the context can hold."""
from __future__ import annotations

import pytest

from test_reduced_reserve_frame_ceiling import _run_source_turn

EVENT = "frame_ceiling_exceeded_for_required_floor"
CEILING = 40_000


def _hero_context(monkeypatch, context: int) -> None:
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", str(context))


def _run(tmp_path, monkeypatch, *, context: int, tokens: int):
    _hero_context(monkeypatch, context)
    return _run_source_turn(tmp_path, monkeypatch, ceiling=CEILING, tokens=tokens,
                           slots=[context],
                           expected_output_tokens=16_000)


def _events(events, kind):
    return [event for event in events if event.get("kind") == kind]


def test_floor_above_ceiling_dispatches_the_floor_when_the_context_has_room(
        tmp_path, monkeypatch, shipped_runtime_profile):
    _outcome, events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, context=262_144, tokens=40_698)

    assert requests, [(e.get("kind"), e.get("reason_code")) for e in events]
    assert not _events(events, "working_set_blocked")
    exceeded, = _events(events, EVENT)
    assert exceeded["floor_tokens"] == 40_698
    assert exceeded["ceiling_tokens"] == CEILING
    assert exceeded["context_budget_tokens"] == 262_144 - 16_000 - 1_024
    assert exceeded["floor_tokens"] > exceeded["ceiling_tokens"]
    capacity = _events(events, "working_set_capacity")[-1]
    assert capacity["prompt_tokens"] == 40_698


def test_floor_above_the_context_budget_still_blocks(tmp_path, monkeypatch, shipped_runtime_profile):
    # 65536 - 16000 - 1024 = 48512 tokens of room; the floor needs more.
    _outcome, events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, context=65_536, tokens=50_000)

    assert not requests
    assert not _events(events, EVENT)
    blocked, = _events(events, "working_set_blocked")
    assert blocked["suspension"]["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"


def test_floor_under_the_ceiling_is_unchanged_and_silent(tmp_path, monkeypatch, shipped_runtime_profile):
    _outcome, events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, context=262_144, tokens=39_900)

    assert requests
    assert not _events(events, EVENT)
    capacity = _events(events, "working_set_capacity")[-1]
    assert capacity["prompt_limit"] == CEILING
    assert capacity["prompt_tokens"] <= CEILING


def _omission_snapshot(prompt_limit: int):
    import json
    from dataclasses import replace

    from kernel_working_set_snapshot import PreparationSnapshot
    from test_working_set_prepare import source

    required = replace(source("required", "required public settings\n" * 100,
                              state="DUE"), kind="task_source")
    body = {"model": "scripted", "tools": [], "messages": [
        {"role": "system", "content": "Read the requested source."},
        {"role": "user", "content": "Task: fix the public settings."},
        {"role": "assistant", "content": "OPTIONAL-OLD-CONTEXT " * 60},
        {"role": "user", "content": "Continue with the current change."},
    ]}
    return PreparationSnapshot(
        json.dumps(body).encode(), (required,), "ceiling-floor", 1, 100_000,
        source_first=True, prompt_limit=prompt_limit, frame_limit=None,
    )


def _measure(wire: bytes):
    from kernel_working_set_prepare import Measurement

    tokens = len(wire) // 4
    return Measurement(tokens, tokens, "tokenize", "local-tokenizer")


def _omission(prompt_limit: int, floor_exception):
    from kernel_working_set_omission import prepare_omission

    return prepare_omission(
        _omission_snapshot(prompt_limit), measure=_measure, frame_index=None,
        newest_suffix=(), original_task=None, floor_exception=floor_exception)[0]


def test_floor_exception_prices_the_minimum_only_and_never_adds_optional_rows():
    from kernel_working_set_prepare import Blocked, PreparedCandidate

    # Everything (floor plus optional rows) fits the wide room; only the floor may use it.
    assert isinstance(_omission(600, None), Blocked)
    fitted = _omission(600, (50_000, 400_000))

    assert isinstance(fitted, PreparedCandidate), fitted
    assert fitted.measurement.prompt_tokens > 600
    assert fitted.rendered.certificate.snapshot.prompt_limit == 50_000
    assert b"OPTIONAL-OLD-CONTEXT" not in fitted.wire
    assert b"required public settings" in fitted.wire


def test_floor_above_the_wide_room_still_blocks():
    from kernel_working_set_prepare import Blocked

    floor = _omission(600, (50_000, 400_000)).measurement.prompt_tokens
    blocked = _omission(600, (floor - 1, 400_000))

    assert isinstance(blocked, Blocked)


def test_floor_under_the_ceiling_is_byte_identical_with_or_without_the_exception():
    from kernel_working_set_prepare import PreparedCandidate

    plain = _omission(20_000, None)
    widened = _omission(20_000, (50_000, 400_000))

    assert isinstance(plain, PreparedCandidate) and isinstance(widened, PreparedCandidate)
    assert plain.wire == widened.wire
    assert widened.rendered.certificate.snapshot.prompt_limit == 20_000


HERO = {"STATEFRAME_CONTEXT_TOKENS": "262144",
        "STATEFRAME_HERO_OUTPUT_TOKENS": "24000",
        "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS": "16000"}


def test_endpoint_size_keeps_the_context_room_behind_the_ceiling():
    from kernel_endpoint_size import resolve_endpoint_size

    capped = resolve_endpoint_size({**HERO, "STATEFRAME_CEILING": "40000"})
    free = resolve_endpoint_size(HERO)

    assert capped.prompt_budget == 40_000
    assert capped.uncapped_prompt_budget == free.prompt_budget == 245_120
    assert free.uncapped_prompt_budget is None


def test_endpoint_size_has_no_floor_room_when_the_ceiling_does_not_bind():
    from kernel_endpoint_size import resolve_endpoint_size

    size = resolve_endpoint_size({**HERO, "STATEFRAME_CEILING": "262144"})

    assert size.prompt_budget == 245_120
    assert size.uncapped_prompt_budget is None


def test_explicit_budget_bounds_the_floor_room():
    from kernel_endpoint_size import resolve_endpoint_size

    size = resolve_endpoint_size({
        **HERO, "STATEFRAME_PROMPT_BUDGET": "120000", "STATEFRAME_CEILING": "40000"})

    assert size.budget_explicit
    assert size.prompt_budget == 40_000
    assert size.uncapped_prompt_budget == 120_000


def test_runner_budget_line_says_the_ceiling_lowered_it():
    from stateframe import runner

    _context, budget, how, _handed = runner.resolve_context({
        **HERO, "STATEFRAME_CEILING": "40000"}, environment={})

    assert budget == 40_000
    assert "frame ceiling" in how and "245,120" in how and "40,000" in how


def test_runner_budget_line_is_unchanged_without_a_ceiling():
    from stateframe import runner

    _context, budget, how, _handed = runner.resolve_context(HERO, environment={})

    assert budget == 245_120
    assert "ceiling" not in how
