"""Answer-room reserve: thinking budget capped at max_tokens minus a call-type reserve (STATEFRAME_ANSWER_RESERVE)."""
from __future__ import annotations

import copy
import json
import time
from types import SimpleNamespace

import pytest

import kernel_answer_reserve as ar
from kernel_final_wire_allocation import _finalize_provider_request_body
from kernel_provider_dialect import LLAMA_CPP, ProviderCapabilities

WRITE_TOOL = {"type": "function", "function": {"name": "str_replace", "parameters": {}}}
READ_TOOL = {"type": "function", "function": {"name": "search", "parameters": {}}}
ABSENT = object()


class Journal:
    def __init__(self):
        self.events: list[tuple[str, dict]] = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))
        return fields

    def kinds(self):
        return [kind for kind, _ in self.events]


def make_body(max_tokens=34_000, budget=-1, tools=None, messages=None):
    body = {
        "model": "hero",
        "messages": messages if messages is not None else [{"role": "user", "content": "task"}],
        "tools": [WRITE_TOOL] if tools is None else tools,
        "max_tokens": max_tokens,
    }
    if budget is not ABSENT:
        body["reasoning_budget_tokens"] = budget
    return body


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("STATEFRAME_ANSWER_RESERVE", "on")


def test_off_leaves_body_byte_identical(monkeypatch):
    monkeypatch.delenv("STATEFRAME_ANSWER_RESERVE", raising=False)
    journal = Journal()
    body = make_body()
    before = json.dumps(body, sort_keys=True)
    ar.apply_answer_reserve(body, journal=journal)
    assert json.dumps(body, sort_keys=True) == before
    assert journal.events == []


def test_explicit_off_value_is_inert(monkeypatch):
    monkeypatch.setenv("STATEFRAME_ANSWER_RESERVE", "off")
    body = make_body()
    ar.apply_answer_reserve(body)
    assert body["reasoning_budget_tokens"] == -1


def test_unbounded_with_write_tools_gets_authoring_reserve(on):
    journal = Journal()
    body = ar.apply_answer_reserve(make_body(), journal=journal, request_id="r1")
    assert body["reasoning_budget_tokens"] == 34_000 - 12_000
    assert journal.kinds() == ["answer_reserve_applied"]
    fields = journal.events[0][1]
    assert fields["max_tokens"] == 34_000
    assert fields["reserve"] == 12_000
    assert fields["reasoning_budget"] == 22_000
    assert fields["call_type"] == "authoring"
    assert fields["request_id"] == "r1"


def test_unbounded_without_write_tools_gets_tool_reserve(on):
    journal = Journal()
    body = ar.apply_answer_reserve(make_body(tools=[READ_TOOL]), journal=journal)
    assert body["reasoning_budget_tokens"] == 34_000 - 4_096
    assert journal.events[0][1]["call_type"] == "tool"
    assert journal.events[0][1]["reserve"] == 4_096


def test_absent_budget_is_independent_of_solver_setting(on, monkeypatch):
    monkeypatch.setenv("REACT_REASONING_BUDGET_TOKENS", "1024")
    body = ar.apply_answer_reserve(make_body(budget=ABSENT))
    assert body["reasoning_budget_tokens"] == 22_000


def test_none_budget_is_treated_as_unbounded(on, monkeypatch):
    monkeypatch.delenv("REACT_REASONING_BUDGET_TOKENS", raising=False)
    body = ar.apply_answer_reserve(make_body(budget=None))
    assert body["reasoning_budget_tokens"] == 22_000


def test_finite_budget_that_fits_is_unchanged(on):
    journal = Journal()
    body = ar.apply_answer_reserve(make_body(budget=1_000), journal=journal)
    assert body["reasoning_budget_tokens"] == 1_000
    assert journal.events == []


def test_finite_budget_exactly_at_limit_is_unchanged(on):
    body = ar.apply_answer_reserve(make_body(budget=22_000))
    assert body["reasoning_budget_tokens"] == 22_000


def test_finite_budget_above_limit_is_lowered_to_limit(on):
    body = ar.apply_answer_reserve(make_body(budget=30_000))
    assert body["reasoning_budget_tokens"] == 22_000


def test_zero_thinking_off_is_never_touched(on):
    journal = Journal()
    body = make_body(budget=0)
    ar.apply_answer_reserve(body, journal=journal)
    assert body["reasoning_budget_tokens"] == 0
    assert journal.events == []


def test_non_integer_budget_is_left_alone(on):
    body = make_body(budget="unlimited")
    ar.apply_answer_reserve(body)
    assert body["reasoning_budget_tokens"] == "unlimited"


def test_missing_or_bad_max_tokens_is_left_alone(on):
    body = make_body()
    del body["max_tokens"]
    ar.apply_answer_reserve(body)
    assert body["reasoning_budget_tokens"] == -1
    body = make_body(max_tokens=0)
    ar.apply_answer_reserve(body)
    assert body["reasoning_budget_tokens"] == -1


def test_floor_unbounded_small_window_gets_floor_and_event(on):
    journal = Journal()
    body = ar.apply_answer_reserve(make_body(max_tokens=5_000), journal=journal, request_id="r2")
    assert body["reasoning_budget_tokens"] == ar.FLOOR_BUDGET
    assert journal.kinds() == ["answer_reserve_floor", "answer_reserve_applied"]
    floor = journal.events[0][1]
    assert floor["request_id"] == "r2"
    assert floor["max_tokens"] == 5_000
    assert floor["reserve"] == 12_000
    assert floor["call_type"] == "authoring"


def test_floor_never_raises_a_smaller_finite_budget(on):
    journal = Journal()
    body = ar.apply_answer_reserve(make_body(max_tokens=5_000, budget=1_500), journal=journal)
    assert body["reasoning_budget_tokens"] == 1_500
    assert journal.kinds() == ["answer_reserve_floor"]


def test_floor_lowers_a_larger_finite_budget_to_floor(on):
    body = ar.apply_answer_reserve(make_body(max_tokens=5_000, budget=4_000))
    assert body["reasoning_budget_tokens"] == ar.FLOOR_BUDGET


def test_exact_floor_boundary_is_not_a_floor_event(on):
    journal = Journal()
    body = ar.apply_answer_reserve(make_body(max_tokens=12_000 + ar.FLOOR_BUDGET), journal=journal)
    assert body["reasoning_budget_tokens"] == ar.FLOOR_BUDGET
    assert journal.kinds() == ["answer_reserve_applied"]


def test_scale_large_body_is_fast_and_never_copies_messages(on):
    messages = [{"role": "user", "content": f"message {index}"} for index in range(10_000)]
    tools = [copy.deepcopy(READ_TOOL) for _ in range(299)] + [WRITE_TOOL]
    body = make_body(messages=messages, tools=tools)
    timings = []
    for _ in range(3):
        fresh = make_body(messages=messages, tools=tools)
        started = time.perf_counter()
        ar.apply_answer_reserve(fresh, journal=Journal())
        timings.append(time.perf_counter() - started)
        assert fresh["messages"] is messages
        assert fresh["tools"] is tools
        assert fresh["reasoning_budget_tokens"] == 22_000
    assert min(timings) < 0.050, timings
    assert body["messages"] is messages


def test_write_tool_detection_accepts_flat_and_legacy_names(on):
    flat = {"name": "file_create"}
    body = ar.apply_answer_reserve(make_body(tools=[flat]))
    assert body["reasoning_budget_tokens"] == 22_000


def test_wiring_real_finalize_seam_applies_and_emits(on):
    capture = SimpleNamespace(journal=Journal(), request_id="wire-1", frame_route=None, call_purpose="hero_react")
    body = make_body()
    result = _finalize_provider_request_body(capture, body, ProviderCapabilities(dialect=LLAMA_CPP))
    assert result["reasoning_budget_tokens"] == 22_000
    assert "answer_reserve_applied" in capture.journal.kinds()
    applied = next(fields for kind, fields in capture.journal.events if kind == "answer_reserve_applied")
    assert applied["request_id"] == "wire-1"


def test_wiring_real_finalize_seam_off_emits_nothing(monkeypatch):
    monkeypatch.delenv("STATEFRAME_ANSWER_RESERVE", raising=False)
    capture = SimpleNamespace(journal=Journal(), request_id="wire-2", frame_route=None, call_purpose="hero_react")
    result = _finalize_provider_request_body(capture, make_body(), ProviderCapabilities(dialect=LLAMA_CPP))
    assert result["reasoning_budget_tokens"] == -1
    assert capture.journal.events == []


def test_certified_seam_seals_reserved_body_unchanged(on):
    """The reserve lives in the certified body. Sealing must not edit it again (validator would refuse)."""
    journal = Journal()
    certified = ar.apply_answer_reserve(make_body(), journal=journal, request_id="cert-1")
    certified_bytes = json.dumps(certified).encode()
    capture = SimpleNamespace(journal=journal, request_id="cert-1", frame_route=None, call_purpose="hero_react")
    sealed = _finalize_provider_request_body(capture, copy.deepcopy(certified),
                                             ProviderCapabilities(dialect=LLAMA_CPP),
                                             answer_reserve_certified=True)
    assert json.dumps(sealed).encode() == certified_bytes
    assert journal.kinds().count("answer_reserve_applied") == 1
