from __future__ import annotations

import pytest
from kernel_length_cutoff import (
    LENGTH_CUT_TOOL_REFUSAL_ENV,
    LENGTH_CUT_TOOL_REFUSAL_EVENT,
    LENGTH_CUT_TOOL_REFUSAL_NOTE,
    append_length_cutoff_recovery,
    refuse_length_cut_tool_calls,
)

WRITE_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "write_file", "arguments": '{"path": "a.py", "content": "x"'},
}


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


@pytest.fixture
def switch_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(LENGTH_CUT_TOOL_REFUSAL_ENV, "on")


def test_switch_on_length_cut_write_call_is_refused_recorded_and_noted(switch_on: None) -> None:
    messages: list[dict] = [{"role": "user", "content": "task"}]
    journal = _Journal()

    refused = refuse_length_cut_tool_calls(
        messages, calls=[WRITE_CALL], finish_reason="length", content="partial",
        turn=7, journal=journal, request_id="req-9",
    )

    assert refused == ("write_file",)
    assert messages[-2] == {"role": "assistant", "content": "partial"}
    assert messages[-1] == {"role": "user", "content": LENGTH_CUT_TOOL_REFUSAL_NOTE}
    assert all("tool_calls" not in message for message in messages)
    assert journal.events == [(LENGTH_CUT_TOOL_REFUSAL_EVENT, {
        "request_id": "req-9", "step": 7, "finish_reason": "length",
        "refused_calls": ["write_file"], "dispatch": False,
    })]


def test_switch_off_length_cut_call_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(LENGTH_CUT_TOOL_REFUSAL_ENV, raising=False)
    messages: list[dict] = []
    journal = _Journal()

    assert refuse_length_cut_tool_calls(
        messages, calls=[WRITE_CALL], finish_reason="length", journal=journal,
    ) is None
    assert messages == []
    assert journal.events == []


def test_switch_on_tool_calls_finish_is_executed_normally(switch_on: None) -> None:
    messages: list[dict] = []
    journal = _Journal()

    assert refuse_length_cut_tool_calls(
        messages, calls=[WRITE_CALL], finish_reason="tool_calls", journal=journal,
    ) is None
    assert messages == []
    assert journal.events == []


def test_switch_on_length_without_calls_keeps_existing_recovery(switch_on: None) -> None:
    messages: list[dict] = []
    journal = _Journal()

    assert refuse_length_cut_tool_calls(
        messages, calls=[], finish_reason="length", journal=journal,
    ) is None
    assert messages == []

    recovered = append_length_cutoff_recovery(
        messages, finish_reason="length", tool_calls=(), reasoning_content="plan",
        journal=journal,
    )
    assert recovered is True
    assert "output limit while planning" in messages[-1]["content"]


@pytest.mark.parametrize("value", ["maybe", "2", "yes"])
def test_invalid_switch_value_raises(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(LENGTH_CUT_TOOL_REFUSAL_ENV, value)
    with pytest.raises(ValueError, match=LENGTH_CUT_TOOL_REFUSAL_ENV):
        refuse_length_cut_tool_calls([], calls=[WRITE_CALL], finish_reason="length")
