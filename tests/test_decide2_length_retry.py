"""decide2 length retry: a completion cut at max_tokens is retried once with a bigger budget."""
from __future__ import annotations

from stateframe.engine.probes import react_repair


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))


class FakeChoose:
    """Returns scripted choices in order and records every body it was called with."""

    def __init__(self, *choices):
        self._choices = list(choices)
        self.bodies = []
        self.contracts = []

    def __call__(self, body, *, side_call_contract=None):
        self.bodies.append(dict(body))
        self.contracts.append(side_call_contract)
        return self._choices.pop(0)


def _choice(finish_reason, content="ok"):
    return {"finish_reason": finish_reason, "message": {"content": content}}


def _retry_events(journal):
    return [fields for kind, fields in journal.events if kind == "model_retry"]


def test_length_then_stop_retries_once_with_doubled_max_tokens():
    journal = Journal()
    choose = FakeChoose(_choice("length"), _choice("stop", "done"))
    body = {"messages": [], "max_tokens": 8192, "reasoning_budget_tokens": 4000}

    result = react_repair._decide2_length_retry(choose, body, journal)

    assert result == _choice("stop", "done")
    assert len(choose.bodies) == 2
    assert choose.bodies[0]["max_tokens"] == 8192
    assert choose.bodies[1]["max_tokens"] == 16384
    assert choose.bodies[1]["reasoning_budget_tokens"] == 4000
    events = _retry_events(journal)
    assert events == [{
        "call_purpose": "decide2",
        "reason": "response_length_limit",
        "previous_max_tokens": 8192,
        "next_max_tokens": 16384,
        "attempt": 0,
    }]


def test_length_twice_stops_after_one_retry_and_emits_exhausted():
    journal = Journal()
    choose = FakeChoose(_choice("length", "cut1"), _choice("length", "cut2"))

    result = react_repair._decide2_length_retry(choose, {"max_tokens": 8192}, journal)

    assert result == _choice("length", "cut2")
    assert len(choose.bodies) == 2
    events = _retry_events(journal)
    assert len(events) == 2
    assert events[0]["reason"] == "response_length_limit"
    assert events[1] == {
        "call_purpose": "decide2",
        "reason": "response_length_limit_exhausted",
        "retry_scheduled": False,
        "previous_max_tokens": 16384,
        "next_max_tokens": None,
        "attempt": 1,
    }


def test_stop_first_is_a_single_call_with_no_events():
    journal = Journal()
    choose = FakeChoose(_choice("stop", "fine"))

    result = react_repair._decide2_length_retry(choose, {"max_tokens": 8192}, journal)

    assert result == _choice("stop", "fine")
    assert len(choose.bodies) == 1
    assert journal.events == []


def test_max_tokens_at_ceiling_does_not_retry_and_emits_exhausted():
    journal = Journal()
    choose = FakeChoose(_choice("length", "cut"))

    result = react_repair._decide2_length_retry(choose, {"max_tokens": 32000}, journal)

    assert result == _choice("length", "cut")
    assert len(choose.bodies) == 1
    assert _retry_events(journal) == [{
        "call_purpose": "decide2",
        "reason": "response_length_limit_exhausted",
        "retry_scheduled": False,
        "previous_max_tokens": 32000,
        "next_max_tokens": None,
        "attempt": 0,
    }]


def test_next_max_tokens_is_capped_at_ceiling():
    journal = Journal()
    choose = FakeChoose(_choice("length"), _choice("stop"))

    react_repair._decide2_length_retry(choose, {"max_tokens": 20000}, journal)

    assert choose.bodies[1]["max_tokens"] == 32000


def test_missing_or_invalid_max_tokens_defaults_to_8192_before_doubling():
    for bad in ({}, {"max_tokens": None}, {"max_tokens": "big"}, {"max_tokens": 0}, {"max_tokens": True}):
        journal = Journal()
        choose = FakeChoose(_choice("length"), _choice("stop"))

        react_repair._decide2_length_retry(choose, dict(bad), journal)

        assert choose.bodies[1]["max_tokens"] == 16384, bad
        assert _retry_events(journal)[0]["previous_max_tokens"] == 8192, bad


def test_original_body_is_not_mutated():
    journal = Journal()
    choose = FakeChoose(_choice("length"), _choice("stop"))
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 8192}
    snapshot = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 8192}

    react_repair._decide2_length_retry(choose, body, journal)

    assert body == snapshot


def test_host_side_call_is_sent_once_with_its_contract():
    """Host side calls (spec obligations) own their bounded retry; doubling one here was a
    full regeneration (12-02 perms: 21,737 tokens before turn 1)."""
    journal = Journal()
    choose = FakeChoose(_choice("length"), _choice("stop"))
    contract = object()

    react_repair._decide2_length_retry(
        choose, {"max_tokens": 8192}, journal, side_call_contract=contract)

    assert choose.contracts == [contract]
    assert journal.events == []


def test_non_mapping_choice_passes_through_untouched():
    journal = Journal()
    choose = FakeChoose("plain text")

    assert react_repair._decide2_length_retry(choose, {"max_tokens": 8192}, journal) == "plain text"
    assert len(choose.bodies) == 1
    assert journal.events == []
