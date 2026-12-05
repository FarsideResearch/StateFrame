"""A spec-obligation extraction reply cut at max_tokens is never used as a complete answer.

HERO runs: at max_tokens 6000 every extraction (164/164) ended finish_reason "length"; the
retry re-sent the same or a smaller budget and the partial JSON was salvaged as complete,
roughly halving the inventory. A cut reply now grows the budget (bounded by the cap and the
window room) and, at the bound, ends labelled truncated."""
from __future__ import annotations

import json

import pytest

from stateframe.engine import kernel_spec_obligations as spec
from stateframe.engine.probes import react_repair

TASK = "1. Admins may grant access.\n2. Denied requests are audited."


class Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))

    def of(self, kind: str) -> list[dict[str, object]]:
        return [fields for name, fields in self.events if name == kind]


def _row(identifier: str, clause: str) -> dict[str, object]:
    return {"id": identifier, "clause": clause, "obligation": f"Rule {clause} holds.",
            "check": f"Assert rule {clause}.", "depends_on": [], "files": [], "kind": "behavior"}


COMPLETE = {"obligations": [_row("O1", "1"), _row("O2", "2")]}
CUT = json.dumps(COMPLETE)[:json.dumps(COMPLETE).index('{"id": "O2"') + 20]


def _choice(arguments: str, finish: str, tokens: int | None = None) -> dict[str, object]:
    choice: dict[str, object] = {"finish_reason": finish, "message": {"content": "", "tool_calls": [{
        "type": "function",
        "function": {"name": "spec_obligations_answer", "arguments": arguments}}]}}
    if tokens is not None:
        choice["usage"] = {"completion_tokens": tokens}
    return choice


class ScriptedProvider:
    """Answers each wire body in turn and records the max_tokens it was sent."""

    def __init__(self, *replies: dict[str, object]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, object]] = []

    def __call__(self, body: dict[str, object], **_: object) -> dict[str, object]:
        self.bodies.append(body)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    @property
    def budgets(self) -> list[int]:
        return [int(body["max_tokens"]) for body in self.bodies]


def _extract(provider: ScriptedProvider, journal: Journal, *, cap: int = 40_000,
             window: int = 65_536, state: dict | None = None):
    def call(prompt: str, max_tokens: int) -> object:
        return react_repair._spec_side_call(provider, prompt, max_tokens, decision_id="d")

    return spec.extract_spec_obligations(TASK, call=call, window=window, cap=cap,
                                         journal=journal, state=state)


def test_length_cut_retries_with_a_grown_budget_and_uses_the_complete_answer() -> None:
    journal = Journal()
    provider = ScriptedProvider(_choice(CUT, "length", 6_000),
                                _choice(json.dumps(COMPLETE), "stop", 9_000))

    result = _extract(provider, journal)

    assert provider.budgets == [6_000, 12_000]
    assert [row.id for row in result] == ["O1", "O2"]
    cut = journal.of("obligations_truncated")
    assert cut == [{"attempt": 1, "cap": 6_000, "tokens": 6_000, "items_parsed": 1,
                    "retry_scheduled": True, "next_cap": 12_000}]
    assert not journal.of("spec_obligations_salvaged")
    assert journal.of("spec_obligations_extract")[-1]["outcome"] == "model"


def test_length_cut_at_the_bound_ends_truncated_and_is_never_parsed_as_complete() -> None:
    journal = Journal()
    state: dict = {}
    provider = ScriptedProvider(_choice(CUT, "length"))

    result = _extract(provider, journal, cap=20_000, state=state)

    # doubling stops at the cap, never past it and never below the previous budget
    assert provider.budgets[:3] == [6_000, 12_000, 20_000]
    assert all(later >= earlier for earlier, later in zip(provider.budgets, provider.budgets[1:]))
    assert max(provider.budgets) == 20_000
    terminal = [fields for fields in journal.of("obligations_truncated")
                if not fields["retry_scheduled"]]
    assert terminal and terminal[0]["cap"] == 20_000 and terminal[0]["next_cap"] is None
    assert not journal.of("spec_obligations_salvaged")
    outcome = journal.of("spec_obligations_extract")[-1]["outcome"]
    assert outcome.endswith("_truncated"), outcome
    assert state[spec.STATE_KEY].model_extraction_succeeded is False
    assert {row.clause for row in result} >= {"1", "2"}


def test_length_bound_includes_window_room() -> None:
    journal = Journal()
    provider = ScriptedProvider(_choice(CUT, "length"))

    _extract(provider, journal, cap=48_000, window=16_384)

    room = 16_384 - spec._input_tokens(spec._prompt(TASK)) - spec.OUTPUT_RESERVE_TOKENS
    assert provider.budgets[:2] == [6_000, 12_000]
    assert max(provider.budgets) == room


def test_stop_reply_is_unchanged() -> None:
    journal = Journal()
    provider = ScriptedProvider(_choice(json.dumps(COMPLETE), "stop"))

    result = _extract(provider, journal)

    assert provider.budgets == [6_000]
    assert [row.id for row in result] == ["O1", "O2"]
    assert [kind for kind, _ in journal.events] == ["spec_obligations_extract"]
    assert journal.events[-1][1]["outcome"] == "model"


def test_stop_side_call_returns_the_same_text_as_before() -> None:
    provider = ScriptedProvider(_choice(json.dumps(COMPLETE), "stop"))
    text = react_repair._spec_side_call(provider, "p", 6_000, decision_id="d")
    assert text == json.dumps(COMPLETE["obligations"], ensure_ascii=False)


def test_parse_failure_retry_never_shrinks_the_budget() -> None:
    calls: list[int] = []
    replies = iter(("not json", json.dumps(COMPLETE["obligations"])))

    spec.extract_spec_obligations(
        TASK, call=lambda _p, max_tokens: (calls.append(max_tokens), next(replies))[1],
        window=65_536, cap=40_000, journal=Journal())

    assert calls == [spec.MAX_OUTPUT_TOKENS, spec.MAX_OUTPUT_TOKENS]
    assert not hasattr(spec, "RETRY_OUTPUT_TOKENS")


# STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS: the first ask's budget for this call only.

def test_default_budget_sends_the_same_wire_body_as_before(monkeypatch) -> None:
    monkeypatch.delenv(spec.MAX_TOKENS_ENV, raising=False)
    provider = ScriptedProvider(_choice(json.dumps(COMPLETE), "stop"))
    spec.extract_spec_obligations(
        TASK, call=lambda p, m: react_repair._spec_side_call(provider, p, m, decision_id="d"),
        window=65_536, cap=40_000, journal=Journal())
    body = provider.bodies[0]
    assert body["max_tokens"] == 6_000 == spec.MAX_OUTPUT_TOKENS
    assert spec.initial_max_tokens({}) == 6_000
    # sha256 of the sorted-key body sent by the 0.12.2 base (ad51055e) for this task and reply
    digest = __import__("hashlib").sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    assert digest == "f7f9f5706ed49b8340af2210b8af2ae3a0453fa0fb280ed1579a4b1a1c64ea9a"


def test_configured_budget_sets_the_wire_max_tokens(monkeypatch) -> None:
    monkeypatch.setenv(spec.MAX_TOKENS_ENV, "32768")
    provider = ScriptedProvider(_choice(json.dumps(COMPLETE), "stop"))
    _extract(provider, Journal(), cap=65_536)
    assert provider.budgets == [32_768]


def test_configured_budget_cut_at_length_is_still_reported_truncated(monkeypatch) -> None:
    monkeypatch.setenv(spec.MAX_TOKENS_ENV, "32768")
    journal = Journal()
    state: dict = {}
    provider = ScriptedProvider(_choice(CUT, "length", 32_768))

    _extract(provider, journal, cap=65_536, state=state)

    room = 65_536 - spec._input_tokens(spec._prompt(TASK)) - spec.OUTPUT_RESERVE_TOKENS
    assert provider.budgets[0] == 32_768 and max(provider.budgets) == room
    cut = journal.of("obligations_truncated")
    assert cut[0]["cap"] == 32_768 and cut[0]["tokens"] == 32_768 and cut[0]["items_parsed"] == 1
    assert not journal.of("spec_obligations_salvaged")
    assert journal.of("spec_obligations_extract")[-1]["outcome"].endswith("_truncated")
    assert state[spec.STATE_KEY].model_extraction_succeeded is False


@pytest.mark.parametrize("raw", ["0", "-5", "abc", "1.5", "", " "])
def test_malformed_budget_is_refused(monkeypatch, raw: str) -> None:
    monkeypatch.setenv(spec.MAX_TOKENS_ENV, raw)
    provider = ScriptedProvider(_choice(json.dumps(COMPLETE), "stop"))
    with pytest.raises(ValueError, match=spec.MAX_TOKENS_ENV):
        _extract(provider, Journal())
    assert provider.bodies == []


def test_hero_output_budget_does_not_bound_this_call(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_HERO_OUTPUT_TOKENS", "4000")
    monkeypatch.setenv(spec.MAX_TOKENS_ENV, "32768")
    budgets: list[int] = []

    def provider(body, **_):
        budgets.append(int(body["max_tokens"]))
        return _choice(json.dumps(COMPLETE), "stop")

    runtime = type("R", (), {"journal": Journal()})()
    react_repair._extract_spec_obligation_rows(TASK, __import__("pathlib").Path("."), runtime, provider)
    assert budgets == [32_768]
