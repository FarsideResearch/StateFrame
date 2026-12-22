"""A newly recognized assertion must not displace an ordinary review or repair."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from stateframe.engine import kernel_blind_witness as author
from stateframe.engine import kernel_check_validator as validator

RULE = "The scale function doubles its integer input."
SPEC = "The transform function doubles its integer input. " + RULE
ASYNC = """import asyncio
from numbers_api import transform

def test_O1():
    async def check():
        assert await transform(3) == 6
    asyncio.run(check())
"""
WRONG = """from numbers_api import scale

def test_O2():
    assert scale(3) == 3
"""
RIGHT = WRONG.replace("== 3", "== 6")
FACT = [{"kind": "arithmetic", "expression": "3 + 3"}]


def _reply(verdict: str, **fields: object) -> dict[str, object]:
    arguments = {"verdict": verdict, "reason": "Checked against the specified rule.", **fields}
    tool = {"name": validator.TOOL_NAME, "arguments": json.dumps(arguments)}
    return {"finish_reason": "tool_calls",
            "message": {"tool_calls": [{"type": "function", "function": tool}]}}


YES = _reply("consistent")
FACTS = _reply("cannot_tell", facts_needed=FACT)
NO = _reply("contradicts", document_sentence=RULE, check_line="assert scale(3) == 3")


def _run(root: Path, monkeypatch: pytest.MonkeyPatch, responses, *, slots=40, waves=0, enabled=True):
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv(validator.SWITCH, "on")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")
    monkeypatch.setenv(validator.MAX_CALLS_ENV, "40")
    (root / "numbers_api.py").write_text(
        "async def transform(n):\n    return n * 2\n\ndef scale(n):\n    return n * 2\n")
    obligations = [
        {"id": key, "status": "READY", "blocking_ids": [], "obligation": text,
         "check": "Check the public result.", "source": {"clause": key, "quote": text}}
        for key, text in [("O1", SPEC.split(". ")[0] + "."), ("O2", RULE)]
    ]
    state = {validator.STATE_KEY: {"calls": 40 - slots}}
    requested = []
    sent = []

    def send(body, contract):
        sent.append(body)
        answer = responses[len(sent) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def answer(prompt, limit):
        if "OBLIGATION ID:\nO1\n" in prompt:
            requested.append("O1")
            return ASYNC
        requested.append("O2")
        return WRONG if requested.count("O2") == 1 else RIGHT

    journal = {}
    schedule = author.prepare_witness_authoring_schedule(
        obligations if waves else obligations[:1], spec_text=SPEC, repo_root=root, journal=journal)
    for _ in range(2 if waves == 1 else 1):
        reviewer = validator.build(SPEC, send=send, emit=lambda *args, **kwargs: None, state=state, model="m")
        assert reviewer is not None
        result = author.author_witness_wave(
            schedule, spec_text=SPEC, repo_root=root, call=answer, window=8192, cap=2048,
            journal=journal, max_groups=waves or 1, validator=reviewer if enabled else None)
        assert result["error_type"] is None
    assert not result["pending_ids"]
    assert len(sent) == len(responses)
    assert reviewer.calls_used == 40 - slots + len(sent)
    return requested, {key: (root / path).read_text() for key, path in author.witness_paths(journal).items()}


@pytest.mark.parametrize("waves", [1, 2])
@pytest.mark.parametrize(("slots", "reviews"), [
    (1, [NO]), (2, [FACTS, NO]), (4, [FACTS, NO, FACTS, YES]), (5, [FACTS, FACTS, NO, FACTS, YES]),
    (5, [YES, FACTS, NO, FACTS, YES]),
    (6, [FACTS, YES, FACTS, NO, FACTS, YES]),
])
def test_ordinary_review_and_repair_keep_capacity(tmp_path, monkeypatch, waves, slots, reviews):
    requests, saved = _run(tmp_path, monkeypatch, reviews, slots=slots, waves=waves)
    assert requests == ["O1", "O2", "O2"]
    recovered = slots == 6 or (slots == 5 and reviews[0] == YES)
    assert saved == ({"O1": ASYNC, "O2": RIGHT} if recovered else {"O2": RIGHT})


@pytest.mark.parametrize("responses", [
    [TimeoutError()], [None], [_reply("cannot_tell")], [FACTS, TimeoutError()],
    [FACTS, _reply("consistent", facts_needed=FACT)],
    [_reply("contradicts", document_sentence=SPEC.split(". ")[0] + ".",
            check_line="assert await transform(3) == 6")],
])
def test_no_recovery_without_explicit_confirmation(tmp_path, monkeypatch, responses):
    assert _run(tmp_path, monkeypatch, responses) == (["O1"], {})


@pytest.mark.parametrize(("slots", "enabled"), [(0, True), (40, False)])
def test_no_recovery_without_available_reviewer(tmp_path, monkeypatch, slots, enabled):
    assert _run(tmp_path, monkeypatch, [], slots=slots, enabled=enabled) == (["O1"], {})


def test_reviewed_source_preserved_with_no_second_review(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, [YES], slots=1) == (["O1"], {"O1": ASYNC})


@pytest.mark.parametrize("invalid", [-1, True, 1.5])
def test_reservation_cannot_expand_the_review_budget(monkeypatch, invalid):
    monkeypatch.setenv(validator.SWITCH, "on")
    reviewer = validator.build(SPEC, send=lambda *_: pytest.fail("unexpected send"),
                               emit=lambda *args, **kwargs: None, state={}, model="m")
    assert reviewer is not None
    with pytest.raises(ValueError, match="reserved_calls"):
        reviewer.review("O1", ASYNC, reserved_calls=invalid)
    assert reviewer.calls_used == 0
