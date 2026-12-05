"""Spec obligation extraction stays bounded (a live run: one side call ran 1025 s,
21,737 completion tokens, then failed on "kind must be one of api, atomicity, ..." and retried
the whole generation before turn 1)."""
from __future__ import annotations

import json

from stateframe.engine import kernel_spec_obligations as spec
from stateframe.engine.probes import react_repair


class Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


def _row(identifier: str, clause: str, kind: str) -> dict[str, object]:
    return {"id": identifier, "clause": clause, "obligation": f"Rule {clause} holds.",
            "check": f"Assert rule {clause}.", "depends_on": [], "files": [], "kind": kind}


TASK = "1. Admins may grant access.\n2. Denied requests are audited."


def test_unknown_kind_is_mapped_to_behavior_without_a_second_generation() -> None:
    journal = Journal()
    calls: list[int] = []
    payload = [_row("O1", "1", "security"), _row("O2", "2", "persistence")]

    result = spec.extract_spec_obligations(
        TASK, call=lambda _p, max_tokens: (calls.append(max_tokens), json.dumps(payload))[1],
        window=65_536, cap=40_000, journal=journal)

    assert len(calls) == 1, "one bad enum value must not regenerate the whole answer"
    assert [row.kind for row in result] == ["behavior", "persistence"]
    kinds = [kind for kind, _ in journal.events]
    assert "spec_obligations_parse_failed" not in kinds
    coerced = [fields for kind, fields in journal.events if kind == "spec_obligations_kind_coerced"]
    assert coerced and coerced[0]["count"] == 1
    assert journal.events[-1][1]["outcome"] == "model"


def test_output_is_capped_far_below_the_hero_output_budget() -> None:
    calls: list[int] = []
    replies = iter(("not json", json.dumps([_row("O1", "1", "behavior"), _row("O2", "2", "error")])))

    spec.extract_spec_obligations(
        TASK, call=lambda _p, max_tokens: (calls.append(max_tokens), next(replies))[1],
        window=65_536, cap=40_000, journal=Journal())

    # the parse-failure retry keeps the first budget; it never shrinks
    assert calls == [spec.MAX_OUTPUT_TOKENS, spec.MAX_OUTPUT_TOKENS]
    assert spec.MAX_OUTPUT_TOKENS <= 6_000


def test_host_side_calls_are_never_doubled_by_the_decide2_length_retry() -> None:
    bodies: list[dict[str, object]] = []

    def choose(body, *, side_call_contract=None):
        bodies.append(dict(body))
        return {"finish_reason": "length", "message": {"content": "[{"}}

    react_repair._decide2_length_retry(choose, {"max_tokens": 6_000}, Journal(),
                                       side_call_contract=object())
    assert len(bodies) == 1


def test_cut_array_keeps_complete_rows_without_a_retry() -> None:
    """rc2 webhook: the reply hit max_tokens mid-object twice (6000 + 3000 tokens, 213 s), both
    discarded. Complete rows are kept and the missing clauses use the sentence fallback."""
    journal = Journal()
    calls: list[int] = []
    whole = json.dumps([_row("O1", "1", "behavior")])
    cut = whole[:-1] + ', {"id": "O2", "clause": "2", "obligation": "Denied requ'

    result = spec.extract_spec_obligations(
        TASK, call=lambda _p, max_tokens: (calls.append(max_tokens), cut)[1],
        window=65_536, cap=40_000, journal=journal)

    # the cut first reply is kept, never regenerated; only the short coverage-repair ask may follow
    assert calls and set(calls) == {spec.MAX_OUTPUT_TOKENS}, calls
    assert result[0].obligation == "Rule 1 holds."
    assert {row.clause for row in result} >= {"1", "2"}          # clause 2 from the sentence fallback
    salvaged = [fields for kind, fields in journal.events if kind == "spec_obligations_salvaged"]
    assert salvaged and salvaged[0]["count"] == 1
