"""Regressions for obligation provenance and live linked-source preparation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from stateframe.engine import kernel_spec_obligations as spec


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


def test_extraction_reanchors_clause_to_quote_offset_and_journals_coverage() -> None:
    task = "1. Keep alpha.\n2. Preserve beta."
    rows = [
        {
            "id": "O1",
            "clause": "1",
            "obligation": "Keep alpha.",
            "check": "assert alpha remains",
            "source": {"quote": "Keep alpha.", "clause": "1"},
        },
        {
            "id": "O2",
            "clause": "2",
            "obligation": "Keep alpha available to clause 2.",
            "check": "assert alpha remains available",
            "source": {"quote": "Keep alpha.", "clause": "2"},
        },
    ]
    journal = _Journal()

    obligations = spec.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: json.dumps(rows),
        window=4096,
        cap=512,
        journal=journal,
    )

    assert obligations[1].clause == "1"
    assert obligations[1].source is not None
    assert obligations[1].source["clause"] == "1"
    assert obligations[-1].clause == "2"

    kind, event = journal.events[-1]
    assert kind == "spec_obligations_extract"
    assert event["coverage"] == {"1": 2, "2": 1}
    source_notes = event["source_notes"]
    assert isinstance(source_notes, list)
    assert any("O2" in note and "corrected" in note for note in source_notes)

    from stateframe.engine.kernel_obligation_ledger import Ledger

    ledger = Ledger(obligations=[item.to_dict() for item in obligations], spec_text=task)
    Ledger.from_state(ledger.to_state(), spec_text=task)


def test_repeated_quote_anchors_each_obligation_to_its_declared_clause() -> None:
    task = "1. Return HTTP 400.\n2. Return HTTP 400."
    quote = "Return HTTP 400."
    rows = [
        {
            "id": f"O{index}", "clause": str(index),
            "obligation": f"Return HTTP 400 for clause {index}.",
            "check": f"assert clause {index} returns HTTP 400",
            "source": {"quote": quote, "clause": str(index)},
        }
        for index in (1, 2)
    ]
    journal = _Journal()

    extracted = spec.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: json.dumps(rows),
        window=4096,
        cap=512,
        journal=journal,
    )

    assert [item.clause for item in extracted] == ["1", "2"]
    assert [item.source["clause"] for item in extracted] == ["1", "2"]
    assert [item.source["start"] for item in extracted] == [
        task.index(quote), task.rindex(quote),
    ]
    assert journal.events[-1][1]["coverage"] == {"1": 1, "2": 1}


def _source_slot(key: str, *, text_length: int, ordinal: int, last_use: int):
    from kernel_read_receipts import ReceiptIdentity, line_digests_with_numbers
    from kernel_working_set_snapshot import SourceSlot

    payload = "x" * text_length + "\n"
    identity = ReceiptIdentity(
        key,
        "sha256:" + "1" * 64,
        1,
        1,
        0,
        len(payload.encode()),
        hashlib.sha256(payload.encode()).hexdigest(),
        None,
    )
    digests, numbers = line_digests_with_numbers(payload, 1)
    return SourceSlot(
        key=key,
        obligation_ids=(key,),
        identity=identity,
        payload=payload,
        page="[read page]\n" + payload,
        line_digests=digests,
        line_numbers=numbers,
        recovery_arguments=json.dumps({"path": key, "start_line": 1, "end_line": 1}).encode(),
        admission_ordinal=ordinal,
        last_use_ordinal=last_use,
        state="RESIDENT",
    )


def test_prepare_candidate_keeps_linked_priority_for_optional_sources() -> None:
    from kernel_working_set_allocator import DEFERRED, FULL
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
    from kernel_working_set_render import render_assignment
    from kernel_working_set_snapshot import PreparationSnapshot

    linked = _source_slot("src/linked.py", text_length=700, ordinal=1, last_use=1)
    recent = _source_slot("src/recent.py", text_length=1100, ordinal=2, last_use=99)
    body = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Task: retain linked source"},
            {"role": "user", "content": "opaque suffix"},
        ],
        "max_tokens": 100,
    }
    snapshot = PreparationSnapshot(
        json.dumps(body).encode(),
        (linked, recent),
        "request",
        2,
        100_000,
        recovery_allowed=False,
    )

    floor = render_assignment(snapshot, {linked.key: DEFERRED, recent.key: DEFERRED})
    linked_only = render_assignment(snapshot, {linked.key: FULL, recent.key: DEFERRED})
    recent_only = render_assignment(snapshot, {linked.key: DEFERRED, recent.key: FULL})
    both = render_assignment(snapshot, {linked.key: FULL, recent.key: FULL})
    linked_cost = len(linked_only.wire) - len(floor.wire)
    recent_cost = len(recent_only.wire) - len(floor.wire)
    # The linked cost fits its half-budget quota; recent fits alone, while both do not.
    source_budget = max(2 * linked_cost, recent_cost)

    assert 0 < linked_cost < recent_cost <= source_budget < len(both.wire) - len(floor.wire)
    candidate_snapshot = replace(snapshot, byte_cap=len(floor.wire) + source_budget)

    result = prepare_candidate(
        candidate_snapshot,
        measure=lambda _wire: (0, 0, "test"),
        linked_keep_first=(linked.key,),
    )

    assert isinstance(result, PreparedCandidate), result
    assignment = dict(result.rendered.certificate.assignment)
    assert assignment[linked.key] == "FULL"
    assert assignment[recent.key] == "DEFERRED"

