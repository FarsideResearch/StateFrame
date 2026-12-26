"""A sentence can occur independently in several parts of a task."""
from __future__ import annotations

import json
from types import SimpleNamespace

import kernel_requirement_accounting as accounting
import pytest
from kernel_spec_obligations import source_for_quote, spec_record
from kernel_spec_sources import DOCUMENTS_MARKER

RULE = "Keep the original format."
SCOPES = ("# Réception", "# Transmission")


def _document(headings: tuple[str, ...]) -> str:
    body = "".join(f"{heading}\n{RULE}\n" for heading in headings)
    return f"Use the format rules.\n\n{DOCUMENTS_MARKER}\n=== docs/format.md ({len(body.encode())} bytes) ===\n{body}"


TEXT = _document(SCOPES)


def _row(at: int | None) -> dict[str, object]:
    source: dict[str, object] = {"quote": RULE}
    if at is not None:
        source.update(start=at, end=at + len(RULE))
    return {"source": source}


def _plan(text: str, rows: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch) -> accounting.Plan:
    monkeypatch.setenv(accounting.SWITCH, "on")
    state = {"spec": spec_record(text), "obligations": rows}
    runtime = SimpleNamespace(_spec_obligation_extraction_state={"spec_obligations": state})
    return accounting.plan(runtime)


def test_two_document_sections_keep_both_locations_under_one_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _row(TEXT.index(RULE))
    last = _row(TEXT.rindex(RULE))
    plan = _plan(TEXT, [last, first, last], monkeypatch)
    assert plan.found is not None
    assert plan.found.gaps == ()
    block = plan.render(plan.rungs[0])
    assert block is not None
    assert block.count(RULE) == 1 and "- T2" not in block
    assert 'docs/format.md § Réception' in block and 'docs/format.md § Transmission' in block
    assert accounting.GAP_PREFIX not in block
    assert json.loads(next(line[6:] for line in block.splitlines() if line.startswith("- T1: "))) == RULE


def test_duplicate_source_is_still_only_one_section() -> None:
    first = _row(TEXT.index(RULE))
    found = accounting.extraction(TEXT, [first, first])
    assert found.gaps == ("docs/format.md § Transmission",)
    assert len(found.items) == 1


@pytest.mark.parametrize("at", [None, -1, 2])
def test_ambiguous_search_is_not_a_placement(at: int | None) -> None:
    found = accounting.extraction(TEXT, [_row(at)])
    assert found.gaps == ("docs/format.md § Réception", "docs/format.md § Transmission")
    block = accounting.render(found)
    assert "ambiguous" in block and block.count(RULE) == 1


def test_real_clause_placement_reaches_two_distinct_owners(monkeypatch: pytest.MonkeyPatch) -> None:
    task = f"1. Import\n{RULE}\n2. Export\n{RULE}\n3. Leave other clients unchanged."
    rows = [{"source": source_for_quote(task, RULE, fallback_clause=label)} for label in ("1", "2")]
    plan = _plan(task, rows, monkeypatch)
    assert plan.found is not None
    assert plan.found.gaps == ("clause 3",)
    block = plan.render(plan.rungs[0])
    assert block is not None and block.count(RULE) == 1
    assert "clause 1" in block and "clause 2" in block


def test_bad_end_does_not_disambiguate_a_repeated_fragment() -> None:
    offset = TEXT.index(RULE)
    row = {"source": {"quote": RULE, "start": offset, "end": offset + 1}}
    found = accounting.extraction(TEXT, [row])
    assert found.ambiguous == 1
    assert len(found.gaps) == 2
    assert not found.items[0].placements


def test_identical_section_names_remain_separate_and_addressable() -> None:
    text = _document((SCOPES[0], SCOPES[0]))
    offsets = (text.index(RULE), text.rindex(RULE))
    found = accounting.extraction(text, [_row(i) for i in offsets])
    assert not found.gaps
    assert len(found.parts) == 2
    block = accounting.render(found)
    assert block.count(RULE) == 1
    for at in offsets:
        assert f"character {at}" in block
        assert text[at:at + len(RULE)] == RULE


def test_malformed_document_envelope_cannot_establish_two_scopes() -> None:
    text = TEXT.replace(SCOPES[1], SCOPES[0])
    found = accounting.extraction(text, [_row(text.index(RULE)), _row(text.rindex(RULE))])
    assert not found.parts
    assert "T1 occurs in" not in accounting.render(found)


def test_extra_locations_cannot_evict_later_items(monkeypatch: pytest.MonkeyPatch) -> None:
    other = "Keep the error code."
    text = TEXT.replace("Use the format rules.", other)
    rows = [_row(text.index(RULE)), _row(text.rindex(RULE)), {"source": {"quote": other, "start": 0}}]
    found = accounting.extraction(text, rows)
    cap = sum(len(line.encode()) + 1 for line in accounting.item_lines(found))
    monkeypatch.setattr(accounting, "MAX_ITEM_BYTES", cap)
    block = accounting.render(found)
    assert f'- T2: "{other}"' in block
    assert "source locations omitted" in block
    assert "not shown" not in block


def test_source_aliases_follow_the_visible_item_only() -> None:
    rows = [{"source": {"quote": "Use the format rules."}}, _row(TEXT.index(RULE)), _row(TEXT.rindex(RULE))]
    found = accounting.extraction(TEXT, rows)
    assert found.gaps == ()
    block = accounting.render(found, limit=1)
    assert "1 more item is not shown" in block
    assert "§" not in block and RULE not in block


def test_real_wire_preserves_the_contexts_until_the_first_product_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    import kernel_done_readiness_authority
    import kernel_wire_truth_facts as facts

    monkeypatch.setattr(kernel_done_readiness_authority, "cached_decision", lambda _runtime: None)
    monkeypatch.setenv(accounting.SWITCH, "on")
    receipts: list[dict[str, str]] = []
    state = {"spec": spec_record(TEXT), "obligations": [_row(TEXT.index(RULE)), _row(TEXT.rindex(RULE))]}
    runtime = SimpleNamespace(_spec_obligation_extraction_state={"spec_obligations": state},
                              binding=lambda: {"product_revision": "candidate"},
                              owner=SimpleNamespace(_receipts=receipts, current_step=1))

    def request(n: int) -> str:
        context = facts.capture_context(SimpleNamespace(request_id=f"r{n}"), runtime, {"tools": [{"name": "edit"}]})
        messages = facts.add_fact_messages({"messages": []}, context)["messages"]
        return "\n".join(message["content"] for message in messages)

    wire = request(1)
    assert "T1 occurs in" in wire and accounting.GAP_PREFIX not in wire
    assert "§ Réception" in wire and "§ Transmission" in wire
    receipts.append({"kind": "edit", "result_class": "APPLIED", "target_path": "app/conversion.py"})
    assert accounting.BLOCK_OPEN not in request(2)
