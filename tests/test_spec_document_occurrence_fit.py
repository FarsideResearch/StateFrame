"""Fit real extracted document locations into a certified main request."""
from __future__ import annotations

import json

import kernel_requirement_accounting as accounting
import pytest
from kernel_final_wire_allocation import build_qualified_request
from kernel_request_evidence_closure import SpanNeed
from kernel_request_source_window import source_revision
from kernel_working_set_proof import verify_certificate
from test_read_admission_qualification import seal_fixture
from test_spec_document_occurrences import (
    FRAGMENT,
    LABELS,
    RULES,
    SHARED,
    TASK,
    _document,
    _extract,
)
from test_spec_sources_extraction import _row


def _wire(root, monkeypatch, state, cap):
    root.mkdir()
    with monkeypatch.context() as patch:
        capture, runtime, body, plan, _, _ = seal_fixture(
            root, patch, wire_truth=True, task_text=TASK, identity_content={"case": "documents"})
        path, source = "table.py", "COLUMN = 0\n"
        (root / path).write_text(source)
        unit = SpanNeed(path, 1, 1, "target", "original source", 0).as_dict()
        unit["unit_handle"] = "column:1"
        plan.update(paths=[path], units=[unit], source_contents={path: source},
                    revisions={path: source_revision(source)})
        runtime.owner.current_step = 1
        runtime._spec_obligation_extraction_state = state
        patch.setattr("kernel_request_budget.HARD_MAX_REQUEST_BYTES", cap)
        patch.setattr("kernel_read_admission.request_byte_cap", lambda: cap)
        record = build_qualified_request(capture, runtime, body, endpoint="http://local/v1", key="")
        record.validate(capture, runtime)
        assert verify_certificate(record.wire, capture._working_set_certificate)
        assert len(record.wire) <= cap
        value = json.loads(record.wire)
        content = "\n".join(entry["content"] for entry in value["messages"])
        assert TASK in content
        # The carried reply follows the requirement block on the wire.
        assert content.count(accounting.BLOCK_OPEN) == content.count(accounting.BLOCK_CLOSE) == 1
        start = content.index(accounting.BLOCK_OPEN)
        end = content.index(accounting.BLOCK_CLOSE, start) + len(accounting.BLOCK_CLOSE)
        carried = accounting.CARRY_KEY in state
        assert content.count(accounting.CARRY_OPEN) == content.count(accounting.CARRY_CLOSE) == int(carried)
        assert content.count("Check column order.") == int(carried)
        if carried:
            assert content.startswith("\n" + accounting.CARRY_OPEN + "\n", end)
            stop = content.index(accounting.CARRY_CLOSE, end) + len(accounting.CARRY_CLOSE)
            assert "\nCheck column order.\n" in content[end:stop]
            end = stop
        block = content[start:end]
        return len(record.wire), block, value["tools"]


@pytest.mark.parametrize("carry", [False, True])
def test_document_locations_yield_before_quotes_or_carry(tmp_path, monkeypatch, carry):
    monkeypatch.setenv("STATEFRAME_SPEC_SOURCES", "on")
    monkeypatch.setenv("STATEFRAME_SPEC_EXTRACTION_GUARDS", "on")
    monkeypatch.setenv("STATEFRAME_WIRE_TRUTH_GATE", "on")
    monkeypatch.setenv(accounting.SWITCH, "on")
    answers = [[_row("O1", SHARED, SHARED), _row("O2", rule, FRAGMENT)] for rule in RULES]
    _, _, runtime = _extract(tmp_path, _document(), answers)
    if carry:
        accounting.store_carry(runtime, accounting.carry_record(
            cause="no_action", reasoning="", note_tail_bytes=0, reply="Check column order."))
    state = runtime._spec_obligation_extraction_state
    size, full, tools = _wire(tmp_path / "full", monkeypatch, state, 12_000)
    assert full.count(SHARED) == 1 and "T1 occurs in" in full
    assert all(s in full for s in (*LABELS, *RULES))
    assert (accounting.CARRY_OPEN in full) == carry
    plain_size, plain, tight_tools = _wire(tmp_path / "tight", monkeypatch, state, size - 1)
    assert plain == "\n".join(line for line in full.split("\n") if "occurs in" not in line)
    assert tools == tight_tools and accounting.GAP_PREFIX not in plain
    assert _wire(tmp_path / "exact", monkeypatch, state, plain_size) == (plain_size, plain, tools)
