"""Repeated source labels must fit after every part of the ordinary request."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import kernel_requirement_accounting as accounting
import kernel_requirement_budget as budget
import pytest
from kernel_final_wire_allocation import build_qualified_request
from kernel_request_evidence_closure import SpanNeed
from kernel_request_source_window import source_revision
from kernel_spec_obligations import source_for_quote, spec_record
from kernel_working_set_proof import verify_certificate
from test_read_admission_qualification import seal_fixture

LINES = (
    "Normalize café names.", "Normalize café names.",
    "Keep station codes.", "Keep station codes.",
    "Check units before conversion.", "Preserve arrival order.",
)
TASK = "\n".join(f"{n}. {line}" for n, line in enumerate(LINES, 1))


def _state() -> dict[str, object]:
    rows = [{"source": source_for_quote(TASK, line, fallback_clause=str(n))}
            for n, line in enumerate(LINES, 1)]
    return {"spec_obligations": {"spec": spec_record(TASK), "obligations": rows}}


def _wire(root: Path, monkeypatch: pytest.MonkeyPatch, cap: int) -> bytes:
    root.mkdir()
    with monkeypatch.context() as patch:
        patch.setenv(accounting.SWITCH, "on")
        patch.setenv("STATEFRAME_WIRE_TRUTH_GATE", "on")
        capture, runtime, body, plan, _, _ = seal_fixture(
            root, patch, wire_truth=True, task_text=TASK, identity_content={"case": "repeat"})
        path, source = "station.py", "METERS = 1\n"
        (root / path).write_text(source)
        unit = SpanNeed(path, 1, 1, "target", "original source", 0).as_dict()
        unit["unit_handle"] = "station:1"
        plan.update(paths=[path], units=[unit], source_contents={path: source},
                    revisions={path: source_revision(source)})
        runtime.owner.current_step = 1
        runtime._spec_obligation_extraction_state = _state()
        patch.setattr("kernel_request_budget.HARD_MAX_REQUEST_BYTES", cap)
        patch.setattr("kernel_read_admission.request_byte_cap", lambda: cap)
        record = build_qualified_request(capture, runtime, body, endpoint="http://local/v1", key="")
        record.validate(capture, runtime)
        assert verify_certificate(record.wire, capture._working_set_certificate)
        assert len(record.wire) <= cap
        return record.wire


def _block(wire: bytes) -> str:
    content = "\n".join(entry["content"] for entry in json.loads(wire)["messages"])
    return content.partition(accounting.BLOCK_OPEN)[2].partition(accounting.BLOCK_CLOSE)[0]


def test_fitted_wire_drops_labels_before_any_requirement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full = _wire(tmp_path / "full", monkeypatch, 12_000)
    assert _block(full).count("occurs in") == 2
    tight = _wire(tmp_path / "tight", monkeypatch, len(full) - 1)
    block = _block(tight)
    assert "occurs in" not in block and accounting.GAP_PREFIX not in block
    assert [line for line in block.splitlines() if line.startswith("- T")] == [
        line for line in _block(full).splitlines() if line.startswith("- T")]
    assert block.count("- T") == len(set(LINES))
    assert json.loads(tight)["tools"] == json.loads(full)["tools"]


@pytest.mark.parametrize("carry", (False, True))
def test_estimate_cannot_skip_the_plain_form(monkeypatch: pytest.MonkeyPatch, carry: bool) -> None:
    monkeypatch.setenv(accounting.SWITCH, "on")
    runtime = SimpleNamespace(_spec_obligation_extraction_state=_state())
    if carry:
        accounting.store_carry(runtime, accounting.carry_record(
            cause="no_action", reasoning="", note_tail_bytes=0, reply="Check each station."))
    current = accounting.plan(runtime)
    enriched = current.render(current.rungs[0])
    assert enriched is not None and "occurs in" in enriched
    pressure = budget.AccountingPressure("frame_ceiling_estimate", excess_chars=len(enriched) + 1)
    fallback = current.render(current.rungs[budget.next_index(current, 0, pressure)])
    assert fallback is not None
    assert fallback == "\n".join(line for line in enriched.splitlines() if "occurs in" not in line)
    assert (accounting.CARRY_OPEN in fallback) == carry


def test_one_owner_gets_no_extra_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(accounting.SWITCH, "on")
    text = "Keep codes.\n\nKeep codes."
    rows = [{"source": {"quote": "Keep codes.", "start": start}} for start in (0, text.rindex("Keep"))]
    state = {"spec": spec_record(text), "obligations": rows}
    runtime = SimpleNamespace(_spec_obligation_extraction_state={"spec_obligations": state})
    assert accounting.plan(runtime).rungs == (("list", None, False), ("note",), accounting.NONE_RUNG)
