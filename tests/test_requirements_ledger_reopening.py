"""A source edit must leave a ledger that can accept and persist the next host result."""
import copy
import json
from types import SimpleNamespace

import kernel_requirements_ledger as ledger
import pytest


def _dirty(keys):
    return SimpleNamespace(dirty_evidence_refs=keys, current_revision="rev2", path="calendar.py")


def test_unrelated_invalidation_keeps_base_shape_and_legacy_empty_history(tmp_path):
    original = ledger.build_ledger("calendar", "Sort events by date.")
    updated, notes = ledger.reopen_dirty_requirements(original, _dirty(["receipt-1"]))
    assert notes == () and updated == original
    for snapshot in (updated, {**updated, "invalidation_events": []}):
        result = ledger.host_record_receipts(snapshot, (), revision="rev2")
        ledger.write_ledger(result, tmp_path / "ledger.json")
        assert json.loads((tmp_path / "ledger.json").read_text()) == result


def test_reopened_source_can_take_next_host_assessment_and_roundtrip(tmp_path):
    original = ledger.build_ledger("calendar", "Sort events by date.")
    req = original["requirements"][0]
    req["assessment"].update(status="satisfied", evidence_ids=["receipt-1"], at_revision="rev1")
    prior = copy.deepcopy(original)
    updated, (note,) = ledger.reopen_dirty_requirements(original, _dirty(["receipt-1"]))
    assert original == prior and "calendar.py" in note
    assert updated["requirements"][0]["assessment"]["status"] == "open"
    assert updated["invalidation_events"][0]["evidence_ids"] == ["receipt-1"]
    same, notices = ledger.reopen_dirty_requirements(updated, _dirty(["receipt-1"]))
    assert same == updated and not notices
    receipt = {"check_id": "calendar-sort", "receipt_id": "sort-recheck", "result": "PASS",
               "execution_status": "EXECUTED", "snapshot_digest": "rev2"}
    recorded = ledger.host_record_receipts(updated, [receipt], revision="rev2")
    assert [(row["id"], row["outcome"]) for row in recorded["receipts"]] == [("sort-recheck", "pass")]
    result = ledger.host_update_assessments(recorded, (), revision="rev2")
    ledger.write_ledger(result, tmp_path / "ledger.json")
    assert json.loads((tmp_path / "ledger.json").read_text()) == result


def test_malformed_invalidation_history_fails_closed():
    original = ledger.build_ledger("calendar", "Sort events by date.")
    malformed = {**original, "invalidation_events": [{"event": "REQUIREMENT_REOPENED", "bogus": True}]}
    with pytest.raises(ledger.LedgerError, match="invalid requirement reopening event"):
        ledger.validate_ledger(malformed)


def test_reopening_metadata_does_not_allow_unknown_assessment_fields():
    jsonschema = pytest.importorskip("jsonschema")
    original = ledger.build_ledger("calendar", "Sort events by date.")
    original["requirements"][0]["assessment"]["extra_untrusted_status"] = "satisfied"
    with pytest.raises(jsonschema.ValidationError, match="extra_untrusted_status"):
        ledger.validate_ledger(original)
