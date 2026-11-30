"""Cross-writer source-clause validation for the FX1 obligation ledger."""
from __future__ import annotations

import copy
import json

import pytest

from stateframe.engine import kernel_obligation_ledger as obligation_ledger
from stateframe.engine import kernel_spec_obligations as spec_obligations


class _Journal:
    def append(self, _kind: str, **_fields: object) -> None:
        return None


def test_extraction_reanchor_survives_ledger_apply_and_restore() -> None:
    task = "1. Keep alpha.\n2. Preserve beta."
    rows = [
        {
            "id": "O1",
            "clause": "1",
            "obligation": "Keep alpha.",
            "check": "Verify alpha remains.",
            "source": {"quote": "Keep alpha.", "clause": "1"},
        },
        {
            "id": "O2",
            "clause": "2",
            "obligation": "Keep alpha available to clause 2.",
            "check": "Verify alpha remains available.",
            "source": {"quote": "Keep alpha.", "clause": "2"},
        },
    ]

    extracted = spec_obligations.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: json.dumps(rows),
        window=4096,
        cap=512,
        journal=_Journal(),
    )

    corrected = next(item for item in extracted if item.id == "O2")
    assert corrected.clause == "1"
    assert corrected.source is not None
    assert corrected.source["clause"] == "1"

    ledger = obligation_ledger.Ledger(spec_text=task)
    assert ledger.apply({
        "op": "extracted",
        "obligations": [item.to_dict() for item in extracted],
    })["ok"] is True
    restored = obligation_ledger.Ledger.from_state(ledger.to_state(), spec_text=task)
    assert restored.apply({"op": "source", "id": "O2"})["clause"] == (
        "1. Keep alpha."
    )

    forged = copy.deepcopy(ledger.to_state())
    events = forged["events"]
    assert isinstance(events, list) and events
    extracted_event = events[0]
    assert isinstance(extracted_event, dict)
    event_rows = extracted_event["obligations"]
    assert isinstance(event_rows, list)
    forged_row = next(row for row in event_rows
                      if isinstance(row, dict) and row.get("id") == "O2")
    forged_row["clause"] = "2"
    forged_source = forged_row["source"]
    assert isinstance(forged_source, dict)
    forged_source["clause"] = "2"
    extracted_event["sha256"] = obligation_ledger._event_hash(extracted_event)

    with pytest.raises(ValueError, match="clause"):
        obligation_ledger.Ledger.from_state(forged, spec_text=task)
