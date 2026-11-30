"""A lost action-coverage frontier is visible but never ends request construction."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

from kernel_stateframe_call_coverage import bind_index
from kernel_stateframe_capacity import (
    ledger_ids,
    protected_bytes,
    protected_limit,
    validate_coverage,
)
from kernel_stateframe_framefit5 import _serialize_state_message, _state_payload


FIXTURE = (Path(__file__).parent / "fixtures" / "hero_fail_open" /
           "fx-pk1-8163-webhook-sd")


class _ReplayJournal:
    """The small journal surface needed to replay the recorded coverage proof."""

    run_id = "324f1c8158d16d9395c5"
    task_id = "task-efb"
    path = "memory://fx-pk1-8163-webhook-sd"

    def __init__(self, records=()):
        self._lock = RLock()
        self.records = [copy.deepcopy(row) for row in records]

    def receipt_cursor(self):
        return SimpleNamespace(sequence=len(self.records))

    def _borrow_records_since(self, sequence):
        return tuple(row for row in self.records if row["sequence"] > sequence)

    def cached_records_since(self, sequence):
        return self._borrow_records_since(sequence)

    def emit(self, kind, **fields):
        row = {"sequence": len(self.records) + 1, "kind": kind, **fields}
        self.records.append(row)
        return row


def _replay():
    recorded = json.loads((FIXTURE / "requests/0014.json").read_text())
    proof_row = json.loads((FIXTURE / "journal.jsonl").read_text())
    journal = _ReplayJournal([proof_row])
    proof = proof_row["coverage_proof"]
    context = bind_index({
        "covered_call_ids": tuple(proof["added"]),
        "uncovered_call_ids": (),
        "superseded_test_call_ids": (),
        "ledger": {"rows": []},
    }, journal)
    body = {
        "model": "scripted",
        "messages": copy.deepcopy(recorded["messages"]),
        "tools": copy.deepcopy(recorded["tools"]),
        "max_tokens": 1024,
    }
    return body, context, journal, set(proof["added"])


def _state_message(body):
    return next(message for message in body["messages"]
                if str(message.get("content") or "").startswith("[StateFrame]\n"))


def test_send_14_replay_emits_typed_degrade_and_keeps_a_sendable_frame():
    body, context, journal, expected = _replay()
    message = _state_message(body)
    payload, state = _state_payload(message)
    frame = state["framefit5"]

    missing = validate_coverage(frame, context)

    assert missing == expected
    message["content"] = _serialize_state_message(payload)
    _replayed_payload, replayed_state = _state_payload(message)
    omission = replayed_state["framefit5"]["action_ledger"]["coverage_omission"]
    assert omission["kind"] == "framefit_action_coverage_degraded"
    assert protected_bytes(body) <= protected_limit(body)
    assert omission["missing_id_count"] == len(expected)
    assert omission["bytes"] == sum(len(call_id.encode()) for call_id in expected)
    events = [row for row in journal.records
              if row["kind"] == "framefit_action_coverage_degraded"]
    assert len(events) == 1
    assert events[0]["missing_id_count"] == len(expected)
    assert events[0]["bytes"] == omission["bytes"]
    assert "omitted" in omission["notice"]
    assert validate_coverage(replayed_state["framefit5"], context) == expected
    assert len([row for row in journal.records
                if row["kind"] == "framefit_action_coverage_degraded"]) == 1


def test_capacity_pressure_retains_coverage_or_degrades_visibly():
    body, context, _journal, expected = _replay()
    message = _state_message(body)
    payload, state = _state_payload(message)
    frame = state["framefit5"]
    added = {"pressure-call-a", "pressure-call-b"}
    frame["action_ledger"]["unclassified_actions"] = [
        {"call_id": call_id, "kind": "unclassified_tool_action", "tool": "shell",
         "text": "old action detail " + "x" * 5_000}
        for call_id in sorted(added)
    ]
    message["content"] = _serialize_state_message(payload)

    from kernel_stateframe_capacity import fit_protected_frame

    start_size = protected_bytes(body)
    audit = fit_protected_frame(
        body,
        action_context=context,
        max_request_bytes=start_size - 2_000,
    )

    fitted_message = _state_message(body)
    _fitted_payload, fitted_state = _state_payload(fitted_message)
    ledger = fitted_state["framefit5"]["action_ledger"]
    coverage = ledger_ids(ledger, context)
    omission = ledger.get("coverage_omission")
    assert expected | added <= coverage or (
        isinstance(omission, dict)
        and omission.get("kind") == "framefit_action_coverage_degraded"
    )
    assert audit["after"] <= start_size - 2_000
    missing_after_fit = validate_coverage(fitted_state["framefit5"], context)
    assert missing_after_fit == (expected if isinstance(omission, dict) else set())
