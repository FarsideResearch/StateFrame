"""The public refusal preserves valid IDs and a parseable six-field preview."""
import json
from types import SimpleNamespace

import kernel_behavior_witness as witness
import pytest
from kernel_bolt import KernelBolt

PREFIX = "behavior witness UNRUNNABLE "
REASON = "entrypoint_not_public_shape"


@pytest.mark.parametrize(("clause_id", "expected_public_id"), [
    ("obl-000", "obl-000"),
    ("O" + "1" * 64, "O" + "1" * 64),
    ("stale-token-" * 20, ""),
    ("界" * 40, ""),
])
def test_probe_refusal_preview_keeps_decision_and_full_private_record(
        tmp_path, monkeypatch, clause_id, expected_public_id):
    monkeypatch.setenv(witness.REFUSAL_SETTLE_ENV, "on")
    runtime = SimpleNamespace(binding=lambda: {"scope": "current"}, behavior_witness_records=[])
    record = witness.record_refused_probe(
        runtime, {"clause_id": clause_id}, reason=REASON, clause_id=clause_id,
        bolt=KernelBolt(tmp_path, "", "test", defer_symbols=True),
    )

    reply = witness.public_probe_refusal_reply(record)
    assert len(reply) <= 240 and reply.startswith(PREFIX)
    projected = json.loads(reply[len(PREFIX):])
    assert projected == {
        "admitted": False, "certifies_clause": False, "clause_id": expected_public_id,
        "executed": False, "reason": REASON, "result": "UNRUNNABLE",
    }
    assert record == runtime.behavior_witness_records[0]
    assert record["clause_id"] == clause_id and record["settled"]
    assert record["receipt"]["before_binding"] == record["receipt"]["after_binding"]
