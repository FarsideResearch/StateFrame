"""A refused behavior proposal exposes only the decision, never the host record."""

import json
from copy import deepcopy
from types import SimpleNamespace

import kernel_behavior_witness as witness
import pytest
from kernel_bolt import KernelBolt


@pytest.mark.parametrize("settle", ["off", "on"])
@pytest.mark.parametrize("reason", [
    "entrypoint_unknown_attribute", "literal_provenance_missing", "vacuous_input",
    "clause_not_in_public_brief",
])
def test_refusal_keeps_the_private_record_out_of_the_public_reply(tmp_path, monkeypatch, settle, reason):
    monkeypatch.setenv(witness.REFUSAL_SETTLE_ENV, settle)
    host = SimpleNamespace(
        binding=lambda: {"authorization_scope": "host scope", "policy_identity": "host policy"},
        current_request_id="internal request", behavior_witness_records=[],
    )
    bolt = KernelBolt(tmp_path, "", "public", defer_symbols=True)
    record = witness.record_refused_probe(
        host, {"input": {"color": "unvalidated"}, "rationale": "unused"},
        clause_id="color", clause="private clause", reason=reason, bolt=bolt,
    )
    before = deepcopy(record)
    reply = witness.public_probe_refusal_reply(record)
    assert record == before and host.behavior_witness_records == [before]
    if settle == "on":
        assert record["settled"] and record["receipt"]["after_binding"] == host.binding()
    else:
        assert "receipt" not in record and record["revision"] == host.binding()
    prefix = "behavior witness UNRUNNABLE "
    assert reply.startswith(prefix)
    assert json.loads(reply[len(prefix):]) == {
        "clause_id": "color", "reason": reason, "result": "UNRUNNABLE",
        "admitted": False, "executed": False, "certifies_clause": False,
    }
