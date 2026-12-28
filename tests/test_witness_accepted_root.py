"""Restore the witness rail and verify root freshness at canonical acceptance."""

from __future__ import annotations

import hashlib
import json

import kernel_first_green_disclosure as disclosure
import kernel_measurement as measurement
import kernel_witness_execution as execution
import pytest
import test_witness_accepted_delivery as transport
from kernel_stateframe_resume import (
    capture_owner_restore,
    restore_owner_state,
    validate_owner_restore,
)

attempt = transport.attempt


def _restore(case):
    capture, runtime, body, journal, _, product, verdict = case
    original = runtime._blind_witness_state
    manifest = capture_owner_restore(runtime)
    restored = validate_owner_restore(json.loads(json.dumps(manifest)))
    restore_owner_state(runtime, restored)
    rail = runtime._blind_witness_state
    assert rail == original and rail is not original
    assert id(rail) not in execution._EXECUTED_ROOTS
    runtime.owner.root = product.parent
    return capture, runtime, body, journal, rail["witness_execution"], product, verdict


@pytest.mark.parametrize("condition", ["current", "tree-changed", "missing-root", "unreadable-root"])
def test_accepted_witness_rechecks_restored_rail_root(attempt, monkeypatch, condition, record_property):
    restored = _restore(attempt)
    capture, runtime, _, journal, state, product, verdict = restored
    wires = []

    def reply(current, wire, *_args, **_kwargs):
        assert current is capture and wire == capture.qualified_request.wire
        assert b"This check fails on the current tree" in wire
        assert not state["delivered"]
        wires.append(wire)
        if condition == "tree-changed":
            product.write_text("def price():\n    return 2\n", encoding="utf-8")
        elif condition == "missing-root":
            runtime.owner.root = None
        elif condition == "unreadable-root":
            runtime.owner.root = product.parent / "missing-workspace"
        return transport.REPLY

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    assert transport._send(restored) == json.loads(transport.REPLY)["choices"][0]
    (wire,) = wires
    record_property("wire_sha256", hashlib.sha256(wire).hexdigest())
    submitted, = transport._events(journal, "request_submitted")
    accepted, = transport._events(journal, "response_received")
    assert accepted["transport_attempt_id"] == submitted["event_id"]
    assert id(runtime._blind_witness_state) not in execution._EXECUTED_ROOTS
    deliveries = transport._events(journal, "witness_red_delivered")
    if condition == "current":
        delivered, = deliveries
        assert delivered["receipt_id"] == verdict.receipt_id
        assert delivered["response_event_id"] == accepted["event_id"]
        assert state["delivered"] == {verdict.receipt_id: capture.request_id}
        assert set(state["pending_repairs"]) == {verdict.receipt_id}
    else:
        assert not deliveries and not state["delivered"] and not state.get("pending_repairs")
        assert execution.pending_product_reds(runtime, scheduled=True) == (verdict,)


@pytest.mark.parametrize("partial_metadata", [False, True])
def test_direct_witness_helper_preserves_legacy_root_behavior(attempt, partial_metadata):
    _, runtime, _, journal, state, _, verdict = _restore(attempt)
    runtime.owner.root = None
    body = {"messages": [{"role": "user", "content": "Continue."}]}
    reds = disclosure.carry_witness_reds(runtime, body["messages"], call_purpose="ORDINARY")
    assert [red for red, _ in reds] == [verdict]
    delivery_args = {"transport_attempt_id": "incomplete-join"} if partial_metadata else {}
    disclosure.settle_witness_reds(runtime, journal, reds, json.dumps(body).encode(), body,
                                   "legacy-direct", **delivery_args)
    delivered, = transport._events(journal, "witness_red_delivered")
    assert "transport_attempt_id" not in delivered and "response_event_id" not in delivered
    assert state["delivered"] == {verdict.receipt_id: "legacy-direct"}


@pytest.mark.host_sandbox
@pytest.mark.parametrize("unchanged", [True, False], ids=["cached-red", "rechecked-green"])
def test_restored_witness_rebinds_before_normal_preparation(attempt, monkeypatch, unchanged):
    _, runtime, _, journal, _, product, _ = attempt
    root = product.parent
    rail = runtime._blind_witness_state
    binding = execution.atom_checks(rail)["O1"]
    rail["blind_witnesses"] = {"O1": {
        "decomp_atom": "O1", "path": binding["path"], "sha256": binding["sha256"],
        "status": "authored", "source": transport.WITNESS_SOURCE.decode(),
    }}
    rail.pop("witness_execution")
    original, = execution.execute_current(root, rail, journal)
    assert original.outcome == "product_red"

    restored = _restore((*attempt[:-1], original))
    capture, _, _, _, _, _, _ = restored
    rail = runtime._blind_witness_state
    previous_execution_count = len(transport._events(journal, "witness_executed"))
    if not unchanged:
        product.write_text("def price():\n    return 2\n", encoding="utf-8")
    latest, = execution.execute_current(root, rail, journal)
    assert execution._EXECUTED_ROOTS[id(rail)] == root
    assert len(transport._events(journal, "witness_executed")) == previous_execution_count + int(not unchanged)
    assert latest.outcome == ("product_red" if unchanged else "pass")
    assert (latest == original) is unchanged

    def reply(_capture, wire, *_args, **_kwargs):
        assert (b"This check fails on the current tree" in wire) is unchanged
        return transport.REPLY

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    assert transport._send(restored) == json.loads(transport.REPLY)["choices"][0]
    assert len(transport._events(journal, "response_received")) == 1
    assert len(transport._events(journal, "witness_red_delivered")) == int(unchanged)
    expected = {original.receipt_id: capture.request_id} if unchanged else {}
    assert rail["witness_execution"]["delivered"] == expected
