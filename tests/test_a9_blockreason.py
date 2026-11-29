"""Allocator refusals through the durable terminal and run summary paths."""
import hashlib
import json
import time
from types import SimpleNamespace

import pytest
from kernel_completion_owner import terminal_result
from kernel_continuation_journal import ContinuationJournal
from kernel_working_set_live import _blocked, _snapshot_failed
from kernel_working_set_prepare import Blocked, Measurement, Trial
from kernel_working_set_shadow import SnapshotFailure
from kernel_working_set_state import WorkingSetState, reconstruct, state_for
from kernel_working_set_stop import (
    MANDATORY_ENVELOPE_REASONS,
    MandatoryEnvelopeProof,
    ReasonCode,
    Suspension,
    WorkingSetSuspended,
    is_suspended_result,
)

from stateframe import runner

_PRE_FREEZE_REASONS = {
    ReasonCode.ACTIVE_OBLIGATION_LIMIT, ReasonCode.SOURCE_SNAPSHOT_UNSTABLE,
    ReasonCode.CAPTURE_BLOB_UNAVAILABLE, ReasonCode.PREPARATION_CONTRACT_FAILURE,
}
_PROVEN_FLOOR = MANDATORY_ENVELOPE_REASONS | {ReasonCode.NO_PROGRESS}
_SNAPSHOT = SimpleNamespace(request_id="unsent-request", due_ordinal=1,
                            snapshot_digest="a" * 64, context_limit=None)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    journal = ContinuationJournal(tmp_path, "allocation-block", {})
    try:
        yield SimpleNamespace(journal=journal)
    finally:
        journal.close()


def _refusal(reason):
    if reason in _PROVEN_FLOOR:
        wire = b'{"messages":[]}'
        breakdown = (("fixed", len(wire)),)
        proof = MandatoryEnvelopeProof(wire, 3, breakdown)
        return Blocked(reason, len(wire), len(wire), 3, breakdown, proof=proof)
    if reason is ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED:
        breakdown = (("fixed_and_layout", 79_579), ("full_source", 59_921),
                     ("deferred_notices", 9_140), ("host_facts", 5_084), ("coverage", 95))
        return Blocked(reason, 153_819, 153_819, 120_913, breakdown)
    if reason is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED:
        trial = Trial("b" * 64, "c" * 64, 80, Measurement(101, 50, "tokenize"),
                      ("prompt_tokens",))
        return Blocked(reason, 60, 80, 100, (("fixed", 60),), trials=(trial,))
    return Blocked(reason, 60, 80, 100, (("fixed", 60),))


def _summarize(tmp_path, result):
    (tmp_path / "engine-result.json").write_text(json.dumps({"result": result}))
    return runner.summarize(tmp_path, time.monotonic())["engine_terminal"]


@pytest.mark.parametrize("reason", tuple(ReasonCode))
def test_allocation_reason_reaches_real_summary(tmp_path, runtime, reason):
    refusal = None if reason in _PRE_FREEZE_REASONS else _refusal(reason)
    with pytest.raises(WorkingSetSuspended) as caught:
        if refusal is None:
            _snapshot_failed(runtime, SnapshotFailure(_SNAPSHOT.request_id, "FixtureError",
                                                      reason.value), request_id=_SNAPSHOT.request_id)
        else:
            _blocked(runtime, _SNAPSHOT, refusal)

    result = terminal_result(runtime, caught.value.outcome())
    terminal = _summarize(tmp_path, result)
    if reason in {ReasonCode.MANDATORY_ENVELOPE_OVER_CAP, ReasonCode.FLOOR_INFEASIBLE, ReasonCode.NO_PROGRESS}:
        terminal_reason = "WORKING_SET_ALLOCATION_BLOCKED"
    elif reason is ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED:
        terminal_reason = "PREPARATION_CONTRACT_FAILURE"
    else:
        terminal_reason = reason.value
    for receipt in (terminal, result):
        assert receipt["allocation_reason_code"] == reason.value
        assert receipt["reason_code"] == terminal_reason
        assert receipt["result"] == "BLOCKED"
        assert receipt["resumable"] is True
        assert receipt["suspension"] == caught.value.suspension.document()
        assert receipt["problems"][0]["suspension"] == receipt["suspension"]
    assert is_suspended_result(result)

    evidence = terminal["suspension"]
    assert evidence.get("preparation_reason", evidence["reason_code"]) == reason.value
    assert evidence["reason_code"] == ("NO_PROGRESS" if terminal_reason == "WORKING_SET_ALLOCATION_BLOCKED"
                                       else terminal_reason)
    assert evidence["cap"] == (refusal.cap if refusal else 0)
    assert "cap_provenance" not in evidence
    assert evidence["floor_bytes"] == (refusal.floor_bytes if refusal else 0)
    assert evidence["section_breakdown"] == (dict(refusal.section_breakdown) if refusal else {})
    assert evidence["trials_ref"]
    if reason in _PROVEN_FLOOR:
        assert evidence["violated_limits"] == ["serialized_bytes"]
        assert evidence["minimum_policy_candidate_ref"]
        assert evidence["proof"]["mandatory_only"] is True
        assert evidence["proof"]["verified"] is True
        assert evidence["proof"]["body_sha256"] == hashlib.sha256(refusal.proof.mandatory_wire).hexdigest()
    else:
        limits = ["prompt_tokens"] if reason is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED else []
        assert evidence["violated_limits"] == limits
        assert evidence["minimum_policy_candidate_ref"] is None
        assert evidence["proof"] is None


def test_binding_cap_provenance_survives_terminal_and_durable_state(tmp_path, runtime):
    provenance = ("calibrated", "transport", "provider_retry", "caller")
    refusal = _refusal(ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED)
    with pytest.raises(WorkingSetSuspended) as caught:
        _blocked(runtime, _SNAPSHOT, refusal, cap_provenance=provenance)

    result = terminal_result(runtime, caught.value.outcome())
    evidence = _summarize(tmp_path, result)["suspension"]
    assert evidence["cap_provenance"] == result["suspension"]["cap_provenance"] == list(provenance)
    assert is_suspended_result(result)
    rows = [json.loads(line) for line in runtime.journal.path.read_bytes().splitlines()]
    blocked, = (row for row in rows if row["kind"] == "working_set_blocked")
    assert blocked["suspension"] == evidence
    saved = json.loads(json.dumps(state_for(runtime).checkpoint()))
    assert WorkingSetState.from_checkpoint(saved).suspension.cap_provenance == provenance
    assert reconstruct(rows).checkpoint() == saved


def test_old_journal_and_nested_summary_round_trip(tmp_path, runtime):
    from kernel_working_set_stop import suspend
    # Old journals predate cap provenance and the source allocator reason.
    proof = _refusal(ReasonCode.MANDATORY_ENVELOPE_OVER_CAP).proof
    legacy = Suspension(ReasonCode.MANDATORY_ENVELOPE_OVER_CAP, "unsent-request", 1,
                        "a" * 64, "b" * 64, ("serialized_bytes",), proof, "minimum-ref",
                        "trials-ref", "increase capacity")
    with pytest.raises(WorkingSetSuspended) as caught:
        suspend(runtime, legacy)
    result = caught.value.outcome()
    result.pop("allocation_reason_code", None)  # A 0.9.8 terminal only has the nested reason.
    evidence = _summarize(tmp_path, result)["suspension"]
    rows = [json.loads(line) for line in runtime.journal.path.read_bytes().splitlines()]
    saved = json.loads(json.dumps(state_for(runtime).checkpoint()))

    assert "cap_provenance" not in evidence
    assert is_suspended_result(result)
    assert "preparation_reason" not in evidence
    for suspension in (Suspension.from_document(evidence), reconstruct(rows).suspension,
                       WorkingSetState.from_checkpoint(saved).suspension):
        assert suspension.cap_provenance == ()
        assert suspension.document() == evidence


def test_raw_preparation_reason_cannot_change_the_typed_suspension(runtime):
    with pytest.raises(WorkingSetSuspended) as caught:
        _blocked(runtime, _SNAPSHOT, _refusal(ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED))
    receipt = caught.value.suspension.document()
    assert receipt["preparation_reason"] == "BYTE_POLICY_DOMAIN_EXHAUSTED"
    with pytest.raises(ValueError, match="invalid allocator reason"):
        Suspension.from_document({**receipt, "preparation_reason": "FLOOR_INFEASIBLE"})


def test_small_context_floor_still_uses_context_exception(runtime, monkeypatch):
    from functools import partial
    from kernel_endpoint_size import resolve_endpoint_size
    from kernel_frame_allocation_capture import FrameFit5ImpossibleMinimum
    from kernel_working_set_live import allocator_context_floor

    size = resolve_endpoint_size({"STATEFRAME_CONTEXT_TOKENS": "16384"})
    # The production classifier accepts an endpoint size. Replacing its global
    # default poisons unrelated modules that import their budgets during this test.
    monkeypatch.setattr("kernel_working_set_live.allocator_context_floor",
                        partial(allocator_context_floor, size=size))
    snapshot = SimpleNamespace(**{**vars(_SNAPSHOT), "context_limit": size.context_tokens})
    wire = b'{"messages":[],"padding":"' + b"x" * 60_000 + b'"}'
    breakdown = (("fixed", len(wire)),)
    proof = MandatoryEnvelopeProof(wire, 10_000, breakdown)
    refusal = Blocked(ReasonCode.FLOOR_INFEASIBLE, len(wire), len(wire), proof.byte_cap,
                      breakdown, proof=proof)
    with pytest.raises(FrameFit5ImpossibleMinimum):
        _blocked(runtime, snapshot, refusal, cap_provenance=("calibrated",))
    assert state_for(runtime).suspension is None
    records = [json.loads(line) for line in runtime.journal.path.read_bytes().splitlines()]
    assert all(row["kind"] != "working_set_blocked" for row in records)
    assert reconstruct(records).suspension is None


@pytest.mark.parametrize("provenance", [None, "caller", {"caller": True}, ["unknown"],
                                        ["caller", "caller"], ["caller", "transport"], [True]])
def test_malformed_cap_provenance_is_rejected(runtime, provenance):
    refusal = _refusal(ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED)
    with pytest.raises(WorkingSetSuspended) as caught:
        _blocked(runtime, _SNAPSHOT, refusal)
    document = caught.value.suspension.document()
    with pytest.raises(ValueError, match="cap provenance"):
        Suspension.from_document({**document, "cap_provenance": provenance})
