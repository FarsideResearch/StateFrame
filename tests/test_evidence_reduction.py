"""Conflicting receipts must not establish checkpoint or coverage readiness."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kernel_aha10_honest_loop import _digest as _witness_digest
from kernel_candidate_checkpoint_store import ProductManifest
from kernel_candidate_preservation import (
    Candidate,
    CheckDefinition,
    CheckInventory,
    PreservationReducer,
    eligible_fallback,
    evidence_dominates,
    evidence_vector,
    recoverable,
)
from kernel_clause_discriminator import covered_requirement_ids
from kernel_fl_checkpoint_capture import _public_state
from kernel_gap_surface_coverage import SWITCH, SurfaceBinding, reduce_coverage
from kernel_green_coherence import terminal_status
from kernel_readiness_authority import decide
from kernel_stateframe_f4 import _reduce_status
from kernel_verdict import CONFLICT, SATISFIED, evaluate_required_tests


CHECK = CheckDefinition("check-api", "definition", "default")
INVENTORY = CheckInventory((CHECK,))


@pytest.fixture
def captures():
    reducer = PreservationReducer("run", "task")
    manifests = [ProductManifest.from_mapping({"api.py": f"status = {i}"}) for i in range(4)]
    candidates = [reducer.observe_settled_mutation(f"edit-{i}", before, after)
                  for i, (before, after) in enumerate(zip(manifests, manifests[1:]))]
    return reducer, candidates


def _record_check(reducer: PreservationReducer, candidate: Candidate, result: str, *,
                  execution: str = "first", definition: CheckDefinition = CHECK) -> None:
    reducer.record_check({
        "check_id": definition.check_id,
        "definition_hash": definition.definition_hash,
        "environment_id": definition.environment_id,
        "candidate_digest": candidate.revision,
        "run_id": candidate.run_id,
        "task_id": candidate.task_id,
        "result": result,
        "execution_id": execution,
        "observation_count": 1,
    })


@pytest.mark.parametrize("outcomes", [("PASS", "FAIL"), ("FAIL", "PASS")])
@pytest.mark.parametrize("same_execution", [False, True])
def test_checkpoint_rejects_same_revision_pass_fail(captures, outcomes, same_execution):
    reducer, (clean, conflicting, current) = captures
    _record_check(reducer, clean, "PASS")
    for i, outcome in enumerate(outcomes):
        _record_check(reducer, conflicting, outcome, execution="first" if same_execution else f"run-{i}")
    receipts = reducer.state.receipts

    assert eligible_fallback(current, INVENTORY, [clean, conflicting], receipts) == clean
    assert not recoverable(conflicting, receipts, INVENTORY)
    assert evidence_vector(conflicting, receipts, INVENTORY) == ((CHECK.check_id, "FAIL"),)
    assert {row.result for row in receipts if row.candidate_digest == conflicting.revision} == {"PASS", "FAIL"}
    restored = PreservationReducer.from_snapshot(reducer.export(), reducer.store)
    _record_check(restored, conflicting, outcomes[0], execution="first" if same_execution else "run-0")
    assert restored.state.receipts == receipts
    assert not recoverable(conflicting, restored.state.receipts, INVENTORY)


@pytest.mark.parametrize("recorded_missing", [False, True])
def test_checkpoint_missing_evidence_ranks_below_known_failure(captures, recorded_missing):
    reducer, (failed, missing, _) = captures
    _record_check(reducer, failed, "FAIL")
    if recorded_missing:
        _record_check(reducer, missing, "MISSING")
    receipts = reducer.state.receipts

    assert evidence_vector(missing, receipts, INVENTORY) == ((CHECK.check_id, "UNKNOWN"),)
    assert evidence_dominates(failed, missing, receipts, INVENTORY) is True
    assert evidence_dominates(missing, failed, receipts, INVENTORY) is False
    assert not recoverable(missing, receipts, INVENTORY)


def test_checkpoint_requires_each_current_check_to_pass(captures):
    reducer, (old, current, _) = captures
    other = CheckDefinition("check-storage", "storage-definition", "default")
    inventory = CheckInventory((CHECK, other))
    _record_check(reducer, old, "FAIL")
    _record_check(reducer, current, "PASS")

    assert not recoverable(current, reducer.state.receipts, inventory)
    _record_check(reducer, current, "PASS", definition=other)
    assert recoverable(current, reducer.state.receipts, inventory)


def _surface_receipt(status: str, *, surface: str = "api", revision: str = "current") -> dict[str, str]:
    return {
        "requirement_id": "clause",
        "surface_id": surface,
        "revision": revision,
        "status": status,
        "receipt_id": f"{surface}-{status.lower()}",
    }


@pytest.mark.parametrize("outcomes", [("PASS", "FAIL"), ("FAIL", "PASS")])
def test_coverage_blocks_same_clause_surface_pass_fail(monkeypatch, outcomes):
    monkeypatch.setenv(SWITCH, "on")
    binding = SurfaceBinding("clause", "api", "Return the expected status")
    report = reduce_coverage([binding], [_surface_receipt(status) for status in outcomes],
                             current_revision="current")

    assert report.decision == "BLOCKED"
    assert not report.done_allowed
    assert report.next_surface == "api"
    row, = report.rows
    assert row.status == "CONTRADICTED"
    assert row.evidence_id == "api-fail"


def test_coverage_requires_passing_evidence_for_each_current_surface(monkeypatch):
    monkeypatch.setenv(SWITCH, "on")
    bindings = [SurfaceBinding("clause", surface, "Return the expected status")
                for surface in ("api", "storage")]
    receipts = [_surface_receipt("PASS"), _surface_receipt("FAIL", revision="old")]

    missing = reduce_coverage(bindings, receipts, current_revision="current")
    assert missing.decision == "UNRESOLVED"
    assert not missing.done_allowed
    assert missing.next_surface == "storage"

    failed = reduce_coverage(bindings, [*receipts, _surface_receipt("FAIL", surface="storage")],
                             current_revision="current")
    assert failed.decision == "BLOCKED"
    assert not failed.done_allowed

    passed = reduce_coverage(bindings, [*receipts, _surface_receipt("PASS", surface="storage")],
                             current_revision="current")
    assert passed.done_allowed


def test_coverage_cannot_verify_a_pass_without_an_evidence_id(monkeypatch):
    monkeypatch.setenv(SWITCH, "on")
    binding = SurfaceBinding("clause", "api", "Return the expected status")
    unbound_pass = {**_surface_receipt("PASS"), "receipt_id": None}

    report = reduce_coverage([binding], [unbound_pass], current_revision="current")
    assert not report.done_allowed
    assert reduce_coverage([binding], [_surface_receipt("PASS"), unbound_pass],
                           current_revision="current").done_allowed


@pytest.mark.parametrize("outcomes", [("PASS", "FAIL"), ("FAIL", "PASS")])
def test_done_clause_coverage_keeps_same_check_pass_fail_open(outcomes):
    ledger = {"requirements": [{"id": "clause", "check_refs": ["check-api"]}]}
    receipts = [{"check_id": "check-api", "status": status, "revision": "current",
                 "execution": "EXECUTED", "assertion_reached": True} for status in outcomes]

    assert covered_requirement_ids(ledger, receipts, current_revision="current") == frozenset()
    passing = {**receipts[0], "status": "PASS"}
    stale_failure = {**receipts[0], "status": "FAIL", "revision": "old"}
    skipped_failure = {**receipts[0], "status": "FAIL", "execution": "SKIPPED"}
    assert covered_requirement_ids(ledger, [passing, stale_failure, skipped_failure],
                                   current_revision="current") == frozenset({"clause"})


def test_done_clause_coverage_requires_host_proof_of_a_witness_failure():
    ledger = {"requirements": [{"id": "clause", "check_refs": ["check-api"]}]}
    passed = {"check_id": "check-api", "status": "PASS", "revision": "current"}
    witness = {
        "receipt_id": "witness", "check_identity": "check", "oracle_identity": "oracle",
        "source_unit_handle": "api.py", "revision": "current", "clause_id": "clause",
        "input": [], "observation": 400, "parent_identity": "old", "candidate_identity": "current",
        "reachable": True, "immutable": True, "solver_authored": True,
        "status": "FAIL", "result": "FAIL", "certifies_clause": False,
    }
    witness["integrity_digest"] = _witness_digest(witness)
    assert covered_requirement_ids(ledger, [passed], [witness],
                                   current_revision="current") == frozenset({"clause"})

    host_keys = ("receipt_id", "check_identity", "oracle_identity", "source_unit_handle",
                 "revision", "parent_identity", "candidate_identity", "clause_id")
    host_record = {key: witness[key] for key in host_keys}
    ledger["execution_store"] = {"witness": {**host_record, "status": "PASS"}}
    assert covered_requirement_ids(ledger, [passed], [witness],
                                   current_revision="current") == frozenset({"clause"})

    ledger["execution_store"] = {"witness": witness}
    assert covered_requirement_ids(ledger, [passed], [witness],
                                   current_revision="current") == frozenset()
    assert covered_requirement_ids(ledger, [passed, witness],
                                   current_revision="current") == frozenset()


@pytest.fixture
def public_check_evidence():
    selector = "test_api.py"
    binding = {"product_revision": "current"}
    base = {"producer": "test_subprocess", "kind": "test_subprocess_completed",
            "selectors": [selector], "binding": binding, "after_binding": binding,
            "binding_stable": True}
    failed = {**base, "receipt_id": "failed", "sequence": 1, "exit_code": 1}
    passed = {**base, "receipt_id": "passed", "sequence": 2, "exit_code": 0}
    return selector, binding, failed, passed


def test_required_test_verdict_cannot_go_green_over_a_current_failure(public_check_evidence):
    selector, binding, failed, passed = public_check_evidence
    verdict = evaluate_required_tests({"binding": binding}, [selector], [failed, passed])
    assert verdict.state == CONFLICT
    frame = {"binding": binding, "required_public_checks": [selector]}
    status = terminal_status(frame=frame, receipts=[failed, passed])
    assert status.state == "BLOCKED"
    assert not decide(status).done_allowed

    old = {"product_revision": "old"}
    stale_failure = {**failed, "binding": old, "after_binding": old}
    verdict = evaluate_required_tests({"binding": binding}, [selector], [stale_failure, passed])
    assert verdict.state == SATISFIED


def test_checkpoint_export_does_not_project_conflict_or_missing_evidence_as_pass(public_check_evidence):
    selector, binding, failed, passed = public_check_evidence
    runtime = SimpleNamespace(binding=lambda: binding, required_public_selectors=lambda: (selector,),
                              last_test_exit=0, test_receipts=[failed, passed])

    assert _public_state(runtime, "done", "")["public_checks"]["state"] == "FAILED"
    runtime.test_receipts = []
    assert _public_state(runtime, "done", "")["public_checks"]["state"] == "UNKNOWN"
    runtime.test_receipts = [passed]
    assert _public_state(runtime, "done", "")["public_checks"]["state"] == "PASSED"


def test_f4_status_already_reports_conflicting_current_evidence():
    state, evidence, _ = _reduce_status([
        {"state": "PASSED", "revision": "current"},
        {"state": "FAILED", "revision": "current"},
        {"state": "PASSED", "revision": "old"},
    ], "current")

    assert state == "CONFLICT"
    assert [row["state"] for row in evidence] == ["PASSED", "FAILED"]
