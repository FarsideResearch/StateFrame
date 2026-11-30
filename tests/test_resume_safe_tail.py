"""Regression coverage for the real StateFrame census-after-checkpoint tail."""

from __future__ import annotations

from types import SimpleNamespace

import kernel_continuation_restart as restart
import pytest


@pytest.mark.parametrize("create_missing_witness", [False, True])
def test_authenticated_spec_tail_distinguishes_audit_from_witness_state(
    tmp_path, monkeypatch, create_missing_witness,
):
    import kernel_reason_log as reasons
    from kernel_blind_witness import _missing
    from kernel_continuation_journal import ContinuationJournal
    from kernel_host_facts import journal_exposure_manifest
    from probes.react_repair import _BlindWitnessRunJournal

    # Closing the journal flushes its run's reasons. Leave this worker's prior reasons alone.
    monkeypatch.setattr(reasons, "_STATE", reasons._fresh())
    with ContinuationJournal(tmp_path, "spec-tail", {}) as journal:
        checkpoint = journal.emit("continuation_worker_checkpoint", checkpoint_kind="fixture")
        journal_exposure_manifest(journal, {"fact_ids": [], "permission_digest": "fixture"})
        if create_missing_witness:
            state = {}
            _missing(_BlindWitnessRunJournal(state, journal), "O1", "fixture_author_error")
            assert state["blind_witnesses"]["O1"]["status"] == "missing"
        path = journal.path
    with ContinuationJournal.resume(
        path, task_id="spec-tail", manifest={}, expected_head=journal.head,
    ) as reopened:
        tail = [row for row in reopened.records(rebuild=True)
                if row["sequence"] > checkpoint["sequence"]]

    assert tail[0]["kind"] == "exposure_manifest"
    reason = restart.resume_tail_rejection_reason(tail)
    if create_missing_witness:
        assert reason and "requires reconciliation: blind_witness_missing" in reason
    else:
        assert reason is None


@pytest.mark.parametrize("summary_before_checkpoint", [False, True], ids=["flush-on-close", "already-flushed"])
def test_interrupted_request_preparation_and_effectful_recovery_tails(
    tmp_path, monkeypatch, summary_before_checkpoint,
):
    import kernel_reason_log as reasons
    from kernel_continuation_journal import ContinuationJournal, JournalError

    # Each worker run owns its reason log. Preserve the outer process's log.
    monkeypatch.setattr(reasons, "_STATE", {})
    reasons.reset_for_tests()
    reasons.configure(level="WARN", problems_path=tmp_path / "problems.jsonl")

    audit = ["framefit_action_coverage_degraded", "framefit_prior_context_degraded",
             "max_tokens_fitted", "output_reserve_reduced", "working_set_recertified"]
    reconcile = ["boundary_failure", "boundary_live_recovery", "boundary_recovery_refit",
                 "check_replay_archive_lookup_failed", "context_capacity_refused",
                 "empty_turn_recovery", "output_reserve_retry", "output_reserve_retry_refit_failed",
                 "public_change_assessed", "public_change_capture_mismatch",
                 "public_change_notice_limit_reached", "tool_call_truncated_by_limit",
                 "turn_contract_rebuilt", "visible_case_receipt", "visible_cases_pinned",
                 "visible_refresh_done_refused"]
    # Read what an interrupted worker actually wrote, including the audit-only
    # prefix. The first effectful record must still refuse checkpoint fast-resume.
    journal = ContinuationJournal(tmp_path, "interrupted-fit", {})
    try:
        assert reasons.emit_reason("fallback", "interrupted-fit", "prepare", "refitting the request",
                                   "initial request exceeded its budget", journal=journal)
        if summary_before_checkpoint:
            assert reasons.flush_summary(journal) is not None
        checkpoint = journal.emit("worker_checkpoint", checkpoint_kind="fixture")
        for kind in audit + reconcile:
            last = journal.emit(kind, request_id="request", dispatch=False)
    finally:
        journal.close()
    # The checkpoint predates the preparation tail in both close-time paths.
    assert journal.head and journal.head != checkpoint["record_hash"]
    with pytest.raises(JournalError, match="trusted journal head mismatch"):
        ContinuationJournal.resume(journal.path, task_id="interrupted-fit", manifest={},
                                   expected_head=checkpoint["record_hash"])
    restored = ContinuationJournal.resume(journal.path, task_id="interrupted-fit", manifest={},
                                          expected_head=journal.head)
    try:
        records = list(restored.records(rebuild=True))
        summaries = [row for row in records if row["kind"] == "reason_log_summary"]
        assert len(summaries) == 1
        if summary_before_checkpoint:
            assert summaries[0]["sequence"] < checkpoint["sequence"]
        else:
            assert summaries[0]["sequence"] > last["sequence"]
        tail = [row for row in records
                if checkpoint["sequence"] < row["sequence"] <= last["sequence"]]
    finally:
        restored.close()
    assert [row["kind"] for row in tail] == audit + reconcile
    prepared = tail[:len(audit)]
    assert restart.resume_tail_rejection_reason(prepared) is None
    for row in tail[len(audit):]:
        reason = restart.resume_tail_rejection_reason([*prepared, row])
        assert reason and row["kind"] in reason and "requires reconciliation" in reason


def test_native_sidecar_refusal_is_safe_after_a_durable_checkpoint(tmp_path, monkeypatch):
    _assert_native_sidecar_resume(tmp_path, monkeypatch, close_summary=False)


def test_closed_sidecar_journal_authenticates_after_a_reason_summary(tmp_path, monkeypatch):
    _assert_native_sidecar_resume(tmp_path, monkeypatch, close_summary=True)


def _assert_native_sidecar_resume(tmp_path, monkeypatch, *, close_summary):
    import kernel_reason_log as reasons
    from kernel_continuation_journal import ContinuationJournal, JournalError
    from kernel_measurement import digest
    from probes.react_repair import _admit_native_sidecar

    monkeypatch.setattr(reasons, "_STATE", {})
    reasons.reset_for_tests()
    reasons.configure(level="WARN", problems_path=tmp_path / "problems.jsonl")
    if close_summary:
        assert reasons.emit_reason("fallback", "sidecar-summary", "prepare", "using fallback",
                                   "a prior optional observation was unavailable", journal=False)
    tool = {"function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}
    saved = {"conversation": [{"role": "user", "content": "Read app.py."}], "runtime": {}}
    with ContinuationJournal(tmp_path, "native-sidecar-tail", {}) as journal:
        checkpoint = journal.emit("continuation_worker_checkpoint", checkpoint=saved,
                                  checkpoint_hash=digest(saved))
        capture = SimpleNamespace(journal=journal, request_id="read-1")
        assert not _admit_native_sidecar(capture, [tool], "read", "decision_delta", {"private": True})
        row, = [event for event in journal.records() if event["sequence"] > checkpoint["sequence"]]
        path = journal.path

    final_head = journal.head
    assert (final_head != row["record_hash"]) is close_summary
    stale_head = row["record_hash"] if close_summary else checkpoint["record_hash"]
    closed_bytes = path.read_bytes()
    with pytest.raises(JournalError, match="trusted journal head mismatch"):
        ContinuationJournal.resume(path, task_id="native-sidecar-tail", manifest={}, expected_head=stale_head)
    assert path.read_bytes() == closed_bytes
    if close_summary:
        damaged = tmp_path / "damaged" / path.parent.name / path.name
        damaged.parent.mkdir(parents=True)
        assert closed_bytes.count(b'"not_advertised"') == 1
        damaged.write_bytes(closed_bytes.replace(b'"not_advertised"', b'"unrecognized"'))
        with pytest.raises(JournalError, match="journal hash mismatch"):
            ContinuationJournal.resume(damaged, task_id="native-sidecar-tail", manifest={}, expected_head=final_head)
    with ContinuationJournal.resume(path, task_id="native-sidecar-tail", manifest={},
                                    expected_head=final_head) as restored:
        records = list(restored.records(rebuild=True))
    anchor, = [event for event in records if event["record_hash"] == final_head]
    tail = [event for event in records if checkpoint["sequence"] < event["sequence"] <= anchor["sequence"]]
    if close_summary:
        assert tail == [row, anchor]
        assert anchor["kind"] == "reason_log_summary" and anchor["previous_hash"] == row["record_hash"]
        assert anchor["producer"] == "kernel_reason_log" and anchor["dispatch"] is False
    else:
        assert tail == [row]
    stored = next(event for event in records if event["sequence"] == checkpoint["sequence"])
    assert stored["checkpoint"] == saved and stored["checkpoint_hash"] == digest(saved)
    assert (row["kind"], row["request_id"], row["tool"], row["field"], row["reason"], row["dispatch"]) == (
        "native_sidecar_refused", "read-1", "read", "decision_delta", "not_advertised", False,
    )
    refusal_tail = [event for event in tail if event["sequence"] <= row["sequence"]]
    assert refusal_tail == [row]
    assert restart.resume_tail_rejection_reason(refusal_tail) is None
    reason = restart.resume_tail_rejection_reason([*refusal_tail, {"kind": "host_check_bundle_source"}])
    assert reason and "host_check_bundle_source" in reason


@pytest.mark.parametrize(("changes", "close_summary"), [
    pytest.param(1, False, id="1"), pytest.param(3, False, id="3"),
    pytest.param(1, True, id="1-close-summary"), pytest.param(3, True, id="3-close-summary"),
])
def test_boundary_suffix_replan_requires_reconciliation_after_restart(tmp_path, monkeypatch, changes, close_summary):
    import kernel_reason_log as reasons
    from kernel_boundary_recovery import (
        BoundaryRecoverySuffixReplanExhausted,
        replan_changed_newest_user_suffix,
    )
    from kernel_continuation_journal import ContinuationJournal, JournalError
    from kernel_measurement import digest

    monkeypatch.setattr(reasons, "_STATE", {})
    reasons.reset_for_tests()
    reasons.configure(level="WARN", problems_path=tmp_path / "problems.jsonl")
    if close_summary:
        assert reasons.emit_reason("fallback", "boundary-suffix-tail", "prepare", "using fallback",
                                   "a prior optional observation was unavailable", journal=False)
    messages = [
        {"role": "system", "content": "Work in the supplied repository."},
        {"role": "user", "content": "Task: inspect app.py."},
        {"role": "user", "content": "[StateFrame]\nCurrent state"},
        {"role": "user", "content": "Read the new version of app.py."},
        {"role": "assistant", "content": None},
    ]
    saved = {"conversation": messages[:2], "runtime": {}}
    with ContinuationJournal(tmp_path, "boundary-suffix-tail", {}) as journal:
        checkpoint = journal.emit("continuation_worker_checkpoint", checkpoint=saved,
                                  checkpoint_hash=digest(saved))
        capture = SimpleNamespace(
            journal=journal, request_id="replacement", step=1,
            _boundary_recovery_refit={"failed_request_id": "failed", "attempt_id": "attempt"},
            _framefit5_newest_user_suffix=[{"role": "user", "content": "Old suffix."}],
        )
        for _ in range(min(changes, 2)):
            assert replan_changed_newest_user_suffix(capture, messages, exchange_start=4, task_index=1)
        assert capture._framefit5_newest_user_suffix == messages[3:4]
        if changes == 3:
            with pytest.raises(BoundaryRecoverySuffixReplanExhausted):
                replan_changed_newest_user_suffix(capture, messages, exchange_start=4, task_index=1)
        episode_head = journal.head
        path = journal.path

    final_head = journal.head
    if close_summary:
        with pytest.raises(JournalError, match="trusted journal head mismatch"):
            ContinuationJournal.resume(path, task_id="boundary-suffix-tail", manifest={}, expected_head=episode_head)
    with ContinuationJournal.resume(path, task_id="boundary-suffix-tail", manifest={},
                                    expected_head=final_head) as restored:
        records = list(restored.records(rebuild=True))
    stored = next(row for row in records if row["sequence"] == checkpoint["sequence"])
    last = next(row for row in records if row["record_hash"] == episode_head)
    anchor, = [row for row in records if row["record_hash"] == final_head]
    if close_summary:
        assert anchor["sequence"] == last["sequence"] + 1 and anchor["previous_hash"] == episode_head
        assert (anchor["kind"], anchor["producer"], anchor["dispatch"]) == ("reason_log_summary", "kernel_reason_log", False)
    else:
        assert anchor == last
    tail = [row for row in records if checkpoint["sequence"] < row["sequence"] <= last["sequence"]]
    assert stored["checkpoint"] == saved
    assert restart.resume_tail_rejection_reason([]) is None
    outcomes = ["replanned"] if changes == 1 else ["replanned", "replanned", "exhausted"]
    assert [(row["kind"], row["outcome"], row["replan_count"], row["dispatch"]) for row in tail] == [
        ("boundary_recovery_replanned", outcome, count, False)
        for count, outcome in enumerate(outcomes, start=1)
    ]
    for row in tail:
        reason = restart.resume_tail_rejection_reason([row])
        assert reason and "requires reconciliation: boundary_recovery_replanned" in reason


def test_census_events_from_killed_worker_are_admitted_for_resume() -> None:
    rejection_reason = getattr(restart, "resume_event_rejection_reason", None)
    assert callable(rejection_reason), "resume must expose its event-kind decision"

    # These are the event kinds recorded after step 13 in the real SIGKILL repro.
    for kind in (
        "callsite_census_outcome",
        "callsite_census_prepared",
        "callsite_census_wire_outcome",
        "callsite_census_fired",
        "callsite_census_shadow",
        "callsite_census_incremental_shadow",
    ):
        assert rejection_reason(kind) is None, kind


@pytest.mark.parametrize("kind", (
    "plan_observation_proposal",
    "plan_observation_selected",
    "plan_observation_delivered",
    "plan_observation_commitment",
))
def test_plan_observation_events_are_admitted_for_resume(kind: str) -> None:
    assert kind in restart.SAFE_TAIL
    assert kind not in restart.DOCUMENTED_REJECT
    assert restart.resume_tail_rejection_reason([{"kind": kind}]) is None


def test_real_repro_neighbor_has_a_named_reconciliation_reason() -> None:
    rejection_reason = getattr(restart, "resume_event_rejection_reason", None)
    assert callable(rejection_reason), "resume must expose its event-kind decision"

    reason = rejection_reason("host_check_bundle_source")
    assert isinstance(reason, str)
    assert "host_check_bundle_source" in reason
    assert "checkpoint" in reason.lower()


def test_capacity_event_tails_are_accepted_or_refused_by_resume_policy() -> None:
    for kind, (classification, _reason) in restart.CAPACITY_EVENT_CLASSIFICATION.items():
        rejection = restart.resume_tail_rejection_reason([{"kind": kind}])
        if classification == "SAFE_TAIL":
            assert rejection is None, kind
        else:
            assert isinstance(rejection, str), kind
            assert kind in rejection, kind


def test_evidence_failure_tails_follow_resume_policy() -> None:
    classifications = {
        "completion_owner_unavailable": "REJECT",
        "host_obligation_evidence_failure": "REJECT",
        "unified_stop_evidence_failure": "REJECT",
        "wire_truth_fact_evidence_failure": "REJECT",
    }
    for kind, classification in classifications.items():
        if kind in restart.SAFE_TAIL:
            actual = "SAFE_TAIL"
        elif kind in restart.DOCUMENTED_REJECT:
            actual = "REJECT"
        else:
            actual = "UNCLASSIFIED"
        assert actual == classification, kind
        rejection = restart.resume_tail_rejection_reason([{"kind": kind}])
        if actual == "SAFE_TAIL":
            assert rejection is None, kind
        else:
            assert actual == "REJECT", kind
            assert isinstance(rejection, str), kind
            assert kind in rejection, kind
            assert restart.DOCUMENTED_REJECT[kind] in rejection, kind


def test_stack_tip_event_tails_follow_resume_policy() -> None:
    classifications = {
        "intake_orientation_failed": "REJECT",
        "repo_map_commit_sha_unavailable": "REJECT",
        "shell_memory_enforcement": "REJECT",
    }
    for kind, classification in classifications.items():
        if kind in restart.SAFE_TAIL:
            actual = "SAFE_TAIL"
        elif kind in restart.DOCUMENTED_REJECT:
            actual = "REJECT"
        else:
            actual = "UNCLASSIFIED"
        assert actual == classification, kind
        rejection = restart.resume_tail_rejection_reason([{"kind": kind}])
        if actual == "SAFE_TAIL":
            assert rejection is None, kind
        else:
            assert actual == "REJECT", kind
            assert isinstance(rejection, str), kind
            assert kind in rejection, kind
            assert restart.DOCUMENTED_REJECT[kind] in rejection, kind
