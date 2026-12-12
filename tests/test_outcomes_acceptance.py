"""check_source "acceptance": host-verified items drive pass/fail and the verification line."""
from __future__ import annotations

import pytest

from stateframe import outcomes

DIGEST = "sha256:" + "a" * 64
SEAL = "sha256:" + "b" * 64


def _summary(outcome: str, **extra):
    passed = outcome == "pass"
    summary = {
        "engine_terminal": {"result": "SUBMITTED",
                            "submission": {"stored": True, "seal_id": SEAL, "artifact_digest": DIGEST}},
        "child_exit_code": 0, "runner_kind": "generic", "check_source": "acceptance",
        "candidate_captured": True, "candidate_sha256": "c" * 64,
        "candidate_artifact_digest": DIGEST, "files_changed": ["README.md"],
        "tests_after": {"candidate_sha256": "c" * 64, "passed": passed,
                        "exit_code": 0 if passed else 1, "execution_complete": True},
        "acceptance": {"host_total": 3, "host_passed": 3 if passed else 1, "attested": 2},
    }
    summary.update(extra)
    summary.update(outcomes.project(summary))
    return summary


def test_acceptance_pass_exits_zero():
    summary = _summary("pass")
    assert summary["check_outcome"] == "pass"
    assert outcomes.exit_code(summary) == 0


def test_acceptance_fail_exits_nonzero():
    summary = _summary("fail")
    assert summary["check_outcome"] == "fail"
    assert outcomes.exit_code(summary) != 0


def test_verification_reports_host_verified_and_attested_counts():
    text = _summary("pass")["verification"]
    assert "host-verified 3/3" in text
    assert "attested 2" in text


@pytest.mark.parametrize("outcome", ["pass", "fail"])
def test_acceptance_never_reads_as_review_the_diff_only(outcome):
    assert _summary(outcome).get("verification") != "unverified: review the diff"


def test_agent_written_check_label_survives_passing_host_acceptance():
    summary = _summary("pass", authored_check_receipt_id="authored-lifecycle:x")
    assert summary["verification"] == "verified by an agent-written check"


def test_failing_host_acceptance_is_not_hidden_by_an_agent_written_check():
    summary = _summary("fail", authored_check_receipt_id="authored-lifecycle:x")
    assert summary["verification"].startswith("host-verified 1/3")
