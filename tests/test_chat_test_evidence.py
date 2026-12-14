"""Chat follow-ups must distinguish retained project-test evidence from other checks."""

import json

import pytest

from stateframe import chat, outcomes, runner


def _session(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    options = runner.RunOptions(repo=repo, task="", endpoint=None)
    session = chat.Session(repo, tmp_path / "session", options)
    session.start()
    return session


def _summary(options, *, tests, passed=True):
    folder = options.run_dir
    workspace = folder / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "result.txt").write_text("receipt\n")
    (folder / "final.diff").write_text("private diff")
    candidate = runner.candidate_digest(workspace)
    seal = "sha256:" + "a" * 64
    terminal = {
        "result": "SUBMITTED",
        "submission": {"stored": True, "seal_id": seal, "artifact_digest": seal},
    }
    summary = {
        "engine_result": "SUBMITTED",
        "engine_terminal": terminal,
        "child_exit_code": 0,
        "candidate_captured": True,
        "candidate_sha256": candidate,
        "candidate_artifact_digest": seal,
        "files_changed": ["result.txt"],
        "tests_after": {
            "candidate_sha256": candidate,
            "passed": passed,
            "command": "python -m pytest -q test_result.py"
            if tests
            else "task acceptance",
            "exit_code": 0 if passed else 1,
        },
        "runner_kind": "pytest" if tests else "generic",
        "check_source": "tests" if tests else "acceptance",
    }
    output = "1 passed in 0.01s" if passed else "1 failed in 0.01s"
    summary.update(
        outcomes.project(summary, declared_test_command=tests, check_output=output)
    )
    return summary


@pytest.mark.parametrize(("tests", "expected"), [(True, "PASS"), (False, "UNVERIFIED")])
def test_follow_up_uses_retained_host_evidence(tmp_path, monkeypatch, tests, expected):
    session = _session(tmp_path)

    def finish(options, printer):
        summary = _summary(options, tests=tests)
        assert summary["test_execution_evidence"] is tests
        # Chat rechecks the binding without the historical command declaration or output.
        assert outcomes.project(summary)["test_execution_evidence"] is False
        return summary

    monkeypatch.setattr(chat, "run", finish)
    assert session.task_text("first") == "first"
    record = session.run_task("earlier request")
    assert record.kept and record.tests_passed
    text = session.task_text("next")
    assert "earlier request" not in text and "private diff" not in text
    facts = json.loads(text.split("\n\nSESSION FACTS:\n")[1])
    assert facts["last_outcome"] == {
        "engine_result": "SUBMITTED",
        "tests_after": expected,
    }

    monkeypatch.setattr(
        chat,
        "run",
        lambda options, printer: _summary(options, tests=True, passed=False),
    )
    rejected = session.run_task("invalid follow-up")
    assert (
        not rejected.kept
        and not rejected.tests_passed
        and rejected.check_outcome == "fail"
    )
    assert session.task_text("next") == text


@pytest.mark.parametrize("invalid", [None, 0, 1, "true", "false", True])
def test_unknown_evidence_never_implies_pass_or_failure(tmp_path, monkeypatch, invalid):
    session = _session(tmp_path)

    def finish(options, printer):
        summary = _summary(options, tests=False)
        # Even literal True conflicts with this non-test source.
        if invalid is None:
            del summary["test_execution_evidence"]
        else:
            summary["test_execution_evidence"] = invalid
        return summary

    monkeypatch.setattr(chat, "run", finish)
    assert session.run_task("initial").kept
    assert session.facts()["last_outcome"]["tests_after"] == "UNKNOWN"


def test_first_failure_and_unbound_prior_never_claim_pass(tmp_path, monkeypatch):
    session = _session(tmp_path)
    monkeypatch.setattr(
        chat,
        "run",
        lambda options, printer: _summary(options, tests=True, passed=False),
    )
    assert not session.run_task("failed").kept
    assert session.facts() is None
    legacy = chat.TaskRecord(
        "legacy task", "SUBMITTED", False, [], "", str(tmp_path), True
    )
    session.history.append(legacy)
    assert session.facts()["last_outcome"]["tests_after"] == "UNKNOWN"
    legacy.test_execution_evidence = True
    assert session.facts()["last_outcome"] == {
        "engine_result": "SUBMITTED",
        "tests_after": "UNKNOWN",
    }


def test_stale_project_test_cannot_replace_the_previous_status(tmp_path, monkeypatch):
    session = _session(tmp_path)
    monkeypatch.setattr(
        chat, "run", lambda options, printer: _summary(options, tests=False)
    )
    assert session.run_task("first").kept
    previous = session.facts()

    def stale(options, printer):
        summary = _summary(options, tests=True)
        summary["tests_after"]["candidate_sha256"] = "sha256:" + "b" * 64
        summary.update(
            outcomes.project(
                summary, declared_test_command=True, check_output="1 passed"
            )
        )
        return summary

    monkeypatch.setattr(chat, "run", stale)
    assert not session.run_task("second").kept
    assert session.facts() == previous
    assert previous["last_outcome"]["tests_after"] == "UNVERIFIED"


def test_inconsistent_finalization_never_earns_test_credit(tmp_path, monkeypatch):
    session = _session(tmp_path)

    def conflicting(options, printer):
        summary = _summary(options, tests=True)
        summary["tests_after"]["candidate_sha256"] = "sha256:" + "c" * 64
        return summary

    monkeypatch.setattr(chat, "run", conflicting)
    record = session.run_task("first")
    assert record.check_outcome == "not_run"
    assert record.test_execution_evidence is None
    assert record.session_test_status() == "UNKNOWN"
    if record.kept:
        assert session.facts()["last_outcome"]["tests_after"] == "UNKNOWN"
