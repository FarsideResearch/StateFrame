"""An overview must agree with the run's final check outcome."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout

from stateframe import cli
from stateframe.inspect_run import overview


def _view(run, summary):
    (run / "wire").mkdir(parents=True)
    with (run / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump({"engine_result": "SUBMITTED", "files_changed": ["label.py"], **summary}, stream)
    return overview(run).splitlines()[2]


def test_inspect_preserves_recorded_check_status(tmp_path):
    for outcome, passed in (
        ("pass", True), ("fail", False), ("not_run", None), ("not_run", True),
        ("unverified", True), ("unverified", False), ("incomplete", False), ("no_progress", False),
    ):
        status = "PARTIAL" if outcome == "unverified" else "SUBMITTED"
        summary = {"engine_result": status, "check_outcome": outcome, "tests_after": {"passed": passed}}
        line = _view(tmp_path / f"{outcome}-{passed}", summary)
        assert line == f"result: {status}  tests after: {outcome.upper()}  files changed: label.py"


def test_inspect_reports_an_unrecognized_status_without_guessing(tmp_path):
    for index, value in enumerate(("paused", None, [], {}, 1, "")):
        line = _view(tmp_path / str(index), {"check_outcome": value, "tests_after": {"passed": True}})
        assert "tests after: UNKNOWN  " in line


def test_inspect_reads_older_individual_results(tmp_path):
    for index, (after, expected) in enumerate((
        ({"passed": True}, "PASS"),
        ({"passed": False}, "FAIL"),
        ({"passed": None}, "NOT_RUN"),
        ({"passed": False, "execution_complete": False}, "INCOMPLETE"),
        ({"passed": False, "execution_complete": False, "termination_reason": "no_progress"}, "NO_PROGRESS"),
        ({}, "UNKNOWN"), (None, "UNKNOWN"), ({"passed": "false"}, "UNKNOWN"), ({"passed": 1}, "UNKNOWN"),
    )):
        line = _view(tmp_path / str(index), {"tests_after": after})
        assert f"tests after: {expected}  " in line
    assert "tests after: UNKNOWN  " in _view(tmp_path / "absent", {})


def test_inspect_reports_saved_incomplete_status_at_the_cli(tmp_path):
    run = tmp_path / "stopped"
    _view(run, {"check_outcome": "incomplete", "tests_after": {"passed": False}})
    before = (run / "summary.json").read_bytes()
    output, errors = io.StringIO(), io.StringIO()
    with redirect_stdout(output), redirect_stderr(errors):
        assert cli.main(["inspect", str(run)]) == 0
    assert not errors.getvalue()
    assert "tests after: INCOMPLETE  " in output.getvalue()
    assert (run / "summary.json").read_bytes() == before


def test_inspect_withholds_a_result_when_the_final_outcome_is_missing(tmp_path):
    examples = (
        {"engine_result": "PARTIAL"},
        {"engine_terminal": {"result": "PARTIAL"}},
        {"runtime_outcome": "partial"},
        {"runtime_outcome": "completed"},
        {"candidate_sha256": "7" * 64},
        {"engine_terminal": ["unexpected"]},
    )
    for index, fields in enumerate(examples):
        for passed in (True, False):
            summary = {**fields, "tests_after": {"passed": passed}}
            line = _view(tmp_path / f"{index}-{passed}", summary)
            assert "tests after: UNKNOWN  " in line


def test_inspect_requires_consistent_legacy_check_evidence(tmp_path):
    conflicts = (
        {"candidate_sha256": "e" * 64}, {"exit_code": 3}, {"exit_code": None},
        {"exit_code": False}, {"exit_code": "0"}, {"execution_complete": 1},
        {"execution_stop": {"cause": "no_progress"}}, {"not_started": True},
        {"cut_at_deadline_after_s": 1.3}, {"termination_reason": "user_deadline"},
    )
    for index, fields in enumerate(conflicts):
        summary = {"tests_after": {"passed": True, **fields}}
        assert "tests after: UNKNOWN  " in _view(tmp_path / str(index), summary)
    for index, (passed, code, expected) in enumerate((
        (True, 0, "PASS"), (False, 12, "FAIL"), (False, 0, "UNKNOWN"), (None, 0, "UNKNOWN"),
    )):
        summary = {"tests_after": {"command": "check", "passed": passed, "exit_code": code}}
        line = _view(tmp_path / f"exit-{index}", summary)
        assert f"tests after: {expected}  " in line


def test_inspect_recognizes_sparse_unexecuted_checks(tmp_path):
    for index, after in enumerate((
        {"passed": None, "command": None, "exit_code": None},
        {"passed": None, "command": "validate", "exit_code": None},
        {"passed": None, "command": "validate", "exit_code": None, "not_started": True},
        {"passed": None, "not_started": True},
    )):
        line = _view(tmp_path / str(index), {"tests_after": after})
        assert "tests after: NOT_RUN  " in line


def test_inspect_does_not_infer_unexecuted_from_conflicting_nulls(tmp_path):
    for index, extra in enumerate((
        {"exit_code": 0}, {"exit_code": 7}, {"exit_code": False}, {"exit_code": "0"},
        {"not_started": False}, {"not_started": 1}, {"not_started": None}, {"command": []},
        {"execution_complete": True}, {"execution_complete": 0}, {"termination_reason": "user_deadline"},
        {"execution_stop": {"cause": "no_progress"}}, {"cut_at_deadline_after_s": 0},
        {"candidate_sha256": "a" * 64}, {"outcome": "future"},
    )):
        after = {"passed": None, "exit_code": None, **extra}
        line = _view(tmp_path / str(index), {"tests_after": after})
        assert "tests after: UNKNOWN  " in line


def test_inspect_preserves_precedence_on_null_receipts(tmp_path):
    after = {"passed": None, "exit_code": None, "not_started": True}
    for index, (fields, expected) in enumerate((
        ({"check_outcome": "incomplete"}, "INCOMPLETE"),
        ({"check_outcome": "unverified"}, "UNVERIFIED"),
        ({"check_outcome": "paused"}, "UNKNOWN"),
        ({"check_outcome": None}, "UNKNOWN"),
        ({"engine_result": "PARTIAL"}, "UNKNOWN"),
        ({"runtime_outcome": "completed"}, "UNKNOWN"),
        ({"check_source": "command"}, "UNKNOWN"),
    )):
        line = _view(tmp_path / str(index), {"tests_after": after, **fields})
        assert f"tests after: {expected}  " in line
    for index, (reason, expected) in enumerate((("user_deadline", "INCOMPLETE"), ("no_progress", "NO_PROGRESS"))):
        stopped = {"passed": None, "exit_code": None, "execution_complete": False, "termination_reason": reason}
        line = _view(tmp_path / f"stop-{index}", {"tests_after": stopped})
        assert f"tests after: {expected}  " in line
