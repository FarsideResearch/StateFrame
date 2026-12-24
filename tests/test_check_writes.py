"""A file that only the project's checks changed is told apart from an edit."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from _journal import journal_bytes, write_journal_bytes

from stateframe import check_writes

START, ONE, TWO, OTHER = b"start", b"one", b"two", b"other"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _binding(data: bytes | None, group: str = "product_files") -> dict:
    return {group: {} if data is None else {"store.db": "sha256:" + _sha(data)}}


def _run(tmp_path: Path, *checks: tuple[bytes | None, bytes | None], group: str = "product_files") -> Path:
    journal = tmp_path / "worker/measurement-runs/one/events.jsonl"
    journal.parent.mkdir(parents=True)
    rows = [{"kind": "run_started"}]
    rows += [{"kind": "test_subprocess_completed", "binding": _binding(old, group),
              "after_binding": _binding(new, group)} for old, new in checks]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return tmp_path


def _note_action(run: Path, **receipt) -> None:
    row = json.dumps({"kind": "action_receipt", "receipt": receipt}) + "\n"
    write_journal_bytes(run / "worker/measurement-runs/one/events.jsonl", row.encode(), append=True)


def _found(run: Path, final: bytes | None) -> list[str]:
    return check_writes.changed_by_checks(
        run, {"store.db": final, "app.py": b"edit"}, {"store.db": _sha(START), "app.py": _sha(b"old")},
        ["store.db"])


@pytest.mark.parametrize(("checks", "final"), [
    ([(START, ONE)], ONE),
    ([(START, ONE), (ONE, TWO)], TWO),
    ([(START, ONE), (START, ONE), (ONE, ONE)], ONE),
    ([(START, None)], None),
], ids=["one_check", "two_checks", "recorded_twice", "deleted"])
def test_a_change_made_by_checks_alone_is_found(tmp_path, checks, final):
    assert _found(_run(tmp_path, *checks), final) == ["store.db"]


@pytest.mark.parametrize(("checks", "final"), [
    ([], ONE),
    ([(START, START)], ONE),
    ([(START, ONE)], OTHER),
    ([(OTHER, ONE)], ONE),
    ([(START, ONE), (OTHER, TWO)], TWO),
], ids=["no_check", "check_left_it_alone", "written_after_the_check", "written_before_the_check",
        "written_between_checks"])
def test_any_other_change_is_not(tmp_path, checks, final):
    assert _found(_run(tmp_path, *checks), final) == []


@pytest.mark.parametrize("receipt", [
    {"target_path": "store.db"}, {"changed_files": [{"path": "store.db"}]},
    {"effects": [{"path": "store.db", "change": "modified"}]},
])
def test_a_file_the_model_changed_is_never_the_work_of_a_check(tmp_path, receipt):
    """The first check after an edit records the revision from before the edit."""
    run = _run(tmp_path, (START, ONE))
    _note_action(run, result_class="REJECTED", **receipt)
    _note_action(run, result_class="APPLIED", target_path="other.py")
    assert _found(run, ONE) == ["store.db"]
    _note_action(run, result_class="APPLIED", **receipt)
    assert _found(run, ONE) == []


def test_a_new_file_that_only_checks_wrote_is_found(tmp_path):
    run = _run(tmp_path, (None, ONE), (ONE, TWO))
    found = check_writes.changed_by_checks(run, {"store.db": TWO, "app.py": b"new"}, {}, ["store.db", "app.py"])
    assert found == ["store.db"]


def test_git_says_which_new_files_are_ignored(tmp_path):
    names = ["store.db", "tracked.db", "made.py", "logs/a b.log", "caf\u00e9.db"]
    assert check_writes.ignored_by_git(tmp_path, names) == []  # not a git project
    (tmp_path / ".gitignore").write_text("*.db\nlogs/\n")
    (tmp_path / "tracked.db").write_text("x")
    for command in (["init", "-q"], ["add", "-f", "."]):
        subprocess.run(["git", *command], cwd=tmp_path, check=True, capture_output=True)
    assert check_writes.ignored_by_git(tmp_path, names) == ["caf\u00e9.db", "logs/a b.log", "store.db"]
    assert check_writes.ignored_by_git(tmp_path, []) == []


def test_files_of_the_test_harness_are_followed_too(tmp_path):
    assert _found(_run(tmp_path, (START, ONE), group="harness_files"), ONE) == ["store.db"]


@pytest.mark.parametrize("damage", ["missing", "garbled", "two"])
def test_without_a_readable_record_nothing_is_excused(tmp_path, damage):
    run = _run(tmp_path, (START, ONE))
    journal = run / "worker/measurement-runs/one/events.jsonl"
    if damage == "missing":
        journal.unlink()
    elif damage == "garbled":
        journal.write_text('{"kind": "test_subprocess_completed"\n')
    else:
        second = run / "worker/measurement-runs/two/events.jsonl"
        second.parent.mkdir()
        write_journal_bytes(second, journal_bytes(journal))
    assert _found(run, ONE) == []


@pytest.mark.parametrize(("path", "output"), [
    ("coverage.xml", True), ("sub/lcov.info", True), (".coverage", True), (".coverage.host.1", True),
    ("htmlcov/index.html", True), ("coverage/lcov-report/a.html", True), ("src/coverage/model.py", False),
    (".github/workflows/ci.yml", False), ("db.sqlite3", False), ("coverage.py", False),
])
def test_names_that_only_a_coverage_run_writes(path, output):
    assert check_writes.coverage_output(path) is output


def test_the_start_names_files_that_can_hold_secrets(tmp_path):
    from stateframe import runner, workcopy

    work = workcopy.WorkCopy(original=tmp_path / "repo", copy=tmp_path / "copy")
    work.note_skipped("pipe", "special file")
    assert runner._secret_names_line(work) == ""
    work.note_skipped(".env", "excluded by file name")
    assert runner._secret_names_line(work) == (
        "not copied, because they can hold secrets: .env (a check that needs one of them does not find it)")
    for index in range(6):
        work.note_skipped(f"{index}.pem", "excluded by file name")
    line = runner._secret_names_line(work)
    assert "pipe" not in line and " and 2 more (" in line and "5.pem" not in line


def test_a_refusal_names_the_file_and_how_to_apply_the_kept_edit(tmp_path):
    from stateframe import runner, workcopy

    work = workcopy.WorkCopy(original=tmp_path / "my repo", copy=tmp_path / "copy")
    summary = {"run_dir": str(tmp_path), "files_changed": ["app.py"], "candidate_paths_dropped": ["settings.ini"],
               "delivery_refusal": {"reason_code": "CANDIDATE_OUT_OF_SCOPE"}}
    assert len(runner._kept_edit_lines(summary, work)) == 1  # no diff was written: nothing to apply
    (tmp_path / "final.diff").write_text("diff\n")
    named, kept = runner._kept_edit_lines(summary, work)
    assert named.startswith("settings.ini changed during the run") and "Your own files are as they were" in named
    assert kept.endswith(f"To apply it: cd '{tmp_path}/my repo' && git apply {tmp_path}/final.diff")
    summary["delivery_refusal"]["reason_code"] = "CHECKS_STALE"
    assert runner._kept_edit_lines(summary, work) == []


def test_a_failed_check_names_the_tests_that_the_run_rewrote():
    line = check_writes.rewritten_tests_line
    check = {"protected_test_tampered": ["tests/__snapshots__/x"], "exit_code": 0}
    assert line(check).startswith("tests/__snapshots__/x was rewritten by the test run itself;")
    assert line(None) == line({"exit_code": 1}) == ""
    assert line({**check, "execution_complete": False}) == ""  # different before the tests started
    assert "x4 and 2 more were rewritten" in line({"protected_test_tampered": [f"x{n}" for n in range(7)]})
