"""Edge branches of no-check acceptance: inputs are not outputs, abbreviations are not files,
large files are not failed, and the self-review never spends the last turn."""
from __future__ import annotations

from stateframe import outcomes
from stateframe.engine import kernel_task_acceptance as acceptance
import kernel_task_acceptance_review as review


def _host(brief, files=()):
    return [(i.kind, i.path) for i in acceptance.extract_acceptance(brief, list(files)) if i.verify == "host"]


def test_input_paths_are_not_required_outputs():
    assert ("file_exists", "data.csv") not in _host("Create summary.md from data.csv")
    assert ("file_exists", "summary.md") in _host("Create summary.md from data.csv")


def test_short_names_and_abbreviations():
    assert ("file_exists", "a.md") in _host("Create a.md")
    assert _host("e.g. write some docs") == []


def test_fix_typo_quoted_literal_becomes_absent_on_the_only_file():
    items = acceptance.extract_acceptance('Fix the typo "teh"', ["notes.txt"])
    assert [(i.kind, i.path, i.literal) for i in items if i.verify == "host"] == [
        ("absent", "notes.txt", "teh")]


def test_absent_passes_when_the_file_was_removed(tmp_path):
    items = acceptance.extract_acceptance('remove "secret" from notes.txt', [])
    results = acceptance.verify_host(items, tmp_path, [])
    assert [r["passed"] for r in results if r["kind"] == "absent"] == [True]


def test_paths_outside_the_workspace_fail(tmp_path):
    item = acceptance.AcceptanceItem(id="x", text="t", verify="host", kind="file_exists",
                                     path="../escape.md", literal=None, command=None, span=(0, 0))
    assert acceptance.verify_host([item], tmp_path, [])[0]["passed"] is False


def test_large_changed_file_is_not_failed_by_parses(tmp_path, monkeypatch):
    monkeypatch.setattr(acceptance, "MAX_READ_BYTES", 8)
    (tmp_path / "big.json").write_text('{"a": [1, 2, 3, 4]}')
    passed, detail = acceptance.parses(tmp_path, "big.json")
    assert passed is True and "not parsed" in detail


def test_empty_markdown_fails_parses(tmp_path):
    (tmp_path / "doc.md").write_text("  \n")
    assert acceptance.parses(tmp_path, "doc.md")[0] is False


class _Journal:
    def __init__(self):
        self.rows = []

    def emit(self, kind, **fields):
        self.rows.append({"kind": kind, **fields})

    def records(self, rebuild=False):
        return list(self.rows)


def test_review_never_spends_the_last_turn(monkeypatch):
    monkeypatch.setenv(acceptance.SWITCH, "on")
    journal = _Journal()
    row = {"msg": "organize this folder", "files": {}}
    assert review.on_done(row, journal, "", steps_left=0) is None
    assert journal.rows[-1]["phase"] == "submitted" and journal.rows[-1]["gap"] == ["acc-1"]
    assert review.on_done(row, _Journal(), "", steps_left=1) is not None


def test_engine_error_gets_no_acceptance_verification_line():
    summary = {"engine_terminal": {"result": "ENGINE_ERROR"}, "child_exit_code": 1,
               "runner_kind": "generic", "check_source": "acceptance",
               "acceptance": {"host_total": 0, "host_passed": 0, "attested": 1}}
    projected = outcomes.project(summary)
    assert "verification" not in projected
    assert outcomes.exit_code({**summary, **projected}) != 0


def test_a_file_the_task_creates_then_removes_is_not_required_to_exist():
    host = _host("Create answer.json and remove it again.")
    assert ("file_exists", "answer.json") not in host and ("parses", "answer.json") not in host
    assert ("file_exists", "notes.md") in _host("Remove the draft section, then create notes.md")


def test_discovery_rows_are_never_empty_tree_rows():
    from kernel_empty_tree import is_empty_tree_row

    row = {"tier": "USER-REPO", "scoped_edits": False, "files": {}, "entry": {"path": ""},
           "scope_source": "whole_repo"}
    assert is_empty_tree_row(row)
    for scoped in (True, False):  # read-only discovery and its opt-in widening
        assert not is_empty_tree_row({**row, "scope_source": "discovery", "scoped_edits": scoped})
