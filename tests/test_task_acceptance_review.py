"""The no-check self-review: one checklist, at most one reopen, never a block."""
from __future__ import annotations

from types import SimpleNamespace

import kernel_task_acceptance_review as review
import pytest
from kernel_file_digest_memo import file_sha256
from probes.react_repair import _acceptance_candidate_changed
from stateframe.task_acceptance_host import scope_switch

ROW = {"msg": "organize this folder", "files": {"notes.txt": {"parent_src": "x"}}}


class _Journal:
    def __init__(self):
        self.rows = []

    def emit(self, kind, **fields):
        self.rows.append({"kind": kind, **fields})

    def records(self, rebuild=False):
        return list(self.rows)


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("STATEFRAME_TASK_ACCEPTANCE", "on")


def _phases(journal):
    return [row["phase"] for row in journal.rows if row["kind"] == review.EVENT]


def test_switch_off_never_intercepts(monkeypatch):
    monkeypatch.setenv("STATEFRAME_TASK_ACCEPTANCE", "off")
    journal = _Journal()
    assert review.on_done(ROW, journal, "done") is None
    assert journal.rows == []


def test_no_attested_items_never_intercepts():
    journal = _Journal()
    row = {"msg": "Create README.md", "files": {}}
    assert review.on_done(row, journal, "") is None
    assert journal.rows == []


def test_unchanged_candidate_never_intercepts():
    # "Create X and remove it again": done on an unchanged tree must reach the host's
    # no-change refusal, not a self-review checklist (regression, 12-09).
    journal = _Journal()
    row = {"msg": "Create answer.json and remove it again", "files": {}}
    assert review.on_done(ROW, journal, "done", candidate_changed=False) is None
    assert review.on_done(row, journal, "done", candidate_changed=False) is None
    assert journal.rows == []
    # The same row with a changed candidate still gets its one checklist.
    assert review.on_done(ROW, journal, "done", candidate_changed=True) is not None


@pytest.mark.parametrize("shape", ["new", "edit", "empty", "off", "removed", "put-back", "out-of-scope",
                                   "untracked", "symlink"])
def test_review_requires_retained_product_change(tmp_path, monkeypatch, shape):
    parent = tmp_path / "parent"
    workspace = tmp_path / "workspace"
    parent.mkdir()
    workspace.mkdir()
    existing = workspace / "README.md"
    baseline = {}
    if shape != "empty":
        for directory in (parent, workspace):
            (directory / existing.name).write_text("# Parent\n")
        baseline[existing.name] = file_sha256(str(parent / existing.name))
    row = {"tier": "USER-REPO", "runner_kind": "generic", "scoped_edits": False,
           "msg": ROW["msg"], "files": {name: {} for name in baseline}}
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=workspace, task_row=row),
        binding=dict,
        green_lock=SimpleNamespace(_starting_editable_product_files=baseline,
                                   _starting_editable_product_paths=tuple(baseline)),
    )
    created = set()
    if shape == "edit":
        existing.write_text("# Updated\n")
    elif shape == "put-back":
        created.add(str(existing))
    else:
        new = workspace / "guide.md"
        if shape != "untracked":
            created.add(str(new))
        if shape == "symlink":
            new.symlink_to(existing)
        elif shape != "removed":
            new.write_text("# Guide\n")
    if shape == "out-of-scope":
        row["task_file_scope"] = [existing.name]
    environment = {"STATEFRAME_TASK_ACCEPTANCE": "off" if shape == "off" else "on"}
    enabled = scope_switch(environment, {}, "none", "generic")
    monkeypatch.setenv("STATEFRAME_TASK_ACCEPTANCE", environment["STATEFRAME_TASK_ACCEPTANCE"])

    changed = _acceptance_candidate_changed(runtime, workspace, parent, row, created)
    assert changed is (shape in {"new", "edit", "empty", "off"})
    journal = _Journal()
    reply = review.on_done(row, journal, "acc-1: met - unsolicited", candidate_changed=changed)
    if enabled and changed:
        assert reply and "Self-review before submit" in reply
        assert _phases(journal) == ["checklist"]
        assert review.on_done(row, journal, "acc-1: unmet - needs more detail", candidate_changed=changed)
        assert journal.rows[-1]["marks"] == {"acc-1": {"met": False, "note": "needs more detail"}}
        assert review.on_done(row, journal, "done", candidate_changed=changed) is None
        assert _phases(journal) == ["checklist", "marks", "submitted"]
    else:
        assert reply is None and journal.rows == []


def test_checklist_once_then_met_submits():
    journal = _Journal()
    first = review.on_done(ROW, journal, "finished")
    assert first and "acc-1" in first and "Self-review" in first
    assert review.on_done(ROW, journal, "acc-1: met - grouped files by topic") is None
    assert review.on_done(ROW, journal, "again") is None
    assert _phases(journal) == ["checklist", "marks", "submitted"]
    marks = journal.rows[1]["marks"]
    assert marks == {"acc-1": {"met": True, "note": "grouped files by topic"}}


def test_unmet_reopens_once_then_submits_with_gap():
    journal = _Journal()
    assert review.on_done(ROW, journal, "") is not None
    reopen = review.on_done(ROW, journal, "acc-1: unmet - ran out of ideas")
    assert reopen and "acc-1" in reopen
    assert review.on_done(ROW, journal, "still not done") is None
    assert review.on_done(ROW, journal, "still not done") is None
    assert _phases(journal) == ["checklist", "marks", "submitted"]
    assert journal.rows[-1]["gap"] == ["acc-1"]


def test_unmarked_items_count_as_unmet():
    journal = _Journal()
    review.on_done(ROW, journal, "")
    assert review.on_done(ROW, journal, "all good") is not None
    assert journal.rows[1]["unmet"] == ["acc-1"]


def test_last_response_without_checklist_keeps_an_unreviewed_gap():
    journal = _Journal()
    assert review.on_done(ROW, journal, "acc-1: met - unrequested", steps_left=0) is None
    assert _phases(journal) == ["submitted"]
    assert journal.rows[0]["marks"] == {} and journal.rows[0]["gap"] == ["acc-1"]
    assert review.on_done(ROW, journal, "done", steps_left=None) is None
    assert _phases(journal) == ["submitted"]


def test_last_checklist_response_records_marks_without_reopening():
    row = {**ROW, "msg": "Organize this folder. Describe the naming scheme."}
    journal = _Journal()
    assert review.on_done(row, journal, "done", steps_left=1) is not None
    assert journal.rows[0]["items"] == ["acc-1", "acc-2"]
    assert review.on_done(row, journal, "acc-1: met - files grouped", steps_left=0) is None
    assert _phases(journal) == ["checklist", "marks", "submitted"]
    assert journal.rows[-2]["reopened"] is False
    assert journal.rows[-1]["marks"] == {"acc-1": {"met": True, "note": "files grouped"}}
    assert journal.rows[-1]["gap"] == ["acc-2"]


@pytest.mark.parametrize("steps_left", [0, None], ids=["last-response", "unbounded"])
def test_response_after_reopen_keeps_prior_marks_and_records_new_ones(steps_left):
    row = {**ROW, "msg": "Organize this folder. Describe the naming scheme."}
    journal = _Journal()
    assert review.on_done(row, journal, "done", steps_left=2) is not None
    assert review.on_done(row, journal, "acc-1: met - files grouped", steps_left=1) is not None
    assert review.on_done(row, journal, "acc-2: met - README updated", steps_left=steps_left) is None
    assert _phases(journal) == ["checklist", "marks", "submitted"]
    assert journal.rows[-1]["marks"] == {
        "acc-1": {"met": True, "note": "files grouped"},
        "acc-2": {"met": True, "note": "README updated"},
    }
    assert journal.rows[-1]["gap"] == []


def test_resumed_run_does_not_show_the_checklist_twice():
    journal = _Journal()
    review.on_done(ROW, journal, "")
    resumed = _Journal()
    resumed.rows = list(journal.rows)
    assert review.on_done(ROW, resumed, "acc-1: met") is None


def test_marks_ignore_unknown_ids():
    assert review.parse_marks("acc-9: met\nACC-1 = Unmet", ["acc-1"]) == {
        "acc-1": {"met": False, "note": ""}}
