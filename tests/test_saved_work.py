"""Where a resume notes the stopped copy, and the one case in which it refuses."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from stateframe import saved_work


def tree(root: Path, **files: str) -> Path:
    root.mkdir(parents=True)
    for name, content in files.items():
        (root / name.replace("__", ".")).write_text(content)
    return root


def stopped_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    tree(run / "parent", a__py="start\n", gone__py="x\n")
    tree(run / "workspace", a__py="edited\n", new__py="added\n")
    (run / "final.diff").write_text("diff\n")
    return run


SAVED = {"a.py": b"edited\n", "new.py": b"added\n", "gone.py": None}


def archive(run: Path) -> None:
    (run / "attempts/1").mkdir(parents=True)
    (run / "workspace").rename(run / "attempts/1/workspace")


def test_record_names_where_the_copy_will_be_without_reading_it(tmp_path):
    run = stopped_run(tmp_path)
    (run / "workspace/a.py").chmod(0)
    try:
        assert saved_work.record(run, run / "attempts/1") is True
    finally:
        (run / "workspace/a.py").chmod(0o644)
    assert json.loads((run / "saved-work.json").read_text()) == {"source": "attempts/1/workspace", "attempt": 2}


@pytest.mark.parametrize("state", ["missing", "unchanged", "damaged_record", "odd_archive"])
def test_record_never_refuses(tmp_path, state):
    run = stopped_run(tmp_path)
    target = run / "attempts/1"
    if state == "missing":
        (run / "workspace").rename(run / "elsewhere")
    elif state == "unchanged":
        (run / "workspace").rename(run / "elsewhere")
        tree(run / "workspace", a__py="start\n", gone__py="x\n")
    elif state == "damaged_record":
        (run / "saved-work.json").write_text("[]")
    else:
        target = tmp_path / "outside" / "not-a-number"
    assert saved_work.record(run, target) is (state != "odd_archive")


def test_kept_is_the_recorded_copy_only_while_it_differs_from_the_start(tmp_path):
    run = stopped_run(tmp_path)
    assert saved_work.kept(run) is None
    saved_work.record(run, run / "attempts/1")
    assert saved_work.kept(run) is None  # recorded for after the move, which has not happened
    archive(run)
    assert saved_work.kept(run) == run / "attempts/1/workspace"
    (run / "attempts/1/workspace/new.py").unlink()
    (run / "attempts/1/workspace/a.py").write_text("start\n")
    (run / "attempts/1/workspace/gone.py").write_text("x\n")
    assert saved_work.kept(run) is None  # back on the starting files: nothing to point at
    (run / "attempts/1/workspace/a.py").write_text("edited\n")
    (run / "saved-work.json").write_text("[]")
    assert saved_work.kept(run) is None


def test_what_a_restart_would_drop_and_how_to_keep_it(tmp_path):
    run, repo = stopped_run(tmp_path), tree(tmp_path / "repo", a__py="start\n", gone__py="x\n")
    assert saved_work.unreplayed(run, run) == SAVED
    advice = saved_work.how_to_continue(SAVED, run / "workspace", repo)
    assert f"from {run / 'workspace'} over the same paths in your repository ({repo}): a.py, new.py;" in advice
    assert "delete these files from your repository: gone.py;" in advice and "final.diff" not in advice
    many = {f"f{number:02d}.py": b"x" for number in range(25)}
    assert "f19.py and 5 more (compare " in saved_work.how_to_continue(many, run / "workspace", repo)
    (repo / "a.py").write_text("edited\n")
    (repo / "new.py").write_text("added\n")
    assert not saved_work.already_in(repo, SAVED)
    (repo / "gone.py").unlink()
    assert "already in your repository" in saved_work.how_to_continue(SAVED, run / "workspace", repo)
    (run / "workspace").rename(run / "elsewhere")
    with pytest.raises(saved_work.SavedWorkError, match="missing"):
        saved_work.unreplayed(run, run)
    tree(run / "workspace", a__py="start\n", gone__py="x\n")
    assert saved_work.unreplayed(run, run) == {}


def test_saved_work_follows_the_delivery_rules_for_modes_and_links(tmp_path):
    """Like delivery, saved work is file content only: a mode change or a link is not a change."""
    run = tmp_path / "run"
    tree(run / "parent", tool__sh="echo 1\n", a__py="start\n")
    (run / "parent/tool.sh").chmod(0o755)
    tree(run / "workspace", tool__sh="echo 2\n", a__py="start\n")
    (run / "workspace/a.py").chmod(0o755)
    (run / "workspace/link").symlink_to("a.py")
    assert saved_work.changes(run / "parent", run / "workspace") == {"tool.sh": b"echo 2\n"}


def test_a_raised_limit_refuses_when_the_changed_copy_cannot_be_read(tmp_path):
    run = stopped_run(tmp_path)
    (run / "workspace/a.py").chmod(0)
    try:
        with pytest.raises(saved_work.SavedWorkError, match="cannot resume"):
            saved_work.unreplayed(run, run)
    finally:
        (run / "workspace/a.py").chmod(0o644)
