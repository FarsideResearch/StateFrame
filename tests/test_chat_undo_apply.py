"""/undo drops exactly the last kept task, and /apply writes exactly what is left."""
from __future__ import annotations

from pathlib import Path

import pytest

from stateframe import chat, workcopy


def _session(tmp_path: Path) -> chat.Session:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_bytes(b"a = 0\n")
    (repo / "b.py").write_bytes(b"b = 0\n")
    session = chat.Session(repo, tmp_path / "session", None)
    session.start(printer=lambda *_: None)
    return session


def _attempt(session: chat.Session, files: list[str]) -> chat.TaskRecord:
    """What run_task records for a finished task, with the engine left out."""
    session.attempts += 1
    run_dir = session.home / f"task-{session.attempts:02d}"
    (run_dir / "workspace").mkdir(parents=True)
    record = chat.TaskRecord(f"task {session.attempts}", "SUBMITTED", True, files, "", str(run_dir),
                             False, attempt=session.attempts)
    session.history.append(record)
    return record


def _keep(session: chat.Session, name: str, data: bytes) -> None:
    record = _attempt(session, [name])
    (Path(record.run_dir) / "workspace" / name).write_bytes(data)
    session._promote(record)


def _repo(session: chat.Session) -> tuple[bytes, bytes]:
    return (session.repo / "a.py").read_bytes(), (session.repo / "b.py").read_bytes()


def _told_to_the_model(session: chat.Session) -> list[str]:
    facts = session.facts()
    return [] if facts is None else [row["path"] for row in facts["files_changed_since_session_start"]]


def test_undo_after_apply_takes_back_only_the_last_task(tmp_path):
    session = _session(tmp_path)
    _keep(session, "a.py", b"a = 1\n")
    _keep(session, "b.py", b"b = 1\n")
    assert session.apply() == ["a.py", "b.py"] and _repo(session) == (b"a = 1\n", b"b = 1\n")
    assert _told_to_the_model(session) == []  # applied work is the new starting point

    assert session.undo() == "undid task 2: 'task 2'"
    assert [record.kept for record in session.history] == [True, False]
    assert _told_to_the_model(session) == ["b.py"]  # the session copy now differs from the repository
    assert _repo(session) == (b"a = 1\n", b"b = 1\n")  # /undo never writes the repository

    assert session.apply() == ["b.py"]
    assert _repo(session) == (b"a = 1\n", b"b = 0\n")


def test_undo_twice_drops_the_tasks_newest_first(tmp_path):
    session = _session(tmp_path)
    _keep(session, "a.py", b"a = 1\n")
    _keep(session, "b.py", b"b = 1\n")

    assert session.undo() == "undid task 2: 'task 2'"
    assert _told_to_the_model(session) == ["a.py"]
    assert [(session.copy / name).read_bytes() for name in ("a.py", "b.py")] == [b"a = 1\n", b"b = 0\n"]

    assert session.undo() == "undid task 1: 'task 1'"
    assert [record.kept for record in session.history] == [False, False]
    assert session.facts() is None
    assert session.undo() == "nothing to undo"
    assert session.apply() == [] and _repo(session) == (b"a = 0\n", b"b = 0\n")


@pytest.mark.parametrize("linked", ["a.py", "pkg/a.py"], ids=["file", "parent-directory"])
def test_a_link_left_by_a_task_is_never_read_into_the_session(tmp_path, linked):
    session = _session(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.py").write_bytes(b"secret = 'not the user repository'\n")
    record = _attempt(session, [linked])
    workspace = Path(record.run_dir) / "workspace"
    if linked == "a.py":
        (workspace / "a.py").symlink_to(outside / "a.py")
    else:
        (workspace / "pkg").symlink_to(outside, target_is_directory=True)
    with pytest.raises(workcopy.WorkCopyError, match="symlink in candidate path"):
        session._promote(record)
    assert not record.kept and session.apply() == []
    assert _repo(session) == (b"a = 0\n", b"b = 0\n")
