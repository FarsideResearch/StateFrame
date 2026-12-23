"""The grading copy of the working tree copes with awkward files.

Inside the top-level test temp area (.test-tmp) nothing ends a run and nothing is copied. Anywhere
else, an entry that cannot be read is named to the user, never skipped, and left exactly as it was.
"""
from __future__ import annotations

import os
import socket
import stat
from pathlib import Path

import pytest
from kernel_continuation_workspace import ContinuationWorkspace, WorkspaceError

LEFTOVER_KINDS = ("unreadable-file", "unreadable-folder", "frozen-folder", "fifo", "socket",
                  "dangling-link", "looping-link", "deep-path")
pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason="root reads files without read permission")


def _leave(folder: Path, kind: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "unreadable-file":
        (folder / "config.ini").write_text("x")
        (folder / "config.ini").chmod(0o200)  # write-only, as the project test that found this
    elif kind in {"unreadable-folder", "frozen-folder"}:
        (folder / "closed").mkdir()
        (folder / "closed" / "inner").write_text("x")
        (folder / "closed").chmod(0 if kind == "unreadable-folder" else 0o500)
    elif kind == "fifo":
        os.mkfifo(folder / "pipe")
    elif kind == "socket":
        previous = os.getcwd()
        os.chdir(folder)  # socket paths are limited to about 100 bytes
        try:
            server = socket.socket(socket.AF_UNIX)
            server.bind("sock")
            server.close()
        finally:
            os.chdir(previous)
    elif kind == "dangling-link":
        (folder / "dangling").symlink_to("nowhere")
    elif kind == "looping-link":
        (folder / "loop").symlink_to("loop")
    else:
        fd = os.open(folder, os.O_RDONLY)
        try:
            for _ in range(30):
                os.mkdir("d" * 200, dir_fd=fd)
                child = os.open("d" * 200, os.O_RDONLY, dir_fd=fd)
                os.close(fd)
                fd = child
        finally:
            os.close(fd)


def _restore(root: Path) -> None:
    for directory, names, files, fd in os.fwalk(root):
        for name in names + files:
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode):
                os.chmod(name, stat.S_IMODE(info.st_mode) | stat.S_IRWXU, dir_fd=fd)


@pytest.fixture
def tree(tmp_path):
    """A small project. Permissions are restored afterwards so that pytest can remove it."""
    root = tmp_path / "project"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "app.py").write_text("value = 1\n")
    yield root
    _restore(tmp_path)


def _temp(root: Path) -> Path:
    return root / ".test-tmp" / "pytest-of-x" / "case0"


def _session(tmp_path: Path, tree: Path):
    session = ContinuationWorkspace.create(tmp_path / "sessions", task_digest="sha256:" + "a" * 64)
    root = session.directory / "repo"
    tree.rename(root)
    session._write("initialized.json", {"root": "repo"})
    return session, root


@pytest.mark.parametrize("kind", LEFTOVER_KINDS)
def test_grading_copy_leaves_out_the_test_temp_area(tmp_path, tree, kind):
    _leave(_temp(tree), kind)
    session, root = _session(tmp_path, tree)
    with session:
        copy = session.grading_copy(root)
    assert (copy / "pkg" / "app.py").read_text() == "value = 1\n"
    assert not (copy / ".test-tmp").exists()


def test_grading_copy_keeps_a_project_folder_that_shares_the_name(tmp_path, tree):
    (tree / "pkg" / ".test-tmp").mkdir()
    (tree / "pkg" / ".test-tmp" / "fixture.txt").write_text("kept\n")
    session, root = _session(tmp_path, tree)
    with session:
        copy = session.grading_copy(root)
    assert (copy / "pkg" / ".test-tmp" / "fixture.txt").read_text() == "kept\n"


@pytest.mark.parametrize("kind", ("unreadable-file", "unreadable-folder"))
def test_grading_copy_names_an_unreadable_project_entry_and_leaves_it_alone(tmp_path, tree, kind):
    _leave(tree / "pkg", kind)
    session, root = _session(tmp_path, tree)
    name = "pkg/config.ini" if kind == "unreadable-file" else "pkg/closed"
    before = (root / name).lstat()
    with session, pytest.raises(WorkspaceError) as raised:
        session.grading_copy(root)
    message = str(raised.value)
    assert message.startswith(f"cannot read {name} (") and "run again" in message
    assert str(tmp_path) not in message
    after = (root / name).lstat()
    assert (after.st_mode, after.st_size, after.st_mtime_ns) == (before.st_mode, before.st_size, before.st_mtime_ns)
    assert not (session.directory / "grading.json").exists()


def test_grading_copy_keeps_links_as_links(tmp_path, tree):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n")
    (tree / "pkg" / "link").symlink_to(outside)
    session, root = _session(tmp_path, tree)
    with session:
        copy = session.grading_copy(root)
    assert (copy / "pkg" / "link").is_symlink() and os.readlink(copy / "pkg" / "link") == str(outside)
