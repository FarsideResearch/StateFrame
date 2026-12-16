"""Review diffs distinguish empty additions from omitted binary content."""

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

from stateframe import workcopy


def _files(root, files):
    root.mkdir()
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    return root


def _work(tmp_path, updates, initial=None):
    before = initial or {}
    return workcopy.WorkCopy(
        original=_files(tmp_path / "source", before),
        copy=_files(tmp_path / "copy", updates),
        baseline={path: hashlib.sha256(data).hexdigest() for path, data in before.items()},
    )


def _notice(path):
    return f"binary/line-ending change: {path} (text diff omitted; byte-level change recorded).\n"


def test_review_represents_empty_marker_with_both_scans(tmp_path):
    rel = "ui/__init__.py"
    work = _work(tmp_path, {rel: b""})
    scanned = []
    diff = workcopy.unified_diff(work, scan_bytes=scanned.append)
    assert scanned == [rel.encode(), b"", b""]
    assert diff == "diff --git a/ui/__init__.py b/ui/__init__.py\nnew file mode 100644\n\n"
    assert workcopy.changed_files(work) == {rel: "added"}


def test_marker_boundaries_do_not_absorb_neighboring_text_hunks(tmp_path):
    work = _work(tmp_path, {"a-1": b"", "b": b"line\n", "c": b"", "d": b""})
    assert workcopy.unified_diff(work) == (
        "diff --git a/a-1 b/a-1\nnew file mode 100644\n\n"
        "--- /dev/null\n+++ b/b\n@@ -0,0 +1 @@\n+line\n"
        "diff --git a/c b/c\nnew file mode 100644\n\n"
        "diff --git a/d b/d\nnew file mode 100644\n\n"
    )


@pytest.mark.parametrize("path", ["part one", 'quote"', "tab\tstop", "line\nbreak", "café"])
def test_paths_requiring_quoting_keep_the_notice(tmp_path, path):
    work = _work(tmp_path, {path: b""})
    assert workcopy.unified_diff(work) == _notice(path)


@pytest.mark.parametrize("value", [b"\xff", b"opaque\x00data"])
def test_omitted_binary_data_stays_omitted(tmp_path, value):
    work = _work(tmp_path, {"tag": value})
    assert workcopy.unified_diff(work) == _notice("tag")


def test_zero_bytes_are_not_enough_to_infer_creation(tmp_path):
    work = _work(tmp_path, {"same": b"", "edited": b""}, {"same": b"", "gone": b"", "edited": b"a\n"})
    assert workcopy.unified_diff(work) == (
        "--- a/edited\n+++ b/edited\n@@ -1 +0,0 @@\n-a\n" + _notice("gone")
    )


def test_executable_mode_does_not_claim_100644(tmp_path):
    work = _work(tmp_path, {"tag": b""})
    target = work.copy / "tag"
    if hasattr(target, "chmod"):
        target.chmod(0o700)
        if target.stat().st_mode & 0o111:
            assert workcopy.unified_diff(work) == _notice("tag")


def test_unverified_mode_does_not_claim_100644(tmp_path, monkeypatch):
    work = _work(tmp_path, {"tag": b""})
    target = work.copy / "tag"
    assert workcopy.unified_diff(work) == "diff --git a/tag b/tag\nnew file mode 100644\n\n"
    real_lstat = Path.lstat
    scanned = []

    def unavailable(self):
        # Older pathlib uses lstat for symlink discovery before the first scan.
        if self == target and scanned:
            raise OSError("mode unavailable")
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", unavailable)
    assert workcopy.unified_diff(work, scan_bytes=scanned.append) == _notice("tag")


@pytest.mark.skipif(shutil.which("git") is None, reason="requires Git")
def test_git_receives_empty_files_on_both_sides_of_text_change(tmp_path):
    files = {"a/__init__.py": b"", "b.py": b"value = 2", "c/py.typed": b""}
    work = _work(tmp_path, files)
    receiver = tmp_path / "receiver"
    receiver.mkdir()
    subprocess.run(
        ["git", "apply", "--no-index", "-"],
        cwd=receiver,
        input=workcopy.unified_diff(work).encode(),
        check=True,
        capture_output=True,
    )
    for name, expected in files.items():
        assert (receiver / name).read_bytes() == expected
