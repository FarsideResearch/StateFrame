"""The compact candidate capture: a scandir walk that must write the records the pathlib walk wrote."""
from __future__ import annotations

import base64
import difflib
import hashlib
import inspect
import json
import os
from pathlib import Path

import kernel_bridge_evidence as evidence
import pytest

from stateframe import _child


def reference_capture(parent: Path, destination, root, row, proposals, *, private_witnesses=None) -> str:
    """The compact capture as released (0.12.36), kept as the oracle; returns the record text."""
    skip = {"__pycache__", ".pytest_cache", ".test-tmp"}

    def parent_bytes(rel):
        path = parent / rel
        return path.read_bytes() if path.is_file() and not path.is_symlink() else None

    folder = Path(destination).resolve()
    root = Path(root)
    if folder.is_relative_to(root.resolve()):
        raise ValueError("candidate evidence must remain outside the worker root")
    folder.mkdir(parents=True, exist_ok=True)
    declared = set((row.get("files") or {}).keys())
    files = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if skip & set(rel.parts) or path.is_symlink() or not path.is_file():
            continue
        name = rel.as_posix()
        data = path.read_bytes()
        expected = private_witnesses.get(name) if private_witnesses else None
        if expected is not None and hashlib.sha256(data).hexdigest() == expected:
            continue
        if name in declared or parent_bytes(name) != data:
            files[name] = data
    tracked = declared | set(row.get("original_test_hashes", ()))
    if private_witnesses:
        tracked.difference_update(name for name, sha in private_witnesses.items() if sha is None)
    deleted = sorted(name for name in tracked if parent_bytes(name) is not None
                     and not (root / name).exists())
    target = str(row.get("path") or "")
    candidate = files.get(target, b"").decode("utf-8", errors="replace")
    before = (parent_bytes(target) or b"").decode("utf-8", errors="replace")
    record = {"proposals": proposals, "target": target, "capture": "stateframe-compact/1",
              "files_base64": {n: base64.b64encode(d).decode("ascii") for n, d in files.items()},
              "deleted_files": deleted,
              "file_hashes": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()},
              "patch": "".join(difflib.unified_diff(
                  before.splitlines(keepends=True), candidate.splitlines(keepends=True),
                  fromfile=target + ".parent", tofile=target))}
    return json.dumps(record, sort_keys=True, indent=1) + "\n"


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def tree(tmp_path):
    """A parent snapshot and a sandbox copy with the awkward cases the capture must agree on."""
    parent, root = tmp_path / "parent", tmp_path / "root"
    files = {
        "app/target.py": b"def f():\n    return 1\n",
        "app/same.py": b"x = 1\n",
        "app/deep/nested/mod.py": b"y = 2\n",
        "tests/test_app.py": b"def test(): pass\n",
        "tests/removed.py": b"gone\n",
        "data/blob.bin": bytes(range(256)) * 3,
        "data/latin.txt": "café".encode("latin-1"),
        ".hidden": b"dot\n",
        "empty.txt": b"",
        "witness_test.py": b"assert True\n",
    }
    for name, data in files.items():
        write(parent / name, data)
        write(root / name, data)
    write(root / "app/target.py", b"def f():\n    return 2\n")
    write(root / "app/new_file.py", b"new\n")
    (root / "tests/removed.py").unlink()
    write(root / "__pycache__/x.pyc", b"cache")
    write(root / "app/__pycache__/y.pyc", b"cache")
    write(root / ".pytest_cache/v", b"cache")
    write(root / "pkg/.test-tmp", b"skipped file name")
    write(root / "link_target_dir/inner.py", b"inner\n")
    (root / "linked_dir").symlink_to("link_target_dir")
    (root / "linked_file.py").symlink_to("app/same.py")
    (root / "dangling").symlink_to("nowhere")
    (parent / "parent_link.py").symlink_to("app/same.py")
    write(root / "parent_link.py", b"x = 1\n")
    row = {"path": "app/target.py", "files": {"app/target.py": "", "app/missing.py": ""},
           "original_test_hashes": {"tests/test_app.py": "h", "tests/removed.py": "h"}}
    return parent, root, row, tmp_path / "out"


def test_full_capture_matches_released_records(monkeypatch, tree):
    parent, root, row, out = tree
    monkeypatch.setattr(evidence, "capture_candidate", evidence.capture_candidate)
    assert _child.install_compact_capture(parent) is None
    witnesses = {"witness_test.py": hashlib.sha256(b"assert True\n").hexdigest(), "tests/removed.py": None}
    for step, kwargs in enumerate(({}, {"private_witnesses": witnesses}, {"private_witnesses": {}})):
        evidence.capture_candidate(str(out), root, row, step, **kwargs)
        assert (out / f"{step:04d}.json").read_text() == reference_capture(
            parent, tmp := out.parent / f"ref{step}", root, row, step, **kwargs)
        assert tmp.is_dir()
    record = json.loads((out / "0000.json").read_text())
    assert "link_target_dir/inner.py" in record["files_base64"]
    assert not any(name.startswith("linked_dir/") for name in record["files_base64"])
    assert "tests/removed.py" in record["deleted_files"]


def test_walk_lists_the_same_entries_as_pathlib(tree):
    _parent, root, _row, _out = tree
    blocked = root / "blocked"
    write(blocked / "secret.py", b"s\n")
    listing_only = root / "listing_only"
    write(listing_only / "visible.py", b"v\n")
    blocked.chmod(0)
    try:
        expected = [path.relative_to(root).as_posix() for path in sorted(root.rglob("*"))
                    if not (_child.CAPTURE_SKIP_PARTS & set(path.relative_to(root).parts))]
        assert _child._capture_entries(root) == expected
    finally:
        blocked.chmod(0o755)


def test_unsearchable_directory_fails_like_pathlib(monkeypatch, tree):
    parent, root, row, out = tree
    listing_only = root / "listing_only"
    write(listing_only / "visible.py", b"v\n")
    listing_only.chmod(0o444)
    monkeypatch.setattr(evidence, "capture_candidate", evidence.capture_candidate)
    _child.install_compact_capture(parent)
    try:
        try:
            expected = ("ok", reference_capture(parent, out.parent / "ref", root, row, 0))
        except OSError as error:
            expected = ("error", type(error), error.errno, error.filename)
        try:
            evidence.capture_candidate(str(out), root, row, 0)
            actual = ("ok", (out / "0000.json").read_text())
        except OSError as error:
            actual = ("error", type(error), error.errno, error.filename)
        assert actual == expected
    finally:
        listing_only.chmod(0o755)


def capture_both(monkeypatch, tree, step=0, **kwargs):
    """Run the installed capture and the released one on the same tree; return both records."""
    parent, root, row, out = tree
    monkeypatch.setattr(evidence, "capture_candidate", evidence.capture_candidate)
    _child.install_compact_capture(parent)
    evidence.capture_candidate(str(out), root, row, step, **kwargs)
    produced = (out / f"{step:04d}.json").read_text()
    expected = reference_capture(parent, out.parent / "reference", root, row, step, **kwargs)
    return produced, expected


def test_special_files_and_odd_names_match_released_records(monkeypatch, tree):
    parent, root, row, out = tree
    os.mkfifo(root / "pipe")
    os.mkfifo(parent / "app/same_pipe")
    write(root / "app/same_pipe", b"regular here, fifo in parent\n")
    write(root / "bad\udcffname.py", b"non utf8 name\n")
    write(root / "sp ace/a b.py", b"s\n")
    write(root / "a-b/x.py", b"1\n")
    write(root / "a.b/x.py", b"2\n")
    write(root / "a/b.py", b"3\n")
    write(root / "a0.py", b"4\n")
    write(root / "nested/__pycache__/z.pyc", b"skipped\n")
    write(root / "nested/.pytest_cache/z", b"skipped\n")
    (root / "dir_link_to_file").symlink_to("empty.txt")
    (root / "loop").symlink_to("loop")
    (parent / "parent_dir_link").symlink_to("app")
    write(root / "parent_dir_link", b"file here, dir link in parent\n")
    (parent / "parent_broken").symlink_to("nowhere")
    write(root / "parent_broken", b"file here, broken link in parent\n")
    produced, expected = capture_both(monkeypatch, (parent, root, row, out))
    assert produced == expected
    files = json.loads(produced)["files_base64"]
    assert "app/same_pipe" in files and "pipe" not in files
    assert not any("__pycache__" in name or ".pytest_cache" in name for name in files)


def test_walk_order_matches_pathlib_for_separator_neighbours(tree):
    _parent, root, _row, _out = tree
    for name in ("a/b.py", "a-b/x.py", "a.b/x.py", "a0.py", "a b/x.py", "A/y.py", "a/B.py"):
        write(root / name, b"x\n")
    expected = [path.relative_to(root).as_posix() for path in sorted(root.rglob("*"))
                if not (_child.CAPTURE_SKIP_PARTS & set(path.relative_to(root).parts))]
    assert _child._capture_entries(root) == expected


def test_file_vanishing_between_walk_and_read_is_skipped_like_pathlib(monkeypatch, tree):
    parent, root, row, out = tree
    entries = _child._capture_entries
    victim = root / "app/same.py"

    def vanishing(walked_root):
        names = entries(walked_root)
        victim.unlink()
        return names

    monkeypatch.setattr(_child, "_capture_entries", vanishing)
    monkeypatch.setattr(evidence, "capture_candidate", evidence.capture_candidate)
    _child.install_compact_capture(parent)
    evidence.capture_candidate(str(out), root, row, 0)
    produced = (out / "0000.json").read_text()
    # The released walk would have listed the file, then skipped it when is_file() came back false.
    assert produced == reference_capture(parent, out.parent / "reference", root, row, 0)
    assert "app/same.py" not in json.loads(produced)["files_base64"]


def test_directory_vanishing_during_the_walk_is_skipped(tree, monkeypatch):
    _parent, root, _row, _out = tree
    real_scandir = os.scandir

    def flaky(path="."):
        if os.fspath(path).endswith("deep"):
            raise FileNotFoundError(2, "vanished", os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", flaky)
    names = _child._capture_entries(root)
    assert "app/deep" in names
    assert not any(name.startswith("app/deep/") for name in names)


def test_unreadable_file_raises_like_the_released_capture(monkeypatch, tree):
    parent, root, row, out = tree
    locked = root / "app/same.py"
    locked.chmod(0)
    monkeypatch.setattr(evidence, "capture_candidate", evidence.capture_candidate)
    _child.install_compact_capture(parent)
    try:
        try:
            reference_capture(parent, out.parent / "reference", root, row, 0)
            expected = None
        except OSError as error:
            expected = (type(error), error.errno, error.filename)
        try:
            evidence.capture_candidate(str(out), root, row, 0)
            actual = None
        except OSError as error:
            actual = (type(error), error.errno, error.filename)
        assert actual == expected
    finally:
        locked.chmod(0o644)


def test_repeated_boundary_keeps_the_agreement_check(monkeypatch, tree):
    parent, root, row, out = tree
    monkeypatch.setattr(evidence, "capture_candidate", evidence.capture_candidate)
    _child.install_compact_capture(parent)
    evidence.capture_candidate(str(out), root, row, 0)
    evidence.capture_candidate(str(out), root, row, 0)
    write(root / "app/new_file.py", b"changed\n")
    with pytest.raises(ValueError, match="captured twice with different contents"):
        evidence.capture_candidate(str(out), root, row, 0)


def test_walk_runs_under_the_shipped_installer_path():
    """The real capture is installed by _child._main for every profile (the engine's own is replaced)."""
    source = inspect.getsource(_child._main)
    assert "install_compact_capture(Path(spec[\"parent_snapshot\"]))" in source

