"""The src-tree guard sees new files, tolerates bytecode caches, and skips without git."""

from __future__ import annotations

from pathlib import Path
import subprocess

import src_tree_guard as guard


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *args],
                   cwd=repo, check=True, capture_output=True)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src/pkg").mkdir(parents=True)
    (repo / "src/pkg/mod.py").write_text("x = 1\n")
    (repo / ".gitignore").write_text("ignored-out/\n")
    _git(repo.parent, "init", "-q", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def test_detects_new_untracked_and_ignored_paths(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    before = guard.src_tree_paths(repo)
    assert before == set()
    (repo / "src/pkg/continuation-workspaces/abc/repo").mkdir(parents=True)
    (repo / "src/pkg/continuation-workspaces/abc/allocation.json").write_text("{}")
    assert guard.new_src_paths(repo, before) == ["src/pkg/continuation-workspaces/abc/allocation.json"]


def test_tolerates_bytecode_and_pytest_cache(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    before = guard.src_tree_paths(repo)
    (repo / "src/pkg/__pycache__").mkdir()
    (repo / "src/pkg/__pycache__/mod.cpython-312.pyc").write_bytes(b"x")
    (repo / "src/pkg/stray.pyc").write_bytes(b"x")
    (repo / "src/.pytest_cache").mkdir()
    (repo / "src/.pytest_cache/v").write_text("1")
    assert guard.new_src_paths(repo, before) == []


def test_skips_cleanly_without_git(tmp_path: Path) -> None:
    assert guard.src_tree_paths(tmp_path) is None
    assert guard.new_src_paths(tmp_path, None) == []
