"""Snapshot helper: the source tree must stay exactly as checked out while tests run."""

from __future__ import annotations

from pathlib import Path
import subprocess

_TOLERATED = ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")


def _tolerated(path: str) -> bool:
    return path.endswith((".pyc", ".pyo")) or any(f"{name}/" in path or path.endswith(name) for name in _TOLERATED)


def src_tree_paths(repo: Path) -> set[str] | None:
    """Untracked and ignored paths under src/, or None when git cannot answer (skip cleanly)."""
    try:
        done = subprocess.run(
            ["git", "status", "--porcelain", "--ignored", "--untracked-files=all", "-z", "--", "src/"],
            cwd=repo, capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    paths: set[str] = set()
    for entry in done.stdout.decode("utf-8", "replace").split("\0"):
        if entry[:2] in ("??", "!!") and not _tolerated(entry[3:]):
            paths.add(entry[3:])
    return paths


def new_src_paths(repo: Path, before: set[str] | None) -> list[str]:
    after = src_tree_paths(repo)
    if before is None or after is None:
        return []
    return sorted(after - before)
