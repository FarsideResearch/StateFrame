"""Starter public tests, concatenated deterministically within a byte budget for model prompts."""

from __future__ import annotations

import os
from pathlib import Path, PurePath

TESTS_BUDGET_BYTES = 96_000
_SKIP_DIRS = frozenset({"__pycache__", "_witness"})


def collect_tests(root: str | os.PathLike[str]) -> str:
    """Concatenate the starter's public test files under root/tests, deterministically and within budget.

    Files are visited in sorted walk order. Symlinks, __init__.py, and anything under __pycache__ or _witness
    are skipped. Once the next file would push the total past TESTS_BUDGET_BYTES, collection stops, so the
    output is a stable prefix of the full listing. A missing tests dir yields "".
    """
    root_path = Path(os.fspath(root))
    tests_dir = root_path / "tests"
    if not tests_dir.is_dir():
        return ""

    parts: list[str] = []
    total = 0
    for dirpath, dirs, files in os.walk(tests_dir):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in sorted(files):
            if not name.endswith(".py") or name == "__init__.py":
                continue
            file_path = os.path.join(dirpath, name)
            if os.path.islink(file_path):
                continue
            try:
                with open(file_path, encoding="utf-8") as handle:
                    file_text = handle.read()
            except (UnicodeDecodeError, OSError):
                continue
            rel = PurePath(os.path.relpath(file_path, root_path)).as_posix()
            chunk = f"=== {rel} ===\n{file_text}\n"
            chunk_bytes = len(chunk.encode("utf-8"))
            if total + chunk_bytes > TESTS_BUDGET_BYTES:
                return "".join(parts)
            parts.append(chunk)
            total += chunk_bytes
    return "".join(parts)
