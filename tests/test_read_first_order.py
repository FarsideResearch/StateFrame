"""Tests for READ FIRST file selection, import ordering and the byte budget."""

from __future__ import annotations

import os
import time
from pathlib import Path

from kernel_read_first_order import plan, product_files


def _write(root: Path, rel: str, text: str = "") -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _paths(result) -> list[str]:
    return [entry.path for entry in result.entries]


def test_small_repo_whole_order_and_exclusions(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/a.py", "import pkg.b\n")
    _write(tmp_path, "pkg/b.py", "X = 1\n")
    _write(tmp_path, "tests/test_x.py", "from pkg.a import *\n")
    _write(tmp_path, "tests/_witness/test_w.py", "def test_w():\n    assert True\n")
    _write(tmp_path, "tests/test_hidden.py", "def test_h():\n    assert True\n")

    result = plan(tmp_path, "fix the thing", ["tests/test_x.py"], budget=64000)

    assert _paths(result) == ["pkg/__init__.py", "pkg/b.py", "pkg/a.py", "tests/test_x.py"]
    assert result.scope == "whole_repo"
    assert result.over_budget is False
    assert all(entry.text is not None for entry in result.entries)
    roles = {entry.path: entry.role for entry in result.entries}
    assert roles["tests/test_x.py"] == "public test"
    assert roles["pkg/a.py"] == "module"
    expected_bytes = sum(len(e.text.encode("utf-8")) for e in result.entries if e.text is not None)
    assert result.file_bytes == expected_bytes


def test_relative_import_orders_dependency_first(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/aaa.py", "from .zzz import X\n")
    _write(tmp_path, "pkg/zzz.py", "X = 1\n")

    result = plan(tmp_path, "", [], budget=64000)

    assert _paths(result) == ["pkg/__init__.py", "pkg/zzz.py", "pkg/aaa.py"]


def test_cycle_is_broken_deterministically(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/a.py", "import pkg.b\n")
    _write(tmp_path, "pkg/b.py", "import pkg.a\n")

    first = plan(tmp_path, "", [], budget=64000)
    second = plan(tmp_path, "", [], budget=64000)

    assert _paths(first) == ["pkg/__init__.py", "pkg/a.py", "pkg/b.py"]
    assert _paths(first) == _paths(second)


def test_over_budget_neighbourhood_keeps_seeds_whole(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/a.py", "import pkg.b\n\ndef target_fn():\n    return 1\n" + "# pad\n" * 200)
    _write(tmp_path, "pkg/b.py", "X = 1\n" + "# pad\n" * 200)
    _write(tmp_path, "pkg/c.py", "Y = 2\n" + "# pad\n" * 400)
    _write(tmp_path, "tests/test_x.py",
           "from pkg.a import target_fn\n\ndef test_x():\n    assert target_fn() == 1\n")

    result = plan(tmp_path, "fix target_fn in the pipeline", ["tests/test_x.py"], budget=2000)

    assert result.scope == "neighbourhood"
    assert result.over_budget is True
    assert result.file_bytes <= 2000
    by_path = {entry.path: entry for entry in result.entries}
    assert by_path["pkg/a.py"].text is not None  # named in the issue: whole
    assert by_path["pkg/b.py"].text is None  # imported by a, no budget left: outline
    assert by_path["pkg/b.py"].source.startswith("X = 1")
    assert by_path["tests/test_x.py"].text is not None  # public tests always whole
    assert "pkg/c.py" not in by_path  # unrelated to the seeds: outside the scope
    assert _paths(result) == ["pkg/__init__.py", "pkg/b.py", "pkg/a.py", "tests/test_x.py"]


def test_excluded_dirs_never_listed(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/m.py", "X = 1\n")
    _write(tmp_path, "pkg/test_m.py", "")
    _write(tmp_path, ".venv/lib/junk.py", "")
    _write(tmp_path, "venv/lib/junk.py", "")
    _write(tmp_path, "pkg/__pycache__/junk.py", "")
    _write(tmp_path, "node_modules/x/junk.py", "")
    _write(tmp_path, ".git/hooks/junk.py", "")
    _write(tmp_path, "lib/site-packages/junk.py", "")

    assert product_files(tmp_path, []) == ["pkg/__init__.py", "pkg/m.py"]
    assert _paths(plan(tmp_path, "", [], budget=64000)) == ["pkg/__init__.py", "pkg/m.py"]


def test_public_tests_reject_escape_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write(repo, "pkg/a.py", "X = 1\n")
    _write(repo, "tests/test_x.py", "def test_x():\n    pass\n")
    outside = tmp_path / "x.py"
    outside.write_text("Y = 2\n", encoding="utf-8")
    os.symlink(outside, repo / "tests" / "link.py")
    os.symlink(outside, repo / "pkg" / "escape.py")

    public = ["../x.py", str(outside), "tests/link.py", "tests/test_x.py"]
    result = plan(repo, "", public, budget=64000)

    assert [e.path for e in result.entries if e.role == "public test"] == ["tests/test_x.py"]
    assert "pkg/escape.py" not in product_files(repo, public)
    assert "pkg/escape.py" not in _paths(result)


def test_unreadable_and_oversized_files_are_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/keep.py", "X = 1\n")
    (tmp_path / "pkg" / "bad.py").write_bytes(b"\xff\xfe\x00bad")
    (tmp_path / "pkg" / "big.py").write_bytes(b"#" * 1_000_001)

    result = plan(tmp_path, "", [], budget=64000)

    assert _paths(result) == ["pkg/__init__.py", "pkg/keep.py"]


def test_scale_5000_modules_is_neighbourhood_and_fast(tmp_path: Path) -> None:
    for pkg in range(50):
        _write(tmp_path, f"pkg{pkg}/__init__.py", "")
        for mod in range(100):
            prev = f"import pkg{pkg}.m{mod - 1}\n" if mod else ""
            _write(tmp_path, f"pkg{pkg}/m{mod}.py", f"{prev}def f{pkg}_{mod}():\n    return {mod}\n")
    _write(tmp_path, "tests/test_x.py", "import pkg0.m0\n")

    started = time.process_time()
    result = plan(tmp_path, "change f0_99", ["tests/test_x.py"], budget=64000)
    elapsed = time.process_time() - started

    assert elapsed < 20, elapsed  # CPU seconds: load-robust under -n 16
    assert result.scope == "neighbourhood"
    assert result.file_bytes <= 64000
    assert len(result.entries) < 5000
