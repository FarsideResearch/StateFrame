"""Tests for the READ FIRST public-test suite runner."""
from __future__ import annotations

from pathlib import Path
import sys
import textwrap

from stateframe.engine.kernel_read_first_suite import (
    SUITE_TAIL_CHARS,
    SuiteResult,
    run_once,
)


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _cache_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.name in {".pytest_cache", "__pycache__"})


def test_mixed_pass_and_fail_reports_counts_and_leaves_root_clean(tmp_path: Path) -> None:
    root = tmp_path / "starter"
    _write(root / "tests" / "test_ok.py", "def test_ok():\n    assert True\n")
    _write(root / "tests" / "test_bad.py", "def test_bad():\n    assert 1 == 2\n")

    result = run_once(root, ["tests/test_ok.py", "tests/test_bad.py"], sys.executable)

    assert isinstance(result, SuiteResult)
    assert result.exit == "1"
    assert result.passed == "1"
    assert result.failed == "1"
    assert result.errors == "0"
    assert any(line.startswith("FAILED ") and "test_bad" in line for line in result.summary)
    assert result.command.startswith(f"{Path(sys.executable).name} -m pytest -q -p no:cacheprovider ")
    assert result.command.endswith("tests/test_ok.py tests/test_bad.py")
    assert _cache_dirs(root) == []


def test_all_passing_exit_zero(tmp_path: Path) -> None:
    root = tmp_path / "starter"
    _write(root / "test_fine.py", "def test_a():\n    assert True\n\ndef test_b():\n    assert True\n")

    result = run_once(root, ["test_fine.py"], sys.executable)

    assert result is not None
    assert result.exit == "0"
    assert result.passed == "2"
    assert result.failed == "0"
    assert result.summary == ()


def test_invalid_paths_return_none(tmp_path: Path) -> None:
    root = tmp_path / "starter"
    _write(root / "real.py", "def test_x():\n    assert True\n")
    _write(tmp_path / "outside.py", "def test_o():\n    assert True\n")
    (root / "linked_out.py").symlink_to(tmp_path / "outside.py")
    (root / "pkg").mkdir()

    bad_paths = [
        "../x.py",
        str(root / "real.py"),  # absolute
        "missing.py",
        "pkg",  # directory, not a file
        "linked_out.py",  # symlink escaping the root
        "",
        "-p",
    ]
    assert run_once(root, bad_paths, sys.executable) is None
    assert run_once(root, [], sys.executable) is None


def test_invalid_paths_are_dropped_and_valid_ones_still_run(tmp_path: Path) -> None:
    root = tmp_path / "starter"
    _write(root / "test_fine.py", "def test_a():\n    assert True\n")

    result = run_once(root, ["../nope.py", "test_fine.py"], sys.executable)

    assert result is not None
    assert result.command.endswith(" test_fine.py")
    assert result.exit == "0"


def test_timeout_reports_timeout_and_unknown_counts(tmp_path: Path) -> None:
    root = tmp_path / "starter"
    _write(root / "test_slow.py", "import time\n\ndef test_slow():\n    time.sleep(5)\n")

    result = run_once(root, ["test_slow.py"], sys.executable, timeout=1)

    assert result is not None
    assert result.exit == "timeout"
    assert (result.passed, result.failed, result.errors) == ("?", "?", "?")
    assert result.seconds < 4
    assert _cache_dirs(root) == []


def test_unrunnable_python_reports_error_with_type_name_only(tmp_path: Path) -> None:
    root = tmp_path / "starter"
    _write(root / "test_fine.py", "def test_a():\n    assert True\n")

    result = run_once(root, ["test_fine.py"], str(tmp_path / "no-such-python"))

    assert result is not None
    assert result.exit == "error"
    assert result.tail == "FileNotFoundError"
    assert (result.passed, result.failed, result.errors) == ("?", "?", "?")


def test_tail_is_capped_to_last_chunk_of_output(tmp_path: Path) -> None:
    root = tmp_path / "starter"
    _write(
        root / "test_loud.py",
        """
        def test_loud():
            print("y" * 20000)
            assert False
        """,
    )

    result = run_once(root, ["test_loud.py"], sys.executable)

    assert result is not None
    assert result.exit == "1"
    assert len(result.tail) == SUITE_TAIL_CHARS
    assert "1 failed" in result.tail
