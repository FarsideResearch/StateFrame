"""kernel_check_argv: byte-identical under the bound, host-written argfile over it, fail closed otherwise."""
from __future__ import annotations

import sys

import pytest

from kernel_check_argv import CheckArgvUnbounded, bounded_argv, fits, is_pytest
from kernel_execution_policy import MAX_ARGV_ITEMS

PREFIX = [sys.executable, "-m", "pytest", "-q"]


def _files(root, count):
    for i in range(count):
        (root / f"t{i}_test.py").write_text("def test_a():\n    pass\n")
    return [f"t{i}_test.py" for i in range(count)]


def test_under_bound_is_identity(tmp_path):
    targets = _files(tmp_path, 5)
    result = bounded_argv(PREFIX, targets, tmp_path)
    assert result.mode == "direct" and result.argv == PREFIX + targets and result.argfile is None
    assert not (tmp_path / ".stateframe").exists()


def test_over_bound_uses_readonly_argfile(tmp_path):
    targets = _files(tmp_path, MAX_ARGV_ITEMS + 10)
    result = bounded_argv(PREFIX, targets, tmp_path)
    assert result.mode == "argfile" and fits(result.argv) and result.argv[:-1] == PREFIX
    assert (tmp_path / result.argfile).read_text().splitlines() == targets
    assert not (tmp_path / result.argfile).stat().st_mode & 0o222


def test_non_pytest_over_bound_fails_closed(tmp_path):
    with pytest.raises(CheckArgvUnbounded, match="bound"):
        bounded_argv(["echo"], [f"a{i}" for i in range(300)], tmp_path)


def test_is_pytest():
    assert is_pytest(["pytest", "-q"]) and is_pytest(PREFIX) and not is_pytest(["make", "test"])


def test_split_selection_on_an_argument_tail_without_launcher(tmp_path):
    from kernel_check_argv import split_selection

    (tmp_path / "t.py").write_text("")
    assert split_selection(["-q", "t.py"], tmp_path) == (["-q"], ["t.py"])
    assert split_selection(["t.py"], tmp_path) == ([], ["t.py"])
    assert split_selection(["-k", "t.py"], tmp_path) == (["-k", "t.py"], [])
