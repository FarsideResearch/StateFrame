"""Over-bound pytest selections run through an args file; small ones stay byte-identical."""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

from stateframe import outer_checks, runner
from stateframe.engine import kernel_reason_log as reason_log
from kernel_check_argv import CheckArgvUnbounded, bounded_argv
from _sandbox_capability import require_host_user_namespace


@pytest.fixture
def needs_sandbox(tmp_path):
    """The outer check runs inside bubblewrap; skip where the host forbids its user namespace."""
    require_host_user_namespace(tmp_path)

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux sandbox")


def _repo(root: Path, count: int, failing: int | None = None) -> list[str]:
    """``count`` selectable node ids spread over a few files (thousands of modules make pytest itself slow)."""
    per_file = 100
    ids = []
    for file_index in range((count + per_file - 1) // per_file):
        name = f"t_{file_index:03d}_test.py"
        lines = []
        for case in range(min(per_file, count - file_index * per_file)):
            number = file_index * per_file + case
            lines.append(f"def test_c{number}():\n    assert {number != failing}\n")
            ids.append(f"{name}::test_c{number}")
        (root / name).write_text("\n".join(lines))
    return ids


def _check(root: Path, command: str, **kwargs) -> dict:
    kwargs.setdefault("runner_kind", "pytest")
    return runner.run_test_cmd(command, root, python=sys.executable, test_python=sys.executable, **kwargs)


def _command(paths: list[str]) -> str:
    return "python -m pytest -q " + " ".join(shlex.quote(p) for p in paths)


@linux
@pytest.mark.usefixtures("needs_sandbox")
@pytest.mark.parametrize("count", [300, 1500])
def test_over_bound_selection_runs_and_passes(tmp_path, count):
    paths = _repo(tmp_path, count)
    result = _check(tmp_path, f"{sys.executable} -m pytest -q " + " ".join(paths))
    assert result["passed"] is True, result["tail"]
    assert result["check_argv_bounded"]["mode"] == "argfile"
    assert result["check_argv_bounded"]["targets"] == count


@linux
@pytest.mark.usefixtures("needs_sandbox")
def test_failing_test_among_many_still_fails(tmp_path):
    paths = _repo(tmp_path, 1500, failing=777)
    result = _check(tmp_path, f"{sys.executable} -m pytest -q " + " ".join(paths))
    assert result["passed"] is False and result["exit_code"] == 1
    assert "1 failed" in result["tail"]


@linux
@pytest.mark.usefixtures("needs_sandbox")
def test_small_selection_is_direct_and_unreported(tmp_path):
    paths = _repo(tmp_path, 5)
    result = _check(tmp_path, f"{sys.executable} -m pytest -q " + " ".join(paths))
    assert result["passed"] is True
    assert "check_argv_bounded" not in result
    assert not (tmp_path / ".stateframe").exists()


@linux
@pytest.mark.usefixtures("needs_sandbox")
def test_ledger_instrumentation_survives_over_bound(tmp_path):
    paths = _repo(tmp_path, 300)
    result = _check(tmp_path, f"{sys.executable} -m pytest -q " + " ".join(paths), required_test_ledger=True)
    assert result["required_test_report"]["complete"] is True
    assert len(result["required_test_report"]["outcomes"]) == 300


@linux
def test_non_pytest_over_bound_fails_closed(tmp_path):
    command = "echo " + " ".join(f"a{i}" for i in range(400))
    with pytest.raises(runner.RunError, match="bound 128 args"):
        _check(tmp_path, command, runner_kind="generic")


def test_planted_argfile_is_replaced_by_host_content(tmp_path):
    paths = _repo(tmp_path, 200)
    prefix = [sys.executable, "-m", "pytest", "-q"]
    digest = bounded_argv(prefix, paths, tmp_path)
    planted = tmp_path / digest.argfile
    planted.chmod(0o644)
    planted.write_text("--co\n")
    again = bounded_argv(prefix, paths, tmp_path)
    assert planted.read_text() == "".join(p + "\n" for p in paths)
    assert again.argfile_sha256 == digest.argfile_sha256


@pytest.mark.parametrize("tail", [["--co"], ["-p", "x"]])
def test_options_in_selection_fail_closed(tmp_path, tail):
    paths = _repo(tmp_path, 200)
    with pytest.raises(CheckArgvUnbounded):
        bounded_argv([sys.executable, "-m", "pytest", "-q"], paths + tail, tmp_path)


def test_split_keeps_options_in_prefix(tmp_path):
    paths = _repo(tmp_path, 3)
    argv = [sys.executable, "-m", "pytest", "-q", "-k", "ok", "-p", "no:cacheprovider", *paths]
    prefix, selection = outer_checks._split_pytest_selection(argv, tmp_path)
    assert prefix == argv[:-3] and selection == paths


def test_split_value_option_path_is_not_a_target(tmp_path):
    (tmp_path / "sub").mkdir()
    paths = _repo(tmp_path, 2)
    argv = ["pytest", "--rootdir", "sub", *paths]
    prefix, selection = outer_checks._split_pytest_selection(argv, tmp_path)
    assert prefix == ["pytest", "--rootdir", "sub"] and selection == paths


def test_bound_check_command_small_is_identity(tmp_path):
    argv = [sys.executable, "-m", "pytest", "-q", "a.py"]
    bounded: list[object] = []
    assert outer_checks._bound_check_command(argv, tmp_path, bounded) is argv and bounded == []


def test_argfile_not_in_workcopy_ignore_walk():
    from stateframe import workcopy
    assert ".stateframe" in workcopy.IGNORE_DIRS


@linux
@pytest.mark.usefixtures("needs_sandbox")
def test_journal_event_only_when_bounded(tmp_path, monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(reason_log, "emit_reason",
                        lambda category, cause, *a, **k: seen.append(k) if cause.startswith("check_argv_bounded") else None)
    small = tmp_path / "small"
    small.mkdir()
    _check(small, f"{sys.executable} -m pytest -q " + " ".join(_repo(small, 3)))
    assert seen == []
    big = tmp_path / "big"
    big.mkdir()
    _check(big, f"{sys.executable} -m pytest -q " + " ".join(_repo(big, 200)))
    assert len(seen) == 1 and seen[0]["mode"] == "argfile" and seen[0]["targets"] == 200
    assert seen[0]["site"] == "check" and seen[0]["argfile_sha256"]
