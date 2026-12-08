"""Check argv stays inside the execution policy bound on large repositories."""
from __future__ import annotations

import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from stateframe import contested_apply
from stateframe.engine import kernel_pytest_expectations as expectations
from stateframe.test_runners import check_argv_module, discover_check, parse_command

FILES = 1500


def _fits(argv) -> bool:
    return len(argv) <= 128 and sum(map(len, argv)) <= 64 * 1024


def _big_tests(root: Path, count: int = FILES) -> list[str]:
    paths = []
    for index in range(count):
        path = f"tests/pkg_{index % 10}/test_module_number_{index:05d}.py"
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("def test_ok():\n    pass\n")
        paths.append(path)
    return sorted(paths)


class _Stop(Exception):
    pass


def _declared_baseline(parent, paths, command, seen):
    # review() needs complete baseline evidence before the census; supply it through "before".
    hashes = {path: "h" for path in paths}
    outcome = {"required_test_report": {"complete": True, "outcomes": {f"{paths[0]}::test_ok": "failed"}}}
    ok = {"passed": True, "required_test_report": {"complete": True, "outcomes": {f"{paths[0]}::test_ok": "passed"}}}

    def run_check(cmd, root, **_):
        seen.append(cmd)
        raise _Stop

    contested_apply.review(
        parent=parent, candidate=parent, original_hashes=hashes, candidate_hashes=hashes,
        edited={paths[0]}, before=ok, after=outcome, checks=(), python=sys.executable,
        command=command, test_env={}, run_check=run_check)


def test_census_over_bound_uses_argfile_listing_every_module(tmp_path):
    paths = _big_tests(tmp_path)
    seen: list[str] = []
    with pytest.raises(_Stop):
        _declared_baseline(tmp_path, paths, "pytest -q", seen)
    argv = shlex.split(seen[0])
    assert _fits(argv)
    assert argv[-2:-1] == ["--"] and argv[-1].startswith("@.stateframe/check-args/")
    assert (tmp_path / argv[-1][1:]).read_text().split() == paths


def test_census_small_repo_argv_is_byte_identical(tmp_path):
    paths = _big_tests(tmp_path, 3)
    seen: list[str] = []
    with pytest.raises(_Stop):
        _declared_baseline(tmp_path, paths, "pytest -q", seen)
    expected = shlex.join([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "-o", "addopts=", "--", *paths])
    assert seen[0] == expected
    assert not (tmp_path / ".stateframe").exists()


def test_declared_command_over_bound_non_pytest_fails_closed(tmp_path):
    paths = _big_tests(tmp_path, 3)
    command = "make " + " ".join(f"target_number_{i:05d}" for i in range(300))
    seen: list[str] = []
    with pytest.raises(contested_apply.GuardFailed, match="bound 128 args"):
        _declared_baseline(tmp_path, paths, command, seen)
    assert not seen


def test_parse_command_over_bound_non_pytest_fails_closed():
    with pytest.raises(ValueError, match="bound 128 args"):
        parse_command("make " + " ".join(f"t{i}" for i in range(300)))


def test_option_line_among_targets_fails_closed_not_traceback(tmp_path):
    helper = check_argv_module()
    targets = _big_tests(tmp_path)
    targets[700] = "--collect-only"
    with pytest.raises(helper.CheckArgvUnbounded, match="option"):
        helper.bounded_argv([sys.executable, "-m", "pytest"], targets, tmp_path)


def test_expectations_small_command_wraps_identically(tmp_path):
    targets = _big_tests(tmp_path, 3)
    command = [sys.executable, "-m", "pytest", "-q", *targets]
    base = expectations._reported_command(command, Path(".test-tmp/r"), {}, False)
    assert base is not None
    assert expectations._reported_command(command, Path(".test-tmp/r"), {}, False, root=tmp_path) == base


def test_expectations_over_bound_wrapper_moves_targets_to_argfile(tmp_path):
    long_dir = "/".join(["d" * 200] * 2)
    targets = []
    for index in range(110):
        path = f"{long_dir}/test_{index:03d}_{'m' * 150}.py"
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("def test_ok():\n    pass\n")
        targets.append(path)
    command = [sys.executable, "-m", "pytest", "-q", *targets]
    assert _fits(command)
    assert expectations._reported_command(command, Path(".test-tmp/r"), {}, False) is None
    wrapped = expectations._reported_command(command, Path(".test-tmp/r"), {}, False, root=tmp_path)
    assert wrapped is not None and _fits(wrapped)
    assert wrapped[-1].startswith("@.stateframe/check-args/")
    listed = (tmp_path / wrapped[-1][1:]).read_text().split()
    kept = [item for item in wrapped if item in targets]  # a path right after an option stays inline
    assert kept + listed == targets


def _repo_with_sources(root: Path, count: int) -> None:
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    for index in range(count):
        path = root / f"src/pkg_{index % 7}/mod_{index:05d}_{'n' * 30}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n")


def test_compileall_small_repo_keeps_explicit_files(tmp_path):
    _repo_with_sources(tmp_path, 3)
    command, source, found = discover_check(tmp_path)
    assert source == "build" and not found
    assert command.startswith("python -m compileall -q src/pkg_0/mod_00000")


def test_compileall_big_repo_collapses_to_directories_and_still_catches_deep_error(tmp_path):
    _repo_with_sources(tmp_path, 1500)
    command, source, _ = discover_check(tmp_path)
    argv = shlex.split(command)
    assert _fits(argv) and source == "build"
    assert set(argv[4:]) == {f"src/pkg_{i}" for i in range(7)} or set(argv[4:]) == {"src"}
    run = lambda: subprocess.run([sys.executable, *argv[1:]], cwd=tmp_path, capture_output=True)  # noqa: E731
    assert run().returncode == 0
    (tmp_path / "src/pkg_3/deep/er").mkdir(parents=True)
    (tmp_path / "src/pkg_3/deep/er/bad.py").write_text("def broken(:\n")
    command, _, _ = discover_check(tmp_path)
    argv = shlex.split(command)
    assert _fits(argv)
    assert run_with(argv, tmp_path).returncode != 0


def run_with(argv, cwd):
    return subprocess.run([sys.executable, *argv[1:]], cwd=cwd, capture_output=True)


def test_compileall_collapse_excludes_directories_with_extra_files(tmp_path):
    _repo_with_sources(tmp_path, 1500)
    # A test resource inside a package is not a source, so that package cannot be passed whole.
    (tmp_path / "src/pkg_2/helper_inside.test.py").write_text("x = 1\n")
    command, _, _ = discover_check(tmp_path)
    argv = shlex.split(command)
    assert _fits(argv)
    assert "-x" in argv and "src" in argv
    skipped = re.compile(argv[argv.index("-x") + 1])
    assert skipped.search("src/pkg_2/helper_inside.test.py") and not skipped.search("src/pkg_2/mod_00002.py")
    bad = tmp_path / "src/pkg_2/helper_inside.test.py"
    bad.write_text("def broken(:\n")  # excluded file is not compiled, as before
    assert run_with(argv, tmp_path).returncode == 0
    (tmp_path / "src/pkg_2/other.py").write_text("def broken(:\n")
    assert run_with(argv, tmp_path).returncode != 0


def test_compileall_unbounded_even_when_collapsed_fails_closed(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "pkg").mkdir()
    for index in range(300):
        (tmp_path / "pkg" / f"mod_{index}.py").write_text("x = 1\n")
    for index in range(300):
        (tmp_path / "pkg" / f"helper_{index}.test.py").write_text("x = 1\n")
    with pytest.raises(ValueError, match="bound 128 args"):
        discover_check(tmp_path)
