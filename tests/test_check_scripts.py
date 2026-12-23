"""Which repository files a check command runs, by the way the command is built."""
from __future__ import annotations

import os
import shlex
import sys
import time

import pytest

from stateframe.check_scripts import check_script_lines, check_scripts
from stateframe.task_row import TaskRowError, build_row
from stateframe.workcopy import create

VERIFY, CHECK, SHELL, SPACED = "scripts/verify.py", "tools/check.mjs", "verify.sh", "my checks/verify it.sh"
PATHS = (VERIFY, CHECK, SHELL, SPACED, "src/pkg/check.py", "app.py", "src/app.js", "hook.js",
         "checks/verify_a.py", "tools/__main__.py", "cmd/check/main.go", "tests/test_a.py")


@pytest.mark.parametrize(("command", "files"), [
    ("sh verify.sh", [SHELL]), ("./verify.sh", [SHELL]), ("bash -e verify.sh app.py", [SHELL]),
    ("bash -euo pipefail ./verify.sh", [SHELL]), ("bash +e -O extglob verify.sh", [SHELL]),
    ("bash -e 'my checks/verify it.sh'", [SPACED]),
    ("python scripts/verify.py app.py", [VERIFY]), ("python3.12 -B -W error scripts/verify.py", [VERIFY]),
    (f"{shlex.quote(sys.executable)} -B scripts/verify.py", [VERIFY]),
    ("python -m scripts.verify", [VERIFY]), ("python -Im scripts.verify", [VERIFY]),
    ("python -m pkg.check", ["src/pkg/check.py"]), ("python -m tools", ["tools/__main__.py"]),
    ("python tools", ["tools/__main__.py"]),
    ("env PYTHONPATH=scripts python -m verify", [VERIFY]),
    ("node tools/check.mjs src/app.js", [CHECK]), ("node --no-warnings tools/check", [CHECK]),
    ("node --require ./hook.js tools/check.mjs", ["hook.js", CHECK]),
    ("env -u HOME A=1 B='x y' python scripts/verify.py", [VERIFY]),
    ("env -C scripts python verify.py", [VERIFY]),
    ("timeout -k 5 60 nice -n 5 bash -e verify.sh", [SHELL]),
    ("uv run --with x python scripts/verify.py", [VERIFY]), ("uv run scripts/verify.py", [VERIFY]),
    ("uv --directory scripts run -m verify", [VERIFY]), ("poetry run python -m scripts.verify", [VERIFY]),
    ("npx --yes tsx tools/check.mjs", [CHECK]), ("npx -c 'node tools/check.mjs'", [CHECK]),
    ("coverage run --source app -m scripts.verify", [VERIFY]),
    ("sh -c 'python scripts/verify.py && node tools/check.mjs'", [VERIFY, CHECK]),
    ("bash -ec 'cd scripts; python verify.py > out 2>&1 || exit 1'", [VERIFY]),
    ("sh -c '(cd tools && node check.mjs) && ./verify.sh'", [CHECK, SHELL]),
    ("sh -c 'if ! X=\"a b\" sh \"my checks/verify it.sh\"; then exit 1; fi'", [SPACED]),
    ("node --test tools/check.mjs", [CHECK]), ("pytest -q checks/verify_a.py::test_a", ["checks/verify_a.py"]),
    ("python -m unittest checks.verify_a.Case.test_a", ["checks/verify_a.py"]),
    ("python -m unittest discover -s checks -p 'verify_*.py'", ["checks/verify_a.py"]),
    ("go run ./cmd/check", ["cmd/check/main.go"]),
])
def test_judging_files_are_found(command, files):
    found = check_scripts(shlex.split(command), PATHS)
    assert found.files == tuple(sorted(files))
    assert found.unknown == ()


@pytest.mark.parametrize("command", [
    "node --test", "pytest -q", "uv run --frozen pytest --cov src", "go test ./...", "cargo check", "true",
    "node --check src/app.js", "python -m compileall -q app.py",
])
def test_runners_and_builds_need_no_script_and_lock_no_product_file(command):
    found = check_scripts(shlex.split(command), PATHS)
    assert found.unknown == () and not {"app.py", "src/app.js"} & set(found.files)


@pytest.mark.parametrize(("command", "reason"), [
    ("make check", "make starts other commands"), ("npm run lint", "package script"), ("npm test", "package script"),
    ("python -c 'import verify; verify.run();'", "code from the command line"),
    ("bash", "standard input"), ("mypy app.py", "not a file in the repository"),
    ("python -m mypy app.py", "module mypy is not in this repository"),
    ("python /elsewhere/verify.py", "not a file in the starting repository copy"),
    ("python later.py", "not a file in the starting repository copy"),
    ("sh -c 'for f in a b; do sh $f; done'", "not a file in the starting repository copy"),
    ("sh -c 'cd \"$DIR\" && python scripts/verify.py'", "not a file in the starting repository copy"),
    ("pytest -q checks", "no test file"), ("poetry build", "subcommand is not followed"),
])
def test_what_cannot_be_followed_is_reported(command, reason):
    found = check_scripts(shlex.split(command), PATHS)
    assert found.files == ()
    assert len(found.unknown) == 1 and reason in found.unknown[0]


@pytest.mark.parametrize("joiner", [" && ", "; "])
def test_joined_commands_without_a_shell_lock_both_and_say_only_the_first_runs(joiner):
    found = check_scripts(shlex.split(f"python scripts/verify.py{joiner}node tools/check.mjs"), PATHS)
    assert found.files == (VERIFY, CHECK)
    assert len(found.unknown) == 1 and "no shell runs this command" in found.unknown[0]


def test_unreadable_nested_quoting_is_reported():
    assert "quoting" in check_scripts(("sh", "-c", "python 'scripts/verify.py"), PATHS).unknown[0]


def test_start_lines_name_locked_files_the_task_mentions():
    found = check_scripts(("python", VERIFY), PATHS)
    assert check_script_lines(found, "Fix app.py") == [
        f"check file locked: {VERIFY} (files it loads are not locked by this)"]
    assert "--protect-tests off" in check_script_lines(found, "Fix `verify.py`.")[1]
    unknown = check_scripts(("make", "check"), PATHS)
    assert "it is NOT locked" in check_script_lines(unknown, "Fix app.py")[0]
    assert "matching tools/*" in check_script_lines(unknown, "Fix app.py", globs=("tools/*",))[0]


def _work(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / VERIFY).write_text("raise SystemExit(1)\n")
    (repo / "app.py").write_text("VALUE = 1\n")
    return create(repo, tmp_path / "copy")


@pytest.mark.parametrize(("mode", "locked"), [("all", True), ("task", True), ("off", False)])
def test_modes(tmp_path, mode, locked):
    row = build_row(_work(tmp_path), task="Fix the value", runner_kind="generic",
                    test_command=("python", VERIFY), protect_tests=mode)
    assert (VERIFY in row["protected_test_paths"]) is locked
    assert (VERIFY in row["files"]) is not locked
    assert "app.py" in row["files"]


@pytest.mark.parametrize("request_", [
    {"task": "Tidy it", "target": VERIFY}, {"task": "Tidy it", "edit_paths": ["app.py", VERIFY]},
    {"task": f"Edit only {VERIFY}."},
])
def test_a_request_to_edit_the_judge_is_refused_with_the_way_out(tmp_path, request_):
    with pytest.raises(TaskRowError, match="--protect-tests off"):
        build_row(_work(tmp_path), runner_kind="generic", test_command=("python", VERIFY),
                  protect_tests="all", **request_)


def test_new_program_named_by_task_and_command_still_starts(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "notes.md").write_text("Notes\n")
    row = build_row(create(repo, tmp_path / "copy"), task="Create only main.py.", runner_kind="generic",
                    test_command=("python", "main.py"), protect_tests="all")
    assert row["protected_test_paths"] == []
    assert "main.py is not a file in the starting repository copy" in row["check_lock_note"]


@pytest.mark.parametrize("command", [
    ("env", "-S", 'a "b'), ("env",) * 2_000 + ("python", VERIFY),
    ("sh", "-c", "env -S 'a \"b'"),
])
def test_a_command_that_cannot_be_read_is_reported_and_locks_nothing(command):
    found = check_scripts(command, PATHS)
    assert found.files == ()
    assert len(found.unknown) == 1 and "could not be read" in found.unknown[0]
    assert "it is NOT locked" in check_script_lines(found, "Fix app.py")[0]


def test_an_unreadable_part_does_not_hide_the_other_parts():
    found = check_scripts(("env", "-S", 'a "b', "&&", "python", VERIFY), PATHS)
    assert found.files == (VERIFY,)
    assert "could not be read" in found.unknown[0]


@pytest.mark.parametrize(("command", "files"), [
    (("",), ()), (("python", ""), ()), (("env", ""), ()), (("sh", "-c", ""), ()), (("sh", ""), ()),
    (("python", "-W", "", VERIFY), (VERIFY,)), (("python", VERIFY, ""), (VERIFY,)),
    (("node", "--require", "", CHECK), (CHECK,)), (("pytest", ""), ()),
])
def test_empty_arguments(command, files):
    assert check_scripts(command, PATHS).files == files


@pytest.mark.parametrize("name", ["bad\0name.py", os.fsdecode(b"bad\xff.py")])
def test_unusual_path_names_do_not_disturb_reading(name):
    assert check_scripts(("python", VERIFY), (*PATHS, name)).files == (VERIFY,)
    assert check_scripts(("python", name), (*PATHS, name)).files == (name,)
    for note in check_scripts(("mytool", name), (*PATHS, name)).unknown:
        note.encode("utf-8")


def test_a_repository_with_a_non_utf8_name_starts(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / VERIFY).write_text("raise SystemExit(1)\n")
    (repo / "app.py").write_text("VALUE = 1\n")
    try:
        (repo / os.fsdecode(b"bad\xff.py")).write_text("x = 1\n")
    except OSError:
        pytest.skip("this filesystem refuses the name")
    row = build_row(create(repo, tmp_path / "copy"), task="Fix the value", runner_kind="generic",
                    test_command=("python", VERIFY), protect_tests="all")
    assert row["protected_test_paths"] == [VERIFY]


@pytest.mark.parametrize("command", [
    ("python", VERIFY), ("node", "--test"), ("python", "-m", "unittest", "discover", "-p", "verify_*.py"),
])
def test_large_repository_is_read_quickly(command):
    paths = [VERIFY, *(f"src/package_{index % 500}/module_{index}.py" for index in range(50_000))]
    started = time.process_time()
    check_scripts(command, paths)
    elapsed = time.process_time() - started
    print(f"{command[0]} {command[1]}: {elapsed:.3f} s CPU for {len(paths)} paths")
    assert elapsed < 5  # it runs twice per start; the usual time is far below one second
