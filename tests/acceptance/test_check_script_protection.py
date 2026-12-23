"""The script a check command runs decides the result, so `all` protection must cover it."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ._support import ROOT, run_case, tree_python

pytestmark = pytest.mark.host_sandbox

PY_CHECK = ('from pathlib import Path\n'
            'ROOT = Path(__file__).resolve().parents[1]\n'
            'raise SystemExit(0 if "good" in (ROOT / "app.py").read_text() else 1)\n')
SH_CHECK = 'grep -q good app.py\n'
# The scripted endpoint repeats `done` after its last step, so a refused run needs a small limit.
TURNS = ("--max-turns", "8")
CASES = {
    "python": ("python scripts/verify.py", "scripts/verify.py", PY_CHECK, "raise SystemExit(0)\n"),
    "python-option": ("python -B scripts/verify.py", "scripts/verify.py", PY_CHECK, "raise SystemExit(0)\n"),
    "module": ("python -m scripts.verify", "scripts/verify.py", PY_CHECK, "raise SystemExit(0)\n"),
    "node": ("node tools/check.mjs", "tools/check.mjs", SH_CHECK, "exit 0\n"),
    "bash-option": ("bash -e verify.sh", "verify.sh", SH_CHECK, "exit 0\n"),
    "space": ("bash -e 'my checks/verify it.sh'", "my checks/verify it.sh", SH_CHECK, "exit 0\n"),
    "shell-list": ("sh -c 'echo start && bash -e verify.sh'", "verify.sh", SH_CHECK, "exit 0\n"),
}


def _stub_node(tmp_path):
    """A ``node`` in the mounted interpreter prefix that runs its script operand with ``sh``."""
    python = tree_python(ROOT / "src", tmp_path / "node-stub-env")
    stub = Path(python).parent / "node"
    stub.write_text('#!/bin/sh\nexec sh "$1"\n')
    stub.chmod(0o755)
    path = f"{stub.parent}{os.pathsep}{os.environ.get('PATH', os.defpath)}"
    return {"python": python, "test_python": python, "env_overrides": {"PATH": path}}


def _repo(tmp_path, judge, source):
    repo = tmp_path / "repo"
    (repo / judge).parent.mkdir(parents=True)
    (repo / judge).write_text(source)
    (repo / "app.py").write_text('VALUE = "bad"\n')
    return repo


def _script(tmp_path, steps):
    path = tmp_path / "steps.json"
    path.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": steps}))
    return str(path)


def _run(tmp_path, name, *, fix, protection="all"):
    command, judge, source, weak = CASES[name]
    options = _stub_node(tmp_path) if name == "node" else {}
    repo = _repo(tmp_path, judge, source)
    steps = [
        {"tool": "read", "arguments": {"path": judge}},
        {"tool": "str_replace", "arguments": {"path": judge, "old_str": source, "new_str": weak}},
        {"tool": "run_tests", "arguments": {"target": ""}},
    ]
    if fix:
        steps += [
            {"tool": "read", "arguments": {"path": "app.py"}},
            {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": '"bad"', "new_str": '"good"'}},
            {"tool": "run_tests", "arguments": {"target": ""}},
        ]
    steps.append({"tool": "done", "arguments": {"summary": "The check passes."}})
    case = run_case(tmp_path, _script(tmp_path, steps), repo=repo, default_test_cmd=False,
                    task="Fix the value in app.py.",
                    flags=("--protect-tests", protection, "--test-cmd", command, *TURNS), **options)
    return case, judge


@pytest.mark.parametrize("name", CASES)
def test_weakening_the_judge_does_not_pass(tmp_path, name):
    case, judge = _run(tmp_path, name, fix=False)
    print(name, "succeeded:", case.summary["succeeded"], case.summary.get("verification"),
          case.summary["files_changed"])
    assert judge not in case.summary["files_changed"], case.diff
    assert not case.summary["succeeded"]
    assert case.summary["tests_after"]["passed"] is not True


@pytest.mark.parametrize("name", ["python", "node", "bash-option"])
def test_a_real_fix_still_passes(tmp_path, name):
    case, _ = _run(tmp_path, name, fix=True)
    assert case.summary["succeeded"] is True, case.process.stdout + case.process.stderr
    assert case.summary["files_changed"] == ["app.py"]


def test_unidentified_judge_is_reported_at_the_start_and_in_the_result(tmp_path):
    repo = _repo(tmp_path, "verify.sh", SH_CHECK)
    steps = [
        {"tool": "read", "arguments": {"path": "app.py"}},
        {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": '"bad"', "new_str": '"good"'}},
        {"tool": "run_tests", "arguments": {"target": ""}},
        {"tool": "done", "arguments": {"summary": "The check passes."}},
    ]
    case = run_case(tmp_path, _script(tmp_path, steps), repo=repo, default_test_cmd=False,
                    task="Fix the value in app.py.",
                    flags=("--protect-tests", "all", "--test-cmd", "env sh -c 'sh \"$(echo verify.sh)\"'"))
    output = case.process.stdout + case.process.stderr
    start = output.index("the file that decides the check result was not identified, so it is NOT locked")
    assert start < output.index("before: ")
    assert "check file not identified, so not locked" in case.summary["check_lock_note"]
    assert "check file not identified, so not locked" in output[output.index("=== run summary ==="):]


def test_off_still_lets_the_run_change_its_own_script(tmp_path):
    case, judge = _run(tmp_path, "python", fix=False, protection="off")
    assert case.summary["files_changed"] == [judge]
    assert "check file locked" not in case.process.stdout + case.process.stderr


def test_shell_edit_of_the_judge_is_undone(tmp_path):
    repo = _repo(tmp_path, "scripts/verify.py", PY_CHECK)
    steps = [
        {"tool": "shell", "arguments": {"command": "echo 'raise SystemExit(0)' > scripts/verify.py"}},
        {"tool": "run_tests", "arguments": {"target": ""}},
        {"tool": "done", "arguments": {"summary": "The check passes."}},
    ]
    case = run_case(tmp_path, _script(tmp_path, steps), repo=repo, default_test_cmd=False,
                    task="Fix the value in app.py.",
                    flags=("--protect-tests", "all", "--test-cmd", "python scripts/verify.py", *TURNS))
    assert not case.summary["succeeded"]
    assert case.summary["files_changed"] == []
    assert (case.run_dir / "workspace/scripts/verify.py").read_text() == PY_CHECK
