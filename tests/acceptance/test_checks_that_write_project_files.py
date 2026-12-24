"""The project's tests write to files of the project. The edit is delivered, those files are not.

Every case is one whole run through the public command, once with each shipped profile.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from ._support import Case, copy_repo, run_case

pytestmark = pytest.mark.host_sandbox
PROFILES = {
    "r2hc3": (("--profile", "r2hc3"), [65536]),
    "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), [262144]),
}
STEPS = [
    {"tool": "read", "arguments": {"path": "app.py"}},
    {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": 'VALUE = "before"',
                                          "new_str": 'VALUE = "after"'}},
    {"tool": "run_tests", "arguments": {"target": "tests/test_store.py"}},
    {"tool": "done", "arguments": {"summary": "Changed the app value."}},
]
DATABASE = '''import sqlite3, unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]


class StoreTest(unittest.TestCase):
    def test_store(self):
        db = sqlite3.connect(ROOT / "db.sqlite3")
        db.execute("create table if not exists visits (at text)")
        db.execute("insert into visits values (datetime('now'))")
        db.commit()
        self.assertGreaterEqual(db.execute("select count(*) from visits").fetchone()[0], 1)
        db.close()
'''
# What snapshot tools and coverage tools rewrite, and text files that are in the edit scope of a small project.
OUTSIDE = ("snapshots/page.snap", "coverage.xml")
IN_SCOPE = ("docs/reference.md", "package-lock.json")
GENERATED = (*OUTSIDE, *IN_SCOPE)
GENERATOR = f'''import unittest
from pathlib import Path

from app import VALUE

ROOT = Path(__file__).parents[1]


class GeneratedTest(unittest.TestCase):
    def test_generated(self):
        for name in {GENERATED!r}:
            path = ROOT / name
            self.assertTrue(path.exists())
            path.write_text(f"generated for {{VALUE}}\\n")
'''
# The second run of the tests finds what the first one left behind, the final check does not.
NEEDS_ITS_OWN_FILE = '''import unittest
from pathlib import Path

from app import VALUE

STATE = Path(__file__).parents[1] / "state.bin"


class StateTest(unittest.TestCase):
    def test_state(self):
        count = int(STATE.read_text()) + 1
        STATE.write_text(str(count))
        self.assertTrue(VALUE == "before" or count > 2)
'''


def _git(repo: Path, *arguments: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments],
                   cwd=repo, check=True, capture_output=True)


def _run(tmp_path: Path, profile: str, test: str, files: dict[str, str], *,
         ignored: str = "", database: bool = False, steps=STEPS, flags: tuple[str, ...] = (),
         default_test_cmd: bool = True) -> Case:
    profile_flags, slots = PROFILES[profile]
    script = tmp_path / "writes.script.json"
    script.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": slots,
                                  "steps": steps}))
    repo = copy_repo(tmp_path)
    (repo / "tests/test_store.py").write_text(test)
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    if database:
        db = sqlite3.connect(repo / "db.sqlite3")
        db.execute("create table visits (at text)")
        db.commit()
        db.close()
    (repo / ".gitignore").write_text(ignored)
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "start")
    case = run_case(tmp_path, str(script), repo=repo, task="Set VALUE to after in app.py.",
                    flags=(*profile_flags, *flags), default_test_cmd=default_test_cmd,
                    env_overrides={"DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"})
    assert case.summary is not None, case.process.stdout + case.process.stderr
    return case


def _assert_delivered_without(case: Case, *names: str, new: bool = False) -> str:
    output = case.process.stdout + case.process.stderr
    assert case.summary["succeeded"] is True, output
    assert case.summary["engine_result"] == "SUBMITTED"
    assert case.summary["tests_after"]["passed"] is True
    assert case.summary["files_changed"] == ["app.py"]
    assert case.summary["candidate_paths_dropped"] == []
    assert case.summary["check_written_files"] == sorted(names)
    for name in names:
        how = "written by the test run and git ignores it" if new else "changed by the test run, not by the edit"
        assert output.count(f"{name} was {how}; it is left out") == 1, output
        assert name not in case.diff
    return output


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("in_place", [False, True], ids=["copy", "in_place"])
@pytest.mark.parametrize("ignored", ["db.sqlite3\n", ""], ids=["ignored", "tracked"])
def test_a_database_that_the_tests_write_to(tmp_path, ignored, in_place, profile):
    case = _run(tmp_path, profile, DATABASE, {}, ignored=ignored, database=True,
                flags=("--in-place",) if in_place else ())
    _assert_delivered_without(case, "db.sqlite3")
    db = sqlite3.connect(case.repo / "db.sqlite3")
    assert db.execute("select count(*) from visits").fetchone()[0] == 0  # the user's own data
    db.close()
    assert ('"after"' in (case.repo / "app.py").read_text()) is in_place
    assert case.summary.get("applied_in_place", []) == (["app.py"] if in_place else [])


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("ignored", ["db.sqlite3\n", ""], ids=["ignored", "tracked"])
def test_a_database_with_pytest_and_no_test_command(tmp_path, ignored, profile):
    """Without --test-command the engine runs single pytest tests, which is a path of its own."""
    test = ("import sqlite3\nfrom pathlib import Path\n\nimport app\n\n\ndef test_store():\n"
            "    db = sqlite3.connect(Path(__file__).parents[1] / 'db.sqlite3')\n"
            "    db.execute(\"insert into visits values (datetime('now'))\")\n"
            "    db.commit()\n    db.close()\n    assert app.VALUE == 'after'\n")
    case = _run(tmp_path, profile, test, {"conftest.py": "", "tests/test_app.py": "def test_smoke():\n    pass\n"},
                ignored=ignored, database=True, default_test_cmd=False, steps=[STEPS[1], STEPS[3]],
                flags=("--in-place",))
    _assert_delivered_without(case, "db.sqlite3")
    assert case.summary["applied_in_place"] == ["app.py"]
    db = sqlite3.connect(case.repo / "db.sqlite3")
    assert db.execute("select count(*) from visits").fetchone() == (0,)
    db.close()


@pytest.mark.parametrize("profile", PROFILES)
def test_an_ignored_database_that_the_tests_create(tmp_path, profile):
    case = _run(tmp_path, profile, DATABASE, {}, ignored="db.sqlite3\n", flags=("--in-place",))
    _assert_delivered_without(case, "db.sqlite3", new=True)
    assert not (case.repo / "db.sqlite3").exists()
    assert case.summary["applied_in_place"] == ["app.py"]


@pytest.mark.parametrize("profile", PROFILES)
def test_snapshots_reports_documentation_and_lock_files(tmp_path, profile):
    case = _run(tmp_path, profile, GENERATOR, {name: "start\n" for name in GENERATED}, flags=("--in-place",))
    output = case.process.stdout + case.process.stderr
    assert case.summary["succeeded"] is True, output
    assert case.summary["check_written_files"] == sorted(OUTSIDE), output
    for name in OUTSIDE:
        assert output.count(f"{name} was changed by the test run, not by the edit; it is left out") == 1, output
        assert (case.repo / name).read_text() == "start\n"
    assert "app.py was changed only by the test run" not in output
    # As before, a file in the edit scope is delivered. The user is told who changed it.
    assert case.summary["applied_in_place"] == sorted(("app.py", *IN_SCOPE)), output
    for name in IN_SCOPE:
        assert output.count(f"{name} was changed only by the test run; it is part of the result") == 1, output


@pytest.mark.parametrize("profile", PROFILES)
def test_a_final_check_that_needs_the_left_out_file_fails_and_names_it(tmp_path, profile):
    case = _run(tmp_path, profile, NEEDS_ITS_OWN_FILE, {"state.bin": "0"}, flags=("--in-place",),
                steps=[*STEPS[:3], STEPS[2], STEPS[2], STEPS[3]])
    output = case.process.stdout + case.process.stderr
    assert case.summary["check_written_files"] == ["state.bin"], output
    assert case.summary["check_outcome"] == "fail", output
    assert case.summary["succeeded"] is False and case.process.returncode != 0
    assert "the final check ran on your own version of state.bin" in output
    assert not case.summary.get("applied_in_place")
    assert '"before"' in (case.repo / "app.py").read_text()
    assert (case.repo / "state.bin").read_text() == "0"


@pytest.mark.parametrize("profile", PROFILES)
def test_a_script_that_runs_the_tests_is_not_a_test_run(tmp_path, profile):
    script = ("import subprocess, sys\n"
              "sys.exit(subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests']))\n")
    case = _run(tmp_path, profile, DATABASE, {"run_tests.py": script}, database=True, flags=("--shell", "standard"),
                steps=[*STEPS[:2], {"tool": "shell", "arguments": {"command": "python run_tests.py"}}, *STEPS[2:]])
    replies = [str(message["content"]) for message in case.requests[3]["messages"] if message["role"] == "tool"]
    assert "put back" not in replies[-1] and "db.sqlite3" in replies[-1]
    assert case.summary["delivery_refusal"]["reason_code"] == "CANDIDATE_OUT_OF_SCOPE"
    assert "db.sqlite3 changed during the run" in case.process.stdout + case.process.stderr


@pytest.mark.parametrize("profile", PROFILES)
def test_a_test_run_through_the_shell_is_reported_as_run(tmp_path, profile):
    command = "python -m unittest discover -s tests"
    case = _run(tmp_path, profile, DATABASE, {}, database=True, flags=("--shell", "standard"),
                steps=[*STEPS[:2], {"tool": "shell", "arguments": {"command": command}}, *STEPS[2:]])
    replies = [str(message["content"]) for message in case.requests[3]["messages"] if message["role"] == "tool"]
    assert replies[-1].startswith(f"$ {command}\nexit 0"), replies[-1]
    assert "OK" in replies[-1] and "REFUSED" not in replies[-1]
    assert replies[-1].count(
        "db.sqlite3 was changed by this command and put back; it is outside the edit scope.") == 1
    _assert_delivered_without(case, "db.sqlite3")


@pytest.mark.parametrize(("profile", "command"), [
    ("r2hc3", "cd sub && PYTHONPATH=.. python -m unittest discover -s ../tests 2>&1 | tail -5"),
    ("hosted", "make test"),
], ids=["folder_and_pipe", "make"])
def test_the_usual_ways_to_run_the_tests_count_as_a_test_run(tmp_path, profile, command):
    files = {"sub/note.txt": "x\n", "Makefile": "test:\n\tpython -m unittest discover -s tests\n"}
    case = _run(tmp_path, profile, DATABASE, files, database=True, flags=("--shell", "standard"),
                steps=[*STEPS[:2], {"tool": "shell", "arguments": {"command": command}}, *STEPS[2:]])
    replies = [str(message["content"]) for message in case.requests[3]["messages"] if message["role"] == "tool"]
    assert replies[-1].startswith(f"$ {command}\nexit 0") and "OK" in replies[-1], replies[-1]
    assert replies[-1].count(
        "db.sqlite3 was changed by this command and put back; it is outside the edit scope.") == 1
    _assert_delivered_without(case, "db.sqlite3")


# The model itself writes to a file that is not part of what a run can deliver.
WRITE = ("python -c \"import sqlite3; db = sqlite3.connect('db.sqlite3'); "
         "db.execute('insert into visits values (1)'); db.commit()\"")


@pytest.mark.parametrize("profile", PROFILES)
def test_another_change_is_named_and_the_edit_is_kept(tmp_path, profile):
    case = _run(tmp_path, profile, DATABASE, {}, database=True, flags=("--shell", "standard", "--in-place"),
                steps=[*STEPS[:2], {"tool": "shell", "arguments": {"command": WRITE}}, *STEPS[2:]])
    output = case.process.stdout + case.process.stderr
    assert case.summary["engine_result"] == "DELIVERY_REFUSED", output
    assert case.summary["runtime_outcome"] == "delivery_refused" and case.process.returncode == 2
    assert case.summary["candidate_paths_dropped"] == ["db.sqlite3"]
    assert "db.sqlite3 changed during the run" in output and "Your own files are as they were" in output
    assert "=== edit kept, not applied ===" in output and "engine_error" not in output
    database = (case.repo / "db.sqlite3").read_bytes()
    assert '"before"' in (case.repo / "app.py").read_text()
    # The printed command does what it says.
    command = output.split("To apply it: ", 1)[1].splitlines()[0]
    subprocess.run(command, shell=True, check=True, capture_output=True)
    assert '"after"' in (case.repo / "app.py").read_text()
    assert (case.repo / "db.sqlite3").read_bytes() == database


@pytest.mark.parametrize("profile", PROFILES)
def test_a_snapshot_under_tests_is_named_as_the_reason(tmp_path, profile):
    name = "tests/__snapshots__/page.snap"
    test = GENERATOR.replace(repr(GENERATED), repr((name,)))
    case = _run(tmp_path, profile, test, {name: "start\n"}, flags=("--in-place",))
    output = case.process.stdout + case.process.stderr
    # Once for the check before the edit, once for the final one.
    assert output.count(f"{name} was rewritten by the test run itself") == 2, output
    assert case.summary["check_outcome"] == "fail"
    assert (case.repo / name).read_text() == "start\n"
