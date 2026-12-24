"""What the working copy leaves out makes no other tree, so green results stay valid when tests rewrite it."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from _journal import measurement_events

from acceptance._support import run_case
from test_check_output_folders import PROFILES, _evidence, _git

WRITES = {"eggs": ".eggs/tool/tool.py", "egg-info": "pkg.egg-info/PKG-INFO", "build": "build/lib/out.py",
          "coverage-data": ".coverage", "coverage-report": "htmlcov/index.html"}
TEST = """import pathlib, time

import app


def test_value():
    path = pathlib.Path({name!r})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(time.time_ns()))
    assert app.VALUE == 2
"""


def _edit(old: str, new: str) -> dict:
    return {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": old, "new_str": new}}


FIRST = _edit("VALUE = 1", "VALUE = 2")
DONE = {"tool": "done", "arguments": {"summary": "VALUE is 2."}}


def run_events(case) -> list[dict]:
    """Every journal record. A finished run keeps its journal packed."""
    found = measurement_events(case.run_dir)
    assert found, "the run left no journal"
    return found


def _run(tmp_path: Path, name: str, profile: str, steps: list[dict]):
    repo = tmp_path / "repo"
    files = {"app.py": "VALUE = 1\n", "conftest.py": "", ".gitignore": ".eggs/\n*.egg-info/\nbuild/\n.coverage\nhtmlcov/\n",
             "tests/test_a.py": TEST.format(name=name),
             "tests/test_smoke.py": "def test_smoke():\n    assert True\n"}
    for path, text in {**files, name: "old\n"}.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    _git(repo, "init", "-q")
    _git(repo, "add", *files)
    _git(repo, "commit", "-qm", "start")
    flags, slot = PROFILES[profile]
    script = tmp_path / "steps.json"
    script.write_text(json.dumps({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}, "slots": [slot]}))
    case = run_case(tmp_path, str(script), repo=repo, task="Set VALUE to 2 in app.py.", default_test_cmd=False,
                    flags=(*flags, "--in-place"),
                    env_overrides={"DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"})
    events = run_events(case)
    reds = [str(event.get("observation")) for event in events
            if event.get("kind") == "witness_executed" and event.get("outcome") == "product_red"]
    return repo, case, reds


@pytest.mark.host_sandbox
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", WRITES.values(), ids=WRITES)
def test_a_second_edit_finishes_when_the_tests_write_into_the_project(tmp_path, name, profile):
    repo, case, reds = _run(tmp_path, name, profile, [FIRST, _edit("VALUE = 2", "VALUE = 2\nNAME = 'two'"), DONE])
    note = f"reds={reds} {_evidence(case)}"
    assert reds == [], note
    assert case.process.returncode == 0, note
    assert (repo / "app.py").read_text() == "VALUE = 2\nNAME = 'two'\n", note


@pytest.mark.host_sandbox
@pytest.mark.parametrize("profile", PROFILES)
def test_a_product_that_a_second_edit_breaks_is_still_a_failure(tmp_path, profile):
    repo, case, reds = _run(tmp_path, WRITES["eggs"], profile, [
        FIRST, _edit("VALUE = 2", "VALUE = 3"), DONE, _edit("VALUE = 3", "VALUE = 2"), DONE])
    note = f"reds={reds} {_evidence(case)}"
    told = json.dumps(case.requests[-1])
    assert "assert 3 == 2" in told and "Read-only file system" not in told, note
    assert not any("Read-only file system" in red for red in reds), note
    assert case.process.returncode == 0 and (repo / "app.py").read_text() == "VALUE = 2\n", note


def test_the_revision_follows_the_working_copy_rule_and_copies_hold_every_project_file(tmp_path):
    from kernel_blind_witness import _copy_witness_workspace
    from kernel_witness_execution import _tree_revision, product_revision

    root = tmp_path / "project"
    (root / "tools").mkdir(parents=True)
    (root / "app.py").write_text("VALUE = 1\n")
    (root / "tools/build").write_text("#!/bin/sh\n")  # A project file, not a build folder.
    before = _tree_revision(root), product_revision(root)
    for name in (".eggs/tool/tool.py", "pkg.egg-info/PKG-INFO", "build/lib/app.py", "node_modules/a/index.js",
                 ".coverage", ".coverage.host.123.456", "htmlcov/index.html", "coverage.xml"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    assert (_tree_revision(root), product_revision(root)) == before
    copy = tmp_path / "copy"
    assert _copy_witness_workspace(root, copy, journal=None, obligation_id="visible", relative=".") is None
    assert (copy / "tools/build").is_file() and _tree_revision(copy) == before[0]
    (root / "tools/build").write_text("changed\n")
    assert _tree_revision(root) != before[0]


@pytest.mark.parametrize("name", (".flaskenv", ".config/settings.toml", "private/data.json", "coverage/model.py",
                                  "tests/data/coverage.xml", "tests/data/lcov.info"))
def test_files_the_tests_may_read_still_count(tmp_path, name):
    from kernel_witness_execution import _tree_revision

    (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / name).write_text("one")
    before = _tree_revision(tmp_path)
    (tmp_path / name).write_text("two")
    assert _tree_revision(tmp_path) != before


def test_a_folder_named_like_a_secret_file_still_counts(tmp_path):
    """The file rules leave out certs.pem; the working copy takes certs.pem/mod.py."""
    from kernel_witness_execution import _tree_revision

    for name in ("certs.pem", "x.pyc", "id_rsa"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "mod.py").write_text("VALUE = 1\n")
        before = _tree_revision(tmp_path)
        (tmp_path / name / "mod.py").write_text("VALUE = 2\n")
        assert _tree_revision(tmp_path) != before, name
    (tmp_path / "server.pem").write_text("one")
    before = _tree_revision(tmp_path)
    (tmp_path / "server.pem").write_text("two")
    assert _tree_revision(tmp_path) == before
