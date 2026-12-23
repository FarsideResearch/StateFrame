"""Files a project's own tests leave behind never end a run with ENGINE_ERROR.

The check sandbox points TMPDIR into the working copy's .test-tmp, so whatever a test leaves in its
temp directory sits inside the tree the engine copies for grading.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
from _journal import measurement_events

from stateframe import cli
from stateframe.scripted_endpoint import Script, serve

ROOT = Path(__file__).resolve().parents[1]

LEFTOVERS = '''\
import os
import socket


def test_leaves_awkward_files(tmp_path):
    secret = tmp_path / "config.ini"
    secret.write_text("x")
    secret.chmod(0o200)  # write-only: what an "unreadable config" test does
    closed = tmp_path / "closed"
    closed.mkdir()
    (closed / "inner").write_text("x")
    closed.chmod(0)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "inner").write_text("x")
    frozen.chmod(0o500)
    os.mkfifo(tmp_path / "pipe")
    os.symlink("nowhere", tmp_path / "dangling")
    os.symlink("loop", tmp_path / "loop")
    previous = os.getcwd()
    os.chdir(tmp_path)
    try:
        server = socket.socket(socket.AF_UNIX)
        server.bind("sock")
        server.close()
        for _ in range(30):
            os.mkdir("d" * 200)
            os.chdir("d" * 200)
    finally:
        os.chdir(previous)
'''


@pytest.fixture(autouse=True)
def _removable(tmp_path):
    """The run keeps its workspaces; give folders their permissions back so they can be removed."""
    yield
    for _, names, _, fd in os.fwalk(tmp_path):
        for name in names:
            mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                os.chmod(name, stat.S_IMODE(mode) | stat.S_IRWXU, dir_fd=fd)


def _run(tmp_path, monkeypatch, extra: dict[str, str], max_turns: int = 6):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples" / "discount_bug", repo)
    for relative, text in extra.items():
        (repo / relative).parent.mkdir(exist_ok=True)
        (repo / relative).write_text(text)
    steps = json.loads((ROOT / "examples" / "discount_bug.script.json").read_text())
    for step in steps["steps"]:
        if step["tool"] == "run_tests":
            step["arguments"] = {}
    script = serve(Script(steps))
    run_dir = tmp_path / "run"
    try:
        status = cli.main([
            "run", "--repo", str(repo), "--task", "Fix the pricing code so the tests pass.",
            "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{script.server_port}/v1",
            "--model", "scripted", "--run-dir", str(run_dir), "--test-python", sys.executable,
            "--max-turns", str(max_turns), "--apply-changes", "--quiet",
        ])
    finally:
        script.shutdown()
        script.server_close()
    return status, json.loads((run_dir / "summary.json").read_text(encoding="utf-8")), repo, run_dir


# Six turns reach an accepted done; three stop at the turn limit and deliver the checked work.
@pytest.mark.parametrize("max_turns", (6, 3))
def test_leftovers_in_test_temp_do_not_end_the_run(tmp_path, monkeypatch, max_turns):
    status, summary, repo, run_dir = _run(tmp_path, monkeypatch, {"tests/test_leftovers.py": LEFTOVERS},
                                          max_turns)
    assert summary.get("runtime_outcome") != "engine_error", summary.get("engine_error_reason")
    assert [e for e in measurement_events(run_dir) if e.get("kind") == "continuation_grading_isolated"]
    if max_turns == 6:
        assert status == 0, summary
        assert summary["succeeded"] is True
    assert "shop/pricing.py" in (run_dir / "final.diff").read_text()
    assert "(100 - percent)" in (repo / "shop" / "pricing.py").read_text()
    assert not (repo / ".test-tmp").exists()


LOCKS_A_PROJECT_FILE = '''\
from pathlib import Path


def test_locks_a_project_file():
    Path("data/settings.ini").chmod(0)
'''


def test_unreadable_project_file_is_reported_and_left_alone(tmp_path, monkeypatch):
    status, summary, repo, _ = _run(tmp_path, monkeypatch, {
        "tests/test_locks.py": LOCKS_A_PROJECT_FILE, "data/settings.ini": "keep = 1\n"})
    assert status != 0
    assert summary["succeeded"] is False
    reason = summary.get("engine_error_reason") or json.dumps(summary.get("engine_terminal"))
    assert "data/settings.ini" in reason and "Permission denied" in reason, summary
    settings = repo / "data" / "settings.ini"
    assert settings.read_text() == "keep = 1\n"
    assert stat.S_IMODE(settings.stat().st_mode) & 0o400
    assert not (repo / ".test-tmp").exists()
