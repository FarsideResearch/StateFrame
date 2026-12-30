"""A resumed run continues from the work saved at the stop, however the resumed attempt ends."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import enginecheck
import pytest
from enginecheck.resume import _document, _engine_arguments, interrupt_in_flight
from test_jit_wire_delivery_e2e import _step

from stateframe.scripted_endpoint import Script, make_handler

pytestmark = pytest.mark.host_sandbox

STARTER = b"def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a + b\n"
FILES = {
    "pkg/__init__.py": b"",
    "pkg/core.py": STARTER,
    "tests/test_core.py": (b"from pkg.core import add, mul\n\n\ndef test_add():\n    assert add(2, 3) == 5\n\n\n"
                           b"def test_mul():\n    assert mul(2, 3) == 6\n"),
}
FIRST = _step("str_replace", path="pkg/core.py", old_str="return a - b", new_str="return a + b")
SECOND = _step("str_replace", path="pkg/core.py", old_str="def mul(a, b):\n    return a + b",
               new_str="def mul(a, b):\n    return a * b")
READ = _step("read", path="pkg/core.py")


def stop_after_one_edit(tmp_path: Path, in_place: bool, ending: str = "", *, files: dict[str, bytes] | None = None,
                        flags: tuple[str, ...] = ()) -> enginecheck.Trace:
    scenario = enginecheck.Scenario(
        files={**FILES, **(files or {})}, task="Fix add and mul in pkg/core.py so the tests pass.", steps=[FIRST, READ], max_turns=2,
        # A short no-progress window, long enough that the first attempt ends at its step limit.
        switches={"STATEFRAME_PLATEAU_STOP_WINDOW": "4"} if ending == "stalled" else {},
        cli_args=(*(("--in-place",) if in_place else ()), *flags))
    trace = enginecheck.run(scenario, tmp_path)
    assert_first_edit_kept(trace, in_place=False)
    return trace


def resume(trace: enginecheck.Trace, steps: list[dict], max_turns: int, *, fail: bool = False,
           flags: tuple[str, ...] = (), program: tuple[str, ...] = ("-m", "stateframe")) -> str:
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})
    handler = make_handler(script)
    if fail:
        class handler(handler):
            def do_POST(self) -> None:
                if self.path.endswith("/chat/completions"):
                    self._send(400, {"error": {"message": "scripted refusal"}})
                else:
                    super().do_POST()
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        done = subprocess.run(
            [sys.executable, *program, "resume", str(trace.run_dir), "--quiet",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--max-turns", str(max_turns), *flags],
            env=enginecheck._engine_environment(trace.switches), capture_output=True, text=True,
            check=False, timeout=600)
    finally:
        server.shutdown()
        server.server_close()
    return done.stdout + done.stderr


def assert_first_edit_kept(trace: enginecheck.Trace, *, in_place: bool, output: str = "") -> None:
    run = trace.run_dir
    summary = json.loads((run / "summary.json").read_text())
    tree = (run / "workspace/pkg/core.py").read_bytes()
    state = (f"engine_result={summary.get('engine_result')} runtime={summary.get('runtime_outcome')} "
             f"files_changed={summary.get('files_changed')} core={tree!r}\n{output[-3000:]}")
    assert b"return a + b\n\n\ndef mul" in tree, state
    assert summary["files_changed"] == ["pkg/core.py"] and summary.get("no_change") is not True, state
    assert b"+    return a + b" in (run / "final.diff").read_bytes(), state
    if in_place and summary.get("applied_in_place"):
        assert (trace.repo / "pkg/core.py").read_bytes() == tree, state


def _contents(run: Path) -> dict[str, tuple[int, bytes | str | None]]:
    """Every entry of a run with its mode and content, apart from the lock a resume takes."""
    return {path.relative_to(run).as_posix(): (
        path.lstat().st_mode, os.readlink(path) if path.is_symlink() else path.read_bytes() if path.is_file() else None)
        for path in sorted(run.rglob("*")) if path.name != ".run.lock"}


@pytest.mark.parametrize("in_place", [False, True], ids=["copy", "in_place"])
def test_raised_step_limit_continues_from_the_saved_work(tmp_path, in_place):
    trace = stop_after_one_edit(tmp_path, in_place)
    before = _contents(trace.run_dir)
    output = resume(trace, [SECOND, _step("run_tests"), _step("done", summary="Both fixed.")], 8)
    continued = trace.run_dir.with_name(f"{trace.run_dir.name}-continued")
    summary = json.loads((continued / "summary.json").read_text())
    tree = (continued / "workspace/pkg/core.py").read_bytes()
    assert b"return a + b\n\n\ndef mul" in tree and b"return a * b" in tree, output[-3000:]
    assert summary["engine_result"] == "SUBMITTED" and summary["files_changed"] == ["pkg/core.py"], output[-3000:]
    assert json.loads((continued / "spec.json").read_text())["max_turns"] == 6  # 8 in all, 2 already used
    assert _contents(trace.run_dir) == before, "the stopped run changed"
    assert (trace.repo / "pkg/core.py").read_bytes() == (tree if in_place else STARTER)


def test_raised_step_limit_still_restarts_when_nothing_was_changed(tmp_path):
    scenario = enginecheck.Scenario(
        files=FILES, task="Fix add and mul in pkg/core.py so the tests pass.", steps=[READ, READ], max_turns=2)
    trace = enginecheck.run(scenario, tmp_path)
    assert (trace.run_dir / "workspace/pkg/core.py").read_bytes() == STARTER
    output = resume(trace, [FIRST, SECOND, _step("run_tests"), _step("done", summary="Both fixed.")], 8)
    assert "cannot resume" not in output, output[-3000:]
    tree = (trace.run_dir / "workspace/pkg/core.py").read_bytes()
    assert b"return a + b\n\n\ndef mul" in tree and b"return a * b" in tree, output[-3000:]


def test_a_resume_that_cannot_restore_the_work_refuses_and_moves_nothing(tmp_path):
    trace = stop_after_one_edit(tmp_path, False)
    (trace.run_dir / "workspace").rename(trace.run_dir / "elsewhere")
    (trace.run_dir / "worker/candidates").rename(trace.run_dir / "worker/moved")
    before = sorted(path.name for path in trace.run_dir.iterdir())
    output = resume(trace, [], 8)
    assert "saved work" in output and "cannot resume" in output, output[-3000:]
    assert sorted(path.name for path in trace.run_dir.iterdir()) == before
    assert (trace.run_dir / "elsewhere/pkg/core.py").read_bytes() != STARTER


def test_a_run_saved_by_another_release_continues_on_this_one(tmp_path):
    trace = stop_after_one_edit(tmp_path, False)
    spec_path = trace.run_dir / "spec.json"
    spec = json.loads(spec_path.read_text())
    spec["engine_source"]["shipped_hash"] = "0" * 64
    spec_path.write_text(json.dumps(spec))
    before = _contents(trace.run_dir)
    output = resume(trace, [SECOND, _step("run_tests"), _step("done", summary="Both fixed.")], 8)
    tree = (trace.run_dir.with_name(f"{trace.run_dir.name}-continued") / "workspace/pkg/core.py").read_bytes()
    assert b"return a + b\n\n\ndef mul" in tree and b"return a * b" in tree, output[-3000:]
    assert _contents(trace.run_dir) == before, "the stopped run changed"


@pytest.mark.parametrize("other_release", [False, True], ids=["larger_limit", "other_release"])
@pytest.mark.parametrize("changed", ["instructions", "powerup"])
def test_changed_inputs_refuse_before_the_work_is_continued(tmp_path, monkeypatch, changed, other_release):
    # A home of its own: the pinned powerup lives there, and this test damages it.
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    if changed == "instructions":
        trace = stop_after_one_edit(tmp_path, False, files={"AGENTS.md": b"Keep the functions short.\n"},
                                    flags=("--instructions", "auto"))
        (trace.repo / "AGENTS.md").write_text("Other rules.\n")
        expected = "project instructions changed since the run started"
    else:
        unit = tmp_path / "units/sample"
        unit.mkdir(parents=True)
        (unit / "powerup.toml").write_text('schema = "stateframe-powerup/1"\nname = "sample"\nversion = "1.0"\n'
                                           'summary = "Useful sample."\ndefault = "off"\n[activate]\nskill = true\n')
        (unit / "SKILL.md").write_text("---\nname: sample\ndescription: Useful sample.\n---\nRead this.\n")
        trace = stop_after_one_edit(tmp_path, False, flags=("--powerup", str(unit)))
        pinned, = json.loads((trace.run_dir / "spec.json").read_text())["powerups"]["active"]
        skill = next(Path(pinned["materialized_dir"]).rglob("SKILL.md"))
        skill.chmod(0o600)
        skill.write_text("changed\n")
        # Another release cannot judge the pinned files, so there the kind of run is what refuses.
        expected = "[SKILLS]" if other_release else "POWERUP_CHANGED"
    if other_release:
        spec_path = trace.run_dir / "spec.json"
        spec = json.loads(spec_path.read_text())
        spec["engine_source"]["shipped_hash"] = "0" * 64
        spec_path.write_text(json.dumps(spec))
    before = _contents(trace.run_dir)
    output = resume(trace, [], 8)
    assert "cannot resume" in output and expected in output, output[-3000:]
    assert _contents(trace.run_dir) == before, "the stopped run changed"
    assert not list(trace.run_dir.parent.glob("*-continued*"))
    assert (trace.repo / "pkg/core.py").read_bytes() == STARTER


def interrupted_after_one_edit(tmp_path: Path) -> SimpleNamespace:
    """A run stopped by SIGTERM with a request in flight, so its resume repeats the recorded exchanges."""
    scenario = enginecheck.Scenario(files=FILES, task="Fix add and mul in pkg/core.py so the tests pass.",
                                    steps=[FIRST, READ, READ])
    repo, run_dir = tmp_path / "case/repo", tmp_path / "case/run"
    enginecheck._write_repo(repo, scenario.files)
    environment = enginecheck._engine_environment(scenario.switches)
    interrupt_in_flight(_engine_arguments(scenario, repo, run_dir, "{endpoint}"), environment, run_dir,
                        _document(scenario.steps), stop_after=2)
    assert b"return a + b\n\n\ndef mul" in (run_dir / "workspace/pkg/core.py").read_bytes()
    return SimpleNamespace(run_dir=run_dir, repo=repo, switches=enginecheck._applied_switches(environment))


FINISH = [SECOND, _step("run_tests"), _step("done", summary="Both fixed.")]


@pytest.mark.parametrize("how", ["continues", "server_fails"])
def test_a_replayed_resume_rebuilds_the_saved_work(tmp_path, how):
    trace = interrupted_after_one_edit(tmp_path)
    output = resume(trace, FINISH if how == "continues" else [], 6, fail=how == "server_fails")
    assert_first_edit_kept(trace, in_place=False, output=output)


@pytest.mark.parametrize("state", ["undone", "missing", "unreadable", "damaged_record"])
def test_a_replay_never_depends_on_the_stopped_copy(tmp_path, state):
    """The replay rebuilds from the start snapshot and the records, so the old copy cannot block it."""
    trace = interrupted_after_one_edit(tmp_path)
    workspace = trace.run_dir / "workspace"
    if state == "undone":  # the model went back to the start while a report still shows a change
        (workspace / "pkg/core.py").write_bytes(STARTER)
        (trace.run_dir / "final.diff").write_text("--- a/pkg/core.py\n+++ b/pkg/core.py\n")
    elif state == "missing":
        shutil.rmtree(workspace)
    elif state == "unreadable":
        (workspace / "pkg/core.py").chmod(0)
    else:
        (trace.run_dir / "saved-work.json").write_text("[]")
    try:
        output = resume(trace, FINISH, 6)
    finally:
        archived = trace.run_dir / "attempts/1/workspace/pkg/core.py"
        for path in (archived, workspace / "pkg/core.py"):
            if state == "unreadable" and path.exists():
                path.chmod(0o644)
    assert "cannot resume" not in output, output[-3000:]
    assert_first_edit_kept(trace, in_place=False, output=output)
    assert b"return a * b" in (workspace / "pkg/core.py").read_bytes(), output[-3000:]
    assert json.loads((trace.run_dir / "summary.json").read_text())["engine_result"] == "SUBMITTED"


MIXED = {**FILES, "notes.txt": b"one\r\ntwo\r\n", "old.py": b"OLD = 1\n"}
MIXED_STEPS = [
    FIRST,
    _step("file_create", path="pkg/extra.py", content="EXTRA = 1\n"),
    _step("file_delete", path="old.py"),
    _step("str_replace", path="notes.txt", old_str="two", new_str="2"),
]


def test_the_printed_way_forward_carries_the_saved_work_into_a_new_run(tmp_path):
    scenario = enginecheck.Scenario(files=MIXED, task="Fix add and mul in pkg/core.py so the tests pass.",
                                    steps=MIXED_STEPS, max_turns=4)
    trace = enginecheck.run(scenario, tmp_path / "first")
    workspace, repo = trace.run_dir / "workspace", trace.repo
    assert (workspace / "notes.txt").read_bytes() == b"one\r\n2\r\n" and not (workspace / "old.py").exists()
    (repo / "pkg/core.py").chmod(0o755)  # the user's own mode must survive following the instruction
    # A run whose engine state a capsule cannot carry still gets the instruction instead of a continuation.
    spec_path = trace.run_dir / "spec.json"
    spec = json.loads(spec_path.read_text())
    spec["environment"]["STATEFRAME_EDIT_SCOPE_WIDEN"] = "on"
    spec_path.write_text(json.dumps(spec))
    output = " ".join(resume(trace, [], 12).split())
    assert "cannot resume with a larger step limit" in output, output[-3000:]
    # Do exactly what the message says.
    copy = output.split(f"from {workspace} over the same paths in your repository ({repo}): ", 1)[1]
    written, rest = copy.split("; ", 1)
    deleted = rest.split("delete these files from your repository: ", 1)[1].split("; ", 1)[0]
    assert sorted(written.split(", ")) == ["notes.txt", "pkg/core.py", "pkg/extra.py"] and deleted == "old.py"
    for name in written.split(", "):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes((workspace / name).read_bytes())
    (repo / deleted).unlink()
    assert (repo / "pkg/core.py").stat().st_mode & 0o777 == 0o755
    assert (repo / "notes.txt").read_bytes() == b"one\r\n2\r\n"
    # With the changes in the repository, the message no longer asks for them to be applied.
    again = " ".join(resume(trace, [], 12).split())
    assert "already in your repository" in again and "do not apply them again" in again, again[-3000:]
    assert "copy the content" not in again
    # A new run from that repository starts on the saved work.
    files = {path.relative_to(repo).as_posix(): path.read_bytes()
             for path in sorted(repo.rglob("*")) if path.is_file() and ".git" not in path.parts}
    assert "old.py" not in files and files["pkg/extra.py"] == b"EXTRA = 1\n"
    follow = enginecheck.run(enginecheck.Scenario(
        files=files, task="Fix add and mul in pkg/core.py so the tests pass.",
        steps=[SECOND, _step("run_tests"), _step("done", summary="Both fixed.")], max_turns=12), tmp_path / "second")
    first_request = follow.requests[0].decode()
    assert "return a + b\\n\\n\\ndef mul" in first_request and "return a - b" not in first_request
    final = (follow.run_dir / "workspace/pkg/core.py").read_bytes()
    assert b"return a + b\n\n\ndef mul" in final and b"return a * b" in final
    assert (follow.run_dir / "workspace/notes.txt").read_bytes() == b"one\r\n2\r\n"
    assert not (follow.run_dir / "workspace/old.py").exists()


def test_a_resume_that_completes_an_older_record_does_not_refuse_itself(tmp_path):
    trace = interrupted_after_one_edit(tmp_path)
    path = trace.run_dir / "spec.json"
    spec = json.loads(path.read_text())
    del spec["environment"]["STATEFRAME_RUNNER_HOME_IDENTITY"]  # resume adds it before it takes the lock
    path.write_text(json.dumps(spec))
    output = resume(trace, FINISH, 6)
    assert "another resume" not in output, output[-3000:]
    assert_first_edit_kept(trace, in_place=False, output=output)


OTHER_RESUME_WINS = """
import json, sys
from stateframe import resume
take = resume.hold_run_lock
def after_another_resume(run):
    path = run / "spec.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "resume": {"attempt": 9}}))
    return take(run)
resume.hold_run_lock = after_another_resume
from stateframe.cli import main
sys.exit(main())
"""


def test_an_in_place_resume_that_lost_the_race_for_the_lock_refuses(tmp_path):
    trace = interrupted_after_one_edit(tmp_path)
    before = _contents(trace.run_dir)
    output = resume(trace, FINISH, 6, program=("-c", OTHER_RESUME_WINS))
    assert "another resume of this run started meanwhile" in output, output[-3000:]
    after = _contents(trace.run_dir)
    assert {name for name in before if after.get(name) != before[name]} == {"spec.json"} and set(after) == set(before)
