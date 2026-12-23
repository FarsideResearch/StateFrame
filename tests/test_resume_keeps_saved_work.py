"""A resumed run continues from the work saved at the stop, however the resumed attempt ends."""
from __future__ import annotations

import json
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


def stop_after_one_edit(tmp_path: Path, in_place: bool, ending: str = "") -> enginecheck.Trace:
    scenario = enginecheck.Scenario(
        files=FILES, task="Fix add and mul in pkg/core.py so the tests pass.", steps=[FIRST, READ], max_turns=2,
        # A short no-progress window, long enough that the first attempt ends at its step limit.
        switches={"STATEFRAME_PLATEAU_STOP_WINDOW": "4"} if ending == "stalled" else {},
        cli_args=("--in-place",) if in_place else ())
    trace = enginecheck.run(scenario, tmp_path)
    assert_first_edit_kept(trace, in_place=False)
    return trace


def resume(trace: enginecheck.Trace, steps: list[dict], max_turns: int, *, fail: bool = False) -> str:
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
            [sys.executable, "-m", "stateframe", "resume", str(trace.run_dir), "--quiet",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--max-turns", str(max_turns)],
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


def _listing(run: Path) -> list[str]:
    return sorted(path.name for path in run.iterdir())


@pytest.mark.parametrize("in_place", [False, True], ids=["copy", "in_place"])
def test_raised_step_limit_refuses_while_the_stopped_attempt_has_changes(tmp_path, in_place):
    trace = stop_after_one_edit(tmp_path, in_place)
    before, summary = _listing(trace.run_dir), (trace.run_dir / "summary.json").read_bytes()
    repo = (trace.repo / "pkg/core.py").read_bytes()
    for _ in range(2):  # a second try is refused the same way
        output = resume(trace, [SECOND, _step("run_tests"), _step("done", summary="Both fixed.")], 8)
        assert "cannot resume with a larger step limit" in output and "pkg/core.py" in output, output[-3000:]
        assert str(trace.run_dir / "workspace") in output, output[-3000:]
        assert _listing(trace.run_dir) == before
        assert (trace.run_dir / "summary.json").read_bytes() == summary
        assert (trace.repo / "pkg/core.py").read_bytes() == repo
        assert_first_edit_kept(trace, in_place=False, output=output)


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
    before = sorted(path.name for path in trace.run_dir.iterdir())
    output = resume(trace, [], 8)
    assert "saved work" in output and "cannot resume" in output, output[-3000:]
    assert sorted(path.name for path in trace.run_dir.iterdir()) == before
    assert (trace.run_dir / "elsewhere/pkg/core.py").read_bytes() != STARTER


def test_a_run_saved_by_another_release_is_refused_with_its_work_untouched(tmp_path):
    trace = stop_after_one_edit(tmp_path, False)
    spec_path = trace.run_dir / "spec.json"
    spec = json.loads(spec_path.read_text())
    spec["engine_source"]["shipped_hash"] = "0" * 64
    spec_path.write_text(json.dumps(spec))
    before = sorted(path.name for path in trace.run_dir.iterdir())
    saved = (trace.run_dir / "workspace/pkg/core.py").read_bytes()
    output = resume(trace, [], 8)
    assert "this run was made by engine release" in output, output[-3000:]
    assert sorted(path.name for path in trace.run_dir.iterdir()) == before
    assert (trace.run_dir / "workspace/pkg/core.py").read_bytes() == saved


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
