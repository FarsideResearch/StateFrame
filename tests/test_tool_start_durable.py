"""A tool call that changes or fetches something records its start on disk before it does so.

Resume relies on it: inside the last recorded reply, no recorded start means the call never ran. A child
process performs one call through the real tape and tool adapters and kills itself at an exact point.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"
TOOLS = ("shell", "file_delete", "file_move", "git", "web_fetch")
CHILD = r'''
import os, signal, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
import kernel_tool_tape as tape

tool, point, base = sys.argv[1], sys.argv[2], Path(sys.argv[3])
root, run, effects = base / "workspace", base / "run", base / "effects.log"
die = lambda: os.kill(os.getpid(), signal.SIGKILL)
synced, append, fsync = [], tape.ToolTape._append, os.fsync

def counted(fd):
    fsync(fd)
    synced.append(fd)

def stop_at(self, record):
    if point == "before-start" and record["kind"] == "intent":
        die()
    if point == "after-effect" and record["kind"] == "complete":
        die()
    synced.clear()
    append(self, record)
    if point == "after-start" and record["kind"] == "intent":
        assert synced, "the start is not flushed to disk"
        die()

os.fsync, tape.ToolTape._append = counted, stop_at
tape.configure_replay(run, active=point == "resume")
if point == "resume":
    tape.enter_last_reply()

def effect(*_args):
    with effects.open("a") as log:
        log.write("ran\n")
    return "observed"

def file_call():
    from kernel_file_ops import FileOperationReplay, file_delete, file_move
    arguments = {"path": "old.py"} if tool == "file_delete" else {"source": "old.py", "destination": "new.py"}
    call = FileOperationReplay(root, tool, arguments, "call", authority={}, environment_identity="env")
    options = dict(protected=lambda _: False, editable=lambda _: True)
    if tool == "file_delete":
        file_delete(root, "old.py", **options)
    else:
        file_move(root, "old.py", "new.py", new_file_allowed=lambda _: True, **options)
    effect()
    call.complete("APPLIED", "done")

def hosted_call():
    from kernel_agent_tools import AgentTools
    from kernel_custom_tools import CustomToolSet
    from kernel_exec_session import CleanupReport, ExecResult
    from kernel_shell_tool import ShellTool
    from kernel_tool_settings import ToolSettings

    class Session:
        def configure(self, cap):
            pass

        def run(self, argv, cap, *, cwd):
            done = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            return ExecResult(done.returncode, False, done.stdout, False, len(done.stdout), 0.01,
                              CleanupReport(True, 0, (), "ok"))

    shell = ShellTool(run, ToolSettings(run_env=False, web=True), {}, Session())
    shell.bind(root, {"files": {"old.py": "A = 1\n"}, "scoped_edits": False,
                      "allowed_product_paths": ["old.py"]}, set())
    if tool == "shell":
        return shell.execute({"command": f"echo ran >> {effects}"}, "call")
    hub = AgentTools(shell, CustomToolSet((), "empty"))
    hub.git = SimpleNamespace(git_dir=base / "git", object_dirs=(), head_oid="head")
    hub._git_capability = lambda: None  # it only describes the sandbox
    hub.offered = lambda name: True
    hub._git = hub._web = effect
    return hub.execute(tool, {"action": "status"} if tool == "git" else {"url": "https://example.com"}, "call")

try:
    file_call() if tool.startswith("file") else hosted_call()
except tape.ToolReplayRefused as error:
    print("refused:", error)
    sys.exit(7)
'''


def child(tool: str, point: str, base: Path) -> subprocess.CompletedProcess:
    path = os.pathsep.join((str(SOURCE / "stateframe/engine"), str(SOURCE)))
    return subprocess.run([sys.executable, "-c", CHILD, tool, point, str(base)], capture_output=True, text=True,
                          timeout=120, check=False, env={**os.environ, "PYTHONPATH": path})


def times_run(base: Path) -> int:
    log = base / "effects.log"
    return len(log.read_text().splitlines()) if log.exists() else 0


@pytest.fixture
def base(tmp_path):
    (tmp_path / "workspace").mkdir()
    (tmp_path / "run").mkdir()
    (tmp_path / "workspace/old.py").write_text("A = 1\n")
    return tmp_path


@pytest.mark.parametrize("tool", TOOLS)
def test_a_call_killed_before_its_start_was_recorded_did_nothing_and_runs_once(base, tool):
    killed = child(tool, "before-start", base)
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    assert times_run(base) == 0 and (base / "workspace/old.py").exists()
    resumed = child(tool, "resume", base)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert times_run(base) == 1


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("point,times", [("after-start", 0), ("after-effect", 1)])
def test_a_call_killed_after_its_start_was_recorded_is_refused_and_not_repeated(base, tool, point, times):
    killed = child(tool, point, base)
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    assert times_run(base) == times
    resumed = child(tool, "resume", base)
    assert resumed.returncode == 7, resumed.stdout + resumed.stderr
    assert "may or may not have happened" in resumed.stdout
    assert times_run(base) == times
