"""Live shell path: a test runner's rotating ``pytest-current`` link inside the workspace.

Runs a real sandboxed shell call that executes pytest twice, so pytest itself
retargets ``.test-tmp/pytest-of-<user>/pytest-current`` between calls. The
engine must reconcile that link after each call without raising
``EffectRestoreError`` and leave it where the reconciled manifest says.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from _sandbox_capability import require_host_user_namespace
from kernel_exec_session import ExecSession
from kernel_shell_tool import ShellTool
from kernel_tool_settings import ToolSettings
from kernel_tool_tape import configure_replay

pytestmark = pytest.mark.host_sandbox

_TEST = "def test_uses_tmp(tmp_path):\n    (tmp_path / 'x').write_text('x')\n"


def _pytest_current(root: Path) -> list[tuple[str, str]]:
    found = []
    for directory, dirs, files in os.walk(root / ".test-tmp"):
        for name in dirs + files:
            path = Path(directory) / name
            if path.is_symlink() and name == "pytest-current":
                found.append((str(path.relative_to(root)), os.readlink(path)))
    return sorted(found)


def _host_pytest(workspace: Path) -> None:
    """What a public-check run leaves behind: a real pytest-current link in the workspace."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTEST_")}
    env["TMPDIR"] = str(workspace / ".test-tmp")
    # The sandbox has no passwd entry, so pytest inside it names its root pytest-of-unknown.
    env.update(LOGNAME="unknown", USER="unknown", LNAME="unknown", USERNAME="unknown")
    (workspace / ".test-tmp").mkdir()
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "test_app.py"], cwd=workspace, env=env, check=False,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert done.returncode == 0, done.stdout


def test_pytest_current_rotated_by_real_shell_calls_is_reconciled(tmp_path):
    require_host_user_namespace(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "app.py").write_text("VALUE = 1\n")
    (workspace / "test_app.py").write_text(_TEST)
    _host_pytest(workspace)
    precall = _pytest_current(workspace)
    assert [path for path, _ in precall] == [".test-tmp/pytest-of-unknown/pytest-current"], precall
    assert precall[0][1].endswith("pytest-0"), precall
    run = tmp_path / "run"
    run.mkdir()
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False,
           "allowed_product_paths": ["app.py"], "new_file_roots": []}
    command = (f"unset PYTEST_DEBUG_TEMPROOT PYTEST_ADDOPTS; TMPDIR=\"$PWD/.test-tmp\" {sys.executable} -m pytest -q "
               "-p no:cacheprovider test_app.py")
    with ExecSession(run) as session:
        tool = ShellTool(run, ToolSettings(run_env=False, shell_network="none"), {}, session)
        tool.bind(workspace, row, {str(workspace / "test_app.py")})
        configure_replay(run, active=False)
        # Each call runs pytest, which makes a new numbered dir and moves the link onto it.
        for call in ("call-1", "call-2"):
            reply = tool.execute({"command": command}, call)
            assert "1 passed" in reply.observation, reply.observation
            assert _pytest_current(workspace) == precall, reply.observation
        alive = tool.execute({"command": "echo still-alive"}, "call-3")
    assert "still-alive" in alive.observation
    link = workspace / precall[0][0]
    assert os.readlink(link) == precall[0][1]
    assert (link / "test_uses_tmp0" / "x").read_text() == "x"
