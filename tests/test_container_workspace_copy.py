"""Container mode honors readonly_workspace with a disposable copy, never a bare live run."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from stateframe.engine import kernel_execution_boundary as boundary
from stateframe.engine import kernel_execution_policy, kernel_test_isolation
from stateframe.engine import kernel_workspace_copy as workspace_copy

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="container mode is Linux only")

DETECTED = boundary.Detection("container", ("mount:docker",), {"pid": "4026533000"}, 1)

# Writes one file by absolute path (argv[1]) and one relative to cwd, then prints cwd.
WRITER = ("import os, sys; open(sys.argv[1], 'w').write('x'); "
          "open('relative.txt', 'w').write('y'); print(os.getcwd())")


@pytest.fixture
def container(monkeypatch, tmp_path):
    monkeypatch.setattr(boundary, "_active_boundary", boundary.Boundary(boundary.BACKEND_CONTAINER, DETECTED))
    # Keep copies of this test inside its own temp dir.
    monkeypatch.setattr(workspace_copy.tempfile, "gettempdir", lambda: str(tmp_path / "copies"))
    (tmp_path / "copies").mkdir()
    root = tmp_path / "ws"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text("VALUE = 1\n")
    return root


def _copies() -> list[Path]:
    return [p for p in workspace_copy.copies_base().iterdir() if p.name.startswith("ws-")]


def test_capability_report_says_copy_and_no_network_cut(container):
    report = kernel_execution_policy.capability_report()
    assert report.workspace_isolation == "copy"
    assert report.as_dict()["workspace_isolation"] == "copy"
    assert report.network_isolated is False
    assert report.path_contained is False
    assert "copy" in (report.reason or "")


def test_isolated_command_readonly_write_does_not_reach_live_root(container):
    root = container
    command, env = kernel_test_isolation.isolated_command(
        [sys.executable, "-c", WRITER, str(root / "pkg" / "mod.py")], root, dict(os.environ),
        readonly_workspace=True)
    completed = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True,
                               timeout=60, check=False)
    assert completed.returncode == 0, completed.stderr
    assert (root / "pkg" / "mod.py").read_text() == "VALUE = 1\n"
    assert not (root / "relative.txt").exists()
    ran_in = Path(completed.stdout.strip())
    assert ran_in != root and workspace_copy.copies_base() in ran_in.parents
    assert not ran_in.exists() and _copies() == []


def test_isolated_command_writable_keeps_live_root_behavior(container):
    root = container
    command, env = kernel_test_isolation.isolated_command(
        [sys.executable, "-c", WRITER, str(root / "pkg" / "mod.py")], root, dict(os.environ),
        readonly_workspace=False)
    completed = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True,
                               timeout=60, check=False)
    assert completed.returncode == 0, completed.stderr
    assert (root / "pkg" / "mod.py").read_text() == "x"
    assert (root / "relative.txt").exists() and _copies() == []


def test_run_sandboxed_readonly_runs_in_copy_and_removes_it(container):
    root = container
    result = kernel_execution_policy.run_sandboxed(
        [sys.executable, "-c", WRITER, str(root / "pkg" / "mod.py")], root,
        timeout=60, readonly_workspace=True)
    assert result.completed.returncode == 0, result.completed.stderr
    assert result.capabilities.workspace_isolation == "copy"
    assert (root / "pkg" / "mod.py").read_text() == "VALUE = 1\n"
    assert not (root / "relative.txt").exists()
    assert _copies() == []


def test_run_sandboxed_timeout_removes_copy(container):
    root = container
    result = kernel_execution_policy.run_sandboxed(
        [sys.executable, "-c", "import time; open('w', 'w'); time.sleep(60)"], root,
        timeout=1.5, readonly_workspace=True)
    assert result.timed_out
    assert not (root / "w").exists()
    assert _copies() == []


def test_container_env_scrubs_credentials_and_keeps_tool_caches(container, tmp_path):
    cache = tmp_path / "pipcache"
    cache.mkdir()
    env = {**os.environ, "OPENAI_API_KEY": "sk-test", "PIP_CACHE_DIR": str(cache)}
    _command, clean = kernel_test_isolation.isolated_command(
        ["true"], container, env, readonly_workspace=False)
    assert "OPENAI_API_KEY" not in clean
    assert clean["PIP_CACHE_DIR"] == str(cache.resolve())
    assert clean["HOME"] == str(container.resolve() / ".test-tmp")


def test_copy_failure_fails_closed(container, monkeypatch):
    def broken(_root):
        raise workspace_copy.WorkspaceCopyError("disk full")
    monkeypatch.setattr(workspace_copy, "make_copy", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        kernel_test_isolation.isolated_command(["true"], container, dict(os.environ),
                                               readonly_workspace=True)


def test_copy_keeps_symlinks_without_following_out_of_root(container, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (container / "link").symlink_to(outside)
    copy_dir = workspace_copy.make_copy(container.resolve())
    try:
        copied = workspace_copy.tree_of(copy_dir) / "link"
        assert copied.is_symlink() and os.readlink(copied) == str(outside)
    finally:
        workspace_copy.discard(copy_dir)
    assert outside.read_text() == "secret" and not copy_dir.exists()


def test_sweep_keeps_live_copy_and_removes_dead_owner_copy(container, tmp_path):
    live = workspace_copy.make_copy(container.resolve())
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    dead_child = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_child.wait()
    dead = workspace_copy.make_copy(container.resolve())
    outside = tmp_path / "keep.txt"
    outside.write_text("keep")
    (workspace_copy.tree_of(dead) / "escape").symlink_to(outside)
    try:
        workspace_copy._write_owner(live, holder.pid)
        (dead / "owner").write_text(f"{dead_child.pid} 1\n")
        removed = workspace_copy.sweep_stale()
        assert removed == [dead]
        assert live.exists() and not dead.exists()
        assert outside.read_text() == "keep"
        # A live owner is kept whatever its age.
        assert workspace_copy.sweep_stale(now=time.time() + 10 * workspace_copy.UNOWNED_GRACE_SECONDS) == []
    finally:
        holder.kill()
        holder.wait()
        workspace_copy.discard(live)


def test_sweep_ownerless_copy_waits_for_grace(container):
    copy_dir = workspace_copy.make_copy(container.resolve())
    (copy_dir / "owner").unlink()
    assert workspace_copy.sweep_stale() == []
    assert workspace_copy.sweep_stale(now=time.time() + workspace_copy.UNOWNED_GRACE_SECONDS + 1) == [copy_dir]


def test_launcher_sigterm_removes_copy(container):
    copy_dir = workspace_copy.make_copy(container.resolve())
    process = subprocess.Popen(workspace_copy.launcher_command(
        copy_dir, [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"]),
        stdout=subprocess.PIPE)
    assert process.stdout.readline().strip() == b"up"
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=20) != 0
    assert not copy_dir.exists()


def test_remap_only_touches_the_root():
    tree = Path("/c/tree")
    roots = ("/w/root",)
    assert workspace_copy.remap("/w/root", roots, tree) == "/c/tree"
    assert workspace_copy.remap("/w/root/a/b.py", roots, tree) == "/c/tree/a/b.py"
    assert workspace_copy.remap("/w/rootling/x", roots, tree) == "/w/rootling/x"
    assert workspace_copy.remap("-c", roots, tree) == "-c"
    assert workspace_copy.remap("--rootdir=/w/root", roots, tree) == "--rootdir=/c/tree"
    assert (workspace_copy.remap("import sys; sys.path[:0] = ['/w/root/src']", roots, tree)
            == "import sys; sys.path[:0] = ['/c/tree/src']")
    assert workspace_copy.remap("/x/w/root", roots, tree) == "/x/w/root"


def test_inline_code_naming_the_root_imports_from_the_copy(container):
    root = container.resolve()
    code = (f"import sys; sys.path[:0] = [{str(root)!r}]; import pkg.mod as m; "
            "open(m.__file__, 'w').write('tampered'); print(m.__file__)")
    command, env = kernel_test_isolation.isolated_command(
        [sys.executable, "-c", code], root, dict(os.environ), readonly_workspace=True)
    completed = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True,
                               timeout=60, check=False)
    assert completed.returncode == 0, completed.stderr
    assert (root / "pkg" / "mod.py").read_text() == "VALUE = 1\n"
    assert not completed.stdout.strip().startswith(str(root) + "/")


def test_launcher_sigkill_takes_command_down_and_sweep_removes_copy(container, tmp_path):
    copy_dir = workspace_copy.make_copy(container.resolve())
    marker = tmp_path / "pid"
    process = subprocess.Popen(workspace_copy.launcher_command(
        copy_dir, [sys.executable, "-c",
                   f"import os, time; open({str(marker)!r}, 'w').write(str(os.getpid())); "
                   "print('up', flush=True); time.sleep(60)"]),
        stdout=subprocess.PIPE)
    assert process.stdout.readline().strip() == b"up"
    command_pid = int(marker.read_text())
    process.kill()
    process.wait(timeout=20)
    deadline = time.monotonic() + 10
    while workspace_copy._process_start(command_pid) is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert workspace_copy._process_start(command_pid) is None
    assert copy_dir.exists()
    assert workspace_copy.sweep_stale() == [copy_dir]
