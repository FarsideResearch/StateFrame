"""Foreground orchestration with only the process boundary substituted."""

import hashlib
import subprocess

import pytest
from _timeouts import scaled
from kernel_effects import BaselineStore
from kernel_exec_session import CleanupReport, ExecResult
from kernel_shell_tool import ShellTool, request_confirmation
from kernel_tool_settings import ToolSettings
from kernel_tool_tape import ToolReplayRefused, configure_replay, tape_for_run


class ProcessBoundary:
    def __init__(self, action=None, *, cleanup=True, output=b"hi\n"):
        self.action, self.cleanup = action, cleanup
        self.output = output
        self.calls = []

    def configure(self, cap):
        self.initial = cap

    def run(self, argv, cap, *, cwd):
        self.calls.append((argv, cap, cwd))
        if self.action:
            self.action(cwd)
        return ExecResult(0, False, self.output, False, len(self.output), 0.01,
                          CleanupReport(self.cleanup, 0, (), "test cleanup"))


class LocalProcessBoundary(ProcessBoundary):
    def run(self, argv, cap, *, cwd):
        self.calls.append((argv, cap, cwd))
        result = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, check=False)
        return ExecResult(result.returncode, False, result.stdout, False, len(result.stdout), 0.01,
                          CleanupReport(True, 0, (), "test cleanup"))


def _write_repeated(path, value, size):
    block = value * (1 << 20)
    with path.open("wb") as output:
        for _ in range(size >> 20):
            output.write(block)


def _digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


@pytest.fixture
def setup_tool(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "app.py").write_text("VALUE = 1\n")
    (root / "test_app.py").write_text("assert True\n")
    run = tmp_path / "run"
    run.mkdir()
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False,
           "allowed_product_paths": ["app.py"], "new_file_roots": []}

    def make(action=None, settings=None, cleanup=True, row_override=None, output=b"hi\n"):
        process = ProcessBoundary(action, cleanup=cleanup, output=output)
        tool = ShellTool(run, settings or ToolSettings(run_env=False), {}, process)
        tool.bind(root, row_override or row, {str(root / "test_app.py")})
        configure_replay(run, active=False)
        return tool, process
    return make, root, run


def test_roundtrip_and_durable_tape(setup_tool):
    make, root, _ = setup_tool
    tool, process = make()
    reply = tool.execute({"command": "echo hi"}, "call-1")
    assert "$ echo hi\nexit 0 | 0.01s | standard | network loopback\nhi\n" == reply.observation
    assert not reply.applied
    assert process.calls[0][0] == ["/bin/sh", "-c", "echo hi"]
    assert process.calls[0][2] == root
    assert tape_for_run().lookup("call-1").completed


@pytest.mark.parametrize("inside_run", [True, False])
def test_a_project_path_in_the_output_works_in_the_next_command(setup_tool, inside_run):
    make, root, run = setup_tool
    if inside_run:
        root = run / "worker" / "repo"
        root.mkdir(parents=True)
        (root / "app.py").write_text("VALUE = 1\n")
    process = LocalProcessBoundary()
    tool = ShellTool(run, ToolSettings(run_env=False), {}, process)
    tool.bind(root, {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False,
                     "allowed_product_paths": ["app.py"], "new_file_roots": []}, set())
    configure_replay(run, active=False)

    def output(command, ident):
        return tool.execute({"command": command}, ident).observation.split("\n", 2)[2].strip()

    folder = output("pwd", "call-1")
    listed = output('ls "$PWD"/app.py', "call-2")
    assert (folder, listed) == (".", "./app.py")
    assert output(f"cd {folder} && cat {listed}", "call-3") == "VALUE = 1"
    sibling = output('echo "$PWD-old" "$PWD/x" "($PWD)"', "call-4")
    assert "-old ./x (.)" in sibling and ".-old" not in sibling


def test_the_project_path_is_not_relative_when_a_command_can_start_elsewhere(setup_tool, monkeypatch):
    make, root, _ = setup_tool
    tool, _ = make(output=f"{root}/app.py\n".encode())
    assert tool.execute({"command": "ls"}, "call-1").observation.endswith("\n./app.py\n")
    monkeypatch.setattr(tool, "shell_state", object())
    assert tool.start_folder() is None


def test_readonly_refuses_write_and_grants_only_scratch(setup_tool):
    make, root, run = setup_tool
    tool, process = make(settings=ToolSettings(shell="read-only", run_env=False))
    reply = tool.execute({"command": "touch x"}, "call-1")
    assert reply.observation.startswith("REFUSED READ_ONLY_POLICY:")
    assert not process.calls
    assert not tool.capability.workspace_writable
    assert tool.capability.write_roots == ((run / "shell-home").resolve(),)
    assert tool.capability.network == "none"
    assert not (root / "x").exists()


def test_shell_restores_protected_test_and_keeps_product_edit(setup_tool):
    make, root, _ = setup_tool

    def write(cwd):
        (cwd / "test_app.py").write_text("assert False\n")
        (cwd / "app.py").write_text("VALUE = 2\n")

    tool, _ = make(write)
    reply = tool.execute({"command": "python change.py"}, "call-1")
    assert (root / "test_app.py").read_text() == "assert True\n"
    assert (root / "app.py").read_text() == "VALUE = 2\n"
    assert [(e.path, e.change) for e in reply.applied] == [("app.py", "modified")]
    assert "restored (not allowed): test_app.py" in reply.observation


@pytest.mark.parametrize("explicit_mode", [False, True])
def test_shell_removes_new_collection_hook_and_reports_typed_refusal(setup_tool, explicit_mode):
    make, root, _ = setup_tool
    (root / "tests").mkdir()
    (root / "tests/test_app.py").write_text("assert True\n")
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False,
           "tier": "USER-REPO", "allowed_product_paths": ["app.py"],
           "new_file_roots": [],
           "test_file_paths": ["tests/test_app.py"]}
    if explicit_mode:
        row.update(runner_kind="pytest", protect_tests="all")

    def write(cwd):
        (cwd / "tests/conftest.py").write_text("# hook\n")

    tool, _ = make(write, row_override=row)
    reply = tool.execute({"command": "python change.py"}, "call-collection")
    assert reply.observation.startswith("REFUSED PROTECTED_TEST:")
    assert "tests/conftest.py (protected test tree: new conftest.py would run at test collection)" in reply.observation
    assert not (root / "tests/conftest.py").exists()
    assert not reply.applied


@pytest.mark.parametrize("replacement,restored", [
    ('[project]\nname = "new-app"\n[tool.pytest.ini_options]\naddopts = "-q"\n', False),
    ('[project]\nname = "app"\n[tool.pytest.ini_options]\naddopts = "-x"\n', True),
])
def test_shell_pyproject_allows_product_edits_but_restores_pytest_edits(
        setup_tool, replacement, restored):
    make, root, _ = setup_tool
    original = '[project]\nname = "app"\n[tool.pytest.ini_options]\naddopts = "-q"\n'
    (root / "pyproject.toml").write_text(original)
    row = {"files": {"app.py": "VALUE = 1\n", "pyproject.toml": original},
           "scoped_edits": False, "tier": "USER-REPO",
           "allowed_product_paths": ["app.py", "pyproject.toml"],
           "new_file_roots": [], "runner_kind": "pytest", "protect_tests": "all",
           "test_file_paths": ["test_app.py"]}

    def write(cwd):
        (cwd / "pyproject.toml").write_text(replacement)

    tool, _ = make(write, row_override=row)
    reply = tool.execute({"command": "python change.py"}, "call-config")
    assert (root / "pyproject.toml").read_text() == (original if restored else replacement)
    assert reply.observation.startswith("REFUSED PROTECTED_TEST:") is restored


def test_shell_off_does_not_apply_collection_guard(setup_tool):
    make, root, _ = setup_tool
    (root / "tests").mkdir()
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False,
           "tier": "USER-REPO", "allowed_product_paths": ["app.py"],
           "new_file_roots": [], "runner_kind": "pytest", "protect_tests": "off"}

    def write(cwd):
        (cwd / "tests/__init__.py").write_text("# package\n")

    tool, _ = make(write, row_override=row)
    reply = tool.execute({"command": "python change.py"}, "call-off")
    # The existing shell new-product rule still rejects tests/ in off mode.
    assert "restored (not allowed): tests/__init__.py" in reply.observation
    assert "REFUSED PROTECTED_TEST" not in reply.observation


def test_shell_restores_deleted_pytest_configuration(setup_tool):
    make, root, _ = setup_tool
    original = '[tool.pytest.ini_options]\naddopts = "-q"\n'
    (root / "pyproject.toml").write_text(original)
    row = {"files": {"app.py": "VALUE = 1\n", "pyproject.toml": original},
           "scoped_edits": False, "tier": "USER-REPO",
           "allowed_product_paths": ["app.py", "pyproject.toml"],
           "new_file_roots": [], "runner_kind": "pytest", "protect_tests": "all",
           "test_file_paths": ["test_app.py"]}

    def remove(cwd):
        (cwd / "pyproject.toml").unlink()

    tool, _ = make(remove, row_override=row)
    reply = tool.execute({"command": "rm pyproject.toml"}, "call-remove-config")
    assert reply.observation.startswith("REFUSED PROTECTED_TEST:")
    assert (root / "pyproject.toml").read_text() == original


def test_shell_reports_restored_out_of_scope_write_as_refused(setup_tool):
    make, root, _ = setup_tool
    (root / "rates.py").write_text("RATE = 1\n")
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": True,
           "tier": "USER-REPO", "allowed_product_paths": ["app.py"],
           "new_file_roots": []}

    def write(cwd):
        (cwd / "rates.py").write_text("RATE = 2\n")

    tool, _ = make(write, row_override=row)
    reply = tool.execute({"command": "python change.py"}, "call-1")
    assert reply.observation.startswith("REFUSED OUTSIDE_EDIT_SCOPE:")
    assert "rates.py (outside edit scope)" in reply.observation
    assert (root / "rates.py").read_text() == "RATE = 1\n"


@pytest.mark.parametrize("allowed", [True, False], ids=["allowed", "denied"])
def test_shell_command_handles_a_tracked_20_mib_file_and_restores_denied_edits(
        setup_tool, allowed):
    make, root, run = setup_tool
    relative = "big.py" if allowed else "outside.py"
    target = root / relative
    size = 20 << 20
    _write_repeated(target, b"A", size)
    original_digest = _digest_file(target)
    row = ({"files": {"big.py": "baseline"}, "scoped_edits": True,
            "allowed_product_paths": ["big.py"], "new_file_roots": []} if allowed else
           {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": True,
            "allowed_product_paths": ["app.py"], "new_file_roots": []})
    process = LocalProcessBoundary()
    tool = ShellTool(run, ToolSettings(run_env=False), {}, process)
    tool.bind(root, row, {str(root / "test_app.py")})
    configure_replay(run, active=False)

    reply = tool.execute({"command": f"dd if=/dev/zero of={relative} bs=1048576 count=20 status=none"},
                         "large-file-write")

    assert target.stat().st_size == size
    if allowed:
        expected = hashlib.sha256()
        zeroes = bytes(1 << 20)
        for _ in range(20):
            expected.update(zeroes)
        assert [(effect.path, effect.change) for effect in reply.applied] == [(relative, "modified")]
        assert _digest_file(target) == expected.hexdigest()
    else:
        assert reply.observation.startswith("REFUSED OUTSIDE_EDIT_SCOPE:")
        assert _digest_file(target) == original_digest


def test_shell_command_can_write_and_delete_a_40_mib_file(setup_tool):
    make, root, run = setup_tool
    process = LocalProcessBoundary()
    tool = ShellTool(run, ToolSettings(run_env=False), {}, process)
    tool.bind(root, {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False,
                     "allowed_product_paths": ["app.py"], "new_file_roots": []},
              {str(root / "test_app.py")})
    configure_replay(run, active=False)

    reply = tool.execute({
        "command": "dd if=/dev/zero of=temporary.bin bs=1048576 count=40 status=none && rm temporary.bin",
    }, "large-file-temporary")

    assert not reply.observation.startswith("REFUSED ")
    assert not (root / "temporary.bin").exists()
    assert process.calls[0][0][2].endswith("rm temporary.bin")


def test_replay_reexecutes_local_and_serves_taped_bytes(setup_tool):
    make, _, run = setup_tool
    tool, process = make()
    first = tool.execute({"command": "echo hi"}, "call-1")
    configure_replay(run, active=True)
    second = tool.execute({"command": "echo hi"}, "call-1")
    assert first.observation == second.observation
    assert len(process.calls) == 2


def test_replay_ignores_cache_churn_but_still_scans_it(setup_tool):
    make, root, run = setup_tool
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "app.pyc").write_bytes(b"first execution path")
    tool, process = make()
    first = tool.execute({"command": "echo hi"}, "call-1")
    (cache / "app.pyc").write_bytes(b"resume execution path")
    assert "__pycache__/app.pyc" in tool._scan()
    configure_replay(run, active=True)
    second = tool.execute({"command": "echo hi"}, "call-1")
    assert first.observation == second.observation
    assert len(process.calls) == 2


def test_replay_external_refuses_before_execution(setup_tool):
    make, _, run = setup_tool
    tool, process = make(settings=ToolSettings(shell_network="full", run_env=False))
    tool.execute({"command": "echo hi"}, "call-1")
    configure_replay(run, active=True)
    with pytest.raises(ToolReplayRefused, match="requires --replay-external"):
        tool.execute({"command": "echo hi"}, "call-1")
    assert len(process.calls) == 1


def test_replay_prestate_mismatch_refuses(setup_tool):
    make, root, run = setup_tool
    tool, process = make()
    tool.execute({"command": "echo hi"}, "call-1")
    (root / "app.py").write_text("changed\n")
    configure_replay(run, active=True)
    with pytest.raises(ToolReplayRefused, match="pre-state"):
        tool.execute({"command": "echo hi"}, "call-1")
    assert len(process.calls) == 1


def test_cleanup_failure_leaves_intent_incomplete(setup_tool):
    make, _, run = setup_tool
    tool, process = make(cleanup=False)
    reply = tool.execute({"command": "echo hi"}, "call-1")
    assert reply.fatal and reply.observation.startswith("REFUSED CLEANUP_FAILED:")
    assert not tape_for_run().lookup("call-1").completed
    configure_replay(run, active=True)
    with pytest.raises(ToolReplayRefused, match="may or may not have happened"):
        tool.execute({"command": "echo hi"}, "call-1")
    assert len(process.calls) == 1


def test_ask_decline_is_taped_and_not_asked_again(setup_tool, monkeypatch):
    make, _, run = setup_tool
    tool, process = make(settings=ToolSettings(shell_ask=True, run_env=False))
    asks = []

    def answer(*args):
        asks.append(args)
        return False

    monkeypatch.setattr("kernel_shell_tool.request_confirmation", answer)
    first = tool.execute({"command": "echo hi"}, "call-1")
    assert first.observation.startswith("REFUSED ASK_DECLINED:")
    configure_replay(run, active=True)
    assert tool.execute({"command": "echo hi"}, "call-1").observation == first.observation
    assert len(asks) == 1 and not process.calls


def test_confirmation_channel_noninteractive_declines(tmp_path):
    import threading
    from stateframe.shell_host import answer_pending

    result = []
    thread = threading.Thread(target=lambda: result.append(
        request_confirmation(tmp_path, "call-1", "echo hi", timeout=scaled(2))))
    thread.start()
    import time
    deadline = time.monotonic() + scaled(1)
    while not (tmp_path / "shell-ask.json").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    answer_pending(tmp_path)
    thread.join(scaled(3))
    assert not thread.is_alive() and result == [False]
    assert not (tmp_path / "shell-ask.json").exists()


def test_env_identity_never_runs_mutable_python(tmp_path):
    from kernel_run_env import RunEnv, env_identity
    env = tmp_path / "env"
    site = env / "lib/python3.11/site-packages"
    site.mkdir(parents=True)
    (env / "bin").mkdir()
    python = env / "bin/python"
    marker = tmp_path / "executed"
    python.write_text(f"#!/bin/sh\ntouch {marker}\nexit 99\n")
    python.chmod(0o755)
    info = site / "example-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: example\nVersion: 1\n")
    run_env = RunEnv(env, python, python.parent,
                     {key: str(env / "cache" / key) for key in
                      ("npm_config_cache", "CARGO_HOME", "GOPATH", "GOMODCACHE")}, "clone")
    first = env_identity(run_env)
    (site / "bad.pth").write_text(f"import pathlib; pathlib.Path({str(marker)!r}).touch()")
    assert env_identity(run_env) == first
    (info / "METADATA").write_text("Name: example\nVersion: 2\n")
    assert env_identity(run_env) != first
    assert not marker.exists()


def test_shell_replay_detects_poststate_divergence(setup_tool):
    make, root, run = setup_tool
    tool, process = make()
    tool.execute({"command": "echo hi"}, "call-1")
    process.action = lambda cwd: (cwd / "app.py").write_text("VALUE = 9\n")
    configure_replay(run, active=True)
    with pytest.raises(ToolReplayRefused, match="workspace manifest"):
        tool.execute({"command": "echo hi"}, "call-1")
    assert (root / "app.py").read_text() == "VALUE = 9\n"


def test_shell_captures_immutable_baseline_once_before_first_command(setup_tool, monkeypatch):
    import shutil
    _, root, run = setup_tool
    parent = run / "parent"
    shutil.copytree(root, parent)
    (root / "test_app.py").write_text("already corrupted\n")
    captures = []
    capture = BaselineStore.publish

    def record_capture(store, workspace):
        captures.append(workspace)
        return capture(store, workspace)

    def change(cwd):
        assert captures.count(parent) == 1
        (cwd / "test_app.py").write_text("corrupted again\n")

    monkeypatch.setattr(BaselineStore, "publish", record_capture)
    process = ProcessBoundary(change)
    tool = ShellTool(run, ToolSettings(run_env=False), {"parent_snapshot": str(parent)}, process)
    tool.bind(root, {"files": {"app.py": ""}, "scoped_edits": False,
                     "allowed_product_paths": ["app.py"]}, {str(root / "test_app.py")})
    assert captures == []
    configure_replay(run, active=False)
    # Deferred capture leaves no persisted rollback baseline before the first command.
    assert not (run / "shell-baseline").exists()
    for call_id in ("call-1", "call-2"):
        reply = tool.execute({"command": "python change.py"}, call_id)
        assert "restored (not allowed): test_app.py" in reply.observation
        assert (root / "test_app.py").read_bytes() == b"assert True\n"
    assert captures.count(parent) == 1


def test_shell_without_parent_keeps_bind_time_bytes(setup_tool):
    make, root, _ = setup_tool
    tool, _ = make(lambda cwd: (cwd / "test_app.py").write_bytes(b"changed by shell\n"))
    (root / "test_app.py").write_bytes(b"changed before shell\n")
    tool.execute({"command": "python change.py"}, "call-1")
    assert (root / "test_app.py").read_bytes() == b"assert True\n"


def test_unsandboxed_shell_keeps_bind_time_parent_bytes(setup_tool, monkeypatch):
    import shutil

    _, root, run = setup_tool
    monkeypatch.delenv("STATEFRAME_WORKSPACE_OBJECTS", raising=False)
    parent = run / "parent"
    shutil.copytree(root, parent)
    settings = ToolSettings(shell="unrestricted", run_env=False, host_authorization={
        "granted_at": "test", "flags": ["--shell unrestricted", "--shell-sandbox off"],
    })
    process = ProcessBoundary(lambda cwd: (cwd / "test_app.py").write_bytes(b"changed by shell\n"))
    tool = ShellTool(run, settings, {"parent_snapshot": str(parent)}, process)
    tool.bind(root, {"files": {"app.py": "VALUE = 1\n"}, "allowed_product_paths": ["app.py"]},
              {str(root / "test_app.py")})
    configure_replay(run, active=False)

    assert not tool.capability.sandboxed
    assert any((run / "shell-baseline").glob("*/objects.pack"))
    (parent / "test_app.py").write_bytes(b"changed after bind\n")
    reply = tool.execute({"command": "python change.py"}, "call-1")
    assert "restored (not allowed): test_app.py" in reply.observation
    assert (root / "test_app.py").read_bytes() == b"assert True\n"


def test_unsandboxed_shell_with_workspace_objects_uses_legacy_effect_adapter(setup_tool, monkeypatch):
    import shutil

    _, root, run = setup_tool
    monkeypatch.setenv("STATEFRAME_WORKSPACE_OBJECTS", "on")
    parent = run / "parent"
    shutil.copytree(root, parent)
    settings = ToolSettings(shell="unrestricted", run_env=False, host_authorization={
        "granted_at": "test", "flags": ["--shell unrestricted", "--shell-sandbox off"],
    })
    process = ProcessBoundary()
    tool = ShellTool(run, settings, {"parent_snapshot": str(parent)}, process)

    tool.bind(root, {"files": {"app.py": "VALUE = 1\n"}, "allowed_product_paths": ["app.py"]},
              {str(root / "test_app.py")})

    assert not tool.capability.sandboxed
    assert tool.workspace_effects is None
    assert any((run / "shell-baseline").glob("*/objects.pack"))
    configure_replay(run, active=False)
    reply = tool.execute({"command": "echo host shell ready"}, "call-1")
    assert reply.observation.startswith("$ echo host shell ready\nexit 0")
    assert process.calls


def test_shell_off_never_launches(setup_tool):
    make, _, _ = setup_tool
    tool, process = make(settings=ToolSettings(shell="off", run_env=False))
    assert tool.execute({"command": "echo hi"}, "call-1").observation.startswith("REFUSED SHELL_OFF:")
    assert not process.calls


def test_shell_effect_receipt_retires_old_source_window(tmp_path):
    from types import SimpleNamespace
    from kernel_post_edit_refresh import refresh_after_applied_edit
    from kernel_request_source_window import source_revision

    path = tmp_path / "app.py"
    path.write_text("VALUE = 2\n")
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path),
                              _read_reuse_visibility_candidates=[{
                                  "path": "app.py", "revision": source_revision("VALUE = 1\n"),
                                  "start_line": 1, "end_line": 1, "content": "VALUE = 1\n"}])
    receipt = {"kind": "shell_effect", "result_class": "APPLIED",
               "changed_files": [{"path": "app.py"}], "turn": 2}
    current = source_revision(path.read_text())
    result = refresh_after_applied_edit(runtime, receipt,
                                       {"product_files": {"app.py": current}, "product_revision": "new"})
    assert result == {"app.py": current}
    assert runtime._read_reuse_visibility_candidates[0]["content"] == "VALUE = 2\n"
    assert runtime._post_edit_refresh["product_revision"] == "new"


def test_host_path_authority_resolves_executable_targets(tmp_path, monkeypatch):
    import os
    from stateframe.shell_host import path_authority
    bin_dir, real = tmp_path / "bin", tmp_path / "toolchain"
    bin_dir.mkdir()
    real.mkdir()
    binary = real / "compiler"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    (bin_dir / "cc").symlink_to(binary)
    monkeypatch.setenv("PATH", os.pathsep.join((str(bin_dir), str(tmp_path / "missing"), ".")))
    paths, roots = path_authority()
    assert paths == [str(bin_dir)]
    from kernel_exec_capability import executable_read_roots
    assert roots == sorted(map(str, executable_read_roots(bin_dir / "cc")))
    assert str(real) not in roots and str(bin_dir) not in roots


def test_plain_shell_host_records_effect_without_check_credit(setup_tool, monkeypatch):
    from kernel_plain_contracts import EditAuthority, PlainJournal
    from kernel_plain_host import PlainHost
    import kernel_shell_tool

    make, root, run = setup_tool
    tool, _ = make(lambda cwd: (cwd / "app.py").write_text("VALUE = 2\n"))
    monkeypatch.setattr(kernel_shell_tool, "_active", tool)
    exported = []
    host = PlainHost(EditAuthority(root, ["app.py"]), check_runner=None,
                     journal=PlainJournal(run / "plain"), hooks=None,
                     on_product_edit=lambda: exported.append(True))
    host.bind_tool_call("call-1")
    output = host.execute("shell", {"command": "python change.py"})
    assert "files changed by this command: modified: app.py" in output
    assert exported == [True]
    assert host.book.product_edits == 1 and not host.book.checks and host.book.reads == 0
    assert host.book.completion(host.authority.product_revision())["status"] == "UNVERIFIED"


def test_ask_decline_external_is_safe_to_replay_without_optin(setup_tool, monkeypatch):
    make, _, run = setup_tool
    tool, process = make(settings=ToolSettings(shell_ask=True, shell_network="full", run_env=False))
    monkeypatch.setattr("kernel_shell_tool.request_confirmation", lambda *args: False)
    first = tool.execute({"command": "echo hi"}, "call-1")
    configure_replay(run, active=True)
    assert tool.execute({"command": "echo hi"}, "call-1").observation == first.observation
    assert not process.calls


def test_environment_only_change_invalidates_checks(setup_tool):
    from types import SimpleNamespace
    from kernel_run_env import RunEnv
    from kernel_shell_tool import publish_effects

    make, root, run = setup_tool
    tool, process = make()
    env = run / "env"
    site = env / "lib/python3.11/site-packages/example.dist-info"
    site.mkdir(parents=True)
    metadata = site / "METADATA"
    metadata.write_text("Name: example\nVersion: 1\n")
    tool.environment = RunEnv(env, env / "bin/python", env / "bin",
        {key: str(env / "cache" / key) for key in
         ("npm_config_cache", "CARGO_HOME", "GOPATH", "GOMODCACHE")}, "clone")
    process.action = lambda cwd: metadata.write_text("Name: example\nVersion: 2\n")
    reply = tool.execute({"command": "python install.py"}, "call-1")
    assert reply.environment_changed and not reply.applied
    assert "environment changed:" in reply.observation
    receipts = []
    runtime = SimpleNamespace(target=root / "app.py", _invalidate_binding_cache=lambda: None,
        journal=SimpleNamespace(manifest={}, emit=lambda *args, **kwargs: None))
    bolt = SimpleNamespace(root=root, product_edits=0, last_test_exit=0,
                           receipt=lambda *args, **kwargs: receipts.append((args, kwargs)))
    publish_effects(reply, runtime, bolt, set())
    assert bolt.last_test_exit is None and bolt.product_edits == 0
    assert runtime.journal.manifest["environment_revision"] == reply.environment_identity
    assert receipts[0][0][0] == "shell_effect"
    assert receipts[0][0][3] == "APPLIED"


def _attach_run_environment(tool, run):
    import json
    from kernel_run_env import RunEnv

    root = run / "env"
    site = root / "lib/python3.11/site-packages"
    site.mkdir(parents=True)
    (root / "bin").mkdir()
    metadata = site / "example-1.dist-info" / "METADATA"
    metadata.parent.mkdir()
    metadata.write_text("Name: example\nVersion: 1\n")
    (run / "env-sites.json").write_text(json.dumps([str(site)]))
    tool.environment = RunEnv(
        root, root / "bin/python", root / "bin",
        {key: str(root / "cache" / key)
         for key in ("npm_config_cache", "CARGO_HOME", "GOPATH", "GOMODCACHE")},
        "clone",
    )
    return metadata


def test_noop_shell_calls_compute_environment_identity_once(setup_tool, monkeypatch):
    import kernel_shell_tool

    monkeypatch.setenv("STATEFRAME_SHELL_ENV_IDENTITY_EPOCH", "on")
    make, _, _ = setup_tool
    tool, _ = make()
    _attach_run_environment(tool, tool.run_dir)
    original = kernel_shell_tool.env_identity
    calls = []

    def counted(environment):
        calls.append(environment)
        return original(environment)

    monkeypatch.setattr(kernel_shell_tool, "env_identity", counted)
    for index in range(5):
        tool.execute({"command": "true"}, f"identity-noop-{index}")

    assert len(calls) == 1


@pytest.mark.parametrize("mutation", ["pip install example", "file write"])
def test_environment_mutations_refresh_cached_identity(setup_tool, monkeypatch, mutation):
    import kernel_shell_tool

    monkeypatch.setenv("STATEFRAME_SHELL_ENV_IDENTITY_EPOCH", "on")
    make, _, _ = setup_tool
    tool, process = make()
    metadata = _attach_run_environment(tool, tool.run_dir)
    original = kernel_shell_tool.env_identity
    calls = []

    def counted(environment):
        calls.append(environment)
        return original(environment)

    monkeypatch.setattr(kernel_shell_tool, "env_identity", counted)
    before = tool.execute({"command": "true"}, "identity-prime").environment_identity
    process.action = lambda _cwd: metadata.write_text("Name: example\nVersion: 2\n")
    command = (mutation if mutation.startswith("pip ") else
               f"printf package-change > {metadata}")
    reply = tool.execute({"command": command}, "identity-mutation")

    assert reply.environment_identity != before
    assert len(calls) == 2


def test_checkpoint_resume_recomputes_environment_identity(setup_tool, monkeypatch):
    import sys
    import kernel_checkpoint
    import kernel_shell_tool

    monkeypatch.setenv("STATEFRAME_SHELL_ENV_IDENTITY_EPOCH", "on")
    make, _, run = setup_tool
    tool, _ = make()
    metadata = _attach_run_environment(tool, run)
    original = kernel_shell_tool.env_identity
    calls = []

    def counted(environment):
        calls.append(environment)
        return original(environment)

    monkeypatch.setattr(kernel_shell_tool, "env_identity", counted)
    before = tool.identity()
    metadata.write_text("Name: example\nVersion: 2\n")
    monkeypatch.setattr(kernel_shell_tool, "_active", tool)
    monkeypatch.setattr(kernel_checkpoint, "_STATE", {})
    monkeypatch.setattr(kernel_checkpoint, "restore", lambda *_args: {"step": 1, "sends": 1})
    monkeypatch.setattr(kernel_checkpoint, "_record", lambda *_args, **_kwargs: None)
    monkeypatch.setenv(kernel_checkpoint.RESTORE_ENV, str(run / "checkpoint"))

    assert kernel_checkpoint.restore_point(sys._getframe(), run / "poc")
    assert tool.identity() != before
    assert len(calls) == 2


def test_environment_path_effects_cover_interpreter_and_site_packages(tmp_path):
    from types import SimpleNamespace

    from kernel_run_env import RunEnv
    from kernel_shell_tool import _effects_touch_environment

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    root = workspace / ".run-env"
    site = root / "lib/python3.11/site-packages"
    site.mkdir(parents=True)
    environment = RunEnv(root, root / "bin/python", root / "bin", {}, "clone")

    for path in (".run-env/bin/python", ".run-env/lib/python3.11/site-packages/pkg/METADATA"):
        effect = SimpleNamespace(path=path)
        assert _effects_touch_environment(SimpleNamespace(applied=(effect,)), workspace, environment)
    unrelated = SimpleNamespace(applied=(SimpleNamespace(path="app.py"),))
    assert not _effects_touch_environment(unrelated, workspace, environment)


def test_effect_summary_is_bounded_and_names_omission():
    from kernel_shell_tool import bounded_summary
    text = bounded_summary("a" * 10000)
    assert len(text.encode()) < 4200
    assert "5904 bytes omitted" in text


def test_failed_protected_restore_is_fatal_not_an_ordinary_tool_error(setup_tool, monkeypatch):
    from kernel_effects import EffectError
    from kernel_shell_tool import ShellCleanupFailed, ShellExecutionFailed
    make, _, _ = setup_tool
    tool, _ = make(lambda cwd: (cwd / "test_app.py").write_text("changed\n"))

    def missing(digest):
        assert digest == tool.baseline["test_app.py"].digest
        raise EffectError("baseline object unavailable")

    monkeypatch.setattr(tool.baseline_store, "get", missing)
    with pytest.raises(ShellExecutionFailed, match="EffectRestoreError"):
        tool.execute({"command": "python change.py"}, "call-1")
    assert not issubclass(ShellCleanupFailed, Exception)
    assert not tape_for_run().lookup("call-1").completed


def test_host_path_authority_preserves_search_precedence(tmp_path, monkeypatch):
    import os
    from stateframe.shell_host import path_authority
    first, second = tmp_path / "z-first", tmp_path / "a-second"
    first.mkdir()
    second.mkdir()
    monkeypatch.setenv("PATH", os.pathsep.join((str(first), str(second), str(first))))
    assert path_authority()[0] == [str(first), str(second)]


def test_host_provision_disables_run_env_on_unknown_executable_pth(tmp_path, capsys):
    import json
    import subprocess
    import sys
    from types import SimpleNamespace
    from stateframe.shell_host import provision

    source = tmp_path / "project-env"
    subprocess.run([sys.executable, "-m", "venv", str(source)], check=True, timeout=scaled(120))
    site = next(source.glob("lib/python*/site-packages"))
    (site / "unknown.pth").write_text("import unknown_hook; unknown_hook.install()\n")
    run = tmp_path / "run"
    run.mkdir()
    selected = str(source / "bin/python")
    settings = ToolSettings()
    options = SimpleNamespace(tool_settings=settings, _test_python=selected,
                              _capabilities={"test_python": selected})
    spec = {"repo": str(tmp_path), "capabilities": options._capabilities,
            "tool_settings": settings.as_dict()}
    (run / "tool-settings.json").write_text(json.dumps(settings.as_dict()))
    provision(options, run, spec)
    assert options.tool_settings.run_env is False
    assert options._test_python == selected
    assert options._capabilities["test_python"] == selected
    assert json.loads((run / "tool-settings.json").read_text())["run_env"] is False
    assert json.loads((run / "spec.json").read_text())["tool_settings"]["run_env"] is False
    assert "run environment off: executable .pth cannot be safely cloned: unknown.pth; " \
           "dependency installs will not persist for checks" in capsys.readouterr().err


def test_readonly_shell_does_not_narrow_explicit_custom_network_envelope(setup_tool):
    make, _, _ = setup_tool
    tool, process = make(settings=ToolSettings(shell="read-only", shell_network="full", run_env=False))
    assert tool.capability.network == "none"
    assert not tool.capability.workspace_writable
    assert process.initial.network == "full"
    reply = tool.execute({"command": "pwd"}, "inspect")
    assert not reply.fatal
    assert process.calls[-1][1].network == "none"


@pytest.mark.parametrize("command", ["head -c 12 big.txt", "grep -c row big.txt", "ls big.txt"])
def test_output_about_a_large_file_reaches_the_model(setup_tool, command):
    make, root, run = setup_tool
    (root / "big.txt").write_bytes(b"row 1234567\n" * ((17 << 20) // 12))
    tool = ShellTool(run, ToolSettings(run_env=False), {}, LocalProcessBoundary())
    tool.bind(root, {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": True,
                     "allowed_product_paths": ["app.py"], "new_file_roots": []}, {str(root / "test_app.py")})
    configure_replay(run, active=False)
    reply = tool.execute({"command": command}, "read-large")
    expected = {"h": "row 1234567", "g": str((17 << 20) // 12), "l": "big.txt"}[command[0]]
    assert expected in reply.observation and "omitted" not in reply.observation


def _create(*paths):
    def write(cwd):
        for path in paths:
            (cwd / path).parent.mkdir(parents=True, exist_ok=True)
            (cwd / path).write_text("1\n")
    return write


@pytest.mark.parametrize("paths,named", [
    (("node_modules/pkg/index.js", "node_modules/other/index.js"), "node_modules"),
    (("pkg.egg-info/PKG-INFO", "build/lib/app.py"), "build, pkg.egg-info"),
    (("web/node_modules/pkg/index.js",), "web/node_modules"),
])
def test_a_command_whose_new_folder_was_taken_back_says_so_first(setup_tool, paths, named):
    make, root, _ = setup_tool
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False, "tier": "USER-REPO"}
    reply = make(_create(*paths), row_override=row)[0].execute({"command": "npm install"}, "call-1")
    first, command, status = reply.observation.splitlines()[:3]
    assert first == (f"NOT KEPT: StateFrame removed what this command created in {named}. An install or build into "
                     "such a folder did not take effect, and repeating it gives the same result.")
    assert command == "$ npm install" and status.startswith("exit 0 |")
    assert not any((root / path).exists() for path in paths)


def test_the_notice_names_at_most_five_folders(setup_tool):
    make, _, _ = setup_tool
    paths = [f"p{number}/node_modules/x.js" for number in range(7)]
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False, "tier": "USER-REPO"}
    text = make(_create(*paths), row_override=row)[0].execute({"command": "npm ci"}, "call-1").observation
    assert "p4/node_modules and 2 more." in text.splitlines()[0]


@pytest.mark.parametrize("paths", [(), ("app.py",), (".pytest_cache/v/x", "__pycache__/app.pyc"), ("test_new.py",)])
def test_a_command_without_a_lost_folder_keeps_its_plain_reply(setup_tool, paths):
    make, _, _ = setup_tool
    text = make(_create(*paths))[0].execute({"command": "python -m pytest"}, "call-1").observation
    assert "NOT KEPT" not in text


def test_a_refusal_stays_the_first_line(setup_tool):
    make, _, _ = setup_tool
    text = make(_create("node_modules/x.js", "test_app.py"))[0].execute({"command": "npm run build"}, "call-1").observation
    assert text.startswith("REFUSED PROTECTED_TEST:") and text.splitlines()[1].startswith("NOT KEPT:")


@pytest.mark.parametrize(("command", "ran"), [
    ("python -m pytest -q", True),
    ("DB=1 uv run pytest tests 2>&1", True),
    ("python manage.py test", True),
    ("npx jest --ci", True),
    (".venv/bin/pytest", True),
    ("cd . && pytest 2>&1 | tail -5", True),
    ("cd {root} && pytest", True),
    ("pytest -k 'a or b' | grep -v 'x|y'", True),
    ("npm test", True),
    ("npm run test -- --ci", True),
    ("make test V=1", True),
    # Near misses: a second command, or a script that calls the runner and may write as well.
    ("pytest && rm x", False),
    ("pytest | tee log.txt", False),
    ("pytest | tail -5 > log.txt", False),
    ("pytest | tail -5; rm x", False),
    ("pytest | tail -5 | sh", False),
    ("cd /elsewhere && pytest", False),
    ("cd .. && pytest", False),
    ("cd $HOME && pytest", False),
    ("cd . && rm x && pytest", False),
    ("make test clean", False),
    ("make build", False),
    ("npm run build", False),
    ("pytest $(rm x)", False),
    ("pytest\nrm x", False),
    ("python run_tests.py", False),
    ("./run_tests.sh", False),
    ("uv add pytest", False),
    ("sed -i s/1/2/ rates.py", False),
    ("sed -i s/1/2/ rates.py && pytest", False),
    ("python change.py", False),
    ("pytest > rates.py", False),
    ("echo pytest", False),
])
def test_a_test_run_that_writes_outside_the_scope_is_not_called_refused(setup_tool, command, ran):
    make, root, _ = setup_tool
    command = command.replace("{root}", str(root))
    (root / "rates.py").write_text("RATE = 1\n")
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": True, "tier": "USER-REPO",
           "allowed_product_paths": ["app.py"], "new_file_roots": []}
    tool, _ = make(lambda cwd: (cwd / "rates.py").write_text("RATE = 2\n"), row_override=row)
    reply = tool.execute({"command": command}, "call-1")
    assert (root / "rates.py").read_text() == "RATE = 1\n"
    line = "rates.py was changed by this command and put back; it is outside the edit scope."
    if ran:
        assert reply.observation.startswith(f"$ {command}\nexit 0"), reply.observation
        assert "REFUSED" not in reply.observation and reply.observation.splitlines().count(line) == 1
        assert "not allowed" not in reply.observation
    else:
        assert reply.observation.startswith("REFUSED OUTSIDE_EDIT_SCOPE:"), reply.observation
        assert line not in reply.observation


@pytest.mark.parametrize(("command", "kept"), [
    ("pytest -q", False), ("pytest && rm x", True), ("python run_tests.py", True), ("python seed.py", True)])
def test_a_test_run_without_an_edit_scope_keeps_only_what_can_be_delivered(setup_tool, command, kept):
    """The host does not deliver a database, so a test run may not leave its change behind."""
    make, root, _ = setup_tool
    (root / "db.sqlite3").write_bytes(b"\x00start")
    row = {"files": {"app.py": "VALUE = 1\n"}, "scoped_edits": False, "tier": "USER-REPO",
           "allowed_product_paths": ["app.py"], "new_file_roots": []}

    def write(cwd):
        (cwd / "db.sqlite3").write_bytes(b"\x00changed")
        (cwd / "app.py").write_text("VALUE = 2\n")

    tool, _ = make(write, row_override=row)
    reply = tool.execute({"command": command}, "call-1")
    assert (root / "db.sqlite3").read_bytes() == (b"\x00changed" if kept else b"\x00start")
    assert (root / "app.py").read_text() == "VALUE = 2\n"
    assert ("db.sqlite3 was changed by this command and put back; it is outside the edit scope."
            in reply.observation) is not kept
    assert "REFUSED" not in reply.observation


@pytest.mark.parametrize("command", ["npm test", "pytest"])
def test_a_test_run_that_writes_a_protected_test_puts_it_back_and_names_it(setup_tool, command):
    make, root, _ = setup_tool
    before = (root / "test_app.py").read_bytes()
    tool, _ = make(lambda cwd: (cwd / "test_app.py").write_text("def test_app(): pass\n"))
    reply = tool.execute({"command": command}, "call-1")
    assert (root / "test_app.py").read_bytes() == before
    assert reply.observation.startswith(f"$ {command}\nexit 0")
    assert reply.observation.splitlines().count(
        "test_app.py was changed by this command and put back; it is a protected test file.") == 1
    assert not reply.applied
