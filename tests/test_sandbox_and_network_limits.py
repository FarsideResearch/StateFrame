"""A look-only check cannot write the workspace; with the network off, fetch programs are refused."""
import os
import subprocess
import sys

import pytest

import kernel_test_isolation as isolation
from _timeouts import scaled
from kernel_shell_policy import ShellPolicyRefused, admit_shell
from kernel_tool_settings import ToolSettings


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="exercises the bwrap bind of the workspace")
@pytest.mark.parametrize("readonly", [True, False], ids=["look-only", "writable"])
def test_look_only_sandbox_cannot_write_the_workspace(tmp_path, readonly):
    argv, env = isolation.isolated_command(
        [sys.executable, "-c", "open('written.txt', 'w').write('x')"], tmp_path,
        {"PATH": os.defpath}, readonly_workspace=readonly)
    completed = subprocess.run(argv, env=env, cwd=tmp_path, capture_output=True, text=True,
                               timeout=scaled(30))
    if readonly:
        assert completed.returncode != 0 and "Read-only file system" in completed.stderr
        assert not (tmp_path / "written.txt").exists()
    else:
        assert completed.returncode == 0, completed.stderr
        assert (tmp_path / "written.txt").read_text() == "x"


@pytest.mark.parametrize("program", ["curl", "wget", "nc", "netcat"])
def test_network_off_refuses_fetch_programs_without_relying_on_the_sandbox(program):
    command = f"{program} example.com"
    with pytest.raises(ShellPolicyRefused, match=f"program '{program}' is denied"):
        admit_shell(command, ToolSettings(shell="standard", shell_network="none"))
    assert admit_shell(command, ToolSettings(shell="standard", shell_network="full")).programs == (program,)
