"""A printed project path is shown as ``.``. The refusal summary still tells a finished command from a failed one."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import kernel_shell_tool
import kernel_tool_tape
import pytest
from kernel_bolt import KernelBolt
from kernel_exec_session import CleanupReport, ExecResult
from kernel_step_ledger import StepLedger
from kernel_tool_settings import ToolSettings
from test_shell_observation_refusal import ClosedActions

FINISHED = ("pwd", 'echo "$PWD/module.py"', 'echo "in $PWD."')
FAILED = ("pwd; exit 3", 'echo "$PWD/module.py"; ls missing.py')


class LocalSession:
    """Runs the test's own fixed commands in the project folder."""

    def __init__(self, root):
        self.root = root

    def configure(self, cap):
        assert cap.network == "none"

    def run(self, argv, cap, *, cwd):
        assert cwd == self.root and cap.network == "none"
        assert argv[:2] == ["/bin/sh", "-c"] and argv[2] in (*FINISHED, *FAILED)
        done = subprocess.run(
            argv,
            cwd=cwd,
            timeout=5,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        )
        return ExecResult(
            done.returncode,
            False,
            done.stdout,
            False,
            len(done.stdout),
            0.01,
            CleanupReport(True, 0, (), "fixture command completed"),
        )


class PlacedActions(ClosedActions):
    """The same closed shell actions, with the project inside or outside the run folder."""

    def __init__(self, tmp_path, inside):
        self.run_dir = tmp_path / "run"
        self.workspace = (
            self.run_dir / "worker/repo" if inside else tmp_path / "project"
        )
        self.workspace.mkdir(parents=True)
        self.run_dir.mkdir(exist_ok=True)
        self.module = self.workspace / "module.py"
        self.module.write_text("VALUE = 1\n")
        kernel_shell_tool.configure(
            self.run_dir,
            ToolSettings(run_env=False, shell_network="none"),
            {},
            LocalSession(self.workspace),
        )
        self.shell = kernel_shell_tool.service()
        self.shell.bind(
            self.workspace,
            {"files": {"module.py": "VALUE = 1\n"}, "scoped_edits": True},
            set(),
        )
        kernel_tool_tape.configure_replay(self.run_dir, active=False)
        self.ledger = StepLedger(directory=self.run_dir)
        self.bolt = KernelBolt.__new__(KernelBolt)
        self.bolt.root = self.workspace
        self.bolt.run_id = "shell-path-refusal"
        self.bolt.product_edits = 0
        self.bolt.measurement = SimpleNamespace(
            completed_receipt=self.completed_receipt
        )
        self.bolt._receipts = []
        self.runtime = SimpleNamespace(
            owner=self.bolt,
            target=self.module,
            step_ledger=self.ledger,
            continuation=object(),
            binding=self.binding,
        )
        self.exchange = []


@pytest.fixture(params=[True, False], ids=["inside-run-folder", "outside-run-folder"])
def actions(request, tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_FRAME_CONTINUITY", "on")
    monkeypatch.setenv("STATEFRAME_SHELL_STATE", "off")
    monkeypatch.setattr(kernel_shell_tool, "_active", None)
    monkeypatch.setattr(kernel_tool_tape, "_active_tape", None)
    monkeypatch.setattr(kernel_tool_tape, "_replay_active", False)
    return PlacedActions(tmp_path, request.param)


def shown(actions, command):
    """Run one command. Its reply names the project folder as ``.`` and never by its real path."""
    closed, reply = actions.shell_call(command)
    output = reply.observation.split("\n", 2)[2]
    assert output.startswith(("./module.py", "in ./", "."))
    assert str(actions.workspace) not in reply.observation
    assert "<run>" not in reply.observation
    assert closed["result"] == "NO_OP"
    return reply


@pytest.mark.parametrize("command", FINISHED)
def test_finished_command_with_a_project_path_is_not_a_refusal(actions, command):
    assert shown(actions, command).exit_code == 0
    assert "prior_refusal=NO PRIOR REFUSAL RECORDED" in actions.render()


@pytest.mark.parametrize("command", FAILED)
def test_failed_command_with_a_project_path_stays_a_refusal(actions, command):
    assert shown(actions, command).exit_code != 0
    pin = actions.render()
    assert "prior_refusal=$ " in pin
    assert "NO PRIOR REFUSAL RECORDED" not in pin
