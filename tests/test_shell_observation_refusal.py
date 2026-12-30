"""A finished shell diagnostic must not become the prior refusal."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import kernel_shell_tool
import kernel_tool_tape
import pytest
from kernel_bolt import KernelBolt
from kernel_completion_owner import _wire_evidence_pin
from kernel_exec_session import CleanupReport, ExecResult
from kernel_measurement import _serialize_final_request_body
from kernel_refusal_compact import append_evidence_pin, ensure_final_evidence_pin
from kernel_step_ledger import SlimLedgerRecords, StepLedger
from kernel_tool_settings import ToolSettings
from probes.react_repair import str_replace_edit

READ = "cat module.py"
MARKER = "cat report.txt"
FAILED = "grep missing module.py"
WRITE = "printf 'VALUE = 2\\n' > module.py"
CLIPPED = "cat long.txt"
TOOLS = [
    {"type": "function", "function": {"name": name}}
    for name in ("shell", "read", "str_replace")
]


class LocalSession:
    def __init__(self, root):
        self.root = root

    def configure(self, cap):
        assert cap.network == "none"

    def run(self, argv, cap, *, cwd):
        assert cwd == self.root and cap.network == "none"
        assert len(argv) == 3 and argv[:2] == ["/bin/sh", "-c"]
        assert argv[2] in {READ, MARKER, FAILED, WRITE, CLIPPED}
        result = subprocess.run(
            argv,
            cwd=cwd,
            timeout=5,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        )
        output = result.stdout
        return ExecResult(
            result.returncode,
            False,
            output,
            False,
            len(output),
            0.01,
            CleanupReport(True, 0, (), "fixture command completed"),
        )


class ClosedActions:
    def __init__(self, tmp_path):
        self.workspace = tmp_path / "workspace"
        self.workspace.mkdir()
        self.run_dir = tmp_path / "run"
        self.run_dir.mkdir()
        self.module = self.workspace / "module.py"
        self.module.write_text("VALUE = 1\n")
        (self.workspace / "long.txt").write_text("ordinary tool output\n" * 350)
        (self.workspace / "report.txt").write_text("REJECTED: process text only\n")
        settings = ToolSettings(run_env=False, shell_network="none")
        kernel_shell_tool.configure(
            self.run_dir, settings, {}, LocalSession(self.workspace)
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
        self.bolt.run_id = "shell-refusal"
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

    def binding(self):
        revision = "sha256:" + hashlib.sha256(self.module.read_bytes()).hexdigest()
        return {
            "product_revision": revision,
            "product_files": {"module.py": revision},
            "harness_files": {},
        }

    def completed_receipt(self, receipt, _material):
        self.ledger.receipt(receipt)

    def start(self, tool, arguments):
        step = len(self.ledger.records)
        call_id = f"call-{step + 1}"
        self.bolt.current_step = step
        self.bolt.current_request_id = f"request-{step + 1}"
        self.ledger.start(tool, arguments, step, self.binding(), tool_call_id=call_id)
        self.exchange = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": call_id,
                        "function": {"name": tool, "arguments": json.dumps(arguments)},
                    }
                ],
            }
        ]
        return call_id

    def settle(self, call_id, observation):
        self.exchange.append(
            {"role": "tool", "tool_call_id": call_id, "content": observation}
        )
        self.ledger.close(self.exchange, self.binding())
        assert isinstance(self.ledger.records, SlimLedgerRecords)
        return self.ledger.records[-1]

    def shell_call(self, command):
        arguments = {"command": command}
        call_id = self.start("shell", arguments)
        reply = self.shell.execute(arguments, call_id)
        assert reply.exit_code is not None and not reply.fatal
        kernel_shell_tool.publish_effects(reply, self.runtime, self.bolt, set())
        return self.settle(call_id, reply.observation), reply

    def reject_edit(self):
        arguments = {
            "path": "module.py",
            "old_str": "VALUE = 8",
            "new_str": "VALUE = 2",
        }
        call_id = self.start("str_replace", arguments)
        result = str_replace_edit(
            self.module, arguments["old_str"], arguments["new_str"], root=self.workspace
        )
        assert "old_str not found" in result
        self.bolt.receipt(
            "edit",
            "str_replace",
            str(arguments),
            "REJECTED",
            result,
            target_path="module.py",
        )
        return self.settle(call_id, result)

    def render(self):
        request = f"request-{len(self.ledger.records) + 1}"
        initial = [
            {"role": "user", "content": "Task: Set the module's value."},
            *self.exchange,
        ]
        frame = self.ledger.public(
            current_binding=self.binding(), workspace_root=self.workspace
        )
        messages, pin = append_evidence_pin(
            self.runtime, initial, TOOLS, frame=frame, request_id=request
        )
        messages, _ = ensure_final_evidence_pin(
            self.runtime, messages, tools=TOOLS, request_id=request
        )
        body = json.loads(
            _serialize_final_request_body(
                {"messages": messages, "tools": TOOLS}, self.runtime, request
            )
        )
        assert _wire_evidence_pin(body["messages"]) == (pin, 1)
        assert body["tools"] == TOOLS
        assert body["messages"][-1] == self.exchange[-1]
        return pin


@pytest.fixture
def actions(tmp_path, monkeypatch):
    if not Path("/bin/sh").is_file():
        pytest.skip("the native shell host requires /bin/sh")
    monkeypatch.setenv("STATEFRAME_FRAME_CONTINUITY", "on")
    monkeypatch.setenv("STATEFRAME_SHELL_STATE", "off")
    monkeypatch.setattr(kernel_shell_tool, "_active", None)
    monkeypatch.setattr(kernel_tool_tape, "_active_tape", None)
    monkeypatch.setattr(kernel_tool_tape, "_replay_active", False)
    return ClosedActions(tmp_path)


@pytest.mark.parametrize("command", [READ, MARKER])
def test_successful_shell_result_is_not_a_prior_refusal(actions, command):
    closed, reply = actions.shell_call(command)
    assert (closed["result"], reply.exit_code) == ("NO_OP", 0)
    frame = actions.ledger.public(workspace_root=actions.workspace)
    assert frame["recent_negative_actions"] == []
    assert frame["last_action"]["result"] == "NO_OP"
    assert "prior_refusal=NO PRIOR REFUSAL RECORDED" in actions.render()


def test_successful_shell_keeps_the_actual_edit_refusal(actions):
    assert actions.reject_edit()["result"] == "REJECTED"
    actions.shell_call(READ)
    pin = actions.render()
    assert "old_str not found" in pin
    assert 'rejected_arguments={"path":"module.py"}' in pin


@pytest.mark.parametrize(
    "command,result,code,prior",
    [
        (FAILED, "NO_OP", 1, "prior_refusal=$ grep"),
        (WRITE, "APPLIED", 0, "prior_refusal=NO PRIOR REFUSAL RECORDED"),
        (CLIPPED, "NO_OP", 0, "prior_refusal=$ cat long.txt"),
    ],
)
def test_real_and_unsupported_outcomes_keep_existing_evidence(
    actions, command, result, code, prior
):
    closed, reply = actions.shell_call(command)
    assert (closed["result"], reply.exit_code) == (result, code)
    if command == WRITE:
        assert actions.module.read_text() == "VALUE = 2\n"
    if command == CLIPPED:
        assert closed["observation_omitted_chars"] > 0
    assert prior in actions.render()


def test_unbound_or_alternate_tape_cannot_suppress_a_refusal(
    actions, tmp_path, monkeypatch
):
    actions.shell_call(READ)
    with monkeypatch.context() as isolated:
        isolated.setattr(kernel_tool_tape, "_active_tape", None)
        assert "prior_refusal=$ cat module.py" in actions.render()
    alternative = tmp_path / "alternate"
    alternative.mkdir()
    shutil.copyfile(
        actions.run_dir / "tool-tape.jsonl", alternative / "tool-tape.jsonl"
    )
    kernel_tool_tape.configure_replay(alternative, active=True)
    assert "prior_refusal=$ cat module.py" in actions.render()


def test_reloaded_tape_uses_only_in_memory_lookups(actions, monkeypatch):
    for _ in range(4):
        actions.shell_call(READ)
    kernel_tool_tape.configure_replay(actions.run_dir, active=True)
    tape = kernel_tool_tape.tape_for_run()
    lookup = tape.lookup
    calls = []

    def observe(call_id):
        calls.append(call_id)
        return lookup(call_id)

    monkeypatch.setattr(tape, "lookup", observe)
    original = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path != tape.path, "request presentation reopened the tape"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    for _ in range(2):
        assert "prior_refusal=NO PRIOR REFUSAL RECORDED" in actions.render()
    assert calls == [f"call-{step}" for step in range(1, 5)] * 4
