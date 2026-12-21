"""The shell tape's numeric status and host observation must agree."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kernel_agent_tools
import kernel_tool_tape
from kernel_custom_tools import CustomToolSet
from kernel_exec_session import CleanupReport, ExecResult
from kernel_execution_reply_budget import (
    _parts,
    freeze_shell_deliveries,
    record_delivery,
)
from kernel_shell_tool import ShellTool
from kernel_tool_settings import ToolSettings

CALL = "call_1"
COMMAND = "python3 export.py"


class Actor:
    def __init__(self, code, timed_out=False):
        self.code = code
        self.timed_out = timed_out

    def configure(self, _cap):
        pass

    def run(self, _argv, _cap, *, cwd):
        (cwd / "observed.txt").write_text("result\n")
        data = b"ordinary process progress\n" * 500
        return ExecResult(self.code, self.timed_out, data, False, len(data), .01,
                          CleanupReport(True, 0, (), "ok"))


class ShellStatusProvenance(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        patch.object(kernel_tool_tape, "_active_tape", None).start()
        patch.object(kernel_tool_tape, "_replay_active", False).start()
        patch.object(kernel_agent_tools, "_active", None).start()
        self.addCleanup(patch.stopall)
        self.sequence = 0

    def emit(self, code=0, *, command=COMMAND, timed_out=False):
        self.sequence += 1
        self.run_dir = self.root / str(self.sequence)
        self.run_dir.mkdir()
        workspace = self.run_dir / "workspace"
        workspace.mkdir()
        (workspace / "export.py").write_text("# local actor\n")
        shell = ShellTool(self.run_dir, ToolSettings(run_env=False, shell_network="none"), {},
                          Actor(code, timed_out))
        shell.bind(workspace, {"files": {"export.py": "# local actor\n"}, "scoped_edits": False,
                               "allowed_product_paths": ["export.py", "observed.txt"]}, set())
        kernel_agent_tools.configure(shell, CustomToolSet((), "empty"), defer_schema_budget=True)
        kernel_tool_tape.configure_replay(self.run_dir, active=False)
        reply = shell.execute({"command": command}, CALL)
        record = kernel_tool_tape.tape_for_run().lookup(CALL)
        self.assertIsNotNone(record, reply.observation)
        self.assertTrue(record.completed)
        self.assertEqual(record.exit_code, code)
        self.assertEqual(record.observation, reply.observation)
        self.head, self.output, self.tail, self.omitted = _parts(
            record.observation, "shell", self.run_dir, CALL)
        self.assertTrue(self.tail)
        self.messages = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": CALL, "type": "function",
              "function": {"name": "shell", "arguments": json.dumps({"command": command})}}]},
            {"role": "tool", "tool_call_id": CALL, "content": record.observation},
        ]

    def changed_tape(self, exit_code, *, head=None):
        path = self.run_dir / "tool-tape.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        done = next(row for row in rows if row["kind"] == "complete")
        done["exit_code"] = exit_code
        if head is not None:
            self.messages[-1]["content"] = done["observation"] = record_delivery(
                self.run_dir, head, self.output.decode(), self.tail,
                omitted_bytes=self.omitted, call_id=CALL)
        path.rename(path.with_suffix(".original"))
        with path.open("x") as stream:
            stream.write("".join(json.dumps(row) + "\n" for row in rows))
        kernel_tool_tape.configure_replay(self.run_dir, active=False)

    def test_actual_zero_nonzero_and_two_digit_exit_status_are_authoritative(self):
        for code in (0, 7, 10):
            with self.subTest(code=code):
                self.emit(code)
                self.assertEqual(len(freeze_shell_deliveries(self.messages)), 1)

    def test_actual_quoted_multiline_and_truncated_command_prefixes(self):
        for command in ("python3 -c 'print(\"quoted\")'",
                        "python3 -c 'print(\"first\")\nprint(\"second\")'",
                        "python3 export.py " + "a" * 240):
            with self.subTest(command=command[:80]):
                self.emit(command=command)
                self.assertTrue(self.head.startswith(f"$ {command[:200]}\nexit 0 | "))
                self.assertEqual(len(freeze_shell_deliveries(self.messages)), 1)

    def test_contradictory_tape_numeric_status_is_never_authoritative(self):
        self.emit()
        self.assertEqual(len(freeze_shell_deliveries(self.messages)), 1)
        self.changed_tape(7)
        self.assertEqual(freeze_shell_deliveries(self.messages), ())

    def test_lookalike_and_wrong_command_headers_are_never_authoritative(self):
        for changed in ("leading_zero", "two_digit", "wrong_command", "refused", "missing_status"):
            with self.subTest(changed=changed):
                self.emit()
                if changed == "leading_zero":
                    head = self.head.replace("exit 0 |", "exit 01 |")
                    code = 1
                elif changed == "two_digit":
                    head = self.head.replace("exit 0 |", "exit 10 |")
                    code = 0
                elif changed == "wrong_command":
                    head = self.head.replace(COMMAND, "python3 other.py")
                    code = 0
                elif changed == "refused":
                    head = "REFUSED ambiguous fixture\n" + self.head
                    code = 0
                else:
                    head = self.head.splitlines()[0] + "\nunknown status\n"
                    code = 0
                self.changed_tape(code, head=head)
                self.assertEqual(freeze_shell_deliveries(self.messages), ())

    def test_actual_timeout_has_no_numeric_header_authority(self):
        self.emit(124, timed_out=True)
        self.assertIn("exit timeout |", self.head)
        self.assertEqual(freeze_shell_deliveries(self.messages), ())


if __name__ == "__main__":
    unittest.main()
