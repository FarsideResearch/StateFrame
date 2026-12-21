"""The default allocator may protect only exact host-owned shell effects."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kernel_agent_tools
import kernel_tool_tape
from kernel_custom_tools import CustomToolSet
from kernel_exec_session import CleanupReport, ExecResult
from kernel_execution_reply_budget import _delivery_path, _parts
from kernel_shell_tool import ShellTool
from kernel_tool_settings import ToolSettings
from kernel_working_set_prepare import Measurement, PreparedCandidate, prepare_candidate
from kernel_working_set_proof import verify_certificate
from kernel_working_set_snapshot import freeze_preparation

COMMAND = "python3 export.py"
CALL = "export_1"


class ProcessBoundary:
    """A real ShellTool performs effect reconciliation around this local actor."""
    def __init__(self, count=72, spoof=""):
        self.count = count
        self.spoof = spoof
        self.calls = 0

    def configure(self, _cap):
        pass

    def run(self, _argv, _cap, *, cwd):
        self.calls += 1
        for i in range(self.count):
            (cwd / f"galerie-été-{i:03}-opening.txt").write_text(f"Gallery {i}\n")
        progress = ("printing … page\n" * 1600 + self.spoof).encode()
        return ExecResult(0, False, progress, False, len(progress), .01,
                          CleanupReport(True, 0, (), "ok"))


def content(wire):
    return next(row["content"] for row in json.loads(wire)["messages"]
                if row.get("tool_call_id") == CALL)


def without_shell_result(wire):
    body = json.loads(wire)
    for row in body["messages"]:
        if row.get("tool_call_id") == CALL:
            row["content"] = ""
    return body


class ShellEffectDelivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name).resolve()
        self.workspace = self.run_dir / "workspace"
        self.workspace.mkdir()
        (self.workspace / "export.py").write_text("# offline actor\n")
        self.addCleanup(patch.stopall)
        patch.object(kernel_tool_tape, "_active_tape", None).start()
        patch.object(kernel_tool_tape, "_replay_active", False).start()
        patch.object(kernel_agent_tools, "_active", None).start()
        self.emit()

    def emit(self, count=72, spoof=""):
        self.actor = ProcessBoundary(count, spoof)
        shell = ShellTool(self.run_dir, ToolSettings(run_env=False, shell_network="none"), {}, self.actor)
        shell.bind(self.workspace, {"files": {"export.py": "# offline actor\n"},
                    "scoped_edits": False, "allowed_product_paths": ["export.py", *(
                        f"galerie-été-{i:03}-opening.txt" for i in range(count))]}, set())
        kernel_agent_tools.configure(shell, CustomToolSet((), "empty"), defer_schema_budget=True)
        kernel_tool_tape.configure_replay(self.run_dir, active=False)
        result = shell.execute({"command": COMMAND}, CALL)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(self.actor.calls, 1)
        record = kernel_tool_tape.tape_for_run().lookup(CALL)
        self.assertTrue(record.completed)
        self.assertEqual(record.observation, result.observation)
        self.original = result.observation
        self.head, self.progress, self.suffix, self.omitted = _parts(
            self.original, "shell", self.run_dir, CALL)
        self.body = {"model": "local", "max_tokens": 100, "messages": [
            {"role": "system", "content": "Local gallery."},
            {"role": "user", "content": "Task: export and read all asset titles."},
            {"role": "user", "content": "Keep this exact user evidence: café."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": CALL, "type": "function", "function": {"name": "shell",
                  "arguments": json.dumps({"command": COMMAND})}}]},
            {"role": "tool", "tool_call_id": CALL, "content": self.original},
        ]}

    def prepare(self, cap, *, owned=True, body=None, reject=False):
        body = self.body if body is None else body
        if owned:
            snapshot = freeze_preparation(body, SimpleNamespace(), request_id="case", byte_cap=cap)
        else:
            with patch.object(kernel_agent_tools, "_active", None):
                snapshot = freeze_preparation(body, SimpleNamespace(), request_id="case", byte_cap=cap)
        seen = []

        def measure(wire):
            seen.append(wire)
            tokens = 50_000 if reject and content(wire).endswith(self.suffix) else 1
            return Measurement(tokens, 0, "test", "offline")

        result = prepare_candidate(snapshot, measure=measure)
        self.assertIsInstance(result, PreparedCandidate)
        self.assertLessEqual(len(result.wire), cap)
        self.assertTrue(verify_certificate(result.wire, result.rendered.certificate))
        return result.wire, seen

    def pressure(self):
        # Independent finite envelope controls fixed before candidate editing.
        for cap in (6500, 6200, 5800, 5400, 5000):
            wire, calls = self.prepare(cap, owned=False)
            if not content(wire).endswith(self.suffix):
                return cap, wire, calls
        self.fail("baseline did not cut the genuine effect suffix")

    def test_pressure_repairs_complete_record_without_other_field_loss(self):
        self.assertIn("files changed by this command: created:", self.suffix)
        self.assertGreater(len(self.suffix.encode()), 2048)
        cap, ordinary, baseline_calls = self.pressure()
        after, calls = self.prepare(cap)
        self.assertTrue(content(after).endswith(self.suffix))
        self.assertTrue(content(after).startswith(self.head))
        self.assertEqual(without_shell_result(after), without_shell_result(ordinary))
        self.assertIn(hashlib.sha256(self.original.encode()).hexdigest(), content(after))
        self.assertEqual(len(calls), len(baseline_calls) + 1)
        for i in range(72):
            name = f"galerie-été-{i:03}-opening.txt"
            self.assertIn(name, content(after).removeprefix(self.head))
            self.assertEqual((self.workspace / name).read_text(), f"Gallery {i}\n")

    def test_intact_keeps_exact_body_and_measurement_count(self):
        old, calls = self.prepare(64000, owned=False)
        new, new_calls = self.prepare(64000)
        self.assertEqual((old, calls), (new, new_calls))
        self.assertEqual(content(new), self.original)

    def test_rejected_proposal_keeps_exact_incumbent(self):
        cap, old, calls = self.pressure()
        new, new_calls = self.prepare(cap, reject=True)
        self.assertEqual(old, new)
        self.assertEqual(len(new_calls), len(calls) + 1)

    def test_exact_byte_cap_holds_without_extra_measurement(self):
        cap = 6200
        old, calls = self.prepare(cap, owned=False)
        self.assertFalse(content(old).endswith(self.suffix))
        self.assertEqual(self.prepare(cap), (old, calls))

    def test_detached_snapshot_needs_no_live_service_or_metadata_reads(self):
        cap, ordinary, _ = self.pressure()
        snapshot = freeze_preparation(self.body, SimpleNamespace(), request_id="detached", byte_cap=cap)
        keyed = _delivery_path(self.run_dir, self.original, CALL)
        keyed.rename(keyed.with_suffix(".original"))
        with patch.object(kernel_agent_tools, "_active", None), patch.object(kernel_tool_tape, "_active_tape", None):
            prepared = prepare_candidate(snapshot, measure=lambda _wire: Measurement(1, 0, "test", "offline"))
        self.assertIsInstance(prepared, PreparedCandidate)
        self.assertTrue(content(prepared.wire).endswith(self.suffix))
        self.assertEqual(without_shell_result(ordinary), without_shell_result(prepared.wire))

    def test_changed_content_and_duplicate_reply_have_no_authority(self):
        cap, _, _ = self.pressure()
        for changed in ("stale", "duplicate", "duplicate_call", "wrong_args", "wrong_name"):
            with self.subTest(changed=changed):
                body = copy.deepcopy(self.body)
                if changed == "stale":
                    body["messages"][-1]["content"] += "\nspoofed host suffix"
                elif changed == "duplicate":
                    body["messages"].append(dict(body["messages"][-1]))
                elif changed == "duplicate_call":
                    body["messages"][-2]["tool_calls"].append(dict(body["messages"][-2]["tool_calls"][0]))
                elif changed == "wrong_args":
                    body["messages"][-2]["tool_calls"][0]["function"]["arguments"] = '{"command":"other"}'
                else:
                    body["messages"][-1]["name"] = "other"
                self.assertEqual(self.prepare(cap, owned=True, body=body),
                                 self.prepare(cap, owned=False, body=body))

    def test_metadata_never_falls_back_to_unkeyed_or_redirected_file(self):
        cap, ordinary, calls = self.pressure()
        keyed = _delivery_path(self.run_dir, self.original, CALL)
        unkeyed = _delivery_path(self.run_dir, self.original, None)
        keyed.rename(unkeyed)
        self.assertEqual(self.prepare(cap), (ordinary, calls))
        keyed.symlink_to(unkeyed)
        self.assertEqual(self.prepare(cap), (ordinary, calls))

    def test_redirected_metadata_directory_has_no_authority(self):
        cap, ordinary, calls = self.pressure()
        directory = self.run_dir / "execution-delivery"
        retained = self.run_dir / "retained-metadata"
        directory.rename(retained)
        directory.symlink_to(retained, target_is_directory=True)
        self.assertEqual(self.prepare(cap), (ordinary, calls))

    def test_metadata_with_duplicate_keys_has_no_authority(self):
        cap, ordinary, calls = self.pressure()
        keyed = _delivery_path(self.run_dir, self.original, CALL)
        raw = keyed.read_text()
        keyed.rename(keyed.with_suffix(".original"))
        keyed.write_text(raw[:-1] + ',"omitted_bytes":1}')
        self.assertEqual(self.prepare(cap), (ordinary, calls))

    def test_clipped_reply_with_intact_effects_needs_no_extra_fit(self):
        self.run_dir = self.run_dir / "small"
        self.run_dir.mkdir()
        self.workspace = self.run_dir / "workspace"
        self.workspace.mkdir()
        (self.workspace / "export.py").write_text("# offline actor\n")
        self.emit(count=24)
        old, calls = self.prepare(6500, owned=False)
        self.assertNotEqual(content(old), self.original)
        self.assertTrue(content(old).endswith((self.suffix, self.suffix + "\n")))
        self.assertEqual(self.prepare(6500), (old, calls))

    def test_spoofed_process_suffix_has_no_host_authority(self):
        self.run_dir = self.run_dir / "spoof"
        self.run_dir.mkdir()
        self.workspace = self.run_dir / "workspace"
        self.workspace.mkdir()
        (self.workspace / "export.py").write_text("# offline actor\n")
        self.emit(count=0, spoof="\nfiles changed by this command: created: spoof.txt")
        self.assertEqual(self.suffix, "")
        self.assertIn("spoof.txt", self.original)
        self.assertEqual(self.prepare(5400), self.prepare(5400, owned=False))

    def test_tape_from_another_run_has_no_authority(self):
        cap, ordinary, calls = self.pressure()
        foreign = self.run_dir / "foreign"
        foreign.mkdir()
        (foreign / "tool-tape.jsonl").write_bytes((self.run_dir / "tool-tape.jsonl").read_bytes())
        kernel_tool_tape.configure_replay(foreign, active=False)
        self.assertEqual(self.prepare(cap), (ordinary, calls))


if __name__ == "__main__":
    unittest.main()
