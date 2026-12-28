"""Regression tests for rebinding the host-authored witness after a real check."""
from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import kernel_authored_witness as witness
import kernel_row_role as role


def _sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


class AuthoredWitnessRefreshTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = pathlib.Path(temporary.name)
        self.root = root / "candidate"
        self.parent_root = root / "parent"
        self.root.mkdir()
        self.parent_root.mkdir()

        self.test_path = "test_widget.py"
        self.test_source = (
            "import unittest\nfrom widget import new_entry\n"
            "class Exercise(unittest.TestCase):\n"
            "    def test_entry(self):\n"
            "        self.assertEqual(new_entry(), 7)\n"
            "if __name__ == '__main__': unittest.main()\n"
        )
        self.parent_source = "def new_entry(): return 3\n"
        for target in (self.root, self.parent_root):
            (target / self.test_path).write_text(self.test_source)
        (self.parent_root / "widget.py").write_text(self.parent_source)
        self.events = []
        self.runtime = SimpleNamespace(
            journal=SimpleNamespace(emit=lambda name, **fields: self.events.append((name, fields))),
            owner=SimpleNamespace(root=self.root, task_row={"id": "new-entry"}),
            _row_role_parent_binding={
                "product_revision": _sha(self.parent_source),
                "test_harness_revision": _sha(""),
                "environment_revision": "local",
                "product_files": {"widget.py": _sha(self.parent_source)},
                "harness_files": {},
            },
            binding=lambda: self.binding,
        )
        self.patch_source_window = patch.object(
            witness, "_is_test_path", side_effect=lambda path: path == self.test_path)
        self.patch_entry = patch.object(witness, "entry_names", return_value=("new_entry",))
        self.patch_role = patch.object(
            role, "runtime_role",
            side_effect=lambda _: role.classify(entry_status="NOT_FOUND", baseline_public="PASS"))
        self.replay = patch.object(witness, "replay_on_parent", side_effect=self._replay_parent)
        for patcher in (self.patch_source_window, self.patch_entry, self.patch_role, self.replay):
            self.addCleanup(patcher.stop)
            started = patcher.start()
            if patcher is self.replay:
                self.parent_replay = started
        self.write_candidate("def new_entry(): return 7\n")

    def write_candidate(self, source: str):
        (self.root / "widget.py").write_text(source)
        self.binding = {
            "product_revision": _sha(source),
            "test_harness_revision": _sha(self.test_source),
            "environment_revision": "local",
            "product_files": {"widget.py": _sha(source)},
            "harness_files": {self.test_path: _sha(self.test_source)},
            "binding_stable": True,
        }

    @staticmethod
    def _execute(root: pathlib.Path, command, environment):
        # Real independent consumer of the synthetic public fixture.
        return subprocess.run(
            [*command, str(root / "test_widget.py")], env=environment,
            cwd=root, text=True, capture_output=True, check=False, timeout=5)

    def _replay_parent(self, runtime, *, root, command, environment, test_path,
                       parent, current, test_selectors):
        self.assertIs(runtime, self.runtime)
        self.assertEqual(root, self.root)
        self.assertEqual(test_path, self.test_path)
        self.assertEqual(test_selectors, [self.test_path])
        result = self._execute(self.parent_root, command, environment)
        return {
            "outcome": "PASS" if result.returncode == 0 else "BEHAVIOR_FAIL",
            "exit_code": result.returncode,
            "tests": 1,
            "failure_phase": "ASSERTION",
            "output_tail": result.stdout + result.stderr,
        }

    def observe(self, execution, *, selectors=None, command=None, environment=None,
                binding=None, observation=None):
        command = [sys.executable, "-B"] if command is None else command
        environment = {} if environment is None else environment
        result = self._execute(self.root, command, environment)
        return witness.note_test_run(
            self.runtime, selectors=[self.test_path] if selectors is None else selectors,
            exit_code=result.returncode,
            binding={**(self.binding if binding is None else binding),
                     "host_execution_id": execution},
            observation=result.stdout + result.stderr if observation is None else observation,
            command=command, environment=environment)

    def test_unchanged_test_fresh_product_revision_recovers_current_receipt(self):
        first = self.observe("host-1")
        self.assertIsNotNone(first)
        self.assertFalse(role.certification_blocked(self.runtime))
        self.write_candidate("def new_entry():\n    return 7\n")
        self.assertTrue(role.certification_blocked(self.runtime))
        second = self.observe("host-2")
        self.assertIsNotNone(second)
        self.assertEqual(second["candidate_result"]["revision"], self.binding["product_revision"])
        self.assertEqual(second["candidate_result"]["host_execution_id"], "host-2")
        self.assertFalse(role.certification_blocked(self.runtime))
        self.assertIsNone(self.observe("host-3"))
        self.assertEqual(self.parent_replay.call_count, 2)

    def test_red_retires_and_fresh_green_same_authored_source_recovers(self):
        correct = "def new_entry(): return 7\n"
        receipt = self.observe("host-1")
        self.assertIsNotNone(receipt)
        self.write_candidate("def new_entry(): return 9\n")
        self.assertIsNone(self.observe("host-red"))
        self.assertTrue(role.certification_blocked(self.runtime))
        self.write_candidate(correct)
        self.assertIsNotNone(self.observe("host-green"))
        self.assertFalse(role.certification_blocked(self.runtime))
        self.assertEqual(self.runtime._row_role_authored_receipts[receipt["receipt_id"]]
                         ["candidate_result"]["host_execution_id"], "host-green")
        self.assertEqual(self.parent_replay.call_count, 1)
        event = self.events[-1]
        self.assertEqual(event[0], "authored_witness_recorded")
        self.assertEqual(event[1]["parent_outcome"]["outcome"], "BEHAVIOR_FAIL")
        self.assertNotIn("raw_outcome", event[1]["parent_outcome"])

    def set_parent_source(self, source: str):
        (self.parent_root / "widget.py").write_text(source)
        parent = self.runtime._row_role_parent_binding
        parent["product_revision"] = _sha(source)
        parent["product_files"] = {"widget.py": _sha(source)}

    def test_identical_rejected_parent_is_not_replayed(self):
        self.set_parent_source("def new_entry(): return 7\n")
        self.assertIsNone(self.observe("host-1"))
        self.assertIsNone(self.observe("host-2"))
        self.assertTrue(role.certification_blocked(self.runtime))
        self.assertEqual(self.parent_replay.call_count, 1)

    def test_unstable_candidate_does_not_consume_later_actual_green(self):
        unstable = {**self.binding, "binding_stable": False}
        self.assertIsNone(self.observe("host-unstable", binding=unstable))
        self.assertTrue(role.certification_blocked(self.runtime))
        self.assertEqual(self.parent_replay.call_count, 0)
        self.assertIsNotNone(self.observe("host-stable"))
        self.assertFalse(role.certification_blocked(self.runtime))
        self.assertEqual(self.parent_replay.call_count, 1)

    def test_changed_registered_command_and_environment_not_reused(self):
        first = self.observe("host-1", command=[sys.executable, "-B"], environment={"PYTHONHASHSEED": "1"})
        self.assertIsNotNone(first)
        changed = self.observe("host-2", command=[sys.executable, "-B", "-W", "ignore"],
                               environment={"PYTHONHASHSEED": "1"})
        self.assertIsNotNone(changed)
        self.assertIsNotNone(self.observe("host-3", command=[sys.executable, "-B", "-W", "ignore"],
                                        environment={"PYTHONHASHSEED": "2"}))
        self.assertIsNone(self.observe("host-4", command=[sys.executable, "-B", "-W", "ignore"],
                                      environment={"PYTHONHASHSEED": "2", "IGNORED": "changed"}))
        self.assertEqual(self.parent_replay.call_count, 3)

    def test_new_environment_requires_independent_parent_discrimination(self):
        self.set_parent_source("import os\ndef new_entry(): return 7 if os.getenv('PYTHONHASHSEED') == '1' else 3\n")
        first = self.observe("host-1", environment={"PYTHONHASHSEED": "2"})
        self.assertIsNotNone(first)
        self.assertFalse(role.certification_blocked(self.runtime))
        self.assertIsNone(self.observe("host-parent-agrees", environment={"PYTHONHASHSEED": "1"}))
        self.assertTrue(role.certification_blocked(self.runtime))
        self.assertIsNone(self.observe("host-repeat", environment={"PYTHONHASHSEED": "1"}))
        self.assertEqual(self.parent_replay.call_count, 2)
        self.assertIsNotNone(self.observe("host-restored-config", environment={"PYTHONHASHSEED": "2"}))
        self.assertFalse(role.certification_blocked(self.runtime))
        self.assertEqual(self.parent_replay.call_count, 2)

    def test_unidentified_run_cannot_certify_or_consume_the_next_run(self):
        self.assertIsNone(self.observe("  "))
        self.assertTrue(role.certification_blocked(self.runtime))
        self.assertEqual(self.parent_replay.call_count, 0)
        self.assertIsNotNone(self.observe("host-identified"))
        self.assertIsNone(self.observe(None))
        self.assertFalse(role.certification_blocked(self.runtime))
        self.assertEqual(self.parent_replay.call_count, 1)

    def test_unmatched_source_hash_and_unrelated_target_do_not_consume_replay(self):
        self.assertIsNone(self.observe("unrelated", selectors=["widget.py"]))
        mismatch = {**self.binding, "harness_files": {self.test_path: _sha("old source")}}
        self.assertIsNone(self.observe("stale-source", binding=mismatch))
        self.assertTrue(role.certification_blocked(self.runtime))
        self.assertEqual(self.parent_replay.call_count, 0)
        self.assertIsNotNone(self.observe("host-current-source"))
        self.assertEqual(self.parent_replay.call_count, 1)

    def test_transient_incomplete_parent_replay_never_certifies(self):
        self.parent_replay.side_effect = [
            {"outcome": "TIMEOUT", "exit_code": 124, "execution_stop": {"cause": "TIMEOUT"}},
            {"outcome": "BEHAVIOR_FAIL", "exit_code": 1, "tests": 1, "failure_phase": "ASSERTION"},
        ]
        self.assertIsNone(self.observe("host-1"))
        self.assertTrue(role.certification_blocked(self.runtime))
        self.assertIsNotNone(self.observe("host-2"))
        self.assertFalse(role.certification_blocked(self.runtime))
        self.assertIsNone(self.observe("host-3"))
        self.assertEqual(self.parent_replay.call_count, 2)

    def test_filter_and_missing_execution_do_not_gain_receipt(self):
        self.assertIsNone(self.observe("filtered", selectors=[self.test_path + "::filtered[-k=entry]"]))
        self.assertIsNone(self.observe("missing-observation", observation="no check result"))
        self.assertTrue(role.certification_blocked(self.runtime))
        self.assertEqual(self.parent_replay.call_count, 0)


if __name__ == "__main__":
    unittest.main()
