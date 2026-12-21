"""The direct str_replace atomic compatibility lane uses the same exact-start rule."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernel_coordinated_change_ledger import atomic_apply


class AtomicExactMatch(unittest.TestCase):
    def test_overlap_refuses_entire_ordered_batch_and_unique_context_applies(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                "os.environ", {"STATEFRAME_TOKENLAB_ATOMIC_MULTI_FILE_APPLY": "on"}):
            root = Path(directory)
            first = root / "first.txt"
            second = root / "second.txt"
            first.write_text("original\n")
            second.write_text("ababa\n")
            proposed = [{"path": "first.txt", "old": "original", "new": "changed"},
                        {"path": "second.txt", "old": "aba", "new": "X"}]
            result = atomic_apply(root, {"edits": proposed})
            self.assertEqual(result.status, "REJECTED")
            self.assertEqual(result.failures[0].code, "MATCH")
            self.assertIn("matches 2 places", result.failures[0].message)
            self.assertEqual(first.read_text(), "original\n")
            self.assertEqual(second.read_text(), "ababa\n")
            proposed[1] = {"path": "second.txt", "old": "aba\n", "new": "X\n"}
            accepted = atomic_apply(root, {"edits": proposed})
            self.assertEqual(accepted.status, "APPLIED")
            self.assertEqual(first.read_text(), "changed\n")
            self.assertEqual(second.read_text(), "abX\n")

    def test_overlap_introduced_by_previous_overlay_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                "os.environ", {"STATEFRAME_TOKENLAB_ATOMIC_MULTI_FILE_APPLY": "on"}):
            root = Path(directory)
            path = root / "notes.txt"
            path.write_text("abaca\n")
            result = atomic_apply(root, {"edits": [
                {"path": "notes.txt", "old": "abaca", "new": "ababa"},
                {"path": "notes.txt", "old": "aba", "new": "X"},
            ]})
            self.assertEqual(result.status, "REJECTED")
            self.assertIn("matches 2 places", result.failures[0].message)
            self.assertEqual(path.read_text(), "abaca\n")
            empty = root / "empty.txt"
            empty.write_bytes(b"")
            result = atomic_apply(root, {"edits": [{"path": "empty.txt", "old": "", "new": "X"}]})
            self.assertEqual(result.status, "REJECTED")
            self.assertEqual(empty.read_bytes(), b"")


if __name__ == "__main__":
    unittest.main()
