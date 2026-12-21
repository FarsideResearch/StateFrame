"""Local dispatcher, typed refusal and unchanged fallback controls."""

from __future__ import annotations

import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kernel_edit_handles import DeliveredSpan, SpanKind, mint_handles
from kernel_edit_refusal_codes import RefusalCode, classify_legacy_refusal
from kernel_edit_source_tool import EditProtocolRunState, execute_edit_source
from probes import react_repair as owner


class OverlapDispatch(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_edit_source_dispatch_refuses_then_honors_delivered_narrow_span(self):
        path = self.root / "dispatch.txt"
        source = "North\nNorth\nNorth\nEND\n"
        path.write_text(source)
        state = EditProtocolRunState()
        whole = DeliveredSpan.from_source("dispatch.txt", source, kind=SpanKind.SPAN)
        state.set_request(mint_handles(1, [whole]))
        handle = state.handle_map.records[0].handle
        edits = [{"handle": handle, "old_text": "North\nNorth\n", "new_text": "North\nSouth\n"}]
        first = execute_edit_source(self.root, {"edits": edits}, state=state, read_bytes=Path.read_bytes)
        self.assertEqual(first.status, "REJECTED")
        self.assertEqual(first.codes(), ("AMBIGUOUS_MATCH",))
        self.assertEqual(first.changed_paths, ())
        self.assertIsNone(first.generation_id)
        self.assertEqual(path.read_text(), source)
        replay = execute_edit_source(self.root, {"edits": edits}, state=state, read_bytes=Path.read_bytes)
        self.assertEqual(replay.status, "REPLAYED")
        self.assertEqual(replay.refusals, first.refusals)
        self.assertEqual(replay.changed_paths, ())
        self.assertEqual(path.read_text(), source)
        span = DeliveredSpan.from_source("dispatch.txt", source, start_line=2, end_line=3, kind=SpanKind.SPAN)
        state.set_request(mint_handles(2, [span]))
        edits[0]["handle"] = state.handle_map.records[0].handle
        result = execute_edit_source(self.root, {"edits": edits}, state=state, read_bytes=Path.read_bytes)
        self.assertEqual(result.status, "APPLIED")
        self.assertEqual(path.read_text(), "North\nNorth\nSouth\nEND\n")

    def test_protected_dispatch_refusal_precedes_any_ambiguous_match_read(self):
        path = self.root / "dispatch.txt"
        source = "North\nNorth\nNorth\n"
        path.write_text(source)
        state = EditProtocolRunState()
        whole = DeliveredSpan.from_source("dispatch.txt", source, kind=SpanKind.SPAN)
        state.set_request(mint_handles(3, [whole]))
        handle = state.handle_map.records[0].handle
        reader = Mock(side_effect=AssertionError("protected source must not be read"))
        output = execute_edit_source(
            self.root, {"edits": [{"handle": handle, "old_text": "North\nNorth\n", "new_text": "South\n"}]},
            state=state, read_bytes=reader, not_editable=lambda _: "protected path")
        self.assertEqual(output.codes(), ("NOT_EDITABLE",))
        reader.assert_not_called()
        self.assertEqual(path.read_text(), source)

    def test_normalized_fallback_for_exact_absence_and_marker_priority_are_unchanged(self):
        marker = "[... middle omitted ...]"
        with patch.dict("os.environ", {
            "STATEFRAME_EMPIRICAL_FIXES": "on", "STATEFRAME_BOUND_EDIT": "off",
            "STATEFRAME_TOKENLAB_NONPY_EDITS": "on", "STATEFRAME_EFFECT_BOUNDARY": "off",
        }):
            for name, source, old, new, expected in (
                ("sample.py", "def f():\n    return 1\n", "        return 1\n",
                 "        return 2\n", "def f():\n    return 2\n"),
                ("sample.txt", "    station north\n", "        station north\n",
                 "        station south\n", "    station south\n"),
            ):
                with self.subTest(name=name):
                    path = self.root / name
                    path.write_text(source)
                    refused = owner.str_replace_edit(path, marker, marker)
                    self.assertIn("marker is not file content", refused)
                    self.assertEqual(path.read_text(), source)
                    accepted = owner.str_replace_edit(path, old, new)
                    self.assertTrue(accepted.startswith("str_replace applied."), accepted)
                    if path.suffix == ".py":
                        self.assertIn("normalized leading-indent match", accepted)
                    self.assertEqual(path.read_text(), expected)
            duplicate = self.root / "duplicate.txt"
            duplicate.write_text("  station north\n  station north\n")
            result = owner.str_replace_edit(duplicate, "        station north\n", "        station south\n")
            self.assertIn("normalized old_str matches 2 places", result)
            self.assertEqual(duplicate.read_text(), "  station north\n  station north\n")

    def test_ordinary_overlap_refusal_still_classifies_as_ambiguous(self):
        path = self.root / "value.py"
        path.write_text('label = "ababa"\n')
        result = owner.str_replace_edit(path, "aba", "X")
        self.assertEqual(classify_legacy_refusal(result), RefusalCode.AMBIGUOUS_MATCH)

    def test_dense_nontrivial_periods_exact_count(self):
        from kernel_exact_match import count_exact_matches, first_two_starts

        for period, width, repeat in itertools.product(("a", "ab", "aba", "abcab", "éaé"), (3, 7, 11), (25, 40)):
            text = period * repeat
            key = (period * width)[:width * len(period) - 1]
            for source, needle in ((text, key), (text.encode(), key.encode())):
                start, end = 1, len(source) - 1
                expected = [i for i in range(start, end) if
                            i + len(needle) <= end and source.startswith(needle, i)]
                self.assertEqual(count_exact_matches(source, needle, start, end), len(expected))
                self.assertEqual(first_two_starts(source, needle, start, end), tuple((expected + [-1, -1])[:2]))


if __name__ == "__main__":
    unittest.main()
