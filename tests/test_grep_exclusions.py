"""Excluded content is evidence about a search, not evidence of absence."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kernel_navigation_pages as pages
import kernel_repeated_zero as repeated

QUERY = {"mode": "literal", "pattern": "room=", "path": "venue.ini"}
CLEAN_NOTICE = (
    '[REPEATED ZERO] grep {"mode": "literal", "path": "venue.ini", "pattern": "room="} '
    "returned 0 results twice at this revision (identical call, identical result).\n"
    "It is absent from the searched scope; repeating the call cannot change the answer.\n"
    "Next routes: use a different bounded public lookup with the current scope/cursor, "
    "read the relevant source owner, or run the named check. This identical call is "
    "refused until the workspace changes."
)


class SearchCoverage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        settings = patch.dict(
            os.environ,
            {
                "STATEFRAME_WORKSPACE_OBJECTS": "off",
                "STATEFRAME_OWNER_COORDS": "off",
                "STATEFRAME_REPEATED_ZERO": "on",
                "STATEFRAME_EXISTENCE_ORACLE": "off",
            },
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.runtime = SimpleNamespace(binding={"product_revision": "current"})

    def write(self, name, data):
        with (self.root / name).open("xb") as stream:
            stream.write(data)

    def search(self, scope=None, *, pattern="room=", mode="literal", **options):
        return pages.search_repository(self.root, pattern, scope, mode=mode, **options)

    def test_clean_miss_and_hit_keep_exact_text(self):
        self.write("venue.ini", b"[show]\nroom=elm\n")
        self.write("other.bin", b"\0")
        hit = self.search("venue.ini")
        self.assertEqual(
            hit.text,
            "[search page] shown=1 total=1 offset=0 complete=true scan_complete=true\n"
            "0 more; complete=true\nvenue.ini:2:room=elm",
        )
        miss = self.search(file_glob="*.ini", pattern="missing")
        self.assertEqual(
            miss.text,
            "[search page] shown=0 total=0 offset=0 complete=true scan_complete=true\n"
            "0 more; complete=true\nNo hits for literal search: pattern='missing' scope='.' file_glob='*.ini'.",
        )
        self.assertEqual(miss.metadata["non_text_files"], 0)

    def test_invalid_and_binary_both_exclude_the_whole_file(self):
        self.write("venue.ini", b"# caf\xe9\nroom=elm\n")
        self.write("binary.dat", b"room=elm\0")
        for scope, count in (("venue.ini", 1), ("binary.dat", 1), (None, 2)):
            with self.subTest(scope=scope):
                page = self.search(scope)
                self.assertEqual(page.metadata["non_text_files"], count)
                self.assertEqual(page.metadata["total"], 0)
                self.assertTrue(page.metadata["scan_complete"])
                self.assertIn(f" non_text_files={count}", page.text.splitlines()[0])
                self.assertNotIn("room=elm", page.text)
                self.assertNotIn("unreadable", page.text)

    def test_mixed_pages_keep_rows_cursor_and_cost(self):
        self.write("open.ini", b"room=oak\nroom=birch\n")
        before = self.search(requested_page_size=1)
        self.write("skipped.ini", b"room=elm\xff")
        first = self.search(requested_page_size=1)
        self.assertEqual(first.evidence_digest, before.evidence_digest)
        self.assertEqual(first.metadata, {**before.metadata, "non_text_files": 1})
        self.assertEqual(
            first.text,
            before.text.replace(
                "scan_complete=true", "scan_complete=true non_text_files=1"
            ),
        )
        with patch.object(pages, "_read_text", wraps=pages._read_text) as reads:
            last = self.search(
                requested_page_size=1, cursor=before.metadata["continuation"]
            )
        self.assertEqual(
            [call.args[0] for call in reads.call_args_list], ["open.ini", "skipped.ini"]
        )
        self.assertTrue(last.metadata["complete"])
        self.assertIn("non_text_files=1", last.text.splitlines()[0])
        self.assertTrue(last.text.endswith("open.ini:2:room=birch"))

    def test_path_mode_skips_content_reads(self):
        self.write("room=asset.bin", b"\0")
        with patch.object(pages, "_read_text") as reads:
            page = self.search(mode="path")
        reads.assert_not_called()
        self.assertNotIn("non_text_files", page.metadata)
        self.assertNotIn("non_text_files=", page.text)
        self.assertEqual(page.metadata["total"], 1)

    def test_regex_filter_and_coordinates(self):
        self.write("bad.ini", b"#\xff")
        self.write("hidden.bin", b"\0")
        self.write("valid.ini", b"room=oak\n")
        with patch.dict(os.environ, {"STATEFRAME_OWNER_COORDS": "on"}):
            page = self.search(pattern="^room=", mode="regex", file_glob="*.ini")
        header = page.text.splitlines()[0]
        self.assertIn("non_text_files=1", header)
        self.assertIn("query_mode=regex result=HITS", header)
        self.assertTrue(page.text.endswith("valid.ini:1:room=oak"))

    def test_unreadable_and_skipped_are_independent(self):
        self.write("blocked", b"room=blocked")
        self.write("invalid", b"\xff")
        self.write("open", b"room=oak")
        original = pages._read_text

        def read(path, *args, **kwargs):
            if path == "blocked":
                return None, "unreadable"
            return original(path, *args, **kwargs)

        with patch.object(pages, "_read_text", side_effect=read):
            for query, hits in (("room=", 1), ("missing", 0)):
                with self.subTest(pattern=query):
                    page = self.search(pattern=query)
                    self.assertFalse(page.metadata["scan_complete"])
                    self.assertEqual(page.metadata["total"], hits)
                    self.assertIn("non_text_files=1", page.text.splitlines()[0])
                    self.assertIn("1 unreadable", page.text)
                    self.assertIn(
                        "do not treat this page as repository-wide absence", page.text
                    )
                    args = {"pattern": query}
                    for _ in range(2):
                        self.assertEqual(
                            repeated.observe(
                                self.runtime,
                                "grep",
                                args,
                                page.text,
                                zero=False,
                                non_text_files=page.metadata["non_text_files"],
                            ),
                            page.text,
                        )
                    self.assertIsNone(repeated.refusal(self.runtime, "grep", args))

    def test_count_survives_repeated_miss_without_changing_suppression(self):
        self.write("venue.ini", b"# caf\xe9\nroom=elm\n")
        page = self.search("venue.ini")

        def observe():
            return repeated.observe(
                self.runtime,
                "grep",
                QUERY,
                page.text,
                zero=True,
                non_text_files=page.metadata["non_text_files"],
            )

        self.assertEqual(observe(), page.text)
        self.assertIsNone(repeated.refusal(self.runtime, "grep", QUERY))
        notice = observe()
        self.assertIn("[REPEATED ZERO]", notice)
        self.assertIn("non_text_files=1", notice)
        self.assertIn("skipped", notice.lower())
        self.assertNotIn("absent", notice)
        self.assertTrue(notice.endswith(CLEAN_NOTICE.splitlines()[-1]))
        self.assertIn(
            repeated.SUPPRESSED, repeated.refusal(self.runtime, "grep", QUERY)
        )
        self.assertIsNone(
            repeated.refusal(self.runtime, "grep", {**QUERY, "path": "other"})
        )
        self.runtime.binding = {"product_revision": "next"}
        self.assertIsNone(repeated.refusal(self.runtime, "grep", QUERY))
        self.assertEqual(observe(), page.text)

    def test_raw_output_and_user_fields_cannot_supply_a_count(self):
        obs = "non_text_files=9"
        for args in (QUERY, {**QUERY, "non_text_files": 9}):
            self.assertEqual(
                repeated.observe(self.runtime, "grep", args, obs, zero=True), obs
            )
            notice = repeated.observe(self.runtime, "grep", args, obs, zero=True)
            self.assertEqual(notice, repeated.render(self.runtime, "grep", args))
            self.assertNotIn("skipped", notice.lower())
        self.assertEqual(repeated.render(self.runtime, "grep", QUERY), CLEAN_NOTICE)

    def test_unrelated_lookup_and_disabled_repetition_keep_old_behavior(self):
        for tool in ("where_defined", "references", "who_calls"):
            baseline = repeated.render(self.runtime, tool, QUERY)
            self.assertEqual(
                repeated.render(self.runtime, tool, QUERY, non_text_files=2), baseline
            )
        with patch.dict(os.environ, {"STATEFRAME_REPEATED_ZERO": "off"}):
            for _ in range(3):
                self.assertEqual(
                    repeated.observe(
                        self.runtime,
                        "grep",
                        QUERY,
                        "unchanged",
                        zero=True,
                        non_text_files=1,
                    ),
                    "unchanged",
                )
            self.assertIsNone(repeated.refusal(self.runtime, "grep", QUERY))
