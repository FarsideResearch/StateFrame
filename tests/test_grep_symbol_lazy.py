"""Definition analysis begins after a search-owned miss, using current evidence."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kernel_navigation_pages as pages
import kernel_parse_cache as parse_cache
import symbol_registry as symbols
from kernel_workspace_consumers import WorkspaceConsumers, bind_consumers
from kernel_workspace_state import WorkspaceFence, WorkspaceState


class LazyDefinitionHints(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "source"
        self.root.mkdir()
        settings = patch.dict(os.environ, {
            "STATEFRAME_WORKSPACE_OBJECTS": "off",
            "STATEFRAME_OWNER_COORDS": "on",
            "STATEFRAME_EXISTENCE_ORACLE": "off",
        })
        settings.start()
        self.addCleanup(settings.stop)

    def file(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def search(self, query: str, name: str = "tally", scope=None, **options):
        return pages.search_repository(
            self.root, query, scope, definition_symbol=name,
            mode=options.pop("mode", "literal"), **options,
        )

    def assert_page_parity(self, hint_page, plain_page):
        self.assertEqual(
            (hint_page.text, hint_page.metadata, hint_page.evidence_digest),
            (plain_page.text, plain_page.metadata, plain_page.evidence_digest),
        )

    def pin(self):
        state = WorkspaceState(WorkspaceFence.create(self.root, self.root.parent / "fence"))
        self.consumers = WorkspaceConsumers(state)
        bind_consumers(self.root, self.consumers)
        self.addCleanup(state._reset_spool)
        setting = patch.dict(os.environ, {"STATEFRAME_WORKSPACE_OBJECTS": "on"})
        setting.start()
        self.addCleanup(setting.stop)
        return state

    def assert_hit_without_analysis(self, query, name, **options):
        plain = pages.search_repository(
            self.root, query, mode=options.get("mode", "literal"),
            **{k: v for k, v in options.items() if k != "mode"},
        )
        before = parse_cache.stats()
        with patch.object(symbols, "symbol_hint_in_source", wraps=symbols.symbol_hint_in_source) as derive, \
                patch.object(symbols, "symbol_source_eligible", wraps=symbols.symbol_source_eligible) as eligibility:
            page = self.search(query, name, **options)
        after = parse_cache.stats()
        self.assertGreater(page.metadata["total"], 0)
        self.assert_page_parity(page, plain)
        self.assertEqual(derive.call_count, 0)
        self.assertEqual(eligibility.call_count, 0)
        for key in ("tree_misses", "tree_hits", "derived_misses", "derived_hits"):
            self.assertEqual(after[key], before[key], key)
        self.assertEqual(pages.render_grep_result(page, symbol=name), plain.text)
        return page

    def test_distinct_early_late_regex_and_repeated_hits_never_analyze(self):
        self.file("a.py", "def order(rows): pass\ndef tally (former): pass\n")
        self.file("b.py", "def price(items): pass\ndef tally (also): pass\n")
        self.file("z.py", "def tally(current): pass\n")
        for query, name in (("def order(", "order"), ("def price(", "price"),
                            ("def tally(", "tally"), ("def tally(", "tally")):
            with self.subTest(query=query):
                page = self.assert_hit_without_analysis(query, name)
                self.assertEqual(page.metadata["total"], 1)
                self.assertEqual(page.definition_hint.count, 0)
        self.assert_hit_without_analysis(r"def tally\(current\)", "tally", mode="regex")

    def test_paginated_hits_and_path_mode_do_not_analyze(self):
        self.file("a.py", "def tally(one): pass\ndef tally(two): pass\n")
        first = self.assert_hit_without_analysis("def tally(", "tally", requested_page_size=1)
        cursor = first.metadata["continuation"]
        self.assertTrue(cursor)
        self.assert_hit_without_analysis("def tally(", "tally", requested_page_size=1, cursor=cursor)
        path = self.search("a.py", "tally", mode="path")
        self.assertEqual(path.metadata["total"], 1)
        self.assertIsNone(path.definition_hint)

    def test_small_miss_reuses_read_bytes_and_repeat_parse_cache(self):
        self.file("a.py", "def tally(one): pass\n")
        self.file("b.py", "def tally(two): pass\n")
        with patch.object(pages, "_read_text", wraps=pages._read_text) as reader:
            before = parse_cache.stats()
            one = self.search("def tally(missing)")
            middle = parse_cache.stats()
            two = self.search("def tally(missing)")
            after = parse_cache.stats()
        self.assertEqual(reader.call_count, 4)
        self.assertEqual(one, two)
        self.assertEqual(one.definition_hint.count, 2)
        self.assertEqual(middle["derived_misses"] - before["derived_misses"], 2)
        self.assertEqual(after["derived_misses"], middle["derived_misses"])
        self.assertEqual(after["derived_hits"] - middle["derived_hits"], 2)
        self.assertIn("def tally(one)", one.definition_hint.answer())

    def test_overflow_reread_is_bounded_and_only_on_global_miss(self):
        self.file("a.py", "def tally (one): pass\n")
        self.file("z.py", "# " + "x" * 200 + "\ndef tally(two): pass\n")
        with patch.object(pages, "_DEFINITION_RETAINED_BYTES", 64):
            self.assert_hit_without_analysis("def tally(", "tally")
            with patch.object(pages, "_read_text", wraps=pages._read_text) as reader:
                page = self.search("def tally(missing)")
        self.assertEqual(page.definition_hint.count, 2)
        self.assertEqual([call.args[0] for call in reader.call_args_list], ["a.py", "z.py", "z.py"])
        overflow = reader.call_args_list[-1]
        self.assertEqual(overflow.kwargs["read_limit"], (self.root / "z.py").stat().st_size)
        self.assertIsNotNone(overflow.kwargs["expected_identity"])
        self.assertIn("def tally(two)", page.definition_hint.answer())

    def test_midscan_changed_source_never_supplies_old_or_new_definition(self):
        for retained in (0, 1 << 20):
            with self.subTest(retained=retained):
                first = self.file("a.py", "def tally(former): pass\n")
                self.file("b.py", "def tally(stable): pass\n")
                read = pages._read_text
                changed = False

                def replace_during_scan(relative, *args, first=first, read=read, **kwargs):
                    nonlocal changed
                    if relative == "b.py" and not changed:
                        first.write_text("\n\ndef tally(current): pass\n", encoding="utf-8")
                        changed = True
                    return read(relative, *args, **kwargs)

                with patch.object(pages, "_DEFINITION_RETAINED_BYTES", retained), \
                        patch.object(pages, "_read_text", side_effect=replace_during_scan):
                    page = self.search("def tally(missing)")
                self.assertTrue(changed)
                self.assertTrue(page.metadata["scan_complete"])
                self.assertEqual(page.metadata["total"], 0)
                answer = page.definition_hint.answer()
                self.assertNotIn("a.py", answer)
                self.assertIn("def tally(stable)", answer)
                current = self.search("def tally(missing)")
                self.assertIn("def tally(current)", current.definition_hint.answer())
                self.assertNotIn("def tally(former)", current.definition_hint.answer())

    def test_changed_during_later_analysis_filters_only_drifted_positive(self):
        first = self.file("a.py", "def tally(former): pass\n")
        self.file("b.py", "def tally(stable): pass\n")
        derive = symbols.symbol_hint_in_source

        def change(name, relative, raw):
            if relative == "b.py":
                first.write_text("def tally(current): pass\n", encoding="utf-8")
            return derive(name, relative, raw)

        with patch.object(symbols, "symbol_hint_in_source", side_effect=change):
            page = self.search("def tally(missing)")
        self.assertEqual(page.definition_hint.count, 1)
        self.assertIn("def tally(stable)", page.definition_hint.answer())
        self.assertNotIn("a.py", page.definition_hint.answer())
        self.assertTrue(page.metadata["scan_complete"])

    def test_failed_optional_analysis_keeps_first_page_and_other_positive(self):
        self.file("a.py", "def tally(unavailable): pass\n")
        self.file("b.py", "def tally(stable): pass\n")
        plain = pages.search_repository(self.root, "def tally(missing)", mode="literal")
        derive = symbols.symbol_hint_in_source

        def unavailable(name, relative, raw):
            if relative == "a.py":
                raise RuntimeError("synthetic analyzer failure")
            return derive(name, relative, raw)

        with patch.object(symbols, "symbol_hint_in_source", side_effect=unavailable):
            page = self.search("def tally(missing)")
        self.assert_page_parity(page, plain)
        self.assertEqual(page.definition_hint.count, 1)
        self.assertIn("def tally(stable)", page.definition_hint.answer())
        self.assertNotIn("a.py", page.definition_hint.answer())

    def test_overflow_growth_is_rejected_before_analysis(self):
        source = self.file("a.py", "def tally(former): pass\n")
        read = pages._read_text

        def grow_on_reacquisition(relative, *args, **kwargs):
            if "read_limit" in kwargs:
                source.write_text("# " + "x" * 4096 + "\ndef tally(current): pass\n", encoding="utf-8")
            return read(relative, *args, **kwargs)

        with patch.object(pages, "_DEFINITION_RETAINED_BYTES", 0), \
                patch.object(pages, "_read_text", side_effect=grow_on_reacquisition), \
                patch.object(symbols, "symbol_hint_in_source", wraps=symbols.symbol_hint_in_source) as derive:
            page = self.search("def tally(missing)")
        self.assertEqual(derive.call_count, 0)
        self.assertEqual(page.definition_hint.count, 0)
        self.assertTrue(page.metadata["scan_complete"])
        self.assertEqual(page.metadata["total"], 0)

    def test_later_dependency_source_is_literal_visible_but_ineligible_for_advice(self):
        self.file("main.py", "def tally(real): pass\n")
        self.search("def invoice(missing)", "invoice")
        for relative in ("site-packages/installed.py", "dist/generated.py", "node_modules/dependency.py"):
            with self.subTest(relative=relative):
                self.file(relative, "def invoice(installed): pass\n")
                direct = self.search("def invoice(", "invoice", relative)
                self.assertEqual(direct.metadata["total"], 1)
                zero = self.search("def invoice(missing)", "invoice", relative)
                self.assertEqual(zero.definition_hint.count, 0)
                self.assertEqual(pages.current_file_definition_hint(self.root, relative, "invoice").count, 0)
        root_page = self.search("def invoice(missing)", "invoice")
        self.assertEqual(root_page.definition_hint.count, 0)
        self.assertIn("def tally(real)", self.search("def tally(missing)").definition_hint.answer())

    def test_pinned_hit_to_miss_revalidates_cached_file_and_repeats_without_reads(self):
        a = self.file("a.py", "def tally(hit): pass\n")
        self.file("b.py", "def tally (valid): pass\n")
        self.file("note.txt", "one\n")
        state = self.pin()
        self.assert_hit_without_analysis("def tally(", "tally")
        with state.begin_write(("a.py",)):
            a.write_text("def other(value): pass\n", encoding="utf-8")
        with patch.object(pages, "_read_text", wraps=pages._read_text) as reader:
            miss = self.search("def tally(")
        self.assertEqual(miss.metadata["total"], 0)
        self.assertIn("def tally(valid)", miss.definition_hint.answer())
        self.assertIn("b.py", [call.args[0] for call in reader.call_args_list])
        with patch.object(pages, "_read_text", wraps=pages._read_text) as reader:
            self.assertEqual(self.search("def tally("), miss)
        self.assertEqual(reader.call_count, 0)
        with state.begin_write(("note.txt",)):
            (self.root / "note.txt").write_text("two\n", encoding="utf-8")
        with patch.object(pages, "_read_text", wraps=pages._read_text) as reader:
            next_revision = self.search("def tally(")
        self.assertIn("def tally(valid)", next_revision.definition_hint.answer())
        self.assertNotIn("b.py", [call.args[0] for call in reader.call_args_list])

    def test_pinned_results_separate_plain_and_symbol_specific_misses(self):
        self.file("a.py", "def tally(count): pass\ndef total(items): pass\n")
        self.pin()
        query = "absent pattern"
        plain = pages.search_repository(self.root, query, mode="literal")
        self.assertIsNone(plain.definition_hint)
        for name in ("tally", "total", "tally"):
            result = self.search(query, name)
            self.assert_page_parity(result, plain)
            self.assertIn(f"def {name}(", result.definition_hint.answer())
        self.assertIsNone(pages.search_repository(self.root, query, mode="literal").definition_hint)

    def test_pinned_cached_literal_row_cannot_supply_a_different_revision(self):
        a = self.file("a.py", "def tally(hit): pass\n")
        b = self.file("b.py", "def tally (old): pass\n")
        state = self.pin()
        self.search("def tally(")
        with state.begin_write(("a.py",)):
            a.write_text("def other(value): pass\n", encoding="utf-8")
        read = pages._read_text
        changed = []

        def replace_on_deferred_read(relative, *args, **kwargs):
            if relative == "b.py" and "read_limit" in kwargs and not changed:
                b.write_text("def tally (new): pass\n", encoding="utf-8")
                changed.append(relative)
            return read(relative, *args, **kwargs)

        with patch.object(pages, "_read_text", side_effect=replace_on_deferred_read):
            first = self.search("def tally(")
        self.assertEqual(changed, ["b.py"])
        self.assertEqual(first.metadata["total"], 0)
        self.assertEqual(first.definition_hint.count, 0)
        current = self.search("def tally(")
        self.assertIn("def tally(new)", current.definition_hint.answer())
        self.assertNotIn("def tally(old)", current.definition_hint.answer())

    def test_pinned_partial_page_has_only_admitted_positive(self):
        self.file("a.py", "def tally(small): pass\n")
        self.file("b.py", "# " + "x" * 512 + "\ndef tally(big): pass\n")
        self.pin()
        with patch.object(pages, "_SEARCH_MAX_FILE_BYTES", 128):
            page = self.search("def tally(missing)")
        self.assertFalse(page.metadata["scan_complete"])
        self.assertTrue(page.metadata["coverage_limited"])
        self.assertEqual(page.definition_hint.count, 1)
        self.assertIn("def tally(small)", page.definition_hint.answer())

    def test_advisory_journal_bound_does_not_change_literal_page(self):
        for relative in ("a.py", "b.py", "c.py"):
            self.file(relative, "def tally(rows): pass\n")
        plain = pages.search_repository(self.root, "def tally(missing)", mode="literal")
        with patch.object(pages, "_DEFINITION_JOURNAL_BYTES", 550):
            partial_advice = self.search("def tally(missing)")
        self.assert_page_parity(partial_advice, plain)
        self.assertEqual(partial_advice.definition_hint.count, 1)
        self.assertTrue(partial_advice.metadata["scan_complete"])

    def test_excluded_source_never_uses_advisory_read_budget(self):
        self.file("site-packages/installed.py", "def tally(installed): pass\n#" + "x" * 50)
        self.file("src/actual.py", "def tally(real): pass\n#" + "y" * 40)
        with patch.object(pages, "_SEARCH_MAX_BYTES", 100), \
                patch.object(pages, "_DEFINITION_RETAINED_BYTES", 0), \
                patch.object(pages, "_read_text", wraps=pages._read_text) as reader:
            page = self.search("def tally(missing)")
        self.assertEqual(page.definition_hint.count, 1)
        self.assertIn("def tally(real)", page.definition_hint.answer())
        admitted_rereads = [call.args[0] for call in reader.call_args_list if "read_limit" in call.kwargs]
        self.assertEqual(admitted_rereads, ["src/actual.py"])

    def test_immutable_hint_rows_and_malformed_revision_reuse(self):
        self.file("bad.py", "def tally(\n")
        self.file("good.py", "def tally(valid): pass\n")
        with patch.object(parse_cache, "parse", wraps=parse_cache.parse) as parse:
            first = self.search("def tally(missing)")
            before_repeat = parse.call_count
            second = self.search("def tally(missing)")
        self.assertEqual(before_repeat, 2)
        self.assertEqual(parse.call_count, before_repeat)
        self.assertEqual(first, second)
        row = first.definition_hint.rows[0]
        with self.assertRaises(TypeError):
            row["signature"] = "not current"
        self.assertIn("def tally(valid)", second.definition_hint.answer())

    def test_unicode_identifier_normalization_survives_prefilter(self):
        self.file("unicode.py", "def K(value): pass\n")
        page = self.search("def K(missing)", "K")
        self.assertEqual(page.metadata["total"], 0)
        self.assertIn("def K(value)", page.definition_hint.answer())

    def test_large_exact_signature_is_not_retained_in_derived_cache(self):
        names = [f"argument_{i:04d}" for i in range(400)]
        signature = f"def tally({', '.join(names)})"
        self.file("large.py", signature + ": pass\n")
        before = parse_cache.stats()
        first = self.search("def tally(missing)")
        second = self.search("def tally(missing)")
        after = parse_cache.stats()
        self.assertEqual(first, second)
        self.assertIn(signature, first.definition_hint.answer())
        self.assertEqual(after["derived_misses"], before["derived_misses"])
        self.assertEqual(after["derived_hits"], before["derived_hits"])

    def test_direct_fallback_requires_safe_rooted_file_access(self):
        self.file("a.py", "def tally(rows): pass\n")
        with patch.object(pages, "_safe_search_fds", return_value=False), \
                patch.object(pages, "_read_text", wraps=pages._read_text) as reader:
            hint = pages.current_file_definition_hint(self.root, "a.py", "tally")
        self.assertEqual(hint.count, 0)
        self.assertEqual(reader.call_count, 0)


if __name__ == "__main__":
    unittest.main()
