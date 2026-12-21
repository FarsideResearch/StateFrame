"""Current scoped definition advice is derived from the actual search bytes."""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kernel_navigation_pages as navigation
import kernel_parse_cache as parse_cache
from kernel_bolt import KernelBolt
from symbol_registry import grep_symbol_name


def current_definition(path: Path, name: str) -> tuple[int, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(item for item in ast.walk(tree) if isinstance(item, ast.FunctionDef) and item.name == name)
    return node.lineno, node.args.args[0].arg


class CurrentSymbolHints(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "workspace"
        self.root.mkdir()
        settings = patch.dict(os.environ, {
            "KERNEL_INTERVENTIONS": "1", "STATEFRAME_REPEAT_GATE": "on",
            "STATEFRAME_OWNER_COORDS": "on", "STATEFRAME_EXISTENCE_ORACLE": "off",
        })
        settings.start()
        self.addCleanup(settings.stop)

    def file(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def page(self, pattern, scope=None, **options):
        return navigation.search_repository(self.root, pattern, scope, mode="literal",
                                            definition_symbol=grep_symbol_name(pattern), **options)

    def reply(self, bolt, pattern, scope=None, *, primary=True, **options):
        page = self.page(pattern, scope, **options)
        hint = page.definition_hint if page.metadata["total"] == 0 else None
        delivered = bool(primary and hint and hint.rows)
        text = navigation.render_grep_result(page, symbol=hint.name) if delivered else page.text
        bolt.last_grep_hits = page.metadata["total"]
        return page, bolt.observe(f"grep {pattern}", text, grep_symbol_owned=True,
                                  grep_symbol_hint=hint, grep_symbol_delivered=delivered)

    def assert_definition(self, reply, path, name):
        line, arg = current_definition(path, name)
        self.assertIn(f"{path.relative_to(self.root).as_posix()}:{line}", reply)
        self.assertIn(f"def {name}({arg})", reply)
        self.assertEqual(reply.count(f"def {name}({arg})"), 1)

    def test_changed_line_signature_repeat_and_unrelated_edit(self):
        path = self.file("main.py", "def inventory(rows):\n    return rows\n")
        note = self.file("note.txt", "initial\n")
        bolt = KernelBolt(self.root, "inventory", "current-symbol")
        query = "def inventory(inputs)"
        first, result = self.reply(bolt, query)
        self.assert_definition(result, path, "inventory")
        repeat, result = self.reply(bolt, query)
        self.assertEqual(first.text, repeat.text)
        self.assertIn("repeat #", result)
        self.assert_definition(result, path, "inventory")
        for source in ("# header\n\ndef inventory(cart):\n    return cart\n",
                       "# header\n# more\n\ndef inventory(records):\n    return records\n"):
            path.write_text(source, encoding="utf-8")
            bolt.observe("edit main.py", "applied fixture edit")
            _, result = self.reply(bolt, query)
            self.assert_definition(result, path, "inventory")
            self.assertNotIn("def inventory(rows)", result)
        note.write_text("unrelated edit\n", encoding="utf-8")
        bolt.observe("edit note.txt", "applied fixture edit")
        _, result = self.reply(bolt, query)
        self.assert_definition(result, path, "inventory")
        restarted = KernelBolt(self.root, "inventory", "fresh-bolt-symbol")
        _, after_restart = self.reply(restarted, query)
        self.assert_definition(after_restart, path, "inventory")

    def test_same_size_external_edit_rename_removal_and_bad_parse(self):
        path = self.file("mod.py", "def invoice(rows):\n    return rows\n")
        bolt = KernelBolt(self.root, "invoice", "external-symbol")
        query = "def invoice(inputs)"
        _, first = self.reply(bolt, query)
        self.assert_definition(first, path, "invoice")
        before = path.stat()
        path.write_text("def invoice(cart):\n    return cart\n", encoding="utf-8")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(before.st_size, path.stat().st_size)
        _, second = self.reply(bolt, query)
        self.assert_definition(second, path, "invoice")
        self.assertNotIn("invoice(rows)", second)
        path.write_text("def receipt(cart):\n    return cart\n", encoding="utf-8")
        _, no_old = self.reply(bolt, query)
        self.assertNotIn("`invoice` EXISTS", no_old)
        _, renamed = self.reply(bolt, "def receipt(inputs)")
        self.assert_definition(renamed, path, "receipt")
        path.write_text("def receipt(\n", encoding="utf-8")
        _, bad = self.reply(bolt, "def receipt(inputs)")
        self.assertNotIn("`receipt` EXISTS", bad)
        path.unlink()
        _, removed = self.reply(bolt, "def receipt(inputs)")
        self.assertNotIn("`receipt` EXISTS", removed)

    def test_scope_glob_refused_unavailable_and_subframe_owner(self):
        inside = self.file("a/allowed.py", "def quote(price):\n    return price\n")
        self.file("b/excluded.py", "def quote(hidden):\n    return hidden\n")
        self.file("a/excluded.pyi", "def quote(type_only): ...\n")
        outside = self.root.parent / "outside.py"
        outside.write_text("def quote(never):\n    return never\n", encoding="utf-8")
        (self.root / "a" / "link.py").symlink_to(outside)
        bolt = KernelBolt(self.root, "quote", "scope-symbol")
        with patch.object(bolt, "_build_symbols", side_effect=AssertionError("must not rescan workspace")):
            page, result = self.reply(bolt, "def quote(inputs)", "a", file_glob="allowed.py")
            self.assert_definition(result, inside, "quote")
            self.assertNotIn("hidden", result)
            self.assertNotIn("outside.py", result)
            self.assertNotIn("type_only", result)
            self.assertEqual(page.definition_hint.count, 1)
            _, excluded = self.reply(bolt, "def quote(inputs)", "a", file_glob="not-present.py")
            self.assertNotIn("`quote` EXISTS", excluded)
            bolt.last_grep_hits = 0
            visible = bolt.observe("grep def quote(inputs)", "No hits", grep_symbol_owned=True)
            self.assertNotIn("`quote` EXISTS", visible)
        with self.assertRaises(ValueError):
            self.page("def quote(inputs)", "../outside.py")
        # Simulate a source moving during acquisition, without changing search hits.
        identities = iter(range(100))
        with patch.object(navigation, "_source_identity", side_effect=lambda _: next(identities)):
            page = self.page("def quote(inputs)", "a", file_glob="allowed.py")
        self.assertEqual(page.metadata["total"], 0)
        self.assertEqual(page.definition_hint.count, 0)

    def test_source_bound_literal_prefilter_and_unicode(self):
        data = "# " + "z" * 10_000 + "\n\ndef café(value):\n    return value\n"
        path = self.file("large.py", data)
        page = self.page("def café(inputs)")
        self.assertEqual(page.metadata["total"], 0)
        rendered = navigation.render_grep_result(page, symbol="café")
        self.assert_definition(rendered, path, "café")
        # Exercise the ASCII fast prefilter branch too.
        path.write_text("# " + "z" * 10_000 + "\n\ndef amount(rows):\n    return rows\n", encoding="utf-8")
        page = self.page("def amount(inputs)")
        self.assert_definition(navigation.render_grep_result(page, symbol="amount"), path, "amount")
        hit_plain = navigation.search_repository(self.root, "def amount(rows)", mode="literal")
        hit_hint = self.page("def amount(rows)")
        self.assertEqual((hit_plain.text, hit_plain.metadata, hit_plain.evidence_digest),
                         (hit_hint.text, hit_hint.metadata, hit_hint.evidence_digest))
        self.assertEqual(navigation.render_grep_result(hit_hint, symbol="amount"), hit_plain.text)

    def test_incomplete_search_keeps_only_observed_positive_and_coverage(self):
        path = self.file("a.py", "def visible(rows):\n    return rows\n")
        self.file("b.py", "def visible(unsearched):\n    return unsearched\n")
        budget = iter((False, True, True))
        with patch.object(navigation, "_line_budget_spent", side_effect=lambda: next(budget, True)):
            page = self.page("def visible(inputs)")
        self.assertFalse(page.metadata["scan_complete"])
        self.assertEqual(page.metadata["unsearched_files"], 1)
        self.assertEqual(page.definition_hint.count, 1)
        with patch.dict(os.environ, {"STATEFRAME_OWNER_COORDS": "off"}):
            reply = navigation.render_grep_result(page, symbol="visible")
        self.assert_definition(reply, path, "visible")
        self.assertNotIn("b.py:", reply)
        self.assertNotIn("(no grep matches)", reply)
        self.assertIn("scan_complete=false", reply)

    def test_second_producer_and_repeat_keep_one_current_hint(self):
        path = self.file("mod.py", "def adjust(price):\n    return price\n")
        bolt = KernelBolt(self.root, "adjust", "fallback-symbol")
        for primary in (False, False, True):
            _, reply = self.reply(bolt, "def adjust(inputs)", primary=primary)
            self.assert_definition(reply, path, "adjust")
        path.write_text("# new\n\ndef adjust(total):\n    return total\n", encoding="utf-8")
        _, reply = self.reply(bolt, "def adjust(inputs)", primary=False)
        self.assert_definition(reply, path, "adjust")
        self.assertNotIn("def adjust(price)", reply)

    def test_repeated_zero_replacement_keeps_current_hint(self):
        from kernel_repeated_zero import observe as zero_observe

        path = self.file("q6.py", "def lookup(rows):\n    return rows\n")
        bolt = KernelBolt(self.root, "lookup", "q6-symbol")
        runtime = SimpleNamespace(binding={"product_revision": "fixture"})
        query = "def lookup(inputs)"
        arguments = {"pattern": query, "path": ".", "mode": "literal"}
        for index in (0, 1):
            page = self.page(query)
            hint = page.definition_hint
            rendered = navigation.render_grep_result(page, symbol=hint.name)
            after_zero = zero_observe(runtime, "grep", arguments, rendered, zero=True)
            bolt.last_grep_hits = 0
            reply = bolt.observe(f"grep {query}", after_zero, grep_symbol_owned=True,
                                 grep_symbol_hint=hint, grep_symbol_delivered=after_zero == rendered)
            self.assert_definition(reply, path, "lookup")
            if index == 1:
                self.assertIn("[REPEATED ZERO]", reply)
                with patch.dict(os.environ, {"STATEFRAME_REPEAT_GATE": "off"}):
                    ungated = bolt.observe(f"grep {query}", after_zero, grep_symbol_owned=True,
                                            grep_symbol_hint=hint, grep_symbol_delivered=False)
                self.assert_definition(ungated, path, "lookup")
                self.assertIn("[REPEATED ZERO]", ungated)

    def test_standalone_bolt_revalidates_cached_candidate_paths(self):
        path = self.file("standalone.py", "def render(rows):\n    return rows\n")
        bolt = KernelBolt(self.root, "render", "standalone-symbol")
        bolt.last_grep_hits = 0
        original = bolt.observe("grep def render(inputs)", "(no grep matches)")
        self.assert_definition(original, path, "render")
        path.write_text("# changed\n\ndef render(values):\n    return values\n", encoding="utf-8")
        current = bolt.observe("grep def render(inputs)", "(no grep matches)")
        self.assert_definition(current, path, "render")
        self.assertNotIn("render(rows)", current)
        path.write_text("def other(values):\n    return values\n", encoding="utf-8")
        missing = bolt.observe("grep def render(inputs)", "(no grep matches)")
        self.assertNotIn("`render` EXISTS", missing)

    def test_exact_cache_reuse_and_bounded_multiple_results(self):
        for i in range(9):
            self.file(f"rows_{i}.py", f"# fixture {i}\ndef total(arg{i}):\n    return arg{i}\n")
        before = parse_cache.stats()
        with patch.object(navigation, "_read_text", wraps=navigation._read_text) as reader:
            first = self.page("def total(inputs)")
            after_first = parse_cache.stats()
            first_reads = reader.call_count
            second = self.page("def total(inputs)")
            after_second = parse_cache.stats()
            self.assertEqual(reader.call_count - first_reads, first_reads)
        self.assertEqual(first_reads, 9)
        self.assertEqual(after_first["derived_misses"] - before["derived_misses"], 9)
        self.assertEqual(after_second["derived_misses"], after_first["derived_misses"])
        self.assertEqual(after_second["derived_hits"] - after_first["derived_hits"], 9)
        self.assertEqual(first.definition_hint, second.definition_hint)
        self.assertEqual(first.definition_hint.count, 9)
        self.assertEqual(len(first.definition_hint.rows), 6)
        self.assertIn("3 MORE definition(s)", first.definition_hint.answer())
        other = self.root / "other-root"
        other.mkdir()
        (other / "rows_0.py").write_text("# shift\ndef total(other):\n    return other\n", encoding="utf-8")
        result = navigation.search_repository(other, "def total(inputs)", mode="literal", definition_symbol="total")
        self.assertEqual(result.definition_hint.rows[0]["line"], 2)
        self.assertIn("total(other)", result.definition_hint.answer())

    def test_pinned_search_current_revision_and_cache(self):
        from kernel_workspace_consumers import WorkspaceConsumers, bind_consumers
        from kernel_workspace_state import WorkspaceFence, WorkspaceState

        path = self.file("pinned.py", "def catalog(rows):\n    return rows\n")
        state = WorkspaceState(WorkspaceFence.create(self.root, self.root.parent / "fence"))
        consumers = WorkspaceConsumers(state)
        bind_consumers(self.root, consumers)
        self.addCleanup(state._reset_spool)
        with patch.dict(os.environ, {"STATEFRAME_WORKSPACE_OBJECTS": "on"}):
            first = self.page("def catalog(inputs)")
            self.assert_definition(first.definition_hint.answer(), path, "catalog")
            with patch.object(navigation, "_read_text", wraps=navigation._read_text) as reader:
                second = self.page("def catalog(inputs)")
                self.assertEqual(reader.call_count, 0)
            self.assertEqual(first, second)
            path.write_text("# change\ndef catalog(values):\n    return values\n", encoding="utf-8")
            current = self.page("def catalog(inputs)")
            self.assert_definition(current.definition_hint.answer(), path, "catalog")
            with state.begin_write(("pinned.py",)):
                path.write_text("# one\n# two\ndef catalog(items):\n    return items\n", encoding="utf-8")
            owned = self.page("def catalog(inputs)")
            self.assert_definition(owned.definition_hint.answer(), path, "catalog")


if __name__ == "__main__":
    unittest.main()
