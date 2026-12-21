"""Literal edit previews and validated writes must target the same source bytes."""

import tempfile
import unittest
from pathlib import Path

import kernel_jq_finish as jq
import kernel_scope_widen_guard as scope


class ValidatedReplacement(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def make_file(self, filename, text, *, admitted=False):
        path = self.root / filename
        with path.open("xb") as out:
            out.write(text.encode("utf-8"))
        if admitted:
            scope.admit(self.root, path.name)
            self.addCleanup(scope.forget, path)
        return path

    def test_exact_utf8_and_mixed_endings_across_scope_modes(self):
        for i, (source, old, new) in enumerate([
            ("units = 1\r\ntotal = 5\r\n", "1\r\ntotal", "3\r\ntotal"),
            ("units = 1\r\ntotal = 5\n", "units", "weight"),
            ('tag = "αβαβα"\r\nok = True\r\n', 'αβα"', '新"'),
            ("units = 1\rtotal = 5\r", "1\rtotal", "7\rtotal"),
            ("units = 1\r\ntotal = 5", "total", "price"),
            ("units = 1\ntotal = 5\n", "units", "pieces"),
        ]):
            for widened in (False, True):
                with self.subTest(case=i, widened=widened):
                    path = self.make_file(f"stock{i}_{int(widened)}.py", source, admitted=widened)
                    result = jq.validated_str_replace(path, old, new, root=self.root)
                    self.assertIn("str_replace applied.", result)
                    self.assertEqual(path.read_bytes(), source.replace(old, new, 1).encode())

    def test_normalized_only_anchor_cannot_apply(self):
        source = "units = 1\r\ntotal = 5\r\n"
        path = self.make_file("value.py", source)
        result = jq.validated_str_replace(path, "1\ntotal", "3\ntotal", root=self.root)
        self.assertIn("old_str not found", result)
        self.assertEqual(path.read_bytes(), source.encode())

    def test_only_ending_changed_and_then_no_op(self):
        path = self.make_file("record.py", "units = 1\r\ntotal = 5\n")
        result = jq.validated_str_replace(path, "1\r\n", "1\n", root=self.root)
        self.assertIn("applied.", result)
        expected = b"units = 1\ntotal = 5\n"
        self.assertEqual(path.read_bytes(), expected)
        result = jq.validated_str_replace(path, "1\n", "1\n", root=self.root)
        self.assertIn("NO-OP", result)
        self.assertEqual(path.read_bytes(), expected)

    def test_guarded_refusals_preserve_source(self):
        source = 'value = "aaaa"\r\n'
        for i, (old, new, protected) in enumerate([
            ("aaa", "a", False),
            ("absent", "value", False),
            ("value", "=", False),
            ("value", "quantity", True),
            ("", "value", False),
        ]):
            with self.subTest(case=i):
                path = self.make_file(f"entry{i}.py", source)
                result = jq.validated_str_replace(
                    path, old, new, root=self.root, protected_paths=(path,) if protected else ())
                self.assertIn("REJECTED", result)
                self.assertEqual(path.read_bytes(), source.encode())

    def test_module_contract_does_not_change(self):
        before = "quantity = 3\r\n"
        path = self.make_file("module.py", before)
        rendered = "quantity = 3\n"
        revision = jq.revision(rendered)
        self.assertEqual(jq.current_revision(path), revision)
        outcome = jq.replace_module(path, revision, source=rendered, root=self.root)
        self.assertIn("NO-OP", outcome)
        self.assertEqual(path.read_bytes(), before.encode())
