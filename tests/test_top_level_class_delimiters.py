"""Round-trip already unindented class data through the public class editor."""
import ast
import unittest
from pathlib import Path

from kernel_jq_class_edit import prepare_class_edit


class ClassDelimiterTests(unittest.TestCase):
    def apply_payload(self, source, current="class A:\n    data = None\n"):
        return prepare_class_edit(current, "A", source, path=Path("template.py"))

    def test_page_break(self):
        payload = 'class A:\n    data = b"""north\fsouth"""'
        result = self.apply_payload(payload)
        self.assertEqual(result.candidate, payload + "\n")
        self.assertEqual(ast.parse(result.candidate).body[0].body[0].value.value,
                         b"north\fsouth")

    def test_text_separators_remain_data(self):
        for code in (11, 12, 28, 29, 30, 133, 8232, 8233):
            with self.subTest(code=code):
                payload = f'class A:\n    data = "left{chr(code)}right"'
                self.assertEqual(self.apply_payload(payload).candidate, payload + "\n")

    def test_normalize_physical_newlines(self):
        for boundary in ("\n", "\r\n", "\r"):
            with self.subTest(boundary=repr(boundary)):
                payload = "class A:" + boundary + "    data = 7"
                self.assertEqual(self.apply_payload(payload).candidate, "class A:\n    data = 7\n")

    def test_neighbors(self):
        before = "PREFIX = 3\n@decorate\nclass A:\n    data = None\nSUFFIX = 2\n"
        payload = 'class A:\n    data = """one\u2028two"""'
        expected = before.replace("class A:\n    data = None", payload)
        self.assertEqual(self.apply_payload(payload, before).candidate, expected)

    def test_nested_position(self):
        current = "class Outer:\n    class A:\n        data = 3\n"
        self.assertEqual(self.apply_payload("class A:\n    data = 5", current).candidate,
                         current.replace("3", "5"))

    def test_bad_class_rejected(self):
        result = self.apply_payload("class A:\n    data = (")
        self.assertIsNone(result.candidate)
        self.assertIsNotNone(result.rejection)
