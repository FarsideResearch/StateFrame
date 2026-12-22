"""A hosted whole-definition edit must not delete data inside a Python string."""
import ast
import os
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import kernel_jq_class_edit as classes
import kernel_scope_widen_guard as guarded

from stateframe.engine.probes import react_repair


class DefinitionLiteralTests(unittest.TestCase):
    def submit(self, original, name, payload):
        settings = {
            "STATEFRAME_TOKENLAB_EDIT_HARDENING": "on",
            "STATEFRAME_JQ_CLASS_EDIT": "on",
            "STATEFRAME_EDIT_NORMALIZATION": "off",
            "STATEFRAME_BOUNDARY_CHECKS": "on",
            "STATEFRAME_JQ_FINISH": "off",
        }
        with (patch.dict(os.environ, settings),
              patch.object(guarded, "read", return_value=original.encode()),
              patch.object(react_repair, "_effect_write", return_value=(True, None)) as writer):
            note = react_repair.replace_fn(Path("dispatch.py"), name, payload, multi_file=True)
        if not writer.called:
            return note, None
        writer.assert_called_once()
        return note, writer.call_args.args[1]

    def test_complete_function(self):
        initial = 'def export():\n    return b"""v001\n    \ntail"""\nCOUNT = 1\n'
        edit = 'def export():\n    return b"""v002\n    \ntail"""'
        note, result = self.submit(initial, "export", edit)
        self.assertTrue(note.startswith("edit applied."), note)
        self.assertEqual(result, initial.replace("v001", "v002"))

    def test_class_with_hardening(self):
        for spacing in (" \t", "\u00a0", "\u3000"):
            with self.subTest(spacing=repr(spacing)):
                initial = 'class Export:\n    label = "old"\n'
                edit = f'class Export:\n    label = """top\n{spacing}\nbottom"""'
                note, result = self.submit(initial, "Export", edit)
                self.assertTrue(note.startswith("edit applied."), note)
                self.assertEqual(ast.parse(result).body[0].body[0].value.value, f"top\n{spacing}\nbottom")

    def test_async_and_formatting(self):
        initial = "async def export():\n    return 1\n"
        edit = 'async def export():\n  \n    return f"""{{memo}}\n \t\nok"""'
        note, result = self.submit(initial, "export", edit)
        self.assertTrue(note.startswith("edit applied."), note)
        self.assertEqual(result, edit.replace("\n  \n", "\n\n") + "\n")

    def test_intentional_removal(self):
        initial = 'def export():\n    return """a\n    \nb"""\n'
        edit = 'def export():\n    return """a\n\nb"""'
        note, result = self.submit(initial, "export", edit)
        self.assertTrue(note.startswith("edit applied."), note)
        self.assertEqual(result, edit + "\n")

    def test_noop(self):
        payload = 'def export():\n    return """a\n    \nb"""'
        note, result = self.submit(payload + "\n", "export", payload)
        self.assertIsNone(result)
        self.assertIn("NO-OP", note)

    def test_legacy_code_and_malformed_input(self):
        for data in ('def f():\n    \n    pass', 'def f():\n    return """a\n   \n'):
            self.assertEqual(classes._dedent_source_preserving_literal_blank_lines(data), textwrap.dedent(data))


if __name__ == "__main__":
    unittest.main()
