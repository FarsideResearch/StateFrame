"""A coroutine expression alone is not an executed product check."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stateframe.engine import kernel_blind_witness as witness
from stateframe.engine.kernel_async_evidence import recover_async_witness

PRODUCT = """def label(key: str) -> str:
    return key.upper()

async def lookup(key):
    return key.upper()
"""
NESTED = """import asyncio
from directory import label, lookup

def test_O1_label():
    async def verify():
        assert label('blue') == 'BLUE'
    asyncio.run(verify())
"""
MODULE = """from asyncio import run as dispatch
from directory import lookup as query

async def verify():
    value = await query('blue')
    assert value == 'BLUE'  # retain source formatting

def test_O1_label():
    dispatch(verify())
"""


class AsyncEvidence(unittest.TestCase):
    def setUp(self) -> None:
        self.root = self.fresh()
        self.api = witness._public_api_signatures(self.root)
        self.assertIn("def directory.lookup(key)", self.api)

    def fresh(self, source: str = PRODUCT) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (root / "directory.py").write_text(source, encoding="utf-8")
        return root

    def recover(self, response: object, *, root: Path | None = None) -> str | None:
        return recover_async_witness(response, "O1", root=root or self.root, api=self.api)

    def test_only_recover_observed_assertions_without_rewriting(self) -> None:
        for src in (
            NESTED, MODULE,
            NESTED.replace("label('blue')", "await lookup('blue')"),
            NESTED.replace("import asyncio", "import asyncio as loop").replace("asyncio.run", "loop.run"),
            MODULE.replace(" as dispatch", "").replace("dispatch(verify())", "run(verify())"),
            MODULE.replace("lookup as query", "label as query").replace("await query", "query"),
        ):
            with self.subTest(src=src):
                self.assertEqual(witness._parse_python_responses(src, ["O1"]), {})
                self.assertEqual(self.recover(src), src)
                self.assertEqual(witness._parse_python_responses(src, ["O1"]), {})

    def test_full_original_tool_call_not_truncation(self) -> None:
        message = {"tool_calls": [{"id": "first", "type": "function", "function": {
            "name": "decide2_answer", "arguments": json.dumps({"source": MODULE}),
        }}]}
        response = {"message": message, "finish_reason": "tool_calls"}
        self.assertEqual(self.recover(response), MODULE)
        self.assertIsNone(self.recover(dict(response, finish_reason="length")))
        self.assertIsNone(self.recover(dict(response, finish_reason="content_filter")))
        self.assertIsNone(self.recover(MODULE + "def broken("))
        self.assertIsNone(self.recover(MODULE + "def test_O2():\n    pass\n"))
        self.assertIsNone(self.recover(MODULE.replace("O1", "O3")))
        self.assertIsNone(self.recover(MODULE.replace("O1", "O1_O2")))

    def test_ordinary_results_stay_with_ordinary_parser(self) -> None:
        src = NESTED.replace("async def", "def").replace("asyncio.run(verify())", "verify()")
        self.assertEqual(witness._parse_python_responses(src, ["O1"]), {"O1": src})
        self.assertIsNone(self.recover(src))
        with patch.object(witness, "_test_evidence", return_value=None):
            self.assertIsNone(self.recover(NESTED))
        with patch.object(witness, "vacuous_reason", return_value="no usable evidence"):
            self.assertIsNone(self.recover(MODULE))

    def test_validator_and_executor_must_share_the_text(self) -> None:
        check = MODULE.replace("blue", "café").replace("BLUE", "CAFÉ")
        self.assertEqual(self.recover(check), check)
        for header in ("# coding: latin-1\n", "#!python\r\n# coding=latin-1\r\n",
                       "# header\r# -*- coding: utf-7 -*-\r", "\ufeff"):
            with self.subTest(header=header):
                self.assertIsNone(self.recover(header + check))
                self.assertIsNone(self.recover("```python\n" + header + check + "```"))
                self.assertIsNone(self.recover(check, root=self.fresh(header + PRODUCT)))

    def test_encoding_text_in_product_code_is_not_a_directive(self) -> None:
        for source in (
            PRODUCT.replace("key: str", "key: str, encoding: str = 'utf-8'"),
            PRODUCT.replace("key: str", "key: str, encoding='utf-8'"),
            "\n" + PRODUCT.replace("key: str", "key: str, encoding='utf-8'"),
            '"""Display encoding: utf-8."""\n' + PRODUCT,
            '"""Use encoding="utf-8" for export."""\n' + PRODUCT,
            PRODUCT.replace("-> str:", "-> str:  # display encoding: utf-8"),
            PRODUCT.replace("    return", "    # encoding: utf-8\n    return", 1),
        ):
            with self.subTest(source=source):
                root = self.fresh(source)
                api = witness._public_api_signatures(root)
                self.assertEqual(recover_async_witness(NESTED, "O1", root=root, api=api), NESTED)

    def test_comments_after_code_cannot_declare_an_encoding(self) -> None:
        for check in (
            NESTED.replace("import asyncio", "import asyncio  # encoding: utf-8"),
            NESTED.replace("import asyncio", "import asyncio  # open with encoding='utf-8'"),
            NESTED.replace("import asyncio", "import asyncio\n# encoding: utf-8"),
            NESTED.replace("label, lookup", "label, lookup  # encoding: utf-8"),
        ):
            with self.subTest(check=check):
                self.assertEqual(self.recover(check), check)
        for header in ("# encoding: utf-8\n", "# note\n\t# coding=utf-8\n", "# coding:\n"):
            with self.subTest(header=header):
                self.assertIsNone(self.recover(header + NESTED))
                self.assertIsNone(self.recover(NESTED, root=self.fresh(header + PRODUCT)))

    def test_src_layout_and_packaging_metadata(self) -> None:
        src = self.root / "src"
        src.mkdir()
        (src / "palette.py").write_text(PRODUCT, encoding="utf-8")
        (self.root / "pyproject.toml").write_text('[project]\nname = "palette"\n', encoding="utf-8")
        check = MODULE.replace("directory", "palette")
        api = witness._public_api_signatures(self.root)
        self.assertEqual(recover_async_witness(check, "O1", root=self.root, api=api), check)
        self.assertIsNone(self.recover(MODULE))  # old root entry no longer belongs to the selected API

    def test_must_observe_the_selected_product(self) -> None:
        for statement in (
            "assert True", "assert len('blue') == 4", "assert lookup('blue') == 'BLUE'",
            "assert await label('blue') == 'BLUE'", "assert label() == 'BLUE'",
            "assert label('blue', 'more') == 'BLUE'", "assert label('blue') == label('blue')",
            "assert label('blue') == 'BLUE' or True", "assert unknown('blue') == 'BLUE'",
            "return\n        assert label('blue') == 'BLUE'",
            "result = await lookup('blue')\n        assert unrelated == 'BLUE'",
            "yield 1\n        assert label('blue') == 'BLUE'",
            "label = label('blue')\n        assert label == 'BLUE'",
            "if False:\n            assert label('blue') == 'BLUE'",
        ):
            with self.subTest(statement=statement):
                self.assertIsNone(self.recover(NESTED.replace("assert label('blue') == 'BLUE'", statement)))

    def test_no_guessing_execution_or_bindings(self) -> None:
        for old, new in (
            ("asyncio.run(verify())", "verify()"),
            ("asyncio.run(verify())", "if False: asyncio.run(verify())"),
            ("asyncio.run(verify())", "asyncio.create_task(verify())"),
            ("asyncio.run(verify())", "asyncio.run(other())"),
            ("asyncio.run(verify())", "asyncio = None\n    asyncio.run(verify())"),
            ("import asyncio", "import asyncio\nimport collections as asyncio"),
            ("import asyncio", "from . import asyncio"),
            ("import asyncio", "import asyncio\nfrom math import floor as label"),
            ("async def verify", "@decorator\n    async def verify"),
            ("def verify()", "def verify(key='blue')"),
            ("def test_O1_label", "@skip\ndef test_O1_label"),
            ("from directory", "from .directory"),
            ("from directory", "from absent"),
            ("from directory", "from os"),
            ("import label, lookup", "import label, label"),
            ("import label, lookup", "import label, missing"),
            ("import label, lookup", "import label, lookup as asyncio"),
            ("import label, lookup", "import label, lookup as verify"),
            ("import label, lookup", "import label, lookup as setup_function"),
        ):
            with self.subTest(change=new):
                self.assertIn(old, NESTED)
                self.assertIsNone(self.recover(NESTED.replace(old, new)))

    def test_current_product_authority_is_required(self) -> None:
        for api in ("", "def directory.label(other)", self.api + "\n" + self.api):
            with self.subTest(api=api):
                self.assertIsNone(recover_async_witness(NESTED, "O1", root=self.root, api=api))
        for modified in (
            PRODUCT + "label = lookup\n", PRODUCT + PRODUCT,
            PRODUCT.replace("def label", "@wrapper\ndef label"),
            PRODUCT.replace("def label", "async def label"),
            PRODUCT.replace("return key.upper()", "yield key"),
            PRODUCT.replace("def label", "import asyncio\nasyncio.run = None\ndef label"),
            PRODUCT.replace("def label", "def __getattr__(name): return 1\ndef label"),
            PRODUCT + "#" * witness.MAX_WITNESS_OUTPUT_BYTES,
            "invalid syntax!", "",
        ):
            with self.subTest(change=modified[:60]):
                self.assertIsNone(self.recover(NESTED, root=self.fresh(modified)))
        with patch.dict(sys.modules, {"directory": None}):
            self.assertIsNone(self.recover(NESTED))

    def test_local_import_precedence_and_hooks_are_not_assumed(self) -> None:
        for shadow in (
            "asyncio.py", "asyncio/__init__.py", "asyncio.pyc", "src/asyncio.py",
            "tests/asyncio.py", "tests/_witness/asyncio.py", "tests/directory.py", "directory/__init__.py",
            "src/directory.py", "tests/__init__.py", "conftest.py", "pytest.ini", "pyproject.toml",
            "tests/pytest.toml", "tests/_witness/.pytest.toml", "tests/conftest.py",
        ):
            with self.subTest(shadow=shadow):
                root = self.fresh()
                path = root / shadow
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('[tool.pytest.ini_options]\npythonpath = ["extra"]\n', encoding="utf-8")
                self.assertIsNone(self.recover(MODULE, root=root))

    def test_no_symlink_or_dangling_collision(self) -> None:
        other = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        try:
            (other / "directory.py").symlink_to(self.root / "directory.py")
            (self.root / "asyncio.py").symlink_to(other / "absent.py")
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        self.assertIsNone(self.recover(NESTED, root=other))
        self.assertIsNone(self.recover(NESTED))
