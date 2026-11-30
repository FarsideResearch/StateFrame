"""Public boundary material keeps working when a task ships non-Python public files.

A T22 run's public row lists TASK.md beside the product sources. Every non-.py path
used to raise "unsafe public boundary path", which aborted the whole boundary bundle.
"""
from __future__ import annotations

import ast

import pytest

from kernel_boundary_checks import _function_parameter_shapes, public_material_from_row

PRODUCT = "def total(values):\n    return sum(values)\n"
TEST = "from shop.cart import total\n\n\ndef test_total():\n    assert total([1, 2]) == 3\n"


def _row(files):
    return {"brief": "Totals must add up.", "files": files,
            "public_tests": {"tests/test_cart.py": TEST}}


def test_non_python_public_files_are_skipped_not_fatal():
    _brief, sources, tests = public_material_from_row(_row({
        "TASK.md": {"parent_src": "# Checkout discrepancies\n"},
        "pyproject.toml": {"parent_src": "[project]\nname = 'shop'\n"},
        "shop/cart.py": {"parent_src": PRODUCT},
    }))
    assert sources == {"shop/cart.py": PRODUCT}
    assert "tests/test_cart.py" in tests


@pytest.mark.parametrize("path", [
    "../escape.md", "/etc/passwd.md", "C:/task/TASK.md", "./TASK.md", "a/../b.md",
    "hidden/notes.py", "oracle/fix.py", ".private/x.py", "grader.py/../x.md",
])
def test_unsafe_paths_still_refuse(path):
    with pytest.raises(ValueError, match="unsafe public boundary path"):
        public_material_from_row(_row({path: {"parent_src": "x = 1\n"},
                                       "shop/cart.py": {"parent_src": PRODUCT}}))


def test_large_module_parameter_shapes_index_class_owners_once(monkeypatch):
    walk = ast.walk
    walks = []

    def counted_walk(tree):
        walks.append(tree)
        return walk(tree)

    monkeypatch.setattr(ast, "walk", counted_walk)
    source = "".join(f"def action_{index}(value): pass\n" for index in range(330))
    source += ("class Cart:\n"
               "    def __init__(self, item, /, *, count): pass\n"
               "    async def save(self, value, *, flush): pass\n")
    shapes = _function_parameter_shapes({"shop/cart.py": source})

    assert len(walks) == 2
    assert len(shapes) == 333
    assert shapes["shop.cart.action_329"]["positional"] == ("value",)
    assert shapes["shop.cart.Cart"] == shapes["shop.cart.Cart.__init__"] == {
        "posonly": ("item",), "positional": (), "keyword_only": ("count",),
    }
    assert shapes["shop.cart.Cart.save"] == {
        "posonly": (), "positional": ("value",), "keyword_only": ("flush",),
    }


@pytest.mark.parametrize("brief", [
    "Call the read/write API exactly once.",
    "Keep URLs intact and document the result in docs/contract.md",
    "1. Open app/cart.py.\n2. Preserve the supplied total.",
    "The /cart endpoint must preserve the total.\nSee docs/contracts.md",
])
def test_inline_brief_with_slash_reaches_compiler_unchanged(tmp_path, monkeypatch, brief):
    import kernel_boundary_checks as boundary

    monkeypatch.setenv("STATEFRAME_BOUNDARY_CHECKS", "on")
    monkeypatch.setattr(boundary._Compiler, "compile", lambda self: self.brief)
    row = _row({"shop/cart.py": {"parent_src": PRODUCT}})
    row["brief"] = brief
    assert boundary.compile_boundary_bundle(row, root=tmp_path) == brief


def test_public_brief_file_reference_resolves_only_inside_workspace(tmp_path, monkeypatch):
    import kernel_boundary_checks as boundary

    monkeypatch.setenv("STATEFRAME_BOUNDARY_CHECKS", "on")
    monkeypatch.setattr(boundary._Compiler, "compile", lambda self: self.brief)
    docs = tmp_path / "public notes"
    docs.mkdir()
    (docs / "task.md").write_text("Read the public value.", encoding="utf-8")
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "task.md").write_text("private text", encoding="utf-8")
    for raw, expected in [("public notes/task.md", "Read the public value."),
                          ("missing.md", ""), ("hidden/task.md", "")]:
        row = _row({"shop/cart.py": {"parent_src": PRODUCT}})
        row.update(task_id=raw, brief=raw)
        assert boundary.compile_boundary_bundle(row, root=tmp_path) == expected
