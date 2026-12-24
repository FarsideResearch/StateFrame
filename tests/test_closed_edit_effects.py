"""Effects of a closed edit are recognized through the one shared set of edit tools."""
from __future__ import annotations

import ast
import pathlib

from stateframe.engine import kernel_edit_tool_names as names

ENGINE = pathlib.Path(__file__).resolve().parents[1] / "src" / "stateframe" / "engine"


def test_closed_edit_effects_use_the_shared_edit_tool_set() -> None:
    """The continuation evidence names no list of its own: it asks for the shared set, which holds them all."""
    tree = ast.parse((ENGINE / "kernel_continuation_evidence.py").read_text(encoding="utf-8"))
    asked = [node for node in ast.walk(tree) if isinstance(node, ast.Compare)
             and ast.unparse(node) == "effect.tool in EDIT_TOOL_NAMES"]
    assert len(asked) == 1
    assert names.EDIT_TOOL_NAMES >= names.PROTOCOL_EDIT_TOOL_NAMES | {
        "edit", "insert_before", "replace", "replace_module", "str_replace", "write"}
