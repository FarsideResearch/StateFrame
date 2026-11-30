"""Keep live file reads single-pass in the repair loop."""
from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPAIR_SOURCE = ROOT / "src/stateframe/engine/probes/react_repair.py"


def test_read_action_dispatches_live_file_read_once():
    tree = ast.parse(REPAIR_SOURCE.read_text(encoding="utf-8"))
    work = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "work"
    )
    read_branches = [
        node for node in ast.walk(work)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Call)
        and isinstance(node.test.func, ast.Attribute)
        and isinstance(node.test.func.value, ast.Name)
        and node.test.func.value.id == "line"
        and node.test.func.attr == "startswith"
        and node.test.args
        and isinstance(node.test.args[0], ast.Constant)
        and node.test.args[0].value == "read "
    ]
    assert len(read_branches) == 1, "expected one native read action branch"

    live_reads = [
        node for statement in read_branches[0].body for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dispatch_live_read"
    ]
    assert len(live_reads) == 1, (
        "a successful read must not dispatch the same file a second time"
    )
