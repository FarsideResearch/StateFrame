"""The selector recovery path must leave the native call and its result adjacent."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from kernel_stateframe_f4 import latest_complete_tool_exchange
from kernel_tool_reply import tool_reply_for_call
from probes import react_repair


def test_native_selector_error_branch_does_not_append_messages():
    # Like test_react_repair_read_dispatch, inspect the dispatcher rather than a
    # hand-coded copy of the controller. The fallthrough delivers the tool reply.
    tree = ast.parse(Path(react_repair.__file__).read_text(encoding="utf-8"))
    (work,) = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "work"
    ]
    (branch,) = [
        n
        for n in ast.walk(work)
        if isinstance(n, ast.If)
        and any(
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "_selector_error_repair_note"
            for stmt in n.body
        )
    ]

    class NativeCalls(ast.NodeVisitor):
        def visit_If(self, node):
            if isinstance(node.test, ast.Name) and node.test.id == "tool_call_id":
                for child in node.body:
                    self.visit(child)
            else:
                self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "append":
                owner = node.func.value
                assert not (isinstance(owner, ast.Name) and owner.id == "msgs"), (
                    "the selector branch must not append a message before the native result"
                )
            self.generic_visit(node)

    NativeCalls().visit(branch)


@pytest.mark.parametrize("trigger", ["APPLIED", "REJECTED"])
def test_selector_note_eligibility_and_exchange(tmp_path, trigger):
    path = "tests/test_case.py"
    receipt = {"kind": "edit", "result_class": trigger, "scope": [path], "turn": 1}
    owner = SimpleNamespace(root=tmp_path, _receipts=[receipt])
    note = react_repair._selector_error_repair_note
    assert note(owner, "tests/test_other.py::missing", 2) is None
    selector = path + "::missing"
    hint = note(owner, selector, 2)
    assert note(owner, selector, 3) is None
    if trigger != "APPLIED":
        assert hint is None
        return
    assert hint
    call = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "c",
                "type": "function",
                "function": {"name": "run_tests", "arguments": "{}"},
            }
        ],
    }
    tool = tool_reply_for_call([call], "c", "pytest exit 4")
    advice = {"role": "user", "content": hint}
    assert latest_complete_tool_exchange([call, advice, tool]) is None
    assert latest_complete_tool_exchange([call, tool, advice]) == (call, tool)
    assert latest_complete_tool_exchange([call, tool, tool]) is None
    assert (
        latest_complete_tool_exchange([call, {**tool, "tool_call_id": "other"}]) is None
    )
