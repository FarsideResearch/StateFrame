"""What a shell call leaves behind decides whether later calls of the same reply run, and how they are proven."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
from kernel_continuation_state import ContinuationError
from kernel_native_effect_chain import OrderedSources
from kernel_native_prefix import _require_failed_call_inert, argument_hash
from kernel_native_shell_calls import (
    changed_paths,
    hold_reason,
    replay_shell,
    shell_receipt,
)


def revision(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def binding(harness=(), **files: str) -> dict:
    return {"product_files": {f"{name}.py": revision(text) for name, text in files.items()},
            "harness_files": dict(harness), "policy_identity": "p"}


@pytest.mark.parametrize("result,observation,exit_code,expected", [
    ("NO_OP", "$ true\nexit 0 |", 0, None),
    ("NO_OP", "$ grep x a\nexit 1 |", 1, None),
    ("NO_OP", "started job j1: serve", None, None),
    ("APPLIED", "$ make\nexit 0 |", 0, None),
    ("APPLIED", "$ make\nexit 2 |", 2, "exit code 2"),
    ("APPLIED", "$ make", None, "exit code None"),
    ("NO_OP", "$ x\nexit -9 |", -9, "killed by signal 9 (exit code -9)"),
    ("NO_OP", "$ x\nexit 137 |", 137, "killed by signal 9 (exit code 137)"),
    ("NO_OP", "$ x\nexit 255 |", 255, None),
    ("REFUSED", "REFUSED TIMEOUT: command exceeded its wall limit", 124, "reached its time limit"),
    ("APPLIED", "REFUSED TIMEOUT: command exceeded its wall limit", 0, "time limit after it had changed"),
    ("REFUSED", "REFUSED DENIED_PROGRAM: no", None, "was refused: REFUSED DENIED_PROGRAM: no"),
    ("APPLIED", "REFUSED PROTECTED_TEST: workspace write was restored", 0, "was refused after it had changed"),
    ("NO_EXECUTION_RECEIPT", "", None, "no finished result (NO_EXECUTION_RECEIPT)"),
])
def test_only_a_state_the_model_cannot_expect_holds(result, observation, exit_code, expected):
    why = hold_reason(result, observation, {"exit_code": exit_code})
    assert why is None if expected is None else expected in why


def test_receipt_is_the_one_of_the_shell_with_the_same_result():
    wrong = [{"kind": "read", "result_class": "NO_OP"}, {"kind": "shell", "result_class": "REFUSED"}]
    right = {"kind": "shell", "result_class": "NO_OP", "exit_code": 1}
    assert shell_receipt([*wrong, None, right], "NO_OP") is right
    assert shell_receipt(wrong, "NO_OP") == {}


def record(before, after, result="APPLIED", observation="$ x\nexit 0 |"):
    return {"before_binding": before, "after_binding": after, "result": result, "observation": observation}


def receipt(*paths, exit_code=0):
    return {"exit_code": exit_code, "effects": [{"path": path, "change": "modified"} for path in paths]}


APPLIED = SimpleNamespace(status="applied")


def test_replay_returns_the_files_the_inspection_names():
    before = binding(a="1", b="1", harness={"tests/t.py": "x"})
    after = binding(a="2", b="1", harness={"tests/t.py": "y"})
    assert changed_paths(before, after) == {"a.py", "tests/t.py"}
    assert replay_shell(record(before, after), receipt("a.py", "tests/t.py", "dir"), APPLIED) == {
        "a.py", "tests/t.py"}


@pytest.mark.parametrize("change,message", [
    ({"receipt": receipt()}, "does not name"),
    ({"receipt": receipt("a.py", exit_code=3)}, "unexpected files"),
    ({"receipt": {}}, "unexpected files"),
    ({"effect": None}, "lacks an inspected effect"),
    ({"effect": SimpleNamespace(status="unknown")}, "lacks an inspected effect"),
    ({"after": {**binding(a="2"), "policy_identity": "other"}}, "lacks an inspected effect"),
    ({"after": None}, "missing resulting binding"),
    ({"result": "NO_OP"}, "without an effect changed the workspace"),
])
def test_replay_refuses_what_the_inspection_does_not_prove(change, message):
    row = record(binding(a="1"), change.get("after", binding(a="2")), change.get("result", "APPLIED"))
    with pytest.raises(ContinuationError, match=message):
        replay_shell(row, change.get("receipt", receipt("a.py")), change.get("effect", APPLIED))


# --- edits after the shell call ------------------------------------------------------------------------

@pytest.mark.parametrize("tool,args", [
    ("str_replace", {"path": "a.py", "old_str": "A = 1", "new_str": "A = 2"}),  # its new text is not recorded
    ("edit", {"path": "a.py", "function_source": "A = 2\n"}),
    ("file_create", {"path": "new.py", "content": "x"})])
def test_an_edit_of_a_file_the_shell_changed_is_refused_with_the_reason(tool, args):
    text = "A = 1\nB = 1\n"
    chain = OrderedSources([], {"sequence": 1}, {"messages": [
        {"role": "user", "content": f"[Working source: {name}.py]\n{text}"} for name in "ab"]},
        binding(a=text, b=text), final_delivery=True, edit_mode="whole_file")
    chain.changed_by_shell({"a.py", "new.py"}, binding(a="C = 1\n", b=text))
    with pytest.raises(ContinuationError, match=f"earlier shell call in this reply changed {args['path']}"):
        chain.apply(tool, args, 1, pending=True)
    assert chain.apply("str_replace", {"path": "b.py", "old_str": "A = 1", "new_str": "A = 2"}, 2,
                       pending=True) == "b.py"


def test_an_exact_edit_after_the_shell_uses_the_recorded_text():
    before, after = "A = 1\nB = 1\n", "A = 1\nB = 1\n# note\n"
    chain = OrderedSources([], {"sequence": 1}, {"messages": []}, binding(a=before), final_delivery=True,
                           edit_mode="whole_file", shell_sources={revision(after): after})
    chain.changed_by_shell({"a.py"}, binding(a=after))
    assert chain.apply("str_replace", {"path": "a.py", "old_str": "A = 1", "new_str": "A = 2"}, 1,
                       pending=True) == "a.py"
    assert chain.texts["a.py"] == "A = 2\nB = 1\n# note\n"
    # Not there once: nothing is planned, and the edit tool refuses it with the current text.
    assert chain.apply("str_replace", {"path": "a.py", "old_str": "= ", "new_str": "x"}, 2, pending=True) == "a.py"
    assert chain.texts["a.py"] == "A = 2\nB = 1\n# note\n"
    with pytest.raises(ContinuationError, match="read the file and send this edit again"):
        chain.apply("edit", {"path": "a.py", "function_source": "A = 3\n"}, 3, pending=True)


# --- a failed lookup or check before the shell call ----------------------------------------------------

def failed(**changes) -> None:
    now, args = binding(a="1"), {"path": "a.py"}
    effect = changes.pop("effect", SimpleNamespace(status="not_applied", tool="read"))
    row = {"tool": "read", "result": "REJECTED", "arguments_hash": argument_hash(args), "continuation_id": "i",
           "continuation_effect_id": "e", "before_binding": now, "after_binding": now, **changes}
    _require_failed_call_inert(
        effect, {"sequence": 1, "origin_response_event_id": "r"}, {"sequence": 2},
        {"sequence": 3, "tool_call_id": "c", "result": row["result"], "origin_response_event_id": "r"},
        row, "c", "read", args, now, {"intention_id": "i"})


def test_a_failed_lookup_that_changed_nothing_does_not_stop_the_reply():
    failed()
    failed(effect=None, continuation_effect_id=None, continuation_id=None)  # refused before it was dispatched


@pytest.mark.parametrize("changes", [
    {"after_binding": binding(a="2")}, {"effect": None}, {"tool": "grep"}, {"arguments_hash": "other"},
    {"effect": SimpleNamespace(status="unknown", tool="read")},
    {"effect": None, "continuation_effect_id": None, "execution_receipt_ids": ["x"]}])
def test_a_failed_lookup_without_a_settled_outcome_stops_the_reply(changes):
    with pytest.raises(ContinuationError, match="no settled outcome or changed the workspace"):
        failed(**changes)
