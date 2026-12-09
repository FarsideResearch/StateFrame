"""The first refusal of an edit to a protected original test carries one alternative hint."""
from __future__ import annotations

from pathlib import Path

from probes import react_repair as rr
from kernel_edit_refusal_codes import RefusalCode, classify_legacy_refusal
from kernel_protected_test_hint import PROTECTED_TEST_HINT, first_refusal_hint, with_first_refusal_hint

BASE = "NOT_EDITABLE: protected public test paths are immutable"


def test_hint_text_is_exact_and_task_neutral():
    assert PROTECTED_TEST_HINT == (
        "This test is protected. If the task changes the behavior this original test encodes, leave it as is: "
        "it is expected to fail for that reason. Continue implementing the remaining product requirements.")


def test_first_refusal_carries_the_hint_and_keeps_the_leading_wording():
    seen: set[str] = set()
    text = with_first_refusal_hint(BASE, seen, "/w/tests/test_a.py")
    assert text == BASE + " " + PROTECTED_TEST_HINT
    assert text.startswith(BASE)


def test_second_refusal_on_the_same_path_has_no_hint():
    seen: set[str] = set()
    with_first_refusal_hint(BASE, seen, "/w/tests/test_a.py")
    assert with_first_refusal_hint(BASE, seen, "/w/tests/test_a.py") == BASE


def test_another_paths_first_refusal_has_the_hint():
    seen: set[str] = set()
    with_first_refusal_hint(BASE, seen, "/w/tests/test_a.py")
    assert with_first_refusal_hint(BASE, seen, "/w/tests/test_b.py").endswith(PROTECTED_TEST_HINT)


def test_runs_do_not_share_state():
    assert first_refusal_hint(set(), "/w/tests/test_a.py") == PROTECTED_TEST_HINT
    assert first_refusal_hint(set(), "/w/tests/test_a.py") == PROTECTED_TEST_HINT


def test_without_run_state_the_text_is_unchanged():
    assert with_first_refusal_hint(BASE, None, "/w/tests/test_a.py") == BASE


def test_classification_is_still_not_editable_with_the_hint():
    for text in (BASE + " " + PROTECTED_TEST_HINT,
                 "insert_before REJECTED: protected public test paths are immutable " + PROTECTED_TEST_HINT):
        assert classify_legacy_refusal(text) is RefusalCode.NOT_EDITABLE


def test_insert_before_refusal_hints_once_per_path(tmp_path: Path):
    protected = tmp_path / "tests" / "test_a.py"
    protected.parent.mkdir()
    protected.write_text("def test_a():\n    pass\n")
    other = tmp_path / "tests" / "test_b.py"
    other.write_text("def test_b():\n    pass\n")
    paths = {str(protected), str(other)}
    seen: set[str] = set()

    def refuse(path):
        return rr._apply_revision_bound_insertion(
            path, "x = 1\n", None, root=tmp_path, protected_paths=paths, protected_hint_seen=seen)

    leading = "insert_before REJECTED: protected public test paths are immutable"
    assert refuse(protected) == leading + " " + PROTECTED_TEST_HINT
    assert refuse(protected) == leading
    assert refuse(other) == leading + " " + PROTECTED_TEST_HINT


def test_insert_before_refusal_is_unchanged_without_hint_state(tmp_path: Path):
    protected = tmp_path / "test_a.py"
    protected.write_text("def test_a():\n    pass\n")
    reply = rr._apply_revision_bound_insertion(
        protected, "x = 1\n", None, root=tmp_path, protected_paths={str(protected)})
    assert reply == "insert_before REJECTED: protected public test paths are immutable"


def test_unprotected_path_is_not_refused_with_the_hint(tmp_path: Path):
    plain = tmp_path / "mod.py"
    plain.write_text("x = 1\n")
    seen: set[str] = set()
    reply = rr._apply_revision_bound_insertion(
        plain, "", None, root=tmp_path, protected_paths=set(), protected_hint_seen=seen)
    assert PROTECTED_TEST_HINT not in reply and not seen
