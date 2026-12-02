"""Guards that keep the final-delivery import check from disturbing the turn loop.

- A repeated done must not close a non-edit step (that adds a loop boundary and
  moves the unbounded no-progress stall off its request boundary).
- A rendered visible-check cue is recognized exactly, so the working-set snapshot
  can skip it between the newest user turn and the exchange.
- Checkpoints copy Python sources from the bound product files, never data or binaries.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import kernel_final_delivery_import as fdi
from kernel_visible_refresh import ProductFrame, VisibleFailure, is_cue_message


def _runtime(pending):
    return SimpleNamespace(step_ledger=SimpleNamespace(pending=pending))


@pytest.mark.parametrize(("pending", "expected"), [
    (None, False),
    ({"tool": "done"}, False),
    ({"tool": "read"}, False),
    ({"tool": "run_tests"}, False),
    ({"tool": "str_replace"}, True),
    ({"tool": "file_delete"}, True),
    ({"tool": "shell"}, True),
])
def test_only_a_pending_edit_is_closed_before_done(pending, expected):
    assert fdi._pending_step_edits(_runtime(pending)) is expected


def test_no_step_ledger_means_nothing_to_close():
    assert fdi._pending_step_edits(SimpleNamespace()) is False


def test_close_before_done_leaves_a_repeated_done_step_open(monkeypatch):
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.delenv("STATEFRAME_STATIC_DELIVERY_CHECK", raising=False)
    closed = []
    runtime = _runtime({"tool": "done"})
    runtime.close_step = lambda messages: closed.append(messages)
    assert fdi.close_before_done(runtime, [], 3) is None
    assert closed == []


def test_close_before_done_settles_a_same_response_edit(monkeypatch):
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.delenv("STATEFRAME_STATIC_DELIVERY_CHECK", raising=False)
    closed = []
    runtime = _runtime({"tool": "str_replace"})
    runtime.close_step = lambda messages: closed.append(messages)
    fdi.close_before_done(runtime, [], 3)
    assert closed == [[]]


def test_rendered_cue_is_recognized_exactly():
    failure = VisibleFailure("tests/test_active.py", ProductFrame("pkg/active.py", 1),
                             "<not reported>", "<not reported>")
    assert is_cue_message({"role": "user", "content": failure.cue})
    unowned = VisibleFailure("tests/test_a.py::test_b", None, "1", "2")
    assert is_cue_message({"role": "user", "content": unowned.cue})


@pytest.mark.parametrize("message", [
    {"role": "assistant", "content": "Visible test t failed. Observed a; expected b. Product owner: x. "
                                     "Repair this product behavior, then rerun the visible checks."},
    {"role": "user", "content": "The final-delivery import and visible-test collection check failed."},
    {"role": "user", "content": "Visible test t failed. Observed a; expected b. Product owner: x. "
                                "Repair this product behavior, then rerun the visible checks.",
     "_request_budget_section": "optional"},
    {"role": "user", "content": "prefix Visible test t failed. Observed a; expected b. Product owner: x. "
                                "Repair this product behavior, then rerun the visible checks."},
    "not a message",
])
def test_other_messages_are_not_cues(message):
    assert not is_cue_message(message)


def test_checkpoint_bound_files_are_python_sources_only():
    assert fdi._CHECKPOINT_SOURCE_SUFFIXES == frozenset({".py", ".pyi"})
