"""Whole source and check panels are not prior user prose in FrameFit5."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from kernel_stateframe_action_ledger import build_action_context
from kernel_stateframe_framefit5 import MAX_CONTEXT_BYTES, build_typed_state


class _Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        event = {"kind": kind, **fields}
        self.events.append(event)
        return event


def _typed_state(messages, root: Path, journal: _Journal):
    context = build_action_context(messages, workspace_root=root, journal=journal)
    context["journal_receipt_records"] = []
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=root, task_row={}),
        journal=journal,
        binding=lambda: {},
    )
    return build_typed_state(messages, context, runtime)


def test_whole_engine_source_and_check_output_do_not_end_typed_state(tmp_path):
    source_a = "[Current source: package/a.py]\n" + "a" * 20_000
    source_b = "[Current source: tests/test_b.py]\n" + "b" * 20_000
    check_output = "[Public check output] exit=1\n" + "failure " * 1_000
    prior_context = ["older human note", "newer human note"]
    messages = [
        {"role": "system", "content": "Synthetic request."},
        {"role": "user", "content": "Task: preserve the newest typed context."},
        {"role": "user", "content": prior_context[0]},
        {"role": "user", "content": source_a},
        {"role": "user", "content": source_b},
        {"role": "user", "content": check_output},
        {"role": "user", "content": prior_context[1]},
        {"role": "assistant", "content": "Continue."},
    ]
    journal = _Journal()

    frame = _typed_state(messages, tmp_path, journal)

    assert [row["content"] for row in frame["prior_user_context"]] == prior_context
    assert not any(event["kind"] == "framefit_prior_context_degraded"
                   for event in journal.events)


def test_over_limit_prior_context_keeps_newest_and_journals_degrade(tmp_path):
    old_context = "o" * 10_000
    recent_context = "n" * (MAX_CONTEXT_BYTES - 7_000)
    messages = [
        {"role": "system", "content": "Synthetic request."},
        {"role": "user", "content": "Task: preserve the newest typed context."},
        {"role": "user", "content": old_context},
        {"role": "user", "content": recent_context},
        {"role": "assistant", "content": "Continue."},
    ]
    journal = _Journal()

    frame = _typed_state(messages, tmp_path, journal)

    assert [row["content"] for row in frame["prior_user_context"]] == [recent_context]
    events = [event for event in journal.events
              if event["kind"] == "framefit_prior_context_degraded"]
    assert len(events) == 1
    assert events[0]["dropped_message_count"] == 1
    assert events[0]["dropped_bytes"] == len(old_context.encode("utf-8"))
