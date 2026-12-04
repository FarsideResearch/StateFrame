"""Spec-first-on-red addendum: switch, system-message insertion, idempotence, journal event."""
from __future__ import annotations

import copy

import pytest

import kernel_project_instructions as project_slot
import kernel_spec_first_red as sfr


def _block(text: str = "Run make test before committing.") -> str:
    # Same framing the host slot renders, built through the real renderer so split_block recognises it.
    return project_slot.SEPARATOR + project_slot.render(
        {"text": text, "sha256": "a" * 64, "source": "CLAUDE.md"})


class FakeJournal:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def emit(self, name: str, **fields: object) -> None:
        self.calls.append((name, fields))


def test_default_is_off() -> None:
    assert sfr.mode({}) == "off"
    assert sfr.enabled({}) is False


def test_on_enables_and_is_case_insensitive() -> None:
    assert sfr.mode({sfr.MODE_ENV: "on"}) == "on"
    assert sfr.enabled({sfr.MODE_ENV: " ON "}) is True
    assert sfr.enabled({sfr.MODE_ENV: "off"}) is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "enabled", "auto"])
def test_bad_value_raises(value: str) -> None:
    with pytest.raises(ValueError, match="STATEFRAME_SPEC_FIRST_RED must be off or on"):
        sfr.mode({sfr.MODE_ENV: value})
    with pytest.raises(ValueError):
        sfr.enabled({sfr.MODE_ENV: value})


def test_addendum_is_exact_constant() -> None:
    assert sfr.ADDENDUM.startswith("[Spec-first on red] When a test fails, before your next edit")
    assert sfr.ADDENDUM.count("\n") == 5  # header + four spec lines + closing paragraph
    assert "spec says: <the issue sentence that governs this behavior>\n" in sfr.ADDENDUM
    assert "fix side: <code | test> because" in sfr.ADDENDUM
    assert sfr.ADDENDUM.endswith("and re-run the full suite after the fix.")
    assert "—" not in sfr.ADDENDUM  # no em-dashes


def test_apply_adds_addendum_once_and_is_idempotent() -> None:
    messages = [{"role": "system", "content": "engine rules"}, {"role": "user", "content": "task"}]
    once = sfr.apply(messages)
    assert once[0]["content"] == "engine rules\n" + sfr.ADDENDUM
    assert once[1] is not messages[1] and once[1] == messages[1]
    twice = sfr.apply(once)
    assert twice == once
    assert twice[0]["content"].count(sfr.ADDENDUM) == 1


def test_apply_does_not_mutate_input() -> None:
    messages = [{"role": "system", "content": "engine rules"}, {"role": "user", "content": "task"}]
    snapshot = copy.deepcopy(messages)
    result = sfr.apply(messages)
    assert messages == snapshot
    assert result is not messages
    assert result[0] is not messages[0]


def test_project_instructions_block_stays_last() -> None:
    content = "engine rules" + _block()
    result = sfr.apply([{"role": "system", "content": content}])
    text = str(result[0]["content"])
    engine, block = project_slot.split_block(text)
    assert block == _block()
    assert engine == "engine rules\n" + sfr.ADDENDUM
    assert text.index(sfr.ADDENDUM) < text.index(project_slot.HEADER)
    assert text.endswith("project-instructions>>>")
    assert text.count(sfr.ADDENDUM) == 1


def test_project_block_idempotent_with_addendum_present() -> None:
    content = "engine rules" + _block()
    once = sfr.apply([{"role": "system", "content": content}])
    assert sfr.apply(once) == once


def test_no_system_message_returns_unchanged_copy() -> None:
    messages = [{"role": "user", "content": "task"}]
    result = sfr.apply(messages)
    assert result == messages
    assert result is not messages
    assert result[0] is not messages[0]


def test_non_system_messages_byte_identical() -> None:
    messages = [
        {"role": "system", "content": "engine"},
        {"role": "user", "content": "u é text"},
        {"role": "assistant", "content": "a", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "t", "tool_call_id": "1"},
    ]
    result = sfr.apply(messages)
    assert result[1:] == messages[1:]
    assert [m["role"] for m in result] == [m["role"] for m in messages]


def test_only_first_system_message_is_touched() -> None:
    messages = [
        {"role": "system", "content": "engine"},
        {"role": "system", "content": "second"},
    ]
    result = sfr.apply(messages)
    assert result[1] == messages[1]


def test_off_switch_leaves_composed_unchanged_in_hook_path() -> None:
    # Mirrors the runtime hook: the apply/emit pair only runs when enabled() is True.
    composed = [{"role": "system", "content": "engine"}, {"role": "user", "content": "task"}]
    before = copy.deepcopy(composed)
    if sfr.enabled({}):  # pragma: no cover - default off
        composed = sfr.apply(composed)
    assert composed == before


def test_emit_applied_once_per_journal() -> None:
    journal = FakeJournal()
    assert sfr.emit_applied(journal) is True
    assert sfr.emit_applied(journal) is False
    assert sfr.emit_applied(journal) is False
    assert len(journal.calls) == 1
    name, fields = journal.calls[0]
    assert name == sfr.EVENT == "spec_first_red_applied"
    assert fields == {"producer": "kernel_spec_first_red", "bytes": len(sfr.ADDENDUM), "dispatch": False}


def test_emit_applied_separate_journals_each_emit_once() -> None:
    first, second = FakeJournal(), FakeJournal()
    sfr.emit_applied(first)
    sfr.emit_applied(second)
    sfr.emit_applied(second)
    assert len(first.calls) == 1
    assert len(second.calls) == 1


def test_emit_applied_without_emit_is_noop() -> None:
    assert sfr.emit_applied(None) is False
    assert sfr.emit_applied(object()) is False


def test_emit_applied_unhashable_journal_falls_back_to_id() -> None:
    class UnhashableJournal(FakeJournal):
        __hash__ = None  # type: ignore[assignment]

    journal = UnhashableJournal()
    assert sfr.emit_applied(journal) is True
    assert sfr.emit_applied(journal) is False
    assert len(journal.calls) == 1
