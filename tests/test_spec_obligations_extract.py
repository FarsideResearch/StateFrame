"""Contract tests for model-assisted spec obligation extraction."""
from __future__ import annotations

import json
import math

import pytest

from stateframe.engine import kernel_spec_obligations as spec


class Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


def _row(
    identifier: str = "O1",
    clause: str | int = "intro",
    obligation: str = "The service must retain the value.",
    check: str = "Assert the saved value is unchanged.",
    *,
    depends_on: tuple[str, ...] = (),
    files: tuple[str, ...] = (),
) -> dict[str, object]:
    return {
        "id": identifier,
        "clause": clause,
        "obligation": obligation,
        "check": check,
        "depends_on": list(depends_on),
        "files": list(files),
    }


def test_enabled_is_default_off_and_reads_the_requested_switch() -> None:
    assert spec.enabled({}) is False
    assert spec.enabled({"STATEFRAME_SPEC_OBLIGATIONS": "on"}) is True
    assert spec.enabled({"STATEFRAME_SPEC_OBLIGATIONS": "OFF"}) is False
    with pytest.raises(ValueError, match="STATEFRAME_SPEC_OBLIGATIONS"):
        spec.enabled({"STATEFRAME_SPEC_OBLIGATIONS": "sometimes"})


def test_parse_keeps_dependencies_and_files_and_round_trips() -> None:
    journal = Journal()
    payload = [
        _row("O7", "1", depends_on=("O9",), files=("src/a.py",)),
        _row("O9", "2", files=("tests/test_a.py",)),
    ]

    result = spec.extract_spec_obligations(
        "1. The service must retain alpha.\n2. The service must retain beta.",
        call=lambda _prompt, _max_tokens: json.dumps(payload),
        window=4096,
        cap=512,
        journal=journal,
    )

    assert result[0].id == "O1"
    assert result[1].id == "O2"
    assert result[0].depends_on == ("O2",)
    assert result[0].files == ("src/a.py",)
    assert result[1].files == ("tests/test_a.py",)
    assert spec.SpecObligation.from_dict(result[0].to_dict()) == result[0]
    assert journal.events[-1][0] == "spec_obligations_extract"
    assert journal.events[-1][1]["count"] == 2
    assert journal.events[-1][1]["coverage"] == {"1": 1, "2": 1}


def test_task_runtime_emit_journal_records_extraction_event() -> None:
    class EmitJournal:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, object]]] = []

        def emit(self, kind: str, **fields: object) -> None:
            self.events.append((kind, fields))

    journal = EmitJournal()
    state: dict[str, object] = {}
    result = spec.extract_spec_obligations(
        "1. Preserve the receipt.",
        call=lambda _prompt, _max_tokens: json.dumps([{
            **_row(clause="1", obligation="Preserve the receipt."),
            "source": {"quote": "1. Preserve the receipt.", "clause": "1"},
            "why": "Callers rely on the receipt.", "kind": "persistence",
        }]),
        window=4096,
        cap=512,
        journal=journal,
        state=state,
    )

    assert result and journal.events[0][0] == "spec_obligations_extract"
    assert journal.events[0][1]["outcome"] == "model"
    assert state[spec.STATE_KEY].sha256 == spec.spec_record("1. Preserve the receipt.")["sha256"]


def test_numeric_clause_values_are_normalized_to_strings() -> None:
    journal = Journal()

    result = spec.extract_spec_obligations(
        "1. The service must retain the value.",
        call=lambda _prompt, _max_tokens: json.dumps([_row("O9", 1)]),
        window=4096,
        cap=512,
        journal=journal,
    )

    assert result[0].id == "O1"
    assert result[0].clause == "1"


def test_parse_failure_retries_once_before_accepting_valid_response() -> None:
    journal = Journal()
    replies = iter(("not json", json.dumps([_row()])))
    calls: list[tuple[str, int]] = []

    result = spec.extract_spec_obligations(
        "The service must retain the value.",
        call=lambda prompt, max_tokens: (calls.append((prompt, max_tokens)), next(replies))[1],
        window=4096,
        cap=512,
        journal=journal,
    )

    assert len(calls) == 2
    assert "previous response was not a valid JSON array" in calls[1][0]
    for prompt, max_tokens in calls:
        input_tokens = math.ceil(len(prompt.encode("utf-8")) / 4)
        assert max_tokens == min(512, 4096 - input_tokens - 512)
    assert result[0].obligation == "The service must retain the value."
    assert journal.events[-1][1]["outcome"] == "model"


def test_two_parse_failures_fall_back_to_seed_sentences() -> None:
    journal = Journal()
    calls: list[str] = []

    result = spec.extract_spec_obligations(
        "The service must preserve the original receipt.",
        call=lambda prompt, _max_tokens: (calls.append(prompt), "broken")[1],
        window=4096,
        cap=512,
        journal=journal,
    )

    assert len(calls) == 2
    assert result
    assert any("preserve the original receipt" in item.obligation for item in result)
    assert journal.events[-1][1]["outcome"] == "seed_fallback"


def test_seed_clause_mapping_uses_utf8_byte_offsets() -> None:
    journal = Journal()
    calls: list[str] = []

    result = spec.extract_spec_obligations(
        "Context: 🌊\n\n10. The service must preserve the original receipt.",
        call=lambda prompt, _max_tokens: (calls.append(prompt), "broken")[1],
        window=4096,
        cap=512,
        journal=journal,
    )

    assert len(calls) == 2
    assert any(item.clause == "10" for item in result)


def test_budget_uses_input_estimate_and_reserves_512_tokens() -> None:
    journal = Journal()
    seen: list[tuple[str, int]] = []

    spec.extract_spec_obligations(
        "The service must retain the value.",
        call=lambda prompt, max_tokens: (seen.append((prompt, max_tokens)), json.dumps([_row()]))[1],
        window=4096,
        cap=900,
        journal=journal,
    )

    prompt, max_tokens = seen[0]
    input_tokens = math.ceil(len(prompt.encode("utf-8")) / 4)
    assert input_tokens <= 48_000
    assert max_tokens == min(900, 4096 - input_tokens - 512)


def test_missing_clauses_are_reasked_and_any_still_missing_use_source_sentence() -> None:
    journal = Journal()
    prompts: list[str] = []
    responses = iter((
        json.dumps([_row("O1", "1", "The service must keep alpha.")]),
        json.dumps([_row("O2", "2", "The service must reject beta.")]),
    ))
    task = (
        "1. The service must keep alpha.\n"
        "2. The service must reject beta.\n"
        "10. The service must preserve gamma."
    )

    result = spec.extract_spec_obligations(
        task,
        call=lambda prompt, _max_tokens: (prompts.append(prompt), next(responses))[1],
        window=4096,
        cap=512,
        journal=journal,
    )

    assert len(prompts) == 2
    assert "clause 10 has no obligation" in prompts[1]
    assert any(item.clause == "10" and item.obligation == "10. The service must preserve gamma." for item in result)
    assert journal.events[-1][1]["coverage"] == {"1": 1, "2": 1, "10": 1}


def test_numbered_source_clauses_prevent_silent_empty_result() -> None:
    journal = Journal()
    task = "10. The service must keep the durable value."

    result = spec.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: "not json",
        window=4096,
        cap=512,
        journal=journal,
    )

    assert result
    assert result[0].clause == "10"
    assert journal.events[-1][1]["count"] == 1
    assert journal.events[-1][1]["coverage"] == {"10": 1}


def test_valid_empty_array_uses_a_source_sentence_and_journals_it() -> None:
    journal = Journal()

    result = spec.extract_spec_obligations(
        "Preserve the user's value. Keep the current response shape.",
        call=lambda _prompt, _max_tokens: "[]",
        window=4096,
        cap=512,
        journal=journal,
    )

    assert len(result) == 1
    assert result[0].obligation == "Preserve the user's value."
    assert journal.events[-1][1]["outcome"] == "source_sentence_fallback"


def test_empty_task_is_logged_and_journaled_without_calling_model(caplog) -> None:
    journal = Journal()
    calls: list[str] = []

    with caplog.at_level("WARNING"):
        result = spec.extract_spec_obligations(
            "  ",
            call=lambda prompt, _max_tokens: (calls.append(prompt), "[]")[1],
            window=4096,
            cap=512,
            journal=journal,
        )

    assert result == ()
    assert calls == []
    assert journal.events[-1][1] == {"outcome": "empty", "count": 0, "coverage": {}}
    assert "empty task text" in caplog.text


def test_oversized_input_never_reaches_the_model_call() -> None:
    journal = Journal()
    calls: list[str] = []
    task = "The service must preserve " + ("durable-value " * 14_000) + "."

    result = spec.extract_spec_obligations(
        task,
        call=lambda prompt, _max_tokens: (calls.append(prompt), "[]")[1],
        window=65_536,
        cap=40_000,
        journal=journal,
    )

    assert not calls
    assert result
    assert journal.events[-1][1]["outcome"] == "input_over_budget"


def test_repo_paths_mentioned_in_obligation_are_added_when_present(tmp_path) -> None:
    journal = Journal()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "account.py").write_text("value = 1\n", encoding="utf-8")
    row = _row(obligation="Update src/account.py so the service must preserve the value.")

    result = spec.extract_spec_obligations(
        "The service must preserve the value.",
        call=lambda _prompt, _max_tokens: json.dumps([row]),
        window=4096,
        cap=512,
        journal=journal,
        repo_root=tmp_path,
    )

    assert result[0].files == ("src/account.py",)
