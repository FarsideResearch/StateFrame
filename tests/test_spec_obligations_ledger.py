"""Chunk tests for the spec-obligation append-only ledger."""
from __future__ import annotations

import copy
import subprocess

import pytest
from _sandbox_capability import require_host_user_namespace
from jsonschema import Draft202012Validator
from stateframe.engine.kernel_obligation_ledger import (
    OBLIGATIONS_TOOL,
    Ledger,
    handle_obligations_tool,
    vacuous_reason,
)


def _add(ledger: Ledger, obligation: str, **fields: object) -> str:
    result = ledger.apply({"op": "add", "obligation": obligation, **fields})
    assert result["ok"], result
    return str(result["id"])


def _ids(items: list[dict[str, object]]) -> set[str]:
    return {str(item["id"]) for item in items}


def test_hash_chain_detects_tampering_and_tool_has_no_edit_or_delete() -> None:
    class RecordingJournal:
        def __init__(self) -> None:
            self.records: list[dict[str, object]] = []

        def emit(self, name: str, **fields: object) -> None:
            self.records.append({"name": name, **fields})

    journal = RecordingJournal()
    ledger = Ledger(journal=journal)
    extracted = ledger.apply({"op": "extracted", "obligations": [
        {"id": "O1", "clause": "1", "obligation": "Preserve the public contract.", "check": "tests/test_api.py"},
    ]})
    assert extracted["ok"], extracted
    assert _add(ledger, "Keep the event history append-only.") == "O2"
    assert ledger.verify_chain()
    assert len(journal.records) == len(ledger.events)
    assert journal.records[-1]["sha256"] == ledger.events[-1]["sha256"]

    parameters = OBLIGATIONS_TOOL["function"]["parameters"]
    assert isinstance(parameters, dict)
    operations = parameters["properties"]["op"]["enum"]
    assert set(operations) == {
        "add", "split", "depend", "note", "dispute", "link", "list", "source", "supersede",
    }
    assert "delete" not in operations and "edit" not in operations

    event_count = len(ledger.events)
    assert not ledger.apply({"op": "delete", "id": "O1"})["ok"]
    assert not ledger.apply({"op": "edit", "id": "O1", "obligation": "rewritten"})["ok"]
    assert len(ledger.events) == event_count

    tampered = copy.deepcopy(ledger.to_state())
    tampered["events"][0]["obligation"] = "rewritten after the fact"
    with pytest.raises(ValueError, match="chain|hash|integrity"):
        Ledger.from_state(tampered)


def test_tool_schema_validates_every_operation_and_only_one_tool_is_exposed() -> None:
    assert OBLIGATIONS_TOOL["function"]["name"] == "obligations"
    schema = OBLIGATIONS_TOOL["function"]["parameters"]
    validator = Draft202012Validator(schema)
    operations = [
        {"op": "add", "obligation": "Implement the behavior."},
        {"op": "split", "id": "O1", "children": ["one", "two"]},
        {"op": "depend", "id": "O1", "on": []},
        {"op": "note", "text": "Approach: preserve current semantics."},
        {"op": "dispute", "id": "O1", "reason": "untestable here", "evidence": "service is absent"},
        {"op": "link", "id": "O1", "path": "src/module.py"},
        {"op": "list"},
        {"op": "list", "cursor": "1:3"},
        {"op": "source", "id": "O1"},
        {"op": "supersede", "id": "O1", "obligation": "Replace it.",
         "reason": "the contract changed", "quote": "verbatim source"},
    ]
    assert all(validator.is_valid(operation) for operation in operations)
    assert not validator.is_valid({"op": "delete", "id": "O1"})
    assert not validator.is_valid({"op": "list", "cursor": 3})
    assert not validator.is_valid({"op": "list", "cursor": "1:" + "9" * 31})
    assert not validator.is_valid({"op": "source", "id": "O1", "cursor": "1:3"})


def test_empty_tool_call_reads_the_ledger_without_recording_an_event() -> None:
    ledger = Ledger()
    _add(ledger, "Preserve existing task behavior.")
    events = copy.deepcopy(ledger.to_state())
    validator = Draft202012Validator(OBLIGATIONS_TOOL["function"]["parameters"])

    assert validator.is_valid({})
    assert handle_obligations_tool(ledger, {}) == handle_obligations_tool(ledger, {"op": "list"})
    for arguments in ({"id": "O1"}, {"cursor": "1:0"}, {"text": "add a note"}, {"op": ""}):
        assert not validator.is_valid(arguments)
        assert handle_obligations_tool(ledger, arguments)["ok"] is False
    assert ledger.to_state() == events


def test_split_parent_closes_only_after_every_child_closes() -> None:
    ledger = Ledger()
    parent = _add(ledger, "Implement durable persistence.")

    split = ledger.apply({"op": "split", "id": parent, "children": [
        {"obligation": "Persist the entry payload."},
        {"obligation": "Persist the chain digest."},
    ]})
    assert split["ok"], split
    children = [str(child) for child in split["children"]]
    assert len(children) == 2
    assert not ledger.closed(parent)

    assert ledger.apply({"op": "discharge", "id": children[0], "test": "test_payload", "green": True})["ok"]
    assert not ledger.closed(parent)
    assert ledger.apply({"op": "discharge", "id": children[1], "test": "test_digest", "green": True})["ok"]
    assert ledger.closed(parent)


def test_dispute_leaves_open_items_but_is_retained_in_final_report() -> None:
    ledger = Ledger()
    obligation_id = _add(ledger, "Verify behavior requiring the unavailable service.")

    result = ledger.apply({"op": "dispute", "id": obligation_id,
                           "reason": "blocked by the environment", "evidence": "service is offline"})
    assert result["ok"], result
    assert obligation_id not in _ids(ledger.open_items())
    assert obligation_id in _ids(ledger.final_report()["DISPUTED"])


def test_cycles_are_reported_and_open_items_put_ready_before_blocked() -> None:
    ledger = Ledger()
    first = _add(ledger, "Implement the first dependent step.")
    second = _add(ledger, "Implement the second dependent step.")
    ready = _add(ledger, "Implement an independent step.")

    assert ledger.apply({"op": "depend", "id": first, "on": second})["ok"]
    cycle_result = ledger.apply({"op": "depend", "id": second, "on": first})
    assert cycle_result["ok"]
    assert any("O1 <-> O2 cycle; pick one with depend" in cycle for cycle in ledger.cycles())
    assert any("cycle" in str(warning).lower() for warning in cycle_result.get("warnings", []))

    items = ledger.open_items()
    assert items[0]["id"] == ready and items[0]["status"] == "READY"
    assert items[1]["status"] == "BLOCKED"
    assert items[1]["blocking_ids"] == [second]

    repair = ledger.apply({"op": "depend", "id": second, "on": []})
    assert repair["ok"] and repair["warnings"] == []
    assert ledger.cycles() == []
    assert ledger.open_items()[0]["id"] == second


def test_list_returns_every_open_item_ready_first_without_frame_capping() -> None:
    ledger = Ledger()
    extracted = ledger.apply({"op": "extracted", "obligations": [
        {"id": f"O{number}", "clause": str(number // 3 + 1),
         "obligation": f"Requirement {number}.", "check": "run its focused test",
         "kind": "behavior", "depends_on": ["O1"] if number > 1 else []}
        for number in range(1, 76)
    ]})
    assert extracted["ok"], extracted
    # O1 is READY; all later rows are blocked by its unresolved dependency.
    response = ledger.apply({"op": "list"})

    assert response["ok"] is True
    assert len(response["items"]) == 75
    assert response["items"][0]["id"] == "O1"
    assert response["items"][0]["status"] == "READY"
    assert response["items"][1]["status"] == "BLOCKED"


def test_vacuous_test_requires_product_code_and_assertion() -> None:
    vacuous = "def test_O12_marker_only():\n    pass\n"
    real = (
        "from sample_product import calculate\n"
        "def test_O12_calculation():\n"
        "    assert calculate(2) == 4\n"
    )

    assert vacuous_reason(vacuous, "test_O12_marker_only") == "O12's test asserts nothing about product behavior"
    assert vacuous_reason(real, "test_O12_calculation") is None
    stdlib_only = "from math import sqrt\ndef test_O12_math_only():\n    assert sqrt(4) == 2\n"
    assert vacuous_reason(stdlib_only, "test_O12_math_only") == "O12's test asserts nothing about product behavior"


def test_progress_marker_changes_for_each_progress_kind() -> None:
    ledger = Ledger()
    markers = [ledger.progress_marker()]
    assert ledger.apply({"op": "note", "text": "record an approach"})["ok"]
    assert ledger.progress_marker() == markers[0]

    parent = _add(ledger, "Implement a coordinated operation.")
    markers.append(ledger.progress_marker())
    split = ledger.apply({"op": "split", "id": parent, "children": [
        {"obligation": "Implement the write."}, {"obligation": "Implement the verification."},
    ]})
    assert split["ok"], split
    markers.append(ledger.progress_marker())

    disputed_id = _add(ledger, "Document an environment limitation.")
    markers.append(ledger.progress_marker())
    assert ledger.apply({"op": "dispute", "id": disputed_id,
                         "reason": "untestable here", "evidence": "no service fixture"})["ok"]
    markers.append(ledger.progress_marker())

    green_id = _add(ledger, "Add a product-backed check.")
    markers.append(ledger.progress_marker())
    assert ledger.apply({"op": "discharge", "id": green_id, "test": "test_O9_behavior", "green": True})["ok"]
    markers.append(ledger.progress_marker())
    assert len(set(markers)) == len(markers)

    assert ledger.apply({"op": "regress", "id": green_id, "test": "test_O9_behavior",
                         "edit": "changed the behavior"})["ok"]
    regressed_marker = ledger.progress_marker()
    assert regressed_marker == markers[-1]
    assert ledger.apply({"op": "discharge", "id": green_id, "test": "test_O9_behavior", "green": True})["ok"]
    assert ledger.progress_marker() != regressed_marker


def test_regression_remains_open_with_edit_and_red_then_green_is_reported() -> None:
    ledger = Ledger()
    obligation_id = _add(ledger, "Keep the calculation correct.")
    test = "tests/test_O1_calculation.py::test_O1_calculation"
    assert ledger.apply({"op": "discharge", "id": obligation_id, "test": test, "green": True})["ok"]
    assert ledger.closed(obligation_id)

    edit = "changed the rounding branch"
    assert ledger.apply({"op": "regress", "id": obligation_id, "test": test, "edit": edit})["ok"]
    assert not ledger.closed(obligation_id)
    row = ledger.open_items()[0]
    assert row["regressions"] == [{"test": test, "edit": edit, "sequence": ledger.events[-1]["seq"]}]

    assert ledger.apply({"op": "discharge", "id": obligation_id, "test": test, "green": True})["ok"]
    assert ledger.closed(obligation_id)
    assert ledger.final_report()["STRONG_EVIDENCE"] == [{
        "id": obligation_id,
        "test": test,
        "edit": edit,
        "regressed_at": ledger.events[-2]["seq"],
        "green_at": ledger.events[-1]["seq"],
    }]


@pytest.mark.host_sandbox
def test_links_auto_link_existing_paths_and_note_bad_paths(tmp_path) -> None:
    require_host_user_namespace(tmp_path)
    source = tmp_path / "src" / "existing.py"
    source.parent.mkdir()
    source.write_text("value = 1\n", encoding="utf-8")
    ignored = tmp_path / "src" / "ignored.py"
    ignored.write_text("value = 2\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("src/ignored.py\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)

    ledger = Ledger(repo_root=tmp_path)
    added = ledger.apply({"op": "add", "obligation": (
        "Update src/existing.py, src/missing.py, and src/ignored.py."
    )})
    assert added["ok"], added
    assert ledger.links_for_open() == ("src/existing.py",)
    note_events = [event for event in ledger.events if event["op"] == "note"]
    assert any("src/missing.py" in str(event.get("text")) for event in note_events)
    assert any("src/ignored.py" in str(event.get("text"))
               and "ignored by Git" in str(event.get("text")) for event in note_events)

    bad = ledger.apply({"op": "link", "id": added["id"], "path": "../outside.py", "why": "bad path"})
    assert bad["ok"] and bad["linked"] is False
    assert "../outside.py" in str(bad["message"])
    assert ledger.links_for_open() == ("src/existing.py",)

    handled = handle_obligations_tool(ledger, {"op": "link", "id": added["id"], "path": "src/existing.py"})
    assert handled["ok"]


def test_to_state_from_state_round_trip_preserves_projection(tmp_path) -> None:
    (tmp_path / "module.py").write_text("value = 1\n", encoding="utf-8")
    ledger = Ledger(repo_root=tmp_path)
    root = _add(ledger, "Change module.py safely.")
    child_result = ledger.apply({"op": "split", "id": root, "children": [
        {"obligation": "Preserve module.py behavior."}, {"obligation": "Check module.py regressions."},
    ]})
    assert child_result["ok"], child_result
    assert ledger.apply({"op": "depend", "id": child_result["children"][1],
                         "on": child_result["children"][0]})["ok"]

    restored = Ledger.from_state(ledger.to_state(), repo_root=tmp_path)

    assert restored.verify_chain()
    assert restored.events == ledger.events
    assert restored.open_items() == ledger.open_items()
    assert restored.links_for_open() == ledger.links_for_open()
    assert restored.final_report() == ledger.final_report()


def test_source_and_quote_backed_supersede_are_retained_in_final_report():
    from stateframe.engine.kernel_spec_obligations import source_for_quote

    spec_text = "1. Preserve output.\n"
    source = source_for_quote(spec_text, "Preserve output.")
    assert source is not None
    ledger = Ledger(spec_text=spec_text)
    extracted = ledger.apply({"op": "extracted", "obligations": [{
        "id": "O1", "clause": "1", "obligation": "Preserve output.",
        "check": "assert the public output", "source": source, "why": "Users rely on it.",
        "kind": "behavior",
    }]})
    assert extracted["ok"], extracted
    assert ledger.apply({"op": "source", "id": "O1"})["clause"] == "1. Preserve output."

    before = len(ledger.events)
    refused = ledger.apply({"op": "supersede", "id": "O1", "obligation": "New behavior.",
                            "reason": "updated request", "quote": "not in the spec"})
    assert refused["ok"] is False
    assert len(ledger.events) == before

    result = ledger.apply({"op": "supersede", "id": "O1", "obligation": "Preserve the new output.",
                           "reason": "the request clarifies the contract",
                           "quote": "Preserve output."})
    assert result["ok"] is True and result["superseded_by"] == "O2"
    assert ledger.closed("O1")
    assert ledger.final_report()["SUPERSEDED"] == [{
        "id": "O1", "clause": "1", "obligation": "Preserve output.",
        "superseded_by": "O2", "reason": "the request clarifies the contract",
        "quote": "Preserve output.",
    }]
    assert ledger.verify_chain()


@pytest.mark.parametrize("path_exists", [True, False])
def test_generated_path_hints_do_not_choose_the_first_coding_clause(tmp_path, path_exists):
    if path_exists:
        (tmp_path / "existing.py").write_text("value = 1\n")
    rows = [
        {"id": "O1", "clause": "1", "obligation": "Provide the new public operation."},
        {"id": "O2", "clause": "2", "obligation": "Keep existing behavior.",
         "files": ["existing.py"]},
    ]
    ledger = Ledger(rows, repo_root=tmp_path)
    assert ledger.current_clause() == "1"
    assert Ledger.from_state(ledger.to_state()).current_clause() == "1"
    assert ledger.apply({"op": "note", "id": "O2", "text": "Working on this requirement."})["ok"]
    assert ledger.current_clause() == "2"


def test_deliberate_link_selects_its_clause_even_with_the_generated_reason(tmp_path):
    (tmp_path / "existing.py").write_text("value = 1\n")
    ledger = Ledger([
        {"id": "O1", "clause": "1", "obligation": "Add a public operation."},
        {"id": "O2", "clause": "2", "obligation": "Retain existing behavior."},
    ], repo_root=tmp_path)
    assert ledger.current_clause() == "1"
    assert ledger.apply({"op": "link", "id": "O2", "path": "existing.py",
                         "why": "named in the obligation"})["ok"]
    assert Ledger.from_state(ledger.to_state()).current_clause() == "2"


def test_older_automatic_links_do_not_change_focus_on_restore():
    ledger = Ledger([
        {"id": "O1", "clause": "1", "obligation": "Add a new operation."},
        {"id": "O2", "clause": "2", "obligation": "Retain existing behavior."},
    ])
    ledger._append_event("link", id="O2", path="existing.py", why="named in the obligation")
    restored = Ledger.from_state(ledger.to_state())
    assert restored.verify_chain()
    assert restored.current_clause() == "1"
