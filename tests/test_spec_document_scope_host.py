"""Only a visible answer can contribute the dependencies of a located clause."""
from __future__ import annotations

import json

import kernel_requirement_accounting as accounting
import kernel_spec_obligations as spec
import kernel_spec_sources as sources
import pytest
from kernel_obligation_ledger import Ledger
from test_spec_sources_extraction import Journal, _row

TASK = "Apply these public warehouse rules. Record each shipment."
COMMON = "Keep the tracking token."
LEFT = "Count local shipments."
RIGHT = "Count export shipments."
UNIQUE = "Retain the customs record."
DIRECTION = ("local", "export")


@pytest.fixture(autouse=True)
def _source_switches(monkeypatch):
    monkeypatch.setenv(sources.ENABLE_ENV, "on")
    monkeypatch.setenv(sources.GUARDS_ENV, "on")
    monkeypatch.setenv(sources.SECTION_BYTES_ENV, "300")
    monkeypatch.setenv(accounting.SWITCH, "on")


def _run(left, right):
    payload = "".join(
        f"# {name}\n\n{COMMON}\n{instruction}\n" + "More detail.\n" * 10
        for name, instruction in zip(DIRECTION, [LEFT, RIGHT + " " + UNIQUE], strict=True)
    )
    text = sources.render(TASK, [("how.md", payload)])
    prompts = []
    replies = iter([left, right])

    def answer(prompt, _limit):
        prompts.append(prompt)
        return json.dumps(next(replies))

    rows = spec.extract_spec_obligations(
        text, call=answer, window=65536, cap=6000, journal=Journal()
    )
    assert len(prompts) == 2
    assert UNIQUE not in prompts[0] and UNIQUE in prompts[1]
    assert len(Ledger(rows, spec_text=text).open_items()) == len(rows)
    return text, rows


@pytest.mark.parametrize("metadata", ["files", "why", "dependency", "incoming"])
def test_unseen_row_never_transfers_metadata_or_edges_to_a_visible_answer(metadata):
    left = _row("O1", LEFT, LEFT)
    right = _row("O1", RIGHT, RIGHT)
    unseen = _row("O2", UNIQUE, UNIQUE)
    actual = _row("O2", UNIQUE, UNIQUE)
    if metadata == "files":
        unseen["files"] = ["local.py"]
        actual["files"] = ["export.py"]
    elif metadata == "why":
        unseen["why"] = "Reason stated for local deliveries."
        actual["why"] = "Reason stated for customs."
    elif metadata == "dependency":
        unseen["depends_on"] = ["O1"]
        actual["depends_on"] = ["O1"]
    else:
        left["depends_on"] = ["O2"]
    text, rows = _run([left, unseen], [right, actual])
    by_id = {item.id: item for item in rows}
    (confirmed,) = [
        item for item in rows if item.source and item.source["quote"] == UNIQUE
    ]
    assert confirmed.source["start"] == text.index(UNIQUE)
    assert list(confirmed.files) == actual["files"]
    assert confirmed.why == actual.get("why", "")
    if metadata == "dependency":
        (parent,) = confirmed.depends_on
        assert by_id[parent].obligation == RIGHT
    if metadata == "incoming":
        (owner,) = [row for row in rows if row.obligation == LEFT]
        (target,) = owner.depends_on
        assert by_id[target].source is None
    assert any(row.source is None and row.obligation == UNIQUE for row in rows)


def test_two_quoted_answers_in_one_prompt_do_not_multiply_by_claimed_label():
    first = _row("O1", COMMON, COMMON, clause="how.md § local")
    second = _row("O2", COMMON, COMMON, clause="how.md § export")
    text, rows = _run([first, second], [])
    assert len(rows) == 1
    assert rows[0].source["start"] == text.index(COMMON)
    assert accounting.extraction(text, rows).gaps == ("how.md § export",)


def test_opposite_visible_rules_and_their_dependencies_remain_local():
    left = _row("O1", LEFT, LEFT)
    right = _row("O1", RIGHT, RIGHT)
    shared = dict(_row("O2", COMMON, COMMON), depends_on=["O1"])
    text, rows = _run([left, shared], [right, shared])
    assert [r.depends_on for r in rows] == [(), ("O1",), (), ("O3",)]
    assert [rows[1].source["start"], rows[3].source["start"]] == [
        text.index(COMMON), text.rindex(COMMON)
    ]


def test_exact_unlinked_restatement_still_uses_the_unique_visible_answer():
    row = _row("O1", UNIQUE, UNIQUE)
    text, rows = _run([row], [row])
    assert len(rows) == 1 and rows[0].source["start"] == text.index(UNIQUE)


def test_aliased_local_target_stays_unlocated_when_the_next_prompt_can_place_it():
    target = _row("O1", UNIQUE, UNIQUE)
    # The incoming reference is to an alias of O1, not to O1 itself.
    dependent = dict(_row("O3", LEFT, LEFT), depends_on=["O2"])
    text, (unseen, dependent, confirmed) = _run(
        [target, dict(target, id="O2"), dependent], [target]
    )
    assert unseen.source is None and dependent.depends_on == (unseen.id,)
    assert confirmed.source["start"] == text.index(UNIQUE)
    assert confirmed.id != unseen.id


@pytest.mark.parametrize("difference", ["check", "files", "why", "depends_on"])
def test_same_host_position_preserves_materially_distinct_checks(difference):
    local = _row("O1", LEFT, LEFT)
    first = _row("O2", COMMON, COMMON)
    other = dict(first, id="O3")
    other[difference] = {
        "check": "Check the token survives export.",
        "files": ["local.py"],
        "why": "Printed again on dispatch.",
        "depends_on": ["O1"],
    }[difference]
    text, rows = _run([local, first, other], [])
    assert len(rows) == 3
    assert rows[1].source["start"] == rows[2].source["start"] == text.index(COMMON)
    assert rows[1].to_dict()[difference] != rows[2].to_dict()[difference]
    assert "occurs in" not in accounting.render(accounting.extraction(text, rows))
