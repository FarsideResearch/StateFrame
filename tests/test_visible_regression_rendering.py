"""Pin the grouped public regression carrier and its delivery receipts."""
from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kernel_first_green_disclosure import carry_witness_reds, settle_witness_reds
from kernel_visible_regression import render
from kernel_witness_execution import _verdict, _visible_verdict, pending_product_reds

GOLDEN = """\
Executed check: these visible tests PASSED before your last edits and FAIL now (regression):
tests/test_cases.py::Cases::test_distinct_01
tests/test_cases.py::Cases::test_distinct_02
tests/test_cases.py::Cases::test_distinct_03
tests/test_cases.py::Cases::test_distinct_04
tests/test_cases.py::Cases::test_distinct_05
tests/test_cases.py::Cases::test_distinct_06
tests/test_cases.py::Cases::test_distinct_07
tests/test_cases.py::Cases::test_distinct_08
tests/test_cases.py::Cases::test_distinct_09
tests/test_cases.py::Cases::test_shared_01
tests/test_cases.py::Cases::test_shared_02
tests/test_cases.py::Cases::test_shared_03
tests/test_cases.py::Cases::test_shared_04
tests/test_cases.py::Cases::test_shared_05
tests/test_cases.py::Cases::test_shared_06
tests/test_cases.py::Cases::test_shared_07
tests/test_cases.py::Cases::test_shared_08
tests/test_cases.py::Cases::test_shared_09
tests/test_cases.py::Cases::test_shared_10
tests/test_cases.py::Cases::test_shared_11
tests/test_cases.py::Cases::test_shared_12
tests/test_cases.py::Cases::test_shared_13

________ Cases.test_shared_01 ________
tests/test_cases.py:31: in test_shared_01
E   AssertionError: common failure
(+12 more tests with this failure)
________ Cases.test_distinct_01 ________
tests/test_cases.py:11: in test_distinct_01
E   ValueError: issue 01
________ Cases.test_distinct_02 ________
tests/test_cases.py:12: in test_distinct_02
E   ValueError: issue 02
________ Cases.test_distinct_03 ________
tests/test_cases.py:13: in test_distinct_03
E   ValueError: issue 03
________ Cases.test_distinct_04 ________
tests/test_cases.py:14: in test_distinct_04
E   ValueError: issue 04
________ Cases.test_distinct_05 ________
tests/test_cases.py:15: in test_distinct_05
E   ValueError: issue 05
________ Cases.test_distinct_06 ________
tests/test_cases.py:16: in test_distinct_06
E   ValueError: issue 06
________ Cases.test_distinct_07 ________
tests/test_cases.py:17: in test_distinct_07
E   ValueError: issue 07
(+2 more failing signatures)"""


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setenv("STATEFRAME_VISIBLE_NO_BREAK", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "off")
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "off")
    return SimpleNamespace(_blind_witness_state={"witness_execution": {
        "revision": "current", "receipts": [], "delivered": {}, "regressed": {},
    }})


def _red(name, message, line, *, revision="current"):
    return _visible_verdict(
        f"tests/test_cases.py::Cases::test_{name}", revision, "product_red",
        (message, f"tests/test_cases.py:{line}"),
    )


def test_grouped_visible_regressions_match_golden_and_settle_every_id(runtime):
    shared = [_red(f"shared_{i:02}", "AssertionError: common  failure\nignored", 30 + i)
              for i in range(1, 14)]
    distinct = [_red(f"distinct_{i:02}", f"ValueError: issue {i:02}", 10 + i) for i in range(1, 10)]
    verdicts = list(reversed(shared + distinct))
    execution = runtime._blind_witness_state["witness_execution"]
    execution["receipts"] = [asdict(row) for row in verdicts]
    messages = []
    reds = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")

    assert messages == [{"role": "user", "content": GOLDEN}]
    assert reds == tuple((row, GOLDEN) for row in verdicts)
    journal = Mock()
    body = {"messages": messages}
    settle_witness_reds(runtime, journal, reds, json.dumps(body).encode(), body, "request")
    assert not pending_product_reds(runtime)
    assert execution["delivered"] == dict.fromkeys((row.receipt_id for row in verdicts), "request")
    assert journal.emit.call_count == 22
    assert all(call.args == ("witness_red_delivered",) for call in journal.emit.call_args_list)


def test_signature_order_uses_recency_then_group_size_then_first_id():
    verdicts = [
        _red("a", "old group", 1, revision="z-older"),
        _red("b", "old group", 2, revision="z-older"),
        _red("c", "old group", 3, revision="z-older"),
        _red("z", "new single", 4),
        _red("y", "new group", 5),
        _red("x", "new group", 6),
        _red("d", "new first single", 7),
    ]
    assert [line for line in render(verdicts).splitlines() if line.startswith("E   ")] == [
        "E   new group", "E   new first single", "E   new single", "E   old group",
    ]


def test_failure_receipt_sanitizes_and_bounds_only_first_line():
    red = _red("long", "\x1b[31mE   AssertionError:\x00\ud800 " + "x" * 220 + "\nignored", 1)
    assert red.observation == ("AssertionError:\ufffd\ufffd " + "x" * 220)[:200]
    line = render([red]).splitlines()[-1]
    assert line == ("E   " + red.observation)[:200]
    assert len(line) == 200


def test_held_note_preserves_grouped_visible_block_and_excludes_visible_nodes(runtime, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "on")
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on")
    visible = [_red("first", "AssertionError: public result", 7),
               _red("second", "AssertionError: public result", 9)]
    generated = [
        _verdict(f"sample-{index}", f"test_sample.py::test_{index}", "current", "product_red", "x" * 1300)
        for index in range(2)
    ]
    rail = runtime._blind_witness_state
    rail["testmaker_admission"] = {"live": {}, "deferred": [], "retired": [], "atom_clauses": {}, "held": [{
        "number": 1, "refusals": [], "records": [{"atom_id": "queued", "validity": {"kept": True}}],
        "reds": {"queued": {
            "node": "tests/test_queued.py::test_result", "failure": "E   AssertionError: queued result",
            "group": "", "owner": "",
        }},
    }]}
    rail["witness_execution"].update(
        receipts=[asdict(row) for row in [*visible, *generated]],
        regressed={row.receipt_id: "prior-pass" for row in visible},
    )
    messages = []
    reds = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    visible_text = render(visible)
    assert reds[:2] == tuple((row, visible_text) for row in visible)
    assert len(reds) == 3
    assert messages == [{"role": "user", "content": (
        visible_text + "\n\n" + reds[-1][1]
        + "\n- held: tests/test_queued.py::test_result: E   AssertionError: queued result"
    )}]


@pytest.mark.parametrize("atom", [False, True])
def test_other_red_bytes_are_unchanged_in_mixed_delivery(runtime, monkeypatch, atom):
    witness = _verdict("check", "tests/test_generated.py::test_generated", "current",
                       "product_red", "AssertionError: expected result")
    label = "generated check, failing" if atom else "generated check, failing, previously passing"
    expected = (f"[{label}] obligation=check node=tests/test_generated.py::test_generated\n"
                "This check fails on the current tree: AssertionError: expected result")
    if atom:
        monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on")
    visible = _red("visible", "AssertionError: public result", 7)
    execution = runtime._blind_witness_state["witness_execution"]
    execution.update(
        receipts=[asdict(visible), asdict(witness)], sources={}, decomp_atoms=atom,
        regressed={witness.receipt_id: "prior-pass"},
    )
    messages = []
    first, second = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    assert second == (witness, expected)
    assert messages[0]["content"].encode() == (first[1] + "\n\n" + expected).encode()
