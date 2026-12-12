"""A generated check reaches the solver wire only when it is calibrated."""
from __future__ import annotations

import pytest
from kernel_done_deferral import decide
from kernel_first_green_disclosure import carry_witness_reds
from kernel_witness_execution import mark_delivered
from test_witness_execution import _executions
from test_witness_execution import rail as execution_rail

from stateframe.profiles import DEFAULT, load

rail = execution_rail
PRODUCT_RAISES = "def result():\n    raise RuntimeError('sink down')\n"
RESULT_CLAUSE = "Calling `result()` returns 0."


@pytest.fixture
def shipped_clause_rail(rail, monkeypatch):
    switches = load(DEFAULT)
    for name in (
        "STATEFRAME_SPEC_WITNESSES", "STATEFRAME_WITNESS_EXECUTION",
        "STATEFRAME_WITNESS_DECOUPLED", "STATEFRAME_DECOMP_ATOMS", "STATEFRAME_TESTMAKER",
        "STATEFRAME_DONE_DEFERRAL",
    ):
        monkeypatch.setenv(name, switches[name])

    # Bind the extracted clause as live witness enrollment does before authoring.
    rail.runtime._blind_witness_state["spec_obligations"] = {"obligations": [{
        "id": "O1", "clause": "intro", "obligation": RESULT_CLAUSE,
        "check": "Check the return value.", "source": {"clause": "intro", "quote": RESULT_CLAUSE},
    }]}
    return rail


def _carried(rail):
    messages = []
    reds = carry_witness_reds(rail.runtime, messages, call_purpose="ORDINARY")
    return reds, "\n".join(text for _, text in reds)


def _kinds(rail, kind):
    return [fields for event, fields in rail.runtime.journal.events if event == kind]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("source", [
    "from sample import missing_name\ndef test_O1_behavior():\n    assert missing_name() == 1\n",
    "def test_O1_behavior(:\n    assert True\n",
    "def test_O1_behavior():\n    assert missing() == 1\n",
])
def test_broken_witness_puts_no_red_on_the_wire(rail, source):
    rail.product.write_text(PRODUCT_RAISES, encoding="utf-8")
    rail.add("O1", source, text="`result` returns a value.")
    rail.refresh()
    assert _carried(rail)[0] == ()


@pytest.mark.host_sandbox
def test_fixture_raise_is_advisory_but_the_same_raise_in_the_body_is_a_red(rail):
    rail.product.write_text(PRODUCT_RAISES, encoding="utf-8")
    rail.add("O1", "import pytest\nfrom sample import result\n"
             "@pytest.fixture\ndef built():\n    return result()\n"
             "def test_O1_behavior(built):\n    assert built == 1\n", text="`result` returns a value.")
    rail.add("O2", "from sample import result\n"
             "def test_O2_behavior():\n    assert result() == 1\n", text="`result` returns a value.")
    rail.refresh()
    reds, text = _carried(rail)
    assert [verdict.obligation_id for verdict, _ in reds] == ["O2"]
    assert "RuntimeError: sink down" in text and "O1" not in text


@pytest.mark.host_sandbox
def test_witness_without_the_clause_symbol_is_advisory(shipped_clause_rail):
    rail = shipped_clause_rail
    node = rail.add("O1", "def test_O1_behavior():\n    assert 1 == 2\n")
    rail.refresh()
    assert _carried(rail)[0] == ()
    assert decide(rail.runtime, rail.runtime.journal) is None
    receipt, = _executions(rail)
    assert (receipt["node_id"], receipt["outcome"]) == (node, "product_red")
    advisory, = _kinds(rail, "witness_red_advisory")
    assert advisory["obligation_id"] == "O1" and "symbol" in advisory["reason"]
    assert advisory["receipt_id"] == receipt["receipt_id"]


@pytest.mark.host_sandbox
def test_witness_referencing_the_clause_symbol_can_supply_an_authoritative_red(shipped_clause_rail):
    rail = shipped_clause_rail
    rail.product.write_text("def result():\n    return 1\n", encoding="utf-8")
    node = rail.add("O1", "from sample import result\ndef test_O1_behavior():\n    assert result() == 0\n")
    rail.refresh()
    (verdict, text), = _carried(rail)[0]
    assert (verdict.node_id, verdict.outcome) == (node, "product_red")
    assert "AssertionError: assert 1 == 0" in text
    assert decide(rail.runtime, rail.runtime.journal) == {
        "reds": [verdict.receipt_id], "clauses": [], "exports": [],
    }
    assert not _kinds(rail, "witness_red_advisory")


@pytest.mark.host_sandbox
def test_wire_label_is_exact_and_never_a_spec_verdict(rail):
    rail.add("O1", "from sample import result\ndef test_O1_behavior():\n    assert result() == 1\n",
             text="Calling `result()` returns 1.")
    rail.refresh()
    (verdict, text), = _carried(rail)[0]
    head, _, body = text.partition("\n")
    assert head == f"[generated check, failing] obligation=O1 node={verdict.node_id}"
    assert "revision=" not in text, "a red must not name a revision the frame does not show"
    assert body.startswith("This check fails on the current tree: AssertionError")
    assert "spec" not in text.lower()


@pytest.mark.host_sandbox
def test_fixing_one_witness_that_breaks_a_passing_one_delivers_the_regression(rail):
    rail.product.write_text("def result():\n    return 0\n\ndef other():\n    return 0\n", encoding="utf-8")
    rail.add("O1", "from sample import result\ndef test_O1_behavior():\n    assert result() == 1\n",
             text="Calling `result()` returns 1.")
    rail.add("O2", "from sample import other\ndef test_O2_behavior():\n    assert other() == 0\n",
             text="Calling `other()` returns 0.")
    rail.refresh()
    reds, _ = _carried(rail)
    assert [verdict.obligation_id for verdict, _ in reds] == ["O1"]
    mark_delivered(rail.runtime, [verdict for verdict, _ in reds], "req-1")
    assert not _kinds(rail, "witness_regressed")
    rail.product.write_text("def result():\n    return 1\n\ndef other():\n    return 1\n", encoding="utf-8")
    rail.refresh()
    (verdict, text), = _carried(rail)[0]
    assert verdict.obligation_id == "O2"
    assert text.startswith("[generated check, failing, previously passing] obligation=O2")
    regressed, = _kinds(rail, "witness_regressed")
    passed = next(row for row in _executions(rail) if row["obligation_id"] == "O2" and row["outcome"] == "pass")
    assert (regressed["obligation_id"], regressed["node_id"]) == ("O2", verdict.node_id)
    assert regressed["prev_receipt"] == passed["receipt_id"]
    assert regressed["new_receipt"] == verdict.receipt_id
