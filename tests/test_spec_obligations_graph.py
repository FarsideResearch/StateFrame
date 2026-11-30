"""SPEC obligations join the existing conservative obligation graph."""
from __future__ import annotations

import sys
from types import ModuleType

import pytest

import kernel_obligations as obligations


TEST_PATH = "tests/test_widget.py"


def _spec(identifier: str = "O1") -> dict[str, object]:
    return {
        "id": identifier,
        "clause": "2.1",
        "obligation": "Preserve the widget contract.",
        "check": "The widget contract test passes.",
        "depends_on": (),
        "files": (),
    }


def _graph(identifier: str = "O1") -> obligations.ObligationGraph:
    return obligations.compile_obligation_graph(
        {"task_id": "spec-graph"}, spec=(_spec(identifier),)
    )


def _source(function: str, *, body: str = "assert widget.value() == 1") -> str:
    return f"import widget\n\ndef {function}():\n    {body}\n"


def _receipt(selector: str, result: str, *, turn: int = 1) -> dict[str, object]:
    return {
        "kind": "test",
        "selector": selector,
        "result": result,
        "turn": turn,
        "fingerprint": f"test-{turn}-{result.lower()}",
    }


def _stub_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = ModuleType("kernel_obligation_ledger")
    ledger.vacuous_reason = lambda source, name: (
        "O1's test asserts nothing" if "vacuous" in name else None
    )
    monkeypatch.setitem(sys.modules, "kernel_obligation_ledger", ledger)


def _state(graph: obligations.ObligationGraph, identifier: str = "O1"):
    return graph.get(identifier).state


@pytest.mark.parametrize("result", ["GREEN", "PARTIAL_PASS"])
def test_cited_green_spec_test_satisfies(
    monkeypatch: pytest.MonkeyPatch, result: str,
) -> None:
    _stub_ledger(monkeypatch)
    graph = _graph()

    discharged = obligations.discharge_spec(
        graph,
        test_files={TEST_PATH: _source("test_O1_contract")},
        receipts=[_receipt(f"{TEST_PATH}::test_O1_contract", result)],
    )

    assert _state(discharged) is obligations.ObligationState.SATISFIED
    assert obligations.open_spec(discharged) == ()


def test_test_file_name_can_cite_an_id_and_green_receipt_discharges_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_ledger(monkeypatch)
    path = "tests/test_O1_widget_contract.py"
    source = _source("test_widget_contract")

    discharged = obligations.discharge_spec(
        _graph(), test_files={path: source},
        receipts=[_receipt(f"{path}::test_widget_contract", "GREEN")],
    )

    assert _state(discharged) is obligations.ObligationState.SATISFIED


def test_spec_compile_preserves_source_and_starts_unknown() -> None:
    item = _graph().get("O1")

    assert item.kind is obligations.ObligationKind.SPEC
    assert item.state is obligations.ObligationState.UNKNOWN
    assert dict(item.metadata) == {
        "clause": "2.1",
        "obligation": "Preserve the widget contract.",
        "check": "The widget contract test passes.",
        "depends_on": "[]",
        "files": "[]",
    }


def test_spec_provenance_metadata_is_preserved_by_graph_compilation() -> None:
    source = {"quote": "Preserve the widget contract.", "clause": "2.1", "start": 0, "end": 29}
    item = obligations.compile_obligation_graph(
        {"task_id": "spec-provenance"}, spec=({
            **_spec(), "source": source, "why": "Users rely on stable widgets.",
            "kind": "compat",
        },),
    ).get("O1")

    assert dict(item.metadata)["source"]
    assert dict(item.metadata)["why"] == "Users rely on stable widgets."
    assert dict(item.metadata)["kind"] == "compat"


def test_cited_red_spec_test_is_missing() -> None:
    graph = obligations.discharge_spec(
        _graph(),
        test_files={TEST_PATH: _source("test_O1_contract")},
        receipts=[_receipt(f"{TEST_PATH}::test_O1_contract", "RED")],
    )

    assert _state(graph) is obligations.ObligationState.MISSING
    assert [item.key for item in obligations.open_spec(graph)] == ["O1"]


def test_docstring_token_cites_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_ledger(monkeypatch)
    source = (
        "import widget\n\n"
        "def test_widget_contract():\n"
        '    """Covers O1 for this widget."""\n'
        "    assert widget.value() == 1\n"
    )
    graph = obligations.discharge_spec(
        _graph(),
        test_files={TEST_PATH: source},
        receipts=[_receipt(f"{TEST_PATH}::test_widget_contract", "GREEN")],
    )

    assert _state(graph) is obligations.ObligationState.SATISFIED


def test_uncited_green_test_leaves_spec_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_ledger(monkeypatch)
    graph = obligations.discharge_spec(
        _graph(),
        test_files={TEST_PATH: _source("test_widget_contract")},
        receipts=[_receipt(f"{TEST_PATH}::test_widget_contract", "GREEN")],
    )

    assert _state(graph) is obligations.ObligationState.UNKNOWN


@pytest.mark.parametrize(
    "fields",
    [
        {"obligation_ids": ["O1"]},
        {"obligations": {"O1": {"result": "ACCEPTED"}}},
        {"not_applicable": {"O1": "not required"}},
    ],
)
def test_generic_receipt_cannot_bypass_spec_citation_rule(
    fields: dict[str, object],
) -> None:
    graph = obligations.update_obligation_graph(
        _graph(),
        [{"kind": "done", "result": "ACCEPTED", **fields}],
    )

    assert _state(graph) is obligations.ObligationState.UNKNOWN


def test_foo_and_longer_id_tokens_do_not_cite_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_ledger(monkeypatch)
    source = (
        "import widget\n\n"
        "def test_FOO1_contract():\n    assert widget.value() == 1\n\n"
        "def test_O120_contract():\n    assert widget.value() == 1\n"
    )
    graph = obligations.discharge_spec(
        _graph(),
        test_files={TEST_PATH: source},
        receipts=[
            _receipt(f"{TEST_PATH}::test_FOO1_contract", "GREEN"),
            _receipt(f"{TEST_PATH}::test_O120_contract", "GREEN", turn=2),
        ],
    )

    assert _state(graph) is obligations.ObligationState.UNKNOWN


def test_vacuous_green_spec_test_stays_open(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_ledger(monkeypatch)
    graph = obligations.discharge_spec(
        _graph(),
        test_files={TEST_PATH: _source("test_O1_vacuous", body="pass")},
        receipts=[_receipt(f"{TEST_PATH}::test_O1_vacuous", "PARTIAL_PASS")],
    )

    item = graph.get("O1")
    assert item.state is obligations.ObligationState.UNKNOWN
    assert item.reason == "O1's test asserts nothing"
    assert [open_item.key for open_item in obligations.open_spec(graph)] == ["O1"]


def test_red_receipt_after_edit_regresses_satisfied_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_ledger(monkeypatch)
    source = {TEST_PATH: _source("test_O1_contract")}
    green = _receipt(f"{TEST_PATH}::test_O1_contract", "GREEN", turn=1)
    graph = obligations.discharge_spec(_graph(), test_files=source, receipts=[green])
    assert _state(graph) is obligations.ObligationState.SATISFIED

    receipts = [
        green,
        {"kind": "edit", "result": "OK", "turn": 2, "fingerprint": "edit-2"},
        _receipt(f"{TEST_PATH}::test_O1_contract", "RED", turn=3),
        {"kind": "edit", "result": "OK", "turn": 4, "fingerprint": "edit-4"},
    ]
    preupdated = obligations.update_obligation_graph(graph, receipts)
    assert _state(preupdated) is obligations.ObligationState.SATISFIED

    edited = obligations.discharge_spec(
        preupdated,
        test_files=source,
        receipts=receipts,
    )

    assert _state(edited) is obligations.ObligationState.MISSING
    regression = next(
        transition
        for transition in edited.regression_transitions
        if transition["obligation"] == "O1"
    )
    assert regression["edit_turn"] == 2
    assert regression["edit_fingerprint"] == "edit-2"


def test_targeted_file_red_without_node_id_reopens_cited_spec_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_ledger(monkeypatch)
    source = {TEST_PATH: _source("test_O1_contract")}
    green = _receipt(f"{TEST_PATH}::test_O1_contract", "PARTIAL_PASS", turn=1)
    graph = obligations.discharge_spec(_graph(), test_files=source, receipts=[green])
    assert _state(graph) is obligations.ObligationState.SATISFIED

    receipts = [
        green,
        {"kind": "edit", "result": "OK", "turn": 2, "fingerprint": "edit-2"},
        _receipt(TEST_PATH, "RED", turn=3),
    ]
    edited = obligations.discharge_spec(
        obligations.update_obligation_graph(graph, receipts),
        test_files=source,
        receipts=receipts,
    )

    assert _state(edited) is obligations.ObligationState.MISSING


def test_empty_spec_compiles_identically() -> None:
    tasks = (
        {"task_id": "legacy-oracle", "oracle_ids": ("tests/test_legacy.py::test_one",)},
        {"task_id": "legacy-unit", "unit_plan": {"units": [{"name": "unit-one"}]}},
        {
            "task_id": "legacy-contract",
            "track": "creative",
            "contract": {"elements": ["widget"]},
        },
    )

    for task in tasks:
        assert obligations.compile_obligation_graph(task, spec=()).to_dict() == (
            obligations.compile_obligation_graph(task).to_dict()
        )
