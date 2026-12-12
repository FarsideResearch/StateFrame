"""SPEC obligations join the existing conservative obligation graph."""
from __future__ import annotations

import pytest

import kernel_obligations as obligations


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


def _state(graph: obligations.ObligationGraph, identifier: str = "O1"):
    return graph.get(identifier).state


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
