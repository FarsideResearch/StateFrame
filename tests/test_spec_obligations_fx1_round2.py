"""Round-two regressions for the stitched spec-obligation implementation."""
from __future__ import annotations

import json

import kernel_obligations as obligations
import kernel_spec_obligations as spec_obligations
from kernel_obligation_ledger import Ledger


def _state(graph: obligations.ObligationGraph, identifier: str) -> obligations.ObligationState:
    return graph.get(identifier).state


def test_switch_off_legacy_red_directory_receipt_keeps_failure_node_fallback() -> None:
    graph = obligations.compile_obligation_graph(
        {"task_id": "fx1-legacy-replay"},
        oracle_ids=("tests/test_feature.py",),
        include_units=False,
        include_contract=False,
    )

    updated = obligations.update_obligation_graph(graph, [{
        "kind": "test",
        "intent": "tests",
        "result_class": "RED",
        "tail": "FAILED tests/test_feature.py::test_O3_x - assertion failed",
    }])

    assert _state(updated, "oracle:tests/test_feature.py") is obligations.ObligationState.MISSING


def test_intro_quote_does_not_inherit_model_numbered_clause_and_restores_ledger() -> None:
    task = (
        "Background: Preserve compatibility for existing clients.\n"
        "1. Keep authentication behavior stable.\n"
        "2. Keep response fields stable."
    )
    quote = "Background: Preserve compatibility for existing clients."

    class _Journal:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, object]]] = []

        def append(self, kind: str, **fields: object) -> None:
            self.events.append((kind, fields))

    extracted = spec_obligations.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: json.dumps([{
            "id": "O1",
            "clause": "2",
            "obligation": quote,
            "check": "Verify compatibility for existing clients.",
            "source": {"quote": quote, "clause": "2"},
            "depends_on": [],
            "files": [],
            "kind": "behavior",
        }]),
        window=4096,
        cap=512,
        journal=_Journal(),
    )
    first = extracted[0]
    ledger = Ledger(spec_text=task)
    applied = ledger.apply({
        "op": "extracted",
        "obligations": [item.to_dict() for item in extracted],
    })

    assert first.clause == "intro"
    assert first.source is not None and first.source["clause"] == "intro"
    assert applied["ok"] is True, applied
    assert Ledger.from_state(ledger.to_state(), spec_text=task).to_state() == ledger.to_state()
