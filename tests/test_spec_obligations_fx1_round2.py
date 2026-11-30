"""Round-two regressions for the stitched spec-obligation implementation."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import kernel_obligations as obligations
import kernel_spec_obligations as spec_obligations
from kernel_obligation_ledger import Ledger
from stateframe.engine.probes import react_repair


def _spec(identifier: str, check: str | None = None) -> dict[str, object]:
    return {
        "id": identifier,
        "clause": "1",
        "obligation": f"Preserve behavior for {identifier}.",
        "check": check or f"Run test_{identifier}_x.",
        "depends_on": [],
        "files": [],
        "kind": "behavior",
    }


def _graph(*identifiers: str) -> obligations.ObligationGraph:
    return obligations.compile_obligation_graph(
        {"task_id": "fx1-round-two"},
        spec=tuple(_spec(identifier) for identifier in identifiers),
        include_units=False,
        include_contract=False,
    )


def _state(graph: obligations.ObligationGraph, identifier: str) -> obligations.ObligationState:
    return graph.get(identifier).state


def _produced_red_test_receipt(intent: str, selector_scope: tuple[str, ...]):
    """Use KernelBolt's production receipt writer and live failure-tail attacher."""
    from kernel_bolt import KernelBolt

    handle = "check-receipt:" + "a" * 24
    check_outputs = {
        handle: {
            "outcome": "BEHAVIOR_FAIL",
            "stdout": "FAILED tests/test_feature.py::test_O3_x - assert value() == 3\n",
            "stderr": "",
        }
    }

    class _Runtime:
        _check_output_receipts = check_outputs
        _latest_check_receipt = {"full_output_handle": handle}
        current_request_id = None
        current_tool_call_id = None
        continuation = None

        def completed_receipt(self, _receipt, _material):
            return None

        def amend_receipt(self, _receipt):
            return None

    compact_output = f"CHECK_FAILURE_SUMMARY exit=1 full_output_handle={handle}"
    bolt = KernelBolt.__new__(KernelBolt)
    bolt._receipts = []
    bolt.measurement = _Runtime()
    bolt.audit_journal = None
    bolt.current_step = 1
    bolt.workspace_revision = 0
    bolt.run_id = "fx1-round-two"
    bolt.current_request_id = None

    bolt.receipt("test", intent, intent, "RED", test_output=compact_output)
    react_repair._attach_failure_tail(bolt, compact_output)
    receipt = bolt._receipts[-1]
    receipt["selector_scope"] = list(selector_scope)
    return receipt, check_outputs


@pytest.mark.parametrize(
    ("intent", "selector_scope"),
    (("tests", ("tests",)), ("bare-run", ("tests/test_feature.py",))),
)
def test_live_receipt_producer_red_marks_only_the_named_failed_case(
    intent: str, selector_scope: tuple[str, ...],
) -> None:
    receipt, check_outputs = _produced_red_test_receipt(intent, selector_scope)
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files={
            "tests/test_feature.py": (
                "def test_O3_x():\n    assert value() == 3\n\n"
                "def test_O4_x():\n    assert other_value() == 4\n"
            ),
        },
        receipts=[receipt],
        check_outputs=check_outputs,
    )

    assert _state(updated, "O3") is obligations.ObligationState.MISSING
    assert _state(updated, "O4") is obligations.ObligationState.UNKNOWN


def test_bare_test_name_scope_does_not_cover_unselected_sibling(tmp_path) -> None:
    test_path = "tests/test_feature.py"
    test_source = (
        "def test_O3_selected():\n    assert value() == 3\n\n"
        "def test_O4_sibling():\n    assert other_value() == 4\n"
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / test_path).write_text(test_source, encoding="utf-8")

    scope = react_repair._spec_execution_scope(
        tmp_path, "value", "test_O3_selected", ("test_O3_selected",), multifile=False,
    )
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files={test_path: test_source},
        receipts=[{
            "kind": "test",
            "intent": "test_O3_selected",
            "result": "GREEN",
            "selector_scope": list(scope),
        }],
    )

    assert scope == (f"{test_path}::test_O3_selected",)
    assert _state(updated, "O3") is obligations.ObligationState.SATISFIED
    assert _state(updated, "O4") is obligations.ObligationState.UNKNOWN


def test_directory_scope_keeps_prefix_before_tests() -> None:
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files={
            "tests/test_feature.py": "def test_O3_x():\n    assert value() == 3\n",
            "backend/tests/test_feature.py": "def test_O4_x():\n    assert value() == 4\n",
        },
        receipts=[{
            "kind": "test", "selector": "backend/tests", "result": "GREEN",
        }],
    )

    assert _state(updated, "O3") is obligations.ObligationState.UNKNOWN
    assert _state(updated, "O4") is obligations.ObligationState.SATISFIED


def test_live_refresh_reapplies_green_after_a_sibling_test_regresses(tmp_path) -> None:
    test_path = "tests/test_feature.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / test_path).write_text(
        "from feature import value, other_value\n\n"
        "def test_O1_first():\n    assert value() == 3\n\n"
        "def test_O1_second():\n    assert other_value() == 3\n",
        encoding="utf-8",
    )
    row = _spec("O1", "Both test_O1_first and test_O1_second verify this behavior.")
    ledger = Ledger(repo_root=tmp_path)
    assert ledger.apply({"op": "extracted", "obligations": [row]})["ok"] is True
    runtime = SimpleNamespace(
        spec_obligations=ledger,
        stateframe_spec_obligations_mode="on",
        _spec_obligations_extracted=(row,),
        _spec_obligation_graph=None,
        _check_output_receipts={},
    )
    bolt = SimpleNamespace(_receipts=[], f2p_ids=(), unit_plan=None)
    task = {"task_id": "fx1-shared-citation", "_bridge_ordinary_brief": "Preserve behavior."}
    receipts = (
        {
            "kind": "test", "turn": 1, "intent": "bare-run", "material": "bare",
            "result_class": "GREEN", "selector_scope": [test_path],
        },
        {
            "kind": "test", "turn": 2,
            "intent": f"{test_path}::test_O1_second",
            "material": f"{test_path}::test_O1_second",
            "result_class": "RED",
            "failure_tail": f"FAILED {test_path}::test_O1_second - assertion failed",
            "selector_scope": [f"{test_path}::test_O1_second"],
        },
        {
            "kind": "test", "turn": 3, "intent": "bare-run", "material": "bare",
            "result_class": "GREEN", "selector_scope": [test_path],
        },
    )

    for receipt in receipts:
        bolt._receipts.append(receipt)
        react_repair._refresh_spec_obligations(task, tmp_path, bolt, runtime)

    assert _state(runtime._spec_obligation_graph, "O1") is obligations.ObligationState.SATISFIED
    assert "O1" not in {str(item.get("id")) for item in ledger.open_items()}


def test_switch_off_legacy_red_directory_receipt_keeps_failure_node_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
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
