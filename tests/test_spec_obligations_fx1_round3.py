"""Round-three regressions for the stitched spec-obligation implementation."""
from __future__ import annotations

from types import SimpleNamespace

import kernel_obligations as obligations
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
        {"task_id": "fx1-round-three"},
        spec=tuple(_spec(identifier) for identifier in identifiers),
        include_units=False,
        include_contract=False,
    )


def _state(graph: obligations.ObligationGraph, identifier: str) -> obligations.ObligationState:
    return graph.get(identifier).state


def test_long_check_output_keeps_failure_node_id_for_spec_attribution() -> None:
    handle = "check-receipt:" + "c" * 24
    parameter_id = "parameter-" + "x" * (obligations.MAX_FAILURE_TAIL_CHARS + 80)
    node_id = f"tests/test_feature.py::test_O3_long[{parameter_id}]"
    check_outputs = {
        handle: {
            "outcome": "BEHAVIOR_FAIL",
            "stdout": f"FAILED {node_id} - AssertionError: value mismatch\n"
            + ("additional pytest output\n" * 200),
            "stderr": "",
        }
    }
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files={
            "tests/test_feature.py": (
                "def test_O3_long():\n    assert value() == 3\n\n"
                "def test_O4_sibling():\n    assert other_value() == 4\n"
            ),
        },
        receipts=[{
            "kind": "test",
            "intent": "bare-run",
            "result_class": "RED",
            "check_output_receipt": handle,
        }],
        check_outputs=check_outputs,
    )

    assert _state(updated, "O3") is obligations.ObligationState.MISSING
    assert _state(updated, "O4") is obligations.ObligationState.UNKNOWN


def test_pytest_k_substring_scope_includes_every_matching_test(tmp_path) -> None:
    test_path = "tests/test_feature.py"
    (tmp_path / "tests").mkdir()
    source = (
        "def test_O3_selected():\n    assert selected()\n\n"
        "def test_O3_selected_without_cache():\n"
        '    """O4 behavior remains correct without cache."""\n'
        "    assert uncached()\n\n"
        "def test_O5_unrelated():\n    assert unrelated()\n"
    )
    (tmp_path / test_path).write_text(source, encoding="utf-8")

    scope = react_repair._spec_execution_scope(
        tmp_path,
        "selected",
        "test_O3_selected",
        ("test_O3_selected",),
        multifile=False,
    )
    updated = obligations.discharge_spec(
        _graph("O3", "O4", "O5"),
        test_files={test_path: source},
        receipts=[{
            "kind": "test",
            "intent": "test_O3_selected",
            "result_class": "GREEN",
            "selector_scope": list(scope),
        }],
    )

    assert _state(updated, "O3") is obligations.ObligationState.SATISFIED
    assert _state(updated, "O4") is obligations.ObligationState.SATISFIED
    assert _state(updated, "O5") is obligations.ObligationState.UNKNOWN
    assert set(scope) == {
        f"{test_path}::test_O3_selected",
        f"{test_path}::test_O3_selected_without_cache",
    }


def test_live_refresh_recloses_shared_obligation_after_each_citing_test_fails(
    tmp_path,
) -> None:
    test_path = "tests/test_feature.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / test_path).write_text(
        "def test_O1_first():\n    assert first_value() == 1\n\n"
        "def test_O1_second():\n    assert second_value() == 1\n",
        encoding="utf-8",
    )
    row = _spec(
        "O1",
        "Both test_O1_first and test_O1_second verify the shared behavior.",
    )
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
    first = f"{test_path}::test_O1_first"
    second = f"{test_path}::test_O1_second"
    receipts = (
        {
            "kind": "test",
            "turn": 1,
            "intent": "bare-run",
            "material": "bare",
            "result_class": "GREEN",
        },
        {
            "kind": "test",
            "turn": 2,
            "intent": second,
            "material": second,
            "result_class": "RED",
            "failure_tail": f"FAILED {second} - assertion failed",
            "selector_scope": [second],
        },
        {
            "kind": "test",
            "turn": 3,
            "intent": first,
            "material": first,
            "result_class": "RED",
            "failure_tail": f"FAILED {first} - assertion failed",
            "selector_scope": [first],
        },
        {
            "kind": "test",
            "turn": 4,
            "intent": "bare-run",
            "material": "bare",
            "result_class": "GREEN",
        },
        {
            "kind": "test",
            "turn": 5,
            "intent": "bare-run",
            "material": "bare",
            "result_class": "GREEN",
        },
    )

    for receipt in receipts:
        bolt._receipts.append(receipt)
        react_repair._refresh_spec_obligations(
            {"task_id": "fx1-shared-citation"}, tmp_path, bolt, runtime)

    assert _state(runtime._spec_obligation_graph, "O1") is obligations.ObligationState.SATISFIED
    assert "O1" not in {str(item.get("id")) for item in ledger.open_items()}
