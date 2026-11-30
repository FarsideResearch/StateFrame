"""Stitch-level regressions for the FX1 obligation writers."""
from __future__ import annotations

import json
from types import SimpleNamespace
import sys
import types

import pytest

import kernel_obligations as obligations
from stateframe.engine.probes import react_repair
from kernel_obligation_ledger import Ledger
from enginecheck import Scenario, run


def _step(tool: str, **arguments: object) -> dict[str, object]:
    return {"tool": tool, "required": True, "arguments": arguments}


def _tool_calls(trace, name: str):
    for request_index, request in enumerate(trace.request_json):
        for message in request.get("messages", ()):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls", ()):
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict) and function.get("name") == name:
                    yield request_index, call


def _spec(identifier: str) -> dict[str, object]:
    return {
        "id": identifier,
        "clause": "3",
        "obligation": f"Preserve behavior for {identifier}.",
        "check": f"test_{identifier}_x verifies the behavior.",
    }


def _graph(*identifiers: str) -> obligations.ObligationGraph:
    return obligations.compile_obligation_graph(
        {"task_id": "fx1-stitch"}, spec=tuple(_spec(identifier) for identifier in identifiers)
    )


_TEST_FILES = {
    "tests/test_feature.py": (
        "from feature import value\n\n"
        "def test_O3_x():\n"
        "    assert value() == 3\n"
    ),
    "tests/unit/test_feature_nested.py": (
        "from feature import value\n\n"
        "def test_O4_x():\n"
        "    assert value() == 4\n"
    ),
}


def _state(graph: obligations.ObligationGraph, identifier: str) -> obligations.ObligationState:
    return graph.get(identifier).state


def test_no_target_green_full_suite_receipt_discharges_citing_test() -> None:
    updated = obligations.discharge_spec(
        _graph("O3"),
        test_files=_TEST_FILES,
        receipts=[{
            "kind": "test", "selector": "bare", "intent": "bare-run", "result": "GREEN",
        }],
    )

    assert _state(updated, "O3") is obligations.ObligationState.SATISFIED
    assert obligations.open_spec(updated) == ()


def test_bare_run_only_discharges_tests_in_its_recorded_execution_scope() -> None:
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files=_TEST_FILES,
        receipts=[{
            "kind": "test", "intent": "BARE_RUN", "result": "GREEN",
            "selector_scope": ["tests/test_feature.py"],
        }],
    )

    assert _state(updated, "O3") is obligations.ObligationState.SATISFIED
    assert _state(updated, "O4") is obligations.ObligationState.UNKNOWN


def test_directory_execution_scope_is_retained_when_receipt_has_only_intent() -> None:
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files=_TEST_FILES,
        receipts=[{"kind": "test", "intent": "tests", "result": "GREEN"}],
    )

    assert {_id for _id in ("O3", "O4")
            if _state(updated, _id) is obligations.ObligationState.SATISFIED} == {"O3", "O4"}


def test_live_bare_run_scope_is_limited_to_discovered_test_files(tmp_path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_pricing.py").write_text(
        "def test_O3_total():\n    assert calculate_total() == 3\n", encoding="utf-8")
    (tmp_path / "tests" / "test_unrelated.py").write_text(
        "def test_O4_total():\n    assert unrelated() == 4\n", encoding="utf-8")

    scope = react_repair._spec_execution_scope(
        tmp_path, "calculate_total", "", ("test_O3_total",), multifile=False,
    )

    assert scope == ("tests/test_pricing.py",)


def test_named_failure_from_check_output_handle_marks_only_cited_case_missing() -> None:
    handle = "check-receipt:" + "a" * 24
    check_outputs = {
        handle: {
            "outcome": "BEHAVIOR_FAIL",
            "stdout": "FAILED tests/test_feature.py::test_O3_x - assertion failed\n",
            "stderr": "",
        }
    }
    compact_output = f"CHECK_FAILURE_SUMMARY exit=1 full_output_handle={handle}"
    from kernel_tool_call_loop_breaker import failing_test_identity

    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files=_TEST_FILES,
        receipts=[{
            "kind": "test", "intent": "BARE_RUN", "result": "RED",
            "detail": compact_output, "check_output_receipt": handle,
            "failure_identity": failing_test_identity(compact_output, check_outputs=check_outputs),
        }],
        check_outputs=check_outputs,
    )

    assert _state(updated, "O3") is obligations.ObligationState.MISSING
    assert _state(updated, "O4") is obligations.ObligationState.UNKNOWN


def test_live_refresh_uses_citing_test_identity_to_clear_node_regression(tmp_path) -> None:
    test_path = "tests/test_feature.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / test_path).write_text(
        "from feature import value\n\n"
        "def test_O3_x():\n    assert value() == 3\n",
        encoding="utf-8",
    )
    obligation_rows = [
        {
            "id": f"O{index}", "clause": str(index),
            "obligation": f"Preserve requirement {index}.",
            "check": f"Run test_O{index}_x.", "depends_on": [], "files": [],
            "why": f"Callers rely on requirement {index}.", "kind": "behavior",
        }
        for index in range(1, 4)
    ]
    ledger = Ledger(repo_root=tmp_path)
    assert ledger.apply({"op": "extracted", "obligations": obligation_rows})["ok"] is True
    handle = "check-receipt:" + "b" * 24
    check_outputs = {
        handle: {
            "outcome": "BEHAVIOR_FAIL",
            "stdout": "FAILED tests/test_feature.py::test_O3_x - assertion failed\n",
            "stderr": "",
        }
    }
    compact_output = f"CHECK_FAILURE_SUMMARY exit=1 full_output_handle={handle}"
    from kernel_tool_call_loop_breaker import failing_test_identity

    runtime = SimpleNamespace(
        spec_obligations=ledger,
        stateframe_spec_obligations_mode="on",
        _spec_obligations_extracted=tuple(obligation_rows),
        _spec_obligation_graph=None,
        _check_output_receipts=check_outputs,
    )
    bolt = SimpleNamespace(_receipts=[], f2p_ids=(), unit_plan=None)
    task = {"task_id": "fx1-refresh", "_bridge_ordinary_brief": "3. Preserve feature value."}

    receipts = [
        {
            "kind": "test", "turn": 1, "intent": "bare-run", "material": "bare",
            "result_class": "GREEN", "selector_scope": [test_path],
        },
        {
            "kind": "test", "turn": 2,
            "intent": f"{test_path}::test_O3_x", "material": f"{test_path}::test_O3_x",
            "result_class": "RED", "detail": compact_output,
            "check_output_receipt": handle,
            "failure_identity": failing_test_identity(compact_output, check_outputs=check_outputs),
        },
        {
            "kind": "test", "turn": 3, "intent": "bare-run", "material": "bare",
            "result_class": "GREEN", "selector_scope": [test_path],
        },
    ]
    for receipt in receipts:
        bolt._receipts.append(receipt)
        react_repair._refresh_spec_obligations(task, tmp_path, bolt, runtime)

    assert "O3" not in {str(item.get("id")) for item in ledger.open_items()}
    report = ledger.final_report()
    assert any(item.get("id") == "O3" and item.get("test") == f"{test_path}::test_O3_x"
               for item in report["STRONG_EVIDENCE"])


@pytest.mark.parametrize(
    ("selector", "expected"),
    (("tests", {"O3", "O4"}), ("tests/", {"O3", "O4"}), ("tests/unit", {"O4"})),
)
def test_directory_receipt_scopes_discharge_only_tests_under_directory(
    selector: str, expected: set[str],
) -> None:
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files=_TEST_FILES,
        receipts=[{"kind": "test", "selector": selector, "result": "GREEN"}],
    )

    assert {item.key for item in updated.obligations
            if item.state is obligations.ObligationState.SATISFIED} == expected
    assert {identifier for identifier in ("O3", "O4")
            if _state(updated, identifier) is obligations.ObligationState.UNKNOWN} == (
                {"O3", "O4"} - expected
            )


def test_red_full_suite_receipt_fails_only_cited_tests_named_as_failing() -> None:
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files=_TEST_FILES,
        receipts=[{
            "kind": "test",
            "intent": "BARE_RUN",
            "result": "RED",
            "tail": "FAILED tests/test_feature.py::test_O3_x - assertion failed",
        }],
    )

    assert _state(updated, "O3") is obligations.ObligationState.MISSING
    assert _state(updated, "O4") is obligations.ObligationState.UNKNOWN


def test_targeted_file_red_without_node_ids_marks_cited_test_missing() -> None:
    updated = obligations.discharge_spec(
        _graph("O3"),
        test_files=_TEST_FILES,
        receipts=[{
            "kind": "test", "selector": "tests/test_feature.py", "result": "RED",
            "tail": "pytest exit 1",
        }],
    )

    assert _state(updated, "O3") is obligations.ObligationState.MISSING


def test_full_suite_uses_explicit_per_test_results_when_available() -> None:
    updated = obligations.discharge_spec(
        _graph("O3", "O4"),
        test_files=_TEST_FILES,
        receipts=[{
            "kind": "test",
            "selector": "bare",
            "intent": "bare-run",
            "result": "RED",
            "per_test_results": {
                "tests/test_feature.py::test_O3_x": "PASSED",
                "tests/unit/test_feature_nested.py::test_O4_x": "FAILED",
            },
        }],
    )

    assert _state(updated, "O3") is obligations.ObligationState.SATISFIED
    assert _state(updated, "O4") is obligations.ObligationState.MISSING


@pytest.mark.host_sandbox
def test_live_turn_loop_discharges_written_test_after_no_target_green_run(tmp_path) -> None:
    clause = (
        "1. Keep the first behavior stable.\n"
        "2. Keep the second behavior stable.\n"
        "3. Keep the public value equal to three."
    )
    test_path = "tests/test_feature.py"
    test_placeholder = "from pkg.value import value\n\n# test_O3_x\n"
    scenario = Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": b"def value():\n    return 3\n",
            test_path: test_placeholder.encode("utf-8"),
        },
        task=clause,
        steps=[
            _step("spec_obligations_answer", obligations=[
                {
                    "id": "O1", "clause": "1",
                    "obligation": "Keep the first behavior stable.",
                    "check": "Run test_O1_x.", "depends_on": [], "files": [],
                    "source": {"quote": "1. Keep the first behavior stable.", "clause": "1"},
                    "why": "Existing callers rely on the first behavior.", "kind": "behavior",
                },
                {
                    "id": "O2", "clause": "2",
                    "obligation": "Keep the second behavior stable.",
                    "check": "Run test_O2_x.", "depends_on": [], "files": [],
                    "source": {"quote": "2. Keep the second behavior stable.", "clause": "2"},
                    "why": "Existing callers rely on the second behavior.", "kind": "behavior",
                },
                {
                    "id": "O3", "clause": "3",
                    "obligation": "Keep the public value equal to three.",
                    "check": f"run {test_path}::test_O3_x", "depends_on": [],
                    "files": ["pkg/value.py"],
                    "source": {"quote": "3. Keep the public value equal to three.", "clause": "3"},
                    "why": "Callers depend on the public value.", "kind": "compat",
                },
            ]),
            _step("str_replace", path=test_path,
                  old_str="# test_O3_x", new_str="def test_O3_x():\n    assert value() == 3"),
            _step("run_tests"),
            _step("obligations", op="list"),
            _step("done", summary="The public value is verified."),
        ],
        switches={
            "STATEFRAME_SPEC_OBLIGATIONS": "on",
            "STATEFRAME_SPEC_WITNESSES": "off",
            "LIVE_GRADER_FEEDBACK": "FINAL_ONLY",
        },
        max_turns=10,
    )

    trace = run(scenario, tmp_path)

    assert trace.exit_code == 0, trace.output
    ledger_events = [
        row["event"] for row in trace.events
        if row.get("kind") == "spec_obligation_ledger_event"
        and isinstance(row.get("event"), dict)
    ]
    assert any(event.get("op") == "discharge" and event.get("id") == "O3"
               and event.get("green") is True for event in ledger_events), (
                   f"ledger_events={ledger_events!r}; "
                   f"spec_events={[row for row in trace.events if 'spec_obligation' in str(row.get('kind'))]!r}; "
                   f"output={trace.output[-1200:]}"
               )

    list_calls = list(_tool_calls(trace, "obligations"))
    list_call = next(
        (request_index, call) for request_index, call in list_calls
        if _obligation_list_call(call)
    )
    request_index, call = list_call
    call_id = call["id"]
    request = trace.request_json[request_index]
    frame_text = "\n".join(
        str(message.get("content") or "") for message in request.get("messages", ())
        if isinstance(message, dict)
    )
    assert "NEXT:" in frame_text
    assert "O3 (test_O3_*):" not in frame_text

    replies = [
        message.get("content")
        for exchange in trace.request_json
        for message in exchange.get("messages", ())
        if isinstance(message, dict) and message.get("role") == "tool"
        and message.get("tool_call_id") == call_id
    ]
    assert replies and isinstance(replies[0], str)
    listed_ids = {
        item.get("id") for item in json.loads(replies[0])["items"]
        if isinstance(item, dict)
    }
    assert listed_ids == {"O1", "O2"}
    rendered_open_ids = {
        line.split(" [", 1)[0]
        for line in frame_text.splitlines()
        if line.startswith("O") and " [clause " in line and " (test_" in line
    }
    assert rendered_open_ids <= listed_ids
    visible_open_ids = {
        identifier for identifier in listed_ids
        if any(line.startswith(f"{identifier} ") for line in frame_text.splitlines())
    }
    compact_open_count = sum(
        int(line[1:line.index(" open:")])
        for line in frame_text.splitlines()
        if line.startswith("+") and " open:" in line
    )
    assert len(visible_open_ids) + compact_open_count == len(listed_ids)




def _obligation_list_call(call: dict[str, object]) -> bool:
    function = call.get("function")
    if not isinstance(function, dict):
        return False
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return False
    return isinstance(arguments, dict) and arguments.get("op") == "list"


def test_open_legacy_ledger_schema_exposes_cursor_without_operation_union(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger_module = types.ModuleType("kernel_obligation_ledger")
    ledger_module.OBLIGATIONS_TOOL = {
        "type": "function",
        "function": {
            "name": "obligations",
            "parameters": {"type": "object"},
        },
    }
    monkeypatch.setitem(sys.modules, "kernel_obligation_ledger", ledger_module)
    base = [{"type": "function", "function": {"name": "done", "parameters": {}}}]

    selected = react_repair._spec_obligation_tool_surface(base, enabled=True)

    assert [tool["function"]["name"] for tool in selected] == ["done", "obligations"]
    parameters = selected[1]["function"]["parameters"]
    assert parameters["properties"]["cursor"] == {"type": "string", "maxLength": 32}
