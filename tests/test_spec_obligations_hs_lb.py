"""Hero-stack regressions for native spec obligation receipt attribution."""
from __future__ import annotations

import shlex
from collections.abc import Mapping

import pytest

import kernel_obligations as obligation_graph
from enginecheck import Scenario, run


pytestmark = pytest.mark.host_sandbox


def _step(tool: str, **arguments: object) -> dict[str, object]:
    return {"tool": tool, "required": True, "arguments": arguments}


def _ledger_events(trace) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for row in trace.events:
        if row.get("kind") != "spec_obligation_ledger_event":
            continue
        event = row.get("event")
        if isinstance(event, Mapping):
            events.append(dict(event))
    return events


def _test_tool_outputs(trace) -> list[str]:
    return [
        content
        for request in trace.request_json
        for message in request.get("messages", ())
        if isinstance(message, Mapping)
        and message.get("role") == "tool"
        and isinstance((content := message.get("content")), str)
        and "pytest exit" in content
    ]


def _native_test_receipt(trace) -> dict[str, object]:
    receipts = [
        receipt
        for row in trace.events
        if row.get("kind") == "action_receipt"
        and isinstance((receipt := row.get("receipt")), Mapping)
        and receipt.get("kind") == "test"
    ]
    assert receipts, [row.get("kind") for row in trace.events]
    return dict(receipts[-1])


def _native_check_outputs(
    trace, action_receipt: Mapping[str, object],
) -> dict[str, dict[str, object]]:
    """Replay public check receipts emitted by this live run_tests action."""
    test_outputs = _test_tool_outputs(trace)
    outputs: dict[str, dict[str, object]] = {}
    for row in trace.events:
        if row.get("kind") != "check_receipt":
            continue
        receipt_id = row.get("receipt_id")
        if not isinstance(receipt_id, str) or not receipt_id:
            continue
        output = {
            key: row[key]
            for key in (
                "sequence", "selector", "selector_scope", "status", "outcome", "counts",
                "stdout", "stderr", "assertion_context", "runner_tail",
            )
            if key in row
        }
        handle_marker = f"full_output_handle={receipt_id}"
        child_summary = next(
            (
                line for content in test_outputs for line in content.splitlines()
                if "CHECK_FAILURE_SUMMARY" in line and handle_marker in line
            ),
            "",
        )
        if child_summary:
            summary_fields: dict[str, str] = {}
            for token in shlex.split(child_summary)[1:]:
                key, separator, value = token.partition("=")
                if separator:
                    summary_fields[key] = value
            for field_name in ("assertion_context", "runner_tail"):
                if field_name in summary_fields:
                    output[field_name] = summary_fields[field_name].replace("\\n", "\n")
        outputs[receipt_id] = output
    return outputs


def _replay_native_spec_receipt(
    trace,
    specs: list[dict[str, object]],
    test_sources: Mapping[str, str],
):
    receipt = _native_test_receipt(trace)
    check_outputs = _native_check_outputs(trace, receipt)
    if check_outputs:
        receipt["check_output_receipt"] = next(reversed(check_outputs))
    graph = obligation_graph.compile_obligation_graph(
        {"task_id": "native-run-tests-replay"},
        spec=specs,
        include_units=False,
        include_contract=False,
    )
    return obligation_graph.discharge_spec(
        graph,
        test_files=test_sources,
        receipts=[receipt],
        check_outputs=check_outputs,
    )


def test_native_red_receipt_attributes_only_the_failing_sibling(
    tmp_path,
) -> None:
    clause_o1 = "1. Keep the primary export in pkg/value.py publicly importable."
    clause_o2 = "2. Keep the sibling export in pkg/value.py publicly importable."
    clause_o3 = "3. Make the primary function in pkg/value.py return two."
    clause_o4 = "4. Keep the sibling function in pkg/value.py returning four."
    test_o3 = "tests/test_primary.py"
    test_o4 = "tests/test_sibling.py"
    selector_o3 = f"{test_o3}::test_O3_primary_returns_two"
    selector_o4 = f"{test_o4}::test_O4_sibling_returns_four"
    scenario = Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": (
                b"def primary():\n    return 1\n\n"
                b"def sibling():\n    return 4\n"
            ),
            test_o3: (
                b"from pkg.value import primary\n\n"
                b"def test_O3_primary_returns_two():\n"
                b"    assert primary() == 2\n\n"
            ),
            test_o4: (
                b"from pkg.value import sibling\n\n"
                b"def test_O4_sibling_returns_four():\n"
                b"    assert sibling() == 4\n"
            ),
        },
        task="\n".join((clause_o1, clause_o2, clause_o3, clause_o4)),
        steps=[
            _step("spec_obligations_answer", obligations=[
                {
                    "id": "O1", "clause": "1",
                    "obligation": "Keep the primary export in pkg/value.py publicly importable.",
                    "check": "the public module export", "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": clause_o1, "clause": "1"},
                    "why": "Callers import the public primary function.", "kind": "compat",
                },
                {
                    "id": "O2", "clause": "2",
                    "obligation": "Keep the sibling export in pkg/value.py publicly importable.",
                    "check": "the public module export", "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": clause_o2, "clause": "2"},
                    "why": "Callers import the public sibling function.", "kind": "compat",
                },
                {
                    "id": "O3", "clause": "3",
                    "obligation": "Make the primary function in pkg/value.py return two.",
                    "check": test_o3, "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": clause_o3, "clause": "3"},
                    "why": "Callers depend on the primary value.", "kind": "behavior",
                },
                {
                    "id": "O4", "clause": "4",
                    "obligation": "Keep the sibling function in pkg/value.py returning four.",
                    "check": test_o4, "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": clause_o4, "clause": "4"},
                    "why": "Existing callers rely on the sibling value.", "kind": "behavior",
                },
            ]),
            _step("run_tests", target=(
                f"'{selector_o3}' '{selector_o4}'"
            )),
            _step("obligations", op="list"),
            _step("done", summary="The named test outcomes are recorded."),
        ],
        switches={
            "STATEFRAME_SPEC_OBLIGATIONS": "on",
            "STATEFRAME_SPEC_WITNESSES": "off",
            "LIVE_GRADER_FEEDBACK": "FINAL_ONLY",
        },
        max_turns=16,
    )

    trace = run(scenario, tmp_path)

    assert trace.exit_code == 1, trace.output
    outputs = _test_tool_outputs(trace)
    mixed_output = next((output for output in outputs
                         if "multi-selector oracle (2 selectors)" in output), "")
    assert mixed_output, outputs
    first_anchor = "[tests/test_primary.py::test_O3_primary_returns_two]"
    last_anchor = "[tests/test_sibling.py::test_O4_sibling_returns_four]"
    first_child = mixed_output.split(first_anchor, 1)[-1].split(last_anchor, 1)[0]
    last_child = mixed_output.split(last_anchor, 1)[-1]
    assert first_anchor in mixed_output and last_anchor in mixed_output, mixed_output
    assert "pytest exit 1" in first_child and "pytest exit 0" in last_child, mixed_output
    ledger_events = _ledger_events(trace)
    assert ledger_events, (
        f"no ledger events; kinds={[row.get('kind') for row in trace.events]!r}; "
        f"tool outputs={outputs!r}"
    )
    o3_discharges = [event for event in ledger_events
                     if event.get("id") == "O3" and event.get("op") == "discharge"]
    o4_states = [event for event in ledger_events
                 if event.get("id") == "O4" and event.get("op") in {"regress", "discharge"}]
    assert not any(event.get("green") is True for event in o3_discharges), ledger_events
    assert o4_states and o4_states[-1].get("op") == "discharge" \
        and o4_states[-1].get("green") is True, ledger_events

    replayed = _replay_native_spec_receipt(
        trace,
        [
            {
                "id": "O3", "clause": "3",
                "obligation": "Make the primary function return two.",
                "check": test_o3, "depends_on": [], "files": ["pkg/value.py"],
                "kind": "behavior",
            },
            {
                "id": "O4", "clause": "4",
                "obligation": "Keep the sibling function returning four.",
                "check": test_o4, "depends_on": [], "files": ["pkg/value.py"],
                "kind": "behavior",
            },
        ],
        {
            test_o3: (trace.repo / test_o3).read_text(encoding="utf-8"),
            test_o4: (trace.repo / test_o4).read_text(encoding="utf-8"),
        },
    )
    if replayed.get("O3").state is not obligation_graph.ObligationState.MISSING:
        receipt = _native_test_receipt(trace)
        check_outputs = _native_check_outputs(trace, receipt)
        if check_outputs:
            receipt["check_output_receipt"] = next(reversed(check_outputs))
        linked_outputs = obligation_graph._spec_check_output_rows(receipt, check_outputs)
        diagnostic = {
            "receipt": {
                key: receipt.get(key)
                for key in (
                    "turn", "step", "selector", "selector_scope", "selectors",
                    "intent", "check_receipt_ids", "check_output_receipt",
                )
            },
            "check_outputs": {
                key: {
                    name: output.get(name)
                    for name in ("selector", "selector_scope", "status", "outcome", "sequence", "counts")
                }
                for key, output in check_outputs.items()
            },
            "linked": [
                {
                    name: output.get(name)
                    for name in ("selector", "selector_scope", "status", "outcome", "sequence")
                }
                for output in linked_outputs
            ],
        }
        raise AssertionError(
            "native receipt replay lost the failing O3 child: "
            f"state={replayed.get('O3').state.value}; diagnostic={diagnostic!r}"
        )
    assert replayed.get("O4").state is obligation_graph.ObligationState.SATISFIED, (
        f"O4={replayed.get('O4').state.value}; outputs={outputs!r}; "
        f"ledger_events={_ledger_events(trace)!r}"
    )
    assert replayed.get("O3").state is obligation_graph.ObligationState.MISSING


def test_native_bare_k_receipt_covers_expanded_sibling(tmp_path) -> None:
    test_path = "tests/test_filtered.py"
    clauses = (
        "1. Keep the primary export in pkg/value.py publicly importable.",
        "2. Keep the sibling export in pkg/value.py publicly importable.",
        "3. Make the primary function in pkg/value.py return two.",
        "4. Keep the sibling function in pkg/value.py returning four.",
    )
    scenario = Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": (
                b"def primary():\n    return 1\n\n"
                b"def sibling():\n    return 4\n"
            ),
            test_path: (
                b"from pkg.value import primary, sibling\n\n"
                b"def test_receipt_O3_primary():\n"
                b"    assert primary() == 2\n\n"
                b"def test_receipt_O4_sibling():\n"
                b"    import pytest\n"
                b"    pytest.skip('O4 intentionally skipped')\n"
                b"    assert sibling() == 4\n"
            ),
            "tests/test_unselected.py": b"def test_unselected():\n    assert True\n",
        },
        task="\n".join(clauses),
        steps=[
            _step("spec_obligations_answer", obligations=[
                {
                    "id": "O1", "clause": "1",
                    "obligation": "Keep the primary export in pkg/value.py publicly importable.",
                    "check": "the public module export", "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": clauses[0], "clause": "1"},
                    "why": "Callers import the public primary function.", "kind": "compat",
                },
                {
                    "id": "O2", "clause": "2",
                    "obligation": "Keep the sibling export in pkg/value.py publicly importable.",
                    "check": "the public module export", "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": clauses[1], "clause": "2"},
                    "why": "Callers import the public sibling function.", "kind": "compat",
                },
                {
                    "id": "O3", "clause": "3",
                    "obligation": "Make the primary function in pkg/value.py return two.",
                    "check": test_path, "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": clauses[2], "clause": "3"},
                    "why": "Callers depend on the primary value.", "kind": "behavior",
                },
                {
                    "id": "O4", "clause": "4",
                    "obligation": "Keep the sibling function in pkg/value.py returning four.",
                    "check": test_path, "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": clauses[3], "clause": "4"},
                    "why": "Existing callers rely on the sibling value.", "kind": "behavior",
                },
            ]),
            _step("read", path="pkg/value.py"),
            _step("str_replace", path="pkg/value.py", old_str="return 1", new_str="return 2"),
            _step("run_tests", target="test_receipt"),
            _step("obligations", op="list"),
            _step("done", summary="Primary behavior fixed; the sibling test remains skipped."),
        ],
        switches={
            "STATEFRAME_SPEC_OBLIGATIONS": "on",
            "STATEFRAME_SPEC_WITNESSES": "off",
            "LIVE_GRADER_FEEDBACK": "FINAL_ONLY",
        },
        max_turns=12,
    )

    trace = run(scenario, tmp_path)

    assert trace.exit_code == 0, trace.output
    outputs = _test_tool_outputs(trace)
    assert any(
        "1 passed" in output and "1 skipped" in output and "pytest exit 0" in output
        for output in outputs
    ), outputs
    ledger_events = _ledger_events(trace)
    discharged = {event.get("id") for event in ledger_events
                  if event.get("op") == "discharge" and event.get("green") is True}
    replayed = _replay_native_spec_receipt(
        trace,
        [
            {
                "id": "O3", "clause": "3",
                "obligation": "Make the primary function return two.",
                "check": test_path, "depends_on": [], "files": ["pkg/value.py"],
                "kind": "behavior",
            },
            {
                "id": "O4", "clause": "4",
                "obligation": "Keep the sibling function returning four.",
                "check": test_path, "depends_on": [], "files": ["pkg/value.py"],
                "kind": "behavior",
            },
        ],
        {test_path: (trace.repo / test_path).read_text(encoding="utf-8")},
    )
    assert "O3" in discharged, ledger_events
    assert replayed.get("O4").state is obligation_graph.ObligationState.UNKNOWN
    assert "O4" not in discharged, (
        f"discharged={discharged!r}; ledger_events={ledger_events!r}; outputs={outputs!r}"
    )


def test_native_filtered_mixed_results_cover_passing_case_across_files(tmp_path) -> None:
    test_o3 = "tests/filtered/test_z_primary.py"
    test_o4 = "tests/filtered/test_a_sibling.py"
    test_o5 = "tests/later/test_later.py"
    selector_o5 = f"{test_o5}::test_receipt_O5_later_passes"
    scenario = Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": (
                b"def primary():\n    return 1\n\n"
                b"def sibling():\n    return 4\n\n"
                b"def later():\n    return 5\n"
            ),
            test_o3: (
                b"from pkg.value import primary\n\n"
                b"def test_receipt_O3_primary_returns_two():\n"
                b"    assert primary() == 2\n"
            ),
            test_o4: (
                b"from pkg.value import sibling\n\n"
                b"def test_receipt_O4_sibling_returns_four():\n"
                b"    assert sibling() == 4\n"
            ),
            test_o5: (
                b"from pkg.value import later\n\n"
                b"def test_receipt_O5_later_passes():\n"
                b"    assert later() == 5\n"
            ),
        },
        task=(
            "1. Make the primary function in pkg/value.py return two.\n"
            "2. Keep the sibling function in pkg/value.py returning four.\n"
            "3. Keep the later function in pkg/value.py returning five."
        ),
        steps=[
            _step("spec_obligations_answer", obligations=[
                {
                    "id": "O3", "clause": "1",
                    "obligation": "Make the primary function return two.",
                    "check": test_o3, "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": "1. Make the primary function return two.", "clause": "1"},
                    "why": "Callers depend on the primary value.", "kind": "behavior",
                },
                {
                    "id": "O4", "clause": "2",
                    "obligation": "Keep the sibling function returning four.",
                    "check": test_o4, "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": "2. Keep the sibling function returning four.", "clause": "2"},
                    "why": "Existing callers rely on the sibling value.", "kind": "behavior",
                },
                {
                    "id": "O5", "clause": "3",
                    "obligation": "Keep the later function returning five.",
                    "check": test_o5, "depends_on": [], "files": ["pkg/value.py"],
                    "source": {"quote": "3. Keep the later function returning five.", "clause": "3"},
                    "why": "Later callers depend on the fifth value.", "kind": "behavior",
                },
            ]),
            _step("run_tests", target=f"tests/filtered '{selector_o5}'"),
            _step("obligations", op="list"),
            _step("done", summary="The failing and passing filtered tests are attributed."),
        ],
        switches={
            "STATEFRAME_SPEC_OBLIGATIONS": "on",
            "STATEFRAME_SPEC_WITNESSES": "off",
            "LIVE_GRADER_FEEDBACK": "FINAL_ONLY",
        },
        max_turns=12,
    )

    trace = run(scenario, tmp_path)

    assert trace.exit_code == 1, trace.output
    outputs = _test_tool_outputs(trace)
    mixed_output = next(
        (output for output in outputs if "multi-selector oracle (2 selectors)" in output),
        "",
    )
    assert mixed_output, outputs
    first_child = mixed_output.split("[tests/filtered]", 1)[-1].split(
        f"[{selector_o5}]", 1,
    )[0]
    later_child = mixed_output.split(f"[{selector_o5}]", 1)[-1]
    assert "1 failed" in first_child and "1 passed" in first_child \
        and "pytest exit 1" in first_child, mixed_output
    assert "pytest exit 0" in later_child, mixed_output
    replayed = _replay_native_spec_receipt(
        trace,
        [
            {
                "id": "O3", "clause": "1",
                "obligation": "Make the primary function return two.",
                "check": test_o3, "depends_on": [], "files": ["pkg/value.py"],
                "kind": "behavior",
            },
            {
                "id": "O4", "clause": "2",
                "obligation": "Keep the sibling function returning four.",
                "check": test_o4, "depends_on": [], "files": ["pkg/value.py"],
                "kind": "behavior",
            },
            {
                "id": "O5", "clause": "3",
                "obligation": "Keep the later function returning five.",
                "check": test_o5, "depends_on": [], "files": ["pkg/value.py"],
                "kind": "behavior",
            },
        ],
        {
            test_o3: (trace.repo / test_o3).read_text(encoding="utf-8"),
            test_o4: (trace.repo / test_o4).read_text(encoding="utf-8"),
            test_o5: (trace.repo / test_o5).read_text(encoding="utf-8"),
        },
    )
    replay_receipt = _native_test_receipt(trace)
    replay_outputs = _native_check_outputs(trace, replay_receipt)
    if replay_outputs:
        replay_receipt["check_output_receipt"] = next(reversed(replay_outputs))
    linked_outputs = obligation_graph._spec_check_output_rows(replay_receipt, replay_outputs)
    assert replayed.get("O4").state is obligation_graph.ObligationState.SATISFIED, (
        f"O4={replayed.get('O4').state.value}; outputs={outputs!r}; "
        f"receipt={replay_receipt!r}; replay_outputs={replay_outputs!r}; "
        f"linked_outputs={linked_outputs!r}; ledger_events={_ledger_events(trace)!r}"
    )
    assert replayed.get("O3").state is obligation_graph.ObligationState.MISSING
    assert replayed.get("O5").state is obligation_graph.ObligationState.SATISFIED
