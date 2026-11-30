"""Live caller regressions for the FX1 S2 frame-status review."""
from __future__ import annotations

import pytest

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


@pytest.mark.host_sandbox
def test_live_frame_and_done_refusal_show_citing_test_states(tmp_path) -> None:
    clause_red = "12. Keep the public value equal to two and verify it."
    task_clauses = [
        f"{index}. Preserve requirement {index}."
        for index in range(1, 12)
    ] + [clause_red]
    test_path = "tests/test_feature.py"
    baseline_test = (
        "test_O1_O2_O3_O4_O5_O6_O7_O8_O9_O10_O11_baseline"
    )
    model_obligations = []
    for index, source in enumerate(task_clauses, start=1):
        is_red = index == 12
        model_obligations.append({
            "id": f"O{index}", "clause": str(index),
            "obligation": (
                "Keep the public value equal to two." if is_red else
                f"Preserve requirement {index}."
            ),
            "check": f"run {test_path}::test_O12_red" if is_red else "Review the implementation.",
            "depends_on": [],
            "files": ["pkg/value.py"] if is_red else [],
            "source": {"quote": source, "clause": str(index)},
            "why": (
                "Callers depend on the public value." if is_red else
                f"Existing callers rely on requirement {index}."
            ),
            "kind": "compat" if is_red else "behavior",
        })
    model_obligations.append({
        "id": "O13", "clause": "12",
        "obligation": "Validate the public value with a focused assertion.",
        "check": f"run {test_path}::test_O13_vacuous", "depends_on": [],
        "files": ["pkg/value.py"],
        "source": {"quote": clause_red, "clause": "12"},
        "why": "An assertion catches a broken public value.", "kind": "validation",
    })
    scenario = Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": b"def value():\n    return 1\n",
            test_path: (
                    "from pkg.value import value\n\n"
                    f"def {baseline_test}():\n    assert True\n\n"
                    "def test_O12_red():\n    assert value() == 2\n\n"
                    "def test_O13_vacuous():\n    pass\n"
                ).encode("utf-8")
        },
        task="\n".join(task_clauses),
        steps=[
            _step("spec_obligations_answer", obligations=model_obligations),
            _step("run_tests", target=f"{test_path}::{baseline_test}"),
            _step("run_tests", target=f"{test_path}::test_O12_red"),
            _step("run_tests", target=f"{test_path}::test_O13_vacuous"),
            _step("str_replace", path=test_path, old_str="assert value() == 2",
                  new_str="assert value() == 1"),
            _step("done", summary="The focused tests cover both obligations."),
            _step("done", summary="The focused tests cover both obligations."),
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
    done_calls = list(_tool_calls(trace, "done"))
    assert done_calls, trace.output
    done_request_index, done_call = done_calls[0]
    frame_text = "\n".join(
        str(message.get("content") or "")
        for message in trace.request_json[done_request_index].get("messages", ())
        if isinstance(message, dict)
    )
    from kernel_work_record import _SPEC_CLOSE_HINT

    frame_evidence = "\n".join(
        line for line in frame_text.splitlines()
        if "NEXT:" in line or "O12" in line or "O13" in line or "test_O" in line
    )
    assert "(test_O12_red red)" in frame_text, (
        f"frame evidence={frame_evidence!r}; "
        f"spec events={[row for row in trace.events if 'spec_obligation' in str(row.get('kind'))]!r}"
    )
    assert "(test_O13_vacuous asserts nothing)" in frame_text, frame_evidence
    assert _SPEC_CLOSE_HINT in frame_text

    refusal_replies = [
        message["content"]
        for request in trace.request_json
        for message in request.get("messages", ())
        if isinstance(message, dict)
        and message.get("role") in {"tool", "function"}
        and isinstance(message.get("content"), str)
        and "[kernel-gate] DONE REFUSED: open spec obligations:" in message["content"]
    ]
    assert refusal_replies, "the live done caller did not return a spec refusal"
    refusal = refusal_replies[0]
    assert "(test_O12_red red)" in refusal
    assert "(test_O13_vacuous asserts nothing)" in refusal
    assert _SPEC_CLOSE_HINT in refusal
