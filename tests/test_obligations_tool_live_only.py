"""The obligations tool is advertised only while its ledger handler is live."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
from enginecheck import Scenario, run

pytestmark = pytest.mark.host_sandbox

ROOT = Path(__file__).resolve().parents[1]


def _step(tool: str, **arguments: object) -> dict[str, object]:
    return {"tool": tool, "required": True, "arguments": arguments}


def _scenario(obligations: str) -> Scenario:
    return Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": b"def value():\n    return 1\n",
            "tests/test_v.py": (
                b"from pkg.value import value\n"
                b"def test_v():\n"
                b"    assert value() == 2\n"
            ),
        },
        task="1. Make value() in pkg/value.py return 2.\n2. Keep tests/test_v.py passing.",
        steps=[
            _step("read", path="pkg/value.py"),
            _step("str_replace", path="pkg/value.py", old_str="return 1", new_str="return 2"),
            _step("run_tests", target="tests"),
            *([_step("obligations", op="list")] if obligations == "on" else []),
            _step("done", summary="value() returns 2."),
        ],
        switches={
            "LIVE_GRADER_FEEDBACK": "FINAL_ONLY",
            "STATEFRAME_SPEC_OBLIGATIONS": obligations,
            "STATEFRAME_SPEC_WITNESSES": "on",
        },
        max_turns=10,
        cli_args=("--profile", str(ROOT / "src/stateframe/profiles/r2hc3.json")),
    )


def _solver_tool_names(trace) -> list[list[str]]:
    menus = []
    for request in trace.request_json:
        names = [str(tool.get("function", {}).get("name", ""))
                 for tool in request.get("tools", ()) if isinstance(tool, Mapping)]
        if "done" in names:
            menus.append(names)
    return menus


def _unknown_replies(trace) -> list[str]:
    return [str(message.get("content"))
            for request in trace.request_json
            for message in request.get("messages", ())
            if isinstance(message, Mapping) and message.get("role") == "tool"
            and "Unknown tool `" in str(message.get("content"))]


def test_obligations_off_does_not_advertise_the_ledger_tool(tmp_path: Path) -> None:
    trace = run(_scenario("off"), tmp_path / "off")
    menus = _solver_tool_names(trace)
    assert menus
    assert all("obligations" not in names for names in menus)
    # The unknown-tool reply lists the request's own tool names, so it cannot
    # name the ledger tool either.
    assert all("obligations" not in reply.split(". Use ", 1)[-1].rstrip(".").split("/")
               for reply in _unknown_replies(trace))


def test_obligations_on_advertises_and_dispatches_the_ledger_tool(tmp_path: Path) -> None:
    trace = run(_scenario("on"), tmp_path / "on")
    menus = _solver_tool_names(trace)
    assert menus
    assert all("obligations" in names for names in menus)
    assert not any("`obligations`" in reply for reply in _unknown_replies(trace))
