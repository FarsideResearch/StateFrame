"""Whole runs with a check that writes build output, a formatter hook and a generated check that is not run again."""
from __future__ import annotations

import json
import re
import sys
import threading
from dataclasses import replace

import enginecheck
import kernel_witness_bounds as bounds
import pytest
from test_done_deferral import SIDE_TOOLS
from test_jit_wire_delivery_e2e import ROOT, _step
from test_witness_decoupled_loop import DONE, _events, _scenario

from stateframe.generated_checks import terminal_lines
from stateframe.scripted_endpoint import Script

pytestmark = pytest.mark.host_sandbox
# The wrong version keeps the public check passing: generated checks run only from then on.
RIGHT, WRONG, AGAIN = "return a + b", "return a + b if a < 3 else 0", "return b + a"
COUNT = 5
OUTPUT = "build/lib/pkg/out.py"
# Other bytes each time, as real build output has.
WRITES = (f"import pathlib, time; p = pathlib.Path({OUTPUT!r}); "
          "p.parent.mkdir(parents=True, exist_ok=True); p.write_text(str(time.time_ns()))\n")
FORMATTERS = {
    "nothing": "import pathlib,sys;p=pathlib.Path(sys.argv[1]);p.write_text(p.read_text())",
    "adds": ("import pathlib,sys;p=pathlib.Path(sys.argv[1]);t=p.read_text();"
             "p.write_text(t if t.startswith('# formatted') else '# formatted\\n'+t)"),
}
CHECKS = {"pytest": f"{sys.executable} -m pytest -q tests/test_core.py", "command": f"{sys.executable} check.py"}
PASSES = (DONE, {**DONE, "required": False}, {**DONE, "required": False})


def _requirement(n: int) -> str:
    return f"`add({n}, {n + 1})` must return the sum of the two numbers of pair {n}."


class _Requests(list):
    """The endpoint's request list; also keeps the request that the current handler thread answers."""

    def __init__(self) -> None:
        super().__init__()
        self.current = threading.local()

    def append(self, body: dict) -> None:
        self.current.body = body
        super().append(body)


class _OneCheckEach(Script):
    """The solver's steps in order; each requirement gets its own check, in whatever order it is asked for."""

    def __init__(self, document: dict) -> None:
        super().__init__(document)
        self.requests = _Requests()

    def _side_call(self, tool: str) -> dict:
        if tool == "spec_obligations_answer":
            return _step(tool, obligations=[
                {"id": f"O{n}", "clause": str(n), "obligation": _requirement(n), "check": f"Add the pair {n}.",
                 "files": ["pkg/core.py"], "source": {"clause": str(n), "quote": _requirement(n)}}
                for n in range(1, COUNT + 1)])
        text = "\n".join(str(row.get("content") or "") for row in self.requests.current.body["messages"])
        n = int(re.search(r"OBLIGATION ID:\nO(\d+)\n", text)[1])
        return _step(tool, source=f"from pkg.core import add\n\ndef test_O{n}_pair():\n"
                                  f"    assert add({n}, {n + 1}) == {2 * n + 1}\n")

    def next_call(self, offered: list[str]) -> dict:
        side = SIDE_TOOLS.intersection(offered)
        return self._side_call(side.pop()) if side else super().next_call(offered)

    def next_forced_call(self, offered: list[str], tool_name: str) -> dict:
        return self._side_call(tool_name) if tool_name in SIDE_TOOLS else super().next_forced_call(offered, tool_name)


@pytest.mark.parametrize("profile", ["hosted", "r2hc3"])
@pytest.mark.parametrize(("check", "formatter"), [("pytest", "nothing"), ("command", "nothing"), ("pytest", "adds")])
def test_the_run_finishes_and_reports_the_check_that_failed_before(tmp_path, monkeypatch, check, formatter, profile):
    monkeypatch.setattr(enginecheck, "Script", _OneCheckEach)
    switches = json.loads((ROOT / f"src/stateframe/profiles/{profile}.json").read_text())["switches"]
    switches.pop("STATEFRAME_CONTEXT_TOKENS", None)  # the scripted endpoint reports its own size
    # Two of the checks may run on each version of the code. The finish panel exempts first runs from that
    # limit and reruns known failures first, so no failure would be left without a current result to report.
    switches.update({bounds.MAX_RUNS_ENV: "2", bounds.REVISION_BUDGET_ENV: "600", "STATEFRAME_CHECK_VALIDATOR": "off",
                     "STATEFRAME_FINISH_PANEL": "off"})
    hooks = tmp_path / "hooks.json"
    hooks.write_text(json.dumps({"schema": "stateframe-hooks/1", "hooks": [
        {"name": "format", "event": "post_tool", "tools": ["str_replace"], "writes": "changed",
         "argv": [sys.executable, "-c", FORMATTERS[formatter], "{paths}"]}]}))
    edits = [_step("str_replace", path="pkg/core.py", old_str=old, new_str=new)
             for old, new in (("return a - b", RIGHT), (RIGHT, WRONG), (WRONG, AGAIN))]
    read = _step("read", path="pkg/core.py")
    scenario = _scenario(tmp_path, [
        edits[0], _step("run_tests"), read, read, edits[1], read, read, edits[2], _step("run_tests"), *PASSES],
        starter="return a - b", profile_switches=switches)
    files = {**scenario.files, "check.py": (WRITES + "from pkg.core import add\nassert add(2, 3) == 5\n").encode(),
             "tests/test_core.py": ("from pkg.core import add\n\ndef test_add():\n    " + WRITES
                                    + "    assert add(2, 3) == 5\n").encode()}
    trace = enginecheck.run(replace(
        scenario, files=files, max_turns=30, task="\n\n".join(f"Clause {n}: {_requirement(n)}" for n in range(1, COUNT + 1)),
        cli_args=(*scenario.cli_args, "--hooks", str(hooks), "--test-cmd", CHECKS[check], "--in-place")), tmp_path)
    summary = json.loads((trace.run_dir / "summary.json").read_text())

    assert trace.exit_code == 0 and summary["engine_result"] == "SUBMITTED", trace.output[-4000:]
    assert summary["files_changed"] == summary["applied_in_place"] == ["pkg/core.py"], trace.output[-4000:]
    assert (trace.repo / "pkg/core.py").read_text() == (
        ("# formatted\n" if formatter == "adds" else "") + f"def add(a, b):\n    {AGAIN}\n")
    # Nothing the check wrote is delivered or reported as missing.
    assert not (trace.repo / "build").exists()
    assert "undelivered_test_inputs" not in summary
    records = [json.loads(line) for line in (trace.run_dir / "hooks/records.jsonl").read_text().splitlines()]
    assert [(row["hook"], row["exit_code"]) for row in records] == [("format", 0)] * 3

    if check == "command":  # generated checks are written only for pytest
        assert "generated_checks" not in summary
        return
    failed = {row["obligation_id"] for row in _events(trace, "witness_executed") if row["outcome"] == "product_red"}
    ran = [row["ran"] for row in _events(trace, bounds.EVENT) if row["ran"]]
    rows = summary["generated_checks"]["checks"]
    assert {row["state"] for row in rows} == {"not run"}, (rows, ran)
    earlier = {row["check_id"] for row in rows if row.get("failed_earlier")}
    assert earlier and earlier == failed & {row["check_id"] for row in rows}, (rows, failed, ran)
    assert terminal_lines(summary["generated_checks"]).count(
        "      failed on an earlier version of the code and has not run since") == len(earlier)
