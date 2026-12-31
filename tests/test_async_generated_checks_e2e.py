"""Whole runs on an async project that has no pytest plugin for coroutine tests.

The model writes `async def test_...` for such a project. StateFrame runs the check itself, records the
result and shows a failure to the model. The check never refuses `done` on its own.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
from _journal import measurement_events
from engine_run import run_monitored, sandbox_test_python
from test_jit_wire_delivery_e2e import _step
from test_multi_file_run_result import LINUX, PROFILES, _environment, _serve, _write_shipped_profile

from stateframe.scripted_endpoint import Script

pytestmark = [pytest.mark.host_sandbox, LINUX, pytest.mark.parametrize(("name", "slot"), PROFILES)]
REQUIREMENT = "Support negative inputs to add."
TASK = f"Return the arithmetic sum from pkg/core.py. {REQUIREMENT}"
STARTER = "return a - b"
RIGHT = "return a + b"
WRONG = "return abs(a) + b"
ASYNC_CHECK = "from pkg.core import add\n\n\nasync def test_O1_negative():\n    assert await add(-2, 3) == 1\n"
SYNC_CHECK = ("import asyncio\n\nfrom pkg.core import add\n\n\ndef test_O1_negative():\n"
              "    assert asyncio.run(add(-2, 3)) == 1\n")
HANGING_CHECK = ("import asyncio\n\nfrom pkg.core import add\n\n\nasync def test_O1_negative():\n"
                 "    await asyncio.sleep(100_000)\n    assert await add(-2, 3) == 1\n")
SIDE_REPLIES = {
    "spec_obligations_answer": {"obligations": [{
        "id": "O1", "clause": "1", "obligation": REQUIREMENT, "check": "Test add with a negative first operand.",
        "files": ["pkg/core.py"], "source": {"clause": "1", "quote": REQUIREMENT}}]},
    "check_consistency_verdict": {"verdict": "consistent", "reason": "It tests the stated sum."},
}
DONE = _step("done", summary="add returns the sum.")
READ = _step("read", path="pkg/core.py")


class _Endpoint(Script):
    """Answer the engine's own questions by name, and the solver's requests in order."""

    def __init__(self, steps: list[dict[str, object]], check: str) -> None:
        super().__init__({"tokenize": {"mode": "ok"}, "steps": steps})
        self.side = {**SIDE_REPLIES, "decide2_answer": {"source": check}}

    def _side_call(self, offered: list[str]) -> dict[str, object] | None:
        name = next((name for name in offered if name in self.side), None)
        return {"tool": name, "arguments": self.side[name]} if name else None

    def next_call(self, offered: list[str]) -> dict[str, object]:
        return self._side_call(offered) or super().next_call(offered)

    def next_forced_call(self, offered: list[str], tool_name: str) -> dict[str, object]:
        return self._side_call([tool_name]) or super().next_forced_call(offered, tool_name)


def _edit(old: str, new: str) -> dict[str, object]:
    return _step("str_replace", path="pkg/core.py", old_str=old, new_str=new)


def _run(root: Path, name: str, slot: int, check: str, steps: list[dict[str, object]]) -> tuple[Mapping, list, list[str]]:
    repo, run = root / "repo", root / "run"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("")
    (repo / "pkg/core.py").write_text(f"import asyncio\n\n\nasync def add(a, b):\n    await asyncio.sleep(0)\n    {STARTER}\n")
    (repo / "tests/test_core.py").write_text(
        "import asyncio\n\nfrom pkg.core import add\n\n\ndef test_add():\n    assert asyncio.run(add(2, 3)) == 5\n")
    profile = _write_shipped_profile(root, name, STATEFRAME_SPEC_WITNESSES="on")
    script = _Endpoint(steps, check)
    server = _serve(script, slot)
    try:
        with sandbox_test_python(sys.executable) as test_python:
            result = run_monitored(
                [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
                 "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
                 "--run-dir", str(run), "--test-python", test_python, "--check", "tests/test_core.py",
                 "--max-turns", "12", "--profile", str(profile), "--quiet"],
                env=_environment(root), expected_seconds=600, run_dir=run, step=f"{name} async check",
                capture_output=True, text=True)
    finally:
        server.shutdown()
        server.server_close()
    assert (run / "summary.json").is_file(), result.stdout + result.stderr
    script.assert_consumed()
    texts = ["\n".join(str(message.get("content") or "") for message in body["messages"])
             for body in script.requests if len(body.get("tools") or ()) > 1]
    return json.loads((run / "summary.json").read_text()), measurement_events(run), texts


def _results(events: list[Mapping]) -> list[Mapping]:
    return [event for event in events if event.get("kind") == "witness_executed" and event["obligation_id"] == "O1"]


def test_a_check_on_right_code_passes(tmp_path, name, slot):
    summary, events, _ = _run(tmp_path, name, slot, ASYNC_CHECK, [_edit(STARTER, RIGHT), READ, READ, DONE])
    results = _results(events)
    assert results and {row["outcome"] for row in results} == {"pass"}, results
    assert summary["engine_result"] == "SUBMITTED"
    assert summary["generated_checks"] == {"status": "known", "total": 0, "omitted": 0, "checks": []}


@pytest.mark.parametrize("check", [ASYNC_CHECK, SYNC_CHECK], ids=["async", "sync"])
def test_a_check_on_wrong_code_is_shown(tmp_path, name, slot, check):
    summary, events, texts = _run(tmp_path, name, slot, check, [_edit(STARTER, WRONG), READ, READ, DONE])
    assert {row["outcome"] for row in _results(events)} == {"product_red"}, _results(events)
    row, = summary["generated_checks"]["checks"]
    assert (row["check_id"], row["state"]) == ("O1", "failing") and "assert 5 == 1" in row["failure"]
    # The hosted profile lists failing generated checks in its status panel and lets done submit past them.
    panel = name == "hosted"
    label = "[Your changes and finish status]" if panel else "[generated check, failing"
    assert any(label in text and "assert 5 == 1" in text for text in texts)
    kinds = [event["kind"] for event in events]
    between = kinds[kinds.index("witness_executed"):kinds.index("witness_red_delivered")]
    # The hosted profile first asks once whether the failing check agrees with the task.
    assert between.count("request_submitted") <= 1 + panel, "the failure is in the next request"
    deferred = [event for event in events if event.get("kind") in {"done_deferred", "done_refused_open_obligations"}]
    refused = check is SYNC_CHECK and not panel
    assert bool(deferred) is refused, deferred
    assert (summary["engine_result"] == "SUBMITTED") is not refused


def test_a_hanging_check_ends_at_its_time_limit_and_the_run_goes_on(tmp_path, name, slot):
    summary, events, texts = _run(tmp_path, name, slot, HANGING_CHECK, [_edit(STARTER, RIGHT), READ, READ, DONE])
    results = _results(events)
    assert results and {(row["outcome"], row["observation"]) for row in results} == {
        ("setup_error", "TimeoutError: pytest node exceeded its time limit")}, results
    row, = summary["generated_checks"]["checks"]
    assert (row["check_id"], row["state"]) == ("O1", "could not run") and "time limit" in row["failure"]
    assert summary["engine_result"] == "SUBMITTED"
    assert not any("[generated check, failing" in text for text in texts)
