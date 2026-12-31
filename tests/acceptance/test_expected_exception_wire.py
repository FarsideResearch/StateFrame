"""A whole run: a generated check expects an exception and the product does not raise it.

The failure reaches the model with the expected exception and the line, done is not refused,
and a product repaired to raise turns the check green.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest
from _timeouts import scaled
from engine_run import run_monitored
from stateframe.scripted_endpoint import Script, serve

from ._support import copy_repo, environment, read_measurement_events

pytestmark = pytest.mark.host_sandbox

REQUIREMENTS = ("publish() must raise ValueError for an empty list.", "Keep VALUE a string.")
TASK = "\n".join(f"{number}. {text}" for number, text in enumerate(REQUIREMENTS, start=1))
OBLIGATIONS = [{
    "id": f"O{number}", "clause": str(number), "obligation": text, "check": "Call it and assert the result.",
    "depends_on": [], "files": ["rules.py"], "source": {"quote": f"{number}. {text}", "clause": str(number)},
    "why": "Callers rely on it.", "kind": "behavior",
} for number, text in enumerate(REQUIREMENTS, start=1)]
EXPECTS_RAISE = ("import pytest\nfrom rules import publish\n\ndef test_O1_behavior():\n"
                 "    with pytest.raises(ValueError):\n        publish([])\n")
ORDINARY = "from rules import publish\n\ndef test_O1_behavior():\n    assert publish([]) == 0\n"
FAILING = "from rules import publish\n\ndef test_O1_behavior():\n    assert publish([]) == 1\n"
SECOND = "from app import VALUE\n\ndef test_O2_behavior():\n    assert isinstance(VALUE, str)\n"
SILENT = "def publish(edits):\n    return len(edits)\n"
NOT_RAISED = "DID NOT RAISE <class 'ValueError'> [tests/_witness/test_W_O1.py:5]"
EDIT = {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": 'VALUE = "before"',
                                             "new_str": 'VALUE = "after"'}}
REPAIR = {"tool": "str_replace", "arguments": {
    "path": "rules.py", "old_str": "    return len(edits)\n",
    "new_str": "    if not edits:\n        raise ValueError('no edits')\n    return len(edits)\n"}}
PROFILES = {
    "r2hc3": (("--profile", "r2hc3"), [65536]),
    "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), [262144]),
}


class _Requests(list):
    """Remember, per server thread, which request is being answered."""

    def __init__(self) -> None:
        super().__init__()
        self.current = threading.local()

    def append(self, body: dict) -> None:
        self.current.body = body
        super().append(body)


class _ByTool(Script):
    """Answer a side call by the one tool it offers; solver turns take the steps in order.

    The check author runs beside the solver, so arrival order cannot pick the answer.
    """

    def __init__(self, document: dict, check: str) -> None:
        super().__init__(document)
        self.check = check
        self.requests = _Requests()

    def _side(self, offered: list[str]) -> dict | None:
        if "spec_obligations_answer" in offered:
            return {"tool": "spec_obligations_answer", "arguments": {"obligations": OBLIGATIONS}}
        if "decide2_answer" not in offered:
            return None
        asked = json.dumps(self.requests.current.body["messages"])
        source = self.check if "OBLIGATION ID:\\nO1" in asked or "OBLIGATION ID: O1" in asked else SECOND
        return {"tool": "decide2_answer", "arguments": {"source": source}}

    def next_call(self, offered: list[str]) -> dict:
        return self._side(offered) or super().next_call(offered)

    def next_forced_call(self, offered: list[str], forced: str) -> dict:
        return self._side(offered) or super().next_forced_call(offered, forced)


def _run(tmp_path: Path, profile: str, check: str, edits: list[dict], record_property) -> tuple[list[str], list[dict]]:
    flags, slots = PROFILES[profile]
    repo = copy_repo(tmp_path)
    (repo / "rules.py").write_text(SILENT, encoding="utf-8")
    script = _ByTool({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": slots, "steps": [
        *edits,
        {"tool": "run_tests", "arguments": {"target": "tests/test_app.py"}},
        {"tool": "done", "arguments": {"summary": "Changed the app."}},
    ]}, check)
    server = serve(script)
    try:
        process = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(tmp_path / "run"), "--test-python", sys.executable,
             "--max-turns", "12", "--quiet", *flags],
            env={**environment(), "DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"},
            capture_output=True, text=True, expected_seconds=scaled(240), check=False)
    finally:
        server.shutdown()
        server.server_close()
    wire = [json.dumps(request, sort_keys=True).replace(str(tmp_path), "<tmp>") for request in script.requests]
    record_property("all_requests", json.dumps(sorted(wire)))
    events = [event for event in read_measurement_events(tmp_path / "run")
              if event.get("kind") == "witness_executed" and event.get("obligation_id") == "O1"]
    assert events, process.stdout + process.stderr
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    # One done call was scripted: a refusal would show as further solver requests and no success.
    assert summary["succeeded"] is True, process.stdout + process.stderr
    return wire, events


@pytest.mark.parametrize("profile", PROFILES)
def test_the_missing_exception_is_reported_and_done_passes(tmp_path, record_property, profile):
    wire, events = _run(tmp_path, profile, EXPECTS_RAISE, [EDIT], record_property)
    assert (events[-1]["outcome"], events[-1].get("not_raised")) == ("product_red", True)
    # The hosted profile lists every failing generated check in one panel with one warning.
    warning = "can be wrong" if profile == "hosted" else "may be wrong"
    assert any(NOT_RAISED in request and warning in request for request in wire)


@pytest.mark.parametrize("profile", PROFILES)
def test_the_repaired_product_turns_the_check_green(tmp_path, record_property, profile):
    _, events = _run(tmp_path, profile, EXPECTS_RAISE, [EDIT, REPAIR], record_property)
    assert events[-1]["outcome"] == "pass"


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("check", [ORDINARY, FAILING], ids=["passing", "failing"])
def test_a_run_without_such_a_check(tmp_path, record_property, profile, check):
    """The recorded requests are compared with the release before this change."""
    if check == FAILING:
        # An ordinary failure still refuses done; repair it so the run can finish.
        repair = {"tool": "str_replace", "arguments": {
            "path": "rules.py", "old_str": "return len(edits)", "new_str": "return len(edits) or 1"}}
        wire, _ = _run(tmp_path, profile, check, [EDIT, repair], record_property)
    else:
        wire, _ = _run(tmp_path, profile, check, [EDIT], record_property)
    assert not any("DID NOT RAISE" in request or "may be wrong, so this" in request for request in wire)
