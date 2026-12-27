"""A refused public probe returns a decision through the native CLI."""
from __future__ import annotations

import json
import re
import sys
from http.server import ThreadingHTTPServer
from threading import Thread

import enginecheck
import pytest
from engine_run import run_monitored

from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, make_handler

CHECK_FILE = "tests/test_counter.py"
CLAUSE = 'Fix counter.count_words("oak pine") in counter.py so it returns 2.'
TASK = f"{CLAUSE} Preserve zero for the empty string."
CHECK = '''from counter import count_words


def test_empty():
    assert count_words("") == 0


def test_two_words():
    assert count_words("oak pine") == 2
'''
PREFIX = "behavior witness UNRUNNABLE "
MENU = re.compile(r"\[Tool menu \| this turn\] callable now: ([^.]+)\.")
STALE_CLAUSE_ID = "recovered-clause-" * 12
DECISION_FIELDS = {"admitted", "certifies_clause", "clause_id", "executed", "reason", "result"}


class RefusalScript(Script):
    """Follow the CLI's offered actions and issue one bounded probe."""

    def __init__(self, batched: bool, clause_id: str = "obl-000"):
        super().__init__({"model": "scripted", "strict_openai": True})
        self.batched = batched
        self.actions = set()
        self.clause_id = clause_id

    def next_forced_call(self, offered, tool_name):
        if tool_name == "spec_obligations_answer":
            return {"tool": tool_name, "arguments": {"obligations": [{
                "id": "O1", "clause": "intro", "obligation": CLAUSE,
                "check": 'Call count_words("oak pine") and expect two.',
                "depends_on": [], "files": ["counter.py"], "kind": "behavior",
                "source": {"clause": "intro", "quote": CLAUSE},
            }]}}
        if tool_name == "decide2_answer":
            return {"tool": tool_name, "arguments": {"source": CHECK}}
        if tool_name == "check_consistency_verdict":
            return {"tool": tool_name, "arguments": {
                "verdict": "consistent", "document_sentence": "", "check_line": "", "reason": "fixture",
            }}
        return {"tool": tool_name, "arguments": {}}

    def next_call(self, offered):
        if len(self.requests) > 32:
            raise ScriptStepUnavailable("refusal fixture request limit")
        messages = self.requests[-1]["messages"]
        menus = [match.group(1).split(", ") for message in messages
                 for match in MENU.finditer(message.get("content") or "")]
        callable_tools = set(offered).intersection(menus[-1]) if menus else set(offered)
        read = {"tool": "read", "arguments": {"path": "counter.py"}}
        if "probe" in callable_tools and "probe" not in self.actions:
            self.actions.add("probe")
            step = {"tool": "probe", "arguments": {
                "mode": "behavior_witness", "clause_id": self.clause_id, "entrypoint": "count_words",
                "input": {"text": "oak pine"}, "expected": "2", "rationale": CLAUSE,
            }}
            if self.batched:
                assert "read" in callable_tools
                step["also"] = [read]
            return step
        for step in (
            read,
            {"tool": "run_tests", "arguments": {"target": CHECK_FILE}},
            {"tool": "str_replace", "arguments": {"path": "counter.py", "old_str": "    return 0",
                                                  "new_str": "    return len(text.split())"}},
            {"tool": "done", "arguments": {"summary": "The counter counts words."}},
        ):
            if step["tool"] in callable_tools and step["tool"] not in self.actions:
                self.actions.add(step["tool"])
                return step
        if "done" in callable_tools:
            return {"tool": "done", "arguments": {"summary": "The counter counts words."}}
        if "read" in callable_tools:
            return read
        raise ScriptStepUnavailable("no scripted action is callable")


def _batch_refusals(packets, run):
    events = enginecheck.measurement_events(run)
    [batch] = [event for event in events if event["kind"] == "native_batch_received"
               and [call["function"]["name"] for call in event["calls"]] == ["probe", "read"]]
    selected = [event["tool_call"]["function"]["name"] for event in events
                if event["kind"] == "native_batch_action_selected"
                and event["origin_request_id"] == batch["request_id"]]
    assert selected == ["probe", "read"]

    # The last call owns the linked reply. The earlier decision stays in the
    # public action ledger on the next request.
    refusals = []
    for packet in packets:
        for message in packet["messages"]:
            content = message.get("content") or ""
            if message["role"] != "user" or not content.startswith("[StateFrame]\n"):
                continue
            frame, _ = json.JSONDecoder().raw_decode(content.partition("\n")[2])
            ledger = frame["state"].get("framefit5", {}).get("action_ledger", {})
            for action in ledger.get("unclassified_actions", ()):
                receipt = action.get("result_receipt") or ""
                if receipt.startswith(PREFIX):
                    refusals.append(receipt.removeprefix(PREFIX))
    return refusals


def _linked_refusals(packets):
    refusals = []
    for packet in packets:
        messages = packet["messages"]
        for row in messages:
            content = row.get("content") or ""
            if row["role"] != "tool" or PREFIX not in content:
                continue
            [call] = [call for message in messages for call in message.get("tool_calls", ())
                      if call["id"] == row["tool_call_id"]]
            assert call["function"]["name"] == "probe"
            refusals.append(content.partition(PREFIX)[2])
    return refusals


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("batched", "clause_id", "expected_public_id"), [
    pytest.param(False, "obl-000", "obl-000", id="single"),
    pytest.param(True, "obl-000", "obl-000", id="batch"),
    pytest.param(True, STALE_CLAUSE_ID, "", id="batch-stale-id"),
])
def test_native_probe_refusal_projects_only_decision(tmp_path, batched, clause_id, expected_public_id):
    repo = tmp_path / "repo"
    run = tmp_path / "run"
    enginecheck._write_repo(repo, {
        "counter.py": b"def count_words(text):\n    return 0\n", CHECK_FILE: CHECK.encode(),
    })
    script = RefusalScript(batched, clause_id)

    class Handler(make_handler(script)):
        def log_message(self, *_args):
            return

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [
                    {"id": script.model, "object": "model", "context_length": 262144},
                ]})
                return
            super().do_GET()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = run_monitored(
                [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
                 "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", script.model,
                 "--run-dir", str(run), "--max-turns", "12", "--quiet", "--json", "--test-python",
                 sys.executable, "--no-run-environment", "--check", CHECK_FILE, "--target", "counter.py"],
                env=enginecheck._engine_environment({"NO_PROXY": "127.0.0.1"}), expected_seconds=150,
                run_dir=run, step="native probe refusal", check=False,
            )
        finally:
            server.shutdown()
            worker.join(timeout=3)

    effective = json.loads((run / "spec.json").read_text())["environment"]
    assert all(effective.get(key) == "on" for key in (
        "STATEFRAME_PROBE", "STATEFRAME_BEHAVIOR_WITNESS", "STATEFRAME_PROBE_REFUSAL_SETTLE",
        "STATEFRAME_COMPLETION_OWNER",
    ))
    assert not script.strict_openai_errors
    assert "probe" in script.actions
    payloads = _batch_refusals(script.requests, run) if batched else _linked_refusals(script.requests)
    assert payloads, (result.returncode, sorted(script.actions))
    for payload in payloads:
        refusal, _ = json.JSONDecoder().raw_decode(payload)
        assert set(refusal) == DECISION_FIELDS
        assert refusal == {
            "clause_id": expected_public_id, "reason": "entrypoint_not_public_shape", "result": "UNRUNNABLE",
            "admitted": False, "executed": False, "certifies_clause": False,
        }
