"""Native receipts for an explicit completion-owner menu refusal."""

from __future__ import annotations

import hashlib
import json
import signal
import sys
import time
from pathlib import Path

import pytest
from _journal import journal_bytes, measurement_blob, measurement_events
from _timeouts import scaled
from engine_run import run_monitored, start_monitored
from enginecheck import Scenario, _engine_environment, _write_repo, run
from enginecheck.resume import _engine_arguments, _HoldAfterTurns
from fixtures.process_signals import record_identity, signal_run_verified
from test_checkpoint_b_resume_fidelity import (
    _engine_child_pid,
    _wait_for_checkpoint,
    _wait_pid_gone,
)

from stateframe.scripted_endpoint import Script, serve

pytestmark = pytest.mark.host_sandbox

_FILES = {
    "answer.py": b"def answer():\n    return 1\n",
    "tests/test_answer.py": (
        b"from answer import answer\n\ndef test_answer():\n    assert answer() == 2\n"
    ),
}
_REQUIREMENTS = (
    "Return the integer 2 from answer().",
    "Keep answer() callable without arguments.",
)
_TASK = "\n".join(f"{index}. {text}" for index, text in enumerate(_REQUIREMENTS, 1))
_EXTRACT = {"tool": "spec_obligations_answer", "arguments": {"obligations": [
    {"id": f"O{index}", "clause": str(index), "obligation": text, "check": check,
     "files": ["answer.py"], "kind": kind, "source": {"quote": text, "clause": str(index)}}
    for index, (text, check, kind) in enumerate(zip(
        _REQUIREMENTS, ("Assert that answer() returns 2.", "Call answer() without arguments."),
        ("behavior", "compat"), strict=True,
    ), 1)
]}}
_READ = {"tool": "read", "arguments": {"path": "answer.py"}}
_READ_TEST = {"tool": "read", "arguments": {"path": "tests/test_answer.py"}}
_DECIDE = {"tool": "decide", "arguments": {
    "approach": "Change the return value in answer.py.",
    "decisive_factor": "The public check requires the integer 2.",
    "disqualifier": "Keep answer() callable without arguments.",
}, "also": [_READ_TEST]}
_PREDICT = {"tool": "predict", "arguments": {
    "path": "answer.py", "old_str": "return 1", "new_str": "return 2",
    "selectors": ["tests/test_answer.py"],
}}
_FINISH = [
    {"tool": "str_replace", "arguments": {
        "path": "answer.py", "old_str": "return 1", "new_str": "return 2",
    }},
    {"tool": "run_tests", "arguments": {"target": "tests/test_answer.py"}},
    {"tool": "done", "arguments": {"summary": "answer() returns 2 and the public check passed."}},
]
_MISSING_TOOL = "unregistered_native_tool"
_MENU_REPLY = (
    "[kernel-menu] This action is unavailable under this turn's tool authority. "
    "Choose a callable action from the current menu."
)
_CLI = ("--target", "answer.py", "--check", "tests/test_answer.py",
        "--no-run-environment", "--shell", "off", "--no-web", "--no-project-hooks")
_SWITCHES = {
    "STATEFRAME_MENU_AVAILABILITY_TAIL": "on",
    "STATEFRAME_KEEP_TOOL_DEFINITIONS": "on",
}


def _scenario(steps: list[dict]) -> Scenario:
    return Scenario(files=_FILES, task=_TASK, steps=steps, switches=_SWITCHES,
                    max_turns=12, cli_args=_CLI)


def _events(events: list[dict], kind: str, **fields: object) -> list[dict]:
    return [
        event for event in events
        if event["kind"] == kind and all(event.get(key) == value for key, value in fields.items())
    ]


def _selected(events: list[dict], tool: str) -> dict:
    selected, = [
        event for event in _events(events, "native_batch_action_selected")
        if event["tool_call"]["function"]["name"] == tool
    ]
    return selected


def _sent_menu(run_dir: Path, events: list[dict], request_id: str,
               provider_requests: list[bytes]) -> tuple[set[str], set[str]]:
    submission, = _events(events, "request_submitted", request_id=request_id)
    wire, = [
        raw for raw in provider_requests
        if "sha256:" + hashlib.sha256(raw).hexdigest() == submission["request_body_digest"]
    ]
    contract = submission["request_action_contract"]
    if "$blob" in contract:
        contract = json.loads(measurement_blob(run_dir, contract["$blob"]))
    assert contract["request_id"] == request_id
    body = json.loads(wire)
    listed = {tool["function"]["name"] for tool in body["tools"]}
    assert listed == set(contract["advertised_actions"])
    callable_now = set(contract["callable_actions"])
    assert callable_now < listed
    note, = [
        line for message in body["messages"]
        for line in (message.get("content") or "").splitlines()
        if line.startswith("[Tool menu | this turn] callable now: ")
    ]
    displayed, unavailable = note.removeprefix("[Tool menu | this turn] callable now: ").split(
        ". Temporarily unavailable under this turn's authority: "
    )
    assert set(displayed.split(", ")) == callable_now
    assert set(unavailable.removesuffix(".").split(", ")) == listed - callable_now
    return listed, callable_now


def _receipt(events: list[dict], selected: dict) -> tuple[dict, dict]:
    call = selected["tool_call"]
    closed, = [
        event for event in events
        if event["kind"] in {"native_batch_action_closed", "native_batch_action_force_closed"}
        and event.get("tool_call_id") == call["id"]
    ]
    receipt, = _events(events, "native_batch_call_receipt", tool_call_id=call["id"])
    for event in (closed, receipt):
        for key in ("origin_request_id", "origin_response_event_id", "batch_index"):
            assert event[key] == selected[key]
    assert receipt["tool"] == call["function"]["name"]
    assert selected["sequence"] < closed["sequence"] < receipt["sequence"]
    return closed, receipt


def _assert_denial(events: list[dict], selected: dict) -> dict:
    call = selected["tool_call"]
    denied, = _events(events, "owner_menu_dispatch_refused",
                      request_id=selected["origin_request_id"], tool_name=call["function"]["name"])
    assert denied["producer"] == "kernel_completion_owner"
    assert denied["dispatch"] is False
    closed, receipt = _receipt(events, selected)
    assert selected["sequence"] < denied["sequence"] < closed["sequence"]
    assert (receipt["receipt_status"], closed["result"]) == ("REJECTED", "REFUSED_PREDISPATCH")
    assert receipt["receipt_reason"] == f"RESULT_REFUSED_PREDISPATCH: {_MENU_REPLY}"
    return receipt


def _tool_reply(body: dict, call_id: str) -> str:
    reply, = [
        message["content"] for message in body["messages"]
        if message["role"] == "tool" and message.get("tool_call_id") == call_id
    ]
    return reply


def _reply_request(requests: list[dict], call_id: str) -> dict:
    body, = [
        body for body in requests
        if any(message.get("tool_call_id") == call_id for message in body["messages"])
    ]
    return body


def _assert_model_refusal(body: dict, receipt: dict) -> None:
    assert _tool_reply(body, receipt["tool_call_id"]) == _MENU_REPLY
    expected = f"call {receipt['batch_index']} {receipt['tool']}: REJECTED(reason={receipt['receipt_reason']})"
    text = "\n".join(message.get("content") or "" for message in body["messages"])
    assert text.count(expected) == 1


def test_request_scoped_refusal_is_closed_once_and_survives_resume(tmp_path: Path) -> None:
    prefix = [_EXTRACT, _READ, _DECIDE, _PREDICT]
    scenario = _scenario([*prefix, *_FINISH])
    run_dir, repo = tmp_path / "run", tmp_path / "repo"
    _write_repo(repo, scenario.files)
    environment = _engine_environment(scenario.switches)
    # Extraction is a forced side call. Hold the next ordinary request after predict.
    held = _HoldAfterTurns({"steps": prefix, "tokenize": {"mode": "ok"}}, turns=3)
    endpoint = serve(held)
    url = f"http://127.0.0.1:{endpoint.server_port}/v1"
    arguments = _engine_arguments(scenario, repo, run_dir, url)
    try:
        with start_monitored(
            [*arguments, "--keep-checkpoints"], env=environment, run_dir=run_dir,
            expected_seconds=scaled(120), step="capture native menu refusals",
        ) as process:
            assert held.held.wait(scaled(120)), process.stdout_text + process.stderr_text
            checkpoint_sends = len(held.requests) - 1
            _wait_for_checkpoint(run_dir, process, checkpoint_sends)
            pid = _engine_child_pid(process.pid)
            identity = record_identity(pid, launched_after=0, command_fragment="_child.py")
            signal_run_verified(
                run_dir, pid, identity, signal.SIGKILL,
                deadline=time.monotonic() + scaled(120), what="checkpoint native-receipt interruption",
            )
            held.release.set()
            _wait_pid_gone(pid)
    finally:
        held.release.set()
        endpoint.shutdown()
        endpoint.server_close()

    held.assert_consumed()
    events = measurement_events(run_dir)
    decide = _selected(events, "decide")
    predict = _selected(events, "predict")
    assert decide["origin_request_id"] != predict["origin_request_id"]
    for selected in (decide, predict):
        request_id = selected["origin_request_id"]
        listed, callable_now = _sent_menu(run_dir, events, request_id, held.request_bytes)
        assert "read" in callable_now
        assert selected["tool_call"]["function"]["name"] in listed - callable_now

    decide_receipt = _assert_denial(events, decide)
    predict_receipt = _assert_denial(events, predict)
    # The sibling executes through the read handler after the refusal settles.
    joined = _events(events, "native_batch_action_selected", origin_request_id=decide["origin_request_id"])
    first, sibling = joined
    assert first == decide
    assert sibling["tool_call"]["function"]["name"] == "read"
    assert json.loads(sibling["tool_call"]["function"]["arguments"]) == _READ_TEST["arguments"]
    assert [row["batch_index"] for row in joined] == [0, 1]
    assert [row["new_model_request"] for row in joined] == [True, False]
    assert sibling["origin_response_event_id"] == decide["origin_response_event_id"]
    sibling_closed, sibling_receipt = _receipt(events, sibling)
    assert sibling_receipt["receipt_status"] == "APPLIED"
    wire_after_batch = held.requests[-2]
    assert "assert answer() == 2" in _tool_reply(wire_after_batch, sibling_receipt["tool_call_id"])
    next_submission, = _events(events, "request_submitted", request_id=predict["origin_request_id"])
    assert (
        decide_receipt["sequence"] < sibling["sequence"]
        < sibling_closed["sequence"] < next_submission["sequence"]
    )

    _assert_model_refusal(held.requests[-1], predict_receipt)
    before_resume = journal_bytes(run_dir, decompress=True)
    script = Script({"steps": _FINISH, "tokenize": {"mode": "ok"}})
    endpoint = serve(script)
    try:
        resumed = run_monitored(
            [sys.executable, "-m", "stateframe", "resume", str(run_dir), "--quiet",
             "--endpoint", f"http://127.0.0.1:{endpoint.server_port}/v1", "--keep-checkpoints"],
            env=environment, run_dir=run_dir, expected_seconds=scaled(120),
            step="resume after native menu refusal", check=False,
        )
    finally:
        endpoint.shutdown()
        endpoint.server_close()
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    script.assert_consumed()
    _assert_model_refusal(script.requests[0], predict_receipt)

    archived = run_dir / "attempts" / "1"
    assert journal_bytes(archived, decompress=True) == before_resume
    resume = json.loads((run_dir / "summary.json").read_text())["resume"]
    assert resume["faithful"] is True
    assert resume["divergence"] is None
    assert resume["replayed"] == checkpoint_sends
    resumed_events = measurement_events(run_dir)
    for original in (decide_receipt, predict_receipt):
        receipt, = _events(resumed_events, "native_batch_call_receipt", tool_call_id=original["tool_call_id"])
        # Replay uses a new journal ID and checksum chain; the logical receipt stays unique.
        fields = ("batch_index", "origin_request_id", "receipt_status", "receipt_reason", "tool", "tool_call_id")
        assert [receipt[field] for field in fields] == [original[field] for field in fields]
        selected = _selected(resumed_events, original["tool"])
        assert receipt == _assert_denial(resumed_events, selected)


def test_unregistered_native_call_stays_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = Script.next_call

    def send_unregistered_call(script: Script, offered: list[str]) -> dict:
        # Only the mock provider bypasses the advertised schema for this control.
        assert _MISSING_TOOL not in offered
        return original(script, [*offered, _MISSING_TOOL])

    monkeypatch.setattr(Script, "next_call", send_unregistered_call)
    trace = run(_scenario([
        _EXTRACT, _READ, {"tool": _MISSING_TOOL, "arguments": {}}, _READ, *_FINISH,
    ]), tmp_path)
    assert trace.exit_code == 0, trace.output
    selected = _selected(trace.events, _MISSING_TOOL)
    listed, _ = _sent_menu(trace.run_dir, trace.events, selected["origin_request_id"], trace.requests)
    assert _MISSING_TOOL not in listed
    closed, receipt = _receipt(trace.events, selected)
    assert (receipt["receipt_status"], closed["result"]) == ("UNKNOWN", "NO_EXECUTION_RECEIPT")
    assert receipt["receipt_reason"].startswith("RESULT_NO_EXECUTION_RECEIPT:")
    call_id = selected["tool_call"]["id"]
    recovery = _reply_request(trace.request_json, call_id)
    expected = f"call 0 {_MISSING_TOOL}: UNKNOWN(reason={receipt['receipt_reason']})"
    assert any(expected in (message.get("content") or "") for message in recovery["messages"])


def test_callable_tools_keep_their_handler_receipts(tmp_path: Path) -> None:
    # Match the standalone native registry advisory control.
    profile_path = Path(__file__).resolve().parents[1] / "src/stateframe/profiles/r2hc3.json"
    profile = json.loads(profile_path.read_text())
    profile["switches"].update({
        "STATEFRAME_GREENLOCK_MENU_AUTHORITY": "off",
        "STATEFRAME_GREENLOCK_MENU_AUTHORITY_CONTINUATION": "off",
        "STATEFRAME_TOOL_SURFACE": "off",
        "STATEFRAME_CONTINUATION_PREDICT": "on",
    })
    captured_profile = tmp_path / "advisory-profile.json"
    captured_profile.write_text(json.dumps(profile))
    scenario = Scenario(
        files=_FILES,
        task=_TASK,
        steps=[
            _EXTRACT,
            _READ,
            _PREDICT,
            {"tool": "work", "arguments": {
                "ops": [{"op": "claim_implemented", "id": "O1", "evidence_refs": []}],
            }},
            {"tool": "insert_before", "arguments": {
                "path": "answer.py", "target_ref": {}, "new_str": "# Registry probe",
            }},
            *_FINISH,
        ],
        switches={
            **_SWITCHES,
            "STATEFRAME_GREENLOCK_MENU_AUTHORITY": "off",
            "STATEFRAME_GREENLOCK_MENU_AUTHORITY_CONTINUATION": "off",
            "STATEFRAME_TOOL_SURFACE": "off",
            "STATEFRAME_CONTINUATION_PREDICT": "on",
        },
        max_turns=12,
        cli_args=(*_CLI, "--profile", str(captured_profile)),
    )
    trace = run(scenario, tmp_path)
    assert trace.exit_code == 0, trace.output
    replies = {}
    for tool, status in (("predict", "APPLIED"), ("work", "APPLIED"), ("insert_before", "REJECTED")):
        selected = _selected(trace.events, tool)
        request_id = selected["origin_request_id"]
        _, callable_now = _sent_menu(trace.run_dir, trace.events, request_id, trace.requests)
        assert tool in callable_now
        assert not _events(trace.events, "owner_menu_dispatch_refused", request_id=request_id, tool_name=tool)
        closed, receipt = _receipt(trace.events, selected)
        assert receipt["receipt_status"] == status
        if tool == "insert_before":
            assert closed["result"] == "REJECTED"
            assert receipt["receipt_reason"].startswith("RESULT_REJECTED:")
        call_id = receipt["tool_call_id"]
        replies[tool] = _tool_reply(_reply_request(trace.request_json, call_id), call_id)

    assert json.loads(replies["predict"])["applied_to_scratch"] is True
    assert replies["work"].startswith("[work] INTENT RECORDED:")
    assert replies["insert_before"].startswith("insert_before REJECTED [TARGET_REF]:")
