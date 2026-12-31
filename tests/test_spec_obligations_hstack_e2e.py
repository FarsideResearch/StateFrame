"""Live react_repair coverage for the stitched ledger and blind-witness paths."""
from __future__ import annotations

import copy
import gzip
import hashlib
import importlib
import io
import json
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home

from stateframe.engine.probes import react_repair
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, make_handler
from stateframe.task_row import build_row
from stateframe.workcopy import create

pytestmark = pytest.mark.host_sandbox

_TASK = (
    "1. Keep answer() callable from the public module.\n"
    "2. Keep answer() returning an integer.\n"
    "3. Keep the public answer() result equal to 42."
)
_CHECKS = (
    "tests/test_O1.py",
    "tests/test_O2.py",
    "tests/test_behavior.py",
    "tests/test_support.py",
)
_EDIT = {
    "path": "tests/test_behavior.py",
    "old_str": "    pass",
    "new_str": "    assert answer() == 42",
}
# The pinned release predates these switches. Match its menu, guidance, and public check path.
_SPEC_OFF_PARITY_SWITCHES = {
    "STATEFRAME_SPEC_WITNESSES": "off",
    "STATEFRAME_MENU_AVAILABILITY_TAIL": "off",
    "STATEFRAME_OBLIGATIONS_GUIDANCE_GATE": "off",
    "STATEFRAME_VISIBLE_NO_BREAK": "off",
    # The historical wire predates delivery of these rendering blocks.
    "STATEFRAME_JIT_CLEARING_LINES": "off",
    "STATEFRAME_REFUSAL_COMPACT": "off",
    "STATEFRAME_DETREASON_FRONT_DOOR": "off",
    "STATEFRAME_DETREASON_SUFFICIENCY": "off",
}


@dataclass
class _LiveCase:
    result: dict[str, object]
    events: list[dict[str, object]]
    script: Script
    lifecycle: list[tuple[str, object]]
    initializations: list[object]
    model_calls: list[tuple[str, dict[str, object]]]
    test_runs: list[tuple[str | None, str]]
    triages: list[dict[str, object]]
    gates: list[tuple[bool, tuple[str, ...], str, dict[str, object]]]
    witness_responses: list[tuple[str, str]]
    witness_response_order: list[str]


def _obligations() -> list[dict[str, object]]:
    return [
        {
            "id": "O1",
            "clause": "1",
            "obligation": "Keep answer() callable from the public module.",
            "check": "Run tests/test_O1.py::test_O1_x.",
            "depends_on": [],
            "files": ["app/answer.py"],
            "source": {"quote": "1. Keep answer() callable from the public module.",
                       "clause": "1"},
            "why": "Callers need to import the public function.",
            "kind": "compat",
        },
        {
            "id": "O2",
            "clause": "2",
            "obligation": "Keep answer() returning an integer.",
            "check": "Run tests/test_O2.py::test_O2_x.",
            "depends_on": [],
            "files": ["app/answer.py"],
            "source": {"quote": "2. Keep answer() returning an integer.", "clause": "2"},
            "why": "Callers use the return value as an integer.",
            "kind": "behavior",
        },
        {
            "id": "O3",
            "clause": "3",
            "obligation": "The public answer() function returns 42.",
            "check": "Run tests/test_behavior.py::test_O3_x.",
            "depends_on": [],
            "files": ["app/answer.py"],
            "source": {"quote": "3. Keep the public answer() result equal to 42.",
                       "clause": "3"},
            "why": "Callers rely on the public answer value.",
            "kind": "compat",
        },
    ]


def _requested_obligation_id(body: object) -> str | None:
    if not isinstance(body, Mapping):
        return None
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    matches: set[str] = set()
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if isinstance(content, str):
            matches.update(re.findall(r"OBLIGATION ID:\s*(O[1-9][0-9]*)", content))
    return next(iter(matches)) if len(matches) == 1 else None


def _serve_script(
    script: Script, witness_sources: Mapping[str, str],
) -> tuple[ThreadingHTTPServer, threading.Thread, list[tuple[str, str]], list[str]]:
    base_handler = make_handler(script)
    witness_responses: list[tuple[str, str]] = []
    witness_response_order: list[str] = []

    class Handler(base_handler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            body_bytes = (
                gzip.decompress(raw)
                if self.headers.get("Content-Encoding") == "gzip" else raw
            )
            try:
                body = json.loads(body_bytes)
            except (TypeError, ValueError):
                body = None
            self._witness_obligation_id = _requested_obligation_id(body)
            self.rfile = io.BytesIO(raw)
            super().do_POST()

        def _send(self, status: int, payload: object) -> None:
            if status == 200 and isinstance(payload, dict):
                choices = payload.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else None
                message = choice.get("message") if isinstance(choice, dict) else None
                calls = message.get("tool_calls") if isinstance(message, dict) else None
                call = calls[0] if isinstance(calls, list) and calls else None
                function = call.get("function") if isinstance(call, dict) else None
                if (isinstance(function, dict)
                        and function.get("name") == "spec_obligations_answer"):
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    obligations = (arguments.get("obligations")
                                   if isinstance(arguments, Mapping) else None)
                    if isinstance(obligations, list):
                        message["content"] = json.dumps(obligations, ensure_ascii=False)
                        message.pop("tool_calls", None)
                        choice["finish_reason"] = "stop"
                elif (isinstance(function, dict)
                      and function.get("name") == "decide2_answer"):
                    obligation_id = getattr(self, "_witness_obligation_id", None)
                    source = (
                        witness_sources.get(obligation_id)
                        if isinstance(obligation_id, str) else None
                    )
                    if isinstance(source, str) and isinstance(call, dict):
                        call["function"]["arguments"] = json.dumps({"source": source})
                        witness_responses.append((obligation_id, source))
                        witness_response_order.append(obligation_id)
            super()._send(status, payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    return server, server_thread, witness_responses, witness_response_order


def _stop_script_server(
    server: ThreadingHTTPServer, server_thread: threading.Thread,
) -> None:
    shutdown_thread = threading.Thread(target=server.shutdown, daemon=True)
    shutdown_thread.start()
    shutdown_thread.join(timeout=5)
    server.server_close()
    server_thread.join(timeout=5)
    assert not shutdown_thread.is_alive(), "scripted endpoint shutdown step was not reached"
    assert not server_thread.is_alive(), "scripted endpoint serve loop did not stop"


def _build_row(tmp_path: Path, task_id: str) -> dict[str, object]:
    repo = tmp_path / f"{task_id}-repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "answer.py").write_text(
        "def answer() -> int:\n    return 42\n", encoding="utf-8",
    )
    (repo / _CHECKS[0]).write_text(
        "from app.answer import answer\n\n"
        "def test_O1_x():\n"
        "    assert callable(answer)\n",
        encoding="utf-8",
    )
    (repo / _CHECKS[1]).write_text(
        "from app.answer import answer\n\n"
        "def test_O2_x():\n"
        "    assert isinstance(answer(), int)\n",
        encoding="utf-8",
    )
    (repo / _CHECKS[2]).write_text(
        "from app.answer import answer\n\n"
        "def test_O3_x():\n"
        "    pass\n",
        encoding="utf-8",
    )
    (repo / _CHECKS[3]).write_text(
        "from app.answer import answer\n\n"
        "def test_support_contract():\n"
        "    assert answer() == 42\n",
        encoding="utf-8",
    )
    work_copy = create(repo, tmp_path / f"{task_id}-copy")
    row = build_row(
        work_copy,
        task=_TASK,
        checks=list(_CHECKS),
        target="app/answer.py",
        task_id=task_id,
        protect_tests="off",
    )
    row["entry"] = {"fn": "answer", "path": "app/answer.py"}
    return row


def _witness_sources(*, setup_broken: bool, red: bool) -> dict[str, str]:
    if setup_broken:
        o3_source = (
            "import pytest\n\n"
            "from app.answer import answer\n\n"
            "@pytest.fixture\n"
            "def broken_setup():\n"
            "    missing_witness_fixture_setup()\n\n"
            "def test_O3_setup_failure(broken_setup):\n"
            "    assert answer() == 42\n"
        )
    else:
        expected = 0 if red else 42
        o3_source = (
            "from app.answer import answer\n\n"
            "def test_O3_public_answer():\n"
            f"    assert answer() == {expected}\n"
        )
    return {
        "O1": (
            "from app.answer import answer\n\n"
            "def test_O1_public_import():\n"
            "    assert callable(answer)\n"
        ),
        "O2": (
            "from app.answer import answer\n\n"
            "def test_O2_returns_integer():\n"
            "    assert isinstance(answer(), int)\n"
        ),
        "O3": o3_source,
    }


def _script(witness_sources: Mapping[str, str], *, done_attempts: int) -> Script:
    steps: list[dict[str, object]] = [
        {"tool": "spec_obligations_answer", "arguments": {"obligations": _obligations()}},
    ]
    for obligation_id, source in witness_sources.items():
        steps.append({"tool": "decide2_answer", "arguments": {"source": source}})
        if obligation_id != "O3":
            # One clause group is authored before each solver decision.
            steps.append({"tool": "read", "arguments": {"path": "app/answer.py"}})
    steps.extend([
        {"tool": "str_replace", "arguments": _EDIT},
        {"tool": "run_tests", "arguments": {}},
    ])
    steps.extend(
        {"tool": "done", "arguments": {"summary": "The answer behavior is verified."}}
        for _ in range(done_attempts)
    )
    return Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})


def _model_tool_calls(answers: object) -> list[tuple[str, dict[str, object]]]:
    found: list[tuple[str, dict[str, object]]] = []
    if not isinstance(answers, list):
        return found
    for call in answers:
        if not isinstance(call, Mapping):
            continue
        function = call.get("function")
        if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
            continue
        raw = function.get("arguments")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, ValueError):
                raw = {}
        arguments = dict(raw) if isinstance(raw, Mapping) else {}
        found.append((str(function["name"]), arguments))
    return found


def _run_live_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    task_id: str,
    witness_sources: Mapping[str, str],
    done_attempts: int,
    done_submit_mode: str = "off",
) -> _LiveCase:
    blind_witness = importlib.import_module("kernel_blind_witness")
    checkpoint = importlib.import_module("kernel_checkpoint")
    run_dir = tmp_path / f"{task_id}-run"
    (run_dir / "worker" / "measurement-runs").mkdir(parents=True)
    worker_tmp = tmp_path / f"{task_id}-worker-tmp"
    worker_tmp.mkdir()
    home = tmp_path / f"{task_id}-home"
    home.mkdir()
    stateframe_home = Path(isolated_stateframe_home()) / task_id
    stateframe_home.mkdir(parents=True, exist_ok=True)
    row = _build_row(tmp_path, task_id)
    script = _script(witness_sources, done_attempts=done_attempts)
    server, server_thread, witness_responses, witness_response_order = _serve_script(
        script, witness_sources,
    )

    lifecycle: list[tuple[str, object]] = []
    initializations: list[object] = []
    model_calls: list[tuple[str, dict[str, object]]] = []
    test_runs: list[tuple[str | None, str]] = []
    triages: list[dict[str, object]] = []
    gates: list[tuple[bool, tuple[str, ...], str, dict[str, object]]] = []
    context_vars = (
        importlib.import_module("kernel_pilot").ACTIVE_PARENT,
        importlib.import_module("kernel_pilot").ACTIVE_RUNTIME,
        importlib.import_module("kernel_measurement").ACTIVE_REQUEST,
        importlib.import_module("kernel_verdict_identity")._ACTIVE_PROVIDER,
    )
    context_tokens = [(context_var, context_var.set(None)) for context_var in context_vars]

    with monkeypatch.context() as patch:
        patch.setenv("HOME", str(home))
        patch.setenv("STATEFRAME_HOME", str(stateframe_home))
        patch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
        # This script places a solver read between successive author calls.
        patch.setenv("STATEFRAME_SPEC_WITNESS_PARALLEL", "1")
        # Keep the completion compatibility scenario on the legacy receipt contract.
        patch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
        patch.setenv("STATEFRAME_DONE_IS_SUBMIT", done_submit_mode)
        patch.setenv("LIVE_GRADER_FEEDBACK", "DIAGNOSTIC")
        patch.setenv("STATEFRAME_IDEALPATH", "off")
        patch.setenv("STATEFRAME_TURN_MINIMAL_LAUNCH", "off")
        patch.setenv("KERNEL_INTERVENTIONS", "0")
        patch.setenv("FAIR_BRIEF", "0")
        patch.setattr(
            react_repair,
            "API",
            f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
        )
        patch.setattr(react_repair, "MODEL", "scripted")
        patch.setattr(react_repair, "KEY", "")
        patch.setattr(react_repair, "MAX_STEPS", 4 + done_attempts)
        patch.setattr(react_repair, "POC", run_dir / "worker")
        patch.setattr(tempfile, "tempdir", str(worker_tmp))

        original_restore = checkpoint.restore_point

        def record_restore(*args: object, **kwargs: object) -> object:
            result = original_restore(*args, **kwargs)
            lifecycle.append(("restore", result))
            return result

        patch.setattr(checkpoint, "restore_point", record_restore)

        original_initialize = react_repair._initialize_spec_obligations

        def record_initialize(*args: object, **kwargs: object) -> object:
            initializations.append(None)
            lifecycle.append(("extract", len(initializations)))
            return original_initialize(*args, **kwargs)

        patch.setattr(react_repair, "_initialize_spec_obligations", record_initialize)

        original_ask = react_repair.ask_tools

        def capture_ask(*args: object, **kwargs: object):
            content, calls = original_ask(*args, **kwargs)
            model_calls.extend(_model_tool_calls(calls))
            return content, calls

        patch.setattr(react_repair, "ask_tools", capture_ask)

        original_run_tests = react_repair.run_tests

        def capture_run_tests(root, fn, explicit, rel_hint=None, row=None):
            observation = original_run_tests(root, fn, explicit, rel_hint, row=row)
            test_runs.append((explicit, str(observation)))
            return observation

        patch.setattr(react_repair, "run_tests", capture_run_tests)

        original_triage = blind_witness.triage_witnesses

        def capture_triage(*args: object, **kwargs: object) -> dict[str, object]:
            result = original_triage(*args, **kwargs)
            triages.append(copy.deepcopy(result))
            return result

        patch.setattr(blind_witness, "triage_witnesses", capture_triage)

        original_gate = blind_witness.witness_gate

        def capture_gate(state: object, receipts: object):
            result = original_gate(state, receipts)
            recorded = copy.deepcopy(dict(receipts)) if isinstance(receipts, Mapping) else {}
            gates.append((*result, recorded))
            return result

        patch.setattr(blind_witness, "witness_gate", capture_gate)

        try:
            result = react_repair.work(row)
        finally:
            for context_var, token in context_tokens:
                context_var.reset(token)
            _stop_script_server(server, server_thread)

    script.assert_consumed()
    assert isinstance(result, dict), "live react_repair turn loop returned no run result"
    return _LiveCase(
        result=result,
        events=measurement_events(run_dir),
        script=script,
        lifecycle=lifecycle,
        initializations=initializations,
        model_calls=model_calls,
        test_runs=test_runs,
        triages=triages,
        gates=gates,
        witness_responses=witness_responses,
        witness_response_order=witness_response_order,
    )


def _assert_witness_responses_match_requests(case: _LiveCase) -> None:
    expected = _witness_sources(
        setup_broken=any(
            "missing_witness_fixture_setup" in source
            for _obligation_id, source in case.witness_responses
        ),
        red=any("== 0" in source for _obligation_id, source in case.witness_responses),
    )
    assert len(case.witness_responses) == 3
    assert dict(case.witness_responses) == expected
    assert len({obligation_id for obligation_id, _source in case.witness_responses}) == 3
    assert case.witness_response_order == ["O1", "O2", "O3"]
    waves = [event for event in case.events if event.get("kind") == "blind_witness_authoring_wave"]
    assert [(event["attempted_count"], event["pending_count"]) for event in waves] == [
        (1, 2), (1, 1), (1, 0),
    ]


def _assert_one_extraction_after_restore(case: _LiveCase) -> None:
    extraction_events = [event for event in case.events
                         if event.get("kind") == "spec_obligations_extract"]
    assert len(extraction_events) == 1
    assert extraction_events[0].get("outcome") == "model"
    assert len(case.initializations) == 1
    restore_positions = [i for i, (kind, _value) in enumerate(case.lifecycle)
                         if kind == "restore"]
    extraction_positions = [i for i, (kind, _value) in enumerate(case.lifecycle)
                            if kind == "extract"]
    assert len(restore_positions) == 1, "checkpoint restore step was not reached exactly once"
    assert len(extraction_positions) == 1, "obligation extraction ran more than once"
    assert restore_positions[0] < extraction_positions[0]


def _assert_full_suite_run_was_green(case: _LiveCase) -> None:
    run_test_calls = [arguments for name, arguments in case.model_calls if name == "run_tests"]
    assert run_test_calls and all("target" not in arguments for arguments in run_test_calls)
    assert case.test_runs, "run_tests tool did not execute a test suite"
    assert all("pytest exit 0" in observation for _selector, observation in case.test_runs), (
        case.test_runs
    )
    covered = {
        path
        for selector, observation in case.test_runs
        for path in _CHECKS
        if (selector is not None and selector.split("::", 1)[0].endswith(path))
        or (selector is None and path in observation)
    }
    assert covered >= set(_CHECKS), f"full test suite did not cover every declared file: {covered}"


def _assert_o3_checked_after_edit(events: list[dict[str, object]]) -> int:
    extracted, = [event["event"]["obligations"] for event in events
                  if event.get("kind") == "spec_obligation_ledger_event"
                  and event["event"]["op"] == "extracted"]
    o3, = [item for item in extracted if item["id"] == "O3"]
    assert o3["check"] == "Run tests/test_behavior.py::test_O3_x."
    edit, = [event["receipt"] for event in events
             if event.get("kind") == "action_receipt_amended"
             and event["receipt"].get("target_path") == _EDIT["path"]
             and "after_digest" in event["receipt"]]
    full_check, = [event["receipt"] for event in events
                   if event.get("kind") == "action_receipt_amended"
                   and event["receipt"]["kind"] == "test"
                   and event["receipt"]["intent"] == "bare-run"]
    assert edit["result_class"] == "APPLIED"
    assert full_check["result_class"] == "GREEN"
    assert set(full_check["selectors"]) == set(_CHECKS)
    assert edit["turn"] < full_check["turn"]
    assert edit["after_digest"] == full_check["before_digest"] == full_check["after_digest"]
    return full_check["turn"]


@pytest.mark.parametrize("done_submit_mode", ["off", "on"])
def test_live_loop_extracts_after_restore_closes_o3_and_reports_setup_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, done_submit_mode: str,
) -> None:
    case = _run_live_case(
        tmp_path,
        monkeypatch,
        task_id=f"hstack-setup-drop-{done_submit_mode}",
        witness_sources=_witness_sources(setup_broken=True, red=False),
        done_attempts=1,
        done_submit_mode=done_submit_mode,
    )

    _assert_one_extraction_after_restore(case)
    _assert_full_suite_run_was_green(case)
    _assert_witness_responses_match_requests(case)
    assert any(name == "str_replace" and arguments == _EDIT
               for name, arguments in case.model_calls), "model did not write test_O3_x"
    check_turn = _assert_o3_checked_after_edit(case.events)

    author_requests = [
        body for body in case.script.requests
        if body.get("tool_choice") == {
            "type": "function", "function": {"name": "decide2_answer"},
        }
    ]
    assert len(author_requests) == 3, "the live loop must author each witness through DECIDE2"
    assert len([event for event in case.events
                if event.get("kind") == "blind_witness_authored"]) == 3
    dropped = next(event for event in case.events
                   if event.get("kind") == "blind_witness_dropped"
                   and event.get("id") == "O3")
    assert dropped.get("reason") == "setup"
    assert case.triages and case.triages[0]["dropped_invalid"] == ["O3"]
    triage = case.triages[0]
    assert triage["final_report"]["witnesses"]["O3"]["status"] == "witness dropped (setup)"
    assert {path: receipt["status"] for path, receipt in triage["receipts"].items()} == {
        "tests/_witness/test_W_O1.py": "passed",
        "tests/_witness/test_W_O2.py": "passed",
    }
    recent_events = [
        {key: event.get(key) for key in ("kind", "code", "reason", "detail", "result")}
        for event in case.events[-15:]
    ]
    assert case.gates, (
        f"witness gate was skipped: result={case.result!r}; recent events={recent_events!r}"
    )
    assert case.gates[0][0], "a setup-dropped witness should not block a closed O3"
    assert not case.gates[0][1]
    assert not any(event.get("kind") == "done_refused_open_obligations" for event in case.events)
    done, = [event for event in case.events if event.get("kind") == "action_receipt"
             and event["receipt"]["kind"] == "done"]
    receipt = done["receipt"]
    response, = [event for event in case.events if event.get("kind") == "response_received"
                 and event.get("request_id") == receipt["request_id"]]
    assert _model_tool_calls(response["response"]["choices"][0]["message"]["tool_calls"]) == [
        ("done", {"summary": "The answer behavior is verified."}),
    ]
    assert check_turn < receipt["turn"] == response["step"]
    assert response["sequence"] < dropped["sequence"] < done["sequence"]
    submissions = [event for event in case.events if event.get("kind") == "done_submit_requested"]
    seals = [event for event in case.events if event.get("kind") == "done_sealed"]
    if done_submit_mode == "on":
        assert len(submissions) == 1, "the shipped direct-submit branch was not exercised exactly once"
        submission, = submissions
        seal, = seals
        assert submission["source"] == seal["source"] == "model"
        assert receipt["result_class"] == "SUBMIT_PENDING" and seal["stored"] is True
        assert dropped["sequence"] < submission["sequence"] < done["sequence"] < seal["sequence"]
    else:
        assert receipt["result_class"] == "ACCEPTED"
        assert not submissions and not seals


@pytest.mark.parametrize("done_submit_mode", ["off", "on"])
def test_checkpoint_restores_completion_after_o3_check(tmp_path: Path, done_submit_mode: str) -> None:
    from _timeouts import scaled
    from engine_run import run_monitored, start_monitored
    from fixtures.process_signals import (
        record_identity,
        signal_run_owned,
        signal_run_verified,
    )
    from test_checkpoint_b_resume_fidelity import (
        _assert_checkpoint_restored,
        _engine_child_pid,
        _environment,
        _wait_for_checkpoint,
        _wait_for_pause,
        _write_profile,
    )
    from test_witness_decoupled_loop import _scenario

    task_id = "hstack-checkpoint"
    _build_row(tmp_path, task_id)
    repo = tmp_path / f"{task_id}-repo"
    run_dir = tmp_path / "run"
    sources = _witness_sources(setup_broken=True, red=False)
    seed = _script(sources, done_attempts=1)

    waiting = threading.Event()
    release = threading.Event()

    class InterruptBeforeDone(Script):
        def next_call(self, offered: list[str]) -> dict:
            if self.position == len(self.steps) - 1 and not waiting.is_set():
                waiting.set()
                assert release.wait(scaled(180))
                raise ScriptStepUnavailable("fixture interrupts the pending done request")
            return super().next_call(offered)

    script = InterruptBeforeDone({"steps": seed.steps, "tokenize": seed.tokenize})
    profile_settings = {
        # Use coupled witness receipts and keep model side work within the script.
        "KERNEL_INTERVENTIONS": "0",
        "STATEFRAME_CHECKPOINT_ASYNC": "off",
        "STATEFRAME_CHECKPOINT_EVERY": "4",
        "STATEFRAME_CHECK_GENERATOR_FIXES": "off",
        "STATEFRAME_DECOMP_ATOMS": "off",
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_DONE_IS_SUBMIT": done_submit_mode,
        "STATEFRAME_JIT_CLAUSES": "off",
        "STATEFRAME_JIT_COVERAGE": "off",
        "STATEFRAME_JIT_UNTOUCHED": "off",
        "STATEFRAME_SPEC_WITNESS_PARALLEL": "1",
        "STATEFRAME_TESTMAKER": "off",
        "STATEFRAME_WITNESS_DECOUPLED": "off",
        "STATEFRAME_WITNESS_EXECUTION": "off",
        "STATEFRAME_WORKSPACE_OBJECTS": "off",
    }
    scenario = _scenario(tmp_path, seed.steps, starter="return 42")
    isolated_profile = Path(scenario.cli_args[1])
    profile = _write_profile(
        tmp_path / "checkpoint-profile.json",
        switches={**json.loads(isolated_profile.read_text())["switches"], **profile_settings},
    )
    home = tmp_path / "home"
    home.mkdir()
    environment = _environment(home)
    server, server_thread, witness_responses, _ = _serve_script(script, sources)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    common = ["--endpoint", endpoint, "--keep-checkpoints", "--quiet"]
    first = None
    try:
        launched_at = time.time()
        first = start_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", _TASK,
             "--target", "app/answer.py", "--profile", str(profile), "--model", "scripted",
             "--run-dir", str(run_dir), "--test-python", sys.executable, "--max-turns", "8",
             "--no-run-environment", "--protect-tests", "off", *common],
            env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            run_dir=run_dir, expected_seconds=scaled(180), step="hstack before checkpoint",
        )
        _wait_for_pause(waiting, first, scaled(180), "hstack before done")
        completed_sends = len(seed.steps) - 1
        _wait_for_checkpoint(run_dir, first, completed_sends)
        assert witness_responses == list(sources.items())
        engine_pid = _engine_child_pid(first.pid)
        identity = record_identity(engine_pid, launched_after=launched_at, command_fragment="_child.py")
        signal_run_verified(
            run_dir, engine_pid, identity, signal.SIGKILL, deadline=time.monotonic() + 30,
            what="interrupt hstack test before done",
        )
        release.set()
        first.communicate(timeout=scaled(60))
        resumed = run_monitored(
            [sys.executable, "-m", "stateframe", "resume", str(run_dir), *common],
            env=environment, expected_seconds=180, run_dir=run_dir, step="hstack restore", check=False,
        )
        _assert_checkpoint_restored(run_dir, completed_sends)
        try:
            script.assert_consumed()
        except AssertionError as error:
            raise AssertionError(f"{error}\n{resumed.stdout}{resumed.stderr}") from error
    finally:
        release.set()
        if first is not None and first.poll() is None:
            signal_run_owned(
                run_dir, first, signal.SIGKILL, deadline=time.monotonic(),
                what="clean up hstack checkpoint fixture", require_checkpoint_saved=False,
            )
            first.communicate(timeout=scaled(30))
        _stop_script_server(server, server_thread)

    assert witness_responses == list(sources.items())
    events = measurement_events(run_dir)
    check_turn = _assert_o3_checked_after_edit(events)
    done, = [event for event in events if event.get("kind") == "action_receipt"
             and event["receipt"]["kind"] == "done"]
    assert check_turn < done["receipt"]["turn"]
    assert not any(event.get("kind") == "done_refused_open_obligations" for event in events)
    submissions = [event for event in events if event.get("kind") == "done_submit_requested"]
    seals = [event for event in events if event.get("kind") == "done_sealed"]
    if done_submit_mode == "on":
        dropped, = [event for event in events if event.get("kind") == "blind_witness_dropped"
                    and event.get("id") == "O3"]
        assert dropped["reason"] == "setup"
        submission, = submissions
        seal, = seals
        assert done["receipt"]["result_class"] == "SUBMIT_PENDING"
        assert submission["source"] == seal["source"] == "model" and seal["stored"] is True
        assert dropped["sequence"] < submission["sequence"] < done["sequence"] < seal["sequence"]
    else:
        assert not submissions and not seals
        assert done["receipt"]["result_class"] == "ACCEPTED"


@pytest.mark.parametrize("done_submit_mode", ["off", "on"])
def test_live_red_witness_refuses_done_after_green_full_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, done_submit_mode: str,
) -> None:
    case = _run_live_case(
        tmp_path,
        monkeypatch,
        task_id=f"hstack-red-witness-{done_submit_mode}",
        witness_sources=_witness_sources(setup_broken=False, red=True),
        done_attempts=3,
        done_submit_mode=done_submit_mode,
    )

    _assert_one_extraction_after_restore(case)
    _assert_full_suite_run_was_green(case)
    _assert_witness_responses_match_requests(case)
    assert case.triages and case.triages[0]["receipts"][
        "tests/_witness/test_W_O3.py"]["status"] == "failed"
    assert case.gates and all(not allowed for allowed, _ids, _tail, _receipts in case.gates)
    assert not any(event.get("kind") == "done_submit_requested" for event in case.events), (
        "a red witness reached direct artifact submission"
    )
    assert any(
        "blind acceptance witnesses are incomplete" in str(message.get("content") or "")
        for body in case.script.requests
        for message in body.get("messages", ())
        if isinstance(message, Mapping)
    ), "the live loop did not return a witness refusal to the model"


_STALE_BINDING_ROW = json.dumps({
    "role": "user",
    "content": (
        "[OPEN UNKNOWNS] host-owned; only a host receipt (read/grep/test result) closes a row, "
        "never a claim. CRITICAL rows block done.\n"
        "- CRITICAL check.binding `-`: unstable_binding -> REFRESH: read -"
    ),
}).encode() + b", "


def _discount_reference_requests(historical: list[bytes], current: list[bytes]) -> list[bytes]:
    from tools.greenfact_reference import NEW_CLAIM, OLD_CLAIM, rewrite_reference_wires

    assert len(historical) == len(current) == 4
    assert current[:2] == historical[:2]
    # Only the last two requests report a passing check, scoped to tests/test_pricing.py.
    for requests, claim, other in ((historical, OLD_CLAIM, NEW_CLAIM), (current, NEW_CLAIM, OLD_CLAIM)):
        assert [body.count(claim) for body in requests] == [0, 0, 1, 1]
        assert all(other not in body for body in requests)
    # The stable recheck comes before the third request. Since 0.12.28 it clears the stale binding there; the historical
    # engine keeps the row in both requests.
    assert [body.count(_STALE_BINDING_ROW) for body in historical] == [0, 0, 1, 1]
    assert [body.count(_STALE_BINDING_ROW) for body in current] == [0, 0, 0, 0]
    reference = [*historical[:2], *(body.replace(_STALE_BINDING_ROW, b"", 1) for body in historical[2:])]
    return rewrite_reference_wires(reference, current)


def test_discount_request_parity_rejects_wrong_claims_and_binding_warnings() -> None:
    from tools.greenfact_reference import NEW_CLAIM, OLD_CLAIM

    old_warning = _STALE_BINDING_ROW + OLD_CLAIM
    scoped_warning = _STALE_BINDING_ROW + NEW_CLAIM
    historical = [b"read", b"edit", old_warning, old_warning]
    current = [b"read", b"edit", NEW_CLAIM, NEW_CLAIM]
    assert _discount_reference_requests(historical, current) == current
    for third, fourth in (
        (old_warning, NEW_CLAIM),
        (NEW_CLAIM, scoped_warning),
        (scoped_warning, NEW_CLAIM),
        (scoped_warning, scoped_warning),
        (NEW_CLAIM, NEW_CLAIM + NEW_CLAIM),
        (NEW_CLAIM, NEW_CLAIM + b"!"),
    ):
        with pytest.raises(AssertionError):
            _discount_reference_requests(historical, [*current[:2], third, fourth])


def test_both_spec_switches_off_matches_ledger_off_base_request_bytes(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_spec_obligations_e2e import SPEC_BASE_RELEASE
    from tools.pinned_tree import pinned_tree

    candidate = Path(__file__).resolve().parents[1]
    baseline = pinned_tree(SPEC_BASE_RELEASE, tmp_path_factory)

    import test_hook_wiring_parity as parity

    repo = tmp_path / "repo"
    shutil.copytree(candidate / "examples" / "discount_bug", repo)
    launcher = tmp_path / "launcher.py"
    wrapper = tmp_path / "child_wrapper.py"
    parity._write_launchers(launcher, wrapper)

    def run_checkout(checkout: Path, label: str, switches: dict[str, str]):
        home = tmp_path / f"home-{label}"
        home.mkdir()
        stateframe_home = Path(isolated_stateframe_home()) / f"hstack-{label}"
        stateframe_home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("STATEFRAME_HOME", str(stateframe_home))
        return parity._run_checkout(
            checkout,
            repo,
            tmp_path / f"run-{label}",
            launcher,
            wrapper,
            tmp_path / f"{label}-modules.json",
            stable_tool_head="off",
            final_cache_layout="off",
            profile_reference=baseline,
            profile_overrides=switches,
        )

    for name in (*_SPEC_OFF_PARITY_SWITCHES, "STATEFRAME_SPEC_WITNESS_PARALLEL"):
        monkeypatch.delenv(name, raising=False)
    baseline_run = run_checkout(baseline, "ledger-off-base", {})
    # The historical discount request predates delivery of the edit preflight notice.
    candidate_run = run_checkout(candidate, "both-switches-off", {
        **_SPEC_OFF_PARITY_SWITCHES,
        "STATEFRAME_DETREASON_PREMORTEM": "off",
        "STATEFRAME_DETREASON_WORLD_MODEL": "off",
    })

    baseline_requests, candidate_requests = baseline_run[0], candidate_run[0]

    source_path = "shop/pricing.py"
    source = (repo / source_path).read_bytes()
    script = json.loads((candidate / "examples/discount_bug.script.json").read_text())
    edit, = [step["arguments"] for step in script["steps"] if step["tool"] == "str_replace"]
    old_text = edit["old_str"].encode()
    assert source.count(old_text) == 1
    original_hash = "sha256:" + hashlib.sha256(source).hexdigest()
    edited_hash = "sha256:" + hashlib.sha256(source.replace(old_text, edit["new_str"].encode())).hexdigest()
    assert original_hash != edited_hash

    def verified_green_checks(label: str) -> list[dict[str, object]]:
        rows = [row for row in measurement_events(tmp_path / f"run-{label}")
                if row.get("kind") == "test_subprocess_completed" and row.get("exit_code") == 0]
        assert rows
        latest = rows[-1]
        assert latest["binding_stable"] is True
        assert latest["selector_scope"] == ["tests/test_pricing.py"]
        assert latest["binding"] == latest["after_binding"]
        assert latest["binding"]["product_files"][source_path] == edited_hash
        assert latest["binding_stability"]["observed_write_set"] == []
        return rows

    base_checks = verified_green_checks("ledger-off-base")
    verified_green_checks("both-switches-off")
    stale, = [row for row in base_checks if row["binding_stable"] is False]
    assert stale["binding_stability"]["changed_paths"] == [f"product_files:{source_path}"]
    assert stale["binding_stability"]["observed_write_set"] == []
    assert stale["binding"]["product_files"][source_path] == original_hash
    assert stale["after_binding"]["product_files"][source_path] == edited_hash

    assert _discount_reference_requests(baseline_requests, candidate_requests) == candidate_requests


def test_both_spec_switches_off_preserve_stable_public_check_request_bytes(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    import enginecheck
    from kernel_spec_obligations import applicable
    from test_spec_obligations_e2e import SPEC_BASE_RELEASE
    from tools.adjacent_release import ADJACENT_RELEASE, write_shared_profile
    from tools.greenfact_reference import NEW_CLAIM, OLD_CLAIM, rewrite_reference_wires
    from tools.pinned_tree import pinned_tree

    candidate = Path(__file__).resolve().parents[1]
    baseline = pinned_tree(SPEC_BASE_RELEASE, tmp_path_factory)
    adjacent = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    test_path = "tests/test_value.py"
    task = "1. Keep VALUE equal to 42 in target.py.\n2. Keep STATUS equal to ready."
    assert applicable(task, product_paths=["target.py"], check_paths=[test_path],
                      runner_kind="pytest")
    files = {
        "target.py": b"VALUE = 42\nSTATUS = 'ready'\n",
        test_path: (
            b"from target import STATUS, VALUE\n\n"
            b"def test_public_value():\n    assert VALUE == 42\n\n"
            b"def test_public_status():\n    assert STATUS == 'ready'\n"
        ),
    }
    steps = [
        {"tool": "read", "required": True, "arguments": {"path": "target.py"}},
        {"tool": "run_tests", "required": True, "arguments": {"target": test_path}},
        {"tool": "read", "required": True, "arguments": {"path": test_path}},
    ]
    def run_profile(profile_path: Path, label: str, source: Path) -> enginecheck.Trace:
        return enginecheck.run(enginecheck.Scenario(
            files=files, task=task, steps=steps, max_turns=len(steps),
            cli_args=("--profile", str(profile_path)),
        ), tmp_path / label, source_root=source)

    profile = baseline / "src/stateframe/profiles/r2hc3.json"
    archived_bytes = profile.read_bytes()
    baseline_run = run_profile(profile, "ledger-off-base", baseline)
    shared_profile = write_shared_profile(baseline, tmp_path / "shared-profile.json", adjacent, candidate)
    projected_run = run_profile(shared_profile, "ledger-off-projected-profile", baseline)
    assert profile.read_bytes() == archived_bytes
    assert projected_run.exit_code == baseline_run.exit_code
    assert projected_run.requests == baseline_run.requests

    candidate_profile = json.loads(shared_profile.read_bytes())
    # The numbered task triggers generated-check authoring even with spec witnesses off.
    candidate_profile["switches"].update(_SPEC_OFF_PARITY_SWITCHES)
    candidate_profile["switches"]["STATEFRAME_TESTMAKER"] = "off"
    candidate_profile_path = tmp_path / "candidate-profile.json"
    candidate_profile_path.write_text(json.dumps(candidate_profile), encoding="utf-8")
    candidate_run = run_profile(candidate_profile_path, "both-switches-off", candidate)
    adjacent_run = run_profile(candidate_profile_path, "adjacent-both-switches-off", adjacent)
    implicit_profile_path = tmp_path / "implicit-off-profile.json"
    for name in ("STATEFRAME_SPEC_WITNESSES",):
        del candidate_profile["switches"][name]
    implicit_profile_path.write_text(json.dumps(candidate_profile), encoding="utf-8")
    implicit_run = run_profile(implicit_profile_path, "both-switches-unset", candidate)

    # The bounded script observes the real check without changing the repo.
    assert baseline_run.exit_code == implicit_run.exit_code == candidate_run.exit_code == 1
    assert len(baseline_run.requests) == len(implicit_run.requests) == len(candidate_run.requests) == len(steps)
    assert candidate_run.requests == implicit_run.requests
    # The historical run says all tests passed for this selected public check.
    # Require its exact scoped wording update and byte parity everywhere else.
    for historical, current in zip(baseline_run.requests, candidate_run.requests, strict=True):
        assert historical.count(OLD_CLAIM) == current.count(NEW_CLAIM) == 1
    assert candidate_run.requests == rewrite_reference_wires(baseline_run.requests, candidate_run.requests)
    assert adjacent_run.exit_code == 1
    assert adjacent_run.requests == candidate_run.requests
    for trace in (baseline_run, projected_run, implicit_run, candidate_run, adjacent_run):
        assert any(event.get("kind") == "test_subprocess_completed" and event.get("exit_code") == 0
                   and event.get("binding_stable") is True for event in trace.events)
        assert not any(event.get("kind") in {"spec_obligations_extract", "blind_witness_authored"}
                       for event in trace.events)
