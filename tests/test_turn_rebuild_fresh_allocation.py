"""Turn-contract retries rebuild and fit against fresh allocation state."""
from __future__ import annotations

import importlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from stateframe.scripted_endpoint import Script, serve
from stateframe.task_row import build_row
from stateframe.workcopy import create
from _journal import measurement_events
from _separate_runs import separate_runs  # noqa: F401


class _StopAfterSend(BaseException):
    """Stop a real worker after its scripted provider accepted one request."""


def _work_copy(tmp_path: Path) -> Path:
    repository = tmp_path / "fixture-repo"
    (repository / "app").mkdir(parents=True)
    (repository / "tests").mkdir()
    (repository / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repository / "app" / "answer.py").write_text(
        "def answer():\n    return 1\n", encoding="utf-8")
    (repository / "tests" / "test_answer.py").write_text(
        "from app.answer import answer\n\n"
        "def test_answer():\n    assert answer() == 2\n",
        encoding="utf-8",
    )
    return create(repository, tmp_path / "fixture-copy")


def _run_live_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    work_copy: Path,
    *,
    task_id: str,
    prepare_hook=None,
    prepare_input_hook=None,
    dispatch_failures: int = 0,
    expected_output_tokens: int = 16_000,
    script_steps: list[dict] | None = None,
    max_steps: int = 1,
    stop_after: int | None = 1,
    task_text: str = "Fix answer so the public test passes",
    measure_prompt_tokens: object = None,
    slots: list[int] | None = None,
    tokenize: bool = True,
) -> tuple[object, list[dict[str, object]], list[dict[str, object]],
           list[object], list[bytes]]:
    # A real run has its own process. Nothing an earlier run left waiting may reach this one.
    importlib.import_module("kernel_wire_delivery").reset()
    run_dir = tmp_path / task_id / "run"
    journal_parent = run_dir / "worker" / "measurement-runs"
    journal_parent.mkdir(parents=True)
    private_temp = tmp_path / task_id / "worker-tmp"
    private_temp.mkdir()
    request_log = tmp_path / task_id / "requests.jsonl"
    monkeypatch.setattr(tempfile, "tempdir", str(private_temp))
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / task_id / "stateframe-home"))
    monkeypatch.setenv(
        "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS", str(expected_output_tokens))
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])

    runtime_module = importlib.import_module("kernel_stateframe_runtime")
    runtime_type = runtime_module.StateFrameRuntime
    original_init = runtime_type.__init__
    original_prepare = runtime_type.prepare
    prepare_calls = 0
    prepared_captures: list[object] = []
    measure_state: dict[str, int] = {}

    def scoped_init(self: object, owner: object, **kwargs: object) -> None:
        kwargs["output"] = journal_parent
        original_init(self, owner, **kwargs)

    def controlled_prepare(self: object, *args: object, **kwargs: object) -> object:
        nonlocal prepare_calls
        prepare_calls += 1
        if callable(prepare_input_hook):
            prepare_input_hook(prepare_calls, self, args, kwargs)
        if measure_prompt_tokens is not None:
            measure_state["tokens"] = (
                measure_prompt_tokens(prepare_calls, self)
                if callable(measure_prompt_tokens) else int(measure_prompt_tokens)
            )
        prepared = original_prepare(self, *args, **kwargs)
        prepared_captures.append(prepared.capture)
        if callable(prepare_hook):
            prepare_hook(prepare_calls, self, prepared)
        return prepared

    monkeypatch.setattr(runtime_type, "__init__", scoped_init)
    monkeypatch.setattr(runtime_type, "prepare", controlled_prepare)
    if measure_prompt_tokens is not None:
        live_module = importlib.import_module("kernel_working_set_live")

        def live_measure(_meter, **_options):
            def measure(wire):
                from kernel_working_set_prepare import Measurement

                body = json.loads(wire)
                tokens = (1_000 if all(row.get("role") in {"system", "developer"}
                                       for row in body.get("messages", ()))
                          else measure_state["tokens"])
                return Measurement(tokens, tokens, "tokenize")

            return measure

        monkeypatch.setattr(live_module, "live_measure", live_measure)

    script = Script({
        "model": "scripted",
        "steps": list(script_steps or []),
        **({"tokenize": {"mode": "ok"}} if tokenize else {}),
        "request_log": str(request_log),
        **({"slots": list(slots)} if slots else {}),
    })
    server = serve(script)
    react_repair = importlib.import_module("stateframe.engine.probes.react_repair")
    monkeypatch.setattr(
        react_repair, "API",
        f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
    monkeypatch.setattr(react_repair, "MODEL", "scripted")
    monkeypatch.setattr(react_repair, "KEY", "")
    monkeypatch.setattr(react_repair, "MAX_STEPS", max_steps)
    # Bind the worker dir like a real run: unbound, continuation workspaces default beside the engine.
    monkeypatch.setattr(react_repair, "POC", run_dir / "worker")
    endpoint_size_module = importlib.import_module("kernel_endpoint_size")
    endpoint_size = endpoint_size_module.resolve_endpoint_size()
    legacy_endpoint_size = endpoint_size_module._legacy_endpoint_size(endpoint_size)
    monkeypatch.setattr(endpoint_size_module, "ENDPOINT_SIZE", endpoint_size)
    monkeypatch.setattr(endpoint_size_module, "LEGACY_ENDPOINT_SIZE", legacy_endpoint_size)
    for module_name in (
        "kernel_request_budget", "kernel_request_diet", "kernel_context_floor",
    ):
        module = importlib.import_module(module_name)
        if hasattr(module, "ENDPOINT_SIZE"):
            monkeypatch.setattr(module, "ENDPOINT_SIZE", endpoint_size)
        if hasattr(module, "LEGACY_ENDPOINT_SIZE"):
            monkeypatch.setattr(module, "LEGACY_ENDPOINT_SIZE", legacy_endpoint_size)
        if module_name == "kernel_request_budget":
            monkeypatch.setattr(
                module, "ENDPOINT_CONTEXT_TOKENS", endpoint_size.context_tokens)
            monkeypatch.setattr(
                module, "ENDPOINT_PROMPT_TOKEN_BUDGET", endpoint_size.prompt_budget)
        if module_name == "kernel_request_diet":
            monkeypatch.setattr(
                module, "ENDPOINT_CONTEXT_TOKENS", endpoint_size.context_tokens)
            monkeypatch.setattr(
                module, "ENDPOINT_PROMPT_TOKEN_BUDGET", endpoint_size.prompt_budget)
    original_ask_tools = react_repair.ask_tools
    dispatch_calls = 0
    dispatch_wires: list[bytes] = []

    def controlled_dispatch(*args: object, **kwargs: object) -> object:
        nonlocal dispatch_calls
        dispatch_calls += 1
        dispatch_wires.append(json.dumps(
            {"messages": args[0], "tools": kwargs.get("tools")},
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8"))
        if dispatch_calls <= dispatch_failures:
            from kernel_request_seal import RequestSealError

            raise RequestSealError("scripted request seal contract failure")
        result = original_ask_tools(*args, **kwargs)
        if stop_after is None or dispatch_calls < stop_after:
            return result
        raise _StopAfterSend

    monkeypatch.setattr(react_repair, "ask_tools", controlled_dispatch)
    pilot = importlib.import_module("kernel_pilot")
    measurement = importlib.import_module("kernel_measurement")
    identity = importlib.import_module("kernel_verdict_identity")
    contexts = (
        pilot.ACTIVE_PARENT,
        pilot.ACTIVE_RUNTIME,
        measurement.ACTIVE_REQUEST,
        identity._ACTIVE_PROVIDER,
    )
    for context_var in contexts:
        context_var.set(None)
    row = build_row(
        work_copy,
        task=task_text,
        target="app/answer.py",
        task_id=task_id,
    )
    try:
        if stop_after is not None and dispatch_failures < 2:
            with pytest.raises(_StopAfterSend):
                react_repair.work(row)
            outcome: object = None
        else:
            outcome = react_repair.work(row)
    finally:
        server.shutdown()
        server.server_close()
        for context_var in contexts:
            context_var.set(None)

    events = measurement_events(run_dir)
    requests = script.requests
    return outcome, events, requests, prepared_captures, dispatch_wires


def _contract_events(events: list[dict[str, object]]) -> list[dict[str, object]]:
    return [event for event in events if event.get("kind") == "turn_contract_rebuilt"]


def test_rebuild_refits_stale_over_ceiling_candidate_and_dispatches(tmp_path, monkeypatch):
    from kernel_stateframe_framefit5 import FrameFit5Error

    stale_allocation = SimpleNamespace(digest="stale-allocation")
    stale_candidate = object()
    stale_measurement = SimpleNamespace(prompt_tokens=50_000)
    first_capture = None
    first_active = None
    reset_observed = {}

    def fail_once_after_stale_prepare(call, runtime, prepared):
        nonlocal first_capture, first_active
        capture = prepared.capture
        if call == 1:
            first_capture = capture
            runtime._active_capture = capture
            runtime.current_request_id = capture.request_id
            runtime.owner.current_request_id = capture.request_id
            first_active = runtime._active_capture
            capture.frame_request_allocation = stale_allocation
            capture._frame_request_allocation_candidate = stale_candidate
            capture._frame_candidate_inputs = {"stale": True}
            capture._frame_candidate_measurement = stale_measurement
            raise FrameFit5Error("stale turn contract forced the fresh-fit path")
        if call == 2:
            reset_observed.update({
                "allocation": first_capture.frame_request_allocation,
                "candidate": first_capture._frame_request_allocation_candidate,
                "inputs": first_capture._frame_candidate_inputs,
                "measurement": first_capture._frame_candidate_measurement,
                "first_active": first_active,
                "new_capture": capture,
            })

    _outcome, events, requests, captures, _wires = _run_live_turn(
        tmp_path, monkeypatch, _work_copy(tmp_path),
        task_id="fresh-fit-over-ceiling", prepare_hook=fail_once_after_stale_prepare,
    )

    rebuilt, = _contract_events(events)
    assert rebuilt["phase"] == "prepare"
    assert rebuilt["fresh_allocation"] is True
    assert type(rebuilt["prompt_tokens"]) is int and rebuilt["prompt_tokens"] >= 0
    assert reset_observed["first_active"] is first_capture
    assert reset_observed["allocation"] is None
    assert reset_observed["candidate"] is None
    assert reset_observed["inputs"] is None
    assert reset_observed["measurement"] is None
    assert reset_observed["new_capture"] is captures[-1]
    assert len(requests) == 1
    body = requests[0].get("body", requests[0])
    assert isinstance(body, dict)
    output_tokens = next((body[key] for key in (
        "max_completion_tokens", "max_tokens", "n_predict",
    ) if type(body.get(key)) is int), None)
    assert type(output_tokens) is int and 0 < output_tokens <= 16_000
    assert rebuilt["prompt_tokens"] <= 65_536 - 16_000 - 1_024
    assert rebuilt["prompt_tokens"] + output_tokens + 1_024 <= 65_536


def test_rebuild_after_working_set_recertification_uses_fresh_binding(tmp_path, monkeypatch):
    from kernel_stateframe_framefit5 import FrameFit5Error

    stale_allocation = SimpleNamespace(digest="recertified-stale-allocation")
    stale_candidate = object()
    first_capture = None
    first_active = None
    reset_observed = {}

    def recertify_then_fail(call, runtime, prepared):
        nonlocal first_capture, first_active
        capture = prepared.capture
        if call == 1:
            first_capture = capture
            runtime._active_capture = capture
            runtime.current_request_id = capture.request_id
            runtime.owner.current_request_id = capture.request_id
            first_active = runtime._active_capture
            from kernel_working_set_live import _reconcile_coverage_before_certification
            from kernel_stateframe_f4 import state_message as build_host_state_message
            from kernel_stateframe_framefit5 import _state_payload
            from test_framefit_action_coverage_degrade import (
                _replay, _state_message as fixture_state_message,
            )

            body, action_context, _journal, _expected = _replay()
            recorded_state_message = fixture_state_message(body)
            payload, _state = _state_payload(recorded_state_message)
            host_state_message = build_host_state_message(payload)
            state_index = body["messages"].index(recorded_state_message)
            body["messages"][state_index] = host_state_message
            previous_context = getattr(runtime, "_framefit_action_context", None)
            runtime._framefit_action_context = action_context
            try:
                assert _reconcile_coverage_before_certification(body, runtime, capture)
            finally:
                runtime._framefit_action_context = previous_context
            capture.frame_request_allocation = stale_allocation
            capture._frame_request_allocation_candidate = stale_candidate
            raise FrameFit5Error("contract failure after working-set recertification")
        if call == 2:
            reset_observed.update({
                "old_binding": first_capture.frame_request_allocation,
                "old_candidate": first_capture._frame_request_allocation_candidate,
                "new_binding": capture.frame_request_allocation,
                "new_candidate": capture._frame_request_allocation_candidate,
                "first_active": first_active,
                "new_capture": capture,
            })

    _outcome, events, requests, captures, _wires = _run_live_turn(
        tmp_path, monkeypatch, _work_copy(tmp_path),
        task_id="fresh-binding-after-recertification", prepare_hook=recertify_then_fail,
    )

    kinds = [event.get("kind") for event in events]
    assert kinds.count("working_set_recertified") == 1
    assert kinds.index("working_set_recertified") < kinds.index("turn_contract_rebuilt")
    assert reset_observed["first_active"] is first_capture
    assert reset_observed["old_binding"] is None
    assert reset_observed["old_candidate"] is None
    assert reset_observed["new_capture"] is captures[-1]
    assert reset_observed["new_binding"] is not stale_allocation
    assert reset_observed["new_candidate"] is not stale_candidate
    assert len(requests) == 1
    rebuilt, = _contract_events(events)
    assert rebuilt["fresh_allocation"] is True
    assert rebuilt["rebuilt_request_id"] == reset_observed["new_capture"].request_id


def test_second_consecutive_contract_failure_keeps_typed_terminal_reason(tmp_path, monkeypatch):
    work_copy = _work_copy(tmp_path)
    outcome, events, requests, _captures, wires = _run_live_turn(
        tmp_path, monkeypatch, work_copy,
        task_id="fresh-allocation-second-failure", dispatch_failures=2,
    )

    assert isinstance(outcome, dict)
    assert outcome["result"] == "HARNESS_CONTRACT"
    assert outcome["error_type"] == "RequestSealError"
    assert outcome["error_message"] == "scripted request seal contract failure"
    assert len(wires) == 2
    assert not requests
    rebuilt, = _contract_events(events)
    assert rebuilt["fresh_allocation"] is True
    terminal = [event for event in events if event.get("kind") == "worker_exception"]
    assert len(terminal) == 1
    assert terminal[0]["outcome"] == "HARNESS_CONTRACT"
