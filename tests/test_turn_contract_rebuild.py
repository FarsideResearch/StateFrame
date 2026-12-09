"""A fail-closed turn contract gets one fresh request attempt."""
from __future__ import annotations

import importlib
import json
import sys
import tempfile
from pathlib import Path

import pytest

from stateframe.engine.probes import react_repair
from stateframe.scripted_endpoint import Script, serve
from stateframe.task_row import build_row
from stateframe.workcopy import create
from _journal import measurement_events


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
    run_name: str | None = None,
    prepare_failures: int = 0,
    wrap_prepare_failure: bool = False,
    dispatch_failures: int = 0,
    dispatch_error: Exception | None = None,
) -> tuple[object, list[dict[str, object]], list[dict[str, object]], int, int,
           list[bytes], list[bytes]]:
    run_name = run_name or task_id
    run_dir = tmp_path / run_name / "run"
    journal_parent = run_dir / "worker" / "measurement-runs"
    journal_parent.mkdir(parents=True)
    private_temp = tmp_path / run_name / "worker-tmp"
    private_temp.mkdir()
    request_log = tmp_path / run_name / "requests.jsonl"
    monkeypatch.setattr(tempfile, "tempdir", str(private_temp))
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / run_name / "stateframe-home"))
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    runtime_module = importlib.import_module("kernel_stateframe_runtime")
    runtime_type = runtime_module.StateFrameRuntime
    original_init = runtime_type.__init__
    original_prepare = runtime_type.prepare
    prepare_calls = 0

    def scoped_init(self: object, owner: object, **kwargs: object) -> None:
        kwargs["output"] = journal_parent
        original_init(self, owner, **kwargs)

    def controlled_prepare(self: object, *args: object, **kwargs: object) -> object:
        nonlocal prepare_calls
        prepare_calls += 1
        prepared = original_prepare(self, *args, **kwargs)
        if prepare_calls <= prepare_failures:
            from kernel_stateframe_framefit5 import FrameFit5Error

            error = FrameFit5Error("scripted frame contract failure")
            if wrap_prepare_failure:
                raise RuntimeError("frame-only request projection failed") from error
            raise error
        return prepared

    monkeypatch.setattr(runtime_type, "__init__", scoped_init)
    monkeypatch.setattr(runtime_type, "prepare", controlled_prepare)
    monkeypatch.setattr(react_repair, "MAX_STEPS", 1)
    # Bind the worker dir like a real run: unbound, continuation workspaces default beside the engine.
    monkeypatch.setattr(react_repair, "POC", run_dir / "worker")

    script = Script({
        "model": "scripted",
        "steps": [],
        "tokenize": {"mode": "ok"},
        "request_log": str(request_log),
    })
    server = serve(script)
    monkeypatch.setattr(
        react_repair, "API",
        f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
    monkeypatch.setattr(react_repair, "MODEL", "scripted")
    monkeypatch.setattr(react_repair, "KEY", "")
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

            if dispatch_error is not None:
                raise dispatch_error
            raise RequestSealError("scripted request seal contract failure")
        original_ask_tools(*args, **kwargs)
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
        task="Fix answer so the public test passes",
        target="app/answer.py",
        task_id=task_id,
    )
    try:
        if dispatch_failures < 2:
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
    sent_bytes = request_log.read_bytes().splitlines() if request_log.exists() else []
    return (outcome, events, script.requests, prepare_calls, dispatch_calls,
            sent_bytes, dispatch_wires)


def _contract_events(events: list[dict[str, object]]) -> list[dict[str, object]]:
    return [event for event in events if event.get("kind") == "turn_contract_rebuilt"]


def test_fresh_turn_contract_rebuild_clears_stale_owner_authority():
    from types import SimpleNamespace

    runtime = SimpleNamespace(_completion_owner_request_contract={"budget_wire_digest": "old"})
    capture = SimpleNamespace(request_action_contract={"budget_wire_digest": "old"})

    react_repair._clear_turn_owner_contract(runtime, capture)

    assert runtime._completion_owner_request_contract is None
    assert capture.request_action_contract is None


def test_one_prepare_contract_failure_rebuilds_and_continues(tmp_path, monkeypatch):
    work_copy = _work_copy(tmp_path)
    _outcome, events, requests, prepare_calls, dispatch_calls, _sent_bytes, _wires = _run_live_turn(
        tmp_path, monkeypatch, work_copy, task_id="prepare-once",
        prepare_failures=1,
    )

    rebuilt = _contract_events(events)
    assert len(rebuilt) == 1
    assert rebuilt[0]["phase"] == "prepare"
    assert rebuilt[0]["error_class"] == "FrameFit5Error"
    assert "scripted frame contract failure" in rebuilt[0]["detail"]
    assert prepare_calls >= 2
    assert dispatch_calls == 1
    assert len(requests) == 1


def test_wrapped_framefit_failure_keeps_typed_contract_reason(tmp_path, monkeypatch):
    work_copy = _work_copy(tmp_path)
    _outcome, events, requests, _prepares, dispatch_calls, _sent_bytes, _wires = _run_live_turn(
        tmp_path, monkeypatch, work_copy, task_id="wrapped-framefit-once",
        prepare_failures=1, wrap_prepare_failure=True,
    )

    rebuilt = _contract_events(events)
    assert len(rebuilt) == 1
    assert rebuilt[0]["phase"] == "prepare"
    assert rebuilt[0]["contract"] == "FrameFit5Error"
    assert rebuilt[0]["error_class"] == "FrameFit5Error"
    assert "scripted frame contract failure" in rebuilt[0]["detail"]
    assert dispatch_calls == 1
    assert len(requests) == 1


def test_dispatch_contract_failure_rebuilds_same_wire_once(tmp_path, monkeypatch):
    work_copy = _work_copy(tmp_path)
    _outcome, events, requests, _prepares, dispatch_calls, _sent_bytes, dispatch_wires = _run_live_turn(
        tmp_path, monkeypatch, work_copy, task_id="dispatch-once", dispatch_failures=1)

    rebuilt = _contract_events(events)
    assert len(rebuilt) == 1
    assert rebuilt[0]["phase"] == "dispatch"
    assert rebuilt[0]["error_class"] == "RequestSealError"
    assert "scripted request seal contract failure" in rebuilt[0]["detail"]
    assert rebuilt[0]["rebuild_attempt"] == 1
    assert dispatch_calls == 2
    assert len(dispatch_wires) == 2
    assert dispatch_wires[0] == dispatch_wires[1]
    assert len(requests) == 1


def test_no_contract_failure_keeps_one_wire_and_emits_no_rebuild(tmp_path, monkeypatch):
    work_copy = _work_copy(tmp_path)
    _outcome, events, requests, _prepares, dispatch_calls, _sent_bytes, dispatch_wires = _run_live_turn(
        tmp_path, monkeypatch, work_copy, task_id="clean-wire")

    assert not _contract_events(events)
    assert dispatch_calls == 1
    assert len(requests) == 1
    assert len(dispatch_wires) == 1
    assert len(_sent_bytes) == 1


def test_second_dispatch_contract_failure_returns_typed_terminal(tmp_path, monkeypatch):
    work_copy = _work_copy(tmp_path)
    outcome, events, requests, _prepares, dispatch_calls, _sent_bytes, _wires = _run_live_turn(
        tmp_path, monkeypatch, work_copy, task_id="dispatch-twice", dispatch_failures=2)

    assert isinstance(outcome, dict)
    assert outcome["result"] == "HARNESS_CONTRACT"
    assert outcome["error_type"] == "RequestSealError"
    assert outcome["error_message"] == "scripted request seal contract failure"
    assert dispatch_calls == 2
    assert not requests
    rebuilt = _contract_events(events)
    assert len(rebuilt) == 1
    assert rebuilt[0]["contract"] == "HARNESS_CONTRACT"
    assert rebuilt[0]["error_class"] == "RequestSealError"
    terminal = [event for event in events
                if event.get("kind") == "worker_exception"]
    assert len(terminal) == 1
    assert terminal[0]["outcome"] == "HARNESS_CONTRACT"


def test_settled_source_revision_refusal_cannot_rebuild_turn(tmp_path, monkeypatch):
    from kernel_request_reprepare import SourceRevisionReplanRefused

    outcome, events, requests, _prepares, calls, sent, _wires = _run_live_turn(
        tmp_path, monkeypatch, _work_copy(tmp_path), task_id="settled-source-revision",
        dispatch_failures=2, dispatch_error=SourceRevisionReplanRefused("source_revision_replan_exhausted"))
    assert calls == 1 and not requests and not sent
    assert not _contract_events(events)
    assert outcome["error_type"] == "SourceRevisionReplanRefused"
    assert outcome["error_message"] == "source_revision_replan_exhausted"


def test_webhook_coverage_mutation_precedes_working_set_certificate(monkeypatch):
    import copy
    from types import SimpleNamespace

    from kernel_stateframe_capacity import validate_coverage
    from kernel_stateframe_framefit5 import _serialize_state_message, _state_payload
    from kernel_stateframe_f4 import state_message as build_host_state_message
    from kernel_working_set_live import (
        _reconcile_coverage_before_certification,
    )
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_snapshot import freeze_preparation
    from test_framefit_action_coverage_degrade import _replay, _state_message

    body, action_context, _journal, expected = _replay()
    recorded_state_message = _state_message(body)
    recorded_payload, _recorded_state = _state_payload(recorded_state_message)
    host_state_message = build_host_state_message(recorded_payload)
    state_index = body["messages"].index(recorded_state_message)
    body["messages"][state_index] = host_state_message
    runtime = SimpleNamespace(_framefit_action_context=action_context)

    # The recorded coverage replay has missing IDs, which makes the product
    # validator add coverage_omission to the typed frame.
    assert _reconcile_coverage_before_certification(
        body, runtime, SimpleNamespace())
    state_message = _state_message(body)
    _payload, state = _state_payload(state_message)
    omission = state["framefit5"]["action_ledger"]["coverage_omission"]
    assert omission["kind"] == "framefit_action_coverage_degraded"
    assert omission["missing_id_count"] == len(expected)
    host_state_message.pop("_stateframe_host_state")

    frozen = freeze_preparation(
        body, runtime, request_id="webhook-coverage-replay", byte_cap=200_000)
    prepared = prepare_candidate(frozen, measure=lambda _wire: (1, 1, "test"))
    assert isinstance(prepared, PreparedCandidate)
    verify_certificate(prepared.wire, prepared.rendered.certificate)
    certified_messages = json.loads(prepared.wire)["messages"]
    certified_state_message = next(
        message for message in certified_messages
        if str(message.get("content", "")).startswith("[StateFrame]\n"))
    certified_state = json.loads(
        certified_state_message["content"].split("\n", 1)[1])["state"]
    assert (certified_state["framefit5"]["action_ledger"]["coverage_omission"]["kind"]
            == "framefit_action_coverage_degraded")
    before_validation = copy.deepcopy(body)

    # Re-run the exact coverage write performed by validate_product_request.
    # The same bytes were certified already, so the validator now has nothing
    # new to serialize into the certified body.
    payload, state = _state_payload(_state_message(body))
    assert validate_coverage(state["framefit5"], action_context) == expected
    payload["state"] = state
    _state_message(body)["content"] = _serialize_state_message(payload)
    assert body == before_validation
    verify_certificate(prepared.wire, prepared.rendered.certificate)

    import kernel_request_budget
    import kernel_request_candidate
    import kernel_working_set_live
    import kernel_working_set_shadow

    order_body, order_context, _order_journal, order_expected = _replay()
    recorded_order_state = _state_message(order_body)
    order_payload, _order_state = _state_payload(recorded_order_state)
    host_order_state = build_host_state_message(order_payload)
    order_state_index = order_body["messages"].index(recorded_order_state)
    order_body["messages"][order_state_index] = host_order_state
    order_runtime = SimpleNamespace(
        _framefit_action_context=order_context,
        _active_capture=None,
        owner=None,
        frame_ceiling=None,
    )
    order_capture = SimpleNamespace(
        request_id="webhook-coverage-order-check",
        _capacity_retry_limits=None,
        _hero_output_reserve_reduced=None,
    )

    class _ReachedCertificateBoundary(BaseException):
        pass

    def inspect_certificate_input(body_at_boundary, _runtime, **_options):
        state_message = _state_message(body_at_boundary)
        _payload, state = _state_payload(state_message)
        omission = state["framefit5"]["action_ledger"].get("coverage_omission")
        assert isinstance(omission, dict)
        assert omission["missing_id_count"] == len(order_expected)
        raise _ReachedCertificateBoundary

    monkeypatch.setattr(kernel_working_set_live, "_source_plan_with_deferred_omissions",
                        lambda _plan: None)
    monkeypatch.setattr(kernel_request_candidate, "candidate_source_plan",
                        lambda _capture, _runtime: None)
    monkeypatch.setattr(kernel_request_budget, "_lean_request_limits",
                        lambda *_args, **_kwargs: (1, 1))
    monkeypatch.setattr(kernel_working_set_shadow, "freeze_shadow", inspect_certificate_input)
    with pytest.raises(_ReachedCertificateBoundary):
        kernel_working_set_live.prepare_live(
            order_capture, order_runtime, order_body,
            dialect="openai", reasoning_mode=None,
        )


def test_coverage_recertification_selects_structural_host_frame():
    from types import SimpleNamespace

    from kernel_stateframe_f4 import state_message
    from kernel_stateframe_framefit5 import _state_payload
    from kernel_working_set_live import _reconcile_coverage_before_certification
    from test_framefit_action_coverage_degrade import (
        _replay, _state_message as fixture_state_message,
    )

    body, action_context, _journal, expected = _replay()
    fixture_state = fixture_state_message(body)
    payload, _state = _state_payload(fixture_state)
    host_message = state_message(payload)
    quoted_message = {"role": "user", "content": host_message["content"]}
    assert host_message.get("_stateframe_host_state") is True

    state_index = body["messages"].index(fixture_state)
    body["messages"][state_index:state_index + 1] = [quoted_message, host_message]
    quoted_content = quoted_message["content"]
    runtime = SimpleNamespace(_framefit_action_context=action_context)

    assert _reconcile_coverage_before_certification(
        body, runtime, SimpleNamespace(request_id="structural-host-frame"))

    assert quoted_message["content"] == quoted_content
    _host_payload, host_state = _state_payload(host_message)
    omission = host_state["framefit5"]["action_ledger"]["coverage_omission"]
    assert omission["kind"] == "framefit_action_coverage_degraded"
    assert omission["missing_id_count"] == len(expected)


def test_fresh_turn_cannot_reuse_an_immutable_stale_owner():
    class StaleOwner:
        @property
        def request_action_contract(self):
            return {"budget_wire_digest": "previous-wire"}

    with pytest.raises(AttributeError):
        react_repair._clear_turn_owner_contract(object(), StaleOwner())
    react_repair._clear_turn_owner_contract(object(), object())
