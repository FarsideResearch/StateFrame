"""The open-obligations done backstop journals every skip and yields only to a deferral that holds."""
from __future__ import annotations

from pathlib import Path

import pytest
from test_done_open_obligations import _kinds, _open, _runtime

import kernel_done_deferral as deferral
import kernel_done_open_obligations as mod
from kernel_stateframe_runtime import StateFrameRuntime

SKIP = "done_open_obligations_skipped"


@pytest.fixture(autouse=True)
def _deferral_env(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")


def _journal(runtime, events):
    base = runtime.journal.emit
    runtime.journal = type("J", (), {"emit": staticmethod(base),
                                     "records": staticmethod(lambda rebuild=False: list(events))})()


def _sources(monkeypatch, *, exports=()):
    monkeypatch.setattr(deferral, "_sources", {
        "reds": lambda _rt: [], "clauses": lambda _rt: [], "exports": lambda _rt: list(exports)})


def _skips(events):
    return [e for e in events if e["kind"] == SKIP]


def test_gate_passed_done_is_refused_even_when_a_deferral_looks_pending(monkeypatch):
    """Done-is-submit with open ids, no product reds, and a pending-looking export deferral."""
    _open(monkeypatch, ["O1", "O2"])
    _sources(monkeypatch)
    monkeypatch.setattr(deferral, "has_pending_deferral", lambda _rt: True)
    runtime, events = _runtime()
    _journal(runtime, events)
    assert deferral.decide(runtime, runtime.journal) is None  # the gate lets this done through
    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert decision.reason_codes == ("DONE_OPEN_OBLIGATIONS",)
    assert _kinds(events).count("done_refused_open_obligations") == 1
    assert not _skips(events)


def test_deferral_that_really_holds_the_done_still_yields_with_reason(monkeypatch):
    _open(monkeypatch, ["O1"])
    _sources(monkeypatch, exports=["lib does not export X (named in the task)"])
    monkeypatch.setattr(deferral, "has_pending_deferral", lambda _rt: True)
    runtime, events = _runtime()
    _journal(runtime, events)
    assert deferral.decide(runtime, runtime.journal) is not None  # the gate defers this done
    assert mod.done_open_obligations_finding(runtime, True) is None
    assert [e["reason"] for e in _skips(events)] == ["deferral"]
    assert not getattr(runtime, "_done_open_obligations_refused", False)


def test_skip_not_admissible(monkeypatch):
    _open(monkeypatch, ["O1"])
    runtime, events = _runtime()
    assert mod.done_open_obligations_finding(runtime, False) is None
    assert [e["reason"] for e in _skips(events)] == ["not_admissible"]


def test_skip_no_open_ids(monkeypatch):
    _open(monkeypatch, [])
    runtime, events = _runtime()
    assert mod.done_open_obligations_finding(runtime, True) is None
    assert [e["reason"] for e in _skips(events)] == ["no_open_ids"]


def test_current_coupled_receipt_keeps_a_witness_closed(monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    _sources(monkeypatch)
    path = "tests/_witness/test_W_O1.py"
    digest = "a" * 64
    receipts = {path: {"status": "passed", "passed": 1, "sha256": digest}}

    def runtime_with_witness():
        runtime, events = _runtime()
        runtime._blind_witness_state = {"blind_witnesses": {
            "O1": {"id": "O1", "path": path, "sha256": digest, "status": "authored"},
        }}
        return runtime, events

    runtime, events = runtime_with_witness()
    assert mod.done_open_obligations_finding(runtime, True, witness_receipts=receipts) is None
    assert [e["reason"] for e in _skips(events)] == ["no_open_ids"]

    runtime, events = runtime_with_witness()
    finding = mod.done_open_obligations_finding(runtime, True, witness_receipts={})
    assert finding is not None and finding["reason_code"] == "DONE_OPEN_OBLIGATIONS"
    refusal, = [event for event in events if event["kind"] == mod.EVENT]
    assert refusal["open_ids"] == ["O1"]


def test_skip_low_headroom(monkeypatch):
    _open(monkeypatch, ["O1"])
    runtime, events = _runtime(limit=20, used=19)
    assert mod.done_open_obligations_finding(runtime, True) is None
    skip = _skips(events)
    assert [e["reason"] for e in skip] == ["low_headroom"] and skip[0]["headroom"] == 1


def test_skip_error_logs_type_only(monkeypatch):
    def boom(_rt, _receipts):
        raise RuntimeError("secret clause text")
    monkeypatch.setattr(mod, "_open_ids", boom)
    runtime, events = _runtime()
    assert mod.done_open_obligations_finding(runtime, True) is None
    skip = _skips(events)
    assert [e["reason"] for e in skip] == ["error"] and skip[0]["error_type"] == "RuntimeError"
    assert "secret" not in repr(skip)


def test_no_skip_event_after_the_refusal_was_spent(monkeypatch):
    _open(monkeypatch, ["O1"])
    runtime, events = _runtime()
    assert mod.done_open_obligations_finding(runtime, True) is not None
    assert mod.done_open_obligations_finding(runtime, True) is None
    assert not _skips(events)


def test_skip_journal_failure_never_blocks_done(monkeypatch):
    _open(monkeypatch, [])
    runtime, _ = _runtime()
    runtime.journal = type("J", (), {"emit": staticmethod(lambda *a, **k: 1 / 0)})()
    assert mod.done_open_obligations_finding(runtime, True) is None


@pytest.mark.host_sandbox
def test_live_turn_loop_done_is_submit_refuses_once_then_submits(tmp_path: Path, monkeypatch):
    """Real react_repair loop: open ids, no reds, deferral looks pending but never holds."""
    from test_spec_obligations_hstack_e2e import _run_live_case, _witness_sources

    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")
    _open(monkeypatch, ["O3"])
    monkeypatch.setattr(deferral, "has_pending_deferral", lambda _rt: True)
    case = _run_live_case(
        tmp_path, monkeypatch, task_id="f1skip-live",
        witness_sources=_witness_sources(setup_broken=False, red=False),
        done_attempts=2, done_submit_mode="on")
    kinds = [e.get("kind") for e in case.events]
    assert kinds.count("done_refused_open_obligations") == 1
    assert SKIP not in kinds
    assert "done_submit_requested" in kinds
    assert kinds.index("done_refused_open_obligations") < kinds.index("done_submit_requested")
    assert any("specification obligations are still open" in str(m.get("content") or "")
               for body in case.script.requests for m in body.get("messages", ()) if isinstance(m, dict)), (
        "the refusal never reached the model")
