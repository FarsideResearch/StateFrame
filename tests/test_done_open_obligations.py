"""A model done with open spec-obligation witnesses is refused once per run, then accepted."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import kernel_done_open_obligations as mod
from kernel_stateframe_runtime import StateFrameRuntime


def _runtime(*, red: bool = False, limit: int = 20, used: int = 5):
    events: list[dict] = []
    runtime = SimpleNamespace(
        journal=SimpleNamespace(emit=lambda kind, **f: events.append({"kind": kind, **f})),
        stateframe_done_is_submit_mode="on",
        binding=lambda: {"product_revision": "r1"},
        owner=SimpleNamespace(last_test_exit=1 if red else 0, current_step=3, fn=None),
        _completion_basis=lambda **_: None,
        _advisory_done_submit_decision=lambda **_: None,
        _partial_done_coverage=None,
        _stateframe_current_request_tool_names=(),
        parent=SimpleNamespace(limits={"model_calls": limit}, used={"model_calls": used}),
        _blind_witness_state={"blind_witnesses": {
            "O1": {"id": "O1", "clause": "Rejects empty names"},
            "O2": {"id": "O2", "source": {"clause": "Lists items newest first"}},
        }},
    )
    return runtime, events


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DETREASON_SKEPTIC", "on")
    monkeypatch.setattr("kernel_v46_mechanism_wiring.runtime_completion_gate",
                        lambda *_a, **_k: {}, raising=False)


def _open(monkeypatch, ids):
    monkeypatch.setattr(mod, "_open_ids", lambda _rt, _receipts: tuple(ids))


def _kinds(events):
    return [e["kind"] for e in events]


def test_open_obligations_refused_once_then_accepted(monkeypatch):
    _open(monkeypatch, ["O1", "O2"])
    runtime, events = _runtime()
    first = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert not first.accepted and first.reason_codes == ("DONE_OPEN_OBLIGATIONS",)
    assert "2 specification obligations" in first.detail
    assert "O1: Rejects empty names" in first.detail and "O2: Lists items newest first" in first.detail
    assert "call done again" in first.detail
    refusals = [e for e in events if e["kind"] == "done_refused_open_obligations"]
    assert len(refusals) == 1 and refusals[0]["open_count"] == 2 and refusals[0]["headroom"] == 15
    second = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert second.reason_codes != ("DONE_OPEN_OBLIGATIONS",)
    third = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert third.reason_codes != ("DONE_OPEN_OBLIGATIONS",)
    assert _kinds(events).count("done_refused_open_obligations") == 1


def test_no_open_obligations_no_refusal_and_unchanged_decision(monkeypatch):
    _open(monkeypatch, [])
    runtime, events = _runtime()
    with_hook = StateFrameRuntime.completion_decision(runtime, admissible=True)
    monkeypatch.setattr(mod, "done_open_obligations_finding", lambda *_a: None)
    baseline_rt, baseline_events = _runtime()
    baseline = StateFrameRuntime.completion_decision(baseline_rt, admissible=True)
    assert "done_refused_open_obligations" not in _kinds(events)
    assert (with_hook.accepted, with_hook.reason_codes, with_hook.detail, with_hook.repair_action) == (
        baseline.accepted, baseline.reason_codes, baseline.detail, baseline.repair_action)
    # The skip diagnostic is the only added journal row.
    assert [k for k in _kinds(events) if k != "done_open_obligations_skipped"] == _kinds(baseline_events)
    assert not hasattr(runtime, "_done_open_obligations_refused")


def test_low_headroom_accepts_without_event(monkeypatch):
    _open(monkeypatch, ["O1"])
    runtime, events = _runtime(limit=20, used=19)
    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert decision.reason_codes != ("DONE_OPEN_OBLIGATIONS",)
    assert "done_refused_open_obligations" not in _kinds(events)


def test_headroom_exactly_two_refuses(monkeypatch):
    _open(monkeypatch, ["O1"])
    runtime, _ = _runtime(limit=20, used=18)
    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert decision.reason_codes == ("DONE_OPEN_OBLIGATIONS",)


def test_not_done_is_submit_path_unchanged(monkeypatch):
    _open(monkeypatch, ["O1"])
    runtime, events = _runtime()
    runtime.stateframe_done_is_submit_mode = "off"
    try:
        decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    except Exception:  # the ordinary path needs a fuller runtime; the hook must not have run
        decision = None
    assert decision is None or decision.reason_codes != ("DONE_OPEN_OBLIGATIONS",)
    assert "done_refused_open_obligations" not in _kinds(events)


def test_skeptic_and_open_obligations_never_double_refuse_one_done(monkeypatch):
    _open(monkeypatch, ["O1"])
    runtime, events = _runtime(red=True)
    codes = [StateFrameRuntime.completion_decision(runtime, admissible=True).reason_codes
             for _ in range(3)]
    assert codes[0] == ("DETREASON_SKEPTIC",)
    assert codes[1] == ("DONE_OPEN_OBLIGATIONS",)
    assert codes[2] not in {("DETREASON_SKEPTIC",), ("DONE_OPEN_OBLIGATIONS",)}
    assert _kinds(events).count("done_refused_open_obligations") == 1


def test_repair_text_caps_items_and_chars():
    runtime, _ = _runtime()
    ids = tuple(f"O{n}" for n in range(1, 41))
    runtime._blind_witness_state = {"blind_witnesses": {
        i: {"id": i, "clause": "x" * 400} for i in ids}}
    text = mod._repair_text(runtime, ids)
    assert "+" in text and "more" in text
    assert len(text) < mod.MAX_CHARS + 300
    assert text.count("\n- ") + 1 <= mod.MAX_ITEMS


def test_open_ids_with_pending_product_red_not_refused(monkeypatch):
    import kernel_blind_witness as bw
    import kernel_witness_execution as we
    monkeypatch.setattr(bw, "witness_gate", lambda *_a: (False, ("O1",), ""))
    monkeypatch.setattr(we, "current_verdicts", lambda _s: ())
    monkeypatch.setattr(we, "pending_product_reds", lambda _s: [SimpleNamespace(receipt_id="r")])
    runtime, events = _runtime()
    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert decision.reason_codes != ("DONE_OPEN_OBLIGATIONS",)
    assert "done_refused_open_obligations" not in _kinds(events)
    monkeypatch.setattr(we, "pending_product_reds", lambda _s: [])
    runtime, _ = _runtime()
    assert StateFrameRuntime.completion_decision(
        runtime, admissible=True).reason_codes == ("DONE_OPEN_OBLIGATIONS",)


def test_deferral_runs_before_completion_decision():
    """Deferral `continue`s before completion_decision, so a deferred done never reaches the refusal."""
    from pathlib import Path
    src = (Path(mod.__file__).parent / "probes" / "react_repair.py").read_text()
    assert (src.index("kernel_done_deferral.decide(measurement")
            < src.index("return measurement.completion_decision(**_completion_kwargs)"))


@pytest.mark.parametrize("attr", ["has_pending_deferral", "has_open_reds"])
def test_pending_deferral_gate_blocks_refusal_and_keeps_budget(monkeypatch, attr):
    import kernel_done_deferral as deferral
    if attr == "has_open_reds":
        monkeypatch.delattr(deferral, "has_pending_deferral", raising=False)
    monkeypatch.setattr(deferral, attr, lambda _rt: True, raising=False)
    _open(monkeypatch, ["O1"])
    runtime, events = _runtime()
    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert decision.reason_codes != ("DONE_OPEN_OBLIGATIONS",)
    assert not getattr(runtime, "_done_open_obligations_refused", False)
    monkeypatch.setattr(deferral, attr, lambda _rt: False, raising=False)
    assert StateFrameRuntime.completion_decision(
        runtime, admissible=True).reason_codes == ("DONE_OPEN_OBLIGATIONS",)
