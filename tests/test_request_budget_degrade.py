"""Last-resort degrader registry in apply_budget (protected sections too big for the request ceiling)."""
from __future__ import annotations

import pytest
import types

import kernel_request_budget as krb
from kernel_request_budget import FREE_STAGE, apply_budget

BLOCKED = "required_request_sections_exceed_max_request_bytes"


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(krb, "_DEGRADERS", [])


def _body(*sizes):
    ceiling = krb.stage_budget(FREE_STAGE).max_request_bytes
    return {"model": "m", "tools": [], "messages": [
        {"role": "user", "content": f"big{i}:" + "x" * size} for i, size in enumerate(sizes)]}, ceiling


def _run(body):
    events = []
    decision = apply_budget(body, stage=FREE_STAGE, emit=lambda kind, **f: events.append((kind, f)))
    return decision, events


def _oversize():
    ceiling = krb.stage_budget(FREE_STAGE).max_request_bytes
    return ceiling


def test_no_degrader_still_blocks():
    half = _oversize() // 2 + 5000
    body, _ = _body(half, half)
    decision, events = _run(body)
    assert decision.reason == "budget_exceeded"
    assert any(f.get("reason") == BLOCKED for _, f in events)


def test_ladder_walks_rungs_until_it_fits():
    half = _oversize() // 2
    body, _ = _body(half + 5000, half)
    rungs = ["x" * (half // 2), "x" * 100]

    def ladder(message):
        if not message["content"].startswith("big0:"):
            return message
        size = len(message["content"]) - 5
        for rung in rungs:
            if len(rung) < size:
                return {**message, "content": "big0:" + rung}
        return None

    krb.register_degrader("ladder", 10, ladder)
    decision, events = _run(body)
    assert decision.reason != "budget_exceeded"
    kinds = [kind for kind, _ in events]
    assert "request_budget_degraded" in kinds
    degraded = next(f for kind, f in events if kind == "request_budget_degraded")
    assert degraded["degrader"] == "ladder" and degraded["message_bytes_after"] < degraded["message_bytes_before"]
    assert "degraded:ladder" in decision.dropped_sections
    assert decision.after_request_bytes <= _oversize()


def test_raising_degrader_is_ignored():
    body, _ = _body(_oversize(), 10)

    def boom(message):
        raise RuntimeError("nope")

    krb.register_degrader("boom", 1, boom)
    decision, events = _run(body)
    assert decision.reason == "budget_exceeded"
    assert "request_budget_degraded" not in [kind for kind, _ in events]


def test_priority_order_low_priority_exhausts_first():
    half = _oversize() // 2
    body, _ = _body(half + 5000, _oversize() + 1000)
    calls = []

    def first(message):
        if message["content"].startswith("big0:") and len(message["content"]) > 100:
            calls.append("p10")
            return {**message, "content": "big0:" + "x" * 10}
        return message

    def second(message):
        if message["content"].startswith("big1:"):
            calls.append("p20")
            return None
        return message

    krb.register_degrader("second", 20, second)
    krb.register_degrader("first", 10, first)
    decision, _ = _run(body)
    assert calls == ["p10", "p20"]
    assert decision.reason != "budget_exceeded"
    assert decision.dropped_sections == ("degraded:first", "degraded:second")


def test_request_that_fits_never_consults_degraders():
    body, _ = _body(100)
    krb.register_degrader("spy", 1, lambda m: (_ for _ in ()).throw(AssertionError("called")))
    decision, events = _run(body)
    assert decision.reason == "within_budget"


def test_degrade_keeps_the_active_request_copies_in_step(monkeypatch):
    """12-02 smokes: the budget shrank read-first on the wire but the framefit5 newest-user suffix
    kept the old text, so the working-set snapshot refused the request (SOURCE_SNAPSHOT_UNSTABLE)."""
    import kernel_measurement
    big = {"role": "user", "content": "R" * 50_000}
    small = {"role": "user", "content": "r"}
    capture = types.SimpleNamespace(_framefit5_semantic_messages=[{"role": "system", "content": "s"}, dict(big)],
                                    _framefit5_newest_user_suffix=(dict(big),))
    krb.register_degrader("t", 1, lambda m: small if m.get("content") == big["content"] else m)
    token = kernel_measurement.ACTIVE_REQUEST.set(capture)
    try:
        body = {"model": "m", "tools": [], "messages": [{"role": "system", "content": "s"}, dict(big)]}
        budget = krb.StageRequestBudget(stage=krb.FREE_STAGE, max_tools=5, max_schema_bytes=24_576,
                                        max_request_bytes=20_000)
        decision = krb.apply_budget(body, stage=krb.FREE_STAGE, budget=budget)
    finally:
        kernel_measurement.ACTIVE_REQUEST.reset(token)
    assert decision.reason != "budget_exceeded"
    assert body["messages"][-1]["content"] == "r"
    assert capture._framefit5_semantic_messages[-1]["content"] == "r"
    assert capture._framefit5_newest_user_suffix == ({"role": "user", "content": "r"},)


def test_dropped_message_leaves_every_copy():
    capture = types.SimpleNamespace(_framefit5_semantic_messages=[{"role": "user", "content": "x"}],
                                    _framefit5_newest_user_suffix=[{"role": "user", "content": "x"}])
    assert krb.sync_message_copies(capture, {"role": "user", "content": "x"}, None) == 2
    assert capture._framefit5_semantic_messages == [] and capture._framefit5_newest_user_suffix == []
