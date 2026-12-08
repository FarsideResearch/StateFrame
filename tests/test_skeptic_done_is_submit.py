"""The skeptic must act on the DONE_IS_SUBMIT completion path, once per candidate."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kernel_stateframe_runtime import StateFrameRuntime


def _runtime(*, red: bool, binding: dict | None = None):
    events: list[dict] = []
    box = {"binding": binding or {"product_revision": "r1"}}
    runtime = SimpleNamespace(
        journal=SimpleNamespace(emit=lambda kind, **f: events.append({"kind": kind, **f})),
        stateframe_done_is_submit_mode="on",
        binding=lambda: dict(box["binding"]),
        owner=SimpleNamespace(last_test_exit=1 if red else 0, current_step=3, fn=None),
        _completion_basis=lambda **_: None,
        _advisory_done_submit_decision=lambda **_: None,
        _partial_done_coverage=None,
        _stateframe_current_request_tool_names=(),
    )
    return runtime, events, box


@pytest.fixture(autouse=True)
def _skeptic_on(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DETREASON_SKEPTIC", "on")
    monkeypatch.setattr("kernel_v46_mechanism_wiring.runtime_completion_gate",
                        lambda *_a, **_k: {}, raising=False)


def _kinds(events):
    return [e["kind"] for e in events]


def test_skeptic_fires_and_refuses_on_done_is_submit_path():
    runtime, events, _ = _runtime(red=True)
    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert "skeptic_fired" in _kinds(events)
    assert not decision.accepted
    assert decision.reason_codes == ("DETREASON_SKEPTIC",)


def test_clean_completion_emits_no_skeptic_event_when_disabled(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DETREASON_SKEPTIC", "off")
    runtime, events, _ = _runtime(red=True)
    StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert not [k for k in _kinds(events) if k.startswith("skeptic")]


def test_inadmissible_completion_skips_skeptic():
    runtime, events, _ = _runtime(red=True)
    StateFrameRuntime.completion_decision(runtime, admissible=False)
    assert "skeptic_fired" not in _kinds(events)


def test_skeptic_fires_at_most_once_per_candidate_binding():
    runtime, events, box = _runtime(red=True)
    StateFrameRuntime.completion_decision(runtime, admissible=True)
    StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert _kinds(events).count("skeptic_fired") == 1
    box["binding"] = {"product_revision": "r2"}
    second = StateFrameRuntime.completion_decision(runtime, admissible=True)
    # New candidate is audited again, but the one-refusal bound lets it through.
    assert _kinds(events).count("skeptic_fired") == 2
    assert second.reason_codes != ("DETREASON_SKEPTIC",)
