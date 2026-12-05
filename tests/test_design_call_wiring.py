"""D11 design call: engine wiring (switch reaches engine, placement, child skip, budget bound)."""
from __future__ import annotations

import pathlib
from types import SimpleNamespace

import kernel_design_call as design_call
from stateframe.engine.probes import react_repair

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))


def _measurement():
    return SimpleNamespace(journal=Journal(), owner=None, snapshot_id="s", model="m")


def _carriers():
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "Task: t"}]
    return [dict(m) for m in base], [dict(m) for m in base]


def test_off_does_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(design_call.SWITCH, raising=False)
    msgs, base = _carriers()
    react_repair._run_design_call({"msg": "1. do x"}, tmp_path, "", msgs, base, _measurement(), "a", "k")
    assert len(msgs) == len(base) == 2


def test_on_appends_note_to_live_and_baseline_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv(design_call.SWITCH, "on")
    seen = {}

    def fake_run(issue, root, provider, **kwargs):
        seen.update(kwargs, issue=issue)
        return "Clause 1: data, invariant, seams, boundary."

    monkeypatch.setattr(design_call, "run", fake_run)
    msgs, base = _carriers()
    react_repair._run_design_call({"msg": "1. do x"}, tmp_path, "", msgs, base, _measurement(), "a", "k")
    expected = "Task: t\n\n" + design_call.message("Clause 1: data, invariant, seams, boundary.")["content"]
    assert len(msgs) == len(base) == 2                      # folded into the task, no new user row
    assert msgs[1]["content"] == expected and base[1]["content"] == expected and msgs[1] is not base[1]
    assert seen["issue"] == "1. do x"
    assert seen["model"] == "m"
    assert 0 < seen["max_tokens"] <= design_call.DEFAULT_MAX_TOKENS


def test_design_uses_configured_model_when_runtime_has_no_model(tmp_path, monkeypatch):
    monkeypatch.setenv(design_call.SWITCH, "on")
    monkeypatch.setattr(react_repair, "MODEL", "configured-cli-model")
    measurement = SimpleNamespace(journal=Journal(), owner=None, snapshot_id="s")
    seen = {}

    def observe_design(issue, root, provider, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(design_call, "run", observe_design)
    msgs, base = _carriers()
    react_repair._run_design_call({"msg": "Task"}, tmp_path, "", msgs, base,
                                 measurement, "http://127.0.0.1", "")
    assert seen["model"] == "configured-cli-model"


def test_failed_call_leaves_prefix_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv(design_call.SWITCH, "on")
    monkeypatch.setattr(design_call, "run", lambda *a, **k: None)
    msgs, base = _carriers()
    react_repair._run_design_call({"msg": "1. do x"}, tmp_path, "", msgs, base, _measurement(), "a", "k")
    assert len(msgs) == len(base) == 2


def test_subframe_child_skips(tmp_path, monkeypatch):
    monkeypatch.setenv(design_call.SWITCH, "on")
    monkeypatch.setattr(design_call, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    msgs, base = _carriers()
    react_repair._run_design_call({"msg": "x", "unit_spec": {"u": 1}}, tmp_path, "", msgs, base,
                                  _measurement(), "a", "k")
    assert len(msgs) == 2


def test_output_budget_bounded_by_window_and_reserve(tmp_path, monkeypatch):
    monkeypatch.setenv(design_call.SWITCH, "on")
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", "100")
    monkeypatch.setattr(design_call, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    measurement = _measurement()
    msgs, base = _carriers()
    react_repair._run_design_call({"msg": "1. do x " * 200}, tmp_path, "", msgs, base, measurement, "a", "k")
    assert len(msgs) == 2
    assert measurement.journal.events == [("design_call_failed", {"reason": "OUTPUT_BUDGET_EXHAUSTED"})]


def test_switch_reaches_engine():
    source = (ROOT / "src/stateframe/engine/probes/react_repair.py").read_text()
    assert "_run_design_call(d, root, brief, msgs, baseline_messages, measurement, API, KEY)" in source
    registry = (ROOT / "src/stateframe/engine/switch-registry.json").read_text()
    assert design_call.SWITCH in registry
    from kernel_request_kind import AUXILIARY
    assert "design_call" in AUXILIARY


def test_note_too_large_for_request_is_dropped_not_cut(tmp_path, monkeypatch):
    monkeypatch.setenv(design_call.SWITCH, "on")
    monkeypatch.setattr(design_call, "run", lambda *a, **k: "Clause 1: x.\n\n" + "y" * 40_000)
    measurement = _measurement()
    msgs, base = _carriers()
    assert react_repair._run_design_call({"msg": "1. do x"}, tmp_path, "", msgs, base, measurement, "a", "k") is None
    assert len(msgs) == len(base) == 2
    kind, fields = measurement.journal.events[-1]
    assert kind == "design_call_failed" and fields["reason"] == "NOTE_EXCEEDS_REQUEST_ROOM"


def test_returns_note_for_jit(tmp_path, monkeypatch):
    monkeypatch.setenv(design_call.SWITCH, "on")
    monkeypatch.setattr(design_call, "run", lambda *a, **k: "Clause 1: x.")
    msgs, base = _carriers()
    assert react_repair._run_design_call({"msg": "1. do x"}, tmp_path, "", msgs, base, _measurement(),
                                         "a", "k") == "Clause 1: x."


def test_slot_fields_follow_the_run_pin():
    """jit3 regression: prompt cache on + REACT_SLOT_ID needs id_slot and cache_prompt=true on the body."""
    on = {"REACT_SLOT_ID": "8", "STATEFRAME_PROMPT_CACHE": "on"}
    body = react_repair._design_call_slot_fields({"messages": []}, on)
    assert body["id_slot"] == 8 and body["cache_prompt"] is True
    assert "id_slot" not in react_repair._design_call_slot_fields({"messages": []}, {})
    off = react_repair._design_call_slot_fields({"messages": []}, {"REACT_SLOT_ID": "3",
                                                                    "STATEFRAME_PROMPT_CACHE": "off"})
    assert off["id_slot"] == 3 and off["cache_prompt"] is False


def test_slot_fields_pass_the_provider_boundary():
    from kernel_provider_dialect import ProviderCapabilities, require_selected_request_features
    import inspect
    env = {"REACT_SLOT_ID": "8", "STATEFRAME_PROMPT_CACHE": "on"}
    body = react_repair._design_call_slot_fields(design_call.build_body("p", 10), env)
    fields = inspect.signature(ProviderCapabilities).parameters
    kwargs = {"dialect": "llama.cpp", "slots": True, "continuation": False, "slot_ids": (8,)}
    capabilities = ProviderCapabilities(**{k: v for k, v in kwargs.items() if k in fields})
    require_selected_request_features(capabilities, body, call_purpose="design_call", environ=env)


def test_bare_body_is_refused_by_the_boundary():
    """Guard on the guard: without the slot fields the boundary refuses, as it did live."""
    import inspect

    import pytest
    from kernel_provider_dialect import ProviderCapabilities, ProviderCapabilityError, require_selected_request_features
    env = {"REACT_SLOT_ID": "8", "STATEFRAME_PROMPT_CACHE": "on"}
    fields = inspect.signature(ProviderCapabilities).parameters
    kwargs = {"dialect": "llama.cpp", "slots": True, "continuation": False, "slot_ids": (8,)}
    capabilities = ProviderCapabilities(**{k: v for k, v in kwargs.items() if k in fields})
    with pytest.raises(ProviderCapabilityError):
        require_selected_request_features(capabilities, design_call.build_body("p", 10),
                                          call_purpose="design_call", environ=env)


def test_design_note_degrade_inside_the_task():
    note = design_call.NOTE_PREFIX + "clause prose"
    message = {"role": "user", "content": "Task: t\n\n" + note}
    assert design_call._degrade_design_note(message)["content"] == "Task: t"
    rf = "\n\n[READ FIRST | stateframe-read-first/1 | x]\n[/READ FIRST]"
    both = {"role": "user", "content": "Task: t\n\n" + note + rf}
    assert design_call._degrade_design_note(both)["content"] == "Task: t" + rf
    assert design_call._degrade_design_note({"role": "user", "content": note}) is None
