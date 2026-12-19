"""STATEFRAME_REQUIREMENT_ACCOUNTING: on shows the requirement list; off leaves no trace.

Off is the engine default and the local profile's; the hosted profile turns it on. With it off nothing of the
feature may reach a request, the runtime or a checkpoint: no block, no fit record, no
capped-turn carry, no wire-facts context key, and a carry written while on is not restored.
"""
from __future__ import annotations

from types import SimpleNamespace

import kernel_requirement_accounting as accounting
import kernel_requirement_budget as budget
import kernel_stateframe_resume as resume
import kernel_wire_truth_facts as facts
import pytest
from kernel_spec_obligations import SpecObligation, SpecObligationState, spec_record

from stateframe import profiles

TASK = "Add a widget registry. Each widget name must be unique. Keep the tests passing."
QUOTE = "Each widget name must be unique."


def _runtime() -> SimpleNamespace:
    row = SpecObligation("O1", "intro", "Names are unique.", "Check it.",
                         source={"quote": QUOTE, "clause": "intro"})
    state = SpecObligationState(TASK, spec_record(TASK)["sha256"], (row,), True)
    return SimpleNamespace(_spec_obligation_extraction_state={"spec_obligations": state},
                           owner=SimpleNamespace(_receipts=[]))


def _carry() -> dict[str, object]:
    return dict(accounting.carry_record(cause="length", reasoning="T1: handled in add.\n" * 4,
                                        note_tail_bytes=16, reply="T1: handled in add."))


def _manifest(state: object) -> dict[str, object]:
    owners: dict[str, object] = {name: {"status": "absent"} for name in resume.OWNER_NAMES}
    owners[resume.SPEC_EXTRACTION_OWNER] = {
        "status": "restored", "source": "_spec_obligation_extraction_state", "state": state}
    return {"owners": owners}


def test_the_switch_is_off_in_the_engine_and_the_local_profile_and_on_in_hosted(monkeypatch):
    monkeypatch.delenv(accounting.SWITCH, raising=False)
    assert accounting.SWITCH == "STATEFRAME_REQUIREMENT_ACCOUNTING"
    assert accounting.enabled() is False
    assert profiles.load("hosted")[accounting.SWITCH] == "on"
    assert accounting.SWITCH not in profiles.load("r2hc3")


@pytest.mark.parametrize("value, expected", [("on", True), ("off", False), ("", False), ("ON", False),
                                             ("1", False), ("true", False)])
def test_only_the_exact_value_on_enables_it(monkeypatch, value, expected):
    monkeypatch.setenv(accounting.SWITCH, value)
    assert accounting.enabled() is expected


def test_on_shows_the_block_and_off_shows_nothing(monkeypatch):
    runtime = _runtime()
    monkeypatch.setenv(accounting.SWITCH, "on")
    on_block = budget.block_for(runtime, "r1")
    assert on_block and accounting.BLOCK_OPEN in on_block and QUOTE in on_block
    monkeypatch.setenv(accounting.SWITCH, "off")
    assert accounting.plan(runtime).rungs == (accounting.NONE_RUNG,)
    assert budget.block_for(runtime, "r1") is None


def test_off_leaves_no_fit_record_on_the_runtime(monkeypatch):
    runtime = _runtime()
    monkeypatch.setenv(accounting.SWITCH, "off")
    budget.select(runtime, "r1", accounting.NONE_RUNG)
    assert not hasattr(runtime, budget.FIT_ATTR)
    monkeypatch.setenv(accounting.SWITCH, "on")
    budget.select(runtime, "r1", accounting.NONE_RUNG)
    assert getattr(runtime, budget.FIT_ATTR)["request_id"] == "r1"


def test_off_stores_no_capped_turn_carry(monkeypatch):
    runtime = _runtime()
    monkeypatch.setenv(accounting.SWITCH, "off")
    accounting.store_carry(runtime, _carry())
    assert set(runtime._spec_obligation_extraction_state) == {"spec_obligations"}
    monkeypatch.setenv(accounting.SWITCH, "on")
    accounting.store_carry(runtime, _carry())
    assert accounting.CARRY_KEY in runtime._spec_obligation_extraction_state


def test_off_build_runs_the_carried_block_loop_without_the_ladder(monkeypatch):
    monkeypatch.setenv(accounting.SWITCH, "off")
    assert facts._requirement_accounting_enabled() is False
    monkeypatch.setenv(accounting.SWITCH, "on")
    assert facts._requirement_accounting_enabled() is True


def test_checkpoint_written_on_and_read_off_restores_without_the_carry(monkeypatch):
    monkeypatch.setenv(accounting.SWITCH, "on")
    runtime = _runtime()
    accounting.store_carry(runtime, _carry())
    state = resume._owner_snapshot(resume.SPEC_EXTRACTION_OWNER, runtime._spec_obligation_extraction_state)
    assert accounting.CARRY_KEY in state

    monkeypatch.setenv(accounting.SWITCH, "off")
    restored = SimpleNamespace(_spec_obligation_extraction_state=None)
    resume.restore_owner_state(restored, _manifest(state))
    assert set(restored._spec_obligation_extraction_state) == {"spec_obligations"}
    assert budget.block_for(restored, "r1") is None

    monkeypatch.setenv(accounting.SWITCH, "on")
    again = SimpleNamespace(_spec_obligation_extraction_state=None)
    resume.restore_owner_state(again, _manifest(state))
    assert accounting.stored_carry(again) == accounting.stored_carry(runtime)
