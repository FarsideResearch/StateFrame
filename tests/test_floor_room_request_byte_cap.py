"""Admission of a required floor above the frame ceiling never exceeds the request byte cap."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import kernel_request_budget as budget
import kernel_working_set_live as live


@pytest.fixture
def wide_room(monkeypatch):
    monkeypatch.setattr(budget, "ENDPOINT_SIZE", SimpleNamespace(
        uncapped_prompt_budget=10**6, expected_output_tokens=1))
    monkeypatch.setattr(live, "working_set_limits", lambda *a, **k: (5_000_000, 6_000_000, 900_000))


@pytest.mark.parametrize("calibrated", [True, False])
def test_floor_byte_room_is_capped_by_the_request_byte_limit(monkeypatch, wide_room, calibrated):
    monkeypatch.setattr(budget, "HARD_MAX_REQUEST_BYTES", 80_000)
    tokens, byte_room = live._frame_ceiling_floor_room({}, None, True, 262_144, 40_000, calibrated)
    assert tokens == 900_000
    assert byte_room == min(80_000, budget.stage_budget(budget.FREE_STAGE).max_request_bytes)


def test_the_stage_cap_applies_when_it_is_the_lower_one(monkeypatch, wide_room):
    monkeypatch.setattr(budget, "HARD_MAX_REQUEST_BYTES", 10**9)
    stage_cap = budget.stage_budget(budget.FREE_STAGE).max_request_bytes
    assert live._frame_ceiling_floor_room({}, None, True, 262_144, 40_000, True)[1] == stage_cap


def test_admission_and_the_seal_read_one_request_byte_limit(monkeypatch, wide_room):
    """A floor admission accepts must fit every stage's cap, which is what the final seal checks.

    The seal compares the request size with the active stage budget's max_request_bytes. If any stage's
    cap ever differs from the one admission uses, this fails, so admission can never take a floor the
    seal would refuse on byte size.
    """
    monkeypatch.setattr(budget, "HARD_MAX_REQUEST_BYTES", 10**9)
    caps = {stage: budget.stage_budget(stage).max_request_bytes
            for stage in (budget.FREE_STAGE, *budget.STAGES)}
    assert len(set(caps.values())) == 1, caps
    _tokens, byte_room = live._frame_ceiling_floor_room({}, None, True, 262_144, 40_000, False)
    assert byte_room <= min(caps.values())
    assert byte_room == budget.stage_budget(budget.FREE_STAGE).max_request_bytes


def test_no_room_when_the_ceiling_is_not_the_binding_limit(monkeypatch, wide_room):
    assert live._frame_ceiling_floor_room({}, None, True, 262_144, 900_000, True) is None
