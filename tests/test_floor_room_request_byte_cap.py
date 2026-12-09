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
    monkeypatch.setattr(budget, "DEFAULT_MAX_REQUEST_BYTES", 90_000)
    tokens, byte_room = live._frame_ceiling_floor_room({}, None, True, 262_144, 40_000, calibrated)
    assert tokens == 900_000
    assert byte_room == 80_000


def test_the_stage_cap_applies_when_it_is_the_lower_one(monkeypatch, wide_room):
    monkeypatch.setattr(budget, "HARD_MAX_REQUEST_BYTES", 90_000)
    monkeypatch.setattr(budget, "DEFAULT_MAX_REQUEST_BYTES", 70_000)
    assert live._frame_ceiling_floor_room({}, None, True, 262_144, 40_000, True)[1] == 70_000


def test_no_room_when_the_ceiling_is_not_the_binding_limit(monkeypatch, wide_room):
    assert live._frame_ceiling_floor_room({}, None, True, 262_144, 900_000, True) is None
