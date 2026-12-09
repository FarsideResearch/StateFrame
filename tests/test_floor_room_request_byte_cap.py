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


def test_the_default_cap_applies_when_it_is_the_lower_one(monkeypatch, wide_room):
    monkeypatch.setattr(budget, "HARD_MAX_REQUEST_BYTES", 90_000)
    monkeypatch.setattr(budget, "DEFAULT_MAX_REQUEST_BYTES", 70_000)
    assert live._frame_ceiling_floor_room({}, None, True, 262_144, 40_000, True)[1] == 70_000


def test_admission_and_the_seal_read_one_request_byte_limit(wide_room):
    """A floor admission accepts must fit the cap the final seal enforces on every stage.

    The seal compares the request size with the active stage budget's max_request_bytes. Admission reads
    the same module limits; if any stage cap ever differs from them, or admission can exceed them,
    this fails, so admission can never take a floor the seal would refuse on byte size.
    """
    caps = {stage: budget.stage_budget(stage).max_request_bytes
            for stage in (budget.FREE_STAGE, *budget.STAGES)}
    assert set(caps.values()) == {min(budget.HARD_MAX_REQUEST_BYTES, budget.DEFAULT_MAX_REQUEST_BYTES)}, caps
    for calibrated in (True, False):
        _tokens, byte_room = live._frame_ceiling_floor_room({}, None, True, 262_144, 40_000, calibrated)
        assert byte_room == caps[budget.FREE_STAGE]


def test_no_room_when_the_ceiling_is_not_the_binding_limit(monkeypatch, wide_room):
    assert live._frame_ceiling_floor_room({}, None, True, 262_144, 900_000, True) is None
