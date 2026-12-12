"""The release parity allowances accept only cited extra events and never a dropped one."""
from __future__ import annotations

import pytest
from tools.release_wire_allowances import assert_release_events

BASE = ["run_started", "request_submitted", "witness_done_open", "done_sealed"]


def test_identical_and_cited_additions_pass():
    assert_release_events(BASE, list(BASE), refused_once=False)
    assert_release_events(BASE, ["run_started", "skeptic_fired", "request_submitted",
                                 "witness_done_open", "done_open_obligations_skipped", "done_sealed"],
                          refused_once=False)


def test_refused_done_block_passes():
    current = ["run_started", "request_submitted", "witness_done_open",
               "skeptic_fired", "done_refused_open_obligations", "request_submitted",
               "witness_done_open", "done_sealed"]
    assert_release_events(BASE, current, refused_once=True)


def test_dropped_event_replaced_by_unrelated_one_fails_at_equal_count():
    current = ["run_started", "request_submitted", "witness_done_open", "unrelated_event"]
    assert len(current) == len(BASE)
    with pytest.raises(AssertionError, match="'done_sealed'.*missing"):
        assert_release_events(BASE, current, refused_once=False)
    with pytest.raises(AssertionError, match="'done_sealed'.*missing"):
        assert_release_events(BASE, current, refused_once=True)


def test_uncited_extra_event_fails():
    with pytest.raises(AssertionError, match="uncited extra events"):
        assert_release_events(BASE, [*BASE[:2], "unrelated_event", *BASE[2:]], refused_once=False)


def test_extras_must_be_one_block_holding_the_refusal():
    split = ["run_started", "unrelated_event", "request_submitted", "witness_done_open",
             "done_refused_open_obligations", "done_sealed"]
    with pytest.raises(AssertionError, match="not one contiguous"):
        assert_release_events(BASE, split, refused_once=True)
    without_refusal = [*BASE[:3], "request_submitted", "witness_done_open", "done_sealed"]
    with pytest.raises(AssertionError, match="lacks done_refused_open_obligations"):
        assert_release_events(BASE, without_refusal, refused_once=True)


def test_expected_refusal_with_no_extra_events_fails():
    with pytest.raises(AssertionError, match="left no events"):
        assert_release_events(BASE, list(BASE), refused_once=True)
