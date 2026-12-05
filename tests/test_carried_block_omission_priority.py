"""Omission fitting admits a carried block before it grows optional source.

A carried block (a micrograph invariant, a compact refusal, any scoped owner
fact) is a small request-bound fact. When a request must omit context, bulk
source panels may shrink, but they must not crowd out the carried row.
"""
import json
from dataclasses import replace

import pytest

import kernel_wire_delivery as wire_delivery
from kernel_working_set_allocator import FULL
from kernel_working_set_omission import prepare_omission
from kernel_working_set_prepare import Measurement, PreparedCandidate
from kernel_working_set_render import render_assignment
from kernel_working_set_snapshot import PreparationSnapshot
from test_working_set_prepare import source

BLOCK = "[INVARIANT FOR pkg/store.py]\nIssue clause 1: entries must be recorded once.\n" + "fact " * 79 + "fact"


@pytest.fixture(autouse=True)
def _clean_carry():
    wire_delivery.reset_carry()
    yield
    wire_delivery.reset_carry()


def _measure(wire):
    return Measurement(len(wire), 0, "tokenize", "byte-counter")


def _snapshot(messages, slot, byte_cap):
    body = {"model": "local", "messages": messages, "max_tokens": 100}
    return PreparationSnapshot(json.dumps(body).encode(), (slot,), "carried-priority", 1, byte_cap,
                               source_first=False, recent_source_keys=(slot.key,))


def _messages(*, carried: bool):
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Task: fix pkg/store.py"},
        {"role": "user", "content": "newest user turn"},
    ]
    if carried:
        wire_delivery.carry("mg_slot", BLOCK, request_id="carried-priority")
        assert wire_delivery.append_carried(messages, request_id="carried-priority",
                                            call_purpose="ORDINARY",
                                            newest_suffix=messages[-1:])
    return messages


def _fit(*, carried: bool):
    slot = source("store", "x = 1  # padding\n" * 120)
    plain = render_assignment(_snapshot(_messages(carried=False), slot, 10**6), {slot.key: FULL})
    carrier_row = len(json.dumps({"role": "user", "content": BLOCK}).encode()) + 2
    # Room for the whole source and the omission notice, but not for the source and the carried row.
    cap = len(plain.wire) + carrier_row - 30
    messages = _messages(carried=carried)
    frozen = _snapshot(messages, slot, cap)
    fitted, _, _ = prepare_omission(frozen, measure=_measure, frame_index=None,
                                    newest_suffix=tuple(messages[-1:]), original_task=None)
    assert isinstance(fitted, PreparedCandidate), fitted
    assert len(fitted.wire) <= cap
    return fitted


def test_carried_block_outranks_optional_source_growth():
    fitted = _fit(carried=True)
    assert BLOCK.encode() in fitted.wire.replace(b"\\n", b"\n")
    assert b"newest user turn" in fitted.wire


def test_without_a_carried_block_source_growth_is_unchanged():
    assert not wire_delivery.carries_offered_block("[INVARIANT FOR pkg/store.py]")
    fitted = _fit(carried=False)
    assert dict(fitted.rendered.certificate.assignment) == {"store": "FULL"}


def test_carries_offered_block_matches_only_frozen_carrier_text():
    _messages(carried=True)
    assert wire_delivery.carries_offered_block("prefix\n\n" + BLOCK)
    assert not wire_delivery.carries_offered_block(BLOCK[:40])
    assert not wire_delivery.carries_offered_block(None)
