"""Linked-source reports describe the certified provider body."""
from dataclasses import replace

import pytest

from kernel_working_set_allocator import DEFERRED, FULL, cap_linked_keep_first
from kernel_working_set_prepare import Measurement, PreparedCandidate, prepare_candidate
from kernel_working_set_proof import verify_certificate
from kernel_working_set_render import propose_slots, render_assignment
from test_spec_obligations_fx1_w3 import _source_slot
from test_working_set_prepare import snapshot


@pytest.mark.parametrize("mode", [FULL, DEFERRED], ids=["on-wire", "deferred"])
def test_linked_omission_receipt_tracks_carrier_instead_of_priority(mode):
    linked = _source_slot("src/linked.py", text_length=800, ordinal=1, last_use=1)
    frozen = snapshot(linked)
    floor = render_assignment(frozen, {linked.key: DEFERRED})
    selected = render_assignment(frozen, {linked.key: mode})
    links = (linked.identity.path, "src/unread.py")
    budget = len(selected.wire) - len(floor.wire)
    assert cap_linked_keep_first(
        tuple(propose_slots(frozen)), links, source_budget_bytes=budget,
    ) == ((), links)

    prepared = prepare_candidate(
        replace(frozen, byte_cap=len(selected.wire)),
        measure=lambda _wire: Measurement(0, 0, "test"),
        linked_keep_first=links,
    )

    assert isinstance(prepared, PreparedCandidate), prepared
    assert verify_certificate(prepared.wire, prepared.rendered.certificate)
    assert dict(prepared.rendered.certificate.assignment)[linked.key] == mode.name
    expected = ("src/unread.py",) if mode is FULL else links
    assert prepared.linked_files_not_shown == expected
