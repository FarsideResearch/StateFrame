"""The allocator mandatory-byte bound is one formula: the proof wire and the public entry agree.

`mandatory_bytes(snapshot)` must be the exact wire that prepare_candidate's
FLOOR_INFEASIBLE proof carries, so any caller pricing a snapshot uses the same bound.
"""
from __future__ import annotations

from dataclasses import replace
import json

import kernel_working_set_prepare as prepare
from kernel_source_delivery import deliver_source
from kernel_working_set_live import read_admission_slot
from kernel_working_set_allocator import FULL
from kernel_working_set_prepare import PreparedCandidate, mandatory_bytes, prepare_candidate
from kernel_working_set_render import propose_slots
from test_working_set_prepare import snapshot, source

_PATH = "a.py"
_TEXT = "".join(f"VALUE_{n:04d} = {n}\n" for n in range(2800))


def _owned_snapshot(byte_cap: int):
    return snapshot(source("a", _TEXT, state="DUE"), byte_cap=byte_cap)


def test_mandatory_bytes_over_cap_read_is_degraded_before_floor_block() -> None:
    expected = mandatory_bytes(_owned_snapshot(byte_cap=1))
    cap = len(expected) - 1
    result = prepare_candidate(_owned_snapshot(byte_cap=cap))
    assert isinstance(result, PreparedCandidate)
    assert dict(result.rendered.certificate.assignment)["a"] == "DEGRADED"
    assert result.total_bytes <= cap


def test_mandatory_bytes_is_stable_across_cap_values() -> None:
    assert mandatory_bytes(_owned_snapshot(byte_cap=1)) == mandatory_bytes(
        _owned_snapshot(byte_cap=10_000_000))


def test_full_only_bound_prices_compact_tool_surface() -> None:
    snap = replace(_owned_snapshot(byte_cap=1), recovery_owner_allowed=False)
    body = json.loads(snap.fixed_body)
    body["tools"] = [{"type": "function", "function": {"name": "read",
        "description": "long tool description " * 100,
        "parameters": {"type": "object", "properties": {}}}}]
    snap = replace(snap, fixed_body=json.dumps(body).encode())
    slot, = propose_slots(snap)
    assert tuple(mode for mode, _ in slot.allowed) == (FULL,)

    compact = prepare.compact_menu_snapshot(snap)
    assert compact is not snap
    minimum = prepare._best_render(compact, {slot.key: FULL})
    assert len(mandatory_bytes(snap)) <= len(minimum.wire)
    cap = len(minimum.wire)
    result = prepare_candidate(replace(snap, byte_cap=cap))
    assert isinstance(result, PreparedCandidate)
    assert result.wire == minimum.wire


def test_mandatory_bound_does_not_count_payloads_twice_when_carriers_share() -> None:
    path = "table.py"
    raw = "".join(f"LINE_{n:03d} = {n} # {'sample ' * 13}\n" for n in range(100)).encode()

    def slot(ordinal, start, end, state):
        args = {"path": path, "start_line": start, "end_line": end, "max_chars": 64_000}
        page = deliver_source(raw, path, 0, args=args)
        return replace(read_admission_slot(page, path=path, arguments=args, ordinal=ordinal),
                       state=state)

    notes = "notes.txt"
    args = {"path": notes, "max_lines": 1_000}
    page = deliver_source(b"listing row\n" * 700, notes, 0, args=args)
    fresh = read_admission_slot(page, path=notes, arguments=args, ordinal=4)
    snap = snapshot(slot(1, 1, 100, "RESIDENT"), slot(2, 10, 60, "CLOSURE"),
                    slot(3, 40, 90, "CLOSURE"), fresh, byte_cap=20_000,
                    protected_paths=(path,))
    open_degradation = getattr(prepare, "enable_overcap_degradation", None)
    if open_degradation is not None:
        snap = open_degradation(snap)
    _, candidate = prepare._minimum_completion(snap, tuple(propose_slots(snap)))
    if open_degradation is not None:
        witnesses = candidate.certificate.witnesses
        assert len({witness.message_index for witness in witnesses[:3]}) == 1
        assert witnesses[3].mode == "DEGRADED" and len(candidate.wire) <= snap.byte_cap
    assert len(mandatory_bytes(snap)) <= len(candidate.wire)


def test_mandatory_bound_excludes_every_replaceable_native_read_reply() -> None:
    path = "notes.txt"
    args = {"path": path, "max_lines": 1_000}
    page = deliver_source(b"sample row\n" * 700, path, 0, args=args)
    fresh = read_admission_slot(page, path=path, arguments=args, ordinal=1)
    snap = snapshot(fresh, byte_cap=2_000)
    body = json.loads(snap.fixed_body)
    call_ids = ("read-one", "read-two")
    body["messages"].extend([
        {"role": "assistant", "tool_calls": [
            {"id": call_id, "type": "function", "function": {
                "name": "read", "arguments": json.dumps(args),
            }} for call_id in call_ids
        ]},
        *({"role": "tool", "tool_call_id": call_id, "content": page.text}
          for call_id in call_ids),
    ])
    snap = replace(snap, fixed_body=json.dumps(body).encode())
    open_degradation = getattr(prepare, "enable_overcap_degradation", None)
    if open_degradation is not None:
        snap = open_degradation(snap)
    _, candidate = prepare._minimum_completion(snap, tuple(propose_slots(snap)))
    if open_degradation is not None:
        assert dict(candidate.certificate.assignment)[fresh.key] == "DEGRADED"
        assert len(candidate.wire) <= snap.byte_cap
    assert len(mandatory_bytes(snap)) <= len(candidate.wire)
