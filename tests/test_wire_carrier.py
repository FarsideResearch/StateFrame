"""Final-wire carrier: content blocks queue, shed whole and settle against the bytes actually sent."""
from __future__ import annotations

import json
from hashlib import sha256


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))


def test_carrier_is_solver_only_and_stable_per_request():
    import kernel_wire_delivery as wire_delivery
    wire_delivery.reset(); wire_delivery.reset_carry()
    wire_delivery.carry("design_clause", "[CLAUSES FOR a.py] x")
    wire_delivery.carry("jit_clearing_lines", "Clearing line y")
    side = []
    assert wire_delivery.append_carried(side, request_id="r0", call_purpose="self_plan") is False and side == []
    first, again, replacement = [], [], []
    assert wire_delivery.append_carried(first, request_id="r1", call_purpose="ORDINARY")
    assert wire_delivery.carried_pending() == (
        ("design_clause", "[CLAUSES FOR a.py] x"), ("jit_clearing_lines", "Clearing line y"))
    assert wire_delivery.append_carried(again, request_id="r1", call_purpose=None)   # re-preparation
    assert first == again == [{"role": "user", "content": "[CLAUSES FOR a.py] x\n\nClearing line y"}]
    assert wire_delivery.append_carried(replacement, request_id="r2", call_purpose="ORDINARY")
    assert replacement == first
    assert sorted(e.name for e in wire_delivery.pending()) == ["design_clause", "jit_clearing_lines"]
    assert wire_delivery.settle(json.dumps(replacement).encode(), call_purpose="ORDINARY",
                                journal=None, request_id="r2") == 2
    assert not wire_delivery.carried_pending()
    assert not wire_delivery.append_carried([], request_id="r3", call_purpose="ORDINARY")
    wire_delivery.reset(); wire_delivery.reset_carry()


def test_carrier_sheds_whole_blocks_largest_first_and_retries_at_settle():
    import kernel_wire_delivery as wire_delivery

    wire_delivery.reset()
    wire_delivery.reset_carry()
    try:
        journal = Journal()
        clauses, clearing, invariant = "Clause for café", "Clearing line", "[Invariant]\nWhole body"
        wire_delivery.carry("design_clause", clauses)
        wire_delivery.carry("jit_clearing_lines", clearing)
        wire_delivery.carry("mg_invariant", invariant)
        first, floor, repeated = [], [], []
        wire_delivery.append_carried(first, request_id="r1", call_purpose=None)
        assert first[0]["content"] == f"{clauses}\n\n{clearing}\n\n{invariant}"
        for messages in (floor, repeated):
            wire_delivery.append_carried(messages, request_id="r1", call_purpose=None, shed=1)
        assert floor == repeated == [{"role": "user", "content": f"{clauses}\n\n{clearing}"}]
        assert len(wire_delivery.carried_pending()) == 3
        assert journal.events == []
        # The marker can be quoted in another message without carrying the block.
        wire = json.dumps([*floor, {"role": "tool", "content": "[Invariant]"}]).encode()
        assert wire_delivery.settle(wire, call_purpose=None, journal=journal, request_id="r1") == 2
        assert wire_delivery.settle(wire, call_purpose=None, journal=journal, request_id="r1") == 0
        assert [(kind, fields["content"]) for kind, fields in journal.events
                if kind == "content_delivery_missed"] == [("content_delivery_missed", "mg_invariant")]
        assert wire_delivery.carried_pending() == (("mg_invariant", invariant),)

        next_request = []
        wire_delivery.append_carried(next_request, request_id="r2", call_purpose=None)
        assert next_request == [{"role": "user", "content": invariant}]
        assert wire_delivery.settle(json.dumps(next_request).encode(), call_purpose=None,
                                    journal=journal, request_id="r2") == 1
        assert not wire_delivery.carried_pending()
    finally:
        wire_delivery.reset()
        wire_delivery.reset_carry()


def test_carrier_freezes_offers_before_later_content_is_queued():
    import kernel_wire_delivery as wire_delivery

    wire_delivery.reset()
    try:
        wire_delivery.carry("first", "First block")
        first = []
        wire_delivery.append_carried(first, request_id="r1", call_purpose=None)
        late = wire_delivery.carry("late", "Late block")
        again = []
        wire_delivery.append_carried(again, request_id="r1", call_purpose=None)
        assert first == again == [{"role": "user", "content": "First block"}]

        journal = Journal()
        wire_delivery.settle(json.dumps(again).encode(), call_purpose=None, journal=journal, request_id="r1")
        assert [kind for kind, _ in journal.events] == ["carried_content_on_wire", "first_delivered"]
        assert wire_delivery.pending() == (late,)
        following = []
        wire_delivery.append_carried(following, request_id="r2", call_purpose=None)
        assert following == [{"role": "user", "content": "Late block"}]
    finally:
        wire_delivery.reset()


def test_submission_without_carrier_insertion_freezes_receipts_for_retries():
    import kernel_wire_delivery as wire_delivery

    wire_delivery.reset()
    try:
        journal = Journal()
        first = wire_delivery.carry("first", "First block")
        empty_wire = b'{"messages": []}'
        assert wire_delivery.settle(empty_wire, call_purpose=None, journal=journal,
                                    request_id="r1", submitted=True) == 0
        late = wire_delivery.carry("late", "Late block")
        assert wire_delivery.settle(empty_wire, call_purpose=None, journal=journal,
                                    request_id="r1", submitted=True) == 0
        assert [(kind, fields["content"]) for kind, fields in journal.events] == [
            ("content_delivery_missed", "first")]
        assert wire_delivery.pending() == (first, late)
    finally:
        wire_delivery.reset()


def test_carried_receipt_accounts_for_submitted_message_text_only():
    import kernel_wire_delivery as wire_delivery

    wire_delivery.reset()
    try:
        journal = Journal()
        complete = 'Keep "café" intact.\nCheck the second line.'
        partial = "[Invariant]\nThe full block"
        already_present = "Existing request text"
        original = [{"role": "user", "content": already_present}]
        wire_delivery.carry("complete", complete, request_id="r1")
        wire_delivery.carry("partial", partial, request_id="r1")
        wire_delivery.carry("existing", already_present, request_id="r1")
        prepared = original.copy()
        assert wire_delivery.append_carried(prepared, request_id="r1", call_purpose="ORDINARY",
                                            journal=journal)
        prepared_wire = json.dumps({"messages": prepared}).encode()
        assert wire_delivery.settle(prepared_wire, request_id="r1", call_purpose="ORDINARY",
                                    journal=journal, submitted=False) == 0
        assert journal.events == []

        submitted_wire = json.dumps({
            "messages": [*original, {"role": "user", "content": complete + "\n\n[Invariant]"}],
            "metadata": {"note": partial},
        }).encode()
        for expected in (2, 0):
            assert wire_delivery.settle(submitted_wire, request_id="r1", call_purpose="ORDINARY",
                                        journal=journal, submitted=True) == expected
        assert [fields for kind, fields in journal.events if kind == "carried_content_on_wire"] == [{
            "dispatch": False, "request_id": "r1", "body_sha256": "sha256:" + sha256(submitted_wire).hexdigest(),
            "contents": ["complete"], "content_bytes": len(complete.encode("utf-8")),
        }]
        assert [fields["content"] for kind, fields in journal.events if kind == "content_delivery_missed"] == [
            "partial"]
        assert [kind for kind, _ in journal.events if kind.endswith("_delivered")] == [
            "complete_delivered", "existing_delivered"]
    finally:
        wire_delivery.reset()


def test_wire_delivery_settles_on_final_bytes():
    import kernel_wire_delivery as wire_delivery

    class Journal:
        def __init__(self):
            self.events = []

        def emit(self, kind, **fields):
            self.events.append((kind, fields))

    wire_delivery.reset()
    journal = Journal()
    wire_delivery.expect("design_clause", "[CLAUSES FOR a.py] \u201cq\u201d", content_bytes=10)
    assert wire_delivery.settle(b"{}", call_purpose="self_plan", journal=journal, request_id="s") == 0
    assert journal.events == []                                             # side calls never count
    wire_delivery.settle(b"{}", call_purpose="ORDINARY", journal=journal, request_id="r1")
    assert journal.events[-1][0] == "content_delivery_missed"
    body = json.dumps({"messages": [{"role": "user", "content": "[CLAUSES FOR a.py] \u201cq\u201d"}]}).encode()
    assert wire_delivery.settle(body, call_purpose=None, journal=journal, request_id="r2") == 1
    assert journal.events[-1][0] == "design_clause_delivered" and not wire_delivery.pending()
    wire_delivery.expect("design_clause", "[CLAUSES FOR b.py]", content_bytes=5)
    for request in ("r3", "r4"):
        wire_delivery.settle(b"{}", call_purpose="ORDINARY", journal=journal, request_id=request)
    assert journal.events[-1][0] == "content_delivery_lost" and not wire_delivery.pending()


def test_carrier_sheds_an_oversized_block_before_a_small_later_panel():
    """A refusal panel queued after an oversized block must not be shed for it."""
    import kernel_wire_delivery as wire_delivery

    wire_delivery.reset()
    wire_delivery.reset_carry()
    try:
        clauses, invariant, panel = "Clause", "[Invariant]" + " scope" * 500, "[Refusal] done was refused"
        wire_delivery.carry("design_clause", clauses)
        wire_delivery.carry("mg_invariant", invariant)
        wire_delivery.carry("refusal_compact", panel)
        passes = []
        for _ in range(2):
            messages = []
            wire_delivery.append_carried(messages, request_id="r1", call_purpose=None, shed=1)
            passes.append(messages)
        assert passes[0] == passes[1] == [{"role": "user", "content": f"{clauses}\n\n{panel}"}]
    finally:
        wire_delivery.reset()
        wire_delivery.reset_carry()


def test_carrier_sheds_later_scoped_block_on_utf8_size_tie():
    import kernel_wire_delivery as wire_delivery

    wire_delivery.reset()
    try:
        journal = Journal()
        delivered = []
        wire_delivery.carry("queued", "éé")
        wire_delivery.carry("scoped", "four", request_id="r1",
                            on_delivery=lambda: delivered.append("r1"))
        floor = []
        assert wire_delivery.append_carried(floor, request_id="r1", call_purpose=None, shed=1)
        assert floor == [{"role": "user", "content": "éé"}]
        # The full text in another envelope field is not solver-message delivery.
        payload = json.dumps({"messages": floor, "metadata": {"note": "four"}}).encode()
        assert wire_delivery.settle(payload, call_purpose=None, journal=journal,
                                    request_id="r1", submitted=True) == 1
        assert [(kind, fields.get("content")) for kind, fields in journal.events] == [
            ("carried_content_on_wire", None), ("queued_delivered", None),
            ("content_delivery_missed", "scoped")]
        assert delivered == []
        assert wire_delivery.carried_pending() == ()
    finally:
        wire_delivery.reset()
