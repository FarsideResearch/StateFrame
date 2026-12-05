"""D11 JIT clauses: engine wiring (switch reaches engine, needs the design note, fires once, fail-open)."""
from __future__ import annotations

import json
import pathlib
import types
from hashlib import sha256
from types import SimpleNamespace

import kernel_jit_clauses as jit

from stateframe.engine.probes import react_repair

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTE = "Clause 1: the Dispatcher retries.\n\nUnrelated paragraph about billing."
ISSUE = "1. Retries happen in the Dispatcher.\n2. Billing."


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))


def _measurement(note=NOTE):
    return SimpleNamespace(journal=Journal(), design_note=note)


def _repo(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/dispatcher.py").write_text("class Dispatcher:\n    pass\n")
    return tmp_path


def test_off_returns_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(jit.SWITCH, raising=False)
    assert react_repair._jit_clause_tail(_measurement(), {"msg": ISSUE}, "", _repo(tmp_path), "edit",
                                         "pkg/dispatcher.py", "class Dispatcher: ...") == ""


def test_on_without_design_note_returns_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(jit.SWITCH, "on")
    assert react_repair._jit_clause_tail(_measurement(None), {"msg": ISSUE}, "", _repo(tmp_path), "edit",
                                         "pkg/dispatcher.py", "") == ""


def _queued(measurement):
    state = getattr(measurement, jit.WIRE_STATE, None)
    return "\n\n".join(state["pending"]) if state else ""


def test_on_queues_matched_clauses_for_the_wire_once(tmp_path, monkeypatch):
    """After-write blocks ride the next solver request (kernel_final_wire_allocation), not the
    edit reply: the frame folds that reply away behind the host's auto_verify exchange."""
    import kernel_wire_delivery as wire_delivery
    wire_delivery.reset()
    monkeypatch.setenv(jit.SWITCH, "on")
    measurement = _measurement()
    root = _repo(tmp_path)
    reply = react_repair._jit_clause_tail(measurement, {"msg": ISSUE}, "", root, "edit", "pkg/dispatcher.py",
                                          "class Dispatcher:\n    def retry(self): ...")
    assert reply == ""
    first = _queued(measurement)
    assert first.startswith("[CLAUSES FOR pkg/dispatcher.py]")
    assert "Clause 1: the Dispatcher retries." in first and "billing" not in first
    assert "fix anything missing before you run the tests" in first
    assert react_repair._jit_clause_tail(measurement, {"msg": ISSUE}, "", root, "edit",
                                         "pkg/dispatcher.py", "") == ""
    assert [k for k, _ in measurement.journal.events] == ["jit_clauses_computed"]
    assert [e.name for e in wire_delivery.pending()] == ["jit_clauses"]
    wire_delivery.reset()


def test_absolute_path_inside_root_is_relativised(tmp_path, monkeypatch):
    monkeypatch.setenv(jit.SWITCH, "on")
    root = _repo(tmp_path)
    measurement = _measurement()
    react_repair._jit_clause_tail(measurement, {"msg": ISSUE}, "", root, "file_create",
                                  str(root / "pkg/dispatcher.py"), "class Dispatcher: pass")
    assert "[CLAUSES FOR pkg/dispatcher.py]" in _queued(measurement)


def test_carrier_is_solver_only_and_stable_per_request():
    import kernel_wire_delivery as wire_delivery
    wire_delivery.reset(); wire_delivery.reset_carry()
    jit.queue_on_wire(types.SimpleNamespace(), "[CLAUSES FOR a.py] x")
    wire_delivery.carry("jit_clearing_lines", "Clearing line y")
    side = []
    assert wire_delivery.append_carried(side, request_id="r0", call_purpose="design_call") is False and side == []
    first, again, replacement = [], [], []
    assert wire_delivery.append_carried(first, request_id="r1", call_purpose="ORDINARY")
    assert wire_delivery.carried_pending() == (
        ("jit_clauses", "[CLAUSES FOR a.py] x"), ("jit_clearing_lines", "Clearing line y"))
    assert wire_delivery.append_carried(again, request_id="r1", call_purpose=None)   # re-preparation
    assert first == again == [{"role": "user", "content": "[CLAUSES FOR a.py] x\n\nClearing line y"}]
    assert wire_delivery.append_carried(replacement, request_id="r2", call_purpose="ORDINARY")
    assert replacement == first
    assert sorted(e.name for e in wire_delivery.pending()) == ["jit_clauses", "jit_clearing_lines"]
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
        wire_delivery.carry("jit_clauses", clauses)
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
    wire_delivery.expect("jit_clauses", "[CLAUSES FOR a.py] \u201cq\u201d", content_bytes=10)
    assert wire_delivery.settle(b"{}", call_purpose="design_call", journal=journal, request_id="s") == 0
    assert journal.events == []                                             # side calls never count
    wire_delivery.settle(b"{}", call_purpose="ORDINARY", journal=journal, request_id="r1")
    assert journal.events[-1][0] == "content_delivery_missed"
    body = json.dumps({"messages": [{"role": "user", "content": "[CLAUSES FOR a.py] \u201cq\u201d"}]}).encode()
    assert wire_delivery.settle(body, call_purpose=None, journal=journal, request_id="r2") == 1
    assert journal.events[-1][0] == "jit_clauses_delivered" and not wire_delivery.pending()
    wire_delivery.expect("jit_clauses", "[CLAUSES FOR b.py]", content_bytes=5)
    for request in ("r3", "r4"):
        wire_delivery.settle(b"{}", call_purpose="ORDINARY", journal=journal, request_id=request)
    assert journal.events[-1][0] == "content_delivery_lost" and not wire_delivery.pending()


def test_failure_fails_open(tmp_path, monkeypatch):
    monkeypatch.setenv(jit.SWITCH, "on")

    class Boom:
        def block(self, **kwargs):
            raise RuntimeError("x")

    measurement = _measurement()
    measurement.jit_clause_state = Boom()
    assert react_repair._jit_clause_tail(measurement, {"msg": ISSUE}, "", _repo(tmp_path), "edit",
                                         "pkg/dispatcher.py", "") == ""
    assert measurement.journal.events == [("jit_clauses_failed", {"error_type": "RuntimeError"})]


def test_switch_reaches_engine():
    source = (ROOT / "src/stateframe/engine/probes/react_repair.py").read_text()
    assert source.count("+= _jit_clause_tail(measurement, d, brief, root,") == 2  # edit + file_create
    assert "measurement.design_note = _run_design_call(" in source
    registry = (ROOT / "src/stateframe/engine/switch-registry.json").read_text()
    assert jit.SWITCH in registry and jit.BUDGET_ENV in registry


def test_before_timing_holds_first_write_exactly_once(tmp_path, monkeypatch):
    monkeypatch.setenv(jit.SWITCH, "on")
    monkeypatch.setenv(jit.TIMING_ENV, "before")
    measurement = _measurement()
    root = _repo(tmp_path)
    args = ("edit", "pkg/dispatcher.py", "class Dispatcher:\n    pass\n")
    held = react_repair._jit_clause_tail(measurement, {"msg": ISSUE}, "", root, *args, hold=True)
    assert held.startswith(jit.HOLD_TEXT + "\n\n[CLAUSES FOR pkg/dispatcher.py]")
    assert "Clause 1: the Dispatcher retries." in held
    # The rewrite applies: no second hold, and no post-hoc tail in before timing.
    assert react_repair._jit_clause_tail(measurement, {"msg": ISSUE}, "", root, *args, hold=True) == ""
    assert react_repair._jit_clause_tail(measurement, {"msg": ISSUE}, "", root, *args) == ""
    assert [k for k, _ in measurement.journal.events] == ["jit_clauses_held"]


def test_before_timing_module_without_clauses_applies_normally(tmp_path, monkeypatch):
    monkeypatch.setenv(jit.SWITCH, "on")
    monkeypatch.setenv(jit.TIMING_ENV, "before")
    root = _repo(tmp_path)
    (root / "pkg/ledger.py").write_text("X = 1\n")
    assert react_repair._jit_clause_tail(_measurement(), {"msg": ISSUE}, "", root, "file_create",
                                         "pkg/ledger.py", "X = 1\n", hold=True) == ""


def test_after_timing_never_holds(tmp_path, monkeypatch):
    monkeypatch.setenv(jit.SWITCH, "on")
    monkeypatch.delenv(jit.TIMING_ENV, raising=False)
    assert react_repair._jit_clause_tail(_measurement(), {"msg": ISSUE}, "", _repo(tmp_path), "edit",
                                         "pkg/dispatcher.py", "class Dispatcher: ...", hold=True) == ""


def test_hold_is_wired_before_dispatch():
    source = (ROOT / "src/stateframe/engine/probes/react_repair.py").read_text()
    hold_at = source.index("_jit_hold = _jit_clause_tail(")
    assert hold_at < source.index('elif _name == "file_create":') < source.index('elif _name == "str_replace":')
    assert "msgs.append(_tool_reply_for_call(msgs, tool_call_id, _jit_hold))" in source
    registry = (ROOT / "src/stateframe/engine/switch-registry.json").read_text()
    assert jit.TIMING_ENV in registry


def test_carrier_sheds_an_oversized_block_before_a_small_later_panel():
    """A refusal panel queued after an oversized block must not be shed for it."""
    import kernel_wire_delivery as wire_delivery

    wire_delivery.reset()
    wire_delivery.reset_carry()
    try:
        clauses, invariant, panel = "Clause", "[Invariant]" + " scope" * 500, "[Refusal] done was refused"
        wire_delivery.carry("jit_clauses", clauses)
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
