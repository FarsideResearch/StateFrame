"""Frame-side spec obligations and bounded linked-source allocator hints."""
from __future__ import annotations

import json
import sys
import types

import kernel_work_record as work_record
import kernel_working_set_allocator as allocator


def _work_state() -> dict:
    return {
        "schema": "stateframe-work-record/1",
        "goals": [{"id": "goal", "title": "Implement task", "status": "open", "fields": {}}],
        "steps": [],
        "decisions": [],
    }


def _payload(rendered: str) -> dict:
    prefix, suffix = "[WORK RECORD]\n", "\n[/WORK RECORD]"
    assert rendered.startswith(prefix) and rendered.endswith(suffix)
    return json.loads(rendered[len(prefix):-len(suffix)])


class _Ledger:
    def __init__(self, open_items, cycles=()):
        self._open_items = open_items
        self._cycles = cycles

    def open_items(self):
        return self._open_items

    def cycles(self):
        return self._cycles


def _switch_module(monkeypatch, enabled: bool) -> None:
    module = types.ModuleType("kernel_spec_obligations")
    module.enabled = lambda environ=None: enabled
    monkeypatch.setitem(sys.modules, "kernel_spec_obligations", module)


def _slot(key, *, last_use, full, thin=1):
    return allocator.Slot(
        key=key,
        kind="product",
        priority_tier=allocator.PriorityTier.OPTIONAL,
        admission_ordinal=1,
        last_use_ordinal=last_use,
        domain=((allocator.FULL, full), (allocator.DEFERRED, thin)),
    )


def test_open_spec_orders_ready_then_blocked_and_renders_cycles_and_regressions():
    ledger_open = [
        {"id": "O4", "status": "BLOCKED", "blocking_ids": ["O3", "O5"],
         "obligation": "finish dependent work"},
        {"id": "O3", "status": "READY", "obligation": "add the regression test",
         "regression": {"test": "tests/test_O3.py::test_O3", "edit": "src/fix.py"}},
    ]

    rendered = work_record.render_open_spec(
        ledger_open, cycles=({"ids": ["O4", "O9"]},))

    assert rendered.splitlines() == [
        "NEXT:",
        work_record._SPEC_CLOSE_HINT,
        "O3 (test_O3_*): add the regression test (test_O3 red)",
        "+1 open: unspecified 1",
        "work incrementally; the ledger tracks the rest",
        "BLOCKED-BY O3,O5: O4",
        "O4 <-> O9 cycle; pick one with depend",
        "REGRESSION O3: tests/test_O3.py::test_O3 failed after edit src/fix.py",
    ]


def test_open_spec_renders_ledger_regression_projection():
    rendered = work_record.render_open_spec([{
        "id": "O3",
        "status": "READY",
        "obligation": "restore the public value",
        "regressions": [{
            "test": "tests/test_O3.py::test_O3",
            "edit": "str_replace value.py",
            "sequence": 7,
        }],
    }])

    assert "REGRESSION O3: tests/test_O3.py::test_O3 failed after edit str_replace value.py" in rendered


def test_open_spec_shrinks_as_items_close_and_is_empty_when_nothing_is_open():
    open_items = [
        {"id": "O1", "status": "READY", "obligation": "first"},
        {"id": "O2", "status": "READY", "obligation": "second"},
    ]

    before = work_record.render_open_spec(open_items)
    after = work_record.render_open_spec(open_items[1:])

    assert before == (
        f"NEXT:\n{work_record._SPEC_CLOSE_HINT}\n"
        "O1 (test_O1_*): first\nO2 (test_O2_*): second\n"
        "work incrementally; the ledger tracks the rest")
    assert after == (
        f"NEXT:\n{work_record._SPEC_CLOSE_HINT}\n"
        "O2 (test_O2_*): second\nwork incrementally; the ledger tracks the rest")
    assert work_record.render_open_spec([]) == ""
    assert work_record.render_open_spec([], cycles=("O1 <-> O2 cycle; pick one with depend",)) == ""


def test_open_spec_caps_items_and_bytes_with_counted_remainder():
    open_items = [
        {"id": f"O{index}", "status": "READY", "obligation": f"requirement {index}"}
        for index in range(1, 9)
    ]

    rendered = work_record.render_open_spec(open_items, cap_items=3, cap_bytes=160)

    assert rendered.splitlines() == [
        "NEXT:",
        work_record._SPEC_CLOSE_HINT,
        "+8 open: unspecified 8",
        "work incrementally; the ledger tracks the rest",
    ]
    assert len(rendered.encode("utf-8")) <= 160

    byte_capped = work_record.render_open_spec(
        [{"id": f"O{index}", "status": "READY", "obligation": "界" * 400}
         for index in range(1, 9)],
        cap_items=8, cap_bytes=240)
    omitted_line = byte_capped.splitlines()[-1]
    assert omitted_line == "work incrementally; the ledger tracks the rest"
    assert "+8 open: unspecified 8" in byte_capped
    assert len(byte_capped.encode("utf-8")) <= 240


def test_work_record_hook_places_ledger_state_in_existing_notice_when_enabled(monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
    _switch_module(monkeypatch, True)
    ledger = _Ledger([{"id": "O1", "status": "READY", "obligation": "ship the frame"}],
                    cycles=())

    payload = _payload(work_record.render_work_record(_work_state(), spec_ledger=ledger))

    assert payload["notice"] == (
        f"NEXT:\n{work_record._SPEC_CLOSE_HINT}\n"
        "O1 (test_O1_*): ship the frame\nwork incrementally; the ledger tracks the rest")


def test_work_record_hook_keeps_link_omission_note_inside_existing_notice(monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
    _switch_module(monkeypatch, True)
    hidden = ("src/b.py", "src/c.py")
    ledger = _Ledger([{"id": "O1", "status": "READY", "obligation": "finish"}])

    payload = _payload(work_record.render_work_record(
        _work_state(), spec_ledger=ledger, linked_files_not_shown=hidden))

    assert payload["notice"] == (
        f"NEXT:\n{work_record._SPEC_CLOSE_HINT}\n"
        "O1 (test_O1_*): finish\nwork incrementally; the ledger tracks the rest\n"
        "2 linked files not shown: src/b.py, src/c.py")


def test_open_spec_batches_same_clause_ready_items_and_advances_clause():
    items = [
        {"id": f"O{number}", "clause": clause, "kind": "behavior", "status": "READY",
         "obligation": f"requirement {number}"}
        for number, clause in enumerate(("1", "1", "1", "2"), start=1)
    ]

    first = work_record.render_open_spec(items, current_clause="1")
    second = work_record.render_open_spec(items[2:], current_clause="1")

    assert first.splitlines()[1:4] == [
        work_record._SPEC_CLOSE_HINT,
        "O1 [clause 1, behavior] (test_O1_*): requirement 1",
        "O2 [clause 1, behavior] (test_O2_*): requirement 2",
    ]
    assert "+1 open: behavior 1" in first
    assert second.splitlines()[2] == "O3 [clause 1, behavior] (test_O3_*): requirement 3"


def test_open_spec_never_shows_more_than_eight_full_requirements():
    items = [
        {"id": f"O{number}", "clause": "1", "kind": "atomicity", "status": "READY",
         "obligation": f"requirement {number}"}
        for number in range(1, 76)
    ]

    rendered = work_record.render_open_spec(items)
    lines = rendered.splitlines()

    assert sum(line.startswith("O") and ": requirement" in line for line in lines) == 8
    assert lines[0] == "NEXT:"
    assert lines[1] == work_record._SPEC_CLOSE_HINT
    assert lines[10] == "+67 open: atomicity 67"
    assert lines[11] == "work incrementally; the ledger tracks the rest"


def test_work_record_frame_is_byte_identical_when_spec_switch_is_off(monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
    _switch_module(monkeypatch, False)
    state = _work_state()
    baseline = work_record.render_work_record(state)
    ledger = _Ledger([{"id": "O1", "status": "READY", "obligation": "must not render"}])

    with_ledger = work_record.render_work_record(
        state, spec_ledger=ledger, linked_files_not_shown=("src/a.py",))

    assert with_ledger == baseline


def test_linked_source_survives_a_squeeze_that_evicts_it_unlinked():
    linked = _slot("src/linked.py", last_use=1, full=5)
    recent = _slot("src/recent.py", last_use=99, full=10)

    unlinked = allocator.solve((linked, recent), fixed_bytes=0, cap=12)
    prioritized = allocator.solve((linked, recent), fixed_bytes=0, cap=12,
                                  linked_keep_first=("src/linked.py",))

    assert unlinked.modes["src/recent.py"] is allocator.FULL
    assert unlinked.modes["src/linked.py"] is allocator.DEFERRED
    assert prioritized.modes["src/linked.py"] is allocator.FULL
    assert prioritized.modes["src/recent.py"] is allocator.DEFERRED


def test_linked_priority_is_capped_at_half_source_budget_and_names_hidden_paths():
    slots = (_slot("src/ready.py", last_use=1, full=5),
             _slot("src/recent.py", last_use=2, full=5))

    selected, hidden = allocator.cap_linked_keep_first(
        slots, ("src/ready.py", "src/recent.py"), source_budget_bytes=10)

    assert allocator.LINKED_KEEP_FIRST_MAX_SOURCE_BUDGET_FRACTION == 0.5
    assert selected == ("src/ready.py",)
    assert hidden == ("src/recent.py",)
    assert allocator.linked_files_not_shown_note(hidden) == (
        "1 linked files not shown: src/recent.py")
    assert allocator.solve(slots, fixed_bytes=0, cap=10,
                           linked_keep_first=("src/ready.py", "src/recent.py")).order[0] == (
        "src/ready.py")


def test_allocator_empty_link_input_preserves_existing_order_and_result():
    slots = (_slot("src/older.py", last_use=1, full=5),
             _slot("src/newer.py", last_use=2, full=5))

    baseline = allocator.solve(slots, fixed_bytes=0, cap=6)
    explicit_off = allocator.solve(slots, fixed_bytes=0, cap=6, linked_keep_first=())

    assert explicit_off == baseline
    assert allocator.priority_groups(slots) == allocator.priority_groups(
        slots, linked_keep_first=())
