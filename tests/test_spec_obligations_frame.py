"""Bounded linked-source allocator hints."""
from __future__ import annotations

import kernel_working_set_allocator as allocator


def _slot(key, *, last_use, full, thin=1):
    return allocator.Slot(
        key=key,
        kind="product",
        priority_tier=allocator.PriorityTier.OPTIONAL,
        admission_ordinal=1,
        last_use_ordinal=last_use,
        domain=((allocator.FULL, full), (allocator.DEFERRED, thin)),
    )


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
