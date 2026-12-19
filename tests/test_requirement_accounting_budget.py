"""The requirement block is the lowest-priority content: it gives way before anything else."""
from __future__ import annotations

from types import SimpleNamespace

import kernel_requirement_accounting as accounting
import kernel_requirement_budget as budget
import pytest
from kernel_spec_obligations import SpecObligation, SpecObligationState, spec_record


@pytest.fixture(autouse=True)
def _requirement_accounting_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # The list ships on in the profiles and is off in the engine (STATEFRAME_REQUIREMENT_ACCOUNTING).
    monkeypatch.setenv(accounting.SWITCH, "on")

SENTENCES = [f"Rule number {index} holds for every widget." for index in range(24)]
TASK = " ".join(SENTENCES)


def _runtime() -> SimpleNamespace:
    rows = tuple(SpecObligation(f"O{index + 1}", "intro", "Paraphrase.", "Check.",
                                source={"quote": sentence, "clause": "intro"})
                 for index, sentence in enumerate(SENTENCES))
    state = SpecObligationState(TASK, spec_record(TASK)["sha256"], rows, True)
    return SimpleNamespace(_spec_obligation_extraction_state={"spec_obligations": state},
                           owner=SimpleNamespace(_receipts=[]))


class _CarriedPressure(Exception):
    pass


class _CapacityStop(Exception):
    pass


# --- what counts as a capacity response ------------------------------------------

@pytest.mark.parametrize("kind", sorted(budget.PRESSURE_EVENTS))
def test_every_capacity_event_is_pressure(kind: str) -> None:
    assert budget.pressure_reason(kind, {}) == kind


@pytest.mark.parametrize(("kind", "fields", "pressure"), [
    ("working_set_prepared", {"fits_without_degrade": True}, False),
    ("working_set_prepared", {"fits_without_degrade": False}, True),
    ("working_set_prepared", {"fits_without_degrade": True, "recovery_rank": 1}, True),
    ("working_set_capacity", {"rejected_limits": []}, False),
    ("working_set_capacity", {"rejected_limits": ["prompt_tokens"]}, True),
    ("working_set_submission", {"compact_tool_prose": True}, True),
    ("working_set_submission", {"compact_tool_prose": False}, False),
    ("final_wire_rebudgeted", {"phase": "complete_envelope_fit"}, False),
    ("qualified_request_sealed", {}, False),
])
def test_field_level_pressure(kind: str, fields: dict[str, object], pressure: bool) -> None:
    assert (budget.pressure_reason(kind, fields) is not None) is pressure


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []
        self.manifest = "m"

    def emit(self, kind: str, **fields: object) -> str:
        self.events.append((kind, fields))
        return kind


def test_watch_passes_ordinary_events_and_stops_at_pressure_unwritten() -> None:
    journal = _Journal()
    watch = budget.PressureJournal(journal)
    assert watch.emit("final_wire_rebudgeted", phase="x") == "final_wire_rebudgeted"
    with pytest.raises(budget.AccountingPressure) as raised:
        watch.emit("final_cache_layout_failed_open", reason="closure_proof_failed")
    assert raised.value.reason == "final_cache_layout_failed_open"
    assert watch.tripped == "final_cache_layout_failed_open"
    assert [kind for kind, _ in journal.events] == ["final_wire_rebudgeted"]


def test_watch_forwards_journal_state() -> None:
    journal = _Journal()
    watch = budget.PressureJournal(journal)
    assert watch.manifest == "m"
    watch._empty_turn_recovery_pending = [1]
    assert journal._empty_turn_recovery_pending == [1]
    del watch._empty_turn_recovery_pending
    assert not hasattr(journal, "_empty_turn_recovery_pending")


class _PicklableJournal:
    def __init__(self) -> None:
        self.events: list[str] = []

    def emit(self, kind: str, **fields: object) -> str:
        self.events.append(kind)
        return kind


def test_a_kept_watch_survives_a_checkpoint_disarmed_around_the_same_journal() -> None:
    import copy
    import pickle

    journal = _PicklableJournal()
    holder = {"journal": journal, "watch": budget.PressureJournal(journal)}
    restored = pickle.loads(pickle.dumps(holder))
    assert restored["watch"]._journal is restored["journal"]
    assert restored["watch"].armed is False
    restored["watch"].emit("final_cache_layout_failed_open")
    assert restored["journal"].events == ["final_cache_layout_failed_open"]
    copied = copy.deepcopy(holder)
    assert copied["watch"]._journal is copied["journal"]


def test_protocol_lookups_on_an_unfinished_watch_never_recurse() -> None:
    bare = budget.PressureJournal.__new__(budget.PressureJournal)
    with pytest.raises(AttributeError):
        bare.__setstate__  # noqa: B018
    with pytest.raises(AttributeError):
        bare._journal  # noqa: B018


def test_a_disarmed_watch_only_forwards() -> None:
    journal = _Journal()
    watch = budget.PressureJournal(journal)
    watch.disarm()
    assert watch.emit("working_set_omission") == "working_set_omission"
    assert watch.tripped is None
    assert [kind for kind, _ in journal.events] == ["working_set_omission"]


# --- choosing the next form ---------------------------------------------------

def test_next_form_without_an_estimate_is_the_next_smaller() -> None:
    current = accounting.plan(_runtime())
    assert budget.next_index(current, 0, None) == 1
    assert budget.next_index(current, len(current.rungs) - 1, None) == len(current.rungs) - 1


def test_next_form_with_an_estimate_is_the_largest_that_fits() -> None:
    current = accounting.plan(_runtime())
    sizes = [len(current.render(rung) or "") for rung in current.rungs]
    over = sizes[0] - sizes[2] + 1
    assert budget.next_index(current, 0, budget.AccountingPressure("e", excess_chars=over)) == 3
    assert budget.next_index(current, 0, budget.AccountingPressure("e", excess_chars=1)) == 1
    huge = budget.AccountingPressure("e", excess_chars=sizes[0] * 2)
    assert budget.next_index(current, 0, huge) == len(current.rungs) - 1


# --- the build loop at frame sizes around the ceiling --------------------------

CEILING = 40_000


def _frame_build(runtime: object, base_size: int, calls: list[tuple[str | None, int]]):
    """A build whose only capacity rule is the ceiling; without a block it is the base build."""

    def build(shed: int) -> str:
        block = budget.block_for(runtime, "r1")
        calls.append((block, shed))
        size = base_size + len(block or "")
        if size <= CEILING:
            return f"sent:{len(block or '')}"
        if block:
            raise budget.AccountingPressure("frame_ceiling_estimate", excess_chars=size - CEILING)
        raise _CapacityStop("base request over the ceiling")

    return build


def _run(runtime: object, base_size: int) -> tuple[str, list[tuple[str | None, int]]]:
    calls: list[tuple[str | None, int]] = []
    result = budget.build_with_block(runtime, "r1", _frame_build(runtime, base_size, calls),
                                     carried_pressure=_CarriedPressure,
                                     capacity_errors=(_CapacityStop,))
    return result, calls


def _sizes() -> list[int]:
    current = accounting.plan(_runtime())
    return [len(current.render(rung) or "") for rung in current.rungs]


@pytest.mark.parametrize("rung", [0, 1, 2, 3, 4])
def test_each_frame_size_gets_the_largest_form_that_fits(rung: int) -> None:
    sizes = _sizes()
    base = CEILING - sizes[rung]
    runtime = _runtime()
    result, calls = _run(runtime, base)
    assert result == f"sent:{sizes[rung]}"
    assert len(calls[-1][0] or "") == sizes[rung]
    assert all(shed == 0 for _block, shed in calls)
    # One byte more and this form no longer fits: the next smaller one is sent.
    if rung + 1 < len(sizes):
        result, _calls = _run(_runtime(), base + 1)
        assert result == f"sent:{sizes[rung + 1]}"
    else:
        with pytest.raises(_CapacityStop):
            _run(_runtime(), base + 1)


def test_over_the_ceiling_without_a_block_the_base_outcome_stands() -> None:
    runtime = _runtime()
    with pytest.raises(_CapacityStop):
        _run(runtime, CEILING + 1)
    assert budget.selected(runtime, "r1") == accounting.NONE_RUNG


def test_estimated_excess_skips_forms_that_cannot_fit() -> None:
    sizes = _sizes()
    _result, calls = _run(_runtime(), CEILING - sizes[3])
    assert [len(block or "") for block, _ in calls] == [sizes[0], sizes[3]]


def test_carried_blocks_shed_only_after_the_requirement_block_is_gone() -> None:
    runtime = _runtime()
    calls: list[tuple[str | None, int]] = []

    def build(shed: int) -> str:
        block = budget.block_for(runtime, "r1")
        calls.append((block, shed))
        if shed < 2:
            raise _CarriedPressure
        return "sent"

    assert budget.build_with_block(runtime, "r1", build, carried_pressure=_CarriedPressure,
                                   capacity_errors=(_CapacityStop,)) == "sent"
    first_without = next(index for index, (block, _) in enumerate(calls) if block is None)
    assert all(block is not None and shed == 0 for block, shed in calls[:first_without])
    assert [shed for _block, shed in calls[first_without:]] == [0, 1, 2]


def test_a_capacity_stop_with_a_block_retries_smaller_first() -> None:
    runtime = _runtime()
    seen: list[str | None] = []

    def build(_shed: int) -> str:
        block = budget.block_for(runtime, "r1")
        seen.append(block)
        raise _CapacityStop

    with pytest.raises(_CapacityStop):
        budget.build_with_block(runtime, "r1", build, carried_pressure=_CarriedPressure,
                                capacity_errors=(_CapacityStop,))
    assert len(seen) == len(accounting.plan(runtime).rungs)
    assert seen[-1] is None


def test_without_a_block_the_loop_is_the_plain_build() -> None:
    runtime = SimpleNamespace()
    calls: list[int] = []

    def build(shed: int) -> str:
        calls.append(shed)
        assert budget.block_for(runtime, "r1") is None
        return "sent"

    assert budget.build_with_block(runtime, "r1", build, carried_pressure=_CarriedPressure,
                                   capacity_errors=(_CapacityStop,)) == "sent"
    assert calls == [0]


def test_pressure_without_a_block_is_a_bug_not_a_silent_retry() -> None:
    def build(_shed: int) -> str:
        raise budget.AccountingPressure("impossible")

    with pytest.raises(RuntimeError):
        budget.build_with_block(SimpleNamespace(), "r1", build, carried_pressure=_CarriedPressure,
                                capacity_errors=(_CapacityStop,))


def test_the_chosen_form_is_kept_for_later_captures_of_the_same_request() -> None:
    sizes = _sizes()
    runtime = _runtime()
    _run(runtime, CEILING - sizes[2])
    assert len(budget.block_for(runtime, "r1") or "") == sizes[2]
    assert len(budget.block_for(runtime, "r2") or "") == sizes[0]
