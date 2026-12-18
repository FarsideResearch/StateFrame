"""Read-only menu passes reconcile the green lock once, with identical results.

The capability floor asks the green-lock authority about every floor tool in a
row, and each ask used to run ``refresh`` (coherence fingerprint + ``sync``) and
re-read the continuation allow set.  ``decision_batch`` shares those two reads
across one pass.  These tests drive sequences of lock states through every
projection and compare against a frozen copy of the pre-batch code: menus,
frozen payloads, journal rows and their order must match exactly, and only the
amount of repeated work may drop.
"""
from __future__ import annotations

import contextlib
import copy
import json
import threading
from types import SimpleNamespace

import pytest

import kernel_agent_tools
import kernel_capability_floor
import kernel_completion_owner
import kernel_done_readiness_authority as done_authority
import kernel_greenlock_menu_authority as authority
import kernel_menu_composer as composer
import kernel_post_green_menu
import kernel_tool_surface
from kernel_capability_floor import admissible_floor_names
from kernel_completion_owner import capability_floor_action_admissible


# --------------------------------------------------------------------------
# Frozen reference: the pre-batch bodies (StateFrame 0.12.36)
# --------------------------------------------------------------------------

def _reference_refresh(lock: object) -> bool:
    if authority._coherence(lock):
        from kernel_green_menu_open_obligation import reset_override_state_if_evidence_changed
        reset_override_state_if_evidence_changed(lock, runtime=lock.runtime)
    lock.sync()
    return bool(lock.terminal_engaged)


def _reference_intersect_continuation(lock, decision, *, requested_action=None,
                                      authorized_action=None):
    runtime = lock.runtime
    continuation = getattr(runtime, "continuation", None)
    if continuation is None:
        return decision
    from kernel_continuation_menu_authority import enabled as continuation_mode_enabled
    from kernel_continuation_menu_authority import per_step_allow_set
    if not continuation_mode_enabled(runtime):
        return decision
    allowed = per_step_allow_set(runtime)
    authority._continuation_projection_event(runtime, allowed)
    if authority._norm(decision.action) in authority.OBSERVATION_TOOLS:
        return decision
    if allowed is None or not decision.allowed:
        return decision
    requested = authority._norm(decision.action if requested_action is None else requested_action)
    admitted = authority._norm(authorized_action)
    if admitted and requested == admitted:
        return decision
    if requested in allowed:
        return decision
    authority._continuation_acted_event(runtime, requested, allowed)
    return authority.Decision(decision.action, False, "continuation_gate",
                              decision.witness, decision.evidence)


@contextlib.contextmanager
def _no_batch():
    yield


def _use_reference(monkeypatch) -> None:
    monkeypatch.setattr(authority, "decision_batch", _no_batch)
    monkeypatch.setattr(authority, "refresh", _reference_refresh)
    monkeypatch.setattr(authority, "_intersect_continuation", _reference_intersect_continuation)


# --------------------------------------------------------------------------
# Fixtures: a stateful lock whose sync is idempotent like GreenLock.sync
# --------------------------------------------------------------------------

def _tool(name: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": f"{name} tool",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    }}


TOOL_NAMES = (
    "read", "grep", "edit", "str_replace", "run_tests", "read_check_receipt", "done",
    "file_create", "file_delete", "file_move", "shell", "probe", "list_files", "recall",
    "where_defined", "parallel", "authored_check", "read_receipt", "custom_one",
    "dispute", "read_ticket", "predict", "find_symbol", "outline",
)


@pytest.fixture
def world(monkeypatch):
    settings = SimpleNamespace(blocked=set(), custom={"custom_one"})
    monkeypatch.setattr(composer, "_reuse_switch", lambda: lambda: False)
    monkeypatch.setattr(authority, "_history_arm", lambda _runtime: False)
    monkeypatch.setattr(authority, "_relaxed", lambda: False)
    monkeypatch.setattr(done_authority, "uncertified_host_debt_enabled", lambda: False)
    monkeypatch.setattr(kernel_post_green_menu, "capability_floor_needed",
                        lambda runtime: bool(runtime.state.floor))
    host = SimpleNamespace(names=settings.custom, custom=settings.custom,
                           offered=lambda name: name not in settings.blocked)
    monkeypatch.setattr(kernel_agent_tools, "_active", host)
    monkeypatch.setattr(kernel_tool_surface, "dispatch_admissible",
                        lambda name, *, runtime=None, signals=None: name not in settings.blocked)
    composer._menu_digest_for_bytes.cache_clear()
    yield settings
    composer._menu_digest_for_bytes.cache_clear()


def _runtime() -> SimpleNamespace:
    events: list[tuple[str, dict]] = []
    counts = {"sync": 0, "allow_set": 0}
    state = SimpleNamespace(green=False, evidence=(), allowed=None, floor=False,
                            override=None, refused=(), sync_error=None, continuation=False)

    # Like the run journals: an integer append sequence beside the rows.
    journal = SimpleNamespace(_sequence=0)

    def emit(kind, **fields):
        journal._sequence += 1
        events.append((kind, copy.deepcopy(fields)))

    journal.emit = emit
    runtime = SimpleNamespace(
        stateframe_greenlock_menu_authority_mode="on",
        stateframe_greenlock_menu_authority_continuation_mode="on",
        stateframe_done_is_submit_mode="off",
        stateframe_capability_floor_mode="on",
        journal=journal, state=state, events=events, counts=counts,
        continuation=None,
    )

    def sync():
        counts["sync"] += 1
        if state.sync_error is not None:
            raise state.sync_error
        engaged = bool(state.green)
        if engaged != lock.terminal_engaged:
            # Like GreenLock.sync: rows only on a transition, so a repeat is a no-op.
            emit("green_lock_" + ("engaged" if engaged else "released"), producer="test")
        lock.terminal_engaged = engaged
        lock._override_action_kind = state.override
        lock._refused_targets = set(state.refused)

    lock = SimpleNamespace(
        runtime=runtime, mode="terminal", terminal_engaged=False,
        _coherence_enabled=lambda: False, sync=sync, _green_revision="revision-1",
        _repair_blocks_done_refusal=lambda: None,
        _record_post_green_refusal=lambda _action: False,
        _workspace_path=lambda path: path, _emit=emit,
        _override_action_kind=None, _refused_targets=set(),
        _first_action_overridden=False, _first_action_refused=None,
    )
    lock._repair_enabled = lambda: bool(state.evidence)
    lock._repair_evidence = lambda: state.evidence
    lock._readiness_snapshot = lambda: SimpleNamespace(blockers=state.evidence, dispositions={})
    runtime.green_lock = lock
    return runtime


class _Continuation:
    """Executive double: a pure name-level allow set, with a read counter."""

    def __init__(self, runtime):
        self._runtime = runtime

    def per_step_allow_set(self):
        self._runtime.counts["allow_set"] += 1
        return frozenset(self._runtime.state.allowed or ())


def _apply(runtime, step: dict) -> None:
    for key, value in step.items():
        setattr(runtime.state, key, value)
    if runtime.state.continuation and runtime.continuation is None:
        runtime.continuation = _Continuation(runtime)
    if not runtime.state.continuation:
        runtime.continuation = None


def _names(tools) -> list[str]:
    return [tool["function"]["name"] for tool in tools]


def _turn(runtime, tools: list[dict]) -> dict:
    """Every projection a request runs, in request order; returns all observable outputs."""
    out: dict[str, object] = {}
    selected = [tool for tool in tools if tool["function"]["name"] in {"read", "edit", "done", "shell"}]
    menu = authority.project_request_menu(runtime, copy.deepcopy(selected), tools)
    out["menu"] = copy.deepcopy(menu)
    admissible = lambda name: capability_floor_action_admissible(runtime, name)  # noqa: E731
    out["floor_1"] = admissible_floor_names(tools, admissible)
    out["floor_2"] = kernel_capability_floor.apply_floor(menu, tools, admissible=admissible,
                                                         runtime=runtime)
    decisions = authority.menu_decisions(runtime.green_lock, tools)
    out["decisions"] = {name: (d.allowed, d.rule, d.witness) for name, d in decisions.items()}
    boundary = authority.project_request_menu(runtime, list(menu), tools, boundary=True)
    out["boundary"] = copy.deepcopy(boundary)
    final = list(copy.deepcopy(boundary))
    out["final_names"] = authority.finalize_wire_menu_authority(runtime, final)
    out["final_tools"] = copy.deepcopy(final)
    out["frozen"] = json.loads(json.dumps(runtime._greenlock_frozen_menu, default=list))
    out["attrs"] = {name: copy.deepcopy(getattr(runtime, name, None)) for name in (
        "completion_menu", "offered_tools", "_question_done_available",
        "_greenlock_menu_authority_upstream", "_greenlock_menu_authority_empty",
        "_greenlock_menu_authority_engaged", "_r45_continuation_acted",
        "_r45_continuation_projection_last")}
    return out


SEQUENCES = {
    "engage_flip": [
        {"green": False}, {"green": False}, {"green": True}, {"green": True}, {"green": False},
    ],
    "repair_evidence": [
        {"green": True, "evidence": ({"targets": {"paths": ["src/a.py"]}},)},
        {"green": True, "evidence": ({"targets": {"paths": ["src/b.py", "src/a.py"]}},)},
        {"green": True, "evidence": ()},
        {"green": False, "evidence": ({"targets": {"paths": ["src/c.py"]}},)},
    ],
    "continuation_sets": [
        {"continuation": True, "allowed": {"done"}},
        {"continuation": True, "allowed": {"done", "edit", "run_tests"}},
        {"continuation": True, "allowed": set(), "green": True},
        {"continuation": True, "allowed": {"read", "edit"}, "green": False},
        {"continuation": False},
    ],
    "override_and_floor": [
        {"green": True, "override": "edit"},
        {"green": True, "override": "run_tests", "floor": True},
        {"green": True, "override": None, "refused": ("src/a.py",)},
        {"green": True, "floor": False, "refused": ()},
        {"green": False, "floor": True, "continuation": True, "allowed": {"done"}},
    ],
}


def _run_sequence(runtime, steps, *, blocked_by_step=None, settings=None) -> list[dict]:
    tools = [_tool(name) for name in TOOL_NAMES]
    trace = []
    for index, step in enumerate(steps):
        if blocked_by_step is not None:
            settings.blocked.clear()
            settings.blocked.update(blocked_by_step[index % len(blocked_by_step)])
        _apply(runtime, step)
        trace.append(_turn(runtime, tools))
    return trace


@pytest.mark.parametrize("name", sorted(SEQUENCES))
def test_lock_state_sequences_match_the_frozen_reference(world, monkeypatch, name):
    blocked = [set(), {"grep"}, {"run_tests", "probe"}, set()]
    new_runtime = _runtime()
    new_trace = _run_sequence(new_runtime, SEQUENCES[name], blocked_by_step=blocked, settings=world)
    with monkeypatch.context() as patch:
        _use_reference(patch)
        ref_runtime = _runtime()
        ref_trace = _run_sequence(ref_runtime, SEQUENCES[name], blocked_by_step=blocked,
                                  settings=world)
    assert new_trace == ref_trace
    # Every journal row, in the same order, with the same fields.
    assert new_runtime.events == ref_runtime.events
    # Only repeated reconciliation is skipped, never a reconciliation of new state.
    assert 0 < new_runtime.counts["sync"] < ref_runtime.counts["sync"]
    assert new_runtime.counts["allow_set"] <= ref_runtime.counts["allow_set"]


def test_floor_pass_reconciles_once_and_reads_the_allow_set_once(world, monkeypatch):
    tools = [_tool(name) for name in TOOL_NAMES]
    runtime = _runtime()
    _apply(runtime, {"green": True, "continuation": True, "allowed": {"edit", "run_tests"}})
    admissible = lambda name: capability_floor_action_admissible(runtime, name)  # noqa: E731
    names = admissible_floor_names(tools, admissible)
    # The first reconciliation engages the lock (a journal row + lock change),
    # so it is not shared; the second is a pure repeat and serves the pass.
    assert runtime.counts == {"sync": 2, "allow_set": 1}
    assert [kind for kind, _ in runtime.events].count("green_lock_engaged") == 1
    with monkeypatch.context() as patch:
        _use_reference(patch)
        reference = _runtime()
        _apply(reference, {"green": True, "continuation": True, "allowed": {"edit", "run_tests"}})
        ref_admissible = lambda name: capability_floor_action_admissible(reference, name)  # noqa: E731
        assert admissible_floor_names(tools, ref_admissible) == names
    # The reference reconciled once per floor tool it asked the lock about
    # (read_check_receipt and floor-held done skip the green-lock admission).
    asked = len([name for name in kernel_capability_floor.CAPABILITY_NAMES
                 if name in TOOL_NAMES and name not in {"read_check_receipt", "done"}])
    assert reference.counts["sync"] == asked > 1
    assert runtime.events == reference.events


def test_a_lock_state_change_between_passes_is_never_served_from_the_memo(world):
    tools = [_tool(name) for name in TOOL_NAMES]
    runtime = _runtime()
    admissible = lambda name: capability_floor_action_admissible(runtime, name)  # noqa: E731
    _apply(runtime, {"green": True, "evidence": ({"targets": {"paths": ["src/a.py"]}},)})
    blocked = admissible_floor_names(tools, admissible)
    # Engaging reconciliation (not shared) + one pure repeat.
    assert runtime.counts["sync"] == 2
    # Observation / receipt / green flip: the next pass reconciles again and sees it.
    _apply(runtime, {"green": False, "evidence": ()})
    reopened = admissible_floor_names(tools, admissible)
    assert runtime.counts["sync"] == 4
    assert blocked != reopened
    assert {"edit", "run_tests"} <= set(reopened)
    assert not runtime.green_lock.terminal_engaged


def test_batches_are_per_pass_and_nested_work_empties_the_enclosing_batch(world):
    runtime = _runtime()
    lock = runtime.green_lock
    with authority.decision_batch():
        authority.refresh(lock)
        authority.refresh(lock)
        assert runtime.counts["sync"] == 1
        with authority.decision_batch():
            authority.refresh(lock)
            assert runtime.counts["sync"] == 2
        # The inner pass may have changed state: the outer batch forgets.
        runtime.state.green = True
        assert authority.refresh(lock) is True
        assert runtime.counts["sync"] == 3
    assert authority._DECISION_BATCH.get() is None
    authority.refresh(lock)
    authority.refresh(lock)
    assert runtime.counts["sync"] == 5


def test_memo_is_bound_to_the_lock_and_continuation_objects(world):
    first, second = _runtime(), _runtime()
    second.state.green = True
    with authority.decision_batch():
        assert authority.refresh(first.green_lock) is False
        assert authority.refresh(second.green_lock) is True
        _apply(first, {"continuation": True, "allowed": {"edit"}})
        allowed = authority._per_step_allow_set(first, first.continuation)
        assert "edit" in allowed and "done" not in allowed
        assert authority._per_step_allow_set(first, first.continuation) is allowed
        # A replaced continuation is a different executive: read it.
        first.continuation = _Continuation(first)
        first.state.allowed = {"done"}
        replaced = authority._per_step_allow_set(first, first.continuation)
        assert "done" in replaced and "edit" not in replaced
    assert first.counts == {"sync": 1, "allow_set": 2}
    assert second.counts["sync"] == 1


def test_refresh_errors_are_never_memoized(world, monkeypatch):
    tools = [_tool(name) for name in TOOL_NAMES]

    def run(runtime):
        runtime.state.sync_error = RuntimeError("binding unavailable")
        admissible = lambda name: capability_floor_action_admissible(runtime, name)  # noqa: E731
        return admissible_floor_names(tools, admissible)

    runtime = _runtime()
    names = run(runtime)
    with monkeypatch.context() as patch:
        _use_reference(patch)
        reference = _runtime()
        assert run(reference) == names
    # Each admission re-ran the failing reconciliation and recorded its own failure.
    assert runtime.counts["sync"] == reference.counts["sync"] > 1
    assert runtime.events == reference.events
    with authority.decision_batch():
        for _ in range(2):
            with pytest.raises(RuntimeError, match="binding unavailable"):
                authority.refresh(runtime.green_lock)
    assert runtime.counts["sync"] == reference.counts["sync"] + 2


def test_a_batch_in_one_thread_does_not_serve_another_thread(world):
    runtime = _runtime()
    lock = runtime.green_lock
    seen = []
    with authority.decision_batch():
        authority.refresh(lock)
        worker = threading.Thread(target=lambda: seen.append(
            (authority._DECISION_BATCH.get(), authority.refresh(lock))))
        worker.start()
        worker.join()
        authority.refresh(lock)
    assert seen == [(None, False)]
    assert runtime.counts["sync"] == 2


def test_menu_decisions_read_the_continuation_once_per_projection(world):
    tools = [_tool(name) for name in TOOL_NAMES]
    runtime = _runtime()
    _apply(runtime, {"green": False, "continuation": True, "allowed": {"edit"}})
    decisions = authority.menu_decisions(runtime.green_lock, tools)
    assert runtime.counts["allow_set"] == 1
    assert decisions["edit"].allowed and not decisions["shell"].allowed
    assert decisions["shell"].rule == "continuation_gate"
    authority.menu_decisions(runtime.green_lock, tools)
    assert runtime.counts["allow_set"] == 2


# --------------------------------------------------------------------------
# Only PURE reconciliations are shared (fix round R1)
# --------------------------------------------------------------------------

class _SequencedJournal:
    """Row list with the integer append sequence the run journals keep."""

    def __init__(self):
        self._sequence = 0
        self.rows: list[tuple[str, dict]] = []

    def emit(self, kind, **fields):
        self._sequence += 1
        self.rows.append((kind, copy.deepcopy(fields)))


class _PlainJournal:
    """A journal without an observable append sequence."""

    def __init__(self):
        self.rows: list[tuple[str, dict]] = []

    def emit(self, kind, **fields):
        self.rows.append((kind, copy.deepcopy(fields)))


class _GreenRuntime(SimpleNamespace):
    pass


def _unreadable_binding_runtime(journal, error: Exception):
    """A real terminal ``GreenLock`` whose product binding cannot be read."""
    from kernel_green_lock import GreenLock

    def binding():
        raise error

    runtime = _GreenRuntime(
        stateframe_greenlock_menu_authority_mode="on", stateframe_capability_floor_mode="on",
        stateframe_done_is_submit_mode="off", journal=journal, continuation=None,
        binding=binding, test_receipts=(), owner=None)
    runtime.green_lock = GreenLock(runtime, mode="terminal")
    return runtime


def _floor_rows(journal_type, error, tool_names):
    journal = journal_type()
    runtime = _unreadable_binding_runtime(journal, error)
    journal.rows.clear()
    tools = [_tool(name) for name in tool_names]
    admissible = lambda name: capability_floor_action_admissible(runtime, name)  # noqa: E731
    names = admissible_floor_names(tools, admissible)
    names_again = admissible_floor_names(tools, admissible)
    lock = runtime.green_lock
    state = {key: copy.deepcopy(value) for key, value in vars(lock).items() if key != "runtime"}
    return (names, names_again), journal.rows, state


@pytest.mark.parametrize("journal_type", [_SequencedJournal, _PlainJournal])
@pytest.mark.parametrize("error", [OSError("workspace unreadable"), LookupError("binding missing")],
                         ids=["oserror", "lookuperror"])
@pytest.mark.parametrize("tool_names", [TOOL_NAMES, TOOL_NAMES[:6], ("read", "edit")],
                         ids=["all", "six", "two"])
def test_unreadable_binding_journals_one_failure_row_per_admission_like_the_reference(
        world, monkeypatch, journal_type, error, tool_names):
    names, rows, state = _floor_rows(journal_type, error, tool_names)
    with monkeypatch.context() as patch:
        _use_reference(patch)
        ref_names, ref_rows, ref_state = _floor_rows(journal_type, error, tool_names)
    assert names == ref_names
    assert state == ref_state
    # Every failure row, in order: a failing read is never served from the batch.
    assert rows == ref_rows
    failures = [kind for kind, _fields in rows if kind == "host_obligation_evidence_failure"]
    if len([name for name in tool_names if name in kernel_capability_floor.CAPABILITY_NAMES]) > 2:
        assert len(failures) > 2


def test_unreadable_binding_matches_the_reference_on_the_run_journal(world, monkeypatch, tmp_path):
    from kernel_measurement import AuditJournal

    def run(parent):
        journal = AuditJournal(parent, "task", {"probe": "r1"})
        runtime = _unreadable_binding_runtime(journal, OSError("workspace unreadable"))
        start = journal._sequence
        admissible = lambda name: capability_floor_action_admissible(runtime, name)  # noqa: E731
        names = admissible_floor_names([_tool(name) for name in TOOL_NAMES], admissible)
        rows = [json.loads(line) for line in journal.path.read_text().splitlines()]
        volatile = {"run_id", "event_id", "timestamp_ns"}
        return names, journal._sequence - start, [
            {key: value for key, value in row.items() if key not in volatile}
            for row in rows if row.get("sequence", 0) > start]

    names, appended, rows = run(tmp_path / "branch")
    with monkeypatch.context() as patch:
        _use_reference(patch)
        ref_names, ref_appended, ref_rows = run(tmp_path / "reference")
    assert names == ref_names
    assert appended == ref_appended > 2
    assert rows == ref_rows


def _counting_sync(runtime, mutate):
    lock = runtime.green_lock
    original = lock.sync

    def sync():
        original()
        mutate(runtime, lock)

    lock.sync = sync


MUTATIONS = {
    # A lock counter that moves on every reconciliation (no journal row).
    "lock_counter": lambda runtime, lock: setattr(
        lock, "_host_refusal_count", getattr(lock, "_host_refusal_count", 0) + 1),
    # A lock set grown in place.
    "lock_set_in_place": lambda runtime, lock: lock.__dict__.setdefault(
        "_overridden_targets", set()).add(f"t{len(lock.__dict__['_overridden_targets'])}"),
    # A runtime field rebound on every reconciliation.
    "runtime_rebind": lambda runtime, lock: setattr(
        runtime, "_reconciled", (getattr(runtime, "_reconciled", ()) + (1,))),
    # A runtime list appended in place.
    "runtime_list_in_place": lambda runtime, lock: runtime.__dict__.setdefault(
        "_failures", []).append(1),
}


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_a_reconciliation_that_changes_state_is_never_shared(world, monkeypatch, mutation):
    tools = [_tool(name) for name in TOOL_NAMES]

    def run():
        runtime = _runtime()
        _counting_sync(runtime, MUTATIONS[mutation])
        admissible = lambda name: capability_floor_action_admissible(runtime, name)  # noqa: E731
        names = admissible_floor_names(tools, admissible)
        lock = runtime.green_lock
        return (names, runtime.counts["sync"], copy.deepcopy(getattr(lock, "_overridden_targets", None)),
                getattr(lock, "_host_refusal_count", None), getattr(runtime, "_reconciled", None),
                getattr(runtime, "_failures", None), runtime.events)

    result = run()
    with monkeypatch.context() as patch:
        _use_reference(patch)
        reference = run()
    assert result == reference
    assert reference[1] > 2


def test_a_journal_without_an_append_sequence_is_never_shared(world, monkeypatch):
    runtime = _runtime()
    runtime.journal = SimpleNamespace(emit=lambda kind, **fields: None)
    tools = [_tool(name) for name in TOOL_NAMES]
    admissible = lambda name: capability_floor_action_admissible(runtime, name)  # noqa: E731
    admissible_floor_names(tools, admissible)
    with monkeypatch.context() as patch:
        _use_reference(patch)
        reference = _runtime()
        reference.journal = SimpleNamespace(emit=lambda kind, **fields: None)
        ref_admissible = lambda name: capability_floor_action_admissible(reference, name)  # noqa: E731
        admissible_floor_names(tools, ref_admissible)
    assert runtime.counts["sync"] == reference.counts["sync"] > 2


def test_an_allow_set_read_that_journals_is_never_shared(world):
    runtime = _runtime()
    _apply(runtime, {"continuation": True, "allowed": {"edit"}})
    continuation = runtime.continuation
    original = continuation.per_step_allow_set

    def journaling_read():
        runtime.journal.emit("allow_set_read")
        return original()

    continuation.per_step_allow_set = journaling_read
    with authority.decision_batch():
        for _ in range(3):
            authority._per_step_allow_set(runtime, continuation)
    assert runtime.counts["allow_set"] == 3
    assert [kind for kind, _ in runtime.events].count("allow_set_read") == 3


def test_a_finished_batch_holds_no_results(world):
    runtime = _runtime()
    with authority.decision_batch():
        authority.refresh(runtime.green_lock)
        inner = authority._DECISION_BATCH.get()
        assert inner
    assert inner == {}
