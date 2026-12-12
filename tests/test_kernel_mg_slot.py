"""Exercise micrograph allocation and delivery with the real final-wire carrier."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

import kernel_mg_slot as slot
import kernel_wire_delivery as wire


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, event: str, **detail: object) -> None:
        self.events.append((event, detail))


class _Measurement:
    def __init__(self) -> None:
        self.journal = _Journal()


@pytest.fixture(autouse=True)
def _isolated_carrier(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(slot.BUDGET_ENV, raising=False)
    wire.reset()
    wire.reset_carry()
    yield
    wire.reset()
    wire.reset_carry()


def _offer(measurement: _Measurement, name: str, node: str, *, body: str = "pass", priority: int = 3,
           node_hash: str = "v1", header: str | None = None) -> str:
    marker = header or f"[{name} {node}]"
    block = f"{marker}\n{body}"
    slot.offer(name, block, marker, priority, node, node_hash, measurement)
    return block


def _prepare(measurement: _Measurement, request_id: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    wire.append_carried(messages, request_id=request_id, call_purpose="ORDINARY", journal=measurement.journal)
    return messages


def _dispatch(measurement: _Measurement, request_id: str) -> str:
    messages = _prepare(measurement, request_id)
    wire.settle(json.dumps({"messages": messages}).encode(), request_id=request_id, call_purpose="ORDINARY",
                journal=measurement.journal)
    return messages[-1]["content"] if messages else ""


def _drops(measurement: _Measurement) -> list[tuple[object, object]]:
    return [(row["name"], row["reason"]) for event, row in measurement.journal.events if event == "mg_slot_dropped"]


def test_red_fits_before_earlier_offers_and_same_priority_uses_node_order() -> None:
    measurement = _Measurement()
    edit = _offer(measurement, "edit", "src/z.py")
    runnable = _offer(measurement, "runnable", "src/a.py")
    red = _offer(measurement, "red", "src/m.py", priority=2)

    slot.queue_on_wire(measurement, request_id="r1")

    assert _dispatch(measurement, "r1") == "\n\n".join((red, runnable, edit))
    assert [row["name"] for event, row in measurement.journal.events if event == "mg_slot_fitted"] == [
        "red", "runnable", "edit",
    ]


def test_deduplication_prefers_priority_and_is_per_run() -> None:
    measurement = _Measurement()
    node = "src/core.py"
    _offer(measurement, "edit", node)
    red = _offer(measurement, "red", node, priority=2)
    other = _offer(measurement, "edit", "src/other.py")
    slot.queue_on_wire(measurement, request_id="r1")
    assert _dispatch(measurement, "r1") == f"{red}\n\n{other}"

    _offer(measurement, "runnable", node, body="same version from another edge")
    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == ""
    assert _drops(measurement) == [("edit", "duplicate"), ("runnable", "duplicate")]

    other_run = _Measurement()
    _offer(other_run, "red", node, priority=2)
    slot.queue_on_wire(other_run, request_id="r3")
    assert _dispatch(other_run, "r3") == red


def test_changed_hash_reoffers_and_returning_hash_is_still_deduplicated() -> None:
    measurement = _Measurement()
    first = _offer(measurement, "edit", "src/core.py", body="return 1")
    slot.queue_on_wire(measurement, request_id="r1")
    assert _dispatch(measurement, "r1") == first

    second = _offer(measurement, "edit", "src/core.py", body="return 2", node_hash="v2")
    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == second

    _offer(measurement, "edit", "src/core.py", body="return 1")
    slot.queue_on_wire(measurement, request_id="r3")
    assert _dispatch(measurement, "r3") == ""
    assert _drops(measurement) == [("edit", "duplicate")]


def test_budget_charges_utf8_and_separator_and_defers_whole_items(monkeypatch: pytest.MonkeyPatch) -> None:
    measurement = _Measurement()
    oversized = _offer(measurement, "red", "src/big.py", body="é" * 100, priority=2)
    red = _offer(measurement, "red", "src/core.py", body="é", priority=2)
    edit = _offer(measurement, "edit", "src/core.py", body="return 0", node_hash="v2")
    combined = f"{red}\n\n{edit}"
    monkeypatch.setenv(slot.BUDGET_ENV, str(len(combined.encode()) - 1))
    slot.queue_on_wire(measurement, request_id="r1")

    assert _dispatch(measurement, "r1") == red
    assert not _drops(measurement)
    assert [(row["name"], row["reason"]) for event, row in measurement.journal.events
            if event == "mg_slot_deferred"] == [("red", "budget"), ("edit", "budget")]

    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == edit

    monkeypatch.setenv(slot.BUDGET_ENV, str(len(oversized.encode())))
    slot.queue_on_wire(measurement, request_id="r3")
    assert _dispatch(measurement, "r3") == oversized
    slot.queue_on_wire(measurement, request_id="r4")
    assert _dispatch(measurement, "r4") == ""


def test_repeated_deferred_receipt_keeps_one_pending_offer(monkeypatch: pytest.MonkeyPatch) -> None:
    measurement = _Measurement()
    monkeypatch.setenv(slot.BUDGET_ENV, "40")

    for repeat in range(100):
        red = _offer(measurement, "red", "src/core.py", body="failing test receipt" * 10, priority=2)
        request_id = f"r{repeat}"
        slot.queue_on_wire(measurement, request_id=request_id)
        assert _dispatch(measurement, request_id) == ""

    assert len(measurement._mg_slot_state.pending) == 1
    assert not _drops(measurement)
    monkeypatch.setenv(slot.BUDGET_ENV, str(len(red.encode())))
    slot.queue_on_wire(measurement, request_id="fits")
    assert _dispatch(measurement, "fits") == red
    assert not measurement._mg_slot_state.pending


@pytest.mark.parametrize("value", [None, "", "oops", "0", "-20"])
def test_budget_defaults_for_missing_or_invalid_values(value: str | None) -> None:
    source = {} if value is None else {slot.BUDGET_ENV: value}
    assert slot.budget(source) == 1200
    assert slot.budget({slot.BUDGET_ENV: " 20 "}) == 20


def test_one_handoff_survives_repreparation_and_skips_side_calls() -> None:
    measurement = _Measurement()
    red = _offer(measurement, "red", "src/café.py", priority=2)
    edit = _offer(measurement, "edit", "src/core.py")
    slot.queue_on_wire(measurement, request_id="side", call_purpose="DECIDE2")
    assert wire.carried_pending() == ()

    slot.queue_on_wire(measurement, request_id="r1", call_purpose="TERMINAL_SUBMIT")
    combined = f"{red}\n\n{edit}"
    assert wire.carried_pending("r1") == (("mg_slot", combined),)
    (expectation,) = wire.pending()
    assert expectation.marker == "[red src/café.py]".encode()
    assert expectation.content_bytes == len(combined.encode())
    assert _dispatch(measurement, "r1") == combined

    next_edit = _offer(measurement, "edit", "src/next.py")
    slot.queue_on_wire(measurement, request_id="r1")
    assert wire.carried_pending() == ()
    assert _dispatch(measurement, "r1") == combined
    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == next_edit
    assert [row["request_id"] for event, row in measurement.journal.events if event == "mg_slot_delivered"] == [
        "r1", "r2",
    ]


def test_recovery_pass_commits_only_at_submission() -> None:
    measurement = _Measurement()
    jit = "[CLAUSES FOR src/core.py]\nKeep the result stable."
    wire.carry("clause_block", jit)
    edit = _offer(measurement, "edit", "src/core.py", body="return 'café'")
    slot.queue_on_wire(measurement, request_id="recovering")
    first = json.dumps(_prepare(measurement, "recovering")).encode()
    slot.queue_on_wire(measurement, request_id="recovering")
    second = json.dumps(_prepare(measurement, "recovering")).encode()
    assert second == first == json.dumps([{"role": "user", "content": f"{jit}\n\n{edit}"}]).encode()

    def settle(payload: bytes, submitted: bool) -> int:
        return wire.settle(payload, request_id="recovering", call_purpose="ORDINARY",
                           journal=measurement.journal, submitted=submitted)

    assert settle(first, submitted=False) == 0
    assert wire.carried_pending() == (("clause_block", jit),)
    assert not [event for event, _ in measurement.journal.events if event.endswith("_delivered")]
    state = measurement._mg_slot_state
    assert not state.attached
    assert len(state.pending) == 1
    assert settle(second, submitted=True) == 2
    assert settle(second, submitted=True) == 0
    assert state.attached == {("src/core.py", "v1")}
    assert not state.pending
    assert sum(event == "mg_slot_delivered" for event, _ in measurement.journal.events) == 1


@pytest.mark.parametrize("render_first", [False, True])
def test_unsent_request_leaves_offers_pending(render_first: bool) -> None:
    measurement = _Measurement()
    edit = _offer(measurement, "edit", "src/core.py")
    slot.queue_on_wire(measurement, request_id="abandoned")
    if render_first:
        assert _prepare(measurement, "abandoned")[0]["content"] == edit
    assert not measurement._mg_slot_state.attached

    slot.queue_on_wire(measurement, request_id="next")
    assert _dispatch(measurement, "next") == edit
    assert [row["request_id"] for event, row in measurement.journal.events if event == "mg_slot_delivered"] == [
        "next",
    ]


def test_header_without_full_block_does_not_commit() -> None:
    measurement = _Measurement()
    red = _offer(measurement, "red", "src/core.py", priority=2)
    edit = _offer(measurement, "edit", "src/other.py")
    slot.queue_on_wire(measurement, request_id="r1")
    _prepare(measurement, "r1")
    partial = json.dumps({"messages": [{"role": "user", "content": red}]}).encode()
    assert wire.settle(partial, request_id="r1", call_purpose="ORDINARY", journal=measurement.journal) == 0
    assert not measurement._mg_slot_state.attached
    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == f"{red}\n\n{edit}"


def test_envelope_budget_defers_lowest_priority_whole_items_first() -> None:
    measurement = _Measurement()
    jit = "[CLAUSES FOR src/core.py]\nKeep the result stable."
    wire.carry("clause_block", jit)
    low = _offer(measurement, "caller", "low.py", priority=5, body="x")
    middle = _offer(measurement, "edit", "middle.py", priority=3, body="longer body")
    high = _offer(measurement, "red", "high.py", priority=1, body="é")
    base = {"messages": [{"role": "user", "content": "task"}]}
    carried = {"role": "user", "content": f"{jit}\n\n{high}\n\n{low}"}
    limit = len(json.dumps({"messages": [*base["messages"], carried]}).encode())
    slot.queue_on_wire(measurement, request_id="r1", fits_wire=wire.carrier_fitter(base, limit))
    first = _prepare(measurement, "r1")
    slot.queue_on_wire(measurement, request_id="r1", fits_wire=lambda _: False)
    assert first == _prepare(measurement, "r1") == [{"role": "user", "content": f"{jit}\n\n{high}"}]
    assert [(row["name"], row["reason"]) for event, row in measurement.journal.events
            if event == "mg_slot_deferred"] == [("caller", "budget"), ("edit", "budget")]
    assert _dispatch(measurement, "r1") == first[0]["content"]

    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == f"{middle}\n\n{low}"


def test_envelope_budget_keeps_jit_when_every_micrograph_item_is_deferred() -> None:
    measurement = _Measurement()
    jit = "[CLAUSES FOR src/core.py]\nKeep the result stable."
    wire.carry("clause_block", jit)
    edit = _offer(measurement, "edit", "src/core.py")
    slot.queue_on_wire(measurement, request_id="r1", fits_wire=lambda _: False)
    assert _dispatch(measurement, "r1") == jit
    assert [event for event, _ in measurement.journal.events if event.endswith("_delivered")] == [
        "clause_block_delivered",
    ]
    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == edit


def test_carrier_keeps_newest_user_suffix_contiguous() -> None:
    measurement = _Measurement()
    jit = "[CLAUSES FOR src/core.py]\nKeep the result stable."
    wire.carry("clause_block", jit)
    edit = _offer(measurement, "edit", "src/core.py")
    slot.queue_on_wire(measurement, request_id="r1")
    task = {"role": "user", "content": "Task: Keep the result stable."}
    suffix = [{"role": "user", "content": "Keep the result stable."}]
    tail = {"role": "user", "content": "[WIRE VOLATILE TAIL]"}
    messages = [task, *suffix, tail]
    assert wire.append_carried(messages, request_id="r1", call_purpose="ORDINARY", newest_suffix=suffix)
    assert messages == [task, {"role": "user", "content": f"{jit}\n\n{edit}"}, *suffix, tail]


def test_carrier_keeps_frozen_deduplication_and_commits_only_the_submitted_block() -> None:
    measurement = _Measurement()
    receipt = "Full original suite: 0 passed, 1 failed.\nFAILED tests/test_core.py::test_add"
    wire.carry("impacted_suite_receipt", receipt)
    edit = _offer(measurement, "edit", "src/core.py")
    slot.queue_on_wire(measurement, request_id="r1")
    observation = {"role": "tool", "content": f"pytest exit 1\n{receipt}"}
    suffix = [{"role": "user", "content": "The latest tool exchange."}]
    messages = [observation, *suffix]

    def append() -> bool:
        return wire.append_carried(messages, request_id="r1", call_purpose="ORDINARY",
                                   journal=measurement.journal, newest_suffix=suffix)

    assert append()
    assert not append()
    assert messages == [observation, {"role": "user", "content": edit}, *suffix]
    original = json.dumps({"messages": messages}).encode()
    assert wire.settle(original, request_id="r1", call_purpose="ORDINARY",
                       journal=measurement.journal, submitted=False) == 0
    assert not measurement._mg_slot_state.attached

    messages[:] = suffix
    assert append()
    assert messages == [{"role": "user", "content": edit}, *suffix]
    rebuilt = json.dumps({"messages": messages}).encode()
    assert wire.settle(rebuilt, request_id="r1", call_purpose="ORDINARY",
                       journal=measurement.journal, submitted=True) == 1
    assert [event for event, _ in measurement.journal.events if event.endswith("_delivered")] == [
        "mg_slot_delivered",
    ]
    assert [row["content"] for event, row in measurement.journal.events
            if event == "content_delivery_missed"] == ["impacted_suite_receipt"]
    assert not measurement._mg_slot_state.pending
    assert _dispatch(measurement, "r2") == receipt
    assert not wire.carried_pending()


def test_markers_are_full_header_lines_and_collisions_are_dropped() -> None:
    measurement = _Measurement()
    marker = f"[red {'nested/' * 24}core.py]"
    red = _offer(measurement, "red", "src/core.py", priority=2, header=marker)
    _offer(measurement, "edit", "src/collision.py", header=marker)
    runnable = _offer(measurement, "runnable", "src/other.py")
    slot.offer("edit", "[header]\npass", "pass", 3, "src/invalid.py", "v1", measurement)
    slot.queue_on_wire(measurement, request_id="r1")

    ((_, combined),) = wire.carried_pending("r1")
    assert combined == f"{red}\n\n{runnable}"
    assert combined.splitlines().count(marker) == 1
    assert slot.wire_marker(combined) == marker
    assert wire.pending()[0].marker == marker.encode()
    assert _drops(measurement) == [("edit", "invalid_marker"), ("edit", "marker_collision")]
    assert _dispatch(measurement, "r1") == combined
    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == ""


def test_carrier_failure_is_advisory_and_does_not_consume_the_version(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("carrier unavailable")

    measurement = _Measurement()
    edit = _offer(measurement, "edit", "src/core.py")
    with monkeypatch.context() as carrier_patch:
        carrier_patch.setattr(wire, "carry", fail)
        slot.queue_on_wire(measurement, request_id="r1")
    assert wire.carried_pending() == ()
    assert _drops(measurement) == [("edit", "carrier_error")]

    slot.queue_on_wire(measurement, request_id="r2")
    assert _dispatch(measurement, "r2") == edit
