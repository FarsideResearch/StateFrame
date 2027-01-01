"""Omission fitting admits a carried block before it grows optional source.

A carried block (a micrograph invariant, a compact refusal, any scoped owner
fact) is a small request-bound fact. When a request must omit context, bulk
source panels may shrink, but they must not crowd out the carried row.
"""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import kernel_wire_delivery as wire_delivery
from kernel_recent_commands import FOOTER, HEADER
from kernel_scoped_required import costs_held_text, narrow
from kernel_working_set_allocator import FULL
from kernel_working_set_omission import NOTICE, prepare_omission, request_loss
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


RECEIPTS = ("[NATIVE BATCH RECEIPTS]\nEvery queued call has an explicit host receipt.\n"
            "call 0 run_tests tests/test_one.py::test_one: RED(reason=pytest exit 1\n" + "E   assert 2 == 7  # one\n" * 40 + ")\n"
            "call 1 run_tests tests/test_two.py: RED(reason=pytest exit 1\n" + "E   assert 3 == 4  # two\n" * 40 + ")\n"
            "call 2 shell: REJECTED(reason=the program is not allowed)")
COUNTED = ("[NATIVE BATCH RECEIPTS]\ncall_results_left_out=3 failed_checks=2\n"
           "No room for the text of these results. Repeat a call to see its result.")
COMMANDS = f"{HEADER}\n" + "ran: ls -la pkg\n" * 60 + FOOTER


def _fit_beside_receipts(slot, room: int) -> tuple[dict[str, str], list[str]]:
    """The source modes and the messages when the whole source and the omission notice leave ``room`` bytes."""
    messages = [*_messages(carried=False)[:2], {"role": "user", "content": RECEIPTS},
                {"role": "user", "content": "newest user turn"}]
    plain = render_assignment(_snapshot(_messages(carried=False), slot, 10**6), {slot.key: FULL})
    frozen = _snapshot(messages, slot, len(plain.wire) + len(json.dumps({"role": "user", "content": NOTICE})) + 2 + room)
    fitted, _, _ = prepare_omission(frozen, measure=_measure, frame_index=None,
                                    newest_suffix=tuple(messages[-1:]), original_task=None)
    assert isinstance(fitted, PreparedCandidate), fitted
    return (dict(fitted.rendered.certificate.assignment),
            [row["content"] for row in json.loads(fitted.wire)["messages"]])


def test_the_receipts_of_the_current_batch_outrank_other_source():
    _, sent = _fit_beside_receipts(source("store", "x = 1  # padding\n" * 400), 40)
    assert RECEIPTS in sent and "newest user turn" in sent


def test_the_receipts_never_shorten_a_page_that_was_just_asked_for():
    asked = replace(source("store", "x = 1  # padding\n" * 120), state="DUE", capture_ids=("capture",))
    modes, sent = _fit_beside_receipts(asked, len(COUNTED) + 60)
    assert modes == {"store": "FULL"} and RECEIPTS not in sent and COUNTED in sent
    modes, sent = _fit_beside_receipts(asked, len(json.dumps(RECEIPTS)) + 80)
    assert modes == {"store": "FULL"} and RECEIPTS in sent


@pytest.mark.parametrize("exchange_in_exception", [False, True])
def test_required_source_in_the_wider_room_leaves_the_receipts_in(exchange_in_exception):
    """Whole required files can need more than the ordinary room. The receipts go with them, older context does not."""
    required = replace(source("store", "x = 1  # padding\n" * 400), kind="task_source")
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "Task: fix pkg/store.py"},
                {"role": "user", "content": "OLDER " * 50}, {"role": "user", "content": RECEIPTS},
                {"role": "user", "content": "newest user turn"}]
    frozen = replace(_snapshot(messages, required, 10**6), source_first=True, hero_source_evidence=True, prompt_limit=2_000)

    def fit(tokens: int):
        fitted, _, _ = prepare_omission(frozen, measure=_measure, frame_index=None, newest_suffix=tuple(messages[-1:]),
                                        original_task=None, floor_exception=(tokens, 10**6),
                                        exchange_in_exception=exchange_in_exception)
        assert isinstance(fitted, PreparedCandidate), fitted
        assert dict(fitted.rendered.certificate.assignment) == {"store": "FULL"}
        return fitted, [row["content"] for row in json.loads(fitted.wire)["messages"]]

    fitted, sent = fit(10**5)
    assert RECEIPTS in sent and not any("OLDER" in text for text in sent)
    # One token less than that needs: the required file stays whole and a count stands in for the receipts.
    _, sent = fit(fitted.measurement.prompt_tokens - 1)
    assert RECEIPTS not in sent and COUNTED in sent


def _choose(size: int, limit: int, *, results: bool = True, page: int = 100, wider=None):
    """What a request of at most ``limit`` tokens holds beside three whole files of ``size`` bytes."""
    from test_scoped_required import _Journal, _slot

    call = {"id": "native_ab_3", "type": "function", "function": {"name": "grep", "arguments": "{}"}}
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "Task: fix pkg/f0.py"},
                {"role": "user", "content": "OLDER " * 50},
                *([{"role": "user", "content": RECEIPTS}] if results else []),
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "p" * page},
                {"role": "user", "content": f"now\n\n{COMMANDS}\n\nstate"}]
    files = [_slot(f"pkg/f{n}.py", f"{n}" * size, n + 1) for n in range(3)]
    snapshot = PreparationSnapshot(json.dumps({"model": "local", "messages": messages, "max_tokens": 100}).encode(),
                                   tuple(files), "sizes", 1, 10**6, source_first=True, hero_source_evidence=True,
                                   prompt_limit=limit)

    def trial(candidate):
        return prepare_omission(candidate, measure=_measure, frame_index=None, newest_suffix=(), original_task=None,
                                floor_exception=wider)

    outcome, runtime = trial(snapshot), SimpleNamespace(_scoped_required_checks=frozenset(), _scoped_required_skipped={})
    blocked = not isinstance(outcome[0], PreparedCandidate)
    if blocked or costs_held_text(snapshot, request_loss(snapshot, outcome[1]), wider_room=wider is not None):
        narrowed = narrow(runtime, SimpleNamespace(journal=_Journal(), request_id="sizes"), snapshot, snapshot, trial,
                          task_text="fix pkg/f0.py", is_blocked=lambda value: not isinstance(value, PreparedCandidate),
                          for_results=not blocked)
        outcome = narrowed[1] if narrowed else outcome
    assert isinstance(outcome[0], PreparedCandidate), outcome[0]
    # The wider room holds the results on top of an ordinary request, or required source with them.
    assert outcome[0].measurement.prompt_tokens <= (wider[0] if wider else limit)
    sent = [str(row["content"]) for row in json.loads(outcome[0].wire)["messages"]]
    return {"files": sum(f"{n}" * size in text for n in range(3) for text in sent), "results": RECEIPTS in sent,
            "counted": COUNTED in sent, "commands": any(COMMANDS in text for text in sent), "all": sent}


def test_every_result_of_the_reply_is_shown_or_counted_at_every_file_size():
    """Files give way first, then the block of earlier commands, then the results, which leave their number."""
    seen = set()
    for size in range(2_000, 9_000, 97):
        held = _choose(size, 20_000)
        assert held["results"], (size, held)
        assert held["files"] >= 1, (size, held)
        seen.add((held["files"], held["commands"]))
    assert {(3, True), (2, True), (1, True)} <= seen
    assert (3, False) not in seen and (2, False) not in seen


def test_no_file_gives_way_where_required_source_may_use_a_wider_room():
    """A request that just fits keeps as much as a larger one that needs the wider room for its files."""
    for size in range(2_000, 9_000, 97):
        held = _choose(size, 20_000, wider=(60_000, 10**6))
        assert (held["files"], held["results"]) == (3, True), (size, held)


def test_results_too_large_for_the_wider_room_take_the_old_order():
    for size in range(2_000, 6_000, 211):
        held = _choose(size, 20_000, wider=(20_050, 10**6))
        assert held["results"] and held["files"] >= 1, (size, held)


def test_results_that_fit_no_request_leave_their_number():
    seen = set()
    for limit in range(1_900, 6_000, 61):
        held = _choose(4_000, limit)
        assert held["results"] != held["counted"], (limit, held)
        assert not (held["counted"] and held["files"]), (limit, held)
        seen.add((held["results"], held["commands"]))
    # The block of commands stays only where even its room would not be enough for the results.
    assert {(False, True), (True, False), (True, True)} <= seen


def test_a_request_is_never_refused_for_the_results_or_their_number():
    """Every limit that fits the request without results also sends one when it has results to show or count."""
    unnamed = []

    def fits(limit: int, results: bool) -> bool:
        messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "Task: fix pkg/store.py"},
                    *([{"role": "user", "content": RECEIPTS}] if results else []), {"role": "user", "content": "newest"}]
        required = replace(source("store", "x = 1  # padding\n" * 100), kind="task_source")
        frozen = replace(_snapshot(messages, required, 10**6), source_first=True, hero_source_evidence=True, prompt_limit=limit)
        fitted, dropped, _ = prepare_omission(frozen, measure=_measure, frame_index=None, newest_suffix=(),
                                              original_task=None)
        if results and isinstance(fitted, PreparedCandidate) and b"[NATIVE BATCH RECEIPTS]" not in fitted.wire:
            # The journal writes these rows. They are the only record when not even the number fits.
            unnamed.append([row["retained_bytes"] for row in dropped if row["slot_id"] == "message:2"])
        return isinstance(fitted, PreparedCandidate)

    outcomes = [(fits(limit, False), fits(limit, True)) for limit in range(1_500, 3_500, 13)]
    assert all(without == beside for without, beside in outcomes)
    assert {(False, False), (True, True)} == set(outcomes)
    assert unnamed and all(kept == [0] for kept in unnamed)


def test_a_request_without_such_results_is_reduced_as_before():
    for size in range(2_000, 9_000, 499):
        held = _choose(size, 20_000, results=False)
        assert not any(text.startswith("[NATIVE BATCH RECEIPTS]") for text in held["all"])


def test_results_return_after_a_long_task_was_paged():
    """Paging the task rebuilds every row. The results are still offered the room that this frees."""
    from kernel_stateframe_framefit5 import STATE_HEADER

    task = "Task: " + "".join(f"rule {n}: keep the order of entry {n}\n" for n in range(1_500))
    route = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    state = {"schema": "stateframe-f4/1", "rev": "1", "state": {"framefit5": {"schema": "x", "mode": "FRAME_ONLY"}}}
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": task},
                {"role": "user", "content": f"{STATE_HEADER}\n{json.dumps(state)}"},
                {"role": "user", "content": RECEIPTS}, {"role": "user", "content": "newest user turn"}]
    snapshot = PreparationSnapshot(json.dumps({"model": "local", "messages": messages, "max_tokens": 100}).encode(),
                                   (), "paged", 1, 10**6, source_first=True, prompt_limit=30_000,
                                   recovery_schema=json.dumps(route).encode())
    fitted, dropped, _ = prepare_omission(snapshot, measure=_measure, frame_index=2, newest_suffix=(), original_task=task)
    assert isinstance(fitted, PreparedCandidate), fitted
    sent = [row["content"] for row in json.loads(fitted.wire)["messages"]]
    assert request_loss(snapshot, dropped).task_cut and RECEIPTS in sent


def test_the_count_leaves_out_the_call_that_the_request_answers():
    from kernel_unshown_results import receipts_left_out

    answered = [{"role": "tool", "tool_call_id": "native_ab_1", "content": "pytest exit 1"}]
    assert "call_results_left_out=2 failed_checks=1\n" in receipts_left_out(RECEIPTS, answered)
    only = "[NATIVE BATCH RECEIPTS]\nEvery queued call has an explicit host receipt.\ncall 1 done: REJECTED(reason=red)"
    assert receipts_left_out(only, answered) is None


def test_files_left_out_for_results_come_back_when_the_results_are_gone():
    from kernel_scoped_required import _memo_for

    def snapshot(*rows):
        return SimpleNamespace(fixed_body=json.dumps({"messages": rows}).encode(), sources=())

    earlier = {"navigable": ("pkg/f2.py",), "replies": 0, "results": len(RECEIPTS), "before": None}
    runtime = SimpleNamespace(_scoped_required_memo=earlier)
    assert _memo_for(runtime, snapshot({"role": "user", "content": RECEIPTS})) is earlier
    assert _memo_for(runtime, snapshot({"role": "user", "content": "x"})) is None
