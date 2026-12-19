"""A no-action turn asked for the requirement accounting has its own accounting repeated.

The working note in the transcript stays the base note. The newest such turn's
reply text and reasoning opening ride inside the requirement block, so they end
with it when product code changes, give way with it under capacity pressure,
and are replaced by the next no-action turn.
"""
from __future__ import annotations

from types import SimpleNamespace

import kernel_length_cutoff as cutoff
import kernel_requirement_accounting as accounting
import pytest
from kernel_spec_obligations import SpecObligation, SpecObligationState, spec_record
from kernel_wire_truth_facts import REQUIREMENT_ACCOUNTING_KEY


@pytest.fixture(autouse=True)
def _requirement_accounting_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # The list ships on in the profiles and is off in the engine (STATEFRAME_REQUIREMENT_ACCOUNTING).
    monkeypatch.setenv(accounting.SWITCH, "on")

TASK = "Add a widget registry. Each widget name must be unique. Keep the tests passing."
QUOTE = "Each widget name must be unique."
ACCOUNT = "T1: unique names handled in registry.add."
OPENING = "ACCOUNTING FIRST\n" + ACCOUNT + "\n"
REASONING = OPENING + ("middle reasoning " * 2000) + "TAIL: next I edit registry.py."
NOTE_TAIL = cutoff.MAX_WORKING_NOTE_BYTES - len(cutoff.WORKING_NOTE_HEADER.encode())


def _runtime(receipts: list[dict[str, object]] | None = None) -> SimpleNamespace:
    row = SpecObligation("O1", "intro", "Names are unique.", "Check it.",
                         source={"quote": QUOTE, "clause": "intro"})
    state = SpecObligationState(TASK, spec_record(TASK)["sha256"], (row,), True)
    return SimpleNamespace(_spec_obligation_extraction_state={"spec_obligations": state},
                           owner=SimpleNamespace(_receipts=[] if receipts is None else receipts))


def _asked_block(runtime: object) -> str:
    current = accounting.plan(runtime)
    return str(current.render(("list", None, False)))


# --- what is kept ----------------------------------------------------------------

def test_opening_never_overlaps_the_working_note_tail() -> None:
    carry = accounting.carry_record(cause="length", reasoning=REASONING,
                                    note_tail_bytes=NOTE_TAIL, reply="")
    assert carry is not None
    total = len(REASONING.encode())
    assert carry["opening"] == REASONING.encode()[:min(accounting.MAX_OPENING_BYTES,
                                                       total - NOTE_TAIL)].decode()
    assert carry["reasoning_bytes"] == total


def test_opening_is_only_the_part_the_tail_misses() -> None:
    reasoning = "A" * 100 + "B" * NOTE_TAIL
    carry = accounting.carry_record(cause="length", reasoning=reasoning,
                                    note_tail_bytes=NOTE_TAIL, reply="")
    assert carry is not None and carry["opening"] == "A" * 100


def test_reasoning_the_note_already_holds_is_never_repeated() -> None:
    assert accounting.carry_record(cause="length", reasoning=OPENING,
                                   note_tail_bytes=len(OPENING.encode()), reply="") is None


def test_reply_only_turn_keeps_the_reply() -> None:
    carry = accounting.carry_record(cause="no_action", reasoning="", note_tail_bytes=0, reply=ACCOUNT)
    assert carry == {"cause": "no_action", "opening": "", "reasoning_bytes": 0,
                     "reply": ACCOUNT, "reply_bytes": len(ACCOUNT)}


# --- labels state exactly what is shown -------------------------------------------

def test_carry_template_is_exact() -> None:
    carry = accounting.carry_record(cause="length", reasoning=REASONING,
                                    note_tail_bytes=NOTE_TAIL, reply="Accounting:\n" + ACCOUNT)
    shown = len(carry["opening"].encode())
    assert accounting.render_carry(carry) == "\n".join((
        "[YOUR PREVIOUS TURN]",
        ("Your previous turn hit the output limit before it made a tool call. These parts of it "
         "are repeated here because your accounting may be in them."),
        f"[Start of that turn's reasoning: its first {shown} of {len(REASONING.encode())} bytes]",
        carry["opening"],
        "[That turn's reply text, complete]",
        "Accounting:\n" + ACCOUNT,
        "[/YOUR PREVIOUS TURN]",
    ))


def test_whole_reasoning_is_labelled_complete() -> None:
    carry = accounting.carry_record(cause="no_action", reasoning=OPENING, note_tail_bytes=0, reply="")
    text = accounting.render_carry(carry)
    assert accounting.REASONING_LABEL + "\n" + OPENING in text
    assert "Start of that turn's reasoning" not in text
    assert accounting.CARRY_INTRO["no_action"] in text


@pytest.mark.parametrize(("size", "cut"), [
    (accounting.MAX_REPLY_BYTES - 1, False),
    (accounting.MAX_REPLY_BYTES, False),
    (accounting.MAX_REPLY_BYTES + 1, True),
])
def test_reply_label_at_the_byte_boundary(size: int, cut: bool) -> None:
    reply = "R" * size
    carry = accounting.carry_record(cause="length", reasoning="", note_tail_bytes=0, reply=reply)
    text = accounting.render_carry(carry)
    if cut:
        label = accounting.REPLY_CUT_LABEL.format(shown=accounting.MAX_REPLY_BYTES, total=size)
        assert label + "\n" + "R" * accounting.MAX_REPLY_BYTES + "\n" in text
    else:
        assert accounting.REPLY_LABEL + "\n" + reply + "\n" in text


def test_opening_label_at_the_byte_boundary() -> None:
    exact = "O" * accounting.MAX_OPENING_BYTES
    text = accounting.render_carry(accounting.carry_record(
        cause="length", reasoning=exact, note_tail_bytes=0, reply=""))
    assert accounting.REASONING_LABEL + "\n" + exact + "\n" in text
    longer = exact + "X"
    text = accounting.render_carry(accounting.carry_record(
        cause="length", reasoning=longer, note_tail_bytes=0, reply=""))
    assert accounting.OPENING_LABEL.format(
        shown=accounting.MAX_OPENING_BYTES, total=len(longer)) + "\n" + exact + "\n" in text


def test_multibyte_text_is_cut_on_a_character_boundary() -> None:
    reply = "é" * accounting.MAX_REPLY_BYTES
    carry = accounting.carry_record(cause="length", reasoning="", note_tail_bytes=0, reply=reply)
    assert carry["reply"] == "é" * (accounting.MAX_REPLY_BYTES // 2)
    assert accounting.REPLY_CUT_LABEL.format(
        shown=accounting.MAX_REPLY_BYTES, total=2 * accounting.MAX_REPLY_BYTES) in (
            accounting.render_carry(carry))


# --- the carry lives inside the block's lifetime and ladder ----------------------

def test_carry_is_the_first_part_to_give_way() -> None:
    runtime = _runtime()
    accounting.store_carry(runtime, accounting.carry_record(
        cause="length", reasoning="", note_tail_bytes=0, reply=ACCOUNT))
    current = accounting.plan(runtime)
    assert current.rungs[:2] == (("list", None, True), ("list", None, False))
    with_carry = current.render(current.rungs[0])
    assert with_carry == current.render(current.rungs[1]) + "\n" + accounting.render_carry(
        accounting.stored_carry(runtime))
    assert with_carry.index(accounting.BLOCK_CLOSE) < with_carry.index(accounting.CARRY_OPEN)


def test_carry_ends_when_product_code_changes() -> None:
    receipts: list[dict[str, object]] = []
    runtime = _runtime(receipts)
    accounting.store_carry(runtime, accounting.carry_record(
        cause="length", reasoning="", note_tail_bytes=0, reply=ACCOUNT))
    receipts.append({"kind": "shell_effect", "result_class": "APPLIED",
                     "changed_files": [{"path": "app/registry.py"}]})
    assert accounting.plan(runtime).rungs == (accounting.NONE_RUNG,)


def test_store_replaces_and_clears() -> None:
    runtime = _runtime()
    first = accounting.carry_record(cause="length", reasoning="", note_tail_bytes=0, reply="first")
    second = accounting.carry_record(cause="length", reasoning="", note_tail_bytes=0, reply="second")
    accounting.store_carry(runtime, first)
    accounting.store_carry(runtime, second)
    assert accounting.stored_carry(runtime)["reply"] == "second"
    accounting.store_carry(runtime, None)
    assert accounting.stored_carry(runtime) is None
    accounting.store_carry(SimpleNamespace(), second)


# --- run-loop seam ----------------------------------------------------------------

def _capture(runtime: object, *, asked: bool, reasoning: str = REASONING,
             reply: str = "Accounting:\n" + ACCOUNT, finish: str = "length") -> SimpleNamespace:
    block = _asked_block(runtime) if asked else accounting.not_shown(
        accounting.extraction(TASK, ()))
    return SimpleNamespace(finish_reason=finish, response_reasoning_content=reasoning,
                           response_content=reply,
                           accounting={"raw_usage": {"completion_tokens": 24_000}}, step=1,
                           completion_owner_runtime=runtime,
                           _wire_truth_context={REQUIREMENT_ACCOUNTING_KEY: block})


def _base_note(reasoning: str = REASONING) -> list[dict[str, object]]:
    messages: list[dict[str, object]] = []
    cutoff.append_length_cutoff_recovery(messages, finish_reason="length", tool_calls=(),
                                         reasoning_content=reasoning, completion_tokens=24_000,
                                         content="Accounting:\n" + ACCOUNT, turn=1)
    return messages


def test_run_loop_records_the_carry_and_keeps_the_base_note() -> None:
    from probes.react_repair import _carry_length_cutoff_recovery

    runtime = _runtime()
    messages: list[dict[str, object]] = []
    assert _carry_length_cutoff_recovery(messages, _capture(runtime, asked=True), ()) is True
    assert messages == _base_note()
    carry = accounting.stored_carry(runtime)
    assert carry is not None
    assert carry["reply"] == "Accounting:\n" + ACCOUNT
    assert carry["opening"].startswith("ACCOUNTING FIRST")
    assert carry["cause"] == "length"


def test_a_turn_not_asked_for_the_accounting_clears_the_carry() -> None:
    from probes.react_repair import _carry_length_cutoff_recovery

    runtime = _runtime()
    _carry_length_cutoff_recovery([], _capture(runtime, asked=True), ())
    assert accounting.stored_carry(runtime) is not None
    _carry_length_cutoff_recovery([], _capture(runtime, asked=False), ())
    assert accounting.stored_carry(runtime) is None


def test_a_newer_capped_turn_replaces_the_older_carry() -> None:
    from probes.react_repair import _carry_length_cutoff_recovery

    runtime = _runtime()
    _carry_length_cutoff_recovery([], _capture(runtime, asked=True, reply="older"), ())
    _carry_length_cutoff_recovery([], _capture(runtime, asked=True, reply="newer"), ())
    assert accounting.stored_carry(runtime)["reply"] == "newer"
    block = accounting.plan(runtime).render(("list", None, True))
    assert block.count(accounting.CARRY_OPEN) == 1
    assert "older" not in block


def test_a_turn_with_no_recovery_leaves_the_carry_alone() -> None:
    from probes.react_repair import _carry_length_cutoff_recovery

    runtime = _runtime()
    _carry_length_cutoff_recovery([], _capture(runtime, asked=True), ())
    small = _capture(runtime, asked=False, reasoning="", reply="short", finish="stop")
    small.accounting = {"raw_usage": {"completion_tokens": 10}}
    assert _carry_length_cutoff_recovery([], small, ()) is False
    assert accounting.stored_carry(runtime) is not None


def test_run_loop_without_a_runtime_keeps_the_base_note() -> None:
    from probes.react_repair import _carry_length_cutoff_recovery

    messages: list[dict[str, object]] = []
    capture = _capture(_runtime(), asked=True)
    capture.completion_owner_runtime = None
    assert _carry_length_cutoff_recovery(messages, capture, ()) is True
    assert messages == _base_note()


# --- checkpoint ----------------------------------------------------------------

def _manifest(state: object) -> dict[str, object]:
    import kernel_stateframe_resume as resume

    owners: dict[str, object] = {name: {"status": "absent"} for name in resume.OWNER_NAMES}
    owners[resume.SPEC_EXTRACTION_OWNER] = {
        "status": "restored", "source": "_spec_obligation_extraction_state", "state": state}
    return {"owners": owners}


def test_checkpoint_restore_keeps_the_carry() -> None:
    import kernel_stateframe_resume as resume

    runtime = _runtime()
    accounting.store_carry(runtime, accounting.carry_record(
        cause="length", reasoning=REASONING, note_tail_bytes=NOTE_TAIL, reply=ACCOUNT))
    state = resume._owner_snapshot(resume.SPEC_EXTRACTION_OWNER,
                                   runtime._spec_obligation_extraction_state)
    restored = SimpleNamespace(_spec_obligation_extraction_state=None)
    resume.restore_owner_state(restored, _manifest(state))
    assert accounting.stored_carry(restored) == accounting.stored_carry(runtime)
    assert (accounting.plan(restored).render(("list", None, True))
            == accounting.plan(runtime).render(("list", None, True)))


def test_checkpoint_without_a_carry_restores_as_before() -> None:
    import kernel_stateframe_resume as resume

    runtime = _runtime()
    state = resume._owner_snapshot(resume.SPEC_EXTRACTION_OWNER,
                                   runtime._spec_obligation_extraction_state)
    restored = SimpleNamespace(_spec_obligation_extraction_state=None)
    resume.restore_owner_state(restored, _manifest(state))
    assert set(restored._spec_obligation_extraction_state) == {"spec_obligations"}
