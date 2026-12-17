"""A due page and its evidence compete for the same measured request budget."""

import json
from dataclasses import replace

import kernel_focused_red as focus
import pytest
from kernel_stable_tool_head import MENU_AVAILABILITY_TAIL_ENV, NOTE_HEADER
from kernel_stateframe_framefit5 import _volatile_tail_content
from kernel_wire_truth_facts import FACT_SCHEMA
from kernel_witness_execution import RED_LABEL, WitnessVerdict
from kernel_working_set_omission import prepare_omission
from kernel_working_set_prepare import Measurement, PreparedCandidate
from kernel_working_set_proof import verify_certificate
from kernel_working_set_snapshot import PreparationSnapshot
from test_working_set_prepare import source


def _focus():
    verdict = WitnessVerdict("O1", "tests/_witness/test_W_O1.py::test_example", "r", "product_red",
                             "AssertionError: assert 2 == 1", "r1")
    check = "def test_example():\n" + "    x = 2  # padding\n" * 80 + "    assert x == 1\n"
    block, _, _ = focus.render_block(RED_LABEL, verdict, check.encode(), 82, others=0, before=None)
    return block


@pytest.mark.parametrize(("byte_cap", "prompt_cap", "full", "keep_focus"), [
    (4600, 8000, True, False),  # the page and facts fit, but the focus would force a prefix
    (8000, 4600, True, False),  # token pressure alone must take the same route
    (6600, 8000, True, True),   # compacted tail and entire page fit together
    (4160, 8000, False, True),  # dropping the focus would still not admit the page
])
def test_due_page_only_displaces_focus_if_that_makes_the_whole_page_fit(
        monkeypatch, byte_cap, prompt_cap, full, keep_focus):
    for switch in ("SPEC_WITNESSES", "WITNESS_DECOUPLED", "CHECK_VALIDATOR", "FOCUSED_RED"):
        monkeypatch.setenv("STATEFRAME_" + switch, "on")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")
    monkeypatch.setenv(MENU_AVAILABILITY_TAIL_ENV, "on")
    block = _focus()
    fact = f"[WIRE_TRUTH_FACT {FACT_SCHEMA}] current_revision: r"
    graph = 'micrograph: {"schema":"stateframe-micrograph-wire/1"}'
    note = f"{NOTE_HEADER} read available"
    tail = _volatile_tail_content(None, [note, fact, graph, "older context " * 40, block], 1)
    newest = {"role": "user", "content": "newest user turn"}
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "Task: fix calc.py"},
                newest, {"role": "user", "content": tail}]
    body = json.dumps({"model": "local", "messages": messages, "max_tokens": 100}).encode()
    slot = source("calc", "x = 1  # padding\n" * 200, state="DUE")
    slot = replace(slot, identity=replace(slot.identity, last_line=200), capture_ids=("read-1",),
                   recovery_arguments=json.dumps({"path": "calc.py", "start_line": 1, "end_line": 200}).encode())
    snapshot = PreparationSnapshot(body, (slot,), "due", 1, byte_cap, source_first=True,
                                   recent_source_keys=(slot.key,), truth_message_indexes=(3,), prompt_limit=prompt_cap)

    def measure(wire):
        return Measurement(len(wire), 0, "tokenize", "byte-counter")

    fitted, _, suffix = prepare_omission(snapshot, measure=measure, frame_index=None, newest_suffix=(newest,),
                                         original_task=None, strict_prompt_limit=True)
    assert isinstance(fitted, PreparedCandidate)
    assert len(fitted.wire) <= min(byte_cap, prompt_cap)
    assert verify_certificate(fitted.wire, fitted.rendered.certificate)
    witness, = fitted.rendered.certificate.witnesses
    assert witness.mode == ("FULL" if full else "DEGRADED")
    assert suffix == (newest,)
    delivered = [row["content"] for row in json.loads(fitted.wire)["messages"]]
    assert any(slot.payload in content for content in delivered) == full
    assert (block in delivered[-1]) == keep_focus
    assert (focus.SOURCE_HEADER in delivered[-1]) == keep_focus
    if full:
        kept = [note, fact, graph, *([block] if keep_focus else [])]
        assert delivered[-1] == _volatile_tail_content(None, kept, 1)
