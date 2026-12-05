"""Done after a delivered witness red: decoupled witnesses off/on, before/after the fix.

A red generated check reaches the solver before done. The older pin accepted
the first done after the red had been delivered.

With deferral on, every done during the open red is refused and the first done
after repair submits. The coupled controls disable deferral to exercise the
legacy obligation gate and compare solver requests across trees.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import enginecheck
import pytest
from test_done_deferral import (
    EDIT,
    _base_without_revision,
    _child_tree,
    _keep_base_switches,
    _result,
    _set_profile_switch,
)
from test_jit_wire_delivery_e2e import _step
from test_witness_decoupled_loop import (
    AUTHOR,
    DONE,
    EXTRACTION,
    PUBLIC_CHECK,
    _events,
    _scenario,
)
from tools.pinned_tree import pinned_tree

WITNESS_SWITCH = "STATEFRAME_WITNESS_DECOUPLED"
DEFERRAL_SWITCH = "STATEFRAME_DONE_DEFERRAL"
# Integration tip before done deferral counted delivered reds.
BASE = "f85de6e6"
SUITE = _step("run_tests", target="tests")
REPAIR = _step("str_replace", path="pkg/core.py",
               old_str='if a < 0:\n        raise ValueError("negative operand")\n    return a + b',
               new_str="return a + b")
REFUSAL = b"DONE REFUSED: blind acceptance witnesses are incomplete"


def _red_then(tmp_path: Path, decoupled: str, *tail: dict,
              base: Path | None = None) -> enginecheck.Scenario:
    """Deliver the O1 red in a full-suite result, then play ``tail``.

    Decoupled witnesses author after the first changed public green. The coupled
    path authors after extraction and needs spec obligations on, since decoupled
    witnesses stand down while obligations are on.
    """
    if decoupled == "on":
        steps = [EXTRACTION, PUBLIC_CHECK, EDIT, AUTHOR, SUITE, *tail]
        obligations = "off"
    else:
        steps = [EXTRACTION, AUTHOR, PUBLIC_CHECK, EDIT, SUITE, *tail]
        obligations = "on"
    tmp_path.mkdir(parents=True, exist_ok=True)
    scenario = _scenario(tmp_path, steps, starter="return a + b", obligations=obligations)
    _set_profile_switch(scenario, DEFERRAL_SWITCH, decoupled)
    if base is not None:
        _keep_base_switches(scenario, base)
    return replace(scenario, switches={WITNESS_SWITCH: decoupled})


def _use_base(monkeypatch, tmp_path: Path, tmp_path_factory) -> Path:
    base = pinned_tree(BASE, tmp_path_factory)
    _child_tree(monkeypatch, base, tmp_path / "base",
                module="kernel_done_deferral", extra="")
    return base


def _index(trace: enginecheck.Trace, kind: str) -> int:
    return next(index for index, row in enumerate(trace.events) if row.get("kind") == kind)


def _decoupled_done(trace: enginecheck.Trace) -> dict:
    at_done = _events(trace, "witness_done_open")
    assert at_done, trace.output
    return at_done[-1]


# --- decoupled on -----------------------------------------------------------------

@pytest.mark.host_sandbox
def test_on_before_accepts_the_first_done_after_a_delivered_red(tmp_path, tmp_path_factory, monkeypatch):
    base = _use_base(monkeypatch, tmp_path, tmp_path_factory)
    trace = enginecheck.run(_red_then(tmp_path, "on", DONE, base=base), tmp_path / "run")
    assert trace.exit_code == 0, trace.output
    assert _events(trace, "witness_red_delivered")
    at_done = _decoupled_done(trace)
    assert at_done["open_ids"] == ["O1"]
    assert at_done["pending_reds"] == []
    assert not _events(trace, "done_deferred")
    assert _result(trace.run_dir) == "SUBMITTED", trace.output


@pytest.mark.host_sandbox
def test_on_after_defers_the_first_done_then_accepts_the_repair(tmp_path):
    trace = enginecheck.run(_red_then(tmp_path, "on", DONE, REPAIR, SUITE, DONE), tmp_path / "run")
    assert trace.exit_code == 0, trace.output
    delivered, reshown = _events(trace, "witness_red_delivered")
    assert delivered["obligation_id"] == "O1"
    deferred, = _events(trace, "done_deferred")
    assert deferred["reds"] == [delivered["receipt_id"]] == [reshown["receipt_id"]]
    assert trace.events.index(delivered) < trace.events.index(deferred) < trace.events.index(reshown)
    at_done = _decoupled_done(trace)
    assert at_done["open_ids"] == []
    assert _result(trace.run_dir) == "SUBMITTED", trace.output


@pytest.mark.host_sandbox
def test_on_refuses_both_done_calls_until_the_delivered_red_is_repaired(tmp_path):
    # Let an early submit reach the receipt assertions on an older engine.
    after_refusals = [{**step, "required": False} for step in (REPAIR, SUITE, DONE)]
    trace = enginecheck.run(_red_then(tmp_path, "on", DONE, DONE, *after_refusals), tmp_path / "run")
    assert trace.exit_code == 0, trace.output
    deferrals = _events(trace, "done_deferred")
    deliveries = _events(trace, "witness_red_delivered")
    red = deliveries[0]["receipt_id"]
    assert [refusal["reds"] for refusal in deferrals] == [[red], [red]]
    assert [delivery["receipt_id"] for delivery in deliveries] == [red] * 3
    first, second = deferrals
    delivered, reshown_once, reshown_twice = deliveries
    repaired, = _events(trace, "witness_repair_verified")
    submitted, = _events(trace, "done_submission_stored")
    assert trace.events.index(delivered) < trace.events.index(first) < trace.events.index(reshown_once)
    assert trace.events.index(reshown_once) < trace.events.index(second) < trace.events.index(reshown_twice)
    assert trace.events.index(reshown_twice) < trace.events.index(repaired) < trace.events.index(submitted)
    assert _decoupled_done(trace)["open_ids"] == []
    assert REFUSAL not in b"".join(trace.requests)
    assert _result(trace.run_dir) == "SUBMITTED", trace.output


# --- decoupled off ----------------------------------------------------------------

@pytest.mark.host_sandbox
@pytest.mark.parametrize("tree", ["before", "after"])
def test_off_refuses_while_red_and_accepts_the_repair(tmp_path, tmp_path_factory, monkeypatch, tree):
    base = _use_base(monkeypatch, tmp_path, tmp_path_factory) if tree == "before" else None
    scenario = _red_then(tmp_path, "off", DONE, REPAIR, SUITE, DONE, base=base)
    trace = enginecheck.run(scenario, tmp_path / "run")
    assert trace.exit_code == 0, trace.output
    assert _events(trace, "witness_red_delivered")
    assert not _events(trace, "done_deferred")
    # The first done, with O1 red, is refused by the obligation gate; the repaired one submits.
    assert len(_events(trace, "done_submit_requested")) == 1
    assert _index(trace, "spec_obligation_gate_refused") < _index(trace, "done_submit_requested")
    assert _result(trace.run_dir) == "SUBMITTED", trace.output


def _with_current_witness_header(request: bytes) -> bytes:
    original = json.loads(request)
    current = _base_without_revision(request)
    for old_message, new_message in zip(original["messages"], current["messages"], strict=True):
        if old_message == new_message:
            continue
        old_wire = json.dumps(old_message["content"]).encode()
        new_wire = json.dumps(new_message["content"]).encode()
        assert request.count(old_wire) == 1
        request = request.replace(old_wire, new_wire, 1)
    return request


def test_legacy_witness_header_projection_preserves_other_wire_bytes():
    legacy_header = (
        "[generated check, failing] obligation=O1 node=tests/test_witness.py::test_o1"
        + " revision=sha256:" + "1" * 64
    )
    overlay = '{"fields":[],"order":{"prefix_length":' + str(len(legacy_header)) + '}}'
    base_content = legacy_header + "\n" + overlay
    current_header = legacy_header.split(" revision=", 1)[0]
    current_overlay = '{"fields":[],"order":{"prefix_length":' + str(len(current_header)) + '}}'
    current_content = current_header + "\n" + current_overlay
    # Keep the duplicate outer key and its distinct JSON types byte-for-byte.
    prefix = b'{"temperature": 0, "temperature": false, "messages": [{"role": "user", "content": '
    suffix = b'}]}'
    before = prefix + json.dumps(base_content).encode() + suffix
    expected = prefix + json.dumps(current_content).encode() + suffix
    assert _with_current_witness_header(before) == expected
    assert _with_current_witness_header(expected) == expected


@pytest.mark.host_sandbox
def test_off_refuses_every_done_while_red_and_matches_before(tmp_path, tmp_path_factory, monkeypatch):
    traces = []
    base = pinned_tree(BASE, tmp_path_factory)
    for label, source in (("before", base), ("after", enginecheck.ROOT)):
        _child_tree(monkeypatch, source, tmp_path / label / "tree", module="kernel_done_deferral", extra="")
        scenario = _red_then(tmp_path / label, "off", DONE, DONE, DONE, DONE,
                             base=base if label == "before" else None)
        traces.append(enginecheck.run(scenario, tmp_path / label / "run"))
    before, after = traces
    for trace in traces:
        assert not _events(trace, "done_deferred")
        assert not _events(trace, "done_submit_requested")
        assert len(_events(trace, "spec_obligation_witness_triage_merged")) == 4
        assert REFUSAL in trace.requests[-1]
        assert _result(trace.run_dir) != "SUBMITTED", trace.output
    assert before.exit_code == after.exit_code
    assert [_with_current_witness_header(request) for request in before.requests] == after.requests
    assert _result(before.run_dir) == _result(after.run_dir)
