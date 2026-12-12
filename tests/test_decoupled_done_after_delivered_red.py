"""Done after a delivered witness red: decoupled witnesses off/on, before/after the fix.

A red generated check reaches the solver before done. The older pin accepted
the first done after the red had been delivered.

With deferral on, every done during the open red is refused and the first done
after repair submits. The coupled controls disable deferral to exercise the
legacy obligation gate and compare solver requests across trees.
"""

from __future__ import annotations

import json
import re
import runpy
from dataclasses import replace
from pathlib import Path

import enginecheck
import pytest
from _journal import delivery_events
from test_done_deferral import (
    EDIT,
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
SIGNED_SUM_BUG = "return abs(a + b)"
REPAIR = _step("str_replace", path="pkg/core.py",
               old_str='if a < 0:\n        raise ValueError("negative operand")\n    return a + b',
               new_str="return a + b")
REFUSAL = b"DONE REFUSED: blind acceptance witnesses are incomplete"


def _red_then(tmp_path: Path, decoupled: str, *tail: dict,
              base: Path | None = None, starter: str = "return a + b",
              apply_changes: bool = False) -> enginecheck.Scenario:
    """Deliver the O1 red in a full-suite result, then play ``tail``.

    Decoupled witnesses author after the first changed public green. The coupled
    path authors after extraction.
    """
    edit = {**EDIT, "arguments": {**EDIT["arguments"], "old_str": starter}}
    if decoupled == "on":
        steps = [EXTRACTION, PUBLIC_CHECK, edit, AUTHOR, SUITE, *tail]
    else:
        steps = [EXTRACTION, AUTHOR, PUBLIC_CHECK, edit, SUITE, *tail]
    tmp_path.mkdir(parents=True, exist_ok=True)
    scenario = _scenario(tmp_path, steps, starter=starter)
    _set_profile_switch(scenario, DEFERRAL_SWITCH, decoupled)
    if base is not None:
        _set_profile_switch(scenario, "STATEFRAME_SPEC_OBLIGATIONS",
                            "on" if decoupled == "off" else "off")
        _keep_base_switches(scenario, base)
    cli_args = (*scenario.cli_args, "--apply-changes") if apply_changes else scenario.cli_args
    return replace(scenario, switches={WITNESS_SWITCH: decoupled}, cli_args=cli_args)


def _use_base(monkeypatch, tmp_path: Path, tmp_path_factory) -> Path:
    base = pinned_tree(BASE, tmp_path_factory)
    _child_tree(monkeypatch, base, tmp_path / "base",
                module="kernel_done_deferral", extra="")
    return base


def _has_witness_refusal(request: bytes) -> bool:
    return any(message["role"] == "tool" and REFUSAL.decode() in message["content"]
               for message in json.loads(request)["messages"])


def _index(trace: enginecheck.Trace, kind: str) -> int:
    return next(index for index, row in enumerate(trace.events) if row.get("kind") == kind)


def _decoupled_done(trace: enginecheck.Trace) -> dict:
    at_done = _events(trace, "witness_done_open")
    assert at_done, trace.output
    return at_done[-1]


def _assert_repaired_delivery(trace: enginecheck.Trace, scenario: enginecheck.Scenario) -> None:
    starter_path = trace.run_dir.parent / "starter-core.py"
    starter_path.write_bytes(scenario.files["pkg/core.py"])
    assert runpy.run_path(str(starter_path))["add"](-4, 1) == 3
    product = trace.repo / "pkg/core.py"
    assert runpy.run_path(str(product))["add"](-4, 1) == -3
    assert product.read_bytes() == b"def add(a, b):\n    return a + b\n"
    authored, = _events(trace, "blind_witness_authored")
    witness_path = authored["path"]
    patch = (trace.run_dir / "final.diff").read_bytes()
    assert b"-    return abs(a + b)\n+    return a + b\n" in patch
    assert witness_path.encode() not in patch
    assert not (trace.repo / witness_path).exists()
    summary = json.loads((trace.run_dir / "summary.json").read_bytes())
    assert summary["candidate_files_written"] == ["pkg/core.py"]
    assert summary["applied_in_place"] == ["pkg/core.py"]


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
    scenario = _red_then(
        tmp_path, "on", DONE, REPAIR, SUITE, DONE, starter=SIGNED_SUM_BUG, apply_changes=True
    )
    trace = enginecheck.run(scenario, tmp_path / "run")
    assert trace.exit_code == 0, trace.output
    delivered, reshown = _events(trace, "witness_red_delivered")
    assert delivered["obligation_id"] == "O1"
    deferred, = _events(trace, "done_deferred")
    assert deferred["reds"] == [delivered["receipt_id"]] == [reshown["receipt_id"]]
    assert trace.events.index(delivered) < trace.events.index(deferred) < trace.events.index(reshown)
    at_done = _decoupled_done(trace)
    assert at_done["open_ids"] == []
    assert _result(trace.run_dir) == "SUBMITTED", trace.output
    _assert_repaired_delivery(trace, scenario)


@pytest.mark.host_sandbox
def test_on_refuses_both_done_calls_until_the_delivered_red_is_repaired(tmp_path):
    # Let an early submit reach the receipt assertions on an older engine.
    after_refusals = [{**step, "required": False} for step in (REPAIR, SUITE, DONE)]
    scenario = _red_then(
        tmp_path, "on", DONE, DONE, *after_refusals, starter=SIGNED_SUM_BUG, apply_changes=True
    )
    trace = enginecheck.run(scenario, tmp_path / "run")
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
    _assert_repaired_delivery(trace, scenario)


@pytest.mark.host_sandbox
def test_repair_to_parent_does_not_export_the_superseded_witness_red(tmp_path):
    starter = "return a + b"
    rewind = _step(
        "str_replace", path="pkg/core.py", old_str=EDIT["arguments"]["new_str"], new_str=starter,
    )
    scenario = _red_then(tmp_path, "on", DONE, rewind, SUITE, DONE, starter=starter, apply_changes=True)
    trace = enginecheck.run(scenario, tmp_path / "run")
    deferred, = _events(trace, "done_deferred")
    assert deferred["reds"]
    assert _events(trace, "witness_repair_verified")
    assert _decoupled_done(trace)["open_ids"] == []
    assert not _events(trace, "done_submission_stored")
    assert _result(trace.run_dir) != "SUBMITTED"
    assert any(row["reason"] == "no_product_edit" for row in _events(trace, "final_product_no_candidate"))
    assert (trace.repo / "pkg/core.py").read_bytes() == scenario.files["pkg/core.py"]
    authored, = _events(trace, "blind_witness_authored")
    assert not (trace.repo / authored["path"]).exists()
    summary = json.loads((trace.run_dir / "summary.json").read_bytes())
    assert summary.get("applied_in_place", []) == []
    assert (trace.run_dir / "final.diff").read_bytes() == b""
    assert summary["candidate_files_written"] == []
    receipt, = delivery_events(trace.run_dir)
    assert receipt["selection_reason"] == "last_green"
    assert receipt["check_receipt_id"]
    assert receipt["diff_bytes"] == 0


# --- decoupled off ----------------------------------------------------------------

@pytest.mark.host_sandbox
@pytest.mark.parametrize("tree", ["before", "after"])
def test_off_refuses_while_red_and_accepts_the_repair(tmp_path, tmp_path_factory, monkeypatch, tree):
    base = _use_base(monkeypatch, tmp_path, tmp_path_factory) if tree == "before" else None
    starter = SIGNED_SUM_BUG if tree == "after" else "return a + b"
    scenario = _red_then(
        tmp_path, "off", DONE, REPAIR, SUITE, DONE, base=base, starter=starter, apply_changes=tree == "after"
    )
    trace = enginecheck.run(scenario, tmp_path / "run")
    assert trace.exit_code == 0, trace.output
    assert _events(trace, "witness_red_delivered")
    assert not _events(trace, "done_deferred")
    assert len(_events(trace, "done_submit_requested")) == 1
    if tree == "before":
        assert _index(trace, "spec_obligation_gate_refused") < _index(trace, "done_submit_requested")
    else:
        refusal, = [i for i, body in enumerate(trace.requests) if _has_witness_refusal(body)]
        assert refusal < len(trace.requests) - 1
        assert _index(trace, "witness_red_delivered") < _index(trace, "witness_repair_verified")
        assert _index(trace, "witness_repair_verified") < _index(trace, "done_submit_requested")
    assert _result(trace.run_dir) == "SUBMITTED", trace.output
    if tree == "after":
        _assert_repaired_delivery(trace, scenario)


# Only the old atom header in f85de6e6 carries the witness tree revision.
_RED_HEADER = re.compile(
    r"(\[generated check, failing(?:, previously passing)?\] obligation=\S+ node=\S+)"
    r"( revision=sha256:[0-9a-f]{64})$",
    re.MULTILINE,
)


def _shift_overlay(line: str, revisions: list[tuple[int, int]]) -> str:
    overlay = json.loads(line)
    order = overlay.get("order")
    if not isinstance(order, dict):
        return line

    def shifted(offset: int) -> int:
        return offset - sum(end - start for start, end in revisions if end <= offset)

    if isinstance(order.get("prefix_length"), int):
        order["prefix_length"] = shifted(order["prefix_length"])
    for move in order.get("moved", ()):
        for key in ("start", "end"):
            if isinstance(move.get(key), int):
                move[key] = shifted(move[key])
    return json.dumps(overlay, separators=(",", ":"), ensure_ascii=False)


def _with_current_witness_header(request: bytes) -> bytes:
    for message in json.loads(request)["messages"]:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        revisions = [match.span(2) for match in _RED_HEADER.finditer(content)]
        if not revisions:
            continue
        stripped = _RED_HEADER.sub(r"\1", content)
        projected = "\n".join(
            _shift_overlay(line, revisions) if line.startswith('{"fields":') else line
            for line in stripped.split("\n")
        )
        old_wire = json.dumps(content).encode()
        new_wire = json.dumps(projected).encode()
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


def test_legacy_witness_projection_only_shifts_offsets_past_complete_revisions():
    header = "[generated check, failing] obligation=O1 node=tests/test_o1.py::test_o1"
    token = " revision=sha256:" + "a" * 64
    unrelated = f"[read page] obligation=O1 node=file{token}\n{header}{token}0"

    def wire(revision: str) -> bytes:
        first = header + revision + "\n"
        text = first + header + revision + "\n" + unrelated
        order = {"prefix_length": len(text), "moved": [{"start": len(first), "end": len(first) + len(header)}]}
        overlay = json.dumps({"fields": [], "order": order}, separators=(",", ":"))
        return json.dumps({"messages": [{"content": text + "\n" + overlay}]}).encode()

    assert _with_current_witness_header(wire(token)) == wire("")


@pytest.mark.host_sandbox
def test_off_refuses_every_done_while_red_and_matches_before(tmp_path, tmp_path_factory, monkeypatch):
    traces = []
    base = pinned_tree(BASE, tmp_path_factory)
    # The coupled gate last shipped in 0.12.8. Keep its original byte-level comparison.
    coupled_release = pinned_tree("3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f", tmp_path_factory)
    for label, source in (("before", base), ("after", coupled_release)):
        _child_tree(monkeypatch, source, tmp_path / label / "tree", module="kernel_done_deferral", extra="")
        scenario = _red_then(tmp_path / label, "off", DONE, DONE, DONE, DONE,
                             base=source)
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

@pytest.mark.host_sandbox
def test_incomplete_witness_refuses_each_done_in_the_current_solver_wire(tmp_path):
    trace = enginecheck.run(_red_then(tmp_path, "off", DONE, DONE, DONE, DONE), tmp_path / "run")
    assert _events(trace, "witness_red_delivered")[0]["obligation_id"] == "O1"
    assert not _events(trace, "done_deferred")
    assert not _events(trace, "done_submit_requested")
    assert not _events(trace, "witness_repair_verified")
    assert all(_has_witness_refusal(request) for request in trace.requests[-4:])
    assert _result(trace.run_dir) == "RESPONSE_BUDGET_EXHAUSTED", trace.output
