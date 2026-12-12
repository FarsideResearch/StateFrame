"""Coverage is derived from final-wire receipts at each repair-loop boundary."""
from __future__ import annotations

import io
import json
import os
import sys
import threading
from hashlib import sha256
from types import ModuleType

import kernel_jit_clauses as jit
import kernel_jit_untouched as untouched
import kernel_requirement_recheck as recheck
import kernel_wire_delivery as delivery
import pytest
from engine_run import run_monitored
from kernel_measurement import _serialize_final_request_body, _settle_wire_delivery
from test_jit_untouched import (
    FIXTURE,
    NOTE,
    _jit_subprocess_environment,
    _measurement,
    _module,
    _wire,
    wire_state,  # noqa: F401
)
from test_jit_wire_delivery_e2e import (
    EDIT,
    FIX,
    TASK,
    _journal,
    _kind,
    _profile,
    _repo,
    _step,
)

from stateframe.engine.probes.react_repair import _jit_clause_tail

SWITCH = untouched.COVERAGE_SWITCH
MARKER = b"[CLAUSES NOT YET COVERED: "


@pytest.fixture
def coverage(monkeypatch):
    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.setitem(sys.modules, "kernel_mg_slot", None)
    monkeypatch.setattr(recheck, "_green_now", lambda _: True)


def _fire(measurement, root, trigger="green", **options):
    return untouched.fire_coverage(measurement, {}, "", root, trigger=trigger, **options)


def test_first_green_prioritizes_untouched_owner_on_real_note(coverage):
    root = FIXTURE / "repo"
    measurement = _measurement((FIXTURE / "design_note.txt").read_text())
    measurement.jit_clause_state = jit.JitState()
    measurement.jit_clause_state._fired.update({"webhook/types.py", "webhook/store.py"})
    issue = (FIXTURE / "issue.md").read_text()
    block = untouched.fire_coverage(measurement, {"msg": issue}, "", root, trigger="green")
    assert block is not None
    marker = "[CLAUSES NOT YET COVERED: webhook/worker.py]"
    worker = block.split(marker, 1)[1].split(MARKER.decode(), 1)[0]
    assert "**Clause 14: Configuration validation**" in worker
    assert block.count(MARKER.decode()) <= untouched.MAX_MODULES
    assert _fire(measurement, root) is None
    assert marker.encode() in _wire(measurement)
    assert any(kind == "jit_coverage_delivered" and fields["path"] == "webhook/worker.py"
               for kind, fields in measurement.journal.events)
    assert not delivery.pending()


def test_coverage_caps_module_count_and_fits_whole_utf8_paragraphs(tmp_path, coverage, monkeypatch):
    paths = ["alpha.py", "bravo.py", "cider.py", "delta.py"]
    notes = [f"Clause {index}: {path} emits café status." for index, path in enumerate(paths, 1)]
    for path in paths:
        _module(tmp_path, path)
    design = "\n\n".join(notes)
    expected = untouched.render([(path, [note]) for path, note in zip(paths[:3], notes[:3], strict=True)],
                                header=untouched.COVERAGE_HEADER)
    assert _fire(_measurement(design), tmp_path) == expected
    delivery.reset()
    delivery.reset_carry()
    monkeypatch.setenv(jit.BUDGET_ENV, str(len(expected.encode()) - 1))
    assert _fire(_measurement(design), tmp_path) == expected.rsplit("\n\n[", 1)[0]


@pytest.mark.parametrize("state", ["queued", "missed", "delivered"])
def test_done_uses_first_edit_receipts(tmp_path, coverage, monkeypatch, state):
    monkeypatch.setenv(jit.SWITCH, "on")
    monkeypatch.setenv(jit.TIMING_ENV, "after")
    _module(tmp_path)
    measurement = _measurement()
    _jit_clause_tail(measurement, {}, "", tmp_path, "edit", "dispatcher.py", "pass")
    receipt, = delivery.pending()
    assert not receipt.delivered
    if state == "delivered":
        assert NOTE.encode() in _wire(measurement, "edit")
        assert receipt.delivered
    elif state == "missed":
        # A header surviving folding must leave the complete block queued.
        for request in ("edit", "following-edit"):
            wire = _serialize_final_request_body(
                {"messages": [{"role": "user", "content": jit.HEADER.format(path="dispatcher.py")}]},
                measurement, request, measurement)
            _settle_wire_delivery(wire, measurement, request, submitted=True)
        assert delivery.pending() == (receipt,)
        assert receipt.misses == 2 and not receipt.delivered
    else:
        delivery.reset_carry()  # queued for an allocation that never reached the wire

    block = _fire(measurement, tmp_path, "done")
    if state == "delivered":
        assert block is None
        assert MARKER not in _wire(measurement)
        assert ("jit_coverage_skipped", {"trigger": "done", "reason": "none", "edge": untouched.EDGE,
                                         "dispatch": False}) in measurement.journal.events
    else:
        assert block and NOTE in block
        assert MARKER in _wire(measurement)
    assert _fire(measurement, tmp_path, "done") is None
    assert [kind for kind, _ in measurement.journal.events].count("jit_coverage_refused_done") == (
        0 if state == "delivered" else 1)


def test_only_the_hold_that_reached_wire_covers_its_paragraphs(tmp_path, coverage, monkeypatch):
    monkeypatch.setenv(jit.SWITCH, "on")
    monkeypatch.setenv(jit.TIMING_ENV, "before")
    _module(tmp_path)
    _module(tmp_path, "reporter.py")
    reporter = "Clause 2: the reporter logs an outcome."
    measurement = _measurement(f"{NOTE}\n\n{reporter}")
    _jit_clause_tail(measurement, {}, "", tmp_path, "edit", "dispatcher.py", "pass", hold=True)
    held = _jit_clause_tail(measurement, {}, "", tmp_path, "edit", "reporter.py", "pass", hold=True)
    abandoned, delivered = delivery.pending()
    assert abandoned.marker != delivered.marker
    _serialize_final_request_body(
        {"messages": [{"role": "user", "content": held}]}, measurement, "hold", measurement)
    assert not abandoned.delivered and delivered.delivered
    block = _fire(measurement, tmp_path, "done")
    assert block and NOTE in block and reporter not in block


def test_done_reoffers_an_unsettled_green_block(tmp_path, coverage):
    _module(tmp_path)
    measurement = _measurement()
    green = _fire(measurement, tmp_path)
    delivery.reset_carry()
    assert green and _fire(measurement, tmp_path, "done") == green
    assert _fire(measurement, tmp_path, "done") is None
    assert _wire(measurement).count(MARKER) == 1


def test_covered_green_paragraph_is_deduplicated_across_owners(tmp_path, coverage):
    _module(tmp_path)
    _module(tmp_path, "reporter.py")
    note = "Clause 1: the dispatcher and reporter record the same result."
    measurement = _measurement(note)
    block = _fire(measurement, tmp_path)
    assert block and block.count(note) == 1
    assert block.count(MARKER.decode()) == 1
    assert note.encode() in _wire(measurement, "green")
    assert _fire(measurement, tmp_path, "done") is None
    assert not delivery.pending()


def test_coverage_tracks_receipted_legacy_advisory(tmp_path, coverage, monkeypatch):
    monkeypatch.setenv(untouched.SWITCH, "on")
    _module(tmp_path)
    measurement = _measurement()
    assert untouched.fire(measurement, {}, "", tmp_path, trigger="green")
    assert NOTE.encode() in _wire(measurement, "legacy")
    assert _fire(measurement, tmp_path, "done") is None


def test_owner_membership_uses_clause_matcher(tmp_path, coverage):
    _module(tmp_path, "aggregator.py", "def \\\n    enqueue(): pass\n")
    _module(tmp_path, "reporter.py")
    incidental = "Clause 1: enqueue handles the request."
    actual = "Clause 2: the reporter emits an outcome."
    measurement = _measurement(f"{incidental}\n\n{actual}")
    assert ("aggregator.py", [incidental]) in untouched.untouched_modules(
        tmp_path, set(), measurement.design_note, "")
    block = _fire(measurement, tmp_path)
    assert block and actual in block and incidental not in block


def test_limit_can_deliver_after_green_found_no_clauses(tmp_path, coverage):
    measurement = _measurement()
    assert _fire(measurement, tmp_path) is None
    _module(tmp_path)
    assert _fire(measurement, tmp_path, "limit")
    assert NOTE.encode() in _wire(measurement)
    assert _fire(measurement, tmp_path, "limit") is None
    assert not any(kind == "jit_coverage_refused_done" for kind, _ in measurement.journal.events)


def test_coverage_skips_done_without_funded_followup(tmp_path, coverage):
    _module(tmp_path)
    measurement = _measurement()
    assert _fire(measurement, tmp_path, "done", another_turn=False) is None
    assert not delivery.pending()
    assert any(kind == "jit_coverage_skipped" and fields["reason"] == "no_turn"
               for kind, fields in measurement.journal.events)


def test_coverage_fails_open(tmp_path, coverage, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("private source details")

    monkeypatch.setattr(untouched, "_ranked_owners", fail)
    measurement = _measurement()
    assert _fire(measurement, tmp_path, "done") is None
    assert _fire(measurement, tmp_path, "done") is None
    assert measurement.journal.events == [("jit_coverage_failed", {
        "trigger": "done", "error_type": "RuntimeError", "edge": untouched.EDGE, "dispatch": False,
    })]


def test_explicit_off_matches_unset_bytes_and_events(tmp_path, monkeypatch):
    _module(tmp_path)
    results = []
    for value in (None, "off"):
        if value is None:
            monkeypatch.delenv(SWITCH, raising=False)
        else:
            monkeypatch.setenv(SWITCH, value)
        measurement = _measurement()
        for trigger in ("green", "done", "limit"):
            assert _fire(measurement, tmp_path, trigger) is None
        results.append(_wire(measurement))
        assert not measurement.journal.events and not delivery.pending()
        assert not hasattr(measurement, "_jit_coverage")
    assert results[0] == results[1] == b'{"messages": []}'


def test_switch_is_validated_and_forwarded_by_runner(monkeypatch):
    from stateframe import runner

    monkeypatch.setenv(SWITCH, "on")
    assert runner.resolve_opt_in_switches()[SWITCH] == "on"
    monkeypatch.setenv(SWITCH, "yes")
    with pytest.raises(runner.RunError, match=SWITCH):
        runner.resolve_opt_in_switches()


def test_two_allocations_preserve_bytes_hash_and_marker(tmp_path, coverage):
    _module(tmp_path)
    measurement = _measurement(NOTE.replace("retries", "retries after café status"))
    block = _fire(measurement, tmp_path)
    receipt, = delivery.pending()
    assert block
    allocated = []
    for _ in range(2):
        wire = _wire(measurement, "same-request")
        message, = json.loads(wire)["messages"]
        marker = message["content"].encode()
        allocated.append((wire, sha256(marker).hexdigest(), marker))
    assert allocated[0] == allocated[1]
    assert allocated[0][1:] == (sha256(block.encode()).hexdigest(), receipt.marker)
    assert receipt.delivered and not delivery.pending()
    assert [kind for kind, _ in measurement.journal.events].count("jit_coverage_delivered") == 1


def test_slot_offer_uses_stable_hash_and_receipts_full_block(tmp_path, coverage, monkeypatch):
    _module(tmp_path)
    slot = ModuleType("kernel_mg_slot")
    offers = []
    slot.offer = lambda **fields: offers.append(fields)
    slot.wire_marker = lambda block: block.partition("]")[0] + "]"
    monkeypatch.setitem(sys.modules, slot.__name__, slot)
    measurement = _measurement()
    block = _fire(measurement, tmp_path)
    offer, = offers
    receipt, = delivery.pending()
    assert block and offer["block"] == block
    assert offer["marker"] == "[CLAUSES NOT YET COVERED: dispatcher.py]"
    assert offer["node_hash"] == sha256(block.encode()).hexdigest()
    assert not delivery.carried_pending()
    for text in (offer["marker"], offer["block"]):
        _serialize_final_request_body({"messages": [{"role": "user", "content": text}]},
                                      measurement, text, measurement)
        assert receipt.delivered is (text == block)


@pytest.mark.host_sandbox
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="engine sandboxing is exercised on Linux")
@pytest.mark.parametrize(("case", "budget_unit"), [
    ("green", "response"),
    ("done", "response"),
    ("covered", "response"),
    ("limit", "response"),
    ("limit", "decision"),
])
def test_real_loop_coverage_boundaries(tmp_path, case, budget_unit):
    from stateframe.scripted_endpoint import Script, ThreadingHTTPServer, make_handler

    repo = _repo(tmp_path)
    _module(repo, "pkg/dispatcher.py")
    edit = {**EDIT, "new_str": FIX["new_str"]} if case == "green" else EDIT
    steps = [_step("str_replace", **edit)]
    if case == "limit":
        steps.append(_step("read", path="pkg/dispatcher.py"))
    else:
        steps.append(_step("done", summary="Finished."))
        if case == "done":
            steps.append(_step("done", summary="Reviewed the advisory."))
    note = "Clause 1: core computes the sum." if case == "covered" else NOTE
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})

    class Handler(make_handler(script)):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/v1/chat/completions" and not json.loads(raw).get("tools"):
                self._send(200, {"choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": note,
                }}]})
                return
            self.rfile = io.BytesIO(raw)
            super().do_POST()

    profile = _profile(tmp_path)
    document = json.loads(profile.read_text())
    document["switches"].update({
        SWITCH: "on", jit.SWITCH: "on" if case == "covered" else "off",
        "STATEFRAME_BUDGET_UNIT": budget_unit,
        "STATEFRAME_AUTO_VERIFY": "on" if case == "green" else "off",
        "STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE": "on" if case == "green" else "off",
    })
    profile.write_text(json.dumps(document))
    environment = _jit_subprocess_environment(tmp_path)
    run = tmp_path / "run"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    max_turns = len(steps) if case == "limit" else 10
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", str(max_turns),
             "--profile", str(profile), "--quiet"],
            env=environment, expected_seconds=240, run_dir=run,
        )
    finally:
        server.shutdown()
        server.server_close()

    expected_exit = 0 if case == "green" else 2 if budget_unit == "decision" else 1
    assert result.returncode == expected_exit, result.stdout + result.stderr
    script.assert_consumed()
    events = _journal(run)
    fired = [event["trigger"] for event in events if _kind(event) == "jit_coverage_fired"]
    assert fired == ([] if case == "covered" else [case])
    assert sum(_kind(event) == "jit_coverage_refused_done" for event in events) == int(case == "done")
    solver = [raw for raw in script.request_bytes if json.loads(raw).get("tools")]
    receipt_kind = "jit_clauses_delivered" if case == "covered" else "jit_coverage_delivered"
    delivered, = [event for event in events if _kind(event) == receipt_kind]
    on_wire = [index for index, raw in enumerate(solver) if MARKER in raw]
    if case == "covered":
        assert on_wire == []
    else:
        # The first done must return coverage on the immediately following solver request.
        # A separate completion challenge can add another solver request after delivery.
        expected_index = 2 if case == "done" else len(solver) - 1
        assert on_wire == [expected_index]
        wire_digest = "sha256:" + sha256(solver[expected_index]).hexdigest()
        request, = [row for row in events if _kind(row) == "request_body"
                    and row["payload_sha256"] == wire_digest]
        assert delivered["request_id"] == request["request_id"]
    terminal = json.loads((run / "engine-result.json").read_text())["result"]["result"]
    if case == "limit":
        assert terminal == ("STEP_BUDGET_EXHAUSTED" if budget_unit == "decision" else "RESPONSE_BUDGET_EXHAUSTED")
    else:
        assert terminal == "SUBMITTED"


def test_limit_reoffers_a_green_block_that_never_settled(tmp_path, coverage):
    # Review note: a green block that was cut or folded never settles, so its paragraphs stay
    # uncovered; the limit trigger must still deliver them instead of staying silent because
    # something was offered earlier.
    _module(tmp_path)
    measurement = _measurement()
    green = _fire(measurement, tmp_path)
    delivery.reset_carry()
    assert green
    assert _fire(measurement, tmp_path, "limit") == green
    assert _fire(measurement, tmp_path, "limit") is None


def test_edit_block_without_preamble_tracks_its_first_paragraph():
    # Review note: tracking must start after the header line, whatever precedes it.
    recorded = []

    class _Owner:
        pass

    def _track(owner, receipt, paras):
        recorded.extend(paras)

    import kernel_jit_untouched as module
    original = module.track_receipt
    module.track_receipt = _track
    try:
        os.environ[untouched.COVERAGE_SWITCH] = "on"
        jit.queue_on_wire(_Owner(), "[CLAUSES FOR pkg/a.py] header text\n\nFirst paragraph.\n\nSecond paragraph.")
    finally:
        module.track_receipt = original
        os.environ.pop(untouched.COVERAGE_SWITCH, None)
        delivery.reset()
        delivery.reset_carry()
    assert recorded[:1] == ["First paragraph."]
