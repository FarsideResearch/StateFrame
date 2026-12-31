"""The finish panel shows every failing generated check once and lets an informed done through."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import kernel_done_deferral as done
import kernel_done_open_obligations as open_obligations
import kernel_finish_panel as panel
import kernel_requirement_recheck as recheck
import kernel_witness_execution as execution
import pytest
from kernel_first_green_disclosure import carry_witness_reds, settle_witness_reds

START = "def total(rows):\n    return 0\n"
CHANGED = "def total(rows):\n    return sum(rows)\n"


class Bed:
    """A real rail and workspace with scripted receipts."""

    def __init__(self, tmp_path, monkeypatch, idents=("O1", "O2")):
        for switch in ("SPEC_WITNESSES", "WITNESS_DECOUPLED", "DONE_DEFERRAL", "FOCUSED_RED", "FINISH_PANEL"):
            monkeypatch.setenv("STATEFRAME_" + switch, "on")
        monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
        self.green = True
        monkeypatch.setattr(recheck, "_green_now", lambda runtime: self.green)
        self.root = tmp_path / "repo"
        self.root.mkdir()
        self.frozen = tmp_path / "frozen"
        self.frozen.mkdir()
        (self.root / "app.py").write_text(CHANGED)
        self.state = {"revision": "r1", "sources": {}, "delivered": {}, "witness_lines": {}, "receipts": []}
        self.rail = {"witness_execution": self.state, "witness_frozen": {}, "spec_obligations": {
            "obligations": [{"id": ident, "obligation": f"Rule {ident} of the task."} for ident in idents]}}
        self.events: list[tuple[str, dict]] = []
        journal = SimpleNamespace(emit=lambda kind, **fields: self.events.append((kind, fields)),
                                  records=lambda rebuild=False: [])
        self.runtime = SimpleNamespace(_blind_witness_state=self.rail, journal=journal,
                                       _finish_panel_sources=(self.root, {"app.py": START}, frozenset()))
        for ident in idents:
            self.source(ident, f"import app\n\n\ndef test_{ident}():\n"
                               "    value = app.total([1])\n\n    assert value == 3\n")
        self.fail(*idents)

    def source(self, ident, code):
        path = self.frozen / f"{ident}.py"
        path.write_text(code)
        digest = hashlib.sha256(code.encode()).hexdigest()
        self.rail["witness_frozen"][ident] = {"frozen": str(path), "sha256": digest}
        self.state["sources"][ident] = {"path": f"tests/_witness/test_W_{ident}.py", "sha256": digest}

    def fail(self, *idents, revision="r1", source=None):
        fields = {} if source is None else {"source": source}
        self.state["revision"] = revision
        self.state["receipts"] = [asdict(execution.WitnessVerdict(
            ident, f"tests/_witness/test_W_{ident}.py::test_{ident}", revision, "product_red",
            f"AssertionError: assert 1 == 3 for {ident}", ident + revision, **fields)) for ident in idents]
        self.state["witness_lines"] = {ident + revision: 7 for ident in idents}

    def request(self, name="q1", *, deliver=True):
        messages = [{"role": "user", "content": "task"}]
        reds = carry_witness_reds(self.runtime, messages, call_purpose="ORDINARY")
        text = "\n".join(row["content"] for row in messages[1:])
        body = {"messages": messages if deliver else messages[:1]}
        settle_witness_reds(self.runtime, self.runtime.journal, reds, json.dumps(body).encode(), body, name)
        return text

    def done(self):
        return done.decide(self.runtime, self.runtime.journal)

    def kinds(self):
        return [kind for kind, _ in self.events]


@pytest.fixture
def bed(tmp_path, monkeypatch):
    return Bed(tmp_path, monkeypatch)


def test_every_failure_is_listed_with_requirement_code_and_result(bed):
    text = bed.request()
    for ident in ("O1", "O2"):
        assert f'- {ident} for "Rule {ident} of the task."' in text
        assert f"def test_{ident}():" in text
        assert f"assert 1 == 3 for {ident}" in text
    assert "2 fail on this code" in text
    assert "other generated check" not in text
    assert "tests/_witness" not in text, "a path would send the solver to files it does not need"
    assert text.count("# <== fails here") == 2


def test_own_changes_are_shown_and_tied_to_the_source(bed):
    text = bed.request()
    assert "-    return 0" in text and "+    return sum(rows)" in text
    assert "already contains these changes" in text


def test_done_passes_once_every_failure_was_delivered(bed):
    bed.request()
    assert bed.done() is None
    released = dict(bed.events)["finish_panel_released_done"]
    assert released["ids"] == ["O1", "O2"]


def test_done_before_delivery_is_deferred_once_and_then_shown(bed):
    assert bed.done()["reds"] == ["O1r1", "O2r1"]
    assert "This is every failure the host has found" in bed.request()
    assert not execution.red_reshow_pending(bed.rail)
    assert bed.done() is None


def test_a_block_that_never_reaches_the_wire_defers_only_once(bed):
    bed.request(deliver=False)
    assert "witness_red_shed" in bed.kinds() and "finish_panel_shown" not in bed.kinds()
    assert bed.done() is not None
    bed.request("q2", deliver=False)
    assert bed.done() is None


def test_a_new_revision_needs_its_own_delivery(bed):
    bed.request()
    assert bed.done() is None
    (bed.root / "app.py").write_text(CHANGED + "\n\nLIMIT = 3\n")
    bed.fail("O2", revision="r2")
    assert bed.done()["reds"] == ["O2r2"]


def test_a_changed_receipt_at_one_revision_cannot_defer_forever(bed):
    # Receipt ids hash the failure text, which can hold a memory address.
    bed.request()
    refused = 0
    for attempt in range(5):
        for row in bed.state["receipts"]:
            row["receipt_id"] = f"{row['obligation_id']}-{attempt}"
        refused += bed.done() is not None
    assert refused == 1


def _regressed(bed, *own):
    """Every open failure is in the ledger's regressed map; only ``own`` passed before."""
    bed.state["regressed"] = {row["receipt_id"]: "r0" for row in bed.state["receipts"]}
    bed.state["passed"] = {f"tests/_witness/test_W_{ident}.py::test_{ident}": "r0" for ident in own}


def test_a_generated_check_that_passed_before_comes_first_and_does_not_hold_a_run_open(bed):
    _regressed(bed, "O2")
    assert bed.done()["reds"] == ["O1r1", "O2r1"]
    text = bed.request()
    assert text.index('- O2 (passed on your earlier code) for "Rule O2') < text.index('- O1 for "Rule O1')
    assert "def test_O2():" in text and "assert 1 == 3 for O2" in text
    assert "done is available now" in text and "done is refused" not in text
    assert "O2 (passed on your earlier code), O1." in panel.brief(text)
    assert bed.done() is None


def test_breaking_a_project_check_does_not_turn_other_failures_into_blockers(bed):
    # The ledger labels every later failure as regressed once a change broke a project check.
    _regressed(bed)
    text = bed.request()
    assert "done is available now" in text and "passed on your earlier code" not in text
    assert bed.done() is None


def test_hard_failures_always_hold_done(bed):
    bed.fail("O1", source="visible_regression")
    text = bed.request()
    assert "done is refused while these fail" in text and "done is available" not in text
    for number in range(3):
        assert bed.done()["reds"] == ["O1r1"], number
        bed.request(f"again-{number}")
    assert panel.submission_view(bed.runtime) is None


def test_no_failures_still_says_that_done_is_available(bed):
    bed.fail()
    text = bed.request()
    assert "done is available now and submits this code" in text and "extra checks" not in text
    assert "finish_panel_shown" in bed.kinds()
    assert panel.shown_at_current_revision(bed.runtime)


def test_red_project_checks_show_the_diff_and_no_finish_status(bed):
    bed.green = False
    text = panel.build(bed.runtime)
    assert "+    return sum(rows)" in text.text and "done is" not in text.text
    assert not text.complete and text.listed == ()


def test_unchanged_product_has_no_panel(bed):
    (bed.root / "app.py").write_text(START)
    assert panel.build(bed.runtime) is None


def test_no_blank_line_splits_the_block_and_equal_state_gives_equal_bytes(bed):
    first = panel.build(bed.runtime).text
    assert "\n\n" not in first and panel.is_block(first)
    assert first == panel.build(bed.runtime).text


def test_many_large_checks_stay_inside_the_budget_and_none_is_dropped(tmp_path, monkeypatch):
    idents = tuple(f"O{number}" for number in range(1, 31))
    bed = Bed(tmp_path, monkeypatch, idents)
    for ident in idents:
        lines = "".join(f"    step_{number} = app.total([{number}])\n" for number in range(30))
        bed.source(ident, f"import app\n\n\ndef test_{ident}():\n{lines}    assert step_1 == 3\n")
    built = panel.build(bed.runtime)
    assert {red.obligation_id for red in built.listed} == set(idents)
    assert all(f"- {ident} for " in built.text for ident in idents)
    assert len(built.text.encode()) < panel.CHECKS_BYTES + panel.DIFF_BYTES + 2000


def test_the_later_open_obligation_refusal_does_not_repeat_the_panel(bed, monkeypatch):
    monkeypatch.setattr(open_obligations, "_open_ids", lambda *_: ("O9",))
    bed.request()
    assert bed.done() is None
    assert open_obligations.done_open_obligations_finding(bed.runtime, True) is None
    assert ("done_open_obligations_skipped", "finish_panel_shown") in [
        (kind, fields.get("reason")) for kind, fields in bed.events]


def test_host_started_finishes_still_wait_for_every_failure(bed):
    bed.request()
    assert bed.done() is None
    assert done.has_open_reds(bed.runtime) and not done.has_pending_deferral(bed.runtime)


def test_a_failure_that_never_holds_done_is_listed_and_does_not_defer(bed):
    bed.state["receipts"][0]["not_raised"] = True
    text = bed.request(deliver=False)
    assert "- O1 for " in text and "- O2 for " in text and "2 fail on this code" in text
    assert bed.done()["reds"] == ["O2r1"]


def test_frame_permission_follows_the_same_answer(bed):
    view = panel.submission_view(bed.runtime)
    assert view.decision == "ACCEPTED_UNCERTIFIED" and view.specifics == ("O1", "O2")


def test_switch_off_keeps_the_unlimited_refusal_and_the_old_text(bed, monkeypatch):
    monkeypatch.setenv("STATEFRAME_FINISH_PANEL", "off")
    text = bed.request()
    assert panel.HEADER not in text
    assert all(bed.done()["reds"] == ["O1r1", "O2r1"] for _ in range(4))
    assert panel.STATE_KEY not in bed.rail


def test_frame_shows_no_failed_completion_before_any_attempt(bed):
    view = panel.submission_view(bed.runtime)
    frame = {"state": {"completion": {"state": "NOT_ACCEPTED"}, "done_permission": {"state": "DENY"}, "rev": 1}}
    state = panel.project(frame, view)["state"]
    assert "completion" not in state and state["done_permission"]["state"] == "ALLOW" and state["rev"] == 1
    assert frame["state"]["completion"] == {"state": "NOT_ACCEPTED"}


@pytest.mark.parametrize(("switch", "green", "calls"), [("on", True, 1), ("on", False, 0), ("off", True, 0)])
def test_project_checks_rerun_once_generated_checks_join_passing_code(bed, monkeypatch, switch, green, calls):
    import kernel_visible_refresh as refresh

    seen = []
    monkeypatch.setenv("STATEFRAME_FINISH_PANEL", switch)
    monkeypatch.setattr("kernel_gate_switches.visible_refresh_enabled", lambda: True)
    monkeypatch.setattr(refresh, "refresh", seen.append)
    panel.refresh_public_result(bed.runtime, was_green=green)
    assert seen == [bed.runtime] * calls


def test_only_files_this_run_created_count_as_new(bed):
    (bed.root / "untouched.py").write_text("x = 1\n")
    (bed.root / "fresh.py").write_text("y = 2\n")
    assert "untouched" not in panel.own_diff(bed.runtime) and "fresh" not in panel.own_diff(bed.runtime)
    bed.runtime._finish_panel_sources = (bed.root, {"app.py": START},
                                         frozenset({str(bed.root / "fresh.py"), str(bed.root / "tests/test_a.py")}))
    diff = panel.own_diff(bed.runtime)
    assert "created fresh.py" in diff and "untouched" not in diff and "test_a" not in diff


def test_a_failure_that_waits_for_its_turn_is_not_reported_as_done_available(bed, monkeypatch):
    waiting = execution.open_product_reds(bed.runtime)[1]
    monkeypatch.setattr(execution, "scheduled_product_reds",
                        lambda state: tuple(red for red in execution._product_reds(state, "scheduled")
                                            if red != waiting))
    text = panel.build(bed.runtime).text
    assert "done is refused while these fail: O2." in text and "done is available" not in text
    assert panel.submission_view(bed.runtime) is None
