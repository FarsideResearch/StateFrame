"""Requirement recheck clause modes: the issue's own numbered clauses, the own-diff, and the green-check trigger."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/stateframe/engine"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernel_requirement_recheck as recheck  # noqa: E402
import kernel_wire_delivery as delivery  # noqa: E402
from _journal import measurement_events  # noqa: E402
from engine_run import run_monitored  # noqa: E402
from kernel_pilot import ParentMeter  # noqa: E402

TASK = ("Add a deadline to the client. Reject zero, negative values and booleans before sending. "
        "Keep every existing call shape working.")
ISSUE = """## Requirements

1. Add a deadline to the client.
2. Reject zero, negative values and booleans before sending.
3. Keep every existing call shape working.
4. Document the new argument in the README.
"""
FALLBACK = "Make the parser strict. Reject empty input."
ON = {recheck.SWITCH: "on"}
CLAUSES = {recheck.SWITCH: "clauses"}
CLAUSES_DIFF = {recheck.SWITCH: "clauses_diff"}
GREEN_HEAD = "REQUIREMENT_RECHECK: your visible checks are green"


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, kind: str, **payload: object) -> None:
        self.events.append((kind, payload))


class _Measurement:
    def __init__(self) -> None:
        self.journal = _Journal()


def _fired(measurement) -> list:
    """Journal events other than the diagnostic green-check skips."""
    return [event for event in measurement.journal.events if event[0] != "requirement_recheck_green_skipped"]


def test_green_check_journals_each_skip_reason_once(tmp_path):
    measurement = _Measurement()
    kwargs = {"root": tmp_path, "initial_sources": {"pkg/a.py": "x = 1\n"}}
    for _ in range(3):
        recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=CLAUSES, green=False, **kwargs)
    assert measurement.journal.events == [
        ("requirement_recheck_green_skipped", {"reason": "not_green", "dispatch": False})]


def _write(root: Path, rel: str, text: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


@pytest.mark.parametrize(("used", "environ", "steps_left", "expected"), [
    pytest.param(32, CLAUSES_DIFF, 2, "budget_low", id="80-percent-used"),
    pytest.param(20, CLAUSES_DIFF, 2, "green", id="50-percent-used"),
    pytest.param(30, CLAUSES_DIFF, 2, "green", id="75-percent-used"),
    pytest.param(32, {recheck.SWITCH: "off"}, 2, None, id="switch-off"),
    pytest.param(32, CLAUSES_DIFF, 1, "budget_low", id="last-step-budget-low"),
    pytest.param(32, {**CLAUSES_DIFF, recheck.MIN_REMAINING_SHARE_ENV: "0.20"}, 2, "green", id="custom-cutoff"),
])
def test_green_check_gates_on_remaining_provider_sends(tmp_path, used, environ, steps_left, expected):
    measurement = _Measurement()
    measurement.parent = ParentMeter(attempts=1, steps=18, provider_limit=40,
                                     enforce=True, journal=_Journal())
    for _ in range(used):
        measurement.parent.admit_provider(reason="test request")
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    kwargs = {"root": tmp_path, "initial_sources": {"pkg/a.py": "x = 1\n"}}

    message = recheck.green_check(measurement, {"msg": ISSUE}, steps_left, environ=environ, green=True, **kwargs)

    if expected == "green":
        assert message is not None and "+x = 2" in message
        assert [kind for kind, _ in measurement.journal.events] == ["requirement_recheck_green"]
    else:
        assert message is None
        assert not hasattr(measurement, recheck.WIRE_TEXT)
        if expected == "budget_low":
            assert recheck.green_check(measurement, {"msg": ISSUE}, steps_left,
                                       environ=environ, green=True, **kwargs) is None
            assert recheck.closing_refusal(measurement, {"msg": ISSUE}, 2, environ=environ, **kwargs) is None
            assert measurement.journal.events == [("requirement_recheck_green_skipped", {
                "reason": "budget_low", "dispatch": False, "remaining_sends": 8, "total_sends": 40,
            })]
        else:
            assert measurement.journal.events == []


def test_mode_defaults_to_off_and_accepts_known_values_case_insensitively():
    assert recheck.mode({}) == "off"
    assert recheck.enabled({}) is False
    assert recheck.mode({recheck.SWITCH: "ON"}) == "on"
    assert recheck.mode({recheck.SWITCH: "Clauses"}) == "clauses"
    assert recheck.mode({recheck.SWITCH: " clauses_diff "}) == "clauses_diff"
    assert recheck.enabled({recheck.SWITCH: "clauses"}) is True
    with pytest.raises(ValueError):
        recheck.mode({recheck.SWITCH: "bogus"})


def test_legacy_on_refusal_is_byte_identical_to_the_sentence_checklist():
    measurement = _Measurement()
    refusal = recheck.closing_refusal(measurement, {"msg": TASK}, 10, environ=ON)
    assert refusal == recheck.render(recheck.checklist(TASK))
    assert measurement.journal.events == [("requirement_recheck_refused", {"clauses": 3, "dispatch": False})]


def test_clauses_refusal_lists_the_issue_clauses_verbatim():
    measurement = _Measurement()
    message = recheck.closing_refusal(measurement, {"msg": ISSUE}, 10, environ=CLAUSES)
    assert message is not None
    assert message.startswith("REFUSED REQUIREMENT_RECHECK")
    for number, text in enumerate(
        ["Add a deadline to the client.", "Reject zero, negative values and booleans before sending.",
         "Keep every existing call shape working.", "Document the new argument in the README."], 1):
        assert f"Clause {number}: {text}" in message
    assert "Your changes so far" not in message
    assert measurement.journal.events[0][1]["clauses"] == 4
    assert measurement.journal.events[0][1]["mode"] == "clauses"


def test_clauses_diff_refusal_shows_modified_and_created_files(tmp_path):
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    _write(tmp_path, "pkg/new.py", "y = 1\n")
    initial = {"pkg/a.py": "x = 1\n", "pkg/new.py": None}
    measurement = _Measurement()
    message = recheck.closing_refusal(measurement, {"msg": ISSUE}, 10, environ=CLAUSES_DIFF,
                                      root=tmp_path, initial_sources=initial)
    assert message is not None
    assert "Your changes so far" in message
    assert "-x = 1" in message
    assert "+x = 2" in message
    assert "created pkg/new.py" in message
    assert "Clause 1: Add a deadline to the client." in message
    assert measurement.journal.events[0][1]["diff_bytes"] > 0


def test_green_check_fires_once_on_a_green_product_change(tmp_path):
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    initial = {"pkg/a.py": "x = 1\n"}
    measurement = _Measurement()
    kwargs = {"root": tmp_path, "initial_sources": initial}

    assert recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=CLAUSES, green=False, **kwargs) is None
    assert recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=ON, green=True, **kwargs) is None
    assert recheck.green_check(measurement, {"msg": ISSUE}, 1, environ=CLAUSES, green=True, **kwargs) is None
    assert not _fired(measurement)

    message = recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=CLAUSES, green=True, **kwargs)
    assert message is not None
    assert message.startswith(GREEN_HEAD)
    assert "Clause 4: Document the new argument in the README." in message
    assert _fired(measurement) == [("requirement_recheck_green", {
        "clauses": 4, "mode": "clauses", "changed_files": 1, "diff_bytes": 0, "dispatch": False})]


def test_green_check_is_silent_when_nothing_changed(tmp_path):
    _write(tmp_path, "pkg/a.py", "x = 1\n")
    measurement = _Measurement()
    assert recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=CLAUSES_DIFF, green=True,
                               root=tmp_path, initial_sources={"pkg/a.py": "x = 1\n"}) is None
    assert not _fired(measurement)


def test_green_check_reports_the_diff_in_clauses_diff_mode(tmp_path):
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    measurement = _Measurement()
    measurement.parent = ParentMeter(attempts=1, steps=None, enforce=False)
    message = recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=CLAUSES_DIFF, green=True,
                                  root=tmp_path, initial_sources={"pkg/a.py": "x = 1\n"})
    assert message is not None and "+x = 2" in message
    assert measurement.journal.events[0][1]["diff_bytes"] > 0


def test_green_check_needs_a_snapshot_and_root(tmp_path):
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    measurement = _Measurement()
    assert recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=CLAUSES, green=True,
                               root=None, initial_sources={"pkg/a.py": "x = 1\n"}) is None
    assert recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=CLAUSES, green=True,
                               root=tmp_path, initial_sources=None) is None
    assert not _fired(measurement)


def test_green_and_refusal_share_one_check_per_run(tmp_path):
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    initial = {"pkg/a.py": "x = 1\n"}
    kwargs = {"root": tmp_path, "initial_sources": initial}

    fired_green = _Measurement()
    assert recheck.green_check(fired_green, {"msg": ISSUE}, 10, environ=CLAUSES, green=True, **kwargs) is not None
    assert recheck.closing_refusal(fired_green, {"msg": ISSUE}, 10, environ=CLAUSES, **kwargs) is None
    assert [kind for kind, _ in fired_green.journal.events] == ["requirement_recheck_green"]

    fired_refusal = _Measurement()
    assert recheck.closing_refusal(fired_refusal, {"msg": ISSUE}, 10, environ=CLAUSES, **kwargs) is not None
    assert recheck.green_check(fired_refusal, {"msg": ISSUE}, 10, environ=CLAUSES, green=True, **kwargs) is None
    assert [kind for kind, _ in fired_refusal.journal.events] == ["requirement_recheck_refused"]


def test_issue_without_numbered_list_falls_back_to_sentence_checklist():
    measurement = _Measurement()
    message = recheck.closing_refusal(measurement, {"msg": FALLBACK}, 10, environ=CLAUSES)
    assert message is not None
    assert "1. Make the parser strict" in message
    assert "2. Reject empty input" in message
    assert measurement.journal.events[0][1]["clauses"] == 2


def test_one_sentence_task_is_never_refused_in_clause_modes(tmp_path):
    measurement = _Measurement()
    assert recheck.closing_refusal(measurement, {"msg": "Fix the failing test."}, 10, environ=CLAUSES) is None
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    assert recheck.green_check(measurement, {"msg": "Fix the failing test."}, 10, environ=CLAUSES, green=True,
                               root=tmp_path, initial_sources={"pkg/a.py": "x = 1\n"}) is None
    assert not _fired(measurement)


def test_off_mode_never_fires_or_emits(tmp_path):
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    kwargs = {"root": tmp_path, "initial_sources": {"pkg/a.py": "x = 1\n"}}
    measurement = _Measurement()
    assert recheck.closing_refusal(measurement, {"msg": ISSUE}, 10, environ={}, **kwargs) is None
    assert recheck.green_check(measurement, {"msg": ISSUE}, 10, environ={}, green=True, **kwargs) is None
    assert recheck.closing_refusal(measurement, {"msg": ISSUE}, 10,
                                   environ={recheck.SWITCH: "off"}, **kwargs) is None
    assert recheck.green_check(measurement, {"msg": ISSUE}, 10,
                               environ={recheck.SWITCH: "off"}, green=True, **kwargs) is None
    assert not _fired(measurement)
    assert not hasattr(measurement, "_requirement_recheck_refusals")


# End to end through the real turn loop. Same harness as tests/test_requirement_recheck.py.

def _profile(tmp_path: Path, value: str | None) -> Path:
    document = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
    if value is not None:
        document["switches"][recheck.SWITCH] = value
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(document))
    return path


def _run(tmp_path: Path, steps: list[dict], switch: str | None, max_turns: int = 8):
    from stateframe.scripted_endpoint import Script, serve

    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("")
    (repo / "pkg/value.py").write_text("VALUE = 1\n")
    (repo / "tests/test_value.py").write_text("from pkg.value import VALUE\ndef test_value():\n    assert VALUE == 3\n")
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})
    server = serve(script)
    run = tmp_path / "run"
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Set VALUE to three in pkg/value.py. Keep the module importable. Make the tests pass.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", str(max_turns),
             "--profile", str(_profile(tmp_path, switch)), "--quiet"],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True, expected_seconds=240)
        try:
            script.assert_consumed()
        except AssertionError as error:
            raise AssertionError(f"{error}\nCLI exit {result.returncode}: {result.stdout}{result.stderr}") from error
        wire = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
        return result, run, wire
    finally:
        server.shutdown()
        server.server_close()


def _step(tool: str, **arguments: object) -> dict:
    return {"tool": tool, "required": True, "arguments": arguments}


_EDIT_AND_TEST = [_step("str_replace", path="pkg/value.py", old_str="VALUE = 1", new_str="VALUE = 3"),
                  _step("run_tests", target="tests/test_value.py")]


def _kinds(run: Path, kind: str) -> list[dict]:
    return [event for event in measurement_events(run) if event.get("kind") == kind]


def _model_exchanges(run: Path) -> list[tuple[bytes, bytes]]:
    """(request, response) pairs in send order. Failed blind-witness author calls have no response file and are skipped."""
    wire_dir = run / "wire"
    exchanges = []
    for request_path in sorted(wire_dir.glob("*.request.json")):
        response_path = wire_dir / request_path.name.replace(".request.json", ".response.json")
        if response_path.exists():
            exchanges.append((request_path.read_bytes(), response_path.read_bytes()))
    return exchanges


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", ["clauses", "clauses_diff"])
def test_e2e_clause_green_check_fires_once_right_after_the_green_edit(tmp_path, monkeypatch, mode):
    monkeypatch.setenv(recheck.SWITCH, mode)
    # The green notice uses the run's one recheck, so the first done can submit.
    result, run, wire = _run(
        tmp_path, [*_EDIT_AND_TEST, _step("done", summary="Checked every requirement.")], mode
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((run / "engine-result.json").read_text())["result"]["result"] == "SUBMITTED"
    greens = _kinds(run, "requirement_recheck_green")
    assert len(greens) == 1
    assert greens[0]["mode"] == mode
    assert greens[0]["changed_files"] == 1
    assert _kinds(run, "requirement_recheck_refused") == []
    assert not any(b"REFUSED REQUIREMENT_RECHECK" in request for request in wire)
    exchanges = _model_exchanges(run)
    carriers = [index for index, (request, _) in enumerate(exchanges) if GREEN_HEAD.encode() in request]
    assert carriers, "the green check text never reached a model request"
    first = carriers[0]
    assert first > 0 and b'"str_replace"' in exchanges[first - 1][1], (
        "the check must follow the green edit's response"
    )
    request, _ = exchanges[first]
    assert (b"Your changes so far" in request) == (mode == "clauses_diff")
    if mode == "clauses_diff":
        assert b"-VALUE = 1" in request
        assert b"+VALUE = 3" in request
    assert b"Issue requirements (numbered as in the issue)" in request
    done_indices = [index for index, (_, response) in enumerate(exchanges) if b'"done"' in response]
    assert len(done_indices) == 1 and done_indices[0] >= first, "expected exactly one done after the green notice"


@pytest.mark.host_sandbox
def test_e2e_green_check_uses_cutoff_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(recheck.SWITCH, "clauses_diff")
    monkeypatch.setenv(recheck.MIN_REMAINING_SHARE_ENV, "1")
    _result, run, wire = _run(tmp_path, [*_EDIT_AND_TEST, _step("done", summary="Finished.")], "clauses_diff")

    skips = [event for event in _kinds(run, "requirement_recheck_green_skipped") if event["reason"] == "budget_low"]
    assert len(skips) == 1
    assert 0 < skips[0]["remaining_sends"] < skips[0]["total_sends"]
    assert _kinds(run, "requirement_recheck_green") == []
    assert _kinds(run, "requirement_recheck_refused") == []
    assert not any(b"REQUIREMENT_RECHECK:" in request for request in wire)


@pytest.mark.host_sandbox
def test_e2e_on_mode_has_no_green_check_and_one_refusal_at_the_first_done(tmp_path, monkeypatch):
    monkeypatch.setenv(recheck.SWITCH, "on")
    _result, run, wire = _run(tmp_path, [*_EDIT_AND_TEST, _step("done", summary="First."),
                                         _step("done", summary="Checked every requirement.")], "on")
    assert _kinds(run, "requirement_recheck_green") == []
    assert len(_kinds(run, "requirement_recheck_refused")) == 1
    assert not any(GREEN_HEAD.encode() in request for request in wire)
    # The refusal text stays in the conversation after it is sent, so the first request carrying it must follow a done.
    exchanges = _model_exchanges(run)
    carriers = [index for index, (request, _) in enumerate(exchanges) if b"REFUSED REQUIREMENT_RECHECK" in request]
    assert carriers, "the refusal text never reached a model request"
    assert b'"done"' in exchanges[carriers[0] - 1][1], "the refusal must follow the first done"


def test_coupled_release_clause_modes_are_not_superseded_by_spec_obligations(tmp_path_factory):
    # Preserve the guard on the last release that shipped spec-obligation supersession.
    # The current loop is exercised above in both clause modes.
    from tools.pinned_tree import pinned_tree

    coupled = pinned_tree("3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f", tmp_path_factory)
    source = (coupled / "src/stateframe/engine/probes/react_repair.py").read_text()
    hook = source.index("from kernel_requirement_recheck import green_check")
    guard = source[source.rindex("\n            if ", 0, hook):hook]
    assert "_spec_model_extraction_succeeded" not in guard
    done = source.index("_spec_recheck_superseded = (")
    assert '{"clauses", "clauses_diff"}' in source[done:done + 600]


def test_fired_green_check_rides_the_next_requests_once_each(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery, "_PENDING", [])
    monkeypatch.setattr(delivery, "_CARRIED", {})
    monkeypatch.setattr(delivery, "_CARRY", [])
    monkeypatch.setattr(delivery, "_REQUEST_CONTENT", {})
    measurement = _Measurement()
    _write(tmp_path, "pkg/a.py", "x = 2\n")
    text = recheck.green_check(measurement, {"msg": ISSUE}, 10, environ=CLAUSES, green=True,
                               root=tmp_path, initial_sources={"pkg/a.py": "x = 1\n"})
    assert text is not None
    notice = getattr(measurement, recheck.WIRE_TEXT)
    suffix = {"role": "user", "content": "Newest user turn"}

    def prepare(request_id):
        messages = [suffix]
        notice.queue("requirement_recheck", request_id=request_id, journal=measurement.journal)
        delivery.append_carried(messages, request_id=request_id, call_purpose="ORDINARY",
                                newest_suffix=[suffix])
        return messages

    def settle(messages, request_id, *, submitted):
        return delivery.settle(json.dumps({"messages": messages}).encode(), request_id=request_id,
                               call_purpose="ORDINARY", journal=measurement.journal, submitted=submitted)

    first = prepare("r1")
    assert first == [{"role": "user", "content": text}, suffix]
    assert settle(first, "r1", submitted=False) == 0
    assert prepare("r1") == first
    assert notice.remaining == recheck.WIRE_REQUESTS
    for request_id in ["r1", "r2", "r3", "r4"]:
        assert settle(prepare(request_id), request_id, submitted=True) == 1
    assert prepare("r5") == [suffix]
    assert prepare("r4") == first
    assert settle(first, "r4", submitted=True) == 0
    assert notice.remaining == 0
    on_wire = [event for event in measurement.journal.events if event[0] == "requirement_recheck_on_wire"]
    assert [event[1]["request_id"] for event in on_wire] == ["r1", "r2", "r3", "r4"]
    assert [event[1]["remaining"] for event in on_wire] == [3, 2, 1, 0]


def test_clause_check_asks_for_surgical_edits_not_regeneration():
    message, _ = recheck.render_clause_check(ISSUE, trigger="green", diff="")
    assert "small targeted edit" in message
    assert "Do not replace or regenerate existing functions that already work" in message
    assert "edit every site it needs" not in message


def test_current_sources_names_a_created_python_file_and_skips_tests_and_git(tmp_path):
    _write(tmp_path, "pkg/a.py", "a = 1\n")
    _write(tmp_path, "pkg/new.py", "new = 1\n")
    _write(tmp_path, "tests/test_x.py", "x = 1\n")
    _write(tmp_path, ".git/x.py", "x = 1\n")
    current = recheck.current_sources(tmp_path, {"pkg/a.py": "a = 1\n"})
    assert current["pkg/a.py"] == "a = 1\n"
    assert current["pkg/new.py"] == "new = 1\n"
    assert "tests/test_x.py" not in current
    assert ".git/x.py" not in current
