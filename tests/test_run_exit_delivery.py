"""Every engine stop exports the host-selected candidate before returning or unwinding."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest
from _journal import delivery_events
from kernel_bridge_evidence import CandidateDelivery, retained_green_receipt

from stateframe import best_checkpoint, runner, workcopy
from stateframe.endpoint import Endpoint
from stateframe.scripted_endpoint import Script, serve


def _receipt(run: Path) -> dict:
    receipt, = delivery_events(run)
    assert receipt["kind"] == "delivery_receipt"
    assert receipt["fact_owner"] == "HOST"
    return receipt


@pytest.fixture
def delivery_run(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "value.py").write_text("VALUE = 'starter'\n")
    options = runner.RunOptions(
        repo=repo, task="Update value.py.", run_dir=tmp_path / "run",
        endpoint=Endpoint.from_args("http://127.0.0.1:8080/v1", "scripted", None),
        target="value.py", edit_paths=["value.py"], runner_kind="generic",
        check_source="none", protect_tests="all", keep_checkpoints=True, keep_run_env=True,
        no_project_hooks=True,
    )
    options._test_python = sys.executable
    run, work, spec = runner.prepare(options, printer=lambda _line: None)
    spec["best_checkpoint"] = "off"
    expected_work = workcopy.create(repo, tmp_path / "expected")
    (expected_work.copy / "value.py").write_text("VALUE = 'selected'\n")
    expected_diff = workcopy.unified_diff(expected_work).encode()
    selections = []

    def select(captures, exit_reason):
        selections.append(exit_reason)
        assert [capture["revision"] for capture in captures] == ["0000.json", "0001.json", "0002.json"]
        assert [capture["edited"] for capture in captures] == [False, True, True]
        return "0001.json", "latest_collecting"

    monkeypatch.setattr(best_checkpoint, "select_delivery", select, raising=False)

    def capture_edits():
        folder = run / "worker" / "candidates"
        folder.mkdir(parents=True, exist_ok=True)
        for index, value in enumerate(("starter", "selected", "newer")):
            encoded = base64.b64encode(f"VALUE = {value!r}\n".encode()).decode()
            (folder / f"{index:04d}.json").write_text(json.dumps({"files_base64": {"value.py": encoded}}))

    def execute():
        return runner._execute(options, 0.0, lambda _line: None, run, work, spec)

    def assert_delivered(reason, selection_reason="latest_collecting", check_receipt_id=None):
        diff = (run / "final.diff").read_bytes()
        assert diff and diff == expected_diff
        assert selections == [reason]
        receipt = _receipt(run)
        assert receipt["exit_reason"] == reason
        assert receipt["revision"] == "0001.json"
        assert receipt["selection_reason"] == selection_reason
        assert receipt["check_receipt_id"] == check_receipt_id
        assert receipt["receipt_id"]
        assert receipt["diff_bytes"] == len(diff)
        assert (repo / "value.py").read_text() == "VALUE = 'starter'\n"

    return capture_edits, execute, assert_delivered, selections


@pytest.mark.parametrize(("result", "code", "reason"), [
    pytest.param("RESPONSE_BUDGET_EXHAUSTED", 0, "budget_exhausted", id="6-response-budget"),
    pytest.param("DEADLINE_EXCEEDED", 0, "deadline", id="7-engine-deadline"),
    pytest.param(None, 124, "deadline", id="7-watchdog-deadline"),
    pytest.param("USER_LIMIT_REACHED", 0, "turn_limit", id="7-turn-limit"),
    pytest.param("BLOCKED", 0, "blocked", id="blocked"),
    pytest.param("ENGINE_ERROR", 2, "crash", id="8-child-error"),
])
def test_run_terminal_delivers_selected_diff(delivery_run, monkeypatch, result, code, reason):
    capture_edits, execute, assert_delivered, _ = delivery_run

    def drive(run: Path, *_args):
        capture_edits()
        if result is not None:
            (run / "engine-result.json").write_text(json.dumps({"result": {"result": result}}))
        return code

    monkeypatch.setattr(runner, "drive", drive)
    execute()
    assert_delivered(reason)


@pytest.mark.parametrize(("error", "reason"), [
    pytest.param(runner.RunDeadlineExceeded("hard wall"), "deadline", id="7-host-deadline"),
    pytest.param(RuntimeError("mid-run failure"), "crash", id="8-host-exception"),
])
def test_run_unwind_delivers_selected_diff(delivery_run, monkeypatch, error, reason):
    capture_edits, execute, assert_delivered, _ = delivery_run

    def drive(*_args):
        capture_edits()
        raise error

    monkeypatch.setattr(runner, "drive", drive)
    with pytest.raises(type(error)) as stopped:
        execute()
    assert stopped.value is error
    assert_delivered(reason)


@pytest.mark.parametrize(("steps", "reason"), [(2, "budget_exhausted"), (5, "turn_limit")])
def test_response_budget_reason_checks_whether_the_turn_cap_was_reached(steps, reason):
    terminal = {"result": "RESPONSE_BUDGET_EXHAUSTED", "steps": steps}
    assert runner._delivery_exit_reason(terminal, 0, None, max_turns=5) == reason


def test_watchdog_uses_public_pass_retained_before_terminal_mirror(delivery_run, tmp_path, monkeypatch):
    _, execute, assert_delivered, selections = delivery_run
    root = tmp_path / "worker-tree"
    root.mkdir()
    value = root / "value.py"
    starter = "VALUE = 'starter'\n"
    value.write_text(starter)

    def drive(run, *_args):
        delivery = CandidateDelivery(str(run / "worker" / "candidates"), {
            "path": value.name, "files": {value.name: {}}, "parent_src": starter,
        })
        delivery.capture(root, 0)
        value.write_text("VALUE = 'selected'\n")
        delivery.remember(root, ("public-pass",), 1)
        value.write_text("VALUE = 'newer'\n")
        delivery.capture(root, 2)
        return 124

    def select(captures, exit_reason):
        selections.append(exit_reason)
        green, = [capture for capture in captures if capture["receipt_id"] == "public-pass"]
        return green["revision"], "last_green"

    monkeypatch.setattr(runner, "drive", drive)
    monkeypatch.setattr(best_checkpoint, "select_delivery", select, raising=False)
    execute()
    assert_delivered("deadline", "last_green", "public-pass")


def test_retained_public_pass_is_bound_to_candidate_bytes(tmp_path):
    root = tmp_path / "worker-tree"
    root.mkdir()
    value = root / "value.py"
    value.write_text("VALUE = 2\n")
    captures = tmp_path / "run" / "worker" / "candidates"
    delivery = CandidateDelivery(str(captures), {
        "path": value.name, "files": {value.name: {}}, "parent_src": "VALUE = 1\n",
    })

    delivery.remember(root, ("public-pass",), 1)
    capture = captures / "0000.json"
    assert retained_green_receipt(capture) == "public-pass"
    capture.write_text("{}")

    with pytest.raises(ValueError, match="does not match its capture"):
        retained_green_receipt(capture)


@pytest.mark.parametrize("score_captures", [False, True])
@pytest.mark.parametrize(
    ("checked", "expected_revision", "expected_files", "expected_reason", "expected_receipt"),
    [
        (("edit", "return"), "0002.json", {}, "last_green", "return"),
        (("edit",), "0001.json", {"value.py": b"VALUE = 2\n"}, "last_green", "edit"),
        (("starter",), "0001.json", {"value.py": b"VALUE = 2\n"}, "latest_collecting", None),
    ],
)
def test_run_exit_orders_green_captures_by_when_the_check_ran(
        tmp_path, monkeypatch, score_captures, checked, expected_revision,
        expected_files, expected_reason, expected_receipt):
    monkeypatch.setenv("STATEFRAME_WORKSPACE_OBJECTS", "off")
    repo = tmp_path / "repo"
    repo.mkdir()
    value = repo / "value.py"
    starter = "VALUE = 1\n"
    value.write_text(starter)
    run = tmp_path / "run"
    work = workcopy.create(repo, tmp_path / "workspace")
    delivery = CandidateDelivery(str(run / "worker" / "candidates"), {
        "path": value.name, "files": {value.name: {}}, "parent_src": starter,
    })

    def capture(label, changed):
        if label in checked:
            delivery.remember(work.copy, (label,), changed)
        else:
            delivery.capture(work.copy, 0)

    capture("starter", 0)
    candidate_path = work.copy / value.name
    candidate_path.write_text("VALUE = 2\n")
    capture("edit", 1)
    candidate_path.write_text(starter)
    capture("return", 0)
    delivery.publish(work.copy, 0, accepted=False)

    assert runner._select_run_exit_candidate(
        run, work, {"best_checkpoint": "on"}, {}, "budget_exhausted", lambda _: None,
        test_runner=None, score_captures=score_captures,
    ) == (expected_files, expected_revision, expected_reason, expected_receipt)


@pytest.mark.host_sandbox
def test_composed_turn_limit_delivers_the_last_applied_edit(tmp_path, monkeypatch):
    from test_best_checkpoint import _e2e_profile

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "value.py").write_text("VALUE = 1\n")
    (repo / "test_value.py").write_text("from value import VALUE\ndef test_value(): assert VALUE == 2\n")
    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [{
        "tool": "str_replace", "required": True,
        "arguments": {"path": "value.py", "old_str": "VALUE = 1", "new_str": "VALUE = 2"},
    }]})
    run = tmp_path / "run"

    def select(captures, exit_reason):
        assert exit_reason == "turn_limit"
        return captures[-1]["revision"], "latest_collecting"

    if not hasattr(best_checkpoint, "select_delivery"):
        monkeypatch.setattr(best_checkpoint, "select_delivery", select, raising=False)
    server = serve(script)
    try:
        runner.run(runner.RunOptions(
            repo=repo, run_dir=run, task="Set VALUE to two in value.py.", max_turns=1,
            profile=str(_e2e_profile(tmp_path)), protect_tests="all", test_python=sys.executable,
            endpoint=Endpoint.from_args(f"http://127.0.0.1:{server.server_port}/v1", "scripted", None),
        ), printer=lambda _line: None)
    finally:
        server.shutdown()
        server.server_close()
    script.assert_consumed()
    diff = (run / "final.diff").read_bytes()
    assert b"-VALUE = 1\n+VALUE = 2\n" in diff
    receipt = _receipt(run)
    assert receipt["exit_reason"] == "turn_limit"
    assert receipt["revision"]
    assert receipt["diff_bytes"] == len(diff)


def test_budget_exhaustion_with_the_real_selection_rule_never_delivers_the_starter(tmp_path, monkeypatch):
    """Integration: the runner's capture records must speak select_delivery's field names (index, green,
    unscorable). With unscored captures and no green, a budget-exhausted run delivers the newest edited
    tree; a mismatch made every record look like the starter and shipped an empty final.diff."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "value.py").write_text("VALUE = 'starter'\n")
    options = runner.RunOptions(
        repo=repo, task="Update value.py.", run_dir=tmp_path / "run",
        endpoint=Endpoint.from_args("http://127.0.0.1:8080/v1", "scripted", None),
        target="value.py", edit_paths=["value.py"], runner_kind="generic",
        check_source="none", protect_tests="all", keep_checkpoints=True, keep_run_env=True,
        no_project_hooks=True,
    )
    options._test_python = sys.executable
    run, work, spec = runner.prepare(options, printer=lambda _line: None)
    spec["best_checkpoint"] = "off"
    expected_work = workcopy.create(repo, tmp_path / "expected")
    (expected_work.copy / "value.py").write_text("VALUE = 'newer'\n")
    expected_diff = workcopy.unified_diff(expected_work).encode()

    def drive(run_dir: Path, *_args):
        folder = run_dir / "worker" / "candidates"
        folder.mkdir(parents=True, exist_ok=True)
        for index, value in enumerate(("starter", "selected", "newer")):
            encoded = base64.b64encode(f"VALUE = {value!r}\n".encode()).decode()
            (folder / f"{index:04d}.json").write_text(json.dumps({"files_base64": {"value.py": encoded}}))
        (run_dir / "engine-result.json").write_text(
            json.dumps({"result": {"result": "RESPONSE_BUDGET_EXHAUSTED"}}))
        return 0

    monkeypatch.setattr(runner, "drive", drive)
    runner._execute(options, 0.0, lambda _line: None, run, work, spec)
    diff = (run / "final.diff").read_bytes()
    assert diff and diff == expected_diff
    receipt = _receipt(run)
    assert receipt["exit_reason"] == "budget_exhausted"
    assert receipt["revision"] == "0002.json"
    assert receipt["selection_reason"] == "latest_collecting"


def test_public_green_delivery_hashes_a_matching_capture_record(tmp_path):
    """The retained-green check must hash the capture it names; a missing import crashed it at run exit."""
    from kernel_bridge_evidence import delivery_record
    from stateframe.workcopy import _hash_file

    folder = tmp_path / "worker" / "candidates"
    folder.mkdir(parents=True)
    capture = folder / "0003.json"
    capture.write_text(json.dumps({"files_base64": {}}))
    delivery_record(capture).write_text(json.dumps({
        "capture": capture.name, "capture_sha256": _hash_file(capture),
        "receipt_id": "check-receipt:abc", "retained_capture": capture.name,
    }))
    assert best_checkpoint._public_green_delivery(capture) == ("check-receipt:abc", capture.name)


def test_a_scoring_crash_still_delivers_the_newest_edited_capture(tmp_path, monkeypatch):
    """An unexpected scoring error at run exit falls back to unscored selection instead of escaping with
    no selection, which shipped the starter and an empty final.diff on a budget-exhausted run."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "value.py").write_text("VALUE = 'starter'\n")
    options = runner.RunOptions(
        repo=repo, task="Update value.py.", run_dir=tmp_path / "run",
        endpoint=Endpoint.from_args("http://127.0.0.1:8080/v1", "scripted", None),
        target="value.py", edit_paths=["value.py"], runner_kind="generic",
        check_source="none", protect_tests="off", keep_checkpoints=True, keep_run_env=True,
        no_project_hooks=True,
    )
    options._test_python = sys.executable
    run, work, spec = runner.prepare(options, printer=lambda _line: None)
    spec["best_checkpoint"] = "on"
    expected_work = workcopy.create(repo, tmp_path / "expected")
    (expected_work.copy / "value.py").write_text("VALUE = 'newer'\n")
    expected_diff = workcopy.unified_diff(expected_work).encode()

    def explode(*_args, **_kwargs):
        raise NameError("simulated scoring defect")

    monkeypatch.setattr(best_checkpoint, "choose", explode)
    monkeypatch.setattr(best_checkpoint, "_public_green_delivery", explode)

    def drive(run_dir: Path, *_args):
        folder = run_dir / "worker" / "candidates"
        folder.mkdir(parents=True, exist_ok=True)
        for index, value in enumerate(("starter", "selected", "newer")):
            encoded = base64.b64encode(f"VALUE = {value!r}\n".encode()).decode()
            (folder / f"{index:04d}.json").write_text(json.dumps({"files_base64": {"value.py": encoded}}))
        (run_dir / "engine-result.json").write_text(
            json.dumps({"result": {"result": "RESPONSE_BUDGET_EXHAUSTED"}}))
        return 0

    monkeypatch.setattr(runner, "drive", drive)
    runner._execute(options, 0.0, lambda _line: None, run, work, spec)
    diff = (run / "final.diff").read_bytes()
    assert diff and diff == expected_diff
    receipt = _receipt(run)
    assert receipt["revision"] == "0002.json"
    assert receipt["selection_reason"] == "latest_collecting"


def test_run_exit_never_selects_a_scored_capture_with_an_import_error(tmp_path, monkeypatch):
    """Scored report rows mark import failures with import_error, not clean. The host must pass that
    through, or the rule's clean default ships the newest capture even though it cannot import."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "value.py").write_text("VALUE = 'starter'\n")
    options = runner.RunOptions(
        repo=repo, task="Update value.py.", run_dir=tmp_path / "run",
        endpoint=Endpoint.from_args("http://127.0.0.1:8080/v1", "scripted", None),
        target="value.py", edit_paths=["value.py"], runner_kind="generic",
        check_source="none", protect_tests="off", keep_checkpoints=True, keep_run_env=True,
        no_project_hooks=True,
    )
    options._test_python = sys.executable
    run, work, spec = runner.prepare(options, printer=lambda _line: None)
    spec["best_checkpoint"] = "on"
    expected_work = workcopy.create(repo, tmp_path / "expected")
    (expected_work.copy / "value.py").write_text("VALUE = 'selected'\n")
    expected_diff = workcopy.unified_diff(expected_work).encode()

    def report(*_args, **_kwargs):
        rows = [
            {"index": 0, "capture": "0000.json", "parse_ok": True, "parse_error": None, "import_error": None,
             "export_error": None, "skipped": "baseline not needed: a capture is clean", "unscorable": False,
             "tests_kept": None, "originals_passed": 0, "new_tests_passed": 0, "score": [True, False, 0, 0, 0]},
            {"index": 1, "capture": "0001.json", "parse_ok": True, "parse_error": None, "import_error": None,
             "export_error": None, "skipped": None, "unscorable": False,
             "tests_kept": None, "originals_passed": 0, "new_tests_passed": 0, "score": [True, False, 0, 0, 0]},
            {"index": 2, "capture": "0002.json", "parse_ok": True, "parse_error": None,
             "import_error": "NameError: name 'missing' is not defined", "export_error": None, "skipped": None,
             "unscorable": False, "tests_kept": None, "originals_passed": 0, "new_tests_passed": 0,
             "score": [False, False, 0, 0, 0]},
        ]
        return None, None, {"chosen": 1, "reason": "newest capture 1 is clean and scores best",
                            "delivery": "latest_collecting", "candidates": rows}

    monkeypatch.setattr(best_checkpoint, "choose", report)
    monkeypatch.setattr(best_checkpoint, "_public_green_delivery", lambda _path: None)
    monkeypatch.setattr(best_checkpoint, "write_report", lambda *_args: None)
    monkeypatch.setattr(best_checkpoint, "summary_line", lambda _report: "")

    def drive(run_dir: Path, *_args):
        folder = run_dir / "worker" / "candidates"
        folder.mkdir(parents=True, exist_ok=True)
        for index, value in enumerate(("VALUE = 'starter'\n", "VALUE = 'selected'\n",
                                       "VALUE = missing\n")):
            encoded = base64.b64encode(value.encode()).decode()
            (folder / f"{index:04d}.json").write_text(json.dumps({"files_base64": {"value.py": encoded}}))
        (run_dir / "engine-result.json").write_text(
            json.dumps({"result": {"result": "RESPONSE_BUDGET_EXHAUSTED"}}))
        return 0

    monkeypatch.setattr(runner, "drive", drive)
    runner._execute(options, 0.0, lambda _line: None, run, work, spec)
    assert (run / "final.diff").read_bytes() == expected_diff
    receipt = _receipt(run)
    assert receipt["revision"] == "0001.json"
    assert receipt["selection_reason"] == "latest_collecting"
