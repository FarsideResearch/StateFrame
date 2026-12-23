"""A run over several test files has one result: the one of its worst file.

StateFrame checks each file on its own and keeps one receipt per file. The newest receipt belongs to
the last file, so reading it as the result of the run hides a failure in an earlier file.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from http.server import ThreadingHTTPServer
from itertools import product
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import kernel_refusal_compact as compact
import pytest
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored, sandbox_test_python, start_monitored
from fixtures.process_signals import record_identity, signal_run_verified
from kernel_check_receipts import latest_run, run_receipt_ids, run_result, task_files
from kernel_continuation_journal import ContinuationJournal
from kernel_hook_wiring import _stop_check_facts
from kernel_progress_facts import derive_host_progress_facts
from kernel_stateframe_framefit5 import _journal_truth_projection
from kernel_vacuity_sentinel import current_runtime_view, current_view
from kernel_vacuity_truth import project_journal_truth
from test_jit_wire_delivery_e2e import ROOT, _profile, _step

from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, make_handler

REVISION = "sha256:" + "a" * 64
FILES = ("tests/test_a.py", "tests/test_b.py", "tests/test_c.py")
ORDERS = [order for size in (2, 3) for order in product(("PASS", "FAIL"), repeat=size)]


def receipt(number: int, selector: str, status: str, scope: tuple[str, ...], **extra: object) -> dict[str, object]:
    return {
        "kind": "check_receipt", "receipt_id": f"receipt-{number}", "full_output_handle": f"receipt-{number}",
        "execution_id": f"run-{number}", "selector": selector, "selector_scope": list(scope), "status": status,
        "outcome": {"FAIL": "BEHAVIOR_FAIL"}.get(status, status), "exit_code": {"PASS": 0}.get(status, 1),
        "revision": REVISION, "sequence": number, "execution_complete": True, "text": f"{selector} {status}",
        "counts": {"passed": int(status == "PASS"), "failed": int(status == "FAIL")}, **extra,
    }


def one_run(*statuses: str) -> list[dict[str, object]]:
    scope = FILES[:len(statuses)]
    return [receipt(number, selector, status, scope)
            for number, (selector, status) in enumerate(zip(scope, statuses, strict=True), 1)]


def worst(order: tuple[str, ...]) -> str:
    return "FAIL" if "FAIL" in order else "PASS"


def runtime_with(rows: list[dict[str, object]]) -> SimpleNamespace:
    return SimpleNamespace(_latest_check_receipt=rows[-1], host_check_receipts=rows)


@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_a_failure_in_any_file_decides_the_run(order):
    rows = one_run(*order)
    result = run_result(rows[-1], rows)
    assert result["status"] == worst(order)
    if worst(order) == "FAIL":
        assert result["selector"] == FILES[order.index("FAIL")]


@pytest.mark.parametrize("order", [("UNKNOWN", "PASS"), ("PASS", "UNKNOWN", "PASS"), ("HOST_REFUSED", "PASS")])
def test_a_file_without_a_clear_result_keeps_the_run_from_passing(order):
    rows = one_run(*order)
    assert run_result(rows[-1], rows)["status"] not in {"PASS", "FAIL"}
    failed = one_run(*order[:-1], "FAIL")
    assert run_result(failed[-1], failed)["status"] == "FAIL"


def test_a_file_that_never_reported_keeps_the_run_from_passing():
    rows = one_run("PASS", "PASS", "PASS")
    assert run_result(rows[-1], rows[1:])["status"] == "UNKNOWN"


def test_only_the_newest_result_of_a_file_counts():
    first = one_run("FAIL", "PASS")
    again = [{**row, "receipt_id": f"again-{n}", "execution_id": f"again-{n}", "status": "PASS"}
             for n, row in enumerate(first)]
    assert run_result(again[-1], [*first, *again])["status"] == "PASS"


def test_the_first_check_after_an_edit_is_grouped_by_the_journal():
    """It runs file by file, and each receipt lists its own file only."""
    rows = [{**row, "selector_scope": [row["selector"]]} for row in one_run("FAIL", "PASS")]
    ids = [row["receipt_id"] for row in rows]
    assert run_result(rows[-1], rows)["status"] == "PASS"
    assert run_result(rows[-1], rows, ids)["selector"] == FILES[0]
    # The first file ran before the workspace was current, so nobody knows its result now.
    for status in ("PASS", "FAIL"):
        old = [{**rows[0], "status": status, "revision": "sha256:" + "b" * 64}, rows[1]]
        assert run_result(old[-1], old, ids)["status"] == "UNKNOWN"


@pytest.mark.parametrize("change", [{"revision": "sha256:" + "b" * 64}, {"selector_scope": list(FILES)}])
def test_a_result_of_another_run_does_not_count(change):
    other = {**one_run("FAIL", "PASS")[0], **change, "execution_id": "other"}
    rows = one_run("PASS", "PASS")
    assert run_result(rows[-1], [other, *rows])["status"] == "PASS"


def test_one_file_and_one_process_over_several_files_stand_alone():
    alone = receipt(1, FILES[0], "PASS", FILES[:1])
    assert run_result(alone, [alone]) is alone
    together = receipt(1, ", ".join(FILES), "PASS", FILES)
    assert run_result(together, [together]) is together


@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_stop_hook_gets_the_result_of_the_whole_run(order):
    facts = _stop_check_facts(runtime_with(one_run(*order)))
    assert facts["status"] == worst(order)
    assert (facts["exit_code"] == 0) == (worst(order) == "PASS")
    assert facts["counts"] == {"passed": order.count("PASS"), "failed": order.count("FAIL")}
    assert [(row["selector"], row["status"]) for row in facts["files"]] == list(zip(FILES, order, strict=False))


def test_stop_hook_facts_for_one_file_keep_their_shape():
    row = receipt(1, FILES[0], "FAIL", FILES[:1])
    keys = {"receipt_id", "status", "outcome", "revision", "exit_code", "execution_complete", "counts"}
    assert _stop_check_facts(runtime_with([row])) == {key: row[key] for key in keys}
    assert _stop_check_facts(SimpleNamespace()) == {}
    assert latest_run(SimpleNamespace(_latest_check_receipt=None)) == (None, [])


def _pin(rows: list[dict[str, object]]) -> str:
    runtime = SimpleNamespace(
        binding=lambda: {"product_revision": REVISION}, host_check_receipts=rows,
        _check_output_receipts={row["receipt_id"]: {**row, "summary": row["text"]} for row in rows})
    return compact.render_evidence_pin(runtime, [{"function": {"name": "read"}}], include_framefit_journal=False)


@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_evidence_headline_and_receipt_name_the_worst_file(order):
    pin = _pin(one_run(*order))
    assert f"check_status={worst(order)}; freshness=FRESH" in pin
    decisive = order.index("FAIL") + 1 if "FAIL" in order else len(order)
    assert f"check_output_receipt=receipt-{decisive};" in pin
    for selector, status in zip(FILES, order, strict=False):
        assert f"{selector} {status}" in pin


def test_the_output_shows_the_file_that_the_headline_names():
    scope = tuple(f"tests/test_{n}.py" for n in range(7))
    rows = [receipt(n, name, "FAIL" if n == 1 else "PASS", scope) for n, name in enumerate(scope, 1)]
    output = _pin(rows).split("check_output=")[1].split("\ncheck_output_receipt=")[0]
    assert "tests/test_0.py FAIL" in output


def _frame_status(records: list[dict[str, object]]) -> tuple[str, str, str]:
    runtime = SimpleNamespace(binding=lambda: {"product_revision": REVISION},
                              required_public_selectors=lambda: list(FILES))
    _edits, verdict = _journal_truth_projection({"journal_receipt_records": records}, runtime, [])
    return verdict["status"], verdict["line"].split(" at rev")[0], verdict["check_receipt_id"]


@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_frame_verdict_and_certificate_follow_the_worst_file(monkeypatch, order):
    monkeypatch.setenv("STATEFRAME_VACUITY_TRUTH", "on")
    rows = one_run(*order)
    decisive = order.index("FAIL") + 1 if "FAIL" in order else len(order)
    assert _frame_status(rows) == (worst(order), f"LAST {worst(order)}", f"receipt-{decisive}")
    view = current_view(None, {"product_revision": REVISION}, journal_records=rows, current_revision=REVISION)
    assert view.status == worst(order)


def test_an_action_ends_the_run_and_an_older_revision_is_unknown():
    failed, passed = one_run("FAIL", "PASS")
    read = {"kind": "action_receipt", "receipt": {"kind": "read", "result_class": "OBSERVED"}}
    binding = {"product_revision": REVISION}
    assert project_journal_truth([failed, passed], binding).last_status == "FAIL"
    assert project_journal_truth([failed, read, passed], binding).last_status == "PASS"
    older = {**failed, "revision": "sha256:" + "b" * 64}
    assert project_journal_truth([older, passed], binding).last_status == "UNKNOWN"


def _raises():
    raise RuntimeError("no names")


def _owner(**names: object) -> SimpleNamespace:
    return SimpleNamespace(task_row={}, f2p_ids=(), **names)


NAMES_UNKNOWN = {
    "nothing-declared": {"owner": _owner(), "required_public_selectors": list},
    "no-getter": {},
    "getter-raises": {"owner": _owner(), "required_public_selectors": _raises},
}


def test_task_files_joins_declared_and_required_names():
    owner = SimpleNamespace(task_row={}, f2p_ids=FILES)
    assert set(task_files(SimpleNamespace(owner=owner, required_public_selectors=lambda: [FILES[0]]))) == set(FILES)
    # One source fails: the names of the other one still count.
    assert task_files(SimpleNamespace(owner=owner, required_public_selectors=_raises)) == FILES
    # The declared list holds the first file only; the row lists all files of the check.
    row = {"public_check_paths": list(FILES)}
    first = SimpleNamespace(task_row=row, f2p_ids=FILES[:1])
    assert set(task_files(SimpleNamespace(owner=first))) == set(FILES)
    broken = SimpleNamespace(task_row={}, f2p_ids=7)
    assert task_files(SimpleNamespace(owner=broken, required_public_selectors=lambda: [FILES[0]])) == FILES[:1]


@pytest.fixture(autouse=True)
def _no_journal_stays_active():
    """An open journal keeps receiving parser reports, and fails a later test once its folder is gone."""
    from repo_intel_core import ts_dispatch

    before = ts_dispatch._OUTLINE_CAPABILITY_LISTENER.get()
    yield
    assert ts_dispatch._OUTLINE_CAPABILITY_LISTENER.get() is before, "this test left its journal open"


def _shown(folder: Path, records: list[dict[str, object]], revision: str, names: dict[str, object]) -> dict[str, str]:
    """Return the result that each reader reports after these journal records."""
    folder.mkdir()
    records = [{**row, "sequence": number} for number, row in enumerate(records, 1)]
    with ContinuationJournal(folder, "shown", {"origin": "fixture"}) as journal:
        for row in records:
            journal.emit(row["kind"], **{key: value for key, value in row.items() if key not in {"kind", "sequence"}})
        checks = [row for row in records if row["kind"] == "check_receipt"]
        runtime = SimpleNamespace(
            binding=lambda: {"product_revision": revision, "revision": revision}, journal=journal,
            host_check_receipts=checks, _latest_check_receipt=checks[-1],
            _check_output_receipts={row["receipt_id"]: {**row, "summary": row["text"]} for row in checks}, **names)
        _edits_, verdict = _journal_truth_projection({"journal_receipt_records": records}, runtime, [])
        pin = compact.render_evidence_pin(runtime, [{"function": {"name": "read"}}], include_framefit_journal=False)
        return {"frame": verdict["status"], "certificate": current_runtime_view(runtime).status,
                "headline": re.search(r"check_status=(\w+; freshness=\w+)", pin)[1],
                "stop hook": _stop_check_facts(runtime)["status"]}


def _all_say(status: str) -> dict[str, str]:
    return {"frame": status, "certificate": status, "headline": f"{status}; freshness=FRESH", "stop hook": status}


def _file_by_file(*order: str, **change: object) -> list[dict[str, object]]:
    """The first check after an edit: one receipt per file, and each lists its own file only."""
    prefix = change.pop("prefix", "receipt")
    return [{**row, "selector_scope": [row["selector"]], "receipt_id": f"{prefix}-{number}",
             "full_output_handle": f"{prefix}-{number}", "execution_id": f"{prefix}-{number}", **change}
            for number, row in enumerate(one_run(*order), 1)]


@pytest.mark.parametrize("known", NAMES_UNKNOWN)
@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_without_known_names_every_file_of_the_run_counts(tmp_path, monkeypatch, order, known):
    monkeypatch.setenv("STATEFRAME_VACUITY_TRUTH", "on")
    names = NAMES_UNKNOWN[known]
    assert task_files(SimpleNamespace(**names)) is None
    assert _shown(tmp_path / "run", _file_by_file(*order), REVISION, names) == _all_say(worst(order))


NAMES = {"unknown": NAMES_UNKNOWN["nothing-declared"],
         "known": {"owner": SimpleNamespace(task_row={}, f2p_ids=FILES),
                   "required_public_selectors": lambda: [FILES[0]]}}


@pytest.mark.parametrize("known", NAMES)
@pytest.mark.parametrize("order", [order for order in ORDERS if "FAIL" in order], ids="-".join)
def test_a_failure_does_not_outlive_its_run(tmp_path, monkeypatch, order, known):
    monkeypatch.setenv("STATEFRAME_VACUITY_TRUTH", "on")
    names, green = NAMES[known], ("PASS",) * len(order)
    red = _file_by_file(*order)
    assert _shown(tmp_path / "red", red, REVISION, names) == _all_say("FAIL")

    # An edit, then the same files on the new code.
    repaired = "sha256:" + "b" * 64
    edit = {"kind": "action_receipt", "receipt": {"kind": "edit", "result_class": "APPLIED", "turn": 1}}
    after_edit = [*red, edit, *_file_by_file(*green, prefix="after-edit", revision=repaired)]
    assert _shown(tmp_path / "after-edit", after_edit, repaired, names) == _all_say("PASS")

    # No edit: only the files that failed run again on the same code, and they pass now.
    again = [row for row, old in zip(_file_by_file(*green, prefix="again"), order, strict=True) if old == "FAIL"]
    assert _shown(tmp_path / "again", [*red, *again], REVISION, names) == _all_say("PASS")


def test_a_file_outside_the_task_does_not_decide_the_run():
    """The task's file passed. A failing extra check just before it is not part of that run."""
    extra = receipt(1, "tests/test_extra.py", "FAIL", ("tests/test_extra.py",))
    own = receipt(2, FILES[0], "PASS", FILES[:1])
    assert _frame_status([extra, own])[0] == "PASS"
    # Checked last and alone, it is the newest check, and the frame names it as before.
    assert _frame_status([own, extra]) == ("FAIL", "LAST FAIL", "receipt-1")


def test_only_the_newest_check_outside_the_task_counts():
    failed, passed = one_run("FAIL", "PASS")
    binding = {"product_revision": REVISION}

    def status(names):
        return project_journal_truth([failed, passed], binding, names=names).last_status

    assert status(FILES) == status(None) == status(()) == "FAIL"
    assert status(FILES[1:]) == "PASS"
    # The task's own file failed. A passing check of another file after it does not hide that.
    assert status(FILES[:1]) == "FAIL"
    # A task can name single tests of a file.
    assert status([FILES[0] + "::test_one"]) == "FAIL"


@pytest.mark.parametrize("known", [
    ("tests",), ("tests/",), ("./tests/",), (".",), ("./tests/test_a.py",), ("tests//test_a.py",),
    ("tests/test_a.py::test_one",), ("/elsewhere/tests/test_a.py",), ("unrelated/test_z.py",),
], ids=lambda known: known[0])
def test_a_failing_file_counts_however_the_task_spells_its_tests(tmp_path, monkeypatch, known):
    monkeypatch.setenv("STATEFRAME_VACUITY_TRUTH", "on")
    names = {"owner": _owner(), "required_public_selectors": lambda: list(known)}
    assert _shown(tmp_path / "run", _file_by_file("FAIL", "PASS"), REVISION, names) == _all_say("FAIL")
    assert _shown(tmp_path / "green", _file_by_file("PASS", "PASS"), REVISION, names) == _all_say("PASS")


@pytest.mark.parametrize("selector", ["tests", "tests/", "./tests/test_a.py", "tests/test_a.py::test_one"])
def test_a_check_is_recognised_however_it_was_asked_for(selector):
    failed = receipt(1, selector, "FAIL", (selector,))
    passed = receipt(2, FILES[1], "PASS", FILES[1:2])
    truth = project_journal_truth([failed, passed], {"product_revision": REVISION}, names=FILES)
    assert truth.last_status == "FAIL"


def test_names_and_receipts_that_cannot_be_read_are_reported(caplog):
    def broken(*_args):
        raise OSError("the store is closed")

    row = {"public_check_paths": list(FILES)}
    owner = SimpleNamespace(task_row=row, f2p_ids=())
    assert task_files(SimpleNamespace(owner=owner, required_public_selectors=broken)) == FILES
    assert "required test names are unavailable" in caplog.text
    journal = SimpleNamespace(vacuity_truth_records=broken)
    assert run_receipt_ids(SimpleNamespace(owner=owner, journal=journal)) == ()
    assert "check receipts are unavailable" in caplog.text


def test_a_similar_folder_name_is_another_folder():
    failed = receipt(1, "tests_old/test_a.py", "FAIL", ("tests_old/test_a.py",))
    passed = receipt(2, FILES[1], "PASS", FILES[1:2])
    truth = project_journal_truth([failed, passed], {"product_revision": REVISION}, names=("tests",))
    assert truth.last_status == "PASS"


@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_journal_keeps_every_file_of_the_newest_run(tmp_path, order):
    with ContinuationJournal(tmp_path, "several-files", {"origin": "fixture"}) as journal:
        for row in one_run(*order):
            journal.emit("check_receipt", **{key: value for key, value in row.items() if key not in {"kind", "sequence"}})
        binding = {"product_revision": REVISION}
        assert project_journal_truth(journal.vacuity_truth_records(), binding).last_status == worst(order)
        assert project_journal_truth(tuple(journal.records()), binding).last_status == worst(order)
        journal.emit("action_receipt", receipt={"kind": "read", "result_class": "OBSERVED", "turn": 1})
        journal.emit("check_receipt", status="PASS", revision=REVISION, receipt_id="next", selector=FILES[0])
        assert project_journal_truth(journal.vacuity_truth_records(), binding).last_status == "PASS"


@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_progress_does_not_call_a_run_with_a_failing_file_passed(order):
    facts = derive_host_progress_facts(host_check_receipts=one_run(*order), enabled=True)
    assert facts.latest_check_passed is (worst(order) == "PASS")


@pytest.mark.parametrize("how", ["journal", "checkpoint"])
@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_a_resume_between_two_files_keeps_the_earlier_ones(tmp_path, order, how):
    from kernel_checkpoint import _rebuild_journal

    def emit(target, row):
        target.emit("check_receipt", **{key: value for key, value in row.items() if key not in {"kind", "sequence"}})

    journal = ContinuationJournal(tmp_path, "resumed-run", {"origin": "fixture"})
    rows = one_run(*order)
    for row in rows[:-1]:
        emit(journal, row)
    journal.close()  # closing can still write rows, such as the log summary, so read the state after it
    path, head, state = journal.path, journal.head, {**journal.__dict__, "_fd": "OPEN"}
    if how == "journal":
        resumed = ContinuationJournal.resume(path, task_id="resumed-run", manifest={"origin": "fixture"},
                                             expected_head=head)
    else:
        resumed = object.__new__(ContinuationJournal)
        _rebuild_journal(resumed, state)
    try:
        emit(resumed, rows[-1])
        truth = project_journal_truth(resumed.vacuity_truth_records(), {"product_revision": REVISION}, names=FILES)
        assert truth.last_status == worst(order)
    finally:
        resumed.close()


HOOK = """import json, sys
checks = json.load(sys.stdin)["data"]["checks"]
print("stop saw " + str(checks.get("status")) + " in " + str(len(checks.get("files", ()))) + " files", file=sys.stderr)
sys.exit(0 if checks.get("status") == "PASS" else 2)
"""


def _project(root: Path, files: int) -> str:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("")
    letters = "abc"[:files]
    for index, letter in enumerate(letters):
        (repo / f"pkg/{letter}.py").write_text(f"def {letter}():\n    return 0\n")
        (repo / f"tests/test_{letter}.py").write_text(
            f"from pkg.{letter} import {letter}\n\n\ndef test_{letter}():\n    assert {letter}() == {index + 1}\n")
    (root / "hook").mkdir()
    (root / "hook/gate.py").write_text(HOOK)
    (root / "hook/hooks.json").write_text(json.dumps({"schema": "stateframe-hooks/1", "hooks": [
        {"name": "gate", "event": "stop", "argv": ["{python}", "gate.py"], "files": ["gate.py"]}]}))
    return letters


def _write_shipped_profile(root: Path, name: str, **switches: str) -> Path:
    profile = _profile(root)
    overrides = json.loads(profile.read_text())["switches"]
    shipped = json.loads((ROOT / f"src/stateframe/profiles/{name}.json").read_text())
    local = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())["switches"]
    # Take only the harness settings that keep side calls out of the scripted replies.
    shipped["switches"].update({key: value for key, value in overrides.items() if local.get(key) != value})
    shipped["switches"].update(switches)
    profile.write_text(json.dumps(shipped))
    return profile


def _edits(letters: str, broken: int) -> dict[str, object]:
    """Edit every function in one reply. All get their right value except one, so one test file fails."""
    edits = [_step("str_replace", path=f"pkg/{letter}.py", old_str="return 0",
                   new_str=f"return {9 if index == broken else index + 1}")
             for index, letter in enumerate(letters)]
    return {**edits[0], "also": edits[1:]}


def _serve(script: Script, slot: int) -> ThreadingHTTPServer:
    class Handler(make_handler(script)):
        def do_GET(self):  # http.server API
            if self.path.rstrip("/") == "/props":
                self._send(200, {"default_generation_settings": {"n_ctx": slot}, "model_path": "scripted-endpoint"})
            else:
                super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


def _environment(root: Path) -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("STATEFRAME_", "REACT_"))}
    environment.update(HOME=str(root), STATEFRAME_HOME=isolated_stateframe_home(),
                       PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
    return environment


def _command(root: Path, server: ThreadingHTTPServer, letters: str, profile: Path, test_python: str,
             test_command: str = "") -> list[str]:
    checks = [part for letter in letters for part in ("--check", f"tests/test_{letter}.py")]
    if test_command:
        checks = ["--test-cmd", test_command]
    return [sys.executable, "-m", "stateframe", "run", "--repo", str(root / "repo"),
            "--task", "Make every function in pkg return the value its test expects.",
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--run-dir", str(root / "run"), "--test-python", test_python, *checks,
            "--hooks", str(root / "hook/hooks.json"), "--max-turns", "5", "--profile", str(profile), "--quiet"]


def _assert_no_text_calls_it_passed(requests: list[str]) -> None:
    for number, text in enumerate(requests, 1):
        pins = re.findall(r"check_status=(\w+); freshness=(\w+)", text)
        # The engine limits automatic checks. After that, a file may have no current result.
        assert pins and set(pins) <= {("FAIL", "FRESH"), ("UNKNOWN", "FRESH")}, (number, pins)
        assert set(re.findall(r"LAST (\w+) at rev", text)) <= {"FAIL", "UNKNOWN"}, number
        assert not re.findall(r"VERIFICATION CERTIFICATE\] PASS", text), number
        assert not re.findall(r'"latest_check":\{[^{}]*"status":"PASS"', text), number


def _solver_text(bodies: list[bytes]) -> list[str]:
    return ["\n".join(str(message.get("content") or "") for message in json.loads(raw)["messages"])
            for raw in bodies if json.loads(raw).get("tools")]


LINUX = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="engine sandboxing is exercised on Linux")
PROFILES = [("r2hc3", 65_536), ("hosted", 262_144)]


@pytest.mark.host_sandbox
@LINUX
@pytest.mark.parametrize(("name", "slot"), PROFILES)
@pytest.mark.parametrize(("files", "broken"), [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)],
                         ids=["first-of-2", "last-of-2", "first-of-3", "middle-of-3", "last-of-3"])
def test_done_is_refused_and_every_text_says_so(tmp_path: Path, name: str, slot: int, files: int, broken: int,
                                                test_command: str = ""):
    letters = _project(tmp_path, files)
    done = _step("done", summary="Every function returns its value.")
    script = Script({"tokenize": {"mode": "ok"}, "steps": [_edits(letters, broken), done, done, done]})
    server = _serve(script, slot)
    run = tmp_path / "run"
    try:
        with sandbox_test_python(sys.executable) as test_python:
            result = run_monitored(
                _command(tmp_path, server, letters, _write_shipped_profile(tmp_path, name), test_python,
                         test_command),
                env=_environment(tmp_path), expected_seconds=300, run_dir=run, step=f"{name} {files} files")
    finally:
        server.shutdown()
        server.server_close()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["engine_result"] != "SUBMITTED", result.stdout + result.stderr
    assert summary["check_outcome"] == "fail" and result.returncode != 0
    requests = _solver_text(script.request_bytes)
    assert len(requests) >= 4
    _assert_no_text_calls_it_passed(requests[1:])
    assert not any("stop saw PASS" in text for text in requests)
    tape = [json.loads(line) for line in (run / "hook-tape.jsonl").read_text().splitlines()]
    seen = {row["result"]["outcome"]["reason"] for row in tape if row["kind"] == "complete"}
    assert seen and not any("PASS" in reason for reason in seen), seen
    if files == 2:  # with three files, the limit on automatic checks can leave one without a result
        assert seen == {"stop saw FAIL in 2 files"}


@pytest.mark.host_sandbox
@LINUX
@pytest.mark.parametrize(("name", "slot"), PROFILES)
def test_a_project_started_with_only_a_test_command(tmp_path: Path, name: str, slot: int):
    test_done_is_refused_and_every_text_says_so(tmp_path, name, slot, 3, 1, "python -m pytest -q")


class _StopBeforeTheSecondReply(Script):
    def __init__(self, document: dict[str, object]):
        super().__init__(document)
        self.waiting, self.release = Event(), Event()

    def next_call(self, offered):
        if self.position == 1 and not self.release.is_set():
            self.waiting.set()
            if not self.release.wait(scaled(300)):
                raise TimeoutError("the interrupted request was not released")
            raise ScriptStepUnavailable("request interrupted before a response")
        return super().next_call(offered)


@pytest.mark.host_sandbox
@LINUX
@pytest.mark.parametrize(("name", "slot"), PROFILES)
def test_a_resumed_run_still_knows_the_failing_file(tmp_path: Path, name: str, slot: int):
    letters = _project(tmp_path, 2)
    done = _step("done", summary="Both functions return their value.")
    script = _StopBeforeTheSecondReply({"tokenize": {"mode": "ok"}, "steps": [_edits(letters, 0), done, done]})
    server = _serve(script, slot)
    run, environment = tmp_path / "run", _environment(tmp_path)
    profile = _write_shipped_profile(tmp_path, name, STATEFRAME_CHECKPOINT_EVERY="1")
    try:
        with sandbox_test_python(sys.executable) as test_python:
            started = time.time()
            command = [*_command(tmp_path, server, letters, profile, test_python), "--keep-checkpoints"]
            process = start_monitored(command, env=environment, run_dir=run, expected_seconds=300,
                                      step="interrupted run")
            try:
                while not script.waiting.wait(0.5):
                    assert process.poll() is None, "the run ended before its second request"
                child, = subprocess.check_output(["pgrep", "-P", str(process.pid)], text=True).split()
                identity = record_identity(int(child), launched_after=started, command_fragment="_child.py")
                signal_run_verified(run, int(child), identity, signal.SIGKILL,
                                    deadline=time.monotonic() + scaled(120), what="interrupted multi-file run")
                script.release.set()
                process.wait()
            finally:
                script.release.set()
                process.close()
            before = {path.name: path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))}
            resumed = run_monitored(
                [sys.executable, "-m", "stateframe", "resume", str(run), "--endpoint",
                 f"http://127.0.0.1:{server.server_port}/v1", "--keep-checkpoints"],
                env=environment, run_dir=run, expected_seconds=300, step="resumed run",
                capture_output=True, text=True)
    finally:
        script.release.set()
        server.shutdown()
        server.server_close()
    after = {path.name: path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))}
    assert len(before) >= 2 and len(after) > len(before), resumed.stdout + resumed.stderr
    assert {name: after.get(name) for name in before} == before
    assert json.loads((run / "summary.json").read_text())["engine_result"] != "SUBMITTED"
    _assert_no_text_calls_it_passed(_solver_text(list(after.values()))[1:])
