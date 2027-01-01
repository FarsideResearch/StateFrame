"""A continued run on the real engine: saved work of every kind arrives, is delivered, and survives a second stop."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import test_resume_keeps_saved_work as stopped
from _server_outage import outage_after
from test_jit_wire_delivery_e2e import _step
from test_run_capsule import capture

from stateframe import best_checkpoint
from stateframe.run_capsule import _journal_rows

pytestmark = pytest.mark.host_sandbox

DONE = [_step("run_tests"), _step("done", summary="Both fixed.")]


def other_release(run) -> None:
    spec = json.loads((run / "spec.json").read_text())
    spec["engine_source"]["shipped_hash"] = "0" * 64
    (run / "spec.json").write_text(json.dumps(spec))


def continued(run, suffix="-continued"):
    return run.with_name(run.name + suffix)


def test_created_deleted_and_binary_files_are_restored_and_delivered(tmp_path):
    trace = stopped.stop_after_one_edit(tmp_path, False)
    other_release(trace.run_dir)
    fixed = stopped.STARTER.replace(b"a - b", b"a + b").replace(b"mul(a, b):\n    return a + b",
                                                               b"mul(a, b):\n    return a * b")
    index = int(best_checkpoint.capture_paths(trace.run_dir)[-1].stem) + 1
    capture(trace.run_dir, index, {"pkg/core.py": fixed, "pkg/new.py": b"NEW = 1\n", "pkg/logo.bin": b"\x00\xff"},
            deleted=("pkg/__init__.py",))
    # Already finished work: the model only has to check it and say so.
    output = stopped.resume(trace, DONE, 8)
    run = continued(trace.run_dir)
    assert json.loads((run / "summary.json").read_text())["engine_result"] == "SUBMITTED", output[-3000:]
    assert (run / "workspace/pkg/core.py").read_bytes() == fixed
    assert (run / "workspace/pkg/new.py").read_bytes() == b"NEW = 1\n"
    assert (run / "workspace/pkg/logo.bin").read_bytes() == b"\x00\xff"
    assert not (run / "workspace/pkg/__init__.py").exists()


def test_a_stop_before_the_first_new_edit_keeps_the_saved_work_and_can_go_on(tmp_path, monkeypatch):
    trace = stopped.stop_after_one_edit(tmp_path, False)
    other_release(trace.run_dir)
    with monkeypatch.context() as patch:
        patch.setattr(stopped, "make_handler", outage_after(0))
        output = stopped.resume(trace, [], 8)
    first = continued(trace.run_dir)
    assert b"return a + b\n\n\ndef mul" in (first / "workspace/pkg/core.py").read_bytes(), output[-3000:]
    assert b"+    return a + b" in (first / "final.diff").read_bytes(), output[-3000:]
    assert json.loads((first / "summary.json").read_text())["continued_from"]["run"] == str(trace.run_dir)
    # Resuming the original again goes on from the continuation, in place: this release started that one.
    output = stopped.resume(trace, [stopped.SECOND, *DONE], 8)  # the limit of the whole task, as before
    assert "already continued" in output and not continued(trace.run_dir, "-continued-2").exists(), output[-3000:]
    tree = (first / "workspace/pkg/core.py").read_bytes()
    assert b"return a + b\n\n\ndef mul" in tree and b"return a * b" in tree, output[-3000:]


def test_the_request_shows_the_saved_work_and_the_original_checks_judge_it(tmp_path):
    trace = stopped.stop_after_one_edit(tmp_path, False)
    other_release(trace.run_dir)
    # The repository moved on meanwhile; the continuation still starts from the run's own starting files.
    shutil.copyfile(trace.run_dir / "parent/pkg/core.py", trace.repo / "unrelated.py")
    output = stopped.resume(trace, [stopped.SECOND, *DONE], 8)
    run = continued(trace.run_dir)
    request = (run / "wire/0001.request.json").read_text()
    assert request.count("SESSION FACTS") == 1 and "pkg/core.py" in request, output[-3000:]
    assert "return a - b" not in request, "the model was shown the starting file instead of the saved work"
    spec = json.loads((run / "spec.json").read_text())
    before = json.loads((trace.run_dir / "spec.json").read_text())
    assert spec["original_test_hashes"] == before["original_test_hashes"]
    assert not (run / "parent/unrelated.py").exists()
    assert (run / "parent/pkg/core.py").read_bytes() == stopped.STARTER


def test_a_broken_import_in_the_restored_files_is_not_taken_for_a_starting_problem(tmp_path):
    trace = stopped.stop_after_one_edit(tmp_path, False)
    other_release(trace.run_dir)
    index = int(best_checkpoint.capture_paths(trace.run_dir)[-1].stem) + 1
    fixed = stopped.STARTER.replace(b"a - b", b"a + b").replace(b"mul(a, b):\n    return a + b",
                                                               b"mul(a, b):\n    return a * b")
    capture(trace.run_dir, index, {"pkg/core.py": fixed, "pkg/extra.py": b"from pkg.core import missing\n"})
    output = stopped.resume(trace, DONE, 8)
    rows = [row for row in _journal_rows(continued(trace.run_dir)) if row.get("kind") == "import_smoke"]
    assert rows, output[-3000:]
    assert rows[0]["result"]["status"] == "FAIL", rows[0]
    assert [item["path"] for item in rows[0]["result"]["failures"]] == ["pkg/extra.py"]


def test_a_second_upgrade_keeps_work_done_after_a_stop_without_edits(tmp_path):
    """Stopped before any edit, continued on another release, edited there, then upgraded once more."""
    scenario = stopped.enginecheck.Scenario(
        files=stopped.FILES, task="Fix add and mul in pkg/core.py so the tests pass.",
        steps=[stopped.READ, stopped.READ], max_turns=2)
    trace = stopped.enginecheck.run(scenario, tmp_path)
    other_release(trace.run_dir)
    output = stopped.resume(trace, [stopped.FIRST, stopped.READ], 4)
    first = continued(trace.run_dir)
    assert b"return a + b\n\n\ndef mul" in (first / "workspace/pkg/core.py").read_bytes(), output[-3000:]
    other_release(first)
    output = stopped.resume(trace, [stopped.SECOND, *DONE], 9)
    tree = (continued(trace.run_dir, "-continued-2") / "workspace/pkg/core.py").read_bytes()
    assert b"return a + b\n\n\ndef mul" in tree and b"return a * b" in tree, output[-3000:]


def _moved_starting_file(tmp_path, name):
    """A run stopped after the file its task started from was moved to ``name`` with all work done; its continuation."""
    trace = stopped.stop_after_one_edit(tmp_path, False)
    other_release(trace.run_dir)
    index = int(best_checkpoint.capture_paths(trace.run_dir)[-1].stem) + 1
    fixed = stopped.STARTER.replace(b"a - b", b"a + b").replace(b"mul(a, b):\n    return a + b",
                                                               b"mul(a, b):\n    return a * b")
    capture(trace.run_dir, index, {name: fixed}, deleted=("pkg/core.py",))
    output = stopped.resume(trace, DONE, 8, flags=("--timeout", "900"))
    run = continued(trace.run_dir)
    return run, json.loads((run / "summary.json").read_text()), fixed, output


def test_a_module_that_became_a_package_continues(tmp_path):
    run, summary, fixed, output = _moved_starting_file(tmp_path, "pkg/core/__init__.py")
    assert summary["engine_result"] == "SUBMITTED", output[-3000:]
    assert (run / "workspace/pkg/core/__init__.py").read_bytes() == fixed
    assert not (run / "workspace/pkg/core.py").exists()
    assert [row["path"] for row in _journal_rows(run) if row.get("kind") == "run_capsule_target_replaced"] == [
        "pkg/core/__init__.py"]
    # A stop before the first request has no recorded countdown, so the time given to this run is kept with it.
    assert json.loads((run / "spec.json").read_text())["continued_from"]["seconds_left"] == 900


def _limits(run) -> tuple[object, ...]:
    """The sizes the engine was given, and what the first request asked the server for."""
    spec = json.loads((run / "spec.json").read_text())
    body = json.loads((run / "wire/0001.request.json").read_text())
    return (*(spec["environment"].get(f"STATEFRAME_{name}") for name in ("CONTEXT_TOKENS", "PROMPT_BUDGET")),
            spec["reasoning_budgets"]["reasoning_budget_tokens"]["value"], body.get("reasoning_budget_tokens"),
            body.get("max_tokens"))


@pytest.mark.parametrize("settings_file,moved", [(False, False), (True, False), (True, True)],
                         ids=["shell", "settings file", "settings file, moved"])
def test_a_continued_run_sends_the_limits_of_the_first_shell(tmp_path, monkeypatch, settings_file, moved):
    """SF_OLD_RELEASE names the source tree of an older release to start the run with; without it the record is changed."""
    old_release = os.environ.get("SF_OLD_RELEASE")
    sizes = {"STATEFRAME_CONTEXT_TOKENS": "65536", "STATEFRAME_PROMPT_BUDGET": "24000"}
    flags = ("--reasoning-budget-tokens", "1024")
    if settings_file:
        (tmp_path / "settings.toml").write_text("[model]\nreasoning_budget_tokens = 1024\n[context]\n"
                                                "context_tokens = 65536\nprompt_budget_tokens = 24000\n")
        sizes, flags = {}, ("--config", str(tmp_path / "settings.toml"))
    scenario = stopped.enginecheck.Scenario(
        files=stopped.FILES, task="Fix add and mul in pkg/core.py so the tests pass.", steps=[stopped.FIRST, stopped.READ],
        max_turns=2, switches=sizes, cli_args=flags)
    trace = stopped.enginecheck.run(scenario, tmp_path, source_root=Path(old_release) if old_release else None)
    if not old_release:
        other_release(trace.run_dir)
    before = _limits(trace.run_dir)
    assert before[:4] == ("65536", "24000", 1024, 1024)
    if not moved:
        port = urlsplit(json.loads((trace.run_dir / "spec.json").read_text())["chat_url"]).port
        monkeypatch.setattr(stopped, "ThreadingHTTPServer", lambda address, handler: ThreadingHTTPServer(
            (address[0], port), handler))
    trace = replace(trace, switches={"STATEFRAME_PROMPT_BUDGET": "18000", "REACT_REASONING_BUDGET_TOKENS": "77"})
    output = stopped.resume(trace, [stopped.SECOND, *DONE], 8)
    run = continued(trace.run_dir)
    assert json.loads((run / "summary.json").read_text())["engine_result"] == "SUBMITTED", output[-3000:]
    after = _limits(run)
    assert after[:4] == ("65536", "18000" if moved else "24000", 1024, 1024), output[-3000:]
    assert moved or after == before, output[-3000:]
    assert ("so these come from your shell: STATEFRAME_PROMPT_BUDGET" in output) is moved
    assert "18000" not in output and "24000" not in output, "names only"
    first, second = (json.loads((path / "spec.json").read_text())["environment"] for path in (trace.run_dir, run))
    # Its own folders and ids differ. Everything else must be equal, unless the release itself changed.
    changed = {name: (first.get(name), second.get(name)) for name in first.keys() | second.keys()
               if first.get(name) != second.get(name) and str(trace.run_dir) not in str(first.get(name))
               and str(run) not in str(second.get(name))}
    print("differences:", changed)
    if not old_release and not moved:
        assert not {name for name in changed if name != "REACT_STEPS" and "IDENTITY" not in name}, changed
