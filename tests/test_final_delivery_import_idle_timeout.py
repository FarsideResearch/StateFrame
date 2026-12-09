"""The import check times out on a hung module, never on a slow walk that keeps progressing.

A timeout before done is a red the model can fix; a timeout at submission is
inconclusive: the work ships as is and nothing is restored. Only a real import
exception restores the latest passing checkpoint.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

import kernel_final_delivery_import as final_delivery
import kernel_test_isolation
import kernel_test_python
from test_final_delivery_import_e2e import _GuardRuntime, _check_tree


# Windows are a few seconds so a loaded host (load 200+) cannot stall the gaps
# between real module starts, while the hung module sleeps far longer.
@pytest.fixture
def direct_child(monkeypatch):
    """Run the check child unsandboxed with this interpreter; the logic under test is the parent."""
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.delenv("STATEFRAME_STATIC_DELIVERY_CHECK", raising=False)
    monkeypatch.delenv("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(kernel_test_python, "selected_test_python", lambda: sys.executable)
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, _root, environment, **_options: (command, environment))


@pytest.fixture
def restores(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        final_delivery, "_restore_checkpoint",
        lambda *_args, **_kwargs: calls.append("restore") or ("checkpoint-1", "ACTIVATED"))
    return calls


def _runtime(tmp_path: Path, entry: str) -> tuple[_GuardRuntime, Path]:
    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    runtime = _GuardRuntime(
        root, tmp_path / "run" / "worker" / "measurement" / "a" / "j.jsonl",
        {"entry": {"path": f"src/stateframe/{entry}.py"}, "test_file_paths": []})
    return runtime, package


def _events(runtime: _GuardRuntime, kind: str) -> list[dict[str, object]]:
    return [fields for event, fields in runtime.journal.events if event == kind]


def test_slow_walk_that_keeps_progressing_passes_under_a_tiny_idle_budget(
        tmp_path, monkeypatch, direct_child):
    runtime, package = _runtime(tmp_path, "step_0")
    for index in range(6):
        (package / f"step_{index}.py").write_text(
            "import time\ntime.sleep(0.8)\n", encoding="utf-8")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "3")

    started = time.monotonic()
    outcome = final_delivery._run_product_check(runtime)
    elapsed = time.monotonic() - started

    # The walk outlasts the idle window several times over but never idles that long.
    assert elapsed > 4.8, elapsed
    assert outcome["status"] == "passed", outcome
    assert _events(runtime, "final_delivery_import_timeout") == []


def test_hung_module_times_out_on_the_idle_window_and_is_journaled(
        tmp_path, monkeypatch, direct_child):
    runtime, package = _runtime(tmp_path, "hung")
    (package / "hung.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "2")

    started = time.monotonic()
    outcome = final_delivery._run_product_check(runtime)
    elapsed = time.monotonic() - started

    assert elapsed < 30, elapsed
    assert outcome["status"] == "timeout", outcome
    assert outcome["failing_module"] == "stateframe.hung"
    assert outcome["error"] == "import of stateframe.hung made no progress for 2 s"
    [event] = _events(runtime, "final_delivery_import_timeout")
    assert event["failing_module"] == "stateframe.hung"
    assert event["reason"] == "no_progress"
    assert event["idle_budget_s"] == 2.0
    assert event["elapsed_s"] >= 2.0
    assert "load_1m" in event


def test_hung_module_before_done_is_a_model_visible_red(
        tmp_path, monkeypatch, direct_child, restores):
    runtime, package = _runtime(tmp_path, "hung")
    (package / "hung.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "2")

    final_delivery.observe_closed_action(runtime, {
        "step": 1, "tool": "str_replace", "result": "APPLIED",
        "changes": [{"path": "src/stateframe/hung.py", "role": "product"}],
    }, [])
    messages: list[dict] = []
    final_delivery.deliver_notice(runtime, messages, messages)

    assert len(messages) == 1, messages
    assert "stateframe.hung" in messages[0]["content"]
    assert "import of stateframe.hung made no progress for 2 s" in messages[0]["content"]
    assert restores == []


def test_hung_module_at_submission_is_inconclusive_and_delivers_without_restore(
        tmp_path, monkeypatch, direct_child, restores):
    runtime, package = _runtime(tmp_path, "hung")
    hung = package / "hung.py"
    hung.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "2")

    assert final_delivery.prepare_submission(runtime) is False
    final_delivery.finalize_delivery(runtime, {"result": "DONE"}, None)

    assert restores == []
    assert hung.read_text(encoding="utf-8") == "import time\ntime.sleep(60)\n"
    [inconclusive] = _events(runtime, "final_delivery_import_inconclusive")
    assert inconclusive["failing_module"] == "stateframe.hung"
    assert inconclusive["action"] == "deliver_as_is"
    assert inconclusive["idle_budget_s"] == 2.0
    [receipt] = _events(runtime, "final_delivery_import")
    assert receipt["status"] == "check_inconclusive"
    assert receipt["action"] == "deliver_as_is"
    assert receipt["failing_module"] == "stateframe.hung"
    assert receipt["elapsed_s"] >= 2.0
    assert receipt["idle_budget_s"] == 2.0


def test_real_import_error_at_submission_still_restores(
        tmp_path, monkeypatch, direct_child, restores):
    runtime, package = _runtime(tmp_path, "broken")
    (package / "broken.py").write_text("from .missing import VALUE\n", encoding="utf-8")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "5")

    assert final_delivery.prepare_submission(runtime) is True
    final_delivery.finalize_delivery(runtime, {"result": "DONE"}, None)

    assert restores == ["restore"]
    assert _events(runtime, "final_delivery_import_inconclusive") == []
    [receipt] = _events(runtime, "final_delivery_import")
    assert receipt["status"] == "restored"


def test_passing_recheck_drops_a_pending_import_failure_notice(tmp_path, monkeypatch):
    runtime, _package = _runtime(tmp_path, "models")
    outcomes = iter((
        {"status": "failed", "failing_module": "stateframe.models",
         "error": "NameError: name 'missing' is not defined", "checks": {}},
        {"status": "passed", "failing_module": None, "error": "", "checks": {}},
    ))
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.setattr(final_delivery, "_run_product_check",
                        lambda _runtime, **_kwargs: next(outcomes))
    monkeypatch.setattr(final_delivery, "_capture_checkpoint",
                        lambda _runtime, _state, record: f"checkpoint-{record['step']}")
    for step in (1, 2):
        final_delivery.observe_closed_action(runtime, {
            "step": step, "tool": "str_replace", "result": "APPLIED",
            "changes": [{"path": "src/stateframe/models.py", "role": "product"}],
        }, [])

    messages: list[dict] = []
    final_delivery.deliver_notice(runtime, messages, messages)

    assert messages == [], "a repaired import failure still reached the next request"


def _collect_tree(tmp_path: Path, bodies: dict[str, str]) -> tuple[_GuardRuntime, Path]:
    runtime, _package = _runtime(tmp_path, "__init__")
    root = runtime.owner.root
    tests = root / "tests"
    tests.mkdir()
    for name, body in bodies.items():
        (tests / name).write_text(body, encoding="utf-8")
    runtime.owner.task_row["test_file_paths"] = [f"tests/{name}" for name in sorted(bodies)]
    return runtime, root


def test_slow_collection_that_keeps_progressing_passes_under_a_small_idle_window(
        tmp_path, monkeypatch, direct_child):
    body = "import time\ntime.sleep(0.8)\n\ndef test_ok():\n    assert True\n"
    runtime, _root = _collect_tree(tmp_path, {f"test_step_{index}.py": body for index in range(6)})
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "3")

    outcome = final_delivery._run_product_check(runtime)

    assert outcome["checks"]["collect"]["status"] == "passed", outcome
    assert outcome["status"] == "passed", outcome


def test_hung_collection_times_out_on_the_idle_window_naming_the_file(
        tmp_path, monkeypatch, direct_child):
    runtime, _root = _collect_tree(tmp_path, {
        "test_hung.py": "import time\ntime.sleep(300)\n\ndef test_ok():\n    assert True\n"})
    # The idle window also covers interpreter and pytest start-up before the first collector
    # reports, so it must comfortably exceed a loaded host's start-up to name the hung file.
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "10")

    started = time.monotonic()
    outcome = final_delivery._run_product_check(runtime)

    assert time.monotonic() - started < 120
    collect = outcome["checks"]["collect"]
    assert collect["status"] == "timeout", outcome
    assert collect["reason"] == "no_progress", outcome
    assert collect["summary"] == "collection of tests/test_hung.py made no progress for 10 s"
    [event] = _events(runtime, "final_delivery_import_timeout")
    assert event["phase"] == "collect"
    assert event["idle_budget_s"] == 10.0
