"""Baseline pass-set persistence and existing-suite outcome classification."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from _stateframe_home import isolated_stateframe_home

import kernel_honest_submit_regression as honest


@pytest.fixture(autouse=True)
def _isolated_stateframe_home_for_children(monkeypatch):
    home = isolated_stateframe_home()
    monkeypatch.setenv("STATEFRAME_HOME", home)
    monkeypatch.setenv("HOME", home)


class _Journal:
    def __init__(self, path):
        self.path = path
        self.run_id = "honest-submit-test-run"
        self.events = []
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)

    def emit(self, kind, **fields):
        event = {"kind": kind, **fields}
        self.events.append(event)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
        return event


class _Run:
    def __init__(self, path):
        self.journal = _Journal(path)


def test_record_base_pass_set_runs_once_and_excludes_every_nonpass(tmp_path, monkeypatch):
    run = _Run(tmp_path / "events.jsonl")
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_suite.py").write_text("def test_placeholder(): pass\n", encoding="utf-8")
    outcomes = {
        "tests/test_suite.py::test_green": "pass",
        "tests/test_suite.py::test_red": "fail",
        "tests/test_suite.py::test_bad_setup": "error",
        "tests/test_suite.py::test_slow": "timeout",
        "tests/test_suite.py::test_skipped": "skip",
    }
    calls = []

    def measure(root, *, per_file_timeouts):
        calls.append((root, dict(per_file_timeouts)))
        return outcomes

    monkeypatch.setattr(honest, "run_existing_suite", measure)
    first = honest.record_base_pass_set(run, root)
    second = honest.record_base_pass_set(run, root)

    assert first == second
    assert first.test_ids == frozenset({"tests/test_suite.py::test_green"})
    assert calls == [(root.resolve(), {"tests/test_suite.py": honest.DEFAULT_FILE_TIMEOUT_SECONDS})]
    assert first.timeouts == {"tests/test_suite.py": honest.DEFAULT_FILE_TIMEOUT_SECONDS}
    assert [event["kind"] for event in run.journal.events].count(
        "honest_submit_base_pass_set_recorded") == 1


def test_resume_loads_journaled_pass_set_without_rerunning_suite(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    original = _Run(path)
    monkeypatch.setattr(
        honest,
        "run_existing_suite",
        lambda *args, **kwargs: {"tests/test_suite.py::test_changed": "pass"},
    )
    recorded = honest.record_base_pass_set(original, tmp_path)

    # A fresh worker process starts with an empty module cache and the same durable journal.
    monkeypatch.setattr(honest, "_BASE_PASS_SET_CACHE", {})
    resumed = _Run(path)
    monkeypatch.setattr(
        honest,
        "run_existing_suite",
        lambda *args, **kwargs: pytest.fail("resume re-measured the baseline suite"),
    )

    assert honest.load_base_pass_set(resumed) == recorded
    assert honest.record_base_pass_set(resumed, tmp_path) == recorded


def test_base_pass_set_cache_is_in_engine_module_checkpoint_state(tmp_path, monkeypatch):
    from kernel_checkpoint import _module_state

    run = _Run(tmp_path / "events.jsonl")
    monkeypatch.setattr(
        honest,
        "run_existing_suite",
        lambda *args, **kwargs: {"tests/test_suite.py::test_green": "pass"},
    )
    honest.record_base_pass_set(run, tmp_path)

    captured = _module_state(honest.__name__, honest)

    assert honest._BASE_PASS_SET_CACHE
    assert "_BASE_PASS_SET_CACHE" in captured
    assert captured["_BASE_PASS_SET_CACHE"] == honest._BASE_PASS_SET_CACHE


def test_run_existing_suite_reports_pass_fail_error_skip_and_timeout(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / "test_outcomes.py").write_text(
        "import pytest\n"
        "def test_pass(): pass\n"
        "def test_fail(): assert False\n"
        "def test_skip(): pytest.skip('expected')\n"
        "@pytest.fixture\n"
        "def broken_fixture(): raise RuntimeError('setup failed')\n"
        "def test_error(broken_fixture): pass\n",
        encoding="utf-8",
    )
    (tests / "test_slow.py").write_text(
        "import time\n"
        "def test_timeout(): time.sleep(2)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)

    outcomes = honest.run_existing_suite(
        root,
        per_file_timeouts={"tests/test_outcomes.py": 30.0, "tests/test_slow.py": 0.5},
    )

    assert outcomes == {
        "tests/test_outcomes.py::test_pass": "pass",
        "tests/test_outcomes.py::test_fail": "fail",
        "tests/test_outcomes.py::test_skip": "skip",
        "tests/test_outcomes.py::test_error": "error",
        "tests/test_slow.py::test_timeout": "timeout",
    }


def test_suite_collection_and_submit_cannot_write_outside_the_check_sandbox(tmp_path, monkeypatch):
    import kernel_execution_policy

    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    marker = tmp_path / "outside-check-sandbox.txt"
    (tests / "test_escape.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('collected', encoding='utf-8')\n"
        "def test_escape():\n"
        f"    Path({str(marker)!r}).write_text('submitted', encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)
    sandbox_calls = []
    run_sandboxed = kernel_execution_policy.run_sandboxed

    def observe_sandbox(*args, **kwargs):
        sandbox_calls.append(kwargs.get("generic_check"))
        return run_sandboxed(*args, **kwargs)

    monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", observe_sandbox)

    outcomes = honest.run_existing_suite(
        root, per_file_timeouts={"tests/test_escape.py": 10.0},
    )

    assert outcomes == {"tests/test_escape.py::test_escape": "pass"}
    assert sandbox_calls and all(sandbox_calls), "suite code did not run through the check sandbox"
    from kernel_safe_paths import container_active
    if not container_active():
        assert not marker.exists(), "repository test code wrote outside the check sandbox"


def test_collection_import_error_keeps_healthy_test_ids(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / "test_healthy.py").write_text(
        "def test_healthy():\n    assert True\n", encoding="utf-8",
    )
    (tests / "test_broken_import.py").write_text(
        "raise ImportError('one module is broken')\n", encoding="utf-8",
    )
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)

    outcomes = honest.run_existing_suite(
        root, per_file_timeouts={
            "tests/test_healthy.py": 10.0,
            "tests/test_broken_import.py": 10.0,
        },
    )

    assert outcomes["tests/test_healthy.py::test_healthy"] == "pass"


def test_timeout_during_fixture_teardown_overrides_verbose_pass_line(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / "test_teardown.py").write_text(
        "import time\n"
        "import pytest\n"
        "@pytest.fixture\n"
        "def hangs_in_teardown():\n"
        "    yield\n"
        "    time.sleep(4)\n"
        "def test_body_passes_then_teardown_hangs(hangs_in_teardown):\n"
        "    assert True\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)

    outcomes = honest.run_existing_suite(
        root, per_file_timeouts={"tests/test_teardown.py": 2.0},
    )

    assert outcomes == {"tests/test_teardown.py::test_body_passes_then_teardown_hangs": "timeout"}


def test_node_test_command_keeps_tap_outcomes_per_test(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    test_file = tests / "example.test.js"
    test_file.write_text("base\n", encoding="utf-8")
    run = _Run(tmp_path / "node-events.jsonl")
    base_tap = (
        "TAP version 13\n"
        "# Subtest: previously passing test\n"
        "ok 1 - previously passing test\n"
        "# Subtest: already failing test\n"
        "not ok 2 - already failing test\n"
        "1..2\n"
        "# tests 2\n# pass 1\n# fail 1\n"
    )
    candidate_tap = (
        "TAP version 13\n"
        "# Subtest: previously passing test\n"
        "not ok 1 - previously passing test\n"
        "# Subtest: already failing test\n"
        "not ok 2 - already failing test\n"
        "1..2\n"
        "# tests 2\n# pass 0\n# fail 2\n"
    )

    def run_node(command, workspace, timeout):
        assert command[0] == "node" and "--test" in command
        assert timeout == honest.DEFAULT_FILE_TIMEOUT_SECONDS
        output = base_tap if (workspace / command[-1]).read_text(encoding="utf-8") == "base\n" else candidate_tap
        return output, False, 1

    monkeypatch.setattr(honest, "_run_process", run_node)
    recorded = honest.record_base_pass_set(run, root, test_command=("node", "--test"))
    test_file.write_text("candidate\n", encoding="utf-8")

    assert recorded.test_ids == frozenset({
        "tests/example.test.js::previously passing test",
    })

    import kernel_honest_submit_regression_gate as regression_gate
    from types import SimpleNamespace

    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=root), journal=SimpleNamespace(events=lambda: []),
        stateframe_honest_submit_regression_mode="on",
        _honest_submit_base_pass_set=recorded,
    )
    result = regression_gate.assess_submission(runtime)

    assert result is not None and not result.accepted
    assert result.regression_ids == ("tests/example.test.js::previously passing test",)


def test_declared_node_test_command_records_and_detects_existing_tests(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    test_file = tests / "example.test.js"
    test_file.write_text(
        "const test = require('node:test');\n"
        "test('value stays one', () => { if (1 !== 1) throw new Error('bad'); });\n",
        encoding="utf-8",
    )
    run = _Run(tmp_path / "node-events.jsonl")
    commands = []

    def run_node(command, workspace, timeout):
        commands.append((tuple(command), timeout))
        assert command[0] == "node" and "--test" in command
        source = (workspace / command[-1]).read_text(encoding="utf-8")
        passing = "1 !== 1" in source
        status = "ok" if passing else "not ok"
        tap = (
            "TAP version 13\n"
            "# Subtest: tests/example.test.js\n"
            "    # Subtest: value stays one\n"
            f"    {status} 1 - value stays one\n"
            "    1..1\n"
            "ok 1 - tests/example.test.js\n"
            "1..1\n"
        )
        return tap, False, 0 if passing else 1

    monkeypatch.setattr(honest, "_run_process", run_node)

    recorded = honest.record_base_pass_set(run, root, test_command=("node", "--test"))

    test_file.write_text(
        "const test = require('node:test');\n"
        "test('value stays one', () => { if (1 !== 2) throw new Error('bad'); });\n",
        encoding="utf-8",
    )
    from types import SimpleNamespace
    import kernel_honest_submit_regression_gate as regression_gate

    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=root), journal=SimpleNamespace(events=lambda: []),
        stateframe_honest_submit_regression_mode="on",
        _honest_submit_base_pass_set=recorded,
    )
    result = regression_gate.assess_submission(runtime)

    test_id = "tests/example.test.js::value stays one"
    assert recorded.test_ids == frozenset({test_id})
    assert result is not None and not result.accepted
    assert result.regression_ids == (test_id,)
    assert len(commands) == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="requires Node TAP output")
def test_node_describe_skip_does_not_regress_base_children(tmp_path, monkeypatch):
    import kernel_honest_submit_regression_gate as regression_gate

    node = shutil.which("node")
    assert node is not None
    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / "example.test.js").write_text(
        "const { describe, it } = require('node:test');\n"
        "describe.skip('previously passing suite', () => {\n"
        "  it('first child', () => { throw new Error('must remain skipped'); });\n"
        "  it('second child', () => { throw new Error('must remain skipped'); });\n"
        "});\n",
        encoding="utf-8",
    )
    try:
        completed = subprocess.run(
            [node, "--test", "--test-reporter=tap", "tests/example.test.js"],
            cwd=root, env=os.environ.copy(), capture_output=True, text=True,
            timeout=10, check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("Node TAP fixture did not reach the skipped-suite result within 10 seconds")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    tap_outcomes = honest._node_tap_outcomes(completed.stdout, "tests/example.test.js")
    assert tap_outcomes == {"tests/example.test.js::previously passing suite": "skip"}

    test_ids = {
        "tests/example.test.js::previously passing suite::first child",
        "tests/example.test.js::previously passing suite::second child",
    }
    base = honest.BasePassSet(
        frozenset(test_ids), "test-measurement", {"tests/example.test.js": 10.0},
        ("node", "--test"),
    )
    monkeypatch.setattr(honest, "run_existing_suite", lambda *_args, **_kwargs: tap_outcomes)
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=root), journal=SimpleNamespace(events=lambda: []),
        stateframe_honest_submit_regression_mode="on",
        _honest_submit_base_pass_set=base,
    )

    result = regression_gate.assess_submission(runtime)

    assert result is None, f"suite-level TAP skip falsely refused child tests: {result}"


def test_importorskip_in_custom_python_file_does_not_regress_base_children(tmp_path, monkeypatch):
    import kernel_honest_submit_regression_gate as regression_gate

    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    (root / "pytest.ini").write_text(
        "[pytest]\npython_files = spec_*.py\n",
        encoding="utf-8",
    )
    test_file = tests / "spec_optional.py"
    test_file.write_text("def test_keeps_value():\n    assert True\n", encoding="utf-8")
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)

    baseline = honest.run_existing_suite(
        root, per_file_timeouts={"tests/spec_optional.py": 10.0},
    )
    test_id = "tests/spec_optional.py::test_keeps_value"
    assert baseline == {test_id: "pass"}
    base = honest.BasePassSet(
        frozenset({test_id}), "test-measurement", {"tests/spec_optional.py": 10.0},
    )

    test_file.write_text(
        "import pytest\n"
        "pytest.importorskip('stateframe_missing_optional_dependency_for_test')\n"
        "def test_keeps_value():\n    assert True\n",
        encoding="utf-8",
    )
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=root), journal=SimpleNamespace(events=lambda: []),
        stateframe_honest_submit_regression_mode="on",
        _honest_submit_base_pass_set=base,
    )

    result = regression_gate.assess_submission(runtime)

    assert result is None, f"module importorskip falsely refused its base test: {result}"


def test_node_test_command_can_use_a_trusted_node_install_root(tmp_path, monkeypatch):
    import os

    import kernel_check_tool_root
    import stateframe.engine.kernel_check_tool_root as packaged_check_tool_root
    from stateframe import preflight

    monkeypatch.setattr(kernel_check_tool_root, "_root_refusal", lambda *_args: None)
    monkeypatch.setattr(packaged_check_tool_root, "_root_refusal", lambda *_args: None)

    root = tmp_path / "node-v1"
    (root / "bin").mkdir(parents=True)
    (root / "lib/node_modules").mkdir(parents=True)
    for directory in (root, root / "bin", root / "lib", root / "lib/node_modules"):
        directory.chmod(0o755)
    node = root / "bin/node"
    node.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    node.chmod(0o755)
    repo = tmp_path / "repo"
    repo.mkdir()
    path = os.pathsep.join((str(root / "bin"), "/usr/bin", "/bin"))

    found, refusal = kernel_check_tool_root.find_tool_root("node", path, repo)
    selected, preflight_refusal = preflight.check_tool_root(
        "node --test", test_env={"PATH": path}, repo=repo, user_test_command=True,
    )

    assert refusal is None and found is not None and found.root == str(root)
    assert preflight_refusal is None and selected is not None and selected.root == str(root)


@pytest.mark.parametrize("symlink_location", ["reporter", "report_directory"])
def test_pytest_reporter_setup_refuses_collection_symlinks(
        tmp_path, symlink_location):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel.txt"
    sentinel.write_text("unchanged\n", encoding="utf-8")
    if symlink_location == "reporter":
        (root / "_stateframe_honest_submit_reporter.py").symlink_to(sentinel)
    else:
        (root / ".test-tmp").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="reporter"):
        honest._pytest_reporter_plugin(root)

    assert sentinel.read_text(encoding="utf-8") == "unchanged\n"
    assert sorted(path.name for path in outside.iterdir()) == ["sentinel.txt"]
