"""A final broken edit must not make the delivered Python package unimportable."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored
import kernel_final_delivery_import as final_delivery
import kernel_test_isolation
from stateframe.scripted_endpoint import Script, serve
from tools.pinned_tree import pinned_tree


ROOT = Path(__file__).resolve().parents[1]


def _product_check(
        repo: Path,
        user_home: Path,
) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str]]:
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "PYTHONPATH": os.pathsep.join((str(repo / "src"), str(repo))),
    }
    import_code = (
        "import importlib, pkgutil, stateframe; "
        "modules = sorted(item.name for item in pkgutil.walk_packages("
        "stateframe.__path__, stateframe.__name__ + '.')); "
        "tuple(map(importlib.import_module, modules))"
    )
    imported = run_monitored(
        [sys.executable, "-c", import_code], cwd=repo, env=environment,
        capture_output=True, text=True, expected_seconds=scaled(20), check=False)
    collected = run_monitored(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
         "tests/test_visible.py"],
        cwd=repo, env=environment, capture_output=True, text=True,
        expected_seconds=scaled(30), check=False)
    return imported, collected


def test_final_budget_stop_restores_latest_importable_checkpoint(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("from .models import VALUE\n", encoding="utf-8")
    (package / "models.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "from stateframe import VALUE\n\n"
        "def test_value_is_importable():\n"
        "    assert VALUE == 2\n", encoding="utf-8")

    script = Script({
        "model": "scripted",
        "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/models.py", "old_str": "VALUE = 1",
                "new_str": "VALUE = 2", "why": "Set the visible package value"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/models.py", "old_str": "VALUE = 2",
                "new_str": "VALUE = missing_name", "why": "Final edit introduces an import failure"}},
        ],
    })
    server = serve(script)
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "on",
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Set the package value, then stop at the two-turn limit.",
        "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "2", "--test-python", sys.executable,
        "--in-place", "--quiet",
    ]
    try:
        result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, expected_seconds=scaled(240), check=False)
        assert result.returncode == 1, result.stdout[-2_000:] + result.stderr[-4_000:]
        script.assert_consumed()

        workspace = run_dir / "workspace"
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary.get("runtime_outcome") == "budget_stop", summary

        imported, collected = _product_check(workspace, user_home)
        assert imported.returncode == 0, imported.stdout + imported.stderr
        assert collected.returncode == 0, collected.stdout + collected.stderr

        events = measurement_events(run_dir)
        checkpoints = [row for row in events
                       if row.get("kind") == "final_delivery_import_checkpoint"
                       and row.get("status") == "passed"]
        delivery = [row for row in events if row.get("kind") == "final_delivery_import"]
        assert checkpoints, events
        assert len(delivery) == 1, delivery
        assert delivery[0].get("failing_module") == "stateframe.models", delivery[0]
        assert delivery[0].get("action") == "restored_checkpoint", delivery[0]
        assert delivery[0].get("checkpoint_used") == checkpoints[-1].get("checkpoint_id"), delivery[0]
    finally:
        server.shutdown()
        server.server_close()


def test_final_budget_stop_restores_when_unloaded_submodule_import_breaks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe-distribution'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("VISIBLE = True\n", encoding="utf-8")
    (package / "permissions.py").write_text(
        "Decision = type('Decision', (), {})\n", encoding="utf-8")
    (package / "authorized_api.py").write_text(
        "from .permissions import Decision\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "import stateframe\n\n"
        "def test_package_is_visible():\n"
        "    assert stateframe.VISIBLE\n", encoding="utf-8")

    script = Script({
        "model": "scripted", "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/permissions.py",
                "old_str": "Decision = type('Decision', (), {})",
                "new_str": "Decision = type('Decision', (), {'allowed': True})",
                "why": "Apply a passing permissions update"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/permissions.py",
                "old_str": "Decision = type('Decision', (), {'allowed': True})",
                "new_str": "PermissionDecision = type('Decision', (), {'allowed': True})",
                "why": "Remove the export used by the unloaded API module"}},
        ],
    })
    server = serve(script)
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "on",
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Update permissions, then stop at the two-turn limit.",
        "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "2", "--test-python", sys.executable,
        "--in-place", "--quiet",
    ]
    try:
        result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, expected_seconds=scaled(240), check=False)
        assert result.returncode == 1, result.stdout[-2_000:] + result.stderr[-4_000:]
        script.assert_consumed()
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary.get("runtime_outcome") == "budget_stop", summary

        imported, collected = _product_check(run_dir / "workspace", user_home)
        assert imported.returncode == 0, imported.stdout + imported.stderr
        assert collected.returncode == 0, collected.stdout + collected.stderr

        events = measurement_events(run_dir)
        checkpoints = [row for row in events
                       if row.get("kind") == "final_delivery_import_checkpoint"
                       and row.get("status") == "passed"]
        delivery = [row for row in events if row.get("kind") == "final_delivery_import"]
        assert checkpoints, events
        assert len(delivery) == 1, delivery
        assert delivery[0].get("failing_module") == "stateframe.authorized_api", delivery[0]
        assert delivery[0].get("action") == "restored_checkpoint", delivery[0]
        assert delivery[0].get("checkpoint_used") == checkpoints[-1].get("checkpoint_id"), delivery[0]
    finally:
        server.shutdown()
        server.server_close()


def test_final_delivery_import_timeout_is_journaled_and_does_not_retry(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe-distribution'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("VISIBLE = True\n", encoding="utf-8")
    (package / "sleeping.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "import stateframe\n\n"
        "def test_package_is_visible():\n"
        "    assert stateframe.VISIBLE\n", encoding="utf-8")

    script = Script({
        "model": "scripted", "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/sleeping.py", "old_str": "VALUE = 1",
                "new_str": "VALUE = 2", "why": "Apply a passing edit before the timeout row"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/sleeping.py", "old_str": "VALUE = 2",
                "new_str": "import time\ntime.sleep(30)\nVALUE = 2",
                "why": "Exercise the bounded submodule import timeout"}},
        ],
    })
    server = serve(script)
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    profile = json.loads((ROOT / "src" / "stateframe" / "profiles" / "r2hc3.json").read_text(
        encoding="utf-8"))
    profile["switches"]["STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S"] = "3"
    profile["sources"]["STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S"] = "env"
    profile_path = tmp_path / "timeout-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "on",
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Update the module, then stop at the two-turn limit.",
        "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "2", "--test-python", sys.executable,
        "--profile", str(profile_path), "--in-place", "--quiet",
    ]
    try:
        result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, expected_seconds=scaled(240), check=False)
        assert result.returncode == 1, result.stdout[-2_000:] + result.stderr[-4_000:]
        script.assert_consumed()
        events = measurement_events(run_dir)
        # Bounded means the hung child was stopped well before its 30 s sleep ended;
        # the product measures that itself, so host load cannot fail this check.
        timeouts = [row for row in events if row.get("kind") == "final_delivery_import_timeout"]
        assert timeouts, events
        assert all(row.get("reason") == "no_progress" for row in timeouts), timeouts
        assert all(float(row.get("elapsed_s") or 0) < 30 for row in timeouts), timeouts
        delivery = [row for row in events if row.get("kind") == "final_delivery_import"]
        repairs = [row for row in events if row.get("kind") == "final_delivery_import_repair_turn"]
        assert len(delivery) == 1, delivery
        assert delivery[0].get("status") == "check_inconclusive", delivery[0]
        assert delivery[0].get("action") == "deliver_as_is", delivery[0]
        assert delivery[0].get("failing_module") == "stateframe.sleeping", delivery[0]
        assert "made no progress" in str(delivery[0].get("error", "")), delivery[0]
        assert not repairs, repairs
    finally:
        server.shutdown()
        server.server_close()


def test_intermediate_timeout_is_rechecked_after_corrective_edit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("from .sleeping import VALUE\n", encoding="utf-8")
    (package / "sleeping.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "from stateframe import VALUE\n\n"
        "def test_value_is_corrected():\n"
        "    assert VALUE == 3\n", encoding="utf-8")

    script = Script({
        "model": "scripted", "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/sleeping.py", "old_str": "VALUE = 1",
                "new_str": "VALUE = 2", "why": "Save a passing import checkpoint"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/sleeping.py", "old_str": "VALUE = 2",
                "new_str": "import time\ntime.sleep(30)\nVALUE = 2",
                "why": "Exercise an intermediate import timeout"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/sleeping.py",
                "old_str": "import time\ntime.sleep(30)\nVALUE = 2",
                "new_str": "VALUE = 3", "why": "Correct the timed-out module"}},
        ],
    })
    server = serve(script)
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    profile = json.loads((ROOT / "src" / "stateframe" / "profiles" / "r2hc3.json").read_text(
        encoding="utf-8"))
    profile["switches"]["STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S"] = "4"
    profile["sources"]["STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S"] = "env"
    profile_path = tmp_path / "timeout-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "on",
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Set VALUE to 3, repairing the temporary import timeout.",
        "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "3", "--test-python", sys.executable,
        "--profile", str(profile_path), "--in-place", "--quiet",
    ]
    try:
        result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, expected_seconds=scaled(240), check=False)
        assert result.returncode == 1, result.stdout[-2_000:] + result.stderr[-4_000:]
        script.assert_consumed()
        workspace = run_dir / "workspace"
        imported, collected = _product_check(workspace, user_home)
        assert imported.returncode == 0, imported.stdout + imported.stderr
        assert collected.returncode == 0, collected.stdout + collected.stderr
        assert (workspace / "src/stateframe/sleeping.py").read_text(encoding="utf-8") == "VALUE = 3\n"
        events = measurement_events(run_dir)
        passed_steps = [row.get("step") for row in events
                        if row.get("kind") == "final_delivery_import_checkpoint"
                        and row.get("status") == "passed"]
        assert 0 in passed_steps and 2 in passed_steps, events
    finally:
        server.shutdown()
        server.server_close()


def test_import_failure_is_shown_for_one_available_repair_turn(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("from .models import VALUE\n", encoding="utf-8")
    (package / "models.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "from stateframe import VALUE\n\n"
        "def test_value_is_importable():\n"
        "    assert VALUE == 3\n", encoding="utf-8")

    script = Script({
        "model": "scripted",
        "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/models.py", "old_str": "VALUE = 1",
                "new_str": "VALUE = 2", "why": "Apply the initial safe edit"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/models.py", "old_str": "VALUE = 2",
                "new_str": "VALUE = missing_name", "why": "Introduce a temporary import failure"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/models.py", "old_str": "VALUE = missing_name",
                "new_str": "VALUE = 3", "why": "Repair the reported import failure"}},
        ],
    })
    server = serve(script)
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "on",
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Set VALUE to 3 and repair any final import error.",
        "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "3", "--test-python", sys.executable,
        "--in-place", "--quiet",
    ]
    try:
        result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, expected_seconds=scaled(240), check=False)
        assert result.returncode == 1, result.stdout[-2_000:] + result.stderr[-4_000:]
        script.assert_consumed()
        assert len(script.requests) == 3, script.requests
        final_request = json.dumps(script.requests[-1], ensure_ascii=False)
        assert "NameError" in final_request and "stateframe.models" in final_request, final_request[-4_000:]

        workspace = run_dir / "workspace"
        imported, collected = _product_check(workspace, user_home)
        assert imported.returncode == 0, imported.stdout + imported.stderr
        assert collected.returncode == 0, collected.stdout + collected.stderr
        events = measurement_events(run_dir)
        delivery = [row for row in events if row.get("kind") == "final_delivery_import"]
        repairs = [row for row in events if row.get("kind") == "final_delivery_import_repair_turn"]
        assert len(delivery) == 1, delivery
        assert delivery[0].get("action") == "deliver_candidate", delivery[0]
        assert len(repairs) == 1 and repairs[0].get("action") == "repair_notice_delivered", repairs
    finally:
        server.shutdown()
        server.server_close()


def test_done_after_import_failure_delivers_latest_passing_checkpoint(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("from .models import VALUE\n", encoding="utf-8")
    (package / "models.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "from stateframe import VALUE\n\n"
        "def test_value_is_importable():\n"
        "    assert VALUE == 3\n", encoding="utf-8")

    script = Script({
        "model": "scripted", "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/models.py", "old_str": "VALUE = 1",
                "new_str": "VALUE = 2", "why": "Apply the initial safe edit"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/stateframe/models.py", "old_str": "VALUE = 2",
                "new_str": "VALUE = missing_name", "why": "Introduce a temporary import failure"}},
            {"tool": "done", "required": True},
        ],
    })
    server = serve(script)
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "on",
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Set VALUE to 3 and defer completion for any final import error.",
        "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "3", "--test-python", sys.executable,
        "--in-place", "--quiet",
    ]
    try:
        result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, expected_seconds=scaled(240), check=False)
        assert result.returncode in {0, 1}, result.stdout[-2_000:] + result.stderr[-4_000:]
        script.assert_consumed()
        assert len(script.requests) == 3, script.requests
        final_request = json.dumps(script.requests[-1], ensure_ascii=False)
        assert "NameError" in final_request and "stateframe.models" in final_request, final_request[-4_000:]

        workspace = run_dir / "workspace"
        imported, collected = _product_check(workspace, user_home)
        assert imported.returncode == 0, imported.stdout + imported.stderr
        assert collected.returncode == 0, collected.stdout + collected.stderr
        events = measurement_events(run_dir)
        repairs = [row for row in events if row.get("kind") == "final_delivery_import_repair_turn"]
        deliveries = [row for row in events if row.get("kind") == "final_delivery_import"]
        assert len(repairs) == 1 and repairs[0].get("action") == "repair_notice_delivered", repairs
        assert len(deliveries) == 1 and deliveries[0].get("action") == "restored_checkpoint", deliveries
    finally:
        server.shutdown()
        server.server_close()


def test_r2hc3_ships_final_delivery_import_guard_on() -> None:
    profile = json.loads((ROOT / "src" / "stateframe" / "profiles" / "r2hc3.json").read_text(
        encoding="utf-8"))
    assert profile["switches"].get("STATEFRAME_FINAL_DELIVERY_IMPORT") == "on"


def test_import_guard_off_matches_switch_absent_request_bytes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("from .models import VALUE\n", encoding="utf-8")
    (package / "models.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "from stateframe import VALUE\n\n"
        "def test_value_is_importable():\n"
        "    assert VALUE >= 1\n", encoding="utf-8")

    profile_path = tmp_path / "profile.json"
    profile = json.loads((ROOT / "src" / "stateframe" / "profiles" / "r2hc3.json").read_text(
        encoding="utf-8"))
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    captured: list[bytes] = []
    for mode in ("off", "absent"):
        profile_copy = json.loads(json.dumps(profile))
        if mode == "off":
            profile_copy["switches"]["STATEFRAME_FINAL_DELIVERY_IMPORT"] = "off"
            profile_copy["sources"]["STATEFRAME_FINAL_DELIVERY_IMPORT"] = "env"
        else:
            profile_copy["switches"].pop("STATEFRAME_FINAL_DELIVERY_IMPORT", None)
            profile_copy["sources"].pop("STATEFRAME_FINAL_DELIVERY_IMPORT", None)
        profile_path.write_text(json.dumps(profile_copy), encoding="utf-8")
        script = Script({
            "model": "scripted", "tokenize": {"mode": "ok"},
            "steps": [
                {"tool": "str_replace", "required": True, "arguments": {
                    "path": "src/stateframe/models.py", "old_str": "VALUE = 1",
                    "new_str": "VALUE = 2", "why": "Update the visible value"}},
                {"tool": "str_replace", "required": True, "arguments": {
                    "path": "src/stateframe/models.py", "old_str": "VALUE = 2",
                    "new_str": "VALUE = 3", "why": "Finish the visible value update"}},
            ],
        })
        server = serve(script)
        environment = {
            **os.environ,
            "HOME": str(user_home),
            "STATEFRAME_HOME": isolated_stateframe_home(),
            "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
        }
        environment.pop("STATEFRAME_FINAL_DELIVERY_IMPORT", None)
        command = [
            sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
            "--task", "Update the package value and use both available turns.",
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--run-dir", str(run_dir / mode), "--max-turns", "2", "--test-python", sys.executable,
            "--profile", str(profile_path), "--in-place", "--quiet",
        ]
        try:
            result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                    text=True, expected_seconds=scaled(240), check=False)
            assert result.returncode == 1, result.stdout[-2_000:] + result.stderr[-4_000:]
            script.assert_consumed()
            assert len(script.request_bytes) == 2, script.request_bytes
            captured.append(b"\n".join(script.request_bytes))
        finally:
            server.shutdown()
            server.server_close()
    assert captured[0] == captured[1]


def test_import_guard_off_matches_release_head_request_bytes(
        tmp_path: Path, tmp_path_factory) -> None:
    # Pre-feature engine on this branch (hero-push base); c37ddf28 is on a divergent line.
    baseline = pinned_tree("46467d2f", tmp_path_factory)
    repo = tmp_path / "repo"
    package = repo / "src" / "stateframe"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'stateframe'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("from .models import VALUE\n", encoding="utf-8")
    (package / "models.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "from stateframe import VALUE\n\n"
        "def test_value_is_importable():\n"
        "    assert VALUE >= 1\n", encoding="utf-8")

    captured: list[tuple[list[bytes], str, str]] = []
    for label, source_root in (("head", baseline), ("guard-off", ROOT)):
        profile_source = source_root / "src" / "stateframe" / "profiles" / "r2hc3.json"
        profile = json.loads(profile_source.read_text(encoding="utf-8"))
        # Hold budgets constant and exclude advisory text whose wire delivery changed.
        profile["switches"].update({
            "REACT_REASONING_BUDGET_TOKENS": "4096",
            "STATEFRAME_HERO_OUTPUT_TOKENS": "24000",
            "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS": "16000",
            "STATEFRAME_JIT_CLEARING_LINES": "off",
            "STATEFRAME_REFUSAL_COMPACT": "off",
        })
        if label == "guard-off":
            profile["switches"]["STATEFRAME_FINAL_DELIVERY_IMPORT"] = "off"
        profile_path = tmp_path / f"{label}-profile.json"
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        script = Script({
            "model": "scripted", "tokenize": {"mode": "ok"},
            "steps": [
                {"tool": "str_replace", "required": True, "arguments": {
                    "path": "src/stateframe/models.py", "old_str": "VALUE = 1",
                    "new_str": "VALUE = 2", "why": "Update the visible value"}},
                {"tool": "str_replace", "required": True, "arguments": {
                    "path": "src/stateframe/models.py", "old_str": "VALUE = 2",
                    "new_str": "VALUE = 3", "why": "Finish the visible value update"}},
            ],
        })
        server = serve(script)
        user_home = tmp_path / f"{label}-home"
        user_home.mkdir()
        environment = {
            **os.environ,
            "HOME": str(user_home),
            "STATEFRAME_HOME": isolated_stateframe_home(),
            "PYTHONPATH": os.pathsep.join((
                str(source_root / "src"), str(source_root / "src" / "stateframe" / "engine"),
            )),
        }
        environment.pop("STATEFRAME_FINAL_DELIVERY_IMPORT", None)
        command = [
            sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
            "--task", "Update the package value and use both available turns.",
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--run-dir", str(tmp_path / f"{label}-run"), "--max-turns", "2",
            "--test-python", sys.executable, "--profile", str(profile_path), "--in-place", "--quiet",
        ]
        try:
            result = run_monitored(command, cwd=source_root, env=environment,
                                    capture_output=True, text=True, expected_seconds=scaled(240), check=False)
            assert result.returncode == 1, result.stdout[-2_000:] + result.stderr[-4_000:]
            script.assert_consumed()
            summary = json.loads(
                (tmp_path / f"{label}-run" / "summary.json").read_text(encoding="utf-8"))
            delivered_value = (tmp_path / f"{label}-run" / "workspace" / "src" / "stateframe"
                               / "models.py").read_text(encoding="utf-8")
            captured.append((script.request_bytes, str(summary.get("runtime_outcome")), delivered_value))
        finally:
            server.shutdown()
            server.server_close()

    assert captured[0] == captured[1]


class _GuardJournal:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.run_id = "guard-test"
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


class _GuardRuntime:
    def __init__(self, root: Path, journal_path: Path,
                 task_row: dict[str, object] | None = None) -> None:
        self.owner = SimpleNamespace(root=root, task_id="guard-task",
                                     task_row=task_row or {})
        self.journal = _GuardJournal(journal_path)
        self.step_limit = 6
        self._binding = {
            "product_revision": "revision",
            "branch_id": "branch",
            "product_files": {},
        }

    def binding(self) -> dict[str, object]:
        return self._binding

    def close_step(self, _messages: object) -> None:
        return None


def _check_tree(root: Path, *, module: str = "stateframe") -> tuple[Path, Path]:
    package = root / "src" / module
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    return package, root / "src"


def test_final_check_runs_through_restricted_check_sandbox(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    _package, import_root = _check_tree(root)
    runtime = _GuardRuntime(root, tmp_path / "run" / "worker" / "measurement" / "a" / "j.jsonl")
    captured: list[tuple[list[str], dict[str, str], dict[str, object]]] = []

    def isolated(command, _root, env, **_options):
        clean = {key: env[key] for key in ("PATH", "LANG", "LC_ALL") if key in env}
        clean.update(HOME=str(tmp_path / "sandbox-home"),
                     PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        return ["sandbox-wrapper", *command], clean

    def run(command, **options):
        captured.append((command, options["env"], options))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(kernel_test_isolation, "isolated_command", isolated)
    monkeypatch.setattr(final_delivery, "_run_child", run)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "host-secret")
    monkeypatch.setenv("HTTP_PROXY", "http://host-proxy.invalid")

    result = final_delivery._run_check(runtime, root, "stateframe", (import_root,), ())

    assert result["status"] == "passed"
    assert captured and captured[0][0][0] == "sandbox-wrapper"
    assert captured[0][0][1] == sys.executable
    assert captured[0][2]["cwd"] == root
    assert "AWS_ACCESS_KEY_ID" not in captured[0][1]
    assert "HTTP_PROXY" not in captured[0][1]
    assert captured[0][2]["timeout"] > 0


def test_final_check_imports_stateframe_without_running_cli(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "30")
    runtime = _GuardRuntime(
        ROOT, tmp_path / "run" / "worker" / "measurement" / "attempt" / "journal.jsonl",
        {"entry": {"path": "src/stateframe/__init__.py"}, "test_file_paths": []})

    result = final_delivery._run_product_check(runtime)

    assert result["status"] == "passed", result


def test_final_check_imports_unloaded_submodules_in_child_process(tmp_path):
    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    (package / "permissions.py").write_text("Permission = object\n", encoding="utf-8")
    (package / "authorized_api.py").write_text(
        "from .permissions import Decision\n", encoding="utf-8")
    runtime = _GuardRuntime(
        root, tmp_path / "run" / "worker" / "measurement" / "a" / "j.jsonl",
        {"entry": {"path": "src/stateframe/__init__.py"},
         "test_file_paths": [],
    })

    result = final_delivery._run_product_check(runtime)

    assert result["status"] == "failed"
    assert result["failing_module"] == "stateframe.authorized_api"
    assert "ImportError" in result["error"]

    (package / "permissions.py").write_text("Decision = object\n", encoding="utf-8")
    (package / "models.py").write_text("VALUE = missing_name\n", encoding="utf-8")
    (package / "__init__.py").write_text("from .models import VALUE\n", encoding="utf-8")
    root_import_result = final_delivery._run_product_check(runtime)

    assert root_import_result["status"] == "failed"
    assert root_import_result["failing_module"] == "stateframe.models"
    assert "NameError" in root_import_result["error"]


def test_final_check_uses_selected_project_interpreter(tmp_path, monkeypatch):
    import shlex

    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    project_site = tmp_path / "project-site"
    project_site.mkdir()
    (project_site / "project_only_dependency.py").write_text("VALUE = 7\n", encoding="utf-8")
    (package / "models.py").write_text(
        "import project_only_dependency\nVALUE = project_only_dependency.VALUE\n", encoding="utf-8")
    (package / "__init__.py").write_text("from .models import VALUE\n", encoding="utf-8")
    project_python = tmp_path / "project-python"
    project_python.write_text(
        "#!/bin/sh\n"
        f"export PYTHONPATH={shlex.quote(str(project_site))}\n"
        f"exec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
    project_python.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", str(project_python))
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, _root, _env, **_options: (
            command, {"PATH": os.environ.get("PATH", ""), "HOME": str(home),
                      "STATEFRAME_HOME": isolated_stateframe_home()}))
    runtime = _GuardRuntime(
        root, tmp_path / "run" / "worker" / "measurement" / "attempt" / "journal.jsonl",
        {"entry": {"path": "src/stateframe/__init__.py"}, "test_file_paths": []})

    result = final_delivery._run_product_check(runtime)

    assert result["status"] == "passed", result


def test_final_check_timeout_is_bounded_and_finalization_does_not_retry(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    slow_module = package / "sleeping.py"
    slow_module.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    runtime = _GuardRuntime(
        root, tmp_path / "run" / "worker" / "measurement" / "a" / "j.jsonl",
        {"entry": {"path": "src/stateframe/sleeping.py"},
         "test_file_paths": [],
    })
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "2")
    original_check = final_delivery._run_product_check
    check_calls = 0

    def counted_check(*args, **kwargs):
        nonlocal check_calls
        check_calls += 1
        return original_check(*args, **kwargs)

    monkeypatch.setattr(final_delivery, "_run_product_check", counted_check)
    started = time.monotonic()
    record = {"step": 1, "tool": "str_replace", "result": "APPLIED",
              "changes": [{"path": "src/stateframe/sleeping.py", "role": "product"}]}
    final_delivery.observe_closed_action(runtime, record, [])
    elapsed = time.monotonic() - started

    state = final_delivery._state(runtime)
    assert elapsed < 20.0, f"import timeout was not bounded: {elapsed:.2f}s"
    assert state["timed_out"] is True
    assert state["latest_failure"]["failing_module"] == "stateframe.sleeping"
    # A hung module before done is a red the model can repair.
    assert "import of stateframe.sleeping made no progress for 2 s" in state["notice_pending"]
    assert state["repair_step"] == 2

    final_delivery.finalize_delivery(runtime, {"result": "BUDGET_STOP"}, None)

    deliveries = [fields for kind, fields in runtime.journal.events
                  if kind == "final_delivery_import"]
    assert check_calls == 1
    assert len(deliveries) == 1
    assert deliveries[0]["status"] == "check_inconclusive"
    assert deliveries[0]["action"] == "deliver_as_is"
    assert deliveries[0]["failing_module"] == "stateframe.sleeping"
    assert "made no progress" in deliveries[0]["error"]


def test_check_timeout_uses_remaining_run_finalize_window(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    _package, import_root = _check_tree(root)
    runtime = _GuardRuntime(root, tmp_path / "run" / "worker" / "measurement" / "a" / "j.jsonl")
    monkeypatch.setenv("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC",
                       str(time.monotonic()))
    monkeypatch.setenv("STATEFRAME_RUN_WALL_SECONDS", "54")
    timeouts: list[float] = []

    def isolated(command, _root, env, **_options):
        return ["sandbox-wrapper", *command], {"PATH": env.get("PATH", "")}

    def run(command, **options):
        timeouts.append(options["timeout"])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(kernel_test_isolation, "isolated_command", isolated)
    monkeypatch.setattr(final_delivery, "_run_child", run)

    result = final_delivery._run_check(
        runtime, root, "stateframe", (import_root,), (), terminal=True)

    assert result["status"] == "passed"
    assert len(timeouts) == 1
    assert 0 < timeouts[0] <= 4.9


def test_static_timeout_does_not_hide_a_reported_import_failure(tmp_path, monkeypatch):
    import kernel_test_python

    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    monkeypatch.delenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", raising=False)
    monkeypatch.delenv("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(kernel_test_python, "selected_test_python", lambda: sys.executable)
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, _root, environment, **_options: (command, environment))
    failure = json.dumps({"stateframe_final_delivery_import": {
        "event": "failed", "module": "fixture.broken",
        "error": "ModuleNotFoundError: No module named 'fixture.missing'"}})
    passed = json.dumps({"stateframe_final_delivery_import": {
        "event": "passed", "module": "fixture"}})
    static_started = json.dumps({"stateframe_static_delivery_check": {
        "status": "running", "findings": []}})
    observed_timeouts: list[float] = []

    def timed_out(command, **options):
        observed_timeouts.append(options["idle_timeout"])
        raise subprocess.TimeoutExpired(
            command, options["timeout"], output="\n".join(
                (failure, passed, static_started)).encode())

    monkeypatch.setattr(final_delivery, "_run_child", timed_out)
    outcome = final_delivery._run_check(
        object(), tmp_path, "fixture", (tmp_path,), ())

    assert observed_timeouts == [10.0]
    assert outcome["status"] == "failed", outcome
    assert outcome["failing_module"] == "fixture.broken", outcome
    assert outcome["checks"]["import"]["status"] == "failed", outcome
    assert "ModuleNotFoundError" in outcome["checks"]["import"]["summary"]
    assert outcome["checks"]["static"]["status"] == "timeout", outcome


def test_static_timeout_after_repair_clears_the_previous_import_failure(
        tmp_path, monkeypatch):
    import kernel_test_python

    root = tmp_path / "repo"
    _check_tree(root)
    runtime = _GuardRuntime(root, tmp_path / "run" / "journal.jsonl")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "10")
    monkeypatch.delenv("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(kernel_test_python, "selected_test_python", lambda: sys.executable)
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, _root, environment, **_options: (command, environment))
    passed = json.dumps({"stateframe_final_delivery_import": {
        "event": "passed", "module": "stateframe"}})
    static_started = json.dumps({"stateframe_static_delivery_check": {
        "status": "running", "findings": []}})
    child_calls: list[list[str]] = []

    def run_child(command, **_options):
        child_calls.append(command)
        if len(child_calls) == 1:
            raise subprocess.TimeoutExpired(command, 10, output=(
                passed + "\n" + static_started).encode())
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(final_delivery, "_run_child", run_child)
    monkeypatch.setattr(
        final_delivery, "_run_product_check",
        lambda _runtime, **_kwargs: final_delivery._run_check(
            runtime, root, "stateframe", (root / "src",),
            ("tests/test_visible.py",)))
    state = final_delivery._state(runtime)
    state.update({
        "latest_failure": {"status": "failed", "failing_module": "stateframe.old",
                           "error": "previous import failure"},
        "repair_used": True,
        "notice_delivered": True,
    })
    checkpoint_steps: list[int] = []
    restores: list[str] = []
    monkeypatch.setattr(
        final_delivery, "_capture_checkpoint",
        lambda _runtime, _state, record: checkpoint_steps.append(int(record["step"]))
        or "checkpoint-repaired")
    monkeypatch.setattr(
        final_delivery, "_restore_checkpoint",
        lambda *_args, **_kwargs: restores.append("restore") or ("old-checkpoint", "ACTIVATED"))

    final_delivery.observe_closed_action(runtime, {
        "step": 2, "tool": "str_replace", "result": "APPLIED",
        "changes": [{"path": "src/stateframe/__init__.py", "role": "product"}],
    }, [])

    outcome = state["latest_check"]
    assert outcome["checks"]["import"]["status"] == "passed", outcome
    assert outcome["checks"]["collect"]["status"] == "passed", outcome
    assert outcome["checks"]["static"]["status"] == "timeout", outcome
    assert state["latest_failure"] is None, state
    assert checkpoint_steps == [2]
    assert final_delivery.close_before_done(runtime, [], 3) is None
    assert restores == [], "done restored an older checkpoint after import and collection passed"
    assert len(child_calls) == 2


def test_checkpoint_covers_existing_product_files_not_edited_yet(tmp_path):
    root = tmp_path / "repo"
    _check_tree(root)
    runner = root / "runner.py"
    runner.write_text("VALUE = 'before edit'\n", encoding="utf-8")
    run_root = tmp_path / "run"
    runtime = _GuardRuntime(
        root, run_root / "worker" / "measurement" / "a" / "j.jsonl",
        {"_bridge_capture": str(run_root / "worker" / "candidates")},
    )
    runtime._binding["product_files"] = {
        "src/stateframe/__init__.py": "digest-a",
        "runner.py": "digest-runner",
    }
    state = final_delivery._state(runtime)
    state["paths"].add("src/stateframe/__init__.py")

    checkpoint_id = final_delivery._capture_checkpoint(runtime, state, {"step": 1})

    assert checkpoint_id is not None
    checkpoint = state["store"].get(checkpoint_id)
    assert checkpoint is not None
    assert "runner.py" in checkpoint.manifest.paths
    runner.write_text("VALUE = 'edited after checkpoint'\n", encoding="utf-8")
    state["paths"].add("runner.py")

    restored_id, status = final_delivery._restore_checkpoint(runtime, state)

    assert restored_id == checkpoint_id
    assert status == "ACTIVATED"
    assert runner.read_text(encoding="utf-8") == "VALUE = 'before edit'\n"


def test_target_path_selects_import_package_when_distribution_name_differs(tmp_path):
    root = tmp_path / "repo"
    _check_tree(root)
    (root / "pyproject.toml").write_text(
        "[project]\nname = 'different-distribution'\nversion = '1.0'\n", encoding="utf-8")
    runtime = _GuardRuntime(root, tmp_path / "run" / "journal.jsonl", {
        "entry": {"path": "src/stateframe/models.py"},
        "test_file_paths": ["tests/test_visible.py"],
    })

    project = final_delivery._project_module(root, runtime)

    assert project == ("stateframe", (root / "src",))


def test_visible_collection_clears_pytest_addopts_and_config_addopts(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    _package, import_root = _check_tree(root)
    declared = root / "tests" / "test_visible.py"
    declared.parent.mkdir()
    declared.write_text("def test_visible(): pass\n", encoding="utf-8")
    runtime = _GuardRuntime(root, tmp_path / "run" / "journal.jsonl")
    commands: list[list[str]] = []
    environments: list[dict[str, str]] = []

    def isolated(command, _root, env, **_options):
        assert "PYTEST_ADDOPTS" not in env
        return ["sandbox-wrapper", *command], {"PATH": env.get("PATH", "")}

    def run(command, **options):
        commands.append(command)
        environments.append(options["env"])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setenv("PYTEST_ADDOPTS", "tests/test_undeclared.py")
    monkeypatch.setattr(kernel_test_isolation, "isolated_command", isolated)
    monkeypatch.setattr(final_delivery, "_run_child", run)

    result = final_delivery._run_check(
        runtime, root, "stateframe", (import_root,), ("tests/test_visible.py",))

    assert result["status"] == "passed"
    assert len(commands) == 2
    assert "PYTEST_ADDOPTS" not in environments[-1]
    assert "'-o', 'addopts='" in commands[-1][-1]
    assert "tests/test_visible.py" in commands[-1][-1]
    assert "tests/test_undeclared.py" not in commands[-1]


def test_deleted_declared_visible_test_stays_in_collection_paths(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    runtime = _GuardRuntime(root, tmp_path / "journal.jsonl", {
        "test_file_paths": ["tests/test_only_visible.py"],
    })

    assert final_delivery._visible_tests(runtime, root) == ("tests/test_only_visible.py",)


def test_visible_collection_honors_explicit_check_selection(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    runtime = _GuardRuntime(root, tmp_path / "journal.jsonl", {
        "public_check_paths": ["tests/test_selected.py"],
        "test_file_paths": ["tests/test_selected.py", "tests/test_undeclared.py",
                             "tests/fixtures/input.json"],
        "public_tests": {"tests/test_selected.py": "", "tests/test_undeclared.py": ""},
    })

    assert final_delivery._visible_tests(runtime, root) == ("tests/test_selected.py",)


def test_checkpoint_restores_pytest_config_after_collection_break(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    package.joinpath("models.py").write_text("VALUE = 1\n", encoding="utf-8")
    package.joinpath("__init__.py").write_text("from .models import VALUE\n", encoding="utf-8")
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_visible.py").write_text("def test_visible(): assert True\n", encoding="utf-8")
    config = root / "pytest.ini"
    valid_config = "[pytest]\ntestpaths = tests\npython_files = test_*.py\n"
    config.write_text(valid_config, encoding="utf-8")
    run_root = tmp_path / "run"
    runtime = _GuardRuntime(
        root, run_root / "worker" / "measurement" / "attempt" / "journal.jsonl",
        {"entry": {"path": "src/stateframe/__init__.py"},
         "public_check_paths": ["tests/test_visible.py"],
         "test_file_paths": ["tests/test_visible.py"],
         "_bridge_capture": str(run_root / "worker" / "candidates")})
    runtime._binding["product_files"] = {
        "src/stateframe/__init__.py": "digest-init",
        "src/stateframe/models.py": "digest-models",
    }
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    final_delivery.observe_closed_action(runtime, {
        "step": 1, "tool": "str_replace", "result": "APPLIED",
        "changes": [{"path": "src/stateframe/models.py", "role": "product"}],
    }, [])
    state = final_delivery._state(runtime)
    assert state["latest_checkpoint_id"] is not None

    config.write_text("[pytest\n", encoding="utf-8")
    final_delivery.observe_closed_action(runtime, {
        "step": 2, "tool": "str_replace", "result": "APPLIED",
        "changes": [{"path": "pytest.ini", "role": "harness"}],
    }, [])
    assert state["latest_failure"] is not None

    final_delivery.finalize_delivery(runtime, {"result": "BUDGET_STOP"}, None)

    assert config.read_text(encoding="utf-8") == valid_config


def test_failed_repair_edit_does_not_rearm_import_diagnostic(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    _check_tree(root)
    runtime = _GuardRuntime(root, tmp_path / "journal.jsonl")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.setattr(final_delivery, "_run_product_check", lambda _runtime: {
        "status": "failed", "failing_module": "stateframe.models", "error": "NameError",
    })
    messages: list[dict] = []
    first = {"step": 1, "tool": "str_replace", "result": "APPLIED", "changes": []}
    repair = {"step": 2, "tool": "str_replace", "result": "APPLIED", "changes": []}

    final_delivery.observe_closed_action(runtime, first, messages)
    final_delivery.deliver_notice(runtime, messages, messages)
    final_delivery.begin_turn(runtime, 2)
    final_delivery.observe_closed_action(runtime, repair, messages)

    state = final_delivery._state(runtime)
    assert state["repair_used"] is True
    assert state["notice_pending"] is None
    assert state["notice_delivered"] is True


def test_intermediate_timeout_does_not_skip_a_later_corrective_edit(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    _check_tree(root)
    runtime = _GuardRuntime(root, tmp_path / "journal.jsonl")
    outcomes = iter((
        {"status": "passed", "failing_module": None, "error": ""},
        {"status": "timeout", "failing_module": "stateframe.slow", "error": "import timeout"},
        {"status": "passed", "failing_module": None, "error": ""},
    ))
    check_calls = 0
    checkpoint_steps: list[int] = []

    def check(_runtime, **_options):
        nonlocal check_calls
        check_calls += 1
        return next(outcomes)

    def capture(_runtime, _state, record):
        checkpoint_steps.append(int(record["step"]))
        return f"checkpoint-{record['step']}"

    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.setattr(final_delivery, "_run_product_check", check)
    monkeypatch.setattr(final_delivery, "_capture_checkpoint", capture)
    for step in (1, 2, 3):
        final_delivery.observe_closed_action(runtime, {
            "step": step, "tool": "str_replace", "result": "APPLIED",
            "changes": [{"path": "src/stateframe/__init__.py", "role": "product"}],
        }, [])

    state = final_delivery._state(runtime)
    assert check_calls == 3
    assert state["timed_out"] is False
    assert state["latest_check"]["status"] == "passed"
    assert state["latest_failure"] is None
    assert checkpoint_steps == [1, 3]


def test_submission_rechecks_and_restores_mutation_after_done_close(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    models = package / "models.py"
    models.write_text("VALUE = 'passing checkpoint'\n", encoding="utf-8")
    tests = root / "tests"
    tests.mkdir()
    visible = tests / "test_visible.py"
    visible.write_text("def test_visible(): pass\n", encoding="utf-8")
    run_root = tmp_path / "run"
    candidate_dir = run_root / "worker" / "candidates"
    runtime = _GuardRuntime(
        root, run_root / "worker" / "measurement" / "attempt" / "journal.jsonl",
        {"test_file_paths": ["tests/test_visible.py"],
         "_bridge_capture": str(candidate_dir)},
    )
    runtime._binding["product_files"] = {
        "src/stateframe/__init__.py": "digest-init",
        "src/stateframe/models.py": "digest-models",
    }
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.setattr(final_delivery, "_run_product_check", lambda _runtime, **_options: {
        "status": "passed", "failing_module": None, "error": "",
    })
    state = final_delivery._state(runtime)
    state["paths"].update({"src/stateframe/__init__.py", "src/stateframe/models.py"})
    final_delivery._capture_checkpoint(runtime, state, {"step": 1})
    assert final_delivery.close_before_done(runtime, [], 1) is None

    submission_root = tmp_path / "submission-workspace"
    submission_package = submission_root / "src" / "stateframe"
    submission_package.mkdir(parents=True)
    submission_models = submission_package / "models.py"
    submission_models.write_text("raise NameError('pending mutation')\n", encoding="utf-8")

    def check_after_mutation(_runtime, **options):
        workspace = options.get("workspace_root") or root
        checked_models = Path(workspace) / "src" / "stateframe" / "models.py"
        if checked_models.exists() and "pending mutation" in checked_models.read_text(encoding="utf-8"):
            return {"status": "failed", "failing_module": "stateframe.models",
                    "error": "NameError: pending mutation"}
        return {"status": "passed", "failing_module": None, "error": ""}

    monkeypatch.setattr(final_delivery, "_run_product_check", check_after_mutation)
    prepare = getattr(final_delivery, "prepare_submission", None)
    assert callable(prepare), "submission needs a guard check after pending mutations settle"
    assert prepare(runtime, workspace_root=submission_root) is True
    checkpoint_capture = sorted(candidate_dir.glob("[0-9][0-9][0-9][0-9].json"))[-1]
    checkpoint_marker = checkpoint_capture.with_name(
        f"{checkpoint_capture.stem}.final-import.json")
    marker_record = json.loads(checkpoint_marker.read_text(encoding="utf-8"))
    assert marker_record["schema"] == "stateframe-final-delivery-import-checkpoint/1"
    assert marker_record["checkpoint_id"] == state["latest_checkpoint_id"]
    assert "src/stateframe/models.py" in marker_record["file_hashes"]

    from kernel_done_is_submit_authority import artifact_digest, submit_done

    source = submission_models.read_text(encoding="utf-8")
    seal = submit_done(
        runtime, source="model", destination=tmp_path / "submissions", task_id="guard-task",
        sources={"src/stateframe/models.py": source},
        parent_sources={"src/stateframe/models.py": "VALUE = 'parent'\n"},
    )
    assert source == "VALUE = 'passing checkpoint'\n"
    assert seal.artifact_digest == artifact_digest(
        {"src/stateframe/models.py": "VALUE = 'passing checkpoint'\n"})
    assert state["terminal_restore"]["restore_status"] == "ACTIVATED"

    def unexpected_recheck(_runtime, **_options):
        raise AssertionError("the known passing checkpoint should not consume the finalize reserve")

    monkeypatch.setattr(final_delivery, "_run_product_check", unexpected_recheck)
    final_delivery.finalize_delivery(runtime, {"result": "DONE"}, None)
    deliveries = [fields for kind, fields in runtime.journal.events
                  if kind == "final_delivery_import"]
    assert len(deliveries) == 1
    assert deliveries[0]["action"] == "restored_checkpoint"


def test_collection_error_keeps_failing_submodule_and_exception(tmp_path):
    root = tmp_path / "repo"
    import_roots = (root / "src",)
    output = (
        "ERROR collecting tests/test_visible.py\n"
        "Traceback (most recent call last):\n"
        f'  File "{root}/tests/test_visible.py", line 1, in <module>\n'
        "    import stateframe.broken\n"
        "ModuleNotFoundError: No module named 'stateframe.broken'\n"
        "no tests collected, 1 error in 0.02s\n"
    )

    module = final_delivery._module_from_output(output, root, import_roots, "pytest_collection")
    summary = final_delivery._last_error(output, phase="collect")

    assert module == "stateframe.broken"
    assert "ModuleNotFoundError: No module named 'stateframe.broken'" in summary


def test_final_delivery_rechecks_when_engine_deadline_prevented_child_start(
        tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    _check_tree(root)
    runtime = _GuardRuntime(root, tmp_path / "run" / "journal.jsonl",
                            {"entry": {"path": "src/stateframe/__init__.py"}})
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, _root, env, **_options: (
            command, {**env, "HOME": str(home), "STATEFRAME_HOME": isolated_stateframe_home()}))
    monkeypatch.setattr(
        final_delivery, "_remaining_check_time",
        lambda *, terminal: 5.0 if terminal else 0.0)
    child_runs: list[list[str]] = []

    def complete_child(command, **_options):
        child_runs.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(final_delivery, "_run_child", complete_child)

    failure = final_delivery._run_product_check(runtime)

    assert failure["status"] == "timeout"
    assert failure.get("retryable_terminal_check") is True
    assert child_runs == [], "the engine deadline should prevent the first child from starting"
    state = final_delivery._state(runtime)
    state["timed_out"] = True
    state["latest_failure"] = failure

    assert final_delivery.close_before_done(runtime, [], 1) is None
    assert child_runs == [], "done closure should leave the reserve for final submission"

    final_delivery.finalize_delivery(runtime, {"result": "BUDGET_STOP"}, None)

    deliveries = [fields for kind, fields in runtime.journal.events
                  if kind == "final_delivery_import"]
    assert len(child_runs) == 1, "the terminal import check should use the remaining allowance"
    assert len(deliveries) == 1
    assert deliveries[0]["status"] == "passed"
    assert deliveries[0]["action"] == "deliver_candidate"


def test_final_check_imports_modules_below_implicit_namespace_subpackages(
        tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    namespace_package = package / "engine"
    namespace_package.mkdir()
    (package / "permissions.py").write_text("Permission = object\n", encoding="utf-8")
    (namespace_package / "kernel_test_python.py").write_text(
        "from ..permissions import Decision\n", encoding="utf-8")
    runtime = _GuardRuntime(
        root, tmp_path / "run" / "journal.jsonl",
        {"entry": {"path": "src/stateframe/__init__.py"}, "test_file_paths": []})
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)

    result = final_delivery._run_product_check(runtime)

    assert result["status"] == "failed", result
    assert result["failing_module"] == "stateframe.engine.kernel_test_python", result
    assert "ImportError" in result["error"]


def test_final_check_skips_unselected_tests_inside_product_package(
        tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    package_tests = package / "tests"
    package_tests.mkdir()
    (package_tests / "__init__.py").write_text("\n", encoding="utf-8")
    (package_tests / "test_private.py").write_text(
        "import unavailable_test_only_dependency\n", encoding="utf-8")
    visible_test = root / "tests" / "test_visible.py"
    visible_test.parent.mkdir()
    visible_test.write_text("def test_visible():\n    assert True\n", encoding="utf-8")
    runtime = _GuardRuntime(
        root, tmp_path / "run" / "journal.jsonl",
        {"entry": {"path": "src/stateframe/__init__.py"},
         "public_check_paths": ["tests/test_visible.py"],
         "test_file_paths": ["tests/test_visible.py"]})
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)

    result = final_delivery._run_product_check(runtime)

    assert result["status"] == "passed", result
    assert result["visible_test_paths"] == ["tests/test_visible.py"]


def test_final_check_continues_after_package_entrypoint_exits_zero(
        tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    package, _import_root = _check_tree(root)
    (package / "__init__.py").write_text(
        "import sys\nsys.exit(0)\n", encoding="utf-8")
    (package / "models.py").write_text("VALUE = missing_name\n", encoding="utf-8")
    runtime = _GuardRuntime(
        root, tmp_path / "run" / "journal.jsonl",
        {"entry": {"path": "src/stateframe/__init__.py"}, "test_file_paths": []})
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)

    result = final_delivery._run_product_check(runtime)

    assert result["status"] == "failed", result
    assert result["failing_module"] == "stateframe.models", result
    assert "NameError" in result["error"]


def test_nested_pytest_config_is_eligible_and_checkpointed(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _check_tree(root)
    visible_test = root / "backend" / "tests" / "test_visible.py"
    visible_test.parent.mkdir(parents=True)
    visible_test.write_text("def test_visible():\n    assert True\n", encoding="utf-8")
    nested_config = root / "backend" / "pytest.ini"
    valid_config = "[pytest]\ntestpaths = tests\n"
    nested_config.write_text(valid_config, encoding="utf-8")
    run_root = tmp_path / "run"
    runtime = _GuardRuntime(
        root, run_root / "worker" / "measurement" / "attempt" / "journal.jsonl",
        {"entry": {"path": "src/stateframe/__init__.py"},
         "public_check_paths": ["backend/tests/test_visible.py"],
         "test_file_paths": ["backend/tests/test_visible.py"],
         "_bridge_capture": str(run_root / "worker" / "candidates")})
    record = {"step": 1, "changes": [{"path": "backend/pytest.ini", "role": "harness"}]}

    eligible = final_delivery._eligible_changes(runtime, record)
    state = final_delivery._state(runtime)
    state["paths"].update(eligible)
    checkpoint_id = final_delivery._capture_checkpoint(runtime, state, record)

    assert eligible == {"backend/pytest.ini"}
    assert checkpoint_id is not None
    checkpoint = state["store"].get(checkpoint_id)
    assert checkpoint is not None
    assert "backend/pytest.ini" in checkpoint.manifest.paths

    nested_config.write_text("[pytest\n", encoding="utf-8")
    restored_id, restore_status = final_delivery._restore_checkpoint(runtime, state)

    assert restored_id == checkpoint_id
    assert restore_status == "ACTIVATED"
    assert nested_config.read_text(encoding="utf-8") == valid_config
