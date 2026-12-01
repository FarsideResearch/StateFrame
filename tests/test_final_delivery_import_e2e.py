"""A final broken edit must not make the delivered Python package unimportable."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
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
    imported = subprocess.run(
        [sys.executable, "-c", "import stateframe"], cwd=repo, env=environment,
        capture_output=True, text=True, timeout=scaled(20), check=False)
    collected = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
         "tests/test_visible.py"],
        cwd=repo, env=environment, capture_output=True, text=True,
        timeout=scaled(30), check=False)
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
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Set the package value, then stop at the two-turn limit.",
        "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "2", "--test-python", sys.executable,
        "--in-place", "--quiet",
    ]
    try:
        result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, timeout=scaled(240), check=False)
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
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Set VALUE to 3 and repair any final import error.",
        "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "3", "--test-python", sys.executable,
        "--in-place", "--quiet",
    ]
    try:
        result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, timeout=scaled(240), check=False)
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
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Set VALUE to 3 and defer completion for any final import error.",
        "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "3", "--test-python", sys.executable,
        "--in-place", "--quiet",
    ]
    try:
        result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, timeout=scaled(240), check=False)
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


def test_r2hc3_enables_final_delivery_import_guard() -> None:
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
            result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                    text=True, timeout=scaled(240), check=False)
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
    baseline = pinned_tree("c37ddf28", tmp_path_factory)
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
            result = subprocess.run(command, cwd=source_root, env=environment,
                                    capture_output=True, text=True, timeout=scaled(240), check=False)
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
