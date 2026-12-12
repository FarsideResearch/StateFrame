"""Static delivery checks reject function-body defects hidden from imports."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import EngineRunTimeout, run_monitored
from stateframe.scripted_endpoint import Script, serve
from tools.pinned_tree import pinned_tree
import kernel_final_delivery_import as final_delivery
import kernel_static_delivery_check as static_check


ROOT = Path(__file__).resolve().parents[1]


def _shutdown_server(server) -> None:
    errors: list[BaseException] = []

    def shutdown() -> None:
        try:
            server.shutdown()
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=shutdown, daemon=True)
    worker.start()
    worker.join(timeout=scaled(10))
    server.server_close()
    if worker.is_alive():
        pytest.fail("scripted endpoint shutdown did not reach the serving loop exit",
                    pytrace=False)
    if errors:
        pytest.fail(f"scripted endpoint shutdown failed: {type(errors[0]).__name__}",
                    pytrace=False)


def _broken_permissions_repo(repo: Path) -> None:
    package = repo / "src" / "permissions_app"
    tests = repo / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'permissions-app'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npython_files = ['test_*.py']\n"
        "pythonpath = ['src']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("VISIBLE = True\n", encoding="utf-8")
    (package / "document_api.py").write_text(
        "class DocumentAPI:\n    pass\n", encoding="utf-8")
    (package / "permissions.py").write_text(
        "from .document_api import DocumentAPI\n\n"
        "class PermissionService:\n"
        "    def __init__(self, api: DocumentAPI):\n"
        "        self.api = api\n\n"
        "    def folder(self, folder_id):\n"
        "        return self.api.get_folder(folder_id)\n\n"
        "    def document(self, document_id):\n"
        "        return self.api.get_document(document_id)\n",
        encoding="utf-8")
    (package / "authorized_api.py").write_text(
        "def authorize(request):\n"
        "    return isinstance(request, AccessRequest)\n",
        encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "from permissions_app import VISIBLE\n\n"
        "def test_visible_package_imports():\n"
        "    assert VISIBLE\n",
        encoding="utf-8")


def _single_method_repo(repo: Path) -> None:
    package = repo / "src" / "permissions_app"
    package.mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'permissions-app'\nversion = '0.1'\n"
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npythonpath = ['src']\n",
        encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "document_api.py").write_text(
        "class DocumentAPI:\n    pass\n", encoding="utf-8")
    (package / "permissions.py").write_text(
        "from .document_api import DocumentAPI\n\n"
        "def folder(api: DocumentAPI):\n"
        "    return api.get_folder('folder')\n",
        encoding="utf-8")


def _run_scripted_engine(
        tmp_path: Path,
        engine_root: Path,
        repo: Path,
        script: Script,
        *,
        label: str,
        max_turns: int,
        switch_values: dict[str, str],
) -> tuple[subprocess.CompletedProcess[str], list[bytes], list[dict[str, object]], Path]:
    run_dir = tmp_path / f"run-{label}"
    user_home = tmp_path / f"home-{label}"
    user_home.mkdir()
    profile = json.loads((engine_root / "src" / "stateframe" / "profiles" / "r2hc3.json").read_text(
        encoding="utf-8"))
    registry = json.loads((engine_root / "src" / "stateframe" / "engine" /
                           "switch-registry.json").read_text(encoding="utf-8"))
    for name, value in switch_values.items():
        if name in registry.get("switches", {}):
            profile.setdefault("switches", {})[name] = value
            profile.setdefault("sources", {})[name] = "env"
    profile_path = tmp_path / f"profile-{label}.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith("STATEFRAME_")
    }
    environment.update({
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "PYTHONPATH": os.pathsep.join((str(engine_root / "src"),
                                        str(engine_root / "src" / "stateframe" / "engine"))),
    })
    server = serve(script)
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Review the package and finish when the requested change is sound.",
        "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", str(max_turns), "--test-python", sys.executable,
        "--profile", str(profile_path), "--quiet",
    ]
    try:
        try:
            result = run_monitored(command, cwd=engine_root, env=environment, capture_output=True,
                                    text=True, expected_seconds=scaled(240), check=False)
        except EngineRunTimeout:
            pytest.fail(f"scripted {label} run did not reach its terminal response", pytrace=False)
        script.assert_consumed()
        return result, list(script.request_bytes), measurement_events(run_dir), run_dir
    finally:
        _shutdown_server(server)


def test_done_refuses_importable_but_statically_broken_package(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _broken_permissions_repo(repo)
    run_dir = tmp_path / "run"
    user_home = tmp_path / "home"
    user_home.mkdir()
    script = Script({
        "model": "scripted",
        "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "done", "required": True,
             "arguments": {"summary": "The permissions code is complete."}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/permissions_app/document_api.py",
                "old_str": "class DocumentAPI:\n    pass\n",
                "new_str": ("class DocumentAPI:\n"
                            "    def get_folder(self, folder_id):\n"
                            "        return folder_id\n\n"
                            "    def get_document(self, document_id):\n"
                            "        return document_id\n"),
                "why": "Define the methods used by permission checks"}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/permissions_app/authorized_api.py",
                "old_str": "def authorize(request):\n    return isinstance(request, AccessRequest)\n",
                "new_str": ("class AccessRequest:\n    pass\n\n"
                            "def authorize(request):\n"
                            "    return isinstance(request, AccessRequest)\n"),
                "why": "Define the request type used by authorization"}},
            {"tool": "done", "required": True,
             "arguments": {"summary": "The permissions methods and request type are defined."}},
        ],
    })
    server = serve(script)
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_STATIC_DELIVERY_CHECK": "on",
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"),
                                         str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Review the permissions package and finish only when it is sound.",
        "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "4", "--test-python", sys.executable,
        "--quiet",
    ]
    try:
        try:
            result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                    text=True, expected_seconds=scaled(240), check=False)
        except EngineRunTimeout:
            pytest.fail("scripted permission turn loop did not reach the repaired done response",
                        pytrace=False)
        assert result.returncode == 0, result.stdout[-2_000:] + result.stderr[-4_000:]
        script.assert_consumed()

        events = [row for row in measurement_events(run_dir)
                  if row.get("kind") == "static_delivery_check"]
        assert len(events) == 2, events
        refusal, accepted = events
        assert refusal.get("status") == "refused", refusal
        assert refusal.get("reason_code") == "STATIC_DELIVERY_CHECK_FAILED", refusal
        assert refusal.get("refusal_count") == 1, refusal
        assert refusal.get("accepted_with_report") is False, refusal
        report = str(refusal.get("report", ""))
        for item in ("permissions.py:8 get_folder", "permissions.py:11 get_document",
                     "authorized_api.py:2 AccessRequest"):
            assert item in report, report
        assert accepted.get("status") == "passed", accepted
        assert accepted.get("findings") == [], accepted
        assert accepted.get("accepted_with_report") is False, accepted
    finally:
        _shutdown_server(server)


def _package(tmp_path: Path, files: dict[str, str]) -> Path:
    package = tmp_path / "src" / "fixture"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    for relative, source in files.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return package


def test_checker_resolves_python_scopes_and_reports_only_missing_class_scope_name(
        tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "api.py": "class DocumentAPI:\n    pass\n",
        "scope.py": (
            "from __future__ import annotations\n"
            "from typing import TYPE_CHECKING\n"
            "from .api import DocumentAPI\n"
            "if TYPE_CHECKING:\n    from .api import DocumentAPI as TypeOnlyAPI\n"
            "CONDITIONAL = 3\n"
            "if CONDITIONAL:\n    CONDITIONAL_IMPORT = DocumentAPI\n"
            "__all__ = ['DocumentAPI', 'CONDITIONAL', 'CONDITIONAL_IMPORT', 'outer']\n"
            "def set_global():\n    global GENERATED\n    GENERATED = 1\n"
            "def read_global():\n    return GENERATED\n"
            "def outer(values):\n"
            "    captured = 1\n"
            "    def nested():\n        return captured\n"
            "    selected = [(last := item) for item in values]\n"
            "    try:\n        raise ValueError()\n"
            "    except ValueError as error:\n        handled = str(error)\n"
            "    class Inner:\n        local = 1\n        copy = local\n"
            "    def typed(value: 'TypeOnlyAPI'):\n        return value\n"
            "    def nonlocal_write():\n        nonlocal captured\n"
            "        captured += 1\n        return captured\n"
            "    return nested(), last, handled, Inner.copy, typed, nonlocal_write\n"
            "class ClassScope:\n"
            "    class_value = 1\n"
            "    def method(self):\n        return class_value\n"
        ),
    })
    findings = static_check.check_package("fixture", [package])
    assert [(row.path, row.name, row.kind) for row in findings] == [
        ("scope.py", "class_value", "undefined_name"),
    ]


def test_checker_flags_direct_local_calls_and_skips_dynamic_or_external_classes(
        tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "api.py": (
            "class BaseAPI:\n"
            "    def present(self):\n        return True\n\n"
            "class LocalAPI(BaseAPI):\n    pass\n"
        ),
        "calls.py": (
            "from .api import LocalAPI\n"
            "from third_party import ExternalBase\n"
            "class Dynamic:\n"
            "    def __getattr__(self, name):\n        return None\n"
            "class ExternalChild(ExternalBase):\n    pass\n"
            "def checked():\n"
            "    api = LocalAPI()\n"
            "    api.present()\n"
            "    return api.missing()\n"
            "def dynamic(value: Dynamic):\n    return value.missing()\n"
            "def external(value: ExternalChild):\n    return value.missing()\n"
        ),
        "star.py": (
            "from external_module import *\n"
            "def exported():\n    return supplied_by_star_import\n"
        ),
    })
    findings = static_check.check_package("fixture", [package])
    assert [(row.path, row.line, row.name, row.kind) for row in findings] == [
        ("calls.py", 11, "missing", "unknown_method"),
    ]


def test_checker_reports_missing_string_annotation_and_export_names(tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "exports.py": (
            "from __future__ import annotations\n"
            "__all__ = ['Public', 'MissingExport']\n"
            "class Public:\n    pass\n"
            "def typed(value: list['MissingType']):\n    return value\n"
        ),
    })
    findings = static_check.check_package("fixture", [package])
    assert [(row.line, row.name, row.kind) for row in findings] == [
        (2, "MissingExport", "undefined_export"),
        (5, "MissingType", "undefined_name"),
    ]


def test_done_accepts_with_report_after_three_static_refusals(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "off")
    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    events: list[tuple[str, dict[str, object]]] = []

    class Journal:
        def emit(self, kind: str, **fields: object) -> None:
            events.append((kind, fields))

    runtime = SimpleNamespace(close_step=lambda messages: None, journal=Journal())
    state = final_delivery._state(runtime)
    state["latest_static"] = {
        "status": "findings",
        "findings": [{"path": "permissions.py", "line": 12,
                      "name": "AccessRequest", "kind": "undefined_name"}],
    }
    replies = [final_delivery.close_before_done(runtime, (), step) for step in range(1, 5)]
    assert all(isinstance(reply, str) and "REFUSED STATIC_DELIVERY_CHECK" in reply
               for reply in replies[:3])
    assert replies[3] is None
    static_events = [fields for kind, fields in events if kind == "static_delivery_check"]
    assert [row["refusal_count"] for row in static_events] == [1, 2, 3, 3]
    assert [row["accepted_with_report"] for row in static_events] == [False, False, False, True]
    assert static_events[-1]["status"] == "accepted_with_report"
    assert "permissions.py:12 AccessRequest" in static_events[-1]["report"]


def test_static_only_edit_invalidates_a_cached_result(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "off")
    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    runtime = SimpleNamespace()
    state = final_delivery._state(runtime)
    state["latest_static"] = {"status": "findings", "findings": [{"name": "stale"}]}

    final_delivery.observe_closed_action(
        runtime,
        {"result": "APPLIED", "tool": "str_replace", "changes": [], "step": 1},
        (),
    )

    assert "latest_static" not in state


def test_static_child_timeout_is_journaled_and_does_not_refuse(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "off")
    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    events: list[tuple[str, dict[str, object]]] = []

    class Journal:
        def emit(self, kind: str, **fields: object) -> None:
            events.append((kind, fields))

    runtime = SimpleNamespace(close_step=lambda messages: None, journal=Journal())
    state = final_delivery._state(runtime)
    state["latest_static"] = {"status": "timeout", "findings": [], "summary": "bounded timeout"}
    assert final_delivery.close_before_done(runtime, (), 1) is None
    static_events = [fields for kind, fields in events if kind == "static_delivery_check"]
    assert len(static_events) == 1
    assert static_events[0]["status"] == "timeout"
    assert static_events[0]["refusal_count"] == 0
    assert static_events[0]["accepted_with_report"] is False


def test_import_walk_timeout_during_static_check_is_nonblocking(monkeypatch, tmp_path: Path) -> None:
    import kernel_test_isolation
    import kernel_test_python

    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", "1")
    monkeypatch.setattr(kernel_test_python, "selected_test_python", lambda: sys.executable)
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, root, environment, **kwargs: (command, environment))
    passed = json.dumps({"stateframe_final_delivery_import": {
        "event": "passed", "module": "fixture"}})
    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs.get("timeout", 1),
                                        output=passed)

    monkeypatch.setattr(final_delivery, "_run_child", timed_out)
    outcome = final_delivery._run_check(
        object(), tmp_path, "fixture", (tmp_path,), (), terminal=False)
    assert outcome["status"] == "skipped", outcome
    assert outcome["checks"]["import"]["status"] == "passed", outcome
    assert outcome["checks"]["static"]["status"] == "timeout", outcome
    assert outcome["checks"]["collect"]["status"] == "skipped_no_visible_tests", outcome


def test_r2hc3_ships_static_delivery_check_on() -> None:
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text(
        encoding="utf-8"))
    registry = json.loads((ROOT / "src/stateframe/engine/switch-registry.json").read_text(
        encoding="utf-8"))
    assert profile["switches"]["STATEFRAME_STATIC_DELIVERY_CHECK"] == "on"
    assert "STATEFRAME_STATIC_DELIVERY_CHECK" in registry["switches"]


def test_static_delivery_check_off_matches_absent_profile_request_bytes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _broken_permissions_repo(repo)
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text(
        encoding="utf-8"))
    profile_path = tmp_path / "profile.json"
    captured: list[list[bytes]] = []
    for mode in ("off", "absent"):
        profile_copy = json.loads(json.dumps(profile))
        if mode == "off":
            profile_copy["switches"]["STATEFRAME_STATIC_DELIVERY_CHECK"] = "off"
            profile_copy["sources"]["STATEFRAME_STATIC_DELIVERY_CHECK"] = "env"
        else:
            profile_copy["switches"].pop("STATEFRAME_STATIC_DELIVERY_CHECK", None)
            profile_copy["sources"].pop("STATEFRAME_STATIC_DELIVERY_CHECK", None)
        profile_path.write_text(json.dumps(profile_copy), encoding="utf-8")
        script = Script({
            "model": "scripted", "tokenize": {"mode": "ok"},
            "steps": [
                {"tool": "str_replace", "required": True, "arguments": {
                    "path": "src/permissions_app/document_api.py",
                    "old_str": "class DocumentAPI:\n    pass\n",
                    "new_str": "class DocumentAPI:\n    value = 1\n",
                    "why": "Update the visible document API"}},
                {"tool": "done", "required": True,
                 "arguments": {"summary": "The document API update is complete."}},
            ],
        })
        server = serve(script)
        run_dir = tmp_path / f"run-{mode}"
        user_home = tmp_path / f"home-{mode}"
        user_home.mkdir()
        environment = {
            **os.environ,
            "HOME": str(user_home),
            "STATEFRAME_HOME": isolated_stateframe_home(),
            "PYTHONPATH": os.pathsep.join((str(ROOT / "src"),
                                             str(ROOT / "src" / "stateframe" / "engine"))),
        }
        environment.pop("STATEFRAME_STATIC_DELIVERY_CHECK", None)
        command = [
            sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
            "--task", "Update the API value and finish the package task.",
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--run-dir", str(run_dir), "--max-turns", "2", "--test-python", sys.executable,
            "--profile", str(profile_path), "--quiet",
        ]
        try:
            try:
                result = run_monitored(command, cwd=ROOT, env=environment, capture_output=True,
                                        text=True, expected_seconds=scaled(240), check=False)
            except EngineRunTimeout:
                pytest.fail(f"static switch {mode} run did not reach its done response",
                            pytrace=False)
            assert result.returncode == 0, result.stdout[-2_000:] + result.stderr[-4_000:]
            script.assert_consumed()
            captured.append(list(script.request_bytes))
        finally:
            _shutdown_server(server)
    assert captured[0] == captured[1]


def test_static_checker_reports_no_findings_in_stateframe_sources() -> None:
    findings = static_check.check_package(
        "stateframe", [ROOT / "src" / "stateframe"], workspace_root=ROOT)
    assert findings == ()


def test_static_timeout_still_collects_a_deleted_visible_test(monkeypatch, tmp_path: Path) -> None:
    import kernel_test_isolation
    import kernel_test_python

    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    monkeypatch.delenv("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(kernel_test_python, "selected_test_python", lambda: sys.executable)
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, root, environment, **kwargs: (command, environment))
    clock = {"now": 0.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])
    imported = json.dumps({"stateframe_final_delivery_import": {
        "event": "passed", "module": "fixture"}})
    checker_started = json.dumps({"stateframe_static_delivery_check": {
        "status": "running", "findings": []}})
    calls: list[list[str]] = []

    def run_child(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            clock["now"] = 10.0
            raise subprocess.TimeoutExpired(
                command, kwargs["timeout"], output=(imported + "\n" + checker_started).encode())
        return subprocess.CompletedProcess(
            command, 4, stdout="",
            stderr="FileNotFoundError: tests/test_deleted.py\nno tests collected\n")

    monkeypatch.setattr(final_delivery, "_run_child", run_child)
    outcome = final_delivery._run_check(
        object(), tmp_path, "fixture", (tmp_path,), ("tests/test_deleted.py",), terminal=False)

    assert len(calls) == 2, "visible-test collection did not run after static timeout"
    assert outcome["checks"]["static"]["status"] == "timeout"
    assert outcome["checks"]["collect"]["status"] == "failed"
    assert "tests/test_deleted.py" in outcome["checks"]["collect"]["summary"]
    assert outcome["status"] == "failed"


def test_import_failure_and_visible_collection_survive_static_child_timeout(
        monkeypatch, tmp_path: Path) -> None:
    import kernel_test_isolation
    import kernel_test_python

    package = tmp_path / "src" / "fixture"
    tests = tmp_path / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "broken.py").write_text(
        "import missing_fixture_dependency\n", encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "def test_visible_collection_runs():\n    assert True\n", encoding="utf-8")
    user_home = tmp_path / "home"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    monkeypatch.delenv("STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", raising=False)
    monkeypatch.delenv("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(kernel_test_python, "selected_test_python", lambda: sys.executable)
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, root, environment, **kwargs: (command, environment))

    original_read_text = Path.read_text

    def slow_static_child(path: Path, *args, **kwargs) -> str:
        source = original_read_text(path, *args, **kwargs)
        if path.name == "kernel_static_delivery_check.py":
            return source + "\nimport time; time.sleep(15)\n"
        return source

    monkeypatch.setattr(Path, "read_text", slow_static_child)

    real_monotonic = time.monotonic
    clock = {"exhausted": False}

    def logical_monotonic() -> float:
        return real_monotonic() + (11.0 if clock["exhausted"] else 0.0)

    monkeypatch.setattr(time, "monotonic", logical_monotonic)
    real_run = final_delivery._run_child
    calls: list[list[str]] = []
    requested_timeouts: list[float] = []
    idle_windows: list[float | None] = []
    timed_out_output: list[bytes | str] = []

    def run_real_child(command: list[str], *args, **kwargs):
        calls.append(command)
        run_kwargs = dict(kwargs)
        requested_timeout = run_kwargs.pop("timeout")
        requested_timeouts.append(requested_timeout)
        idle_windows.append(run_kwargs.get("idle_timeout"))
        actual_timeout = min(requested_timeout, 5.0) if len(calls) == 1 else requested_timeout
        monkeypatch.setattr(time, "monotonic", real_monotonic)
        try:
            return real_run(command, *args, timeout=actual_timeout, **run_kwargs)
        except subprocess.TimeoutExpired as error:
            if len(calls) == 1:
                output = error.stdout if error.stdout is not None else error.output
                timed_out_output.append(output or b"")
                clock["exhausted"] = True
            raise
        finally:
            monkeypatch.setattr(time, "monotonic", logical_monotonic)

    monkeypatch.setattr(final_delivery, "_run_child", run_real_child)
    outcome = final_delivery._run_check(
        object(), tmp_path, "fixture", (tmp_path / "src",),
        ("tests/test_visible.py",), terminal=False)

    # The default 10 s budget is the import child's idle window, not its wall.
    assert idle_windows[0] == 10.0, idle_windows
    output = timed_out_output[0]
    output_bytes = output.encode() if isinstance(output, str) else output
    assert b"fixture.broken" in output_bytes, timed_out_output
    assert b"ModuleNotFoundError" in output_bytes, timed_out_output
    assert len(calls) == 2, "visible-test collection did not start after static timeout"
    assert outcome["status"] == "failed", outcome
    assert outcome["failing_module"] == "fixture.broken", outcome
    assert "ModuleNotFoundError" in outcome["error"], outcome
    assert outcome["checks"]["static"]["status"] == "timeout", outcome
    assert outcome["checks"]["collect"]["status"] == "passed", outcome


def test_static_only_successful_edit_invalidates_cached_findings(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _single_method_repo(repo)
    script = Script({
        "model": "scripted", "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "done", "required": True,
             "arguments": {"summary": "The folder API is complete."}},
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/permissions_app/document_api.py",
                "old_str": "class DocumentAPI:\n    pass\n",
                "new_str": ("class DocumentAPI:\n"
                            "    def get_folder(self, folder_id):\n"
                            "        return folder_id\n"),
                "why": "Define the folder lookup used by permissions"}},
            {"tool": "done", "required": True,
             "arguments": {"summary": "The folder lookup is defined."}},
        ],
    })
    result, _, events, run_dir = _run_scripted_engine(
        tmp_path, ROOT, repo, script, label="static-cache-invalidation", max_turns=4,
        switch_values={"STATEFRAME_STATIC_DELIVERY_CHECK": "on",
                       "STATEFRAME_FINAL_DELIVERY_IMPORT": "off"})

    assert result.returncode == 0, result.stdout[-2_000:] + result.stderr[-4_000:]
    checks = [row for row in events if row.get("kind") == "static_delivery_check"]
    assert [row.get("status") for row in checks] == ["refused", "passed"], checks
    assert "permissions.py:4 get_folder" in checks[0].get("report", "")
    assert (run_dir / "final.diff").is_file(), "repaired done did not submit the candidate"


def test_done_rechecks_restored_candidate_after_import_fallback(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "on")
    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    events: list[tuple[str, dict[str, object]]] = []
    order: list[str] = []

    class Journal:
        def emit(self, kind: str, **fields: object) -> None:
            events.append((kind, fields))

    runtime = SimpleNamespace(close_step=lambda messages: None, journal=Journal())
    state = final_delivery._state(runtime)
    state.update({
        "latest_static": {"status": "skipped_import_failed", "findings": []},
        "latest_failure": {"status": "failed", "failing_module": "fixture.api",
                            "error": "the candidate failed to import"},
        "repair_used": True,
        "notice_delivered": True,
    })

    def restore(*args, **kwargs):
        order.append("restored")
        return "checkpoint-1", "ACTIVATED"

    def check(*args, **kwargs):
        assert order == ["restored"], "static check ran before checkpoint restoration"
        order.append("checked")
        return {"status": "failed", "checks": {"static": {
            "status": "findings", "findings": [{
                "path": "permissions.py", "line": 12, "name": "get_folder",
                "kind": "unknown_method",
            }],
        }}}

    monkeypatch.setattr(final_delivery, "_restore_checkpoint", restore)
    monkeypatch.setattr(final_delivery, "_run_product_check", check)
    reply = final_delivery.close_before_done(runtime, (), 4)

    assert order == ["restored", "checked"]
    assert isinstance(reply, str) and "REFUSED STATIC_DELIVERY_CHECK" in reply
    reports = [fields for kind, fields in events if kind == "static_delivery_check"]
    assert [row["status"] for row in reports] == ["skipped_import_failed", "refused"]
    assert "permissions.py:12 get_folder" in reports[-1]["report"]


def test_standalone_module_static_child_checks_function_bodies(monkeypatch, tmp_path: Path) -> None:
    import kernel_test_isolation
    import kernel_test_python

    module = tmp_path / "pricing.py"
    module.write_text(
        "import missing_dependency\n"
        "def price(rows):\n    return [normalize(row) for row in rows]\n",
        encoding="utf-8")
    user_home = tmp_path / "home"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_FINAL_DELIVERY_IMPORT", "off")
    monkeypatch.setenv("STATEFRAME_STATIC_DELIVERY_CHECK", "on")
    monkeypatch.setattr(kernel_test_python, "selected_test_python", lambda: sys.executable)
    monkeypatch.setattr(
        kernel_test_isolation, "isolated_command",
        lambda command, root, environment, **kwargs: (command, environment))

    outcome = final_delivery._run_check(
        object(), tmp_path, "pricing", (tmp_path,), (), terminal=False)

    assert outcome["checks"]["static"]["status"] == "findings", outcome
    assert any(row["path"] == "pricing.py" and row["name"] == "normalize"
               and row["kind"] == "undefined_name"
               for row in outcome["checks"]["static"]["findings"])


@pytest.mark.skipif(sys.version_info < (3, 12), reason="comprehensions are not inlined before Python 3.12")
@pytest.mark.parametrize("expression", [
    "[normalize(row) for row in rows]",
    "{normalize(row) for row in rows}",
    "{row: normalize(row) for row in rows}",
])
def test_checker_visits_inlined_comprehension_bodies(tmp_path: Path, expression: str) -> None:
    package = _package(tmp_path, {
        "comprehensions.py": f"def checked(rows):\n    return {expression}\n",
    })

    findings = static_check.check_package("fixture", [package])

    assert [(row.name, row.kind) for row in findings] == [("normalize", "undefined_name")]


def test_checker_does_not_treat_type_checking_import_as_runtime_binding(tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "models.py": "class AccessRequest:\n    pass\n",
        "authorization.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from .models import AccessRequest\n\n"
            "def authorize(request):\n"
            "    return isinstance(request, AccessRequest)\n"
        ),
    })

    findings = static_check.check_package("fixture", [package])

    assert [(row.path, row.line, row.name, row.kind) for row in findings] == [
        ("authorization.py", 6, "AccessRequest", "undefined_name"),
    ]


def test_checker_resolves_alias_inside_type_checking_block(tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "models.py": "class Request:\n    pass\n",
        "authorization.py": (
            "from __future__ import annotations\n"
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from .models import Request\n"
            "    RequestOrNone = Request | None\n"
            "def authorize(request: RequestOrNone):\n"
            "    return request\n"
        ),
    })

    findings = static_check.check_package("fixture", [package])

    assert findings == ()


def test_checker_resolves_public_init_reexports_for_constructor_annotations(tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "api.py": "class DocumentAPI:\n    pass\n",
        "__init__.py": "from .api import DocumentAPI\n",
        "consumer.py": (
            "from fixture import DocumentAPI\n\n"
            "def check(value: DocumentAPI):\n"
            "    return value.get_folder('folder')\n"
        ),
    })

    findings = static_check.check_package("fixture", [package])

    assert [(row.path, row.name, row.kind) for row in findings] == [
        ("consumer.py", "get_folder", "unknown_method"),
    ]


def test_checker_skips_class_resolution_for_conditional_public_reexport(
        tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "windows.py": "class EmailMessage:\n    pass\n",
        "__init__.py": (
            "import os\n"
            "if os.name == 'nt':\n"
            "    from .windows import EmailMessage\n"
            "else:\n"
            "    from email.message import EmailMessage\n"
        ),
        "consumer.py": (
            "from fixture import EmailMessage\n\n"
            "def content_type():\n"
            "    message = EmailMessage()\n"
            "    return message.get_content_type()\n"
        ),
    })

    findings = static_check.check_package("fixture", [package])

    assert findings == ()


def test_checker_skips_inactive_platform_module_alias(tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "windows.py": "class EmailMessage:\n    pass\n",
        "consumer.py": (
            "import sys\n"
            "if sys.platform == 'win32':\n"
            "    from . import windows as backend\n"
            "else:\n"
            "    import email.message as backend\n\n"
            "def content_type():\n"
            "    message = backend.EmailMessage()\n"
            "    return message.get_content_type()\n"
        ),
    })

    findings = static_check.check_package("fixture", [package])

    assert findings == ()


def test_checker_respects_local_factory_shadowing_of_package_class(tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "api.py": "class API:\n    pass\n",
        "client.py": (
            "from .api import API\n\n"
            "def send(API):\n"
            "    client = API()\n"
            "    return client.send()\n"
        ),
    })

    assert static_check.check_package("fixture", [package]) == ()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 generic syntax requires Python 3.12")
def test_checker_resolves_generic_function_type_parameter_scope(tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "generic.py": "def identity[T](value: T) -> T:\n    return value\n",
    })

    assert static_check.check_package("fixture", [package]) == ()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 generic syntax requires Python 3.12")
def test_checker_visits_generic_body_with_python_312_scope_label(
        monkeypatch, tmp_path: Path) -> None:
    package = _package(tmp_path, {
        "generic.py": (
            "def identity[T](value: T) -> T:\n"
            "    return normalize(value)\n"
        ),
    })
    original_child_table = static_check._child_table

    class _Python312TypeParameterScope:
        def __init__(self, table) -> None:
            self.table = table

        def get_type(self) -> str:
            return "type parameter"

        def __getattr__(self, name: str):
            return getattr(self.table, name)

    def python312_child_table(parent, name, line, used):
        child = original_child_table(parent, name, line, used)
        if child is not None and child.get_type() == "type parameters":
            return _Python312TypeParameterScope(child)
        return child

    monkeypatch.setattr(static_check, "_child_table", python312_child_table)

    findings = static_check.check_package("fixture", [package])

    assert [(row.path, row.name, row.kind) for row in findings] == [
        ("generic.py", "normalize", "undefined_name"),
    ]


def test_fourth_done_submits_with_static_report(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _broken_permissions_repo(repo)
    metadata = repo / "src" / "permissions_app" / "metadata.py"
    metadata.write_text("LABEL = 'permissions'\n", encoding="utf-8")
    script = Script({
        "model": "scripted", "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "str_replace", "required": True, "arguments": {
                "path": "src/permissions_app/metadata.py",
                "old_str": "LABEL = 'permissions'\n",
                "new_str": "LABEL = 'permissions service'\n",
                "why": "Update the package label"}},
        ] + [
            {"tool": "done", "required": True,
             "arguments": {"summary": "The package is complete."}},
        ] * 4,
    })
    result, _, events, run_dir = _run_scripted_engine(
        tmp_path, ROOT, repo, script, label="fourth-done", max_turns=5,
        switch_values={"STATEFRAME_STATIC_DELIVERY_CHECK": "on",
                       "STATEFRAME_FINAL_DELIVERY_IMPORT": "on"})

    assert result.returncode == 0, result.stdout[-2_000:] + result.stderr[-4_000:]
    checks = [row for row in events if row.get("kind") == "static_delivery_check"]
    assert [row.get("status") for row in checks] == [
        "refused", "refused", "refused", "accepted_with_report",
    ], checks
    assert [row.get("refusal_count") for row in checks] == [1, 2, 3, 3]
    assert checks[-1].get("accepted_with_report") is True
    assert "permissions.py:8 get_folder" in checks[-1].get("report", "")
    assert (run_dir / "final.diff").is_file(), "accepted fourth done did not submit the candidate"


def test_static_off_matches_base_requests_and_submission(tmp_path: Path,
                                                         tmp_path_factory) -> None:
    # Pre-feature engine on this branch (hero-push base); 6b795422 is on a divergent line.
    base = pinned_tree("46467d2f", tmp_path_factory)
    current_repo = tmp_path / "current-repo"
    base_repo = tmp_path / "base-repo"
    _single_method_repo(current_repo)
    _single_method_repo(base_repo)

    captured: list[tuple[list[bytes], bytes, bytes]] = []
    for label, engine_root, repo in (
            ("off-current", ROOT, current_repo), ("off-base", base, base_repo)):
        script = Script({
            "model": "scripted", "tokenize": {"mode": "ok"},
            "steps": [
                {"tool": "str_replace", "required": True, "arguments": {
                    "path": "src/permissions_app/document_api.py",
                    "old_str": "class DocumentAPI:\n    pass\n",
                    "new_str": "class DocumentAPI:\n    value = 1\n",
                    "why": "Update the document API"}},
                {"tool": "done", "required": True,
                 "arguments": {"summary": "The API update is complete."}},
            ],
        })
        result, requests, _, run_dir = _run_scripted_engine(
            tmp_path, engine_root, repo, script, label=label, max_turns=3,
            switch_values={"STATEFRAME_STATIC_DELIVERY_CHECK": "off",
                           "STATEFRAME_FINAL_DELIVERY_IMPORT": "off"})
        assert result.returncode == 0, result.stdout[-2_000:] + result.stderr[-4_000:]
        final_diff = run_dir / "final.diff"
        assert final_diff.is_file(), f"{label} run did not submit its candidate"
        submitted = repo / "src" / "permissions_app" / "document_api.py"
        captured.append((requests, final_diff.read_bytes(), submitted.read_bytes()))

    assert captured[0] == captured[1]
