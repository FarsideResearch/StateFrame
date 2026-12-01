"""Static delivery checks reject function-body defects hidden from imports."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from stateframe.scripted_endpoint import Script, serve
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
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"),
                                         str(ROOT / "src" / "stateframe" / "engine"))),
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Review the permissions package and finish only when it is sound.",
        "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "4", "--test-python", sys.executable,
        "--quiet",
    ]
    try:
        try:
            result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                    text=True, timeout=scaled(240), check=False)
        except subprocess.TimeoutExpired:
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

    monkeypatch.setattr(subprocess, "run", timed_out)
    outcome = final_delivery._run_check(
        object(), tmp_path, "fixture", (tmp_path,), (), terminal=False)
    assert outcome["status"] == "skipped", outcome
    assert outcome["checks"]["import"]["status"] == "passed", outcome
    assert outcome["checks"]["static"]["status"] == "timeout", outcome
    assert outcome["checks"]["collect"]["status"] == "skipped_static_timeout", outcome


def test_r2hc3_registers_and_enables_static_delivery_check() -> None:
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
                result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                        text=True, timeout=scaled(240), check=False)
            except subprocess.TimeoutExpired:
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
