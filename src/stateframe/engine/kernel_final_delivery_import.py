"""Keep terminal candidates importable and collectable, with bounded recovery."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence


_SWITCH = "STATEFRAME_FINAL_DELIVERY_IMPORT"
_MAX_CHECK_OUTPUT = 4000
_TEST_DIRS = {"test", "tests", "testing"}
_PYTEST_CONFIGS = {"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"}
# STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S is an IDLE window: the import child is
# stopped only after this long without a progress record (one per module started),
# so a slow walk on a loaded host keeps going while a hung module is caught.
_DEFAULT_IDLE_TIMEOUT_S = 10.0
_MAX_IDLE_TIMEOUT_S = 300.0
# Ceiling for one import walk that keeps progressing; the run deadline still applies.
_MAX_IMPORT_WALL_S = 900.0
_PROGRESS_MARKERS = ('"stateframe_final_delivery_import"', '"stateframe_static_delivery_check"')


class _ChildTimeout(subprocess.TimeoutExpired):
    """A check child was stopped; ``reason`` is ``no_progress`` or ``deadline``."""

    def __init__(self, cmd: object, elapsed: float, *, reason: str, idle_for: float,
                 output: str, stderr: str) -> None:
        super().__init__(cmd, elapsed, output=output, stderr=stderr)
        self.reason = reason
        self.elapsed = elapsed
        self.idle_for = idle_for


def _run_child(command: Sequence[str], *, cwd: Path, env: Mapping[str, str], timeout: float,
               idle_timeout: float | None = None) -> subprocess.CompletedProcess:
    """Run one check child; with ``idle_timeout`` stop it only when progress records stop."""
    import threading
    from time import monotonic

    started = monotonic()
    last_progress = [started]
    process = subprocess.Popen(
        list(command), cwd=cwd, env=dict(env), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, errors="replace")
    stdout_rows: list[str] = []
    stderr_rows: list[str] = []

    def _pump(stream: object, sink: list[str], tracks_progress: bool) -> None:
        for line in stream:  # type: ignore[attr-defined]
            sink.append(line)
            if tracks_progress and any(marker in line for marker in _PROGRESS_MARKERS):
                last_progress[0] = monotonic()

    pumps = [threading.Thread(target=_pump, args=(process.stdout, stdout_rows, True), daemon=True),
             threading.Thread(target=_pump, args=(process.stderr, stderr_rows, False), daemon=True)]
    for pump in pumps:
        pump.start()
    reason = ""
    while True:
        try:
            process.wait(timeout=0.05)
            break
        except subprocess.TimeoutExpired:
            pass
        now = monotonic()
        if now - started >= timeout:
            reason = "deadline"
        elif idle_timeout is not None and now - last_progress[0] >= idle_timeout:
            reason = "no_progress"
        if reason:
            from kernel_reason_log import emit_kill

            emit_kill("final_delivery_import", target="delivery check child", pid=process.pid,
                      why=reason, elapsed_s=now - started)
            process.kill()
            process.wait()
            break
    for pump in pumps:
        # A grandchild that inherited the pipes must not hold the check open.
        pump.join(timeout=2.0)
    stdout, stderr = "".join(stdout_rows), "".join(stderr_rows)
    if reason:
        now = monotonic()
        raise _ChildTimeout(command, now - started, reason=reason,
                            idle_for=now - last_progress[0], output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(list(command), process.returncode, stdout, stderr)


def _load_1m() -> float | None:
    try:
        return round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        return None


def enabled() -> bool:
    return os.environ.get("STATEFRAME_FINAL_DELIVERY_IMPORT", "off").strip().lower() in {
        "on", "1", "true", "yes",
    }


def _state(runtime: object) -> dict[str, object]:
    current = getattr(runtime, "_final_delivery_import_state", None)
    if isinstance(current, dict):
        return current
    current = {
        "paths": set(),
        "checkpoint_count": 0,
        "restore_count": 0,
        "latest_checkpoint_id": None,
        "latest_failure": None,
        "failure_step": None,
        "repair_step": None,
        "repair_used": False,
        "notice_delivered": False,
        "notice_pending": None,
        "latest_static": None,
        "static_refusal_count": 0,
        "timed_out": False,
        "store": None,
    }
    setattr(runtime, "_final_delivery_import_state", current)
    return current


def _workspace(runtime: object) -> Path | None:
    owner = getattr(runtime, "owner", None)
    raw_root = getattr(owner, "root", None)
    try:
        root = Path(raw_root).resolve(strict=True)
    except (OSError, TypeError, ValueError):
        return None
    return root if root.is_dir() else None


def _visible_tests(runtime: object, root: Path) -> tuple[str, ...]:
    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    if not isinstance(row, Mapping):
        return ()
    if "public_check_paths" in row:
        raw_paths = row.get("public_check_paths")
    else:
        raw_paths = row.get("test_file_paths")
    if not isinstance(raw_paths, (list, tuple, set, frozenset)):
        if "public_check_paths" in row:
            return ()
        public_tests = row.get("public_tests")
        raw_paths = tuple(public_tests) if isinstance(public_tests, Mapping) else ()
    paths: set[str] = set()
    for raw in raw_paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        relative = Path(raw)
        if relative.is_absolute() or any(part in {".", ".."} for part in relative.parts):
            continue
        normalized = relative.as_posix()
        try:
            (root / normalized).resolve(strict=False).relative_to(root)
        except (OSError, ValueError):
            continue
        # Keep deleted declarations so pytest reports the missing visible path.
        paths.add(normalized)
    return tuple(sorted(paths))


def _pytest_config_paths(root: Path, visible_tests: Sequence[str]) -> set[str]:
    directories = {Path(".")}
    for test_path in visible_tests:
        parent = Path(test_path).parent
        while parent.parts:
            directories.add(parent)
            parent = parent.parent
    paths: set[str] = set()
    for directory in directories:
        for name in _PYTEST_CONFIGS:
            candidate = directory / name
            try:
                if candidate.is_symlink() or (candidate.exists() and not candidate.is_file()):
                    continue
            except OSError:
                continue
            paths.add(candidate.as_posix())
    return paths


def _target_module(root: Path, runtime: object) -> str | None:
    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    if not isinstance(row, Mapping):
        return None
    entry = row.get("entry")
    raw_path = entry.get("path") if isinstance(entry, Mapping) else None
    if not isinstance(raw_path, str):
        raw_path = row.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    relative = Path(raw_path)
    if relative.is_absolute() or any(part in {".", ".."} for part in relative.parts):
        return None
    target = root / relative
    for import_root in (root / "src", root):
        try:
            relative_target = target.relative_to(import_root)
        except ValueError:
            continue
        if relative_target.suffix == ".py":
            parts = list(relative_target.with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts.pop()
        elif target.is_dir():
            parts = list(relative_target.parts)
        else:
            continue
        package_parts: list[str] = []
        for part in parts:
            package_parts.append(part)
            if not (import_root.joinpath(*package_parts) / "__init__.py").is_file():
                package_parts.pop()
                break
        candidate_parts = package_parts or parts
        candidate = ".".join(candidate_parts[:1])
        if candidate and candidate.isidentifier():
            return candidate
    return None


def _project_module(root: Path, runtime: object) -> tuple[str, tuple[Path, ...]] | None:
    name = None
    project_file = root / "pyproject.toml"
    try:
        if project_file.is_file() and project_file.stat().st_size <= 128 * 1024:
            document = tomllib.loads(project_file.read_text(encoding="utf-8"))
            project = document.get("project", {})
            if isinstance(project, Mapping) and isinstance(project.get("name"), str):
                name = project["name"]
            if not name:
                poetry = document.get("tool", {}).get("poetry", {})
                if isinstance(poetry, Mapping) and isinstance(poetry.get("name"), str):
                    name = poetry["name"]
    except (OSError, UnicodeError, ValueError, tomllib.TOMLDecodeError):
        name = None
    candidates: list[str] = []
    target_module = _target_module(root, runtime)
    if target_module:
        candidates.append(target_module)
    if isinstance(name, str) and name.strip():
        candidates.append(re.sub(r"[-_.]+", "_", name.strip()).lower())
    for module in dict.fromkeys(candidates):
        if not module.isidentifier():
            continue
        roots = tuple(path for path in (root / "src", root)
                      if ((path / module).is_dir() or (path / f"{module}.py").is_file()))
        if roots:
            return module, roots
    return None


def _module_from_output(output: str, root: Path, import_roots: Sequence[Path], fallback: str) -> str:
    missing = re.search(r"No module named ['\"]([^'\"]+)['\"]", output)
    if missing:
        return missing.group(1)
    missing_attribute = re.search(
        r"cannot import name ['\"][^'\"]+['\"] from ['\"]([^'\"]+)['\"]", output)
    if missing_attribute:
        return missing_attribute.group(1)
    for match in reversed(list(re.finditer(r'File ["\']([^"\']+\.py)["\']', output))):
        try:
            path = Path(match.group(1)).resolve(strict=False)
        except (OSError, ValueError):
            continue
        for base in (*import_roots, root):
            try:
                relative = path.relative_to(base)
            except ValueError:
                continue
            pieces = list(relative.with_suffix("").parts)
            if pieces and pieces[-1] == "__init__":
                pieces.pop()
            if pieces:
                return ".".join(pieces)
    return fallback


def _last_error(output: str, *, phase: str, timed_out: bool = False) -> str:
    if timed_out:
        return f"{phase} check exceeded its bounded timeout"
    rows = [line.strip() for line in output.splitlines() if line.strip()]
    exception_rows = [row for row in rows if re.search(
        r"(?:^|\s)(?:[A-Za-z_][\w.]*Error|[A-Za-z_][\w.]*Exception|SystemExit):(?:\s|$)",
        row.removeprefix("E "),
    )]
    useful = exception_rows[-1:] or rows[-1:] or [
        f"{phase} check failed without diagnostic output"]
    return " ".join(useful)[-_MAX_CHECK_OUTPUT:]


def _check_deadline(*, terminal: bool) -> float | None:
    raw_deadline = os.environ.get("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC")
    if not raw_deadline:
        return None
    try:
        deadline = float(raw_deadline)
        if not terminal:
            return deadline
        raw_wall = os.environ.get("STATEFRAME_RUN_WALL_SECONDS")
        wall = float(raw_wall) if raw_wall is not None else None
        if wall is not None and wall >= 0:
            reserve = min(120.0, wall / 9.0)
        else:
            allowance = float(os.environ.get("STATEFRAME_RUN_TIME_ALLOWANCE_S", "nan"))
            reserve = min(120.0, max(0.0, allowance * 0.1))
        return deadline + reserve
    except (OverflowError, TypeError, ValueError):
        return None


def _remaining_check_time(*, terminal: bool) -> float | None:
    deadline = _check_deadline(terminal=terminal)
    if deadline is None:
        return None
    from time import monotonic

    remaining = deadline - monotonic()
    if terminal:
        engine_deadline = _check_deadline(terminal=False)
        if engine_deadline is not None:
            finalize_window = max(0.0, deadline - engine_deadline)
            # Keep at least half of the supervisor's terminal reserve available for
            # checkpoint activation and durable journal publication after a timeout.
            remaining -= min(3.0, finalize_window * 0.5)
    return max(0.0, remaining)


def _run_check(
        runtime: object,
        root: Path,
        module: str,
        import_roots: Sequence[Path],
        visible_tests: Sequence[str],
        *,
        terminal: bool = False,
) -> dict[str, object]:
    from time import monotonic
    from kernel_test_isolation import isolated_command
    from kernel_test_python import selected_test_python

    environment = os.environ.copy()
    static_enabled = environment.get("STATEFRAME_STATIC_DELIVERY_CHECK", "off").strip().lower() in {
        "on", "1", "true", "yes",
    }
    environment.update({
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "off",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    environment.pop("PYTEST_ADDOPTS", None)
    try:
        timeout_budget = float(environment.get(
            "STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S", str(_DEFAULT_IDLE_TIMEOUT_S)))
    except (TypeError, ValueError):
        timeout_budget = _DEFAULT_IDLE_TIMEOUT_S
    if timeout_budget != timeout_budget:
        timeout_budget = _DEFAULT_IDLE_TIMEOUT_S
    # Idle window per progress record for the import walk; wall window for collection.
    timeout_budget = min(_MAX_IDLE_TIMEOUT_S, max(0.1, timeout_budget))
    interpreter = selected_test_python()
    import_paths = [str(path) for path in import_roots]
    import_lines = [
        "import builtins, importlib, importlib.util, json, os, pkgutil, sys, types",
        f"sys.path[:0] = {import_paths!r}",
        f"_package_name = {module!r}",
        "_active_module = _package_name",
        "_last_failure_reported = False",
        "_failures = []",
        "def _report(_event, _module_name, _error=None):",
        "    global _last_failure_reported",
        "    _record = {'stateframe_final_delivery_import': {'event': _event, 'module': _module_name}}",
        "    if _error is not None:",
        "        _record['stateframe_final_delivery_import']['error'] = f'{type(_error).__name__}: {_error}'",
        "    print(json.dumps(_record, ensure_ascii=False), flush=True)",
        "    if _event == 'failed': _last_failure_reported = True",
        "def _failure_module(_error, _fallback):",
        "    _selected = _fallback",
        "    _traceback = _error.__traceback__",
        "    while _traceback is not None:",
        "        _candidate = _traceback.tb_frame.f_globals.get('__name__')",
        "        if isinstance(_candidate, str) and (_candidate == _package_name or _candidate.startswith(_package_name + '.')):",
        "            _selected = _candidate",
        "        _traceback = _traceback.tb_next",
        "    return _selected",
        "def _record_failure(_name, _error):",
        "    _report('failed', _failure_module(_error, _name), _error)",
        "    _failures.append((_name, type(_error).__name__))",
        "def _package_fallback(_name, _spec):",
        "    if _spec is None or _spec.submodule_search_locations is None: return None",
        "    _module = types.ModuleType(_name)",
        "    _module.__package__ = _name",
        "    _module.__path__ = list(_spec.submodule_search_locations)",
        "    _module.__spec__ = _spec",
        "    _module.__loader__ = _spec.loader",
        "    sys.modules[_name] = _module",
        "    return _module",
        "def _is_test_module(_name):",
        "    _parts = _name.split('.')[1:]",
        "    return any(_part.lower() in ('test', 'tests', 'testing') or _part.lower().startswith('test_') or _part.lower().endswith('_test') for _part in _parts)",
        "def _namespace_packages(_root_name, _root_paths):",
        "    _names = set()",
        "    for _root_path in _root_paths:",
        "        for _base, _directories, _files in os.walk(_root_path):",
        "            _directories[:] = [_directory_name for _directory_name in _directories if not _directory_name.startswith('.') and _directory_name != '__pycache__' and _directory_name.lower() not in ('test', 'tests', 'testing') and not _directory_name.lower().startswith('test_') and not _directory_name.lower().endswith('_test')]",
        "            if not any(_filename.endswith('.py') and (_filename == '__init__.py' or (not _filename.lower().startswith('test_') and not _filename.lower().endswith('_test.py'))) for _filename in _files): continue",
        "            _relative = os.path.relpath(_base, _root_path)",
        "            if _relative == '.': continue",
        "            _parts = _relative.split(os.sep)",
        "            for _count in range(1, len(_parts) + 1):",
        "                _names.add(_root_name + '.' + '.'.join(_parts[:_count]))",
        "    return _names",
        "_original_import = builtins.__import__",
        "def _tracked_import(name, globals=None, locals=None, fromlist=(), level=0):",
        "    global _active_module",
        "    _candidate = name",
        "    if level and isinstance(globals, dict):",
        "        _package = globals.get('__package__')",
        "        if isinstance(_package, str) and _package:",
        "            try: _candidate = importlib.util.resolve_name('.' * level + name, _package)",
        "            except (ImportError, ValueError): pass",
        "    if _candidate == _package_name or _candidate.startswith(_package_name + '.'):",
        "        _active_module = _candidate",
        "        _report('starting', _candidate)",
        "    return _original_import(name, globals, locals, fromlist, level)",
        "builtins.__import__ = _tracked_import",
        "def _import_one(_name):",
        "    global _active_module",
        "    _active_module = _name",
        "    _report('starting', _name)",
        "    try: return importlib.import_module(_name)",
        "    except BaseException as _error:",
        "        _record_failure(_name, _error)",
        "        try: _spec = importlib.util.find_spec(_name)",
        "        except (ImportError, ValueError, AttributeError): _spec = None",
        "        return _package_fallback(_name, _spec)",
        "def _walk_package(_root_name, _root_package):",
        "    _pending = []",
        "    _root_path = getattr(_root_package, '__path__', ())",
        "    if _root_path: _pending.append((_root_name, list(_root_path)))",
        "    # walk_packages imports a package before callers can exclude tests; supplement iter_modules for implicit namespaces.",
        "    _namespace_names = _namespace_packages(_root_name, list(_root_path)) if _root_path else set()",
        "    _visited = set()",
        "    while _pending:",
        "        _parent_name, _paths = _pending.pop(0)",
        "        try: _entries = {_entry.name: (_entry.ispkg, _entry) for _entry in pkgutil.iter_modules(_paths, _parent_name + '.')}",
        "        except BaseException as _error:",
        "            _record_failure(_parent_name, _error)",
        "            continue",
        "        for _name in _namespace_names:",
        "            if _name.rpartition('.')[0] == _parent_name: _entries.setdefault(_name, (True, None))",
        "        for _name, (_is_package, _info) in sorted(_entries.items()):",
        "            if _name in _visited or _is_test_module(_name): continue",
        "            _visited.add(_name)",
        "            _child = _import_one(_name)",
        "            if _is_package:",
        "                _child_path = getattr(_child, '__path__', ())",
        "                if _child_path: _pending.append((_name, list(_child_path)))",
        "try:",
        "    _package = _import_one(_package_name)",
        "    _walk_package(_package_name, _package)",
    ]
    if static_enabled:
        checker_path = Path(__file__).with_name("kernel_static_delivery_check.py")
        try:
            checker_source = checker_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            checker_source = ""
        import_lines.extend((
            "    _report('passed', _package_name)",
            "    _static_record = {'status': 'running', 'findings': []}",
            "    print(json.dumps({'stateframe_static_delivery_check': _static_record}, ensure_ascii=False), flush=True)",
            f"    _checker_source = {checker_source!r}",
            f"    _checker_path = {str(checker_path)!r}",
            "    try:",
            "        if not _checker_source: raise RuntimeError('static checker source is unavailable')",
            "        _checker_module = types.ModuleType('_stateframe_static_delivery_check')",
            "        _checker_module.__file__ = _checker_path",
            "        sys.modules[_checker_module.__name__] = _checker_module",
            "        exec(compile(_checker_source, _checker_path, 'exec'), _checker_module.__dict__)",
            "        _static_roots = list(getattr(_package, '__path__', ()))",
            "        _package_file = getattr(_package, '__file__', None)",
            "        if not _static_roots and isinstance(_package_file, str) and os.path.isfile(_package_file): _static_roots = [_package_file]",
            f"        for _import_root in {import_paths!r}:",
            "            if _static_roots: break",
            "            _module_parts = _package_name.split('.')",
            "            _candidate_package = os.path.join(_import_root, *_module_parts)",
            "            _candidate_file = _candidate_package + '.py'",
            "            if os.path.isdir(_candidate_package): _static_roots = [_candidate_package]",
            "            elif os.path.isfile(_candidate_file): _static_roots = [_candidate_file]",
            f"        _static_findings = _checker_module.check_package(_package_name, _static_roots, workspace_root={str(root)!r})",
            "        _static_record = {'status': 'findings' if _static_findings else 'passed', 'findings': [item.as_dict() for item in _static_findings[:256]], 'finding_count': len(_static_findings)}",
            "    except BaseException as _static_error:",
            "        _static_record = {'status': 'error', 'findings': [], 'error': type(_static_error).__name__}",
            "    print(json.dumps({'stateframe_static_delivery_check': _static_record}, ensure_ascii=False), flush=True)",
        ))
    else:
        import_lines.append("    _report('passed', _package_name)")
    import_lines.extend((
        "    if _failures: raise RuntimeError('one or more package modules failed to import')",
        "except BaseException as _error:",
        "    if not _last_failure_reported: _report('failed', _failure_module(_error, _active_module), _error)",
        "    raise",
    ))
    import_code = "\n".join(import_lines)
    import_command = [interpreter, "-c", import_code]
    collect_args = ["--collect-only", "-q", "-p", "no:cacheprovider",
                    "-o", "addopts=", *visible_tests]
    # The plugin reports each collector as it starts, so collection is progress-timed too.
    collect_code = "\n".join((
        "import json, sys",
        f"sys.path[:0] = {import_paths!r}",
        "import pytest",
        "class _StateframeCollectProgress:",
        "    def pytest_collectstart(self, collector):",
        "        print(json.dumps({'stateframe_final_delivery_import': {'event': 'collecting', 'module': collector.nodeid or '.'}}), flush=True)",
        f"raise SystemExit(pytest.main({collect_args!r}, plugins=[_StateframeCollectProgress()]))",
    ))
    collect_command = [interpreter, "-c", collect_code]
    results: dict[str, object] = {"import": None, "collect": None}
    child_timed_out = False
    check_started = monotonic()
    check_deadline = check_started + _MAX_IMPORT_WALL_S
    run_remaining = _remaining_check_time(terminal=terminal)
    if run_remaining is not None:
        check_deadline = min(check_deadline, monotonic() + run_remaining)

    def _remaining() -> float:
        budget = check_deadline - monotonic()
        remaining_run = _remaining_check_time(terminal=terminal)
        if remaining_run is not None:
            budget = min(budget, remaining_run)
        return max(0.0, budget)

    def _text(value: object) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value if isinstance(value, str) else ""

    def _protocol(output: object) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for line in _text(output).splitlines():
            try:
                decoded = json.loads(line)
            except (TypeError, ValueError):
                continue
            if not isinstance(decoded, Mapping):
                continue
            record = decoded.get("stateframe_final_delivery_import")
            if isinstance(record, Mapping):
                records.append(dict(record))
        return records

    def _static_protocol(output: object) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for line in _text(output).splitlines():
            try:
                decoded = json.loads(line)
            except (TypeError, ValueError):
                continue
            if not isinstance(decoded, Mapping):
                continue
            record = decoded.get("stateframe_static_delivery_check")
            if isinstance(record, Mapping):
                records.append(dict(record))
        return records

    for phase, command in (("import", import_command), ("collect", collect_command)):
        if phase == "collect" and not visible_tests:
            results[phase] = {"status": "skipped_no_visible_tests", "module": None,
                              "summary": "no visible test paths were declared"}
            continue
        if phase == "collect":
            # Collection gets its own walk ceiling; progress records drive its idle window.
            check_deadline = monotonic() + _MAX_IMPORT_WALL_S
        timeout = _remaining()
        if timeout <= 0:
            results[phase] = {
                "status": "timeout", "module": module if phase == "import" else "pytest_collection",
                "child_started": False,
                "summary": f"{phase} check timed out before a bounded check could start",
            }
            if phase == "import" and static_enabled:
                results["static"] = {
                    "status": "timeout", "findings": [],
                    "summary": "static delivery check timed out before its child could start",
                }
            break
        try:
            sandboxed_command, sandboxed_environment = isolated_command(
                command, root, environment, readonly_workspace=True,
                selected_python=interpreter, private_pid_check=True,
            )
            timeout = _remaining()
            if timeout <= 0:
                results[phase] = {
                    "status": "timeout", "module": module if phase == "import" else "pytest_collection",
                    "child_started": False,
                    "summary": f"{phase} check timed out while preparing its restricted child",
                }
                if phase == "import" and static_enabled:
                    results["static"] = {
                        "status": "timeout", "findings": [],
                        "summary": "static delivery check timed out before its child could start",
                    }
                break
            completed = _run_child(
                sandboxed_command, cwd=root, env=sandboxed_environment, timeout=timeout,
                idle_timeout=timeout_budget,
            )
            output = (completed.stdout or "") + "\n" + (completed.stderr or "")
            protocol = _protocol(completed.stdout)
            static_protocol = _static_protocol(completed.stdout)
            failure_record = next((row for row in reversed(protocol)
                                   if row.get("event") == "failed"), None)
            progress_record = next((row for row in reversed(protocol)
                                    if row.get("event") == "starting"), None)
            passed = completed.returncode == 0 and failure_record is None
            results[phase] = {
                "status": "passed" if passed else "failed",
                "child_started": True,
                "module": (None if passed else
                           failure_record.get("module") if failure_record is not None else
                           _module_from_output(output, root, import_roots,
                                               "pytest_collection" if phase == "collect" else module)),
                "summary": ("" if passed else
                            str(failure_record.get("error") or _last_error(output, phase=phase))
                            if failure_record is not None else _last_error(output, phase=phase)),
            }
            if phase == "import" and static_enabled:
                static_record = static_protocol[-1] if static_protocol else {
                    "status": "skipped_import_failed", "findings": [],
                }
                results["static"] = static_record
        except subprocess.TimeoutExpired as error:
            child_timed_out = True
            protocol = _protocol(error.stdout)
            failure_record = next((row for row in reversed(protocol)
                                   if row.get("event") == "failed"), None)
            progress_record = next((row for row in reversed(protocol)
                                    if row.get("event") == "starting"), None)
            import_passed = (failure_record is None
                             and any(row.get("event") == "passed" for row in protocol))
            if (phase == "import" and static_enabled
                    and (import_passed or failure_record is not None)):
                if failure_record is None:
                    results["import"] = {
                        "status": "passed", "child_started": True, "module": None,
                        "summary": "",
                    }
                else:
                    results["import"] = {
                        "status": "failed", "child_started": True,
                        "module": str(failure_record.get("module") or module),
                        "summary": str(failure_record.get("error") or _last_error(
                            _text(error.stdout), phase=phase)),
                    }
                results["static"] = {
                    "status": "timeout", "findings": [],
                    "summary": "static delivery child exceeded its bounded timeout",
                }
            else:
                if phase == "import" and static_enabled:
                    results["static"] = {
                        "status": "timeout", "findings": [],
                        "summary": "static delivery check timed out before it completed",
                    }
                fallback_module = module if phase == "import" else "pytest_collection"
                if failure_record is not None:
                    failing_module = str(failure_record.get("module") or fallback_module)
                    failure_summary = str(failure_record.get("error") or _last_error(
                        _text(error.stdout), phase=phase))
                    status = "failed"
                else:
                    collecting = next((row for row in reversed(protocol)
                                       if row.get("event") == "collecting"), None)
                    failing_module = (
                        str(progress_record.get("module"))
                        if phase == "import" and progress_record is not None
                        and progress_record.get("module") else fallback_module)
                    reason = getattr(error, "reason", "deadline")
                    if phase == "import" and reason == "no_progress":
                        failure_summary = (
                            f"import of {failing_module} made no progress for "
                            f"{timeout_budget:g} s")
                    elif phase == "collect" and reason == "no_progress":
                        target = (collecting or {}).get("module") or "visible tests"
                        failure_summary = (
                            f"collection of {target} made no progress for {timeout_budget:g} s")
                    else:
                        failure_summary = (
                            f"{phase} check timed out while importing {progress_record.get('module')}"
                            if phase == "import" and progress_record is not None
                            and progress_record.get("module") else f"{phase} check timed out")
                    status = "timeout"
                results[phase] = {
                    "status": status,
                    "child_started": True,
                    "module": failing_module,
                    "summary": failure_summary,
                }
                if status == "timeout":
                    results[phase].update({
                        "reason": getattr(error, "reason", "deadline"),
                        "elapsed_s": round(float(getattr(error, "elapsed", 0.0) or 0.0), 2),
                        "idle_budget_s": timeout_budget,
                        "wall_budget_s": round(float(error.timeout or 0.0), 2),
                        "load_1m": _load_1m(),
                    })
        except (OSError, RuntimeError) as error:
            results[phase] = {
                "status": "failed", "module": module if phase == "import" else "pytest_collection",
                "child_started": False,
                "summary": f"{phase} check sandbox could not start: {type(error).__name__}",
            }
    if (isinstance(results.get("import"), Mapping)
            and results["import"].get("status") == "timeout"):
        results["collect"] = {
            "status": "skipped_import_timeout", "module": None,
            "summary": "collection was skipped after the import check timed out",
        }
    failures = [results[key] for key in ("import", "collect")
                if isinstance(results.get(key), Mapping)
                and results[key].get("status") in {"failed", "timeout"}]
    timed_out = next((result for result in failures if result.get("status") == "timeout"), None)
    primary_failure = timed_out or (failures[0] if failures else None)
    static_record = results.get("static")
    static_timed_out = (isinstance(static_record, Mapping)
                        and static_record.get("status") == "timeout")
    return {
        "status": ("timeout" if timed_out is not None else "failed" if failures
                   else "skipped" if static_timed_out else "passed"),
        "retryable_terminal_check": timed_out is not None and not child_timed_out,
        "failing_module": primary_failure.get("module") if primary_failure else None,
        "error": primary_failure.get("summary") if primary_failure else "",
        "checks": results,
        "module": module,
        "visible_test_paths": list(visible_tests),
    }


def _eligible_changes(runtime: object, record: Mapping[str, object]) -> set[str]:
    root = _workspace(runtime)
    if root is None:
        return set()
    visible = set(_visible_tests(runtime, root))
    changes = record.get("changes")
    if not isinstance(changes, Sequence) or isinstance(changes, (str, bytes, bytearray)):
        return set()
    allowed: set[str] = set()
    for item in changes:
        if not isinstance(item, Mapping):
            continue
        raw = item.get("path")
        if not isinstance(raw, str) or not raw:
            continue
        relative = Path(raw)
        if relative.is_absolute() or any(part in {".", ".."} for part in relative.parts):
            continue
        path = relative.as_posix()
        parts = {part.lower() for part in relative.parts}
        role = item.get("role")
        is_pytest_config = relative.name in _PYTEST_CONFIGS
        if role not in {"product", "test"} and not is_pytest_config:
            continue
        is_test_path = bool(parts & _TEST_DIRS) or relative.name.startswith("test_")
        if (role == "test" and path not in visible and relative.name != "conftest.py"
                and not is_pytest_config):
            continue
        if is_test_path and path not in visible and relative.name != "conftest.py":
            continue
        if relative.name == "conftest.py":
            if not any(path.rpartition("/")[0] == test.rpartition("/")[0]
                       or test.startswith(path.rpartition("/")[0] + "/")
                       for test in visible):
                continue
        if role == "test" and not is_pytest_config:
            try:
                if not (root / path).resolve(strict=False).relative_to(root):
                    continue
            except (OSError, ValueError):
                continue
        allowed.add(path)
    return allowed


def _store(runtime: object, state: dict[str, object]):
    current = state.get("store")
    if current is not None:
        return current
    from kernel_candidate_checkpoint_store import CheckpointStore

    journal_path = getattr(getattr(runtime, "journal", None), "path", None)
    if journal_path is None:
        return None
    try:
        storage = Path(journal_path).parent / "final-delivery-import-checkpoints"
        current = CheckpointStore(storage, max_checkpoints=256)
    except (OSError, TypeError, ValueError):
        return None
    state["store"] = current
    return current


_CHECKPOINT_SOURCE_SUFFIXES = frozenset({".py", ".pyi"})


def _capture_checkpoint(runtime: object, state: dict[str, object], record: Mapping[str, object]) -> str | None:
    root = _workspace(runtime)
    if root is None:
        return None
    store = _store(runtime, state)
    if store is None:
        return None
    paths = state.get("paths")
    paths = set(paths) if isinstance(paths, set) else set()
    paths.update(_visible_tests(runtime, root))
    paths.update(_pytest_config_paths(root, _visible_tests(runtime, root)))
    binding = getattr(runtime, "binding", lambda: {})()
    if isinstance(binding, Mapping):
        product_files = binding.get("product_files")
        if isinstance(product_files, Mapping):
            for raw_path in product_files:
                if not isinstance(raw_path, str) or not raw_path:
                    continue
                relative = Path(raw_path)
                if relative.is_absolute() or any(part in {".", ".."} for part in relative.parts):
                    continue
                # The import check reads Python sources only. Copying every bound
                # product file (data, binaries) into each of up to 256 checkpoints
                # duplicates bytes the workspace store already holds. Files the model
                # edited are still captured through the changed-path set above.
                if relative.suffix not in _CHECKPOINT_SOURCE_SUFFIXES:
                    continue
                try:
                    (root / relative).resolve(strict=False).relative_to(root)
                except (OSError, ValueError):
                    continue
                paths.add(relative.as_posix())
    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    if isinstance(row, Mapping):
        entry = row.get("entry")
        target = entry.get("path") if isinstance(entry, Mapping) else None
        if not isinstance(target, str):
            target = row.get("path")
        if isinstance(target, str) and target.strip():
            relative = Path(target)
            if (not relative.is_absolute()
                    and not any(part in {".", ".."} for part in relative.parts)):
                paths.add(relative.as_posix())
    from kernel_candidate_checkpoint_store import ProductManifest

    try:
        manifest = ProductManifest.from_root(root, sorted(paths))
        count = int(state.get("checkpoint_count", 0)) + 1
        state["checkpoint_count"] = count
        checkpoint_id = f"final-import-{count:06d}"
        binding = getattr(runtime, "binding", lambda: {})()
        owner = getattr(runtime, "owner", None)
        checkpoint = store.capture(
            manifest,
            checkpoint_id=checkpoint_id,
            run_id=str(getattr(getattr(runtime, "journal", None), "run_id", "")),
            task_id=str(getattr(owner, "task_id", "")),
            parent_revision=str(binding.get("product_revision", "")) if isinstance(binding, Mapping) else "",
            effect_id=str(record.get("step_record_id", "")),
            branch_id=str(binding.get("branch_id", "")) if isinstance(binding, Mapping) else "",
            model_owned=True, settled=True,
        )
    except Exception as error:  # noqa: BLE001 - snapshot diagnostics must not change tool dispatch
        runtime.journal.emit(
            "final_delivery_import_checkpoint",
            producer="kernel_final_delivery_import", status="capture_failed",
            error_type=type(error).__name__, step=record.get("step"), dispatch=False,
        )
        return None
    state["latest_checkpoint_id"] = checkpoint.checkpoint_id
    runtime.journal.emit(
        "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
        status="passed", checkpoint_id=checkpoint.checkpoint_id,
        manifest_digest=checkpoint.manifest.digest, paths=list(checkpoint.manifest.paths),
        step=record.get("step"), dispatch=False,
    )
    return checkpoint.checkpoint_id


def _run_product_check(runtime: object, *, terminal: bool = False,
                       workspace_root: Path | None = None) -> dict[str, object]:
    if workspace_root is None:
        root = _workspace(runtime)
    else:
        try:
            root = Path(workspace_root).resolve(strict=True)
        except (OSError, TypeError, ValueError):
            root = None
        if root is not None and not root.is_dir():
            root = None
    if root is None:
        return {"status": "skipped", "failing_module": None,
                "error": "workspace root is unavailable", "checks": {}}
    project = _project_module(root, runtime)
    if project is None:
        return {"status": "skipped", "failing_module": None,
                "error": "local Python package could not be identified", "checks": {}}
    module, import_roots = project
    outcome = _run_check(runtime, root, module, import_roots, _visible_tests(runtime, root),
                         terminal=terminal)
    if outcome.get("status") == "timeout":
        _journal_timeout(runtime, outcome, terminal=terminal)
    return outcome


def _timeout_details(outcome: Mapping[str, object]) -> dict[str, object]:
    """The timed-out check's module, reason, elapsed and budgets for journal and receipt."""
    checks = outcome.get("checks")
    phase, timed = "import", {}
    if isinstance(checks, Mapping):
        for key in ("import", "collect"):
            check = checks.get(key)
            if isinstance(check, Mapping) and check.get("status") == "timeout":
                phase, timed = key, check
                break
    return {
        "failing_module": outcome.get("failing_module"),
        "phase": phase,
        "reason": timed.get("reason", "deadline" if timed.get("child_started") else "not_started"),
        "elapsed_s": timed.get("elapsed_s"),
        "idle_budget_s": timed.get("idle_budget_s"),
        "wall_budget_s": timed.get("wall_budget_s"),
        "load_1m": timed.get("load_1m", _load_1m()),
    }


def _journal_timeout(runtime: object, outcome: Mapping[str, object], *, terminal: bool) -> None:
    journal = getattr(runtime, "journal", None)
    if journal is None:
        return
    journal.emit(
        "final_delivery_import_timeout", producer="kernel_final_delivery_import",
        terminal=terminal, step=getattr(runtime, "current_step", None),
        error=str(outcome.get("error") or "")[:_MAX_CHECK_OUTPUT],
        **_timeout_details(outcome), dispatch=False,
    )


def _retry_deferred_terminal_check(
        runtime: object,
        state: dict[str, object],
        *,
        workspace_root: Path | None = None,
) -> Mapping[str, object] | None:
    """Use terminal allowance once when the engine deadline stopped checks pre-launch."""
    failure = state.get("latest_failure")
    if (not isinstance(failure, Mapping) or failure.get("status") != "timeout"
            or failure.get("retryable_terminal_check") is not True):
        return failure if isinstance(failure, Mapping) else None
    if state.get("terminal_recheck_attempted"):
        return failure
    state["terminal_recheck_attempted"] = True
    outcome = _run_product_check(runtime, terminal=True, workspace_root=workspace_root)
    state["latest_check"] = outcome
    if outcome.get("status") in {"passed", "skipped"}:
        state["latest_failure"] = None
        state["timed_out"] = False
        state.pop("terminal_restore", None)
    else:
        state["latest_failure"] = outcome
        state["timed_out"] = outcome.get("status") == "timeout"
    return outcome


def _notice(result: Mapping[str, object]) -> str:
    module = str(result.get("failing_module") or "unknown module")
    error = str(result.get("error") or "The bounded package check failed.")
    return (
        "The final-delivery import and visible-test collection check failed. "
        f"Failing module: {module}. Error: {error}. Repair the import or collection failure, "
        "then continue the task."
    )


def _turn_limit(runtime: object) -> int | None:
    """The limit that ``step`` counts against, so a repair turn is never planned past the last one.

    Under a response budget ``runtime.step_limit`` is the tool-call cap (responses times the tool
    multiplier) while checkpoint steps count responses, so the response limit applies there, as in
    the runtime's own steps-left accounting.
    """
    budget = getattr(runtime, "decision_budget", None)
    if budget is not None and getattr(budget, "mode", "decision") == "response":
        return getattr(budget, "limit", None)
    return getattr(runtime, "step_limit", None)


def observe_closed_action(runtime: object, record: Mapping[str, object], messages: Sequence[dict]) -> None:
    static_enabled = os.environ.get("STATEFRAME_STATIC_DELIVERY_CHECK", "off").strip().lower() in {
        "on", "1", "true", "yes",
    }
    if (not enabled() and not static_enabled) or str(record.get("result", "")).upper() not in {
            "APPLIED", "PASS", "SUCCESS", "OK"}:
        return
    tool = str(record.get("tool", "")).strip().lower()
    from kernel_edit_tool_names import is_edit_tool

    if not is_edit_tool(tool) and tool not in {"shell", "shell_effect"}:
        return
    state = _state(runtime)
    if not enabled():
        state.pop("latest_static", None)
        return
    state.pop("terminal_recheck_attempted", None)
    state.pop("inconclusive", None)
    if state.get("timed_out"):
        state["timed_out"] = False
        state["latest_failure"] = None
        state["notice_pending"] = None
        state["notice_delivered"] = False
        state["failure_step"] = None
        state.pop("terminal_restore", None)
    paths = state.get("paths")
    if not isinstance(paths, set):
        paths = set()
        state["paths"] = paths
    paths.update(_eligible_changes(runtime, record))
    try:
        if state.get("repair_step") == int(record.get("step")):
            state["repair_used"] = True
    except (TypeError, ValueError):
        pass
    outcome = _run_product_check(runtime)
    state["latest_check"] = outcome
    checks = outcome.get("checks")
    static_check = checks.get("static") if isinstance(checks, Mapping) else None
    if isinstance(static_check, Mapping):
        state["latest_static"] = dict(static_check)
    step = record.get("step")
    if outcome.get("status") == "passed":
        state["latest_failure"] = None
        state["notice_delivered"] = False
        state["notice_pending"] = None
        state.pop("terminal_restore", None)
        _capture_checkpoint(runtime, state, record)
        return
    if outcome.get("status") == "timeout":
        previous = state.get("latest_failure")
        state["latest_failure"] = outcome
        state["failure_step"] = step
        state["timed_out"] = True
        if outcome.get("retryable_terminal_check") is True or state.get("repair_used"):
            # The engine deadline stopped the check before it ran; nothing to show.
            state["notice_delivered"] = True
            state["notice_pending"] = None
        else:
            # A hung module is a red the model can fix, like an import exception.
            state["notice_delivered"] = False
            state["notice_pending"] = _notice(outcome)
            if (previous is None and state.get("repair_step") is None):
                try:
                    limit = _turn_limit(runtime)
                    if limit is None or int(step) + 1 < int(limit):
                        state["repair_step"] = int(step) + 1
                except (TypeError, ValueError):
                    pass
        runtime.journal.emit(
            "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
            status="timeout", failing_module=outcome.get("failing_module"),
            error=str(outcome.get("error", "import check timed out"))[:_MAX_CHECK_OUTPUT],
            step=step, dispatch=False,
        )
        return
    if outcome.get("status") == "skipped":
        checks = outcome.get("checks")
        import_check = checks.get("import") if isinstance(checks, Mapping) else None
        collect_check = checks.get("collect") if isinstance(checks, Mapping) else None
        static_check = checks.get("static") if isinstance(checks, Mapping) else None
        imports_passed = (isinstance(static_check, Mapping)
                          and static_check.get("status") == "timeout"
                          and isinstance(import_check, Mapping)
                          and import_check.get("status") == "passed"
                          and isinstance(collect_check, Mapping)
                          and collect_check.get("status") in {
                              "passed", "skipped_no_visible_tests",
                          })
        if imports_passed:
            state["latest_failure"] = None
            state["timed_out"] = False
            state["notice_pending"] = None
            state["notice_delivered"] = False
            state.pop("terminal_restore", None)
            _capture_checkpoint(runtime, state, record)
            return
        runtime.journal.emit(
            "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
            status="check_skipped", reason=str(outcome.get("error", ""))[:300],
            step=step, dispatch=False,
        )
        return
    previous = state.get("latest_failure")
    state["latest_failure"] = outcome
    state["failure_step"] = step
    if state.get("repair_used"):
        state["notice_delivered"] = True
        state["notice_pending"] = None
    else:
        state["notice_delivered"] = False
        state["notice_pending"] = _notice(outcome)
    if previous is None and not state.get("repair_used") and state.get("repair_step") is None:
        try:
            current_step = int(step)
            limit = _turn_limit(runtime)
            if limit is None or current_step + 1 < int(limit):
                state["repair_step"] = current_step + 1
        except (TypeError, ValueError):
            pass
    runtime.journal.emit(
        "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
        status="failed", failing_module=outcome.get("failing_module"),
        error=str(outcome.get("error", ""))[:_MAX_CHECK_OUTPUT], step=step,
        repair_step=state.get("repair_step"), dispatch=False,
    )


def deliver_notice(
        runtime: object,
        messages: Sequence[dict],
        uncapped: Sequence[dict],
) -> tuple[Sequence[dict], Sequence[dict]]:
    """Put the pending check error in both request views before request preparation."""
    state = _state(runtime)
    notice = state.get("notice_pending")
    if (not enabled() or not isinstance(notice, str) or state.get("notice_delivered")
            or bool(getattr(runtime, "_final_delivery_suppress_notice", False))):
        return messages, uncapped
    message_rows = messages if isinstance(messages, list) else list(messages)
    if uncapped is messages:
        uncapped_rows = message_rows
    else:
        uncapped_rows = uncapped if isinstance(uncapped, list) else list(uncapped)
    entry = {"role": "user", "content": notice}
    message_rows.append(dict(entry))
    if uncapped_rows is not message_rows:
        uncapped_rows.append(dict(entry))
    state["notice_delivered"] = True
    state["notice_pending"] = None
    failure = state.get("latest_failure")
    if isinstance(failure, Mapping) and state.get("repair_step") is not None:
        runtime.journal.emit(
            "final_delivery_import_repair_turn", producer="kernel_final_delivery_import",
            step=state.get("failure_step"), repair_step=state.get("repair_step"),
            failing_module=failure.get("failing_module"), action="repair_notice_delivered",
            dispatch=False,
        )
    return message_rows, uncapped_rows


def _static_delivery_verdict(runtime: object, state: dict[str, object],
                             current_step: int) -> str | None:
    static_check = state.get("latest_static")
    if not isinstance(static_check, Mapping):
        checked = _run_product_check(runtime)
        state["latest_check"] = checked
        checks = checked.get("checks")
        candidate = checks.get("static") if isinstance(checks, Mapping) else None
        if isinstance(candidate, Mapping):
            static_check = dict(candidate)
            state["latest_static"] = static_check
        else:
            static_check = {"status": "skipped", "findings": []}
    raw_findings = static_check.get("findings", ())
    findings = [dict(row) for row in raw_findings[:256] if isinstance(row, Mapping)] \
        if isinstance(raw_findings, Sequence) and not isinstance(raw_findings, (str, bytes)) else []
    check_status = str(static_check.get("status") or "skipped")
    try:
        refusal_count = max(0, int(state.get("static_refusal_count", 0)))
    except (TypeError, ValueError):
        refusal_count = 0
    accepted_with_report = False
    refusal_message: str | None = None
    if check_status == "findings" and findings:
        if refusal_count < 3:
            refusal_count += 1
            state["static_refusal_count"] = refusal_count
            shown = [f"{row.get('path', 'unknown')}:{row.get('line', 0)} "
                     f"{row.get('name', 'unknown')}" for row in findings[:20]]
            omitted = max(0, len(raw_findings) - len(shown)) if isinstance(
                raw_findings, Sequence) else 0
            detail = "; ".join(shown)
            if omitted:
                detail += f"; and {omitted} more finding(s)"
            refusal_message = (
                "REFUSED STATIC_DELIVERY_CHECK: static package analysis found unresolved "
                f"delivery defects: {detail}. Repair these findings, then submit again."
            )
            check_status = "refused"
        else:
            accepted_with_report = True
            refusal_count = 3
            check_status = "accepted_with_report"
            detail = "; ".join(
                f"{row.get('path', 'unknown')}:{row.get('line', 0)} "
                f"{row.get('name', 'unknown')}" for row in findings[:20])
    else:
        detail = str(static_check.get("summary") or static_check.get("error") or "")[:1000]
    runtime.journal.emit(
        "static_delivery_check", producer="kernel_final_delivery_import",
        status=check_status, reason_code=("STATIC_DELIVERY_CHECK_FAILED"
                                           if check_status == "refused" else None),
        findings=findings, refusal_count=refusal_count,
        accepted_with_report=accepted_with_report,
        report=detail[:3000], step=current_step, dispatch=False,
    )
    return refusal_message


def _pending_step_edits(runtime: object) -> bool:
    """True when the open step is an edit (or shell effect) that close_before_done must settle."""
    ledger = getattr(runtime, "step_ledger", None)
    pending = getattr(ledger, "pending", None)
    if not isinstance(pending, Mapping):
        return False
    tool = str(pending.get("tool", "")).strip().lower()
    from kernel_edit_tool_names import is_edit_tool

    return is_edit_tool(tool) or tool in {"shell", "shell_effect"}


def close_before_done(runtime: object, messages: Sequence[dict], current_step: int) -> str | None:
    """Close a same-response edit before accepting done; offer one repair turn if available."""
    static_enabled = os.environ.get("STATEFRAME_STATIC_DELIVERY_CHECK", "off").strip().lower() in {
        "on", "1", "true", "yes",
    }
    import_enabled = enabled()
    if not import_enabled and not static_enabled:
        return None
    if import_enabled and _pending_step_edits(runtime):
        # Only a same-response edit needs closing here. Closing any other pending
        # step (a repeated done, a read) adds a loop boundary and moves the
        # unbounded no-progress stall off its request boundary.
        setattr(runtime, "_final_delivery_suppress_notice", True)
        try:
            runtime.close_step(messages)
        finally:
            setattr(runtime, "_final_delivery_suppress_notice", False)
    state = _state(runtime)
    if static_enabled:
        refusal_message = _static_delivery_verdict(runtime, state, current_step)
        if refusal_message is not None:
            return refusal_message
    if not import_enabled:
        return None
    failure = state.get("latest_failure")
    if not isinstance(failure, Mapping):
        return None
    if failure.get("status") == "timeout" or state.get("timed_out"):
        if (failure.get("retryable_terminal_check") is True
                and not state.get("terminal_recheck_attempted")):
            # Submission/finalization owns the reserved window and gets one bounded check.
            return None
        failure = _retry_deferred_terminal_check(runtime, state)
        if not isinstance(failure, Mapping):
            return None
        if failure.get("status") in {"passed", "skipped"}:
            return None
        if failure.get("status") == "timeout" or state.get("timed_out"):
            state["timed_out"] = True
            if not (not state.get("repair_used") and not state.get("notice_delivered")
                    and state.get("repair_step") == current_step + 1):
                # A timeout is inconclusive, never evidence of a broken tree: no restore.
                _record_inconclusive(runtime, state, failure, stage="done", step=current_step)
                return None
            # Otherwise the hung module gets the same repair turn as an import exception.
    if (not state.get("repair_used") and not state.get("notice_delivered")
            and state.get("repair_step") == current_step + 1):
        state["notice_delivered"] = True
        state["notice_pending"] = None
        runtime.journal.emit(
            "final_delivery_import_repair_turn", producer="kernel_final_delivery_import",
            step=current_step, repair_step=current_step + 1,
            failing_module=failure.get("failing_module"), action="defer_done_for_repair",
            dispatch=False,
        )
        return _notice(failure)
    checkpoint_used, restore_status = _restore_checkpoint(runtime, state)
    if restore_status == "ACTIVATED":
        state["notice_delivered"] = True
        state["notice_pending"] = None
        if static_enabled:
            state.pop("latest_static", None)
            refusal_message = _static_delivery_verdict(runtime, state, current_step)
            if refusal_message is not None:
                return refusal_message
    state["terminal_restore"] = {
        "checkpoint_used": checkpoint_used,
        "restore_status": restore_status,
        "failing_module": failure.get("failing_module"),
        "error": failure.get("error"),
    }
    runtime.journal.emit(
        "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
        status="restored_before_done" if restore_status == "ACTIVATED" else "restore_before_done_failed",
        checkpoint_id=checkpoint_used, restore_status=restore_status,
        failing_module=failure.get("failing_module"), step=current_step, dispatch=False,
    )
    return None


def _record_inconclusive(runtime: object, state: dict[str, object],
                         outcome: Mapping[str, object], *, stage: str, step: object) -> None:
    """Journal a timed-out check loudly; the receipt row repeats these details."""
    details = {**_timeout_details(outcome),
               "error": str(outcome.get("error") or "import check timed out")[:_MAX_CHECK_OUTPUT]}
    state["inconclusive"] = details
    runtime.journal.emit(
        "final_delivery_import_inconclusive", producer="kernel_final_delivery_import",
        stage=stage, step=step, action="deliver_as_is", **details, dispatch=False,
    )


def begin_turn(runtime: object, current_step: int) -> None:
    if not enabled():
        return
    state = _state(runtime)
    if state.get("repair_step") == current_step:
        state["repair_used"] = True


def _restore_checkpoint(runtime: object, state: dict[str, object],
                        workspace_root: Path | None = None) -> tuple[str | None, str]:
    checkpoint_id = state.get("latest_checkpoint_id")
    if workspace_root is None:
        root = _workspace(runtime)
    else:
        try:
            root = Path(workspace_root).resolve(strict=True)
        except (OSError, TypeError, ValueError):
            root = None
        if root is not None and not root.is_dir():
            root = None
    store = _store(runtime, state)
    if not isinstance(checkpoint_id, str) or root is None or store is None:
        return None, "no passing checkpoint is available"
    try:
        checkpoint = store.get(checkpoint_id)
        if checkpoint is None:
            return None, "the latest passing checkpoint is unavailable"
        from kernel_candidate_checkpoint_store import ProductManifest

        values = store.bytes_for(checkpoint)
        modes = {entry.path: entry.mode for entry in checkpoint.manifest.entries}
        for path in sorted(state.get("paths", set())):
            values.setdefault(path, None)
        manifest = ProductManifest.from_mapping(values, modes=modes)
        checkpoint = replace(checkpoint, manifest=manifest)
        current = store.current_manifest(root, checkpoint)
        restore_count = int(state.get("restore_count", 0)) + 1
        state["restore_count"] = restore_count
        receipt = store.activate(
            checkpoint, root, expected_current_digest=current.digest,
            generation_id=(f"final-delivery-restore-{checkpoint.created_index:06d}-"
                           f"{restore_count:04d}"),
        )
        if not _publish_restored_candidate(runtime, store, checkpoint, root):
            return checkpoint.checkpoint_id, "ACTIVATED_CANDIDATE_CAPTURE_FAILED"
        return checkpoint.checkpoint_id, receipt.status
    except Exception as error:  # noqa: BLE001 - failure falls through to journaled candidate delivery
        return checkpoint_id, f"restore_failed:{type(error).__name__}"


def prepare_submission(runtime: object, *, workspace_root: Path | None = None) -> bool:
    """Recheck after pending mutations settle and before the candidate is sealed."""
    if not enabled():
        return False
    state = _state(runtime)
    failure = state.get("latest_failure")
    if state.get("timed_out") and isinstance(failure, Mapping):
        outcome = _retry_deferred_terminal_check(
            runtime, state, workspace_root=workspace_root)
    else:
        outcome = _run_product_check(runtime, terminal=True, workspace_root=workspace_root)
        state["latest_check"] = outcome
    if not isinstance(outcome, Mapping):
        latest = state.get("latest_check")
        if not isinstance(latest, Mapping):
            return False
        outcome = latest
    if outcome.get("status") in {"passed", "skipped"}:
        state["timed_out"] = False
        state["latest_failure"] = None
        return False
    state["latest_failure"] = outcome
    state["failure_step"] = getattr(runtime, "current_step", None)
    if outcome.get("status") == "timeout":
        # Inconclusive at submission: deliver the work as is; only exceptions restore.
        state["timed_out"] = True
        state["notice_pending"] = None
        state["notice_delivered"] = True
        _record_inconclusive(runtime, state, outcome, stage="submission",
                             step=state["failure_step"])
        return False
    state["notice_pending"] = None
    state["notice_delivered"] = True
    checkpoint_used, restore_status = _restore_checkpoint(runtime, state, workspace_root)
    restored = restore_status == "ACTIVATED"
    terminal_status = "ACTIVATED" if restored else restore_status
    state["terminal_restore"] = {
        "checkpoint_used": checkpoint_used,
        "restore_status": terminal_status,
        "failing_module": outcome.get("failing_module"),
        "error": outcome.get("error"),
        "status": "timeout" if outcome.get("status") == "timeout" else "failed",
    }
    runtime.journal.emit(
        "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
        status="restored_before_submission" if restored else "restore_before_submission_failed",
        checkpoint_id=checkpoint_used, restore_status=terminal_status,
        failing_module=outcome.get("failing_module"), dispatch=False,
    )
    return restored


def _publish_restored_candidate(runtime: object, store: object, checkpoint: object,
                                workspace: Path) -> bool:
    """Make the restored bytes the newest ordinary run candidate without scanning the tree."""
    import base64
    import hashlib

    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    row = row if isinstance(row, Mapping) else {}
    raw_destination = row.get("_bridge_capture")
    journal_path = getattr(getattr(runtime, "journal", None), "path", None)
    run_root = None
    if journal_path is not None:
        try:
            run_root = Path(journal_path).parents[3].resolve()
        except (IndexError, OSError, TypeError, ValueError):
            run_root = None
    if isinstance(raw_destination, str) and raw_destination:
        folder = Path(raw_destination)
    elif journal_path is not None:
        try:
            folder = Path(journal_path).parents[2] / "candidates"
        except IndexError:
            return False
    else:
        return False
    try:
        folder = folder.resolve()
        workspace = workspace.resolve()
        if (folder.is_relative_to(workspace) or run_root is None
                or folder != (run_root / "worker" / "candidates").resolve()):
            return False
        folder.mkdir(parents=True, exist_ok=True)
        names = [int(match.group(1)) for path in folder.iterdir()
                 if (match := re.fullmatch(r"(\d{4,})(?:\.final-import)?\.json", path.name))]
        proposal = max(names, default=-1) + 1
        files: dict[str, str] = {}
        deleted: list[str] = []
        hashes: dict[str, str] = {}
        payload = store.bytes_for(checkpoint)
        if getattr(runtime, "_blind_witness_state", None):
            from kernel_blind_witness import (
                witness_product_ownership,
                witness_product_sources,
            )

            payload = witness_product_sources(payload, witness_product_ownership(runtime))
        for path, content in sorted(payload.items()):
            if content is None:
                deleted.append(path)
                continue
            files[path] = base64.b64encode(content).decode("ascii")
            hashes[path] = hashlib.sha256(content).hexdigest()
        marker = {
            "schema": "stateframe-final-delivery-import-checkpoint/1",
            "checkpoint_id": checkpoint.checkpoint_id,
            "file_hashes": hashes,
            "deleted_files": deleted,
        }
        marker_path = folder / f"{proposal:04d}.final-import.json"
        with marker_path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(marker, sort_keys=True, indent=1) + "\n")
            output.flush()
            os.fsync(output.fileno())
        record = {
            "proposals": proposal,
            "target": str(row.get("path") or ""),
            "capture": "stateframe-compact/1",
            "files_base64": files,
            "deleted_files": deleted,
            "file_hashes": hashes,
        }
        destination = folder / f"{proposal:04d}.json"
        with destination.open("x", encoding="utf-8") as output:
            output.write(json.dumps(record, sort_keys=True, indent=1) + "\n")
    except (OSError, TypeError, ValueError):
        return False
    return True


def _deliver_inconclusive(runtime: object, state: dict[str, object],
                          failure: Mapping[str, object], result: Mapping[str, object]) -> None:
    """Receipt row for a timed-out check: the current tree ships and nothing is restored."""
    details = state.get("inconclusive")
    if not isinstance(details, Mapping):
        _record_inconclusive(runtime, state, failure, stage="final", step=state.get("failure_step"))
        details = state["inconclusive"]
    runtime.journal.emit(
        "final_delivery_import", producer="kernel_final_delivery_import",
        status="check_inconclusive", action="deliver_as_is", checkpoint_used=None,
        restore_status="not_attempted", terminal_result=str(result.get("result", "unknown")),
        **dict(details), dispatch=False,
    )


def finalize_delivery(runtime: object, result: Mapping[str, object], messages: Sequence[dict] | None) -> None:
    if not enabled():
        return
    if messages is not None:
        runtime.close_step(messages)
    state = _state(runtime)
    terminal_restore = state.get("terminal_restore")
    failure = state.get("latest_failure")
    timed_out = bool(state.get("timed_out")) or (
        isinstance(failure, Mapping) and failure.get("status") == "timeout")
    terminal_outcome: Mapping[str, object] | None = None
    if (timed_out and isinstance(failure, Mapping)
            and failure.get("retryable_terminal_check") is True):
        retried = _retry_deferred_terminal_check(runtime, state)
        terminal_outcome = retried if isinstance(retried, Mapping) else None
        if terminal_outcome is None:
            latest = state.get("latest_check")
            terminal_outcome = latest if isinstance(latest, Mapping) else None
        failure = state.get("latest_failure")
        timed_out = bool(state.get("timed_out")) or (
            isinstance(failure, Mapping) and failure.get("status") == "timeout")
    restored_for_failure = (isinstance(terminal_restore, Mapping)
                            and terminal_restore.get("restore_status") == "ACTIVATED"
                            and terminal_restore.get("status") != "timeout")
    if timed_out and not restored_for_failure:
        state["timed_out"] = True
        _deliver_inconclusive(runtime, state, failure if isinstance(failure, Mapping) else {},
                              result)
        return
    if (isinstance(terminal_restore, Mapping)
            and terminal_restore.get("restore_status") == "ACTIVATED"
            and isinstance(terminal_restore.get("checkpoint_used"), str)):
        runtime.journal.emit(
            "final_delivery_import", producer="kernel_final_delivery_import",
            status="restored", failing_module=terminal_restore.get("failing_module"),
            action="restored_checkpoint", checkpoint_used=terminal_restore.get("checkpoint_used"),
            restore_status="ACTIVATED",
            error=str(terminal_restore.get("error") or "")[:_MAX_CHECK_OUTPUT],
            terminal_result=str(result.get("result", "unknown")), dispatch=False,
        )
        return
    outcome = terminal_outcome or _run_product_check(runtime, terminal=True)
    if outcome.get("status") == "timeout":
        state["timed_out"] = True
        state["latest_failure"] = outcome
        _deliver_inconclusive(runtime, state, outcome, result)
        return
    if outcome.get("status") == "skipped":
        runtime.journal.emit(
            "final_delivery_import", producer="kernel_final_delivery_import",
            status="skipped", failing_module=None, action="deliver_as_is",
            checkpoint_used=None, reason=str(outcome.get("error", ""))[:300],
            terminal_result=str(result.get("result", "unknown")), dispatch=False,
        )
        return
    if outcome.get("status") == "passed":
        terminal_restore = state.get("terminal_restore")
        if isinstance(terminal_restore, Mapping) and terminal_restore.get("restore_status") == "ACTIVATED":
            runtime.journal.emit(
                "final_delivery_import", producer="kernel_final_delivery_import",
                status="restored", failing_module=terminal_restore.get("failing_module"),
                action="restored_checkpoint", checkpoint_used=terminal_restore.get("checkpoint_used"),
                restore_status="ACTIVATED", error=str(terminal_restore.get("error") or "")[:_MAX_CHECK_OUTPUT],
                terminal_result=str(result.get("result", "unknown")), dispatch=False,
            )
        else:
            runtime.journal.emit(
                "final_delivery_import", producer="kernel_final_delivery_import",
                status="passed", failing_module=None, action="deliver_candidate",
                checkpoint_used=None, checkpoint_available=state.get("latest_checkpoint_id"),
                terminal_result=str(result.get("result", "unknown")), dispatch=False,
            )
        return
    checkpoint_used, action = _restore_checkpoint(runtime, state)
    restored = action == "ACTIVATED"
    runtime.journal.emit(
        "final_delivery_import", producer="kernel_final_delivery_import",
        status="restored" if restored else "failed", failing_module=outcome.get("failing_module"),
        action="restored_checkpoint" if restored else "deliver_as_is",
        checkpoint_used=checkpoint_used, restore_status=action,
        error=str(outcome.get("error", ""))[:_MAX_CHECK_OUTPUT],
        terminal_result=str(result.get("result", "unknown")), dispatch=False,
    )


__all__ = ["begin_turn", "close_before_done", "deliver_notice", "enabled", "finalize_delivery",
           "observe_closed_action", "prepare_submission"]
