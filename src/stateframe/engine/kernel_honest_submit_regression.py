"""Pristine-suite pass evidence shared by the honest submit gate.

The cache is ordinary engine-module state, so the generic engine checkpoint
captures and restores it with the rest of the live worker. The journal event is
the durable replay source when a worker resumes without that checkpoint state.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import fnmatch
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import sys
import tempfile

BASE_PASS_SET_EVENT = "honest_submit_base_pass_set_recorded"
BASE_PASS_SET_SCHEMA = "stateframe-honest-submit-base-pass-set/1"
DEFAULT_FILE_TIMEOUT_SECONDS = 300.0
COLLECTION_TIMEOUT_SECONDS = 300.0
_CACHE_ATTR = "_honest_submit_base_pass_set"
_BASE_PASS_SET_CACHE: dict[str, dict[str, object]] = {}

_NODE_ID = re.compile(r"^\s*(\S+\.py::.+?)\s*$")
_STATUS = re.compile(
    r"^\s*(\S+\.py::.+?)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b",
)
_COLLECTION_SKIP = re.compile(
    r"^\s*SKIPPED\s+\[\d+\]\s+(.+?\.py)(?::\d+)?(?::.*)?\s*$",
)
_TAP_SUBTEST = re.compile(r"^(?P<indent>\s*)# Subtest:\s*(?P<name>.*?)\s*$")
_TAP_RESULT = re.compile(
    r"^(?P<indent>\s*)(?P<not>not\s+)?ok\s+(?P<number>\d+)"
    r"(?:\s+-\s+(?P<name>.*?))?(?:\s+#\s*(?P<directive>SKIP|TODO)\b.*)?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BasePassSet:
    test_ids: frozenset[str]
    measured_at: str
    timeouts: Mapping[str, float]
    test_command: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        ids = frozenset(self.test_ids)
        if any(not isinstance(test_id, str) or not test_id for test_id in ids):
            raise ValueError("base pass set test IDs must be nonempty strings")
        if not isinstance(self.measured_at, str) or not self.measured_at:
            raise ValueError("base pass set measurement time must be text")
        clean_timeouts: dict[str, float] = {}
        for path, value in self.timeouts.items():
            timeout = _valid_timeout(value)
            clean_timeouts[_timeout_key(path)] = timeout
        command = tuple(self.test_command)
        if any(not isinstance(value, str) or not value for value in command):
            raise ValueError("base pass set test command must contain nonempty text arguments")
        object.__setattr__(self, "test_ids", ids)
        # Keep a plain mapping: checkpoint serialization supports it, unlike a
        # MappingProxyType. The frozen dataclass prevents field replacement.
        object.__setattr__(self, "timeouts", clean_timeouts)
        object.__setattr__(self, "test_command", command)


def _valid_timeout(value: object) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError("per-file test timeouts must be finite positive numbers")
    return float(value)


def _timeout_key(value: object) -> str:
    text = os.fspath(value) if isinstance(value, os.PathLike) else value
    if not isinstance(text, str) or not text:
        raise ValueError("per-file timeout keys must be nonempty paths")
    return Path(text).as_posix()


def _journal(run: object) -> object | None:
    candidate = getattr(run, "journal", None)
    if candidate is not None:
        return candidate
    return run if callable(getattr(run, "emit", None)) else None


def _journal_path(run: object) -> Path | None:
    journal = _journal(run)
    raw = getattr(journal, "path", None) if journal is not None else None
    if raw is None and isinstance(run, (str, os.PathLike)):
        raw = run
    if raw is None:
        return None
    try:
        path = Path(raw)
    except (TypeError, ValueError):
        return None
    if path.is_dir():
        path = path / "events.jsonl"
    return path


def _journal_candidates(path: Path) -> tuple[Path, ...]:
    """Read the active journal and earlier archived attempts for this run."""
    run_dir: Path | None = None
    for ancestor in path.parents:
        if ancestor.name != "measurement-runs" or ancestor.parent.name != "worker":
            continue
        run_dir = ancestor.parent.parent
        if run_dir.name == "attempts":
            run_dir = run_dir.parent
        break
    candidates: list[Path] = []
    if run_dir is not None:
        attempts = run_dir / "attempts"
        try:
            children = [child for child in attempts.iterdir()
                        if child.is_dir() and not child.is_symlink()]
        except OSError:
            children = []
        children.sort(key=lambda child: (
            0 if child.name.isdigit() else 1,
            int(child.name) if child.name.isdigit() else child.name,
        ))
        try:
            from kernel_journal_store import journal_paths

            for attempt in children:
                candidates.extend(journal_paths(attempt / "worker" / "measurement-runs"))
        except (OSError, RuntimeError, TypeError, ValueError):
            pass
    candidates.append(path)
    seen: set[str] = set()
    unique: list[Path] = []
    for candidate in candidates:
        identity = str(candidate.resolve(strict=False))
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(candidate)
    return tuple(unique)


def _run_key(run: object) -> str:
    path = _journal_path(run)
    if path is not None:
        return "journal:" + str(path.resolve(strict=False))
    journal = _journal(run)
    run_id = getattr(journal, "run_id", None) if journal is not None else None
    if isinstance(run_id, str) and run_id:
        return "run:" + run_id
    return f"object:{id(run)}"


def _payload(value: BasePassSet) -> dict[str, object]:
    return {
        "schema": BASE_PASS_SET_SCHEMA,
        "test_ids": sorted(value.test_ids),
        "measured_at": value.measured_at,
        "timeouts": dict(sorted(value.timeouts.items())),
        "test_command": list(value.test_command),
    }


def _from_payload(value: object) -> BasePassSet | None:
    if not isinstance(value, Mapping) or value.get("schema") != BASE_PASS_SET_SCHEMA:
        return None
    ids = value.get("test_ids")
    measured_at = value.get("measured_at")
    timeouts = value.get("timeouts")
    command = value.get("test_command", ())
    if (not isinstance(ids, (list, tuple, set, frozenset))
            or any(not isinstance(test_id, str) or not test_id for test_id in ids)
            or not isinstance(measured_at, str)
            or not isinstance(timeouts, Mapping)
            or not isinstance(command, (list, tuple))
            or any(not isinstance(arg, str) or not arg for arg in command)):
        return None
    try:
        return BasePassSet(frozenset(ids), measured_at, timeouts, tuple(command))
    except (TypeError, ValueError):
        return None


def _run_payload(run: object) -> BasePassSet | None:
    try:
        attached = getattr(run, _CACHE_ATTR, None)
    except Exception:
        attached = None
    if isinstance(attached, BasePassSet):
        return attached
    return None


def _journal_payload(run: object) -> BasePassSet | None:
    path = _journal_path(run)
    if path is None:
        return None
    from kernel_journal_store import open_journal

    for journal_path in _journal_candidates(path):
        try:
            with open_journal(journal_path) as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if not isinstance(event, Mapping) or event.get("kind") != BASE_PASS_SET_EVENT:
                        continue
                    from kernel_measurement import resolve_journal_blob_refs

                    event = resolve_journal_blob_refs(event, journal_path, {})
                    if not isinstance(event, Mapping):
                        raise ValueError("stored honest-submit base pass set event is invalid")
                    stored = _from_payload(event.get("base_pass_set"))
                    if stored is not None:
                        return stored
                    # Tolerate early readers that wrote the schema fields at the event top level.
                    stored = _from_payload(event)
                    if stored is not None:
                        return stored
                    raise ValueError("stored honest-submit base pass set is malformed")
        except FileNotFoundError:
            continue
    return None


def load_base_pass_set(run: object) -> BasePassSet | None:
    """Load the run's first recorded base pass set, preferring checkpoint state."""
    attached = _run_payload(run)
    if attached is not None:
        return attached
    key = _run_key(run)
    cached = _from_payload(_BASE_PASS_SET_CACHE.get(key))
    if cached is not None:
        return cached
    recorded = _journal_payload(run)
    if recorded is not None:
        _remember(run, key, recorded)
    return recorded


def _remember(run: object, key: str, value: BasePassSet) -> None:
    serialized = _payload(value)
    _BASE_PASS_SET_CACHE[key] = serialized
    try:
        setattr(run, _CACHE_ATTR, value)
    except (AttributeError, TypeError):
        # A journal-only caller still gets journal and module-checkpoint durability.
        pass


def _emit_record(run: object, value: BasePassSet) -> None:
    journal = _journal(run)
    emit = getattr(journal, "emit", None) if journal is not None else None
    if callable(emit):
        emit(BASE_PASS_SET_EVENT, base_pass_set=_payload(value))


def _candidate_test_files(root: Path) -> tuple[str, ...]:
    ignored = {
        ".git", ".hg", ".svn", ".tox", ".venv", "venv", "env", "node_modules",
        "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    }
    found: list[str] = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in ignored and not name.startswith("."))
        for name in filenames:
            if fnmatch.fnmatchcase(name, "test_*.py") or fnmatch.fnmatchcase(name, "*_test.py"):
                found.append((Path(directory) / name).relative_to(root).as_posix())
    return tuple(sorted(found))


def _node_test_command(command: tuple[str, ...]) -> bool:
    return (len(command) >= 2 and Path(command[0]).name.lower() in {"node", "node.exe"}
            and "--test" in command[1:])


def _candidate_node_test_files(root: Path) -> tuple[str, ...]:
    ignored = {
        ".git", ".hg", ".svn", ".tox", ".venv", "venv", "env", "node_modules",
        "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    }
    extensions = {".js", ".cjs", ".mjs"}
    found: list[str] = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in ignored and not name.startswith("."))
        for name in filenames:
            path = Path(name)
            in_test_dir = any(part in {"test", "tests"} for part in Path(directory).relative_to(root).parts)
            named_test = (name.startswith(("test-", "test_")) or name == "test.js"
                          or any(name.endswith(suffix) for suffix in (".test.js", ".test.cjs", ".test.mjs",
                                                                      ".spec.js", ".spec.cjs", ".spec.mjs")))
            if path.suffix in extensions and (in_test_dir or named_test):
                found.append((Path(directory) / name).relative_to(root).as_posix())
    return tuple(sorted(found))


def _timeouts_for(root: Path, test_command: tuple[str, ...] = ()) -> dict[str, float]:
    paths = (_candidate_node_test_files(root) if _node_test_command(test_command)
             else _candidate_test_files(root))
    return {path: DEFAULT_FILE_TIMEOUT_SECONDS for path in paths}


def record_base_pass_set(run: object, root: str | os.PathLike[str], *,
                         test_command: object = ()) -> BasePassSet:
    """Measure the initial workspace once and persist only its passing test IDs."""
    existing = load_base_pass_set(run)
    if existing is not None:
        return existing
    workspace = Path(root).resolve(strict=True)
    if not workspace.is_dir():
        raise ValueError("base pass set root must be a directory")
    if isinstance(test_command, str):
        command = tuple(shlex.split(test_command))
    elif isinstance(test_command, (list, tuple)):
        command = tuple(test_command)
    else:
        command = ()
    timeouts = _timeouts_for(workspace, command)
    if command:
        outcomes = run_existing_suite(workspace, per_file_timeouts=timeouts, test_command=command)
    else:
        outcomes = run_existing_suite(workspace, per_file_timeouts=timeouts)
    passing = frozenset(test_id for test_id, outcome in outcomes.items()
                        if outcome == "pass" and "::" in test_id)
    value = BasePassSet(
        passing,
        datetime.now(timezone.utc).isoformat(),
        timeouts,
        command,
    )
    # The fsynced journal append happens before exposing the value to the
    # checkpoint cache. A failed append therefore cannot silently certify it.
    _emit_record(run, value)
    _remember(run, _run_key(run), value)
    return value


def _pytest_python() -> str:
    candidate = os.environ.get("STATEFRAME_TEST_PYTHON")
    if candidate and os.path.isabs(candidate) and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    return sys.executable


def _pytest_command(*args: str) -> list[str]:
    return [
        _pytest_python(), "-m", "pytest", "-p", "no:cacheprovider", "--color=no",
        "-o", "addopts=", "-o", "faulthandler_timeout=120", *args,
    ]


def _run_process(command: list[str], root: Path, timeout: float) -> tuple[str, bool, int | None]:
    try:
        from kernel_execution_policy import check_cpu_backstop_seconds, run_sandboxed

        check_tool_root = None
        tool_root_module = sys.modules.get("kernel_check_tool_root")
        recorded_root = getattr(tool_root_module, "recorded_root", None)
        if callable(recorded_root):
            check_tool_root = recorded_root()
        if check_tool_root is None and Path(command[0]).name.lower() in {"node", "npm", "npx", "pnpm", "yarn"}:
            from kernel_check_tool_root import find_tool_root
            selected_root, _refusal = find_tool_root(
                Path(command[0]).name.lower(), os.environ.get("PATH", os.defpath), root)
            check_tool_root = selected_root.root if selected_root is not None else None
        result = run_sandboxed(
            command, root, timeout=timeout, output_limit=1024 * 1024,
            generic_check=True, check_tool_root=check_tool_root,
            cpu_seconds=check_cpu_backstop_seconds(),
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        return f"suite sandbox failed: {type(error).__name__}: {error}", False, None
    output = result.completed.stdout + result.completed.stderr
    return output, bool(result.timed_out), result.completed.returncode


def _run_node_suite(root: Path, *, per_file_timeouts: Mapping[str, float],
                    test_command: tuple[str, ...]) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    for test_file in _candidate_node_test_files(root):
        timeout = per_file_timeouts.get(test_file, DEFAULT_FILE_TIMEOUT_SECONDS)
        command: list[str] = []
        skip_reporter_value = False
        for arg in test_command:
            if skip_reporter_value:
                skip_reporter_value = False
                continue
            if arg == "--test-reporter":
                skip_reporter_value = True
            elif not arg.startswith("--test-reporter="):
                command.append(arg)
        command.append("--test-reporter=tap")
        command.append(test_file)
        output, timed_out, exit_code = _run_process(command, root, timeout)
        outcomes.update(_node_tap_outcomes(output, test_file))
        if timed_out:
            outcomes[test_file] = "timeout"
        elif exit_code not in (0, None):
            outcomes[test_file] = "fail" if exit_code == 1 else "error"
    return dict(sorted(outcomes.items()))


def _node_tap_outcomes(output: str, test_file: str) -> dict[str, str]:
    """Keep Node TAP case outcomes separate so a failing file still has passing IDs."""
    stack: list[tuple[int, str]] = []
    occurrences: dict[str, int] = {}
    outcomes: dict[str, str] = {}
    for line in output.splitlines():
        subtest = _TAP_SUBTEST.match(line)
        if subtest is not None:
            indent = len(subtest.group("indent"))
            while stack and stack[-1][0] >= indent:
                stack.pop()
            stack.append((indent, subtest.group("name").strip()))
            continue
        result = _TAP_RESULT.match(line)
        if result is None:
            continue
        indent = len(result.group("indent"))
        while stack and stack[-1][0] > indent:
            stack.pop()
        name = (result.group("name") or "").strip() or f"#{result.group('number')}"
        parts = [item[1] for item in stack]
        if not parts or parts[-1] != name:
            parts.append(name)
        if parts and _is_node_file_wrapper(parts[0], test_file):
            parts.pop(0)
        if not parts:
            continue
        identity = "::".join(parts)
        duplicate = occurrences.get(identity, 0)
        occurrences[identity] = duplicate + 1
        if duplicate:
            identity = f"{identity}#{duplicate + 1}"
        directive = (result.group("directive") or "").upper()
        outcome = "skip" if directive in {"SKIP", "TODO"} else (
            "fail" if result.group("not") else "pass")
        outcomes[f"{test_file}::{identity}"] = outcome
    return outcomes


def _is_node_file_wrapper(name: str, test_file: str) -> bool:
    normalized = name.replace("\\", "/").removeprefix("./")
    return normalized in {test_file, Path(test_file).name}


def _pytest_reporter_plugin(root: Path, *, report_count: int = 1) -> tuple[str, tuple[Path, ...]]:
    """Create a private pytest plugin and report path without following workspace links."""
    module_name = "_stateframe_honest_submit_reporter"
    source = '''\
import json

_CONFIG = None
_STATUS = {}

def pytest_addoption(parser):
    parser.addoption("--stateframe-honest-report", action="store")

def pytest_configure(config):
    global _CONFIG, _STATUS
    _CONFIG = config
    _STATUS = {}

def pytest_runtest_logreport(report):
    previous = _STATUS.get(report.nodeid, "pass")
    if report.outcome == "failed":
        current = "fail" if report.when == "call" else "error"
    elif report.outcome == "skipped":
        current = "skip"
    else:
        current = previous
    if previous in {"fail", "error"}:
        current = previous
    _STATUS[report.nodeid] = current
    if report.when == "teardown":
        path = _CONFIG.getoption("--stateframe-honest-report")
        row = json.dumps([report.nodeid, current], ensure_ascii=False) + "\\n"
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(row)
            stream.flush()
'''
    refusal_label = "pytest reporter setup refused"
    root_fd: int | None = None
    report_dir_fd: int | None = None
    created_module = False
    created_reports: list[str] = []
    root_path = Path(os.path.abspath(root))
    if type(report_count) is not int or report_count <= 0:
        _reporter_setup_refusal(f"{refusal_label}: report count is invalid")
    report_names = tuple(f"honest-submit-report-{index:04d}.jsonl"
                         for index in range(report_count))
    try:
        directory_flags = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                           | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
        root_fd = os.open(root_path, directory_flags)
        if not stat.S_ISDIR(os.fstat(root_fd).st_mode):
            _reporter_setup_refusal("workspace is not a real directory")
        module_filename = f"{module_name}.py"
        if _entry_exists(root_fd, module_filename):
            _reporter_setup_refusal(f"{refusal_label}: module path exists")
        try:
            os.mkdir(".test-tmp", 0o700, dir_fd=root_fd)
        except FileExistsError:
            pass
        report_dir_fd = os.open(".test-tmp", directory_flags, dir_fd=root_fd)
        if not stat.S_ISDIR(os.fstat(report_dir_fd).st_mode):
            _reporter_setup_refusal(f"{refusal_label}: report directory is not real")
        if any(_entry_exists(report_dir_fd, name) for name in report_names):
            _reporter_setup_refusal(f"{refusal_label}: report path exists")
        _create_reporter_file(root_fd, module_filename, source.encode("utf-8"))
        created_module = True
        for report_name in report_names:
            _create_reporter_file(report_dir_fd, report_name, b"")
            created_reports.append(report_name)
    except OSError as error:
        if report_dir_fd is not None:
            for report_name in created_reports:
                _unlink_reporter_file(report_dir_fd, report_name)
        if created_module and root_fd is not None:
            _unlink_reporter_file(root_fd, f"{module_name}.py")
        _reporter_setup_refusal(
            f"{refusal_label}: contained file creation failed ({type(error).__name__})")
    finally:
        if report_dir_fd is not None:
            os.close(report_dir_fd)
        if root_fd is not None:
            os.close(root_fd)
    reports = tuple(root_path / ".test-tmp" / name for name in report_names)
    return module_name, reports


def _entry_exists(directory_fd: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _create_reporter_file(directory_fd: int, name: str, contents: bytes) -> None:
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0))
    fd = os.open(name, flags, 0o600, dir_fd=directory_fd)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(contents)
    except BaseException:
        try:
            os.unlink(name, dir_fd=directory_fd)
        except OSError:
            pass
        raise


def _unlink_reporter_file(directory_fd: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=directory_fd)
    except OSError:
        pass


def _reporter_setup_refusal(reason: str) -> None:
    from kernel_reason_log import emit_refusal

    emit_refusal(
        __name__, what="unsafe pytest reporter path", why=reason, dropped=1,
        cause_key="HONEST_SUBMIT_REPORTER_PATH", journal=False,
    )
    raise ValueError(f"pytest reporter setup refused: {reason}")


def _read_pytest_report(path: Path, root: Path) -> dict[str, str]:
    try:
        if path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
            return {}
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, TypeError, ValueError):
        return {}
    outcomes: dict[str, str] = {}
    for row in rows:
        if (not isinstance(row, list) or len(row) != 2
                or not isinstance(row[0], str) or not isinstance(row[1], str)
                or row[1] not in {"pass", "fail", "error", "skip"}):
            continue
        outcomes[_normalized_node_id(row[0], root)] = row[1]
    return outcomes


def _python_error_from_summary(output: str, node_ids: list[str],
                               outcomes: dict[str, str], fallback: str,
                               root: Path) -> None:
    # Pytest may report a per-case collection error in its final summary without a
    # runtest teardown report. Keep those failures visible when the process exits.
    for line in output.splitlines():
        if line.startswith(("FAILED ", "ERROR ")):
            node_text = line.split(None, 1)[1].split(" - ", 1)[0]
            node_id = _normalized_node_id(node_text, root)
            if node_id in node_ids and outcomes.get(node_id) in {None, fallback}:
                outcomes[node_id] = "fail" if line.startswith("FAILED ") else "error"


def _normalized_node_id(node_id: str, root: Path) -> str:
    path, separator, suffix = node_id.partition("::")
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            path = candidate.relative_to(root).as_posix()
        except ValueError:
            path = candidate.as_posix()
    else:
        path = candidate.as_posix()
    return path + separator + suffix


def _collect_node_ids(root: Path) -> tuple[str, ...]:
    ids, _skipped_files = _collect_pytest_collection(root, _candidate_test_files(root))
    return ids


def _collect_pytest_collection(root: Path, candidate_files: tuple[str, ...]
                               ) -> tuple[tuple[str, ...], tuple[str, ...]]:
    output, timed_out, exit_code = _run_process(
        _pytest_command("--collect-only", "-q", "-ra", "."), root, COLLECTION_TIMEOUT_SECONDS)
    if timed_out:
        return (), ()
    ids = tuple(sorted({
        _normalized_node_id(match.group(1), root)
        for line in output.splitlines()
        if (match := _NODE_ID.match(line)) is not None and "::" in match.group(1)
    }))
    skipped_files = {
        test_file for test_file in candidate_files
        if any("SKIPPED" in line.upper() and test_file in line for line in output.splitlines())
    }
    for line in output.splitlines():
        match = _COLLECTION_SKIP.match(line)
        if match is None:
            continue
        reported = _normalized_node_id(match.group(1), root).partition("::")[0]
        path = Path(reported)
        if (not path.is_absolute() and ".." not in path.parts
                and (root / path).is_file()):
            skipped_files.add(path.as_posix())
    return ids, tuple(sorted(skipped_files))


def _status(value: str) -> str:
    return {
        "PASSED": "pass",
        "XPASS": "pass",
        "FAILED": "fail",
        "ERROR": "error",
        "SKIPPED": "skip",
        "XFAIL": "skip",
    }[value]


def run_existing_suite(root: str | os.PathLike[str], *,
                       per_file_timeouts: Mapping[str, float],
                       test_command: object = (),
                       original_tests: Mapping[str, str] | None = None) -> dict[str, str]:
    """Run pytest once per collected file and return terminal status by node ID.

    Each file is isolated in a subprocess so its timeout does not stop unrelated
    files. Unreported tests in a killed file receive ``timeout``; an incomplete
    non-timeout invocation records them as ``error``.
    """
    source_root = Path(root).resolve(strict=True)
    if not source_root.is_dir():
        raise ValueError("existing-suite root must be a directory")
    if isinstance(test_command, str):
        command = tuple(shlex.split(test_command))
    elif isinstance(test_command, (list, tuple)):
        command = tuple(test_command)
    else:
        command = ()
    configured: dict[str, float] = {}
    for raw_path, value in per_file_timeouts.items():
        path = Path(_timeout_key(raw_path))
        if path.is_absolute():
            try:
                key = path.resolve(strict=False).relative_to(source_root).as_posix()
            except ValueError:
                key = path.as_posix()
        else:
            key = path.as_posix().removeprefix("./")
        configured[key] = _valid_timeout(value)
    with tempfile.TemporaryDirectory(prefix=".stateframe-honest-submit-", dir=source_root.parent) as temporary:
        from kernel_original_tests import original_test_integrity

        def verify_originals():
            if refusal := original_test_integrity(workspace, {"original_test_hashes": original_tests}):
                raise ValueError(refusal)

        workspace = Path(temporary) / "repo"
        ignored = {
            ".git", ".hg", ".svn", ".tox", ".venv", "venv", "env", "node_modules",
            "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
        }
        shutil.copytree(
            source_root,
            workspace,
            symlinks=True,
            ignore=lambda _directory, names: {name for name in names if name in ignored},
        )
        verify_originals()
        if _node_test_command(command):
            outcomes = _run_node_suite(workspace, per_file_timeouts=configured, test_command=command)
            verify_originals()
            return outcomes
        candidate_files = _candidate_test_files(workspace)
        collected_ids, skipped_files = _collect_pytest_collection(workspace, candidate_files)
        verify_originals()
        by_file: dict[str, list[str]] = {}
        for node_id in collected_ids:
            path = node_id.partition("::")[0]
            by_file.setdefault(path, []).append(node_id)

        outcomes: dict[str, str] = {test_file: "skip" for test_file in skipped_files}
        ordered_files = sorted(by_file.items())
        report_paths: tuple[Path, ...] = ()
        if ordered_files:
            plugin_name, report_paths = _pytest_reporter_plugin(
                workspace, report_count=len(ordered_files))
        for (test_file, node_ids), report_path in zip(ordered_files, report_paths, strict=True):
            timeout = configured.get(test_file, DEFAULT_FILE_TIMEOUT_SECONDS)
            output, timed_out, exit_code = _run_process(
                _pytest_command("-vv", "--tb=no", "-p", plugin_name,
                                "--stateframe-honest-report", str(report_path), test_file),
                workspace, timeout)
            verify_originals()
            observed: dict[str, str] = {}
            for line in output.splitlines():
                match = _STATUS.match(line)
                if match is not None:
                    node_id = _normalized_node_id(match.group(1), workspace)
                    observed[node_id] = _status(match.group(2))
            reported = _read_pytest_report(report_path, workspace)
            observed.update({node_id: status for node_id, status in reported.items()
                             if node_id in node_ids})
            fallback = "timeout" if timed_out else "error"
            for node_id in node_ids:
                # A verbose PASSED line precedes fixture teardown. Only the
                # teardown report proves that the test finished before a kill.
                outcomes[node_id] = ("timeout" if timed_out and node_id not in reported
                                     else observed.get(node_id, fallback))
            # pytest can emit a failing summary without its verbose progress line (for
            # example, collection-time errors). Preserve such IDs as explicit errors.
            _python_error_from_summary(output, node_ids, outcomes, fallback, workspace)
            if exit_code not in (0, 1, 2, 3, 4, 5) and not timed_out:
                for node_id in node_ids:
                    if node_id not in observed:
                        outcomes[node_id] = "error"
        return dict(sorted(outcomes.items()))


__all__ = [
    "BasePassSet",
    "load_base_pass_set",
    "record_base_pass_set",
    "run_existing_suite",
]
