"""Runner classification and protected test resources for repository checks."""
from __future__ import annotations

import ast
import configparser
import fnmatch
import json
import os
import re
import shlex
import stat
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .workcopy import IGNORE_DIRS, frame_source_path_allowed


class TestDiscoveryError(ValueError):
    pass


def check_argv_module():
    """Import the engine's argv-bound helper whether or not the engine dir is on sys.path."""
    import sys
    try:
        from .engine import kernel_check_argv
        return kernel_check_argv
    except ModuleNotFoundError:
        engine = str(Path(__file__).resolve().parent / "engine")
        sys.path.insert(0, engine)
        try:
            import kernel_check_argv
        finally:
            sys.path.remove(engine)
        return kernel_check_argv


def pytest_args_split(argv: Sequence[str], workdir: Path | str) -> tuple[list[str], list[str]]:
    """Split a pytest argv into (prefix, trailing targets); see kernel_check_argv.split_selection."""
    return check_argv_module().split_selection(argv, workdir)


def bound_command_text(command: str, workdir: Path | str) -> str:
    """Return ``command`` unchanged when it fits the argv bound, else its argfile form.

    Raises CheckArgvUnbounded (a ValueError) when no exact bounded form exists.
    """
    helper = check_argv_module()
    argv = shlex.split(command)
    if helper.fits(argv):
        return command
    if not helper.is_pytest(argv):
        raise helper.unbounded_error(argv)
    prefix, targets = pytest_args_split(argv, workdir)
    return shlex.join(helper.bounded_argv(prefix, targets, workdir).argv)


PYTEST_PATTERNS = ("test_*.py", "conftest.py")
DEFAULT_PYTEST_FILE_PATTERNS = ("test_*.py", "*_test.py")
PYTEST_CONFIG_FILES = ("pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg")
PYTEST_DISCOVERY_PATTERNS = DEFAULT_PYTEST_FILE_PATTERNS
DECLARED_TEST_SOURCE = "tests"
_DISCOVERED_NODE_TEST_SOURCE = "node-tests"
GENERIC_PATTERNS = (
    "test_*.py", "*_test.py", "conftest.py", "*.test.*", "*.spec.*",
    "*_test.go", "*.test.sh", "test*.sh", "check*.sh",
    "tests/**", "test/**", "__tests__/**",
    "package.json", "Makefile", "makefile", "GNUmakefile", "Cargo.toml",
    "vitest.config.*", "jest.config.*", "playwright.config.*",
)
TEST_PATTERNS = ("test_*.py", "*_test.py", "conftest.py", "*.test.*", "*.spec.*",
                 "*_test.go", "*.test.sh", "test*.sh", "check*.sh", "tests/**", "test/**", "__tests__/**")


def is_test_file(path: str, *, include_shell_checks: bool = True) -> bool:
    name = PurePosixPath(path).name
    return any(fnmatch.fnmatchcase(path if "/" in pattern else name, pattern)
               for pattern in TEST_PATTERNS if include_shell_checks or pattern != "check*.sh")


def original_test_paths(root: Path, paths: Iterable[str], *, kind: str = "pytest",
                        checks: Iterable[str] = (), extra_patterns: tuple[str, ...] = (),
                        command: tuple[str, ...] = ()) -> set[str]:
    """Identify original tests from the starting tree, independent of the selected checks."""
    paths = tuple(paths)
    tests = {path for path in paths if is_test_file(path)}
    tests.update(checks)
    if kind == "pytest":
        tests.update(discover_pytest_paths(paths, repo=root))
        tests.update(judging_test_paths(paths, command, ()))
    else:
        # Generic runner configuration can also be product code, e.g. package.json.
        tests.update(protected_paths(paths, kind="pytest", extra_patterns=extra_patterns))
        tests.update(_command_check_paths(command))
    return tests.intersection(paths)


def is_pytest_test_file(path: str) -> bool:
    """Whether the basename matches pytest's conventional test-module patterns."""
    return is_runnable_pytest_file(path, PYTEST_DISCOVERY_PATTERNS)


def is_runnable_pytest_file(path: str, patterns: tuple[str, ...]) -> bool:
    """Match Python test modules, leaving broader protected-resource rules separate."""
    return path.endswith(".py") and any(
        fnmatch.fnmatchcase(PurePosixPath(path).name, pattern) for pattern in patterns)


def _pytest_option_values(value: object, *, option: str, config: Path,
                          default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        return tuple(value.split())
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(value)
    raise ValueError(f"cannot inspect pytest {option} in {config}: expected text or a list of text")


def _pytest_config_options(config: Path) -> dict[str, object] | None:
    try:
        if config.name == "pyproject.toml":
            data = tomllib.loads(config.read_text(encoding="utf-8"))
            tool = data.get("tool")
            pytest_config = tool.get("pytest") if isinstance(tool, dict) else None
            if not isinstance(pytest_config, dict):
                return None
            options = pytest_config.get("ini_options")
            if options is not None:
                if not isinstance(options, dict):
                    raise ValueError(
                        f"cannot inspect pytest settings in {config}: ini_options must be a table")
                return options
            return pytest_config or None
        parser = configparser.ConfigParser(interpolation=None)
        with config.open(encoding="utf-8") as stream:
            parser.read_file(stream)
    except (OSError, UnicodeError, configparser.Error, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"cannot inspect pytest settings in {config}: {error}") from error
    section = "tool:pytest" if config.name == "setup.cfg" else "pytest"
    if not parser.has_section(section):
        return {} if config.name in {"pytest.ini", ".pytest.ini"} else None
    return dict(parser.items(section))


@dataclass(frozen=True, slots=True)
class PytestDiscovery:
    patterns: tuple[str, ...]
    testpaths: tuple[str, ...]
    classes: tuple[str, ...]
    functions: tuple[str, ...]

    def matches_path(self, path: str) -> bool:
        return (is_runnable_pytest_file(path, self.patterns)
                and (not self.testpaths or _within_pytest_testpaths(path, self.testpaths)))

    def matches_source(self, path: str, source: str | bytes | None) -> bool:
        return is_pytest_test_file(path) or _defines_pytest_tests(source, self.classes, self.functions)


def load_pytest_discovery(repo: Path | None, *, inspect_source: bool = False) -> PytestDiscovery:
    """Read the repository's discovery configuration once for a series of source decisions."""
    patterns, testpaths = DEFAULT_PYTEST_FILE_PATTERNS, ()
    classes, functions = ("Test",), ("test",)
    options = None
    if repo is not None:
        repo = repo.resolve()
        for name in PYTEST_CONFIG_FILES:
            config = repo / name
            if config.is_symlink():
                try:
                    inside = config.resolve().is_relative_to(repo)
                except (OSError, RuntimeError):
                    inside = False
                if not inside:
                    raise ValueError(f"pytest configuration is outside the repository: {config}")
            if config.is_file() and (options := _pytest_config_options(config)) is not None:
                break
    if options is not None:
        patterns = _pytest_option_values(
            options.get("python_files"), option="python_files", config=config,
            default=DEFAULT_PYTEST_FILE_PATTERNS)
        testpaths = _pytest_option_values(
            options.get("testpaths"), option="testpaths", config=config, default=())
        for testpath in testpaths:
            normalized = PurePosixPath(testpath.replace("\\", "/"))
            if normalized.is_absolute() or ".." in normalized.parts:
                raise ValueError(f"cannot inspect pytest testpaths in {config}: {testpath}")
        if inspect_source:
            classes = _pytest_option_values(
                options.get("python_classes"), option="python_classes", config=config, default=classes)
            functions = _pytest_option_values(
                options.get("python_functions"), option="python_functions", config=config, default=functions)
    return PytestDiscovery(patterns, testpaths, classes, functions)


def discover_pytest_paths(paths: Iterable[str], *, repo: Path | None = None,
                          source_versions: Sequence[Mapping[str, str | bytes | None]] = ()) -> tuple[str, ...]:
    """Find pytest modules, optionally requiring test definitions for custom filenames."""
    discovery = load_pytest_discovery(repo, inspect_source=bool(source_versions))
    matches = []
    for path in paths:
        if not discovery.matches_path(path):
            continue
        if source_versions and not any(
                discovery.matches_source(path, sources.get(path)) for sources in source_versions):
            continue
        matches.append(path)
    return tuple(sorted(matches))


def _defines_pytest_tests(source: str | bytes | None, classes: tuple[str, ...],
                          functions: tuple[str, ...]) -> bool:
    if source is None:
        return False
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError):
        return False

    def matches(name: str, patterns: tuple[str, ...]) -> bool:
        return any(name.startswith(pattern) or fnmatch.fnmatchcase(name, pattern) for pattern in patterns)

    def test_function(statement: ast.stmt) -> bool:
        return isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and matches(statement.name, functions)

    return _defines_unittest_case(module) or any(test_function(statement) or (
        isinstance(statement, ast.ClassDef) and matches(statement.name, classes)
        and any(test_function(method) for method in statement.body)) for statement in module.body)


def _defines_unittest_case(module: ast.Module) -> bool:
    """Pytest collects unittest cases independently of its class and function patterns."""
    unittest_modules = {"unittest", "unittest.case", "unittest.async_case"}
    case_names = {"TestCase", "IsolatedAsyncioTestCase"}
    module_names: set[str] = set()
    imported_cases: set[str] = set()
    for statement in module.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.name in unittest_modules:
                    module_names.update((alias.asname,) if alias.asname else ("unittest", alias.name))
        elif (isinstance(statement, ast.ImportFrom) and statement.level == 0
              and statement.module in unittest_modules):
            imported_cases.update(alias.asname or alias.name for alias in statement.names
                                  if alias.name in case_names)
        elif isinstance(statement, ast.ClassDef):
            for base in statement.bases:
                if isinstance(base, ast.Name) and base.id in imported_cases:
                    return True
                if (isinstance(base, ast.Attribute) and base.attr in case_names
                        and isinstance(base.value, (ast.Name, ast.Attribute))
                        and ast.unparse(base.value) in module_names):
                    return True
    return False


def _within_pytest_testpaths(path: str, testpaths: tuple[str, ...]) -> bool:
    for testpath in testpaths:
        base = PurePosixPath(testpath.replace("\\", "/")).as_posix().rstrip("/")
        if base in {"", "."} or path == base or path.startswith(base + "/"):
            return True
    return False


def judging_test_paths(paths: tuple[str, ...], command: tuple[str, ...],
                       checks: tuple[str, ...]) -> tuple[str, ...]:
    """Only explicit path operands name judging files; package names never do."""
    named = set(checks)
    for operand in command[1:]:
        candidate = operand.split("::", 1)[0].removeprefix("./")
        if candidate in paths and is_test_file(candidate):
            named.add(candidate)
        elif candidate.rstrip("/") in {"tests", "test", "__tests__"}:
            named.update(path for path in paths if path.startswith(candidate.rstrip("/") + "/"))
    return tuple(sorted(named & set(paths)))


def judging_test_selection(paths: tuple[str, ...], command: tuple[str, ...],
                           *, failed_output: str = "") -> dict[str, list[str]]:
    """Select judging files and explicit pytest node names for wrong-test evidence."""
    selected = set(judging_test_paths(paths, command, ()))
    nodes: dict[str, list[str]] = {}
    for arg in command[1:]:
        path, *parts = arg.removeprefix("./").split("::")
        if path in selected and parts:
            nodes.setdefault(path, []).append("::".join(parts))
    executable = PurePosixPath(command[0]).name.lower() if command else ""
    discovery = (executable in {"pytest", "py.test", "jest", "vitest"}
                 or (re.fullmatch(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?", executable)
                     and command[1:3] in {("-m", "pytest"), ("-m", "unittest")})
                 or (executable == "node" and "--test" in command)
                 or (executable in {"npm", "yarn", "pnpm", "bun"}
                     and (command[1:2] == ("test",) or command[1:3] == ("run", "test")))
                 or (executable == "npx" and command[1:2] in {("jest",), ("vitest",)})
                 or (executable in {"go", "cargo"} and command[1:2] == ("test",)))
    if not selected and discovery:
        selected.update(paths)  # these runners can discover tests without a file operand
    for path, failures in failing_test_nodes(paths, failed_output).items():
        if path not in selected:
            selected.add(path)
            nodes[path] = failures
    return {path: nodes.get(path, []) for path in sorted(selected)}


def failing_test_nodes(paths: tuple[str, ...], output: str) -> dict[str, list[str]]:
    return {path: sorted(set(matches)) for path in paths if (matches := re.findall(
        rf"(?m)^.*\b(?:FAILED|ERROR|FAIL)\b.*(?:\./)?{re.escape(path)}::([\w:\[\].-]+)", output))}


_ANSI = re.compile(r"\x1b\[[\d;]*m")
_PYTEST_RESULT = re.compile(
    r"^\s*(?:=+\s*)?(?P<counts>\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|"
    r"deselected|warnings?|reruns?)(?:, \d+ (?:passed|failed|errors?|skipped|xfailed|"
    r"xpassed|deselected|warnings?|reruns?))*) in \S+(?:\s*=+)?\s*$")
_COUNT = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?|reruns?)\b")
_PYTEST_NONRUN_FLAGS = frozenset({"--collect-only", "--co", "--version", "-V", "--help", "-h"})
_NODE_TEST_NAME = re.compile(r"test|test-.*|.+[._-]test")
_NODE_TEST_IMPORT = re.compile(rb"""\b(?:from\s+|import\s*\(?\s*|require\s*\(\s*)['\"]node:test['\"]""")
_NODE_JS_SUFFIXES = frozenset({".js", ".cjs", ".mjs"})
_NODE_TS_SUFFIXES = frozenset({".ts", ".cts", ".mts"})
_NODE_TEST_REPORTERS = frozenset({"--test-reporter=tap", "--test-reporter=spec"})
_GO_PACKAGE_RESULT = re.compile(r"^(ok|\?|FAIL)\s+\S+(?:\s+.*)?$")
_GO_RUN_EVENT = re.compile(r"^=== RUN\s+(\S+)$")
_GO_PASS_EVENT = re.compile(r"^--- PASS:\s+(\S+)(?:\s+.*)?$")
_CARGO_RUNNING = re.compile(r"^running (\d+) tests?$")
_CARGO_RESULT = re.compile(
    r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; "
    r"(\d+) measured; (\d+) filtered out; finished in \S+$")
_CARGO_TEST_EVENT = re.compile(
    r"\btest\s+.+?\s+\.\.\.\s+.*(ok|ignored|FAILED)(?:,\s*.+)?$")


def _package_script_argv(script: object) -> tuple[str, ...]:
    if not isinstance(script, str):
        return ()
    try:
        argv = tuple(shlex.split(script))
    except ValueError:
        return ()
    # A package script is a shell program. Only a direct runner invocation
    # can establish which program emitted the receipt.
    if any(re.search(r"[;&|<>`$\n]", arg) for arg in argv):
        return ()
    return argv


def _runner_for_command(kind: str, command: tuple[str, ...], repo: Path | None) -> str | None:
    if not command:
        return None
    executable = PurePosixPath(command[0]).name.lower()
    args = command[1:]
    if executable == "env":
        offset = 0
        while offset < len(args) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", args[offset]):
            offset += 1
        return _runner_for_command(kind, args[offset:], repo)
    if executable in {"uv", "poetry", "pipenv"} and args[:1] == ("run",):
        return _runner_for_command(kind, args[1:], repo)
    if kind == "pytest":
        module_args = args
        while module_args[:1] in {("-B",), ("-I",), ("-s",), ("-u",), ("-E",)}:
            module_args = module_args[1:]
        if executable in {"pytest", "py.test"} or (
                re.fullmatch(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?", executable)
                and module_args[:2] == ("-m", "pytest")):
            return "pytest" if not any(arg in _PYTEST_NONRUN_FLAGS or
                                        arg.startswith("--collect-only=") for arg in args) else None
        return None
    if kind != "generic":
        return None
    if executable in {"npm", "yarn", "pnpm"} and (args[:1] == ("test",) or
            args[:2] == ("run", "test")):
        if repo is None:
            return None
        try:
            package = json.loads((repo / "package.json").read_text(encoding="utf-8"))
            resolved = _package_script_argv(package["scripts"]["test"])
        except (OSError, UnicodeError, ValueError, KeyError, TypeError):
            return None
        if resolved and PurePosixPath(resolved[0]).name.lower() in {"npm", "yarn", "pnpm"}:
            return None
        return _runner_for_command("generic", resolved, repo)
    if executable in {"node", "node.exe"} and "--test" in args:
        return "node"
    if executable in {"jest", "vitest"}:
        return "package"
    if executable == "npx" and args[:1] in {("jest",), ("vitest",)}:
        return "package"
    if executable == "go" and args[:1] == ("test",):
        return "go"
    if executable == "cargo" and args[:1] == ("test",):
        return "cargo"
    return None


def _parsed_passes(runner: str, output: str, *, require_node_total: bool = False) -> int:
    clean_output = _ANSI.sub("", output)
    lines = [line.strip() for line in clean_output.splitlines() if line.strip()]
    if not lines:
        return 0
    if runner == "pytest":
        match = _PYTEST_RESULT.fullmatch(lines[-1])
        if match is None:
            return 0
        counts = {name: int(count) for count, name in _COUNT.findall(match.group("counts"))}
        return counts.get("passed", 0) if not any(counts.get(name, 0) for name in
                                                   ("failed", "error", "errors")) else 0
    if runner == "node":
        footer = []
        for line in reversed(lines):
            if re.fullmatch(r"[#ℹ]\s*duration_ms\s+\S+", line):
                continue
            if re.fullmatch(r"[#ℹ]\s*(?:tests|suites|pass|fail|error|errors|cancelled|skipped|todo)\s+\d+", line):
                footer.append(line)
                continue
            break
        counts = {name: int(count) for line in reversed(footer)
                  for name, count in re.findall(r"^[#ℹ]\s*(\w+)\s+(\d+)$", line)}
        passes = counts.get("pass", 0)
        if require_node_total and (len(footer) != len(counts) or passes > counts.get("tests", 0)):
            return 0
        return passes if "fail" in counts and not any(
            counts.get(name, 0) for name in ("fail", "error", "errors", "cancelled")) else 0
    if runner == "package":
        tail = []
        for line in reversed(lines):
            if re.match(r"^(?:Tests?\b|Test Files\b|Test Suites\b|Snapshots\b|Time\b|"
                        r"Start at\b|Duration\b|Ran all test suites\b)", line):
                tail.append(line)
                continue
            break
        test_lines = [line for line in tail if re.match(r"^Tests(?::|\s)", line)]
        if not test_lines:
            return 0
        counts = {name: int(count) for count, name in _COUNT.findall(test_lines[0])}
        return counts.get("passed", 0) if not any(counts.get(name, 0) for name in
                                                   ("failed", "error", "errors")) else 0
    if runner == "go":
        if (not _GO_PACKAGE_RESULT.fullmatch(lines[-1]) or any(
                re.match(r"(?:--- FAIL:|FAIL(?:\s|$))", line) for line in lines)):
            return 0
        passes = 0
        unit_start = 0
        for end, line in enumerate(lines):
            result = _GO_PACKAGE_RESULT.fullmatch(line)
            if result is None:
                continue
            if result.group(1) == "ok":
                unit = lines[unit_start:end]
                if unit and unit[-1] == "PASS":
                    started: set[str] = set()
                    confirmed: set[str] = set()
                    for event in unit[:-1]:
                        run = _GO_RUN_EVENT.fullmatch(event)
                        passed = _GO_PASS_EVENT.fullmatch(event)
                        if run is not None:
                            started.add(run.group(1))
                        elif passed is not None and passed.group(1) in started:
                            confirmed.add(passed.group(1))
                    passes += len(confirmed)
            unit_start = end + 1
        return passes
    if runner == "cargo":
        if any(line.startswith("test result: FAILED")
               or ((match := _CARGO_TEST_EVENT.search(line)) is not None
                   and match.group(1) == "FAILED") for line in lines):
            return 0
        passes = 0
        unit_start = 0
        results = [(index, line) for index, line in enumerate(lines)
                   if line.startswith("test result:")]
        if not results:
            return 0
        for end, line in results:
            unit = lines[unit_start:end]
            unit_start = end + 1
            result = _CARGO_RESULT.fullmatch(line)
            if result is None:
                return 0
            status = result.group(1)
            passed_count, failed_count, ignored_count = (
                int(result.group(index)) for index in (2, 3, 4))
            if status != "ok" or failed_count:
                return 0
            running = [int(match.group(1)) for row in unit
                       if (match := _CARGO_RUNNING.fullmatch(row))]
            event_counts = {"ok": 0, "ignored": 0, "FAILED": 0}
            events = [match for row in unit
                      if (match := _CARGO_TEST_EVENT.search(row))]
            for match in events:
                event_counts[match.group(1)] += 1
            # Quiet and uncaptured output can hide event lines, so fewer events are fine.
            if len(running) > 1 or (running and running[0] != sum(
                    int(result.group(index)) for index in (2, 3, 4, 5))):
                return 0
            if (event_counts["ok"] > passed_count
                    or event_counts["ignored"] > ignored_count):
                return 0
            passes += passed_count
        if any(_CARGO_RUNNING.fullmatch(row) or _CARGO_TEST_EVENT.search(row)
               for row in lines[unit_start:]):
            return 0
        return passes
    return 0


def command_runs_tests(kind: str, command: tuple[str, ...], paths: set[str],
                       *, output: str = "", repo: Path | None = None) -> bool:
    """Report whether a recognized runner emitted a positive, failure-free receipt."""
    del paths
    runner = _runner_for_command(kind, command, repo)
    return bool(runner and _parsed_passes(runner, output) >= 1)


def declared_test_evidence(test_cmd: str | None, check_cmd: str | None,
                           source: str | None, kind: str) -> bool:
    """A test command or an implicit pytest check supplies declared evidence."""
    return bool(source in {DECLARED_TEST_SOURCE, _DISCOVERED_NODE_TEST_SOURCE} and not check_cmd
                and (test_cmd or kind == "pytest"))


def verification_evidence_for_tests(source: str | None, kind: str, command: tuple[str, ...],
                                    output: str, *, passed: bool, declared: bool,
                                    repo: Path | None = None) -> tuple[str | None, str | None, bool]:
    """Sole authority for a final test source and its human verification label."""
    if source == _DISCOVERED_NODE_TEST_SOURCE:
        evidence = bool(declared and passed and kind == "generic" and repo is not None
                        and _is_direct_node_test(command, repository_paths(repo))
                        and _parsed_passes("node", output, require_node_total=True))
        return ("tests", "verified by tests", True) if evidence else ("command", None, False)
    # Pytest receipts prove explicitly selected modules even when names are unusual.
    evidence = bool(source == "tests" and declared and passed and
                    (repo is None or kind == "pytest" or has_discovered_test_files(repo)) and
                    command_runs_tests(kind, command, set(), output=output, repo=repo))
    if evidence:
        return "tests", "verified by tests", True
    return ("command" if source == "tests" else source), None, False


def initial_failing_tests(paths: tuple[str, ...], output: str) -> tuple[str, ...]:
    """Resolve test paths printed by the starting check."""
    return tuple(sorted(path for path in paths if path in output or f"./{path}" in output))


def lock_initial_failing_tests(row: dict[str, object], before: dict[str, object]) -> None:
    """Protect every attributable failure, or every test when attribution is incomplete."""
    tests = tuple(row.get("test_file_paths", ()))
    locked = set(row.get("protected_test_paths", ()))
    output = str(before.get("output") or before.get("tail") or "")
    failed = initial_failing_tests(tests, output)
    if before.get("output_truncated") or not failed:
        failed = tests
    locked.update(failed)
    row["protected_test_paths"] = sorted(locked)
    for path in locked & set(tests):
        row["files"].pop(path, None)


def repository_paths(repo: Path) -> set[str]:
    """List source files without following links or generated dependency trees."""
    files = []

    def scan_error(error: OSError) -> None:
        path = error.filename or repo
        detail = error.strerror or str(error)
        raise TestDiscoveryError(f"cannot scan test discovery directory {path}: {detail}") from error

    for root, dirs, names in os.walk(repo, followlinks=False, onerror=scan_error):
        dirs[:] = sorted(name for name in dirs if name not in IGNORE_DIRS
                         and not (Path(root) / name).is_symlink())
        files.extend((Path(root) / name).relative_to(repo).as_posix()
                     for name in names if not (Path(root) / name).is_symlink())
    return set(files)


def has_discovered_test_files(repo: Path) -> bool:
    """Return whether generic test discovery finds any test file in the repository."""
    return any(is_test_file(path) for path in repository_paths(repo))


def is_node_test_file(path: str) -> bool:
    """Match files selected by Node's default test discovery."""
    relative = PurePosixPath(path)
    return (relative.suffix in _NODE_JS_SUFFIXES | _NODE_TS_SUFFIXES
            and ("test" in relative.parts[:-1] or _NODE_TEST_NAME.fullmatch(relative.stem) is not None))


def uses_node_test_runner(kind: str, command: tuple[str, ...], repo: Path) -> bool:
    return _runner_for_command(kind, command, repo) == "node"


def imports_node_test(source: str | bytes | None) -> bool:
    if isinstance(source, str):
        source = source.encode()
    return source is not None and _NODE_TEST_IMPORT.search(source) is not None


def _is_direct_node_test(argv: tuple[str, ...], paths: set[str]) -> bool:
    if len(argv) < 2 or argv[0] not in {"node", "node.exe"} or argv[1] != "--test":
        return False
    operands = argv[2:]
    if operands and operands[0] == "--test-reporter":
        if len(operands) < 2 or f"--test-reporter={operands[1]}" not in _NODE_TEST_REPORTERS:
            return False
        operands = operands[2:]
    elif operands and operands[0] in _NODE_TEST_REPORTERS:
        operands = operands[1:]
    if operands:
        for operand in operands:
            path = PurePosixPath(operand)
            relative = path.as_posix()
            if (operand.startswith("-") or "\\" in operand or relative not in paths
                    or path.suffix not in _NODE_JS_SUFFIXES or not is_test_file(relative)):
                return False
        return True
    candidates = [PurePosixPath(path) for path in paths if is_node_test_file(path)]
    # Newer Node versions can collect TypeScript too. Auto-discover JavaScript
    # only when the generic row can protect every file that Node may run.
    return bool(candidates) and all(path.suffix in _NODE_JS_SUFFIXES and is_test_file(path.as_posix())
                                    for path in candidates)


def _direct_node_test_command(package: dict[str, object], scripts: dict[str, object],
                              manager: str, paths: set[str]) -> str | None:
    """Use the declared Node argv directly, bypassing package lifecycle shells."""
    if any(hook in scripts for hook in ("pretest", "posttest")):
        return None
    if "packageManager" in package:
        declared_manager = package["packageManager"]
        if not isinstance(declared_manager, str):
            return None
        manager = declared_manager.split("@", 1)[0]
    if manager not in {"npm", "yarn", "pnpm"}:
        return None
    script = scripts.get("test")
    if not isinstance(script, str) or any(char in script for char in "\r\n\x00"):
        return None
    argv = _package_script_argv(script)
    if not _is_direct_node_test(argv, paths):
        return None
    return shlex.join(argv)


_MAX_COMPILE_EXCLUDES = 32


def _compileall_files(directory: Path, repo: Path) -> set[str]:
    """Files ``compileall`` would compile under a directory (same recursion rules)."""
    found: set[str] = set()
    for entry in os.scandir(directory):
        if entry.is_dir():
            if not entry.is_symlink() and entry.name != "__pycache__":
                found |= _compileall_files(Path(entry.path), repo)
        elif entry.name.endswith(".py"):
            found.add(Path(entry.path).relative_to(repo).as_posix())
    return found


def _compile_operand(path: str) -> str:
    # compileall parses leading '-' as an option; retain the same relative file.
    return "./" + path if path.startswith("-") else path


def _compile_group_argv(operands: Sequence[str], excluded: Sequence[str]) -> list[str]:
    if not excluded:
        return list(operands)
    # compileall sees the neutralized directory spelling in each walked path.
    pattern = "^(?:" + "|".join(re.escape(path) for path in excluded) + ")$"
    return ["-x", pattern, *operands]


@dataclass(frozen=True)
class _CompileAllocation:
    operands: tuple[str, ...]
    excluded: tuple[str, ...]
    # Operand lengths plus escaped exclusion lengths and one separator per
    # exclusion. Regex and option overhead is charged once at the outer bound.
    chars: int


def _bounded_compile_allocation(repo: Path, wanted: set[str], head: Sequence[str]) -> list[str] | None:
    """Find a feasible exact allocation when the fast greedy selection overflows.

    Each subtree can use a directory with its exact exclusions, or a disjoint
    union of its child selections. For each (exclusion count, operand count),
    retain only the least character cost and drop dominated combinations. The
    unchanged policy caps both dimensions; no enumeration of file subsets.
    """
    helper = check_argv_module()
    max_count = helper.MAX_ARGV_ITEMS - len(head)
    max_chars = helper.MAX_ARGV_BYTES - sum(map(len, head))
    # "-x", "^(?:", ")$", less the unused final separator.
    regex_overhead = len("-x") + len("^(?:") + len(")$") - 1
    if max_count < 1 or max_chars < 1:
        return None

    def fits(exclusions: int, operands: int, chars: int) -> bool:
        return (exclusions <= _MAX_COMPILE_EXCLUDES
                and operands + (2 if exclusions else 0) <= max_count
                and chars + (regex_overhead if exclusions else 0) <= max_chars)

    def retain(states: dict[tuple[int, int], _CompileAllocation], plan: _CompileAllocation) -> None:
        key = (len(plan.excluded), len(plan.operands))
        previous = states.get(key)
        if fits(*key, plan.chars) and (previous is None or plan.chars < previous.chars):
            states[key] = plan

    def prune(states: dict[tuple[int, int], _CompileAllocation]) -> dict[tuple[int, int], _CompileAllocation]:
        # Prefix minima: a plan with no more exclusions, operands, or characters
        # always dominates this plan in any subsequent independent subtree.
        cheapest = [max_chars + 1] * (max_count + 1)
        frontier = {}
        for key, plan in sorted(states.items()):
            count = key[1]
            if cheapest[count] <= plan.chars:
                continue
            frontier[key] = plan
            for index in range(count, max_count + 1):
                if cheapest[index] <= plan.chars:
                    break
                cheapest[index] = plan.chars
        return frontier

    def combine(left: dict[tuple[int, int], _CompileAllocation],
                right: dict[tuple[int, int], _CompileAllocation]) -> dict[tuple[int, int], _CompileAllocation]:
        merged: dict[tuple[int, int], _CompileAllocation] = {}
        for (left_e, left_n), first in left.items():
            for (right_e, right_n), second in right.items():
                key = (left_e + right_e, left_n + right_n)
                chars = first.chars + second.chars
                previous = merged.get(key)
                if fits(*key, chars) and (previous is None or chars < previous.chars):
                    merged[key] = _CompileAllocation(first.operands + second.operands,
                                                     first.excluded + second.excluded, chars)
        return prune(merged)

    empty = {(0, 0): _CompileAllocation((), (), 0)}

    def split(paths: set[str], parent: str) -> dict[str, set[str]]:
        children: dict[str, set[str]] = {}
        prefix = parent + "/" if parent else ""
        for path in paths:
            child = prefix + path[len(prefix):].split("/", 1)[0]
            children.setdefault(child, set()).add(path)
        return children

    def visit(relative: str, desired: set[str], actual: set[str]) -> dict[tuple[int, int], _CompileAllocation]:
        states: dict[tuple[int, int], _CompileAllocation] = {}
        operand = _compile_operand(relative)
        if relative in desired:
            # A literal file is a complete leaf in the admitted desired set.
            if desired == {relative}:
                retain(states, _CompileAllocation((operand,), (), len(operand)))
            return states
        extras = actual - desired
        if desired <= actual and len(extras) <= _MAX_COMPILE_EXCLUDES:
            excluded = tuple(sorted(_compile_operand(path) for path in extras))
            chars = len(operand) + sum(len(re.escape(path)) + 1 for path in excluded)
            retain(states, _CompileAllocation((operand,), excluded, chars))
            if not excluded:
                # A clean directory has the shortest possible operand, with no
                # exclusion overhead. No split below it can improve any bound.
                return states
        split_states = empty
        actual_children = split(actual, relative)
        for child, paths in sorted(split(desired, relative).items()):
            split_states = combine(split_states, visit(child, paths, actual_children.get(child, set())))
            if not split_states:
                break
        for plan in split_states.values():
            retain(states, plan)
        return prune(states)

    states = empty
    for child, paths in sorted(split(wanted, "").items()):
        path = repo / child
        actual = (_compileall_files(path, repo)
                  if path.is_dir() and not path.is_symlink() and child != "__pycache__" else set())
        states = combine(states, visit(child, paths, actual))
        if not states:
            return None
    if not states:
        return None
    best = min(states.values(), key=lambda p: (len(p.operands) + (2 if p.excluded else 0),
                                              p.chars + (regex_overhead if p.excluded else 0),
                                              len(p.excluded), p.operands, p.excluded))
    argv = _compile_group_argv(best.operands, best.excluded)
    return argv if helper.fits([*head, *argv]) else None


def _bounded_compile_targets(
    repo: Path, sources: list[str], *,
    head: Sequence[str] = ("python", "-m", "compileall", "-q"),
) -> list[str]:
    """Keep the explicit file list when it fits; else the fewest exact directories plus files.

    A directory is passed only when compileall would compile exactly the files already in
    ``sources`` beneath it, so the verdict is unchanged. Otherwise fail closed.
    """
    helper = check_argv_module()
    head = list(head)
    operands = [_compile_operand(path) for path in sources]
    if helper.fits(head + operands):
        return operands
    wanted = set(sources)
    chosen: list[str] = []
    excluded: list[str] = []  # files under a chosen directory that compileall must skip (-x)

    def cover(directory: Path) -> None:
        relative = directory.relative_to(repo).as_posix()
        under = {path for path in wanted if path.startswith(relative + "/")}
        if not under:
            return
        files = _compileall_files(directory, repo)
        extras = files - under
        if under <= files and len(extras) + len(excluded) <= _MAX_COMPILE_EXCLUDES:
            chosen.append(relative)
            excluded.extend(sorted(extras))
            return
        for entry in sorted(os.scandir(directory), key=lambda item: item.name):
            if entry.is_dir() and not entry.is_symlink() and entry.name != "__pycache__":
                cover(Path(entry.path))
            elif Path(entry.path).relative_to(repo).as_posix() in wanted:
                chosen.append(Path(entry.path).relative_to(repo).as_posix())

    for entry in sorted(os.scandir(repo), key=lambda item: item.name):
        rel = entry.name
        if entry.is_dir() and not entry.is_symlink() and rel != "__pycache__":
            cover(Path(entry.path))
        elif rel in wanted:
            chosen.append(rel)
    covered: set[str] = set()
    for item in chosen:
        covered |= _compileall_files(repo / item, repo) if (repo / item).is_dir() else {item}
    covered -= set(excluded)
    chosen.extend(sorted(wanted - covered))  # anything compileall's walk would miss stays explicit
    chosen = [_compile_operand(path) for path in chosen]
    chosen = _compile_group_argv(chosen, [_compile_operand(path) for path in excluded])
    if helper.fits(head + chosen):
        return chosen
    alternative = _bounded_compile_allocation(repo, wanted, head)
    if alternative is None:
        raise helper.unbounded_error(head + chosen)
    return alternative


def _compile_exclusions(pattern: str) -> set[str] | None:
    """Decode only the exact literal alternatives emitted by the compile grouper."""
    if not pattern.startswith("^(?:") or not pattern.endswith(")$"):
        return None
    paths: list[str] = []
    part: list[str] = []
    escaped = False
    for char in pattern[4:-2]:
        if escaped:
            part.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            paths.append("".join(part))
            part.clear()
        else:
            part.append(char)
    paths.append("".join(part))
    if (escaped or not all(paths) or len(paths) > _MAX_COMPILE_EXCLUDES
            or len(set(paths)) != len(paths)
            or pattern != "^(?:" + "|".join(re.escape(path) for path in paths) + ")$"):
        return None
    for path in paths:
        relative = path[2:] if path.startswith("./-") else path
        if (not relative.endswith(".py") or "\x00" in relative
                or path != _compile_operand(relative)
                or any(part in {"", ".", ".."} for part in relative.split("/"))):
            return None
    return set(paths)


def _grouped_snapshot_coverage(root: Path, targets: list[str]) -> set[str] | None:
    """Evaluate generated literal operands on the captured tree, never arbitrary regexes."""
    excluded: set[str] = set()
    if targets[:1] == ["-x"]:
        if len(targets) < 3 or (parsed := _compile_exclusions(targets[1])) is None:
            return None
        excluded = parsed
        targets = targets[2:]
    covered: set[str] = set()
    directories: list[str] = []
    for operand in targets:
        relative = operand[2:] if operand.startswith("./-") else operand
        if operand != _compile_operand(relative) or not frame_source_path_allowed(relative):
            return None
        target = root / relative
        if target.resolve() != target:
            return None
        if target.is_dir():
            directories.append(operand)
            files = _compileall_files(target, root)
        elif target.is_file() and relative.endswith(".py"):
            files = {relative}
        else:
            return None
        selected = {path for path in files if _compile_operand(path) not in excluded}
        if covered & selected:
            return None
        covered |= selected
    if any(not any(path.startswith(directory + "/") for directory in directories) for path in excluded):
        return None
    return covered


def _prove_grouped_compile_selection(targets: list[str], original: list[str],
                                     baseline_root: Path | None) -> bool:
    """Prove exact automatic selection from the immutable baseline snapshot."""
    if baseline_root is None:
        return False
    try:
        baseline_root = baseline_root.resolve()
        if not baseline_root.is_dir():
            return False
        sources = sorted(path for path in repository_paths(baseline_root)
                         if path.endswith(".py") and not is_test_file(path))
        if sources != original:
            return False
        try:
            if _bounded_compile_targets(baseline_root, sources) == targets:
                return True
        except check_argv_module().CheckArgvUnbounded:
            pass
        # Discovery may have excluded files intentionally absent from the copy.
        # Prove the previous literal selection on the immutable snapshot instead.
        return _grouped_snapshot_coverage(baseline_root, targets) == set(original)
    except (OSError, ValueError, RuntimeError):
        return False


def _current_compile_paths(root: Path, paths: list[str], current: Mapping[str, str]) -> list[str]:
    """Compile only extant admitted files, including authorized additions and renames."""
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("automatic compile workspace is unavailable")
    sources = []
    for path in paths:
        if "\x00" in path or not frame_source_path_allowed(path):
            raise ValueError("automatic compile target is outside the admitted relative file set")
        target = root / path
        try:
            if target.resolve() != target:
                raise ValueError("automatic compile target is redirected")
            try:
                mode = target.lstat().st_mode
            except (FileNotFoundError, NotADirectoryError):
                mode = None
        except (OSError, RuntimeError) as error:
            raise ValueError("automatic compile target could not be resolved") from error
        if path in current:
            if mode is None or not stat.S_ISREG(mode):
                raise ValueError("automatic compile target differs from the checked candidate file set")
            sources.append(path)
        elif mode is not None and not stat.S_ISDIR(mode):
            raise ValueError("automatic compile target removal is not proven by the checked candidate")
        # A removed file or a file replaced by a directory is no longer a file
        # operand. Only its admitted current Python descendants can be grouped.
    if not sources:
        # Empty compileall operands would invoke its implicit broader selection.
        raise ValueError("automatic Python build has no admitted current product files")
    return sources


def include_new_python(argv: list[str], source: str | None, baseline: Mapping[str, str],
                       current: Mapping[str, str], root: Path, *,
                       baseline_root: Path | None = None) -> list[str]:
    """Rebind proven automatic Python build inputs to the final candidate only."""
    if source != "build" or list(argv[1:4]) != ["-m", "compileall", "-q"]:
        return argv
    original = sorted(p for p in baseline if p.endswith(".py") and not is_test_file(p))
    if not original:
        raise ValueError("automatic Python build original selection is unavailable")
    operands = [_compile_operand(path) for path in original]
    grouped = list(argv[4:]) not in (original, operands)
    if grouped and not _prove_grouped_compile_selection(list(argv[4:]), original, baseline_root):
        raise ValueError("automatic Python build original grouping could not be verified")
    extra = sorted(path for path in current if path not in baseline
                   and path.endswith(".py") and not is_test_file(path))
    sources = _current_compile_paths(root, [*original, *extra], current)
    helper = check_argv_module()
    head = argv[:4]
    if not grouped:
        extended = [*head, *(_compile_operand(path) for path in sources)]
        if helper.fits(extended):
            return argv if extended == argv else extended
    # Both an expanded literal list and a proven initial grouping need a fresh
    # exact coverage check against the actual candidate. Use the real interpreter
    # for every argument-bound decision, including any rebuilt exclusion pattern.
    targets = _bounded_compile_targets(root, sources, head=head)
    extended = [*head, *targets]
    if not helper.fits(extended):
        raise helper.unbounded_error(extended)
    return argv if extended == argv else extended


def discover_check(
    repo: Path, *, pytest_paths: list[str] | None = None
) -> tuple[str | None, str, bool]:
    """Prefer runnable Python tests, then evidenced build and direct Node checks.

    Broader test-resource matching remains separate so fixtures and documentation
    cannot suppress a usable build check. ``pytest_paths`` receives selectors
    resolved from the repository's configured pytest collection settings.
    """
    paths = repository_paths(repo)
    discovered_tests = discover_pytest_paths(paths, repo=repo)
    if pytest_paths is not None:
        pytest_paths.extend(discovered_tests)
    has_tests = bool(discovered_tests)
    if has_tests:
        return None, "tests", True
    if any(name in paths for name in ("pyproject.toml", "setup.cfg", "setup.py")):
        sources = sorted(path for path in paths if path.endswith(".py") and not is_test_file(path))
        if sources:
            sources = _bounded_compile_targets(repo, sources)
            return "python -m compileall -q " + " ".join(shlex.quote(path) for path in sources), "build", False
    node_test_command = None
    if "package.json" in paths:
        try:
            package = json.loads((repo / "package.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as error:
            raise ValueError(f"cannot inspect package.json scripts: {error}") from error
        scripts = package.get("scripts") if isinstance(package, dict) else None
        if isinstance(scripts, dict):
            manager = ("pnpm" if "pnpm-lock.yaml" in paths else
                       "yarn" if "yarn.lock" in paths else
                       "bun" if "bun.lock" in paths or "bun.lockb" in paths else "npm")
            for name in ("typecheck", "build", "lint"):
                if isinstance(scripts.get(name), str) and scripts[name].strip():
                    return f"{manager} run {name}", "build", False
            node_test_command = _direct_node_test_command(package, scripts, manager, paths)
    if "go.mod" in paths:
        return "go build ./...", "build", False
    if "Cargo.toml" in paths:
        return "cargo check", "build", False
    for name in ("Makefile", "makefile", "GNUmakefile"):
        if name in paths:
            try:
                source = (repo / name).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                raise ValueError(f"cannot inspect {name} targets: {error}") from error
            for target in ("check", "build"):
                if re.search(rf"(?m)^{target}\s*:(?![=])", source):
                    return f"make -f {shlex.quote(name)} {target}", "build", False
    if node_test_command:
        return node_test_command, _DISCOVERED_NODE_TEST_SOURCE, True
    return None, "none", False


def parse_command(command: str | None, kind: str = "auto") -> tuple[str, tuple[str, ...]]:
    """Return a fixed runner kind and argv; a shell is never inserted."""
    if kind not in {"auto", "pytest", "generic"}:
        raise ValueError("--runner-kind must be auto, pytest, or generic")
    if command is None:
        return ("pytest" if kind == "auto" else kind), ()
    try:
        argv = tuple(shlex.split(command))
    except ValueError as error:
        raise ValueError(f"--test-cmd could not be parsed: {error}") from error
    if not argv:
        raise ValueError("--test-cmd must contain an executable")
    if any("\x00" in arg for arg in argv):
        raise ValueError("--test-cmd contains a NUL byte")
    if kind == "auto":
        effective = argv
        if PurePosixPath(effective[0]).name.lower() == "env":
            offset = 1
            while offset < len(effective) and re.fullmatch(
                    r"[A-Za-z_][A-Za-z0-9_]*=.*", effective[offset]):
                offset += 1
            if offset < len(effective):
                effective = effective[offset:]
        if (len(effective) >= 3 and PurePosixPath(effective[0]).name.lower()
                in {"uv", "poetry", "pipenv"} and effective[1] == "run"):
            effective = effective[2:]
        executable = PurePosixPath(effective[0]).name.lower()
        python_module = (re.fullmatch(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?", executable)
                         is not None and any(effective[index:index + 2] == ("-m", "pytest")
                                             for index in range(1, len(effective) - 1)))
        kind = ("pytest" if executable in {"pytest", "py.test"} or python_module
                else "generic")
    helper = check_argv_module()
    if kind != "pytest" and not helper.fits(argv):
        raise helper.unbounded_error(argv)
    return kind, argv


def validate_patterns(patterns: list[str]) -> tuple[str, ...]:
    result = []
    for pattern in patterns:
        value = pattern.replace("\\", "/").strip()
        parts = PurePosixPath(value).parts
        if not value or value.startswith("/") or ".." in parts or value.startswith("~"):
            raise ValueError(f"--protected-test-glob must be relative to the repository: {pattern}")
        if value not in result:
            result.append(value)
    return tuple(result)


def protected_paths(paths: list[str] | tuple[str, ...], *, kind: str,
                    extra_patterns: tuple[str, ...] = (),
                    command: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Match original files only; explicit command scripts and test configs stay immutable."""
    patterns = (*(PYTEST_PATTERNS if kind == "pytest" else GENERIC_PATTERNS),
                *extra_patterns)
    protected = set()
    for path in paths:
        name = PurePosixPath(path).name
        if any((fnmatch.fnmatchcase(path, pattern) if "/" in pattern
                else fnmatch.fnmatchcase(name, pattern)) for pattern in patterns):
            protected.add(path)
    if kind == "generic":
        protected.update(set(paths).intersection(_command_check_paths(command)))
    return tuple(sorted(protected))


def _command_check_paths(command: tuple[str, ...]) -> tuple[str, ...]:
    """The plain ``sh FILE`` or ``./FILE`` script, locked in every mode.

    ``check_scripts`` follows the other command forms for ``--protect-tests all`` and ``task``.
    """
    if not command:
        return ()
    executable = command[0].removeprefix("./")
    if len(command) > 1 and PurePosixPath(executable).name in {"sh", "bash"}:
        return executable, command[1].removeprefix("./")
    return (executable,)


def pytest_plugin_modules(repo: Path, paths: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Read literal pytest_plugins declarations from existing collection sources."""
    plugins: set[str] = set()
    for relative in paths:
        if not relative.endswith(".py"):
            continue
        try:
            module = ast.parse((repo / relative).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, SyntaxError):
            continue
        for statement in module.body:
            value = None
            if isinstance(statement, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "pytest_plugins"
                    for target in statement.targets):
                value = statement.value
            elif (isinstance(statement, ast.AnnAssign)
                  and isinstance(statement.target, ast.Name)
                  and statement.target.id == "pytest_plugins"):
                value = statement.value
            if value is None:
                continue
            try:
                declared = ast.literal_eval(value)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                # A declaration such as BASE + ["pkg.plugin"] is still a
                # collection-time load. Keep its literal names and fail closed
                # for names that cannot be resolved without executing code.
                plugins.add("*")
                declared = tuple(node.value for node in ast.walk(value)
                                 if isinstance(node, ast.Constant)
                                 and isinstance(node.value, str))
            if isinstance(declared, str):
                declared = (declared,)
            if isinstance(declared, (tuple, list)):
                plugins.update(item for item in declared if isinstance(item, str))
    return tuple(sorted(plugins))


def _pytest_sections(source: str) -> tuple[str, ...]:
    """Keep section text, so edits outside pytest configuration remain writable."""
    sections: list[str] = []
    active = False
    for line in source.splitlines(keepends=True):
        heading = re.match(r"^\s*\[([^]]+)\]\s*(?:[#;].*)?$", line)
        if heading:
            name = heading.group(1).strip().lower()
            active = (name == "pytest" or name == "tool:pytest"
                      or name.startswith("tool.pytest"))
            if active:
                sections.append("")
        if active:
            sections[-1] += line
    return tuple(sections)


def collection_change_reason(
    path: str, *, kind: str, protect_tests: str = "all",
    protected_tests: tuple[str, ...] | list[str] = (),
    test_files: tuple[str, ...] | list[str] = (),
    test_roots: tuple[str, ...] | list[str] = (),
    pytest_plugins: tuple[str, ...] | list[str] = (),
    created: bool, before: str | None = None, after: str | None = None,
) -> str | None:
    """Explain a write that can alter guarded pytest collection or startup."""
    if kind != "pytest" or protect_tests not in {"task", "all"}:
        return None
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts:
        return None  # The workspace path validator owns containment.
    name = pure.name
    roots = {PurePosixPath(root) for root in ("tests", "test", *test_roots)}
    roots.update(PurePosixPath(test).parent for test in (*protected_tests, *test_files))
    roots = {root for root in roots if str(root) not in {"", "."}}
    within_root = any(pure.parent == root or root in pure.parents for root in roots)
    test_initializer = name == "__init__.py" and any(
        pure.parent == root or pure.parent in root.parents or root in pure.parents
        for root in roots)
    startup_hook = name in {"sitecustomize.py", "usercustomize.py"} or name.endswith(".pth")
    module = path.removesuffix(".py").replace("/", ".")
    package = module.removesuffix(".__init__")
    plugin_module = ((name.startswith("pytest_") and name.endswith(".py"))
                     or (name.endswith(".py") and "*" in pytest_plugins)
                     or module in pytest_plugins
                     or (name == "__init__.py" and package in pytest_plugins))
    if created:
        if name == "conftest.py" or test_initializer or startup_hook or plugin_module:
            return f"protected test tree: new {name} would run at test collection"
        if name in {"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"} and (
                pure.parent == PurePosixPath(".") or within_root):
            return f"protected test tree: new {name} would run at test collection"
        return None
    if name == "conftest.py" or test_initializer or startup_hook or plugin_module:
        return f"protected test tree: {name} can change test collection"
    if (name in {"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"}
            and (pure.parent == PurePosixPath(".") or within_root)
            and before is not None and after is not None):
        if name == "pytest.ini" and before != after:
            return f"protected test tree: {name} changes test collection"
        if _pytest_sections(before) != _pytest_sections(after):
            return f"protected test tree: {name} changes test collection"
    return None
