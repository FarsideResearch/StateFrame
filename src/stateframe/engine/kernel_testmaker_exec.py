"""Run a generated pytest module on two disposable copies of the current tree."""

from __future__ import annotations

import ast
import io
import json
import os
import re
import shutil
import tempfile
import tokenize
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from xml.etree.ElementTree import Element

if __package__:
    from .kernel_red_group import failure_line, frame_group
    from .kernel_testmaker_domain import DomainErrors, DomainInput, FailureSite
else:
    from kernel_red_group import failure_line, frame_group
    from kernel_testmaker_domain import DomainErrors, DomainInput, FailureSite

Verdict = Literal["RED", "GREEN", "UNKNOWN"]
AssertionFailure = tuple[FailureSite | None, str, bool]
_FILENAME = re.compile(r"test_[A-Za-z0-9_]+\.py")
_OBLIGATION = re.compile(r"test_o([1-3])_")
_GENERATED_DIR = Path("tests/stateframe_generated")
_PROBE_MODULE = "_stateframe_testmaker_pytest_probe"
_COPY_IGNORE = shutil.ignore_patterns(
    ".git", ".test-tmp", ".pytest_cache", "__pycache__"
)
_EXCEPTION = r"(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)"
_TYPED_MESSAGE = re.compile(rf"^(?:E\s+)?{_EXCEPTION}(?::|$)")
_TRACEBACK_FOOTER = re.compile(rf"^.+:\d+: {_EXCEPTION}$", re.MULTILINE)
_QUOTED = r"['\"]([^'\"\r\n]+)['\"]"
_MISSING_MODULE = rf"No module named {_QUOTED}"
_INTERFACE_PATTERNS = {
    "ModuleNotFoundError": re.compile(_MISSING_MODULE),
    "ImportError": re.compile(rf"cannot import name {_QUOTED}|{_MISSING_MODULE}"),
    "AttributeError": re.compile(rf".*?\bhas no attribute {_QUOTED}"),
    "NameError": re.compile(
        rf"name {_QUOTED} is not defined\b|cannot access free variable {_QUOTED}"
    ),
    "TypeError": re.compile(
        rf"\S+\(\) got an unexpected keyword(?: argument)? {_QUOTED}"
    ),
}
INTERFACE_EXCEPTIONS = frozenset(_INTERFACE_PATTERNS)


@dataclass(frozen=True)
class TestOutcome:
    """Evidence for a function, grouped across its pytest parameter cases."""

    name: str
    obligation: int | None
    verdict: Verdict
    exc_type: str = ""
    iface_name: str = ""
    first_failure: str = ""
    single_node: bool = True
    domain_inputs: tuple[DomainInput, ...] = field(
        default=(), repr=False, compare=False
    )
    red_line: str = field(default="", compare=False)
    red_group: str = field(default="", compare=False)
    assertion_failures: tuple[AssertionFailure, ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class ExecResult:
    """Module verdict and individually attributed function verdicts."""

    verdict: Verdict
    tests: list[TestOutcome]
    # A finished pair can still be UNKNOWN due to a skip or inconsistent result.
    _complete: bool | None = field(default=None, repr=False, compare=False)

    @property
    def complete(self) -> bool:
        return self.verdict != "UNKNOWN" if self._complete is None else self._complete


@dataclass(frozen=True)
class _Case:
    parameterized_name: str
    status: Literal["passed", "failure", "error", "skipped"]
    exc_type: str = ""
    iface_name: str = ""
    message: str = field(default="", compare=False)
    site: FailureSite | None = field(default=None, compare=False)
    red_line: str = field(default="", compare=False)
    red_group: str = field(default="", compare=False)


@dataclass(frozen=True)
class _Run:
    cases: dict[str, list[_Case]] = field(default_factory=dict)
    reason: str = ""


def _test_definitions(nodes: list[ast.stmt], prefix: str = "") -> set[str]:
    names: set[str] = set()
    for node in nodes:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.name.startswith("test"):
            decorators = (
                item.func if isinstance(item, ast.Call) else item
                for item in node.decorator_list
            )
            if not any(
                getattr(item, "attr", getattr(item, "id", "")) == "fixture"
                for item in decorators
            ):
                names.add(prefix + node.name)
        elif isinstance(node, ast.ClassDef) and (
            node.name.startswith("Test")
            or any(
                getattr(base, "attr", getattr(base, "id", "")).endswith("TestCase")
                for base in node.bases
            )
        ):
            names.update(_test_definitions(node.body, f"{prefix}{node.name}::"))
    return names


def _test_names(code: str) -> set[str]:
    try:
        return _test_definitions(ast.parse(code).body)
    except (SyntaxError, ValueError, RecursionError):
        # Even malformed source may name functions to record as UNKNOWN.
        names: set[str] = set()
        previous = ""
        try:
            for token in tokenize.generate_tokens(io.StringIO(code).readline):
                if (
                    previous == "def"
                    and token.type == tokenize.NAME
                    and token.string.startswith("test")
                ):
                    names.add(token.string)
                previous = token.string
        except (SyntaxError, tokenize.TokenError):
            pass
        return names


def _case(name: str, issue: Element | None) -> _Case:
    if issue is None:
        return _Case(name, "passed")
    if issue.tag == "skipped":
        return _Case(name, "skipped")
    status = "failure" if issue.tag == "failure" else "error"
    message = issue.get("message", "").strip()
    if message.startswith("[XPASS(strict)]"):
        return _Case(name, "error", message=message[:400])
    detail = issue.text or ""
    typed = re.fullmatch(_EXCEPTION, issue.get("type", ""))
    footers = _TRACEBACK_FOOTER.findall(detail)
    lines = (message, *reversed(detail.splitlines()))
    headings = [
        (match, line)
        for line in lines
        if (match := _TYPED_MESSAGE.match(line.lstrip()))
    ]
    exc_type = typed[1] if typed else footers[-1] if footers else ""
    if not exc_type:
        exc_type = next((match[1] for match, _ in headings), "")
    if not exc_type and message.startswith("assert "):
        exc_type = "AssertionError"
    description = next(
        (
            line.lstrip()[match.end() :].lstrip()
            for match, line in headings
            if match[1] == exc_type and line.lstrip()[match.end() :].strip()
        ),
        message,
    )
    pattern = _INTERFACE_PATTERNS.get(exc_type)
    missing = pattern.match(description) if pattern else None
    iface_name = (
        next((value for value in missing.groups() if value), "") if missing else ""
    )
    return _Case(
        name, status, exc_type, iface_name, (description or detail.strip())[:400]
    )


def _reports(
    root: Path,
    report: str,
    module: str,
    names: set[str],
    exit_code: int | None,
    *,
    fallback_site: Callable[[Element, str], FailureSite | None] | None = None,
) -> _Run:
    if __package__:
        from .kernel_blind_witness import _witness_junit_cases
    else:
        from kernel_blind_witness import _witness_junit_cases

    records, report_error = _witness_junit_cases(root, report)
    cases: dict[str, list[_Case]] = {}
    reason = report_error or ""
    for record in records:
        raw_name = record.get("name", "")
        base = raw_name.split("[", 1)[0]
        classes = record.get("classname", "").split(".")
        name = ""
        if module in classes:
            module_end = len(classes) - classes[::-1].index(module)
            name = "::".join([*classes[module_end:], base])
        issues = [
            child for child in record if child.tag in {"failure", "error", "skipped"}
        ]
        if name in names:
            properties = record.findall(
                "./properties/property[@name='stateframe_testmaker_failure']"
            )
            site = None
            group = ""
            if len(properties) == 1:
                try:
                    evidence = json.loads(properties[0].get("value", ""))
                    if isinstance(evidence, dict):
                        site = FailureSite.from_report(evidence)
                        location = evidence.get("failure_location")
                        if isinstance(location, str):
                            group = frame_group(location)
                except (ValueError, RecursionError):
                    pass
            for issue in issues or [None]:
                case = _case(raw_name, issue)
                case_site = None
                if issue is not None and case.status == "failure":
                    case_site = site
                    if case_site is None and fallback_site is not None:
                        case_site = fallback_site(issue, case.exc_type)
                cases.setdefault(name, []).append(
                    _Case(
                        case.parameterized_name,
                        case.status,
                        case.exc_type,
                        case.iface_name,
                        case.message,
                        case_site,
                        failure_line(issue.text or case.message)[:120] if issue is not None else "",
                        group,
                    )
                )
        else:
            reason = (
                reason
                or (_case(raw_name, issues[0]).message if issues else "")
                or "unexpected pytest case"
            )
    failed = any(
        case.status in {"failure", "error"}
        for group in cases.values()
        for case in group
    )
    if exit_code is not None and exit_code != int(failed):
        reason = reason or f"pytest exited with status {exit_code}"
    if not cases:
        reason = reason or "no generated tests were collected"
    return _Run(cases, reason)


def _scratch_parent(workspace: Path) -> Path:
    for candidate in (
        os.environ.get("TMPDIR"),
        os.environ.get("STATEFRAME_HOME"),
        tempfile.gettempdir(),
    ):
        if not candidate:
            continue
        try:
            parent = Path(candidate).resolve()
            if not parent.is_relative_to(workspace):
                parent.mkdir(parents=True, exist_ok=True)
                return parent
        except OSError:
            continue
    raise ValueError("no scratch directory outside the workspace")


@contextmanager
def _scratch_directory(parent: Path, prefix: str) -> Iterator[Path]:
    """Keep cleanup on the caller's thread even when a daemon is abandoned."""
    path = Path(tempfile.mkdtemp(dir=parent, prefix=prefix))
    try:
        yield path
    finally:
        shutil.rmtree(path)


def _stage_module(root: Path, filename: str, code: str) -> Path:
    target = root / _GENERATED_DIR / filename
    if target.parent.parent.is_symlink() or target.parent.is_symlink():
        raise ValueError(
            "generated tests require real directories inside the workspace"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    marker = target.parent / "__init__.py"
    if (
        (target.parent.parent / marker.name).is_file()
        and not marker.exists()
        and not marker.is_symlink()
    ):
        marker.touch(exist_ok=False)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(code)
    return target.relative_to(root)


def _attempt(
    workspace: Path,
    run_dir: Path,
    filename: str,
    code: str,
    names: set[str],
    python: str,
    timeout: int,
) -> _Run:
    if __package__:
        from .kernel_execution_policy import check_cpu_backstop_seconds, run_sandboxed
    else:
        from kernel_execution_policy import check_cpu_backstop_seconds, run_sandboxed

    try:
        with _scratch_directory(run_dir, "attempt-") as attempt:
            root = attempt / "workspace"
            shutil.copytree(workspace, root, symlinks=True, ignore=_COPY_IGNORE)
            target = _stage_module(root, filename, code)
            probe_args = []
            try:
                probe = Path(__file__).with_name("kernel_testmaker_pytest_probe.py")
                with (root / f"{_PROBE_MODULE}.py").open("xb") as stream:
                    stream.write(probe.read_bytes())
                probe_args = ["-p", _PROBE_MODULE]
            except OSError:
                # Missing evidence leaves domain classification unknown.
                pass
            # StateFrame tapes check arguments for replay. The copy is private, so
            # the report and basetemp can use the same relative paths on every run.
            artifacts = Path(".test-tmp/testmaker")
            (root / artifacts).mkdir(parents=True)
            report = (artifacts / "junit.xml").as_posix()
            basetemp = (artifacts / "tmp").as_posix()
            interpreter = Path(python)
            if interpreter.is_relative_to(workspace):
                python = f"./{interpreter.relative_to(workspace).as_posix()}"
            result = run_sandboxed(
                [
                    python,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    *probe_args,
                    target.as_posix(),
                    f"--junitxml={report}",
                    f"--basetemp={basetemp}",
                ],
                root,
                timeout=timeout,
                generic_check=True,
                output_limit=16 * 1024,
                cpu_seconds=check_cpu_backstop_seconds(),
            )
            if result.timed_out:
                return _Run(reason=f"pytest timed out after {timeout} seconds")
            if (
                result.execution_stop is not None
                or result.memory_limit_killed
                or result.cleanup_finding
            ):
                return _Run(reason="sandboxed pytest did not complete")
            return _reports(
                root, report, target.stem, names, result.completed.returncode
            )
    except (OSError, RuntimeError, ValueError) as error:
        return _Run(reason=f"generated test execution failed ({type(error).__name__})")


def _summarize(
    names: set[str], first: _Run, second: _Run, domain: DomainErrors | None = None
) -> ExecResult:
    complete = not (first.reason or second.reason)
    stable = complete and {
        name: Counter(cases) for name, cases in first.cases.items()
    } == {name: Counter(cases) for name, cases in second.cases.items()}
    tests = []
    for name in sorted(names):
        cases = first.cases.get(name, [])
        failure = next((case for case in cases if case.status == "failure"), None)
        detail = failure or next(
            (
                case
                for run in (first, second)
                for case in run.cases.get(name, [])
                if case.status in {"failure", "error"}
            ),
            _Case(name, "passed"),
        )
        verdict: Verdict = "UNKNOWN"
        if complete and cases and Counter(cases) == Counter(second.cases.get(name, [])):
            if failure:
                verdict = "RED"
            elif all(case.status == "passed" for case in cases):
                verdict = "GREEN"
        match = _OBLIGATION.match(name.rsplit("::", 1)[-1])
        domain_inputs = ()
        if verdict == "RED" and domain is not None:
            with suppress(RecursionError):
                domain_inputs = tuple(
                    domain.evidence(name, case.site, case.exc_type)
                    if case.site is not None
                    else DomainInput("UNKNOWN")
                    for run in (first, second)
                    for case in run.cases.get(name, ())
                    if case.status in {"failure", "error"}
                )
        tests.append(
            TestOutcome(
                name,
                int(match[1]) if match else None,
                verdict,
                detail.exc_type,
                detail.iface_name,
                detail.message or first.reason or second.reason,
                single_node=len({case.parameterized_name for case in cases}) == 1,
                domain_inputs=domain_inputs,
                red_line=detail.red_line,
                red_group=detail.red_group if all(
                    case.red_group == detail.red_group
                    for run in (first, second) for case in run.cases.get(name, ())
                    if case.status == "failure"
                ) else "",
                assertion_failures=tuple(dict.fromkeys(
                    (case.site, case.exc_type, bool(case.red_group))
                    for run in (first, second) for case in run.cases.get(name, ())
                    if case.status == "failure"
                )) if verdict == "RED" else (),
            )
        )
    verdict = "UNKNOWN"
    if stable and any(test.verdict == "RED" for test in tests):
        verdict = "RED"
    elif stable and tests and all(test.verdict == "GREEN" for test in tests):
        verdict = "GREEN"
    return ExecResult(verdict, tests, complete)


def execute(
    workspace: Path, filename: str, code: str, *, python: str, timeout: int = 120,
    scratch_parent: Path | None = None,
) -> ExecResult:
    """Execute a generated module twice and retain only reproducible function verdicts."""
    names = _test_names(code)
    domain = None
    first = second = _Run(reason="invalid generated test filename")
    if _FILENAME.fullmatch(filename):
        try:
            workspace = workspace.resolve(strict=True)
            parent = _scratch_parent(workspace) if scratch_parent is None else scratch_parent.resolve()
            if parent.is_relative_to(workspace):
                raise ValueError("no scratch directory outside the workspace")
            with _scratch_directory(parent, "stateframe-testmaker-") as run:
                first = _attempt(
                    workspace, run, filename, code, names, python, timeout
                )
                second = _attempt(
                    workspace, run, filename, code, names, python, timeout
                )
                if not first.reason and not second.reason:
                    with suppress(SyntaxError, ValueError, RecursionError):
                        domain = DomainErrors(workspace, code)
        except (OSError, RuntimeError, ValueError) as error:
            first = second = _Run(
                reason=f"generated test scratch unavailable ({type(error).__name__})"
            )
    return _summarize(names, first, second, domain)
