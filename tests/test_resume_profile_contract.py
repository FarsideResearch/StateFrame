"""Resume always continues under the profile the run recorded; it takes no --profile flag."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from stateframe import __version__
from stateframe.cli import main

TESTS = Path(__file__).resolve().parent

# Files whose fixes are pending in unlanded commits. Each entry expires: the scan fails once the
# file stops passing --profile to resume (remove the entry) and once the package passes ALLOWLIST_UNTIL.
PENDING_OWNER_FIX: dict[str, str] = {}
ALLOWLIST_UNTIL = (0, 12, 10)


def _strings(node: ast.AST) -> set[str]:
    return {item.value for item in getattr(node, "elts", ())
            if isinstance(item, ast.Constant) and isinstance(item.value, str)}


def _sequence_bindings(scope: ast.AST) -> dict[str, set[str]]:
    """Names bound to list/tuple literals in a scope, with the strings each holds."""
    bindings: dict[str, set[str]] = {}
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bindings.setdefault(target.id, set()).update(_strings(node.value))
    return bindings


def _expanded(node: ast.List | ast.Tuple, bindings: dict[str, set[str]]) -> set[str]:
    values = _strings(node)
    for item in node.elts:
        if isinstance(item, ast.Starred) and isinstance(item.value, ast.Name):
            values |= bindings.get(item.value.id, set())
    return values


def _profile_builders(tree: ast.AST) -> set[str]:
    """Functions that splat their own *args into a command list that also carries --profile."""
    builders = set()
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or function.args.vararg is None:
            continue
        splat = function.args.vararg.arg
        for node in ast.walk(function):
            if (isinstance(node, (ast.List, ast.Tuple)) and "--profile" in _strings(node)
                    and any(isinstance(item, ast.Starred) and isinstance(item.value, ast.Name)
                            and item.value.id == splat for item in node.elts)):
                builders.add(function.name)
    return builders


def resume_profile_sites(source: str) -> list[int]:
    """Line numbers where a test builds a resume command that also passes --profile."""
    tree = ast.parse(source)
    scopes = [tree, *(node for node in ast.walk(tree)
                      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))]
    module_bindings = _sequence_bindings(tree)
    sites = set()
    for scope in scopes:
        bindings = {**module_bindings, **_sequence_bindings(scope)}
        for node in ast.walk(scope):
            if (isinstance(node, (ast.List, ast.Tuple)) and "resume" in _strings(node)
                    and "--profile" in _expanded(node, bindings)):
                sites.add(node.lineno)
    builders = _profile_builders(tree)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in builders
                and any(isinstance(arg, ast.Constant) and arg.value == "resume" for arg in node.args)):
            sites.add(node.lineno)
    return sorted(sites)


def test_resume_rejects_profile_flag(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["resume", "missing-run", "--profile", "r2hc3"])
    assert raised.value.code == 2
    assert "unrecognized arguments: --profile r2hc3" in capsys.readouterr().err


@pytest.mark.parametrize("source", [
    'cmd = ["stateframe", "resume", run, "--profile", "r2hc3"]',
    'options = ["--profile", "r2hc3"]\ncmd = [*cli, "resume", run, *options]',
    ('def f(endpoint):\n    def command(*args):\n        return [py, *args, "--profile", "r2hc3"]\n'
    '    command("resume", run)'),
])
def test_scan_finds_resume_with_profile(source):
    assert resume_profile_sites(source)


@pytest.mark.parametrize("source", [
    'cmd = ["stateframe", "run", "--profile", "r2hc3"]\nagain = ["stateframe", "resume", run]',
    'options = ["--endpoint", url]\ncmd = [*cli, "resume", run, *options]',
])
def test_scan_ignores_resume_without_profile(source):
    assert resume_profile_sites(source) == []


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.match(r"\d+(?:\.\d+)*", text).group(0).split("."))


def allowlist_problems(sites_by_file: dict[str, list[int]], version: str,
                       allowlist: dict[str, str] | None = None) -> list[str]:
    """Reasons the pending-fix allowlist must change; empty while every entry is still needed."""
    allowlist = PENDING_OWNER_FIX if allowlist is None else allowlist
    problems = []
    if allowlist and _version(version) > ALLOWLIST_UNTIL:
        problems.append(f"allowlist expired at {'.'.join(map(str, ALLOWLIST_UNTIL))} "
                        f"(package {version}); land the pending fixes and empty it")
    for name, fix in sorted(allowlist.items()):
        if not sites_by_file.get(name):
            problems.append(f"{name} ({fix}): stale allowlist entry, remove it")
    return problems


# A sample entry keeps the allowlist mechanism tested while the real allowlist is empty.
SAMPLE_ALLOWLIST = {"test_sample.py": "fix sample"}


def test_allowlist_fails_on_stale_entry():
    still = {name: [1] for name in SAMPLE_ALLOWLIST}
    assert allowlist_problems(still, "0.12.9", SAMPLE_ALLOWLIST) == []
    name = next(iter(SAMPLE_ALLOWLIST))
    problems = allowlist_problems({**still, name: []}, "0.12.9", SAMPLE_ALLOWLIST)
    assert problems == [f"{name} ({SAMPLE_ALLOWLIST[name]}): stale allowlist entry, remove it"]


@pytest.mark.parametrize(("version", "expired"), [("0.12.10", False), ("0.12.11", True), ("0.13.0", True)])
def test_allowlist_fails_after_expiry_version(version, expired):
    still = {name: [1] for name in SAMPLE_ALLOWLIST}
    assert any("allowlist expired" in problem
               for problem in allowlist_problems(still, version, SAMPLE_ALLOWLIST)) is expired


def test_no_test_launches_resume_with_profile():
    # A resume command with --profile fails at argument parsing, so a fixture that passes it
    # tests nothing past the parser. The run's spec.json already pins the profile.
    offenders, pending = {}, {}
    for path in TESTS.rglob("*.py"):
        if path.name == Path(__file__).name:
            continue
        sites = resume_profile_sites(path.read_text(encoding="utf-8"))
        if path.name in PENDING_OWNER_FIX:
            pending[path.name] = sites
        elif sites:
            offenders[str(path.relative_to(TESTS))] = sites
    assert offenders == {}
    assert allowlist_problems(pending, __version__) == []
