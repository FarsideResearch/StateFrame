"""Host-side evidence for the default-mode contested-original apply exception."""
from __future__ import annotations

import ast
import shlex
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path

from .engine.kernel_original_tests import pinned_sources
from .test_runners import bound_command_text, check_argv_module, original_test_paths


class GuardFailed(ValueError):
    def __init__(self, guard: str, detail: str):
        super().__init__(f"not applied: {detail} ({guard})")


def _outcomes(check: Mapping[str, object], guard: str, label: str) -> dict[str, str]:
    report = check.get("required_test_report")
    if (check.get("execution_complete") is False or check.get("protected_test_tampered")
            or not isinstance(report, dict) or report.get("complete") is not True):
        raise GuardFailed(guard, f"{label} has no complete pytest evidence")
    return report["outcomes"]


def _path(node: str) -> str:
    return node.partition("::")[0]


def _failures(outcomes: Mapping[str, str]) -> set[str]:
    return {node for node, verdict in outcomes.items() if verdict == "failed"}


def _modules(root: Path, files: Mapping[str, str], checks: tuple[str, ...]) -> set[str]:
    return {path for path in original_test_paths(root, files, checks=checks)
            if path.endswith(".py") and Path(path).name not in {"conftest.py", "__init__.py"}}


def review(*, parent: Path, candidate: Path, original_hashes: Mapping[str, str],
           candidate_hashes: dict[str, str], edited: set[str], before: dict, after: dict,
           checks: tuple[str, ...], python: str, command: str, test_env: dict[str, str],
           run_check: Callable[..., dict[str, object]]) -> list[str]:
    """Require complete observations from the declared command and unfiltered test files."""
    pinned_declared = _outcomes(after, "G1", "pinned command")
    declared_failures = _failures(pinned_declared)
    if not declared_failures:
        raise GuardFailed("G1", "pinned command has no attributable test failures")

    original_modules = _modules(parent, original_hashes, checks)
    candidate_modules = _modules(candidate, candidate_hashes, checks)
    original_modules.update(candidate_modules & original_hashes.keys())
    new_modules = candidate_modules - original_hashes.keys()

    def check_unrelated(failures: set[str]) -> None:
        unrelated = sorted(node for node in failures if _path(node) not in edited | new_modules)
        if unrelated:
            raise GuardFailed("G1", f"unrelated pinned check failed: {unrelated[0]}")
        new_failures = sorted(node for node in failures if _path(node) in new_modules)
        if new_failures:
            raise GuardFailed("G4", f"new test failed: {new_failures[0]}")

    helper = check_argv_module()
    try:
        bounded_command = bound_command_text(command, candidate)  # a declared command that cannot be bounded fails closed here
    except helper.CheckArgvUnbounded as error:
        raise GuardFailed("G4", str(error)) from error
    check_unrelated(declared_failures)
    baseline_declared = _outcomes(before, "G4", "baseline command")
    if before.get("passed") is not True or not baseline_declared:
        raise GuardFailed("G4", "baseline command did not pass")

    # Use explicit modules to cover undeclared tests, even outside configured testpaths.
    # Drop addopts here so a selector or fail-fast option cannot hide a test from the census.
    census_env = {key: value for key, value in test_env.items() if key != "PYTEST_ADDOPTS"}
    authored_hashes = {path: candidate_hashes[path] for path in original_hashes.keys() | new_modules
                       if path in candidate_hashes}

    def census(root: Path, modules: set[str], *, hashes: Mapping[str, str],
               pinned: bool = False) -> dict:
        helper = check_argv_module()
        prefix = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", "--"]
        try:
            args = helper.bounded_argv(prefix, sorted(modules), root).argv
        except helper.CheckArgvUnbounded as error:
            raise GuardFailed("G4", str(error)) from error
        return run_check(shlex.join(args), root, test_env=census_env,
                         protected_test_hashes=hashes, original_test_parent=parent if pinned else None)

    baseline = _outcomes(census(parent, original_modules, hashes=original_hashes), "G3", "parent suite")
    if red := sorted(node for node, verdict in baseline.items() if verdict != "passed"):
        raise GuardFailed("G4", f"baseline test did not pass: {red[0]}")
    if missing := sorted({_path(node) for node in baseline} - candidate_hashes.keys()):
        raise GuardFailed("G3", f"original test file was deleted: {missing[0]}")

    all_modules = original_modules | new_modules
    pinned_check = census(candidate, all_modules, hashes=original_hashes, pinned=True)
    pinned = _outcomes(pinned_check, "G1", "pinned suite")
    pinned_failures = _failures(pinned)
    check_unrelated(pinned_failures)
    if not declared_failures <= pinned_failures:
        raise GuardFailed("G1", "declared pinned failures were not reproduced by the full suite")

    authored_check = census(candidate, all_modules & candidate_hashes.keys(), hashes=authored_hashes)
    authored = _outcomes(authored_check, "G2", "edited suite")
    for observed in (pinned, authored):
        identities = {node for node in observed if _path(node) in original_hashes}
        if changed := sorted(baseline.keys() ^ identities):
            raise GuardFailed("G3", f"original test IDs changed: {changed[0]}")

    contested = Counter(map(_path, pinned_failures))
    for node, verdict in sorted(authored.items()):
        if verdict != "passed":
            guard = "G2" if _path(node) in contested else "G4"
            raise GuardFailed(guard, f"edited suite test did not pass: {node}")
    if red := sorted(node for node, verdict in pinned.items() if verdict != "passed" and node not in pinned_failures):
        raise GuardFailed("G4", f"pinned suite test did not pass: {red[0]}")
    if pinned.keys() != authored.keys():
        raise GuardFailed("G4", "new test IDs changed between the pinned and edited suites")

    edited_declared = run_check(bounded_command, candidate, test_env=test_env, protected_test_hashes=authored_hashes)
    edited_selection = _outcomes(edited_declared, "G2", "edited command")
    if red := sorted(node for node in declared_failures if edited_selection.get(node) != "passed"):
        raise GuardFailed("G2", f"edited original did not pass declared check: {red[0]}")
    if edited_declared.get("passed") is not True or any(
            edited_selection.get(node) != "passed" for node in baseline_declared.keys() | pinned_declared.keys()):
        raise GuardFailed("G4", "edited command did not pass all baseline and required checks")

    paths = sorted(contested)
    original = pinned_sources(original_hashes, paths, parent=parent)
    revised = pinned_sources(authored_hashes, paths, parent=candidate)
    for path in paths:
        functions = {node.split("::", 1)[1].split("[", 1)[0]
                     for node in baseline if _path(node) == path and "::" in node}
        if not assertion_changed(original[path], revised[path], functions):
            raise GuardFailed("G5", f"contested original {path} edits no assertion")
    return [f"APPLIED WITH CONTESTED ORIGINALS: {path} (pinned fails {contested[path]}, edited passes)"
            for path in paths]


def assertion_changed(original: bytes, revised: bytes, functions: set[str]) -> bool:
    """Compare assertion ASTs inside matching collected test functions.

    Count a changed or added assert predicate, pytest.raises/approx call, or
    assignment to an expected/expected_* name used by one of those predicates
    or calls. Ignore assert messages, source locations, formatting, order and
    removals alone. Mask ordinary calls in assert predicates (including their
    arguments and receivers), so an observed call-site edit alone cannot count.
    Approx keeps its expected value and tolerances. Raises keeps its expected
    exception, match and check, while ignoring the callable and its arguments.
    Expected assignments count only when the name remains in those normalized
    predicates or calls. Setup, nested definitions and decorators are ignored.
    """
    before = _assertion_shapes(ast.parse(original), functions)
    after = _assertion_shapes(ast.parse(revised), functions)
    return any(after[key] - before[key] for key in before.keys() & after.keys())


def _assertion_shapes(module: ast.Module, functions: set[str]) -> dict[str, Counter[tuple[str, ...]]]:
    aliases = {"pytest"}
    imported = {}
    for node in module.body:
        if isinstance(node, ast.Import):
            aliases.update(alias.asname or alias.name for alias in node.names if alias.name == "pytest")
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest" and node.level == 0:
            imported.update((alias.asname or alias.name, alias.name) for alias in node.names
                            if alias.name in {"raises", "approx"})

    def pytest_assertion(call: ast.Call) -> str | None:
        func = call.func
        if isinstance(func, ast.Name):
            return imported.get(func.id)
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id in aliases and func.attr in {"raises", "approx"}):
            return func.attr
        return None

    class Predicate(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            kind = pytest_assertion(node)
            if kind is None:
                return ast.Constant(value=None, kind="observed_call")
            args, keywords = node.args, node.keywords
            if kind == "raises":
                args = args[:1]
                keywords = [item for item in keywords if item.arg in {"expected_exception", "match", "check"}]
            return ast.Call(func=ast.Name(id=kind, ctx=ast.Load()), args=args, keywords=keywords)

    def body_nodes(statements):
        for node in statements:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                yield node
                yield from body_nodes(ast.iter_child_nodes(node))

    def shapes(statements):
        nodes = list(body_nodes(statements))
        normalize = Predicate()
        calls = [normalize.visit_Call(node) for node in nodes if isinstance(node, ast.Call) and pytest_assertion(node)]
        assertions = [normalize.visit(node.test) for node in nodes if isinstance(node, ast.Assert)]
        expected = {node.id for part in (*assertions, *calls) for node in ast.walk(part)
                    if isinstance(node, ast.Name) and (node.id == "expected" or node.id.startswith("expected_"))}
        signatures = Counter(("assert", ast.dump(node)) for node in assertions)
        signatures.update(("pytest", ast.dump(node)) for node in calls)
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                signatures.update(("expected", target.id, ast.dump(node.value)) for target in targets
                                  if isinstance(target, ast.Name) and target.id in expected)
        return signatures

    def collect(statements, prefix=""):
        for node in statements:
            if isinstance(node, ast.ClassDef):
                yield from collect(node.body, f"{prefix}{node.name}::")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                if name in functions:
                    yield name, shapes(node.body)

    return dict(collect(module.body))
