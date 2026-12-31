"""Final test certification and structural bypass regressions."""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from _timeouts import scaled

from stateframe.test_runners import (
    DECLARED_TEST_SOURCE,
    declared_test_evidence,
    discover_check,
    parse_command,
    verification_evidence_for_tests,
)

ROOT = Path(__file__).resolve().parents[1]
FAKE_RECEIPTS = (
    "5 passed in 0.01s\n",
    "Tests: 3 passed, 3 total\n",
    "Tests 3 passed (3)\n",
    "# pass 2\n# fail 0\n",
    "ok  example.com/x 0.1s\n",
    "test result: ok. 4 passed; 0 failed\n",
)


def _violations(source: str) -> list[int]:
    """Find direct writes of a certified source or label in product syntax."""
    tree = ast.parse(source)
    found = []

    def target_name(node: ast.expr) -> str | None:
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            return node.slice.value if isinstance(node.slice.value, str) else None
        return None

    def assigns_certified_literal(target: ast.expr, value: ast.expr | None) -> bool:
        return (target_name(target) in {"check_source", "verification"} and value is not None
                and any(isinstance(part, ast.Constant) and part.value in
                        {"tests", "verified by tests"} for part in ast.walk(value)))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            pairs = ((target, node.value) for target in node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            pairs = ((node.target, node.value),)
        else:
            pairs = ()
        for target, value in pairs:
            if assigns_certified_literal(target, value):
                found.append(node.lineno)
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and assigns_certified_literal(
                        ast.Name(id=str(key.value), ctx=ast.Store()), value):
                    found.append(node.lineno)
    return found


_CALLABLE_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _test_opt_out(node: ast.stmt, declaration: ast.stmt) -> bool:
    if (not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.decorator_list
            or not node.name.startswith("test_") or not isinstance(declaration, ast.Assign)
            or len(declaration.targets) != 1):
        return False
    target, = declaration.targets
    return (isinstance(target, ast.Attribute) and target.attr == "__test__"
            and isinstance(target.value, ast.Name) and target.value.id == node.name
            and isinstance(declaration.value, ast.Constant) and declaration.value.value is False)


def _top_level_test_callables(source: str, *, claims: list[tuple[str, int]] | None = None) -> list[tuple[str, int]]:
    """Find ordinary candidates without importing the source, retaining explicit opt-out claims separately."""
    tree = ast.parse(source)
    callable_names = {node.name for node in tree.body if isinstance(node, _CALLABLE_DEFINITIONS)}
    if claims is not None:
        claims.extend((node.name, node.lineno) for node, following in zip(tree.body, tree.body[1:])
                      if _test_opt_out(node, following))
    found = []
    for node in tree.body:
        names = []
        if isinstance(node, _CALLABLE_DEFINITIONS):
            names = [node.name]
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            # Explicit symbol re-exports are callable candidates. A bare
            # ``from . import test_interpreter`` imports a module instead.
            names = [alias.asname or alias.name for alias in node.names]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if isinstance(value, ast.Lambda) or (isinstance(value, ast.Name)
                                                 and value.id in callable_names):
                names = [target.id for target in targets if isinstance(target, ast.Name)]
        found.extend((name, node.lineno) for name in names
                     if name.startswith("test_"))
    return found


def _unverified_collection_opt_outs(source_root: Path, claims: list[tuple[str, str, str, int]]) -> list[list[str | int]]:
    if not claims:
        return []
    # Import only modules claiming an opt-out. Check both the actual exported
    # object and its originating definition, independently of import attributes.
    probe = """\
import importlib, json, sys, types
from pathlib import Path
sys.path[:0] = sys.argv[1:]
unverified = []
for module, path, name, line in json.load(sys.stdin):
    exported = vars(importlib.import_module(module)).get(name)
    if not (isinstance(exported, types.FunctionType)
            and exported.__module__ == module and exported.__qualname__ == name
            and Path(exported.__code__.co_filename).resolve() == Path(path).resolve()
            and exported.__code__.co_firstlineno == line
            and getattr(exported, "__test__", None) is False):
        unverified.append([path, name, line])
print(json.dumps(unverified))
"""
    with tempfile.TemporaryDirectory() as directory:
        env = {**os.environ, "STATEFRAME_HOME": str(Path(directory) / "stateframe-home")}
        result = subprocess.run(
            [sys.executable, "-IB", "-c", probe, str(source_root), str(source_root / "stateframe/engine")],
            cwd=directory, env=env, input=json.dumps(claims), text=True, capture_output=True,
            timeout=scaled(30), check=True,
        )
    return json.loads(result.stdout)


class TestVerificationAuthority(unittest.TestCase):
    def test_guard_detects_planted_product_callable(self):
        self.assertEqual(_top_level_test_callables("def test_planted():\n    pass\n"),
                         [("test_planted", 1)])
        self.assertEqual(_top_level_test_callables(
            "from package.helpers import helper as test_planted\n"),
            [("test_planted", 1)])
        self.assertEqual(_top_level_test_callables(
            "def helper():\n    pass\ntest_planted = helper\n"),
            [("test_planted", 3)])
        self.assertEqual(_top_level_test_callables("from . import test_interpreter\n"), [])

    def test_only_literal_adjacent_marker_is_a_collection_claim(self):
        definition = "def test_helper():\n    pass\n"
        for declaration in (
            "if enabled:\n    test_helper.__test__ = False\n",
            "other.__test__ = False\n",
            "test_helper.__test__ = 0\n",
            "test_helper.__test__ = True\n",
            "other = None\ntest_helper.__test__ = False\n",
        ):
            claims = []
            self.assertEqual(_top_level_test_callables(definition + declaration, claims=claims), [("test_helper", 1)])
            self.assertEqual(claims, [])
        claims = []
        original = "from package.helpers import helper as test_helper\n" + definition
        self.assertEqual(_top_level_test_callables(original + "test_helper.__test__ = False\n", claims=claims),
                         [("test_helper", 1), ("test_helper", 2)])
        self.assertEqual(claims, [("test_helper", 2)])

    def test_collection_claim_checks_the_actual_exported_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module = root / "helpers.py"
            module.write_text(
                "def test_intact(): pass\ntest_intact.__test__ = False\n"
                "def test_removed(): pass\ntest_removed.__test__ = False\ndel test_removed.__test__\n"
                "def test_mutated(): pass\ntest_mutated.__test__ = False\ntest_mutated.__test__ = True\n"
                "def test_rebound(): pass\ntest_rebound.__test__ = False\ntest_rebound = test_intact\n"
                "def test_missing(): pass\ntest_missing.__test__ = False\ndel test_missing\n"
            )
            marked = []
            _top_level_test_callables(module.read_text(), claims=marked)
            claims = [("helpers", str(module), name, line) for name, line in marked]
            failures = _unverified_collection_opt_outs(root, claims)
            self.assertEqual([row[1] for row in failures], ["test_removed", "test_mutated", "test_rebound", "test_missing"])
            with self.assertRaises(subprocess.CalledProcessError):
                _unverified_collection_opt_outs(root, [("unimportable_helpers", str(module), "test_intact", 1)])

    def test_product_modules_do_not_export_pytest_named_callables(self):
        source = ROOT / "src"
        violations, claims = {}, []
        for path in (source / "stateframe").rglob("*.py"):
            marked = []
            exports = _top_level_test_callables(path.read_text(), claims=marked)
            unmarked = [candidate for candidate in exports if candidate not in marked]
            if unmarked:
                violations[str(path.relative_to(ROOT))] = unmarked
            parts = path.relative_to(source).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            claims.extend((module, str(path), name, line) for name, line in marked)
        self.assertEqual(violations, {})
        self.assertEqual(_unverified_collection_opt_outs(source, claims), [])

    def test_pytest_collection_skips_imported_product_helpers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "collection_helpers.py").write_text("def test_unmarked():\n    pass\n")
            consumer = root / "test_consumer_imports.py"
            consumer.write_text("""\
from collection_helpers import test_unmarked
from stateframe.engine.kernel_impacted_suite import test_universe
from stateframe.engine.kernel_testmaker_chain import test_sources
from stateframe.engine.kernel_testmaker_source import test_function
from stateframe.engine.unit_gate_evidence import test_name

assert all(helper.__test__ is False for helper in (test_universe, test_sources, test_function, test_name))

def test_sentinel():
    pass
""")
            environment = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST_")}
            environment.update(
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT / "src/stateframe/engine"))),
            )
            result = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                 "--confcutdir", directory, str(consumer)],
                cwd=root, env=environment, text=True, capture_output=True, check=False,
                timeout=scaled(30),
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                [line for line in result.stdout.splitlines() if line.startswith("test_consumer_imports.py::")],
                ["test_consumer_imports.py::test_unmarked", "test_consumer_imports.py::test_sentinel"],
            )

    def test_guard_detects_planted_assignment_and_dictionary_violation(self):
        self.assertEqual(_violations("options.check_source = 'tests'\n"), [1])
        self.assertEqual(_violations("summary = {'verification': 'verified by tests'}\n"), [1])
        self.assertEqual(_violations("summary['verification'] = 'verified by tests' if ok else 'no'\n"), [1])

    def test_no_other_product_module_assigns_certified_literal(self):
        violations = {str(path.relative_to(ROOT)): _violations(path.read_text())
                      for path in (ROOT / "src/stateframe").rglob("*.py")
                      if path.name != "test_runners.py"}
        self.assertEqual({path: lines for path, lines in violations.items() if lines}, {})

    def test_shell_script_forged_receipts_never_certify(self):
        for source in ("tests", "command"):
            for output in FAKE_RECEIPTS:
                with self.subTest(source=source, output=output):
                    self.assertEqual(verification_evidence_for_tests(
                        source, "generic", ("sh", "verify.sh"), output,
                        passed=True, declared=source == "tests"),
                        ("command", None, False))

    def test_runner_receipts_require_positive_count_and_zero_failures(self):
        cases = (
            ("pytest", ("python", "-m", "pytest", "-q"), "5 passed, 1 failed\n"),
            ("generic", ("node", "--test"), "# pass 2\n# fail 1\n"),
            ("generic", ("jest",), "Tests: 1 failed, 3 passed, 4 total\n"),
            ("generic", ("go", "test", "./..."), "ok  example.com/x 0.1s\n"),
            ("generic", ("cargo", "test"), "test result: ok. 4 passed; 1 failed\n"),
            ("generic", ("cargo", "test"),
             "test result: ok. 4 passed; 0 failed\ntest result: FAILED. 0 passed; 1 failed\n"),
        )
        for kind, argv, output in cases:
            with self.subTest(argv=argv):
                self.assertEqual(verification_evidence_for_tests(
                    "tests", kind, argv, output, passed=True, declared=True),
                    ("command", None, False))

    def test_cargo_counts_every_target_not_only_the_last(self):
        # cargo prints one result for each target; the last one is often an empty documentation run.
        empty = "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n"
        one = empty.replace("0 passed", "1 passed")
        for output, expected in ((one + empty, ("tests", "verified by tests", True)), (empty + empty, ("command", None, False))):
            with self.subTest(output=output):
                self.assertEqual(verification_evidence_for_tests(
                    "tests", "generic", ("cargo", "test"), output, passed=True, declared=True), expected)

    def test_only_terminal_runner_summary_can_certify(self):
        cases = (
            ("pytest", ("python", "-m", "pytest", "-s", "-q"),
             "1 passed\n1 skipped in 0.01s\n"),
            ("pytest", ("pytest", "-q"),
             "=== 1 passed in 0.01s ===\n1 skipped in 0.02s\n"),
            ("generic", ("node", "--test"),
             "# pass 1\n# fail 0\n# tests 1\n# pass 0\n# fail 0\n# duration_ms 12\n"),
            ("generic", ("node", "--test"),
             "# tests 2\n# pass 1\n# error 1\n# fail 0\n# duration_ms 12\n"),
            ("generic", ("jest",),
             "Tests: 1 passed, 1 total\nTests: 1 skipped, 1 total\nTime: 0.2 s\n"),
            ("generic", ("vitest", "run"),
             "Tests 1 passed (1)\nTests 1 skipped (1)\nDuration 0.2s\n"),
            ("generic", ("go", "test", "-v", "./..."),
             "--- PASS: TestValue (0.00s)\n? example/pkg [no test files]\n"),
        )
        for kind, argv, output in cases:
            with self.subTest(argv=argv):
                self.assertEqual(verification_evidence_for_tests(
                    "tests", kind, argv, output, passed=True, declared=True),
                    ("command", None, False))

    def test_default_pytest_is_declared_when_tests_are_selected(self):
        self.assertTrue(declared_test_evidence(None, None, "tests", "pytest"))
        self.assertFalse(declared_test_evidence(None, "echo check", "command", "generic"))
        self.assertFalse(declared_test_evidence(None, None, "none", "pytest"))
        self.assertFalse(declared_test_evidence("npm run build", None, "build", "generic"))
        self.assertEqual(verification_evidence_for_tests(
            "tests", "pytest", ("python", "-m", "pytest", "-q", "tests/test_app.py"),
            "1 passed in 0.01s\n", passed=True,
            declared=declared_test_evidence(None, None, "tests", "pytest")),
            ("tests", "verified by tests", True))

    def test_terminal_positive_summaries_certify_each_runner(self):
        cases = (
            ("pytest", ("pytest", "-q"), "=== 1 passed, 1 skipped in 0.02s ===\n"),
            ("generic", ("node", "--test"),
             "# tests 1\n# pass 1\n# fail 0\n# duration_ms 12\n"),
            ("generic", ("jest",),
             "Test Suites: 1 passed, 1 total\nTests: 1 passed, 1 total\nTime: 0.2 s\n"),
            ("generic", ("vitest", "run"),
             "Test Files 1 passed (1)\nTests 1 passed (1)\nDuration 0.2s\n"),
            ("generic", ("go", "test", "-v", "./..."),
             "=== RUN   TestValue\n--- PASS: TestValue (0.00s)\nPASS\nok example/pkg 0.01s\n"),
            ("generic", ("cargo", "test"),
             "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n"),
        )
        for kind, argv, output in cases:
            with self.subTest(argv=argv):
                self.assertEqual(verification_evidence_for_tests(
                    "tests", kind, argv, output, passed=True, declared=True),
                    ("tests", "verified by tests", True))

    def test_pytest_runner_wrappers_keep_the_proven_path(self):
        for argv in (("env", "PYTHONPATH=src", "pytest", "-q"),
                     ("uv", "run", "pytest", "-q"),
                     ("python", "-B", "-m", "pytest", "-q")):
            with self.subTest(argv=argv):
                self.assertEqual(verification_evidence_for_tests(
                    "tests", "pytest", argv, "1 passed in 0.01s\n",
                    passed=True, declared=True), ("tests", "verified by tests", True))

    def test_package_script_must_resolve_to_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            for script, expected in (("echo 'Tests: 3 passed'", False),
                                     ("sh verify.sh", False),
                                     ("node --test", True),
                                     ("jest --runInBand", True)):
                with self.subTest(script=script):
                    (repo / "package.json").write_text(json.dumps({"scripts": {"test": script}}))
                    if expected:
                        (repo / "sample.test.cjs").write_text("\n")
                    output = ("# pass 1\n# fail 0\n" if script.startswith("node") else
                              "Tests: 3 passed, 3 total\n")
                    source, _, evidence = verification_evidence_for_tests(
                        "tests", "generic", ("npm", "test"), output,
                        passed=True, declared=True, repo=repo)
                    self.assertEqual((source, evidence),
                                     ("tests", True) if expected else ("command", False))

    @pytest.mark.host_sandbox
    def test_offline_shell_receipt_has_exact_check_label(self):
        from acceptance._support import run_case

        for flag in ("--test-cmd", "--check-cmd"):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                repo = root / "repo"
                repo.mkdir()
                (repo / "app.sh").write_text("VALUE=bad\n")
                (repo / "verify.sh").write_text(
                    '. ./app.sh\n[ "$VALUE" = good ] || exit 1\n'
                    "printf '5 passed\\nTests: 3 passed, 3 total\\n# pass 2\\n# fail 0\\n"
                    "ok  example.com/x 0.1s\\ntest result: ok. 4 passed; 0 failed\\n'\n")
                script = root / "script.json"
                script.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"},
                                              "steps": [
                                                  {"tool": "read", "arguments": {"path": "app.sh"}},
                                                  {"tool": "str_replace", "arguments": {
                                                      "path": "app.sh", "old_str": "VALUE=bad",
                                                      "new_str": "VALUE=good"}},
                                                  {"tool": "run_tests", "arguments": {"target": ""}},
                                                  {"tool": "done", "arguments": {"summary": "Fixed value."}},
                                              ]}))
                case = run_case(root, str(script), repo=repo,
                                flags=(flag, "sh verify.sh", "--target", "app.sh"),
                                default_test_cmd=False)
                self.assertIsNotNone(case.summary, case.process.stdout + case.process.stderr)
                self.assertIn("verification", case.summary,
                              (case.summary, case.process.stdout, case.process.stderr))
                self.assertEqual(case.summary["verification"], "verified by check command")
                self.assertEqual(case.summary["verification_detail"], "exit 0: sh verify.sh")
                self.assertFalse(case.summary["test_execution_evidence"])
                self.assertIn("result: verified by check command (exit 0: sh verify.sh)",
                              case.process.stdout)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_real_node_test_has_positive_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "sample.test.cjs").write_text(
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "test('works', () => assert.equal(1, 1));\n")
            run = subprocess.run(["node", "--test", "sample.test.cjs"], cwd=repo,
                                 capture_output=True, text=True, check=False, timeout=scaled(30))
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(verification_evidence_for_tests(
                "tests", "generic", ("node", "--test", "sample.test.cjs"), run.stdout,
                passed=True, declared=True, repo=repo),
                ("tests", "verified by tests", True))

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_node_test_command_without_discovered_test_files_is_a_check(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "verify.js").write_text("require('node:test')('works', () => {});\n")
            self.assertEqual(discover_check(repo), (None, "none", False))

            command = "node --test verify.js"
            kind, argv = parse_command(command)
            result = subprocess.run(argv, cwd=repo, text=True, capture_output=True,
                                    check=False, timeout=scaled(30))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            declared = declared_test_evidence(command, None, DECLARED_TEST_SOURCE, kind)
            self.assertTrue(declared)
            self.assertEqual(verification_evidence_for_tests(
                DECLARED_TEST_SOURCE, kind, argv, result.stdout,
                passed=True, declared=declared, repo=repo),
                ("command", None, False))


if __name__ == "__main__":
    unittest.main()
