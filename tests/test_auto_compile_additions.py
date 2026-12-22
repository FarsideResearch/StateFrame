"""Final automatic Python build coverage and exact argument grouping."""

from __future__ import annotations

import itertools
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stateframe import test_runners as checks

GOOD = "VALUE = 7\n"
BAD = "return 7\n"  # Parses successfully, but compilation must reject it.
META = '[project]\nname="fixture"\nversion="1.0"\n'
HEAD = [sys.executable, "-m", "compileall", "-q"]


def write(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for relative, text in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def digests(files: dict[str, str]) -> dict[str, str]:
    # Only names matter to selection. Actual compiler checks read the real files.
    return dict.fromkeys(files, "fixture")


def run_compiler(argv: list[str], root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv,
        cwd=root,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(root),
            "TMPDIR": str(root),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )


def compiled_sources(root: Path) -> set[str]:
    # compileall writes default PEP 3147 cache filenames. This maps physical
    # compile artifacts back to the exact relative source names checked.
    import importlib.util

    return {
        Path(importlib.util.source_from_cache(str(path))).relative_to(root).as_posix()
        for path in root.rglob("*.pyc")
    }


class CompileAdditions(unittest.TestCase):
    def setUp(self):
        self.base = {"app.py": "original", "pyproject.toml": "metadata"}
        self.new = self.base | {"cards/readout.py": "new"}
        self.head = ["/workspace/Local Python", "-m", "compileall", "-q"]
        self.argv = [*self.head, "app.py"]
        self.private = tempfile.TemporaryDirectory(prefix="compile-selection-test-")
        self.addCleanup(self.private.cleanup)
        self.root = Path(self.private.name)

    def materialize(self, current):
        write(self.root, dict.fromkeys(current, GOOD))

    def test_addition_preserves_interpreter_and_order(self):
        current = self.new | {"cards/a b.py": "a", "icons/start.py": "b"}
        self.materialize(current)
        revised = checks.include_new_python(
            self.argv, "build", self.base, current, self.root
        )
        self.assertEqual(
            revised, [*self.argv, "cards/a b.py", "cards/readout.py", "icons/start.py"]
        )
        self.assertEqual(self.argv, [*self.head, "app.py"])

    def test_explicit_commands_remain_exact(self):
        for source in (None, "command", "tests", "none"):
            result = checks.include_new_python(
                self.argv, source, self.base, self.new, self.root
            )
            self.assertIs(result, self.argv)

    def test_non_python_build_remains_exact(self):
        for argv in (["make", "check"], ["npm", "run", "build"], ["cargo", "check"]):
            self.assertIs(
                checks.include_new_python(
                    argv, "build", self.base, self.new, self.root
                ),
                argv,
            )

    def test_existing_only_and_excluded_resources(self):
        other = [
            "src/demo_test.py",
            "test_local.py",
            "tests/fixture.py",
            "conftest.py",
            "notes.txt",
        ]
        current = self.base | dict.fromkeys(other, "new")
        self.materialize(current)
        self.assertIs(
            checks.include_new_python(
                self.argv, "build", self.base, current, self.root
            ),
            self.argv,
        )

    def test_confirmed_removal_drops_only_missing_original(self):
        current = {"only_new.py": "present"}
        self.materialize(current)
        result = checks.include_new_python(
            self.argv, "build", self.base, current, self.root
        )
        self.assertEqual(result, [*self.head, "only_new.py"])

    def test_unproved_removal_refuses(self):
        self.materialize(self.base | {"only_new.py": "present"})
        with self.assertRaisesRegex(ValueError, "removal is not proven"):
            checks.include_new_python(
                self.argv, "build", self.base, {"only_new.py": "present"}, self.root
            )

    def test_proof_absent_refuses_unrecognized_automatic_targets(self):
        for argv in ([*self.head, "cards"], [*self.head, "-x", "pattern", "cards"]):
            with self.assertRaisesRegex(ValueError, "grouping could not be verified"):
                checks.include_new_python(argv, "build", self.base, self.new, self.root)

    def test_overflow_reuses_grouping_with_actual_prefix(self):
        policy = checks.check_argv_module()
        original = [
            f"cards/p{i}.py" for i in range(policy.MAX_ARGV_ITEMS - len(self.head))
        ]
        base = dict.fromkeys(sorted(original), "v")
        current = base | {"cards/new.py": "v"}
        self.materialize(current)
        with patch.object(
            checks, "_bounded_compile_targets", return_value=["cards"]
        ) as group:
            result = checks.include_new_python(
                [*self.head, *base], "build", base, current, self.root
            )
        self.assertEqual(result, [*self.head, "cards"])
        group.assert_called_once_with(
            self.root, [*base, "cards/new.py"], head=self.head
        )

    def test_never_drop_the_new_target_to_fit(self):
        policy = checks.check_argv_module()
        base = {
            f"f{i:03}.py": "v" for i in range(policy.MAX_ARGV_ITEMS - len(self.head))
        }
        self.materialize(base | {"extra.py": "v"})
        grouping = patch.object(
            checks, "_bounded_compile_targets", return_value=[*base, "extra.py"]
        )
        with grouping, self.assertRaises(policy.CheckArgvUnbounded):
            checks.include_new_python(
                [*self.head, *base], "build", base, base | {"extra.py": "v"}, self.root
            )

    def test_neutralize_leading_option_operands_even_when_not_grouped(self):
        base = {"-base.py": "v"}
        argv = [*self.head, "-base.py"]
        current = base | {"--help.py": "v", "-x.py": "v", "space and 'quote.py": "v"}
        self.materialize(current)
        self.assertEqual(
            checks.include_new_python(argv, "build", base, current, self.root),
            [*self.head, "./-base.py", "./--help.py", "./-x.py", "space and 'quote.py"],
        )

    def test_unadmitted_paths_fail_before_grouping(self):
        self.materialize(self.base)
        for invalid in (
            "../outside.py",
            "/outside.py",
            "nested/../outside.py",
            "./wrong.py",
            "nested//wrong.py",
            "dir/\x00.py",
            ".git/private.py",
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "outside the admitted"),
            ):
                checks.include_new_python(
                    self.argv, "build", self.base, self.base | {invalid: "v"}, self.root
                )

    def test_declared_commands_are_not_reinterpreted_even_for_adversarial_mapping(self):
        self.assertIs(
            checks.include_new_python(
                self.argv,
                "command",
                self.base,
                self.base | {"../outside.py": "v"},
                self.root,
            ),
            self.argv,
        )


class ActualCompiler(unittest.TestCase):
    def setUp(self):
        self.private = tempfile.TemporaryDirectory(prefix="compile-final-test-")
        self.addCleanup(self.private.cleanup)
        self.room = Path(self.private.name)

    def trees(self, old, added, *, removed=()):
        start = self.room / "parent"
        current = self.room / "candidate"
        initial = {"pyproject.toml": META, **old}
        updated = {
            path: data for path, data in initial.items() if path not in removed
        } | added
        write(start, initial)
        write(current, updated)
        return start, current, initial, updated

    def discover(self, start):
        command, source, tests = checks.discover_check(start)
        self.assertEqual(source, "build")
        self.assertFalse(tests)
        argv = shlex.split(command)
        self.assertEqual(argv[:4], ["python", "-m", "compileall", "-q"])
        return [*HEAD, *argv[4:]]

    def prepare(self, old, added, *, removed=()):
        start, current, initial, updated = self.trees(old, added, removed=removed)
        original = self.discover(start)
        self.assertTrue(checks.check_argv_module().fits(original))
        baseline = run_compiler(original, start)
        self.assertEqual(baseline.returncode, 0, baseline.stdout + baseline.stderr)
        actual = checks.include_new_python(
            original,
            "build",
            digests(initial),
            digests(updated),
            current,
            baseline_root=start,
        )
        self.assertTrue(checks.check_argv_module().fits(actual))
        self.assertEqual(actual[:4], HEAD)
        return current, updated, original, actual

    def test_grouped_expansion_neutralizes_top_level_hyphen(self):
        old = {f"product/module_{index:03}.py": GOOD for index in range(124)}
        current, updated, original, command = self.prepare(old, {"-new.py": GOOD})
        self.assertEqual(len(original), 128)
        self.assertEqual(command, [*HEAD, "./-new.py", "product"])
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(updated) - {"pyproject.toml"})

    def test_actual_interpreter_length_governs_grouping(self):
        policy = checks.check_argv_module()
        literal_head = ["python", "-m", "compileall", "-q"]
        difference = len(HEAD[0]) - len(literal_head[0])
        self.assertGreater(
            difference, 1, "absolute running interpreter must exceed literal head"
        )
        prefix = "/".join(["p" * 199] * 10) + "/"
        old = {prefix + "a" * 105 + f"{index:02}.py": GOOD for index in range(30)}
        target_total = policy.MAX_ARGV_BYTES - max(1, difference // 2)
        count = (
            target_total
            - sum(map(len, literal_head))
            - sum(map(len, old))
            - len(prefix)
            - len(".py")
        )
        self.assertTrue(1 <= count <= 220)
        extra = prefix + "b" * count + ".py"
        self.assertTrue(policy.fits([*literal_head, *old, extra]))
        self.assertFalse(policy.fits([*HEAD, *old, extra]))
        current, updated, _, command = self.prepare(old, {extra: GOOD})
        self.assertEqual(command, [*HEAD, prefix.split("/")[0]])
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(updated) - {"pyproject.toml"})

    def test_group_with_leading_hyphen_and_regex_exclusion(self):
        directory = "-package[1]+(x)"
        old = {f"{directory}/old_{index:03}.py": GOOD for index in range(124)}
        old[f"{directory}/conftest.py"] = BAD
        current, updated, _, command = self.prepare(old, {"-x.py": GOOD})
        self.assertEqual(command[4], "-x")
        self.assertIn(f"./{directory}", command)
        self.assertIn("./-x.py", command)
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            compiled_sources(current),
            set(updated) - {"pyproject.toml", f"{directory}/conftest.py"},
        )

    def test_grouped_initial_selection_includes_new_bad_outside_module(self):
        old = {f"product/module_{index:03}.py": GOOD for index in range(125)}
        current, _, original, command = self.prepare(old, {"outside/new.py": BAD})
        self.assertEqual(original, [*HEAD, "product"])
        self.assertEqual(command, [*HEAD, "outside", "product"])
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 1)
        self.assertIn("outside/new.py", result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(old))

    def test_grouped_initial_selection_recomputes_exclusions_after_addition(self):
        old = {f"product/module_{index:03}.py": GOOD for index in range(125)}
        old["product/conftest.py"] = BAD
        added = {"outside/new.py": GOOD, "product/test_new.py": BAD}
        current, updated, original, command = self.prepare(old, added)
        self.assertEqual(original[4], "-x")
        self.assertIn("conftest", original[5])
        self.assertNotIn("test_new", original[5])
        self.assertEqual(command[4], "-x")
        self.assertIn("conftest", command[5])
        self.assertIn("test_new", command[5])
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            compiled_sources(current),
            set(updated)
            - {"pyproject.toml", "product/conftest.py", "product/test_new.py"},
        )

    def test_grouped_initial_no_extra_product_still_protects_new_fixture(self):
        old = {f"product/module_{index:03}.py": GOOD for index in range(125)}
        current, _, original, command = self.prepare(old, {"product/conftest.py": BAD})
        self.assertEqual(original, [*HEAD, "product"])
        self.assertEqual(command[4], "-x")
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(old))

    def test_grouped_selection_with_unproved_snapshot_refuses(self):
        old = {f"product/module_{index:03}.py": GOOD for index in range(125)}
        start, current, initial, updated = self.trees(old, {"outside/new.py": GOOD})
        original = self.discover(start)
        wrong = self.room / "unproved"
        write(wrong, {"pyproject.toml": META, "product/other.py": GOOD})
        with self.assertRaisesRegex(ValueError, "grouping could not be verified"):
            checks.include_new_python(
                original,
                "build",
                digests(initial),
                digests(updated),
                current,
                baseline_root=wrong,
            )

    def test_canonical_group_exclusions_absent_from_snapshot_are_provable(self):
        old = {f"product/module_{index:03}.py": GOOD for index in range(125)}
        start, current, initial, updated = self.trees(old, {"outside/new.py": GOOD})
        discovery = self.room / "original-with-ignored-tree"
        # Auto-discovery originally walked an ignored subtree while proving the
        # group, then workcopy excluded that subtree from the parent snapshot.
        write(discovery, initial | {"product/build/excluded|[x].py": BAD})
        original = self.discover(discovery)
        self.assertEqual(original[4], "-x")
        self.assertNotEqual(original, self.discover(start))
        command = checks.include_new_python(
            original,
            "build",
            digests(initial),
            digests(updated),
            current,
            baseline_root=start,
        )
        self.assertEqual(command, [*HEAD, "outside", "product"])
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(updated) - {"pyproject.toml"})

    def test_noncanonical_group_options_and_exclusions_refuse(self):
        old = {f"product/module_{index:03}.py": GOOD for index in range(125)}
        start, current, initial, updated = self.trees(old, {"outside/new.py": GOOD})
        for targets in (
            ["-x", "^(?:.*)$", "product"],
            ["-x", "^(?:outside/new\\.py)$", "product"],
            ["-x", "^(?:product/\\.\\./outside\\.py)$", "product"],
            ["--help"],
            [str(start / "product")],
            ["product", "product/module_000.py"],
            ["-x", "^(?:product/module_000\\.py)$", "product"],
        ):
            with (
                self.subTest(targets=targets),
                self.assertRaisesRegex(ValueError, "grouping could not be verified"),
            ):
                checks.include_new_python(
                    [*HEAD, *targets],
                    "build",
                    digests(initial),
                    digests(updated),
                    current,
                    baseline_root=start,
                )
        self.assertFalse(compiled_sources(current))

    def test_ungrouped_literal_special_names_and_new_bad_fixture_excluded(self):
        paths = {
            "-option.py": GOOD,
            "one space/has 'quote;$.py": GOOD,
            "tests/fixture.py": BAD,
        }
        current, _, _, command = self.prepare({"app.py": GOOD}, paths)
        self.assertEqual(
            command, [*HEAD, "app.py", "./-option.py", "one space/has 'quote;$.py"]
        )
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            compiled_sources(current),
            {"app.py", "-option.py", "one space/has 'quote;$.py"},
        )

    def test_grouping_excludes_unadmitted_symlink_and_ignored_subtree(self):
        old = {f"product/module_{index:03}.py": GOOD for index in range(124)}
        start, current, initial, updated = self.trees(old, {"new.py": GOOD})
        outside = self.room / "outside.py"
        outside.write_text(BAD, encoding="utf-8")
        (current / "product/link.py").symlink_to(outside)
        write(current, {"product/build/excluded|[x].py": BAD})
        original = self.discover(start)
        command = checks.include_new_python(
            original,
            "build",
            digests(initial),
            digests(updated),
            current,
            baseline_root=start,
        )
        self.assertEqual(command[4], "-x")
        self.assertTrue(checks.check_argv_module().fits(command))
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(updated) - {"pyproject.toml"})
        self.assertFalse((self.room / "__pycache__").exists())

    def test_ungrouped_bad_new_product_is_still_rejected(self):
        current, _, _, command = self.prepare({"app.py": GOOD}, {"new.py": BAD})
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 1)
        self.assertIn("new.py", result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), {"app.py"})

    def test_literal_argv_preserves_newline_and_at_filename(self):
        paths = {"line\nbreak.py": GOOD, "@list.py": GOOD}
        current, updated, _, command = self.prepare({"app.py": GOOD}, paths)
        self.assertEqual(shlex.split(shlex.join(command)), command)
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(updated) - {"pyproject.toml"})

    def test_actual_ungrouped_redirects_cannot_expand_authority(self):
        start, current, initial, updated = self.trees({"app.py": GOOD}, {})
        outside = self.room / "outside.py"
        outside.write_text(BAD, encoding="utf-8")
        (current / "redirect.py").symlink_to(outside)
        (current / "redirect-dir").symlink_to(self.room, target_is_directory=True)
        original = self.discover(start)
        for key in ("redirect.py", "redirect-dir/outside.py"):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "redirected"),
            ):
                checks.include_new_python(
                    original,
                    "build",
                    digests(initial),
                    digests(updated) | {key: "v"},
                    current,
                )
        self.assertFalse(compiled_sources(current))

    def test_near_limit_rename_does_not_keep_missing_operand(self):
        old = {"a.py": GOOD, **{f"module_{index:03}.py": GOOD for index in range(123)}}
        current, updated, original, command = self.prepare(
            old, {"b.py": GOOD}, removed=("a.py",)
        )
        self.assertEqual(len(original), 128)
        self.assertEqual(len(command), 128)
        self.assertNotIn("a.py", command)
        self.assertIn("b.py", command)
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(updated) - {"pyproject.toml"})

    def test_renamed_product_still_covered_after_initial_grouping(self):
        old = {
            "product/a.py": GOOD,
            **{f"product/module_{index:03}.py": GOOD for index in range(124)},
        }
        current, updated, original, command = self.prepare(
            old, {"outside/b.py": GOOD}, removed=("product/a.py",)
        )
        self.assertEqual(original, [*HEAD, "product"])
        self.assertEqual(command, [*HEAD, "outside", "product"])
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), set(updated) - {"pyproject.toml"})

    def test_replaced_file_is_not_a_directory_operand_in_literal_command(self):
        old = {"a.py": GOOD}
        added = {"a.py/product.py": GOOD, "a.py/conftest.py": BAD}
        current, _, original, command = self.prepare(old, added, removed=("a.py",))
        self.assertEqual(original, [*HEAD, "a.py"])
        self.assertEqual(command, [*HEAD, "a.py/product.py"])
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compiled_sources(current), {"a.py/product.py"})

    def test_replaced_file_inside_existing_group_excludes_new_fixture(self):
        old = {
            "product/a.py": GOOD,
            **{f"product/module_{index:03}.py": GOOD for index in range(124)},
        }
        added = {"product/a.py/child.py": GOOD, "product/a.py/conftest.py": BAD}
        current, updated, original, command = self.prepare(
            old, added, removed=("product/a.py",)
        )
        self.assertEqual(original, [*HEAD, "product"])
        self.assertEqual(command[4], "-x")
        self.assertIn("conftest", command[5])
        result = run_compiler(command, current)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            compiled_sources(current),
            set(updated) - {"pyproject.toml", "product/a.py/conftest.py"},
        )

    def test_removed_baseline_path_redirect_refused(self):
        start, current, initial, updated = self.trees(
            {"a.py": GOOD}, {"b.py": GOOD}, removed=("a.py",)
        )
        outside = self.room / "outside.py"
        outside.write_text(BAD, encoding="utf-8")
        (current / "a.py").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "redirected"):
            checks.include_new_python(
                self.discover(start),
                "build",
                digests(initial),
                digests(updated),
                current,
            )
        self.assertFalse(compiled_sources(current))

    def test_empty_final_selection_does_not_enable_compileall_default(self):
        start, current, initial, updated = self.trees(
            {"a.py": GOOD}, {}, removed=("a.py",)
        )
        with self.assertRaisesRegex(ValueError, "no admitted current product files"):
            checks.include_new_python(
                self.discover(start),
                "build",
                digests(initial),
                digests(updated),
                current,
            )

    def test_manifest_file_that_is_actually_a_directory_refuses(self):
        start, current, initial, updated = self.trees(
            {"a.py": GOOD}, {"folder.py/module.py": GOOD}
        )
        with self.assertRaisesRegex(ValueError, "differs from the checked candidate"):
            checks.include_new_python(
                self.discover(start),
                "build",
                digests(initial),
                digests(updated) | {"folder.py": "wrong type"},
                current,
            )
        self.assertFalse(compiled_sources(current))

    def test_irreducible_top_level_addition_refuses_without_dropping_file(self):
        old = {f"module_{index:03}.py": GOOD for index in range(124)}
        start, current, initial, updated = self.trees(old, {"new.py": GOOD})
        original = self.discover(start)
        self.assertEqual(len(original), 128)
        with self.assertRaises(checks.check_argv_module().CheckArgvUnbounded):
            checks.include_new_python(
                original,
                "build",
                digests(initial),
                digests(updated),
                current,
                baseline_root=start,
            )
        self.assertFalse(compiled_sources(current))


class CompileAllocation(unittest.TestCase):
    def setUp(self):
        self.private = tempfile.TemporaryDirectory(prefix="compile-allocation-test-")
        self.addCleanup(self.private.cleanup)
        self.root = Path(self.private.name)

    def actual_candidate(self, original, added, excluded):
        baseline = self.root / "baseline"
        candidate = self.root / "candidate"
        initial = {"pyproject.toml": META, **original, **excluded}
        current = initial | added
        write(baseline, initial)
        write(candidate, current)
        command, source, tests = checks.discover_check(baseline)
        self.assertEqual(source, "build")
        self.assertFalse(tests)
        argv = shlex.split(command)
        argv[0] = HEAD[0]
        before = run_compiler(argv, baseline)
        self.assertEqual(before.returncode, 0, before.stdout + before.stderr)
        self.assertEqual(compiled_sources(baseline), set(original))
        expanded = checks.include_new_python(
            argv,
            source,
            digests(initial),
            digests(current),
            candidate,
            baseline_root=baseline,
        )
        self.assertTrue(checks.check_argv_module().fits(expanded))
        final = run_compiler(expanded, candidate)
        self.assertEqual(final.returncode, 0, final.stdout + final.stderr)
        self.assertEqual(compiled_sources(candidate), set(original) | set(added))
        return expanded

    def test_fallback_avoids_broad_expensive_exclusion_regex(self):
        prefix = "product/extras/" + "/".join(["q" * 205] * 10)
        original = {f"product/code/module_{n:03}.py": GOOD for n in range(124)}
        excluded = {f"{prefix}/fixture_{n:02}/conftest.py": BAD for n in range(32)}
        argv = self.actual_candidate(original, {"product/code/new.py": GOOD}, excluded)
        self.assertEqual(argv, [*HEAD, "product/code"])

    def test_fallback_reserves_exclusion_count_for_larger_sibling(self):
        original = {"a/app.py": GOOD} | {
            f"b/module_{n:03}.py": GOOD for n in range(123)
        }
        excluded = {"a/conftest.py": BAD} | {
            f"b/fixture_{n:02}/conftest.py": BAD for n in range(32)
        }
        argv = self.actual_candidate(original, {"b/new.py": GOOD}, excluded)
        self.assertEqual(argv[4], "-x")
        self.assertEqual(argv[6:], ["a/app.py", "b"])
        self.assertEqual(
            checks._compile_exclusions(argv[5]), set(excluded) - {"a/conftest.py"}
        )

    def test_initial_fallback_group_proven_again_with_option_looking_paths(self):
        group = "-b [x]+(q)"
        original = {"!a/app.py": GOOD} | {
            f"{group}/module_{n:03}.py": GOOD for n in range(124)
        }
        excluded = {"!a/conftest.py": BAD} | {
            f"{group}/fixture_{n:02}/conftest.py": BAD for n in range(32)
        }
        argv = self.actual_candidate(original, {f"{group}/new.py": GOOD}, excluded)
        self.assertEqual(argv[4], "-x")
        # The known expensive sibling keeps all 32 exclusions, with each walked
        # path matching the literal ./- prefix that compileall actually sees.
        self.assertEqual(set(argv[6:]), {"!a/app.py", "./" + group})
        self.assertEqual(
            checks._compile_exclusions(argv[5]),
            {"./" + path for path in excluded if path.startswith(group)},
        )

    def test_fallback_cannot_drop_product_or_exclude_more_than_policy(self):
        products = {f"code/module_{n:03}.py": GOOD for n in range(125)}
        exclusions = {f"code/fixture_{n:02}/conftest.py": BAD for n in range(33)}
        write(self.root, products | exclusions)
        with self.assertRaises(checks.check_argv_module().CheckArgvUnbounded):
            checks._bounded_compile_targets(self.root, sorted(products), head=HEAD)
        self.assertEqual(compiled_sources(self.root), set())

    def test_bounded_allocator_agrees_with_tiny_exhaustive_oracle(self):
        desired = {
            "a/one/a.py",
            "a/one/b.py",
            "a/single.py",
            "b/long_name/a.py",
            "b/long_name/b.py",
            "b/long_name/c.py",
            "loose.py",
        }
        excluded = {
            "a/one/conftest.py",
            "a/other/conftest.py",
            "b/conftest.py",
            "b/long_name/conftest.py",
        }
        write(self.root, dict.fromkeys(desired, GOOD) | dict.fromkeys(excluded, BAD))
        # Independently enumerate the small list of admissible directory and
        # literal selections. Production never enumerates Cartesian file choices.
        choices_a = (
            (("a",), ("a/one/conftest.py", "a/other/conftest.py")),
            (("a/one", "a/single.py"), ("a/one/conftest.py",)),
            (("a/one/a.py", "a/one/b.py", "a/single.py"), ()),
        )
        choices_b = (
            (("b",), ("b/conftest.py", "b/long_name/conftest.py")),
            (("b/long_name",), ("b/long_name/conftest.py",)),
            (("b/long_name/a.py", "b/long_name/b.py", "b/long_name/c.py"), ()),
        )
        possible = []
        for a, b in itertools.product(choices_a, choices_b):
            operands = [*a[0], *b[0], "loose.py"]
            extras = (*a[1], *b[1])
            options = (
                ["-x", "^(?:" + "|".join(re.escape(p) for p in extras) + ")$"]
                if extras
                else []
            )
            possible.append((len(extras), [*HEAD, *options, *operands]))
        policy = checks.check_argv_module()
        for e, n, size in itertools.product(
            range(5), range(7, 13), (50, 70, 85, 105, 150)
        ):
            with (
                self.subTest(exclusion_count=e, items=n, chars=size),
                patch.object(checks, "_MAX_COMPILE_EXCLUDES", e),
                patch.object(policy, "MAX_ARGV_ITEMS", n),
                patch.object(policy, "MAX_ARGV_BYTES", size),
            ):
                feasible = any(
                    extras <= e and policy.fits(argv) for extras, argv in possible
                )
                allocated = checks._bounded_compile_allocation(self.root, desired, HEAD)
                self.assertEqual(allocated is not None, feasible)
                if allocated is not None:
                    self.assertTrue(policy.fits([*HEAD, *allocated]))
                    self.assertEqual(
                        checks._grouped_snapshot_coverage(self.root, allocated), desired
                    )

    def test_many_siblings_have_deterministic_bounded_global_choice(self):
        desired = {
            f"g{group:02}/p{index:02}.py" for group in range(40) for index in range(10)
        }
        excluded = {f"g{group:02}/conftest.py" for group in range(40)}
        write(self.root, dict.fromkeys(desired, GOOD) | dict.fromkeys(excluded, BAD))
        result = checks._bounded_compile_allocation(self.root, desired, HEAD)
        self.assertIsNotNone(result)
        reordered = set()
        for path in sorted(desired, reverse=True):
            reordered.add(path)
        self.assertEqual(
            result, checks._bounded_compile_allocation(self.root, reordered, HEAD)
        )
        self.assertTrue(checks.check_argv_module().fits([*HEAD, *result]))
        self.assertEqual(checks._grouped_snapshot_coverage(self.root, result), desired)
        self.assertEqual(len(checks._compile_exclusions(result[1])), 32)


if __name__ == "__main__":
    unittest.main()
