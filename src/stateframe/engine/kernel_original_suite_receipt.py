"""Receipt for the repository's own tests when a broad pytest run stopped at collection.

A host-authored witness under tests/_witness can fail to import and make `pytest -x`
stop before any original test runs. This module reruns tests/ with the witnesses set
aside (no -x) and returns a short, bounded summary the model can act on.
"""
from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

_ENV_SWITCH = "STATEFRAME_IMPACTED_SUITE"
_COLLECTION_MARKERS = (
    "error during collection",
    "errors during collection",
    "ERROR collecting",
    "Interrupted:",
    "stopping after",
)
_TRIGGER_RETURN_CODES = frozenset({1, 2})
_IGNORED_WITNESS_PATH = "tests/_witness"
_MAX_RECEIPT_CHARS = 1500
_MAX_LISTED_LINES = 8
_MAX_LINE_CHARS = 200
_HEADER = "Original suite rerun (tests/, host witnesses set aside, no -x)"
_PARTIAL_TEMPLATE = (
    _HEADER + ": PARTIAL - did not finish within {seconds}s; this is NOT a pass."
)
_FOOTER = (
    "These are the repository's own tests; fix them before relying on a green visible check."
)
_PASSED_RE = re.compile(r"(\d+) passed\b")
_FAILED_RE = re.compile(r"(\d+) failed\b")
_ERRORS_RE = re.compile(r"(\d+) errors?\b")
_SUMMARY_SUBSTRINGS = (" passed", " failed", " error")


def enabled() -> bool:
    """True when the impacted-suite receipt switch is set to on."""
    return os.environ.get("STATEFRAME_IMPACTED_SUITE", "off").strip().lower() == "on"


def should_trigger(stdout: str, returncode: int) -> bool:
    """True when pytest exited with a failure code and reported a collection stop."""
    if returncode not in _TRIGGER_RETURN_CODES:
        return False
    return any(marker in stdout for marker in _COLLECTION_MARKERS)


# Same marker the check receipts use for a setup failure (kernel_check_receipts._summary):
# the runner never reached a test, so its zero counts are not a result.
ENVIRONMENT_ERROR_MARKER = "ENVIRONMENT_ERROR"
# pytest exit codes (pytest.ExitCode): 1 = tests ran and some failed, 2 = interrupted,
# 3 = internal error, 4 = usage error (a conftest that cannot import exits here), 5 = no
# tests collected. Quiet addopts (-q -q) drop the "N failed" count line, so output text alone
# cannot tell a red suite from a runner that never started; the exit code can.
_TESTS_FAILED = 1
_NO_TESTS_COLLECTED = 5
_ERROR_LINE_RE = re.compile(r"(No module named [^\n]+|\w*(?:Error|Exception)\b[^\n]*)")
# The interpreter, not pytest, exits 1 when `python -m pytest` cannot import pytest at all.
_PYTEST_IMPORT_FAILED_RE = re.compile(r"No module named '?pytest'?(?:\s|$)")
_TEST_RESULT_LINE_RE = re.compile(r"^(?:FAILED|ERROR|PASSED|XFAIL|XPASS|SKIPPED) \S", re.MULTILINE)


def _invokes_pytest(args: object) -> bool:
    """True when the command runs pytest (`-m pytest` or a pytest executable), even when wrapped."""
    if isinstance(args, (str, bytes)) or not isinstance(args, (list, tuple)):
        return False
    words = [os.fspath(arg) if isinstance(arg, (str, os.PathLike)) else "" for arg in args]
    return (any(words[i] == "-m" and words[i + 1] == "pytest" for i in range(len(words) - 1))
            or any(os.path.basename(word) in {"pytest", "py.test"} for word in words))


def _pytest_started(completed: subprocess.CompletedProcess[str]) -> bool:
    """For a pytest command: did collection start? Judged by exit code first, output second."""
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    if completed.returncode == _TESTS_FAILED:
        # Exit 1 is pytest's "tests failed" unless the interpreter could not import pytest.
        return not _PYTEST_IMPORT_FAILED_RE.search(stderr)
    # 2/3/4 (and anything else): a test result or a count line proves collection started.
    return bool(any(_summary_counts(stdout)) or _TEST_RESULT_LINE_RE.search(stdout))


def runner_environment_error(completed: subprocess.CompletedProcess[str],
                             label: str) -> str | None:
    """Loud receipt when the suite runner failed before any test ran; None otherwise.

    "No module named pytest" (or a broken conftest import) exits nonzero with no summary
    counts. Reporting that as "0 passed, 0 failed, 0 errors" would read as a clean suite.
    A pytest command is classified by its exit code (see above). Any other runner keeps the
    output fallback: nonzero exit with no pass/fail/error counts reads as not started.
    """
    stdout = completed.stdout or ""
    if completed.returncode in (0, _NO_TESTS_COLLECTED):
        return None
    if _invokes_pytest(completed.args):
        if _pytest_started(completed):
            return None
    elif any(_summary_counts(stdout)):
        return None
    detail = _runner_error_detail("\n".join((completed.stderr or "", stdout)))
    header = (f"{label}: {ENVIRONMENT_ERROR_MARKER} {detail} (exit {completed.returncode}); "
              "the test runner could not start, so no test ran. This is NOT a pass.")
    footer = ("This is an environment problem, not a test result: the interpreter running the "
              "suite cannot import its runner or conftest.")
    return _compose(header, [], footer)


def _runner_error_detail(text: str) -> str:
    """The most specific error line in the runner output, bounded."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        match = _ERROR_LINE_RE.search(line)
        if match:
            return match.group(1)[:_MAX_LINE_CHARS]
    return (lines[-1][:_MAX_LINE_CHARS] if lines else "no runner output")


def _summary_counts(stdout: str) -> tuple[int, int, int]:
    """Return (passed, failed, errors) from the last pytest summary-looking line."""
    summary = ""
    for line in stdout.splitlines():
        if any(token in line for token in _SUMMARY_SUBSTRINGS):
            summary = line
    passed = _PASSED_RE.search(summary)
    failed = _FAILED_RE.search(summary)
    errors = _ERRORS_RE.search(summary)
    return (
        int(passed.group(1)) if passed else 0,
        int(failed.group(1)) if failed else 0,
        int(errors.group(1)) if errors else 0,
    )


def _listed_lines(stdout: str) -> list[str]:
    """Collect up to the cap of FAILED/ERROR short-summary lines, truncated."""
    listed: list[str] = []
    for line in stdout.splitlines():
        if line.startswith(("FAILED ", "ERROR ")):
            listed.append(line[:_MAX_LINE_CHARS])
            if len(listed) == _MAX_LISTED_LINES:
                break
    return listed


def _compose(header: str, lines: list[str], footer: str | None) -> str:
    """Join the header, as many listed lines as fit the budget, and the footer."""
    footer_len = len(footer) + 1 if footer else 0
    budget = _MAX_RECEIPT_CHARS - len(header) - footer_len
    kept: list[str] = []
    used = 0
    for line in lines:
        cost = len(line) + 1
        if used + cost > budget:
            break
        kept.append(line)
        used += cost
    parts = [header]
    if kept:
        parts.append("\n".join(kept))
    if footer:
        parts.append(footer)
    return "\n".join(parts)


def original_suite_receipt(root: Path | str, executable: str, timeout_s: float = 120.0, *,
                           original_tests: Mapping[str, str] | None = None,
                           protect_tests: str = "all") -> str | None:
    """Rerun the repository's own tests (no -x, witnesses ignored) and summarize the result.

    Returns None when there is no tests/ directory or the interpreter cannot be launched.
    Never raises.
    """
    from kernel_original_tests import ORIGINAL_TESTS_CHANGED, pinned_check_view
    row = {"original_test_hashes": original_tests, "protect_tests": protect_tests}
    try:
        with pinned_check_view(Path(root), row) as view:
            return _original_suite_receipt(view, executable, timeout_s, row)
    except (OSError, ValueError) as error:
        return f"{ORIGINAL_TESTS_CHANGED}: pinned check view unavailable: {error}"


def _original_suite_receipt(root_path, executable, timeout_s, row):
    from kernel_original_tests import (edited_check_paths, original_test_integrity, pytest_failures,
                                       record_contested)
    from kernel_pilot import ACTIVE_RUNTIME

    if refusal := original_test_integrity(root_path, row):
        return refusal
    if not (root_path / "tests").is_dir():
        return None
    command = [
        executable, "-m", "pytest", "tests", f"--ignore={_IGNORED_WITNESS_PATH}",
        "-p", "no:cacheprovider", "-q", "-rfE", "--no-header",
    ]
    if __package__:
        from .kernel_sandbox_env import sandboxed_workspace_command
    else:
        from kernel_sandbox_env import sandboxed_workspace_command
    try:
        # Read-only workspace sandbox + allowlisted env (no delivered-file writes, no network,
        # no engine credentials). No sandbox -> no receipt; never run unsandboxed.
        command, env = sandboxed_workspace_command(command, Path(root_path), os.environ,
                                                   selected_python=executable)
        completed = subprocess.run(
            command,
            cwd=root_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _PARTIAL_TEMPLATE.format(seconds=int(timeout_s))
    except OSError:
        return None

    if refusal := original_test_integrity(root_path, row):
        return refusal
    if loud := runner_environment_error(completed, _HEADER):
        return loud
    stdout = completed.stdout or ""
    passed, failed, errors = _summary_counts(stdout)
    header = f"{_HEADER}: {passed} passed, {failed} failed, {errors} errors."
    if completed.returncode == 0 and failed == 0 and errors == 0:
        return header
    footer = _FOOTER if failed + errors > 0 else None
    edited = edited_check_paths(root_path)
    notes = record_contested(ACTIVE_RUNTIME.get(), edited, pytest_failures(stdout, edited))
    return _compose(header, [*notes, *_listed_lines(stdout)], footer)
