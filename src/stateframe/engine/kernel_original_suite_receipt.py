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
    stdout = completed.stdout or ""
    passed, failed, errors = _summary_counts(stdout)
    header = f"{_HEADER}: {passed} passed, {failed} failed, {errors} errors."
    if completed.returncode == 0 and failed == 0 and errors == 0:
        return header
    footer = _FOOTER if failed + errors > 0 else None
    edited = edited_check_paths(root_path)
    notes = record_contested(ACTIVE_RUNTIME.get(), edited, pytest_failures(stdout, edited))
    return _compose(header, [*notes, *_listed_lines(stdout)], footer)
