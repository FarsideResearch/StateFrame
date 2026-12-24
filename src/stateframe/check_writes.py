"""Find files that only the project's own checks wrote.

A test suite may write to files of the project: a database, a snapshot, a generated page.
Such a change is not part of the edit. The engine journal has the revision of every product
file before and after each check, so the change can be followed from the starting file to the
delivered one. A file with any other change in between is not listed here. A new file that a
check wrote is left out only when git ignores it: another one can be wanted output.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Collection, Mapping
from pathlib import Path

from .engine.kernel_journal_store import journal_paths, open_journal

_LOGGER = logging.getLogger(__name__)
_CHECK = "test_subprocess_completed"
_ACTION = "action_receipt"
_GIT_SECONDS = 30


def coverage_output(path: str) -> bool:
    """Whether the name alone says that a test run wrote it. The journal does not follow these files."""
    from .engine.kernel_non_product_paths import NON_PRODUCT_NAMES

    folders, name = path.split("/")[:-1], path.rsplit("/", 1)[-1]
    return (name in NON_PRODUCT_NAMES or name.startswith(".coverage.") or "htmlcov" in folders
            or ".nyc_output" in folders or folders[:1] == ["coverage"])


def changed_by_checks(run_dir: Path, candidate: Mapping[str, bytes | None], baseline: Mapping[str, str],
                      paths: Collection[str]) -> list[str]:
    """The ``paths`` whose change from ``baseline`` to ``candidate`` was made by checks alone."""
    wanted = {path: f"sha256:{baseline[path]}" if path in baseline else None
              for path in paths if path in candidate}
    if not wanted:
        return []
    current: dict[str, str | None] = dict(wanted)
    explained = set(wanted)
    try:
        checks, edited = _records(run_dir)
        explained -= edited
        for before, after in checks:
            for path in tuple(explained):
                old, new = before.get(path), after.get(path)
                if old == new or new == current[path]:
                    continue  # nothing changed, or another record of a check already followed
                if old != current[path]:
                    explained.discard(path)  # something else wrote to it before this check
                else:
                    current[path] = new
    except (OSError, UnicodeError, LookupError, ValueError, TypeError, AttributeError) as error:
        # Without the record nobody can say who changed the file, so it stays a scope violation.
        _LOGGER.warning("Checks that changed files could not be read (%s)", type(error).__name__)
        return []
    return sorted(path for path in explained
                  if current[path] != wanted[path] and current[path] == _revision(candidate[path]))


def ignored_by_git(repo: Path, paths: Collection[str]) -> list[str]:
    """The ``paths`` that git ignores and does not track in the user's project. Without git, none."""
    if not paths:
        return []
    from .engine.kernel_git_view import hardened_git_env, hardened_workspace_git
    try:
        found = subprocess.run(
            hardened_workspace_git(repo, "check-ignore", "-z", "--stdin"),
            input="\0".join(paths).encode("utf-8", "surrogateescape"), capture_output=True,
            env=hardened_git_env(os.devnull), timeout=_GIT_SECONDS, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        _LOGGER.warning("Ignored files could not be read from git (%s)", type(error).__name__)
        return []
    listed = found.stdout.decode("utf-8", "surrogateescape").split("\0") if found.returncode == 0 else []
    return sorted(set(listed) & set(paths))


def left_out_line(path: str, *, new: bool = False) -> str:
    if new:
        return f"{path} was written by the test run and git ignores it; it is left out"
    return f"{path} was changed by the test run, not by the edit; it is left out"


def delivered_line(path: str) -> str:
    return f"{path} was changed only by the test run; it is part of the result, please look at it"


def failed_without_line(paths: Collection[str]) -> str:
    names = ", ".join(sorted(paths))
    return (f"the final check ran on your own version of {names}. If the tests need what an earlier test run "
            "wrote there, that can be why it failed")


def rewritten_tests_line(check: Mapping[str, object] | None) -> str:
    """Why a check failed although the tests passed: the run itself rewrote protected test files."""
    paths = (check or {}).get("protected_test_tampered")
    # Without a complete run the files were already different before the tests started.
    if not paths or check.get("execution_complete") is False or check.get("timed_out"):
        return ""
    names = ", ".join(paths[:5]) + (f" and {len(paths) - 5} more" if len(paths) > 5 else "")
    return (f"{names} {'was' if len(paths) == 1 else 'were'} rewritten by the test run itself; "
            "files under test protection must stay as they are, so this check counts as failed")


def _revision(data: bytes | None) -> str | None:
    return None if data is None else "sha256:" + hashlib.sha256(data).hexdigest()


def _records(run_dir: Path) -> tuple[list[tuple[dict[str, str], dict[str, str]]], set[str]]:
    """The file revisions before and after each check of this attempt, and the files the model changed.

    The first check after an edit can carry the revision from before the edit, so the revisions alone
    cannot tell the edit from the check.
    """
    journals = journal_paths(run_dir / "worker" / "measurement-runs")
    if len(journals) != 1:
        raise ValueError("the check journal is missing or ambiguous")
    checks, edited = [], set()
    with open_journal(journals[0]) as source:
        for line in source:
            if _CHECK not in line and _ACTION not in line:
                continue
            record = json.loads(line)
            if record.get("kind") == _CHECK:
                checks.append((_files(record["binding"]), _files(record["after_binding"])))
            elif record.get("kind") == _ACTION and record["receipt"].get("result_class") == "APPLIED":
                receipt = record["receipt"]
                edited.add(receipt.get("target_path"))
                for name in ("changed_files", "effects"):
                    edited.update(row["path"] for row in receipt.get(name) or ())
    return checks, edited


def _files(binding: Mapping[str, Mapping[str, str]]) -> dict[str, str]:
    return {**binding.get("harness_files", {}), **binding.get("product_files", {})}
