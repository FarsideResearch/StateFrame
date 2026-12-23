"""Impacted-suite receipt: run the repository's original tests that touch a change.

Host witnesses under tests/_witness are set aside. The first call runs the full
original suite once to learn whether it fits the budget; later calls run every
original test when that holds, otherwise only the tests that import the changed
modules (via kernel_import_graph, falling back to all tests, marked approximate).
Results are cached per tree. A run that hits the budget is reported as PARTIAL,
never as a pass. Standard library only; never raises.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kernel_original_suite_receipt import _HEADER as _FALLBACK_HEADER
from kernel_original_suite_receipt import (
    _compose,
    _listed_lines,
    _summary_counts,
    runner_environment_error,
)

try:
    from kernel_git_env import scrubbed_git_env
except ModuleNotFoundError:  # imported as stateframe.engine.* without the engine dir on sys.path
    from stateframe.engine.kernel_git_env import scrubbed_git_env

_LOG = logging.getLogger(__name__)

WITNESS_DIR = "tests/_witness"
_TESTS_PREFIX = "tests/"
_AUTHORED_DIR = "_authored_checks"
_ENV_SWITCH = "STATEFRAME_IMPACTED_SUITE"
_STATE_FILE = "impacted-suite-state.json"
_RESULTS_DIR = "impacted-results"
_XDIST_MIN_TARGETS = 200
_XDIST_PROBE_TIMEOUT_S = 10
_XDIST_CACHE: dict[str, bool] = {}
_MAX_RECEIPT_CHARS = 1500
_MAX_NOT_FINISHED = 8
_MAX_LINE_CHARS = 200
_CACHED_SUFFIX = " (cached, same tree)"
_PARTIAL_HEADER = "Impacted suite: PARTIAL - ran with a {seconds}s cap and did not finish; this is NOT a pass."
_FOOTER = "These are the repository's own tests; fix them before relying on a green visible check."
_NEUTRAL_FOOTER = "Resolve these failures before relying on a green visible check."
_WITNESS_PATH_RE = re.compile(r"tests/_witness/[\w./\-]+")


@dataclass
class SuiteState:
    """Eligibility facts learned from the first full-suite run, persisted per cache dir."""

    full_suite_seconds: float | None = None
    eligibility_checked: bool = False


# ---------------------------------------------------------------------------
# Test universe
# ---------------------------------------------------------------------------

def _is_original_test(relpath: str) -> bool:
    """True for a repo-relative posix path that is an original (non-witness) test file."""
    if not relpath.startswith(_TESTS_PREFIX):
        return False
    if relpath.startswith(WITNESS_DIR + "/"):
        return False
    parts = relpath.split("/")
    if _AUTHORED_DIR in parts[1:-1]:
        return False
    name = parts[-1]
    if not name.endswith(".py"):
        return False
    return name.startswith("test_") or name.endswith("_test.py")


def _workspace_git(root: Path | str, *args: str) -> list[str]:
    """Hardened git argv: the workspace .git/config is model-writable (fsmonitor/hooks)."""
    if __package__:
        from .kernel_git_view import hardened_workspace_git
    else:
        from kernel_git_view import hardened_workspace_git
    return hardened_workspace_git(root, *args)


def _sandboxed_git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    command, env = _sandboxed(_workspace_git(root, *args), root, sys.executable)
    # The sandbox env is already allowlisted; the scrub keeps the every-git-spawn invariant explicit.
    return subprocess.run(command, cwd=root, env=scrubbed_git_env(env), capture_output=True, encoding="utf-8",
                          errors="replace", timeout=30, check=False)


class GitConfigRefused(OSError):
    """The workspace repository config names a command git could run during our reads."""

    def __init__(self, keys: list[str]) -> None:
        super().__init__("workspace git config names commands: " + ", ".join(keys))
        self.keys = tuple(keys)


def _refused_config_keys(root: Path) -> list[str]:
    """Command keys in the workspace repo config; OSError when the repo cannot be judged."""
    if __package__:
        from .kernel_git_view import command_config_keys
    else:
        from kernel_git_view import command_config_keys
    dot_git = root / ".git"
    if dot_git.is_symlink() or (dot_git.exists() and not dot_git.is_dir()):
        raise GitConfigRefused([".git (not a plain directory)"])
    keys: list[str] = []
    for name in ("config", "config.worktree"):
        if not (dot_git / name).exists():
            continue
        listing = _sandboxed_git(root, "config", "--file", f".git/{name}", "--no-includes",
                                 "--null", "--list")
        if listing.returncode != 0:
            raise GitConfigRefused([f".git/{name} (unreadable)"])
        keys += command_config_keys(listing.stdout)
    return sorted(set(keys))


def workspace_git_refusal(root: Path | str) -> tuple[str, ...]:
    """Why the impacted-suite git reads refuse this workspace (offending keys); () when they don't."""
    try:
        return tuple(_refused_config_keys(Path(root)))
    except GitConfigRefused as error:
        return error.keys
    except OSError:
        return ()


def _run_git(root: Path | str, *args: str) -> subprocess.CompletedProcess[str]:
    """A git read on the workspace, behind the read-only offline sandbox.

    The workspace repository is model-writable. Git runs sandboxed with an allowlisted env and
    command-naming keys overridden; a repo whose config names a command we cannot override
    (filters, diff drivers, includes) is refused with GitConfigRefused. OSError on refusal or
    when no sandbox can start; callers treat git as unavailable and never run it bare.
    """
    root = Path(root)
    if keys := _refused_config_keys(root):
        raise GitConfigRefused(keys)
    return _sandboxed_git(root, *args)


GIT_REFUSED_EVENT = "impacted_suite_git_refused"


def _git_refusal_note(root: Path, runtime: object | None) -> str | None:
    """Loud record when the git reads were refused: journal event, warning log, receipt line."""
    keys = workspace_git_refusal(root)
    if not keys:
        return None
    _LOG.warning("impacted suite: workspace git config refused (%s); git reads skipped", ", ".join(keys))
    journal = getattr(runtime, "journal", None)
    if journal is not None:
        try:
            journal.emit(GIT_REFUSED_EVENT, keys=list(keys), skipped="impacted_suite_git_reads",
                         dispatch=False)
        except Exception:  # the receipt line below still carries the refusal
            _LOG.exception("impacted suite: could not journal the git refusal")
    return (f"Impacted suite: workspace git config names commands ({', '.join(keys)}); git reads "
            "skipped, every original test treated as impacted.")


def _git_tracked_paths(root: Path) -> list[str] | None:
    """Tracked paths under tests/ via git, or None when git cannot answer."""
    try:
        completed = _run_git(root, "ls-files", "-z", "--", "tests")
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return [item for item in completed.stdout.split("\0") if item]


def _walked_paths(root: Path) -> list[str]:
    """Filesystem fallback: every .py file under tests/, as repo-relative posix paths."""
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return []
    return [path.relative_to(root).as_posix() for path in tests_dir.rglob("*.py") if path.is_file()]


def test_universe(root: Path | str) -> list[str]:
    """Sorted repo-relative paths of the original test files under tests/.

    Tracked files (git ls-files) are the originals; a filesystem walk is used when git
    is unavailable. Excludes tests/_witness/** and any _authored_checks directory.
    """
    root_path = Path(root)
    candidates = _git_tracked_paths(root_path)
    if candidates is None:
        candidates = _walked_paths(root_path)
    return sorted(
        relpath
        for relpath in candidates
        if _is_original_test(relpath) and (root_path / relpath).is_file()
    )


test_universe.__test__ = False


# ---------------------------------------------------------------------------
# Command construction and interpreter probes
# ---------------------------------------------------------------------------

def xdist_available(executable: str) -> bool:
    """True when `executable` can import pytest-xdist. Cached per executable; never raises."""
    cached = _XDIST_CACHE.get(executable)
    if cached is not None:
        return cached
    try:
        completed = subprocess.run(
            [executable, "-c", "import xdist"],
            capture_output=True,
            timeout=_XDIST_PROBE_TIMEOUT_S,
            check=False,
        )
        available = completed.returncode == 0
    except (OSError, subprocess.SubprocessError):
        available = False
    _XDIST_CACHE[executable] = available
    return available


def build_command(executable: str, targets: list[str], xdist_available: bool) -> list[str]:
    """pytest argv for `targets`: never -x; -n auto only for large target sets with xdist."""
    command = [
        executable, "-m", "pytest", *targets,
        f"--ignore={WITNESS_DIR}", "-p", "no:cacheprovider", "-q", "-rfE", "--no-header",
    ]
    if xdist_available and len(targets) >= _XDIST_MIN_TARGETS:
        command += ["-n", "auto"]
    return command


# ---------------------------------------------------------------------------
# Persistence (atomic JSON + per-tree result cache)
# ---------------------------------------------------------------------------

def _atomic_write(path: Path, text: str) -> bool:
    """Write `text` to `path` via a temp file and os.replace. False on OSError."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except OSError as exc:
        _LOG.warning("impacted suite: could not write %s (%s)", path.name, type(exc).__name__)
        return False
    return True


def load_state(cache_dir: Path | str) -> SuiteState:
    """Persisted SuiteState, or the default when missing or corrupt."""
    path = Path(cache_dir) / _STATE_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return SuiteState()
    if not isinstance(raw, dict):
        return SuiteState()
    seconds = raw.get("full_suite_seconds")
    checked = raw.get("eligibility_checked")
    if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float))):
        return SuiteState()
    if not isinstance(checked, bool):
        return SuiteState()
    return SuiteState(
        full_suite_seconds=float(seconds) if seconds is not None else None,
        eligibility_checked=checked,
    )


def save_state(cache_dir: Path | str, state: SuiteState) -> bool:
    """Persist `state` atomically. Returns False instead of raising on OSError."""
    payload = json.dumps(
        {"full_suite_seconds": state.full_suite_seconds, "eligibility_checked": state.eligibility_checked},
        sort_keys=True,
    )
    return _atomic_write(Path(cache_dir) / _STATE_FILE, payload)


def _file_digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "missing"


def _cache_key(
    root: Path,
    executable: str,
    touched: list[str],
    targets: list[str],
    base_pass_set: frozenset[str] | None,
    mode: str,
) -> str:
    """Digest of everything that can change the receipt text for this tree."""
    hasher = hashlib.sha256()
    # The whole product tree is part of the key: `touched` can be incomplete (no git in the
    # workspace), and a receipt replayed for a changed tree is a lie (12-02 seed 2).
    hasher.update(f"tree\0{_workspace_digest(root)}\n".encode())
    for relpath in touched:
        hasher.update(f"touched\0{relpath}\0{_file_digest(root / relpath)}\n".encode())
    for relpath in targets:
        hasher.update(f"test\0{relpath}\0{_file_digest(root / relpath)}\n".encode())
    base_digest = "none" if base_pass_set is None else hashlib.sha256(
        "\n".join(sorted(base_pass_set)).encode("utf-8")
    ).hexdigest()
    hasher.update(f"exe\0{executable}\nenv\0{os.environ.get(_ENV_SWITCH, '')}\n".encode())
    hasher.update(f"mode\0{mode}\nbase\0{base_digest}\n".encode())
    return hasher.hexdigest()


_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "env", "node_modules", "site-packages", ".tox"})


def _workspace_py_files(root: Path) -> list[str]:
    """Repo-relative .py files under root (host witnesses and tool dirs excluded), sorted."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        rel_dir = "" if rel_dir == "." else rel_dir + "/"
        if (rel_dir + "x").startswith(WITNESS_DIR + "/"):
            dirnames[:] = []
            continue
        for name in filenames:
            if name.endswith(".py"):
                found.append(rel_dir + name)
    return sorted(found)


def _workspace_digest(root: Path) -> str:
    """sha256 over (relpath, content digest) of every .py file in the workspace."""
    hasher = hashlib.sha256()
    for relpath in _workspace_py_files(root):
        hasher.update(f"{relpath}\0{_file_digest(root / relpath)}\n".encode())
    return hasher.hexdigest()


def _result_path(cache_dir: Path | str, key: str) -> Path:
    return Path(cache_dir) / _RESULTS_DIR / f"{key}.txt"


def _fit(text: str, limit: int = _MAX_RECEIPT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _as_cached_receipt(text: str) -> str:
    first, sep, rest = text.partition("\n")
    return _fit(first + _CACHED_SUFFIX + sep + rest)


@dataclass(frozen=True)
class _CachedReceipt:
    """Raw hit awaiting the current inventory check before suffix and truncation."""

    text: str


def _cached_receipt(cache_dir: Path | str, key: str) -> _CachedReceipt | None:
    try:
        text = _result_path(cache_dir, key).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    return _CachedReceipt(text)


def _store_receipt(cache_dir: Path | str, key: str, receipt: str) -> None:
    _atomic_write(_result_path(cache_dir, key), receipt)


# ---------------------------------------------------------------------------
# Running pytest and composing the receipt
# ---------------------------------------------------------------------------

def _run_pytest(root: Path, executable: str, targets: list[str], budget_s: float) -> subprocess.CompletedProcess[str]:
    """Run pytest on `targets`. Raises TimeoutExpired / OSError for the caller to map."""
    command = build_command(executable, targets, xdist_available(executable))
    if "-n" in command and _plugin_autoload_off():
        # Plugin autoload is off inside the sandbox unless the host declared installed
        # plugins; load xdist explicitly so `-n auto` stays a valid argument.
        command[3:3] = ["-p", "xdist.plugin"]
    # Test code runs behind the read-only workspace sandbox with an allowlisted env: it
    # cannot rewrite delivered files, reach the network, or read engine credentials.
    # OSError when the sandbox cannot start (caller skips; never runs unsandboxed).
    sandboxed, sandbox_env = _sandboxed(command, root, executable)
    return subprocess.run(
        sandboxed,
        cwd=root,
        env=sandbox_env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=budget_s,
        check=False,
    )


def _plugin_autoload_off() -> bool:
    if __package__:
        from .kernel_test_isolation import host_task_pytest_plugins
    else:
        from kernel_test_isolation import host_task_pytest_plugins
    return host_task_pytest_plugins() != "installed"


def _sandboxed(command: list[str], root: Path, executable: str) -> tuple[list[str], dict[str, str]]:
    if __package__:
        from .kernel_sandbox_env import sandboxed_workspace_command
    else:
        from kernel_sandbox_env import sandboxed_workspace_command
    return sandboxed_workspace_command(command, root, os.environ, selected_python=executable)


def _node_id(listed_line: str) -> str:
    """Node id from a 'FAILED <node> - reason' or 'ERROR <node> - reason' summary line."""
    body = listed_line.split(" ", 1)[1] if " " in listed_line else ""
    return body.split(" - ", 1)[0].strip()


def _base_marker(listed_line: str, base_pass_set: frozenset[str] | None) -> str:
    if base_pass_set is None:
        return listed_line
    if _node_id(listed_line) in base_pass_set:
        return listed_line + " [passed at base]"
    return listed_line + " [red at base]"


def _witness_error_lines(stdout: str) -> list[str]:
    """At most one host-witness collection error line, when pytest reports one."""
    for line in stdout.splitlines():
        if "tests/_witness/" not in line:
            continue
        if "ERROR" not in line and "error" not in line.lower():
            continue
        match = _WITNESS_PATH_RE.search(line)
        if match:
            return [f"Host witness collection error (not your product): {match.group(0)}"]
    return []


def _receipt_from_run(
    completed: subprocess.CompletedProcess[str],
    targets: list[str],
    universe_size: int,
    *,
    full: bool,
    approximate: bool,
    base_pass_set: frozenset[str] | None,
) -> str:
    stdout = completed.stdout or ""
    if full:
        label = f"Full original suite ({universe_size} files; harness witnesses set aside)"
    else:
        approx_note = ", approximate" if approximate else ""
        label = (
            f"Impacted suite ({len(targets)} of {universe_size} original test files import "
            f"your changed modules{approx_note}; harness witnesses set aside)"
        )
    if loud := runner_environment_error(completed, label):
        return loud
    passed, failed, errors = _summary_counts(stdout)
    header = f"{label}: {passed} passed, {failed} failed, {errors} errors."
    listed = [_base_marker(line, base_pass_set) for line in _listed_lines(stdout)]
    lines = _witness_error_lines(stdout) + listed
    footer = _FOOTER if failed + errors > 0 else None
    return _compose(header, lines, footer)


def _is_environment_error(receipt: str) -> bool:
    from kernel_original_suite_receipt import ENVIRONMENT_ERROR_MARKER
    return f": {ENVIRONMENT_ERROR_MARKER} " in receipt.partition("\n")[0]


def _partial_receipt(budget_s: float, targets: list[str]) -> str:
    header = _PARTIAL_HEADER.format(seconds=f"{budget_s:g}")
    shown = targets[:_MAX_NOT_FINISHED]
    extra = len(targets) - len(shown)
    suffix = f" (+{extra} more)" if extra > 0 else ""
    return _compose(header, ["Not finished: " + ", ".join(shown) + suffix], None)


# ---------------------------------------------------------------------------
# Target selection
# ---------------------------------------------------------------------------

def _impacted_targets(
    root: Path, universe: list[str], touched: list[str], cache_dir: Path | str
) -> tuple[list[str], bool]:
    """Original tests importing the touched modules; (all tests, True) when the graph is unavailable."""
    try:
        from kernel_import_graph import build_graph, impacted_tests

        graph = build_graph(root, cache_dir=cache_dir)
        impacted, approximate = impacted_tests(graph, universe, touched)
    except Exception:  # ImportError or any graph failure: run everything, flagged approximate
        _LOG.warning("impacted suite: import graph unavailable; running all original tests", exc_info=True)
        return list(universe), True
    universe_set = set(universe)
    selected = sorted(relpath for relpath in impacted if relpath in universe_set)
    return selected, bool(approximate)


def _finish_run(
    root: Path,
    executable: str,
    targets: list[str],
    *,
    full: bool,
    approximate: bool,
    touched: list[str],
    universe_size: int,
    base_pass_set: frozenset[str] | None,
    budget_s: float,
    cache_dir: Path | str,
    row: Mapping[str, object],
) -> str | _CachedReceipt | None:
    """Cache lookup, pytest run, receipt composition. None only when the interpreter cannot launch."""
    from kernel_original_tests import edited_check_paths, original_test_integrity
    if refusal := original_test_integrity(root, row):
        return refusal
    if not targets:
        note = ", approximate" if approximate else ""
        return (
            f"Impacted suite (0 of {universe_size} original test files import your changed modules"
            f"{note}; harness witnesses set aside): nothing to run."
        )
    mode = "full" if full else f"impacted:{approximate}"
    key = _cache_key(root, executable, touched, targets, base_pass_set, mode)
    hit = _cached_receipt(cache_dir, key)
    if hit is not None and not edited_check_paths(root):
        return hit
    try:
        completed = _run_pytest(root, executable, targets, budget_s)
    except subprocess.TimeoutExpired:
        return _partial_receipt(budget_s, targets)
    except OSError:
        return None
    if refusal := original_test_integrity(root, row):
        return refusal
    receipt = _receipt_from_run(
        completed, targets, universe_size, full=full, approximate=approximate, base_pass_set=base_pass_set
    )
    if not _is_environment_error(receipt):
        _store_receipt(cache_dir, key, receipt)  # a broken runner must be retried, never replayed
    return _with_contested_notes(root, completed, receipt)


def _eligibility_run(
    root: Path,
    executable: str,
    universe: list[str],
    touched: list[str],
    base_pass_set: frozenset[str] | None,
    budget_s: float,
    cache_dir: Path | str,
    row: Mapping[str, object],
) -> str | _CachedReceipt | None:
    """First-ever call: run the full original suite once and record whether it fits the budget."""
    started = time.monotonic()
    try:
        completed = _run_pytest(root, executable, universe, budget_s)
    except subprocess.TimeoutExpired:
        save_state(cache_dir, SuiteState(full_suite_seconds=None, eligibility_checked=True))
        targets, approximate = _impacted_targets(root, universe, touched, cache_dir)
        return _finish_run(
            root, executable, targets, full=False, approximate=approximate, touched=touched,
            universe_size=len(universe), base_pass_set=base_pass_set, budget_s=budget_s, cache_dir=cache_dir,
            row=row,
        )
    except OSError:
        return None
    from kernel_original_tests import original_test_integrity
    if refusal := original_test_integrity(root, row):
        return refusal
    elapsed = time.monotonic() - started
    receipt = _receipt_from_run(
        completed, universe, len(universe), full=True, approximate=False, base_pass_set=base_pass_set
    )
    if _is_environment_error(receipt):
        # The runner never started: its fast exit says nothing about the suite's runtime.
        return receipt
    save_state(cache_dir, SuiteState(full_suite_seconds=elapsed, eligibility_checked=True))
    _store_receipt(
        cache_dir,
        _cache_key(root, executable, touched, universe, base_pass_set, "full"),
        receipt,
    )
    return _with_contested_notes(root, completed, receipt)


def _with_contested_notes(root, completed, receipt):
    from kernel_original_tests import edited_check_paths, pytest_failures, record_contested
    from kernel_pilot import ACTIVE_RUNTIME

    edited = edited_check_paths(root)
    notes = record_contested(ACTIVE_RUNTIME.get(), edited, pytest_failures(completed.stdout or "", edited))
    return "\n".join((receipt, *notes))


def _display_receipt(receipt: str, *, all_original: bool) -> str:
    """Relabel host text while preserving reported failures and contested notes."""
    if all_original:
        return receipt
    header, *lines = receipt.split("\n")
    if header.startswith("Full original suite ("):
        header = header.replace("Full original suite (", "Full test suite (", 1)
    elif header.startswith("Impacted suite ("):
        header = header.replace(" original test files import ", " test files import ", 1)
    else:
        return receipt
    for i, line in enumerate(lines):
        if line.startswith("contested original "):
            break
        if line == _FOOTER:
            lines[i] = _NEUTRAL_FOOTER
            break
    return "\n".join((header, *lines))


def _impacted_receipt(
    root: Path,
    executable: str,
    touched: list[str],
    cache_dir: Path | str,
    base_pass_set: frozenset[str] | None,
    budget_s: float,
    row: Mapping[str, object],
    universe: list[str],
) -> str | _CachedReceipt | None:
    state = load_state(cache_dir)
    if not state.eligibility_checked:
        return _eligibility_run(root, executable, universe, touched, base_pass_set, budget_s, cache_dir, row)
    if state.full_suite_seconds is not None and state.full_suite_seconds <= budget_s:
        return _finish_run(
            root, executable, universe, full=True, approximate=False, touched=touched,
            universe_size=len(universe), base_pass_set=base_pass_set, budget_s=budget_s, cache_dir=cache_dir,
            row=row,
        )
    targets, approximate = _impacted_targets(root, universe, touched, cache_dir)
    return _finish_run(
        root, executable, targets, full=False, approximate=approximate, touched=touched,
        universe_size=len(universe), base_pass_set=base_pass_set, budget_s=budget_s, cache_dir=cache_dir,
        row=row,
    )


def impacted_receipt(
    root: Path | str,
    executable: str,
    touched_relpaths: list[str] | tuple[str, ...] | frozenset[str],
    *,
    cache_dir: Path | str,
    base_pass_set: frozenset[str] | None = None,
    budget_s: float = 60.0,
    original_tests: Mapping[str, str] | None = None,
    protect_tests: str = "all",
) -> str | None:
    """Bounded receipt for the tests affected by `touched_relpaths`.

    Returns None when there are no eligible tests or the interpreter cannot launch.
    Never raises.
    """
    touched = sorted(set(touched_relpaths))
    try:
        from kernel_original_tests import original_test_integrity, pinned_check_view
        root = Path(root)
        row = {"original_test_hashes": original_tests, "protect_tests": protect_tests}
        with pinned_check_view(root, row) as view:
            if refusal := original_test_integrity(view, row):
                return refusal
            universe = test_universe(view)
            if not universe:
                return None
            receipt = _impacted_receipt(view, executable, touched, cache_dir, base_pass_set, budget_s, row, universe)
            all_original = isinstance(original_tests, Mapping) and all(path in original_tests for path in universe)
            if isinstance(receipt, _CachedReceipt):
                # Fit the text the recipient actually sees, after applying the current provenance.
                return _as_cached_receipt(_display_receipt(receipt.text, all_original=all_original))
            return _display_receipt(receipt, all_original=all_original) if receipt is not None else None
    except Exception:  # boundary guard: a receipt must never break the caller
        _LOG.exception("impacted suite receipt failed")
        return None


# ---------------------------------------------------------------------------
# Turn-loop entry point (react_repair collection-stop site)
# ---------------------------------------------------------------------------

def touched_since_base(root: Path | str) -> list[str] | None:
    """Repo-relative .py files changed or added since the workspace's base commit.

    Uses `git status --porcelain` (tracked edits + untracked files). Returns None when git
    cannot answer (engine workspaces usually have no .git): the change set is UNKNOWN,
    which callers must treat as "everything may have changed", never as "nothing did".
    """
    try:
        # Only a repository rooted AT the workspace counts: a parent checkout would report
        # someone else's paths and change set.
        top = _run_git(root, "rev-parse", "--show-toplevel")
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != Path(root).resolve():
            return None
        completed = _run_git(root, "status", "--porcelain", "-z", "--untracked-files=all")
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    touched: set[str] = set()
    entries = completed.stdout.split("\0")
    index = 0
    while index < len(entries):
        entry = entries[index]
        index += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        if "R" in status or "C" in status:
            index += 1  # rename/copy: the next entry is the old path
        if path.endswith(".py") and not path.startswith(WITNESS_DIR + "/"):
            touched.add(path)
    return sorted(touched)


def default_cache_dir(root: Path | str) -> Path:
    """Per-workspace cache directory outside the workspace (never shown to the model)."""
    digest = hashlib.sha256(str(Path(root).resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / "stateframe-impacted-suite" / digest


def _runtime_base_pass_ids(runtime: object | None) -> frozenset[str] | None:
    """Node ids that passed at base when the honest-submit base pass set was recorded."""
    if runtime is None:
        return None
    try:
        from kernel_honest_submit_regression import load_base_pass_set

        recorded = load_base_pass_set(runtime)
    except Exception:
        return None
    return None if recorded is None else frozenset(recorded.test_ids)


def receipt_for_run(root: Path | str, executable: str, runtime: object | None = None,
                    *, budget_s: float = 60.0) -> str | None:
    """Impacted-suite receipt for the live workspace; None when nothing can be said."""
    from kernel_original_tests import original_test_refusal
    root = Path(root)
    row = getattr(getattr(runtime, "owner", None), "task_row", {})
    if refusal := original_test_refusal(root, row):
        return refusal
    touched = touched_since_base(root)
    note = None
    if touched is None:
        # Unknown change set: every product module counts as touched (all tests impacted).
        touched = [rel for rel in _workspace_py_files(Path(root)) if not rel.startswith(_TESTS_PREFIX)]
        note = _git_refusal_note(root, runtime)
    receipt = impacted_receipt(
        root, executable, touched,
        cache_dir=default_cache_dir(root),
        base_pass_set=_runtime_base_pass_ids(runtime),
        budget_s=budget_s,
        **({"original_tests": row["original_test_hashes"], "protect_tests": row.get("protect_tests", "all")}
           if row.get("original_test_hashes") else {}),
    )
    if note is None:
        return receipt
    if receipt is None:
        return note
    header, sep, rest = receipt.partition("\n")  # keep the receipt header first
    return _fit(header + "\n" + note + sep + rest)


# ---------------------------------------------------------------------------
# Currency of queued receipts: only a receipt for the current tree is sent as current
# ---------------------------------------------------------------------------

_SUPERSEDED = (
    "SUPERSEDED: this result is from an earlier revision of the files and is not the current state. "
    "A test that failed below and has not been rerun since is unknown, not passed.")
_UNCHANGING_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache",
                              ".test-tmp", ".venv", "venv", "node_modules", ".tox"})
_COUNTS_RE = re.compile(r"(\d+) passed, (\d+) failed, (\d+) errors?\b")
_NODE_RE = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.MULTILINE)
_NOT_A_FULL_PASS_RE = re.compile(r"\b(?:skipped|deselected|xfailed|xpassed)\b")


def tree_digest(root: Path | str) -> str:
    """sha256 over every file a check can read (witnesses are set aside, caches are not inputs)."""
    try:
        from .kernel_tree_digest import path_entry, tree_digest as framed_digest
    except ImportError:
        from kernel_tree_digest import path_entry, tree_digest as framed_digest
    entries = []
    for directory, names, files in os.walk(root):
        relative = os.path.relpath(directory, root).replace(os.sep, "/")
        prefix = "" if relative == "." else relative + "/"
        names[:] = sorted(name for name in names
                          if name not in _UNCHANGING_DIRS and prefix + name != WITNESS_DIR)
        for name in sorted([*files, *(n for n in names if os.path.islink(os.path.join(directory, n)))]):
            path = Path(directory) / name
            if name.startswith(".coverage"):
                continue
            if path.is_symlink() or path.is_file():
                entries.append(path_entry(path, prefix + name))
    return framed_digest("impacted-suite-tree/v1", entries)


def _listed_failures(receipt: str) -> list[str] | None:
    """Every failing node the receipt counts, or None when some are not named."""
    header = receipt.partition("\n")[0]
    counts = _COUNTS_RE.search(header)
    if counts is None or "PARTIAL" in header:
        return None
    total = int(counts[2]) + int(counts[3])
    nodes = _NODE_RE.findall(receipt)
    return nodes if total and len(nodes) == total else None


def _covers(selector: str, node: str) -> bool:
    path = node.partition("::")[0]
    selector = selector.rstrip("/")
    return selector in (".", path, node) or path.startswith(selector + "/")


class _QueuedReceipt:
    """Decides, as a request is frozen, how a queued suite result may be worded."""

    def __init__(self, receipt: str, root: Path, tree: str | None, journal: object) -> None:
        self.receipt = receipt
        self.root = root
        self.tree = tree  # None: the files changed while the suite ran
        self.journal = journal
        self.passed: dict[str, set[str]] = {}  # tree digest -> selectors that passed on it
        self._journaled: set[tuple[str, str]] = set()

    def __call__(self, source: str) -> str | None:
        current = tree_digest(self.root)
        if self.tree == current:
            return source
        failures = _listed_failures(source)
        passed = self.passed.get(current, set())
        rerun = failures is not None and all(
            any(_covers(selector, node) for selector in passed) for node in failures)
        text = None if rerun or self._replaced(current) else f"{_SUPERSEDED}\n{source}"
        action = "dropped" if text is None else "marked"
        if self.journal is not None and (action, current) not in self._journaled:
            self._journaled.add((action, current))
            self.journal.emit("impacted_suite_receipt_superseded", action=action, receipt=source,
                              receipt_tree=self.tree, current_tree=current, dispatch=False)
        return text

    def _replaced(self, current: str) -> bool:
        """A complete suite result for the current files is queued as well."""
        from kernel_wire_delivery import carried_revisers

        return any(isinstance(other, _QueuedReceipt) and other.tree == current
                   and other.receipt.startswith(("Full original suite", "Test suite rerun"))
                   and "PARTIAL" not in other.receipt.partition("\n")[0]
                   for other in carried_revisers())


def note_passing_run(root: Path | str, selector: str | None, output: str) -> None:
    """Remember which tests passed on which tree while an older suite result is still queued."""
    from kernel_wire_delivery import carried_revisers

    queued = [item for item in carried_revisers() if isinstance(item, _QueuedReceipt)]
    if (not queued or not selector or selector.startswith("-") or " " in selector
            or _NOT_A_FULL_PASS_RE.search(output)):
        return
    current = tree_digest(root)
    for item in queued:
        item.passed.setdefault(current, set()).add(selector)


def carry_receipt(receipt: str, *, root: Path | None = None, tree: str | None = None,
                  journal: object = None) -> str:
    """Queue one result even when auto-verify retries before its solver send.

    With ``root``, the result is re-checked against the files at delivery time; ``tree`` is the
    digest taken before the suite ran.
    """
    from kernel_wire_delivery import carried_pending, carried_revisers, carry

    # The fallback reruns a directory. Pytest may pick up files outside the pinned inventory.
    if receipt.startswith(_FALLBACK_HEADER + ": "):
        receipt = receipt.replace("Original suite rerun", "Test suite rerun", 1)
        if receipt.endswith("\n" + _FOOTER):
            receipt = receipt.removesuffix(_FOOTER) + _NEUTRAL_FOOTER
    name = "impacted_suite_receipt"
    tested = tree if root is not None and tree == tree_digest(root) else None
    for pending_name, pending in carried_pending():
        if pending_name == name and receipt in (pending, _as_cached_receipt(pending)):
            for item in carried_revisers():
                if isinstance(item, _QueuedReceipt) and item.receipt == pending:
                    item.tree = tested
            return pending
    carry(name, receipt,
          revise=_QueuedReceipt(receipt, root, tested, journal) if root is not None else None)
    return receipt


# ---------------------------------------------------------------------------
# Finish ritual (react_repair submit site; the honest-submit gate owns refusals)
# ---------------------------------------------------------------------------

_IMPORT_TIMEOUT_S = 30
_MAX_IMPORT_FAILURES = 5
_MAX_IMPORT_BLOCK_CHARS = 500
_RITUAL_SEEN_ATTR = "_impacted_finish_ritual_seen"
_RITUAL_SEEN_ROOTS: set[str] = set()


def _dotted_module(relpath: str) -> str | None:
    """Dotted import name for a touched .py file, or None when it has none.

    A leading src/ is dropped (src layout); a package __init__.py names its package.
    """
    if not relpath.endswith(".py"):
        return None
    stem = relpath[: -len(".py")]
    if stem.startswith("src/"):
        stem = stem[len("src/"):]
    parts = stem.split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def _product_modules(touched: list[str]) -> list[tuple[str, str]]:
    """(relpath, dotted) for touched product modules; tests/ is excluded."""
    pairs: list[tuple[str, str]] = []
    for relpath in touched:
        if relpath.startswith(_TESTS_PREFIX):
            continue
        dotted = _dotted_module(relpath)
        if dotted is not None:
            pairs.append((relpath, dotted))
    return pairs


def _import_roots(root: Path) -> list[str]:
    """Import roots that make both src-layout and flat-root modules importable."""
    return [str(root / "src"), str(root)] if (root / "src").is_dir() else [str(root)]


def _last_error_line(stderr: str) -> str:
    for line in reversed(stderr.splitlines()):
        if line.strip():
            return line.strip()[:_MAX_LINE_CHARS]
    return "import exited non-zero with no output"


def _import_failure(root: Path, executable: str, dotted: str) -> str | None:
    """Last error line when `import <dotted>` fails; None when it imports.

    Importing runs module top-level code, so it runs behind the read-only workspace sandbox:
    a script-like module cannot rewrite the files being delivered. Raises OSError when the
    sandbox or interpreter cannot launch (the caller skips the check, never runs unsandboxed).
    """
    code = f"import sys; sys.path[:0] = {_import_roots(root)!r}; import {dotted}"
    command, sandbox_env = _sandboxed([executable, "-c", code], root, executable)
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            env=sandbox_env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_IMPORT_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"timed out after {_IMPORT_TIMEOUT_S}s"
    if completed.returncode == 0:
        return None
    return _last_error_line(completed.stderr or "")


def _import_failures(root: Path, executable: str, touched: list[str]) -> list[str] | None:
    """Failure descriptions for touched modules; None when the interpreter cannot launch."""
    failures: list[str] = []
    try:
        for relpath, dotted in _product_modules(touched):
            reason = _import_failure(root, executable, dotted)
            if reason is not None:
                failures.append(f"{dotted} ({relpath}): {reason}")
    except OSError:
        return None
    return failures


def _import_block(failures: list[str]) -> str | None:
    """Header plus at most _MAX_IMPORT_FAILURES lines; None when nothing failed."""
    if not failures:
        return None
    shown = failures[:_MAX_IMPORT_FAILURES]
    count = len(failures)
    header = f"Import check: {count} touched module{'s' if count != 1 else ''} failed to import:"
    lines = [header] + [f"- {item}" for item in shown]
    extra = count - len(shown)
    if extra > 0:
        lines.append(f"- (+{extra} more)")
    return _fit("\n".join(lines), _MAX_IMPORT_BLOCK_CHARS)


def _claim_first_done(root: Path, runtime: object | None) -> bool:
    """True exactly once per run: on the runtime when it accepts attributes, else per root."""
    if runtime is not None:
        if getattr(runtime, _RITUAL_SEEN_ATTR, False):
            return False
        try:
            setattr(runtime, _RITUAL_SEEN_ATTR, True)
            return True
        except (AttributeError, TypeError):
            pass
    key = str(root.resolve())
    if key in _RITUAL_SEEN_ROOTS:
        return False
    _RITUAL_SEEN_ROOTS.add(key)
    return True


def finish_ritual_receipt(root: Path | str, executable: str, runtime: object | None = None) -> str | None:
    """Import check plus impacted-suite receipt for the model's first done/submit in a run.

    Import failures come first (max 5 lines, clean modules are silent), then the impacted
    suite receipt in the remaining budget. Only the first call per run does work; later
    calls return None. Adds information only: never refuses. Never raises.
    """
    try:
        root_path = Path(root)
        from kernel_original_tests import original_test_refusal
        row = getattr(getattr(runtime, "owner", None), "task_row", {})
        if refusal := original_test_refusal(root_path, row):
            return refusal
        if not _claim_first_done(root_path, runtime):
            return None
        touched = touched_since_base(root_path)
        if touched is None:
            touched = [rel for rel in _workspace_py_files(root_path) if not rel.startswith(_TESTS_PREFIX)]
        block = _import_block(_import_failures(root_path, executable, touched) or [])
        suite = receipt_for_run(root_path, executable, runtime)
        parts: list[str] = []
        if block:
            parts.append(block)
        if suite:
            budget = _MAX_RECEIPT_CHARS - (len(block) + 1 if block else 0)
            parts.append(_fit(suite, budget))
        return "\n".join(parts) if parts else None
    except Exception:  # boundary guard: the ritual must never break a done
        _LOG.exception("impacted suite finish ritual failed")
        return None
