"""``stateframe run``: prepare a run directory, drive the engine child, report the outcome."""
from __future__ import annotations

import base64
import binascii
import builtins
import codecs
import hashlib
import json
import math
import os
import re
import secrets
import selectors
import shlex
import signal
import stat
import subprocess
import sys
import threading
import tempfile
import time
from contextlib import ExitStack, contextmanager, suppress
from copy import copy, deepcopy
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from functools import partial, wraps
from io import IncrementalNewlineDecoder
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, AbstractSet, Callable, Mapping, Protocol, Sequence, TextIO

from . import (_STARTUP_SPEC_KEY, _STARTUP_SWITCH, _startup_optimization_enabled,
               cache_metrics, outer_checks, outcomes, preflight, profiles, routes,
               storage_gc, test_interpreter, workcopy)
from .check_scripts import check_script_lines, check_scripts
from .test_runners import (DECLARED_TEST_SOURCE, declared_test_evidence, discover_check,
                            include_new_python, lock_initial_failing_tests, original_test_paths,
                            parse_command,
                            validate_patterns)
from .engine.kernel_original_tests import (ORIGINAL_TESTS_CHANGED, changed_capture_tests,
                                          original_test_refusal)
from .engine.kernel_plateau_stop import TERMINAL_REASON_CODE
from .engine.kernel_mutate_records import Journal
from .engine.kernel_prompt_accounting import ProviderCost
from .test_changes import inspect_test_changes
from . import resume as resume_module
from .endpoint import CHAT_SUFFIX, Endpoint, EndpointError, EndpointModelListingError, _is_loopback
from . import check_writes, generated_checks, task_acceptance_host
from .task_row import EDIT_SCOPE_WIDEN_CAP, build_row, editable_large_files, repo_relative, widened_scope_paths
from .engine import kernel_reason_log as _reason_log
from .engine.kernel_custom_tools import CustomToolError, load_tool_files
from .engine.kernel_mcp_tools import load_mcp_files, discover as discover_mcp
from .engine.kernel_tool_settings import ToolSettings
from . import instructions as project_instructions
from . import saved_work
from .skills import (Skill, SkillError, bundled_comparison_caption_selection, measured_skills_digest, resolve_skills,
                     skills_digest, verify_records)
from .state_dirs import private_directory
from .request_records import RequestRecordsError, list_request_records
from .storage_gc import _fsync_directory, _write_json_atomic
from . import best_checkpoint
# The candidate/checkpoint codecs are also loaded by the standalone engine.
from .best_checkpoint import workspace_engine_imports as _workspace_engine_imports
from ._own_tree import own_tree_command
from .delivery_verification import ExitDelivery as _ExitDelivery
from .delivery_verification import apply_checked_context as _apply_checked_context
from .delivery_verification import begin_incomplete_apply as _begin_incomplete_apply
from .delivery_verification import candidate_digest
from .delivery_verification import finish_incomplete_apply as _finish_incomplete_apply
from .delivery_verification import pytest_inventory_preserved as _pytest_inventory_preserved
from .delivery_verification import incomplete_apply_refusal as _incomplete_apply_refusal
from .delivery_verification import matches_retained_delivery as _matches_retained_delivery
from .delivery_verification import prior_incomplete_context as _prior_incomplete_context
from .delivery_verification import retained_delivery_files as _retained_delivery_files
from .delivery_verification import unapplied_reason as _unapplied_reason
from .delivery_verification import visible_input_apply_refusal as _visible_input_apply_refusal
from .delivery_verification import visible_input_check_row as _visible_input_check_row

from .engine.kernel_safe_paths import safe_expanduser, safe_home

if TYPE_CHECKING:
    from .config.resolver import Resolved
    from .endpoint import ProviderEpoch
    from .engine.kernel_execution_boundary import Boundary
    from .engine.kernel_hooks import HookSet
    from .run_capsule import Capsule

PACKAGE = Path(__file__).resolve().parent
ENGINE_DIR = PACKAGE / "engine"
CHILD = PACKAGE / "_child.py"
LOG_PREFIX = "[sf] "
PROBLEMS_FILE = "problems.jsonl"
_PROBLEM_LINE_PREFIXES = ("[stateframe] ERROR", "[stateframe] WARN")
# Environment the engine child inherits from the parent; everything else is dropped.
PASS_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "USER", "LOGNAME", "SHELL",
            "SYSTEMROOT", "TERM")
# Documented user settings the engine child reads directly; copied into the child environment when set.
# LLAMA_CPP_TOKENIZE_URL: token counting against a co-located llama.cpp /tokenize (kernel_request_diet).
USER_ENV = ("LLAMA_CPP_TOKENIZE_URL",)
# The engine child's test interpreter (absolute path); the engine's test_python() helper reads exactly this key.
TEST_PYTHON_ENV = "STATEFRAME_TEST_PYTHON"
SCHEDULE_WITNESS_ENV = "STATEFRAME_SCHEDULE_WITNESS"
REQUIRED_TEST_LEDGER_ENV = "STATEFRAME_REQUIRED_TEST_LEDGER"
RUNNER_HOME_IDENTITY_ENV = "STATEFRAME_RUNNER_HOME_IDENTITY"
_STARTUP_HOME_IDENTITY_UNSET = object()
_DEFAULT_PROVIDER_EPOCH = object()
# Engine checkpoint switches the runner copies into the run's environment (kernel_checkpoint).
CHECKPOINT_ENV = {"STATEFRAME_CHECKPOINT": "save", "STATEFRAME_CHECKPOINT_EVERY": "1",
                  "STATEFRAME_CHECKPOINT_KEEP": "2",
                  "STATEFRAME_CHECKPOINT_MIN_FREE_BYTES": ""}


class _SkillAdmissionMeter(Protocol):
    def measure(self, body: Mapping[str, object]) -> tuple[int, str]: ...


def _admit_skill_settings(
        selected: Sequence[Skill], records: list[dict[str, object]], endpoint: str | None,
        meter: _SkillAdmissionMeter, *, write_figures_sentence: bool,
        auth_key: str | None = None, generation_endpoint: str | None = None,
) -> tuple[dict[str, object], bool]:
    """Drop only optional F094 catalog guidance when it would exceed skill admission."""
    from .engine.kernel_skills import MAX_CATALOG_TOKENS, SkillRuntime, measure_admission

    effective = write_figures_sentence
    measurements = measure_admission(selected, records, meter,
                                     write_figures_sentence=effective)
    catalog = measurements["catalog"]
    if (effective and isinstance(catalog, Mapping)
            and type(catalog.get("tokens")) is int
            and catalog["tokens"] > MAX_CATALOG_TOKENS):
        effective = False
        measurements = measure_admission(selected, records, meter, write_figures_sentence=False)
    digest = measured_skills_digest(records, measurements)
    SkillRuntime(records, digest, endpoint, measurements,
                 auth_key=auth_key, generation_endpoint=generation_endpoint,
                 write_figures_sentence=effective)
    return measurements, effective


def checkpoint_env(profile_env=None):
    """Checkpoint switches for the run, or none when the engine has no checkpoint kernel.

    An engine refuses STATEFRAME settings it does not consume, so a product/engine mismatch must
    degrade to no checkpoints (resume then replays), never to a failed run.
    """
    if not (ENGINE_DIR / "kernel_checkpoint.py").is_file():
        return {}
    # Precedence: ambient environment, then the profile, then the release default.
    profile_env = profile_env or {}
    # An empty ambient value (`STATEFRAME_CHECKPOINT= stateframe run`) counts as unset, never as "off".
    return {key: os.environ.get(key, "").strip() or profile_env.get(key, default)
            for key, default in CHECKPOINT_ENV.items()}


def edit_scope_widened(spec: dict) -> bool:
    """Whether the run was started with opt-in edit scope widening."""
    value = str((spec.get("environment") or {}).get("STATEFRAME_EDIT_SCOPE_WIDEN", "")).strip().lower()
    return value == "on"


def _widen_admissions(run_dir: Path, baseline: dict[str, str]) -> list[str]:
    """Read the sole durable engine journal in admission order, failing closed."""
    from .engine.kernel_journal_store import journal_paths, open_journal

    journals = journal_paths(run_dir / "worker" / "measurement-runs")
    if len(journals) != 1:
        raise RunError("edit scope admission journal is missing or ambiguous")
    admitted: list[str] = []
    try:
        with open_journal(journals[0]) as source:
            for line in source:
                record = json.loads(line)
                if record.get("kind") != "scope_widen":
                    continue
                path, digest = record.get("path"), record.get("pre_edit_sha256")
                if (not isinstance(path, str) or not isinstance(digest, str)
                        or digest != baseline.get(path) or path in admitted
                        or len(admitted) >= EDIT_SCOPE_WIDEN_CAP):
                    raise RunError("invalid edit scope admission")
                admitted.append(path)
    except (OSError, UnicodeError, ValueError, AttributeError) as error:
        raise RunError(f"cannot verify edit scope admissions: {error}") from error
    return admitted


def _widen_hook_paths(spec: dict) -> frozenset[str]:
    hooks = spec.get("hooks")
    if not hooks:
        return frozenset()
    from .engine.kernel_hooks import HookSet
    pinned = {key: hooks[key] for key in ("files", "definitions", "digest", "bundle_manifest")}
    return HookSet.from_spec(pinned).protected_repo_paths(Path(spec["repo"]))


def _admitted_candidate_paths(run_dir: Path, spec: dict, work: workcopy.WorkCopy,
                              candidate: dict[str, bytes | None]) -> list[str]:
    row = spec["public_row"]
    if row.get("scoped_edits") is not True:
        return []
    declared = set(row["files"])
    changed = [path for path, data in candidate.items()
               if path in work.baseline and path not in declared
               and (data is None or hashlib.sha256(data).hexdigest() != work.baseline[path])]
    if not changed:
        return []
    admissions = _widen_admissions(run_dir, work.baseline)
    hook_paths = _widen_hook_paths(spec)
    allowed = widened_scope_paths(row, admissions, work.baseline, hook_paths=hook_paths)
    if allowed != admissions:
        raise RunError("edit scope journal contains an inadmissible path")
    if not set(changed) <= set(allowed):
        raise RunError("sealed candidate contains an unadmitted edit outside scope")
    for path in changed:
        with workcopy._parent_fd(work.copy, path) as parent:
            name = Path(path).name
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                         dir_fd=parent)
            with os.fdopen(fd, "rb") as source:
                identity = os.fstat(source.fileno())
                if not stat.S_ISREG(identity.st_mode) or identity.st_nlink != 1:
                    raise RunError(f"widened candidate source is not an isolated file: {path}")
                current = source.read()
            live = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if ((live.st_dev, live.st_ino) != (identity.st_dev, identity.st_ino)
                    or hashlib.sha256(current).hexdigest() != work.baseline[path]):
                raise RunError(f"widened candidate source changed before host apply: {path}")
    return allowed


def _dropped_existing_candidate_paths(work: workcopy.WorkCopy,
                                      candidate: dict[str, bytes | None],
                                      declared: set[str]) -> list[str]:
    """Find changed baseline files that apply_files would silently omit."""
    return sorted(path for path, data in candidate.items()
                  if path in work.baseline and path not in declared
                  and (data is None or hashlib.sha256(data).hexdigest() != work.baseline[path]))


def _dropped_discovery_candidate_paths(work: workcopy.WorkCopy, row: dict,
                                       candidate: dict[str, bytes | None],
                                       declared: set[str]) -> list[str]:
    """Find changed paths that empty discovery authority did not admit."""
    if row.get("scope_source") != "discovery":
        return []
    dropped = []
    for path, data in candidate.items():
        if path in declared:
            continue
        baseline_digest = work.baseline.get(path)
        changed = (data is not None if baseline_digest is None else
                   data is None or hashlib.sha256(data).hexdigest() != baseline_digest)
        if changed:
            dropped.append(path)
    return sorted(dropped)


_fresh_resume_workcopy = resume_module.fresh_workcopy


MUTATION_CANDIDATE_CONFLICT = "mutation_candidate_conflict"


def _committed_mutation_effects(run_dir: Path) -> dict[str, tuple[set[str | None], bytes | None, str | None]]:
    """Per path whose last journaled effect is EFFECT_COMMITTED: (prior states, postimage, post digest).

    Prior states are every digest the path held before the latest commit (the first preimage and
    any intermediate committed postimages); None stands for an absent file. Bytes come from the
    same journal evidence resume uses. Without a mutation journal this reads nothing.
    """
    if not (run_dir / "mutations" / "journal.jsonl").is_file():
        return {}
    from .engine.kernel_mutate_records import Journal

    journal = Journal(run_dir)
    last: dict[str, tuple[str, dict]] = {}
    history: dict[str, set[str | None]] = {}
    for row in journal.events():
        kind = row.get("kind")
        if not isinstance(kind, str) or not kind.startswith("EFFECT_") or not isinstance(row.get("files"), list):
            continue
        for item in row["files"]:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise RunError("committed mutation evidence is invalid")
            last[item["path"]] = (kind, item)
            if kind == "EFFECT_COMMITTED":
                history.setdefault(item["path"], set()).add(item.get("pre_sha256"))
    effects: dict[str, tuple[set[str | None], bytes | None, str | None]] = {}
    for path, (kind, item) in last.items():
        if kind != "EFFECT_COMMITTED":
            continue
        workcopy._relative_parts(path)
        digest, blob = item.get("post_sha256"), item.get("post_blob")
        if digest is None:
            if blob is not None:
                raise RunError("committed mutation deletion evidence is invalid")
            data = None
        else:
            if not isinstance(digest, str) or blob != digest:
                raise RunError("committed mutation blob reference is invalid")
            try:
                data = journal.get_blob(blob)
            except (OSError, ValueError) as error:  # RecordError: missing or tampered evidence
                raise RunError(f"committed mutation postimage evidence is invalid: {error}") from error
            if hashlib.sha256(data).hexdigest() != digest:
                raise RunError("committed mutation postimage digest differs")
        effects[path] = (history[path] - {digest}, data, digest)
    return effects


def _final_delivery_import_checkpoint_paths(
        run_dir: Path, candidate: dict[str, bytes | None]) -> set[str]:
    """Paths still carrying the exact bytes of the latest import-checkpoint restore."""
    folder = run_dir / "worker" / "candidates"
    if not folder.is_dir() or folder.is_symlink():
        return set()
    captures = sorted(
        (path for path in folder.glob("*.json")
         if re.fullmatch(r"\d{4,}\.json", path.name)),
        key=lambda path: int(path.stem),
    )
    if not captures:
        return set()
    marker = captures[-1].with_name(f"{captures[-1].stem}.final-import.json")
    try:
        if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > (1 << 20):
            return set()
        record = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, RecursionError):
        return set()
    if (not isinstance(record, Mapping)
            or record.get("schema") != "stateframe-final-delivery-import-checkpoint/1"
            or not isinstance(record.get("checkpoint_id"), str)):
        return set()
    protected: set[str] = set()
    file_hashes = record.get("file_hashes")
    if isinstance(file_hashes, Mapping):
        for raw_path, expected in file_hashes.items():
            if not isinstance(raw_path, str) or not isinstance(expected, str):
                continue
            relative = Path(raw_path)
            if (relative.is_absolute() or relative.as_posix() != raw_path
                    or any(part in {".", ".."} for part in relative.parts)
                    or re.fullmatch(r"[0-9a-f]{64}", expected) is None):
                continue
            current = candidate.get(raw_path)
            if isinstance(current, bytes) and hashlib.sha256(current).hexdigest() == expected:
                protected.add(raw_path)
    deleted = record.get("deleted_files")
    if isinstance(deleted, list):
        for raw_path in deleted:
            if not isinstance(raw_path, str):
                continue
            relative = Path(raw_path)
            if (relative.is_absolute() or relative.as_posix() != raw_path
                    or any(part in {".", ".."} for part in relative.parts)):
                continue
            if raw_path in candidate and candidate[raw_path] is None:
                protected.add(raw_path)
    return protected


def _keep_committed_mutation_effects(run_dir: Path, candidate: dict[str, bytes | None]
                                     ) -> tuple[dict[str, bytes | None], set[str]]:
    """Stop the sealed candidate from reverting committed mutation edits at finish.

    The DoneSeal candidate never sees mutation effects, so a file a mutation committed still
    carries its preimage there. For each such path in the candidate: preimage (or any earlier
    committed state) -> keep the postimage; postimage -> no-op; anything else means the model
    edited the file too, which is journaled as a typed conflict and the postimage is kept.
    Returns the candidate to apply and the paths whose postimage it now carries.
    """
    effects = _committed_mutation_effects(run_dir)
    if not effects:
        return candidate, set()
    from .engine.kernel_mutate_records import Journal

    result = dict(candidate)
    kept: set[str] = set()
    restored_checkpoint_paths = _final_delivery_import_checkpoint_paths(run_dir, candidate)
    for path, (prior, post, post_digest) in sorted(effects.items()):
        if path not in candidate:
            continue
        if path in restored_checkpoint_paths:
            continue
        data = candidate[path]
        digest = None if data is None else hashlib.sha256(data).hexdigest()
        if digest == post_digest:
            continue
        if digest not in prior:
            Journal(run_dir).append(MUTATION_CANDIDATE_CONFLICT, path=path, candidate_sha256=digest,
                                    post_sha256=post_digest)
        result[path] = post
        kept.add(path)
    return result, kept


DELIVERY_REFUSED = "DELIVERY_REFUSED"
CANDIDATE_CHECKS_STALE_ERROR = "candidate changed while host checks ran; checks are stale"
TASK_SCOPE_ERROR = "sealed candidate changed files outside the task's file scope"


def _apply_sealed_candidate(work: workcopy.WorkCopy, candidate: dict[str, bytes | None],
                            declared: set[str], printer, *,
                            dropped_paths: list[str] | None = None,
                            discovery_scope: bool = False,
                            ) -> tuple[list[str], list[str], str | None]:
    """Apply the in-scope part of a sealed candidate and report what was refused.

    Returns (written, dropped_paths, candidate_error). Out-of-scope changes to existing baseline files
    are never applied, but the in-scope edits still are: refusing the whole candidate loses work.
    A non-empty candidate_error keeps verification unaccepted, the exit at 2 and --in-place unapplied.
    Exceptions propagate to the caller.
    """
    if dropped_paths is None:
        dropped_paths = _dropped_existing_candidate_paths(work, candidate, declared)
    if not dropped_paths:
        return workcopy.apply_files(work, candidate, declared=declared), [], None
    printer("warning: candidate changes outside edit scope were dropped: " + ", ".join(dropped_paths))
    in_scope = {path: data for path, data in candidate.items() if path not in dropped_paths}
    written = workcopy.apply_files(work, in_scope, declared=declared)
    error = ("sealed candidate contains paths outside edit scope"
             if discovery_scope and any(path not in work.baseline for path in dropped_paths) else
             "sealed candidate changed existing files outside edit scope")
    return written, dropped_paths, error


def _refuse_submitted_delivery(summary: dict) -> None:
    """Refuse SUBMITTED when delivery failed or its host-check evidence is stale.

    engine_terminal stays untouched for forensics. Call after exit_code/succeeded are computed so the
    exit code logic is unchanged.
    """
    if not summary.get("candidate_error") or summary.get("engine_result") != "SUBMITTED":
        return
    if summary["candidate_error"] == CANDIDATE_CHECKS_STALE_ERROR:
        reason_code = "CHECKS_STALE"
    elif summary.get("candidate_paths_dropped"):
        reason_code = "CANDIDATE_OUT_OF_SCOPE"
    else:
        reason_code = "CANDIDATE_NOT_DELIVERED"
    summary["delivery_refusal"] = {
        "engine_result": "SUBMITTED",
        "reason_code": reason_code,
        "detail": summary["candidate_error"],
    }
    summary["engine_result"] = DELIVERY_REFUSED


def _out_of_task_scope_paths(candidate: dict[str, bytes | None], scope: set[str],
                             baseline: dict[str, str]) -> set[str]:
    """Compare the sealed bytes (or absence) with the immutable baseline."""
    return {
        path for path, data in candidate.items() if path not in scope
        and (None if data is None else hashlib.sha256(data).hexdigest()) != baseline.get(path)
    }


def _kept_edit_lines(summary: dict, work: workcopy.WorkCopy) -> list[str]:
    """Which file kept the result from being accepted, where the edit is and how to apply it."""
    if summary["delivery_refusal"]["reason_code"] != "CANDIDATE_OUT_OF_SCOPE":
        return []
    names = summary["candidate_paths_dropped"]
    shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    lines = [f"{shown} changed during the run, but not through an edit in the edit scope or a test run alone. "
             "That is why the result was not accepted. Your own files are as they were."]
    diff = Path(summary["run_dir"]) / "final.diff"
    if summary.get("files_changed") and not summary.get("final_diff_error") and diff.is_file() and diff.stat().st_size:
        # Not `git -C`: the output filter for secrets hides what follows a -C option.
        lines.append(f"The edit of {', '.join(summary['files_changed'][:5])} is kept in {diff}. It has not been checked "
                     f"on its own. To apply it: cd {shlex.quote(str(work.original))} && "
                     f"{shlex.join(['git', 'apply', str(diff)])}")
    return lines


def checkpoint_resume_off(spec: dict) -> bool:
    """An explicit current or recorded opt-out blocks restore and all later saves."""
    current = os.environ.get("STATEFRAME_CHECKPOINT", "").strip().lower()
    recorded = str(spec.get("environment", {}).get("STATEFRAME_CHECKPOINT", "")).strip().lower()
    return current in {"off", "0"} or recorded in {"off", "0"}


class RunError(RuntimeError):
    pass


class CheckCleanupUnverified(RunError):
    """A check may still have running processes, so its result does not count."""


def _undelivered_inputs(terminal: object) -> tuple[list[str], str]:
    """The files the tests read that are not delivered, and the sentence that says so."""
    labels = terminal.get("labels") if isinstance(terminal, dict) else None
    paths = labels.get("undelivered_test_inputs") if isinstance(labels, dict) else None
    if not isinstance(paths, list) or not paths:
        return [], ""
    return paths, ("the tests read files that are not part of the delivered change: " + ", ".join(paths[:5])
                   + (f" and {len(paths) - 5} more" if len(paths) > 5 else ""))


def _cleanup_refusal(error: CheckCleanupUnverified, run_dir: Path, repo: Path, *,
                     submitted: bool, undelivered: str = "") -> CheckCleanupUnverified:
    """The refusal of a finished run, with where its change is and how to use it."""
    diff = run_dir / "final.diff"
    # Not `git -C`: the output filter for secrets hides what follows a -C option.
    command = f"cd {shlex.quote(str(repo))} && {shlex.join(['git', 'apply', str(diff)])}"
    return CheckCleanupUnverified(
        f"{error}\nYour project was not changed. The change is saved in {diff}\n"
        "If a process named above still runs, end it. Then apply the change and run your check yourself:\n"
        f"  {command}\n"
        + (f"Your check may fail then: {undelivered}\n" if undelivered else "")
        + ("The run had submitted its result, so it cannot be resumed." if submitted else
           f"Or continue the run: {shlex.join(['stateframe', 'resume', str(run_dir)])}"))


def _required_test_ledger_enabled() -> bool:
    value = os.environ.get(REQUIRED_TEST_LEDGER_ENV, "on")
    if value not in {"off", "on"}:
        raise RunError(f"{REQUIRED_TEST_LEDGER_ENV} must be exactly 'off' or 'on'")
    return value == "on"


def _required_test_ledger_reason(prefix: str, error: BaseException | None = None) -> str:
    detail = f"{prefix}: {type(error).__name__}" if error is not None else prefix
    return " ".join(detail.split())[:160]


def _new_required_test_ledger(enabled: bool):
    if not enabled:
        return None, None
    try:
        from .engine.kernel_required_tests import RequiredTests
        return RequiredTests(), None
    except Exception as error:  # noqa: BLE001 - optional reporting never stops a run
        return None, _required_test_ledger_reason("ledger unavailable", error)


def _required_test_has_observation(ledger, kind: str) -> bool:
    try:
        return bool(ledger.has_observation(kind))
    except Exception:  # noqa: BLE001 - advisory bookkeeping never stops a run
        return False


def _observe_required_test_run(ledger, kind: str, check: dict[str, object], *,
                               reasons: dict[str, str] | None = None):
    if ledger is None:
        return None, None
    report = check.get("required_test_report")
    complete = isinstance(report, dict) and report.get("complete") is True
    outcomes = report.get("outcomes") if isinstance(report, dict) else None
    reason = None
    if not complete:
        raw_reason = check.get("required_test_report_reason")
        reason = _required_test_ledger_reason(
            raw_reason if isinstance(raw_reason, str) and raw_reason else "pytest report is incomplete")
    try:
        ledger.observe(kind, complete=complete,
                       outcomes=outcomes if isinstance(outcomes, dict) else {})
    except Exception as error:  # noqa: BLE001 - malformed optional evidence is unknown, never fatal
        reason = _required_test_ledger_reason("ledger evidence was rejected", error)
        if reasons is not None:
            if _required_test_has_observation(ledger, kind):
                reasons.pop(kind, None)
            else:
                reasons[kind] = reason
        return ledger, reason
    if reasons is not None:
        if complete or _required_test_has_observation(ledger, kind):
            reasons.pop(kind, None)
        elif reason is not None:
            reasons[kind] = reason
    return ledger, reason


def _required_test_ledger_summary(
        ledger, reason: str | dict[str, str] | None) -> dict[str, object]:
    try:
        report = (ledger.report() if ledger is not None else
                  {"missing": [], "failed": [], "passed": [], "state": "unknown"})
        if (not isinstance(report, dict) or set(report) != {"missing", "failed", "passed", "state"}
                or report.get("state") not in {"unknown", "ok", "regressed"}
                or any(not isinstance(report[name], list)
                       or any(not isinstance(item, str) for item in report[name])
                       for name in ("missing", "failed", "passed"))):
            raise ValueError("ledger report has an invalid shape")
    except Exception as error:  # noqa: BLE001 - advisory reporting never stops a run
        report = {"missing": [], "failed": [], "passed": [], "state": "unknown"}
        fallback = _required_test_ledger_reason("ledger report was rejected", error)
        if isinstance(reason, dict):
            reason = {**reason, "ledger": fallback}
        elif reason is None:
            reason = fallback
    if report["state"] == "unknown":
        if isinstance(reason, dict):
            details = [f"{kind}: {_required_test_ledger_reason(reason[kind])}"
                       for kind in ("baseline", "current", "ledger") if reason.get(kind)]
            report["reason"] = "; ".join(details) or "no complete baseline and current check reports"
        elif reason is not None:
            report["reason"] = _required_test_ledger_reason(reason)
        else:
            report["reason"] = "no complete baseline and current check reports"
    return report


class HookContainmentRunError(RunError):
    """Hook containment failed after the run directory was created."""


class HookRefusedRunError(RunError):
    """A runner gating hook refused the prompt before the engine started."""

    def __init__(self, message: str, *, result: str):
        super().__init__(message)
        self.result = result


class RunDeadlineExceeded(RunError):
    """An absolute deadline, never a recoverable candidate materialization error."""


def _validate_timeout(timeout_s: float | None) -> None:
    """None means no time limit (the default); a user-set limit must be finite and positive."""
    if timeout_s is None:
        return
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise RunError("--timeout must be finite and positive")


def _remaining(options: RunOptions) -> float:
    if options._deadline is not None:
        remaining = options._deadline - time.monotonic()
    elif options.timeout_s is not None:
        remaining = options.timeout_s
    else:
        return math.inf  # no time limit: the run goes until the engine finishes or Ctrl-C
    if remaining <= 0:
        raise RunDeadlineExceeded("run deadline exhausted; partial artifacts remain in the run directory")
    return remaining


# The engine stops its model loop at its own wall, then seals, stores and exports the submission.
# That wall used to equal the run deadline, so the hard kill (and SIGALRM) landed at the same
# instant and the engine never got to finalize (no engine_end, no engine-result.json). The engine
# wall is now the run deadline minus a finalize reserve, and the hard kill stays at the run
# deadline: the reserve is the window in which the engine seals and exports.
#
# An engine that is stalled at its own wall (engine_watchdog: no work at all for a full stall
# window) is stopped there instead, so the host has the reserve to deliver: select the last green
# capture, check it, apply it and write the records. A working engine is never stopped early.
ENGINE_FINALIZE_GRACE_S = 120.0
# Delivery after an early stop ends this long before the run deadline: a host check is cut here,
# leaving time for its cleanup grace (outer_checks.HELPER_CLEANUP_GRACE) and the run records.
DELIVERY_RECORD_MARGIN_S = 10.0


def _finalize_reserve(budget_s: float) -> float:
    # Scales with the budget (10%, at most 120 s) so tiny limits stay tight.
    return min(ENGINE_FINALIZE_GRACE_S, 0.1 * max(0.0, budget_s))


def _kill_deadline(engine_deadline: float, run_deadline: float | None, budget_s: float) -> float:
    return min(engine_deadline + _finalize_reserve(budget_s),
               run_deadline if run_deadline is not None else math.inf)


def _engine_wall(now: float, remaining: float, run_deadline: float | None) -> tuple[float, float]:
    """Return (engine_deadline, kill_at) as monotonic times; both infinite when no limit is set.

    engine_deadline = run deadline - finalize reserve; kill_at is the run deadline. Single source
    for the engine wall env, the attempt deadline and the watchdog so they cannot drift.
    """
    if not math.isfinite(remaining):
        return math.inf, math.inf
    run_end = min(now + remaining, run_deadline if run_deadline is not None else math.inf)
    engine_deadline = run_end - _finalize_reserve(remaining)
    return engine_deadline, _kill_deadline(engine_deadline, run_end, remaining)


@contextmanager
def _wall_deadline(options: RunOptions):
    """Bound synchronous copy/finalization as well as subprocess phases on POSIX.

    CLI and chat execute on the main thread. Refuse callers where a synchronous
    filesystem operation cannot be interrupted instead of promising a false limit.
    """
    if options.timeout_s is None:
        yield  # no time limit: no process alarm at all
        return
    if threading.current_thread() is not threading.main_thread():
        raise RunError("run deadline requires the main thread")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RunError("run deadline cannot replace an existing process alarm")

    def expired(signum, frame):
        raise RunDeadlineExceeded("run deadline exhausted; partial artifacts remain in the run directory")

    options._run_limit_ended = False
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, _remaining(options))
        yield
        if not options._run_limit_ended:
            _remaining(options)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _stopped_stalled(options: RunOptions) -> bool:
    """True when the watchdog stopped this attempt's engine early (no observable work)."""
    return (options._engine_stop or {}).get("cause") == "no_work"


def _delivery_deadline(options: RunOptions) -> float | None:
    """End of the host's delivery after an early stop: the run deadline minus the record margin.

    The run alarm stays armed for the run deadline itself, so the process always exits by then.
    """
    return None if options._deadline is None else options._deadline - DELIVERY_RECORD_MARGIN_S


def _check_not_started(command: object, left_s: float) -> dict[str, object]:
    return {"command": command, "exit_code": None, "passed": None, "not_started": True,
            "tail": (f"check not started: {max(0.0, left_s):.1f} s were left before the run deadline, "
                     f"within the {DELIVERY_RECORD_MARGIN_S:.0f} s kept for the run records")}


def _check_cut(after: dict[str, object] | None, command: object, seconds: float,
               digest: str) -> dict[str, object]:
    """Record a check stopped at the run deadline: it ran, its result is unknown."""
    head = (f"check cut at the delivery deadline ({DELIVERY_RECORD_MARGIN_S:.0f} s before the run "
            f"deadline) after {seconds:.1f} s; its result is unknown and nothing is applied on its "
            "strength")
    record = dict(after) if after is not None else {"command": command}
    tail = str(record.get("tail") or "")
    record.update(exit_code=None, passed=False, candidate_sha256=digest, execution_complete=False,
                  termination_reason="user_deadline", cut_at_deadline_after_s=round(seconds, 1),
                  tail=head + ("\n" + tail if tail else ""))
    return record


def _session_end_skip(options: RunOptions, hooks_spec: object) -> dict[str, object] | None:
    """After an early stop, skip session_end hooks that could outlast the delivery deadline."""
    deadline = _delivery_deadline(options)
    if not _stopped_stalled(options) or deadline is None:
        return None
    from .engine.kernel_hooks import HookConfigError
    from .hook_host import hooks_from_spec

    try:
        hooks, _ = hooks_from_spec(hooks_spec)
    except HookConfigError:
        return None  # the hook runner reports an invalid spec itself
    # Each hook may run its own timeout plus the execution wrapper's 10 s.
    needed = sum(hook.timeout + 10 for hook in hooks.for_event("session_end"))
    left = deadline - time.monotonic()
    if not needed or needed <= left:
        return None
    return {"reason": "engine stopped early; the session_end hooks could outlast the run deadline",
            "left_s": round(max(0.0, left), 1), "needed_s": needed}


def _track_supplied_fields(cls):
    """Keep explicit host options distinguishable from dataclass defaults."""
    init = cls.__init__
    positional = tuple(item.name for item in fields(cls) if item.init and not item.kw_only)

    @wraps(init)
    def initialize(self, *args, **kwargs):
        init(self, *args, **kwargs)
        object.__setattr__(self, "_supplied_fields", frozenset(positional[:len(args)]).union(kwargs))

    cls.__init__ = initialize
    return cls


_track_supplied_fields(ToolSettings)


@_track_supplied_fields
@dataclass
class RunOptions:
    repo: Path
    task: str
    endpoint: Endpoint | None
    max_turns: int | None = None  # None: the profile's REACT_STEPS
    test_cmd: str | None = None
    check_cmd: str | None = None
    check_source: str | None = None
    runner_kind: str = "auto"
    protected_test_globs: list[str] = field(default_factory=list)
    protect_tests: str | None = None
    checks: list[str] = field(default_factory=list)
    _checks_discovered: bool = field(default=False, init=False, repr=False)
    edit_paths: list[str] = field(default_factory=list)
    target: str | None = None
    run_dir: Path | None = None
    _resolved_run_dir: Path | None = field(default=None, init=False, repr=False)
    _session_context: str = field(default="", init=False, repr=False)
    # Set only for a run that continues a stopped one (run_continuation).
    _capsule: Capsule | None = field(default=None, init=False, repr=False)
    _stateframe_home_identity: dict[str, int | str] | None = field(default=None, init=False,
                                                                     repr=False)
    in_place: bool = False
    on_incomplete: str = field(default="auto", kw_only=True)
    profile: str = profiles.DEFAULT
    parallel_mode: str = "off"
    parallel_slots: str | None = None
    parallel_cli: dict[str, int] = field(default_factory=dict)
    python: str = sys.executable  # the ENGINE's interpreter
    # The interpreter for the repository's tests (test_interpreter.choose). python_explicit marks a
    # user-passed --python, which keeps its old meaning of engine AND tests.
    test_python: str | None = None
    python_explicit: bool = False
    _test_python: str | None = field(default=None, init=False, repr=False)
    # The exact interpreter path whose contained startup probe already imported pytest this run.
    _pytest_proven: str | None = field(default=None, init=False, repr=False)
    keep_checkpoints: bool = False  # --keep-checkpoints / STATEFRAME_KEEP_CHECKPOINTS=1
    keep_run_env: bool = False  # --keep-run-env / STATEFRAME_KEEP_RUN_ENV=on
    allow_source_tree: bool = False
    mutations: str | None = None
    mutation_network: str = "none"
    mutation_domains: list[str] = field(default_factory=list)
    mutation_write: list[str] = field(default_factory=list)
    mutation_read: list[str] = field(default_factory=list)
    mutation_retain: str = "run"
    mutation_audit: str = "source"
    mutation_hooks: list[str] = field(default_factory=list)
    _context_tokens: int = field(default=65_536, init=False, repr=False)
    _prompt_budget: int = field(default=33_344, init=False, repr=False)
    _context_env: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _context_display: str = field(default="default", init=False, repr=False)
    _provider_context: dict[str, object] | None = field(default=None, init=False, repr=False)
    slot: int | None = None
    timeout_s: float | None = None  # None: no time limit (the product default)
    quiet: bool = False
    # --log-level: error|warn|info|debug; None = STATEFRAME_LOG_LEVEL, else warn.
    log_level: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)
    _cache_slot: int | None = field(default=None, init=False, repr=False)
    _cache_slot_selection: str | None = field(default=None, init=False, repr=False)
    _cache_slot_reason: str | None = field(default=None, init=False, repr=False)
    _cache_slot_degraded: bool = field(default=False, init=False, repr=False)
    _run_slot_fd: int | None = field(default=None, init=False, repr=False)
    _capabilities: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _send1_wave4: bool | None = field(default=None, init=False, repr=False)
    _resuming: bool = field(default=False, init=False, repr=False)
    _cli_yolo: bool = field(default=False, repr=False)
    _execution_boundary: Boundary | None = field(default=None, init=False, repr=False)
    _accepted_execution_boundary: dict[str, object] | None = field(default=None, init=False, repr=False)
    _provider_epoch: ProviderEpoch | None = field(default=None, init=False, repr=False)
    # Environment for the repository's tests (engine checks and --test-cmd), e.g. test-only
    # settings a project needs to import. Declared to the engine as host task env keys.
    test_env: dict[str, str] = field(default_factory=dict)
    pytest_plugins: str | None = None  # "installed": let pytest load installed plugins
    tool_settings: ToolSettings = field(default_factory=ToolSettings)
    skills: tuple[str, ...] = ()
    trust_skill_tools: bool = False
    # "auto": the repo's AGENTS.md, else CLAUDE.md; "off": none; anything else: that file.
    instructions: str = project_instructions.DEFAULT_MODE
    hooks_files: tuple[Path, ...] = ()
    powerup_requests: tuple[str, ...] = ()
    powerup_sets: tuple[str, ...] = ()
    no_powerups: bool = False
    no_project_hooks: bool = False
    hooks_repo: Path | None = None
    project_hooks: HookSet | None = field(default=None, repr=False)
    project_hooks_digest: str | None = field(default=None, repr=False)
    project_hooks_resolved: bool = field(default=False, repr=False)
    shell_confirm: Callable[[str], bool] | None = field(default=None, repr=False)
    _deadline: float | None = field(default=None, init=False, repr=False)
    # How and when the watchdog stopped this attempt's engine; None when it ended on its own.
    _engine_stop: dict[str, object] | None = field(default=None, init=False, repr=False)
    # Kept only in this host process and set by drive after a real normal plateau exit.
    _normal_plateau_generation: tuple[int, int, int] | None = field(default=None, init=False, repr=False)
    _run_limit_ended: bool = field(default=False, init=False, repr=False)  # set when only the summary is left
    _stopped_by_user: bool = field(default=False, init=False, repr=False)  # Ctrl-C or SIGTERM ended this attempt
    route_cli: list[str] = field(default_factory=list)
    routes_file: Path | None = None
    _routes: routes.RouteTable | None = field(default=None, init=False, repr=False)
    _verified_route_models: set[tuple[str, str, str | None]] = field(
        default_factory=set, init=False, repr=False)
    _route_accounting: dict[str, object] | None = field(default=None, init=False, repr=False)
    _recorded_routes: object = field(default=None, init=False, repr=False)
    _recorded_route_default: dict[str, object] | None = field(default=None, init=False, repr=False)
    _provider_capabilities: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _provider_route_dialects: dict[str, dict[str, str]] = field(default_factory=dict,
                                                                  init=False, repr=False)
    config_path: Path | None = None
    config_user: bool = False
    reasoning_budget_tokens: int | None = None
    _configuration_checked: bool = field(default=False, init=False, repr=False)
    _configuration: dict | None = field(default=None, init=False, repr=False)
    _reasoning_budget_flags: dict[str, int] = field(default_factory=dict, repr=False)
    _reasoning_budgets: dict[str, dict] | None = field(default=None, init=False, repr=False)


TEST_ENV_KEY = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
# Never accepted as test env: they would steer the engine itself, not the tests.
TEST_ENV_FORBIDDEN_PREFIXES = ("STATEFRAME_", "KERNEL_", "REACT_", "DS_", "PILOT_")


def validate_test_env(test_env: dict[str, str]) -> dict[str, str]:
    for key in test_env:
        if not TEST_ENV_KEY.match(key) or key.startswith(TEST_ENV_FORBIDDEN_PREFIXES):
            raise RunError(f"--test-env {key}: must be an UPPER_CASE name and not an engine setting")
    return dict(test_env)


def default_run_dir(repo: Path) -> Path:
    """Outside the repository, so a run never writes anything into the user's tree."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    home = safe_home()
    state_root = (home if home is not None else
                  Path(tempfile.gettempdir()) / f"stateframe-{getattr(os, 'getuid', lambda: 'unknown')()}")
    return state_root / ".stateframe" / "runs" / f"{repo.resolve().name}-{stamp}"


def _resolved_run_dir(options: RunOptions) -> Path:
    if options._resolved_run_dir is None:
        candidate = options.run_dir or default_run_dir(options.repo)
        options._resolved_run_dir = Path(os.path.realpath(candidate))
    return options._resolved_run_dir


def _path_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolved_stateframe_home(run_dir: Path, configured_home: str | None = None) -> Path | None:
    selected = configured_home or os.environ.get("STATEFRAME_HOME")
    relative_root = run_dir if configured_home else Path.cwd()
    try:
        if selected:
            state_home = storage_gc.safe_expanduser(Path(selected))
            if not state_home.is_absolute():
                state_home = relative_root / state_home
        else:
            state_home = storage_gc.stateframe_home()
        return Path(os.path.realpath(state_home))
    except (OSError, RuntimeError, ValueError) as error:
        if selected:
            raise RunError(
                "STATEFRAME_HOME_BOUNDARY: STATEFRAME_HOME could not be resolved"
            ) from error
        return None


def _validate_stateframe_home_paths(run_dir: Path, repo: Path,
                                    *, configured_homes: tuple[str, ...] = (),
                                    recorded_home: str | None = None) -> None:
    homes = [_resolved_stateframe_home(run_dir)]
    homes.extend(_resolved_stateframe_home(run_dir, value) for value in configured_homes if value)
    if recorded_home:
        homes.append(_resolved_stateframe_home(run_dir, recorded_home))

    resolved_run = Path(os.path.realpath(run_dir))
    resolved_repo = Path(os.path.realpath(repo))
    for resolved_home in homes:
        if (resolved_home is not None
                and (_path_within(resolved_home, resolved_run)
                     or _path_within(resolved_home, resolved_repo))):
            raise RunError(
                "STATEFRAME_HOME_BOUNDARY: STATEFRAME_HOME must resolve outside the run directory "
                "and repository"
            )


def _validate_stateframe_home_boundary(options: RunOptions) -> None:
    profile_environment = profiles.recorded_switches(options.profile, options._configuration)
    configured_homes = tuple(
        value for value in (profile_environment.get("STATEFRAME_HOME"),
                            options.extra_env.get("STATEFRAME_HOME"))
        if isinstance(value, str) and value
    )
    _validate_stateframe_home_paths(
        _resolved_run_dir(options), options.repo, configured_homes=configured_homes,
    )


def _stateframe_home_at_start(options: RunOptions) -> Path:
    run_dir = _resolved_run_dir(options)
    ambient = os.environ.get("STATEFRAME_HOME")
    if ambient:
        home = _resolved_stateframe_home(run_dir)
    else:
        profile_environment = profiles.recorded_switches(options.profile, options._configuration)
        configured = (options.extra_env["STATEFRAME_HOME"]
                      if "STATEFRAME_HOME" in options.extra_env
                      else profile_environment.get("STATEFRAME_HOME"))
        home = _resolved_stateframe_home(
            run_dir, configured if isinstance(configured, str) else None,
        )
    if home is None:
        raise RunError("STATEFRAME_HOME_IDENTITY_UNAVAILABLE")
    return home


def _capture_stateframe_home_identity(options: RunOptions) -> dict[str, int | str]:
    from .engine import kernel_request_auth_identity

    home = _stateframe_home_at_start(options)
    try:
        identity = kernel_request_auth_identity.protected_home_identity(home, initialize=True)
    except (OSError, ValueError, RuntimeError) as error:
        raise RunError("STATEFRAME_HOME_IDENTITY_UNAVAILABLE") from error
    options._stateframe_home_identity = identity
    return identity


def _verify_stateframe_home_identity(options: RunOptions, home: Path | None = None) -> None:
    from .engine import kernel_request_auth_identity

    expected = options._stateframe_home_identity
    if expected is None:
        raise RunError("STATEFRAME_HOME_IDENTITY_CHANGED")
    current_home = home or _stateframe_home_at_start(options)
    try:
        current = kernel_request_auth_identity.protected_home_identity(current_home)
        if current != expected:
            raise ValueError("home identity changed")
        _validate_stateframe_home_paths(
            _resolved_run_dir(options), options.repo, recorded_home=str(current_home),
        )
    except (OSError, ValueError, RuntimeError, RunError) as error:
        raise RunError("STATEFRAME_HOME_IDENTITY_CHANGED") from error


def run_test_cmd(command: str, cwd: Path, timeout_s: float | None = None,
                 test_env: dict[str, str] | None = None, *, python: str = sys.executable,
                 pytest_plugins: str | None = None,
                 deadline: float | None = None, test_python: str | None = None,
                 runner_kind: str = "pytest", capture_output: bool = False,
                 check_settings: dict[str, str] | None = None,
                 required_test_ledger: bool = False,
                 require_test_calls: bool = False,
                 protected_test_hashes: dict[str, str] | None = None,
                 original_test_parent: Path | None = None,
                 execution_boundary: dict[str, object] | None = None,
                 check_tool_root: str | None = None, site: str = "check") -> dict[str, object]:
    """Check a throwaway copy through the engine policy in a fresh interpreter.

    ``test_python``: the interpreter the command runs, handed to an engine that reads STATEFRAME_TEST_PYTHON so its
    sandbox admits it (None for an older engine, which would refuse the unknown setting)."""
    try:
        result = outer_checks.run(command, cwd, python=python, timeout_s=timeout_s,
                                deadline=deadline, test_env=validate_test_env(test_env or {}),
                                pytest_plugins=pytest_plugins, test_python=test_python,
                                runner_kind=runner_kind, capture_output=capture_output,
                                required_test_ledger=required_test_ledger,
                                **({"require_test_calls": True} if require_test_calls else {}),
                                **({"protected_test_hashes": protected_test_hashes}
                                   if protected_test_hashes is not None else {}),
                                **({"original_test_parent": original_test_parent}
                                   if original_test_parent is not None else {}),
                                **({"check_settings": check_settings} if check_settings is not None else {}),
                                **({"execution_boundary": execution_boundary}
                                   if execution_boundary is not None else {}),
                                **({"check_tool_root": check_tool_root} if check_tool_root else {}))
    except outer_checks.CheckCleanupError as error:
        raise CheckCleanupUnverified(str(error)) from error
    except (outer_checks.OuterCheckError, OSError) as error:
        raise RunError(str(error)) from error
    bounded = result.get("check_argv_bounded") if isinstance(result, dict) else None
    if isinstance(bounded, dict):
        # Only over-bound selections are reported; small checks keep their journals unchanged.
        _reason_log.emit_reason("invariant", f"check_argv_bounded_{site}", "runner",
                                "check selection moved to an args file",
                                "the selection exceeded the execution argv bound", level="INFO",
                                site=site, targets=bounded.get("targets"),
                                mode=bounded.get("mode"), argfile_sha256=bounded.get("argfile_sha256"))
    return result


# A cold interpreter importing pytest inside a fresh sandbox can take tens of seconds on a loaded
# machine (measured: 10 s was exceeded in a busy Linux container); stay bounded but tolerant.
STARTUP_PROBE_SECONDS = 60


def _startup_probe_seconds() -> float:
    name = "STATEFRAME_STARTUP_PROBE_SECONDS"
    raw = os.environ.get(name)
    if raw is None:
        return STARTUP_PROBE_SECONDS
    try:
        seconds = float(raw)
    except ValueError:
        seconds = 0.0
    if not math.isfinite(seconds) or seconds <= 0 or seconds > 300:
        raise RunError(f"{name}={raw!r} must be a positive number of seconds at most 300 "
                       "(the retry limit is 600); set it or unset it")
    return seconds


def _startup_probe_walls(base_wall: float) -> tuple[tuple[float, float], float | None, int | None]:
    """Scale startup probe walls for host load, keeping both attempts within 600 seconds."""
    try:
        loadavg = float(os.getloadavg()[0])
    except (AttributeError, IndexError, NotImplementedError, OSError, TypeError, ValueError):
        loadavg = None
    try:
        cpu_count = os.cpu_count()
    except (OSError, TypeError):
        cpu_count = None

    ratio = (loadavg / cpu_count
             if loadavg is not None and math.isfinite(loadavg)
             and cpu_count is not None and cpu_count > 0 else 1.0)
    override = os.environ.get("STATEFRAME_STARTUP_PROBE_SECONDS") is not None
    scaled_base = base_wall if override else base_wall * max(1.0, ratio)
    first_wall = min(scaled_base, 300.0)
    retry_wall = min(2.0 * first_wall, 600.0 - first_wall)
    return (first_wall, retry_wall), loadavg, cpu_count


def _probe_stopped_by_host(result: object) -> bool:
    """A wall timeout, or a SIGKILL our own cleanup delivered: load, never a broken interpreter."""
    if getattr(result, "timed_out", False):
        return True
    cleanup = getattr(result, "cleanup", None)
    return (getattr(result, "exit_code", None) in (137, -9)
            and int(getattr(cleanup, "killed", 0) or 0) > 0)


def _startup_probe(python: str, code: str, *, label: str,
                   on_clean_success: Callable[[], None] | None = None,
                   probe_args: tuple[str, ...] | None = None) -> bytes:
    """Contain interpreter startup itself, before importing any project packages.

    A heavily loaded host can push a healthy interpreter past the wall limit, so a timeout (and
    only a timeout) is retried once with a larger wall. Both attempts together stay within 600 s.
    A non-zero exit or an oversized output is a real failure and is reported at once.
    """
    from .engine import kernel_safe_probe
    from .engine.kernel_exec_session import ExecSessionError

    walls, loadavg, cpu_count = _startup_probe_walls(_startup_probe_seconds())
    argv = [python, *probe_args] if probe_args is not None else [python, "-I", "-B", "-c", code]
    for attempt, wall in enumerate(walls):
        try:
            with tempfile.TemporaryDirectory(prefix="stateframe-startup-") as directory:
                result = kernel_safe_probe.run_probe(argv, Path(directory),
                                                     timeout=wall)
        except (OSError, ExecSessionError, ValueError) as error:
            raise RunError(f"{label} startup probe could not run safely: {error}") from error
        if result.output_truncated:
            raise RunError(f"{label} startup probe exceeded its 65536 byte output limit")
        if not _probe_stopped_by_host(result):
            break
    else:
        load_text = "unavailable" if loadavg is None else f"{loadavg:g}"
        cpu_text = "unavailable" if cpu_count is None else str(cpu_count)
        raise RunError(f"{label} startup probe timed out under load on its load-scaled wall: "
                       f"loadavg={load_text}, cpu_count={cpu_text}, wall used={walls[0]:g} s "
                       f"and then {walls[1]:g} s (up to {sum(walls):g} s total). "
                       "The interpreter may be fine and the "
                       "host overloaded; retry when the machine is less busy")
    if result.exit_code != 0:
        detail = result.output.decode("utf-8", "replace").strip()[-1000:]
        failure = ("cannot import pytest" if "pytest" in code else "could not start")
        install = "install pytest in that environment; " if "pytest" in code else ""
        raise RunError(f"{label} {failure} in the isolated startup probe; the interpreter is broken "
                       f"or incomplete (exit {result.exit_code}, not a timeout); {install}"
                       f"sandbox restrictions must permit interpreter startup: {detail or 'no diagnostic output'}")
    if on_clean_success is not None and attempt == 0 and not getattr(result, "probe_failures", ()):
        on_clean_success()
    return result.output


def _check_python(python: str, *, require_pytest: bool = True,
                  use_startup_cache: bool | None = None) -> str:
    """Resolve --python to an absolute executable (relative to the caller's cwd, BEFORE any chdir)
    and check it can run the engine and the checks. Returns the absolute path."""
    try:
        python = preflight.resolve_interpreter(python, os.getcwd())
    except preflight.PreflightError as error:
        raise RunError(str(error)) from None
    imports = "import sys, json, pytest" if require_pytest else "import sys, json"
    code = imports + "; print(json.dumps(list(sys.version_info[:3])))"
    if use_startup_cache is None:
        use_startup_cache = not require_pytest and _startup_optimization_enabled()
    if use_startup_cache and not require_pytest:
        _check_cached_python_version(python, code)
    else:
        output = _startup_probe(python, code, label=f"engine interpreter {python}")
        _check_python_version(python, _read_python_version(python, output))
    return python


def _read_python_version(python: str, output: bytes) -> list[int]:
    try:
        version = json.loads(output)
        if (not isinstance(version, list) or len(version) != 3
                or any(type(value) is not int or value < 0 for value in version)):
            raise ValueError("expected three non-negative version integers")
    except (ValueError, UnicodeError) as error:
        raise RunError(f"engine interpreter {python} startup probe returned an invalid Python version") from error
    return version


def _check_python_version(python: str, version: list[int]) -> None:
    try:
        preflight.check_python_version(version=tuple(version))
    except preflight.PreflightError as error:
        raise RunError(f"interpreter {python}: {error}") from None


def _check_cached_python_version(python: str, code: str) -> None:
    from . import send1_probe_cache, startup_cache_writes

    fingerprint = None
    wall = None
    cached = None
    cold = not send1_probe_cache.reads_available()
    if not cold:
        wall = _startup_probe_seconds()
        fingerprint = send1_probe_cache.engine_fingerprint(python, code, wall)
        cached = send1_probe_cache.lookup(send1_probe_cache.ENGINE_VERSION, fingerprint)
    clean = False

    def mark_clean():
        nonlocal clean
        clean = True

    if (cached is not None and send1_probe_cache.check_sandbox(python, wall)
            and fingerprint == send1_probe_cache.engine_fingerprint(python, code, wall)):
        version = cached["version"]
    else:
        kwargs = {"on_clean_success": mark_clean} if fingerprint else {}
        output = _startup_probe(python, code, label=f"engine interpreter {python}", **kwargs)
        version = _read_python_version(python, output)
    _check_python_version(python, version)
    if cold:
        startup_cache_writes.defer(send1_probe_cache.ENGINE_VERSION,
                                  lambda: _seed_engine_version(python, code, version))
    elif fingerprint and clean:
        def publish_version():
            if fingerprint == send1_probe_cache.engine_fingerprint(python, code, wall):
                send1_probe_cache.publish(send1_probe_cache.ENGINE_VERSION, fingerprint, {"version": version})

        startup_cache_writes.defer(send1_probe_cache.ENGINE_VERSION, publish_version)


def _seed_engine_version(python, code, version):
    from . import send1_probe_cache

    # The cold foreground probe ran without a dependency fingerprint. A new
    # supervised observation brackets the receipt with both dependency checks.
    wall = _startup_probe_seconds()
    fingerprint = send1_probe_cache.engine_fingerprint(python, code, wall)
    if not fingerprint:
        return
    clean = False

    def mark_clean():
        nonlocal clean
        clean = True

    output = _startup_probe(python, code, label=f"engine interpreter {python}", on_clean_success=mark_clean)
    if clean and json.loads(output) == version and fingerprint == send1_probe_cache.engine_fingerprint(
            python, code, wall):
        send1_probe_cache.publish(send1_probe_cache.ENGINE_VERSION, fingerprint, {"version": version})


_ENGINE_SWITCHES: dict[str, frozenset[str]] = {}


def engine_switches(engine_dir: Path = ENGINE_DIR) -> frozenset[str]:
    """The switches the shipped engine reads, from the engine's own switch registry (loaded
    by file path; stdlib only). The engine refuses any STATEFRAME_* setting it has no reader for
    (HARNESS_CONTRACT), so the runner writes an optional key only to an engine that reads it."""
    key = str(engine_dir)
    if key not in _ENGINE_SWITCHES:
        import importlib.util
        switches: frozenset[str] = frozenset()
        source = engine_dir / "kernel_release_switch_registry.py"
        try:
            spec = importlib.util.spec_from_file_location("_sf_switch_registry", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            switches = frozenset(module.release_stateframe_switches(engine_dir)[0])
        except (OSError, ImportError, AttributeError, SyntaxError, ValueError):
            switches = frozenset()
        _ENGINE_SWITCHES[key] = switches
    return _ENGINE_SWITCHES[key]


def engine_reads_test_python(engine_dir: Path = ENGINE_DIR) -> bool:
    return TEST_PYTHON_ENV in engine_switches(engine_dir)


def _is_user_test_command(options: "RunOptions") -> bool:
    """True only for the user's own --test-cmd, never a discovered or model-written check."""
    return bool(options.test_cmd and not options.check_cmd and options.runner_kind == "generic"
                and options.check_source == DECLARED_TEST_SOURCE)


def _bind_visible_gate_task_metadata(row: dict[str, object], *, enabled: bool,
                                     runner_kind: str, test_command: tuple[str, ...],
                                     target: str | None = None) -> None:
    """Pass the pytest command and any target that may identify an output to the gate."""
    if enabled and runner_kind == "pytest":
        row["test_command"] = list(test_command)
        if target and not row.get("scoped_edits"):
            target_path = repo_relative(target)
            # A starting-file hint under input/ leaves the case's input pins in force.
            if not target_path.startswith("input/"):
                row["visible_target_path"] = target_path


def _check_tool_option(spec: Mapping[str, object]) -> dict[str, str]:
    record = spec.get("check_tool_root")
    root = record.get("root") if isinstance(record, Mapping) else None
    return {"check_tool_root": root} if isinstance(root, str) else {}


def _outer_test_python(options: "RunOptions") -> str | None:
    """The before/after checks' interpreter hand-off: only to an engine that reads it."""
    return _tests_python(options) if engine_reads_test_python() else None


# Context size: exactly these two names pass from the user's environment or the
# profile to the engine, ambient > profile > default, never a blanket STATEFRAME_* passthrough.
CONTEXT_TOKENS_ENV = "STATEFRAME_CONTEXT_TOKENS"
PROMPT_BUDGET_ENV = "STATEFRAME_PROMPT_BUDGET"
CONTEXT_ENV_NAMES = (CONTEXT_TOKENS_ENV, PROMPT_BUDGET_ENV)
HERO_OUTPUT_ENV = "STATEFRAME_HERO_OUTPUT_TOKENS"
HERO_EXPECTED_OUTPUT_ENV = "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS"
HERO_MIN_OUTPUT_ENV = "STATEFRAME_HERO_MIN_OUTPUT_TOKENS"
HERO_SIZING_ENV = (HERO_OUTPUT_ENV, HERO_EXPECTED_OUTPUT_ENV, HERO_MIN_OUTPUT_ENV)
FRAME_CEILING_ENV = "STATEFRAME_CEILING"
OPERATOR_CONTEXT_SETTINGS = (*CONTEXT_ENV_NAMES, HERO_EXPECTED_OUTPUT_ENV, HERO_OUTPUT_ENV,
                             HERO_MIN_OUTPUT_ENV, FRAME_CEILING_ENV)
HERO_SOURCE_EVIDENCE_ENV = "STATEFRAME_HERO_SOURCE_EVIDENCE"
DEFAULT_HERO_OUTPUT_TOKENS = 48_000
DEFAULT_HERO_EXPECTED_OUTPUT_TOKENS = 36_000
DEFAULT_HERO_MIN_OUTPUT_TOKENS = 16_000
DEFAULT_CONTEXT_TOKENS = 65_536
DEFAULT_PROMPT_BUDGET = 33_344
WRITE_FIGURES_SENTENCE_SWITCH = "STATEFRAME_R200_F094_WRITE_FIGURES_SENTENCE"


# Engine switches a user may set in the shell: exactly these names and values,
# ambient over the profile. Never a blanket STATEFRAME_* passthrough.
OPT_IN_SWITCHES = {
    "STATEFRAME_ANSWER_RESERVE": ("off", "on"),
    "STATEFRAME_EFFECT_CONSUMER_MEMORY": ("off", "on"),
    "STATEFRAME_REPORT_CHRONOLOGY": ("off", "on"),
    "STATEFRAME_R200_F060_READ_ONLY_VIEW": ("off", "on"),
    "STATEFRAME_ARITHMETIC_UNITS": ("off", "on"),
    "STATEFRAME_API_ATTRIBUTE_ROWS": ("off", "on"),
    "STATEFRAME_CATALOG_SKIP_CLEAN_WRITE": ("off", "on"),
    "STATEFRAME_FL_SINGLE_PASS_ANCHOR": ("off", "on"),
    "STATEFRAME_DEGENERATION_REPLAN": ("off", "on"),
    "STATEFRAME_DEGENERATION_GREEDY_REPLAN": ("off", "on"),
    "STATEFRAME_ALLOCATOR_SKIP_NORMALIZATION": ("off", "on"),
    "STATEFRAME_STABLE_WIRE_CURRENT_ONLY": ("off", "on"),
    "STATEFRAME_CATALOG_COMPARE_BYTES": ("off", "on"),
    "STATEFRAME_CHECKPOINT_AFTER_CHECK": ("off", "on"),
    "STATEFRAME_SHARED_CHECK_PASS_ONLY": ("off", "on"),
    "STATEFRAME_CATALOG_ENTRY_BLOBS": ("off", "on"),
    "STATEFRAME_FL_WRITER_ANCHOR": ("off", "on"),
    "STATEFRAME_R200_R082_MINIMIZE_REMAINING_SITES": ("off", "on"),
    "STATEFRAME_PUBLIC_IDENTIFIER_SLOT": ("off", "on"),
    "STATEFRAME_SPEC_FIRST_RED": ("off", "on"),
    "STATEFRAME_CONFIG_PROVENANCE": ("off", "on"),
    "STATEFRAME_WORKSPACE_OBJECTS": ("on", "off"),  # object-backed workspace snapshots
    "STATEFRAME_PROMPT_CACHE_UNPINNED": ("off", "on"),  # let llama.cpp choose a slot; default off
    "STATEFRAME_EXACT_TOKEN_COUNT_CACHE": ("off", "on"),
    "STATEFRAME_EXCEPTION_CAUSE_EXCERPT": ("off", "on"),
    "STATEFRAME_IMPACTED_SUITE": ("off", "on"),
    SCHEDULE_WITNESS_ENV: ("off", "on"),
    "STATEFRAME_EXAMPLE_SLOTS": ("off", "on"),
    "STATEFRAME_TURN_REPO_INTEL": ("off", "on"),
    "STATEFRAME_TURN_TIMING": ("off", "on"),
    "STATEFRAME_TURN_ATOMIC_PUBLICATION": ("off", "on"),
    "STATEFRAME_TURN_BOUNDED_QUALIFICATION": ("off", "on"),
    "STATEFRAME_TURN_DELIVERY_PROOFS": ("off", "on"),
    "STATEFRAME_TURN_GENERATION_OVERLAP": ("off", "on"),
    "STATEFRAME_TURN_INDEXED_READS": ("off", "on"),
    "STATEFRAME_TURN_PANELS": ("off", "on"),
    "STATEFRAME_SIBLING_CUE": ("off", "on"),  # quote one public sibling after two no-edit rounds
    "STATEFRAME_UNIT_PLAN_V2": ("off", "on"),  # index-ordered multi-file unit plan
    "STATEFRAME_SEAM_RECALL": ("off", "on"),  # cross-file seam_violations recall
    "STATEFRAME_VIABLE_ALTERNATIVES": ("off", "on"),
    "STATEFRAME_SPEC_WITNESSES": ("off", "on"),  # independent, host-authored spec acceptance witnesses
    "STATEFRAME_WITNESS_DECOUPLED": ("on", "off"),
    "STATEFRAME_DONE_DEFERRAL": ("on", "off"),
    "STATEFRAME_WITNESS_EXECUTION": ("on", "off"),
    "STATEFRAME_VISIBLE_NO_BREAK": ("off", "on"),
    "STATEFRAME_DECOMP_ATOMS": ("off", "on"),
    "STATEFRAME_SPEC_WITNESS_PARALLEL": (),  # concurrent per-clause witness author calls; positive integer, default 3
    "STATEFRAME_UNIT_COALESCE": ("off", "on"),
    "STATEFRAME_UNIT_POLICY_VISIBLE_ASSERTS": ("off", "on"),
    "STATEFRAME_SEND_INDEX_HEADER": ("off", "on"),  # label each chat POST with its send and attempt number
    "STATEFRAME_DATA_WORKSPACE": ("off", "on"),  # data workspace evidence packets; off is byte-identical
    "STATEFRAME_REPORT_DENOMINATORS": ("off", "on"),
    WRITE_FIGURES_SENTENCE_SWITCH: ("off", "on"),  # draft source-bound comparison captions before renderer choice
    "STATEFRAME_PROPOSITION_FOOTNOTES": ("off", "on"),
    "STATEFRAME_LENGTH_CUT_TOOL_REFUSAL": ("off", "on"),
    "STATEFRAME_LENGTH_STOP_BUDGET": ("off", "on"),  # a main turn cut at the length limit without acting gets more output room
    "STATEFRAME_LENGTH_STOP_BUDGET_FACTOR": (),  # whole number 1 to 4, default 2
    "STATEFRAME_PLATEAU_STOP": ("off", "on"),  # stop cleanly after a window of main requests with no product change and no new red
    "STATEFRAME_PLATEAU_STOP_WINDOW": (),  # whole number 1 to 1000, default 40
    "STATEFRAME_LENGTH_STOP_TAIL_CHARS": (),  # whole number 0 to 8000, default 2000
    "STATEFRAME_SCOPED_REQUIRED": ("off", "on"),
    "STATEFRAME_TASK_ACCEPTANCE": ("off", "on"),  # host-verified acceptance for no-check tasks
    "STATEFRAME_BEST_CHECKPOINT": ("on", "off"),  # unsealed runs deliver the best clean capture, not the last
    "STATEFRAME_ENV_SEED": ("auto", "copy"),  # host-side run environment creation policy
    "STATEFRAME_ENV_SEED_MAX_GB": (),  # non-negative decimal GB; 0 disables seed eviction
    "STATEFRAME_KEEP_RUN_ENV": ("on", "off"),  # host-side finished-run retention policy
    "STATEFRAME_MUTATIONS": ("off", "prebuilt", "authored"),
    "STATEFRAME_CACHE_LAYOUT": ("on", "off"),
    "STATEFRAME_WORKING_SET_ALLOCATOR": ("on", "off"),  # certified working-set allocation and read-time admission
    "STATEFRAME_ENCLOSING_GUARD": ("off", "on"),  # off-screen Python if headers
    "STATEFRAME_A9_BYTE_WALL_RECOVERY": ("off", "on"),  # exact-token full-page recovery; opt-in
    "STATEFRAME_BYTE_WALL_DEGRADE": ("off", "on"),  # opt-in exact pages for over-cap requests
    "STATEFRAME_DELIVER_REQUESTED_BYTES": ("on", "off"),
    "STATEFRAME_SOURCE_WORKING_SET": ("on", "off"),
    HERO_SOURCE_EVIDENCE_ENV: ("on", "off"),  # whole task source and public check evidence
    "STATEFRAME_EVICTFIX": ("on", "legacy"),
    "STATEFRAME_MICROGRAPH": ("on", "off"),  # experimental; the engine defaults to off
    "STATEFRAME_MIGRATION_SITE_PARTITION": ("off", "on"),
    "STATEFRAME_STABLE_TOOL_HEAD": ("on", "off"),  # append-only tool list per run; on by default
    "STATEFRAME_MENU_AVAILABILITY_TAIL": ("on", "off"),
    "STATEFRAME_OBLIGATIONS_GUIDANCE_GATE": ("on", "off"),
    "STATEFRAME_COMPACT_BATCH_CHECK_RECEIPTS": ("off", "on"),
    "STATEFRAME_BATCH_INDEPENDENT_EDITS": ("off", "on"),  # later independent edits in a batch still run after a rejected edit
    "STATEFRAME_SHELL_STATE": ("on", "off"),  # shell cwd and exported variables persist between calls
    "STATEFRAME_SHELL_ENV_IDENTITY_EPOCH": ("on", "off"),  # reuse unchanged shell environment identities
    "STATEFRAME_SCAN_STAT_MEMO": ("off", "on"),  # memoize scan stat results within one snapshot epoch; default off
    "STATEFRAME_GIT_COMMIT": ("on", "off"),  # git_commit/git_branch tools; patch series per branch after the run
    "STATEFRAME_EDIT_SCOPE_WIDEN": ("on", "off"),  # scoped runs admit an edited product file outside the scope
    "STATEFRAME_REQUIREMENT_RECHECK": ("on", "off", "clauses", "clauses_diff"),  # once per run: task requirement check (clause modes: issue clauses, own diff, first green)
    "STATEFRAME_TESTMAKER": ("off", "on"),  # generate test atoms for untouched clauses
    "STATEFRAME_TESTMAKER_CONSTRUCTION_CHECK": ("off", "on"),
    "STATEFRAME_TESTMAKER_FILTER": ("lenient", "strict"),
    "STATEFRAME_TESTMAKER_GROUNDING": ("on", "off"),
    "STATEFRAME_TESTMAKER_MAX_TOKENS": (),  # positive output token budget per generation request
    "STATEFRAME_FIRST_GREEN_DISCLOSURE_WIRE": ("off", "on"),
    "STATEFRAME_REMAINING_SITES": ("off", "on", "wire"),  # wire: ticket-site panel via the final-wire carrier
    "STATEFRAME_REQUIREMENT_RECHECK_MIN_REMAINING_SHARE": (),  # fraction validated by the engine reader
    "STATEFRAME_TASK_HIERARCHY": ("off", "on"),
    "STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE": ("on", "off"),
    "STATEFRAME_HONEST_SUBMIT_REGRESSION": ("off", "on"),
    "STATEFRAME_VISIBLE_REFRESH": ("off", "on"),  # interim HERO stack: herob visible-failure refresh
    "STATEFRAME_GREEN_PARTIAL_DONE": ("on", "off"),  # public file-operation coverage before submission
    "STATEFRAME_QGATES": ("off", "on"),  # typed intake and first-edit question gates; off by default
    "STATEFRAME_OBLIGATION_SEED_LOSSLESS": ("on", "off"),  # exact seed occurrences and overflow reporting
    "STATEFRAME_OUTCOME_MILESTONES": ("off", "on"),
    "STATEFRAME_FINAL_CACHE_LAYOUT": ("on", "off"),  # cacheable final request layout: volatile authority last; on by default
    "STATEFRAME_WORKING_SET_STABLE_FIRST": ("on", "off"),
    "STATEFRAME_PROVIDER": ("llama.cpp",),  # operator-confirmed llama.cpp dialect override
    "STATEFRAME_STABLE_WIRE": ("on", "off"),  # append-only source windows and a split stable frame
    "STATEFRAME_PYTEST_EXPECTATIONS": ("off", "on"),
    "STATEFRAME_HOST_ROW_IDENTITY": ("off", "shadow", "on"),  # host-authored rows tracked out of band; off by default
    "STATEFRAME_STABLE_WIRE_HEADROOM": (),  # retained, not-current source window tokens per epoch
    "STATEFRAME_STABLE_WIRE_RETAIN_PREFIX": ("on", "off"),  # relayouts may keep not-current windows in the prefix
    "STATEFRAME_ZERO_PROGRESS_NUDGE_STEP": (),  # positive int step for the one no-edit/no-check nudge; default 35
    "STATEFRAME_REQUESTED_EVIDENCE_PROBE": ("off", "on"),
    "STATEFRAME_PARALLEL_MAX_SUBFRAMES": ("6",),
    "STATEFRAME_PARALLEL_MIN_SUBFRAMES": ("2",),
    "STATEFRAME_PARALLEL_MAX_PATHS_PER_SUBFRAME": ("6",),
    "STATEFRAME_PARALLEL_MAX_PATHS_TOTAL": ("24",),
    "STATEFRAME_PARALLEL_SUBFRAME_REQUEST_TOKENS": ("26675",),
    "STATEFRAME_PARALLEL_MAX_OWNED_SOURCE_BYTES": ("24576",),
    "STATEFRAME_PARALLEL_SUBFRAME_MAX_REQUESTS": ("12",),
    "STATEFRAME_PARALLEL_PARENT_RESERVE_REQUESTS": ("4",),
    "STATEFRAME_PARALLEL_CHECK_PERMITS": ("1",),
    "STATEFRAME_PARALLEL_MAX_CONCURRENCY": ("4",),
    "STATEFRAME_PARALLEL_FANOUT_CONTINUATION": ("on", "off"),
    "STATEFRAME_PARALLEL_SUGGEST": ("on", "off"),
    "STATEFRAME_PARALLEL_SUGGEST_BACKEND": ("auto", "hosted", "local", "unknown"),
    "STATEFRAME_PARALLEL_SUGGEST_MIN_UNITS": ("2",),
    "STATEFRAME_PARALLEL_SUGGEST_INPUT_SHARE_PCT": ("50",),
    "STATEFRAME_PARALLEL_SUGGEST_EDIT_FRACTION_PCT": ("25",),
    "STATEFRAME_PARALLEL_SUGGEST_TOKENS_PER_EDIT_LINE": ("12",),
    "STATEFRAME_PARALLEL_SLOTS": ("0",),
    "STATEFRAME_PARALLEL_BYTE_TOKEN_CALIBRATION": (
        "auto", "generic", "deepinfra/deepseek-ai/deepseek-v4-flash-0731@v1"),
    "STATEFRAME_PARALLEL_BYTE_TOKEN_HEADROOM_PCT": (),
    "STATEFRAME_PARALLEL_USAGE_FEEDBACK": ("observe", "off"),
    "STATEFRAME_PARALLEL_DROP_TOOL_AFTER_TERMINAL": ("on", "off"),
    "STATEFRAME_PARALLEL_SALVAGE_ADOPT": ("off", "on"),  # opt-in: offer a stopped subframe's kept edits to the commit gates
    "STATEFRAME_SUBFRAME_INTERFACE_BEHAVIOR": ("off", "on"),
    "STATEFRAME_PARALLEL_FORCE_MANIFEST": (),  # internal benchmark-only; stability may change
    "STATEFRAME_QUEUE_WAIT_MAX_S": (),  # finite positive seconds; a profile may set it too
    "STATEFRAME_SEND_STALL_S": (),  # 10-600 seconds without request-body progress
    "STATEFRAME_TRANSPORT_MAX_ATTEMPTS": ("1", "2", "3", "4", "5"),
    "STATEFRAME_TRANSPORT_BACKOFF_S": (),  # finite seconds between 0 and 60
    "STATEFRAME_FL_CHECKPOINT_CAPTURE": ("on", "off"),  # opt-in settled-boundary observer capture
    "STATEFRAME_HISTORY_DIGEST_IDS": ("on", "off"),  # tool-call id frontier in the state-frame history digest; r2hc3 ships off
    "STATEFRAME_SHARED_CHECK_CACHE": ("on", "off"),  # one exact-instance proof cache for repair and closure checks; off by default
    "STATEFRAME_TURN_MINIMAL_LAUNCH": ("on", "off"),
    "STATEFRAME_CATALOG_FULL_COVERAGE": ("on", "off"),  # structural index covers every eligible file, not the first 512; off by default
    "STATEFRAME_CROSSFILE_INDEX": ("on", "off"),  # opt-in read-only cross-file symbol index; off by default
    "STATEFRAME_CROSSFILE_EXISTENCE_CHECK": ("on", "off"),  # opt-in report of edits leaving repo symbol references dangling; off by default
    "STATEFRAME_CROSSFILE_SIGNATURE_CHECK": ("on", "off"),  # opt-in report of callers broken by a changed signature; off by default
    "STATEFRAME_EDIT_PROTOCOL": ("legacy_safe", "handles"),  # one edit interface per run; legacy_safe by default
    "STATEFRAME_COLLAB_DRIFT": ("off", "on"),  # edits on a file that moved since delivery merge instead of refusing; off by default
    "STATEFRAME_STRICT_DRIFT": ("off", "on"),  # on forces today's SOURCE_CHANGED refusal even with COLLAB_DRIFT on
    "STATEFRAME_GUIDE_TASK_PACK": ("off", "neither", "ordering", "result_check", "both"),
    "STATEFRAME_R200_F070_TURN_CAPTIONS_CENTRAL": ("on", "off"),
    "STATEFRAME_FINAL_DELIVERY_IMPORT": ("off", "on"),
    "STATEFRAME_STATIC_DELIVERY_CHECK": ("off", "on"),
}
PARALLEL_CONTROL_SWITCHES = frozenset({
    "STATEFRAME_PARALLEL_DROP_TOOL_AFTER_TERMINAL",
    "STATEFRAME_PARALLEL_SALVAGE_ADOPT",
    "STATEFRAME_PARALLEL_FORCE_MANIFEST",
    "STATEFRAME_PARALLEL_SUGGEST",
    "STATEFRAME_PARALLEL_SUGGEST_BACKEND",
    "STATEFRAME_PARALLEL_SUGGEST_MIN_UNITS",
    "STATEFRAME_PARALLEL_SUGGEST_INPUT_SHARE_PCT",
    "STATEFRAME_PARALLEL_SUGGEST_EDIT_FRACTION_PCT",
    "STATEFRAME_PARALLEL_SUGGEST_TOKENS_PER_EDIT_LINE",
})
PARALLEL_LIMIT_SHELL_SWITCHES = frozenset(name for name in OPT_IN_SWITCHES
                                          if name.startswith("STATEFRAME_PARALLEL_")
                                          and name not in {
                                              "STATEFRAME_PARALLEL_SLOTS",
                                              "STATEFRAME_PARALLEL_BYTE_TOKEN_CALIBRATION",
                                              "STATEFRAME_PARALLEL_BYTE_TOKEN_HEADROOM_PCT",
                                              "STATEFRAME_PARALLEL_USAGE_FEEDBACK",
                                              "STATEFRAME_PARALLEL_FANOUT_CONTINUATION",
                                              "STATEFRAME_PARALLEL_SUGGEST",
                                              "STATEFRAME_PARALLEL_SUGGEST_BACKEND",
                                              "STATEFRAME_PARALLEL_SUGGEST_MIN_UNITS",
                                              "STATEFRAME_PARALLEL_SUGGEST_INPUT_SHARE_PCT",
                                              "STATEFRAME_PARALLEL_SUGGEST_EDIT_FRACTION_PCT",
                                              "STATEFRAME_PARALLEL_SUGGEST_TOKENS_PER_EDIT_LINE",
                                              "STATEFRAME_PARALLEL_DROP_TOOL_AFTER_TERMINAL",
                                              "STATEFRAME_PARALLEL_SALVAGE_ADOPT",
                                              "STATEFRAME_PARALLEL_FORCE_MANIFEST",
                                          })
INTERNAL_BENCHMARK_SWITCHES = {
    "STATEFRAME_PARALLEL_FORCE_MANIFEST": {
        "classification": "internal/benchmark-only",
        "stability": "may change",
    },
}
# Accepted aliases -> the engine's own value (EVICTFIX "off" is sent as "legacy").
OPT_IN_ALIASES = {
    "STATEFRAME_EVICTFIX": {"off": "legacy"},
    "STATEFRAME_EFFECT_CONSUMER_MEMORY": {
        "0": "off", "false": "off", "no": "off",
        "1": "on", "true": "on", "yes": "on",
    },
    "STATEFRAME_EXCEPTION_CAUSE_EXCERPT": {"false": "off"},
    "STATEFRAME_IMPACTED_SUITE": {"false": "off"},
    "STATEFRAME_HONEST_SUBMIT_REGRESSION": {"false": "off"},
    "STATEFRAME_REPORT_CHRONOLOGY": {"false": "off", "0": "off", "no": "off"},
    "STATEFRAME_REPORT_DENOMINATORS": {"false": "off", "0": "off"},
    "STATEFRAME_R200_F060_READ_ONLY_VIEW": {"false": "off"},
    WRITE_FIGURES_SENTENCE_SWITCH: {"false": "off"},
    "STATEFRAME_ARITHMETIC_UNITS": {"false": "off", "true": "on"},
    "STATEFRAME_API_ATTRIBUTE_ROWS": {"false": "off"},
    "STATEFRAME_R200_R082_MINIMIZE_REMAINING_SITES": {"false": "off"},
    "STATEFRAME_ENCLOSING_GUARD": {"false": "off"},
    "STATEFRAME_MIGRATION_SITE_PARTITION": {"false": "off"},
    "STATEFRAME_REQUESTED_EVIDENCE_PROBE": {"false": "off", "true": "on"},
    "STATEFRAME_VIABLE_ALTERNATIVES": {"0": "off", "false": "off", "1": "on", "true": "on"},
    "STATEFRAME_TASK_HIERARCHY": {"false": "off"},
    "STATEFRAME_PUBLIC_IDENTIFIER_SLOT": {"false": "off", "0": "off"},
    "STATEFRAME_PROPOSITION_FOOTNOTES": {"false": "off", "0": "off"},
    "STATEFRAME_R200_F070_TURN_CAPTIONS_CENTRAL": {"true": "on", "1": "on", "false": "off", "0": "off"},
    "STATEFRAME_SPEC_WITNESSES": {"0": "off", "false": "off", "1": "on", "true": "on"},
    "STATEFRAME_WITNESS_DECOUPLED": {"0": "off", "false": "off", "1": "on", "true": "on"},
    "STATEFRAME_DONE_DEFERRAL": {"0": "off", "false": "off", "1": "on", "true": "on"},
}
# The host can consume these settings without an engine reader. Parallel and launch inputs
# cross the child boundary as typed spec records. Schedule witness can also have an engine reader.
HOST_ONLY_SWITCHES = frozenset({
    SCHEDULE_WITNESS_ENV,
    best_checkpoint.SWITCH,
    "STATEFRAME_ENV_SEED",
    "STATEFRAME_KEEP_RUN_ENV",
    "STATEFRAME_REQUIRED_TEST_LEDGER",
    "STATEFRAME_PARALLEL_SLOTS",
    "STATEFRAME_TURN_MINIMAL_LAUNCH",
}) | PARALLEL_LIMIT_SHELL_SWITCHES
_PROFILE_RUNNER_DEFAULTS = {
    "STATEFRAME_A9_BYTE_WALL_RECOVERY": "off",
    "STATEFRAME_BYTE_WALL_DEGRADE": "off",
    "STATEFRAME_TESTMAKER": "on",
    "STATEFRAME_VISIBLE_NO_BREAK": "on",
    "STATEFRAME_PLATEAU_STOP": "on",
}
OPT_IN_RUNNER_DEFAULTS = {
    "STATEFRAME_EVICTFIX": "legacy",
    **_PROFILE_RUNNER_DEFAULTS,
}


CHECK_SETTINGS = ("STATEFRAME_CHECK_STALL_SECONDS", "STATEFRAME_PUBLIC_CHECK_CPU_SECONDS")


def _check_settings(environment: Mapping[str, str]) -> dict[str, str]:
    from .engine.kernel_check_watchdog import host_check_cpu_seconds, host_check_stall_seconds

    settings = {name: environment[name] for name in CHECK_SETTINGS if name in environment}
    for name, read in zip(CHECK_SETTINGS, (host_check_stall_seconds, host_check_cpu_seconds)):
        try:
            read(settings)
        except ValueError as error:
            raise RunError(f"{name}: {error}") from error
    return settings


def _resolve_optional_source_settings(environment: dict[str, str]) -> list[tuple[str, str]]:
    rules = (
        ("STATEFRAME_SOURCE_PRESENTATION", {"json", "blocks", "current_blocks"},
         "blocks" if environment.get("STATEFRAME_VIEW") == "operational" else "json"),
        ("STATEFRAME_WORKING_SOURCE_SCOPE", {"0", "1"}, "0"),
        ("STATEFRAME_REREAD_FIX", {"on", "off", "auto"}, "auto"),
    )
    recovered = []
    for name, allowed, fallback in rules:
        value = environment.get(name)
        if name in environment and (not isinstance(value, str) or value not in allowed):
            environment[name] = fallback
            recovered.append((name, fallback))
    return recovered


def resolve_opt_in_switches(engine_dir: Path = ENGINE_DIR, *,
                            parallel_enabled: bool = True,
                            profile: Mapping[str, str] | None = None,
                            overrides: Mapping[str, str] | None = None,
                            task: str | None = None) -> dict[str, str]:
    """Validate shell switches for the run and check required engine readers."""
    chosen = {}
    for name in CHECK_SETTINGS:
        if name in os.environ:
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = os.environ[name]
    for name in OPT_IN_SWITCHES:
        if not parallel_enabled and name.startswith("STATEFRAME_PARALLEL_"):
            continue
        ambient = os.environ.get(name)
        if (name == "STATEFRAME_SCAN_STAT_MEMO" and ambient is not None
                and ambient not in OPT_IN_SWITCHES[name]):
            raise RunError(f"{name} must be on or off")
        raw = (ambient or "").strip()
        if not raw:
            if name in _PROFILE_RUNNER_DEFAULTS and profile is not None and name in profile:
                continue
            default = OPT_IN_RUNNER_DEFAULTS.get(name)
            if default is not None and name in engine_switches(engine_dir):
                chosen[name] = default
            continue
        if name == "STATEFRAME_ENV_SEED_MAX_GB":
            # The host seed builder reports an invalid ambient value and uses the default.
            chosen[name] = raw if re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", raw) else "10"
            continue
        if name == "STATEFRAME_ZERO_PROGRESS_NUDGE_STEP":
            # Same whole-number rule as the engine reader; a bad value is refused here, never silently ignored.
            try:
                step = int(raw.replace(",", "").replace("_", ""))
            except ValueError:
                step = 0
            if step <= 0:
                raise RunError(f"{name}={raw!r} is not a positive whole number of turns; set it to e.g. 35 or unset it")
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = str(step)
            continue
        if name == "STATEFRAME_SPEC_WITNESS_PARALLEL":
            try:
                parallelism = int(raw) if raw.isascii() and raw.isdecimal() else 0
            except ValueError:
                parallelism = 0
            if parallelism < 1:
                _reason_log.emit_refusal(
                    "runner", what="invalid spec witness author parallelism",
                    why=f"{name} must be a positive integer", cause_key="spec_witness_parallel_invalid",
                    level="WARN",
                )
                raise RunError(f"{name} must be a positive integer")
            if name not in engine_switches(engine_dir):
                _reason_log.emit_refusal(
                    "runner", what="unsupported spec witness author parallelism",
                    why="this engine does not support the switch", cause_key="spec_witness_parallel_unsupported",
                    level="WARN",
                )
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = str(parallelism)
            continue
        if name in {"STATEFRAME_LENGTH_STOP_BUDGET_FACTOR", "STATEFRAME_LENGTH_STOP_TAIL_CHARS"}:
            low, high = (1, 4) if name.endswith("_FACTOR") else (0, 8000)
            if not (raw.isascii() and raw.isdecimal()) or not low <= int(raw) <= high:
                raise RunError(f"{name}={raw!r} must be a whole number from {low} to {high}")
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = str(int(raw))
            continue
        if name == "STATEFRAME_PLATEAU_STOP_WINDOW":
            if not (raw.isascii() and raw.isdecimal()) or not 1 <= int(raw) <= 1000:
                raise RunError(f"{name}={raw!r} must be a whole number from 1 to 1000")
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = str(int(raw))
            continue
        if name in {"STATEFRAME_STABLE_WIRE_HEADROOM", "STATEFRAME_TESTMAKER_MAX_TOKENS"}:
            value = _positive_int(name, raw)
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = str(value)
            continue
        if name == "STATEFRAME_PARALLEL_FORCE_MANIFEST":
            if len(raw) > 4096:
                raise RunError(f"{name} must be a path no longer than 4096 characters")
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = str(safe_expanduser(raw).absolute())
            continue
        if name in {"STATEFRAME_QUEUE_WAIT_MAX_S", "STATEFRAME_SEND_STALL_S",
                    "STATEFRAME_TRANSPORT_BACKOFF_S"}:
            try:
                seconds = float(raw)
            except ValueError as error:
                raise RunError(f"{name} must be finite and in its supported range") from error
            if name == "STATEFRAME_SEND_STALL_S":
                valid = 10 <= seconds <= 600
            elif name == "STATEFRAME_TRANSPORT_BACKOFF_S":
                valid = 0 <= seconds <= 60
            else:
                valid = seconds > 0
            if not math.isfinite(seconds) or not valid:
                raise RunError(f"{name} must be finite and in its supported range")
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = raw
            continue
        value = raw.lower()
        if name == "STATEFRAME_PARALLEL_BYTE_TOKEN_HEADROOM_PCT":
            if (not value.isascii() or not value.isdecimal()
                    or not 0 <= int(value) <= 50):
                raise RunError(f"{name}={raw!r} must be a whole percent from 0 through 50")
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = str(int(value))
            continue
        if name in {"STATEFRAME_PARALLEL_SUGGEST_MIN_UNITS",
                    "STATEFRAME_PARALLEL_SUGGEST_INPUT_SHARE_PCT",
                    "STATEFRAME_PARALLEL_SUGGEST_EDIT_FRACTION_PCT",
                    "STATEFRAME_PARALLEL_SUGGEST_TOKENS_PER_EDIT_LINE"}:
            minimum = 2 if name.endswith("MIN_UNITS") else 1
            maximum = 100 if name.endswith("_PCT") else 10000
            if (not value.isascii() or not value.isdecimal()
                    or not minimum <= int(value) <= maximum):
                raise RunError(f"{name}={raw!r} must be an integer from {minimum} to {maximum}")
            if name not in engine_switches(engine_dir):
                raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
            chosen[name] = str(int(value))
            continue
        if name == "STATEFRAME_KEEP_RUN_ENV" and value in {"1", "true", "yes"}:
            value = "on"
        elif name == "STATEFRAME_KEEP_RUN_ENV" and value in {"0", "false", "no"}:
            value = "off"
        value = OPT_IN_ALIASES.get(name, {}).get(value, value)
        allowed = OPT_IN_SWITCHES[name]
        if name == WRITE_FIGURES_SENTENCE_SWITCH and raw.lower() == "false":
            continue
        if name in PARALLEL_LIMIT_SHELL_SWITCHES:
            if not value.isascii() or not value.isdecimal() or int(value) <= 0:
                raise RunError(f"{name}={raw!r} must be a positive integer")
            chosen[name] = value
            continue
        if name == "STATEFRAME_PARALLEL_SLOTS":
            from .parallel_resources import SlotPoolError, parse_slot_pool
            try:
                parse_slot_pool(raw, source=name)
            except SlotPoolError as error:
                raise RunError(str(error)) from error
            chosen[name] = raw
            continue
        if name != "STATEFRAME_REQUIREMENT_RECHECK_MIN_REMAINING_SHARE" and value not in allowed:
            raise RunError(f"{name}={raw!r} must be {' or '.join(allowed)}; unset it to keep the default")
        if name in HOST_ONLY_SWITCHES:
            if name in {SCHEDULE_WITNESS_ENV, best_checkpoint.SWITCH}:
                chosen[name] = value
            continue
        if name not in engine_switches(engine_dir):
            raise RunError(f"{name} is set, but this engine does not support it; unset it to run")
        chosen[name] = value
    configured = {**(profile or {}), **chosen, **(overrides or {})}
    decoupled = (configured.get("STATEFRAME_WITNESS_DECOUPLED") == "on"
                 and configured.get("STATEFRAME_SPEC_WITNESSES") == "on")
    if (configured.get("STATEFRAME_TESTMAKER") == "on" and "STATEFRAME_DECOMP_ATOMS" not in configured
            and (decoupled or configured.get("STATEFRAME_WITNESS_EXECUTION") != "off")
            and "STATEFRAME_DECOMP_ATOMS" in engine_switches(engine_dir)):
        from .engine.kernel_design_clauses import clause_texts

        if task is None or clause_texts(task):
            chosen["STATEFRAME_DECOMP_ATOMS"] = "on"
    capture_enabled = chosen.get("STATEFRAME_FL_CHECKPOINT_CAPTURE") == "on"
    capture_limits = {
        "STATEFRAME_FL_CAPTURE_EVERY_K": 1000,
        "STATEFRAME_FL_CAPTURE_MAX_COUNT": 1000,
        "STATEFRAME_FL_CAPTURE_MAX_FILES": 10000,
        "STATEFRAME_FL_CAPTURE_MAX_BYTES": 16 * 1024 * 1024,
    }
    for name, maximum in capture_limits.items():
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        if not capture_enabled:
            raise RunError(f"{name} requires STATEFRAME_FL_CHECKPOINT_CAPTURE=on")
        try:
            value = int(raw)
        except ValueError:
            raise RunError(f"{name} must be an integer") from None
        if value <= 0 or value > maximum:
            raise RunError(f"{name} must be between 1 and {maximum}")
        # The child environment is allowlisted from this spec, not inherited.
        chosen[name] = str(value)
    return chosen


def mutation_spec_options(options: RunOptions | None, environment: dict[str, str]) -> dict | None:
    """Keep L0 out of the run spec; CLI wins over environment and profile."""
    level = (options.mutations if options is not None and options.mutations is not None
             else environment.get("STATEFRAME_MUTATIONS", "off"))
    if level not in ("off", "prebuilt", "authored"):
        raise RunError("--mutations must be off, prebuilt or authored")
    if level == "off":
        return None
    if options is None:
        return {"level": level, "network": "none", "domains": [], "write_globs": [],
                "read_globs": [], "retain": "run", "audit": "source", "shell_network": "none"}
    if options.mutation_network not in ("none", "public-web"):
        raise RunError("--mutation-network must be none or public-web")
    if options.mutation_retain not in ("run", "project", "user"):
        raise RunError("--mutation-retain must be run, project or user")
    if options.mutation_audit not in ("source", "digest"):
        raise RunError("--mutation-audit must be source or digest")
    for item in options.mutation_hooks:
        unit, separator, event = item.partition(":")
        if not separator or not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", unit) or event not in ("post_tool", "session_end"):
            raise RunError("--mutation-hook must be UNIT:post_tool or UNIT:session_end")
    return {"level": level, "network": options.mutation_network,
            "domains": list(options.mutation_domains),
            "write_globs": list(options.mutation_write),
            "read_globs": list(options.mutation_read),
            "retain": options.mutation_retain, "audit": options.mutation_audit,
            "shell_network": options.tool_settings.shell_network,
            **({"hooks": list(options.mutation_hooks)} if options.mutation_hooks else {})}


def mutation_builtin_names(spec: dict) -> frozenset[str]:
    options = spec.get("mutations")
    return (frozenset({"mutate"}) if isinstance(options, dict)
            and options.get("level") in {"prebuilt", "authored"} else frozenset())


PARALLEL_TIMING_SETTINGS = (
    "STATEFRAME_PARALLEL_INSPECT_SECONDS", "STATEFRAME_PARALLEL_CLEANUP_SECONDS",
    "STATEFRAME_PARALLEL_WATCHDOG_GRACE_SECONDS", "STATEFRAME_PARALLEL_HOST_RESPONSE_SECONDS",
    "STATEFRAME_PARALLEL_PREPARE_SECONDS",
)


def resolve_parallel_timing_env(*, parallel_enabled: bool) -> dict[str, str]:
    """Record explicit timing allowances only for an enabled subframe run."""
    chosen: dict[str, str] = {}
    for name in PARALLEL_TIMING_SETTINGS if parallel_enabled else ():
        raw = os.environ.get(name)
        if raw is None:
            continue
        try:
            seconds = float(raw)
        except ValueError:
            seconds = 0.0
        if not math.isfinite(seconds) or seconds <= 0:
            raise RunError(f"{name} must be a positive finite number of seconds")
        chosen[name] = raw.strip()
    return chosen


PLAIN_WALL_SETTING = "STATEFRAME_PLAIN_WALL_S"


def resolve_plain_wall_env(environ=None) -> dict[str, str]:
    """Pass a user-set plain-loop time limit (seconds) to the engine child; unset means no limit."""
    source = os.environ if environ is None else environ
    raw = source.get(PLAIN_WALL_SETTING)
    if raw is None or not raw.strip():
        return {}
    value = raw.strip()
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0.0
    if not math.isfinite(seconds) or seconds <= 0:
        raise RunError(f"{PLAIN_WALL_SETTING}={raw!r} must be a positive number of seconds; set it or unset it")
    return {PLAIN_WALL_SETTING: value}


def resolve_exec_rpc_env() -> dict[str, str]:
    """Pass an explicitly configured supervisor timeout to the isolated engine child."""
    name = "STATEFRAME_EXEC_RPC_SECONDS"
    raw = os.environ.get(name)
    if raw is None:
        return {}
    value = raw.strip()
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0.0
    if not math.isfinite(seconds) or seconds <= 0:
        raise RunError(f"{name}={raw!r} must be a positive number of seconds; set it or unset it")
    return {name: value}


# Every STATEFRAME_* name the product reads from the user's shell. Any other STATEFRAME_* set there never
# reaches the engine (the child drops inherited ones), so the runner says so instead of ignoring it silently.
SHELL_SETTINGS = frozenset({
    "STATEFRAME_ENDPOINT", "STATEFRAME_MODEL", "STATEFRAME_ALLOW_REMOTE_ENDPOINT", "STATEFRAME_KEEP_CHECKPOINTS",
    "STATEFRAME_ENDPOINT_MAX_JSON_BYTES",
    "STATEFRAME_CONTEXT_TOKENS", "STATEFRAME_PROMPT_BUDGET", "STATEFRAME_ROUTES", *HERO_SIZING_ENV,
    "STATEFRAME_EXEC_RPC_SECONDS", "STATEFRAME_STARTUP_PROBE_SECONDS", PLAIN_WALL_SETTING,
    *PARALLEL_TIMING_SETTINGS,
    *CHECKPOINT_ENV, *OPT_IN_SWITCHES, *CHECK_SETTINGS,
    _STARTUP_SWITCH,
})


# Also taken from the shell, but written into the run's environment without a source of their own.
UNMARKED_SHELL_SETTINGS = (*CONTEXT_ENV_NAMES, *HERO_SIZING_ENV, *PARALLEL_TIMING_SETTINGS, PLAIN_WALL_SETTING,
                           "STATEFRAME_EXEC_RPC_SECONDS", "REACT_REASONING_EFFORT",
                           "REACT_SIDE_CALL_REASONING_EFFORT")


def ignored_shell_settings(environ=None) -> list[str]:
    from .config.resolver import LEGACY_PLAIN_BUDGET_ENV

    environ = os.environ if environ is None else environ
    return sorted(name for name in environ if name.startswith("STATEFRAME_") and name not in SHELL_SETTINGS
                  and name != LEGACY_PLAIN_BUDGET_ENV and not (name.startswith("STATEFRAME_ROUTE_") and name not in
                           {"STATEFRAME_ROUTE_SCOPE", "STATEFRAME_ROUTE_UNIT_CLASS", "STATEFRAME_ROUTE_SLOT"}))


def derived_prompt_budget(context_tokens: int) -> int:
    """The prompt budget for a slot when only the slot is set: the default ratio, rounded down."""
    return context_tokens * DEFAULT_PROMPT_BUDGET // DEFAULT_CONTEXT_TOKENS


def _positive_int(name: str, raw: str) -> int:
    try:
        value = int(raw.strip().replace(",", "").replace("_", ""))
    except ValueError:
        value = 0
    if value <= 0:
        raise RunError(f"{name}={raw!r} is not a positive whole number of tokens; set it to e.g. 65536 or unset it")
    return value


def _engine_endpoint_size(values: dict[str, str], engine_dir: Path = ENGINE_DIR):
    """The engine's resolve_endpoint_size() on exactly these values, or None when the engine has no resolver.
    Loaded by file path (stdlib only); its ValueError becomes the user-facing refusal."""
    source = engine_dir / "kernel_endpoint_size.py"
    if not source.is_file():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_sf_endpoint_size_{threading.get_ident()}", source)
    module = importlib.util.module_from_spec(spec)
    # The engine snapshots os.environ at import. Give only this module the selected
    # carriers so host validation leaves the process environment untouched.
    def import_for_resolver(name, *args, **kwargs):
        if name == "os":
            return SimpleNamespace(environ=values)
        return builtins.__import__(name, *args, **kwargs)

    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": import_for_resolver}
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules while loading
    try:
        spec.loader.exec_module(module)
        return module.resolve_endpoint_size(values)
    except ValueError as error:
        raise RunError(str(error)) from None
    except Exception as error:  # an engine resolver that exists but cannot run must not fall back silently
        raise RunError(f"could not load the engine's context-size rules ({type(error).__name__}: {error}); "
                       f"unset {CONTEXT_TOKENS_ENV} and {PROMPT_BUDGET_ENV} to run with the default sizes") from None
    finally:
        sys.modules.pop(spec.name, None)


def resolve_context(profile_env: dict[str, str] | None = None, engine_dir: Path = ENGINE_DIR,
                    *, environment: Mapping[str, str] | None = None) -> tuple[int, int, str, dict[str, str]]:
    """``(slot tokens, prompt budget, how the budget was chosen, env to hand the engine)``.

    Pin the output reservation for composed HERO runs before starting the engine."""
    profile_env = profile_env or {}
    ambient = os.environ if environment is None else environment
    raw = {name: ambient.get(name, "").strip() or str(profile_env.get(name, "")).strip()
           for name in (*CONTEXT_ENV_NAMES, *HERO_SIZING_ENV)}
    supported = engine_switches(engine_dir)

    def setting(name, default):
        return (ambient.get(name, "").strip() or
                str(profile_env.get(name, default)).strip()).lower()

    hero_enabled = (
        HERO_SOURCE_EVIDENCE_ENV in supported
        and setting("STATEFRAME_WORKING_SET_ALLOCATOR", "on") == "on"
        and setting("STATEFRAME_AGENT_LOOP", "full") != "plain"
        and setting("STATEFRAME_LEAN", "off") != "on"
        and setting("STATEFRAME_SOURCE_WORKING_SET", "on") == "on"
        and setting("STATEFRAME_DELIVER_REQUESTED_BYTES", "on") == "on"
        and setting(HERO_SOURCE_EVIDENCE_ENV, "on") == "on"
    )
    if hero_enabled:
        raw[HERO_OUTPUT_ENV] = raw[HERO_OUTPUT_ENV] or str(DEFAULT_HERO_OUTPUT_TOKENS)
        if HERO_EXPECTED_OUTPUT_ENV in supported:
            raw[HERO_EXPECTED_OUTPUT_ENV] = (
                raw[HERO_EXPECTED_OUTPUT_ENV] or str(DEFAULT_HERO_EXPECTED_OUTPUT_TOKENS))
        if HERO_MIN_OUTPUT_ENV in supported:
            raw[HERO_MIN_OUTPUT_ENV] = (
                raw[HERO_MIN_OUTPUT_ENV] or str(DEFAULT_HERO_MIN_OUTPUT_TOKENS))
    else:
        for name in HERO_SIZING_ENV:
            raw[name] = ""
    if not any(raw.values()):
        return DEFAULT_CONTEXT_TOKENS, DEFAULT_PROMPT_BUDGET, "default", {}
    # Supported only when the engine reads BOTH names (its context-size resolver). An older engine reads
    # STATEFRAME_CONTEXT_TOKENS with a different, frame-only meaning (kernel_model_profile), so handing it the
    # slot would change frame sizes without changing the prompt budget: refuse instead.
    handed = {name: value for name, value in raw.items() if value}
    if not (handed.keys() | set(CONTEXT_ENV_NAMES)) <= engine_switches(engine_dir):
        raise RunError(f"{', '.join(handed)} is set, but this engine has a fixed context size "
                       f"({DEFAULT_CONTEXT_TOKENS:,}-token slot, {DEFAULT_PROMPT_BUDGET:,}-token prompt budget); "
                       "unset it to run with those sizes")
    endpoint_values = dict(handed)
    configured_frame_ceiling = (ambient.get(FRAME_CEILING_ENV, "").strip()
                                or str(profile_env.get(FRAME_CEILING_ENV, "")).strip())
    if configured_frame_ceiling and configured_frame_ceiling.lower() != "env":
        endpoint_values[FRAME_CEILING_ENV] = configured_frame_ceiling
    engine_size = _engine_endpoint_size(endpoint_values, engine_dir)
    if engine_size is not None:
        # The engine's own resolver is the one rule (and its refusal text is what the user sees either way).
        slot, budget = engine_size.context_tokens, engine_size.prompt_budget
        how = ("budget set explicitly" if engine_size.budget_explicit else
               f"budget derived from {raw[HERO_EXPECTED_OUTPUT_ENV]} expected output tokens"
               if raw[HERO_EXPECTED_OUTPUT_ENV] else
               f"budget derived from the {engine_size.output_tokens:,}-token output reservation"
               if raw[HERO_OUTPUT_ENV] else
               f"budget derived from slot at {DEFAULT_PROMPT_BUDGET}/{DEFAULT_CONTEXT_TOKENS}")
        uncapped = getattr(engine_size, "uncapped_prompt_budget", None)
        if isinstance(uncapped, int) and uncapped > budget:
            how += (f"; the frame ceiling ({FRAME_CEILING_ENV}) lowered it from {uncapped:,} to {budget:,} "
                    f"tokens, and a required floor above it may use that room")
        if raw[HERO_OUTPUT_ENV]:
            handed[HERO_OUTPUT_ENV] = str(engine_size.output_tokens)
        return slot, budget, how, handed
    slot = _positive_int(CONTEXT_TOKENS_ENV, raw[CONTEXT_TOKENS_ENV]) if raw[CONTEXT_TOKENS_ENV] \
        else DEFAULT_CONTEXT_TOKENS
    if raw[PROMPT_BUDGET_ENV]:
        budget, how = _positive_int(PROMPT_BUDGET_ENV, raw[PROMPT_BUDGET_ENV]), "budget set explicitly"
        if budget >= slot:
            raise RunError(f"{PROMPT_BUDGET_ENV}={budget} is not smaller than the {slot:,}-token slot; the rest "
                           f"of the slot holds the model's reply. Lower it (default for this slot: "
                           f"{derived_prompt_budget(slot)}) or unset it")
    else:
        budget = derived_prompt_budget(slot)
        how = f"budget derived from slot at {DEFAULT_PROMPT_BUDGET}/{DEFAULT_CONTEXT_TOKENS}"
    handed = {name: str(value) for name, value in ((CONTEXT_TOKENS_ENV, slot), (PROMPT_BUDGET_ENV, budget))
              if raw[name]}
    return slot, budget, how, handed


def _tests_python(options: RunOptions) -> str:
    """The interpreter that runs the repository's tests (set by _select_test_python / resume)."""
    if options._test_python is None:
        raise RunError("internal: test interpreter was not selected before running checks")
    return options._test_python


def use_run_env_python(options: RunOptions, run_env: object) -> None:
    """Bind both host checks and the engine child to a created run environment.

    The tool-settings owner calls this after ``prepare`` and before ``_execute``;
    ``drive`` forwards the same selection as ``STATEFRAME_TEST_PYTHON``.
    """
    candidate = getattr(run_env, "python", None)
    if not isinstance(candidate, Path) or not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise RunError("run environment has no executable Python interpreter")
    options._test_python = str(candidate)
    options._capabilities["test_python"] = str(candidate)


def _check_engine_python(options: RunOptions) -> None:
    """Check the engine interpreter; a pytest runner's probe also proves pytest imports from it."""
    pytest_runner = options.runner_kind != "generic"
    selected = options._send1_wave4 and not options._resuming and not pytest_runner
    if selected:
        from .send1_probe_cache import launch_scope

        with launch_scope(True, options._stateframe_home_identity):
            options.python = _check_python(options.python, require_pytest=False)
    else:
        options.python = _check_python(options.python, require_pytest=pytest_runner, use_startup_cache=False)
    options._pytest_proven = options.python if pytest_runner else None


def _select_test_python(options: RunOptions, printer=print) -> str:
    """Choose and check the interpreter for the repository's tests; never StateFrame's own silently."""
    try:
        chosen, reason = test_interpreter.choose(options.repo, test_python=options.test_python,
                                                 python=options.python if options.python_explicit else None)
        python = preflight.resolve_interpreter(chosen, os.getcwd())
    except (test_interpreter.TestInterpreterError, preflight.PreflightError) as error:
        raise RunError(str(error)) from None
    # Only the new PATH `python` fallback needs a Python 3 compatibility check.
    if reason == "python on PATH (no project environment found)":
        try:
            version = _startup_probe(python, "", label=f"test interpreter {python} ({reason})",
                                     probe_args=("--version",))
        except RunError:
            pass  # A failed version query leaves the existing interpreter checks in control.
        else:
            if re.search(rb"(?m)^Python 2(?:\.|\s|$)", version):
                raise RunError(f"test interpreter {python} is Python 2; Python 3 is needed. "
                               "Pass --test-python PATH to choose a compatible interpreter")
    # The engine probe ran "import pytest" from this exact path under the same contained capability,
    # so a second probe proves nothing new; a different path (even a symlink to the same binary,
    # with its own site-packages) is probed.
    if options.runner_kind != "generic" and python != options._pytest_proven:
        _startup_probe(python, "import pytest", label=f"test interpreter {python} ({reason})")
    from .engine.kernel_test_isolation import check_sandbox_exec_denial
    denial = check_sandbox_exec_denial(python)
    if denial:
        raise RunError(f"test interpreter {python} ({reason}): {denial}. Every check would fail "
                       "to start; check that the interpreter and its links are available and "
                       "executable inside the check sandbox, or report this as a StateFrame bug")
    printer(f"test interpreter: {python} ({reason})")
    if not engine_reads_test_python():
        # Honest scope: --test-cmd before/after use it; this engine's own checks do not yet.
        printer("  note: this engine runs its own in-run checks with StateFrame's interpreter; "
                "the before/after checks use the one above")
    options._capabilities["test_python"] = python
    options._capabilities["test_python_reason"] = reason
    return python


_CAPABILITY_PROBE = r'''
import contextlib
import importlib
import importlib.metadata
import io
import json
import os

def check(module, distribution, attribute=None):
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            loaded = importlib.import_module(module)
            if attribute is not None and not callable(getattr(loaded, attribute, None)):
                return {"enabled": False, "detail": distribution + " import API unavailable"}
            version = getattr(loaded, "__version__", None)
            if not isinstance(version, str):
                try:
                    version = importlib.metadata.version(distribution)
                except importlib.metadata.PackageNotFoundError:
                    version = "version unknown"
        return {"enabled": True, "detail": distribution + " " + version[:80]}
    except ImportError:
        return {"enabled": False, "detail": distribution + " missing"}
    except Exception as error:
        return {"enabled": False, "detail": distribution + " import failed: " + type(error).__name__}

schema = check("jsonschema", "jsonschema")
yaml = check("yaml", "PyYAML")
install_error = None
try:  # the product's per-language grammar packages, exposed under the pack's module name
    from stateframe import ts_grammars
    own_root = globals().get("STATEFRAME_OWN_ROOT")
    if own_root is not None and not os.path.abspath(ts_grammars.__file__).startswith(
            os.path.join(os.path.abspath(own_root), "")):
        raise ImportError("grammar adapter outside the engine tree")
    adapter = ts_grammars.install_as_language_pack()
except Exception as error:
    adapter, install_error = False, type(error).__name__
    if isinstance(error, ModuleNotFoundError) and error.name:
        install_error += " (" + error.name + ")"
if install_error is not None:
    # Never fall back to an importable bundle: only the audited grammar packages are ever used.
    repo_map = {"enabled": False, "detail": "grammar install failed: " + install_error}
else:
    repo_map = check("tree_sitter_language_pack", "tree-sitter-language-pack", "get_parser")
if adapter:
    working = []
    failed_parsers = []
    languages = list(ts_grammars.available_languages())
    for name in languages:
        try:
            ts_grammars.get_parser(name).parse(b"x")
            working.append(name)
        except Exception as error:
            failed_parsers.append({"name": name, "reason": type(error).__name__})
    detail = (f"{len(working)} languages: " + ", ".join(working) if working
              else "no grammar parser succeeded" if languages
              else "no grammar package installed")
    if failed_parsers:
        detail += "; failed parsers: " + ", ".join(
            f"{item['name']} ({item['reason']})" for item in failed_parsers)
    repo_map = {"enabled": bool(working), "detail": detail, "failed_parsers": failed_parsers}
if not repo_map["enabled"]:
    # Only the audited individual grammar packages are ever used (ts_grammars blocks both grammar bundles).
    repo_map["detail"] += "; text-scan fallback available"
print(json.dumps({"schema_validation": schema, "yaml": yaml, "repo_map_ast": repo_map}))
'''


def _probe_capabilities(options: RunOptions) -> dict[str, object]:
    """Import-only receipt from the selected interpreter; never inspect the task tree."""
    labels = {"schema_validation": "schema validation", "yaml": "yaml", "repo_map_ast": "repo map AST"}
    try:
        # -P omits cwd from imports without hiding user-site packages that the
        # engine child can use. The allowlisted environment also drops PYTHONPATH.
        probe_env = {k: v for k, v in os.environ.items() if k in PASS_ENV}
        # The probe imports the running engine's own stateframe tree (see _own_tree), never one
        # from the workspace or a different install.
        command = own_tree_command(options.python, ("-P", "-B"), _CAPABILITY_PROBE)
        if options._execution_boundary is None:
            probe = subprocess.run(command, cwd=PACKAGE, env=probe_env,
                                   capture_output=True, text=True, check=False,
                                   timeout=min(10, _remaining(options)))
            if probe.returncode != 0:
                raise ValueError("probe exited unsuccessfully")
            probe_output = probe.stdout
        else:
            from .engine.kernel_execution_policy import run_sandboxed

            with tempfile.TemporaryDirectory(prefix="stateframe-capability-probe-") as directory:
                probe = run_sandboxed(command, directory, env=probe_env,
                                      timeout=min(10, _remaining(options)), output_limit=1 << 20)
            if probe.timed_out or probe.completed.returncode != 0:
                raise ValueError("probe exited unsuccessfully")
            probe_output = probe.completed.stdout
            if isinstance(probe_output, bytes):
                probe_output = probe_output.decode("utf-8", "strict")
        receipt = json.loads(probe_output)
        if not isinstance(receipt, dict) or any(
            not isinstance(receipt.get(key), dict)
            or type(receipt[key].get("enabled")) is not bool
            or not isinstance(receipt[key].get("detail"), str)
            for key in labels
        ):
            raise ValueError("invalid capability receipt")
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        _reason_log.emit_reason("fallback", "capability_probe_unavailable", "runner",
                                "capability probe unavailable; capabilities reported as unknown",
                                type(error).__name__, level="WARN")
        receipt = {key: {"enabled": None, "detail": "probe unavailable: " + type(error).__name__}
                   for key in labels}
    repo_map = receipt["repo_map_ast"]
    if repo_map["enabled"] is False:
        # Loud and typed: a missing repo map AST is a quality drop, never a silent receipt line.
        _reason_log.emit_reason("fallback", "repo_map_ast_unavailable", "runner",
                                "repo map AST unavailable; engine uses the text-scan repo map",
                                " ".join(repo_map["detail"].split())[:240], level="WARN",
                                python=options.python)
    parts = []
    for key, label in labels.items():
        item = receipt[key]
        state = "on" if item["enabled"] is True else "OFF" if item["enabled"] is False else "UNKNOWN"
        # Keep unexpected dependency metadata from injecting extra terminal lines.
        item["detail"] = " ".join(item["detail"].split())[:240]
        parts.append(f"{label} {state} ({item['detail']})")
    return {**receipt, "python": options.python, "display": "capabilities: " + ", ".join(parts)}


def _validate_container_launch_options(options: RunOptions) -> None:
    if options._execution_boundary is None:
        return
    if options.tool_settings.shell == "read-only":
        raise RunError("CONTAINER_CONFLICT")
    if options.tool_settings.host_authorization is not None:
        raise RunError("CONTAINER_CONFLICT")
    if options.tool_settings.mcp_files:
        raise RunError("CONTAINER_UNSUPPORTED:mcp")
    if options.parallel_mode != "off":
        raise RunError("CONTAINER_UNSUPPORTED:parallel-child")
    level = (options.mutations if options.mutations is not None else
             options.extra_env.get("STATEFRAME_MUTATIONS",
                 os.environ.get("STATEFRAME_MUTATIONS",
                                profiles.recorded_switches(options.profile, options._configuration)
                                .get("STATEFRAME_MUTATIONS", "off"))))
    if str(level).strip().lower() != "off" or options.mutation_hooks:
        raise RunError("CONTAINER_MUTATIONS")
    if options._cli_yolo:
        raise RunError("CONTAINER_CONFLICT")
    if options.tool_settings.shell_network != "full":
        raise RunError("CONTAINER_NETWORK")
    if options.tool_settings.shell not in ("off", "standard", "unrestricted"):
        raise RunError("CONTAINER_CONFLICT")


def _engine_child_launch(options: RunOptions, run: Path) -> tuple[list[str], Path]:
    selected = options._execution_boundary is not None
    if sys.platform == "linux":
        python_executable = Path(os.path.abspath(options.python))
        child_argv = f"{str(CHILD)!r},{str(run)!r}"
        if selected:
            child_argv += ", '--container-is-sandbox'"
        bootstrap = (
            "'stateframe._child.py';import os,runpy,sys;"
            f"sys.path[0]={str(CHILD.parent)!r};"
            f"sys.argv=[{child_argv}];"
            f"os.chdir({str(run)!r});runpy.run_path({str(CHILD)!r},run_name='__main__')"
        )
        return [f"./{python_executable.name}", "-B", "-c", bootstrap, "stateframe._child"], python_executable.parent
    command = [str(options.python), "-B", str(CHILD), str(run)]
    if selected:
        command.append("--container-is-sandbox")
    return command, run


def _validate_boundary_channel(options: RunOptions, spec: dict) -> None:
    record = spec.get("execution_boundary")
    selected = options._execution_boundary
    if selected is not None and record is None:
        raise RunError("CONTAINER_UNSUPPORTED:engine-child-spec")
    if record is None:
        return
    from .engine import kernel_execution_boundary as boundary

    try:
        boundary.check_resume(record, selected or boundary._DEFAULT_BOUNDARY)
    except boundary.BoundaryRefused as error:
        raise RunError(error.code) from error


def engine_supports_unbounded_steps() -> bool:
    """True when the bundled engine implements a 0 step limit as "no step limit".

    Either signal counts: BUILD's STEPS_UNBOUNDED capability marker in the loop module, or the engine's own
    kernel_step_limits.parse_step_limit, verified by calling it (0 must map to None, not to zero fuel).
    """
    loop = ENGINE_DIR / "probes" / "react_repair.py"
    try:
        if "STEPS_UNBOUNDED" in loop.read_text(encoding="utf-8"):
            return True
    except OSError:
        pass
    limits = ENGINE_DIR / "kernel_step_limits.py"
    if not limits.is_file():
        return False
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("_sf_step_limits_probe", limits)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.parse_step_limit(0) is None and module.parse_step_limit("unbounded") is None
    except Exception:  # an unreadable or older module is not support
        return False


def profile_steps(profile: str, configuration: dict | None = None) -> int:
    """The step limit is one switch: the profile's REACT_STEPS."""
    return int(profiles.recorded_switches(profile, configuration)["REACT_STEPS"])


def _write_run_spec_atomic(run_dir: Path, spec: dict, *, mode: int | None = None) -> None:
    """Publish a spec atomically without changing its existing privacy mode."""
    path = run_dir / "spec.json"
    if mode is None and isinstance(spec.get("execution_boundary"), dict):
        mode = 0o600
    _write_json_atomic(path, spec, mode=mode)


def _write_hook_spec(run_dir: Path, spec: dict) -> None:
    """Publish hook state atomically after its durable tape records are complete."""
    path = run_dir / "spec.json"
    try:
        _write_run_spec_atomic(run_dir, spec, mode=0o600)
    except OSError as error:
        raise RunError(f"cannot publish hook state to {path}: {error}") from error


def _write_hook_terminal_summary(run_dir: Path, *, runtime_outcome: str, engine_result: str,
                                 refusal: str | None = None, containment_error: str | None = None,
                                 printer=print) -> str | None:
    """Persist an outcome that stops before the normal engine summary path."""
    from . import hook_host

    try:
        counts = hook_host.hook_record_summary(run_dir)
    except hook_host.HookRecordsError as error:
        containment_error = containment_error or str(error)
        counts = {"runs": 0, "denied": 0, "vetoes": 0, "errors": 1,
                  "last_error": containment_error}
        printer(f"hooks: records error: {json.dumps(str(error), ensure_ascii=False)}")
    if containment_error and counts["last_error"] != containment_error:
        counts["errors"] = int(counts["errors"]) + 1
        counts["last_error"] = containment_error
    summary = {
        "run_dir": str(run_dir),
        "runtime_outcome": "hook_containment" if containment_error else runtime_outcome,
        "engine_result": "HOOK_CONTAINMENT" if containment_error else engine_result,
        "hook_refusal": refusal,
        "hook_containment": containment_error,
        "check_outcome": "not_run",
        "artifact": "none",
        "exit_code": 2,
        "succeeded": False,
        "hooks": counts,
        "problems": _problems_summary(run_dir),
    }
    try:
        spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
        if spec.get("yolo") is True:
            summary["yolo"] = True
        if isinstance(spec.get("execution_boundary"), dict):
            summary["execution_boundary"] = spec["execution_boundary"]
    except (OSError, ValueError, AttributeError):
        pass
    _write_json_atomic(run_dir / "summary.json", summary)
    printer(f"hooks: {counts['runs']} runs, {counts['denied']} denied, "
            f"{counts['vetoes']} vetoes, {counts['errors']} errors")
    return containment_error


def _finish_prompt_refusal(options: RunOptions, run_dir: Path, spec: dict,
                           refusal: str, printer) -> str | None:
    """Run terminal hooks and persist their counts after a pre-engine refusal."""
    from . import __version__, hook_host

    containment_error = None
    try:
        hook_host.run_session_end(
            run_dir,
            spec["hooks"],
            run_dir / "workspace",
            data={
                "outcome": "hook_refused",
                "stop_reason": "prompt_submit",
                "applied": False,
                "changed_paths": [],
                "run_dir": str(run_dir),
            },
            shell_network=options.tool_settings.shell_network,
            run_seed=str(spec["run_identity_seed"]),
            run_id=str(spec["run_identity_seed"]),
            version=__version__,
            printer=printer,
        )
    except (hook_host.HookContainmentError, hook_host.HookConfigError, OSError, ValueError) as error:
        containment_error = str(error)
        printer(f"hooks: containment: {json.dumps(containment_error, ensure_ascii=False)}")

    result = "HOOK_CONTAINMENT" if containment_error else (
        "HOOK_FAILED" if refusal.startswith("HOOK_FAILED:") else "HOOK_DENIED")
    containment_error = _write_hook_terminal_summary(
        run_dir,
        runtime_outcome="hook_containment" if containment_error else "hook_refused",
        engine_result=result,
        refusal=refusal,
        containment_error=containment_error,
        printer=printer,
    )
    return containment_error


def _configure_workspace_objects(run: Path, environment: dict, extra_env: Mapping[str, str],
                                 stateframe_home: Path | None) -> None:
    name = "STATEFRAME_WORKSPACE_OBJECTS"
    configured = environment.pop(name, "off")
    value = extra_env.get(name, os.environ.get(name, configured)).strip().lower()
    if value == "off":
        return
    if value != "on":
        raise RunError(f"{name} must be off or on")
    inherited_home = os.environ.get("STATEFRAME_HOME")
    try:
        if stateframe_home is None:
            os.environ.pop("STATEFRAME_HOME", None)
        else:
            os.environ["STATEFRAME_HOME"] = str(stateframe_home)
        with _workspace_engine_imports():
            from kernel_workspace_refs import bind_run_store

            bind_run_store(run, secrets.token_hex(32), run_id=secrets.token_hex(32))
    except (ImportError, OSError, ValueError) as error:
        raise RunError("workspace object store could not be bound to the run") from error
    finally:
        if inherited_home is None:
            os.environ.pop("STATEFRAME_HOME", None)
        else:
            os.environ["STATEFRAME_HOME"] = inherited_home
    environment[name] = value


def _validate_incomplete_policy(options: RunOptions) -> None:
    if not isinstance(options.on_incomplete, str) or options.on_incomplete not in ("auto", "review", "apply-checked"):
        raise RunError("--on-incomplete must be auto, review or apply-checked")
    if options.on_incomplete == "apply-checked" and options.in_place is not True:
        raise RunError("--on-incomplete apply-checked requires --apply-changes or apply_changes = true")


def prepare(options: RunOptions, printer=print) -> tuple[Path, workcopy.WorkCopy, dict]:
    _validate_incomplete_policy(options)
    _validate_container_launch_options(options)
    prepare_started = time.monotonic_ns()
    if options._send1_wave4 is None:
        options._send1_wave4 = _startup_optimization_enabled()
    _validate_stateframe_home_boundary(options)
    if options._stateframe_home_identity is None:
        _capture_stateframe_home_identity(options)
    explicit_test_protection = options.protect_tests is not None
    try:
        options.runner_kind, test_argv = parse_command(options.test_cmd, options.runner_kind)
        protected_globs = validate_patterns(options.protected_test_globs)
        if options.runner_kind == "generic" and not test_argv and options.check_source != "none":
            raise ValueError("a generic runner requires --test-cmd")
        if options.runner_kind == "pytest" and protected_globs:
            raise ValueError("--protected-test-glob requires a generic runner")
    except ValueError as error:
        raise RunError(str(error)) from error
    _validate_timeout(options.timeout_s)
    _remaining(options)
    mode = options.parallel_mode
    if (not isinstance(mode, str) or mode not in {"off", "auto"}
            and (not mode.isascii() or not mode.isdecimal() or int(mode) <= 0)):
        raise RunError("--parallel must be off, auto, or a positive integer")
    environment = _configured_profile(options)
    reasoning_budgets = _run_reasoning_budgets(options, environment)
    _apply_operator_reasoning_effort(environment)
    opt_in = resolve_opt_in_switches(parallel_enabled=mode != "off", profile=environment,
                                     overrides=options.extra_env, task=options.task)
    if (WRITE_FIGURES_SENTENCE_SWITCH in os.environ
            and WRITE_FIGURES_SENTENCE_SWITCH not in opt_in):
        # Explicit false/off from the shell still overrides a profile's opt-in.
        environment.pop(WRITE_FIGURES_SENTENCE_SWITCH, None)
    parallel_slots = None
    parallel_limits = None
    unit_cap_explicit = False
    if mode != "off":
        environment.update({name: value for name, value in opt_in.items()
                            if name.startswith("STATEFRAME_PARALLEL_")})
        profile_slots = environment.pop("STATEFRAME_PARALLEL_SLOTS", None)
        slot_value = options.parallel_slots if options.parallel_slots is not None else profile_slots
        slot_source = ("--parallel-slots" if options.parallel_slots is not None else
                       "STATEFRAME_PARALLEL_SLOTS (override with --parallel-slots)")
        from .engine.kernel_parallel_records import (PARALLEL_LIMIT_OPTIONS, ParallelConfigError,
                                                      ParallelLimits)
        if slot_value is not None:
            from .parallel_resources import SlotPoolError, parse_slot_pool
            try:
                parallel_slots = parse_slot_pool(slot_value, source=slot_source)
            except SlotPoolError as error:
                raise RunError(str(error)) from error
        try:
            limit_environment = {name: value for name, value in environment.items()
                                 if name not in PARALLEL_CONTROL_SWITCHES}
            parallel_limits = ParallelLimits.from_settings(limit_environment, options.parallel_cli,
                                                           prompt_budget=options._prompt_budget)
        except ParallelConfigError as error:
            raise RunError(str(error)) from error
        unit_cap_explicit = (options.parallel_cli.get("unit_max_requests") is not None
                             or "STATEFRAME_PARALLEL_SUBFRAME_MAX_REQUESTS" in environment)
    if parallel_slots is not None and mode not in {"off", "auto"} and int(mode) > len(parallel_slots):
        raise RunError(f"--parallel {mode} exceeds the --parallel-slots pool size {len(parallel_slots)}")
    if mode not in {"off", "auto"} and int(mode) > parallel_limits.max_concurrency:
        raise RunError(f"--parallel {mode} exceeds --parallel-max={parallel_limits.max_concurrency}; "
                       "raise --parallel-max or STATEFRAME_PARALLEL_MAX_CONCURRENCY")
    if options._routes is not None:
        routed_keys = {settings.get("api_key_env") for settings in options._routes.roles.values()}
        stored_names = set(environment) | set(options.extra_env) | set(options.test_env) | set(options._context_env)
        collision = sorted(name for name in stored_names if name in routed_keys)
        if collision:
            raise RunError(f"{collision[0]} is a routed api_key_env; remove that spec environment value")
    options.protect_tests = options.protect_tests or environment.get("STATEFRAME_PROTECT_TESTS", "all")
    if options.protect_tests not in {"task", "all", "off"}:
        raise RunError("--protect-tests must be task, all, or off")
    environment.pop("STATEFRAME_PROTECT_TESTS", None)
    if options.max_turns is None:
        options.max_turns = (profile_steps(options.profile) if options._configuration is None
                             else int(environment["REACT_STEPS"]))
    if options.max_turns == 0:
        # 0 = no step limit, passed through unchanged as the engine's REACT_STEPS=0. Only an engine that
        # implements it may receive it: on an older engine 0 would mean zero turns, not unlimited.
        if not engine_supports_unbounded_steps():
            raise RunError("--max-turns 0 (no step limit) needs an engine with unbounded steps; "
                           "this build's engine does not support it")
    elif options.max_turns < 1 or options.max_turns > 500:
        raise RunError("--max-turns must be 0 (no limit) or between 1 and 500")
    if not ENGINE_DIR.is_dir():
        raise RunError("engine directory missing from the package; reinstall stateframe")
    from . import hook_host, powerups
    from .powerup_prepare import prepare_run_inputs

    figure_sentence_setting = options.extra_env.get(
        WRITE_FIGURES_SENTENCE_SWITCH,
        opt_in.get(WRITE_FIGURES_SENTENCE_SWITCH, environment.get(WRITE_FIGURES_SENTENCE_SWITCH, "off")),
    )
    requested_write_figures_sentence = figure_sentence_setting.strip().lower() == "on"
    user_tool_count = len(options.tool_settings.tools_files)
    try:
        with bundled_comparison_caption_selection(requested_write_figures_sentence):
            powerup_selection = prepare_run_inputs(options, environment, printer)
            selected_skills = resolve_skills(options.skills, trusted=options.trust_skill_tools)
    except (powerups.PowerupError, SkillError, CustomToolError, OSError, ValueError) as error:
        raise RunError(str(error)) from error
    if selected_skills and str(options.extra_env.get("STATEFRAME_AGENT_LOOP", environment.get("STATEFRAME_AGENT_LOOP", "full"))).lower() == "plain":
        raise RunError("--skill requires the composed loop; plain loop does not support skills")
    if selected_skills and str(options.extra_env.get("STATEFRAME_LEAN", environment.get("STATEFRAME_LEAN", "off"))).lower() == "on":
        raise RunError("--skill requires the composed loop; lean mode does not support skills")
    records = [skill.record(trusted=options.trust_skill_tools) for skill in selected_skills]
    measurements = None
    skill_catalog_guidance_omitted = False
    if selected_skills:
        # Admission is host-owned and recorded before the child builds its first request.
        sys.path.insert(0, str(ENGINE_DIR))
        try:
            from .engine.kernel_request_diet import RequestTokenMeter
            meter = RequestTokenMeter(
                endpoint=options.endpoint.chat_url, template_overhead_tokens=0,
                auth_key=options.endpoint.api_key(), generation_endpoint=options.endpoint.chat_url,
            )
            measurements, write_figures_sentence = _admit_skill_settings(
                selected_skills, records, options.endpoint.chat_url, meter,
                write_figures_sentence=requested_write_figures_sentence,
                auth_key=options.endpoint.api_key(), generation_endpoint=options.endpoint.chat_url,
            )
            skill_catalog_guidance_omitted = requested_write_figures_sentence and not write_figures_sentence
        except SkillError as error:
            raise RunError(str(error)) from error
        finally:
            sys.path.remove(str(ENGINE_DIR))
    settings = options.tool_settings
    if options.trust_skill_tools:
        skill_files = tuple({"path": str(skill.path / "tools.json"), "digest": "pending"}
                            for skill in selected_skills if skill.tools_json_sha256)
        settings = replace(settings, tools_files=(*settings.tools_files[:user_tool_count],
                                                *skill_files, *settings.tools_files[user_tool_count:]))
    builtin_names = frozenset(("grep", "list_files", "read", "edit", "str_replace", "insert_before",
        "authored_check", "file_create", "run_tests", "read_check_receipt", "recall", "done",
        "shell", "job_wait", "job_output", "job_stop", "file_delete", "file_move", "git", "web_fetch", "git_commit", "git_branch", "skill_load"))
    mutation_environment = dict(environment)
    if "STATEFRAME_MUTATIONS" in os.environ:
        mutation_environment["STATEFRAME_MUTATIONS"] = os.environ["STATEFRAME_MUTATIONS"].strip().lower()
    mutation_environment.update(options.extra_env)
    mutation_options = mutation_spec_options(options, mutation_environment)
    builtin_names |= mutation_builtin_names({"mutations": mutation_options})
    try:
        custom = load_tool_files([Path(item["path"]) for item in settings.tools_files],
                                 builtin_names=builtin_names, shell_network=settings.shell_network)
        mcp_servers = load_mcp_files([Path(item["path"]) for item in settings.mcp_files],
                                     shell_network=settings.shell_network)
    except CustomToolError as error:
        raise RunError(str(error)) from error
    files = tuple({"path": str(Path(item["path"]).resolve()),
                   "digest": hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()}
                  for item in settings.tools_files)
    mcp_files = tuple({"path": str(Path(item["path"]).resolve()),
                       "digest": hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()}
                      for item in settings.mcp_files)
    settings = replace(settings, tools_files=files, mcp_files=mcp_files)
    options.tool_settings = settings
    hook_repo = (options.hooks_repo or options.repo).resolve()
    if options.project_hooks_resolved:
        project_hooks = hook_host.ProjectHookSelection(
            repo=hook_repo,
            hooks=options.project_hooks,
            digest=options.project_hooks_digest,
            message=None,
        )
    else:
        try:
            project_hooks = hook_host.resolve_project_hooks(
                hook_repo,
                shell_network=settings.shell_network,
                no_project_hooks=options.no_project_hooks,
            )
        except (hook_host.HookTrustError, hook_host.HookConfigError) as error:
            raise RunError(str(error)) from error
        options.project_hooks = project_hooks.hooks
        options.project_hooks_digest = project_hooks.digest
        options.project_hooks_resolved = True
        if project_hooks.message:
            printer(project_hooks.message)
    try:
        hooks = hook_host.load_hooks(
            options.hooks_files,
            repo=hook_repo,
            shell_network=settings.shell_network,
            project=project_hooks,
        )
    except (hook_host.HookTrustError, hook_host.HookConfigError) as error:
        raise RunError(str(error)) from error
    run = _resolved_run_dir(options)
    if run.exists():
        raise RunError(f"run directory already exists: {run}")
    # Checked BEFORE anything is created: a run never writes into the user's repository.
    if run.is_relative_to(options.repo.resolve()):
        raise RunError(f"--run-dir must be outside the repository: {run}")
    if hooks is not None:
        try:
            hook_host.refuse_run_dir_under_roots(run, hooks)
        except hook_host.HookConfigError as error:
            raise RunError(str(error)) from error
    check_tool_root = None
    if options.test_cmd and options._execution_boundary is None:
        message = preflight.missing_program_message(
            options.test_cmd, test_env=options.test_env, repo=options.repo,
            user_test_command=_is_user_test_command(options),
            run_probe=lambda command, cwd: run_test_cmd(
                command, cwd, test_env=options.test_env, python=_tests_python(options),
                pytest_plugins=options.pytest_plugins, deadline=options._deadline,
                test_python=_outer_test_python(options), runner_kind=options.runner_kind))
        if message is not None:
            raise RunError(message)
        tool_root = preflight.check_tool_root(
            options.test_cmd, test_env=options.test_env, repo=options.repo,
            user_test_command=_is_user_test_command(options))[0]
        if tool_root is not None:
            check_tool_root = tool_root.record()
            printer(f"check sandbox: {tool_root.root} is mounted read-only for {tool_root.program}")
    if options.run_dir is None:
        private_directory(run.parent.parent, "runs", run.name)
    else:
        run.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        private_directory(run)
    # A continued run starts from the files its first attempt started from, whatever the repository holds now.
    start = options.repo if options._capsule is None else options._capsule.source / "parent"
    work = workcopy.create(start, run / "workspace", admit_snapshot=options._send1_wave4)
    work.original = options.repo.resolve()
    instructions_record = _resolve_project_instructions(options, work.copy, environment)
    # Read-only reference copy of the starting state; the engine's finish path reads it, and
    # diffs are taken against it (never against the live original, which may change meanwhile).
    pin_parent = None
    if options._send1_wave4:
        try:
            from .workspace_start_snapshot import pin_parent
        except ModuleNotFoundError as error:
            if error.name != f"{__package__}.workspace_start_snapshot":
                raise
    if pin_parent is None:
        try:
            workcopy.copy_tree(work.copy, run / "parent", work._copies,
                               space=workcopy._CopySpace(run / "parent"))
        except OSError as error:
            workcopy._raise_disk_full(work.original, run / "parent", 1024 * 1024,
                                      (run / "parent", work.copy), error)
            raise
    else:
        pin_parent(work, run / "parent")
    work.snapshot = run / "parent"
    # Large workspaces still need retained paths for automatic file selection.
    # Only the user's request defines explicit file restrictions and obligations.
    row = build_row(work, task=options.task, checks=options.checks or None, target=options.target,
                     scope_context=options._session_context,
                     edit_paths=options.edit_paths or None, runner_kind=options.runner_kind,
                     test_command=test_argv, protected_test_globs=protected_globs,
                     protect_tests=options.protect_tests,
                     preserve_utf8_bytes=HERO_OUTPUT_ENV in options._context_env)
    original_tests = original_test_paths(
        work.snapshot, work.baseline, kind=options.runner_kind, extra_patterns=protected_globs,
        checks=(*row.get("public_check_paths", ()), *row.get("declared_check_files", ())),
        command=test_argv,
    )
    if options.protect_tests == "all":
        original_tests.update(row.get("protected_test_paths", ()))
    if options.runner_kind == "generic" and options.protect_tests != "off":
        judges = check_scripts(test_argv, work.baseline)
        original_tests.update(judges.files)
        for line in check_script_lines(judges, options.task, globs=protected_globs):
            printer(line)
    if HERO_OUTPUT_ENV in options._context_env:
        large_source_paths = editable_large_files(work, row)
        if large_source_paths:
            row["required_large_source_paths"] = sorted(large_source_paths)
    if row.get("scoped_edits") and not options.target and not options.edit_paths:
        chosen = sorted(row["files"])
        printer(f"edit scope: {len(chosen)} file(s) chosen from the task and its checks "
                f"(pass --target/--edit to choose): {', '.join(chosen)}")
    elif row.get("scope_source") == "fallback_full":
        printer(f"edit scope: nothing in the task or checks points at a file, so all "
                f"{len(row['files'])} product files are editable (pass --target/--edit to narrow)")
    if explicit_test_protection:
        row["test_wrong_wire"] = True
    if options.runner_kind == "generic":
        row["check_source"] = options.check_source
    try:
        mcp = discover_mcp(mcp_servers, work.copy, run,
                           shell_network=settings.shell_network,
                           host_authorization=settings.host_authorization is not None,
                           custom_schemas=custom.schemas(), endpoint=options.endpoint.chat_url,
                           auth_key=options.endpoint.api_key(),
                           generation_endpoint=options.endpoint.chat_url) if mcp_servers else None
    except (CustomToolError, OSError, ValueError) as error:
        raise RunError(f"MCP discovery failed: {error}") from error
    environment.update({
        "DS_URL": options.endpoint.chat_url,
        "DS_MODEL": options.endpoint.model,
        "REACT_STEPS": str(options.max_turns),
        "PYTHONHASHSEED": environment.get("PYTHONHASHSEED", "0"),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    if not (ENGINE_DIR / "kernel_checkpoint.py").is_file():
        # An engine without checkpoints refuses STATEFRAME_CHECKPOINT* settings it cannot read: drop the
        # profile's too (checkpoint_env() already returns none for it).
        for key in CHECKPOINT_ENV:
            environment.pop(key, None)
    environment.update(checkpoint_env(environment))
    # Repo-intel caches live in this attempt's worker dir, never in ~/.cache: a cache shared across
    # processes made resume skip parses the original attempt did, so the rebuilt journal and request
    # bytes diverged and replay went live early. resume archives worker/, so each attempt starts cold.
    environment["STATEFRAME_REPO_CACHE_DIR"] = str(run / "worker" / "repo-intel-cache")
    settings_file = run / "tool-settings.json"
    _write_json_atomic(settings_file, settings.as_dict(), mode=0o600)
    skills_file = run / "skill-settings.json"
    skills_record = {"schema": "stateframe-skill-settings/1", "skills": records,
                     "skills_digest": (measured_skills_digest(records, measurements)
                                       if measurements is not None else skills_digest(records)),
                     **({"measurements": measurements} if measurements is not None else {})}
    _write_json_atomic(skills_file, skills_record, mode=0o600)
    environment.update(resolve_exec_rpc_env())
    environment.update(resolve_plain_wall_env())
    environment.update(resolve_parallel_timing_env(parallel_enabled=mode != "off"))
    environment.update(opt_in)
    environment.update(options.extra_env)
    for name in HERO_SIZING_ENV:
        environment.pop(name, None)
    environment.update(options._context_env)
    from .config.resolver import (
        REASONING_BUDGET_KEY, REASONING_BUDGET_SETTINGS, reasoning_budget_environment,
    )

    reasoning_budget_environment(reasoning_budgets, environment)
    visible_gate_enabled = (environment.get("STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE", "off")
                            .strip().lower() == "on")
    _bind_visible_gate_task_metadata(row, enabled=visible_gate_enabled,
                                     runner_kind=options.runner_kind, test_command=test_argv,
                                     target=options.target)
    if visible_gate_enabled and options.runner_kind == "pytest" and options.checks and not options._checks_discovered:
        row["visible_acceptance_cases"] = list(options.checks)
    _normalize_pytest_expectations(environment)
    chart_switch = "STATEFRAME_R200_F070_TURN_CAPTIONS_CENTRAL"
    if chart_switch in environment:
        project_sources = len(project_hooks.hooks.files) if project_hooks.hooks is not None else 0
        if environment[chart_switch] != "on" or hooks is None or not any(
            hook.name == "chart-caption-audit" and hook.source_index >= project_sources
            for hook in hooks.definitions
        ):
            environment.pop(chart_switch)
    if environment.get("STATEFRAME_CONFIG_PROVENANCE") == "off":
        environment.pop("STATEFRAME_CONFIG_PROVENANCE")
    environment.pop(_STARTUP_SWITCH, None)
    # Promotion uses the recorded setting even on engines without a schedule-witness reader.
    host_schedule_witness = None
    if SCHEDULE_WITNESS_ENV in environment and SCHEDULE_WITNESS_ENV not in engine_switches():
        host_schedule_witness = environment.pop(SCHEDULE_WITNESS_ENV)
    # Host-only: the engine has no reader for it, so it is recorded beside the environment, not in it.
    host_best_checkpoint = _pop_best_checkpoint(environment)
    launch_switch = "STATEFRAME_TURN_MINIMAL_LAUNCH"
    configured_launch = environment.pop(launch_switch, None)
    ambient_launch = os.environ.get(launch_switch, "").strip()
    requested_launch = options.extra_env.get(launch_switch, ambient_launch or configured_launch)
    minimal_launch = False
    if requested_launch is not None and options._capsule is None:
        from .engine.kernel_turn_launch import enabled as minimal_launch_enabled

        try:
            minimal_launch = minimal_launch_enabled({launch_switch: requested_launch})
        except ValueError as error:
            raise RunError(str(error)) from error
    _check_settings(environment)
    if mutation_options is not None:
        environment["STATEFRAME_MUTATIONS"] = mutation_options["level"]
    else:
        environment.pop("STATEFRAME_MUTATIONS", None)
    configured_home = os.environ.get("STATEFRAME_HOME") or environment.get("STATEFRAME_HOME")
    if os.environ.get("STATEFRAME_HOME"):
        stateframe_home = _resolved_stateframe_home(run)
    else:
        stateframe_home = _resolved_stateframe_home(
            run, configured_home if isinstance(configured_home, str) else None,
        )
    _verify_stateframe_home_identity(options, stateframe_home)
    _configure_workspace_objects(run, environment, options.extra_env, stateframe_home)
    environment[RUNNER_HOME_IDENTITY_ENV] = json.dumps(
        options._stateframe_home_identity, sort_keys=True, separators=(",", ":"))
    repo_intel_background = environment.get("STATEFRAME_TURN_REPO_INTEL") == "on"
    if repo_intel_background:
        environment.pop("REPO_INTEL_CACHE_DIR", None)
    if stateframe_home is None:
        environment.pop("STATEFRAME_HOME", None)
    else:
        # The child uses the same resolved home as the host for identity and snapshot boundaries.
        environment["STATEFRAME_HOME"] = str(stateframe_home)
        if repo_intel_background:
            repo_key = hashlib.sha256(os.fsencode(options.repo.resolve())).hexdigest()
            environment["REPO_INTEL_CACHE_DIR"] = str(stateframe_home / "repo-intel" / repo_key)
    # This host-only pool is serialized separately and is not an engine STATEFRAME switch.
    environment.pop("STATEFRAME_PARALLEL_SLOTS", None)
    if mode == "off":
        for name in tuple(environment):
            if name.startswith("STATEFRAME_PARALLEL_"):
                environment.pop(name)
    else:
        for option in PARALLEL_LIMIT_OPTIONS.values():
            environment.pop(option["switch"], None)
    # Host authority wins over every caller-supplied environment overlay.
    environment["STATEFRAME_TOOL_SETTINGS_FILE"] = str(settings_file)
    environment["STATEFRAME_SKILL_SETTINGS_FILE"] = str(skills_file)
    environment.pop("SF_PROMPT_CACHE_PIN_DEGRADED_REASON", None)
    if options._cache_slot_degraded:
        # Prompt-cache reuse is optional unless an explicit slot was requested. With
        # no slot proof, disable it so secondary cache-enabled bodies also degrade.
        environment["STATEFRAME_PROMPT_CACHE"] = "off"
        environment["SF_PROMPT_CACHE_PIN_DEGRADED_REASON"] = (
            options._cache_slot_reason or "provider did not prove llama.cpp /slots"
        )
    # Slot selection is a runner-owned contract. A stale ambient value or an
    # extra environment entry must not pin a slot after discovery found none.
    environment.pop("REACT_SLOT_ID", None)
    selected_slot = options._cache_slot if options._cache_slot_selection is not None else options.slot
    if selected_slot is not None:
        environment["REACT_SLOT_ID"] = str(selected_slot)
    test_env = validate_test_env(options.test_env)
    if test_env:
        # The engine captures these at import as host task policy: the model cannot change them.
        environment.update(test_env)
        environment["STATEFRAME_TASK_ENV_KEYS"] = ",".join(sorted(test_env))
    if options.pytest_plugins:
        if options.pytest_plugins != "installed":
            raise RunError("--pytest-plugins only accepts 'installed'")
        environment["STATEFRAME_TASK_PYTEST_PLUGINS"] = "installed"
    optional_recoveries = _resolve_optional_source_settings(environment)
    if optional_recoveries:
        try:
            printer("Recovered optional engine settings: " + ", ".join(
                f"{name}={value}" for name, value in optional_recoveries))
        except OSError:
            pass  # Console failure cannot change the persisted recovery decision.
    environment_sources = {k: "profile:" + options.profile for k in environment}
    if stateframe_home is not None:
        environment_sources["STATEFRAME_HOME"] = "runner:resolved-stateframe-home"
    environment_sources["STATEFRAME_TOOL_SETTINGS_FILE"] = "runner:host-tool-settings"
    environment_sources["STATEFRAME_SKILL_SETTINGS_FILE"] = "runner:host-skill-settings"
    environment_sources[RUNNER_HOME_IDENTITY_ENV] = "runner:startup-home-identity"
    for name in opt_in:
        if name not in environment:
            continue
        if name in options.extra_env:
            environment_sources[name] = "runner:extra-env"
        elif name in CHECK_SETTINGS or os.environ.get(name, "").strip():
            environment_sources[name] = "ambient:" + name
        elif name in OPT_IN_RUNNER_DEFAULTS:
            environment_sources[name] = "runner:default-" + OPT_IN_RUNNER_DEFAULTS[name]
    if options._configuration is not None:
        from .config.catalog import by_env

        for name, value in options._configuration["environment"].items():
            entry = by_env(name)
            if entry is None or environment.get(name) != value or name in options.extra_env:
                continue
            source = options._configuration["sources"].get(entry.key)
            if source in ("user", "project", "config"):
                environment_sources[name] = f"configuration:{source}"
    if options._cache_slot_degraded:
        environment_sources["STATEFRAME_PROMPT_CACHE"] = "runner:optional-pin-degraded"
        environment_sources["SF_PROMPT_CACHE_PIN_DEGRADED_REASON"] = "runner:provider-capability-degradation"
    for key, budget in reasoning_budgets.items():
        carrier, _ = REASONING_BUDGET_SETTINGS[key]
        if carrier in environment:
            environment_sources[carrier] = f"configuration:{budget['source']}"
    if selected_slot is not None:
        environment_sources["REACT_SLOT_ID"] = "runner:" + (options._cache_slot_selection or "explicit")
    for name, _value in optional_recoveries:
        environment_sources[name] = "runner:optional-setting-recovery"
    if skill_catalog_guidance_omitted:
        environment[WRITE_FIGURES_SENTENCE_SWITCH] = "off"
        environment_sources[WRITE_FIGURES_SENTENCE_SWITCH] = "runner:skill-catalog-admission"
    if task_acceptance_host.scope_switch(environment, environment_sources,
                                         options.check_source, options.runner_kind):
        task_acceptance_host.prepare(run, row)
    # The public brief carries the same current facts as before. Keep msg as the
    # user's request alone for acceptance, review and task identity.
    if options._session_context:
        row["_bridge_ordinary_brief"] = row["msg"] + options._session_context
    from .redaction import redact_url_userinfo

    provider_records = _provider_preflight_records(options)
    # Resolve auto only for a new run. Resume inherits the recorded decision, including
    # the absence of permission on older runs, regardless of today's user settings.
    apply_checked = options.in_place is True and options.on_incomplete in ("auto", "apply-checked")
    spec = {
        "schema": "stateframe-run/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine_dir": str(ENGINE_DIR),
        "engine_source": profiles.engine_source_summary(),
        "profile": options.profile,
        **({"configuration": options._configuration} if options._configuration is not None else {}),
        "reasoning_budget": reasoning_budgets[REASONING_BUDGET_KEY],
        "reasoning_budgets": reasoning_budgets,
        **({"parallel_mode": options.parallel_mode, "parallel_limits": parallel_limits.to_json()}
           if options.parallel_mode != "off" else {}),
        "capabilities": options._capabilities,
        **({"provider_capabilities": provider_records} if provider_records else {}),
        **({"provider_context": options._provider_context}
           if options._provider_context is not None else {}),
        "chat_url": redact_url_userinfo(options.endpoint.chat_url),
        "model": redact_url_userinfo(options.endpoint.model),
        "api_key_env": options.endpoint.api_key_env,
        "max_turns": options.max_turns,
        "parent_snapshot": str(run / "parent"),
        "public_row": row,
        "original_test_hashes": {path: work.baseline[path] for path in sorted(original_tests)},
        "tool_settings": settings.as_dict(),
        **({"yolo": True} if options._cli_yolo else {}),
        **({"execution_boundary": options._execution_boundary.record()}
           if options._execution_boundary is not None else {}),
        "custom_tools_digest": custom.digest,
        "custom_executables": {tool.name: tool.executable_digest for tool in custom.tools},
        "skills": records,
        "skills_digest": skills_record["skills_digest"],
        **({"project_instructions": instructions_record} if instructions_record is not None else {}),
        **({"skills_measurements": measurements} if measurements is not None else {}),
        "environment": environment,
        "environment_sources": environment_sources,
        # Names only. A continued run keeps these values; every other size is a default of the release.
        "shell_settings": [name for name in UNMARKED_SHELL_SETTINGS
                           if name in environment and os.environ.get(name, "").strip()],
        **({"schedule_witness": host_schedule_witness} if host_schedule_witness is not None else {}),
        # Recorded on every new spec (default on); specs without the key (older runs) keep last-capture delivery.
        "best_checkpoint": host_best_checkpoint if host_best_checkpoint is not None else BEST_CHECKPOINT_DEFAULT,
        "prompt_cache_slot": {
            "slot": selected_slot,
            "selection": (options._cache_slot_selection or
                          ("explicit" if options.slot is not None else "not_selected")),
            **({"degraded": True} if options._cache_slot_degraded else {}),
            "reason": (options._cache_slot_reason or
                       ("requested by --slot" if options.slot is not None else
                        "slot discovery has not run")),
        },
        "test_cmd": options.test_cmd,
        "check_cmd": options.check_cmd,
        "check_source": options.check_source,
        **({"check_tool_root": check_tool_root} if check_tool_root is not None else {}),
        "runner_kind": options.runner_kind,
        "protected_test_globs": list(protected_globs),
        "protect_tests": options.protect_tests,
        **({"turn_launch": {"prepare_started_ns": prepare_started}} if minimal_launch else {}),
        # The engine's run-scoped ids derive from this (see _child.install_run_identity), so a resume can
        # rebuild the run's requests byte for byte.
        "run_identity_seed": secrets.token_hex(16),
        "repo": str(options.repo.resolve()),
        "in_place": options.in_place,
        **({"incomplete_write_policy": "apply-checked"} if apply_checked else {}),
        **({"incomplete_pytest_files": [repo_relative(path) for path in options.checks]}
           if apply_checked and options.runner_kind == "pytest"
           and options.checks and not options._checks_discovered else {}),
        **({"mutations": mutation_options} if mutation_options is not None else {}),
    }
    if options._capsule is not None:
        from .engine import kernel_run_capsule

        capsule = options._capsule.encoded()
        descriptor = os.open(run / kernel_run_capsule.FILE_NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(capsule)
            stream.flush()
            os.fsync(stream.fileno())
        spec["continued_from"] = {
            "run": str(options._capsule.source),
            "run_identity_seed": options._capsule.spec.get("run_identity_seed"), "turns_used": options._capsule.turns_used,
            "max_turns": options._capsule.max_turns, "files": len(options._capsule.files),
            "capsule_sha256": hashlib.sha256(capsule).hexdigest(),
            **({"failed_checks": options._capsule.failed_checks} if options._capsule.failed_checks else {}),
            **({"outside_calls": options._capsule.outside_calls} if options._capsule.outside_calls else {}),
            **({"seconds_left": options.timeout_s} if options.timeout_s is not None else {})}
    if options._send1_wave4:
        spec[_STARTUP_SPEC_KEY] = True
    if environment.get("STATEFRAME_CONFIG_PROVENANCE") == "on":
        observation = _probe_config_provenance(
            work.copy, row["msg"],
            execution_boundary_active=options._execution_boundary is not None,
        )
        if observation is not None:
            spec["config_provenance"] = observation
    if options.parallel_mode != "off":
        spec["parallel_subframe_max_requests_explicit"] = unit_cap_explicit
    if options.parallel_mode != "off" and parallel_slots is not None:
        spec["parallel_slots"] = list(parallel_slots)
    if powerup_selection.active or powerup_selection.skipped:
        spec["powerups"] = powerup_selection.record()
    if options._routes is not None:
        spec["routes"] = _redacted_route_spec(options._routes, verified_models=options._verified_route_models)
    elif options._route_accounting is not None:
        spec["route_accounting"] = options._route_accounting
    if mcp is not None:
        spec.update(mcp_tools_digest=mcp.digest, mcp_omitted=list(mcp.omitted),
                    mcp_tools=[tool.name for tool in mcp.tools],
                    mcp_schema_admission=list(mcp.budget_admission))
    if hooks is not None:
        try:
            manifest = hook_host.create_bundle(hooks, run / "hook-bundle")
            hooks_spec = hooks.as_spec(manifest)
            # Persist the pinned definitions before invoking any hook so a crash can resume
            # from the durable runner tape instead of silently skipping or repeating a hook.
            spec["hooks"] = hooks_spec
            _write_hook_spec(run, spec)
            printer(f"hooks: {len(hooks.definitions)} loaded from {len(hooks.files)} files")
            from . import __version__
            hooks_spec["start_context"] = hook_host.run_start_hooks(
                run,
                hooks_spec,
                run / "workspace",
                task=options.task,
                repo=hook_repo,
                shell_network=settings.shell_network,
                run_seed=spec["run_identity_seed"],
                run_id=spec["run_identity_seed"],
                version=__version__,
                printer=printer,
            )
            _write_hook_spec(run, spec)
        except hook_host.HookRunRefused as error:
            _reason_log.emit_refusal("runner", what="hook refused the run", why=str(error)[:300],
                                     cause_key="hook_refused", level="WARN")
            containment = _finish_prompt_refusal(options, run, spec, str(error), printer)
            if containment:
                raise HookContainmentRunError(f"HOOK_CONTAINMENT: {containment}") from error
            result = "HOOK_FAILED" if str(error).startswith("HOOK_FAILED:") else "HOOK_DENIED"
            raise HookRefusedRunError(f"hook refused run: {error}", result=result) from error
        except hook_host.HookContainmentError as error:
            detail = str(error)
            _reason_log.emit_reason("invariant", "hook_containment", "runner",
                                    "hook containment could not be verified", detail[:300], level="ERROR")
            _write_hook_terminal_summary(
                run,
                runtime_outcome="hook_containment",
                engine_result="HOOK_CONTAINMENT",
                containment_error=detail,
                printer=printer,
            )
            raise HookContainmentRunError(f"HOOK_CONTAINMENT: {error}") from error
        except hook_host.HookConfigError as error:
            raise RunError(str(error)) from error
    if hooks is None:
        _write_run_spec_atomic(run, spec)
    return run, work, spec


def _child_env(options: RunOptions) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in PASS_ENV}
    env.update({k: v for k, v in os.environ.items() if k in USER_ENV and v.strip()})
    if options.endpoint is not None and options.endpoint.api_key_env:
        env[options.endpoint.api_key_env] = options.endpoint.api_key()
    if options._routes is not None:
        for settings in options._routes.roles.values():
            name = settings.get("api_key_env")
            if isinstance(name, str):
                env[name] = os.environ[name]
    selected_slot = options._cache_slot if options._cache_slot_selection is not None else options.slot
    if selected_slot is not None:
        env["REACT_SLOT_ID"] = str(selected_slot)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env[RUNNER_HOME_IDENTITY_ENV] = json.dumps(
        options._stateframe_home_identity, sort_keys=True, separators=(",", ":"))
    return env


def auto_parallel_concurrency(spec: dict[str, object], max_concurrency: int) -> int:
    """Resolve auto against distinct configured model endpoints at the launch boundary."""
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError("max_concurrency must be a positive integer")
    from .parallel_resources import SlotPoolError, idle_slots, parse_slot_pool

    try:
        pool = parse_slot_pool(spec.get("parallel_slots"), source="--parallel-slots in run spec")
    except SlotPoolError as error:
        raise RunError(str(error)) from error

    main = spec.get("chat_url")
    if not isinstance(main, str) or not main:
        raise RunError("subframe auto mode needs a configured model endpoint")
    endpoints = [main.removesuffix(CHAT_SUFFIX)]
    routes = spec.get("routes")
    if isinstance(routes, dict):
        configured = routes.get("roles") if isinstance(routes.get("roles"), dict) else routes
        for route in configured.values():
            if isinstance(route, dict):
                candidate = route.get("endpoint") or route.get("chat_url")
                if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
                    endpoints.append(candidate.removesuffix(CHAT_SUFFIX))
    total = 0
    for endpoint in dict.fromkeys(endpoints):
        idle = idle_slots(endpoint)
        if idle is None and pool is None:
            return max_concurrency
        if pool is None:
            total += len(idle)
        elif idle is None:
            total += len(pool)
        else:
            idle_set = set(idle)
            total += sum(slot in idle_set for slot in pool)
    return min(total, max_concurrency)


def _slot_id(entry: dict) -> int | None:
    slot_id = entry.get("id")
    if type(slot_id) is not int or slot_id < 0:
        slot_id = entry.get("id_slot")
    return slot_id if type(slot_id) is int and slot_id >= 0 else None


def _idle_slots(slots: object) -> tuple[list[int], bool]:
    """Return uniquely reported idle slots in order and whether status was usable."""
    if not isinstance(slots, list):
        return [], False
    by_id: dict[int, bool] = {}
    duplicates: set[int] = set()
    for entry in slots:
        if not isinstance(entry, dict):
            continue
        slot_id = _slot_id(entry)
        processing = entry.get("is_processing")
        if slot_id is None or type(processing) is not bool:
            continue
        if slot_id in by_id:
            duplicates.add(slot_id)
        else:
            by_id[slot_id] = processing
    usable = not slots or bool(by_id)
    idle = sorted(slot_id for slot_id, processing in by_id.items()
                   if not processing and slot_id not in duplicates)
    return idle, usable


def _idle_slot(slots: object) -> tuple[int | None, bool]:
    """Return the lowest reported idle slot and whether status was usable."""
    idle, usable = _idle_slots(slots)
    return (idle[0] if idle else None), usable


def _acquire_run_slot(endpoint: str, idle: list[int]) -> tuple[int | None, int | None]:
    """Lock a run's slot separately from the subframe handoff leases."""
    if not idle:
        return None, None
    try:
        import fcntl
        home = safe_home()
        if home is None:
            return idle[0], None
        digest = hashlib.sha256(endpoint.encode("utf-8")).hexdigest()[:16]
        directory = private_directory(home / ".stateframe", "run-slots", digest)
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
        for slot in idle:
            descriptor = os.open(directory / f"{slot}.lock", flags, 0o600)
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise OSError("run slot lock is not a regular file")
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(descriptor)
                continue
            except (AttributeError, OSError):
                os.close(descriptor)
                raise
            return slot, descriptor
    except (AttributeError, ImportError, OSError):
        return idle[0], None
    return None, None


def _release_run_slot(descriptor: int) -> None:
    """Unlock explicitly: a forked child may still hold a copy of the descriptor."""
    try:
        import fcntl
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    except (AttributeError, ImportError, OSError):
        pass
    try:
        os.close(descriptor)
    except OSError:
        pass


REQUIRED_SLOT_TOKENS = 65_536  # the default slot; a run uses options._context_tokens


def check_slot_context(options: RunOptions, printer=print) -> Endpoint.SlotObservation | None:
    """Refuse a server whose context slots are smaller than the prompt budget needs.

    Only a server that reports per-slot ``n_ctx`` on ``/slots`` (llama.cpp) is checked; one that does not
    expose slots is not refused (the requirement stays in the banner and docs).
    """
    assert options.endpoint is not None
    capabilities = _provider_capabilities_for(
        options.endpoint.chat_url, options.endpoint.api_key(), options,
    )
    if not capabilities.slots:
        return
    endpoint = replace(options.endpoint, timeout_s=min(options.endpoint.timeout_s, _remaining(options)))
    pilot = getattr(options, "_send1_wave4", False)
    try:
        if pilot:
            slots = _provider_slots(options, endpoint, options._provider_epoch,
                                    static=options.slot is not None)
            observed_at = time.monotonic()
        else:
            slots = endpoint.get_slots()
    except (OSError, TimeoutError, EndpointError, ValueError) as error:
        _reason_log.emit_reason("fallback", "slot_status_unavailable", "runner",
                                "context slot check skipped; server slot status unavailable",
                                type(error).__name__, level="WARN")
        return
    sizes = [s["n_ctx"] for s in slots or [] if isinstance(s, dict) and type(s.get("n_ctx")) is int]
    need = options._context_tokens
    if sizes and min(sizes) < need:
        raise RunError(f"the server's context slot holds {min(sizes):,} tokens; StateFrame needs "
                       f"{need:,} per slot. Restart the server with a larger context, or set "
                       f"{CONTEXT_TOKENS_ENV} to the slot size your server has. "
                       f"For llama.cpp use {need} x the number of slots as the value of --ctx-size")
    # With llama.cpp --kv-unified every slot reports the TOTAL cache as its n_ctx, so N slots that each
    # report exactly the per-run size may be sharing one cache of that size: concurrent runs then overflow.
    # /slots cannot tell the two layouts apart, so warn instead of refusing a correctly sized server.
    if len(sizes) > 1 and len(set(sizes)) == 1 and sizes[0] < need * len(sizes):
        printer(f"note: the server reports {len(sizes)} slots of {sizes[0]:,} tokens. That is fine if each slot has "
                f"its own cache. Only if the server uses --kv-unified is it undersized: then all slots share one "
                f"{sizes[0]:,}-token cache and runs at the same time can overflow it; use "
                f"--ctx-size = {need} x --parallel ({need * len(sizes):,} here).")

    if pilot and slots is not None:
        return Endpoint.SlotObservation(slots, observed_at, options.endpoint.base_url, options.endpoint.api_key())
    return None


def _select_prompt_cache_slot(
    options: RunOptions, printer=print, observation: Endpoint.SlotObservation | None = None,
) -> None:
    """Use an explicit slot or pin one reported idle by a local llama.cpp server."""
    if options._run_slot_fd is not None:  # selecting again: the provider may have fewer slots now
        descriptor, options._run_slot_fd = options._run_slot_fd, None
        _release_run_slot(descriptor)
    options._cache_slot = None
    options._cache_slot_selection = None
    options._cache_slot_reason = None
    options._cache_slot_degraded = False
    assert options.endpoint is not None
    from .engine.kernel_provider_dialect import require_feature
    capabilities = _provider_capabilities_for(
        options.endpoint.chat_url, options.endpoint.api_key(), options,
    )
    environment = _configured_profile(options)
    environment.update(options.extra_env)
    unpinned = options.extra_env.get(
        "STATEFRAME_PROMPT_CACHE_UNPINNED",
        os.environ.get("STATEFRAME_PROMPT_CACHE_UNPINNED",
                       environment.get("STATEFRAME_PROMPT_CACHE_UNPINNED", "off")),
    )
    if unpinned == "on":
        if options.slot is not None:
            raise RunError("--slot conflicts with STATEFRAME_PROMPT_CACHE_UNPINNED=on")
        require_feature(capabilities, "prompt-cache unpinned")
        options._cache_slot_selection = "unpinned"
        options._cache_slot_reason = "llama.cpp selects a slot for each request"
        printer("cache: unpinned slot (cache_prompt on)")
        return
    if options.slot is not None:
        if type(options.slot) is not int or options.slot < 0:
            raise RunError("--slot must be a nonnegative integer")
        require_feature(
            capabilities, "prompt-cache pinned slot", slots=True, slot_id=options.slot,
        )
        slot = options.slot
        selection = "explicit"
        reason = "requested by --slot"
    else:
        if not capabilities.slots:
            options._cache_slot_selection = "not_pinned"
            if capabilities.dialect == "llama.cpp":
                # A proven llama.cpp without slot status was unpinned before dialect
                # probing; no optional pin or prompt-cache mode has been degraded.
                options._cache_slot_reason = "server did not expose usable slot status"
                printer("cache: server does not expose slots; not pinned")
            else:
                options._cache_slot_degraded = True
                options._cache_slot_reason = (
                    "provider did not prove llama.cpp /slots; optional prompt-cache pin dropped"
                )
                printer("cache: prompt-cache pin dropped because provider did not prove llama.cpp /slots")
            return
        remaining = _remaining(options)
        if observation is not None:
            slots = _provider_probe(options, observation.current_slots, options.endpoint)
            if slots is None:
                refreshed = check_slot_context(options, printer)
                slots = refreshed.slots if refreshed is not None else None
        else:
            endpoint = replace(options.endpoint, timeout_s=min(options.endpoint.timeout_s, remaining))
            try:
                if getattr(options, "_send1_wave4", False):
                    slots = _provider_slots(options, endpoint, options._provider_epoch)
                else:
                    slots = endpoint.get_slots()
            except (OSError, TimeoutError, EndpointError, ValueError) as error:
                _reason_log.emit_reason("fallback", "cache_slot_status_unavailable", "runner",
                                        "prompt-cache slot pin skipped; server slot status unavailable",
                                        type(error).__name__, level="WARN")
                slots = None
        idle, usable = _idle_slots(slots)
        slot, options._run_slot_fd = _acquire_run_slot(options.endpoint.base_url, idle)
        all_idle_slots_locked = bool(idle) and slot is None
        if slot is None:
            options._cache_slot_selection = "not_pinned"
            options._cache_slot_reason = (
                "server did not expose usable slot status" if slots is None or not usable else
                "all idle server slots are pinned by other runs" if all_idle_slots_locked else
                "server reported no idle slots")
            if slots is None or not usable:
                printer("cache: server does not expose slots; not pinned")
            elif all_idle_slots_locked:
                printer("cache: all idle server slots are pinned by other runs; not pinned")
            else:
                printer("cache: no idle server slots; not pinned")
            return
        selection = "automatic_idle"
        reason = "lowest uniquely reported idle slot from loopback GET /slots"

    options._cache_slot = slot
    options._cache_slot_selection = selection
    options._cache_slot_reason = reason
    environment = _configured_profile(options)
    environment.update(options.extra_env)
    cache_mode = environment.get("STATEFRAME_PROMPT_CACHE", "off")
    cache_label = "on" if cache_mode == "on" else "off"
    printer(f"cache: pinned slot {slot} (cache_prompt {cache_label})")


def _route_defaults(options: RunOptions) -> dict[str, object]:
    assert options.endpoint is not None
    switches = _configured_profile(options)
    return {
        "endpoint": options.endpoint.base_url, "model": options.endpoint.model,
        "api_key_env": options.endpoint.api_key_env,
        "temperature": float(switches.get("REACT_TEMP", "1.0")),
        "max_tokens": int(options._context_env.get(
            HERO_OUTPUT_ENV, switches.get("REACT_MAX_OUTPUT_TOKENS", "24000"))),
        "timeout_s": float(switches.get("REACT_REQUEST_TIMEOUT_S", "1800")),
        "slot": options._cache_slot,
        "context_tokens": options._context_tokens,
        "allow_remote": not _is_loopback(options.endpoint.base_url),
    }


def _probe_config_provenance(root: Path, task: str, *,
                             execution_boundary_active: bool = False) -> dict[str, object] | None:
    from .engine.kernel_execution_policy import (
        ExecutionPolicyError, capability_report, run_sandboxed,
    )
    from .engine.kernel_test_isolation import host_task_network

    # The outer container boundary deliberately replaces per-command sandboxing for
    # ordinary tools. A host-selected shared container network does likewise for
    # network isolation. A provenance probe is arbitrary task code, so it must not
    # run in either broader boundary.
    if execution_boundary_active or host_task_network() == "container":
        return None

    with _workspace_engine_imports():
        from kernel_host_facts import (
            CONFIG_PROVENANCE_LIMIT,
            ConfigProvenance,
            config_provenance_declaration,
            config_provenance_revision,
            digest,
            parse_config_provenance_json,
        )

        declaration = config_provenance_declaration(task)
        if declaration is None:
            return None
        argv, paths = declaration
        revision = config_provenance_revision(root, paths)
        if revision is None:
            return None
        try:
            capabilities = capability_report()
        except (OSError, RuntimeError, ValueError):
            return None
        if (not capabilities.available or not capabilities.network_isolated
                or not capabilities.path_contained):
            return None
        try:
            probe = run_sandboxed(argv, root, env={}, output_limit=CONFIG_PROVENANCE_LIMIT,
                                  readonly_workspace=True)
            if (probe.completed.returncode or probe.timed_out or probe.output_truncated
                    or probe.cleanup_finding or probe.execution_stop is not None
                    or not probe.capabilities.network_isolated or not probe.capabilities.path_contained
                    or config_provenance_revision(root, paths) != revision):
                return None
            result = parse_config_provenance_json(probe.completed.stdout)
        except (ExecutionPolicyError, OSError, ValueError, RecursionError):
            return None
    fact = ConfigProvenance.from_probe(result, digest({"argv": argv, "paths": paths}), revision)
    return fact.to_dict() if fact is not None else None


def _resolve_routes(options: RunOptions) -> routes.RouteTable:
    environment = None
    if options._configuration is not None and isinstance(options._recorded_routes, dict):
        # The route table also includes overrides supplied by the original
        # --route flags, including in records written before they were cataloged.
        saved_roles = options._recorded_routes.get("roles")
        if isinstance(saved_roles, dict):
            environment = dict(os.environ)
            for name in options._configuration["environment"].keys() & _ROUTE_CARRIERS.keys():
                role, route_field = _ROUTE_CARRIERS[name]
                settings = saved_roles.get(role)
                if isinstance(settings, dict) and route_field in settings:
                    value = settings[route_field]
                    if value is None:
                        environment.pop(name, None)
                    else:
                        environment[name] = str(value)
    snapshot = (options._configuration or {}).get("profile")
    profile_routes = snapshot["routes"] if snapshot is not None else profiles.load_routes(options.profile)
    table = routes.resolve(_route_defaults(options), cli=options.route_cli, file=options.routes_file,
                           profile=profile_routes, recorded=options._recorded_routes,
                           recorded_default=options._recorded_route_default, environ=environment,
                           # A run that started without routes must not send code to a server of today's settings.
                           ambient=options._capsule is None)
    options._route_accounting = routes.accounting_config(table)
    return table


def _routed_endpoint(settings: dict[str, object]) -> Endpoint:
    return Endpoint(str(settings["endpoint"]), str(settings["model"]),
                    settings.get("api_key_env") or None,
                    min(float(settings.get("timeout_s") or 10), 10),
                    bool(settings.get("allow_remote")))


_QWEN_CODER_ROUTE_ALIAS = re.compile(
    r"sk-qwen(?:[0-9]{1,2}(?:\.[0-9]{1,2})?-coder-[0-9]{1,3}b|3-coder-30b-a3b-instruct)",
    re.ASCII | re.IGNORECASE,
)


def _check_routed_model(options: RunOptions, endpoint: Endpoint, role: str, sources: dict,
                        epoch: ProviderEpoch | None) -> bool:
    try:
        probe = _provider_model(options, endpoint, epoch)
    except EndpointError as error:
        raise RunError(f"route {role} {error}; change {role}.endpoint or {role}.model") from None
    model_found = probe.get("model_found")
    locally_advertised = model_found is True and _is_loopback(endpoint.base_url)
    # A provider can omit its model listing. Require a whole, recognizable alias
    # before exempting a key-shaped name from route spec redaction in that case.
    unlisted_alias = (model_found is None and probe.get("models_listed") is False
                      and _QWEN_CODER_ROUTE_ALIAS.fullmatch(endpoint.model) is not None)
    if locally_advertised or unlisted_alias:
        api_key = endpoint.api_key()
        if not api_key or api_key not in endpoint.model:
            options._verified_route_models.add((endpoint.base_url, endpoint.model, endpoint.api_key_env))
    if model_found is not False:
        return True
    if not (role.partition(" (unit ")[0] == "decide2" and sources.get("model") == "default"):
        raise RunError(f"route {role} endpoint does not serve model {endpoint.model!r}; "
                       f"change {role}.model or {role}.endpoint")
    return False


def _probe_routes(options: RunOptions, printer=print, *, resume_roles: dict | None = None,
                  warnings: list[str] | None = None, tokenizer_url: str | None = None) -> None:
    options._provider_route_dialects.clear()
    options._verified_route_models.clear()
    table = _resolve_routes(options)
    if not table.active:
        options._routes = None
        return
    from .engine.kernel_launch_identity_cost import reasoning_profile
    from .engine.kernel_provider_dialect import origin_of, reasoning_controls_summary
    from .redaction import redact_url_userinfo

    provider_environment = _provider_environment(options)
    selected_profile = reasoning_profile(environ=provider_environment)
    assert options.endpoint is not None
    from .engine.kernel_provider_dialect import require_routed_static_slot
    mismatched = [role for role, settings in table.roles.items()
                  if routes.uses_other_model(role, settings["model"], options.endpoint.model)
                  and table.sources[role].get("tokenizer", "default") == "default"]
    if tokenizer_url is None:
        tokenizer_url = provider_environment.get("LLAMA_CPP_TOKENIZE_URL")
    if tokenizer_url and mismatched:
        raise RunError(f"LLAMA_CPP_TOKENIZE_URL is set while route {mismatched[0]} uses another model; set "
                       f"{mismatched[0]}.tokenizer or unset LLAMA_CPP_TOKENIZE_URL")
    base_provider_capabilities = _provider_capabilities_for(
        options.endpoint.chat_url, options.endpoint.api_key(), options,
    )
    checked: set[tuple[str, str, str | None]] = set()
    slots_by_endpoint: dict[str, object] = {}
    provider_routes: dict[str, dict[str, str]] = {}
    # Resolve default-endpoint auto pins before constructing probe endpoints. The
    # resolved table may be inactive, and Endpoint construction can print a warning.
    for role, settings in table.roles.items():
        if settings.get("slot") != "auto" or settings.get("endpoint") != options.endpoint.base_url:
            continue
        require_routed_static_slot(base_provider_capabilities)
        if options.endpoint.base_url not in slots_by_endpoint:
            slots_by_endpoint[options.endpoint.base_url] = _provider_slots(
                options, options.endpoint, options._provider_epoch,
            )
        if options._provider_epoch is not None and options._provider_epoch.invalidated:
            base_provider_capabilities = _provider_capabilities_for(
                options.endpoint.chat_url, options.endpoint.api_key(), options,
            )
            require_routed_static_slot(base_provider_capabilities)
        recorded = (resume_roles or {}).get(role, {})
        selected = recorded.get("slot") if type(recorded.get("slot")) is int else None
        if selected is None:
            selected, _ = _idle_slot(slots_by_endpoint[options.endpoint.base_url])
        if selected is None:
            raise RunError(f"route {role}.slot = auto found no idle slot at {options.endpoint.base_url}; "
                           "choose a slot number or free a server slot")
        settings["slot"] = selected
    baseline = _route_defaults(options)
    if not routes.request_settings_changed(table, baseline, environ=os.environ):
        options._routes = None
        return
    def effective_unit_routes():
        overrides = table.unit_overrides()
        if not overrides:
            return
        classes = {"default", *(name[5:] for name in overrides if name.startswith("unit."))}
        for request_role in routes.ROLES:
            if request_role == "unit":
                continue
            for unit_class in sorted(classes):
                settings, origins = table.resolve_with_origins(request_role, unit_class=unit_class)
                sources = {field: layer for field, (layer, _scope) in origins.items()}
                yield f"{request_role} (unit {unit_class})", settings, sources

    from .engine.kernel_routing_schema import routing_v2
    schema_v2 = routing_v2()
    for role, settings, sources in chain(
            ((role, settings, table.sources[role]) for role, settings in table.roles.items()),
            effective_unit_routes()):
        endpoint = _routed_endpoint(settings)
        epoch = _read_provider_epoch(options, endpoint, role) if options._send1_wave4 and not options._resuming else None
        epoch_args = {"epoch": epoch} if options._provider_epoch is not None or epoch is not None else {}
        provider_capabilities = _provider_capabilities_for(
            endpoint.chat_url, endpoint.api_key(), options, **epoch_args,
        )
        if (endpoint.base_url != options.endpoint.base_url
                and sources.get("slot") == "default"):
            # A pin discovered on the default server is not a pin on this one.
            settings["slot"] = None
        selected_slot = settings.get("slot")
        if selected_slot == "auto":
            require_routed_static_slot(provider_capabilities)
        elif type(selected_slot) is int:
            require_routed_static_slot(provider_capabilities, selected_slot)
        identity = (endpoint.base_url, endpoint.model, endpoint.api_key_env)
        if epoch is not None or identity not in checked:
            if _check_routed_model(options, endpoint, role, sources, epoch):
                checked.add(identity)
        if epoch is not None:
            # Static answers carry no occupancy and only apply to this route's proof.
            slots = (_provider_slots(options, endpoint, epoch, static=selected_slot != "auto")
                     if provider_capabilities.slots else None)
            if epoch.invalidated:
                _check_routed_model(options, endpoint, role, sources, None)
                provider_capabilities = _provider_capabilities_for(
                    endpoint.chat_url, endpoint.api_key(), options, epoch=None,
                )
                if selected_slot == "auto" or type(selected_slot) is int:
                    require_routed_static_slot(provider_capabilities, selected_slot
                                               if type(selected_slot) is int else None)
                slots = (_provider_slots(options, endpoint, None)
                         if provider_capabilities.slots else None)
        else:
            if endpoint.base_url not in slots_by_endpoint:
                slots_by_endpoint[endpoint.base_url] = (
                    _provider_slots(options, endpoint, None) if provider_capabilities.slots else None
                )
            slots = slots_by_endpoint[endpoint.base_url]
        selected = settings.get("slot")
        if selected == "auto":
            recorded = (resume_roles or {}).get(role, {})
            selected = recorded.get("slot") if type(recorded.get("slot")) is int else None
            if selected is None:
                selected, _ = _idle_slot(slots)
            if selected is None:
                raise RunError(f"route {role}.slot = auto found no idle slot at {endpoint.base_url}; "
                               "choose a slot number or free a server slot")
            settings["slot"] = selected
            require_routed_static_slot(provider_capabilities, selected)
        if selected is not None and isinstance(slots, list) and slots and not any(
                isinstance(entry, dict) and _slot_id(entry) == selected
                for entry in slots):
            raise RunError(f"route {role}.slot {selected} is not reported by {endpoint.base_url}; "
                           "choose a slot this server reports or use slot = 'auto'")
        slot_entries = [entry for entry in slots or [] if isinstance(entry, dict) and
                        (selected is None or _slot_id(entry) == selected)]
        sizes = [entry["n_ctx"] for entry in slot_entries if type(entry.get("n_ctx")) is int]
        configured_context = int(settings.get("context_tokens") or options._context_tokens)
        # MR-6(a): under schema 2 only main-frame routes must match the run frame; other routes
        # (decide2, subframes) must fit their own configured context. Schema 1 is unchanged.
        own_frame = schema_v2 and not routes.is_main_frame_route(role)
        if not own_frame and configured_context < options._context_tokens:
            raise RunError(f"route {role}.context_tokens={configured_context} is smaller than this run's "
                           f"{options._context_tokens:,}-token frame; raise it or lower STATEFRAME_CONTEXT_TOKENS")
        explicit = bool(options._context_env.get(CONTEXT_TOKENS_ENV))
        need = options._context_tokens if explicit and not own_frame else configured_context
        if sizes and (min(sizes) < need or explicit and not own_frame and any(size != need for size in sizes)):
            size = min(sizes)
            raise RunError(f"route {role} model {endpoint.model} has a {size:,}-token slot; this run's frames "
                           f"need {need:,} ({options._prompt_budget:,} prompt + reply). Give {role} a model "
                           f"with a {need:,}-token slot, or run with {CONTEXT_TOKENS_ENV}={size}")
        if not _is_loopback(endpoint.base_url):
            warning = (f"WARNING: route {role} uses remote endpoint "
                       f"{redact_url_userinfo(endpoint.base_url)}; "
                       "source code will leave the machine")
            if warnings is None:
                print(warning, file=sys.stderr)
            else:
                warnings.append(warning)
        tokenizer = settings.get("tokenizer")
        if tokenizer:
            try:
                tokenizer_key = (endpoint.api_key_env
                                 if origin_of(str(tokenizer)) == origin_of(endpoint.chat_url) else None)
                tokenizer_endpoint = Endpoint(str(tokenizer), endpoint.model, tokenizer_key,
                                              endpoint.timeout_s, bool(settings.get("allow_remote")))
                tokenizer_epoch = (_read_provider_epoch(options, tokenizer_endpoint, f"{role}.tokenizer")
                                   if options._send1_wave4 and not options._resuming else None)
                result = _provider_model(options, tokenizer_endpoint, tokenizer_epoch)
            except EndpointError as error:
                raise RunError(f"route {role}.tokenizer cannot be used: {error}; change {role}.tokenizer") from None
            if result.get("model_found") is not True:
                raise RunError(f"route {role}.tokenizer does not list model {endpoint.model!r}; "
                               f"change {role}.tokenizer to a server for that model")
        provider_routes[role] = {
            "origin": origin_of(endpoint.chat_url),
            "dialect": provider_capabilities.dialect,
            "reason": provider_capabilities.reason,
            "reasoning_controls": reasoning_controls_summary(
                provider_capabilities.dialect,
                reasoning_off=selected_profile.off,
                environ=provider_environment,
            ),
        }
    # An auto slot is an effective setting: hash the resolved table the engine receives.
    table = routes.with_effective_roles(routes.RouteTable(table.roles, table.sources, True, ""))
    options._routes = table
    options._provider_route_dialects.update(provider_routes)
    from urllib.parse import urlsplit

    for role, settings in table.roles.items():
        safe_endpoint = redact_url_userinfo(str(settings["endpoint"]))
        host = urlsplit(safe_endpoint).netloc
        locality = "local" if _is_loopback(str(settings["endpoint"])) else "remote"
        slot = f", slot {settings['slot']}" if settings.get("slot") is not None else ""
        inherited = all(source == "default" for source in table.sources[role].values())
        route_provider = provider_routes.get(role)
        if route_provider is None:
            continue
        if inherited:
            printer(f"route {role}: default ({settings['model']} at {host}, {locality}{slot}); "
                    f"provider {route_provider['dialect']} ({route_provider['reason']})")
        else:
            printer(f"route {role}: {settings['model']} at {host} ({locality}{slot}); "
                    f"provider {route_provider['dialect']} ({route_provider['reason']})")


def _provider_preflight_summary(options: RunOptions) -> str:
    from .engine.kernel_launch_identity_cost import reasoning_profile
    from .engine.kernel_provider_dialect import reasoning_controls_summary

    environment = _provider_environment(options)
    profile = reasoning_profile(environ=environment)
    default = _provider_capabilities_for(
        options.endpoint.chat_url, options.endpoint.api_key(), options,
    )
    default_controls = reasoning_controls_summary(
        default.dialect, reasoning_off=profile.off, environ=environment,
    )
    result = (f"provider dialect: {default.dialect} ({default.reason}); "
              f"{default_controls}")
    if options._provider_route_dialects:
        routes_summary = " | ".join(
            f"{role}@{record['origin']}={record['dialect']} ({record['reason']}); "
            f"{record['reasoning_controls']}"
            for role, record in sorted(options._provider_route_dialects.items())
        )
        result += "; routes: " + routes_summary
    return result


def _provider_preflight_warnings(capabilities: Mapping[str, object]) -> list[str]:
    """One warning per origin whose dialect is a transient-failure fallback.

    The engine child receives these capabilities pre-proven and never re-probes,
    so the operator is told here, once, next to the provider dialect line.
    """
    from .engine.kernel_provider_dialect import probe_degradation_warning

    warnings: list[str] = []
    for origin, capability in sorted(capabilities.items()):
        if not isinstance(origin, str) or getattr(capability, "probe_degradation", None) is None:
            continue
        warning = probe_degradation_warning(capability, origin)
        if warning is not None:
            warnings.append(warning)
    return warnings


def _normalize_pytest_expectations(environment: dict[str, str]) -> None:
    name = "STATEFRAME_PYTEST_EXPECTATIONS"
    value = environment.get(name, "off")
    if value == "off":
        environment.pop(name, None)  # Keep the released environment and journal snapshot.
    elif value != "on":
        raise RunError(f"{name} must be off or on")


def _provider_environment(options: RunOptions) -> dict[str, str]:
    """Resolve the same operator/profile environment used by the engine."""
    result = dict(os.environ)
    profile = _configured_profile(options)
    result.update(profile)
    result.update(resolve_opt_in_switches(
        parallel_enabled=options.parallel_mode != "off", profile=profile,
        overrides=options.extra_env, task=options.task))
    result.update(options.extra_env)
    _normalize_pytest_expectations(result)
    if options.parallel_mode == "off":
        result = {name: value for name, value in result.items()
                  if not name.startswith("STATEFRAME_PARALLEL_")}
    return result


def _apply_operator_reasoning_effort(
    environment: dict[str, str], *, environ: Mapping[str, str] | None = None,
) -> None:
    """Preserve the shell's reasoning settings in the isolated run spec.

    The child purges inherited REACT_* variables before installing that spec.
    Profile values keep precedence; command-specific extra_env is applied later.
    """
    from .engine.kernel_launch_identity_cost import SIDE_CALL_REASONING_EFFORT_ENV

    source = os.environ if environ is None else environ
    value = source.get("REACT_REASONING_EFFORT")
    if "REACT_REASONING_EFFORT" not in environment and isinstance(value, str) and value.strip():
        environment["REACT_REASONING_EFFORT"] = value
    if SIDE_CALL_REASONING_EFFORT_ENV in source:
        environment.setdefault(SIDE_CALL_REASONING_EFFORT_ENV, source[SIDE_CALL_REASONING_EFFORT_ENV])


def _provider_capabilities_for(endpoint: str, key: str, options: RunOptions, *,
                               epoch=_DEFAULT_PROVIDER_EPOCH):
    from .engine.kernel_provider_dialect import capabilities_for

    if epoch is _DEFAULT_PROVIDER_EPOCH:
        epoch = getattr(options, "_provider_epoch", None)
    environment = _provider_environment(options)
    if epoch is None:
        return capabilities_for(endpoint, key, cache=options._provider_capabilities, environ=environment)
    return _provider_probe(
        options, capabilities_for, endpoint, key, cache=options._provider_capabilities,
        environ=environment, epoch=epoch,
    )


def _provider_probe(options: RunOptions, probe, *args, **kwargs):
    # Provider adapters keep their existing live API. A recorded run can opt
    # into persistent hints while resume preflight keeps the existing checks.
    if not options._send1_wave4 or options._resuming:
        if not _startup_optimization_enabled():
            return probe(*args, **kwargs)
        from .send1_wave4 import launch_selection

        with launch_selection(False):
            return probe(*args, **kwargs)
    from .send1_probe_cache import launch_scope

    with launch_scope(True, options._stateframe_home_identity):
        return probe(*args, **kwargs)


def _read_provider_epoch(options: RunOptions, endpoint: Endpoint, route: str) -> ProviderEpoch | None:
    if not options._send1_wave4 or options._resuming:
        return None
    proof = getattr(endpoint, "provider_epoch", None)
    if proof is None:
        return None
    from . import send1_probe_cache, startup_cache_writes

    if not send1_probe_cache.reads_available():
        def seed_provider_facts():
            epoch = _provider_probe(options, proof, route)
            if epoch is None:
                return
            _provider_model(options, endpoint, epoch)
            from .engine.kernel_provider_dialect import capabilities_for

            capabilities = _provider_probe(options, capabilities_for, endpoint.chat_url, endpoint.api_key(),
                                           cache={}, environ=_provider_environment(options), epoch=epoch)
            if capabilities.slots:
                _provider_slots(options, endpoint, epoch, static=True)

        startup_cache_writes.defer("provider-facts", seed_provider_facts)
        return None
    return _provider_probe(options, proof, route)


def _provider_model(options: RunOptions, endpoint: Endpoint, epoch: ProviderEpoch | None):
    if epoch is None:
        return endpoint.probe()
    return _provider_probe(options, endpoint.probe, epoch=epoch)


def _provider_slots(options: RunOptions, endpoint: Endpoint, epoch: ProviderEpoch | None,
                    *, static: bool = False):
    if epoch is None:
        return endpoint.get_slots()
    return _provider_probe(options, endpoint.get_slots, epoch=epoch, static=static)


def _effective_provider_context(advertised: int, configured: int | None, ceiling: int) -> int:
    return min(advertised, ceiling if configured is None else configured)


def _primary_model_probe(options: RunOptions, endpoint: Endpoint,
                         epoch: ProviderEpoch | None = None) -> tuple[dict[str, object], EndpointModelListingError | None]:
    try:
        facts = _provider_model(options, endpoint, epoch)
    except EndpointModelListingError as error:
        return {"provider_context": {"value": None, "source": "models", "status": error.status}}, error
    _require_provider_model(endpoint, facts)
    return facts, None


def _apply_model_context(options: RunOptions, probe: Mapping[str, object],
                         failure: EndpointModelListingError | None = None) -> None:
    """Use model metadata when the provider has no authoritative llama.cpp slot."""
    from .engine.kernel_provider_dialect import origin_of

    assert options.endpoint is not None
    capabilities = options._provider_capabilities.get(origin_of(options.endpoint.chat_url))
    if getattr(capabilities, "dialect", None) == "llama.cpp":
        if failure is not None:
            raise failure
        return
    row = probe.get("provider_context")
    options._provider_context = dict(row) if isinstance(row, dict) else {
        "value": None, "source": "models", "status": "missing",
    }
    advertised = options._provider_context["value"]
    if type(advertised) is not int or advertised <= 0:
        return
    original = options._context_env
    configured = options._context_tokens if CONTEXT_TOKENS_ENV in original else None
    setting = "STATEFRAME_MAX_CONTEXT"
    profile = _configured_profile(options)
    ceiling_setting = options.extra_env.get(setting, profile.get(setting) or os.environ.get(setting, ""))
    ceiling = _positive_int(setting, ceiling_setting) if not configured and ceiling_setting else DEFAULT_CONTEXT_TOKENS
    effective = _effective_provider_context(advertised, configured, ceiling)
    options._provider_context.update(effective=effective, operator_sizing={
        name: original[name] for name in CONTEXT_ENV_NAMES if name in original
    })
    if effective == options._context_tokens:
        return
    values = {**original, CONTEXT_TOKENS_ENV: str(effective)}
    operator_budget = values.pop(PROMPT_BUDGET_ENV, None)
    frame_ceiling = (os.environ.get(FRAME_CEILING_ENV, "").strip()
                     or options.extra_env.get(FRAME_CEILING_ENV, profile.get(FRAME_CEILING_ENV, "")))
    sizing = {**values, **({FRAME_CEILING_ENV: frame_ceiling}
                          if frame_ceiling and frame_ceiling.lower() != "env" else {})}
    size = _engine_endpoint_size(sizing)
    if operator_budget is not None:
        legacy = _engine_endpoint_size({CONTEXT_TOKENS_ENV: str(effective)})
        maximum = max(size.prompt_budget, effective - legacy.output_tokens
                      - legacy.thinking_tokens - legacy.safety_tokens)
        values[PROMPT_BUDGET_ENV] = str(min(int(operator_budget), maximum))
        size = _engine_endpoint_size({**sizing, PROMPT_BUDGET_ENV: values[PROMPT_BUDGET_ENV]})
    options._context_env = values
    options._context_tokens = effective
    options._prompt_budget = size.prompt_budget
    options._context_display = "bounded by provider model context"


def _resume_model_context(saved: object, probe: Mapping[str, object], *,
                          changed: bool, slot_authority: bool = False) -> dict[str, object] | None:
    """Use fresh capacity evidence without resizing the recorded request window."""
    if not isinstance(saved, dict):
        return None
    if slot_authority:
        return {"value": None, "source": "models", "status": "missing",
                "operator_sizing": saved.get("operator_sizing", {})}
    effective = saved.get("effective")
    current = probe.get("provider_context")
    value = current.get("value") if isinstance(current, dict) else None
    if type(effective) is int and type(value) is int and value > 0:
        if value < effective:
            raise RunError(f"cannot resume with the recorded context window of {effective:,} tokens: "
                           f"the provider now reports a limit of {value:,}")
        return {**saved, "value": value, "source": "models", "status": "reported"}
    if changed and type(effective) is int:
        raise RunError(f"cannot verify the recorded context window of {effective:,} tokens: "
                       "the resumed endpoint did not report a model context limit")
    return saved


def _provider_preflight_records(options: RunOptions) -> dict[str, dict[str, object]]:
    from .engine.kernel_launch_identity_cost import reasoning_profile
    from .engine.kernel_provider_dialect import reasoning_controls_summary

    environment = _provider_environment(options)
    selected = reasoning_profile(environ=environment)
    record_context = environment.get("STATEFRAME_WORKING_SET_ALLOCATOR") == "on"
    return {
        origin: {
            **{key: value for key, value in capability.to_record().items()
               if key != "context_tokens" or record_context},
            "reasoning_controls": reasoning_controls_summary(
                capability.dialect, reasoning_off=selected.off, environ=environment,
            ),
        }
        for origin, capability in options._provider_capabilities.items()
        if isinstance(origin, str) and hasattr(capability, "to_record")
    }


def _print_run_banner(options: RunOptions, printer=print) -> None:
    """Print general run settings after the provider decision leads the output."""
    printer(_time_limit_line(options))
    printer(_step_limit_line(options))
    printer("per-check timeout: outer 900s; engine 300s; per model request: the profile's timeout")
    ignored = ignored_shell_settings()
    if ignored:
        printer(f"note: {', '.join(ignored)} {'is' if len(ignored) == 1 else 'are'} set in your shell but "
                "not passed to the engine (engine settings come from the profile; see docs/guide/running.md)")
    from .config.resolver import REASONING_BUDGET_SETTINGS

    for key, budget in (options._reasoning_budgets or {}).items():
        carrier, _ = REASONING_BUDGET_SETTINGS[key]
        for conflict in budget["conflicts"]:
            value = conflict.get("value", "invalid value")
            winner = f"using {key}={budget['value']} from {budget['source']}"
            if conflict["source"] == "env":
                printer(f"note: {carrier} is set in your shell ({value}) "
                        f"but not passed to the engine ({winner})")
            else:
                printer(f"note: {key} from {conflict['source']} ({value}) "
                        f"was not passed to the engine ({winner})")
    printer(f"prompt budget: {options._prompt_budget:,} tokens; {options._context_tokens:,}-token server slot required"
            + ("" if options._context_display == "default" else f" ({options._context_display})"))
    printer("endpoint policy: local-only by default; a loopback URL can still forward elsewhere")


# Plain-language CLI text for known engine refusals whose engine wording is consumed by engine code
# (so it cannot be rewritten at build time). The raw detail stays in engine.log.
USER_ERROR_TEXT = {
    "request preparation binding changed before send": (
        "a file in the working copy changed while a request was being prepared, so the request was "
        "refused rather than send stale content. Avoid editing the working copy during a run."),
}


def _render_event(event: dict) -> str | None:
    kind = event.get("kind")
    if kind == "cache_write_failed":
        return f"warning: could not write startup cache {event.get('cache')} ({event.get('error')})"
    if kind == "provider_rate_limited":
        wait = event.get("retry_delay_seconds")
        if type(wait) in (int, float) and math.isfinite(wait) and wait >= 0:
            return f"provider rate limited (HTTP 429); retrying in {wait:g} seconds"
        return "provider rate limited (HTTP 429); retrying"
    if kind == "provider_dialects":
        endpoints = event.get("endpoints")
        if not isinstance(endpoints, list):
            return None
        rows = []
        for item in endpoints:
            if not isinstance(item, dict):
                continue
            rows.append(
                f"{item.get('origin')}: {item.get('dialect')} ({item.get('reason')}); "
                f"{item.get('reasoning_controls', 'reasoning controls not recorded')}"
            )
        return "provider dialects: " + " | ".join(rows) if rows else None
    if kind == "engine_start":
        turns = event.get("turns")
        line = "engine started (no step limit)" if turns in (None, 0) else f"engine started (step limit {turns})"
        if event.get("resume_attempt") is not None:
            line += f", resume attempt {event['resume_attempt']}, replaying {event.get('replay_sends')} exchanges"
        return line
    if kind == "request":
        return (f"turn {event.get('turn')}: request {event.get('request')} "
                f"[{event.get('roles')}] menu={','.join(str(t) for t in event.get('tools') or [])}")
    if kind == "send":
        cached = event.get("cached_tokens")
        tokens = event.get("prompt_tokens")
        if (type(tokens) is int and tokens > 0 and type(cached) is int
                and 0 <= cached <= tokens):
            cache = f", cached share: {cached / tokens:.1%} ({cached}/{tokens}, normalized)"
        else:
            cache = ", cached share: not reported by server"
        actions = ", ".join(event.get("actions") or []) or "(no tool call)"
        if event.get("replayed") is True:
            return (f"   replaying {event.get('replay_position')}/{event.get('replay_total')}: recorded answer, "
                    f"no model call -> {actions}")
        return (f"   sent {event.get('request_bytes')} B, prompt {tokens} tok{cache}, "
                f"{event.get('seconds')}s -> {actions}")
    if kind == "tests":
        # Display only: the engine's summary text is also model-facing and matched by engine code, so it is
        # never rewritten at the source. The CLI shows a plain separator instead of the engine's em dash.
        return f"   tests: {str(event.get('summary')).replace(' — ', ': ')}"
    if kind == "replay_done":
        return f"replay complete ({event.get('replayed')} recorded exchanges); continuing live"
    if kind == "replay_diverged":
        return (f"replay stopped early at recorded exchange {event.get('tape_position')} of "
                f"{event.get('tape_total')}: the engine's rebuilt request differs from the recorded one, so the "
                f"rest is not a faithful replay; continuing LIVE from here, the model is asked again "
                f"(where they differ: resume-divergence.json)")
    if kind == "token_counting_unavailable":
        return "token counting unavailable: using conservative estimate"
    if kind == "send_error":
        return f"   send failed: {event.get('error')}"
    if kind == "engine_error":
        detail = str(event.get("detail") or "")
        for engine_text, plain in USER_ERROR_TEXT.items():
            if engine_text in detail:
                return f"stopped: {plain}"
        return f"engine error: {event.get('error')}: {detail}"
    if kind == "recovery_required":
        return f"recovery required: {event.get('detail')}"
    if kind == "engine_end":
        return f"engine finished: {event.get('result')} in {event.get('seconds')}s"
    return None


def _warn_checkpoint_disabled(reason: str, warned: set[str]) -> None:
    if "checkpoint" not in warned:
        warned.add("checkpoint")
        detail = " ".join(str(reason).split())[:240] or "unknown reason"
        print(f"warning: checkpoints are off for this run: {detail}", file=sys.stderr, flush=True)


def _warn_checkpoint_retry(reason: str, warned: set[str]) -> None:
    if "checkpoint" not in warned:
        warned.add("checkpoint")
        detail = " ".join(str(reason).split())[:240] or "repeated failures"
        print(f"warning: checkpoint saving continues after a new model send ({detail})",
              file=sys.stderr, flush=True)


def _warn_checkpoint_event(event: dict, warned: set[str]) -> None:
    if event.get("kind") == "checkpoint_key_unusable":
        _warn_checkpoint_disabled(str(event.get("reason") or "checkpoint key is unusable"), warned)


def _warn_checkpoint_journal(run: Path, warned: set[str]) -> None:
    from .engine.kernel_journal_store import open_journal

    path = run / "checkpoints" / "events.jsonl"
    try:
        with open_journal(path) as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    if event.get("event") == "checkpoint_disabled":
                        _warn_checkpoint_disabled(str(event.get("reason") or "saving failed"), warned)
                        return
                    if event.get("event") == "checkpoint_warning":
                        _warn_checkpoint_retry(str(event.get("reason") or "repeated failures"), warned)
                        return
    except OSError:
        pass


def _resolved_log_level(options: RunOptions) -> str:
    raw = getattr(options, "log_level", None) or os.environ.get(_reason_log.LEVEL_ENV)
    return _reason_log._parse_level(raw)[0].lower()


def _problems_summary(run_dir: Path, options: RunOptions | None = None) -> dict[str, object]:
    """summary.json "problems": counts by cause, first occurrence. Logging only."""
    level = _resolved_log_level(options) if options is not None else "warn"
    path = run_dir / PROBLEMS_FILE
    try:
        return _reason_log.problems_from_file(path, log_level=level)
    except OSError as error:
        return _unknown_problems(level, "problems file unreadable: " + type(error).__name__)
    except Exception as error:
        return _unknown_problems(level, "problems merge failed: " + type(error).__name__)


def _unknown_problems(level: str, reason: str) -> dict[str, object]:
    return {"errors": None, "warnings": None, "by_cause": {}, "log_level": level, "unknown": reason}


def _print_problems(problems: dict[str, object], printer, log_level: str) -> None:
    if problems.get("unknown"):
        printer(f"[stateframe] problems: unknown ({problems['unknown']})")
        return
    self_errors = problems.get("self_errors")
    diagnostics_incomplete = isinstance(self_errors, int) and not isinstance(self_errors, bool) and self_errors > 0
    diagnostic_line = (f"[stateframe] problem diagnostics incomplete: reason log reported {self_errors} "
                       "self-errors; some causes may be missing")
    by_cause = problems.get("by_cause") or {}
    if not by_cause:
        if diagnostics_incomplete:
            printer(diagnostic_line)
        elif log_level in {"info", "debug"}:
            printer("[stateframe] problems: none")
        return
    printer(f"[stateframe] problems: {problems['errors']} ERROR, {problems['warnings']} WARN "
            "(see summary.json \"problems\")")
    if diagnostics_incomplete:
        printer(diagnostic_line)
    for key, entry in list(by_cause.items())[:20]:
        count = f" x{entry['count']}" if entry.get("count", 1) > 1 else ""
        printer(f"[stateframe] {entry.get('level')} {entry.get('component')}: "
                f"{entry.get('what')} ({entry.get('why')}){count}")


def _ensure_engine_bytecode(options: RunOptions, remaining: float) -> None:
    """Write the installed engine's missing bytecode once; the engine child itself runs with -B."""
    from . import engine_bytecode

    # At most a quarter of the run's remaining time: compiling is only an optimisation.
    outcome = engine_bytecode.ensure(options.python, timeout_s=remaining / 4)
    if outcome.notice is not None:
        print(outcome.notice, file=sys.stderr, flush=True)


def drive(run: Path, options: RunOptions, printer=print) -> int:
    """Start the engine child and stream its progress lines."""
    options._engine_stop = None
    options._normal_plateau_generation = None
    _validate_timeout(options.timeout_s)
    _ensure_engine_bytecode(options, _remaining(options))
    remaining = _remaining(options)
    now = time.monotonic()
    engine_deadline, kill_at = _engine_wall(now, remaining, options._deadline)
    engine_budget = max(0.0, engine_deadline - now)  # inf when no limit
    spec_path = run / "spec.json"
    if spec_path.exists():
        spec = json.loads(spec_path.read_text())
        _validate_boundary_channel(options, spec)
        environment = spec["environment"]
        sources = spec.setdefault("environment_sources", {})
        # No engine wall unless the user set a run limit: the engine reads an unset wall as no deadline.
        if math.isfinite(remaining):
            environment["STATEFRAME_RUN_WALL_SECONDS"] = str(engine_budget)
            sources["STATEFRAME_RUN_WALL_SECONDS"] = "wrapper:run-deadline"
        else:
            environment.pop("STATEFRAME_RUN_WALL_SECONDS", None)
            sources.pop("STATEFRAME_RUN_WALL_SECONDS", None)
        # The run's declared --timeout, as configuration: the limits line the model reads states
        # this constant, never the live countdown (which differs between same-seed runs).
        if options.timeout_s is not None:
            environment["STATEFRAME_RUN_TIME_ALLOWANCE_S"] = str(float(options.timeout_s))
            sources["STATEFRAME_RUN_TIME_ALLOWANCE_S"] = "wrapper:run-deadline"
        else:
            environment.pop("STATEFRAME_RUN_TIME_ALLOWANCE_S", None)
            sources.pop("STATEFRAME_RUN_TIME_ALLOWANCE_S", None)
        # Reason log: level and problems file reach the child only through the spec.
        environment[_reason_log.LEVEL_ENV] = _resolved_log_level(options)
        sources[_reason_log.LEVEL_ENV] = "cli:--log-level" if getattr(options, "log_level", None) else "wrapper:log-level"
        environment[_reason_log.PROBLEMS_ENV] = str(run / PROBLEMS_FILE)
        sources[_reason_log.PROBLEMS_ENV] = "wrapper:problems-file"
        # Contract with the engine: the engine runs PROJECT tests with exactly this
        # interpreter, else its own sys.executable. Through the spec, because _child.install_environment
        # drops inherited STATEFRAME_* variables.
        if engine_reads_test_python():
            environment[TEST_PYTHON_ENV] = _tests_python(options)
            sources[TEST_PYTHON_ENV] = "runner:test-interpreter"
        else:
            environment.pop(TEST_PYTHON_ENV, None)
            sources.pop(TEST_PYTHON_ENV, None)
        # Keep the user's request limits within the run budget. Only a knob the user set
        # reaches the engine: the engine reads a present knob as a user deadline, so the
        # wrapper must never invent one. The engine separately bounds silent, responsive-provider
        # queue waits by STATEFRAME_QUEUE_WAIT_MAX_S.
        for key in ("REACT_REQUEST_TIMEOUT_S", "STATEFRAME_PER_REQUEST_TIMEOUT_S"):
            if key not in environment:
                environment.pop(key, None)
                sources.pop(key, None)
                continue
            limit = float(environment[key])
            _validate_timeout(limit)
            environment[key] = str(min(limit, engine_budget))
            if math.isfinite(remaining):
                sources[key] = "wrapper:run-deadline"
    if spec_path.exists():
        # react_repair reads this absolute deadline before constructing its
        # continuation budget, avoiding a fresh allowance after child startup.
        if math.isfinite(engine_deadline):
            environment["CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC"] = str(engine_deadline)
            spec["environment_sources"]["CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC"] = "wrapper:run-deadline"
        else:
            environment.pop("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC", None)
        _write_run_spec_atomic(run, spec)
    elif options._execution_boundary is not None:
        raise RunError("CONTAINER_UNSUPPORTED:engine-child-spec")
    _reason_log.configure(level=_resolved_log_level(options), problems_path=run / PROBLEMS_FILE)
    command, child_cwd = _engine_child_launch(options, run)
    log_path = run / "engine.log"
    result_path = run / "engine-result.json"
    previous_result = _result_generation(result_path)
    checkpoint_warned: set[str] = set()
    if spec_path.exists() and environment.get("STATEFRAME_CHECKPOINT", "on").strip().lower() in {"off", "0"}:
        _warn_checkpoint_disabled("disabled by configuration", checkpoint_warned)
    # Checkpoints copy the live log path; resume archives the previous attempt before this append.
    try:
        with log_path.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        pass
    with log_path.open("a", encoding="utf-8") as log:
        _remaining(options)
        child_env = _child_env(options)
        cache_writer = None
        if options._send1_wave4 and not options._resuming:
            from . import send1_probe_cache, startup_cache_writes

            cache_writer = startup_cache_writes.active_writer()
            if cache_writer is not None and not send1_probe_cache.reads_available():
                child_env[send1_probe_cache.STORE_MISSING_ENV] = "1"
        if spec_path.exists():
            # Hash randomization is fixed at interpreter start: the child applying the spec's
            # PYTHONHASHSEED to os.environ itself would be too late to change its own set order.
            seed = json.loads(spec_path.read_text())["environment"].get("PYTHONHASHSEED")
            if seed is not None:
                child_env["PYTHONHASHSEED"] = str(seed)
        process = subprocess.Popen(command, executable=options.python, cwd=child_cwd, env=child_env,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1,
                                   start_new_session=True)
        from .engine.kernel_exec_tracker import capture_launch_identity
        capture_launch_identity(process, session_leader=True)
        assert process.stdout is not None
        timed_out = threading.Event()
        watchdog_entered = threading.Event()
        engine_status = None
        published_plateau = None
        engine_end_events = 0
        engine_started = time.monotonic()
        from .engine_watchdog import EngineWatchdog, StallMonitor
        pid = getattr(process, "pid", None)
        # Without an observable engine process only the deadline kill exists.
        monitor = StallMonitor(pid, run) if isinstance(pid, int) else None

        def on_timeout(cause: str, idle_s: float, in_flight: dict[str, object] | None) -> None:
            # Record entry before consulting the published result; a callback already in flight
            # when a normal exit arrives cannot establish new plateau write authority.
            watchdog_entered.set()
            if engine_status is not None:
                return
            fired = time.monotonic()
            left = options._deadline - fired if options._deadline is not None else None
            stop: dict[str, object] = {"cause": cause, "fired_after_s": round(fired - engine_started, 1),
                                       "before_run_deadline_s": None if left is None else round(left, 1)}
            if cause == "no_work":
                pending = int((in_flight or {}).get("main") or 0)
                why = (f"no observable engine work for {idle_s:.0f} s at its wall"
                       + (f"; {pending} provider request(s) still in flight, a reply after the wall"
                          " is discarded and their cost is unknown" if pending else "")
                       + f"; engine stopped {max(0.0, left or 0.0):.0f} s before the run deadline")
                limit, cause_key = watchdog.window, "engine_no_work"
                stop.update(idle_s=round(idle_s, 1), stall_window_s=watchdog.window,
                            provider_requests_in_flight=pending,
                            in_flight_call_kinds=list((in_flight or {}).get("call_kinds") or []))
            else:
                why, limit, cause_key = "run wall deadline reached; engine stopped", remaining, "run_wall_deadline"
                stop["run_budget_s"] = round(remaining, 1)
                if in_flight:
                    stop["early_stop_withheld"] = {
                        "reason": "no observable work at the wall, but an auxiliary provider request was "
                                  "in flight and its reply could still be used",
                        "call_kinds": list(in_flight.get("call_kinds") or [])}
            options._engine_stop = stop
            timed_out.set()
            _reason_log.emit_kill(
                "runner", target="engine process group", pid=process.pid, why=why, limit=limit,
                elapsed_s=fired - engine_started, signal_name="SIGKILL", level="WARN",
                cause_key=cause_key)
            _stop_group(process)

        # A silent, hung engine must still be stopped, so the limit is a timer thread, not a line
        # check. It stops a stalled engine at its own wall and any engine at the run deadline.
        watchdog = (EngineWatchdog(monitor, stall_point=engine_deadline, deadline=kill_at,
                                   on_kill=on_timeout)
                    if math.isfinite(kill_at) else None)  # no limit set: no watchdog kill
        parallel_supervisor = None
        output = None
        try:
            if watchdog is not None:
                watchdog.start()
            output = _EngineOutput(process.stdout.fileno(), process.stdout.encoding)
            drain_until = None
            # After engine_end the engine is killed only once its process tree shows no
            # progress for ENGINE_TEARDOWN_SECONDS; a slow teardown on a loaded host is alive.
            teardown = None
            next_teardown_sample = 0.0
            from .engine.kernel_exec_tracker import child_exited_unreaped
            while True:
                exited = child_exited_unreaped(process)
                if teardown is not None and not exited:
                    if time.monotonic() >= next_teardown_sample:
                        teardown.observe()
                        next_teardown_sample = time.monotonic() + TEARDOWN_SAMPLE_SECONDS
                    if (drain_until is not None and time.monotonic() >= drain_until
                            and not teardown.stalled(ENGINE_TEARDOWN_SECONDS)):
                        drain_until = next_teardown_sample
                if drain_until is None and (exited or timed_out.is_set()):
                    if parallel_supervisor is not None:
                        parallel_supervisor.cancel_all("parent engine child exited")
                        parallel_supervisor.reap()
                    drain_until = time.monotonic() + OUTPUT_DRAIN_SECONDS
                if (output.eof and exited) or (drain_until is not None and time.monotonic() >= drain_until):
                    break
                if drain_until is None:
                    from .shell_host import answer_pending
                    answer_pending(run, options.shell_confirm)
                    if options.parallel_mode != "off":
                        parallel_root = run / "parallel"
                        if parallel_supervisor is None and parallel_root.is_dir():
                            from .parallel_host import ParallelSupervisor
                            parallel_supervisor = ParallelSupervisor(run)
                        if parallel_supervisor is not None:
                            parallel_supervisor.tick()
                lines = output.read()
                if lines:
                    log.writelines(lines)
                    log.flush()
                    if monitor is not None:
                        monitor.note_activity()
                for line in lines:
                    if line.startswith(_PROBLEM_LINE_PREFIXES):
                        printer(line.rstrip())  # reason-log line from the child (deduped there)
                        continue
                    if not line.startswith(LOG_PREFIX):
                        continue
                    try:
                        event = json.loads(line[len(LOG_PREFIX):])
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("kind") == "engine_end":
                        engine_end_events += 1
                        if engine_status is None:
                            receipt = _published_engine_receipt(result_path, previous_result, event)
                            if receipt is not None:
                                engine_status = receipt.status
                                if receipt.plateau_reason_verified:
                                    published_plateau = receipt.generation
                                if watchdog is not None:
                                    watchdog.cancel()
                                until = time.monotonic() + ENGINE_TEARDOWN_SECONDS
                                drain_until = until if drain_until is None else min(drain_until, until)
                                if teardown is None:
                                    from .engine.kernel_exec_session import (
                                        NoProgressWindow,
                                    )
                                    teardown = NoProgressWindow(process)
                    if cache_writer is not None and event.get("kind") == "request_sealed":
                        cache_writer.seal()
                    _warn_checkpoint_event(event, checkpoint_warned)
                    rendered = _render_event(event)
                    if rendered and (not options.quiet or event.get("kind") in {
                            "token_counting_unavailable", "engine_error", "cache_write_failed",
                            "provider_rate_limited"}):
                        printer(rendered)
            log.write(output.finish())
            if not exited and engine_status is not None:
                _kill_engine_tree(process, "engine teardown deadline after engine_end")
            _stop_group(process)
            code = process.returncode
            if code is None:
                raise RuntimeError("engine survived process-group cleanup")
            _warn_checkpoint_journal(run, checkpoint_warned)
            _print_queue_wait_warning(run, printer)
            if code == -signal.SIGKILL:
                if engine_status is None:
                    # The child watchdog can stop a completed engine even if
                    # an inherited writer garbled the terminal log line.
                    engine_status = _published_engine_status(result_path, previous_result)
                if engine_status is not None:
                    _reason_log.emit_kill(
                        "runner", target="engine process group", pid=process.pid,
                        why="engine was stopped after publishing its result",
                        signal_name="SIGKILL", level="WARN", cause_key="engine_teardown_deadline")
                    return engine_status
            if timed_out.is_set() and (engine_status is None or code != engine_status):
                printer("engine timed out: deadline exhausted; engine stopped")
                return 124
            # Unlike the earlier SIGKILL recovery, this is the child's observed exit status.
            if (code == 0 and engine_end_events == 1 and not timed_out.is_set()
                    and not watchdog_entered.is_set() and options._engine_stop is None
                    and published_plateau is not None):
                options._normal_plateau_generation = published_plateau
            return code
        except KeyboardInterrupt:
            _request_engine_stop(process, output, log)
            raise
        finally:
            if watchdog is not None:
                watchdog.cancel()
            try:
                _stop_group(process)
            finally:
                if output is not None:
                    output.close()
                process.stdout.close()
                if parallel_supervisor is not None:
                    parallel_supervisor.cancel_all("parent engine child exited")
                    parallel_supervisor.reap()


OUTPUT_DRAIN_SECONDS = 10.0
ENGINE_TEARDOWN_SECONDS = 5.0
TEARDOWN_SAMPLE_SECONDS = 0.5


def _result_generation(path: Path) -> tuple[int, int, int] | None:
    try:
        row = path.lstat()
    except FileNotFoundError:
        return None
    return _regular_file_generation(row)


def _regular_file_generation(row: os.stat_result) -> tuple[int, int, int] | None:
    return (row.st_dev, row.st_ino, row.st_ctime_ns) if stat.S_ISREG(row.st_mode) else None


@dataclass(frozen=True)
class _PublishedEngineReceipt:
    status: int
    generation: tuple[int, int, int]
    plateau_reason_verified: bool


def _published_engine_receipt(path: Path, previous: tuple[int, int, int] | None,
                              event: Mapping[str, object] | None = None) -> _PublishedEngineReceipt | None:
    """Read a fresh receipt and, before teardown, match its terminal event."""
    duplicate_fields = False

    def object_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
        nonlocal duplicate_fields
        result = dict(pairs)
        duplicate_fields = duplicate_fields or len(result) != len(pairs)
        return result

    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "r", encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            generation = _regular_file_generation(info)
            if generation is None or generation == previous:
                return None
            receipt = json.load(stream, object_pairs_hook=object_fields)
            same_generation = _regular_file_generation(os.fstat(stream.fileno())) == generation
    except (FileNotFoundError, ValueError):
        return None
    except OSError as error:
        _reason_log.emit_reason("degrade", "engine_receipt_unreadable", "runner",
                                "could not verify the engine's terminal receipt",
                                str(error)[:240], journal=False, level="WARN")
        return None
    if not isinstance(receipt, dict) or "result" not in receipt:
        return None
    result = receipt["result"]
    kind = result.get("result") if isinstance(result, dict) else str(result)
    status = receipt.get("exit_status")
    if type(status) is not int or status not in (0, 1) or (event is not None and kind != event.get("result")):
        return None
    # Ordinary terminal handling stays compatible. Only promotion after a plateau needs
    # this stronger check of the exact private file from the current child.
    normal_plateau = (
        status == 0 and kind == "STALLED" and isinstance(result, dict)
        and result.get("reason_code") == TERMINAL_REASON_CODE
        and not any(key in result for key in ("error", "error_type", "error_message", "failure_origin",
                                             "submission", "submission_error", "done_seal", "stop_reason",
                                             "resumable", "accepted", "certified", "outcome", "result_class"))
        and not duplicate_fields and same_generation and info.st_uid == os.getuid() and info.st_nlink == 1
        and stat.S_IMODE(info.st_mode) == 0o600
    )
    if normal_plateau:
        try:
            directory = path.parent.lstat()
            normal_plateau = (
                stat.S_ISDIR(directory.st_mode) and directory.st_uid == os.getuid()
                and stat.S_IMODE(directory.st_mode) == 0o700
                and path.resolve(strict=True) == path
                and _result_generation(path) == generation
            )
        except (OSError, RuntimeError):
            normal_plateau = False
    return _PublishedEngineReceipt(status, generation, normal_plateau)


def _published_engine_status(path: Path, previous: tuple[int, int, int] | None,
                             event: Mapping[str, object] | None = None) -> int | None:
    receipt = _published_engine_receipt(path, previous, event)
    return receipt.status if receipt is not None else None


def _current_normal_plateau(run: Path, options: RunOptions, spec: Mapping[str, object]) -> bool:
    generation = options._normal_plateau_generation
    environment = spec.get("environment")
    if (generation is None or options._engine_stop is not None or options.runner_kind != "pytest"
            or spec.get("runner_kind") != "pytest" or options.protect_tests != spec.get("protect_tests")
            or not isinstance(environment, Mapping)
            or str(environment.get("STATEFRAME_PLATEAU_STOP", "off")).strip().lower() != "on"):
        return False
    receipt = _published_engine_receipt(run / "engine-result.json", None)
    return bool(receipt and receipt.plateau_reason_verified and receipt.generation == generation)


def _journal_advisories(run: Path, *, pytest_expectations: bool = False) -> dict[str, object]:
    """Project advisory facts from the current attempt's live or sealed journal."""
    from .engine.kernel_journal_store import journal_paths, open_journal

    longest = 0.0
    mismatches = []
    contested = {}
    # A finished run seals each journal as events.jsonl.xz; journal_paths/open_journal read both layouts.
    for path in journal_paths(run / "worker" / "measurement-runs"):
        try:
            with open_journal(path) as source:
                for line in source:
                    record = json.loads(line)
                    if record.get("kind") == "provider_queue_wait":
                        seconds = record.get("seconds_waited")
                        if isinstance(seconds, (int, float)) and math.isfinite(seconds):
                            longest = max(longest, seconds)
                    elif pytest_expectations and record.get("kind") == "pytest_expectation_mismatch":
                        fields = ("execution_id", "nodeid", "expected", "observed")
                        if all(isinstance(record.get(key), str) for key in fields):
                            mismatches.append({key: record[key] for key in fields})
                    elif (record.get("kind") == "contested_original"
                          and isinstance(record.get("path"), str) and isinstance(record.get("note"), str)):
                        contested[record["path"]] = record["note"]
        except (OSError, UnicodeError, ValueError):
            continue
    result: dict[str, object] = {}
    if longest > 0:
        result["provider_queue_wait_warning"] = (
            f"warning: the model server queued requests for up to {longest:.1f} s; "
            "consider fewer parallel runs")
    if mismatches:
        result["pytest_expectation_mismatches"] = mismatches
    if contested:
        result["contested_originals"] = [contested[path] for path in sorted(contested)]
    return result


def _queue_wait_warning(run: Path) -> str | None:
    warning = _journal_advisories(run).get("provider_queue_wait_warning")
    return warning if isinstance(warning, str) else None


def _print_queue_wait_warning(run: Path, printer) -> None:
    warning = _queue_wait_warning(run)
    if warning is not None:
        printer(warning)


class _EngineOutput:
    """Read progress without blocking on a line, even if its writer outlives the engine."""

    def __init__(self, fd: int, encoding: str):
        self.fd = fd
        self.eof = False
        self.partial: list[str] = []
        decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        self.decoder = IncrementalNewlineDecoder(decoder, translate=True)
        os.set_blocking(fd, False)
        self.selector = selectors.PollSelector()
        try:
            self.selector.register(fd, selectors.EVENT_READ)
        except BaseException:
            self.selector.close()
            raise

    def read(self) -> list[str]:
        if self.eof:
            time.sleep(0.2)
            return []
        if not self.selector.select(0.2):
            return []
        try:
            block = os.read(self.fd, 65536)
        except BlockingIOError:
            return []
        self.eof = not block
        chunks = self.decoder.decode(block, final=self.eof).split("\n")
        if len(chunks) == 1:
            self.partial.append(chunks[0])
            return [self.finish()] if self.eof else []
        self.partial.append(chunks[0])
        lines = ["".join(self.partial) + "\n", *(line + "\n" for line in chunks[1:-1])]
        self.partial = [chunks[-1]]
        if self.eof and self.partial[0]:
            lines.append(self.finish())
        return lines

    def finish(self) -> str:
        """Keep any tail already read when an inherited pipe never reaches EOF."""
        if not self.eof:
            self.partial.append(self.decoder.decode(b"", final=True))
        tail = "".join(self.partial)
        self.partial.clear()
        return tail

    def close(self) -> None:
        self.selector.close()


def _request_engine_stop(process: subprocess.Popen[str], output: _EngineOutput | None, log: TextIO) -> None:
    from .engine.kernel_exec_tracker import (child_exited_unreaped, recorded_launch_identity,
                                             signal_launch_group)

    if not child_exited_unreaped(process):
        try:
            if signal_launch_group(process, recorded_launch_identity(process), signal.SIGTERM):
                _reason_log.emit_kill("runner", target="engine process group", pid=process.pid,
                                      why="runner received a stop request",
                                      signal_name="SIGTERM", level="INFO", cause_key="engine_stop_requested")
        except PermissionError:
            pass  # the forced cleanup below checks and reports containment
    until = time.monotonic() + ENGINE_TEARDOWN_SECONDS
    while time.monotonic() < until:
        if child_exited_unreaped(process) and (output is None or output.eof):
            break
        if output is None:
            time.sleep(0.02)
        else:
            log.writelines(output.read())
            log.flush()
    if not child_exited_unreaped(process):
        _kill_engine_tree(process, "engine teardown deadline after stop request")
    if output is not None:
        log.write(output.finish())


def _kill_engine_tree(process: subprocess.Popen, reason: str) -> None:
    from .engine.kernel_exec_tracker import kill_launch_unit, recorded_launch_identity

    try:
        kill_launch_unit(process, deadline_seconds=1, launch_identity=recorded_launch_identity(process),
                         reason=reason)
    except (OSError, RuntimeError, ValueError) as error:
        _reason_log.emit_reason("invariant", "engine_teardown_unverified", "runner",
                                "engine process tree cleanup could not be verified",
                                str(error)[:240], journal=False, level="ERROR")
    # The caller always follows with the launch group's existing cleanup path.


def keep_checkpoints_requested(flag: bool = False) -> bool:
    return flag or os.environ.get("STATEFRAME_KEEP_CHECKPOINTS", "").strip().lower() in {"1", "on", "true", "yes"}


def clean_finished_checkpoints(run_dir: Path, *, keep: bool = False) -> int | None:
    """Delete <run>/checkpoints/ once the run is finished for good (resume would refuse it anyway), after the
    journal and summary are written. Returns the bytes removed, or None when nothing was removed. Stopped,
    cancelled, killed and crashed runs keep their checkpoints: those are the runs resume needs."""
    root = run_dir / "checkpoints"
    if keep_checkpoints_requested(keep) or not root.is_dir() or not resume_module.run_finished_for_good(run_dir):
        return None
    size = 0
    for path in root.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                size += path.stat().st_size
        except OSError:
            pass
    from .storage_gc import remove_tree
    remove_tree(root)
    if root.exists():
        return None
    try:
        from .engine.kernel_workspace_refs import collect_run_objects

        collect_run_objects(run_dir)
    except Exception as error:
        print(f"warning: workspace objects were not reclaimed: {type(error).__name__}: {error}")
    return size


def keep_run_env_requested(flag: bool = False, environ=None) -> bool:
    """Whether the finished run environment should be kept, matching checkpoint retention aliases."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get("STATEFRAME_KEEP_RUN_ENV", "")).strip().lower()
    if raw and raw not in {"on", "off", "1", "0", "true", "false", "yes", "no"}:
        raise RunError("STATEFRAME_KEEP_RUN_ENV must be on or off")
    return flag or raw in {"on", "1", "true", "yes"}


def clean_finished_run_env(run_dir: Path, *, keep: bool = False) -> int | None:
    """Write env-manifest.json and remove env/ only after resume can no longer use it."""
    if keep_run_env_requested(keep) or not resume_module.run_finished_for_good(run_dir):
        return None
    from .storage_gc import remove_run_env
    return remove_run_env(run_dir, require_finished=False)


def finish_run_storage(run_dir: Path, *, keep_checkpoints: bool = False,
                       keep_run_env: bool = False, printer=print,
                       startup_home_identity: object = _STARTUP_HOME_IDENTITY_UNSET
                       ) -> dict[str, int | None]:
    """Apply finish-time storage actions without allowing cleanup errors to change the result.

    A run that stopped but can still resume keeps its checkpoints and environment. Its records are
    sealed all the same: resume moves them to ``attempts/`` and only reads them there, through readers
    that accept both layouts. The exact bytes stay recoverable.
    """
    removed: dict[str, int | None] = {"checkpoints": None, "env": None}
    try:
        finished = resume_module.run_finished_for_good(run_dir)
    except Exception as error:
        printer(f"warning: finished-run storage was not checked: {type(error).__name__}: {error}")
        return removed
    if finished:
        try:
            removed["checkpoints"] = clean_finished_checkpoints(run_dir, keep=keep_checkpoints)
        except Exception as error:
            printer(f"warning: checkpoints were not removed: {type(error).__name__}: {error}")
        try:
            removed["env"] = clean_finished_run_env(run_dir, keep=keep_run_env)
        except Exception as error:
            printer(f"warning: run environment was not removed: {type(error).__name__}: {error}")
    try:
        from . import storage_gc
    except Exception as error:
        printer(f"warning: run storage helpers could not load: {type(error).__name__}: {error}")
        return removed
    for label, seal in (("measurement storage", storage_gc.seal_measurements),
                        ("preflight requests", storage_gc.seal_requests)):
        try:
            if (label == "preflight requests"
                    and startup_home_identity is not _STARTUP_HOME_IDENTITY_UNSET):
                seal(run_dir, printer=printer, startup_home_identity=startup_home_identity)
            else:
                seal(run_dir, printer=printer)
        except Exception as error:
            printer(f"warning: {label} was not sealed: {type(error).__name__}: {error}")
    return removed


# Storage work after the summary aims to end this long before the run deadline.
STORAGE_END_MARGIN_S = 3.0


class _StorageTimeUp(BaseException):
    """Stops optional storage work. Not an Exception: each storage step reports and swallows those."""


def _end_run_limit(options: RunOptions) -> float | None:
    """Stop enforcing the run deadline and return it. Called when only the summary is left to write.

    A late alarm, or the check when the run returns, would otherwise replace a finished result with an
    error. Everything before the summary stays bounded; the deadline still ends optional storage work.
    """
    options._run_limit_ended = True
    if options._deadline is not None:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return options._deadline


def _enforce_run_limit(options: RunOptions) -> None:
    """Enforce the run deadline again when a resume replays the run after an attempt that had ended it."""
    if not options._run_limit_ended:
        return
    if options.timeout_s is not None:
        signal.setitimer(signal.ITIMER_REAL, _remaining(options))
    options._run_limit_ended = False


@contextmanager
def _storage_deadline(deadline: float | None):
    """Interrupt storage work shortly before ``deadline``. A step that cannot be interrupted ends late."""
    if deadline is None:
        yield
        return

    def expired(signum, frame):
        raise _StorageTimeUp()

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _StorageTimeUp()
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(remaining - STORAGE_END_MARGIN_S, remaining / 2))
        yield
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.signal(signal.SIGALRM, previous)


def _stopped_before_the_end(run_dir: Path) -> bool:
    """Whether finish-time storage work packs the records of a run that did not finish for good."""
    try:
        return not resume_module.run_finished_for_good(run_dir)
    except Exception:  # finish_run_storage reports this and packs nothing
        return False


def _finish_storage_in_time(options: RunOptions, run_dir: Path, printer,
                            deadline: float | None) -> dict[str, int | None]:
    """Run finish-time storage work without letting a deadline or Ctrl-C replace the run's result.

    Every step publishes by rename and removes loose files only afterwards, so stopping between or
    inside steps leaves readable records. ``stateframe gc`` can finish the work for a finished run.
    """
    try:
        with _storage_deadline(deadline):
            if _stopped_before_the_end(run_dir):  # a long run takes several seconds here, after its last message
                printer("Compacting the run's records to save disk space. Ctrl-C skips the rest; "
                        "nothing is lost.")
            return finish_run_storage(run_dir, keep_checkpoints=options.keep_checkpoints,
                                      keep_run_env=options.keep_run_env, printer=printer,
                                      startup_home_identity=options._stateframe_home_identity)
    except _StorageTimeUp:
        printer("Run records were not fully compacted before the time limit; they stay readable.")
    except KeyboardInterrupt:  # a second Ctrl-C, or SIGTERM: the run itself is already recorded
        options._stopped_by_user = True
        printer("Compacting run records was interrupted; they stay readable.")
    return {"checkpoints": None, "env": None}


def _stop_group(process: subprocess.Popen) -> None:
    """Stop the engine and everything it started (pytest, HTTP helpers): its own session."""
    from .engine.kernel_exec_tracker import recorded_launch_identity, signal_launch_group

    try:
        signalled = signal_launch_group(process, recorded_launch_identity(process), signal.SIGKILL)
    except PermissionError:
        # macOS can return EPERM for the group (zombie members, or a sandboxed member we may not signal).
        # Cleanup runs in `finally` blocks and must never raise: an error here would replace the real
        # reason the run stopped (a --timeout run once reported "could not start engine"). Kill the leader.
        signalled = False
    if not signalled and process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass


def _artifact_digest(files: dict[str, bytes | None]) -> str | None:
    """Use the engine's source-map hash, distinct from the host-check tree hash."""
    from .engine.kernel_done_is_submit_authority import DoneCaptureError, artifact_digest

    sources = {}
    for name, data in files.items():
        if data is None:
            sources[name] = None
        else:
            try:
                sources[name] = data.decode("utf-8")
            except UnicodeDecodeError:
                sources[name] = data
    try:
        return artifact_digest(sources)
    except DoneCaptureError:
        return None


def final_candidate(run: Path) -> dict[str, bytes | None] | None:
    """Export the immutable DoneSeal artifact; unsealed captures are partial only."""
    captures = best_checkpoint.capture_paths(run)
    terminal = outcomes.terminal_receipt(run)
    submission = terminal.get("submission")
    digest = outcomes.sealed_artifact_digest(terminal)
    if isinstance(submission, dict) and submission.get("stored") is True and digest is None:
        raise RunError("malformed submission seal; candidate remains partial")
    if digest is not None:
        # store_candidate owns this layout and canonical digest. Proposal numbers
        # do not identify a submitted artifact and must never select its export.
        root = run / "worker/results/react_done_submissions"
        artifacts = list(root.glob(f"*/{digest.removeprefix('sha256:')}.json"))
        # Even a no-change submission has a stored artifact.
        if len(artifacts) != 1:
            raise RunError("sealed candidate artifact missing or ambiguous; candidate remains partial")
        path = artifacts[0]
        if any((run / Path(*path.relative_to(run).parts[:index])).is_symlink()
               for index in range(1, len(path.relative_to(run).parts) + 1)):
            raise RunError("sealed candidate artifact contains a symlink")
        record = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(record, dict) and record.get("schema") == "stateframe-candidate-trees/1":
            try:
                with _workspace_engine_imports():
                    from .engine.kernel_workspace_candidate import export_seal

                    return export_seal(run, path, digest)
            except (OSError, TypeError, ValueError) as error:
                raise RunError("sealed candidate workspace record is unavailable") from error
        writes = record.get("writes") if isinstance(record, dict) else None
        deletes = record.get("deletes") if isinstance(record, dict) else None
        schema = record.get("schema") if isinstance(record, dict) else None
        binary = record.get("binary_writes", {}) if isinstance(record, dict) else None
        expected_keys = ({"schema", "artifact_digest", "writes", "deletes", "binary_writes"}
                         if schema == "stateframe-done-artifact/3" else
                         {"schema", "artifact_digest", "writes", "deletes"})
        if (not isinstance(record, dict)
                or set(record) != expected_keys
                or schema not in {"stateframe-done-artifact/2", "stateframe-done-artifact/3"}
                or record.get("artifact_digest") != digest or not isinstance(writes, dict)
                or not isinstance(deletes, list) or not (writes or deletes or binary)
                or not isinstance(binary, dict)
                or (schema == "stateframe-done-artifact/3" and not binary)
                or not all(isinstance(k, str) and isinstance(v, str)
                           for k, v in writes.items())
                or not all(isinstance(k, str) and isinstance(v, str)
                           for k, v in binary.items())
                or not all(isinstance(path, str) for path in deletes)
                or deletes != sorted(set(deletes))
                or (set(writes) & set(deletes)) or (set(binary) & (set(writes) | set(deletes)))):
            raise RunError("malformed sealed candidate artifact")
        files = {name: source.encode("utf-8") for name, source in writes.items()}
        try:
            files.update({name: base64.b64decode(source, validate=True)
                          for name, source in binary.items()})
        except (ValueError, binascii.Error) as error:
            raise RunError("malformed sealed candidate binary write") from error
        files.update({name: None for name in deletes})
        if _artifact_digest(files) != digest:
            raise RunError("candidate digest does not match submission seal; candidate remains partial")
        return files
    if not captures:
        return None
    try:
        return best_checkpoint.export_capture(run, captures[-1])
    except best_checkpoint.CaptureError as error:
        raise RunError(str(error)) from error


BEST_CHECKPOINT_DEFAULT = OPT_IN_SWITCHES["STATEFRAME_BEST_CHECKPOINT"][0]


def _pop_best_checkpoint(environment: dict[str, str]) -> str | None:
    """Host-only switch: the engine has no reader for it, so it leaves the engine environment and is recorded on the spec."""
    return environment.pop(best_checkpoint.SWITCH, None)


def _best_checkpoint_candidate(run: Path, baseline: Path, spec: dict, terminal: dict,
                               printer, *, test_runner: best_checkpoint.TestRunner | None = None
                               ) -> dict[str, bytes | None] | None:
    """Unsealed runs with STATEFRAME_BEST_CHECKPOINT=on deliver the best capture, not the last one."""
    submission = terminal.get("submission")
    sealed = (outcomes.sealed_artifact_digest(terminal) is not None
              or (isinstance(submission, dict) and submission.get("stored") is True))
    if (not best_checkpoint.enabled(spec.get("best_checkpoint"), sealed=sealed)
            or not best_checkpoint.capture_paths(run)
            or best_checkpoint.plateau_stopped(run)):
        return final_candidate(run)
    try:
        _, files, report = best_checkpoint.choose(
            run, baseline, test_runner, original_tests=spec.get("original_test_hashes"),
            protect_tests=spec.get("protect_tests", "all"))
    except best_checkpoint.BaselineUnclean as error:
        printer(f"best checkpoint: baseline could not be scored ({error}); falling back to the last capture")
        return final_candidate(run)
    best_checkpoint.write_report(run, report)
    printer(best_checkpoint.summary_line(report))
    if report.get("delivery") == "latest_unscorable_error":
        _reason_log.emit_reason(
            "invariant", "checkpoint_all_unscorable", "best_checkpoint",
            "every edited capture failed test collection",
            "unscorable captures carry no executed score; delivering the newest edited tree, not the starter",
            level="ERROR", chosen=report["chosen"], last_capture=report["last_capture"])
    return files


def _checkpoint_test_runner(options: RunOptions, spec: dict, check_settings: dict,
                            execution_boundary: dict | None) -> best_checkpoint.TestRunner | None:
    pytest = options.runner_kind == "pytest"
    python = _tests_python(options)
    command = shlex.join([python, "-m", "pytest", "-q", "."]) if pytest else options.test_cmd
    if not command:
        return None
    # Score only the pinned original test files. A collection-wide run would also collect files the
    # model wrote (generated checks, scratch tests), and one unimportable file among them fails the
    # whole collection, which would zero a capture whose product passes every original test.
    original_paths = sorted(spec.get("original_test_hashes") or ())

    def scoring_command(root: Path) -> str:
        if not pytest or not original_paths:
            return command
        present = [path for path in original_paths if (root / path).is_file()]
        return shlex.join([python, "-m", "pytest", "-q", *present]) if present else command

    def passing_tests(root: Path, strict: bool = False) -> best_checkpoint.TestResult:
        deadline = time.monotonic() + best_checkpoint.IMPORT_TIMEOUT_S
        if options._deadline is not None:
            deadline = min(deadline, options._deadline)
        try:
            result = run_test_cmd(
                scoring_command(root), root, python=python, deadline=deadline, test_env=options.test_env,
                test_python=_outer_test_python(options), pytest_plugins=options.pytest_plugins,
                runner_kind=options.runner_kind, check_settings=check_settings,
                required_test_ledger=pytest, protected_test_hashes=spec.get("original_test_hashes"),
                **({"require_test_calls": True} if strict else {}),
                execution_boundary=execution_boundary, site="checkpoint", **_check_tool_option(spec))
        except RunError:
            return None
        if result.get("execution_complete") is False or result.get("protected_test_tampered"):
            return None
        if not pytest:
            return frozenset({"@check"}) if result.get("passed") else frozenset()
        # Collection/import failure (2) or nothing collected (5): no test executed, so this is "no
        # evidence" (unscorable), never an executed 0/N.
        if result.get("exit_code") in {2, 5}:
            return best_checkpoint.UNSCORABLE
        report = result.get("required_test_report") or {}
        if not report.get("complete"):
            return None
        if strict:
            return best_checkpoint.PytestPasses(report["outcomes"])
        return frozenset(node for node, verdict in report["outcomes"].items() if verdict == "passed")

    # Only the ordinary file command is identical to the pinned scorer.
    # A declared command can override discovery, markers or repository addopts.
    if (pytest and options.test_cmd is None and options.check_cmd is None and original_paths
            and spec.get("public_row", {}).get("public_check_paths") == original_paths):
        return best_checkpoint.PinnedChecks(passing_tests)
    return passing_tests


def final_candidate_with_file_digests(
        run: Path) -> tuple[dict[str, bytes | None] | None, dict[str, str] | None]:
    """Export candidate bytes with only the authenticated digest map from its DoneSeal."""
    files = final_candidate(run)
    if files is None:
        return None, None
    from .engine.kernel_done_is_submit_authority import (
        DoneCaptureError, authenticated_file_digests,
    )

    try:
        sealed_digests = authenticated_file_digests(outcomes.terminal_receipt(run))
    except DoneCaptureError as error:
        raise RunError(f"sealed candidate file digests are invalid: {error}") from error
    if sealed_digests is None:
        return files, None
    written = {path: data for path, data in files.items() if data is not None}
    if set(sealed_digests) != set(written):
        raise RunError("sealed candidate file digest paths differ from its writes")
    for path, data in written.items():
        digest = hashlib.sha256(data).hexdigest()
        if sealed_digests[path] != digest:
            raise RunError(f"sealed candidate file digest differs from its bytes: {path}")
    return files, sealed_digests


def _read_send_metrics(run: Path, sends: list[dict]) -> list[dict[str, object]]:
    """Use normalized receipts or recover accounting from older response tapes."""
    wire_dir = run / "wire"
    metrics = []
    for fallback_index, send in enumerate(sends, start=1):
        if isinstance(send.get("usage_sources"), Mapping):
            metrics.append(cache_metrics.recorded_metrics(send))
            continue
        send_index = send.get("send")
        if type(send_index) is not int or send_index < 1:
            send_index = fallback_index
        response_path = wire_dir / f"{send_index:04d}.response.json"
        if response_path.is_file():
            try:
                response = json.loads(response_path.read_text())
            except (OSError, UnicodeError, ValueError, RecursionError):
                metrics.append(cache_metrics.response_metrics(None))
            else:
                metrics.append(cache_metrics.response_metrics(response))
            continue
        # Older run folders kept usage.prompt_tokens (a total) and the cache
        # counter in sends.jsonl, but did not retain raw response timings.
        metrics.append(cache_metrics.recorded_metrics(send))
    return metrics


def _journal_usage_sends(run: Path) -> list[dict[str, object]]:
    """Recover completed provider sends when the run has no host wire receipts."""
    from lzma import LZMAError

    from .engine.kernel_journal_store import journal_paths, open_journal

    paths = journal_paths(run / "worker" / "measurement-runs")
    if len(paths) != 1:
        return []
    sends = []
    try:
        with open_journal(paths[0]) as stream:
            for line in stream:
                event = json.loads(line)
                if not isinstance(event, dict):
                    continue
                accounting = event.get("accounting")
                accounting = accounting if isinstance(accounting, dict) else {}
                if event.get("kind") != "response_received" and not (
                        event.get("kind") in {"degeneration_detected", "transport_error"}
                        and event.get("discarded_response") is True
                        and "usage_sources" in accounting):
                    continue
                response = event.get("response")
                response = {"usage": accounting.get("raw_usage"), "timings": accounting.get("raw_timings"),
                            **(response if isinstance(response, dict) else {})}
                call_kind = accounting.get("call_kind")
                sends.append(cache_metrics.send_usage(response, call_kind if isinstance(call_kind, str) else "solver"))
    except (OSError, ValueError, RecursionError, EOFError, LZMAError):
        return []
    return sends


def _known_total(metrics: Sequence[Mapping[str, object]], key: str) -> int | None:
    values = [item[key] for item in metrics]
    if not values or any(type(value) is not int for value in values):
        return None
    return sum(values)


def _cache_share_line(summary: dict[str, object]) -> str:
    total = summary.get("prompt_tokens_sent")
    cached = summary.get("cached_tokens")
    share = summary.get("cached_share")
    coverage = summary.get("cache_coverage") or {}
    suffix = (f"; coverage {coverage.get('n_sends_with_both', 0)}/"
              f"{coverage.get('n_sends', 0)} sends")
    if type(total) is not int or type(cached) is not int or type(share) not in (float, int):
        return "cached share: unknown" + suffix
    return f"cached share: {share:.1%} ({cached}/{total}, normalized)" + suffix


def _parallel_summary(run: Path) -> dict[str, object]:
    """Project strict parallel results into compact run-level usage and timing totals."""
    root = run / "parallel"
    subframes: list[dict[str, object]] = []
    calls: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    degraded: list[dict[str, object]] = []
    totals = {"requests": 0, "physical_sends": 0, "prompt_tokens": 0, "completion_tokens": 0,
              "initial_frame_tokens": 0, "subframes": 0, "subframes_with_initial_frame_tokens": 0,
              "subframes_with_wall": 0, "unknown_token_requests": 0, "tokens_lower_bound": False}
    parallel_walls: list[float] = []
    unit_walls: list[float] = []
    if root.is_symlink():
        return {"calls": calls, "subframes": subframes, "totals": totals, "degraded": degraded, "measured": None,
                "errors": [{"path": str(root), "error": "parallel artifact root is a symlink"}]}
    if not root.exists():
        return {"calls": calls, "subframes": subframes, "totals": totals, "degraded": degraded, "measured": None,
                "errors": errors}
    if not root.is_dir():
        return {"calls": calls, "subframes": subframes, "totals": totals, "degraded": degraded, "measured": None,
                "errors": [{"path": str(root), "error": "parallel artifact root is not a directory"}]}

    from .engine.kernel_parallel_records import ParallelRecordError, ParallelResult

    def strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        value: dict[str, object] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key {key!r}")
            value[key] = item
        return value

    try:
        call_roots = sorted(root.iterdir(), key=lambda item: item.name)
    except OSError as error:
        return {"calls": calls, "subframes": subframes, "totals": totals, "degraded": degraded, "measured": None,
                "errors": [{"path": str(root), "error": f"cannot list parallel artifacts: {error}"}]}
    for call_root in call_roots:
        if call_root.is_symlink():
            errors.append({"path": str(call_root), "error": "parallel call artifact is a symlink"})
            continue
        if not call_root.is_dir():
            continue
        result_path = call_root / "result.json"
        if result_path.is_symlink():
            errors.append({"path": str(result_path), "error": "result.json is a symlink"})
            continue
        if not result_path.exists():
            continue
        if not result_path.is_file():
            errors.append({"path": str(result_path), "error": "result.json is not a regular file"})
            continue
        try:
            raw = json.loads(result_path.read_text(encoding="utf-8"), object_pairs_hook=strict_object)
            result = ParallelResult.from_json(raw)
        except (OSError, UnicodeError, ValueError, ParallelRecordError) as error:
            errors.append({"path": str(result_path), "error": f"{type(error).__name__}: {error}"})
            continue
        refusal = result.admission.refusal
        if refusal is not None and refusal.reason in {
                "UNIT_CONTEXT_TOO_LARGE", "RESOURCES_UNAVAILABLE"}:
            display_reason = ("SUBFRAME_CONTEXT_TOO_LARGE" if refusal.reason ==
                              "UNIT_CONTEXT_TOO_LARGE" else refusal.reason)
            degraded.append({"call_id": result.call_id, "reason": display_reason,
                             "detail": refusal.detail, "launched_subframes": 0})
        elif result.outcomes and all(
                outcome.status == "REFUSED" and outcome.reason in {
                    "SUBFRAME_CONTEXT_TOO_LARGE", "RESOURCES_UNAVAILABLE"}
                for outcome in result.outcomes):
            degraded.append({
                "call_id": result.call_id,
                "reason": ",".join(sorted({str(item.reason) for item in result.outcomes})),
                "detail": "; ".join(f"{item.unit_id}: {item.detail or item.reason}"
                                    for item in result.outcomes),
                "launched_subframes": len(result.outcomes),
            })
        call_wall = result.measured.parallel_wall_seconds
        if call_wall < 0:
            errors.append({"path": str(result_path), "error": "parallel result wall time is negative"})
            call_wall = None
        call_subframes: list[dict[str, object]] = []
        for outcome in result.outcomes:
            usage = outcome.usage.to_json()
            wall = outcome.wall_seconds
            if wall < 0:
                errors.append({"path": str(result_path), "error":
                               f"subframe {outcome.unit_id} wall time is negative"})
                wall = None
            subframe = {"call_id": result.call_id, "subframe_id": outcome.unit_id, "status": outcome.status,
                    "reason": outcome.reason, "usage": usage,
                    "requests": usage["requests"], "physical_sends": usage["physical_sends"],
                    "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                    "initial_frame_tokens": usage["initial_frame_tokens"], "wall_seconds": wall,
                    "tokens_lower_bound": outcome.usage.tokens_lower_bound}
            call_subframes.append(subframe)
            subframes.append(subframe)
            totals["subframes"] += 1
            for key in ("requests", "physical_sends", "prompt_tokens", "completion_tokens",
                        "unknown_token_requests"):
                totals[key] += usage[key]
            # A killed in-flight request has unknown tokens: the token totals are only a floor.
            totals["tokens_lower_bound"] = totals["unknown_token_requests"] > 0
            if usage["initial_frame_tokens"] is not None:
                totals["initial_frame_tokens"] += usage["initial_frame_tokens"]
                totals["subframes_with_initial_frame_tokens"] += 1
            if wall is not None:
                totals["subframes_with_wall"] += 1
                unit_walls.append(wall)
        call_measured = result.measured.to_json()
        call_measured["peak_active_subframes"] = call_measured.pop("peak_active_workers")
        calls.append({"call_id": result.call_id, "final_check": result.final_check,
                      "integration": result.integration, "subframes": call_subframes,
                      "measured": call_measured})
        if call_wall is not None:
            parallel_walls.append(call_wall)
    parallel_wall = round(sum(parallel_walls), 3)
    serial_wall = round(sum(unit_walls), 3)
    tick_latency = None
    metrics_path = root / "host-metrics.json"
    if metrics_path.is_file() and not metrics_path.is_symlink():
        try:
            host_metrics = json.loads(metrics_path.read_text(encoding="utf-8"),
                                      object_pairs_hook=strict_object)
            if (not isinstance(host_metrics, dict)
                    or host_metrics.get("schema") != "stateframe-parallel-host-metrics/1"
                    or type(host_metrics.get("max_tick_latency_seconds")) not in (int, float)
                    or host_metrics["max_tick_latency_seconds"] < 0):
                raise ValueError("host tick metrics are invalid")
            tick_latency = host_metrics["max_tick_latency_seconds"]
        except (OSError, UnicodeError, ValueError) as error:
            errors.append({"path": str(metrics_path), "error": f"host tick metrics: {error}"})
    return {"calls": calls, "subframes": subframes, "totals": totals, "degraded": degraded,
            "measured": {"parallel_wall_seconds": parallel_wall,
                         "estimated_serial_seconds": serial_wall,
                         "speedup": round(serial_wall / parallel_wall, 3) if parallel_wall else None,
                         "peak_active_subframes": max((item["measured"]["peak_active_subframes"]
                                                       for item in calls), default=0),
                         "max_tick_latency_seconds": tick_latency,
                         "queue_wait_seconds": round(sum(item["measured"]["queue_wait_seconds"]
                                                         for item in calls), 3)},
            "errors": errors}
def _effective_route_prices(route_spec: dict, role: str, route: dict) -> dict:
    prices = dict(route_spec["roles"].get(role, {}))
    if route.get("scope") == "unit":
        unit_class = route.get("unit_class")
        for name in ("unit", f"unit.{unit_class}" if isinstance(unit_class, str) else ""):
            unit = route_spec["roles"].get(name, {})
            prices.update({key: unit[key] for key in route_spec.get("unit_overrides", {}).get(name, ())
                           if key in unit})
    return prices


def _route_costs(run: Path, route_spec: dict, sends: list[dict],
                 metrics: list[dict[str, object]]) -> dict[str, object]:
    """Price recorded sends only; missing usage stays unknown rather than becoming zero."""
    rates = route_spec["roles"]
    rows: dict[str, dict[str, object]] = {
        role: {"requests": 0, "escalated": 0, "prompt_tokens": 0, "cached_tokens": 0,
               "completion_tokens": 0, "estimated_cost": None}
        for role in rates}
    incomplete: set[str] = set()
    priced: dict[str, float] = {role: 0.0 for role in rates}
    priced_as_edit = 0.0
    edit_incomplete = False
    keys = ("cost_input_per_mtok", "cost_cached_input_per_mtok", "cost_output_per_mtok")
    request_roles: dict[str, str] = {}
    escalated_from: list[tuple[str, int]] = []
    unattributed_sends = max(0, len(sends) - len(metrics))
    for fallback, (send, usage) in enumerate(zip(sends, metrics), start=1):
        index = send.get("send") if type(send.get("send")) is int else fallback
        path = run / "wire" / f"{index:04d}.route.json"
        if not path.is_file():
            unattributed_sends += 1
            continue
        try:
            route = json.loads(path.read_text())
        except (OSError, UnicodeError, ValueError):
            unattributed_sends += 1
            continue
        role = route.get("role") if isinstance(route, dict) else None
        if role not in rows:
            unattributed_sends += 1
            continue
        row = rows[role]
        row["requests"] += 1
        request_id = send.get("request_id")
        if isinstance(request_id, str):
            request_roles[request_id] = role
        source = route.get("escalated_from")
        if source:
            escalated_from.append((str(source), fallback))
        completion = send.get("completion_tokens")
        if type(completion) is not int:
            response_path = run / "wire" / f"{index:04d}.response.json"
            if response_path.is_file():
                try:
                    response = json.loads(response_path.read_text())
                    completion = (response.get("usage") or {}).get("completion_tokens")
                except (OSError, UnicodeError, ValueError, AttributeError):
                    completion = None
        if type(completion) is not int and isinstance(send.get("usage"), dict):
            completion = send["usage"].get("completion_tokens")
        token_counts = {"prompt_tokens": usage["total"], "cached_tokens": usage["cached"],
                        "completion_tokens": completion}
        for key, value in token_counts.items():
            if type(value) is int and value >= 0:
                if row[key] is not None:
                    row[key] += value
            else:
                # One unreported count makes the role's column unknown, never a silent undercount.
                row[key] = None
                incomplete.add(role)
        valid_usage = (all(type(token_counts[key]) is int and token_counts[key] >= 0 for key in token_counts)
                       and token_counts["cached_tokens"] <= token_counts["prompt_tokens"])
        for hypothetical, prices in ((False, _effective_route_prices(route_spec, role, route)),
                                     (True, _effective_route_prices(route_spec, "edit", route))):
            if valid_usage and all(type(prices.get(key)) in (int, float) for key in keys):
                cost = ((token_counts["prompt_tokens"] - token_counts["cached_tokens"]) * prices[keys[0]] +
                        token_counts["cached_tokens"] * prices[keys[1]] +
                        token_counts["completion_tokens"] * prices[keys[2]]) / 1_000_000
                if hypothetical:
                    priced_as_edit += cost
                else:
                    priced[role] += cost
            elif hypothetical:
                edit_incomplete = True
            else:
                incomplete.add(role)
        if not valid_usage:
            incomplete.add(role)
    for source, fallback in escalated_from:
        role = request_roles.get(source)
        if role is None and fallback > 1:
            previous = sends[fallback - 2]
            prior_index = previous.get("send") if type(previous.get("send")) is int else fallback - 1
            prior_path = run / "wire" / f"{prior_index:04d}.route.json"
            if prior_path.is_file():
                try:
                    role = json.loads(prior_path.read_text()).get("role")
                except (OSError, UnicodeError, ValueError, AttributeError):
                    pass
        if role in rows:
            rows[role]["escalated"] += 1
    for role, row in rows.items():
        if role not in incomplete and (row["requests"] or
                                      all(type(rates[role].get(key)) in (int, float) for key in keys)):
            row["estimated_cost"] = round(priced[role], 8)
    total = {key: (None if any(row[key] is None for row in rows.values())
                   else sum(int(row[key]) for row in rows.values()))
             for key in ("requests", "escalated", "prompt_tokens", "cached_tokens", "completion_tokens")}
    total["requests"] += unattributed_sends
    if unattributed_sends:
        for key in ("escalated", "prompt_tokens", "cached_tokens", "completion_tokens"):
            total[key] = None
    costs = [row["estimated_cost"] for row in rows.values() if row["requests"]]
    total["estimated_cost"] = (round(sum(costs), 8)
                               if not unattributed_sends and all(cost is not None for cost in costs) else None)
    as_edit = round(priced_as_edit, 8) if total["estimated_cost"] is not None and not edit_incomplete else None
    return {"roles": rows, "total": total, "unattributed_sends": unattributed_sends,
            "all_at_edit_rates": as_edit,
            "estimated_savings": round(as_edit - total["estimated_cost"], 8)
            if as_edit is not None and total["estimated_cost"] is not None else None}


def summarize(run: Path, started: float,
              execution_boundary: Boundary | None = None,
              accepted_execution_boundary: dict[str, object] | None = None) -> dict[str, object]:
    sends = []
    path = run / "sends.jsonl"
    if path.exists():
        sends = [record for line in path.read_text().splitlines() if line.strip()
                 for record in [json.loads(line)] if isinstance(record, dict)]
    metrics = _read_send_metrics(run, sends)
    side_sends = cache_metrics.read_side_sends(run)
    if not sends and not side_sends:
        side_sends = _journal_usage_sends(run)
    side_metrics = [cache_metrics.recorded_metrics(send) for send in side_sends]
    provider_usage = any("usage_sources" in item for item in chain(metrics, side_metrics))
    all_sends = sends + side_sends if provider_usage else sends
    all_metrics = metrics + side_metrics if provider_usage else metrics
    pairs = [(item["total"], item["cached"]) for item in all_metrics
             if type(item["total"]) is int and type(item["cached"]) is int
             and 0 <= item["cached"] <= item["total"]]
    total_prompt = _known_total(all_metrics, "total")
    cached_prompt = _known_total(all_metrics, "cached")
    uncached_prompt = _known_total(all_metrics, "uncached")
    completion_metrics: list[dict[str, int | None]] = []
    for index, send in enumerate(all_sends):
        count = send.get("completion_tokens")
        if index < len(all_metrics):
            count = all_metrics[index].get("completion", count)
        completion_metrics.append({
            "completion": count if type(count) is int and count >= 0 else None,
        })
    completion_total = _known_total(completion_metrics, "completion")
    try:
        requests = len(list_request_records(run))
    except (OSError, RequestRecordsError):
        requests = None
    slot_info: dict[str, object] = {"slot": None, "selection": "not_recorded",
                                   "reason": "run did not record slot selection"}
    capabilities: dict[str, object] = {}
    provider_capabilities: dict[str, object] = {}
    spec: dict = {}
    spec_diagnostic: dict[str, str] | None = None
    spec_path = run / "spec.json"
    try:
        spec_stat = spec_path.stat()
    except FileNotFoundError:
        pass
    except OSError as error:
        spec_diagnostic = {"kind": "read_error", "error_type": type(error).__name__}
    else:
        if stat.S_ISREG(spec_stat.st_mode):
            try:
                spec_text = spec_path.read_text(encoding="utf-8")
            except FileNotFoundError as error:
                spec_diagnostic = {"kind": "read_error", "error_type": type(error).__name__}
            except (OSError, UnicodeError) as error:
                spec_diagnostic = {"kind": "read_error", "error_type": type(error).__name__}
            else:
                try:
                    recorded_spec = json.loads(spec_text)
                except (TypeError, ValueError, RecursionError) as error:
                    spec_diagnostic = {"kind": "parse_error", "error_type": type(error).__name__}
                else:
                    if isinstance(recorded_spec, dict):
                        spec = recorded_spec
                    else:
                        spec_diagnostic = {"kind": "invalid_shape", "error_type": type(recorded_spec).__name__}
    if spec_diagnostic is None:
        if isinstance(spec, dict) and isinstance(spec.get("prompt_cache_slot"), dict):
            slot_info = spec["prompt_cache_slot"]
        if isinstance(spec, dict) and isinstance(spec.get("capabilities"), dict):
            capabilities = spec["capabilities"]
        if isinstance(spec, dict) and isinstance(spec.get("provider_capabilities"), dict):
            provider_capabilities = spec["provider_capabilities"]
    paired_total = sum(total for total, _ in pairs)
    paired_cached = sum(cached for _, cached in pairs)
    summary: dict[str, object] = {
        "requests": requests,
        "provider_sends": len(all_sends),
        # Sends answered from an earlier attempt's records by ``stateframe resume`` (whole-run totals
        # below still count them once: they were sent to the model by that earlier attempt).
        "replayed_sends": sum(1 for s in sends if s.get("replayed") is True),
        "request_bytes_sent": sum(int(s.get("request_bytes") or 0) for s in all_sends),
        "max_request_bytes": max((int(s.get("request_bytes") or 0) for s in all_sends), default=0),
        "prompt_tokens_sent": total_prompt,
        "uncached_prompt_tokens": uncached_prompt,
        "completion_tokens": completion_total,
        "cached_tokens": cached_prompt,
        "cached_share": (round(paired_cached / paired_total, 4)
                         if pairs and len(pairs) == len(all_sends) and paired_total > 0 else None),
        "cache_coverage": {"n_sends_with_both": len(pairs), "n_sends": len(all_sends)},
        "capabilities": capabilities,
        "provider_capabilities": provider_capabilities,
        "prompt_cache_slot": slot_info,
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    if provider_usage:
        cost = ProviderCost()
        for item in all_metrics:
            cost.add(item.get("provider_cost"))
        summary.update(cost.fields(len(all_sends)))
    unrecorded = cache_metrics.unrecorded_requests(run)
    if unrecorded:
        # Physical requests with no usage receipt (stopped in flight, or failed before a receipt):
        # counted in the cost coverage with unknown cost, so a total is never read as complete.
        summary["unrecorded_requests"] = {
            "in_flight": sum(row["state"] == "in_flight" for row in unrecorded),
            "failed_unrecorded": sum(row["state"] == "failed_unrecorded" for row in unrecorded),
            "unreceipted_response": sum(row["state"] == "unreceipted_response" for row in unrecorded),
            "requests": unrecorded,
        }
        coverage = summary.get("provider_cost_coverage")
        if isinstance(coverage, dict):
            coverage["n_sends"] = int(coverage.get("n_sends") or 0) + len(unrecorded)
    if spec.get("yolo") is True:
        summary["yolo"] = True
    if execution_boundary is not None:
        expected_boundary = execution_boundary.record()
        summary["execution_boundary"] = expected_boundary
        if spec.get("execution_boundary") != (accepted_execution_boundary
                                                if accepted_execution_boundary is not None
                                                else expected_boundary):
            summary["candidate_error"] = "DETECTED CONTAINER_RESUME_MISMATCH: run record changed"
    elif isinstance(spec.get("execution_boundary"), dict):
        summary["execution_boundary"] = spec["execution_boundary"]
    if spec_diagnostic is not None:
        summary.update(run_spec_diagnostic=spec_diagnostic,
                       capabilities=None, provider_capabilities=None, prompt_cache_slot=None,
                       route_costs=None)
    if (run / "parallel").exists():
        summary["parallel"] = _parallel_summary(run)
    summary["cached_share_display"] = _cache_share_line(summary)
    if spec_diagnostic is None:
        observation = spec.get("config_provenance")
        if isinstance(observation, dict):
            summary["config_provenance"] = {"observation": observation,
                                            "delivery": _config_provenance_delivery(run, sends, observation)}
        route_spec = spec.get("routes")
        accounting = spec.get("route_accounting")
        if isinstance(route_spec, dict) and isinstance(route_spec.get("roles"), dict):
            summary["route_costs"] = _route_costs(run, route_spec, sends, metrics)
        elif (isinstance(accounting, dict) and accounting.get("schema") == routes.ACCOUNTING_SCHEMA
              and isinstance(accounting.get("roles"), dict)):
            summary["route_costs"] = _route_costs(run, accounting, sends, metrics)
    result = outcomes.terminal_receipt(run)
    summary["engine_result"] = result.get("result")
    summary["engine_terminal"] = {key: result[key] for key in (
        "result", "reason_code", "allocation_reason_code", "error", "error_type", "error_message",
        "failure_origin", "stop_cause", "stop_files", "submission_error", "behaviour",
        "done_facts", "submission", "labels", "claims", "resumable", "suspension", "problems",
        "minimum_context_tokens", "configured_context_tokens", "minimum_prompt_tokens",
        "minimum_measure_method", "message", "candidate_paths")
        if key in result}
    if result.get("result") == "PARTIAL":
        summary["engine_terminal"].update({key: result[key] for key in (
            "outcome", "result_class", "stop_reason", "certified", "uncertified",
        ) if key in result})
    if result.get("result") == "HARNESS_TRANSPORT":
        summary["engine_terminal"]["provider_transport_failure"] = outcomes.provider_transport_failure(
            run, result)
    turn_limit = spec.get("max_turns")
    if type(turn_limit) is int and turn_limit > 0 and result.get("result") == "RESPONSE_BUDGET_EXHAUSTED":
        summary["engine_terminal"].update(result=outcomes.USER_LIMIT_REACHED,
                                          reason_code=outcomes.USER_LIMIT_REACHED)
    # Replay refusals keep their actionable detail in the event, not the terminal receipt.
    # Preserve it for the final CLI summary and --json, which suppresses live events.
    log_path = run / "engine.log"
    if (result.get("error") in ("ReplayUnfaithful", "CheckpointUnfaithful")
            and log_path.is_file()):
        with log_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.startswith(LOG_PREFIX):
                    continue
                try:
                    event = json.loads(line[len(LOG_PREFIX):])
                except ValueError:
                    continue
                if (isinstance(event, dict) and event.get("kind") == "engine_error"
                        and event.get("error") == result["error"] and event.get("detail")):
                    summary["engine_error_reason"] = str(event["detail"])
    if isinstance(result.get("wrong_test_evidence"), dict):
        summary["wrong_test_evidence"] = result["wrong_test_evidence"]
    limitations = result.get("limitations")
    if isinstance(limitations, list):
        selected = [item for item in limitations if isinstance(item, str) and item]
        if selected:
            summary["limitations"] = selected
    if isinstance(result.get("authored_check_receipt_id"), str):
        summary["authored_check_receipt_id"] = result["authored_check_receipt_id"]
    for key in ("steps", "edits", "tests"):
        if key in result:
            summary[key] = result[key]
    return summary


def _config_provenance_delivery(run: Path, sends: list[dict], observation: dict) -> list[dict]:
    from .replay_tape import wire_stem

    delivery = []
    for send in sends:
        index = send.get("send")
        if type(index) is not int or index <= 0:
            continue
        try:
            wire = wire_stem(run / "wire", index).with_suffix(".request.json").read_bytes()
            if hashlib.sha256(wire).hexdigest() != send.get("request_sha256"):
                continue
            frames = []
            for message in json.loads(wire).get("messages", ()):
                if not isinstance(message, dict) or message.get("role") != "user":
                    continue
                content = message.get("content")
                if not isinstance(content, str):
                    continue
                candidates = [content]
                _header, separator, encoded = content.partition("\n")
                if separator:
                    candidates.append(encoded)
                for candidate in candidates:
                    try:
                        payload = json.loads(candidate)
                    except (ValueError, RecursionError):
                        continue
                    if not isinstance(payload, dict):
                        continue
                    state = payload.get("state", payload)
                    frame = state.get("framefit5") if isinstance(state, dict) else None
                    if isinstance(frame, dict):
                        frames.append(frame)
                        break
        except (AttributeError, KeyError, OSError, TypeError, ValueError, RecursionError):
            continue
        if len(frames) == 1 and isinstance(frames[0], dict):
            delivery.append({"send": index, "request_sha256": send["request_sha256"],
                             "present": frames[0].get("config_provenance") == observation})
    return delivery


def succeeded(summary: dict[str, object]) -> bool:
    """Use the same evidence and exit policy for CLI, in-place, and chat promotion."""
    return outcomes.exit_code(summary) == 0


def _promotion_changes_for_summary(
        baseline: Mapping[str, str],
        candidate_file_digests: Mapping[str, str],
        *, schedule_witness_enabled: bool = False) -> dict[str, str]:
    """Keep scratch omitted from a witness candidate out of in-place deletions."""
    if schedule_witness_enabled:
        baseline = {
            path: digest for path, digest in baseline.items()
            if not (path.startswith(".test-tmp/") and path not in candidate_file_digests)
        }
    return workcopy.changes_from_digests(baseline, candidate_file_digests)


def _time_limit_line(options: RunOptions) -> str:
    if options.timeout_s is None:
        return "time limit: none (stop any time with Ctrl-C)"
    return (f"time limit: {options.timeout_s:g}s total (--timeout), including copy, checks and "
            "finalization; stop earlier with Ctrl-C")


def _resumed_time_allowance(timing: dict) -> float | None:
    seconds_left = timing.get("seconds_left")
    if not isinstance(seconds_left, (int, float)) or isinstance(seconds_left, bool):
        return None
    return max(float(timing.get("time_allowance_seconds") or seconds_left), float(seconds_left))


def _apply_resumed_time_limit(options: RunOptions, resume: dict, started: float,
                              timeout_s: float | None, printer) -> None:
    """Keep the run's own --timeout across a resume.

    The engine gets the time that was left at the run's newest recorded request, started once
    its replay ends (replaying recorded steps spends none of it). The runner's outer limit is
    the run's whole allowance from now, so a slow replay cannot outlive what the run was given.
    A --timeout passed to resume replaces all of this.
    """
    if timeout_s is not None:
        resume.pop("seconds_left", None)
        resume.pop("time_allowance_seconds", None)
        return
    allowance = _resumed_time_allowance(resume)
    if allowance is None:
        return
    options.timeout_s = allowance
    options._deadline = started + allowance
    printer(f"time limit: this run's --timeout continues with {resume['seconds_left']:.0f}s left, "
            "counted from the end of replay; stop earlier with Ctrl-C")


def step_limit_restart_warning(old: int, new: int) -> str:
    """Resume with a different step limit: the limit is part of request 1, so nothing recorded can be reused."""
    def name(turns: int) -> str:
        return "none" if turns == 0 else f"{turns} model turns"
    return (f"WARNING: the step limit changed ({name(old)} -> {name(new)}). The limit is part of the first "
            "request, so the checkpoint and the recorded requests cannot be reused: this run restarts live "
            "from request 1 (the earlier attempt's files are kept under attempts/).")


def _step_limit_line(options: RunOptions) -> str:
    try:
        steps = (options.max_turns if options.max_turns is not None else
                 profile_steps(options.profile, options._configuration))
    except Exception:  # an unreadable profile is reported by the run itself; never fail the banner
        return "step limit: unknown (profile unreadable)"
    source = "--max-turns" if options.max_turns is not None else "profile"
    if steps == 0:
        return f"step limit: none ({source}); stop any time with Ctrl-C"
    return f"step limit: {steps} model turns ({source}); stop any time with Ctrl-C"


_ROUTE_CARRIERS = {f"{routes._ENV_PREFIX}{role.upper()}_{route_field.upper()}": (role, route_field)
                   for role in routes.ROLES for route_field in routes.FIELDS}


def _configuration_carriers() -> set[str]:
    from .config.resolver import REASONING_BUDGET_CARRIERS

    return (set(engine_switches()) | REASONING_BUDGET_CARRIERS | set(SHELL_SETTINGS) | set(USER_ENV)
            | set(profiles.load(profiles.LOCAL)) | _ROUTE_CARRIERS.keys()
            | {"REACT_STEPS", "REACT_SLOT_ID", "REACT_TEMP", "REACT_MAX_OUTPUT_TOKENS",
               "REACT_REQUEST_TIMEOUT_S", "STATEFRAME_HOME", "STATEFRAME_LOG_LEVEL",
               REQUIRED_TEST_LEDGER_ENV})


def _configuration_record(resolved: Resolved) -> dict:
    from .config.resolver import run_record

    return run_record(resolved, _configuration_carriers())


def _redacted_route_spec(
    table: routes.RouteTable, *, verified_models: AbstractSet[tuple[str, str, str | None]] = frozenset(),
) -> dict[str, object]:
    """Redact embedded credentials from public route values before recording a run."""
    from .redaction import redact_url_userinfo

    roles = {}
    for role, settings in table.roles.items():
        endpoint = settings.get("endpoint")
        public_settings = dict(settings)
        for name, value in settings.items():
            if isinstance(value, str):
                verified_model = (name == "model" and (endpoint, value, settings.get("api_key_env")) in verified_models)
                public_settings[name] = redact_url_userinfo(value, verified_model=verified_model)
        roles[role] = public_settings
    return {**table.public(), "roles": roles}


def _configured_profile(options: RunOptions) -> dict[str, str]:
    environment = profiles.recorded_switches(options.profile, options._configuration)
    if options._configuration is not None:
        from .config.resolver import REASONING_BUDGET_CARRIERS

        supported = engine_switches() | REASONING_BUDGET_CARRIERS | environment.keys()
        environment.update({name: value for name, value in options._configuration["environment"].items()
                            if name in supported and name not in HOST_ONLY_SWITCHES})
    return environment


def _run_reasoning_budgets(options: RunOptions, profile: Mapping[str, str]) -> dict[str, dict]:
    from .config.resolver import REASONING_BUDGET_FLAG, resolve_reasoning_budgets

    if options._reasoning_budgets is None:
        configuration = options._configuration or {}
        options._reasoning_budgets = configuration.get("reasoning_budgets")
        if options._reasoning_budgets is None:
            flags = {**options._reasoning_budget_flags, REASONING_BUDGET_FLAG: options.reasoning_budget_tokens}
            options._reasoning_budgets = resolve_reasoning_budgets(flags, os.environ, options.extra_env, profile)
    return options._reasoning_budgets


_CONFIG_OPTION_ATTRIBUTES = {
    "--max-turns": "max_turns", "--timeout": "timeout_s", "--parallel": "parallel_mode",
    "--parallel-slots": "parallel_slots", "--profile": "profile", "--slot": "slot",
    "--protect-tests": "protect_tests", "--log-level": "log_level",
    "--test-cmd": "test_cmd", "--check-cmd": "check_cmd",
    "--keep-checkpoints": "keep_checkpoints", "--keep-run-env": "keep_run_env",
    "--check": "checks", "--edit": "edit_paths", "--in-place": "in_place",
    "--on-incomplete": "on_incomplete",
    "--instructions": "instructions", "--runner-kind": "runner_kind",
    "--protected-test-glob": "protected_test_globs", "--target": "target",
    "--test-python": "test_python", "--pytest-plugins": "pytest_plugins",
    "--reasoning-budget-tokens": "reasoning_budget_tokens",
    "--mutations": "mutations", "--mutation-network": "mutation_network",
    "--mutation-domain": "mutation_domains", "--mutation-write": "mutation_write",
    "--mutation-read": "mutation_read", "--mutation-retain": "mutation_retain",
    "--mutation-audit": "mutation_audit", "--mutation-hook": "mutation_hooks",
    "--routes": "routes_file", "--hooks": "hooks_files", "--skill": "skills",
    "--powerup": "powerup_requests", "--powerups": "no_powerups",
    "--project-hooks": "no_project_hooks",
}
_CONFIG_TOOL_ATTRIBUTES = {
    "--shell": "shell", "--shell-ask": "shell_ask", "--shell-network": "shell_network",
    "--shell-allow": "shell_allow", "--shell-deny": "shell_deny", "--shell-read": "shell_read",
    "--run-env": "run_env", "--git-tool": "git_tool", "--web": "web", "--web-allow": "web_allow",
    "--tools": "tools_files", "--mcp": "mcp_files",
}
_INVERTED_OPTIONS = {"--powerups", "--project-hooks"}


def _library_flags(options: RunOptions) -> dict[str, object]:
    defaults = RunOptions(options.repo, options.task, None)
    flags = {flag: not value if flag in _INVERTED_OPTIONS else value
             for flag, attr in _CONFIG_OPTION_ATTRIBUTES.items()
             if (value := getattr(options, attr)) != getattr(defaults, attr) or attr in options._supplied_fields}
    for flag, attr in _CONFIG_TOOL_ATTRIBUTES.items():
        value = getattr(options.tool_settings, attr)
        if (value == getattr(defaults.tool_settings, attr)
                and attr not in getattr(options.tool_settings, "_supplied_fields", ())):
            continue
        if flag in {"--tools", "--mcp"}:
            value = [item["path"] for item in value]
        flags[flag] = list(value) if isinstance(value, tuple) else value
    if "--hooks" in flags:
        flags["--hooks"] = [os.fspath(path) for path in options.hooks_files]
    for flag in ("--skill", "--powerup"):
        if flag in flags:
            flags[flag] = list(flags[flag])
    if options.route_cli:
        flags["--route"] = options.route_cli
    if options.parallel_cli:
        from .engine.kernel_parallel_records import PARALLEL_LIMIT_OPTIONS

        flags.update({PARALLEL_LIMIT_OPTIONS.get(flag, {}).get("flag", flag): value
                      for flag, value in options.parallel_cli.items() if value is not None})
    if options.endpoint is not None:
        flags.update({"--endpoint": options.endpoint.base_url, "--model": options.endpoint.model})
        if options.endpoint.api_key_env is not None:
            flags["--api-key-env"] = options.endpoint.api_key_env
    return flags


def _apply_library_options(options: RunOptions, resolved: Resolved, flags: Mapping[str, object]) -> None:
    from .config import catalog

    tool_changes = {}
    for key, entry in catalog.by_key().items():
        if resolved.sources[key] not in {"env", "config", "project", "user"}:
            continue
        value = resolved.values[key]
        for flag in (entry.cli, *entry.old_cli):
            if flag in _CONFIG_OPTION_ATTRIBUTES:
                if flag in _INVERTED_OPTIONS:
                    value = not value
                elif flag == "--routes":
                    value = safe_expanduser(Path(value))
                elif flag == "--hooks":
                    value = tuple(safe_expanduser(Path(path)).resolve() for path in value)
                elif flag in {"--skill", "--powerup"}:
                    value = tuple(value)
                setattr(options, _CONFIG_OPTION_ATTRIBUTES[flag], value)
                break
            if flag in _CONFIG_TOOL_ATTRIBUTES:
                if flag in {"--tools", "--mcp"}:
                    value = tuple({"path": str(safe_expanduser(Path(path)).resolve()), "digest": "pending"}
                                  for path in value)
                elif isinstance(value, list):
                    value = tuple(value)
                tool_changes[_CONFIG_TOOL_ATTRIBUTES[flag]] = value
                break
    if tool_changes.get("shell") == "off" and "run_env" not in tool_changes and "--run-env" not in flags:
        tool_changes["run_env"] = False
    if tool_changes:
        options.tool_settings = replace(options.tool_settings, **tool_changes)


def _with_extra_env_carriers(options: RunOptions, environment: Mapping[str, str]) -> RunOptions:
    if not options.extra_env:
        return options
    from .config import catalog, names
    from .config.resolver import ConfigError, REASONING_BUDGET_SETTINGS

    aliases = {entry.env: entry.old_env for entry in catalog.load()
               if entry.key not in REASONING_BUDGET_SETTINGS and entry.old_env and entry.env in options.extra_env}
    supported = engine_switches() if aliases else frozenset()
    if aliases and options._configuration is None:
        names.check_aliases(options.extra_env, {})
    extra = {}
    for name, value in options.extra_env.items():
        carrier = name
        if name in aliases:
            carrier = next((candidate for candidate in (name, *aliases[name]) if candidate in supported), None)
            if carrier is None:
                raise ConfigError(f"{name} has no supported engine environment variable")
        extra[carrier] = environment.get(carrier, value)
    if extra == options.extra_env:
        return options
    options = copy(options)
    options.extra_env = extra
    return options


def run(options: RunOptions, printer=print) -> dict[str, object]:
    from .config import configuration_lock
    from .config.resolver import alias_carriers

    if not (options._configuration or options.config_path is not None or options.config_user):
        with configuration_lock.shared():
            if not alias_carriers(os.environ, None if options._configuration_checked else {}):
                return _start_run(_with_extra_env_carriers(options, {}), printer)
    with configuration_lock:
        return _run_with_configuration(options, printer)


def _run_with_configuration(options: RunOptions, printer) -> dict[str, object]:
    from .config import names
    from .config.resolver import alias_carriers, carrier_scope, resolve_for_run

    if options._configuration_checked:
        record = options._configuration or {}
        environment = {**alias_carriers(os.environ), **record.get("environment", {})}
        with carrier_scope(environment):
            return _start_run(_with_extra_env_carriers(options, record.get("environment", {})), printer)

    if options.config_path is None and not options.config_user:
        with carrier_scope(alias_carriers(os.environ, {})):
            return _start_run(_with_extra_env_carriers(options, {}), printer)
    cli = _library_flags(options)
    # Library callers supply typed options. The flags above are adapter names,
    # so only actual environment or command-line aliases should emit warnings.
    canonical = {names.canonical_cli(flag)[0]: value for flag, value in cli.items()}
    path = safe_expanduser(options.config_path).absolute() if options.config_path is not None else None
    resolved = resolve_for_run(canonical, os.environ, options.repo,
                               safe_home() if options.config_user else None, path,
                               library=not options.config_user, extra_env=options.extra_env)
    if resolved is None:
        with carrier_scope(alias_carriers(os.environ, {})):
            return _start_run(_with_extra_env_carriers(options, {}), printer)

    from .config import catalog

    options = copy(options)
    _apply_library_options(options, resolved, cli)
    options._configuration = _configuration_record(resolved)
    environment = options._configuration["environment"]
    options = _with_extra_env_carriers(options, environment)
    with carrier_scope({**alias_carriers(os.environ), **environment}):
        endpoint = {entry.cli: resolved.values[key] for key, entry in catalog.by_key().items()
                    if entry.cli in {"--endpoint", "--model", "--api-key-env",
                                     "--endpoint-key-environment-variable"}
                    and (entry.cli in {"--endpoint", "--model"}
                         or resolved.sources[key] not in {"profile", "default"})}
        key_env = endpoint.get("--endpoint-key-environment-variable", endpoint.get("--api-key-env"))
        if options.endpoint is None:
            url = endpoint.get("--endpoint") or os.environ.get("STATEFRAME_ENDPOINT")
            model = endpoint.get("--model") or os.environ.get("STATEFRAME_MODEL")
            options.endpoint = Endpoint.from_args(url, model, key_env)
        elif key_env is not None and options.endpoint.api_key_env != key_env:
            if key_env not in os.environ:
                raise RunError(f"{key_env} is not set in the environment")
            options.endpoint = replace(options.endpoint, api_key_env=key_env)
        return _start_run(options, printer)


def _start_run(options: RunOptions, printer=print) -> dict[str, object]:
    _validate_incomplete_policy(options)
    _validate_container_launch_options(options)
    if options._execution_boundary is not None:
        from .engine import kernel_execution_boundary

        kernel_execution_boundary.activate(options._execution_boundary)
    _resolved_run_dir(options)
    _validate_stateframe_home_boundary(options)
    _capture_stateframe_home_identity(options)
    if sys.platform != "linux":
        if options.mutations is not None:
            level = options.mutations
        elif "STATEFRAME_MUTATIONS" in options.extra_env:
            level = options.extra_env["STATEFRAME_MUTATIONS"]
        elif "STATEFRAME_MUTATIONS" in os.environ:
            level = os.environ["STATEFRAME_MUTATIONS"]
        else:
            level = profiles.recorded_switches(options.profile, options._configuration).get("STATEFRAME_MUTATIONS", "off")
        requested = str(level).strip().lower() != "off" or bool(options.mutation_hooks)
        if requested:
            from .mutate_host import mutation_platform_error

            refusal = mutation_platform_error(sys.platform, requested=True)
            if refusal is not None:
                raise RunError(refusal)
    _validate_timeout(options.timeout_s)
    _startup_probe_seconds()
    started = time.monotonic()
    options._deadline = started + options.timeout_s if options.timeout_s is not None else None
    try:
        with _wall_deadline(options):
            profile = _configured_profile(options)
            options._reasoning_budgets = None
            _run_reasoning_budgets(options, profile)
            options._context_tokens, options._prompt_budget, how, options._context_env = resolve_context(
                {**profile, **options.extra_env})
            options._context_display = how
            # The startup shortcuts answer from the starting files, which a continued run changes first.
            options._send1_wave4 = _startup_optimization_enabled() and options._capsule is None
            with _sigterm_as_interrupt():
                if options._send1_wave4:
                    from .send1_probe_cache import launch_scope
                    from .startup_cache_writes import writer_scope

                    with launch_scope(True, options._stateframe_home_identity), writer_scope(_report_cache_event):
                        return _run(options, started, printer)
                return _run(options, started, printer)
    finally:
        descriptor, options._run_slot_fd = options._run_slot_fd, None
        if descriptor is not None:
            _release_run_slot(descriptor)
        options._deadline = None


def _report_cache_event(kind, **fields):
    print(LOG_PREFIX + json.dumps({"kind": kind, **fields}), file=sys.stderr, flush=True)


def _compare_resume_routes(recorded: object, current: routes.RouteTable | None,
                           cli: list[str], *, old_default: tuple[str, str] | None = None,
                           new_default: tuple[str, str] | None = None,
                           unresolved_auto: bool = False) -> list[dict[str, object]]:
    allowed: set[tuple[str, str]] = set()
    for entry in cli:
        left = entry.partition("=")[0]
        role, _, field = left.rpartition(".")
        if field not in ("endpoint", "model") or not routes.valid_role(role):
            raise resume_module.ResumeRefused(
                f"--route {entry!r} can only change ROLE.endpoint or ROLE.model; remove it to resume")
        allowed.add((role, field))
    if recorded is None:
        if cli:
            role, _, field = cli[0].partition("=")[0].rpartition(".")
            raise resume_module.ResumeRefused(
                f"this run started without per-step models; --route {role}.{field} is set now; remove it to resume")
        if current is None or not current.active:
            return []
        if current.first_change is None:
            raise resume_module.ResumeRefused("this run started without per-step models; remove routes to resume")
        role, field = current.first_change
        env_name = f"STATEFRAME_ROUTE_{role.upper().replace('.', '_')}_{field.upper()}"
        raise resume_module.ResumeRefused(
            f"this run started without per-step models; route {role}.{field} is set now "
            f"({env_name} or a routes file); remove it to resume")
    old_roles = recorded.get("roles", {}) if isinstance(recorded, dict) else {}
    new_roles = current.roles if current is not None else {}
    old_masks = recorded.get("unit_overrides", {}) if isinstance(recorded, dict) else {}
    new_masks = current.unit_overrides() if current is not None else {}
    for role in sorted(set(old_masks) | set(new_masks)):
        before_fields = set(old_masks.get(role, ()))
        after_fields = set(new_masks.get(role, ()))
        for field in sorted(before_fields ^ after_fields):
            raise resume_module.ResumeRefused(
                f"route {role}.{field} changed (unit override: "
                f"run: {field in before_fields}, now: {field in after_fields}); unset it to resume")
    changes: list[dict[str, object]] = []
    for role in sorted(set(old_roles) | set(new_roles)):
        old = old_roles.get(role, {})
        new = new_roles.get(role, {})
        for field in sorted(set(old) | set(new)):
            before, after = old.get(field), new.get(field)
            if before == after:
                continue
            if unresolved_auto and field == "slot" and after == "auto" and type(before) is int:
                continue
            inherited_move = (old_default is not None and new_default is not None and
                              field in ("endpoint", "model") and
                              before == old_default[0 if field == "endpoint" else 1] and
                              after == new_default[0 if field == "endpoint" else 1])
            if (role, field) in allowed or inherited_move:
                changes.append({"role": role, "field": field, "from": before, "to": after})
                continue
            raise resume_module.ResumeRefused(
                f"route {role}.{field} changed (run: {before}, now: {after}); unset it to resume")
    return changes


def _compose_resume_route_changes(spec: dict, changes: list[dict[str, object]]) -> None:
    """Keep moves needed by carried tape, then apply this resume's moves in order."""
    if not changes or spec["resume"].get("restart_live"):
        return
    prior = spec["resume"].get("route_changes", [])
    if prior[-len(changes):] != changes:
        spec["resume"]["route_changes"] = [*prior, *changes]


def _validate_read_capture_resume(environment: Mapping[str, str]) -> None:
    name = "STATEFRAME_WORKING_SET_ALLOCATOR"
    current = os.environ.get(name, "").strip().lower()
    recorded = str(environment.get(name, "off")).strip().lower()
    if current and current != recorded:
        raise resume_module.ResumeRefused(
            f"{name} changed (run: {recorded}, now: {current}); unset it to resume")


def _require_resume_host_authorization(run_dir: Path, granted: bool) -> None:
    """Require a fresh caller grant before assessing a run that recorded host execution."""
    try:
        spec = json.loads((Path(run_dir) / "spec.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return  # assess() reports the established damaged/missing-spec refusal.
    settings = spec.get("tool_settings") if isinstance(spec, dict) else None
    if not isinstance(settings, dict):
        return
    recorded = settings.get("host_authorization") is not None
    if recorded and not granted:
        raise resume_module.ResumeRefused(
            "this run authorizes host execution; repeat with: "
            "stateframe resume RUN --shell unrestricted --shell-sandbox off")
    if granted and not recorded:
        raise resume_module.ResumeRefused("this run did not record host authorization")


def _restore_run_configuration(resume):
    @wraps(resume)
    def restore(run_dir: Path, *, endpoint_url: str | None = None, api_key_env: str | None = None, **kwargs):
        from .config import configuration_lock

        with configuration_lock, ExitStack() as scope:
            from .run_capsule import newest_continuation

            typed = Path(run_dir).resolve()
            # First, so that the server, the key and the settings all belong to the run that is continued.
            run_dir = newest_continuation(typed, kwargs.get("printer", print))
            if run_dir != typed:
                kwargs.get("printer", print)(f"{typed} was already continued; resuming its newest continuation, {run_dir}")
            try:
                spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                spec = {}
            record = spec.get("configuration") if isinstance(spec, dict) else None
            if record is not None:
                from .config.resolver import carrier_scope, changed_files, recorded_environment

                try:
                    environment = recorded_environment(record, _configuration_carriers())
                except ValueError as error:
                    raise resume_module.ResumeRefused(str(error)) from error
                for path in changed_files(record):
                    print(f"configuration file changed: {path}. Using the recorded settings.", file=sys.stderr)
                from .kept_settings import sizes_in_shell

                # A server with other slots needs the sizes of this shell, which the recorded settings hide.
                kwargs["_sizes_today"] = sizes_in_shell()
                scope.enter_context(carrier_scope(environment))

            if (endpoint_url or api_key_env) and isinstance(spec, dict) and spec.get("chat_url") and spec.get("model"):
                kwargs["endpoint"] = Endpoint.from_args(
                    endpoint_url or spec["chat_url"].removesuffix(CHAT_SUFFIX),
                    kwargs.get("model") or spec["model"], api_key_env or spec.get("api_key_env"))
            return resume(run_dir, _recorded_spec=spec, **kwargs)

    return restore


@_restore_run_configuration
def resume_run(run_dir: Path, *, endpoint: Endpoint | None = None, max_turns: int | None = None,
                timeout_s: float | None = None, quiet: bool = False, model: str | None = None,
                keep_checkpoints: bool = False, keep_run_env: bool = False, replay_external: bool = False,
                route_cli: list[str] | None = None, routes_file: Path | None = None,
                _yolo_cli: bool = False, host_authorization: bool = False,
                _execution_boundary: Boundary | None = None,
                _recorded_spec: object = None, _sizes_today: dict[str, str] | None = None,
                printer=print) -> dict[str, object]:
    """Continue an interrupted run in place (see ``stateframe.resume``).

    ``model`` continues under another model NAME the endpoint serves (the same weights listed differently,
    e.g. after moving servers); without it the run's own model name is required.
    """
    recorded_spec = _recorded_spec
    recorded_boundary = (recorded_spec.get("execution_boundary")
                         if isinstance(recorded_spec, dict) else None)
    if (_execution_boundary is not None
            or isinstance(recorded_spec, dict) and "execution_boundary" in recorded_spec):
        from .engine import kernel_execution_boundary

        current_boundary = _execution_boundary or kernel_execution_boundary._DEFAULT_BOUNDARY
        kernel_execution_boundary.check_resume(recorded_boundary, current_boundary)
    if _execution_boundary is not None:
        settings = recorded_spec.get("tool_settings") if isinstance(recorded_spec, dict) else None
        if isinstance(settings, dict) and settings.get("shell") == "read-only":
            raise kernel_execution_boundary.BoundaryRefused("CONTAINER_CONFLICT")
        from .mutate_host import spec_requests_mutations

        if isinstance(recorded_spec, dict) and spec_requests_mutations(recorded_spec):
            raise kernel_execution_boundary.BoundaryRefused("CONTAINER_MUTATIONS")
        if not isinstance(recorded_spec, dict) or recorded_spec.get("parallel_mode", "off") != "off":
            raise kernel_execution_boundary.BoundaryRefused("CONTAINER_UNSUPPORTED:parallel-child")
        if not isinstance(settings, dict) or settings.get("shell_network") != "full":
            raise kernel_execution_boundary.BoundaryRefused("CONTAINER_NETWORK")
        if settings.get("mcp_files") or recorded_spec.get("mcp_tools_digest"):
            raise kernel_execution_boundary.BoundaryRefused("CONTAINER_UNSUPPORTED:mcp")
        if recorded_spec.get("yolo") is True or host_authorization:
            raise kernel_execution_boundary.BoundaryRefused("CONTAINER_CONFLICT")
        if settings.get("shell") not in ("off", "standard", "unrestricted"):
            raise kernel_execution_boundary.BoundaryRefused("CONTAINER_CONFLICT")
        kernel_execution_boundary.activate(_execution_boundary)
    if (isinstance(recorded_spec, dict) and recorded_spec.get("yolo") is True) != _yolo_cli:
        raise resume_module.ResumeRefused(
            "--yolo is required to resume a yolo run, and --yolo only applies to a yolo run")
    _require_resume_host_authorization(run_dir, host_authorization)
    if sys.platform != "linux":
        try:
            saved_spec = json.loads((Path(run_dir) / "spec.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved_spec = {}
        if isinstance(saved_spec, dict):
            from .mutate_host import mutation_platform_error, spec_requests_mutations

            refusal = mutation_platform_error(
                sys.platform, requested=spec_requests_mutations(saved_spec))
            if refusal is not None:
                raise resume_module.ResumeRefused(refusal)
    _validate_timeout(timeout_s)
    started = time.monotonic()
    run_dir = run_dir.resolve()

    def refuse_if_moved_on(seen: dict | None) -> None:
        """Another resume may have finished between reading this run and getting its lock."""
        if run_capsule.newest_continuation(run_dir) != run_dir or run_capsule.read_spec(run_dir) != seen:
            raise resume_module.ResumeRefused("another resume of this run started meanwhile; nothing was changed. "
                                              "Run the same command again to continue from its result")

    def continue_from_capsule(stopped: dict) -> dict[str, object]:
        from . import run_continuation

        if route_cli or routes_file is not None:
            raise resume_module.ResumeRefused("this run started without per-step models; remove routes to resume")
        if "project_instructions" in stopped:
            try:
                project_instructions.verify_unchanged(stopped["project_instructions"])
            except project_instructions.InstructionsError as error:
                raise resume_module.ResumeRefused(str(error)) from error
        capsule = run_capsule.derive(run_dir, stopped, max_turns=max_turns, replay_external=replay_external)
        # Held while the continuation runs, so the stopped run cannot be resumed a second time meanwhile.
        lock = resume_module.hold_run_lock(run_dir)
        try:
            refuse_if_moved_on(stopped)
            return run_continuation.start(capsule, endpoint=endpoint, model=model, timeout_s=timeout_s,
                                          printer=printer, sizes_today=_sizes_today, quiet=quiet, keep_checkpoints=keep_checkpoints,
                                          keep_run_env=keep_run_env)
        finally:
            lock.close()

    from . import run_capsule
    stopped = run_capsule.read_spec(run_dir)
    if stopped is not None and run_capsule.other_release(stopped):
        return continue_from_capsule(stopped)
    state = resume_module.assess(run_dir, max_turns=run_capsule.own_limit(stopped, max_turns), model=model,
                                 replay_external=replay_external)
    spec: dict = state["spec"]  # type: ignore[assignment]
    if isinstance(recorded_spec, dict) and spec.get("configuration") != recorded_spec.get("configuration"):
        raise resume_module.ResumeRefused("the recorded configuration changed during resume")
    configured_timeout = resume_module.configured_run_timeout(spec)
    configured_timing = state.get("configured_timing", {})
    effective_timeout = timeout_s
    if effective_timeout is None:
        # An earlier resume can replace the configured allowance before recording more sends.
        effective_timeout = _resumed_time_allowance(configured_timing)
        if effective_timeout is None:
            effective_timeout = configured_timing.get("time_allowance_seconds", configured_timeout)
    if "powerups" in spec:
        from . import powerups
        try:
            powerups.verify_records(spec["powerups"])
        except powerups.PowerupError as error:
            raise resume_module.ResumeRefused(str(error)) from error
    recorded_environment = spec.get("environment")
    recorded_home = (recorded_environment.get("STATEFRAME_HOME")
                     if isinstance(recorded_environment, dict) else None)
    _validate_stateframe_home_paths(
        run_dir, Path(spec["repo"]),
        recorded_home=recorded_home if isinstance(recorded_home, str) else None,
    )
    from .engine import kernel_checkpoint, kernel_request_auth_identity
    home_for_identity = recorded_home if isinstance(recorded_home, str) else None
    try:
        recorded_identity = kernel_checkpoint.recorded_home_identity(spec)
        if isinstance(recorded_identity, dict):
            current_identity = kernel_request_auth_identity.protected_home_identity(
                home_for_identity)
            if current_identity != recorded_identity:
                raise ValueError("protected home identity changed")
        else:
            current_identity = kernel_request_auth_identity.protected_home_identity(
                home_for_identity, initialize=True)
            spec.setdefault("environment", {})[RUNNER_HOME_IDENTITY_ENV] = json.dumps(
                current_identity, sort_keys=True, separators=(",", ":"))
            _write_hook_spec(run_dir, spec)
            stopped = run_capsule.read_spec(run_dir)  # this resume's own change is not another resume
    except (OSError, ValueError, RuntimeError) as error:
        raise resume_module.ResumeRefused("STATEFRAME_HOME_IDENTITY_CHANGED") from error
    try:
        verify_records(spec.get("skills", []), spec.get("skills_digest", skills_digest([])),
                       spec.get("skills_measurements"))
    except SkillError as error:
        raise resume_module.ResumeRefused(str(error)) from error
    if "project_instructions" in spec:
        try:
            project_instructions.verify_unchanged(spec["project_instructions"])
        except project_instructions.InstructionsError as error:
            raise resume_module.ResumeRefused(str(error)) from error
    # Only after every check above: a run whose recorded inputs changed is refused, whatever its limit.
    raised = state.get("max_turns", spec.get("max_turns")) != spec.get("max_turns")
    if raised and run_capsule.unsupported(spec) is None and run_capsule.saved_step(run_dir, spec):
        # A raised limit changes the first request, so nothing recorded can be replayed; the work can be kept.
        return continue_from_capsule(spec)
    start_context_missing = "hooks" in spec and "start_context" not in spec["hooks"]
    if start_context_missing:
        from .hook_host import rebuild_start_context
        try:
            context = rebuild_start_context(run_dir, spec["hooks"],
                                            run_seed=str(spec["run_identity_seed"]))
        except ValueError as error:
            raise resume_module.ResumeRefused(str(error)) from error
        if context is not None:
            spec["hooks"]["start_context"] = context
            _write_hook_spec(run_dir, spec)
            stopped = run_capsule.read_spec(run_dir)
    if "tool_settings" in spec:
        try:
            settings = ToolSettings.from_dict(spec["tool_settings"])
        except ValueError as error:
            raise resume_module.ResumeRefused(f"recorded tool settings are invalid: {error}") from error
        builtin_names = frozenset(("grep", "list_files", "read", "edit", "str_replace", "insert_before",
            "authored_check", "file_create", "run_tests", "read_check_receipt", "recall", "done",
            "shell", "job_wait", "job_output", "job_stop", "file_delete", "file_move", "git", "web_fetch", "git_commit", "git_branch", "skill_load"))
        builtin_names |= mutation_builtin_names(spec)
        for item in (*settings.tools_files, *settings.mcp_files):
            path = Path(item["path"])
            try:
                unchanged = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == item["digest"]
            except OSError:
                unchanged = False
            if not unchanged:
                raise resume_module.ResumeRefused(f"custom tool definition changed: {path}")
        try:
            custom = load_tool_files([Path(item["path"]) for item in settings.tools_files],
                                     builtin_names=builtin_names, shell_network=settings.shell_network)
            mcp_servers = load_mcp_files([Path(item["path"]) for item in settings.mcp_files],
                                         shell_network=settings.shell_network)
        except CustomToolError as error:
            raise resume_module.ResumeRefused(f"custom tool changed: {error}") from error
        if custom.digest != spec.get("custom_tools_digest"):
            raise resume_module.ResumeRefused("custom tool executable or definition changed")
        if mcp_servers:
            external = [server.name for server in mcp_servers.servers if server.replay == "external"]
            if external and not replay_external:
                raise resume_module.ResumeRefused(
                    "MCP discovery requires --replay-external for servers: " + ", ".join(external))
            discovery_workspace = run_dir / "workspace"
            if not discovery_workspace.exists():
                archived = resume_module._interrupted_archive(run_dir, spec)
                if archived is None:
                    previous = (spec.get("resume") or {}).get("previous_attempt")
                    archived = Path(previous) if isinstance(previous, str) else None
                # Archival can stop before the replacement workspace is created.
                # Reuse the retained workspace, or the snapshot a fresh attempt will copy.
                retained = archived / "workspace" if archived is not None else None
                discovery_workspace = (retained if retained is not None and retained.is_dir()
                                       else run_dir / "parent")
            try:
                mcp = discover_mcp(mcp_servers, discovery_workspace, run_dir,
                                   shell_network=settings.shell_network,
                                   host_authorization=settings.host_authorization is not None,
                                   custom_schemas=custom.schemas(), endpoint=spec.get("chat_url"),
                                   auth_key=(os.environ.get(spec.get("api_key_env"), "")
                                             if isinstance(spec.get("api_key_env"), str) else None),
                                   generation_endpoint=spec.get("chat_url"),
                                   budget_admission=spec.get("mcp_schema_admission"))
            except (CustomToolError, OSError, ValueError) as error:
                raise resume_module.ResumeRefused(f"MCP discovery changed or failed: {error}") from error
            if mcp.digest != spec.get("mcp_tools_digest") or [t.name for t in mcp.tools] != spec.get("mcp_tools") or list(mcp.omitted) != spec.get("mcp_omitted"):
                raise resume_module.ResumeRefused("MCP tool list or schema changed")
        settings = replace(settings, replay_external=replay_external)
    elif replay_external:
        raise resume_module.ResumeRefused("this run has no tool tape; --replay-external cannot apply")
    environment = spec["environment"]
    _validate_read_capture_resume(environment)
    keys = [k for k in str(environment.get("STATEFRAME_TASK_ENV_KEYS", "")).split(",") if k]
    base = spec["chat_url"].removesuffix(CHAT_SUFFIX)
    wanted = model or spec["model"]
    if endpoint is None:
        recorded_key = spec.get("api_key_env")
        if recorded_key and recorded_key not in os.environ:
            raise RunError(f"this run was started with --api-key-env {recorded_key}, and {recorded_key} is not "
                           "set now; set it again, or pass --api-key-env NAME to use another variable")
        endpoint = Endpoint.from_args(base, wanted, recorded_key)
    elif endpoint.model != wanted:
        raise RunError(f"this run used model {spec['model']!r}; resume continues it with the same model "
                       "(pass --model NAME to continue under the name your endpoint serves)")
    swap = state.get("model_swap")
    options = RunOptions(
        repo=Path(spec["repo"]), task=str(spec["public_row"].get("msg", "")), endpoint=endpoint,
        max_turns=int(state["max_turns"]), test_cmd=spec.get("test_cmd"), run_dir=run_dir,
        check_cmd=spec.get("check_cmd"), check_source=spec.get("check_source"),
        runner_kind=str(spec.get("runner_kind") or "auto"),
        protected_test_globs=list(spec.get("protected_test_globs") or ()),
        protect_tests=spec.get("protect_tests", "all"),
        in_place=bool(spec.get("in_place")), profile=str(spec.get("profile") or profiles.DEFAULT),
        parallel_mode=str(spec.get("parallel_mode", "off")),
        python=str((spec.get("capabilities") or {}).get("python") or sys.executable),
        timeout_s=effective_timeout, quiet=quiet, test_env={k: environment[k] for k in keys if k in environment},
         pytest_plugins=environment.get("STATEFRAME_TASK_PYTEST_PLUGINS"),
         keep_checkpoints=keep_checkpoints, keep_run_env=keep_run_env,
         allow_source_tree=bool(spec.get("allow_source_tree", False)))
    options._execution_boundary = _execution_boundary
    options._accepted_execution_boundary = (deepcopy(recorded_boundary)
                                            if isinstance(recorded_boundary, dict) else None)
    options._stateframe_home_identity = current_identity
    options._send1_wave4 = spec.get(_STARTUP_SPEC_KEY) is True
    options._resuming = True
    options._configuration = spec.get("configuration")
    options.route_cli = route_cli or []
    options.routes_file = routes_file
    if "tool_settings" in spec:
        options.tool_settings = settings
    options._deadline = started + effective_timeout if effective_timeout is not None else None
    try:
        with _wall_deadline(options), _sigterm_as_interrupt():
            # A run that had a --timeout prints the time it has left once its attempt is archived.
            if timeout_s is not None or ("seconds_left" not in configured_timing and
                    resume_module.replay_tape.recorded_countdown_window(run_dir / "wire") is None):
                printer(_time_limit_line(options))
            printer(_step_limit_line(options))
            options.endpoint.check_locality()
            _check_engine_python(options)
            options._capabilities = dict(spec.get("capabilities") or {})
            started_env = spec.get("environment") or {}
            sizing_env = {name: started_env[name] for name in (*CONTEXT_ENV_NAMES, *HERO_SIZING_ENV)
                          if name in started_env}
            size = _engine_endpoint_size(sizing_env) if HERO_OUTPUT_ENV in sizing_env else None
            options._context_tokens = int(started_env.get(CONTEXT_TOKENS_ENV) or DEFAULT_CONTEXT_TOKENS)
            options._prompt_budget = (size.prompt_budget if size is not None else
                                      int(started_env.get(PROMPT_BUDGET_ENV)
                                          or derived_prompt_budget(options._context_tokens)))
            options._context_env = sizing_env
            provider_context = spec.get("provider_context")
            operator_sizing = (provider_context.get("operator_sizing")
                               if isinstance(provider_context, dict) else None)
            started_sizing = operator_sizing if isinstance(operator_sizing, dict) else started_env
            for name in CONTEXT_ENV_NAMES:
                now = os.environ.get(name, "").strip()
                if now and now != str(started_sizing.get(name, "")):
                    raise RunError(f"{name}={now} differs from the run's start ({started_sizing.get(name) or 'unset'}); "
                                   "a resumed run keeps the context size it started with. Unset it to resume")
            # Resume keeps the run's recorded test interpreter (older runs: the engine's).
            options._test_python = str(options._capabilities.get("test_python") or options.python)
            current_endpoint = replace(options.endpoint,
                                       timeout_s=min(options.endpoint.timeout_s, _remaining(options)))
            try:
                probe = _provider_model(options, current_endpoint, None)
            except EndpointModelListingError:
                if not isinstance(provider_context, dict):
                    raise
                # The recorded effective window stays authoritative during replay.
                probe = {}
            if probe.get("model_found") is False:
                raise RunError(f"endpoint does not serve model {options.endpoint.model!r}; it lists: "
                               + ", ".join(probe.get("served_models") or [])
                               + ("" if model else " (if it is the same model under another name, "
                                  "pass --model NAME)"))
            check_slot_context(options, printer)
            if provider_context is not None:
                from .engine.kernel_provider_dialect import LLAMA_CPP, origin_of

                capability = options._provider_capabilities.get(origin_of(endpoint.chat_url))
                provider_context = _resume_model_context(
                    provider_context, probe,
                    changed=endpoint.chat_url != spec["chat_url"] or wanted != spec["model"],
                    slot_authority=getattr(capability, "dialect", None) == LLAMA_CPP,
                )
            slot = spec.get("prompt_cache_slot") or {}
            if isinstance(slot.get("slot"), int):
                options._cache_slot, options._cache_slot_selection = slot["slot"], "resumed"
            old_default = (base, str(spec["model"]))
            new_default = (options.endpoint.base_url, options.endpoint.model)
            options._recorded_routes = spec.get("routes")
            options._recorded_route_default = _route_defaults(options)
            options._recorded_route_default.update(endpoint=base, model=str(spec["model"]),
                                                   allow_remote=not _is_loopback(base))
            try:
                current_routes = _resolve_routes(options)
                _compare_resume_routes(spec.get("routes"), current_routes, options.route_cli,
                                       old_default=old_default, new_default=new_default, unresolved_auto=True)
                resume_tokenizer_url = environment.get("LLAMA_CPP_TOKENIZE_URL")
                if not isinstance(resume_tokenizer_url, str):
                    resume_tokenizer_url = os.environ.get("LLAMA_CPP_TOKENIZE_URL", "")
                _probe_routes(options, printer, resume_roles=(spec.get("routes") or {}).get("roles"),
                              tokenizer_url=resume_tokenizer_url)
            except routes.RecordedRouteError as error:
                raise resume_module.ResumeRefused(str(error)) from None
            route_changes = _compare_resume_routes(spec.get("routes"), options._routes, options.route_cli,
                                                   old_default=old_default, new_default=new_default)
            lock = resume_module.hold_run_lock(run_dir)  # noqa: F841 - held until this resume returns
            refuse_if_moved_on(stopped)
            saved = _capture_saved_work(run_dir, state)
            recovery_value = state.get("parallel_recovery")
            if recovery_value is not None:
                if recovery_value.get("schema") == "stateframe-parallel-input-refusal/1":
                    spec["parallel_recovery"] = recovery_value
                else:
                    from .engine.kernel_parallel_records import RecoveryDescriptor
                    from .parallel_host import ParallelHostError, fence_and_reap
                    try:
                        recovery = RecoveryDescriptor.from_json(recovery_value)
                        fence_and_reap(run_dir, recovery)
                    except (ParallelHostError, ValueError, OSError) as error:
                        raise resume_module.ResumeRefused(
                            f"could not fence prior subframes: {error}") from error
                    spec["parallel_recovery"] = recovery.to_json()
            if "tool_settings" in spec:
                _write_json_atomic(run_dir / "tool-settings.json", settings.as_dict(), mode=0o600)
                spec["tool_settings"] = settings.as_dict()
            if "tool_settings" in spec or recovery_value is not None:
                _write_run_spec_atomic(run_dir, spec)
            # A checkpoint holds the engine's loop limit, endpoint and model name as they were; a resume
            # that changes any of them rebuilds the run by replay instead.
            same_limits = (int(state["max_turns"]) == int(spec["max_turns"])
                           and endpoint.chat_url == spec["chat_url"] and not isinstance(swap, dict)
                           and not route_changes)
            checkpoint_off = checkpoint_resume_off(spec)
            hooks_configured = "hooks" in spec
            routes_configured = "routes" in spec or options._routes is not None
            # Widened edit scope lives in engine memory, not in a checkpoint; replay rebuilds it.
            widen_configured = edit_scope_widened(spec)
            # Shell-enabled runs restore too: a checkpoint copies the run directory (workspace, run
            # environment, shell home and baseline), saves the execution session unstarted, and is
            # refused while a job is live; recorded exchanges after it replay through the tool tape.
            checkpoint_eligible = same_limits and not checkpoint_off
            checkpoint_skip_reason = ("hooks_configured" if hooks_configured else
                                      "routes_configured" if routes_configured else
                                      "edit_scope_widen" if widen_configured else None)
            checkpoint_skipped = checkpoint_eligible and checkpoint_skip_reason is not None
            if checkpoint_off:
                spec["environment"]["STATEFRAME_CHECKPOINT"] = "off"
            if int(state["max_turns"]) != int(spec["max_turns"]):
                printer(step_limit_restart_warning(int(spec["max_turns"]), int(state["max_turns"])))
            previous = resume_module.archive_attempt(
                state, ENGINE_DIR, use_checkpoint=checkpoint_eligible and not checkpoint_skipped,
                replay_external=replay_external, timeout_override_s=timeout_s)
            if note := _outside_change_note(previous):
                printer(note)
            spec = _resume_spec(run_dir, endpoint)
            if provider_context is not None:
                spec["provider_context"] = provider_context
            if checkpoint_skipped:
                spec["resume"]["checkpoint"] = {"status": "skipped", "reason": checkpoint_skip_reason}
                events = run_dir / "checkpoints" / "events.jsonl"
                events.parent.mkdir(parents=True, exist_ok=True)
                with events.open("a") as stream:
                    stream.write(json.dumps({"ts": round(time.time(), 3), "event": "checkpoint_skipped",
                                             "reason": checkpoint_skip_reason}) + "\n")
            if options._routes is not None:
                spec["routes"] = options._routes.public()
            _compose_resume_route_changes(spec, route_changes)
            if configured_timeout is None or timeout_s is None:
                _apply_resumed_time_limit(options, spec["resume"], started, timeout_s, printer)
            if effective_timeout is not None and options.timeout_s != effective_timeout:
                signal.setitimer(signal.ITIMER_REAL, _remaining(options))
            _write_run_spec_atomic(run_dir, spec)
            # The cache slot stays the one the run started with: it is part of the request bytes.
            slot = spec.get("prompt_cache_slot") or {}
            if isinstance(slot.get("slot"), int):
                options._cache_slot, options._cache_slot_selection = slot["slot"], "resumed"
            printer(f"resuming run {run_dir} (attempt {spec['resume']['attempt']}; previous attempt "
                    f"stopped with {state['previous_status'] or 'no engine result'}, files kept in {previous})")
            if spec["resume"].get("pending_check", {}).get("status") == "skipped":
                printer("resume: the in-flight request of an earlier resume could not be proven; "
                        "resuming by full replay without that check")
            if isinstance(swap, dict):
                printer(f"MODEL NAME SWAP: this run was recorded with model {', '.join(map(repr, swap['recorded']))}"
                        f" and continues with {swap['served']!r}, the name the endpoint serves. This is only "
                        "correct if it is the SAME model. Replay compares each request with its model field "
                        "set back to the recorded name; nothing else is changed (recorded in spec.json, "
                        "summary.json and any resume-divergence.json)")
            checkpoint = spec["resume"].get("checkpoint")
            if spec["resume"].get("restart_live"):
                printer("restart live: the changed step limit starts at request 1; previous model and tool "
                        "exchanges remain archived")
            elif checkpoint and checkpoint.get("status") != "skipped":
                printer(f"checkpoint: engine state restored as of send {checkpoint['sends']} (step "
                        f"{checkpoint['step']}); {checkpoint['tail']} later recorded exchange(s) are replayed "
                        "and checked byte for byte, then the run continues live")
            else:
                if checkpoint_skipped:
                    if checkpoint_skip_reason == "hooks_configured":
                        printer("checkpoint: not restored because hooks are configured for this run; "
                                "replaying the recorded exchanges instead")
                    elif checkpoint_skip_reason == "edit_scope_widen":
                        printer("checkpoint: not restored because edit scope widening is on for this run; "
                                "replaying the recorded exchanges instead")
                    else:
                        printer("checkpoint: not restored because per-step models are configured for this run; "
                                "replaying the recorded exchanges instead")
                printer(f"replay: {state['tape_count']} recorded model exchanges are answered from the run's "
                        "records, then the run continues live")
            from .shell_host import provision
            provision(options, run_dir, spec)
            work = _fresh_resume_workcopy(run_dir, options.repo)
            if start_context_missing and "start_context" not in spec["hooks"]:
                from . import __version__, hook_host
                try:
                    spec["hooks"]["start_context"] = hook_host.resume_start_hooks(
                        run_dir,
                        spec["hooks"],
                        work.copy,
                        task=options.task,
                        repo=options.repo,
                        shell_network=options.tool_settings.shell_network,
                        run_seed=str(spec["run_identity_seed"]),
                        run_id=str(spec["run_identity_seed"]),
                        version=__version__,
                        printer=printer,
                    )
                    _write_hook_spec(run_dir, spec)
                except hook_host.HookRunRefused as error:
                    raise resume_module.ResumeRefused(f"hook refused run: {error}") from error
                except hook_host.HookContainmentError as error:
                    raise RunError(f"HOOK_CONTAINMENT: {error}") from error
                except (hook_host.HookConfigError, OSError, ValueError) as error:
                    raise resume_module.ResumeRefused(str(error)) from error
            summary = _execute(options, started, printer, run_dir, work, spec, saved=saved)
            refused = (summary.get("checkpoint_refused") or _checkpoint_refusal(run_dir, summary.get("child_exit_code"))
                       if checkpoint and checkpoint.get("status") != "skipped" else None)
            if refused is None:
                return summary
            if options._stopped_by_user:
                # The replay would go on with model calls after the user stopped the run. The next resume
                # finds the refusal in this attempt's files and does the replay then.
                if summary.get("runtime_outcome") == "cancelled":
                    return summary
                raise KeyboardInterrupt
            # Fail open: a checkpoint that cannot be restored faithfully is never continued from. Keep the
            # refused attempt's files and replay the interrupted attempt from the start instead.
            printer(f"checkpoint restore refused ({refused}); falling back to replaying the run")
            _enforce_run_limit(options)  # before the copies below
            state["attempt"] = int(state["attempt"]) + 1
            state["spec"] = spec
            saved = _capture_saved_work(run_dir, state)
            resume_module.archive_attempt(state, ENGINE_DIR, use_checkpoint=False, tape_from=previous,
                                          replay_external=replay_external, timeout_override_s=timeout_s)
            spec = _resume_spec(run_dir, endpoint)
            if options._routes is not None:
                spec["routes"] = options._routes.public()
            _compose_resume_route_changes(spec, route_changes)
            spec["resume"]["checkpoint_refused"] = refused
            _write_run_spec_atomic(run_dir, spec)
            from .shell_host import provision
            provision(options, run_dir, spec)
            work = _fresh_resume_workcopy(run_dir, options.repo)
            return _execute(options, started, printer, run_dir, work, spec, saved=saved)
    finally:
        options._deadline = None


def _replay_complete(run_dir: Path, resume: object) -> bool:
    """Whether this attempt got back through every exchange recorded before it."""
    if not isinstance(resume, dict) or not (tape := resume.get("tape")):
        return False
    try:
        replayed = sum(json.loads(line).get("replayed") is True
                       for line in (run_dir / "sends.jsonl").read_text().splitlines() if line.strip())
    except FileNotFoundError:
        replayed = 0
    except (OSError, ValueError, AttributeError):
        return False
    restored = _verified_checkpoint_prefix(run_dir, resume.get("checkpoint"), len(tape), replayed)
    return restored + replayed >= len(tape)


def _outside_change_note(attempt: Path) -> str | None:
    """Tell the user which changes of another program the resumed run does not contain."""
    terminal = outcomes.terminal_receipt(attempt)
    if not outcomes.stopped_by_workspace_change(terminal):
        return None
    files = [name for name in terminal.get("stop_files") or () if isinstance(name, str)]
    # Directory names are random, so prefer the copy that really holds the named files, then the newest.
    copies = [path for path in attempt.glob("worker/continuation-workspaces/*/repo") if path.is_dir()]
    kept = max(copies, default=None,
               key=lambda path: (sum((path / name).exists() for name in files), path.stat().st_mtime_ns))
    where = f" The working copy as it was at the stop is in {kept}." if kept else ""
    named = f" ({', '.join(files)})" if files else ""
    return ("resume: the run repeats its own recorded steps. Changes that something else made in the working "
            f"copy{named} are not part of it.{where}")


def _capture_saved_work(run_dir: Path, state: dict) -> bool:
    """Refuse a restart that would drop the stopped attempt's work; otherwise only note where it is kept."""
    spec = state["spec"]
    interrupted = resume_module._interrupted_archive(run_dir, spec)
    records = run_dir if interrupted is None or (run_dir / "workspace").is_dir() else interrupted
    archive = interrupted or run_dir / "attempts" / str(state["attempt"])
    try:
        if int(state["max_turns"]) != int(spec["max_turns"]):
            # A raised step limit repeats nothing: the engine starts again from the starting files
            # and cannot take the stopped attempt's changes with it. Refuse rather than lose them.
            changed = saved_work.unreplayed(run_dir, records)
            if changed:
                raise resume_module.ResumeRefused(
                    f"cannot resume with a larger step limit: the stopped attempt changed {len(changed)} "
                    "file(s) and a raised limit restarts from the starting files, which would drop that saved "
                    f"work. Nothing was changed. The saved work stays in {records / 'workspace'}. "
                    + saved_work.how_to_continue(changed, records / "workspace", Path(spec["repo"])))
    except saved_work.SavedWorkError as error:
        raise resume_module.ResumeRefused(str(error)) from error
    # Every other resume repeats the recorded run from the start snapshot, exactly as before:
    # the stopped copy is not read and cannot refuse it.
    return saved_work.record(run_dir, archive)


def _resume_spec(run_dir: Path, endpoint: Endpoint) -> dict:
    spec = json.loads((run_dir / "spec.json").read_text())
    if endpoint.chat_url != spec["chat_url"]:
        spec["chat_url"] = endpoint.chat_url
        spec["environment"]["DS_URL"] = endpoint.chat_url
        _write_run_spec_atomic(run_dir, spec)
    return spec


# The engine child's exit status for "checkpoint restore refused" (agreed with the engine in
# logs/team_build/evictfix_par_notes/LINUXCKPT_requests.md): the diagnostic file can fail to be written.
CHECKPOINT_REFUSED_EXIT = 75


def _checkpoint_refusal(run_dir: Path, child_exit: object = None) -> str | None:
    """Why this attempt refused its checkpoint restore (engine or replay check), or None.

    Refusal paths write ``checkpoint-refused.json`` before anything is sent live, and the engine also exits
    with CHECKPOINT_REFUSED_EXIT, so a refusal whose file could not be written still falls back to replay.
    """
    path = run_dir / "checkpoint-refused.json"
    try:
        present = path.is_file()
    except OSError:
        present = False
    if not present:
        if child_exit == CHECKPOINT_REFUSED_EXIT:
            reason = f"engine refused the checkpoint (exit status {CHECKPOINT_REFUSED_EXIT}; no refusal record)"
            with suppress(OSError):  # a resume that is stopped now has to find it later
                _write_json_atomic(path, {"error": "CheckpointRefused", "reason": reason})
            return reason
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return "checkpoint refusal record unreadable"
    if not isinstance(record, dict):
        return "checkpoint refusal record malformed"
    return f"{record.get('error')}: {record.get('reason') or record.get('detail') or ''}".strip()


def _resolve_project_instructions(options: RunOptions, workspace: Path, environment: dict,
                                  printer=print) -> dict[str, object] | None:
    """Bounded, digest-pinned AGENTS.md / CLAUDE.md for this run (None: no slot, bytes unchanged)."""
    mode = options.instructions
    explicit = None if mode in ("auto", "off") else Path(mode)
    loop = str(options.extra_env.get("STATEFRAME_AGENT_LOOP", environment.get("STATEFRAME_AGENT_LOOP", "full"))).lower()
    lean = str(options.extra_env.get("STATEFRAME_LEAN", environment.get("STATEFRAME_LEAN", "off"))).lower() == "on"
    try:
        record = project_instructions.resolve(
            options.repo, explicit, discover=(mode == "auto"),
            # The working copy applies the sandbox read policy: an excluded file is never shown.
            readable=lambda relative: (workspace / relative).is_file())
    except project_instructions.InstructionsError as error:
        raise RunError(str(error)) from error
    if record is not None and (loop == "plain" or lean):
        if explicit is not None:
            raise RunError("--instructions requires the composed loop")
        if not options.quiet:
            printer(f"project instructions {record['source']} skipped: this loop does not support them")
        return None
    if record is not None and not options.quiet:
        printer(f"project instructions: {record['source']} ({record['shown_bytes']} of {record['bytes']} bytes"
                + (", truncated" if record["truncated"] else "") + ")")
    return record


def _session_end_is_final(summary: dict[str, object]) -> bool:
    # session_end belongs to the logical run's terminal attempt. Incomplete and cancelled attempts
    # may be resumed, and replay must not collide with a second session_end event id.
    terminal = summary.get("engine_terminal") or {}
    result = terminal.get("result") if isinstance(terminal, dict) else None
    return isinstance(result, str) and result in (
        outcomes.SUBMISSION_RESULTS | outcomes.SEAL_FAILURES | {"HOOK_BLOCKED", "CONTINUATION_BLOCKED"})


def _wave4_provider_preflight(options: RunOptions) -> tuple[list[str], list[str]]:
    from concurrent.futures import Future
    from copy import copy

    assert options.endpoint is not None
    preflight_messages: list[str] = []
    preflight_warnings: list[str] = []
    endpoint = replace(options.endpoint, timeout_s=min(options.endpoint.timeout_s, _remaining(options)))
    # Keep late probe results private if local preflight fails or the run is interrupted.
    provider_options = copy(options)
    provider_options._provider_capabilities = {}

    def start_probe(probe, *args):
        result = Future()

        def run_probe():
            try:
                result.set_result(probe(*args))
            except BaseException as error:
                result.set_exception(error)

        # A timeout or interrupt in the caller must not wait for socket retries to finish.
        threading.Thread(target=run_probe, daemon=True).start()
        return result

    from contextvars import copy_context
    from .send1_probe_cache import reads_available

    epoch_probe = None
    if reads_available():
        epoch_probe = start_probe(copy_context().run, _read_provider_epoch, provider_options, endpoint, "default")
    else:
        _read_provider_epoch(provider_options, endpoint, "default")

    def check_model():
        epoch = epoch_probe.result() if epoch_probe is not None else None
        return _primary_model_probe(provider_options, endpoint, epoch)

    def check_context():
        if epoch_probe is not None:
            provider_options._provider_epoch = epoch_probe.result()
        return check_slot_context(provider_options, preflight_messages.append)

    model_probe = start_probe(copy_context().run, check_model)
    context_probe = start_probe(copy_context().run, check_context)
    _check_engine_python(options)
    options._capabilities = _probe_capabilities(options)
    model_facts, model_error = model_probe.result()
    observation = context_probe.result()
    options._provider_epoch = provider_options._provider_epoch
    options._provider_capabilities.update(provider_options._provider_capabilities)
    _select_prompt_cache_slot(options, preflight_messages.append, observation)
    if options._provider_epoch is not None and options._provider_epoch.invalidated:
        options._provider_epoch = None
        model_facts, model_error = _primary_model_probe(options, endpoint)
        preflight_messages.clear()
        observation = check_slot_context(options, preflight_messages.append)
        _select_prompt_cache_slot(options, preflight_messages.append, observation)
    _apply_model_context(options, model_facts, model_error)
    return preflight_messages, preflight_warnings


def _run(options: RunOptions, started: float, printer=print) -> dict[str, object]:
    if options._send1_wave4 is None:
        options._send1_wave4 = _startup_optimization_enabled()
    if options.endpoint is None:
        raise RunError("an endpoint is required")
    options.endpoint.check_locality()
    try:
        if options.test_cmd and options.check_cmd:
            raise ValueError("pass either --test-cmd or --check-cmd, not both")
        if options._capsule is not None:
            # A continued run keeps the check its first attempt settled on.
            options.test_cmd = options.check_cmd or options.test_cmd
        elif options.check_cmd:
            options.test_cmd = options.check_cmd
            options.runner_kind = "generic"
            options.check_source = "command"
        elif options.test_cmd:
            options.check_source = DECLARED_TEST_SOURCE
        elif options.runner_kind == "pytest" or (options.runner_kind == "auto" and options.checks):
            options.runner_kind = "pytest"
            options.check_source = DECLARED_TEST_SOURCE
        else:
            discovered_tests: list[str] = []
            detected, source, has_tests = discover_check(options.repo, pytest_paths=discovered_tests)
            if detected:
                options.test_cmd = detected
                options.runner_kind = "generic"
                options.check_source = source
            elif not has_tests:
                options.runner_kind = "generic"
                options.check_source = "none"
            else:
                options.check_source = DECLARED_TEST_SOURCE
                if not options.checks:
                    options.checks = discovered_tests
                    options._checks_discovered = True
        options.runner_kind, command_argv = parse_command(options.test_cmd, options.runner_kind)
        if options.runner_kind == "generic" and not command_argv and options.check_source != "none":
            raise ValueError("a generic runner requires --test-cmd")
    except ValueError as error:
        raise RunError(str(error)) from error
    options._provider_capabilities.clear()
    options._provider_route_dialects.clear()
    options._provider_context = None
    options._provider_epoch = None
    if options._send1_wave4:
        preflight_messages, preflight_warnings = _wave4_provider_preflight(options)
    else:
        _check_engine_python(options)
        options._capabilities = _probe_capabilities(options)
        endpoint = replace(options.endpoint, timeout_s=min(options.endpoint.timeout_s, _remaining(options)))
        probe, model_error = _primary_model_probe(options, endpoint)
        preflight_messages: list[str] = []
        preflight_warnings: list[str] = []
        check_slot_context(options, preflight_messages.append)
        _select_prompt_cache_slot(options, preflight_messages.append)
        _apply_model_context(options, probe, model_error)
    _probe_routes(options, preflight_messages.append, warnings=preflight_warnings)
    printer(f"{options._capabilities['display']}; {_provider_preflight_summary(options)}")
    for warning in _provider_preflight_warnings(options._provider_capabilities):
        print(warning, file=sys.stderr, flush=True)
    _print_run_banner(options, printer)
    for message in preflight_messages:
        printer(message)
    for warning in preflight_warnings:
        print(warning, file=sys.stderr)
    options._test_python = _select_test_python(options, printer)
    run_dir, work, spec = prepare(options, printer=printer)
    if options.parallel_mode != "off":
        printer(f"subframes: {options.parallel_mode} (maximum concurrent "
                f"{spec['parallel_limits']['max_concurrency']})")
    from .shell_host import provision
    provision(options, run_dir, spec)
    printer(f"run directory: {run_dir}")
    lock = resume_module.hold_run_lock(run_dir)  # noqa: F841 - held until this run returns
    return _execute(options, started, printer, run_dir, work, spec)


def _require_provider_model(endpoint: Endpoint, probe: dict) -> None:
    if probe.get("model_found") is False:
        raise RunError(f"endpoint does not serve model {endpoint.model!r}; it lists: "
                       + ", ".join(probe.get("served_models") or []))


class Terminated(KeyboardInterrupt):
    """SIGTERM: stop like Ctrl-C (engine group stopped, summary written), so the run can be resumed."""


@contextmanager
def _sigterm_as_interrupt():
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    received = []

    def terminated(signum, frame):
        received.append(signum)
        raise Terminated()

    previous = signal.signal(signal.SIGTERM, terminated)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
    if received:
        # The run is stopped and its summary written; now end the process, as a plain `kill` asks.
        # (Chat would otherwise treat it as Ctrl-C on one task and keep running.)
        raise SystemExit(130)


def _verified_checkpoint_prefix(run_dir: Path, checkpoint: object, tape: int, replayed: int) -> int:
    """Only credit a restored prefix after strict replay verified the tail and any pending request."""
    if not isinstance(checkpoint, dict) or not checkpoint.get("dir") or checkpoint.get("status") == "skipped":
        return 0
    prefix = checkpoint.get("sends")
    tail = checkpoint.get("tail")
    if (type(prefix) is not int or prefix <= 0 or type(tail) is not int or tail != replayed
            or prefix + replayed != tape):
        return 0
    pending = checkpoint.get("pending")
    expected = tape
    if pending is not None:
        from .replay_tape import TapeError, pending_records

        if not isinstance(pending, dict):
            return 0
        try:
            records = pending_records(pending)
        except TapeError:
            return 0
        # The child verifies a witness round only after its final in-flight send.
        for record in records:
            expected += 1
            if type(record.get("send")) is not int or record["send"] != expected or "following" in record:
                return 0
    try:
        with (run_dir / "engine.log").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.startswith(LOG_PREFIX):
                    continue
                try:
                    event = json.loads(line[len(LOG_PREFIX):])
                except ValueError:
                    continue
                if (isinstance(event, dict) and event.get("kind") == "checkpoint_verified"
                        and type(event.get("send")) is int and event["send"] == expected
                        and type(event.get("replayed")) is int and event["replayed"] == replayed):
                    return prefix
    except (OSError, UnicodeError):
        pass
    return 0


def _resume_record(run_dir: Path, resume: dict, summary: dict) -> dict[str, object]:
    """What this resume actually did: how much of the recorded run it replayed, and whether faithfully."""
    tape = len(resume.get("tape") or [])
    replayed = summary.get("replayed_sends", 0)
    valid_count = type(replayed) is int and replayed >= 0
    divergence = None
    path = run_dir / "resume-divergence.json"
    if path.is_file():
        try:
            divergence = json.loads(path.read_text())
        except (OSError, ValueError):
            divergence = {"error": "resume-divergence.json unreadable"}
    restored = _verified_checkpoint_prefix(run_dir, resume.get("checkpoint"), tape, replayed) if valid_count else 0
    return {"attempt": resume.get("attempt"), "previous_attempt": resume.get("previous_attempt"),
            "recorded_exchanges": tape, "replayed": replayed if valid_count else 0,
            **({"restored_exchanges": restored} if restored else {}),
            "faithful": valid_count and divergence is None and restored + replayed == tape,
            "went_live_at_recorded_exchange": None if divergence is None else divergence.get("tape_position"),
            "divergence": divergence, "model_swap": resume.get("model_swap")}


def _export_final_diff(work: workcopy.WorkCopy, run_dir: Path,
                       expected_identity: object) -> str | None:
    """Publish final.diff only after scanning its source bytes and formatted representation."""
    from .engine import kernel_checkpoint

    diff_target = run_dir / "final.diff"
    temporary_diff = None
    try:
        kernel_checkpoint.verify_stateframe_home_identity(
            run_dir, expected_identity=expected_identity)
        captured_secret_generation = kernel_checkpoint._SECRET_GENERATION
        diff = workcopy.unified_diff(
            work, scan_bytes=kernel_checkpoint._check_registered_secrets)
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".final-diff-", dir=run_dir,
                                         delete=False) as stream:
            temporary_diff = Path(stream.name)
            stream.write(diff.encode("utf-8", errors="surrogateescape"))
            stream.flush()
            os.fsync(stream.fileno())
        kernel_checkpoint.verify_stateframe_home_identity(
            run_dir, expected_identity=expected_identity)
        kernel_checkpoint.check_registered_secret_file(temporary_diff)
        kernel_checkpoint.verify_stateframe_home_identity(
            run_dir, expected_identity=expected_identity)
        if kernel_checkpoint._SECRET_GENERATION != captured_secret_generation:
            raise kernel_checkpoint.CheckpointError("STATEFRAME_HOME_IDENTITY_CHANGED")
        os.replace(temporary_diff, diff_target)
        _fsync_directory(diff_target.parent)
        temporary_diff = None
    except kernel_checkpoint.CheckpointError as error:
        return kernel_checkpoint._failure_reason(error)
    finally:
        if temporary_diff is not None:
            temporary_diff.unlink(missing_ok=True)
    return None


def _delivery_exit_reason(terminal: dict, child_exit: int | None, error: BaseException | None,
                          max_turns: int | None) -> str:
    result = terminal.get("result")
    stop = terminal.get("stop_reason")
    if not isinstance(stop, str):
        stop = None
    if isinstance(error, RunDeadlineExceeded) or child_exit == 124 or result in {
        "DEADLINE_EXCEEDED", "TIME_LIMIT", "SANDBOX_DEADLINE",
    } or stop in {"sandbox_deadline", "deadline", "DEADLINE_EXCEEDED"}:
        return "deadline"
    if error is not None:
        return "crash"
    if child_exit in {130, -2} or result in {"CANCELLED", "CANCELED"}:
        return "blocked"
    steps = terminal.get("steps")
    reached_turn_cap = type(max_turns) is int and max_turns > 0 and type(steps) is int and steps >= max_turns
    if (result in {"USER_LIMIT_REACHED", "TURN_LIMIT", "STEP_BUDGET_EXHAUSTED"} or stop == "step_budget"
            or (reached_turn_cap and (stop == "response_budget" or result in {
                "RESPONSE_BUDGET_EXHAUSTED", "REQUEST_CAP", "INCOMPLETE", "NOT_COMPLETED", "RUN_INCOMPLETE",
            }))):
        return "turn_limit"
    if (result in outcomes.BUDGET_STOPS | {"REQUEST_CAP", "TOOL_CALL_CAP"}
            or stop in {"response_budget", "tool_call_cap"}):
        return "budget_exhausted"
    if outcomes.sealed_artifact_digest(terminal) or result in {"PASS", "SUBMITTED", "DONE"}:
        return "accepted"
    if result is None or result.startswith("ERR:") or result in outcomes.SEAL_FAILURES | {
        "ENGINE_ERROR", "ERROR", "HARNESS_ERROR", "HOST_ERROR", "HOST_CRASH", "HOST_CRASHED",
        "WORKER_EXCEPTION", "MUTATION_CONTAINMENT", "HARNESS_TRANSPORT",
    }:
        return "crash"
    return "blocked"


def _select_run_exit_candidate(run: Path, work: workcopy.WorkCopy, spec: dict, terminal: dict,
                               exit_reason: str, printer, *, test_runner: best_checkpoint.TestRunner | None,
                               score_captures: bool
                               ) -> tuple[dict[str, bytes | None] | None, str | None, str, str | None]:
    from .best_checkpoint import select_delivery

    seal = outcomes.sealed_artifact_digest(terminal)
    submission = terminal.get("submission")
    if seal is not None:
        seal_id = submission["seal_id"]
        # A sealed submission is the accepted product: index 1 marks it as an edited capture, so the
        # shared rule names it (it is never mistaken for the starter at index 0).
        revision, reason = select_delivery([{"index": 1, "revision": seal, "receipt_id": seal_id,
                                             "edited": True, "green": True}], exit_reason)
        reason = "accepted"
        if revision != seal:
            raise RunError("delivery selection did not identify the submitted artifact")
        return final_candidate(run), revision, reason, seal_id
    if isinstance(submission, dict) and submission.get("stored") is True:
        raise RunError("malformed submission seal; candidate remains partial")

    paths = {path.name: path for path in best_checkpoint.capture_paths(run)}
    if not paths:
        revision, reason = select_delivery([], exit_reason)
        return final_candidate(run), revision, reason, None

    report = None
    if (score_captures and best_checkpoint.enabled(spec.get("best_checkpoint"), sealed=False)
            and not best_checkpoint.plateau_stopped(run)):
        try:
            _, _, report = best_checkpoint.choose(
                run, work.snapshot or work.original, test_runner,
                original_tests=spec.get("original_test_hashes"), protect_tests=spec.get("protect_tests", "all"))
        except Exception as error:  # noqa: BLE001 - scoring is advisory; delivery must still select a tree
            # Any scoring failure falls back to unscored selection below, which never picks the starter
            # once an edit was captured. A crash here used to escape and ship an empty final.diff.
            printer(f"best checkpoint: captures could not be scored ({type(error).__name__})")
    rows = {row["capture"]: row for row in report["candidates"]} if report is not None else {}
    records = []
    protected = spec.get("original_test_hashes") if spec.get("protect_tests", "all") == "all" else None
    for position, (name, path) in enumerate(paths.items()):
        row = rows.get(name, {})
        if row.get("export_error") or str(row.get("skipped", "")).startswith("original tests changed:"):
            continue
        try:
            files = best_checkpoint.export_capture(run, path)
        except (OSError, ValueError):
            continue
        if protected and changed_capture_tests(files, protected):
            continue
        changed = bool(_out_of_task_scope_paths(files, set(), work.baseline))
        # Field names follow best_checkpoint.select_delivery: index orders captures (0 = starter),
        # green marks a host full-public pass, unscorable marks "no executed evidence".
        if str(row.get("skipped", "")).startswith("public check receipt selected"):
            # choose() stops scoring once a retained green is bound; that marker is not a skip of this tree.
            row = {key: value for key, value in row.items() if key != "skipped"}
        records.append({**row, "index": row.get("index", position), "revision": name, "receipt_id": None,
                        "edited": changed, "green": False,
                        # Report rows carry parse/import errors, not a clean flag; select_delivery
                        # defaults clean to true, so a capture that fails to import must say so here.
                        "clean": not (row.get("parse_ok") is False or row.get("parse_error")
                                      or row.get("import_error")),
                        "unscorable": bool(row.get("unscorable")) or row.get("score") == "unscorable"})
    with _workspace_engine_imports():
        from kernel_bridge_evidence import retained_green_receipt

        legacy_pass = None
        for record in reversed(records):
            path = paths[record["revision"]]
            try:
                receipt = retained_green_receipt(path)
                # A mirror was written at exit. Its index does not establish
                # when a return to parent was checked.
                if receipt is None and legacy_pass is None and record["edited"]:
                    proof = best_checkpoint._public_green_delivery(path)
                    if proof is not None:
                        legacy_pass = (record, proof[0])
            except Exception as error:  # noqa: BLE001 - one unreadable receipt must not abort delivery
                printer(f"best checkpoint: skipped an invalid public check receipt ({type(error).__name__})")
                continue
            if receipt is not None:
                record.update(receipt_id=receipt, green=True, skipped=None)
                break
        else:
            if legacy_pass is not None:
                record, receipt = legacy_pass
                record.update(receipt_id=receipt, green=True)
    revision, reason = select_delivery(records, exit_reason)
    selected = next((record for record in records if record["revision"] == revision), None)
    if report is not None:
        if selected is not None and report["chosen"] != selected["index"]:
            report.update(chosen=selected["index"], reason=reason)
        report["delivery"] = reason
        if reason == "last_green" and selected is not None:
            report["receipt_id"] = selected["receipt_id"]
        else:
            report.pop("receipt_id", None)
        report.update(delivered_revision=revision, selection_reason=reason)
        best_checkpoint.write_report(run, report)
        printer(best_checkpoint.summary_line(report))
    if revision is not None and selected is None:
        raise RunError("delivery selection named an unavailable capture")
    if selected is not None:
        if reason == "last_green" and not selected["edited"]:
            return {}, revision, reason, selected["receipt_id"]
        return best_checkpoint.export_capture(run, paths[revision]), revision, reason, selected["receipt_id"]
    return None, revision, reason, None


def _append_delivery_receipt(run: Path, delivery: _ExitDelivery, *, exit_reason: str, **fields: object) -> None:
    """Append host evidence outside the engine journal, which has already been closed."""
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(run / "delivery-events.jsonl", flags, 0o600)
    with os.fdopen(fd, "ab") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise RunError("delivery journal is not a private regular file")
        line = json.dumps({
            "kind": "delivery_receipt", "exit_reason": exit_reason, "revision": delivery.revision,
            "selection_reason": delivery.selection_reason, "receipt_id": delivery.receipt_id,
            "check_receipt_id": delivery.check_receipt_id, **fields,
        }, separators=(",", ":"))
        stream.write((line + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(run)


def _deliver_run_exit(run: Path, work: workcopy.WorkCopy, spec: dict, options: RunOptions, printer, *,
                      child_exit: int | None, error: BaseException | None,
                      test_runner: best_checkpoint.TestRunner | None,
                      settle: Callable[[dict, dict[str, bytes | None] | None, str | None], None]) -> _ExitDelivery:
    """Settle the selected capture and publish one host receipt for the resulting diff."""
    terminal = outcomes.terminal_receipt(run)
    exit_reason = _delivery_exit_reason(terminal, child_exit, error, spec.get("max_turns"))
    revision, selection_reason, check_receipt = None, None, None
    candidate, candidate_error = None, None
    selected_files = None
    try:
        try:
            try:
                candidate, revision, selection_reason, check_receipt = _select_run_exit_candidate(
                    run, work, spec, terminal, exit_reason, printer, test_runner=test_runner,
                    score_captures=not isinstance(error, RunDeadlineExceeded) and child_exit != 124)
            except RunDeadlineExceeded:
                exit_reason = "deadline"
                candidate, revision, selection_reason, check_receipt = _select_run_exit_candidate(
                    run, work, spec, terminal, exit_reason, printer, test_runner=None, score_captures=False)
        except (RunError, OSError, ValueError) as selection_error:
            if isinstance(selection_error, RunDeadlineExceeded):
                raise
            candidate_error = str(selection_error)
        if options.in_place and selection_reason == "last_green" and check_receipt:
            selected_files = _retained_delivery_files(run, revision, check_receipt)
        settle(terminal, candidate, candidate_error)
    except RunDeadlineExceeded:
        exit_reason = "deadline"
        raise
    finally:
        diff_error = None
        diff_bytes = None
        try:
            try:
                diff_error = _export_final_diff(work, run, options._stateframe_home_identity)
            except RunDeadlineExceeded:
                diff_error = _export_final_diff(work, run, options._stateframe_home_identity)
            if diff_error is None and (run / "final.diff").is_file():
                diff_bytes = (run / "final.diff").stat().st_size
        except (OSError, workcopy.WorkCopyError) as export_error:
            diff_error = type(export_error).__name__
            raise
        finally:
            delivery = _ExitDelivery(
                revision=revision, selection_reason=selection_reason, receipt_id=secrets.token_hex(16),
                check_receipt_id=check_receipt, selected_files=selected_files, diff_error=diff_error,
            )
            _append_delivery_receipt(
                run, delivery, exit_reason=exit_reason, diff_bytes=diff_bytes,
                attempt=(spec.get("resume") or {}).get("attempt", 1),
                fact_owner="HOST", producer="runner",
                level=("ERROR" if diff_error or candidate_error or selection_reason == "latest_unscorable_error"
                       else "INFO"),
                **({"export_error": diff_error} if diff_error else {}))
    return delivery


def _settle_task_acceptance(run_dir: Path, spec: dict, work: workcopy.WorkCopy, options: RunOptions,
                            digest: str, check_settings: dict[str, str] | None,
                            execution_boundary: dict[str, object] | None,
                            ) -> tuple[dict[str, object], dict[str, object]]:
    """Host-verify a no-check run's acceptance items against the settled candidate.

    command_ok items run only through run_test_cmd (the sandboxed generic check executor that
    --check-cmd uses); a refused or unavailable sandbox fails the item, it never runs unsandboxed.
    """
    def run_command(command: str) -> dict[str, object]:
        try:
            parse_command(command, "generic")
            result = run_test_cmd(command, work.copy, test_env=options.test_env,
                                  python=_tests_python(options), deadline=options._deadline,
                                  check_settings=check_settings,
                                  test_python=_outer_test_python(options), runner_kind="generic",
                                  capture_output=True, execution_boundary=execution_boundary,
                                  **_check_tool_option(spec))
        except (RunError, ValueError) as error:
            return {"passed": False, "exit_code": None, "detail": f"unverified: {error}"[:300]}
        return {"passed": result.get("passed") is True, "exit_code": result.get("exit_code"),
                "detail": str(result.get("tail") or "")[-300:]}

    changed = sorted(workcopy.changed_files(work))
    after, summary = task_acceptance_host.settle(
        run_dir, spec["public_row"], work.copy, changed, digest=digest,
        current_digest=lambda: candidate_digest(work.copy), run_command=run_command)
    return (after if after is not None else
            {"command": "task acceptance", "exit_code": None, "passed": None,
             "tail": task_acceptance_host.render(summary)}), summary


def _check_summary(check: dict[str, object]) -> dict[str, object]:
    result = {key: check[key] for key in
              ("command", "exit_code", "passed", "candidate_sha256", "execution_boundary") if key in check}
    if "protected_test_tampered" in check:
        result["protected_test_tampered"] = check["protected_test_tampered"]
    if "contested_originals" in check:
        result["contested_originals"] = check["contested_originals"]
    if check.get("execution_stop") is not None:
        result.update({key: check[key] for key in
                       ("execution_stop", "execution_complete", "termination_reason", "outcome") if key in check})
    elif check.get("execution_complete") is False:
        result.update({key: check[key] for key in ("execution_complete", "termination_reason") if key in check})
    result.update({key: check[key] for key in ("not_started", "cut_at_deadline_after_s") if key in check})
    return result


def _start_files_skipped_rows(work: workcopy.WorkCopy) -> list[dict[str, str]]:
    return [{"path": path, "reason": work.skip_reasons.get(path, "excluded")}
            for path in work.skipped[:200]]


def _start_files_skipped_line(work: workcopy.WorkCopy) -> str:
    names = "; ".join(work.skipped[:5])
    extra = "; additional names omitted" if len(work.skipped) > 5 else ""
    return f"start files skipped: {len(work.skipped)} total" + (f"; {names}" if names else "") + extra


def _secret_names_line(work: workcopy.WorkCopy) -> str:
    """Names only: why files that can hold secrets are missing from the working copy."""
    names = [path for path in work.skipped if work.skip_reasons.get(path) == "excluded by file name"]
    if not names:
        return ""
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return ("not copied, because they can hold secrets: " + "; ".join(names[:5]) + more
            + " (a check that needs one of them does not find it)")


def _project_final_outcome(summary: dict[str, object], projection_args: dict[str, object]) -> None:
    summary.update(outcomes.project(summary, **projection_args))
    if summary.get("runtime_outcome") != "provider_transport_failure":
        terminal = summary.get("engine_terminal")
        if isinstance(terminal, dict):
            terminal.pop("provider_transport_failure", None)


def _execute(options: RunOptions, started: float, printer, run_dir: Path, work: workcopy.WorkCopy,
             spec: dict, *, saved: bool = False) -> dict[str, object]:
    _enforce_run_limit(options)
    required_ledger_enabled = _required_test_ledger_enabled()
    required_ledger, initial_ledger_reason = _new_required_test_ledger(required_ledger_enabled)
    required_ledger_reasons = ({"ledger": initial_ledger_reason}
                              if initial_ledger_reason is not None else {})

    def observe_required_run(kind: str, check: dict[str, object]) -> None:
        nonlocal required_ledger
        required_ledger, reason = _observe_required_test_run(
            required_ledger, kind, check, reasons=required_ledger_reasons)
        if required_ledger is None and reason is not None:
            required_ledger_reasons["ledger"] = reason

    def atomic_bytes(path: Path, data: bytes) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{path.name}.",
                                             dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            _fsync_directory(path.parent)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    printer(f"working copy: {work.copy} ({len(work.baseline)} files; original untouched"
            f"{' until the end (--in-place)' if options.in_place else ''})")
    if work.skipped:
        printer(_start_files_skipped_line(work))
        if secret_names := _secret_names_line(work):
            printer(secret_names)
    if options.runner_kind != "generic":
        printer(f"starting file hint: {spec['public_row']['entry']['path']}; "
                f"checks: {', '.join(spec['public_row']['public_check_paths'])}")
    else:
        printer(f"starting file hint: {spec['public_row']['entry']['path'] or 'none (new work)'}; "
                f"check: {options.test_cmd}")
    test_cmd = options.test_cmd or ("python -m pytest -q " + " ".join(
        shlex.quote(p) for p in spec["public_row"]["public_check_paths"])) \
        if options.runner_kind != "generic" else options.test_cmd
    check_settings = _check_settings(spec["environment"])
    execution_boundary = (options._execution_boundary.record()
                         if options._execution_boundary is not None else None)
    row = spec["public_row"]
    protected_test_hashes = spec.get("original_test_hashes")
    if protected_test_hashes is None and options._execution_boundary is not None:
        protected_test_hashes = {path: work.baseline[path] for path in row.get("protected_test_paths", ())
                                 if path in work.baseline}
    visible_command = (options.runner_kind == "pytest" and bool(options.test_cmd)
                       and spec["environment"].get("STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE") == "on")
    review_contested = options.in_place and options.protect_tests == "off" and options.runner_kind == "pytest"
    bound_command = (test_cmd.replace("python ", shlex.quote(_tests_python(options)) + " ", 1)
                     if test_cmd and test_cmd.startswith("python ") else test_cmd)
    before = ({"command": None, "exit_code": None, "passed": None, "tail": "no check available"}
              if test_cmd is None else run_test_cmd(
                  bound_command, work.copy,
                          test_env=options.test_env, python=_tests_python(options),
                          pytest_plugins=options.pytest_plugins, deadline=options._deadline,
                          check_settings=check_settings, test_python=_outer_test_python(options),
                          runner_kind=options.runner_kind,
                          capture_output=options.protect_tests in {"task", "off"},
                          required_test_ledger=(visible_command or review_contested or (
                              required_ledger_enabled and required_ledger is not None and options.runner_kind == "pytest")),
                          protected_test_hashes=protected_test_hashes,
                          execution_boundary=execution_boundary,
                          **_check_tool_option(spec)))
    if visible_command:
        # The declared command may select by directory, marker, -k, or plugin.
        # Preserve the actual baseline identities, including initial failures.
        row = spec["public_row"]
        report = before.get("required_test_report") or {}
        if report.get("complete"):
            cases = sorted(set(row.get("visible_acceptance_cases", ())) | set(report["outcomes"]))
            if cases:
                row["visible_acceptance_cases"] = cases
        else:
            # Fail-fast can end a baseline after its first failure, although
            # pytest collected the whole selection. Pin that inventory separately.
            _, argv = parse_command(options.test_cmd, "pytest")
            if Path(argv[0]).name in {"pytest", "py.test"}:
                row["visible_collection_args"] = list(argv[1:])
            elif argv[1:3] == ("-m", "pytest"):
                row["visible_collection_args"] = list(argv[3:])
            else:
                row["visible_selection_error"] = (before.get("required_test_report_reason")
                                                  or "baseline collection incomplete")
        _write_json_atomic(run_dir / "spec.json", spec)
    observe_required_run("baseline", before)
    printer(f"before: {test_cmd or '(none)'} -> {outcomes.check_label(before)} "
            f"(exit {before['exit_code']})")
    if rewritten := check_writes.rewritten_tests_line(before):
        printer(rewritten)
    before_failed = before["passed"] is False and before.get("execution_complete") is not False
    if options.protect_tests == "task" and before_failed:
        row = spec["public_row"]
        lock_initial_failing_tests(row, before)
        _write_json_atomic(run_dir / "spec.json", spec)
    if options.protect_tests in {"task", "off"} or options.runner_kind == "generic":
        from .test_runners import failing_test_nodes, is_test_file, judging_test_selection
        row = spec["public_row"]
        check_argv = parse_command(test_cmd, options.runner_kind)[1] if test_cmd else ()
        test_paths = tuple(row.get("test_file_paths") or
                           sorted(path for path in work.baseline if is_test_file(path)))
        failed_output = (str(before.get("output") or before.get("tail") or "")
                         if before_failed else "")
        selection = judging_test_selection(test_paths, check_argv, failed_output=failed_output)
        row["test_wrong_failed_nodes"] = failing_test_nodes(test_paths, failed_output)
        for index, arg in enumerate(check_argv):
            if arg in {"-k", "-m"} and index + 1 < len(check_argv):
                row[f"test_wrong_{'keyword' if arg == '-k' else 'mark'}"] = check_argv[index + 1]
        original = work.snapshot or work.original
        row["test_wrong_selectors"] = selection
        row["test_wrong_sources"] = {
            path: (original / path).read_text(encoding="utf-8", errors="replace")
            for path in selection}
        row["test_wrong_hashes"] = {path: work.baseline[path] for path in selection}
        _write_json_atomic(run_dir / "spec.json", spec)
    if "turn_launch" in spec:
        spec["turn_launch"]["baseline"] = {
            "passed": before["passed"], "exit_code": before["exit_code"],
        }
        _write_run_spec_atomic(run_dir, spec)
    cancelled = False
    child_exit = None
    terminal = {}
    task_scope = set(spec["public_row"].get("task_file_scope") or ())
    candidate, written, candidate_error = None, [], None
    dropped_paths: list[str] = []
    check_written: list[str] = []
    artifact_digest, digest, promotion_changes = None, None, None
    candidate_file_digests = None
    delivered_product = None
    authored_tests = {}
    after = {"command": test_cmd, "exit_code": None, "passed": None, "tail": "checks not run"}

    acceptance_active = (spec["environment"].get(task_acceptance_host.acceptance.SWITCH) == "on"
                         and task_acceptance_host.applies(options.check_source, options.runner_kind))
    acceptance_state: dict[str, object] = {}
    environment = spec.get("environment")
    schedule_witness_enabled = spec.get("schedule_witness") == "on" or (
        isinstance(environment, Mapping) and environment.get(SCHEDULE_WITNESS_ENV) == "on")

    def settle(engine_terminal: dict, selected: dict[str, bytes | None] | None,
               selection_error: str | None) -> None:
        nonlocal terminal, candidate, written, candidate_error, dropped_paths, artifact_digest
        nonlocal digest, promotion_changes, candidate_file_digests, authored_tests, after, cancelled
        nonlocal delivered_product, check_written
        terminal, candidate, candidate_error = engine_terminal, selected, selection_error
        cancelled = (cancelled or child_exit in (130, -2)
                     or terminal.get("result") in ("CANCELLED", "CANCELED"))
        declared = set(spec["public_row"]["files"]) | editable_large_files(work, spec["public_row"])
        try:
            if candidate is not None:
                if (outcomes.sealed_artifact_digest(terminal) is None
                        and all(spec["environment"].get(name, "off").strip().lower() == "on"
                                for name in ("STATEFRAME_GREEN_PARTIAL_DONE", "STATEFRAME_DONE_IS_SUBMIT"))):
                    # Unsealed captures include worker setup overlays. Leave unchanged public
                    # fixtures at their original bytes, as the submit gate does for seals.
                    editable_originals = (protected_test_hashes or {}) if options.protect_tests != "all" else {}
                    for path, source in spec["public_row"]["public_tests"].items():
                        if path not in editable_originals and candidate.get(path) == source.encode("utf-8"):
                            del candidate[path]
                artifact_digest = _artifact_digest(candidate)
                # The user's own version of these files stays. The final check below runs on it.
                outside = _dropped_existing_candidate_paths(work, candidate, task_scope or declared)
                by_checks = check_writes.changed_by_checks(run_dir, candidate, work.baseline, candidate.keys())
                new_files = [path for path in by_checks if path not in work.baseline]
                check_written = sorted({
                    *(path for path in outside if path in by_checks or check_writes.coverage_output(path)),
                    *check_writes.ignored_by_git(work.original, new_files)})
                candidate = {path: data for path, data in candidate.items() if path not in check_written}
                for path in check_written:
                    printer(check_writes.left_out_line(path, new=path not in work.baseline))
                for path in by_checks:
                    if path not in check_written and (path in task_scope or not task_scope):
                        printer(check_writes.delivered_line(path))
                out_of_task_scope = (_out_of_task_scope_paths(candidate, task_scope, work.baseline)
                                     if task_scope else set())
                if edit_scope_widened(spec):
                    declared.update(_admitted_candidate_paths(run_dir, spec, work, candidate))
                if review_contested:
                    authored_tests = {path: None if (data := candidate[path]) is None else hashlib.sha256(data).hexdigest()
                                      for path in changed_capture_tests(candidate, protected_test_hashes or {})}
                # Committed mutation edits are authorized by the mutation write grant, not the edit scope.
                candidate, mutation_kept = _keep_committed_mutation_effects(run_dir, candidate)
                changed_tests = (changed_capture_tests(candidate, protected_test_hashes or {})
                                 if options.protect_tests == "all" else [])
                if changed_tests:
                    Journal(run_dir).append("original_tests_refused", paths=changed_tests)
                    raise RunError(f"{ORIGINAL_TESTS_CHANGED}: candidate changed original tests: "
                                   + ", ".join(changed_tests))
                if spec["public_row"].get("scope_source") != "discovery":
                    declared.update(mutation_kept)
                # Preserve detected scope violations even if applying retained files raises.
                dropped_paths = sorted(set(_dropped_existing_candidate_paths(work, candidate, declared))
                                       | set(_dropped_discovery_candidate_paths(
                                           work, spec["public_row"], candidate, declared)))
                if task_scope:
                    out_of_task_scope.update(workcopy.changed_files(work).keys() - task_scope)
                    if mutation_kept:
                        out_of_task_scope.update(_out_of_task_scope_paths(candidate, task_scope, work.baseline))
                    # Outside entries matching the baseline are context and must not overwrite retry work.
                    candidate = {path: data for path, data in candidate.items() if path in task_scope}
                    dropped_paths = sorted(out_of_task_scope.union(dropped_paths))
                written, _, candidate_error = _apply_sealed_candidate(
                    work, candidate, declared, printer, dropped_paths=dropped_paths,
                    discovery_scope=spec["public_row"].get("scope_source") == "discovery")
                if out_of_task_scope:
                    candidate_error = TASK_SCOPE_ERROR
                if refusal := original_test_refusal(work.copy, spec):
                    Journal(run_dir).append("original_tests_refused", detail=refusal)
                    candidate_error = refusal
        except RunDeadlineExceeded:
            raise
        except (RunError, workcopy.WorkCopyError, OSError, ValueError) as error:
            candidate_error = str(error)
        if saved and not _replay_complete(run_dir, spec.get("resume")):
            # Delivery is unchanged: only what this attempt's engine rebuilt is delivered or applied.
            # The note is information only, so a wrong replay count can cost a line, never a file.
            kept = saved_work.kept(run_dir)
            if kept is not None:
                printer("resume: this attempt may have stopped before it repeated the recorded run; the work "
                        f"saved at the earlier stop is kept in {kept} and was not delivered")
        # Read before any host check can write into the tree.
        delivered_product = generated_checks.delivered_revision(
            work.copy, spec.get("environment") or {}, _workspace_engine_imports)
        candidate_file_digests = {} if options.in_place or task_scope else None
        # The initial compileall file list predates files created during the run.
        auto_compile = (options.check_source == "build" and test_cmd is not None
                        and test_cmd.startswith("python -m compileall -q "))
        check_files = candidate_file_digests
        if auto_compile and check_files is None:
            check_files = {}
        digest = (candidate_digest(work.copy, file_digests=check_files)
                  if candidate is not None and not candidate_error else None)
        if digest and candidate_file_digests is not None:
            promotion_changes = _promotion_changes_for_summary(
                work.baseline, candidate_file_digests,
                schedule_witness_enabled=schedule_witness_enabled)
        # A watchdog stop (124) is checked only after an early stop of a stalled engine. The check
        # then ends by the delivery deadline: one that cannot start, or is cut there, is recorded
        # as such and never counts as a pass.
        stopped_early = child_exit == 124 and _stopped_stalled(options)
        check_deadline = _delivery_deadline(options) if stopped_early else options._deadline
        check_started = time.monotonic()
        check_due = (digest and not cancelled and child_exit is not None and test_cmd is not None
                     and (child_exit != 124 or stopped_early)
                     and terminal.get("result") != "TEST_REPORTED_WRONG")
        if check_due and stopped_early and check_deadline is not None and check_deadline <= check_started:
            after = _check_not_started(test_cmd, check_deadline + DELIVERY_RECORD_MARGIN_S - check_started)
        elif check_due:
            try:
                final_command = bound_command
                if auto_compile and check_files is not None and bound_command:
                    raw_argv = shlex.split(bound_command)
                    try:
                        expanded = include_new_python(raw_argv, options.check_source, work.baseline,
                                                      check_files, work.copy, baseline_root=work.snapshot)
                    except ValueError as error:
                        raise RunError(str(error)) from error
                    if expanded != raw_argv:
                        final_command = shlex.join(expanded)
                after = run_test_cmd(final_command, work.copy,
                                     test_env=options.test_env, python=_tests_python(options),
                                     pytest_plugins=options.pytest_plugins, deadline=check_deadline,
                                     check_settings=check_settings, test_python=_outer_test_python(options),
                                     runner_kind=options.runner_kind, capture_output=True,
                                     required_test_ledger=(review_contested or (
                                         required_ledger_enabled and required_ledger is not None
                                         and options.runner_kind == "pytest")),
                                     protected_test_hashes=protected_test_hashes,
                                     original_test_parent=(work.snapshot if options.protect_tests != "all" else None),
                                     execution_boundary=execution_boundary,
                                     **_check_tool_option(spec))
                if stopped_early and after.get("termination_reason") == "user_deadline":
                    after = _check_cut(after, test_cmd, time.monotonic() - check_started, digest)
                observe_required_run("current", after)
                post_check_digests = {} if candidate_file_digests is not None else None
                post_check_digest = candidate_digest(work.copy, file_digests=post_check_digests)
                post_check_outside = (
                    workcopy.changes_from_digests(candidate_file_digests, post_check_digests).keys() - task_scope
                    if task_scope and candidate_file_digests is not None and post_check_digests is not None else set())
                if post_check_outside:
                    dropped_paths = sorted(set(dropped_paths).union(post_check_outside))
                    candidate_error = TASK_SCOPE_ERROR
                if (not candidate_error and post_check_digest == digest
                        and (post_check_digests is None or post_check_digests == candidate_file_digests)):
                    after["candidate_sha256"] = digest
                    if candidate_file_digests is not None:
                        promotion_changes = _promotion_changes_for_summary(
                            work.baseline, candidate_file_digests,
                            schedule_witness_enabled=schedule_witness_enabled)
                elif not candidate_error:
                    candidate_error = CANDIDATE_CHECKS_STALE_ERROR
            except KeyboardInterrupt:
                cancelled = True
            except RunDeadlineExceeded:
                raise
            except RunError as error:
                if not stopped_early or check_deadline is None or time.monotonic() < check_deadline:
                    if isinstance(error, CheckCleanupUnverified):
                        raise _cleanup_refusal(
                            error, run_dir, options.repo,
                            submitted=terminal.get("result") in outcomes.SUBMISSION_RESULTS,
                            undelivered=_undelivered_inputs(terminal)[1]) from error
                    raise
                # Stopped at the delivery deadline without a result (for example its helper was
                # killed after the cleanup grace): the check ran and was cut.
                after = _check_cut(None, test_cmd, time.monotonic() - check_started, digest)
        if (digest and not cancelled and child_exit not in {None, 124} and test_cmd is None
                and acceptance_active and not candidate_error):
            after, acceptance_state["summary"] = _settle_task_acceptance(
                run_dir, spec, work, options, digest, check_settings, execution_boundary)

    refused = None
    delivery = None
    diff_export_error = None
    try:
        _remaining(options)
        try:
            options._normal_plateau_generation = None
            child_exit = drive(run_dir, options, printer)
        except KeyboardInterrupt:
            child_exit, cancelled = 130, True
            options._stopped_by_user = True
        except OSError as error:
            raise RunError(f"could not start engine: {error}") from error
        checkpoint = (spec.get("resume") or {}).get("checkpoint")
        if checkpoint and checkpoint.get("status") != "skipped" and not cancelled:
            refused = _checkpoint_refusal(run_dir, child_exit)
            if refused is not None:
                # No live request was sent. The caller archives this attempt and replays it.
                return {"checkpoint_refused": refused, "child_exit_code": child_exit, "run_dir": str(run_dir)}
    finally:
        if refused is None:
            active_error = sys.exc_info()[1]
            try:
                delivery = _deliver_run_exit(
                    run_dir, work, spec, options, printer, child_exit=child_exit, error=active_error,
                    test_runner=(_checkpoint_test_runner(options, spec, check_settings, execution_boundary)
                                 if test_cmd else None), settle=settle)
                diff_export_error = delivery.diff_error
            except Exception as delivery_error:
                if active_error is not None:
                    printer(f"warning: run delivery failed during unwind ({type(delivery_error).__name__})")
                elif (isinstance(delivery_error, (OSError, workcopy.WorkCopyScanError))
                      and promotion_changes is not None):
                    printer(f"working copy report incomplete: {delivery_error}")
                else:
                    raise
    test_changes = None
    try:
        changed_files = workcopy.changed_files(work)
        if options.protect_tests in {"task", "off"}:
            test_changes = inspect_test_changes(work)
    except (OSError, workcopy.WorkCopyScanError) as error:
        if promotion_changes is None:
            raise
        # The reporting reads are independent of the verified buffers collected by apply.
        changed_files = promotion_changes
        printer(f"working copy report incomplete: {error}")
    if diff_export_error:
        printer(f"final.diff export refused: {diff_export_error}")
    scope_changes = promotion_changes if promotion_changes is not None else changed_files
    if candidate is not None and task_scope and (outside := scope_changes.keys() - task_scope):
        dropped_paths = sorted(outside.union(dropped_paths))
        candidate_error, digest = TASK_SCOPE_ERROR, None
    commits = None
    if (run_dir / "commits.jsonl").is_file():
        from .commit_export import CommitExportError, export_commits
        try:
            commits = export_commits(
                run_dir, startup_home_identity=options._stateframe_home_identity)
        except (CommitExportError, OSError, ValueError, subprocess.TimeoutExpired) as error:
            commits = {"error": str(error)}
    summary = summarize(run_dir, started, options._execution_boundary,
                        options._accepted_execution_boundary)
    if isinstance(summary.get("candidate_error"), str):
        candidate_error = str(summary["candidate_error"])
        printer(candidate_error)
    summary.update(_journal_advisories(
        run_dir, pytest_expectations=spec["environment"].get("STATEFRAME_PYTEST_EXPECTATIONS") == "on"))
    contested = {}
    for note in (*summary.get("contested_originals", ()), *after.get("contested_originals", ())):
        contested[note.rpartition(": modified; pinned version fails ")[0]] = note
    if contested:
        summary["contested_originals"] = [contested[path] for path in sorted(contested)]
    printer(str(summary["cached_share_display"]))
    summary["problems"] = _problems_summary(run_dir, options)
    _print_problems(summary["problems"], printer, str(summary["problems"]["log_level"]))
    if (summary.get("engine_terminal") or {}).get("reason_code") == "CONTEXT_TOO_SMALL":
        printer(str(summary["engine_terminal"]["message"]))
    undelivered, sentence = _undelivered_inputs(summary.get("engine_terminal"))
    if undelivered:
        summary["undelivered_test_inputs"] = undelivered
        printer(sentence)
    if commits is not None:
        summary["commits"] = commits
        if "error" in commits:
            printer(f"commits: export failed: {commits['error']}")
        else:
            printer(f"commits: {commits['count']} in {commits['dir']} "
                    f"(apply a branch with: git am {commits['dir']}/<branch>/*.patch)")
    summary.update({
        "run_dir": str(run_dir),
        "child_exit_code": child_exit,
        "candidate_captured": candidate is not None,
        "candidate_sha256": digest,
        "candidate_artifact_digest": artifact_digest,
        **({"final_diff_error": diff_export_error} if diff_export_error else {}),
        "candidate_error": candidate_error,
        "candidate_paths_dropped": dropped_paths,
        **({"check_written_files": check_written} if check_written else {}),
        "candidate_files_written": written,
        "files_changed": sorted(changed_files),
        "start_files_skipped": _start_files_skipped_rows(work),
        "start_files_skipped_total": len(work.skipped),
        "tests_before": _check_summary(before),
        "tests_after": _check_summary(after),
        **({"engine_stop": dict(options._engine_stop)} if options._engine_stop else {}),
        "runner_kind": spec.get("runner_kind", "pytest"),
        "check_source": task_acceptance_host.SOURCE if acceptance_active else options.check_source,
        **({"acceptance": acceptance_state.get("summary") or {"host_total": 0, "host_passed": 0,
                                                              "attested": 0, "items": []}}
           if acceptance_active else {}),
        **{name: spec["public_row"][name] for name in ("test_lock_note", "check_lock_note")
           if name in spec["public_row"]},
        "protect_tests": spec.get("protect_tests", "all"),
        "endpoint": options.endpoint.public(),
        "provider_capabilities": _provider_preflight_records(options),
        "profile": options.profile,
        "engine_source_hash": spec["engine_source"].get("source_hash"),
        "engine_shipped_hash": spec["engine_source"].get("shipped_hash"),
    })
    if required_ledger_enabled:
        ledger_report = _required_test_ledger_summary(required_ledger, required_ledger_reasons)
        summary["required_test_ledger"] = ledger_report
        state = str(ledger_report["state"])
        if state == "regressed":
            details = []
            for label in ("missing", "failed"):
                identifiers = ledger_report[label]
                if identifiers:
                    shown = ", ".join(str(test_id) for test_id in identifiers[:20])
                    remaining = len(identifiers) - 20
                    if remaining > 0:
                        shown += f", and {remaining} more"
                    details.append(f"{label} ({len(identifiers)}): {shown}")
            printer("required test ledger: regressed; " + "; ".join(details))
        elif state == "unknown":
            printer(f"required test ledger: unknown ({ledger_report['reason']})")
        else:
            printer("required test ledger: ok")
    if test_changes is not None:
        test_paths = {item["path"] for item in test_changes}
        summary["test_files_changed"] = test_changes
        summary["product_files_changed"] = sorted(set(summary["files_changed"]) - test_paths)
        summary["test_weakening_findings"] = [finding for item in test_changes
                                               for finding in item["weakening"]]
    if isinstance(spec.get("continued_from"), dict):
        # The failed checks are reported with the generated checks.
        summary["continued_from"] = {key: value for key, value in spec["continued_from"].items() if key != "failed_checks"}
    if isinstance(spec.get("resume"), dict):
        summary["resume"] = _resume_record(run_dir, spec["resume"], summary)
    atomic_bytes(run_dir / "tests-after.txt", after["tail"].encode("utf-8"))
    projection_args = dict(
        cancelled=cancelled, timed_out=child_exit == 124,
        check_output=str(after.get("output") or after.get("tail") or ""),
        check_repo=work.copy,
        declared_test_command=declared_test_evidence(
            options.test_cmd, options.check_cmd, options.check_source, options.runner_kind))
    _project_final_outcome(summary, projection_args)
    summary["exit_code"] = outcomes.exit_code(summary)
    summary["succeeded"] = succeeded(summary)
    if rewritten := check_writes.rewritten_tests_line(after):
        printer(rewritten)
    elif check_written and summary["check_outcome"] == "fail":
        printer(check_writes.failed_without_line(check_written))
    _refuse_submitted_delivery(summary)
    if summary.get("engine_result") == DELIVERY_REFUSED:
        printer(f"delivery refused: {summary['delivery_refusal']['reason_code']}: "
                f"{summary['delivery_refusal']['detail']}")
        for line in _kept_edit_lines(summary, work):
            printer(line)
    prior_context = None
    prior_context_error = None
    apply_changes = promotion_changes or {}
    if options.in_place and candidate_file_digests is not None:
        try:
            prior_context = _prior_incomplete_context(run_dir, work, spec)
        except workcopy.WorkCopyError as error:
            prior_context_error = str(error)
        if prior_context is not None:
            apply_changes = _promotion_changes_for_summary(
                prior_context.baseline, candidate_file_digests, schedule_witness_enabled=schedule_witness_enabled
            )
            if task_scope and apply_changes.keys() - task_scope:
                prior_context_error = "resumed application would change files outside the task scope"
    if options.in_place and prior_context_error is not None:
        summary["applied_in_place"] = []
        summary["apply_error"] = prior_context_error
        summary["in_place_skipped"] = "resumed candidate saved for review"
        summary["exit_code"] = outcomes.exit_code(summary)
        summary["succeeded"] = False
    elif options.in_place and (changed_files or promotion_changes or apply_changes):
        contested_headers = []
        contested_refusal = None
        if (options.protect_tests == "off" and after.get("contested_originals")
                and summary["check_outcome"] == "fail"):
            from . import contested_apply

            try:
                if (not review_contested or work.snapshot is None or candidate_file_digests is None
                        or not bound_command):
                    raise contested_apply.GuardFailed("G1", "contested originals lack complete pytest evidence")
                if (summary["runtime_outcome"] != "completed" or summary["artifact"] != "saved"
                        or candidate_error or diff_export_error):
                    raise contested_apply.GuardFailed("G4", "candidate delivery did not pass")
                run_check = partial(run_test_cmd, python=_tests_python(options),
                                    pytest_plugins=options.pytest_plugins, deadline=options._deadline,
                                    check_settings=check_settings, test_python=_outer_test_python(options),
                                    required_test_ledger=True, execution_boundary=execution_boundary,
                                    **_check_tool_option(spec))
                headers = contested_apply.review(
                    parent=work.snapshot, candidate=work.copy, original_hashes=protected_test_hashes or {},
                    candidate_hashes=candidate_file_digests,
                    edited={path for path, sha in authored_tests.items() if candidate_file_digests.get(path) == sha},
                    before=before, after=after,
                    checks=tuple((*row["public_check_paths"], *row.get("declared_check_files", ()))),
                    python=_tests_python(options), command=bound_command, test_env=options.test_env,
                    run_check=run_check)
                if candidate_digest(work.copy) != digest:
                    raise contested_apply.GuardFailed("G4", CANDIDATE_CHECKS_STALE_ERROR)
                contested_headers = headers
            except contested_apply.GuardFailed as error:
                contested_refusal = str(error)
            except (RunError, OSError, ValueError, SyntaxError, RecursionError, workcopy.WorkCopyError) as error:
                contested_refusal = f"not applied: additional checks could not be verified (G4): {error}"
        if summary["succeeded"] or contested_headers:
            try:
                merged_in_place: list[str] = []
                if prior_context is not None:
                    summary["applied_in_place"] = _apply_checked_context(
                        prior_context, apply_changes, candidate_file_digests
                    )
                else:
                    summary["applied_in_place"] = workcopy.apply_in_place(
                        work, merged=merged_in_place, changed=promotion_changes,
                        candidate_file_digests=candidate_file_digests,
                        **({"allow_drift_merge": False} if contested_headers else {}))
                if merged_in_place:
                    summary["merged_in_place"] = merged_in_place
            except RunDeadlineExceeded as error:
                raise RunDeadlineExceeded(
                    f"{error}; --in-place may be partially applied; inspect the original and final.diff") from error
            except workcopy.WorkCopyError as error:
                summary["apply_error"] = str(error)
                summary["exit_code"] = 2
                summary["succeeded"] = False
            else:
                try:
                    if prior_context is None or summary["applied_in_place"]:
                        _write_json_atomic(run_dir / "apply-receipt.json", {
                            "applied_files": summary["applied_in_place"],
                        })
                    else:
                        summary["already_applied_in_place"] = True
                        summary["in_place_skipped"] = "checked bytes already applied by an earlier attempt"
                    if contested_headers and summary["applied_in_place"]:
                        summary = {"applied_with_contested_originals": contested_headers, **summary}
                        summary["verification"] = "edited checks verified for contested-original apply"
                        summary["exit_code"] = outcomes.exit_code(summary)
                        summary["succeeded"] = succeeded(summary)
                        notes = "\n".join([*contested_headers, after["tail"]])
                        atomic_bytes(run_dir / "tests-after.txt", notes.encode("utf-8"))
                except OSError as error:
                    raise RunError(
                        f"in-place changes were applied, but the durable receipt could not be published: "
                        f"{error}") from error
        else:
            summary["applied_in_place"] = []
            summary["in_place_skipped"] = contested_refusal or (
                f"candidate not promoted: runtime={summary['runtime_outcome']}, "
                f"checks={summary['check_outcome']}, artifact={summary['artifact']}")
            if contested_refusal:
                atomic_bytes(run_dir / "tests-after.txt", (contested_refusal + "\n" + after["tail"]).encode("utf-8"))
    if "hooks" in spec:
        from . import __version__, hook_host
        containment_error = None
        if (summary.get("runtime_outcome") != "hook_containment"
                and _session_end_is_final(summary)):
            terminal = summary.get("engine_terminal") or {}
            stop_reason = terminal.get("reason_code") or terminal.get("result") or "unknown"
            end_data = {
                "outcome": str(summary.get("runtime_outcome") or "unknown"),
                "stop_reason": str(stop_reason),
                "applied": bool(summary.get("applied_in_place")),
                "changed_paths": list(summary.get("files_changed") or []),
                "run_dir": str(run_dir),
            }
            session_end_skip = _session_end_skip(options, spec["hooks"])
            if session_end_skip is not None:
                summary["session_end_skipped"] = session_end_skip
                printer(f"hooks: session_end skipped: {session_end_skip['left_s']} s left before the "
                        f"delivery deadline, the hooks may take {session_end_skip['needed_s']} s")
            try:
                if session_end_skip is None:
                    hook_host.run_session_end(
                        run_dir,
                        spec["hooks"],
                        work.copy,
                        data=end_data,
                        shell_network=options.tool_settings.shell_network,
                        run_seed=str(spec["run_identity_seed"]),
                        run_id=str(spec["run_identity_seed"]),
                        version=__version__,
                        printer=printer,
                    )
            except (hook_host.HookContainmentError, hook_host.HookConfigError, OSError, ValueError) as error:
                containment_error = str(error)
                printer(f"hooks: containment: {json.dumps(containment_error, ensure_ascii=False)}")
                summary["runtime_outcome"] = "hook_containment"
                summary["hook_containment"] = containment_error
                summary["exit_code"] = 2
                summary["succeeded"] = False
        if summary.get("runtime_outcome") == "hook_containment":
            terminal = summary.get("engine_terminal") or {}
            containment_error = str(summary.get("hook_containment") or terminal.get("error_message")
                                    or terminal.get("reason") or terminal.get("reason_code")
                                    or "hook execution containment failed")
            summary["hook_containment"] = containment_error
        try:
            hook_summary = hook_host.hook_record_summary(run_dir)
        except hook_host.HookRecordsError as error:
            containment_error = containment_error or str(error)
            summary["runtime_outcome"] = "hook_containment"
            summary["hook_containment"] = containment_error
            summary["exit_code"] = 2
            summary["succeeded"] = False
            hook_summary = {"runs": 0, "denied": 0, "vetoes": 0, "errors": 1,
                            "last_error": containment_error}
            printer(f"hooks: records error: {json.dumps(str(error), ensure_ascii=False)}")
        if containment_error and hook_summary["last_error"] != containment_error:
            hook_summary["errors"] = int(hook_summary["errors"]) + 1
            hook_summary["last_error"] = containment_error
        summary["hooks"] = hook_summary
        printer(f"hooks: {hook_summary['runs']} runs, {hook_summary['denied']} denied, "
                f"{hook_summary['vetoes']} vetoes, {hook_summary['errors']} errors")
    if (options.in_place is True and spec.get("in_place") is True
            and spec.get("incomplete_write_policy") == "apply-checked"
            and delivery is not None and candidate_file_digests is not None
            and (apply_changes or prior_context is not None) and prior_context_error is None
            and not summary["succeeded"]
            and not summary.get("applied_in_place")
            and (summary.get("runtime_outcome") in {"budget_stop", "incomplete", "continuation_blocked"}
                 or (summary.get("runtime_outcome") == "stalled"
                     and options._normal_plateau_generation is not None))):
        normal_plateau = (summary.get("runtime_outcome") == "stalled"
                          and _current_normal_plateau(run_dir, options, spec))
        pytest_inventory = options.runner_kind == "pytest" and _pytest_inventory_preserved(
            before, after, spec.get("incomplete_pytest_files", ()),
            reject_contradictory_final=normal_plateau,
        )
        refusal = _incomplete_apply_refusal(
            summary, selection_reason=delivery.selection_reason, check_receipt_id=delivery.check_receipt_id,
            selection_bound=_matches_retained_delivery(delivery, apply_changes, candidate_file_digests),
            declared_check=bool(options.check_cmd), pytest_inventory=pytest_inventory,
            normal_plateau=normal_plateau,
        )
        if not refusal and options.runner_kind == "pytest" and not pytest_inventory:
            refusal = "the final check did not preserve the original pytest selection"
        if (not refusal and options.runner_kind == "pytest"
                and str(environment.get("STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE", "off")).strip().lower() == "on"):
            deadline = (_delivery_deadline(options) if child_exit == 124 and _stopped_stalled(options)
                        else options._deadline)

            def verify_inputs(parent: Path, changes: tuple[str, ...]) -> dict[str, object]:
                return outer_checks.run(
                    test_cmd, work.copy, python=_tests_python(options),
                    deadline=deadline, test_env=options.test_env, test_python=_outer_test_python(options),
                    pytest_plugins=options.pytest_plugins, check_settings=check_settings,
                    execution_boundary=execution_boundary,
                    visible_inputs={
                        "parent": str(parent), "changed_paths": changes,
                        "row": _visible_input_check_row(row, protected_test_hashes or {}),
                    },
                )

            try:
                refusal = _visible_input_apply_refusal(work, candidate_file_digests, verify_inputs)
            except outer_checks.CheckCleanupError as error:
                raise _cleanup_refusal(
                    CheckCleanupUnverified("visible input check containment unverified"),
                    run_dir, options.repo, submitted=False, undelivered=sentence,
                ) from error
            except (OSError, outer_checks.OuterCheckError):
                refusal = "the original visible check inputs could not be verified"
        if refusal:
            summary["in_place_skipped"] = f"incomplete candidate saved for review: {refusal}"
        else:
            try:
                current_files: dict[str, str] = {}
                current_digest = candidate_digest(work.copy, file_digests=current_files)
                if current_digest != digest or current_files != candidate_file_digests:
                    raise workcopy.WorkCopyError(CANDIDATE_CHECKS_STALE_ERROR)
                _remaining(options)
                if normal_plateau and not _current_normal_plateau(run_dir, options, spec):
                    raise workcopy.WorkCopyError("plateau terminal receipt changed before incomplete application")
                if apply_changes:
                    _begin_incomplete_apply(run_dir, digest)
                applied = _apply_checked_context(prior_context or work, apply_changes, candidate_file_digests)
            except RunDeadlineExceeded as error:
                raise RunDeadlineExceeded(
                    f"{error}; inspect the original and final.diff for incomplete application"
                ) from error
            except workcopy.WorkCopyError as error:
                summary["apply_error"] = str(error)
                summary["in_place_skipped"] = "application unconfirmed; inspect the original and final.diff"
                summary["exit_code"] = outcomes.exit_code(summary)
            else:
                summary["applied_in_place"] = applied
                if not applied:
                    summary["already_applied_in_place"] = True
                    summary["in_place_skipped"] = "checked bytes already applied by an earlier attempt"
                else:
                    summary["applied_incomplete"] = True
                    summary.pop("in_place_skipped", None)
                    receipt = {
                        "applied_files": applied,
                        "disposition": "incomplete",
                        "runtime_outcome": summary["runtime_outcome"],
                        "candidate_sha256": digest,
                        "revision": delivery.revision,
                        "delivery_receipt_id": delivery.receipt_id,
                        "check_receipt_id": delivery.check_receipt_id,
                        "run_identity_seed": spec["run_identity_seed"],
                        "attempt": (spec.get("resume") or {}).get("attempt", 1),
                    }
                    try:
                        _write_json_atomic(run_dir / "apply-receipt.json", receipt, mode=0o600)
                        _finish_incomplete_apply(run_dir)
                    except RunDeadlineExceeded as error:
                        raise RunDeadlineExceeded(
                            f"{error}; incomplete bytes were applied; inspect the original and final.diff for details"
                        ) from error
                    except OSError as error:
                        raise RunError(
                            "incomplete changes were applied, but the application record could not be finalized"
                        ) from error
    # Reporting only: added after every outcome, exit code and apply decision is settled.
    if (options.in_place and not summary["succeeded"] and not summary.get("applied_in_place")
            and not summary.get("already_applied_in_place") and not summary.get("apply_error")):
        skipped = summary.get("in_place_skipped")
        if skipped is None or skipped.startswith("candidate not promoted: "):
            why = _unapplied_reason(
                summary, changed=bool(changed_files or promotion_changes or apply_changes),
                applies_unfinished=spec.get("incomplete_write_policy") == "apply-checked")
            summary["applied_in_place"] = []
            summary["in_place_skipped"] = why if skipped is None else f"{skipped}; {why}"
    checks_report = generated_checks.collect(
        run_dir, delivered_product, spec.get("environment") or {}, provider_sends=summary.get("provider_sends") or 0,
        earlier=(spec.get("continued_from") or {}).get("failed_checks"))
    if checks_report is not None:
        summary["generated_checks"] = checks_report
    if spec.get("skills"):
        from . import skill_usage

        skills_report = skill_usage.collect(
            run_dir, spec["skills"], provider_sends=summary.get("provider_sends") or 0)
        if skills_report is not None:
            summary["skills"] = skills_report
    deadline = _end_run_limit(options)
    _write_json_atomic(run_dir / "summary.json", summary, sort_keys="applied_with_contested_originals" not in summary)
    if outcomes.resume_hint_applies(summary):
        # Printed before storage work, so an interrupted cleanup never hides how to continue.
        if summary.get("engine_result") == outcomes.DEADLINE_EXCEEDED:
            limit = " --run-timeout-seconds <seconds>"
        else:
            limit = " --max-turns <more>" if summary["runtime_outcome"] == "budget_stop" else ""
        printer(f"stopped before finishing; continue it with: stateframe resume {run_dir}{limit}")
    removed = _finish_storage_in_time(options, run_dir, printer, deadline)
    if removed["checkpoints"] is not None:
        printer(f"Removed checkpoints ({removed['checkpoints'] / 1e6:,.0f} MB); run finished. "
                "Use --keep-checkpoints to keep them.")
    if removed["env"] is not None:
        printer(f"Removed run env ({removed['env'] / 1e6:,.0f} MB); run finished. "
                "Use --keep-run-env to keep it.")
    return summary
