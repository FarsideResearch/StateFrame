"""Bind an application to the checked capture and the same run's original context."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass
from pathlib import Path

from . import best_checkpoint, outcomes, workcopy
from .engine.kernel_plateau_stop import TERMINAL_REASON_CODE
from .storage_gc import _fsync_directory


def candidate_digest(root: Path, *, file_digests: dict[str, str] | None = None) -> str:
    """Bind host checks to the materialized candidate, including unchanged context files."""
    # Tool litter the checks themselves write (.pytest_cache, __pycache__) is not candidate content.
    manifest = {}

    def scan_error(error: OSError) -> None:
        path = error.filename or root
        detail = error.strerror or str(error)
        raise workcopy.WorkCopyScanError(
            f"cannot scan candidate directory {path}: {detail}"
        ) from error

    for directory, dirnames, filenames in os.walk(
        root, followlinks=False, onerror=scan_error
    ):
        here = Path(directory)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not workcopy._ignored(name, True, here.name)
            and not (here / name).is_symlink()
        )
        for name in sorted(filenames):
            path = here / name
            if path.is_symlink() or workcopy._ignored(name, False):
                continue
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            try:
                manifest[rel.as_posix()] = workcopy._hash_file(path)
            except OSError as error:
                raise workcopy.WorkCopyScanError(
                    f"cannot read candidate file {path}: {error}"
                ) from error
    if file_digests is not None:
        file_digests.update(manifest)
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class ExitDelivery:
    revision: str | None
    selection_reason: str | None
    receipt_id: str
    check_receipt_id: str | None
    selected_files: Mapping[str, str | None] | None
    diff_error: str | None


def retained_delivery_files(
    run: Path,
    revision: str | None,
    check_receipt_id: str,
) -> dict[str, str | None] | None:
    """Bind promotion to a regular capture in the current run's private directory."""
    if not revision or re.fullmatch(r"[0-9]{4,16}\.json", revision) is None:
        return None
    path = run / "worker" / "candidates" / revision
    try:
        run_info, capture_info = run.lstat(), path.lstat()
        if (
            path.resolve(strict=True) != path
            or not stat.S_ISREG(capture_info.st_mode)
            or capture_info.st_uid != os.getuid()
            or capture_info.st_nlink != 1
            or run_info.st_uid != os.getuid()
            or run_info.st_mode & 0o022
        ):
            return None
        candidate = best_checkpoint.export_capture(run, path)
        with best_checkpoint.workspace_engine_imports():
            from kernel_bridge_evidence import retained_green_receipt

            receipt = retained_green_receipt(path)
        if receipt is None:
            legacy = best_checkpoint._public_green_delivery(path)
            receipt = legacy[0] if legacy else None
        if receipt != check_receipt_id or workcopy._stamp(
            capture_info
        ) != workcopy._stamp(path.lstat()):
            return None
    except (OSError, ValueError):
        return None
    return {
        name: hashlib.sha256(value).hexdigest() if value is not None else None
        for name, value in candidate.items()
    }


def pytest_inventory_preserved(
    before: Mapping[str, object],
    after: Mapping[str, object],
    required_files: object = (),
    *,
    reject_contradictory_final: bool = False,
) -> bool:
    """A passing check must still exercise failing originals as well as old passes."""
    baseline = before.get("required_test_report")
    current = after.get("required_test_report")
    if not (
        isinstance(baseline, Mapping)
        and isinstance(current, Mapping)
        and baseline.get("complete") is True
        and current.get("complete") is True
    ):
        return False
    initial = baseline.get("outcomes")
    final = current.get("outcomes")
    if (
        not isinstance(initial, Mapping)
        or not isinstance(final, Mapping)
        or not initial
    ):
        return False
    if not isinstance(required_files, (list, tuple)):
        return False
    if reject_contradictory_final and any(
        not isinstance(node, str) or not node or outcome not in ("passed", "skipped")
        for node, outcome in final.items()
    ):
        return False
    passed_paths = {
        node.partition("::")[0]
        for node in initial
        if isinstance(node, str) and final.get(node) == "passed"
    }
    if not passed_paths or any(
        not isinstance(path, str) or Path(path).as_posix() not in passed_paths
        for path in required_files
    ):
        return False
    return all(
        isinstance(node, str)
        and bool(node)
        and prior in ("passed", "failed", "skipped")
        and (
            final.get(node) == "passed"
            or (prior == "skipped" and final.get(node) == "skipped")
        )
        for node, prior in initial.items()
    )


def begin_incomplete_apply(run: Path, digest: str) -> None:
    """Persist intent before mutation, even if the process never returns."""
    try:
        with (run / "apply-pending.json").open("x", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump({"candidate_sha256": digest}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_directory(run)
    except OSError as error:
        raise workcopy.WorkCopyError(
            "cannot record incomplete application intent"
        ) from error


def finish_incomplete_apply(run: Path) -> None:
    """Only a durable final receipt permits a later resume to write."""
    (run / "apply-pending.json").unlink()
    _fsync_directory(run)


def incomplete_apply_refusal(
    summary: Mapping[str, object],
    *,
    selection_reason: str | None,
    check_receipt_id: str | None,
    selection_bound: bool,
    declared_check: bool = False,
    pytest_inventory: bool = False,
    normal_plateau: bool = False,
) -> str | None:
    """Return why a stopped task cannot apply its independently checked capture."""
    terminal = summary.get("engine_terminal")
    status = terminal.get("result") if isinstance(terminal, Mapping) else None
    runtime = summary.get("runtime_outcome")
    child_exit = summary.get("child_exit_code")
    # The watchdog stopped the engine at the run deadline (124), with no result or a time-limit
    # result published: a time-limit stop like the engine's own. The checks below still demand a
    # retained green capture and a passing host check bound to these exact bytes.
    watchdog_deadline_stop = (type(child_exit) is int and child_exit == 124
                              and runtime == "budget_stop"
                              and (status is None or status in outcomes.BUDGET_STOPS))
    # The host vouches only for a current, normal child exit with a matching new
    # terminal receipt. A stalled status or a historical journal event is insufficient.
    plateau_stop = (
        normal_plateau is True
        and runtime == "stalled"
        and status == summary.get("engine_result") == "STALLED"
        and terminal.get("reason_code") == TERMINAL_REASON_CODE
        and type(child_exit) is int and child_exit == 0
        and "engine_stop" not in summary
        and summary.get("runner_kind") == "pytest"
        and pytest_inventory is True
    )
    if not (watchdog_deadline_stop or plateau_stop or (
        isinstance(status, str)
        and type(child_exit) is int
        and child_exit == 0
        and (
            (runtime == "budget_stop" and status in outcomes.BUDGET_STOPS)
            # An action without a settled outcome ended the run. Only the engine's next step is
            # blocked: the checks below still bind the exact bytes to a green capture.
            or (runtime == "continuation_blocked" and status == "CONTINUATION_BLOCKED")
            or (
                runtime == "incomplete"
                and status in {"RUN_INCOMPLETE", "STOPPED_INCOMPLETE"}
            )
        )
    )):
        return "the run did not reach an eligible incomplete stop"
    if (
        summary.get("artifact") != "partial"
        or summary.get("candidate_captured") is not True
        or summary.get("candidate_error")
        or summary.get("candidate_paths_dropped")
        or summary.get("final_diff_error")
    ):
        return "the candidate could not be exported intact"
    if selection_reason != "last_green" or not check_receipt_id or not selection_bound:
        return "the checked edits do not match a retained capture from this run"
    after = summary.get("tests_after")
    digest = summary.get("candidate_sha256")
    if (
        summary.get("check_outcome") != "pass"
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or not isinstance(after, Mapping)
        or after.get("candidate_sha256") != digest
        or after.get("passed") is not True
        or type(after.get("exit_code")) is not int
        or after.get("exit_code") != 0
        or after.get("execution_stop")
        or after.get("protected_test_tampered")
        # Quiet pytest can suppress the text footer even with complete host reports.
        or not (
            summary.get("test_execution_evidence") is True
            or declared_check
            or (summary.get("runner_kind") == "pytest" and pytest_inventory)
        )
    ):
        return "the current candidate lacks a bound passing check"
    ledger = summary.get("required_test_ledger")
    if ledger is None and summary.get("runner_kind") == "pytest":
        return "required test evidence is missing or regressed"
    if ledger is not None and (
        not isinstance(ledger, Mapping)
        or ledger.get("state") not in ("ok", "unknown")
        or ledger.get("missing")
        or ledger.get("failed")
        or (
            summary.get("runner_kind") == "pytest"
            and (
                ledger.get("state") != "ok"
                or ledger.get("missing") != []
                or ledger.get("failed") != []
            )
        )
    ):
        return "required test evidence is missing or regressed"
    test_changes = summary.get("test_files_changed", ())
    if (
        summary.get("contested_originals")
        or summary.get("test_weakening_findings")
        or not isinstance(test_changes, (list, tuple))
        or any(
            not isinstance(row, Mapping) or row.get("change") != "added"
            for row in test_changes
        )
    ):
        return "original test evidence is contested, regressed, or incomplete"
    return None


def unapplied_reason(
    summary: Mapping[str, object], *, changed: bool, applies_unfinished: bool
) -> str:
    """Say why a write-enabled run that did not succeed left the repository as it was."""
    if summary.get("candidate_error"):
        return f"the changed files could not be used: {summary['candidate_error']}"
    if not changed:
        return "nothing to apply: no files were changed"
    if not applies_unfinished:
        return (
            "this run does not apply unfinished work "
            "(--on-incomplete review, or a resume of a run without that permission)"
        )
    runtime = summary.get("runtime_outcome")
    if runtime in ("budget_stop", "incomplete", "continuation_blocked"):
        return "the checked files of this run could not be established"
    if runtime == "stalled":
        return "a stalled run applies unfinished work only after a confirmed no-progress stop"
    return f"a run that ends {runtime} does not apply unfinished work"


def matches_retained_delivery(
    delivery: ExitDelivery,
    changes: Mapping[str, str],
    verified_files: Mapping[str, str],
) -> bool:
    selected = delivery.selected_files
    return selected is not None and all(
        path in selected and selected[path] == verified_files.get(path)
        for path in changes
    )


def visible_input_check_row(row: Mapping[str, object], original_test_paths: Mapping[str, str]) -> dict[str, object]:
    """Send only visible selection and input-role metadata. Read sources from the starter."""
    metadata = ("tier", "runner_kind", "msg", "_bridge_ordinary_brief",
                "public_check_paths", "scoped_edits", "scope_source", "visible_target_path",
                "test_command", "visible_acceptance_cases", "visible_collection_args",
                "visible_selection_error")
    files = row.get("files")
    public_tests = row.get("public_tests")
    test_files = row.get("test_file_paths")
    return {
        **{key: row[key] for key in metadata if key in row},
        "files": dict.fromkeys(files if isinstance(files, Mapping) else ()),
        "public_tests": dict.fromkeys(public_tests if isinstance(public_tests, Mapping) else ()),
        "test_file_paths": sorted(set(test_files if isinstance(test_files, (list, tuple)) else ())
                                  | original_test_paths.keys()),
    }


def visible_input_apply_refusal(
    work: workcopy.WorkCopy,
    verified_files: Mapping[str, str],
    verify: Callable[[Path, tuple[str, ...]], Mapping[str, object]],
) -> str | None:
    """Compare against the task start even when applying over a resumed delivery."""
    changed = tuple(sorted(path for path, digest in work.baseline.items()
                           if verified_files.get(path) != digest))
    if not changed:
        return None
    unavailable = "the original visible check inputs could not be verified"
    if work.snapshot is None:
        return unavailable
    receipt = verify(work.snapshot, changed)
    if receipt.get("execution_stop") or "changed_visible_input" not in receipt:
        return unavailable
    path = receipt["changed_visible_input"]
    if path is None:
        return None
    if not isinstance(path, str) or path not in changed:
        return unavailable
    change = "edited" if path in verified_files else "deleted"
    return f"pinned visible check input {path!r} was {change}"


def prior_incomplete_context(
    run: Path, work: workcopy.WorkCopy, spec: dict
) -> workcopy.WorkCopy | None:
    """Bind resumed promotion to the last applied same-run candidate, if there was one."""
    resume = spec.get("resume")
    if not isinstance(resume, dict):
        return None
    try:
        (run / "apply-pending.json").lstat()
    except FileNotFoundError:
        pass
    except OSError as error:
        raise workcopy.WorkCopyError(
            "could not verify prior application intent"
        ) from error
    else:
        raise workcopy.WorkCopyError(
            "previous application did not finish safely; inspect the original and final.diff"
        )
    path = run / "apply-receipt.json"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.getuid()
            ):
                raise ValueError("unsafe apply receipt")
            receipt = json.load(stream)
    except FileNotFoundError:
        receipt = None
    except (OSError, ValueError) as error:
        raise workcopy.WorkCopyError(
            "previous apply receipt could not be read"
        ) from error
    if not isinstance(receipt, dict) or receipt.get("disposition") != "incomplete":
        # Older completed receipts have no disposition. An archived partial application
        # must still have its own verifiable receipt before the source can be changed again.
        for previous in (run / "attempts").glob("[0-9]*/summary.json"):
            try:
                if previous.resolve(strict=True) != previous:
                    continue
                historical = json.loads(previous.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (
                isinstance(historical, dict)
                and historical.get("applied_incomplete") is True
            ):
                raise workcopy.WorkCopyError(
                    "previous incomplete apply receipt is missing"
                )
        return None
    if info.st_mode & 0o022:
        raise workcopy.WorkCopyError("previous incomplete apply receipt is not private")
    attempt = receipt.get("attempt")
    current_attempt = resume.get("attempt")
    seed = spec.get("run_identity_seed")
    if (
        not isinstance(seed, str)
        or receipt.get("run_identity_seed") != seed
        or type(attempt) is not int
        or type(current_attempt) is not int
        or not 1 <= attempt < current_attempt
    ):
        raise workcopy.WorkCopyError(
            "previous incomplete application belongs to a different run or attempt"
        )
    archive = run / "attempts" / str(attempt)
    archive_workspace = archive / "workspace"
    try:
        for source in (
            path,
            archive_workspace,
            archive / "spec.json",
            archive / "summary.json",
        ):
            if source.resolve(strict=True) != source:
                raise ValueError("linked delivery evidence")
        prior_spec = json.loads((archive / "spec.json").read_text(encoding="utf-8"))
        prior_summary = json.loads(
            (archive / "summary.json").read_text(encoding="utf-8")
        )
        prior_manifest: dict[str, str] = {}
        prior_digest = candidate_digest(archive_workspace, file_digests=prior_manifest)
        journal = run / "delivery-events.jsonl"
        if journal.resolve(strict=True) != journal:
            raise ValueError("linked delivery journal")
        with journal.open(encoding="utf-8") as stream:
            delivered = [
                entry
                for line in stream
                if isinstance(entry := json.loads(line), dict)
                and entry.get("receipt_id") == receipt.get("delivery_receipt_id")
            ]
        expected_delivery = {
            "kind": "delivery_receipt",
            "fact_owner": "HOST",
            "producer": "runner",
            "level": "INFO",
            "attempt": attempt,
            "selection_reason": "last_green",
            "revision": receipt.get("revision"),
            "check_receipt_id": receipt.get("check_receipt_id"),
        }
        applied = receipt.get("applied_files")
        if (
            not isinstance(prior_spec, dict)
            or prior_spec.get("run_identity_seed") != seed
            or prior_spec.get("repo") != spec.get("repo")
            or (prior_spec.get("public_row") or {}).get("msg")
            != (spec.get("public_row") or {}).get("msg")
            or not isinstance(prior_summary, dict)
            or prior_summary.get("applied_incomplete") is not True
            or prior_summary.get("succeeded") is not False
            or prior_summary.get("artifact") != "partial"
            or prior_summary.get("check_outcome") != "pass"
            or not isinstance(applied, list)
            or not applied
            or prior_summary.get("applied_in_place") != applied
            or prior_summary.get("runtime_outcome") != receipt.get("runtime_outcome")
            or prior_summary.get("candidate_sha256") != prior_digest
            or receipt.get("candidate_sha256") != prior_digest
            or (prior_summary.get("tests_after") or {}).get("candidate_sha256")
            != prior_digest
            or not isinstance(receipt.get("delivery_receipt_id"), str)
            or len(delivered) != 1
            or any(
                delivered[0].get(key) != value
                for key, value in expected_delivery.items()
            )
        ):
            raise ValueError("delivery evidence does not match")
    except (OSError, ValueError, AttributeError, workcopy.WorkCopyError) as error:
        raise workcopy.WorkCopyError(
            "previous incomplete application cannot be verified against its saved candidate"
        ) from error
    promotion_context = copy(work)
    promotion_context.baseline = prior_manifest
    return promotion_context


def apply_checked_context(
    work: workcopy.WorkCopy,
    changes: dict[str, str],
    checked_files: Mapping[str, str],
) -> list[str]:
    projected = dict(work.baseline)
    for path in changes:
        if path in checked_files:
            projected[path] = checked_files[path]
        else:
            projected.pop(path, None)
    if projected != checked_files:
        raise workcopy.WorkCopyError(
            "source application would differ from the checked candidate"
        )
    return workcopy.apply_in_place(
        work,
        changed=changes,
        candidate_file_digests=checked_files,
        allow_drift_merge=False,
        require_unchanged_context=True,
    )
