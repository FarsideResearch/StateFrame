"""Opt-in submission refusal for regressions against the run's base-pass suite."""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from pathlib import Path


MODE_ENV = "STATEFRAME_HONEST_SUBMIT_REGRESSION"
EVENT_KIND = "honest_submit_regression"
MAX_NO_PROGRESS_REFUSALS = 3
MAX_DETAIL_IDS = 10
MAX_RECORDED_IDS = 64


@dataclass(frozen=True)
class SubmissionGateResult:
    accepted: bool
    refusal_code: str = ""
    refusal_detail: str = ""
    regression_ids: tuple[str, ...] = ()
    no_progress_refusals: int = 0


def enabled(runtime: object | None = None) -> bool:
    configured = (getattr(runtime, "stateframe_honest_submit_regression_mode", None)
                  if runtime is not None else None)
    value = (str(configured).strip().lower() if configured is not None
             else str(os.environ.get(MODE_ENV, "off") or "off").strip().lower())
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value == "on"


def assess_submission(runtime: object) -> SubmissionGateResult | None:
    """Return a regression refusal or repeated-refusal acceptance, if any.

    Missing or unavailable baseline evidence cannot establish a regression and
    therefore leaves the existing submission path in charge.
    """
    if not enabled(runtime):
        return None

    from kernel_tool_tape import replay_mode_active
    if replay_mode_active():
        return _replay_submission(runtime)

    owner = getattr(runtime, "owner", None)
    raw_root = getattr(owner, "root", getattr(runtime, "root", None))
    try:
        root = Path(raw_root)
    except (OSError, RuntimeError, TypeError, ValueError):
        _record(runtime, (), outcome="baseline_unavailable", no_progress_refusals=0,
                base_pass_set_size=0, timings={}, error_type="RootUnavailable")
        return None

    suite_started = time.perf_counter()
    base_size = 0
    try:
        from kernel_honest_submit_regression import (
            load_base_pass_set,
            run_existing_suite,
        )

        base = load_base_pass_set(runtime)
        if base is None:
            _record(runtime, (), outcome="baseline_unavailable", no_progress_refusals=0,
                    base_pass_set_size=0, timings={})
            return None
        base_ids = frozenset(_normalized_ids(getattr(base, "test_ids", ())))
        base_size = len(base_ids)
        if not base_ids:
            _record(runtime, (), outcome="clear", no_progress_refusals=0,
                    base_pass_set_size=0, timings={})
            return None
        timeouts = getattr(base, "timeouts", {})
        if not isinstance(timeouts, Mapping):
            timeouts = {}
        test_command = getattr(base, "test_command", ())
        check_options = {"per_file_timeouts": timeouts}
        if (isinstance(test_command, Sequence) and not isinstance(test_command, (str, bytes, bytearray))
                and test_command):
            check_options["test_command"] = tuple(test_command)
        from kernel_original_tests import edited_check_paths, pinned_check_view, record_contested

        row = getattr(owner, "task_row", {})
        if originals := row.get("original_test_hashes"):
            check_options["original_tests"] = originals
        with pinned_check_view(root, row) as view:
            statuses = run_existing_suite(view, **check_options)
            edited = set(edited_check_paths(view))
        if not isinstance(statuses, Mapping):
            raise TypeError("existing suite result must be a mapping")
        if edited:
            failures = {}
            for node, status in statuses.items():
                path = node.partition("::")[0]
                if path in edited and status in {"fail", "error"}:
                    failures[path] = failures.get(path, 0) + 1
            record_contested(runtime, edited, failures)
    except Exception as error:  # baseline collection is advisory when unavailable
        _record(runtime, (), outcome="baseline_unavailable", no_progress_refusals=0,
                base_pass_set_size=base_size,
                timings={"submission_suite_seconds": round(time.perf_counter() - suite_started, 6)},
                error_type=type(error).__name__)
        return None
    timings = {"submission_suite_seconds": round(time.perf_counter() - suite_started, 6)}

    regressions = tuple(sorted(
        test_id for test_id in base_ids
        if (status := _status_for_test(statuses, test_id)) is None
        or not isinstance(status, str)
        or status.strip().lower() not in {"pass", "skip"}
    ))
    if not regressions:
        setattr(runtime, "_honest_submit_regression_final_report", None)
        _record(runtime, (), outcome="clear", no_progress_refusals=0,
                base_pass_set_size=base_size, timings=timings)
        return None

    prior_refusals = _prior_no_progress_refusals(runtime, regressions)
    if prior_refusals >= MAX_NO_PROGRESS_REFUSALS:
        report = _final_report(regressions, prior_refusals)
        setattr(runtime, "_honest_submit_regression_final_report", report)
        _record(runtime, regressions, outcome="accepted_after_no_progress",
                no_progress_refusals=prior_refusals, base_pass_set_size=base_size,
                timings=timings)
        return SubmissionGateResult(
            accepted=True,
            regression_ids=regressions,
            no_progress_refusals=prior_refusals,
        )

    refusals = prior_refusals + 1
    setattr(runtime, "_honest_submit_regression_final_report", None)
    detail = _refusal_detail(regressions)
    _record(runtime, regressions, outcome="refused", no_progress_refusals=refusals,
            base_pass_set_size=base_size, timings=timings, refusal_detail=detail)
    from kernel_reason_log import emit_refusal
    emit_refusal(
        __name__,
        what="submission blocked by a base-passing test regression",
        why=detail,
        dropped=len(regressions),
        cause_key="SUBMIT_REGRESSION",
        journal=False,
    )
    return SubmissionGateResult(
        accepted=False,
        refusal_code="SUBMIT_REGRESSION",
        refusal_detail=detail,
        regression_ids=regressions,
        no_progress_refusals=refusals,
    )


def final_report(runtime: object) -> dict[str, object] | None:
    """Return the accepted regression disclosure, recovering it from the journal."""
    value = getattr(runtime, "_honest_submit_regression_final_report", None)
    if isinstance(value, Mapping):
        return dict(value)
    for row in reversed(_journal_events(runtime)):
        if row.get("kind") != EVENT_KIND or row.get("outcome") != "accepted_after_no_progress":
            continue
        ids = _normalized_ids(row.get("regression_ids", ()))
        count = _nonnegative_int(row.get("regression_count"), len(ids))
        refusals = _nonnegative_int(row.get("no_progress_refusals"), 0)
        return _final_report(ids, refusals, total=count)
    return None


def _normalized_ids(values: object) -> tuple[str, ...]:
    if isinstance(values, Set):
        items = values
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
        items = values
    else:
        return ()
    return tuple(sorted({str(item).strip() for item in items if isinstance(item, str) and item.strip()}))


def _status_for_test(statuses: Mapping[object, object], test_id: str) -> object:
    status = statuses.get(test_id)
    if status is not None:
        return status
    parts = test_id.split("::")
    for end in range(len(parts) - 1, 1, -1):
        ancestor_status = statuses.get("::".join(parts[:end]))
        if isinstance(ancestor_status, str) and ancestor_status.strip().lower() == "skip":
            return ancestor_status
    test_file = parts[0]
    return statuses.get(test_file)


def _signature(ids: Sequence[str]) -> str:
    body = json.dumps(list(ids), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(body).hexdigest()


def _prior_no_progress_refusals(runtime: object, ids: tuple[str, ...]) -> int:
    count = len(ids)
    for row in reversed(_journal_events(runtime)):
        if row.get("kind") != EVENT_KIND:
            continue
        if row.get("outcome") != "refused":
            return 0
        previous_count = _nonnegative_int(row.get("regression_count"), -1)
        if previous_count < 0 or count < previous_count:
            return 0
        return min(MAX_NO_PROGRESS_REFUSALS, _nonnegative_int(
            row.get("no_progress_refusals"), 0))
    previous_count = _nonnegative_int(
        getattr(runtime, "_honest_submit_regression_count", -1), -1)
    prior_count = getattr(runtime, "_honest_submit_regression_no_progress_refusals", 0)
    if previous_count >= 0 and count >= previous_count:
        return min(MAX_NO_PROGRESS_REFUSALS, _nonnegative_int(prior_count, 0))
    return 0


def _record(runtime: object, ids: tuple[str, ...], *, outcome: str,
            no_progress_refusals: int, base_pass_set_size: int,
            timings: Mapping[str, float], error_type: str | None = None,
            refusal_detail: str | None = None) -> None:
    digest = _signature(ids)
    setattr(runtime, "_honest_submit_regression_digest", digest if ids else None)
    setattr(runtime, "_honest_submit_regression_count", len(ids))
    setattr(runtime, "_honest_submit_regression_no_progress_refusals", no_progress_refusals)
    journal = getattr(runtime, "journal", None)
    emit = getattr(journal, "emit", None)
    if not callable(emit):
        return
    refused = outcome == "refused"
    accepted = not refused
    bounded_ids = list(ids[:MAX_RECORDED_IDS])
    fields: dict[str, object] = {
        "producer": __name__,
        "dispatch": False,
        "outcome": outcome,
        "submission_status": "refused" if refused else "accepted",
        "refused": refused,
        "accepted": accepted,
        "regressed_ids": bounded_ids,
        "regression_ids": bounded_ids,
        "regression_count": len(ids),
        "regression_ids_omitted": max(0, len(ids) - MAX_RECORDED_IDS),
        "regression_digest": digest,
        "no_progress_refusals": no_progress_refusals,
        "refusal_count": no_progress_refusals,
        "base_pass_set_size": max(0, base_pass_set_size),
        "timings": dict(timings),
        "request_id": _current_request_id(runtime),
    }
    if refusal_detail is not None:
        fields["refusal_detail"] = refusal_detail
    if error_type:
        fields["error_type"] = error_type[:80]
    try:
        emit(EVENT_KIND, **fields)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        pass


def _journal_events(runtime: object) -> list[Mapping[str, object]]:
    journal = getattr(runtime, "journal", None)
    events = getattr(journal, "events", None)
    if callable(events):
        try:
            rows = events()
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            rows = ()
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray)):
            return [row for row in rows if isinstance(row, Mapping)]
    records = getattr(journal, "records", None)
    if callable(records):
        try:
            rows = list(records(rebuild=False))
        except TypeError:
            try:
                rows = list(records())
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                rows = []
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            rows = []
        return [row for row in rows if isinstance(row, Mapping)]
    return []


def _refusal_detail(ids: tuple[str, ...]) -> str:
    shown = ids[:MAX_DETAIL_IDS]
    extra = len(ids) - len(shown)
    tail = f" (+{extra} more; {len(ids)} total)" if extra else f" ({len(ids)} total)"
    return ("SUBMIT_REGRESSION: baseline-passing tests no longer pass: "
            + ", ".join(shown) + tail + ".")


def _final_report(ids: Sequence[str], refusals: int, *, total: int | None = None) -> dict[str, object]:
    full_count = len(ids) if total is None else max(0, total)
    shown = list(ids[:MAX_RECORDED_IDS])
    return {
        "honest_submit_regression_ids": shown,
        "honest_submit_regression_count": full_count,
        "honest_submit_regression_ids_omitted": max(0, full_count - len(shown)),
        "honest_submit_regression_no_progress_refusals": refusals,
    }


def _current_request_id(runtime: object) -> str | None:
    owner = getattr(runtime, "owner", None)
    value = getattr(runtime, "current_request_id", None)
    if not isinstance(value, str) or not value:
        value = getattr(owner, "current_request_id", None)
    return value if isinstance(value, str) and value else None


def _replay_submission(runtime: object) -> SubmissionGateResult | None:
    request_id = _current_request_id(runtime)
    rows = _journal_events(runtime)
    matches = [row for row in rows if row.get("kind") == EVENT_KIND
               and isinstance(request_id, str) and row.get("request_id") == request_id]
    if not matches:
        path = getattr(getattr(runtime, "journal", None), "path", None)
        if path is not None:
            try:
                from kernel_honest_submit_regression import _journal_candidates
                from kernel_journal_store import open_journal
                from kernel_measurement import resolve_journal_blob_refs

                blob_cache: dict[str, object] = {}
                for journal_path in _journal_candidates(Path(path)):
                    try:
                        with open_journal(journal_path) as stream:
                            for line in stream:
                                if not line.strip():
                                    continue
                                row = json.loads(line)
                                if (not isinstance(row, Mapping) or row.get("kind") != EVENT_KIND
                                        or not isinstance(request_id, str)
                                        or row.get("request_id") != request_id):
                                    continue
                                resolved = resolve_journal_blob_refs(row, journal_path, blob_cache)
                                if isinstance(resolved, Mapping):
                                    matches.append(resolved)
                    except FileNotFoundError:
                        continue
            except (ImportError, OSError, RuntimeError, TypeError, ValueError):
                matches = []
    if not matches:
        detail = ("SUBMIT_REGRESSION: recorded regression decision is unavailable during replay; "
                  "submission is held until the original turn is reconciled.")
        from kernel_reason_log import emit_refusal
        emit_refusal(
            __name__, what="submission decision unavailable during full replay",
            why=detail, dropped=0, cause_key="SUBMIT_REGRESSION", journal=False,
        )
        return SubmissionGateResult(False, "SUBMIT_REGRESSION", detail)

    row = matches[0]
    outcome = row.get("outcome")
    ids = _normalized_ids(row.get("regression_ids", ()))
    total = _nonnegative_int(row.get("regression_count"), len(ids))
    refusals = _nonnegative_int(row.get("no_progress_refusals"), 0)
    if outcome == "refused" or outcome == "accepted_after_no_progress":
        digest = row.get("regression_digest")
        setattr(runtime, "_honest_submit_regression_digest",
                digest if isinstance(digest, str) and digest else _signature(ids) if ids else None)
        setattr(runtime, "_honest_submit_regression_count", total)
        setattr(runtime, "_honest_submit_regression_no_progress_refusals", refusals)
    elif outcome == "clear" or outcome == "baseline_unavailable":
        setattr(runtime, "_honest_submit_regression_digest", None)
        setattr(runtime, "_honest_submit_regression_count", 0)
        setattr(runtime, "_honest_submit_regression_no_progress_refusals", 0)
        setattr(runtime, "_honest_submit_regression_final_report", None)
    if outcome == "refused":
        detail = row.get("refusal_detail")
        if not isinstance(detail, str) or not detail:
            detail = _refusal_detail(ids)
        return SubmissionGateResult(False, "SUBMIT_REGRESSION", detail, ids, refusals)
    if outcome == "accepted_after_no_progress":
        report = _final_report(ids, refusals, total=total)
        setattr(runtime, "_honest_submit_regression_final_report", report)
        return SubmissionGateResult(True, regression_ids=ids, no_progress_refusals=refusals)
    return None


def _nonnegative_int(value: object, default: int) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else default


__all__ = [
    "EVENT_KIND", "MAX_DETAIL_IDS", "MAX_NO_PROGRESS_REFUSALS", "MODE_ENV",
    "SubmissionGateResult", "assess_submission", "enabled", "final_report",
]
