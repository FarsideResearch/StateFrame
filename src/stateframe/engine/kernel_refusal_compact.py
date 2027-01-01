"""Bounded refusal and evidence panels at the actual provider request boundary."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from kernel_check_receipts import (
    check_summary_parts,
    run_files,
    run_receipt_ids,
    run_result,
)
from kernel_evidence_pin import neutralize_pin_body, pin_dedup_enabled
from kernel_request_source_window import MODEL_WINDOW_MARKER, WINDOW_MARKER

logger = logging.getLogger(__name__)

MODE_ENV = "STATEFRAME_REFUSAL_COMPACT"
START = "[STATEFRAME compact refusal]"
END = "[/STATEFRAME compact refusal]"
MAX_BYTES = 1200
EVIDENCE_START = "[EVIDENCEPIN]"
EVIDENCE_END = "[/EVIDENCEPIN]"
EVIDENCE_MAX_BYTES = 5600
_FAILURE_STATUSES = frozenset({
    "BLOCKED", "COUNTEREXAMPLE", "ERROR", "FAIL", "FAILED", "NEEDS_WORK",
    "RED", "REJECTED", "REFUSED", "UNSATISFIED", "VIOLATED",
})
_PASS_STATUSES = frozenset({
    "CERTIFIED", "CURRENT", "GREEN", "GREEN_CURRENT", "OK", "PASS", "PASSED",
    "REUSED", "SATISFIED", "SUCCESS", "VERIFIED",
})
_CHECK_FIELDS = (
    "host_check_receipts", "host_repair_check_receipts", "test_receipts",
    "recent_test_feedback", "probe_receipts", "receipts",
)
_CANONICAL_CHECK_SOURCE = "_check_output_receipts"
_BOUNDED_EXCERPT = " [... bounded excerpt]"


def enabled() -> bool:
    return mode() == "on"


def mode() -> str:
    value = os.environ.get(MODE_ENV, "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def _text(value: object, limit: int = 240) -> str:
    return " ".join(str(value or "").split())[:limit]


def _as_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            result = to_dict()
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return None
        return result if isinstance(result, Mapping) else None
    return None


def _rows(value: object) -> tuple[object, ...]:
    if isinstance(value, Mapping):
        if any(key in value for key in (
                "status", "result", "result_class", "kind", "action", "observation",
                "reason", "exact_clause", "clause_text")):
            return (value,)
        return tuple(value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(value)
    return ()


def _json(value: object, limit: int = 420) -> str:
    try:
        rendered = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        rendered = str(value)
    return _clip(rendered, limit)


def _clip(value: object, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:max(0, limit - 24)] + _BOUNDED_EXCERPT


def _number(value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def _revision(value: object) -> str:
    row = _as_mapping(value)
    if row is not None:
        for key in (
                "revision", "product_revision", "current_revision", "binding_revision", "artifact",
                "artifact_revision", "source_revision", "snapshot_digest"):
            item = row.get(key)
            if item not in (None, ""):
                return str(item)
        for key in ("binding", "after_binding", "current_binding", "revision_binding_state"):
            nested = _revision(row.get(key))
            if nested != "UNKNOWN":
                return nested
    return "UNKNOWN"


def _current_revision(runtime: object, frame: Mapping[str, object]) -> str:
    # The outgoing pin makes a wire claim. Receipt preparation and the input
    # frame can still describe an earlier product after an applied edit.
    from kernel_check_receipts import _current_revision as receipt_revision
    from kernel_check_receipts import current_wire_revision

    try:
        if hasattr(runtime, "binding"):
            return current_wire_revision(runtime)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return "UNKNOWN"

    # Older render-only callers may provide an explicit product-bound frame.
    frame_product = {
        key: frame[key]
        for key in ("product_revision", "current_product_revision", "binding_revision")
        if frame.get(key) not in (None, "")
    }
    for source in (frame.get("product_binding"), frame_product):
        revision = _revision(source)
        if revision != "UNKNOWN":
            return revision
    try:
        current = receipt_revision(runtime)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        current = "UNKNOWN"
    if current != "UNKNOWN":
        return current
    for source in (
            frame.get("product_binding"), frame.get("binding"), frame,
            getattr(runtime, "prepared_binding", None), getattr(runtime, "binding", None)):
        if callable(source):
            try:
                source = source()
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                source = None
        revision = _revision(source)
        if revision != "UNKNOWN":
            return revision
    return "UNKNOWN"


def _status(value: object) -> str:
    row = _as_mapping(value)
    if row is not None:
        for key in ("status", "result_class", "result", "verdict", "outcome", "state"):
            if row.get(key) not in (None, ""):
                return _status(row[key])
        return "UNKNOWN"
    text = str(value or "").strip().upper().replace("-", "_")
    if text in _FAILURE_STATUSES:
        return text
    if text in _PASS_STATUSES:
        return text
    return text or "UNKNOWN"


def _event_status(row: Mapping[str, object]) -> str:
    """Use the same public result markers as ctx_audit for journal events."""
    action = _as_mapping(row.get("action"))
    candidates = (
        row.get("status"), row.get("result_class"), row.get("result"),
        row.get("verdict"), row.get("outcome"),
        row.get("check_status"), row.get("observation_certificate"),
        action.get("result_kind") if action is not None else None,
        action.get("status") if action is not None else None,
        action.get("result") if action is not None else None,
        action.get("outcome") if action is not None else None,
        action.get("check_status") if action is not None else None,
        row.get("kind"),
    )
    for candidate in candidates:
        status = _receipt_status(candidate)
        if status in _FAILURE_STATUSES or status in _PASS_STATUSES:
            return status
    exit_code = row.get("exit_code", row.get("returncode"))
    if type(exit_code) is int:
        return "PASS" if exit_code == 0 else "FAIL"
    combined = " ".join(str(value or "") for value in candidates).upper()
    for marker in (*_FAILURE_STATUSES, *_PASS_STATUSES):
        if marker in combined.replace("-", "_"):
            return marker
    return _status(row)


def _binding_fields(row: Mapping[str, object]) -> dict[str, object]:
    """Extract explicit action identity without guessing from prose."""
    action = _as_mapping(row.get("action"))
    arguments = _as_mapping(_action_arguments(row))
    nested = (action, arguments)

    def first(keys: Sequence[str]) -> str:
        for source in (row, *nested):
            if source is None:
                continue
            for key in keys:
                value = source.get(key)
                if value not in (None, "") and not isinstance(value, Mapping):
                    return str(value)
        return ""

    return {
        "path": first(("path", "target_path", "file")),
        "operation": first(("operation", "action_kind", "tool", "verb")),
        "failed_condition": first(("failed_condition", "failure_condition", "condition")),
        "revision": _revision(row),
        "receipt_id": first(("receipt_id", "check_receipt_id", "action_receipt_id", "full_output_handle")),
        "producer_kind": first(("kind", "event_kind", "producer")),
    }


def _canonical_check_rows(frame: Mapping[str, object]) -> list[dict[str, object]]:
    """Read the existing progress/truth projection, never raw step history."""
    try:
        from kernel_progress_ledger import project_progress
        envelope = frame.get("progress_inputs", frame)
        view = project_progress(envelope)
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return []
    result: list[dict[str, object]] = []
    for item in getattr(view, "verifications", ()):
        row = item.mapping() if callable(getattr(item, "mapping", None)) else {}
        state = str(row.get("state", "UNKNOWN"))
        if state == "NO_CHECK_RECORDED":
            continue
        outcome = str(row.get("outcome", "UNKNOWN"))
        status = {
            "CHECK_PASS": "PASS",
            "CHECK_FAIL": "FAIL",
            "CHECK_NOT_REACHED": "UNEXECUTED",
            "STALE": "STALE",
            "BINDING_UNKNOWN": "UNKNOWN",
        }.get(state, outcome or "UNKNOWN")
        result.append({
            "status": status,
            "text": (
                f"state={state}; outcome={outcome}; "
                f"phase={row.get('failure_phase', 'UNKNOWN')}"
            ),
            "revision": row.get("execution_revision") or "UNKNOWN",
            "ordinal": row.get("sequence", -1),
            "source": "progress_ledger",
            "path": row.get("path", ""),
            "operation": row.get("operation", ""),
            "failed_condition": row.get("failed_condition", ""),
            "receipt_id": row.get("execution_identity", ""),
            "producer_kind": row.get("provenance", "HOST_EXECUTION"),
        })
    return result


def _receipt_status(value: object) -> str:
    """Normalize a runner receipt without serializing opaque mappings."""
    row = _as_mapping(value)
    if row is None:
        return _status(value)
    try:
        from kernel_host_done_facts import _status as receipt_status
        normalized = receipt_status(row)
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        normalized = "UNKNOWN"
    return normalized if normalized != "UNKNOWN" else _status(row)


def _public_check_text(text: str) -> str:
    """Model-visible check text: stored receipt summaries are the lossless private copy, so
    durations and object addresses are normalized here (DETFIX4b). Workspace aliasing needs the
    journal and is already applied where receipts are projected."""
    from kernel_wire_identity import public_wire_text
    return public_wire_text(text, None)


def _check_text(row: Mapping[str, object]) -> str:
    action = _as_mapping(row.get("action"))
    if action is not None:
        observation = action.get("observation")
        if isinstance(observation, str) and observation.strip():
            return observation
    for key in ("summary", "text", "feedback", "observation", "output", "message", "detail", "reason"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    for key in ("counterexample", "observed", "expected", "observed_values"):
        if row.get(key) not in (None, "", {}, []):
            return _json({key: row[key]}, 1800)
    return _status(row)


def _check_rows(
        runtime: object, frame: Mapping[str, object], *,
        include_framefit_journal: bool = False,
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = _canonical_check_rows(frame)
    sources: list[tuple[str, object]] = []
    for key in _CHECK_FIELDS:
        sources.append((key, frame.get(key)))
        sources.append((key, getattr(runtime, key, None)))
    sources.append((_CANONICAL_CHECK_SOURCE, getattr(runtime, _CANONICAL_CHECK_SOURCE, None)))
    contract = _as_mapping(frame.get("completion_contract"))
    if contract is not None:
        sources.append(("current_public_checks", contract.get("current_public_checks")))
    journal = getattr(runtime, "journal", None)
    records = getattr(journal, "records", None)
    if callable(records):
        try:
            sources.append(("journal", records()))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            pass
    step_ledger = getattr(runtime, "step_ledger", None)
    step_records = getattr(step_ledger, "records", None)
    if isinstance(step_records, Sequence) and not isinstance(step_records, (str, bytes, bytearray)):
        sources.append(("step_ledger", step_records))
    if include_framefit_journal:
        action_context = getattr(runtime, "_framefit_action_context", None)
        try:
            from kernel_stateframe_frame_continuity import journal_check_receipts
            pinned_rows = journal_check_receipts(action_context)
        except (ImportError, AttributeError, TypeError, ValueError):
            pinned_rows = ()
        if pinned_rows:
            sources.append(("framefit5_pinned_journal", pinned_rows))
    for source, values in sources:
        for index, raw in enumerate(_rows(values)):
            row = _as_mapping(raw)
            if row is None:
                continue
            action = _as_mapping(row.get("action"))
            kind = str(row.get("kind", "")).lower()
            action_kind = str(action.get("action_kind", "")).lower() if action else ""
            checkish = source in _CHECK_FIELDS or source in {"current_public_checks", _CANONICAL_CHECK_SOURCE} \
                or kind in {"test_subprocess_completed", "host_repair_check", "check_receipt"} \
                or action_kind in {"run_tests", "gate", "check"} \
                or str(row.get("tool", "")).lower() in {"run_tests", "gate", "check", "pytest", "test"}
            if not checkish:
                continue
            status = _event_status(row)
            normalized = {
                "status": status,
                "text": _public_check_text(_check_text(row)),
                "revision": _revision(row),
                "ordinal": max(_number(row.get("sequence")), _number(row.get("step")),
                                _number(row.get("turn")), index),
                "source": source,
            }
            normalized.update(_binding_fields(row))
            for key in (
                    "full_output_handle", "receipt_id", "stdout_bytes", "stderr_bytes",
                    "stdout_omitted_bytes", "stderr_omitted_bytes",
                    "assertion_context_omitted_bytes", "selector", "selector_scope", "execution_complete"):
                if row.get(key) not in (None, ""):
                    normalized[key] = row[key]
            for key in ("execution_id", "host_execution_id"):
                if row.get(key) not in (None, ""):
                    normalized["execution_id"] = str(row[key])
                    break
            result.append(normalized)
    return _collapse_to_canonical_receipts(runtime, result)


def _collapse_to_canonical_receipts(
        runtime: object, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Every view of one execution reports the ONE canonical receipt.

    Wrapper, journal, and test-receipt views of an execution used to be
    re-decoded independently (b857: PASS/46 -> UNKNOWN, FAIL/26 -> UNKNOWN), and
    the highest-ordinal view won.  A view that names a canonical receipt (by
    execution id or receipt id) now carries that receipt's status and text, and
    duplicate views collapse to one row at the latest ordinal.
    """
    store = getattr(runtime, _CANONICAL_CHECK_SOURCE, None)
    if not isinstance(store, Mapping) or not store:
        return rows
    by_receipt: dict[str, Mapping[str, object]] = {}
    by_execution: dict[str, Mapping[str, object]] = {}
    for handle, private in store.items():
        if not isinstance(private, Mapping):
            continue
        by_receipt[str(handle)] = private
        execution = str(private.get("execution_id") or "")
        if execution:
            by_execution[execution] = private
    collapsed: dict[str, dict[str, object]] = {}
    passthrough: list[dict[str, object]] = []
    for row in rows:
        canonical = by_execution.get(str(row.get("execution_id") or "")) \
            or by_receipt.get(str(row.get("receipt_id") or "")) \
            or by_receipt.get(str(row.get("full_output_handle") or ""))
        if canonical is None:
            passthrough.append(row)
            continue
        handle = str(canonical.get("receipt_id"))
        merged = dict(row)
        merged.update({
            "status": str(canonical.get("status") or "UNKNOWN").upper(),
            "text": _public_check_text(str(canonical.get("summary") or row.get("text") or "")),
            "revision": canonical.get("revision") or row.get("revision"),
            "receipt_id": handle,
            "full_output_handle": canonical.get("full_output_handle") or handle,
            "execution_id": str(canonical.get("execution_id") or ""),
            "execution_complete": canonical.get("execution_complete") is True,
            "selector": canonical.get("selector"),
            "selector_scope": list(canonical.get("selector_scope") or ()),
        })
        assertion = canonical.get("assertion_context_preview")
        if (canonical.get("outcome") == "BEHAVIOR_FAIL"
                and canonical.get("reached_observation") is True
                and isinstance(assertion, str) and assertion.strip()):
            merged["assertion_context_preview"] = assertion
        for key in ("stdout_bytes", "stderr_bytes", "stdout_omitted_bytes",
                    "stderr_omitted_bytes", "assertion_context_omitted_bytes"):
            if canonical.get(key) is not None:
                merged[key] = canonical[key]
        previous = collapsed.get(handle)
        if previous is None or int(merged.get("ordinal", -1)) > int(previous.get("ordinal", -1)):
            if previous is not None:
                merged["ordinal"] = max(int(merged.get("ordinal", -1)), int(previous.get("ordinal", -1)))
            collapsed[handle] = merged
    return passthrough + list(collapsed.values())


def _action_arguments(row: Mapping[str, object]) -> object:
    for key in ("rejected_arguments", "action_parameters", "canonical_arguments", "parameters", "arguments"):
        if row.get(key) not in (None, ""):
            return row[key]
    action = _as_mapping(row.get("action"))
    if action is not None:
        return _action_arguments(action)
    return {}


def _refusal_rows(runtime: object, frame: Mapping[str, object]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    sources: list[object] = []
    for key in ("recent_negative_actions", "previous_actions", "open_work", "action_receipts", "step_records"):
        sources.extend(_rows(frame.get(key)))
        sources.extend(_rows(getattr(runtime, key, None)))
    records = getattr(getattr(runtime, "journal", None), "records", None)
    if callable(records):
        try:
            sources.extend(_rows(records()))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            pass
    step_ledger = getattr(runtime, "step_ledger", None)
    step_records = getattr(step_ledger, "records", None)
    native_row_start = len(sources)
    if isinstance(step_records, Sequence) and not isinstance(step_records, (str, bytes, bytearray)):
        sources.extend(step_records)
    shell_tape = None
    shell_tape_checked = False
    decision = _as_mapping(getattr(runtime, "_last_completion_decision", None))
    if decision is not None and decision.get("accepted") is not True:
        decision_row = {
            "status": "REFUSED",
            "reason": decision.get("detail") or decision.get("reason_codes") or "completion decision refused",
            "arguments": _action_arguments(decision),
            "ordinal": 10**9,
        }
        decision_row.update(_binding_fields(decision))
        result.append(decision_row)
    rejected = _as_mapping(getattr(runtime, "rejected_candidate", None))
    if rejected is not None:
        rejected_row = {
            "status": "REJECTED",
            "reason": rejected.get("reason") or rejected.get("detail") or "candidate rejected",
            "arguments": _action_arguments(rejected),
            "ordinal": 10**9,
        }
        rejected_row.update(_binding_fields(rejected))
        result.append(rejected_row)
    for index, raw in enumerate(sources):
        row = _as_mapping(raw)
        if row is None:
            continue
        if index >= native_row_start and row.get("tool") == "shell" and row.get("result") == "NO_OP":
            if not shell_tape_checked:
                from kernel_native_shell_calls import (
                    active_shell_tape,
                    completed_shell_observation,
                )

                shell_tape = active_shell_tape(getattr(getattr(runtime, "owner", None), "root", None))
                shell_tape_checked = True
            if shell_tape is not None and completed_shell_observation(row, shell_tape):
                continue
        action = _as_mapping(row.get("action"))
        combined = " ".join(str(row.get(key, "")) for key in ("status", "result", "outcome", "reason", "detail", "observation"))
        if action is not None:
            combined += " " + " ".join(str(action.get(key, "")) for key in ("status", "result", "outcome", "reason", "detail", "observation"))
        if not any(marker in combined.upper() for marker in ("REFUSED", "REJECTED", "NO_OP", "NO EXECUTION RECEIPT", "TOOL_REFUSED")):
            continue
        normalized = {
            "status": _status(row),
            "reason": _public_check_text(str(
                (action.get("observation") if action is not None else None)
                or row.get("observation") or row.get("reason") or row.get("detail")
                or row.get("message") or combined)),
            "arguments": _action_arguments(row),
            "ordinal": max(_number(row.get("sequence")), _number(row.get("step")), index),
        }
        normalized.update(_binding_fields(row))
        result.append(normalized)
    return result


def _action_history(runtime: object, frame: Mapping[str, object]) -> list[dict[str, object]]:
    """Collect action outcomes for an explicit refusal-resolution join."""
    values: list[object] = []
    for key in (
            "recent_changes", "applied_actions", "action_receipts", "previous_actions",
            "step_records"):
        values.extend(_rows(frame.get(key)))
        values.extend(_rows(getattr(runtime, key, None)))
    records = getattr(getattr(runtime, "journal", None), "records", None)
    if callable(records):
        try:
            values.extend(_rows(records()))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            pass
    result: list[dict[str, object]] = []
    for index, raw in enumerate(values):
        row = _as_mapping(raw)
        if row is None:
            continue
        status = _event_status(row)
        normalized = {
            "status": status,
            "ordinal": max(_number(row.get("sequence")), _number(row.get("step")), index),
        }
        normalized.update(_binding_fields(row))
        normalized["reason"] = _check_text(row)
        result.append(normalized)
    return result


def _linked_success(
        refusal: Mapping[str, object], candidates: Sequence[Mapping[str, object]],
) -> Mapping[str, object] | None:
    """Resolve only a later success with all three explicit action bindings."""
    required = ("path", "operation", "failed_condition")
    refusal_binding = tuple(str(refusal.get(key, "")).strip() for key in required)
    if not all(refusal_binding):
        return None
    refusal_ordinal = _number(refusal.get("ordinal"))
    matches: list[Mapping[str, object]] = []
    for candidate in candidates:
        candidate_binding = tuple(str(candidate.get(key, "")).strip() for key in required)
        if candidate_binding != refusal_binding:
            continue
        if _number(candidate.get("ordinal")) <= refusal_ordinal:
            continue
        status = _status(candidate)
        if status in _PASS_STATUSES or status in {"APPLIED", "ACCEPTED", "CURRENT"}:
            matches.append(candidate)
    return max(matches, key=lambda row: _number(row.get("ordinal")), default=None)


def _missing_evidence_category(row: Mapping[str, object], assessment: Mapping[str, object] | None) -> str:
    for source in (row, assessment or {}):
        for key in ("missing_evidence_category", "missing_category", "open_reason"):
            value = source.get(key)
            if value not in (None, ""):
                return str(value).upper().replace("-", "_")
    if row.get("definition_missing") is True or row.get("defined") is False:
        return "MISSING_DEFINITION"
    if row.get("check_executed") is False or row.get("executed") is False:
        return "UNEXECUTED_CHECK"
    if row.get("receipt_available") is False or row.get("receipt_id") in (None, "") \
            and row.get("check_required") is True:
        return "UNAVAILABLE_RECEIPT"
    if row.get("binding_known") is False or row.get("binding_state") in {"UNKNOWN", "BINDING_UNKNOWN"}:
        return "UNKNOWN_BINDING"
    return "UNKNOWN"


def _observed_value(row: Mapping[str, object], assessment: Mapping[str, object] | None) -> str:
    for source in (assessment or {}, row):
        for key in ("observed_status", "observed", "observation", "result", "outcome"):
            value = source.get(key)
            if value not in (None, "", {}, []):
                return _clip(_json(value, 300), 300)
    return "UNKNOWN"


def _requirement_rows(runtime: object, frame: Mapping[str, object]) -> tuple[str, list[dict[str, str]]]:
    ledger = _as_mapping(getattr(runtime, "requirements_ledger", None))
    if ledger is None:
        ledger = _as_mapping(frame.get("requirements_ledger"))
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    if ledger is not None:
        for raw in _rows(ledger.get("requirements")):
            row = _as_mapping(raw)
            if row is None:
                continue
            clause = row.get("exact_clause") or row.get("clause_text") or row.get("clause") or row.get("scope")
            if not isinstance(clause, str) or not clause.strip():
                continue
            assessment = row.get("assessment")
            assessment_map = assessment if isinstance(assessment, Mapping) else None
            requirement_id = str(row.get("id", f"R{len(rows) + 1}"))
            source = _json(row.get("source_span_ids", row.get("source", "ticket")), 160)
            dedupe_key = (requirement_id, clause, source)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            status = row.get("status", row.get("state", "UNKNOWN"))
            if assessment_map is not None:
                status = assessment_map.get("status", status)
            rows.append({
                "id": requirement_id,
                "clause": clause,
                "source": source,
                "reference": _json(row.get("reference", row.get("source_span", source)), 200),
                "status": str(status or "UNKNOWN").upper(),
                "observed": _observed_value(row, assessment_map),
                "missing_category": _missing_evidence_category(row, assessment_map),
            })
    if not rows:
        try:
            from kernel_clause_review import open_clauses
            for raw in open_clauses(runtime):
                row = _as_mapping(raw)
                if row is None:
                    continue
                clause = row.get("clause") or row.get("exact_clause") or row.get("clause_text")
                if isinstance(clause, str) and clause.strip():
                    requirement_id = str(row.get("clause_id", f"R{len(rows) + 1}"))
                    source = "clause_review"
                    dedupe_key = (requirement_id, clause, source)
                    if dedupe_key not in seen:
                        seen.add(dedupe_key)
                        rows.append({
                            "id": requirement_id,
                            "clause": clause,
                            "source": source,
                            "reference": source,
                            "status": str(row.get("status", "UNKNOWN")).upper(),
                            "observed": _observed_value(row, None),
                            "missing_category": _missing_evidence_category(row, None),
                        })
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
            pass
    task_row = _as_mapping(getattr(getattr(runtime, "owner", None), "task_row", None)) or {}
    brief = next((task_row.get(key) for key in ("msg", "message", "brief", "requirements")
                  if isinstance(task_row.get(key), str) and task_row.get(key).strip()), "")
    if not rows and isinstance(brief, str) and brief.strip():
        clauses = [part.strip() for part in re.split(r"(?<=[.!?])\s+|;\s+|\n+", brief) if part.strip()]
        rows = [{"id": f"R{index}", "clause": clause, "source": "task_row.msg",
                 "reference": "task_row.msg", "status": "UNKNOWN", "observed": "UNKNOWN",
                 "missing_category": "UNKNOWN"}
                for index, clause in enumerate(clauses[:5], 1)]
    # The old five-row slice was unsafe: it removed active negative or
    # compatibility clauses before the byte bound was even considered.  Keep
    # the complete active set here; render_evidence_pin decides what fits and
    # records every omitted ID plus its retrieval route when it cannot fit.
    return str(brief or ""), rows


def _requirements_retrieval_handle(
        runtime: object, frame: Mapping[str, object], rows: Sequence[Mapping[str, str]]) -> str:
    """Return the host ticket handle used by the admitted read_ticket route."""
    ledger = _as_mapping(getattr(runtime, "requirements_ledger", None))
    if ledger is None:
        ledger = _as_mapping(frame.get("requirements_ledger"))
    candidates = (ledger, frame, getattr(runtime, "owner", None))
    for source in candidates:
        row = _as_mapping(source)
        if row is None:
            continue
        for key in (
                "retrieval_handle", "requirements_handle", "ticket_handle",
                "source_id", "ticket_source_id", "requirements_source_id"):
            value = row.get(key)
            if value not in (None, ""):
                return str(value)
    revision = _current_revision(runtime, frame)
    ids = "|".join(str(row.get("id", "")) for row in rows)
    digest = hashlib.sha256(f"{revision}|{ids}".encode("utf-8")).hexdigest()[:20]
    return f"requirements:{digest}"


def _pin_bytes(lines: Sequence[str]) -> int:
    return len("\n".join(lines).encode("utf-8"))


def _task_contains_clause(task: str, clause: str, *, minimum: int = 40) -> bool:
    if len(clause) < minimum:
        return False
    pattern_parts = []
    for index, char in enumerate(clause):
        if char != " ":
            pattern_parts.append(re.escape(char))
        elif ((index == 0 or clause[index - 1] != " ")
              and (index + 1 == len(clause) or clause[index + 1] != " ")):
            pattern_parts.append(r"(?: |\r\n|\r|\n)")
        else:
            pattern_parts.append(" ")
    pattern = "".join(pattern_parts)
    return re.search(r"(?<![^\W_])" + pattern + r"(?![^\W_])", task) is not None


@dataclass(frozen=True)
class _DecidingOutput:
    assertion: str
    assertion_end: int | None
    rows: tuple[tuple[int, int], ...]


def _check_wire_sizes(text: str) -> tuple[int, int, int]:
    # Pins are either plain messages or inside the UTF-8 typed owner message.
    # The provider JSON serializer escapes both forms with ensure_ascii=True.
    inner = json.dumps(text, ensure_ascii=False)
    return len(text.encode("utf-8")), len(json.dumps(text)), len(json.dumps(inner))


def _largest_fitting_prefix(length: int, fits: Callable[[int], bool]) -> int:
    start, end = 0, length + 1
    while end - start > 1:
        middle = (start + end) // 2
        if fits(middle):
            start = middle
        else:
            end = middle
    return start


def _fit_deciding_check_output(original: str, ordinary: str, deciding: _DecidingOutput) -> str:
    if original == ordinary:
        return ordinary
    visible = ordinary.removesuffix(_BOUNDED_EXCERPT)
    if deciding.assertion_end is not None and deciding.assertion_end <= len(visible):
        return ordinary

    # Keep every complete sibling already shown and the visible header of
    # the partially shown sibling. An assertion may reuse only the remainder.
    preserved = 0
    for whole_end, header_end in deciding.rows:
        if whole_end <= len(visible):
            preserved = whole_end
        else:
            preserved = max(preserved, min(header_end, len(visible)))
            break
    budget = _check_wire_sizes(ordinary)

    def candidate(assertion: str, length: int) -> str:
        return "deciding_assertion=" + json.dumps(assertion, ensure_ascii=False) + "\n" + visible[:length] + _BOUNDED_EXCERPT

    def fits(text: str) -> bool:
        return all(actual <= limit for actual, limit in zip(_check_wire_sizes(text), budget, strict=True))

    assertion = deciding.assertion
    if not fits(candidate(assertion, preserved)):
        size = _largest_fitting_prefix(len(assertion) - 1, lambda size: fits(
            candidate(assertion[:size] + _BOUNDED_EXCERPT, preserved)))
        if not size:
            return ordinary
        assertion = assertion[:size] + _BOUNDED_EXCERPT
    length = _largest_fitting_prefix(
        len(visible) - preserved, lambda size: fits(candidate(assertion, preserved + size)))
    return candidate(assertion, preserved + length)


def _fit_pin_core(lines: list[str], *, end: str,
                  deciding_check_output: _DecidingOutput | None = None) -> list[str]:
    """Bound explanatory fields without ever cutting a normative marker."""
    limits = (900, 600, 360, 220, 120)
    variable_prefixes = (
        "check_output=", "historical_failure=", "prior_refusal=",
        "rejected_arguments=", "requirements_source=",
    )
    check_index = next((i for i, line in enumerate(lines) if line.startswith("check_output=")), None)
    original = lines[check_index].removeprefix("check_output=") if check_index is not None else ""
    for limit in limits:
        if _pin_bytes([*lines, end]) <= EVIDENCE_MAX_BYTES:
            break
        for index, line in enumerate(lines):
            prefix = next((item for item in variable_prefixes if line.startswith(item)), None)
            if prefix is not None:
                lines[index] = prefix + _clip(line[len(prefix):], limit)
    if deciding_check_output is not None and check_index is not None:
        ordinary = lines[check_index].removeprefix("check_output=")
        lines[check_index] = "check_output=" + _fit_deciding_check_output(
            original, ordinary, deciding_check_output)
    return lines


def _menu_names(tools: object) -> tuple[str, ...]:
    return _tool_names(tools)


def _witness_pin_row(runtime: object, tools: object) -> str | None:
    """Keep the bounded witness episode and receipts inside the owner pin."""
    if "probe" not in _tool_names(tools):
        return None
    try:
        from kernel_clause_review import state as witness_state
        state = witness_state(runtime)
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return "schema=stateframe-clause-witness-contract/1; state=UNAVAILABLE"
    if not isinstance(state, Mapping):
        return "state=UNKNOWN"
    state_name = _clip(state.get("state", "UNKNOWN"), 80)
    receipt_ids = ",".join(
        str(value) for value in _rows(state.get("receipt_ids")) if str(value).strip())
    clause_ids = ",".join(
        str(value) for value in _rows(state.get("clause_ids")) if str(value).strip())
    gaps = ",".join(
        str(value) for value in _rows(state.get("remaining_gaps")) if str(value).strip())
    active = state_name not in {"IDLE", "UNAVAILABLE", "UNKNOWN"} \
        or bool(clause_ids or receipt_ids or gaps or state.get("episode_id"))
    if state_name == "IDLE" and not active:
        return None
    fields = ["state=" + state_name]
    for name, value, limit in (
            ("episode_id", state.get("episode_id"), 160),
            ("goal_revision", state.get("goal_revision"), 160),
            ("clause_ids", clause_ids, 400),
            ("receipt_ids", receipt_ids, 800),
            ("remaining_gaps", gaps, 800)):
        if value not in (None, "", "none"):
            fields.append(name + "=" + _clip(value, limit))
    if active:
        fields.append(
            "budget=round:" + str(state.get("round", 0))[:40]
            + ",decisions:" + str(state.get("used_decisions", 0))[:40]
            + ",cases:" + str(state.get("used_cases", 0))[:40]
            + ",repairs:" + str(state.get("used_repairs", 0))[:40]
            + ",terminal_reserve:" + str(state.get("terminal_reserve", 0))[:40]
        )
    return "; ".join(fields)


_MAX_ACTION_CHILDREN = 4


def _completed_scoped_selector(row: Mapping[str, object]) -> tuple[tuple[str, ...], str] | None:
    scope = row.get("selector_scope")
    selector = row.get("selector")
    if (row.get("execution_complete") is True and isinstance(scope, list) and len(scope) > 1
            and isinstance(selector, str) and selector in scope and all(isinstance(item, str) for item in scope)):
        return tuple(scope), selector
    return None


def _unresolved_historical_failures(
        failures: Sequence[Mapping[str, object]], current_checks: Sequence[Mapping[str, object]],
        selected: Mapping[str, object],
) -> list[Mapping[str, object]]:
    # A multi-selector action can fail on an intermediate revision. Each
    # completed child only supersedes failures for its own selector and scope.
    latest = {}
    for row in current_checks:
        identity = _completed_scoped_selector(row)
        if identity is not None and _number(row.get("ordinal")) > _number(latest.get(identity, {}).get("ordinal")):
            latest[identity] = row

    result = []
    for failure in failures:
        if failure is selected:
            continue
        successor = latest.get(_completed_scoped_selector(failure))
        if (successor is not None and successor.get("status") == "PASS"
                and successor.get("revision") != failure.get("revision")
                and _number(successor.get("ordinal")) > _number(failure.get("ordinal"))):
            continue
        result.append(failure)
    return result


def _canonical_check_boundaries(row: Mapping[str, object], receipts: object) -> tuple[int, int] | None:
    if not isinstance(receipts, Mapping):
        return None
    receipt = receipts.get(str(row.get("receipt_id") or ""))
    if not isinstance(receipt, Mapping):
        return None
    header, assertion_fields, remainder = check_summary_parts(receipt)
    rendered = _public_check_text(header + assertion_fields + remainder)
    if rendered != row.get("text"):
        return None
    visible_header = _public_check_text(header)
    through_assertion = _public_check_text(header + assertion_fields)
    if not rendered.startswith(through_assertion) or not through_assertion.startswith(visible_header):
        return None
    return len(neutralize_pin_body(visible_header)), len(neutralize_pin_body(through_assertion))


def _action_check_output(selected: Mapping[str, object], checks: Sequence[Mapping[str, object]],
                         result: Mapping[str, object], run_ids: Sequence[object] = (), *,
                         receipts: object = None) -> tuple[str, _DecidingOutput | None]:
    """Return the regular output and its deciding failure view for a clipped run."""
    files = sorted(run_files(selected, checks, run_ids), key=lambda row: int(row.get("ordinal", -1)))
    shown = files[-_MAX_ACTION_CHILDREN:]
    if any(row is result for row in files) and not any(row is result for row in shown):
        # The headline must not name a result that the output leaves out.
        shown = [result, *shown[1:]]
    if len(shown) < 2:
        return _clip(selected.get("text", "NO CHECK OUTPUT RECORDED"), 1400), None
    chunks = [_clip(row.get("text", ""), 1400) for row in shown]
    output = "\n".join(chunks)
    assertion = result.get("assertion_context_preview")
    if not isinstance(assertion, str) or not any(row is result for row in shown):
        return output, None

    preview = neutralize_pin_body(_public_check_text(assertion))
    span_end = None
    spans = []
    offset = 0
    for row, text in zip(shown, chunks, strict=True):
        visible = text if text == row.get("text") else text.removesuffix(_BOUNDED_EXCERPT)
        visible_len = len(neutralize_pin_body(visible))
        text_len = len(neutralize_pin_body(text))
        boundaries = _canonical_check_boundaries(row, receipts)
        if boundaries is None:
            if row is result:
                return output, None
            # A legacy or unverified partial row keeps all of its visible text.
            header_end = text_len
        else:
            header_end, assertion_end = boundaries
            header_end = min(header_end, text_len)
            if row is result and assertion_end <= visible_len:
                span_end = offset + assertion_end
        spans.append((offset + text_len, offset + header_end))
        offset += text_len + 1
    return output, _DecidingOutput(preview, span_end, tuple(spans))


def render_evidence_pin(
        runtime: object, tools: object, *, frame: Mapping[str, object] | None = None,
        include_framefit_journal: bool | None = None,
        task_text: str | None = None,
) -> str:
    """Render one bounded join of existing check, revision, refusal, and clause records."""
    frame_map = frame if isinstance(frame, Mapping) else {}
    if include_framefit_journal is None:
        try:
            from kernel_stateframe_frame_continuity import mode as continuity_mode
            include_framefit_journal = continuity_mode() == "on"
        except ImportError:
            include_framefit_journal = False
    current_revision = _current_revision(runtime, frame_map)
    checks = _check_rows(
        runtime, frame_map, include_framefit_journal=include_framefit_journal)
    failures = [row for row in checks if str(row.get("status", "")).upper() in _FAILURE_STATUSES]
    current_checks = [
        row for row in checks
        if current_revision != "UNKNOWN" and str(row.get("revision")) == current_revision
    ]
    # Current status and unresolved historical failure are separate facts.  A
    # stale failure must not hide a newer PASS, and a newer unrelated PASS must
    # not erase the older failure that still needs attention.
    selected = max(current_checks or checks, key=lambda row: int(row.get("ordinal", -1))) \
        if (current_checks or checks) else None
    if selected is None:
        selected = {"status": "NO_CHECK", "text": "NO CHECK OUTPUT RECORDED", "revision": "UNKNOWN"}
    # The newest row is only the last file of its run. The headline speaks for all of them.
    run_ids = run_receipt_ids(runtime)
    result = run_result(selected, sorted(checks, key=lambda row: int(row.get("ordinal", -1))), run_ids)
    measured_revision = str(selected.get("revision") or "UNKNOWN")
    if current_revision == "UNKNOWN" or measured_revision in {"", "UNKNOWN"}:
        freshness = "UNKNOWN"
        readiness = "UNKNOWN_PRODUCT_REVISION"
    elif measured_revision == current_revision:
        freshness = "FRESH"
        readiness = ("VALID_ONLY_FOR_MEASURED_REVISION"
                     if result.get("status") in _PASS_STATUSES | _FAILURE_STATUSES
                     else "UNKNOWN_CHECK_OUTCOME")
    else:
        freshness = "STALE"
        readiness = "INVALIDATED_BY_PRODUCT_REVISION_CHANGE"

    refusal_candidates = _refusal_rows(runtime, frame_map)
    state = _as_mapping(getattr(runtime, "_evidencepin_refusal_state", None))
    if refusal_candidates:
        latest_refusal = max(refusal_candidates, key=lambda row: int(row.get("ordinal", -1)))
        state = dict(latest_refusal)
        setattr(runtime, "_evidencepin_refusal_state", dict(state))
    refusal_history = _action_history(runtime, frame_map)
    refusal_history.extend(checks)
    latest_refusal = state
    resolved = _linked_success(latest_refusal, refusal_history) if latest_refusal else None
    if state is None:
        refusal_text = "NO PRIOR REFUSAL RECORDED"
        refusal_arguments = "{}"
    elif resolved is not None:
        refusal_text = (
            "SUCCESS linked=" + _clip(resolved.get("receipt_id") or "none", 180)
            + "; path=" + _clip(state.get("path") or "unknown", 180)
            + "; operation=" + _clip(state.get("operation") or "unknown", 120)
            + "; condition=" + _clip(state.get("failed_condition") or "unknown", 240)
        )
        refusal_arguments = "{}"
    else:
        refusal_text = _clip(state.get("reason"), 800)
        if state.get("receipt_id") not in (None, ""):
            refusal_text += "; receipt=" + _clip(state.get("receipt_id"), 180)
        refusal_arguments = _json(state.get("arguments", {}), 800)

    brief, requirements = _requirement_rows(runtime, frame_map)
    menu_names = _menu_names(tools)
    retrieval_handle = _requirements_retrieval_handle(runtime, frame_map, requirements)
    retrieval_action = "read_ticket" if "read_ticket" in menu_names else "none"
    check_output, deciding_check_output = _action_check_output(
        selected, checks, result, run_ids, receipts=getattr(runtime, _CANONICAL_CHECK_SOURCE, None))
    lines = [
        EVIDENCE_START,
        f"check_status={result.get('status', 'UNKNOWN')}; freshness={freshness}",
        f"readiness_claim={readiness}",
        "check_output=" + check_output,
        ("resolved_outcome=" if resolved is not None else "prior_refusal=") + refusal_text,
    ]
    # Native tool schemas are the complete action contract; do not repeat their
    # names in the model-facing evidence pin.  A missing schema surface remains
    # explicit rather than being replaced by invented advice.
    if not menu_names:
        lines.insert(1, "action_menu=[none]")
    if resolved is None:
        lines.append("rejected_arguments=" + refusal_arguments)
    full_output_handle = result.get("full_output_handle") or result.get("receipt_id")
    if full_output_handle:
        lines.insert(
            5,
            "check_output_receipt=" + _clip(full_output_handle, 180)
            + "; stdout_omitted_bytes=" + str(result.get("stdout_omitted_bytes", 0))
            + "; stderr_omitted_bytes=" + str(result.get("stderr_omitted_bytes", 0))
            + "; assertion_context_omitted_bytes="
            + str(result.get("assertion_context_omitted_bytes", 0)),
        )
    historical_failures = _unresolved_historical_failures(failures, current_checks, result)
    if historical_failures:
        historical = max(historical_failures, key=lambda row: int(row.get("ordinal", -1)))
        historical_revision = str(historical.get("revision") or "UNKNOWN")
        historical_handle = historical.get("full_output_handle") or historical.get("receipt_id")
        lines.append(
            "historical_failure=" + _clip(historical.get("text", "UNKNOWN"), 1000)
            + "; freshness=" + (
                "UNKNOWN" if historical_revision == "UNKNOWN" or current_revision == "UNKNOWN"
                else "FRESH" if historical_revision == current_revision else "STALE"
            )
            + ("; receipt=" + _clip(historical_handle, 180) if historical_handle else "")
        )
    witness_row = _witness_pin_row(runtime, tools)
    if witness_row:
        lines.append("witness_operation=" + witness_row)
    from kernel_read_receipts import source_first_enabled
    source_first = source_first_enabled()
    if brief and not requirements and not (source_first and brief in (task_text or "")):
        lines.append("requirements_source=" + _clip(brief, 1400))
    deduplicate_clauses = (pin_dedup_enabled() or source_first) and isinstance(task_text, str)
    requirement_lines: list[str] = []
    deduplicated_requirement_lines: list[str] = []
    for row in requirements:
        clause = row["clause"]
        line = f"- {row['id']}"
        deduplicated_line = line
        duplicate_text = deduplicate_clauses and _task_contains_clause(
            task_text or "", clause, minimum=1 if source_first else 40)
        line += f" verbatim={clause}"
        if not duplicate_text:
            deduplicated_line += f" verbatim={clause}"
        metadata = (
            f" reference={row.get('reference', row['source'])} source={row['source']} "
            f"status={row.get('status', 'UNKNOWN')} observed={row.get('observed', 'UNKNOWN')} "
            f"missing_evidence={row.get('missing_category', 'UNKNOWN')}"
        )
        requirement_lines.append(line + metadata)
        deduplicated_requirement_lines.append(deduplicated_line + metadata)
    if requirements:
        lines.append("requirements:")
    else:
        lines.append("requirements=NO REQUIREMENT ROWS RECORDED")
    # Body text quotes runtime, task and file data: neutralize marker literals so the block ends where the host wrote it.
    lines = [lines[0], *(neutralize_pin_body(line) for line in lines[1:])]
    requirement_lines = [neutralize_pin_body(line) for line in requirement_lines]
    deduplicated_requirement_lines = [
        neutralize_pin_body(line) for line in deduplicated_requirement_lines
    ]
    if source_first and deduplicate_clauses:
        requirement_lines = deduplicated_requirement_lines
    retrieval_handle = neutralize_pin_body(retrieval_handle)
    full_candidate = [*lines, *requirement_lines, EVIDENCE_END]
    if _pin_bytes(full_candidate) <= EVIDENCE_MAX_BYTES:
        selected_lines = (
            deduplicated_requirement_lines if deduplicate_clauses else requirement_lines
        )
        return "\n".join([*lines, *selected_lines, EVIDENCE_END])

    all_ids = [str(row["id"]) for row in requirements]
    selected_lines: list[str] = []
    selected_indices: list[int] = []
    for index, requirement_line in enumerate(requirement_lines):
        candidate_selected_lines = [*selected_lines, requirement_line]
        candidate_selected_ids = [
            line.split(" ", 2)[1] for line in candidate_selected_lines
        ]
        omitted_ids = [identifier for identifier in all_ids if identifier not in candidate_selected_ids]
        marker = (
            "pin_truncated=true; requirements_omitted_ids="
            + ",".join(omitted_ids or ("none",))
            + "; requirements_retrieval_handle=" + retrieval_handle
            + "; retrieval_action=" + retrieval_action
        )
        candidate = [*lines, *candidate_selected_lines, marker]
        # With the full task on the wire, an extra requirement row must fit
        # alongside the check output that explains the current failure.
        if not source_first:
            candidate = _fit_pin_core(candidate, end=EVIDENCE_END)
        if _pin_bytes([*candidate, EVIDENCE_END]) <= EVIDENCE_MAX_BYTES:
            selected_lines.append(requirement_line)
            selected_indices.append(index)

    selected_ids = [line.split(" ", 2)[1] for line in selected_lines]
    omitted_ids = [identifier for identifier in all_ids if identifier not in selected_ids]
    marker = (
        "pin_truncated=true; requirements_omitted_ids="
        + ",".join(omitted_ids or ("none",))
        + "; requirements_retrieval_handle=" + retrieval_handle
        + "; retrieval_action=" + retrieval_action
    )
    bounded_lines = _fit_pin_core(
        [*lines, *selected_lines, marker], end=EVIDENCE_END,
        deciding_check_output=deciding_check_output)
    if _pin_bytes([*bounded_lines, EVIDENCE_END]) > EVIDENCE_MAX_BYTES:
        # This is a pathological all-core-overflow case.  Preserve every
        # authoritative locator and make the loss explicit rather than using a
        # lossy UTF-8 byte slice that can remove the marker or its handle.
        bounded_lines = [
            EVIDENCE_START,
            "pin_truncated=true; core_evidence_omitted=true",
            neutralize_pin_body("check_output_receipt=" + _clip(full_output_handle or "none", 180)),
            "requirements_omitted_ids=" + ",".join(omitted_ids or ("none",)),
            "requirements_retrieval_handle=" + retrieval_handle,
            "retrieval_action=" + retrieval_action,
        ]

    if deduplicate_clauses and selected_indices and "core_evidence_omitted=true" not in bounded_lines:
        replacements = {
            requirement_lines[index]: deduplicated_requirement_lines[index]
            for index in selected_indices
        }
        bounded_lines = [replacements.get(line, line) for line in bounded_lines]
    bounded_lines.append(EVIDENCE_END)
    return "\n".join(bounded_lines)


def _emit_continuity_event(runtime: object, event: str, **fields: object) -> None:
    emit = getattr(getattr(runtime, "journal", None), "emit", None)
    if not callable(emit):
        return
    try:
        emit(event, producer="kernel_stateframe_frame_continuity",
             dispatch=False, **fields)
    except Exception:
        return


def _is_stateframe_message(message: Mapping[str, object]) -> bool:
    content = message.get("content")
    return isinstance(content, str) and content.startswith("[StateFrame]\n")


def _replace_framefit5_owner_pin(
        message: dict[str, object], value: str,
) -> tuple[bool, bool]:
    """Update the typed FRAMEFIT5 owner pin without editing serialized JSON as text."""
    content = message.get("content")
    if not isinstance(content, str) or not content.startswith("[StateFrame]\n"):
        return False, False
    try:
        payload = json.loads(content.split("\n", 1)[1])
    except (TypeError, ValueError, json.JSONDecodeError):
        return False, False
    state = payload.get("state") if isinstance(payload, dict) else None
    framefit5 = state.get("framefit5") if isinstance(state, dict) else None
    owner = framefit5.get("owner_protocol") if isinstance(framefit5, dict) else None
    if (not isinstance(framefit5, dict)
            or framefit5.get("schema") != "stateframe-framefit5/1"
            or not isinstance(owner, dict)
            or owner.get("schema") != "stateframe-framefit5-owner/1"):
        return False, False
    changed = owner.get("evidence_pin") != value
    if changed:
        owner["evidence_pin"] = value
        message["content"] = "[StateFrame]\n" + json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return True, changed


def _update_typed_owner_pin(messages: list[dict[str, object]], value: str) -> bool:
    for message in messages:
        handled, _changed = _replace_framefit5_owner_pin(message, value)
        if handled:
            return True
    return False


# Rows the host authors and may carry an evidence pin.  Tool results and assistant
# turns are inert data: a file that documents the marker strings is returned verbatim
# by a read tool and must never be searched for, counted as, or cleaned like a host pin.
_HOST_PIN_ROLES = frozenset({"system", "user"})
# The renderer can prepend a display heading to a source window. Cleanup and
# delivery accounting both leave its file bytes outside pin authority.
_SOURCE_WINDOW_PREFIXES = (
    "[Working source: ", "[Current source: ", "CURRENT_SOURCE ",
    MODEL_WINDOW_MARKER, WINDOW_MARKER,
)


def _is_host_pin_row(message: Mapping[str, object]) -> bool:
    return str(message.get("role", "")) in _HOST_PIN_ROLES


def _join_around_pin(content: str, begin: int, finish: int) -> str:
    return (content[:begin].rstrip() + "\n" + content[finish:].lstrip()).strip()


def _strip_pin_spans(content: str, *, exact: str | None = None,
                     drop_unterminated: bool = False) -> str:
    """Remove evidence pins from host-authored text.

    An exact typed pin value is removed first by equality (its JSON may itself
    contain the end marker), then any remaining marker-delimited span.
    """
    if exact and EVIDENCE_START in exact:
        while exact in content:
            begin = content.find(exact)
            content = _join_around_pin(content, begin, begin + len(exact))
    while EVIDENCE_START in content:
        begin = content.find(EVIDENCE_START)
        finish = content.find(EVIDENCE_END, begin + len(EVIDENCE_START))
        if finish < 0:
            if drop_unterminated:
                content = content[:begin].rstrip()
            break
        content = _join_around_pin(content, begin, finish + len(EVIDENCE_END))
    return content


def _remove_evidence_pin_blocks(
        messages: list[dict[str, object]], *, preserve_stateframe: bool,
        preserve_exact: str | None = None,
) -> bool:
    before_exchange = preserve_exact is not None and not any(
        message.get("role") in {"assistant", "tool"} for message in messages)
    changed = False
    for message in messages:
        if not _is_host_pin_row(message):
            continue
        content = message.get("content")
        if preserve_stateframe and _is_stateframe_message(message):
            continue
        if not isinstance(content, str) or EVIDENCE_START not in content:
            continue
        if content.startswith(_SOURCE_WINDOW_PREFIXES):
            continue
        if (preserve_exact is not None and preserve_exact in content
                and EVIDENCE_START not in content.replace(preserve_exact, "", 1)):
            limits, _, mirror = content.partition("\n\n")
            if (before_exchange and message.get("role") == "user"
                    and limits.startswith("[CONTINUATION LIMITS |") and "\n" not in limits
                    and mirror == preserve_exact):
                # The initial limits row carries the budget alone. The exact
                # pin is already bound in the typed owner protocol.
                message["content"] = limits
                changed = True
                continue
            preserve_exact = None
            continue
        stripped = _strip_pin_spans(content)
        if stripped != content:
            message["content"] = stripped
            changed = True
    return changed


def _append_evidence_pin_panel(
        messages: list[dict[str, object]], panel: str, *, preserve_stateframe: bool,
) -> None:
    target = next((
        message for message in reversed(messages)
        if message.get("role") == "user"
        and not (preserve_stateframe and _is_stateframe_message(message))
    ), None)
    content = target.get("content") if isinstance(target, Mapping) else None
    if target is None or not isinstance(content, str) or content.startswith(_SOURCE_WINDOW_PREFIXES):
        messages.append({"role": "user", "content": panel})
    else:
        target["content"] = content + "\n\n" + panel


def _has_evidence_pin(messages: Sequence[Mapping[str, object]], *,
                      preserve_stateframe: bool) -> bool:
    return any(
        _is_host_pin_row(message)
        and EVIDENCE_START in str(message.get("content", ""))
        and not str(message.get("content", "")).startswith(_SOURCE_WINDOW_PREFIXES)
        and not (preserve_stateframe and _is_stateframe_message(message))
        for message in messages
    )


def _outgoing_task_text(messages: Sequence[Mapping[str, object]]) -> str | None:
    """Return the Task row currently being prepared for this request."""
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.startswith("Task:"):
            return content
    return None


def append_evidence_pin(runtime: object, messages: Sequence[dict], tools: object, *,
                        frame: Mapping[str, object] | None = None,
                        request_id: str | None = None,
                        conversation: Sequence[Mapping[str, object]] | None = None) -> tuple[list[dict], str]:
    """Place the evidence pin after the owner-selected menu and before hashing.

    ``conversation`` is the list from which the final request takes its tool exchange.
    """
    try:
        from kernel_stateframe_frame_continuity import (
            evidence_pin_mismatch_fields, mode as continuity_mode,
        )
        selected_mode = continuity_mode()
    except Exception:
        selected_mode = "off"
    deduplicate_clauses = pin_dedup_enabled()
    preserve_stateframe = selected_mode == "on"
    result = [dict(message) for message in messages]
    if deduplicate_clauses:
        _remove_evidence_pin_blocks(result, preserve_stateframe=preserve_stateframe)
        task_text = _outgoing_task_text(result)
    else:
        from kernel_read_receipts import source_first_enabled
        task_text = _outgoing_task_text(result) if source_first_enabled() else None
    if selected_mode == "shadow":
        panel = render_evidence_pin(
            runtime, tools, frame=frame, include_framefit_journal=False,
            task_text=task_text)
        try:
            candidate = render_evidence_pin(
                runtime, tools, frame=frame, include_framefit_journal=True,
                task_text=task_text)
            mismatch_fields = evidence_pin_mismatch_fields(panel, candidate)
        except Exception as error:
            _emit_continuity_event(
                runtime, "frame_continuity_evidence_pin_failed",
                error_type=type(error).__name__, mode=selected_mode)
            mismatch_fields = ()
        for field in mismatch_fields:
            _emit_continuity_event(
                runtime, f"frame_continuity_shadow_mismatch_{field}",
                field=field)
    elif selected_mode == "on":
        try:
            panel = render_evidence_pin(
                runtime, tools, frame=frame, include_framefit_journal=True,
                task_text=task_text)
        except Exception as error:
            _emit_continuity_event(
                runtime, "frame_continuity_evidence_pin_failed",
                error_type=type(error).__name__, mode=selected_mode)
            panel = render_evidence_pin(
                runtime, tools, frame=frame, include_framefit_journal=False,
                task_text=task_text)
    else:
        panel = render_evidence_pin(
            runtime, tools, frame=frame, include_framefit_journal=False,
            task_text=task_text)
    if getattr(getattr(runtime, "step_ledger", None), "records", None):
        try:
            from kernel_unshown_results import add_results
            panel = add_results(panel, runtime, result, end=EVIDENCE_END, max_bytes=EVIDENCE_MAX_BYTES,
                                conversation=conversation)
        except Exception as error:  # noqa: BLE001 - these lines are extra; the block stands without them
            from kernel_harden8 import record_failure
            record_failure(runtime, "unshown_results.add", error, authority=False, disposition="degrade")
    if not deduplicate_clauses:
        _remove_evidence_pin_blocks(result, preserve_stateframe=preserve_stateframe)
    typed_pin_handled = (
        _update_typed_owner_pin(result, panel) if preserve_stateframe else False
    )
    if not typed_pin_handled:
        _append_evidence_pin_panel(
            result, panel, preserve_stateframe=preserve_stateframe,
        )
    delivered = typed_pin_handled or _has_evidence_pin(
        result, preserve_stateframe=preserve_stateframe,
    )
    if delivered:
        from kernel_completion_owner import record_owner_block
        record_owner_block(
            runtime,
            "evidence_pin",
            panel,
            block_id=f"evidence:{request_id or 'unbound'}",
            request_id=request_id,
        )
    journal = getattr(runtime, "journal", None)
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit("evidence_pin_rendered", producer="kernel_refusal_compact", request_id=request_id,
             content_bytes=len(panel.encode("utf-8")), delivered=delivered, dispatch=False)
    return result, panel if delivered else ""


def ensure_final_evidence_pin(
        runtime: object, messages: Sequence[Mapping[str, object]], *,
        request_id: str | None = None, tools: object = (),
        frame: Mapping[str, object] | None = None,
) -> tuple[list[dict], bool]:
    """Bind a pin before certification, or restore the sealed value after it."""
    from kernel_completion_owner import _owner_block, _owner_block_value
    from kernel_request_source_window import DEFERRED_SOURCE_NOTICE_HEADER

    if request_id is not None:
        # Preliminary overflow can skip the regular owner render. A later
        # fitter can still admit this request, so bind its own pin before any
        # final presentation or allocation contract captures the digest.
        owner_block = _owner_block(runtime, "evidence_pin")
        if owner_block is None or owner_block.get("request_id") != request_id:
            result, panel = append_evidence_pin(
                runtime, messages, tools, frame=frame, request_id=request_id,
                conversation=getattr(getattr(runtime, "_active_capture", None), "_framefit5_semantic_messages", None),
            )
            if not panel:
                raise RuntimeError("current request evidence pin was not delivered")
            return result, True
    value = _owner_block_value(runtime, "evidence_pin")
    if not isinstance(value, str) or EVIDENCE_START not in value or EVIDENCE_END not in value:
        return [dict(message) for message in messages], False
    try:
        from kernel_stateframe_frame_continuity import mode as continuity_mode
        continuity_on = continuity_mode() == "on"
    except Exception:
        continuity_on = False
    result = [dict(message) for message in messages]
    if continuity_on:
        for message in result:
            handled, changed = _replace_framefit5_owner_pin(message, value)
            if handled:
                # An already bound owner's exact legacy mirror can stay in
                # place. A different standalone pin still contradicts it.
                removed = _remove_evidence_pin_blocks(
                    result, preserve_stateframe=True, preserve_exact=value if not changed else None,
                )
                return result, changed or removed
    # Only host-authored rows can carry the wire pin.  The exact typed value is
    # matched by equality first because its JSON can itself contain the end marker;
    # any other marker-delimited span in a host row is a stale or foreign pin.
    wire_values: list[str] = []
    for message in messages:
        if not isinstance(message, Mapping) or not _is_host_pin_row(message):
            continue
        if continuity_on and _is_stateframe_message(message):
            continue
        content = str(message.get("content") or "")
        if content.startswith(DEFERRED_SOURCE_NOTICE_HEADER):
            continue
        if content.startswith(_SOURCE_WINDOW_PREFIXES):
            continue
        for index, segment in enumerate(content.split(value)):
            if index:
                wire_values.append(value)  # one exact typed pin sat before this segment
            start = 0
            while True:
                begin = segment.find(EVIDENCE_START, start)
                if begin < 0:
                    break
                finish = segment.find(EVIDENCE_END, begin + len(EVIDENCE_START))
                if finish < 0:
                    break
                wire_values.append(segment[begin:finish + len(EVIDENCE_END)])
                start = finish + len(EVIDENCE_END)
    if len(wire_values) == 1 and wire_values[0] == value:
        return result, False
    # Final admission is allowed to restore, replace, or deduplicate the pin;
    # leaving two pins in place makes the model-facing contract ambiguous.
    for message in result:
        if not _is_host_pin_row(message):
            continue
        content = message.get("content")
        if not isinstance(content, str) or EVIDENCE_START not in content:
            continue
        if continuity_on and _is_stateframe_message(message):
            continue
        if content.startswith(_SOURCE_WINDOW_PREFIXES):
            continue
        message["content"] = _strip_pin_spans(
            content, exact=value, drop_unterminated=True)
    target = next((message for message in reversed(result)
                   if message.get("role") == "user"
                   and isinstance(message.get("content"), str)
                   and not (continuity_on and _is_stateframe_message(message))
                   and not str(message.get("content", "")).startswith(
                       _SOURCE_WINDOW_PREFIXES + (DEFERRED_SOURCE_NOTICE_HEADER,))), None)
    if target is None:
        result.append({"role": "user", "content": value})
    else:
        content = str(target["content"]).rstrip()
        target["content"] = value if not content else content + "\n\n" + value
    return result, True


# Reasons that make a claim about the test results themselves.
_TEST_EVIDENCE_CODES = frozenset({"STALE", "STALE_EVIDENCE", "TESTS_RED", "MISSING_TEST_EVIDENCE"})


def _finding(runtime: object) -> Mapping[str, object]:
    continuation = getattr(runtime, "continuation", None)
    method = getattr(continuation, "completion_finding", None)
    try:
        result = method() if callable(method) else {}
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        result = {}
    return result if isinstance(result, Mapping) else {}


def _tool_names(tools: object) -> tuple[str, ...]:
    if isinstance(tools, Mapping):
        tools = (tools,)
    names: list[str] = []
    if isinstance(tools, Sequence) and not isinstance(tools, (str, bytes, bytearray)):
        for tool in tools:
            function = tool.get("function") if isinstance(tool, Mapping) else None
            name = _text(function.get("name"), 80) if isinstance(function, Mapping) else ""
            if name and name not in names:
                names.append(name)
    return tuple(names)


def _stale_item(runtime: object, decision: object, finding: Mapping[str, object]) -> str:
    stale = finding.get("stale_dependency")
    if isinstance(stale, Mapping) and stale:
        return _text(next(iter(stale)), 180)
    for value in (getattr(decision, "needs_work_ids", ()), finding.get("selectors")):
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)) and value:
            return _text(value[0], 180)
    return "continuation binding/dependencies"


def _refresh_action(finding: Mapping[str, object], tools: object) -> str:
    offered = set(_tool_names(tools))
    selectors = finding.get("selectors")
    selector = (_text(selectors[0], 180) if isinstance(selectors, Sequence)
                and not isinstance(selectors, (str, bytes, bytearray)) and selectors
                else "the current public check")
    if "read" in offered:
        return f"read {selector}"
    if "run_tests" in offered:
        return f"run_tests {selector}"
    for candidate in ("grep", "probe", "str_replace"):
        if candidate in offered:
            return f"use {candidate} on the stale item"
    return "preserve the refusal until a refresh action is offered"


def _required_test_state(runtime: object) -> str:
    """Return what the required tests say about the files as they are now."""
    method = getattr(runtime, "public_test_verdict", None)
    try:
        return str(getattr(method(), "state", "")) if callable(method) else ""
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
        logger.warning("the required test result is unavailable for the completion notice: %s", type(error).__name__)
        return ""


def _refused_earlier_files(runtime: object, decision: object) -> bool:
    """Say whether a refusal was recorded for files that have changed since."""
    recorded = getattr(getattr(decision, "basis", None), "binding_digest", None)
    binding = getattr(runtime, "binding", None)
    if not recorded or not callable(binding):
        return False
    from kernel_verdict import CompletionBasis
    try:
        return CompletionBasis.capture(None, binding()).binding_digest != recorded
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
        logger.warning("the files of a refusal cannot be compared for the completion notice: %s", type(error).__name__)
        return False


def _notice_code(runtime: object, decision: object, finding: Mapping[str, object]) -> str:
    """Name why completion is refused, as the current test results show it.

    A finding follows the bookkeeping of the completion gate, and a decision is as old as the last
    refused ``done``. Neither says what the tests report now. The evidence block in the same request
    does, so a reason about test evidence must follow the same results or be left out. A reported
    failure is left out only if it was a refusal of earlier files. Any other failure may be one that
    the required tests do not show, and hiding it would hide something true.
    """
    if finding.get("code"):
        reasons = [finding["code"]]
    else:
        reasons = list(getattr(decision, "reason_codes", ()) or ()) or ["COMPLETION_REFUSED"]
    codes = [_text(reason, 100).upper() for reason in reasons]
    detail = _text(finding.get("detail"), 240).upper()
    state = _required_test_state(runtime)
    if state not in {"SATISFIED", "VIOLATED"}:
        return "STALE_EVIDENCE" if "STALE" in codes[0] or "STALE" in detail else codes[0]
    for code in codes:
        if code not in _TEST_EVIDENCE_CODES:
            return code
        if state == "VIOLATED":
            return "TESTS_RED"
        if code == "TESTS_RED" and (finding.get("code") or not _refused_earlier_files(runtime, decision)):
            return code
    return ""


def render(runtime: object, decision: object, tools: object) -> str:
    if not enabled():
        return ""
    finding = _finding(runtime)
    if not finding and (decision is None or getattr(decision, "accepted", False)):
        return ""
    code = _notice_code(runtime, decision, finding)
    if not code:
        return ""
    item = _stale_item(runtime, decision, finding)
    action = _refresh_action(finding, tools)
    text = (f"{START}\ncode={code}; stale item={item}; available refresh action={action}\n{END}")
    encoded = text.encode("utf-8")
    if len(encoded) <= MAX_BYTES:
        return text
    suffix = f"; available refresh action={action}\n{END}".encode("utf-8")
    prefix = f"{START}\ncode={code}; stale item=".encode("utf-8")
    room = max(0, MAX_BYTES - len(prefix) - len(suffix))
    item_bytes = item.encode("utf-8")[:room]
    return (prefix + item_bytes + suffix).decode("utf-8", "ignore")


def queue_on_wire(runtime: object, tools: object, *, request_id: str) -> None:
    """Queue the explanation once when assembling a solver request."""
    if getattr(runtime, "_refusal_compact_queued_request_id", None) == request_id:
        return
    decision = getattr(runtime, "_last_completion_decision", None)
    panel = render(runtime, decision, tools)
    if not panel:
        return
    from kernel_wire_delivery import carry

    # The shared header can survive without the explanation or occur in old history.
    # Require the complete bounded panel when the carrier settles the wire bytes.
    carry("refusal_compact", panel, marker=panel, request_id=request_id)
    runtime._refusal_compact_queued_request_id = request_id
    runtime.journal.emit("refusal_compact_rendered", producer="kernel_refusal_compact",
                         request_id=request_id, content_bytes=len(panel.encode("utf-8")),
                         dispatch=False)


__all__ = [
    "END", "EVIDENCE_END", "EVIDENCE_MAX_BYTES", "EVIDENCE_START", "MAX_BYTES",
    "MODE_ENV", "START", "append_evidence_pin", "enabled", "mode", "queue_on_wire",
    "render", "render_evidence_pin",
]
