"""Exclusive, restartable audit writer for the continuation executive.

Explicit construction only: baseline AuditJournal remains unchanged. The hash
chain detects inconsistent records, not malicious rewriting of a whole journal.
A trusted expected_head is needed to detect a consistently truncated suffix.
Unanchored reopening requires an explicit recovery-only opt-in.
"""
from __future__ import annotations

import ast
import contextvars
import copy
import fcntl
import hashlib
import io
import inspect
import json
import os
import re
import stat
import threading
import time
import tokenize
import uuid
import weakref
from collections import OrderedDict, deque
from dataclasses import dataclass
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

from kernel_continuation_menu_authority import EDIT_TOOLS

import kernel_measurement
from kernel_measurement import (
    AuditJournal, HostSpanRecorder, JOURNAL_BLOB_THRESHOLD_BYTES, canonical_bytes, digest,
    exact_deepcopy,
    externalize_journal_fields, startup_pilot_enabled, profile_host_span, profiled_journal_span,
    resolve_journal_blob_refs, host_span_profiles_enabled,
    _runtime_stateframe_mode_snapshot,
)

FORMAT = "continuation-journal/1"
MAX_RECORD_BYTES = 16 * 1024 * 1024
MEMBOUND_ENV = "SF_LAB_RECORD_CACHE"
RECORD_CACHE_LIMIT = 2048
RECORD_CACHE_BYTE_LIMIT = 512 * 1024
REPLAY_ROW_CACHE_BYTE_LIMIT = 64 * 1024 * 1024
RECORD_SUFFIX_CACHE_LIMIT = 16
RECORD_SUFFIX_CACHE_BYTE_LIMIT = 1024 * 1024
MAX_FRAMEFIT_RECEIPT_RECORDS = 1024
MAX_FRAMEFIT_RECEIPT_FIELD_CHARS = 1024
# Pure telemetry whose loss cannot change a resume decision, so its fsync may wait for the next durable
# boundary. These kinds are in kernel_continuation_restart.DOCUMENTED_REJECT (a post-checkpoint tail row
# of this kind makes resume refuse), so they are deferred only until the first continuation_worker_checkpoint
# row exists in the journal: before one, restart has no checkpoint tail to classify. After it, every row
# is fsynced before emit() returns. journal_observer_failed is never deferred (restart fail-closes on it).
GROUP_COMMIT_ENV = "SF_JOURNAL_GROUP_COMMIT"
BATCHABLE_TELEMETRY_KINDS = frozenset({"turn_timing", "action_envelope_metrics"})
CHECKPOINT_KIND = "continuation_worker_checkpoint"
_OBSERVER_FAILURE_KIND = "journal_observer_failed"
_OBSERVER_FAILURE_DETAIL_LIMIT = 20
_OBSERVER_FAILURE_TEXT_FIELDS = ("subscriber", "event_kind", "error_type", "error")
_OBSERVER_FAILURE_INTENT = ".journal-observer-report"
_OBSERVER_FAILURE_INTENT_LIMIT = _OBSERVER_FAILURE_DETAIL_LIMIT * (
    len(_OBSERVER_FAILURE_TEXT_FIELDS) * JOURNAL_BLOB_THRESHOLD_BYTES + 1024)
# One journal kind per check execution. A re-record that dedup suppresses writes no check_receipt row, so it
# journals CHECK_RECEIPT_UNCHANGED instead (emitted only in dedup "on" mode; off-mode bytes never change).
CHECK_RECEIPT_UNCHANGED_KIND = "check_receipt_unchanged"
CHECK_EXECUTION_KINDS = frozenset({"check_receipt", CHECK_RECEIPT_UNCHANGED_KIND})
FRAMEFIT5_JOURNAL_ORIGIN_ENV = "STATEFRAME_FRAMEFIT5_JOURNAL_ORIGIN"
_HOST_EVENT_SPAN_PAIRS = (
    ("runtime_snapshot_to_organ_wiring", "runtime_mode_snapshot",
     "organ_wiring_state", None),
    ("environment_observation_to_tokenlab_ledger", "environment_observation_changed",
     "tokenlab_v22_unified_ledger", "prepare"),
    ("outline_parser_to_census_outcome", "outline_parser_capability",
     "callsite_census_outcome", "callsite_census_prepare_request"),
    ("mechanism_notice_to_source_closure", "v46_mechanism_notice_rendered",
     "request_source_closure", "prepare"),
    ("continuation_projection_to_tool_menu", "continuation_menu_projection",
     "tool_menu_composed", "prepare"),
    ("unified_ledger_to_decision_cache", "tokenlab_v22_unified_ledger",
     "decision_cache_render", "prepare"),
)
_WARM_HOST_EVENT_SPAN_PAIRS = (
    ("frame_series_restrictions_to_tool_menu", "frame_series_restrictions",
     "tool_menu_composed", "tool_menu_composition"),
    ("readiness_menu_to_green_lock_authority", "readiness_menu_projected",
     "green_lock_menu_authority", "prepare"),
    ("vacuity_verdict_to_tokenlab_ledger", "vacuity_verdict",
     "tokenlab_v22_unified_ledger", "rulebook_mechanism_render"),
)


def framefit5_journal_origin_mode(environ: Mapping[str, str] | None = None) -> str:
    """Select receipt identity behavior; malformed or missing config stays legacy-off."""
    source = os.environ if environ is None else environ
    value = (source.get(FRAMEFIT5_JOURNAL_ORIGIN_ENV, "off") or "off").strip().lower()
    return value if value in {"off", "shadow", "on"} else "off"


def _is_observer_failure_overflow(record: Mapping[str, object]) -> bool:
    return record.get("kind") == _OBSERVER_FAILURE_KIND and "dropped_count" in record


def _observer_failure_message(error: Exception) -> str:
    # Filesystem errors may include surrogate-escaped filename bytes.
    return str(error)[:200].encode("utf-8", errors="backslashreplace").decode("utf-8")[:200]


RESERVED = frozenset({
    "schema", "kind", "run_id", "task_id", "event_id", "sequence",
    "timestamp_ns", "journal_format", "previous_hash", "record_hash",
})

_RECEIPT_KINDS = frozenset({
    "action_receipt", "action_receipt_amended", "action_outcome_closed",
    "completed_action", "observation_committed", "test_subprocess_completed",
    "completion_certification", "host_obligation_check", "host_repair_check",
    "observation_probe_completed",
})
_RECEIPT_REF_KEYS = frozenset({
    "receipt_id", "reference", "event_id", "record_id", "step_record_id",
    "verification_id", "test_receipt_id",
})


@dataclass(frozen=True, slots=True)
class ReceiptCursor:
    """Cursor over the durable journal sequence and derived receipt generation."""

    sequence: int
    generation: int


def _receipt_refs_from_record(record: Mapping[str, object]) -> tuple[str, ...]:
    if record.get("kind") not in _RECEIPT_KINDS:
        return ()
    found: list[str] = []

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key in _RECEIPT_REF_KEYS and isinstance(item, str) and item.strip():
                    found.append(item.strip())
                elif key == "receipt_ids" and isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                    for ref in item:
                        if isinstance(ref, str) and ref.strip():
                            found.append(ref.strip())
                elif isinstance(item, (Mapping, list, tuple)):
                    visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(record)
    unique: list[str] = []
    seen: set[str] = set()
    for ref in found:
        if ref not in seen:
            seen.add(ref)
            unique.append(ref)
    return tuple(unique)


def journal_safe_fields(payload: Mapping[str, object]) -> dict[str, object]:
    """Copy of ``payload`` with journal-RESERVED keys renamed to ``receipt_<key>``.

    10-05 L109: receipts carrying ``schema``/``task_id`` were splatted into ``emit`` and
    every live task died before its first request.  Call sites that forward a dict they
    do not own wrap it here (the emit boundary); the source dict is never mutated.
    Guard: the reserved-event-field regression checks.
    """
    return {(f"receipt_{key}" if key in RESERVED else key): value for key, value in dict(payload).items()}


class JournalError(RuntimeError):
    """An unsafe journal must not authorize another action."""


_BLOCKER_ACTION_KINDS = frozenset({
    # ``action_outcome_closed`` is the authoritative per-action observation.
    # ``action_receipt`` and ``native_batch_action_closed`` mirror that outcome
    # and would otherwise double-count one action in a native batch.
    "action_outcome_closed",
})


def _blocker_text(record: Mapping[str, object]) -> str | None:
    """Extract one host-facing refusal from an arbitrary audit event."""
    candidates = []
    nested = record.get("record")
    if isinstance(nested, Mapping):
        candidates.append(nested.get("observation"))
    receipt = record.get("receipt")
    if isinstance(receipt, Mapping):
        candidates.append(receipt.get("detail"))
    candidates.extend((record.get("observation"), record.get("detail")))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _continuation_state_marker(record: Mapping[str, object]) -> tuple | None:
    """Return a stable replay marker for continuation state, when present.

    Measurement journals contain many presentation events between actions.  The
    invariant is about a scheduler state that did not move, not about those
    renders, so only durable continuation state/transition markers participate.
    """
    kind = record.get("kind")
    if kind == "continuation_transition":
        return ("transition", record.get("after_hash"), record.get("sequence"))
    if kind == "continuation_stranded":
        unresolved_effects = record.get("unresolved_effects")
        if isinstance(unresolved_effects, list):
            unresolved_effects = tuple(unresolved_effects)
        return ("stranded", record.get("continuation_id"),
                record.get("state_revision"), unresolved_effects)
    if kind == "continuation_worker_stopped":
        state = record.get("state")
        return ("stopped", digest(state) if state is not None else None)
    if kind == "continuation_context":
        state = record.get("continuation_state")
        if state is not None:
            return ("context", digest(state))
    return None


def scan_repeated_blockers(path: str | os.PathLike[str], *, minimum: int = 5) -> list[dict]:
    """Replay an events.jsonl and report a stuck identical blocker.

    A finding requires ``minimum`` consecutive action outcomes carrying exactly
    the same blocker text while the last durable continuation-state marker and
    the action bindings remain unchanged.  This is intentionally a pure file
    reader: it does not open a live journal, acquire a writer lease, or mutate
    the evidence it is checking.
    """
    if type(minimum) is not int or minimum < 2:
        raise ValueError("minimum must be an integer >= 2")
    journal_path = Path(path)
    state_marker = None
    previous: tuple[str, tuple, str] | None = None
    streak: list[dict] = []
    findings: list[dict] = []

    def flush() -> None:
        nonlocal streak
        if len(streak) >= minimum:
            findings.append({
                "blocker": streak[0]["blocker"],
                "count": len(streak),
                "first_event_id": streak[0]["event_id"],
                "last_event_id": streak[-1]["event_id"],
                "event_ids": [item["event_id"] for item in streak],
                "state": streak[0]["state"],
            })
        streak = []

    blob_cache: dict[str, object] = {}
    from kernel_measurement import open_journal
    with open_journal(journal_path) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (TypeError, ValueError, UnicodeError) as error:
                raise ValueError(f"invalid JSON at {journal_path}:{line_number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"journal event must be an object at {journal_path}:{line_number}")
            record = resolve_journal_blob_refs(record, journal_path, blob_cache)
            if not isinstance(record, dict):
                raise ValueError(f"journal event must resolve to an object at {journal_path}:{line_number}")
            marker = _continuation_state_marker(record)
            if marker is not None:
                state_marker = marker
            if record.get("kind") not in _BLOCKER_ACTION_KINDS:
                continue
            blocker = _blocker_text(record)
            if blocker is None:
                flush()
                previous = None
                continue
            nested = record.get("record")
            if isinstance(nested, Mapping):
                before = nested.get("before_binding")
                after = nested.get("after_binding")
                action_state = digest({"before": before, "after": after,
                                       "changes": nested.get("changes")})
            else:
                action_state = digest({"before": record.get("before_binding"),
                                       "after": record.get("after_binding"),
                                       "changes": record.get("changes")})
            state = (state_marker, action_state)
            current = {"blocker": blocker, "event_id": record.get("event_id", f"line:{line_number}"),
                       "state": state}
            key = (blocker, state, str(record.get("kind")))
            if previous is None or previous[:2] != key[:2]:
                flush()
                streak = [current]
            else:
                streak.append(current)
            previous = key
    flush()
    exact_event_ids = {
        event_id for finding in findings for event_id in finding.get("event_ids", ())
    }
    findings.extend(
        finding for finding in _scan_blocker_cycles(journal_path, minimum=minimum)
        if not exact_event_ids.intersection(finding.get("event_ids", ()))
    )
    return findings


def _action_record(record: Mapping[str, object]) -> Mapping[str, object]:
    nested = record.get("record")
    return nested if isinstance(nested, Mapping) else record


def _action_state(record: Mapping[str, object]) -> str:
    nested = _action_record(record)
    return digest({"before": nested.get("before_binding"),
                   "after": nested.get("after_binding"),
                   "changes": nested.get("changes")})


def _load_scanner_records(path: str | os.PathLike[str]) -> list[dict]:
    journal_path = Path(path)
    records: list[dict] = []
    blob_cache: dict[str, object] = {}
    from kernel_measurement import open_journal
    with open_journal(journal_path) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (TypeError, ValueError, UnicodeError) as error:
                raise ValueError(f"invalid JSON at {journal_path}:{line_number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"journal event must be an object at {journal_path}:{line_number}")
            record = resolve_journal_blob_refs(record, journal_path, blob_cache)
            if not isinstance(record, dict):
                raise ValueError(f"journal event must resolve to an object at {journal_path}:{line_number}")
            records.append(record)
    return records


_CYCLE_RESULTS = frozenset({
    "REFUSED", "REFUSED_PREDISPATCH", "CHALLENGED", "BLOCKED", "STALLED",
    "REUSED_VERIFICATION",
})


def _cycle_token(record: Mapping[str, object]) -> tuple[str, str, str] | None:
    if record.get("kind") not in _BLOCKER_ACTION_KINDS:
        return None
    nested = _action_record(record)
    result = str(nested.get("result", nested.get("status", ""))).upper()
    if result not in _CYCLE_RESULTS:
        return None
    blocker = _blocker_text(record) or result
    return (str(nested.get("tool", "")), result, blocker)


def _cycle_finding(items: list[dict], *, start: int, end: int, period: int,
                   action_state: str) -> dict:
    selected = items[start:end]
    tokens = [item["token"] for item in selected]
    cycle = [tokens[index][1] + ":" + tokens[index][0]
             for index in range(period)]
    return {
        "pattern": "cycle",
        "period": period,
        "cycle": cycle,
        "blockers": [tokens[index][2] for index in range(period)],
        "blocker": tokens[0][2],
        "count": len(selected),
        "first_event_id": selected[0]["event_id"],
        "last_event_id": selected[-1]["event_id"],
        "event_ids": [item["event_id"] for item in selected],
        # Unlike the exact scanner's state tuple, this pass intentionally
        # omits the changing transition marker and retains the stable action
        # binding that proves the cycle did not make product progress.
        "state": (None, action_state),
    }


def _scan_blocker_cycles(path: str | os.PathLike[str], *, minimum: int) -> list[dict]:
    """Find alternating refusal/reuse cycles with periods two through four."""
    records = _load_scanner_records(path)
    findings: list[dict] = []
    segment: list[dict] = []

    def flush() -> None:
        nonlocal segment
        if len(segment) < minimum:
            segment = []
            return
        # A segment can contain a short prefix before the repeating cycle. Try
        # every start and retain the longest candidate, preferring lower period.
        candidates: list[tuple[int, int, int]] = []
        for start in range(len(segment)):
            for period in range(2, 5):
                if start + max(minimum, 2 * period) > len(segment):
                    continue
                end = start + period
                while end < len(segment) and segment[end]["token"] == segment[
                        start + ((end - start) % period)]["token"]:
                    end += 1
                count = end - start
                if count >= minimum and len({item["token"] for item in segment[start:end]}) > 1:
                    candidates.append((count, -period, start))
        if candidates:
            count, negative_period, start = max(candidates)
            period = -negative_period
            findings.append(_cycle_finding(
                segment, start=start, end=start + count, period=period,
                action_state=segment[start]["action_state"]))
        segment = []

    for record in records:
        if record.get("kind") not in _BLOCKER_ACTION_KINDS:
            continue
        token = _cycle_token(record)
        if token is None:
            flush()
            continue
        action_state = _action_state(record)
        if segment and action_state != segment[-1]["action_state"]:
            flush()
        segment.append({
            "token": token,
            "action_state": action_state,
            "event_id": record.get("event_id", f"record:{len(segment)}"),
        })
    flush()
    return findings


_REFUSAL_RESULTS = frozenset({
    "REFUSED", "REFUSED_PREDISPATCH", "CHALLENGED", "BLOCKED", "STALLED",
})
_EDIT_TOOL_NAMES = EDIT_TOOLS | frozenset({"replace_module", "write", "replace"})
_SOURCE_MARKER_RE = re.compile(
    r"\[(?:Working|Current) source:\s*([^\]]+)\]\s*\n?(.*?)(?=\n\[(?:Working|Current|Retained) source:|\n\[StateFrame\]|\Z)",
    re.DOTALL,
)
_TARGET_RE = re.compile(
    r"\b(?:target|file)\s+(?:is\s+)?(?:[A-Za-z_][\w.]*\s+in\s+)?([A-Za-z0-9_.\-/]+\.py)\b",
    re.IGNORECASE,
)


def _message_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if isinstance(value.get("content"), (str, Mapping, list, tuple)):
            return _message_text(value.get("content"))
        if value.get("text") is not None:
            return str(value.get("text"))
        return " ".join(_message_text(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return "\n".join(_message_text(item) for item in value)
    return "" if value is None else str(value)


def _request_text(request: Mapping[str, object] | None) -> str:
    if not isinstance(request, Mapping):
        return ""
    messages = request.get("messages", request.get("request", ()))
    return _message_text(messages)


def _request_tools(request: Mapping[str, object] | None) -> list[Mapping[str, object]]:
    if not isinstance(request, Mapping):
        return []
    tools = request.get("tools", ())
    return [item for item in tools if isinstance(item, Mapping)] \
        if isinstance(tools, Sequence) and not isinstance(tools, (str, bytes)) else []


def _normal_path(value: object) -> str:
    return str(value).replace("\\", "/").strip().lstrip("./")


def _named_file(refusal: Mapping[str, object], request: Mapping[str, object] | None) -> str | None:
    text = _request_text(request)
    matches = _TARGET_RE.findall(text)
    for match in matches:
        candidate = _normal_path(match)
        if candidate and not candidate.startswith(("test/", "tests/")):
            return candidate
    for match in _SOURCE_MARKER_RE.finditer(text):
        candidate = _normal_path(match.group(1))
        if candidate:
            return candidate
    nested = _action_record(refusal)
    parameters = nested.get("action_parameters", {})
    if isinstance(parameters, Mapping):
        for key in ("path", "file_path", "target_path", "file", "target"):
            candidate = _normal_path(parameters.get(key, ""))
            if candidate and not candidate.startswith(("test/", "tests/")):
                return candidate
    return None


def _has_gap_text(text: str) -> bool:
    import re
    return bool(re.search(
        r"\b(?:gap|open obligation|unresolved|unmet|missing|stale|counterexample|"
        r"refus(?:e|ed|al)|required work|incomplete|no_tests)\b",
        text, re.IGNORECASE,
    ))


def _has_witness(text: str) -> bool:
    import re
    return bool(re.search(
        r"\b(?:witness|evidence|traceback|assert(?:ion)?error|pytest exit|"
        r"counterexample|expected|observed|keyerror|receipt|source metadata)\b",
        text, re.IGNORECASE,
    ))


def _has_current_source(text: str, named_file: str | None) -> bool:
    if not named_file:
        return False
    for match in _SOURCE_MARKER_RE.finditer(text):
        if _normal_path(match.group(1)) == named_file and match.group(2).strip():
            return True
    return False


def _edit_allows_file(request: Mapping[str, object] | None, named_file: str | None) -> bool:
    if not named_file:
        return False
    for tool in _request_tools(request):
        function = tool.get("function")
        if not isinstance(function, Mapping):
            continue
        name = str(function.get("name", "")).lower()
        if name not in _EDIT_TOOL_NAMES:
            continue
        description = str(function.get("description", ""))
        lowered_description = description.lower()
        if (name == "edit" and "only the entry function" in lowered_description
                and named_file not in description):
            continue
        parameters = function.get("parameters", {})
        if not isinstance(parameters, Mapping):
            return True
        properties = parameters.get("properties", {})
        path_property = properties.get("path") if isinstance(properties, Mapping) else None
        if not isinstance(path_property, Mapping):
            return True
        enum = path_property.get("enum")
        if isinstance(enum, Sequence) and not isinstance(enum, (str, bytes)):
            if named_file in {_normal_path(item) for item in enum}:
                return True
            continue
        # A free path parameter is an affordance for the named current file;
        # the serialized source block supplies the target binding context.
        return True
    return False


def audit_serialized_requests(path: str | os.PathLike[str]) -> list[dict]:
    """Audit the request immediately following every serialized refusal.

    This is an offline harness scanner.  It reports presence/absence only; it
    never treats a prompt claim as proof that source bytes or an edit route
    were actually available.
    """
    records = _load_scanner_records(path)
    requests = [
        (index, record) for index, record in enumerate(records)
        if record.get("kind") == "request_prepared"
    ]
    findings: list[dict] = []
    for index, refusal in enumerate(records):
        if refusal.get("kind") not in _BLOCKER_ACTION_KINDS:
            continue
        nested = _action_record(refusal)
        result = str(nested.get("result", nested.get("status", ""))).upper()
        if result not in _REFUSAL_RESULTS and not result.startswith("REFUSED"):
            continue
        next_request = next((record for request_index, record in requests
                             if request_index > index), None)
        text = _request_text(next_request)
        named_file = _named_file(refusal, next_request)
        gap_text = _has_gap_text(text)
        witness = _has_witness(text)
        current_source = _has_current_source(text, named_file)
        edit_tool = _edit_allows_file(next_request, named_file)
        row = {
            "refusal_event_id": refusal.get("event_id", f"record:{index}"),
            "next_request_event_id": (next_request.get("event_id")
                                       if isinstance(next_request, Mapping) else None),
            "named_file": named_file,
            "gap_text": gap_text,
            "next_request_gap_text": gap_text,
            "witness": witness,
            "next_request_witness": witness,
            "current_source": current_source,
            "current_source_bytes": current_source,
            "edit_tool": edit_tool,
            "edit_tool_allows_file": edit_tool,
        }
        findings.append(row)
    return findings




_PUBLICATION_INTENT = ".journal-publication"
_PUBLICATION_SWITCH = "STATEFRAME_TURN_ATOMIC_PUBLICATION"


def _recover_publication(path: Path, fd: int) -> None:
    """Recover a marked append under the writer lease."""
    intent = path.parent / _PUBLICATION_INTENT
    try:
        with os.fdopen(os.open(intent, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise JournalError("journal publication intent is not a regular file")
            raw = stream.read(1025)
    except FileNotFoundError:
        return
    complete_row = False
    try:
        size, start, tail_hash, *pending_row = json.loads(raw)
        file_size = os.fstat(fd).st_size
        if (len(raw) > 1024 or type(size) is not int or type(start) is not int
                or not 0 <= start < size <= file_size
                or size - start > MAX_RECORD_BYTES or not isinstance(tail_hash, str)):
            raise ValueError("invalid rollback span")
        tail = os.pread(fd, size - start, start)
        if (len(tail) != size - start
                or hashlib.sha256(tail).hexdigest() != tail_hash):
            raise ValueError("journal rollback prefix does not match")
        if pending_row:
            row_size, row_hash = pending_row
            suffix_size = file_size - size
            if (type(row_size) is not int or not 1 <= row_size <= MAX_RECORD_BYTES
                    or suffix_size > row_size or not isinstance(row_hash, str)
                    or re.fullmatch(r"[0-9a-f]{64}", row_hash) is None):
                raise ValueError("invalid pending journal row")
            suffix = os.pread(fd, suffix_size, size)
            if len(suffix) != suffix_size:
                raise ValueError("pending journal row changed")
            complete_row = suffix_size == row_size
            if complete_row:
                if hashlib.sha256(suffix).hexdigest() != row_hash:
                    raise ValueError("pending journal row does not match")
            elif b"\n" in suffix:
                raise ValueError("short pending journal row contains a line break")
    except (ValueError, TypeError) as error:
        raise JournalError("invalid journal publication intent") from error
    if not complete_row:
        os.ftruncate(fd, size)
    os.fsync(fd)
    intent.unlink()
    _sync_directory(path.parent)


def recover_publication_mirror(path: Path) -> None:
    """Repair pending appends and reports before a stopped journal is archived."""
    if os.path.lexists(path.parent / _OBSERVER_FAILURE_INTENT):
        ContinuationJournal._recover_observer_failure_mirror(path)
        return
    if not os.path.lexists(path.parent / _PUBLICATION_INTENT):
        return
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise JournalError("journal is not a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _recover_publication(path, fd)
    finally:
        os.close(fd)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass
class _ObserverFailureReport:
    base_sequence: int
    base_head: str
    details: list[dict[str, object]]
    overflow: tuple[int, int, int] | None

    def detail(self, index: int, journal_path: Path) -> dict[str, object]:
        try:
            value = resolve_journal_blob_refs(self.details[index], journal_path)
        except (OSError, ValueError) as error:
            raise JournalError("invalid pending observer failure detail") from error
        if not isinstance(value, dict) or any(
                not isinstance(value.get(key), str) for key in _OBSERVER_FAILURE_TEXT_FIELDS):
            raise JournalError("invalid pending observer failure detail")
        return value

    def summary(self) -> dict[str, int] | None:
        if self.overflow is None:
            return None
        first, last, count = self.overflow
        return {"first_event_sequence": first, "last_event_sequence": last, "dropped_count": count}

    def save(self, path: Path) -> None:
        if __package__:
            from .kernel_turn_publication import atomic_file
        else:
            from kernel_turn_publication import atomic_file

        payload = canonical_bytes([self.base_sequence, self.base_head, self.details, self.overflow])
        if len(payload) > _OBSERVER_FAILURE_INTENT_LIMIT:
            raise JournalError("observer failure report exceeds limit")
        atomic_file(path, payload)

    @classmethod
    def load(cls, path: Path, head_sequence: int) -> _ObserverFailureReport | None:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        try:
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size > _OBSERVER_FAILURE_INTENT_LIMIT:
                    raise ValueError("invalid report file")
                raw = stream.read(info.st_size + 1)
                if len(raw) != info.st_size:
                    raise ValueError("changed report file")
            base, head, details, stored_overflow = json.loads(raw)
            if (type(base) is not int or not 1 <= base <= head_sequence
                    or not isinstance(head, str) or not isinstance(details, list)
                    or not details or len(details) > _OBSERVER_FAILURE_DETAIL_LIMIT):
                raise ValueError("invalid report base or detail count")
            for detail in details:
                if (not isinstance(detail, dict) or len(detail) != len(_OBSERVER_FAILURE_TEXT_FIELDS) + 1
                        or any(not isinstance(detail.get(key), (str, dict))
                               for key in _OBSERVER_FAILURE_TEXT_FIELDS)
                        or type(detail.get("event_sequence")) is not int
                        or not 1 <= detail["event_sequence"] <= base):
                    raise ValueError("invalid failure detail")
            overflow = None
            if stored_overflow is not None:
                first, last, count = stored_overflow
                if (any(type(value) is not int for value in (first, last, count))
                        or not 1 <= first <= last <= head_sequence or count < 1):
                    raise ValueError("invalid failure summary")
                overflow = first, last, count
            return cls(base, head, details, overflow)
        except (TypeError, ValueError, RecursionError) as error:
            raise JournalError("invalid pending observer failure report") from error


class _ReplayBlobCache(OrderedDict):
    """LRU bounded by verified logical bytes and entries, local to one read pass."""

    def __init__(self, byte_limit: int = 1024 * 1024, entry_limit: int = 2048):
        super().__init__()
        self.byte_limit = byte_limit
        self.entry_limit = entry_limit
        self.bytes = 0

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        if key in self:
            self.bytes -= super().pop(key)[0]
        size = value[0]
        if size > self.byte_limit:
            return
        super().__setitem__(key, value)
        self.bytes += size
        while self.bytes > self.byte_limit or len(self) > self.entry_limit:
            _, removed = self.popitem(last=False)
            self.bytes -= removed[0]


class _WeakObserver:
    """Journal-side handle on a bound observer that must not keep its owner alive.

    A per-request meter subscribes once per request; a strong reference would pin
    every meter, and its fanout cost, for the whole run. Delivery to a collected
    owner is a no-op and its subscription is reaped at the next journal boundary.
    """

    __slots__ = ("owner", "method")

    def __init__(self, owner: weakref.ref, method: str) -> None:
        self.owner = owner
        self.method = method

    def __call__(self, record: dict) -> None:
        owner = self.owner()
        if owner is not None:
            getattr(owner, self.method)(record)


class _ReplayIndex:
    """Verified durable prefix of one writer plus a kind -> sequences map.

    The digest covers the exact journal bytes [0, size). A later replay re-proves
    that prefix by hashing its bytes (C speed) and decodes only rows appended
    since, instead of parsing and blob-resolving every row. Process-local derived
    data: never checkpointed, rebuilt by the first replay after a restore.
    """

    __slots__ = ("through", "size", "digest", "kinds", "rows", "row_bytes")

    def __init__(self) -> None:
        self.through = 0
        self.size = 0
        self.digest = hashlib.sha256(b"").digest()
        self.kinds: dict[str, list[int]] = {}
        # sequence -> (hydrated row, blob file signatures, logical bytes). A row is
        # only reused while its line is inside the re-proven prefix and every blob
        # file it depends on still has the stat identity it had when verified.
        self.rows: OrderedDict[int, tuple[dict, tuple, int]] = OrderedDict()
        self.row_bytes = 0


@dataclass(frozen=True)
class _WriterRow:
    offset: int
    line: bytes
    envelope: dict
    logical_size: int


class _WriterRows:
    """Bounded stored envelopes and their exact bytes for a fresh writer."""

    def __init__(self) -> None:
        self.rows: deque[_WriterRow] = deque()
        self.size = 0

    def append(self, row: _WriterRow) -> None:
        self.rows.append(row)
        self.size += len(row.line)
        while len(self.rows) > RECORD_CACHE_LIMIT or self.size > RECORD_CACHE_BYTE_LIMIT:
            self.size -= len(self.rows.popleft().line)


# The checkpoint codec snapshots journal attributes. A new journal instance
# must validate its durable input before using any attempt-local writer data.
_STARTUP_WRITER_ROWS = None
_STARTUP_WRITER_ROWS_LOCK = threading.Lock()


def _verified_writer_rows(journal: ContinuationJournal, first: int = 1,
                          last: int | None = None) -> tuple[_WriterRow, ...]:
    if _STARTUP_WRITER_ROWS is None:
        return ()
    view = _STARTUP_WRITER_ROWS.get(journal)
    if (view is None or not view.rows or journal._replaying
            or getattr(journal, "_observing_publication", False)
            or hasattr(journal, "_publication_batch")):
        return ()
    journal.assert_owner()
    oldest, newest = view.rows[0], view.rows[-1]
    oldest_sequence = oldest.envelope["sequence"]
    last = journal._sequence if last is None else last
    if (first < oldest_sequence or last < first or last > journal._sequence
            or newest.envelope["sequence"] != journal._sequence
            or newest.envelope["record_hash"] != journal._head
            or len(journal._record_offsets) != journal._sequence
            or len(journal._record_hashes) != journal._sequence
            or oldest.offset + view.size != journal._size):
        return ()
    rows = tuple(islice(view.rows, first - oldest_sequence, last - oldest_sequence + 1))
    start, end = rows[0], rows[-1]
    previous = journal._record_hashes[first - 2] if first > 1 else None
    if (start.offset != journal._record_offsets[first - 1]
            or start.envelope["previous_hash"] != previous
            or end.offset != journal._record_offsets[last - 1]
            or end.envelope["record_hash"] != journal._record_hashes[last - 1]):
        return ()
    expected = b"".join(row.line for row in rows) if len(rows) > 1 else start.line
    try:
        exact = os.pread(journal._fd, len(expected), start.offset)
    except OSError:
        exact = None
    journal.assert_owner()
    if exact != expected:
        _STARTUP_WRITER_ROWS.pop(journal, None)
        return ()
    return rows


class _CachedRecordView(Sequence[dict]):
    """A fixed journal prefix; hydrate and detach only rows actually read."""

    def __init__(self, journal: ContinuationJournal, sequence: int, head: str | None):
        self._journal = journal
        self._sequence = sequence
        self._head = head

    def __len__(self) -> int:
        return self._sequence

    def __iter__(self) -> Iterator[dict]:
        return self._iter_range(0, self._sequence)

    def _iter_range(self, start: int, stop: int) -> Iterator[dict]:
        journal = self._journal
        with journal._lock:
            journal.assert_owner()
            if hasattr(journal, "_record_offsets"):
                journal._ensure_record_index()
                if (journal._sequence < self._sequence or (self._sequence
                        and journal._record_hashes[self._sequence - 1] != self._head)):
                    raise JournalError("cached journal prefix changed")
                yield from journal._record_range(start, stop)
            else:
                yield from (self[index] for index in range(start, stop))

    def __getitem__(self, index: int | slice) -> dict | tuple[dict, ...]:
        if isinstance(index, slice):
            start, stop, step = index.indices(self._sequence)
            if step == 1:
                return tuple(self._iter_range(start, stop))
            return tuple(self[position] for position in range(*index.indices(self._sequence)))
        if not isinstance(index, int):
            raise TypeError("journal record index must be an integer or slice")
        if index < 0:
            index += self._sequence
        if index < 0 or index >= self._sequence:
            raise IndexError("journal record index out of range")
        journal = self._journal
        with journal._lock:
            journal.assert_owner()
            if hasattr(journal, "_record_offsets"):
                ContinuationJournal._ensure_record_index(journal)
                if (journal._sequence < self._sequence
                        or journal._record_hashes[self._sequence - 1] != self._head):
                    raise JournalError("cached journal prefix changed")
            cache_start = getattr(journal, "_record_cache_start", 0)
            cache_index = index - cache_start
            if 0 <= cache_index < len(journal._record_cache):
                return copy.deepcopy(journal._record_cache[cache_index])
            return ContinuationJournal._indexed_record(journal, index + 1)


class ContinuationJournal(AuditJournal):
    """Hold a cooperative POSIX writer lease until close/process termination.

    Resume validates the complete journal before appending an ownership event.
    assert_owner proves storage ownership ONLY, not permission to execute work.
    An executive must separately reconstruct/reconcile outstanding intentions
    before authorizing effects, even when a trusted head matches. This class
    does not execute, authorize or retry effects.
    """

    def __init__(self, parent: Path, task_id: str, manifest: Mapping[str, object]):
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be nonempty")
        # Validate/clone before creating anything.
        frozen_manifest = json.loads(canonical_bytes(dict(manifest)))
        parent = Path(parent)
        if not parent.is_dir():
            raise ValueError("journal parent must already exist")
        run_id = uuid.uuid4().hex
        run_dir = parent / run_id
        run_dir.mkdir(mode=0o700)
        self._initialize(run_dir / "events.jsonl")
        self._capacity_context_limits: dict[str, int] = {}
        try:
            self._open(create=True)
            self.run_id, self.task_id = run_id, task_id
            from kernel_wire_identity import bind_wire_task_identity
            bind_wire_task_identity(task_id)
            self.manifest = frozen_manifest
            self.config_hash = digest(self.manifest)
            self._start_cold_start_host_span()
            self.emit("run_started", manifest=self.manifest, config_hash=self.config_hash)
            self.emit(
                "runtime_mode_snapshot", producer="kernel_measurement",
                modes=_runtime_stateframe_mode_snapshot(),
            )
            _sync_directory(run_dir)
            _sync_directory(parent)
        except BaseException:
            self.close()
            raise

    def _initialize(self, path: Path) -> None:
        if path.name != "events.jsonl" or path.parent.is_symlink():
            raise JournalError("journal must be a real run directory/events.jsonl")
        self.path = path.absolute()
        self._lock = threading.RLock()
        self._fd: int | None = None
        self._unsynced = False
        self._checkpoint_seen = False
        self.group_commit = os.environ.get(GROUP_COMMIT_ENV, "1") != "0"
        self._pid = os.getpid()
        self._poisoned = False
        # 10-08 (L126e 928/929 died at assert_owner with no cause): why the writer is unusable.
        self._poison_cause: str | None = None
        self._pending_observer_failure_report: _ObserverFailureReport | None = None
        self._observer_batch_head: tuple[int, str] | None = None
        self._reporting_observer_failures: _ObserverFailureReport | None = None
        self._sequence = 0
        self._last_durable_checkpoint_sequence = -1
        self._head: str | None = None
        self._size = 0
        self._blob_cache: dict[str, int] = {}
        # Keep recent validated records for cursor readers. Older records remain
        # available through the hash-verified journal; an unbounded list grows
        # by several GB on long runs. The development-only legacy mode restores it.
        self._record_cache: list[dict] = []
        self._record_cache_start = 0
        self._record_cache_bytes = 0
        self._record_cache_sizes: list[int] = []
        # Cursor readers share bounded sequence-keyed fanout. Empty head entries
        # register warm readers before emit extends them alongside the durable index.
        self._records_since_cache: OrderedDict[int, tuple[int, list[dict], int]] = OrderedDict()
        self._records_since_cache_bytes = 0
        # One compact pointer and one digest per durable line. Old cursors and
        # heads can be resolved without hydrating the preceding journal.
        self._record_offsets: list[int] = []
        self._record_hashes: list[str] = []
        self._record_cache_limit = (None if os.environ.get(MEMBOUND_ENV, "bounded").lower() == "legacy"
                                    else RECORD_CACHE_LIMIT)
        self._framefit_receipt_records: list[dict[str, object]] = []
        self._framefit_receipt_history = None
        self._framefit_pending_coverage_session = None
        self._framefit_receipt_cursor = 0
        self._framefit_receipt_overflow = False
        self._framefit_latest_check: dict[str, object] | None = None
        self._framefit_last_applied_edit_after_check: dict[str, object] | None = None
        self._action_receipt_ordinal_step = None
        self._action_receipt_ordinal_step_set = False
        self._action_receipt_ordinal_counts: dict[tuple[str, str, str], int] = {}
        self._framefit_journal_origin_mode = framefit5_journal_origin_mode()
        self._framefit_origin_shadow_mismatches: dict[str, dict[str, int]] = {}
        self._replaying = False
        self._notifying = False
        self._subscribers: dict[str, Callable[[dict], None]] = {}
        self._subscriber_audit_advance: dict[str, Callable[[int], None]] = {}
        self._subscriber_kinds: dict[str, frozenset[str] | None] = {}
        self._subscriber_cursors: dict[str, int] = {}
        self._subscriber_cursor_kinds: dict[str, frozenset[str] | None] = {}
        self._publication_stats = {
            "replayed": 0, "published": 0, "filtered": 0, "deep_copies": 0,
        }
        self.host_spans = HostSpanRecorder()
        self._cold_start_root = None
        self._cold_start_span_closed = False
        self._host_event_spans: dict[str, list[object]] = {}
        self._host_event_span_seen: set[str] = set()
        self._warm_host_span_pause_counts: dict[tuple[str, str], int] = {}
        self._warm_host_span_resume_counts: dict[str, int] = {}
        self._receipt_refs: list[tuple[int, str]] = []
        # End offset after each durable sequence, including non-receipt rows.
        self._receipt_ref_ends: list[int] = [0]
        self._receipt_ref_set: set[str] = set()
        self._response_request_ids: set[str] = set()
        self._request_sequences: dict[str, list[int]] = {}
        self._tool_reconciliation_records: dict[tuple[str, str], dict[str, object]] = {}
        self._journal_applied_edit_rows: list[dict[str, object]] = []
        self._vacuity_latest_check: dict[str, object] | None = None
        self._vacuity_last_edit: dict[str, object] | None = None
        # Completed check receipts so far; rebuilt on replay, so a resumed run
        # numbers check executions exactly as the original did.
        self.check_receipt_count = 0
        # Check executions so far (stored receipt rows + dedup-suppressed re-records). Owns execution
        # numbering; dedup can drop a row but never an execution, so ids match with dedup on and off.
        self.check_execution_count = 0
        self._receipt_generation = 0
        self._outline_capability_reports: set[tuple[str, str, str, str]] = set()
        self._outline_capability_listener_token: contextvars.Token | None = None
        from repo_intel_core.ts_dispatch import bind_outline_capability_listener

        self._outline_capability_listener_token = bind_outline_capability_listener(
            self._record_outline_parser_capability)

    def _record_outline_parser_capability(
        self,
        language: str,
        parser: str,
        capability: str,
        completeness: str,
    ) -> None:
        report = (language, parser, capability, completeness)
        with self._lock:
            if report in self._outline_capability_reports:
                return
            self._outline_capability_reports.add(report)
            try:
                self.emit(
                    "outline_parser_capability",
                    producer=(
                        "kernel_continuation_journal."
                        "ContinuationJournal._record_outline_parser_capability"
                    ),
                    language=language,
                    parser=parser,
                    capability=capability,
                    completeness=completeness,
                )
            except BaseException:
                self._outline_capability_reports.discard(report)
                raise

    def _start_cold_start_host_span(self) -> None:
        if self._cold_start_root is None:
            self._cold_start_root = self.host_spans.start_span(
                "first_turn_to_submit", force=True,
                boundary="request_preparation",
            )

    def _start_host_event_span(
            self, name: str, parent_name: str | None, *, repeatable: bool = False,
            warm: bool = False) -> None:
        if not repeatable and name in self._host_event_span_seen:
            return
        if not repeatable:
            self._host_event_span_seen.add(name)
        if warm and self._warm_host_span_pause_counts:
            self._warm_host_span_resume_counts[name] = (
                self._warm_host_span_resume_counts.get(name, 0) + 1
            )
            return
        parent_span = (
            self.host_spans.find_active_ancestor(parent_name)
            if parent_name is not None else None
        )
        if parent_span is None and self._cold_start_root is not None:
            parent_span = self._cold_start_root.span_id
        handle = self.host_spans.start_span(
            name, boundary="request_preparation", parent_span=parent_span,
            force=True,
        )
        self._host_event_spans.setdefault(name, []).append(handle)

    def _finish_host_event_span(self, name: str) -> None:
        handles = self._host_event_spans.get(name)
        if not handles:
            if self._warm_host_span_pause_counts:
                pending = self._warm_host_span_resume_counts.get(name, 0)
                if pending <= 1:
                    self._warm_host_span_resume_counts.pop(name, None)
                else:
                    self._warm_host_span_resume_counts[name] = pending - 1
            return
        self.host_spans.finish_span(handles.pop())
        if not handles:
            self._host_event_spans.pop(name, None)

    def _finish_cold_start_host_spans(self) -> None:
        for name in tuple(self._host_event_spans):
            while self._host_event_spans.get(name):
                self._finish_host_event_span(name)
        self.host_spans.finish_span(self._cold_start_root)
        self._cold_start_root = None
        self._cold_start_span_closed = True

    def _finish_unclosed_warm_host_spans(self) -> None:
        for name, _start_kind, _end_kind, _parent_name in _WARM_HOST_EVENT_SPAN_PAIRS:
            while self._host_event_spans.get(name):
                self._finish_host_event_span(name)
        self._warm_host_span_resume_counts.clear()
        self._warm_host_span_pause_counts.clear()

    def _pause_warm_host_event_spans(self, identity: tuple[str, str]) -> None:
        was_paused = bool(self._warm_host_span_pause_counts)
        self._warm_host_span_pause_counts[identity] = (
            self._warm_host_span_pause_counts.get(identity, 0) + 1
        )
        if was_paused:
            return
        for name, _start_kind, _end_kind, _parent_name in _WARM_HOST_EVENT_SPAN_PAIRS:
            while self._host_event_spans.get(name):
                self._finish_host_event_span(name)
                self._warm_host_span_resume_counts[name] = (
                    self._warm_host_span_resume_counts.get(name, 0) + 1
                )

    def _resume_warm_host_event_spans(self, identity: tuple[str, str] | None) -> None:
        if identity is None:
            return
        pause_count = self._warm_host_span_pause_counts.get(identity, 0)
        if pause_count == 0:
            return
        if pause_count == 1:
            self._warm_host_span_pause_counts.pop(identity, None)
        else:
            self._warm_host_span_pause_counts[identity] = pause_count - 1
        if self._warm_host_span_pause_counts:
            return
        pending = self._warm_host_span_resume_counts
        self._warm_host_span_resume_counts = {}
        for name, _start_kind, _end_kind, parent_name in _WARM_HOST_EVENT_SPAN_PAIRS:
            for _ in range(pending.get(name, 0)):
                self._start_host_event_span(
                    name, parent_name, repeatable=True, warm=True,
                )

    @staticmethod
    def _warm_host_span_dispatch_identity(
            edge: str, kind: str, event: object) -> tuple[str, str] | None:
        if not isinstance(event, Mapping):
            return None
        if kind == "step_dispatch_binding" and edge == "after":
            effect_id = event.get("continuation_effect_id")
            if isinstance(effect_id, str) and effect_id:
                return ("effect", effect_id)
            dispatch_id = event.get("event_id")
            return ("dispatch", dispatch_id) if isinstance(dispatch_id, str) and dispatch_id else None
        if kind == "action_outcome_closed" and edge == "before":
            record = event.get("record")
            if not isinstance(record, Mapping):
                return None
            effect_id = record.get("continuation_effect_id")
            if isinstance(effect_id, str) and effect_id:
                return ("effect", effect_id)
            dispatch_id = record.get("continuation_dispatch_ref")
            return ("dispatch", dispatch_id) if isinstance(dispatch_id, str) and dispatch_id else None
        return None

    def _latest_unpaired_warm_host_span_dispatch(self) -> tuple[str, str] | None:
        for identity in reversed(self._warm_host_span_pause_counts):
            if identity[0] == "dispatch":
                return identity
        return None

    def _host_span_event_boundary(self, edge: str, kind: str, event: object = None) -> None:
        """Trace selected startup and warm-request gaps at their journal boundaries."""
        if not host_span_profiles_enabled():
            return
        if edge == "after" and kind == "run_started":
            self._start_cold_start_host_span()
            return
        if not self._cold_start_span_closed:
            for name, start_kind, end_kind, parent_name in _HOST_EVENT_SPAN_PAIRS:
                if edge == "after" and kind == start_kind:
                    self._start_host_event_span(name, parent_name)
                elif edge == "before" and kind == end_kind:
                    self._finish_host_event_span(name)
            if edge == "after" and kind == "request_submitted":
                self._finish_cold_start_host_spans()
            return
        if edge == "after" and kind == "step_dispatch_binding":
            identity = self._warm_host_span_dispatch_identity(edge, kind, event)
            if identity is not None:
                self._pause_warm_host_event_spans(identity)
        elif edge == "before" and kind == "action_outcome_closed":
            identity = self._warm_host_span_dispatch_identity(edge, kind, event)
            if identity is None:
                identity = self._latest_unpaired_warm_host_span_dispatch()
            self._resume_warm_host_event_spans(identity)
        for name, start_kind, end_kind, parent_name in _WARM_HOST_EVENT_SPAN_PAIRS:
            if edge == "after" and kind == start_kind:
                self._start_host_event_span(name, parent_name, repeatable=True, warm=True)
            elif edge == "before" and kind == end_kind:
                self._finish_host_event_span(name)
        if edge == "after" and kind == "request_submitted":
            self._finish_unclosed_warm_host_spans()

    def _open(self, *, create: bool) -> None:
        flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
        if create:
            flags |= os.O_CREAT | os.O_EXCL
        fd = os.open(self.path, flags, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise JournalError("journal is not a regular file")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not create:
                _recover_publication(self.path, fd)
            self._size = os.fstat(fd).st_size
            self._fd = fd
        except BaseException:
            os.close(fd)
            raise

    @classmethod
    def resume(cls, path: Path, *, task_id: str,
               manifest: Mapping[str, object], expected_head: str | None = None,
               allow_unanchored_recovery: bool = False) -> ContinuationJournal:
        if type(allow_unanchored_recovery) is not bool:
            raise ValueError("allow_unanchored_recovery must be boolean")
        if expected_head is None and not allow_unanchored_recovery:
            raise JournalError("trusted head required; unanchored recovery must be explicit")
        if expected_head is not None and (
                not isinstance(expected_head, str) or len(expected_head) != 71
                or not expected_head.startswith("sha256:")
                or any(c not in "0123456789abcdef" for c in expected_head[7:])):
            raise ValueError("invalid trusted head")
        expected_manifest = json.loads(canonical_bytes(dict(manifest)))
        expected_config = digest(expected_manifest)
        obj = cls.__new__(cls)
        obj._initialize(Path(path))
        try:
            obj._open(create=False)
            first, last = obj._read_resume_bounds()
            if (first.get("manifest") != expected_manifest
                    or first.get("config_hash") != expected_config
                    or first["task_id"] != task_id):
                raise JournalError("task/config identity mismatch")
            if expected_head is not None and last["record_hash"] != expected_head:
                raise JournalError("trusted journal head mismatch")
            obj._restore_resume_state(first, last)
            from kernel_wire_identity import bind_wire_task_identity
            bind_wire_task_identity(task_id)
            obj._resume_observer_failure_report()
            # The trusted anchor precedes any audit rows written by recovery.
            obj.emit("continuation_writer_resumed", previous_head=last["record_hash"],
                     anchor_status="TRUSTED_HEAD_MATCH" if expected_head is not None
                     else "EXPLICIT_UNANCHORED_RECOVERY",
                     execution_authorized=False)
            return obj
        except BaseException:
            obj.close()
            raise

    def _read_resume_bounds(self) -> tuple[dict, dict]:
        first = last = None
        for record in self.records():
            if record.get("kind") == CHECKPOINT_KIND:
                self._checkpoint_seen = True
            if first is None:
                first = record
            last = record
        if first is None or last is None:
            raise JournalError("empty journal")
        return first, last

    def _restore_resume_state(self, first: dict, last: dict) -> None:
        self.run_id, self.task_id = first["run_id"], first["task_id"]
        self.manifest = copy.deepcopy(first["manifest"])
        self.config_hash = first["config_hash"]
        self._sequence, self._head = last["sequence"], last["record_hash"]

    @classmethod
    def _recover_observer_failure_mirror(cls, path: Path) -> None:
        """Finish the audit report under the writer lease before archiving."""
        obj = cls.__new__(cls)
        obj._initialize(path)
        try:
            obj._open(create=False)
            first, last = obj._read_resume_bounds()
            obj._restore_resume_state(first, last)
            obj._resume_observer_failure_report()
        finally:
            obj.close()

    @contextmanager
    def ownership(self) -> Iterator[None]:
        """Serialize a host transition with journal observers and other appends."""
        with self._lock:
            self.assert_owner()
            yield

    def subscribe(self, name: str, observer: Callable[[dict], None], *,
                  kinds: Sequence[str] | None = None,
                  advance_audit: Callable[[int], None] | None = None,
                  weak: bool = False) -> None:
        """Replay and attach an observer, with optional audit-only cursor updates.

        ``weak`` holds a bound-method observer by weak reference: the subscription
        ends when its owner is collected, so short-lived observers cannot pile up.
        """
        with self.ownership():
            self._reap_dead_subscribers()
            if self._notifying or not name or name in self._subscribers or not callable(observer):
                raise JournalError("invalid or already attached projection")
            if advance_audit is not None and not callable(advance_audit):
                raise JournalError("audit cursor update must be callable")
            selected = None if kinds is None else frozenset(str(kind) for kind in kinds)
            if selected is not None and not all(selected):
                raise JournalError("subscriber kinds must be non-empty strings")
            legacy_mode = self._record_cache_limit is None
            writer_rows = (() if legacy_mode or _STARTUP_WRITER_ROWS is None
                           else _verified_writer_rows(self))
            startup_records = None
            planned = None
            if writer_rows:
                matches = [row for row in writer_rows
                           if selected is None or row.envelope["kind"] in selected]
                if sum(row.logical_size for row in matches) <= RECORD_CACHE_BYTE_LIMIT:
                    blob_cache = _ReplayBlobCache()
                    startup_records = []
                    cache_start = self._record_cache_start
                    cached_suffix = cache_start + len(self._record_cache) == self._sequence
                    for row in matches:
                        record = self._hydrate_record(row.line, row.envelope, blob_cache)
                        cache_index = record["sequence"] - 1 - cache_start
                        # Preserve the published key order for the live suffix
                        # after independently checking any on-disk blob refs.
                        if cached_suffix and cache_index >= 0:
                            record = self._record_cache[cache_index]
                        startup_records.append(record)
            if startup_records is not None:
                final_cursor = self._sequence
            elif legacy_mode:
                # Legacy cached_records() exposes the live dictionaries. Use the
                # append-maintained index so each durable row is parsed once,
                # including a committed prefix on retry, without a separate scan.
                self._ensure_record_index()
                final_cursor = self._sequence
            else:
                if selected is not None:
                    # Filtered observers only need their own rows. The prefix is
                    # re-proven by its bytes and only the rows they receive are
                    # hydrated, instead of resolving every blob on every attach.
                    planned = self._replay_index_plan(
                        selected | ({_OBSERVER_FAILURE_KIND} if advance_audit is not None
                                    else frozenset()))
                if planned is not None:
                    final_cursor = self._sequence
                else:
                    final_cursor = 0
                    for record in self.records(rebuild=False):
                        final_cursor = int(record["sequence"])
                    if selected is not None:
                        self._extend_replay_index(create=True)
            # Bounded mode validates the full stream before delivery. Legacy mode
            # validates it during indexed delivery; both paths stream in bounded
            # windows without retaining a second set of rows.
            self.assert_owner()
            if (final_cursor != self._sequence
                    or len(self._record_offsets) != final_cursor
                    or len(self._record_hashes) != final_cursor
                    or (final_cursor and self._record_hashes[-1] != self._head)):
                raise JournalError("validated replay range does not match durable head")
            previous_kinds = self._subscriber_cursor_kinds.get(name)
            if (name in self._subscriber_cursors
                    and (name not in self._subscriber_cursor_kinds
                         or previous_kinds != selected)):
                # A cursor skips every earlier row, including rows excluded by
                # the filter from a failed attempt. A changed filter starts over.
                self._subscriber_cursors[name] = 0
            resume_cursor = self._subscriber_cursors.get(name, 0)
            if (type(resume_cursor) is not int
                    or resume_cursor < 0 or resume_cursor > final_cursor):
                raise JournalError("subscriber cursor is outside validated replay range")

            # Bind any partial cursor to the filter that produced it. Re-entrant
            # reads may see the committed prefix; a BaseException leaves its row
            # uncommitted and makes it the next row for a same-filter retry.
            self._subscriber_cursor_kinds[name] = selected
            self._notifying = True
            interruption = None
            try:
                page_size = self._record_cache_limit or RECORD_CACHE_LIMIT
                page_size = max(1, page_size)
                first_cursor = 0 if legacy_mode else resume_cursor
                # Filter before observer isolation; _notify_isolated makes
                # the sole delivered-row copy.
                if startup_records is None and not legacy_mode and planned is not None:
                    pages = (self._replay_rows([q for q in planned if q > resume_cursor]),)
                else:
                    pages = (startup_records,) if startup_records is not None else (
                        self._indexed_records(start + 1, min(final_cursor, start + page_size))
                        if legacy_mode else self._record_range(
                            start, min(final_cursor, start + page_size), detached=False)
                        for start in range(first_cursor, final_cursor, page_size)
                    )
                for records in pages:
                    for record in records:
                        sequence = int(record["sequence"])
                        # Legacy retries validate their committed prefix, and
                        # the startup page may also include committed rows.
                        if sequence <= resume_cursor:
                            continue
                        if _is_observer_failure_overflow(record):
                            if advance_audit is not None:
                                self.assert_owner()
                                try:
                                    advance_audit(sequence)
                                except Exception as error:
                                    interruption = error
                                    raise
                                self._subscriber_cursors[name] = sequence
                            continue
                        if selected is not None and record.get("kind") not in selected:
                            continue
                        self.assert_owner()
                        # Match live fanout: ordinary observer exceptions are
                        # isolated and reported, while BaseException still escapes.
                        self._notify_isolated(name, observer, record)
                        # Cursor and counters form one committed row transition. The
                        # callback above can re-enter journal reads before this point.
                        self._subscriber_cursors[name] = sequence
                        self._publication_stats["replayed"] += 1
                        self._publication_stats["deep_copies"] += 1
                self.assert_owner()
                if final_cursor:
                    # Preserve filtered cursor gaps at successful handoff, as live
                    # publication advances the cursor for every durable row.
                    self._subscriber_cursors[name] = final_cursor
                self._subscribers[name] = observer
                if weak:
                    owner = getattr(observer, "__self__", None)
                    if owner is not None:
                        self._subscribers[name] = _WeakObserver(
                            weakref.ref(owner), observer.__func__.__name__)
                        weakref.finalize(owner, self._queue_dead_subscriber, name).atexit = False
                if advance_audit is not None:
                    self._subscriber_audit_advance[name] = advance_audit
                self._subscriber_kinds[name] = selected
            except BaseException as error:
                if not isinstance(error, Exception):
                    interruption = error
                raise
            finally:
                self._notifying = False
                if interruption is not None:
                    # Failures from committed replay deliveries belong to this
                    # attempt, even when a later callback interrupts it.
                    try:
                        self._report_observer_failures()
                    except BaseException as report_error:  # noqa: BLE001 - preserve the replay interruption
                        interruption.add_note(
                            f"Observer failure reporting failed ({type(report_error).__name__})")
            self._report_observer_failures()

    def _queue_dead_subscriber(self, name: str) -> None:
        """Collector hook: only records the name; the dicts change at a safe boundary."""
        self.__dict__.setdefault("_dead_subscribers", set()).add(name)

    def _reap_dead_subscribers(self) -> None:
        dead = self.__dict__.get("_dead_subscribers")
        while dead:
            self._drop_subscriber(dead.pop())

    def _drop_subscriber(self, name: str) -> None:
        for table in (self._subscribers, self._subscriber_audit_advance, self._subscriber_kinds,
                      self._subscriber_cursors, self._subscriber_cursor_kinds):
            table.pop(name, None)

    def unsubscribe(self, name: str) -> None:
        """Detach an observer; a later subscribe under the same name replays from its filter."""
        with self.ownership():
            if self._notifying:
                raise JournalError("cannot unsubscribe while publishing")
            self._drop_subscriber(name)

    def subscriber_count(self) -> int:
        with self._lock:
            self._reap_dead_subscribers()
            return len(self._subscribers)

    def subscriber_cursor(self, name: str) -> int:
        with self._lock:
            return self._subscriber_cursors.get(name, 0)

    def publication_stats(self) -> dict[str, int]:
        """Return host publication counters without exposing observer state."""
        with self._lock:
            return dict(self._publication_stats)

    @property
    def receipt_generation(self) -> int:
        with self._lock:
            return self._receipt_generation

    def receipt_cursor(self) -> ReceiptCursor:
        with self._lock:
            return ReceiptCursor(self._sequence, self._receipt_generation)

    def _index_receipt_record(self, record: Mapping[str, object]) -> None:
        kind = record.get("kind")
        if kind == "native_batch_action_closed":
            call_id, step_id = record.get("tool_call_id"), record.get("step_record_id")
            if isinstance(call_id, str) and isinstance(step_id, str):
                self._tool_reconciliation_records[("native", call_id)] = {
                    "kind": kind, "tool_call_id": call_id, "step_record_id": step_id,
                }
        elif kind == "action_outcome_closed" and isinstance(record.get("record"), Mapping):
            source = record["record"]
            # Match reconcile_tool_call_results AND its outcome_from_receipt helper.
            # Keep separate last-wins call and step maps: replacing a step must
            # not erase the older direct-call binding (or vice versa).
            fields = ("tool", "observation", "result_class", "result",
                      "status", "hit_count", "match_count", "kind")
            projected = {key: copy.deepcopy(source[key]) for key in fields if key in source
                         and (key != "result" or isinstance(source[key], str))}
            outcome = source.get("tool_outcome")
            if isinstance(outcome, Mapping):
                projected["tool_outcome"] = {
                    key: copy.deepcopy(outcome[key])
                    for key in ("kind", "code", "count", "start_line", "end_line") if key in outcome
                }
            for field, namespace in (("step_record_id", "step"), ("tool_call_id", "call")):
                identity = source.get(field)
                if isinstance(identity, str):
                    self._tool_reconciliation_records[(namespace, identity)] = {
                        "kind": kind, "record": {**projected, field: identity},
                    }
        if kind in CHECK_EXECUTION_KINDS:
            self.check_execution_count += 1
        if kind == "check_receipt":
            self.check_receipt_count += 1
            previous = self._vacuity_latest_check
            check = {
                key: copy.deepcopy(record[key])
                for key in ("kind", "status", "revision", "tested_rev", "receipt_id", "selector")
                if key in record
            }
            # One run over several files leaves one receipt per file and no action between them.
            files = dict(previous.get("files", {})) if previous and not previous.get("closed") else {}
            selector = str(check.get("selector") or "")
            files.pop(selector, None)
            files[selector] = check
            self._vacuity_latest_check = {**check, "files": files}
            self._vacuity_last_edit = None
        elif kind == "action_receipt":
            if self._vacuity_latest_check is not None:
                self._vacuity_latest_check["closed"] = True
            receipt = record.get("receipt")
            if isinstance(receipt, Mapping):
                step = receipt.get("turn")
                if (not self._action_receipt_ordinal_step_set
                        or step != self._action_receipt_ordinal_step):
                    self._action_receipt_ordinal_step = step
                    self._action_receipt_ordinal_step_set = True
                    self._action_receipt_ordinal_counts = {}
                request_id = receipt.get("request_id")
                action_kind = receipt.get("kind")
                target_path = receipt.get("target_path")
                key = (
                    request_id if isinstance(request_id, str) else "",
                    action_kind if isinstance(action_kind, str) else "",
                    target_path if isinstance(target_path, str) else "",
                )
                self._action_receipt_ordinal_counts[key] = (
                    self._action_receipt_ordinal_counts.get(key, 0) + 1)
            from kernel_vacuity_truth import journal_applied_edit_rows

            rows = journal_applied_edit_rows((record,))
            if rows:
                # emit() returns record to its caller. Own nested projection
                # values independently, copying only this newly admitted row.
                self._journal_applied_edit_rows.extend(copy.deepcopy(rows))
                receipt = record["receipt"]
                self._vacuity_last_edit = {
                    "kind": "action_receipt",
                    "receipt": {
                        key: copy.deepcopy(receipt[key])
                        for key in ("kind", "result_class", "receipt_id")
                        if key in receipt
                    },
                }
        request_id = record.get("request_id")
        if isinstance(request_id, str) and request_id:
            self._request_sequences.setdefault(request_id, []).append(int(record["sequence"]))
        if record.get("kind") == "response_received" and isinstance(request_id, str):
            self._response_request_ids.add(request_id)
        refs = _receipt_refs_from_record(record)
        sequence = int(record["sequence"])
        for ref in refs:
            if ref in self._receipt_ref_set:
                continue
            self._receipt_ref_set.add(ref)
            self._receipt_refs.append((sequence, ref))
        self._receipt_ref_ends.append(len(self._receipt_refs))

    @staticmethod
    def _framefit_scalar(value: object) -> str | int | bool | None:
        if type(value) is str:
            return value[:MAX_FRAMEFIT_RECEIPT_FIELD_CHARS]
        if type(value) in {int, bool}:
            return value
        return None

    @staticmethod
    def _framefit_failure_context(record: Mapping[str, object]) -> str:
        """Keep bounded host check evidence through the receipt projection.

        Older journals put the preview only in the quoted summary.  Decode that
        host-authored field during replay so a resumed run sees the same location.
        """
        preview = record.get("assertion_context_preview")
        if isinstance(preview, str):
            return preview[:4096]
        summary = record.get("summary")
        if not isinstance(summary, str) or len(summary) > 65536:
            return ""
        marker = " assertion_context="
        if marker not in summary:
            return ""
        literal = summary.split(marker, 1)[1]
        try:
            first = next(tokenize.generate_tokens(io.StringIO(literal).readline))
            if first.type != tokenize.STRING:
                return ""
            decoded = ast.literal_eval(first.string)
        except (StopIteration, SyntaxError, ValueError, TypeError, MemoryError,
                RecursionError, tokenize.TokenError):
            return ""
        return decoded[:4096] if isinstance(decoded, str) else ""

    def _index_framefit_receipt(self, record: Mapping[str, object], *, coverage=None) -> None:
        """Keep receipt detail until the semantic history reducer is needed."""
        kind = record.get("kind")
        if kind not in {"check_receipt", "action_receipt"}:
            return

        event_id = self._framefit_scalar(record.get("event_id"))
        sequence = self._framefit_scalar(record.get("sequence"))
        if not isinstance(event_id, str):
            self._framefit_receipt_overflow = True
            return
        origin_fields_present = (
            "source_event_id" in record or "source_sequence" in record
        )
        if origin_fields_present and self._framefit_journal_origin_mode != "off":
            source_event_id = self._framefit_scalar(record.get("source_event_id"))
            source_sequence = self._framefit_scalar(record.get("source_sequence"))
            origin_valid = (
                isinstance(source_event_id, str)
                and bool(source_event_id)
                and len(source_event_id) <= 160
                and type(source_sequence) is int
                and source_sequence > 0
            )
            if self._framefit_journal_origin_mode == "on":
                if not origin_valid:
                    # Do not silently substitute a replay writer's identity for
                    # an explicitly supplied, malformed source-journal identity.
                    self._framefit_receipt_overflow = True
                    return
                event_id = source_event_id
                sequence = source_sequence
            elif not origin_valid:
                self._remember_framefit_origin_mismatch("source_identity", sequence)
            else:
                if source_event_id != event_id:
                    self._remember_framefit_origin_mismatch("event_id", sequence)
                if source_sequence != sequence:
                    self._remember_framefit_origin_mismatch("sequence", sequence)
        projected: dict[str, object] = {"kind": kind, "event_id": event_id}
        if type(sequence) is int:
            projected["sequence"] = sequence

        if kind == "check_receipt":
            from kernel_code_bookmarks import enabled as bookmarks_enabled
            bookmark_fields = bookmarks_enabled()
            fields = ("status", "revision", "tested_rev", "receipt_id", "selector")
            if bookmark_fields:
                fields += ("outcome", "failure_phase")
            for field in fields:
                value = self._framefit_scalar(record.get(field))
                if value is not None:
                    projected[field] = value
            if bookmark_fields and str(projected.get("status", "")).upper() == "FAIL":
                context = self._framefit_failure_context(record)
                if context:
                    projected["assertion_context_preview"] = context
            self._framefit_latest_check = copy.deepcopy(projected)
            self._framefit_last_applied_edit_after_check = None
        else:
            receipt = record.get("receipt")
            if not isinstance(receipt, Mapping):
                self._framefit_receipt_overflow = True
                return
            receipt_projection: dict[str, object] = {}
            for field in (
                    "kind", "result_class", "target_path", "receipt_id",
                    "workspace_revision", "request_id", "turn"):
                value = self._framefit_scalar(receipt.get(field))
                if value is not None:
                    receipt_projection[field] = value
            if not receipt_projection:
                self._framefit_receipt_overflow = True
                return
            projected["receipt"] = receipt_projection
            if (self._framefit_latest_check is not None
                    and str(receipt_projection.get("kind", "")).lower() == "edit"
                    and str(receipt_projection.get("result_class", "")).upper() == "APPLIED"):
                self._framefit_last_applied_edit_after_check = copy.deepcopy(projected)

        if (self._framefit_receipt_history is None
                and len(self._framefit_receipt_records) >= MAX_FRAMEFIT_RECEIPT_RECORDS):
            from kernel_framefit_receipt_history import ReceiptHistory

            from kernel_wire_identity import wire_run_id
            history = ReceiptHistory(public_run_id=wire_run_id(self))
            for previous in self._framefit_receipt_records:
                history.observe(previous, coverage=coverage)
            self._framefit_receipt_history = history
            self._framefit_receipt_records = []
        if self._framefit_receipt_history is not None:
            self._framefit_receipt_history.observe(projected, coverage=coverage)
        else:
            self._framefit_receipt_records.append(projected)

    def _sync_framefit_receipts(self) -> None:
        """Consume only new validated records; replay can rebuild the cursor itself."""
        history = self._framefit_receipt_history
        from kernel_framefit_receipt_history import coverage_session_for

        coverage = self._framefit_pending_coverage_session
        if coverage is None:
            coverage = (history.coverage_session(self) if history is not None
                        else coverage_session_for(self, None))
        for record in self._borrow_records_since(self._framefit_receipt_cursor):
            if record["sequence"] <= self._framefit_receipt_cursor:
                continue
            self._advance_framefit_receipt(record, coverage=coverage)
        history = self._framefit_receipt_history
        if history is not None and coverage is not None:
            try:
                history.ensure_coverage(coverage)
                if self._framefit_receipt_overflow:
                    raise JournalError("journal FRAMEFIT5 receipt projection is incomplete")
                if coverage.digest is not None:
                    coverage.commit()
                self._framefit_pending_coverage_session = None
            except Exception:
                self._framefit_receipt_overflow = True
                raise

    def _advance_framefit_receipt(self, record: Mapping[str, object], *, coverage=None) -> None:
        try:
            indexer = self._index_framefit_receipt
            parameters = inspect.signature(indexer).parameters.values()
            accepts_coverage = any(
                parameter.name == "coverage"
                or parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            )
            if accepts_coverage:
                indexer(record, coverage=coverage)
            else:
                # Frozen C2 control reducers predate CoverageSession. Preserve
                # their exact refusal boundary while production reducers carry it.
                indexer(record)
        except Exception:
            # A semantic projection failure refuses typed construction, but must
            # not make an otherwise valid durable audit stream unreadable.
            self._framefit_receipt_overflow = True
        self._framefit_receipt_cursor = record["sequence"]

    def framefit_receipt_context(self) -> dict[str, object]:
        """Return receipt accounting with its non-wire journal coverage authority."""
        from kernel_stateframe_call_coverage import bind_index

        with self._lock:
            records = self.framefit_receipt_records()
            if self._framefit_receipt_overflow:
                raise JournalError("journal FRAMEFIT5 receipt projection is incomplete")
            if self._framefit_receipt_history is not None:
                context = self._framefit_receipt_history.context()
            else:
                context = {
                    "journal_receipt_records": records,
                    "journal_receipt_count": len(records),
                }
            return bind_index(context, self)

    def _remember_framefit_origin_mismatch(self, field: str, sequence: object) -> None:
        """Bound shadow evidence to one count/sequence range per mismatching field."""
        if self._framefit_journal_origin_mode != "shadow":
            return
        observed = sequence if type(sequence) is int and sequence > 0 else 0
        summary = self._framefit_origin_shadow_mismatches.get(field)
        if summary is None:
            self._framefit_origin_shadow_mismatches[field] = {
                "count": 1,
                "first_sequence": observed,
                "last_sequence": observed,
            }
            return
        summary["count"] += 1
        if not summary["first_sequence"] or (observed and observed < summary["first_sequence"]):
            summary["first_sequence"] = observed
        if observed > summary["last_sequence"]:
            summary["last_sequence"] = observed

    @property
    def framefit_receipt_overflowed(self) -> bool:
        with self._lock:
            self.assert_owner()
            self._sync_framefit_receipts()
            return self._framefit_receipt_overflow

    def framefit_receipt_records(self) -> tuple[dict[str, object], ...]:
        """Return witnesses; framefit_receipt_context() also carries history accounting."""
        with self._lock:
            self.assert_owner()
            self._sync_framefit_receipts()
            records = (self._framefit_receipt_history.context()["journal_receipt_records"]
                       if self._framefit_receipt_history is not None
                       else copy.deepcopy(self._framefit_receipt_records))
            shadow_mismatches = copy.deepcopy(self._framefit_origin_shadow_mismatches)
            self._framefit_origin_shadow_mismatches.clear()
            if self._framefit_receipt_overflow:
                latest_check = self._framefit_latest_check
                if latest_check is not None:
                    latest_id = latest_check.get("event_id")
                    if not any(row.get("event_id") == latest_id for row in records):
                        records.insert(0, copy.deepcopy(latest_check))
                    latest_edit = self._framefit_last_applied_edit_after_check
                    if (latest_edit is not None
                            and not any(row.get("event_id") == latest_edit.get("event_id")
                                        for row in records)):
                        records.append(copy.deepcopy(latest_edit))
        for field, summary in shadow_mismatches.items():
            try:
                self.emit(
                    f"framefit5_journal_origin_shadow_mismatch_{field}",
                    producer="kernel_continuation_journal",
                    field=field,
                    mismatch_count=summary["count"],
                    first_runtime_sequence=summary["first_sequence"],
                    last_runtime_sequence=summary["last_sequence"],
                    dispatch=False,
                )
            except Exception:
                # Shadow telemetry is advisory; a diagnostic failure must not
                # replace the legacy receipt projection used by this request.
                pass
        return tuple(records)

    def _rebuild_receipt_index(self, records: Iterable[Mapping[str, object]]) -> None:
        self._receipt_refs.clear()
        self._receipt_ref_ends = [0]
        self._receipt_ref_set.clear()
        self._response_request_ids.clear()
        self._request_sequences = {}
        self._tool_reconciliation_records = {}
        self._journal_applied_edit_rows = []
        self._vacuity_latest_check = None
        self._vacuity_last_edit = None
        self.check_receipt_count = 0
        self.check_execution_count = 0
        self._receipt_generation = 0
        self._action_receipt_ordinal_step = None
        self._action_receipt_ordinal_step_set = False
        self._action_receipt_ordinal_counts = {}
        for record in records:
            self._index_receipt_record(record)
            # Advance on every durable event, including an irrelevant one.
            # Derived receipt refs still fold only admitted fact identities.
            self._receipt_generation = int(record["sequence"])

    def action_receipt_ordinal(self, *, request_id: object, step: object,
                               action_kind: str, target_path: object = None) -> int:
        """Return the next duplicate-action ordinal from the validated journal index."""
        with self._lock:
            self.assert_owner()
            if (self._receipt_generation != self._sequence
                    or not isinstance(getattr(self, "_action_receipt_ordinal_counts", None), dict)):
                for _ in self.records():
                    pass
            if (not self._action_receipt_ordinal_step_set
                    or step != self._action_receipt_ordinal_step):
                return 1
            key = (
                request_id if isinstance(request_id, str) else "",
                action_kind if isinstance(action_kind, str) else "",
                target_path if isinstance(target_path, str) else "",
            )
            return self._action_receipt_ordinal_counts.get(key, 0) + 1

    def journal_applied_edit_rows(self) -> tuple[dict[str, object], ...]:
        """Exact applied-edit ledger for delivery manifests, in journal order."""
        with self._lock:
            self.assert_owner()
            if (self._receipt_generation != self._sequence
                    or not hasattr(self, "_journal_applied_edit_rows")):
                for _ in self.records():
                    pass
            return tuple(copy.deepcopy(row) for row in self._journal_applied_edit_rows)

    def vacuity_truth_records(self) -> tuple[dict[str, object], ...]:
        """Exact minimal records needed to project the latest check truth."""
        with self._lock:
            self.assert_owner()
            if (self._receipt_generation != self._sequence
                    or not hasattr(self, "_vacuity_latest_check")):
                for _ in self.records():
                    pass
            latest = self._vacuity_latest_check
            # A checkpoint of an earlier release holds the newest receipt only.
            checks = list(latest.get("files", {"": latest}).values()) if latest is not None else []
            return tuple(copy.deepcopy(row) for row in (*checks, self._vacuity_last_edit)
                         if row is not None)

    def request_records(self, request_id: str) -> tuple[dict, ...]:
        """Read the exact journal events for one request without a full scan."""
        if not isinstance(request_id, str) or not request_id:
            return ()
        with self._lock:
            self.assert_owner()
            if (self._receipt_generation != self._sequence
                    or not hasattr(self, "_request_sequences")):
                for _ in self.records():
                    pass
            return tuple(self._indexed_record(sequence)
                         for sequence in self._request_sequences.get(request_id, ()))

    def tool_reconciliation_records(self) -> tuple[dict[str, object], ...]:
        """Return only durable native-call and closed-outcome facts for LEAN/M3."""
        with self._lock:
            self.assert_owner()
            if (self._receipt_generation != self._sequence
                    or not isinstance(getattr(self, "_tool_reconciliation_records", None), dict)):
                for _ in self.records():
                    pass
            return tuple(copy.deepcopy(row) for row in self._tool_reconciliation_records.values())

    def has_response_received(self, request_id: str) -> bool:
        """Check the durable response index before a retry can resubmit a request."""
        if not isinstance(request_id, str) or not request_id:
            return False
        with self._lock:
            self.assert_owner()
            return request_id in self._response_request_ids

    def receipt_refs_at(self, head: object = None) -> tuple[str, ...]:
        """Return derived receipt references through a sequence/hash head."""
        with self._lock:
            if head is None:
                limit = self._sequence
            elif isinstance(head, ReceiptCursor):
                limit = head.sequence
            elif type(head) is int and head >= 0:
                limit = head
            elif isinstance(head, str):
                matching = next((record["sequence"] for record in self._record_cache
                                 if record.get("record_hash") == head), None)
                if matching is None:
                    self._ensure_record_index()
                    try:
                        matching = self._record_hashes.index(head) + 1
                    except ValueError:
                        pass
                    else:
                        self._indexed_record(matching)
                if matching is None:
                    raise JournalError("unknown journal head")
                limit = int(matching)
            else:
                raise ValueError("head must be a sequence, hash, cursor, or None")
            if limit > self._sequence:
                raise JournalError("journal head is beyond durable sequence")
            return tuple(ref for sequence, ref in self._receipt_refs if sequence <= limit)

    def new_receipts_after(self, cursor: object = None) -> tuple[str, ...]:
        """Return only new derived refs after a durable sequence cursor."""
        if cursor is None:
            sequence = 0
        elif isinstance(cursor, ReceiptCursor):
            sequence = cursor.sequence
        elif type(cursor) is int and cursor >= 0:
            sequence = cursor
        else:
            raise ValueError("cursor must be a non-negative sequence or ReceiptCursor")
        with self._lock:
            if sequence > self._sequence:
                raise JournalError("receipt cursor is beyond durable sequence")
            # A cursor is a journal sequence, not a receipt ordinal. The dense
            # offset table makes even long stretches without receipts O(1).
            ends = getattr(self, "_receipt_ref_ends", ())
            if sequence < len(ends):
                return tuple(ref for _, ref in self._receipt_refs[ends[sequence]:])
            # Preserve compatibility with a state restored before this index
            # was introduced; a validated replay rebuilds the table.
            return tuple(ref for item_sequence, ref in self._receipt_refs
                         if item_sequence > sequence)

    @property
    def head(self) -> str | None:
        return self._head

    def assert_owner(self) -> None:
        """Reject closed/forked/poisoned writers and inode/size drift.

        Same-size in-place tampering is outside the cooperative-writer lease;
        full chain validation occurs at replay, not before every dispatch.
        """
        if self._fd is None or os.getpid() != self._pid or self._poisoned:
            state = ("closed" if self._fd is None else "inherited" if os.getpid() != self._pid
                     else "poisoned")
            cause = getattr(self, "_poison_cause", None) if state == "poisoned" else None
            raise JournalError(f"worker is closed, inherited or poisoned ({state}"
                               + (f": {cause}" if cause else "") + ")")
        try:
            opened = os.fstat(self._fd)
            current = self.path.lstat()
        except OSError as error:
            self._poison(f"ownership check failed: {type(error).__name__}")
            raise JournalError("journal ownership cannot be verified") from error
        if (not stat.S_ISREG(current.st_mode)
                or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)
                or opened.st_size != self._size):
            self._poison("journal changed outside its writer")
            raise JournalError("journal changed outside its writer")

    def records(self, *, rebuild: bool = True) -> Iterator[dict]:
        """Validate the whole stream; optionally leave live projections untouched."""
        with self._lock:
            self.assert_owner()
            if self._replaying:
                raise JournalError("nested replay is forbidden")
            self._replaying = True
            try:
                yield from self._records(rebuild=rebuild)
            finally:
                self._replaying = False

    def _records(self, *, rebuild: bool = True) -> Iterator[dict]:
        with self._lock:
            self.assert_owner()
            validated: deque[tuple[dict, int]] = deque()
            cache_start = 0
            cache_bytes = 0
            offsets: list[int] = []
            hashes: list[str] = []
            first_record: dict | None = None
            legacy = self._record_cache_limit is None
            blob_cache = {} if legacy else _ReplayBlobCache()
            projection = None
            coverage_index = None
            if rebuild and not legacy:
                # Publish derived state only after the entire pass validates.
                projection = copy.copy(self)
                projection._action_receipt_ordinal_step = None
                projection._action_receipt_ordinal_step_set = False
                projection._action_receipt_ordinal_counts = {}
                projection._receipt_refs = []
                projection._receipt_ref_set = set()
                projection._response_request_ids = set()
                projection._rebuild_receipt_index(())
                projection._reset_framefit_receipt_projection()
                projection._framefit_origin_shadow_mismatches = copy.deepcopy(
                    self._framefit_origin_shadow_mismatches)
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as handle:
                reader, writer = os.fstat(handle.fileno()), os.fstat(self._fd)
                if (not stat.S_ISREG(reader.st_mode)
                        or (reader.st_dev, reader.st_ino) != (writer.st_dev, writer.st_ino)):
                    self._poison("journal replaced while opening reader")
                    raise JournalError("journal replaced while opening reader")
                sequence, previous, task_id = 0, None, None
                observed_through = self._sequence if self._observer_batch_head is not None else None
                while observed_through is None or sequence < observed_through:
                    offset = handle.tell()
                    line = handle.readline(MAX_RECORD_BYTES + 1)
                    if not line:
                        break
                    sequence += 1
                    if len(line) > MAX_RECORD_BYTES or not line.endswith(b"\n"):
                        raise JournalError("oversize or torn journal record")
                    try:
                        record = json.loads(line)
                        canonical = canonical_bytes(record) + b"\n"
                    except (ValueError, TypeError, UnicodeError) as error:
                        raise JournalError("invalid journal JSON") from error
                    if not isinstance(record, dict) or canonical != line:
                        raise JournalError("record must be canonical JSON object")
                    if sequence == 1:
                        task_id = record.get("task_id")
                        if (record.get("kind") != "run_started"
                                or not isinstance(task_id, str) or not task_id):
                            raise JournalError("missing run identity")
                    if (record.get("schema") != "stateframe-audit/1"
                            or (sequence > 1 and record.get("kind") == "run_started")
                            or record.get("journal_format") != FORMAT
                            or type(record.get("sequence")) is not int
                            or record["sequence"] != sequence
                            or record.get("run_id") != self.path.parent.name
                            or record.get("task_id") != task_id
                            or record.get("event_id") != f"{self.path.parent.name}:{sequence}"
                            or not isinstance(record.get("kind"), str) or not record["kind"]
                            or type(record.get("timestamp_ns")) is not int
                            or record["timestamp_ns"] <= 0
                            or record.get("previous_hash") != previous):
                        raise JournalError("invalid journal lineage")
                    supplied = record.get("record_hash")
                    body = {key: value for key, value in record.items() if key != "record_hash"}
                    if supplied != digest(body):
                        raise JournalError("journal hash mismatch")
                    previous = supplied
                    offsets.append(offset)
                    hashes.append(supplied)
                    try:
                        resolved = resolve_journal_blob_refs(record, self.path, blob_cache)
                    except (OSError, ValueError) as error:
                        raise JournalError("invalid journal blob reference") from error
                    if not isinstance(resolved, dict):
                        raise JournalError("journal blob did not resolve to an object")
                    if rebuild:
                        if first_record is None:
                            first_record = resolved
                            if projection is not None:
                                from kernel_stateframe_call_coverage import CoverageIndex

                                projection.run_id = resolved["run_id"]
                                projection.task_id = resolved["task_id"]
                                # Keep the initialized index private until the full
                                # scan passes assert_owner and publication completes.
                                coverage_index = CoverageIndex(projection, _register=False)
                        if projection is not None:
                            from kernel_stateframe_call_coverage import EVENT

                            projection._index_receipt_record(resolved)
                            projection._receipt_generation = sequence
                            projection._advance_framefit_receipt(resolved)
                            if resolved.get("kind") == EVENT:
                                try:
                                    coverage_index._accept(
                                        resolved.get("coverage_proof"), sequence=sequence)
                                except Exception:
                                    projection._framefit_receipt_overflow = True
                                    coverage_index._advance_sequence(sequence)
                            else:
                                coverage_index._advance_sequence(sequence)
                        record_bytes = len(canonical_bytes(resolved))
                        validated.append((resolved, record_bytes))
                        cache_bytes += record_bytes
                        if self._record_cache_limit is not None:
                            while (len(validated) > self._record_cache_limit
                                   or cache_bytes > RECORD_CACHE_BYTE_LIMIT):
                                _, removed_bytes = validated.popleft()
                                cache_start += 1
                                cache_bytes -= removed_bytes
                    # Replay consumers own their rows too. Keeping the same
                    # object here would let them corrupt a later cached read.
                    yield copy.deepcopy(resolved) if rebuild and not legacy else resolved
                self.assert_owner()
            self._record_offsets = offsets
            self._record_hashes = hashes
            if rebuild:
                self._record_cache = [row for row, _size in validated]
                self._record_cache_sizes = [size for _row, size in validated]
                self._record_cache_start = cache_start
                self._record_cache_bytes = cache_bytes
                self._clear_records_since_cache()
                if self._sequence == 0 and first_record is not None:
                    # A resumed writer has no in-memory head until first replay.
                    # Bind the verified run identity before receipt replay: the
                    # call-coverage index derives its authority from this ID.
                    # Keep the full stream until those projections are built.
                    self._sequence, self._head = sequence, previous
                    self.run_id = first_record["run_id"]
                    self.task_id = first_record["task_id"]
                if legacy:
                    self._rebuild_receipt_index(self._record_cache)
                    if sequence == self._sequence:
                        self._rebuild_framefit_receipt_projection(self._record_cache)
                    else:
                        self._reset_framefit_receipt_projection()
                else:
                    for name in ("_receipt_refs", "_receipt_ref_ends", "_receipt_ref_set", "_response_request_ids",
                                 "_request_sequences", "_tool_reconciliation_records",
                                 "_journal_applied_edit_rows", "_vacuity_latest_check",
                                 "_vacuity_last_edit", "_receipt_generation",
                                 "_action_receipt_ordinal_step",
                                 "_action_receipt_ordinal_step_set",
                                 "_action_receipt_ordinal_counts",
                                 # Check numbering must survive resume; without these a resumed run restarts at 1.
                                 "check_receipt_count", "check_execution_count"):
                        setattr(self, name, getattr(projection, name))
                    if sequence == self._sequence:
                        for name in ("_framefit_receipt_records", "_framefit_receipt_history",
                                     "_framefit_receipt_cursor", "_framefit_receipt_overflow",
                                     "_framefit_latest_check", "_framefit_last_applied_edit_after_check",
                                     "_framefit_origin_shadow_mismatches"):
                            setattr(self, name, getattr(projection, name))
                        self._framefit_pending_coverage_session = None
                        if coverage_index is not None:
                            # Preserve existing contexts referencing the live index.
                            existing = getattr(self, "_framefit_call_coverage_index", None)
                            with coverage_index._lock:
                                coverage_index.journal = self
                            if existing is not None:
                                if (not isinstance(existing, type(coverage_index))
                                        or existing.journal is not self):
                                    raise JournalError(
                                        "call coverage index belongs to a different journal")
                                existing._replace_state_from(coverage_index)
                                existing._publish_context_index()
                                coverage_index = existing
                            else:
                                self._framefit_call_coverage_index = coverage_index
                                coverage_index._publish_context_index()
                        if self._framefit_receipt_history is not None:
                            from kernel_framefit_receipt_history import coverage_session_for
                            coverage = coverage_session_for(self, None)
                            self._framefit_receipt_history.ensure_coverage(coverage)
                            if coverage.digest is not None:
                                self._framefit_pending_coverage_session = coverage
                    else:
                        self._reset_framefit_receipt_projection()
                self._trim_record_cache()

    def validate_checkpoint_journal(self) -> None:
        """Verify a trimmed checkpoint's full journal without retaining its heap."""
        with self._lock:
            self.assert_owner()
            if self._replaying:
                raise JournalError("nested replay is forbidden")
            self._replaying = True
            try:
                count, head = 0, None
                for record in self._records(rebuild=False):
                    count, head = record["sequence"], record["record_hash"]
                if count != self._sequence or head != self._head:
                    raise JournalError("checkpoint journal head does not match saved state")
            finally:
                self._replaying = False

    def _trim_record_cache(self) -> None:
        limit = self._record_cache_limit
        if (not hasattr(self, "_record_cache_sizes")
                or len(self._record_cache_sizes) != len(self._record_cache)):
            # Compatibility with checkpoints made before bounded retention.
            self._record_cache_sizes = [len(canonical_bytes(row)) for row in self._record_cache]
            self._record_cache_bytes = sum(self._record_cache_sizes)
        if limit is not None:
            while (len(self._record_cache) > limit
                   or self._record_cache_bytes > RECORD_CACHE_BYTE_LIMIT):
                self._record_cache.pop(0)
                self._record_cache_start += 1
                self._record_cache_bytes -= self._record_cache_sizes.pop(0)

    def _ensure_record_index(self) -> None:
        if (len(getattr(self, "_record_offsets", ())) != self._sequence
                or len(getattr(self, "_record_hashes", ())) != self._sequence
                or (self._sequence and self._record_hashes[-1] != self._head)):
            for _ in self.records(rebuild=False):
                pass
            if (len(self._record_offsets) != self._sequence
                    or len(self._record_hashes) != self._sequence
                    or (self._sequence and self._record_hashes[-1] != self._head)):
                raise JournalError("journal index does not match durable head")

    def _indexed_record(self, sequence: int) -> dict:
        """Hydrate one verified line without materializing its predecessors."""
        return next(self._indexed_records(sequence, sequence))

    def _indexed_records(self, first: int, last: int, *,
                         kinds: frozenset[str] | None = None) -> Iterator[dict]:
        """Hydrate a contiguous range with one open and a bounded shared blob LRU."""
        self._ensure_record_index()
        if first > last:
            return
        blob_cache = _ReplayBlobCache()
        writer_rows = (() if _STARTUP_WRITER_ROWS is None
                       else _verified_writer_rows(self, first, last))
        if writer_rows:
            for row in writer_rows:
                self.assert_owner()
                if kinds is None or row.envelope["kind"] in kinds:
                    hydrated = self._hydrate_record(row.line, row.envelope, blob_cache)
                    yield copy.deepcopy(hydrated) if hydrated is row.envelope else hydrated
            return
        fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            reader, writer = os.fstat(handle.fileno()), os.fstat(self._fd)
            if ((reader.st_dev, reader.st_ino) != (writer.st_dev, writer.st_ino)
                    or not stat.S_ISREG(reader.st_mode)):
                raise JournalError("journal replaced while reading indexed record")
            handle.seek(self._record_offsets[first - 1])
            for sequence in range(first, last + 1):
                self.assert_owner()
                if handle.tell() != self._record_offsets[sequence - 1]:
                    raise JournalError("indexed journal offset mismatch")
                line = handle.readline(MAX_RECORD_BYTES + 1)
                if kinds is None:
                    yield self._resolve_indexed_line(line, sequence, blob_cache)
                else:
                    record = self._resolve_indexed_line(line, sequence, blob_cache, kinds=kinds)
                    if record is not None:
                        yield record

    def _verified_indexed_envelope(self, line: bytes, sequence: int) -> dict:
        """Check one stored line against the in-memory index; blobs stay unresolved."""
        if len(line) > MAX_RECORD_BYTES or not line.endswith(b"\n"):
            raise JournalError("oversize or torn indexed journal record")
        try:
            record = json.loads(line)
            canonical = canonical_bytes(record) + b"\n"
        except (ValueError, TypeError, UnicodeError) as error:
            raise JournalError("invalid indexed journal JSON") from error
        expected_previous = self._record_hashes[sequence - 2] if sequence > 1 else None
        expected_hash = self._record_hashes[sequence - 1]
        if (not isinstance(record, dict) or canonical != line
                or type(record.get("sequence")) is not int
                or record["sequence"] != sequence
                or record.get("schema") != "stateframe-audit/1"
                or record.get("journal_format") != FORMAT
                or record.get("run_id") != self.run_id
                or record.get("task_id") != self.task_id
                or record.get("event_id") != f"{self.run_id}:{sequence}"
                or record.get("previous_hash") != expected_previous
                or record.get("record_hash") != expected_hash
                or record.get("record_hash") != digest(
                    {key: value for key, value in record.items() if key != "record_hash"})):
            raise JournalError("indexed journal hash or lineage mismatch")
        return record

    def _resolve_indexed_line(self, line: bytes, sequence: int, blob_cache: dict, *,
                              kinds: frozenset[str] | None = None) -> dict | None:
        record = self._verified_indexed_envelope(line, sequence)
        if kinds is not None and record["kind"] not in kinds:
            return None
        try:
            resolved = resolve_journal_blob_refs(record, self.path, blob_cache)
        except (OSError, ValueError) as error:
            raise JournalError("invalid indexed journal blob reference") from error
        if not isinstance(resolved, dict):
            raise JournalError("indexed journal blob did not resolve to an object")
        return resolved

    def _extend_replay_index(self, create: bool = False) -> _ReplayIndex | None:
        """Re-prove the indexed prefix by its bytes, decode only the new tail.

        Returns the index covering the whole durable stream, or None when the
        prefix changed or the stream is not exactly what the writer indexed; the
        caller then takes the full validating pass, which raises as before.
        """
        index = self.__dict__.get("_replay_index")
        if index is None:
            if not create:
                return None
            index = _ReplayIndex()
        if (index.through > self._sequence or index.size > self._size
                or len(self._record_hashes) != self._sequence
                or len(self._record_offsets) != self._sequence
                or (self._sequence and self._record_hashes[-1] != self._head)):
            self.__dict__.pop("_replay_index", None)
            return None
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as handle:
                reader, writer = os.fstat(handle.fileno()), os.fstat(self._fd)
                if ((reader.st_dev, reader.st_ino) != (writer.st_dev, writer.st_ino)
                        or not stat.S_ISREG(reader.st_mode) or reader.st_size != self._size):
                    raise JournalError("journal replaced while proving replay prefix")
                hasher = hashlib.sha256()
                remaining = index.size
                while remaining:
                    chunk = handle.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise JournalError("journal prefix shorter than its proof")
                    hasher.update(chunk)
                    remaining -= len(chunk)
                if hasher.digest() != index.digest:
                    raise JournalError("journal prefix changed since it was proven")
                additions: list[tuple[str, int]] = []
                sequence = index.through
                while sequence < self._sequence:
                    sequence += 1
                    if handle.tell() != self._record_offsets[sequence - 1]:
                        raise JournalError("indexed journal offset mismatch")
                    line = handle.readline(MAX_RECORD_BYTES + 1)
                    record = self._verified_indexed_envelope(line, sequence)
                    hasher.update(line)
                    additions.append((record["kind"], sequence))
                if handle.tell() != self._size or handle.read(1):
                    raise JournalError("journal has bytes outside the indexed rows")
            self.assert_owner()
        except (JournalError, OSError):
            self.__dict__.pop("_replay_index", None)
            return None
        for kind, sequence in additions:
            index.kinds.setdefault(kind, []).append(sequence)
        index.through, index.size, index.digest = self._sequence, self._size, hasher.digest()
        self._replay_index = index
        return index

    def _replay_index_plan(self, kinds: frozenset[str]) -> list[int] | None:
        """Ascending sequences of the wanted kinds, or None to use the full pass."""
        if self._replaying or self._record_cache_limit is None:
            return None
        index = self._extend_replay_index()
        if index is None:
            return None
        return sorted(sequence for kind in kinds for sequence in index.kinds.get(kind, ()))

    def _replay_rows(self, sequences: Sequence[int]) -> Iterator[dict]:
        """Hydrate only the planned rows.

        Every delivered row is checked against its stored line and blobs, as the
        full pass did: a row verified by an earlier replay is reused only while the
        proven prefix still covers its line and each blob file keeps the stat
        identity it had when verified, otherwise it is read and verified again. A
        row still in the live suffix is then delivered in its published key order,
        matching what ranged replay hands out.
        """
        index = self.__dict__.get("_replay_index")
        for sequence in sequences:
            self.assert_owner()
            entry = index.rows.get(sequence) if index is not None else None
            if entry is not None and self._replay_blobs_current(entry[1]):
                index.rows.move_to_end(sequence)
                verified = entry[0]
            else:
                if entry is not None:
                    index.row_bytes -= index.rows.pop(sequence)[2]
                verified = next(self._indexed_records(sequence, sequence))
                if index is not None:
                    self._remember_replay_row(index, sequence, verified)
            cache_start = getattr(self, "_record_cache_start", 0)
            if cache_start + len(self._record_cache) == self._sequence and sequence > cache_start:
                yield self._record_cache[sequence - 1 - cache_start]
            else:
                yield verified

    @staticmethod
    def _blob_hashes(value: object, found: set[str]) -> None:
        if isinstance(value, dict):
            reference = value.get("$blob")
            if isinstance(reference, str) and len(value) == 2:
                found.add(reference)
                return
            for item in value.values():
                ContinuationJournal._blob_hashes(item, found)
        elif isinstance(value, list):
            for item in value:
                ContinuationJournal._blob_hashes(item, found)

    def _blob_signature(self, hashes: Iterable[str]) -> tuple | None:
        """Stat identity (incl. ctime, which a writer cannot set) of loose blob files."""
        blob_dir = self.path.parent / "blobs"
        signature = []
        for blob_hash in sorted(hashes):
            try:
                info = os.lstat(blob_dir / f"{blob_hash}.zlib")
            except OSError:
                return None
            if not stat.S_ISREG(info.st_mode):
                return None
            signature.append((blob_hash, info.st_ino, info.st_size,
                              info.st_mtime_ns, info.st_ctime_ns))
        return tuple(signature)

    def _replay_blobs_current(self, signature: tuple) -> bool:
        return not signature or self._blob_signature(
            [item[0] for item in signature]) == signature

    def _remember_replay_row(self, index: _ReplayIndex, sequence: int, row: dict) -> None:
        """Keep a verified row whose blobs (nested ones included) are all loose files."""
        try:
            start = self._record_offsets[sequence - 1]
            end = (self._record_offsets[sequence] if sequence < self._sequence else self._size)
            envelope = json.loads(os.pread(self._fd, end - start, start))
            pending: set[str] = set()
            self._blob_hashes(envelope, pending)
            closure: set[str] = set()
            size = end - start
            while pending:
                blob_hash = pending.pop()
                if blob_hash in closure:
                    continue
                closure.add(blob_hash)
                encoded = kernel_measurement._read_journal_blob(self.path, blob_hash)
                size += len(encoded)
                self._blob_hashes(json.loads(encoded), pending)
            signature = self._blob_signature(closure)
        except (OSError, ValueError):
            return
        if signature is None or size > REPLAY_ROW_CACHE_BYTE_LIMIT:
            return
        index.rows[sequence] = (row, signature, size)
        index.row_bytes += size
        while index.row_bytes > REPLAY_ROW_CACHE_BYTE_LIMIT:
            index.row_bytes -= index.rows.popitem(last=False)[1][2]

    def _hydrate_record(self, line: bytes, envelope: dict, blob_cache: dict) -> dict:
        # The caller has independently verified these exact stored bytes.
        if b'"$blob"' not in line:
            return envelope
        try:
            resolved = resolve_journal_blob_refs(envelope, self.path, blob_cache)
        except (OSError, ValueError) as error:
            raise JournalError("invalid journal blob reference") from error
        if not isinstance(resolved, dict):
            raise JournalError("journal blob did not resolve to an object")
        return resolved

    def _record_range(self, start: int, stop: int, *, detached: bool = True) -> Iterator[dict]:
        """Zero-based half-open range: stream evicted prefix, detach cached suffix."""
        index = start
        while index < stop:
            self.assert_owner()
            # A consumer may append under this reentrant lock between yields.
            # Recheck the suffix position so eviction cannot shift the snapshot.
            cache_start = getattr(self, "_record_cache_start", 0)
            if cache_start + len(self._record_cache) != self._sequence:
                yield from self._indexed_records(index + 1, stop)
                return
            if index < cache_start:
                disk_stop = min(stop, cache_start)
                yield from self._indexed_records(index + 1, disk_stop)
                index = disk_stop
            else:
                record = self._record_cache[index - cache_start]
                yield copy.deepcopy(record) if detached else record
                index += 1

    def _clear_records_since_cache(self) -> None:
        self._records_since_cache.clear()
        self._records_since_cache_bytes = 0

    def _trim_records_since_cache(self) -> None:
        while (len(self._records_since_cache) > RECORD_SUFFIX_CACHE_LIMIT
               or self._records_since_cache_bytes > RECORD_SUFFIX_CACHE_BYTE_LIMIT):
            _cursor, (_end, _rows, size) = self._records_since_cache.popitem(last=False)
            self._records_since_cache_bytes -= size

    def _extend_records_since_cache(
            self, sequence: int, record: dict, record_bytes: int,
    ) -> None:
        if not self._records_since_cache:
            return
        previous_sequence = sequence - 1
        for cursor, (end, rows, size) in tuple(self._records_since_cache.items()):
            if end != previous_sequence or size + record_bytes > RECORD_SUFFIX_CACHE_BYTE_LIMIT:
                self._records_since_cache_bytes -= size
                del self._records_since_cache[cursor]
                continue
            rows.append(record)
            self._records_since_cache[cursor] = (sequence, rows, size + record_bytes)
            self._records_since_cache_bytes += record_bytes
        self._trim_records_since_cache()

    def _remember_records_since(self, sequence: int, rows: tuple[dict, ...]) -> None:
        cache_start = self._record_cache_start
        cache_end = cache_start + len(self._record_cache)
        if (len(rows) > RECORD_CACHE_LIMIT
                or sequence < cache_start or cache_end != self._sequence
                or sequence - cache_start + len(rows) != len(self._record_cache)):
            return
        first_size = sequence - cache_start
        sizes = self._record_cache_sizes[first_size:]
        if len(sizes) != len(rows):
            return
        size = sum(sizes)
        if size > RECORD_SUFFIX_CACHE_BYTE_LIMIT:
            return
        detached = [copy.deepcopy(row) for row in rows]
        previous = self._records_since_cache.pop(sequence, None)
        if previous is not None:
            self._records_since_cache_bytes -= previous[2]
        self._records_since_cache[sequence] = (self._sequence, detached, size)
        self._records_since_cache_bytes += size
        self._trim_records_since_cache()

    def _reset_framefit_receipt_projection(self) -> None:
        self._framefit_receipt_records = []
        self._framefit_receipt_history = None
        self._framefit_pending_coverage_session = None
        self._framefit_receipt_cursor = 0
        self._framefit_receipt_overflow = False
        self._framefit_latest_check = None
        self._framefit_last_applied_edit_after_check = None

    def _rebuild_framefit_receipt_projection(
            self, records: Iterable[Mapping[str, object]] | None = None) -> None:
        """Replay the bounded projection after the journal index is authoritative."""
        self._reset_framefit_receipt_projection()
        from kernel_framefit_receipt_history import coverage_session_for

        try:
            coverage = coverage_session_for(self, None)
        except Exception:
            # Audit replay stays readable; typed construction fails closed.
            self._framefit_receipt_overflow = True
            return
        for record in self._record_cache if records is None else records:
            self._advance_framefit_receipt(record, coverage=coverage)
        if (self._framefit_receipt_history is not None
                and coverage is not None and coverage.digest is not None):
            self._framefit_pending_coverage_session = coverage

    def cached_records(self) -> Sequence[dict]:
        """Return a fixed prefix that detaches only records the caller reads."""
        with self._lock:
            self.assert_owner()
            if getattr(self, "_record_cache_limit", None) is None:
                if len(self._record_cache) != self._sequence:
                    for _record in self.records():
                        pass
                return tuple(self._record_cache)
            # The R0 probe supplies an in-memory journal double without a disk
            # index; real journals must prove index coverage before exposing it.
            if hasattr(self, "_record_offsets"):
                ContinuationJournal._ensure_record_index(self)
            return _CachedRecordView(self, self._sequence, getattr(self, "_head", None))

    def cached_records_since(self, sequence: int) -> tuple[dict, ...]:
        """Return validated records after ``sequence``, replaying old cursors."""
        if type(sequence) is not int or sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        with self._lock:
            self.assert_owner()
            if self._record_cache_limit is None:
                if len(self._record_cache) != self._sequence:
                    for _record in self.records():
                        pass
                return tuple(self._record_cache[sequence:])
            if sequence >= self._sequence:
                self._remember_records_since(self._sequence, ())
                return ()
            cached = self._records_since_cache.get(sequence)
            if cached is not None and cached[0] == self._sequence:
                self._records_since_cache.move_to_end(sequence)
                self._remember_records_since(self._sequence, ())
                return tuple(copy.deepcopy(row) for row in cached[1])
            rows = tuple(self._record_range(sequence, self._sequence))
            self._remember_records_since(sequence, rows)
            self._remember_records_since(self._sequence, ())
            return rows

    def _borrow_records_since(self, sequence: int) -> tuple[dict, ...]:
        """Return host-owned read-only rows for reducers that never mutate records."""
        if type(sequence) is not int or sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        with self._lock:
            self.assert_owner()
            if self._record_cache_limit is None:
                if len(self._record_cache) != self._sequence:
                    for _record in self.records():
                        pass
                return tuple(self._record_cache[sequence:])
            if sequence >= self._sequence:
                self._remember_records_since(self._sequence, ())
                return ()
            cached = self._records_since_cache.get(sequence)
            if (sequence < self._record_cache_start and cached is not None
                    and cached[0] == self._sequence):
                # Cursor older than the retained window: reuse its fanout suffix.
                # In-window cursors use the range reader, which lends host rows.
                self._records_since_cache.move_to_end(sequence)
                rows = tuple(cached[1])
            else:
                # Restart, retention overflow or a skipped cursor leaves a gap;
                # the ordinary range reader verifies any missing durable prefix.
                rows = tuple(self._record_range(sequence, self._sequence, detached=False))
            self._remember_records_since(self._sequence, ())
            return rows

    def record_by_event_id(self, reference: object) -> dict | None:
        """Resolve one durable event without replaying its predecessors."""
        with self._lock:
            self.assert_owner()
            if not isinstance(reference, str):
                return None
            prefix = f"{self.run_id}:"
            if not reference.startswith(prefix):
                return None
            suffix = reference[len(prefix):]
            if (not suffix.isascii() or not suffix.isdecimal()
                    or suffix.startswith("0") or len(suffix) > 20):
                return None
            sequence = int(suffix)
            if sequence < 1 or sequence > self._sequence:
                return None
            row = next(self._record_range(sequence - 1, sequence))
            return row if row.get("event_id") == reference else None

    @profiled_journal_span("journal_emit")
    def emit(self, kind: str, **fields: object) -> dict[str, object]:
        identity_fire = False
        identity_error: dict[str, str] | None = None
        try:
            from kernel_verdict_identity import prepare_journal_event
            fields, identity_fire = prepare_journal_event(self, kind, fields)
        except ImportError as error:
            # Keep this journal usable as a standalone continuation primitive;
            # the identity organ is an explicit opt-in kernel seam.
            identity_error = {
                "event_schema": "stateframe-harden8-authority-error/1",
                "failure_class": "ADVISORY",
                "boundary": "journal.identity_adapter",
                "disposition": "degrade",
                "error_type": type(error).__name__,
            }
            fields.setdefault("harden8_advisory_failure", identity_error)
        with self._lock:
            self.assert_owner()
            if self._replaying or self._notifying:
                raise JournalError("cannot append while replaying or publishing")
            global _STARTUP_WRITER_ROWS
            if (self._sequence == 0 and self._record_cache_limit is not None
                    and startup_pilot_enabled()):
                if _STARTUP_WRITER_ROWS is None:
                    from weakref import WeakKeyDictionary

                    with _STARTUP_WRITER_ROWS_LOCK:
                        if _STARTUP_WRITER_ROWS is None:
                            _STARTUP_WRITER_ROWS = WeakKeyDictionary()
                _STARTUP_WRITER_ROWS[self] = _WriterRows()
            writer_rows = None if _STARTUP_WRITER_ROWS is None else _STARTUP_WRITER_ROWS.get(self)
            if writer_rows is not None and kind in (
                    "request_prepared", "qualified_request_sealed", "request_submitted", CHECKPOINT_KIND):
                _STARTUP_WRITER_ROWS.pop(self, None)
                writer_rows = None
            if kind == "run_started" and self._sequence != 0:
                raise ValueError("run_started is only valid as the first event")
            if not isinstance(kind, str) or not kind or RESERVED.intersection(fields):
                # N1 class: a telemetry write must never kill a run. The earlier run ALL arm died at
                # step 0 on this raise. Record a typed rejection instead and continue; the reserved journal
                # fields are never overwritten by caller data.
                rejected_fields = sorted(str(name)[:64] for name in RESERVED.intersection(fields))
                if isinstance(kind, str) and kind:
                    # Valid kind, reserved caller key(s): keep the event (no lost telemetry) with each reserved key
                    # renamed to field_<key>, and flag it so the cut gate (count must be 0) names the producer.
                    fields = {
                        **{key: value for key, value in fields.items() if key not in RESERVED},
                        **{f"field_{key}": fields[key] for key in rejected_fields},
                        "reserved_fields_renamed": rejected_fields,
                    }
                else:
                    fields = {
                        "producer": "kernel_continuation_journal",
                        "rejected_kind": type(kind).__name__ if not isinstance(kind, str) else "",
                        "reserved_fields": rejected_fields,
                        "dispatch": False,
                    }
                    kind = "journal_rejected_event"
            record = {
                **fields, "schema": "stateframe-audit/1", "kind": kind,
                "run_id": self.run_id, "task_id": self.task_id,
                "event_id": f"{self.run_id}:{self._sequence + 1}",
                "sequence": self._sequence + 1, "timestamp_ns": time.time_ns(),
                "journal_format": FORMAT, "previous_hash": self._head,
            }
            # Freeze nested caller-owned values before hashing/writing.
            encoded_record = canonical_bytes(record)
            record = json.loads(encoded_record)
            with profile_host_span(self, "journal_blob_io"):
                stored_record = externalize_journal_fields(
                    record, self.path, self._blob_cache)
            # One canonical encode of the stored record: the hash covers the sorted members without
            # record_hash, and the written line is the same member bytes with record_hash merged in
            # sorted position (byte-identical to canonical_bytes of the finished record).
            values = {key: canonical_bytes(value) for key, value in stored_record.items()}
            keys = sorted(values)
            members = [canonical_bytes(key) + b":" + values[key] for key in keys]
            record_hash = "sha256:" + hashlib.sha256(
                b"{" + b",".join(members) + b"}").hexdigest()
            if writer_rows is not None:
                from bisect import bisect_left

                hash_member = b'"record_hash":' + canonical_bytes(record_hash)
                hash_position = bisect_left(keys, "record_hash")
                members.insert(hash_position, hash_member)
            else:
                values["record_hash"] = canonical_bytes(record_hash)
                members = [canonical_bytes(key) + b":" + values[key] for key in sorted(values)]
            line = b"{" + b",".join(members) + b"}\n"
            record["record_hash"] = record_hash
            if len(line) > MAX_RECORD_BYTES:
                raise ValueError("journal record exceeds limit")
            offset = self._size
            sequence_before, head_before = self._sequence, self._head
            anchor = getattr(self, "_fl_writer_anchor", None)
            if anchor is not None:
                from kernel_fl_checkpoint_capture import _file_stamp
                try:
                    stamp = _file_stamp(os.fstat(self._fd))
                except OSError:
                    stamp = None
                if (anchor.stamp != stamp
                        or anchor.sequence != self._sequence or getattr(self, "_publication_batch", None) is not None):
                    self._fl_writer_anchor = anchor = None
            bytes_written = 0
            write_attempted = False
            try:
                view = memoryview(line)
                with self.host_spans.measure("append_fsync", sequence=record["sequence"]):
                    # Keep interrupted report writes recoverable, including a
                    # partial final summary. Release the intent before fanout.
                    intent = self._begin_publication(complete_line=line) if self._reporting_observer_failures else None
                    while view:
                        write_attempted = True
                        count = os.write(self._fd, view)
                        if count <= 0:
                            raise OSError("journal write made no progress")
                        bytes_written += count
                        view = view[count:]
                    batch = getattr(self, "_publication_batch", None)
                    if batch is not None:
                        self._size += len(line)
                        self._sequence, self._head = record["sequence"], record_hash
                        batch.append((record, offset, len(encoded_record), identity_fire))
                        return record
                    if kind == CHECKPOINT_KIND:
                        self._checkpoint_seen = True
                    if (getattr(self, "group_commit", False) and kind in BATCHABLE_TELEMETRY_KINDS
                            and not getattr(self, "_checkpoint_seen", True)):
                        self._unsynced = True
                    else:
                        # Also covers every earlier unsynced telemetry row (one fsync per file).
                        os.fsync(self._fd)
                        self._unsynced = False
                    if intent is not None:
                        intent.unlink()
                        _sync_directory(intent.parent)
                self._size += len(line)
                if anchor is not None:
                    # This record is durable and has its final bytes. Batch and resumed
                    # writers rebuild on their next capture after a discontinuity.
                    from kernel_fl_checkpoint_capture import CaptureBoundaryError
                    try:
                        if kind == "request_submitted":
                            stored_record["record_hash"] = record_hash
                        anchor.append(line, stored_record)
                        anchor.stamp = _file_stamp(os.fstat(self._fd))
                    except (CaptureBoundaryError, OSError):
                        self._fl_writer_anchor = None
                self._publish_record(record, offset, len(encoded_record))
                if writer_rows is not None:
                    keys.insert(hash_position, "record_hash")
                    stored_record["record_hash"] = record_hash
                    envelope = {key: stored_record[key] for key in keys}
                    writer_rows.append(_WriterRow(offset, line, envelope,
                                                  len(encoded_record) + len(hash_member) + 1))
            except BaseException as error:
                empty_append_failure = False
                if (isinstance(error, OSError) and write_attempted and bytes_written == 0
                        and self._size == offset and self._sequence == sequence_before
                        and self._head == head_before):
                    try:
                        empty_append_failure = os.fstat(self._fd).st_size == offset
                        if empty_append_failure:
                            self.assert_owner()
                    except (OSError, JournalError):
                        empty_append_failure = False
                if not empty_append_failure:
                    self._poison(f"{type(error).__name__} appending {kind!r} after seq "
                                 f"{self._sequence}: {str(error)[:160]}")
                raise
            self._report_observer_failures()
            if identity_fire and not _is_observer_failure_overflow(record):
                from kernel_verdict_identity import journal_identity_fired
                journal_identity_fired(self, kind)
            return record

    def _publish_record(self, record: dict, offset: int, encoded_size: int) -> None:
        """Advance live projections and notify subscribers for one persisted row."""
        self._sequence, self._head = record["sequence"], record["record_hash"]
        if record["kind"] == CHECKPOINT_KIND:
            self._checkpoint_seen = True
            self._last_durable_checkpoint_sequence = record["sequence"]
        try:
            if len(getattr(self, "_record_offsets", ())) == record["sequence"] - 1:
                self._record_offsets.append(offset)
                self._record_hashes.append(record["record_hash"])
            if self._record_cache_start + len(self._record_cache) == record["sequence"] - 1:
                # record_hash is added after the initial canonical encoding.
                record_bytes = encoded_size + len(canonical_bytes({
                    "record_hash": record["record_hash"]})) - 1
                cached_record = exact_deepcopy(record)
                self._record_cache.append(cached_record)
                self._record_cache_sizes.append(record_bytes)
                self._record_cache_bytes += record_bytes
                self._trim_record_cache()
                self._extend_records_since_cache(
                    record["sequence"], cached_record, record_bytes,
                )
            else:
                # This should only be reachable after an interrupted
                # validation pass; force the next indexed read to rebuild.
                self._record_cache = []
                self._record_cache_start = record["sequence"]
                self._record_cache_bytes = 0
                self._record_cache_sizes = []
                self._clear_records_since_cache()
            # FRAMEFIT5 consumes the validated cache via its existing cursor
            # API when requested; unrelated events need no receipt work.
            self._index_receipt_record(record)
            self._receipt_generation = record["sequence"]
            self._notifying = True
            # The summary is terminal audit data. Delivering it could produce
            # another observer failure and require another summary indefinitely.
            audit_only = _is_observer_failure_overflow(record)
            generated = getattr(self, "generated_artifacts", None)
            if generated is not None:
                if audit_only:
                    generated.advance_audit_record(record)
                else:
                    self._notify_isolated(
                        "generated_artifacts", generated.observe, record,
                        on_unobserved=generated.mark_unobserved)
            with self.host_spans.measure("subscriber_fanout", sequence=record["sequence"]):
                self._reap_dead_subscribers()
                for name, observer in self._subscribers.items():
                    if self._subscriber_cursors.get(name, 0) != record["sequence"] - 1:
                        raise JournalError("subscriber sequence gap")
                    self._subscriber_cursors[name] = record["sequence"]
                    selected = self._subscriber_kinds.get(name)
                    if audit_only:
                        advance_audit = self._subscriber_audit_advance.get(name)
                        if advance_audit is not None:
                            advance_audit(record["sequence"])
                        self._publication_stats["filtered"] += 1
                    elif selected is None or record.get("kind") in selected:
                        self._publication_stats["published"] += 1
                        self._publication_stats["deep_copies"] += 1
                        self._notify_isolated(name, observer, record)
                    else:
                        self._publication_stats["filtered"] += 1
        finally:
            self._notifying = False

    def _poison(self, cause: str) -> None:
        """Poison the writer and remember WHY (first cause wins; every later assert quotes it)."""
        self._poisoned = True
        if not getattr(self, "_poison_cause", None):
            self._poison_cause = cause

    def _notify_isolated(self, name: str, observer, record: Mapping[str, object],
                         *, on_unobserved=None) -> None:
        """Deliver an already-DURABLE record to one observer; its failure cannot poison the writer.

        10-08: fanout ran inside the append's poison handler, so any observer exception (including
        an observer that itself calls emit() and hits "cannot append while publishing") poisoned a
        healthy fsynced journal and every later emit died at assert_owner with no cause. The
        failure is journaled as journal_observer_failed right after the append instead.
        """
        try:
            # Stays on the stdlib copy: tests/test_journal_replay_copy_budget_guard.py and
            # tests/test_journal_replay_retry_prefix_guard.py count copy.deepcopy calls here.
            observer(copy.deepcopy(record))
        except Exception as error:  # noqa: BLE001 - isolated, then journaled
            error_type, message = type(error).__name__, _observer_failure_message(error)
            self._record_observer_failure(name, record, error_type, message)
            if callable(on_unobserved):
                try:
                    on_unobserved(record, error_type=error_type, error=message)
                except Exception as marker_error:  # noqa: BLE001 - preserve the original failure
                    self._record_observer_failure(
                        f"{name}_unobserved_marker", record,
                        type(marker_error).__name__, _observer_failure_message(marker_error))

    def _record_observer_failure(self, name: str, record: Mapping[str, object],
                                 error_type: str, message: str) -> None:
        self._publication_stats["observer_failures"] = (
            self._publication_stats.get("observer_failures", 0) + 1)
        sequence = int(record["sequence"])
        active_report = self._reporting_observer_failures
        report = active_report or self._pending_observer_failure_report
        intent = self.path.parent / _OBSERVER_FAILURE_INTENT
        try:
            if report is None:
                # A batch's full prefix is durable before its first callback,
                # even though the projection cursor is still moving through it.
                base, head = self._observer_batch_head or (self._sequence, self._head)
                if head is None or os.path.lexists(intent):
                    raise JournalError("cannot start observer failure report")
                self.sync()
                report = _ObserverFailureReport(base, head, [], None)
                self._pending_observer_failure_report = report
            if active_report is None and len(report.details) < _OBSERVER_FAILURE_DETAIL_LIMIT:
                detail = {
                    "subscriber": str(name), "event_kind": str(record["kind"]),
                    "event_sequence": sequence, "error_type": error_type, "error": message,
                }
                report.details.append(externalize_journal_fields(detail, self.path, self._blob_cache))
            else:
                first, last, count = report.overflow or (sequence, sequence, 0)
                report.overflow = min(first, sequence), max(last, sequence), count + 1
            # Commit before any later callback can interrupt fanout or replay.
            report.save(intent)
        except BaseException:
            self._poison("observer failure report requires recovery")
            raise

    def _report_observer_failures(self) -> None:
        report = self._pending_observer_failure_report
        if self._reporting_observer_failures is not None or report is None:
            return
        try:
            self.assert_owner()
            self._finish_observer_failure_report(self.path.parent / _OBSERVER_FAILURE_INTENT, report)
            self._pending_observer_failure_report = None
        except BaseException:
            self._poison("observer failure report requires recovery")
            raise

    def _finish_observer_failure_report(self, intent: Path, report: _ObserverFailureReport,
                                        *, committed_details: int = 0,
                                        summary_committed: bool = False) -> None:
        self._reporting_observer_failures = report
        try:
            for index in range(committed_details, len(report.details)):
                self.emit(_OBSERVER_FAILURE_KIND, **report.detail(index, self.path))
            summary = report.summary()
            if summary is not None and not summary_committed:
                self.emit(_OBSERVER_FAILURE_KIND, **summary)
            intent.unlink()
            _sync_directory(self.path.parent)
        finally:
            self._reporting_observer_failures = None

    def _resume_observer_failure_report(self) -> None:
        intent = self.path.parent / _OBSERVER_FAILURE_INTENT
        try:
            report = _ObserverFailureReport.load(intent, self._sequence)
            if report is None:
                return
            summary = report.summary()
            if (self._record_hashes[report.base_sequence - 1] != report.base_head
                    or self._sequence - report.base_sequence > 2 * len(report.details) + (summary is not None)):
                raise JournalError("pending observer failure report does not match journal")
            from kernel_verdict_identity import FIRED_EVENT

            committed_details = 0
            summary_committed = False
            detail_marker_allowed = False
            for record in self._record_range(report.base_sequence, self._sequence, detached=False):
                if (detail_marker_allowed and record["kind"] == FIRED_EVENT
                        and record.get("source_event") == _OBSERVER_FAILURE_KIND):
                    detail_marker_allowed = False
                    continue
                is_summary = committed_details == len(report.details)
                expected = summary if is_summary else report.detail(committed_details, self.path)
                if (record["kind"] != _OBSERVER_FAILURE_KIND or expected is None or summary_committed
                        or _is_observer_failure_overflow(record) != is_summary
                        or any(record.get(key) != value for key, value in expected.items())):
                    raise JournalError("journal diverged from pending observer failure report")
                if is_summary:
                    summary_committed = True
                else:
                    committed_details += 1
                    detail_marker_allowed = True
            self._finish_observer_failure_report(intent, report, committed_details=committed_details,
                                                 summary_committed=summary_committed)
        except BaseException:
            self._poison("pending observer failure report could not be recovered")
            raise

    def host_span_snapshot(self) -> tuple[dict[str, object], ...]:
        return self.host_spans.snapshot()

    def emit_batch(self, events: Sequence[tuple[str, Mapping[str, object]]], *,
                   atomic: bool = False) -> list[dict[str, object]]:
        """Append a batch of ordinary records under one writer lease.

        The atomic path acknowledges a batch after its shared durability barrier.
        Source observation batches request it directly. Other callers follow the
        turn publication switch unless they explicitly request it.
        """
        if not isinstance(events, Sequence) or isinstance(events, (str, bytes, bytearray)):
            raise JournalError("journal batch must be a sequence")
        normalized = []
        for event in events:
            if (not isinstance(event, tuple) or len(event) != 2
                    or not isinstance(event[0], str)
                    or not isinstance(event[1], Mapping)):
                raise JournalError("journal batch event is malformed")
            normalized.append((event[0], dict(event[1])))
        with self._lock:
            self.assert_owner()
            if (len(normalized) < 2 or self._sequence == 0
                    or getattr(self, "_verdict_identity_provider", None) is not None
                    or not (atomic or os.environ.get(_PUBLICATION_SWITCH, "").strip().lower() == "on")):
                return [self.emit(kind, **fields) for kind, fields in normalized]
            if _STARTUP_WRITER_ROWS is not None:
                _STARTUP_WRITER_ROWS.pop(self, None)
            return self._emit_atomic_batch(normalized)

    def _begin_publication(self, *, complete_line: bytes | None = None) -> Path:
        if __package__:
            from .kernel_turn_publication import atomic_file
        else:
            from kernel_turn_publication import atomic_file

        intent = self.path.parent / _PUBLICATION_INTENT
        if os.path.lexists(intent):
            self._poison("unfinished journal publication")
            raise JournalError("unfinished journal publication")
        size = self._size
        self._ensure_record_index()
        start = self._record_offsets[-1]
        tail = os.pread(self._fd, size - start, start)
        if len(tail) != size - start or not tail.endswith(b"\n"):
            self._poison("cannot verify journal publication base")
            raise JournalError("cannot verify journal publication base")
        # A legacy telemetry-only suffix can precede this boundary. Flush it before
        # pointing the rollback intent at it so recovery always has a durable base.
        self.sync()
        metadata: list[int | str] = [size, start, hashlib.sha256(tail).hexdigest()]
        # Preserve a complete report row if the writer stopped before it could
        # clear the intent. Ordinary batches still roll back as a unit.
        if complete_line is not None:
            metadata.extend((len(complete_line), hashlib.sha256(complete_line).hexdigest()))
        atomic_file(intent, canonical_bytes(metadata))
        return intent

    def _emit_atomic_batch(self, events: list[tuple[str, dict]]) -> list[dict]:
        if self._replaying or self._notifying or hasattr(self, "_publication_batch"):
            raise JournalError("cannot batch while replaying or publishing")
        before = self._sequence, self._head
        self._publication_batch = []
        try:
            with self.host_spans.measure("append_fsync", sequence=before[0] + 1):
                intent = self._begin_publication()
                rows = [self.emit(kind, **fields) for kind, fields in events]
                os.fsync(self._fd)
                intent.unlink()
                _sync_directory(intent.parent)
            pending = self._publication_batch
        except BaseException:
            self._poison("journal publication outcome requires recovery")
            raise
        finally:
            del self._publication_batch
        self._sequence, self._head = before
        try:
            self._observer_batch_head = rows[-1]["sequence"], rows[-1]["record_hash"]
            try:
                for record, offset, encoded_size, _ in pending:
                    self._publish_record(record, offset, encoded_size)
            finally:
                self._observer_batch_head = None
            self._report_observer_failures()
            if any(fire for _, _, _, fire in pending):
                from kernel_verdict_identity import journal_identity_fired
                for record, _, _, fire in pending:
                    if fire:
                        journal_identity_fired(self, record["kind"])
        except BaseException:
            self._poison("durable journal publication requires observer replay")
            raise
        return rows

    def sync(self) -> None:
        """Make every written row durable now (boundary hook; no-op when nothing is pending)."""
        with self._lock:
            if getattr(self, "_unsynced", False) and self._fd is not None and os.getpid() == self._pid:
                os.fsync(self._fd)
                self._unsynced = False

    def flush_pending(self, kind: str) -> None:
        if not getattr(self, "_unsynced", False): return
        with self._lock:
            if not getattr(self, "_unsynced", False):
                return
            self.assert_owner()
            try:
                os.fsync(self._fd)
                self._unsynced = False
            except BaseException as error:
                self._poison(f"{type(error).__name__} appending {kind!r} after seq "
                             f"{self._sequence}: {str(error)[:160]}")
                raise

    def close(self) -> None:
        with self._lock:
            sync_error: OSError | None = None
            if os.getpid() == self._pid:
                try:
                    from kernel_host_cache import flush_journal_cache_summaries

                    flush_journal_cache_summaries(self)
                except Exception:
                    # Request cache telemetry cannot prevent journal closure.
                    pass
                try:
                    from kernel_reason_log import flush_summary

                    flush_summary(self)
                except Exception:
                    # The reason-log summary is logging only.
                    pass
            try:
                if self._cold_start_root is not None:
                    self._finish_cold_start_host_spans()
                try:
                    self.sync()  # last rows (including close-time telemetry) durable before the fd goes
                except OSError as error:
                    sync_error = error
                    self._poison("fsync failed while closing the journal")
                if self._fd is not None:
                    # Closing an inherited fd must not explicitly unlock the parent's lease.
                    # The handle stays named until it is closed: a child forked in between drops it by name.
                    try:
                        os.close(self._fd)
                    except OSError:
                        self._poison("close failed while closing the journal")
                        raise
                    finally:
                        self._fd = None
            finally:
                token = self._outline_capability_listener_token
                self._outline_capability_listener_token = None
                if token is not None:
                    from repo_intel_core.ts_dispatch import reset_outline_capability_listener

                    reset_outline_capability_listener(token)
            if sync_error is not None:
                raise sync_error

    def __enter__(self) -> ContinuationJournal:
        self.assert_owner()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
