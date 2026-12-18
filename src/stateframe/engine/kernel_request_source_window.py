"""Render a bounded source window around the requested location.

Preserve source coordinates so a displayed range can be matched to subsequent
read and edit operations.
"""
from __future__ import annotations

import ast
import copy
import difflib
import functools
import hashlib
import json
import os
import re
import stat
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeVar, cast
from weakref import WeakKeyDictionary

from kernel_frame_request_allocation import (
    FrameRequestAllocation,
    FrameRequestAllocationError,
)
from kernel_paged_source import locate_symbol, source_revision, symbol_outline
from kernel_request_evidence_closure import (
    _DENIED_PARTS as _LOOKUP_DENIED_PARTS,
    SourceClosureWatch,
    TicketIdentity,
    build_source_closure,
    closure_plan_for_runtime,
    initialization_fact,
    omission_blocks_delivery,
    record_final_source_delivery,
    record_source_delivery,
    render_closure_receipt,
    source_resolver_key,
    ticket_identity_for_runtime,
    units_for_path,
    zero_byte_source_path,
)
from kernel_aha11_native_honesty import SourceReservation, _public_path, reserve_source_unit
from kernel_measurement import profile_active_host_span, profiled_function_span
import kernel_workspace_truth as _workspace_truth
from kernel_tree_digest import compatible_revision, read_row
from kernel_evictfix_mode import enabled as evictfix_enabled
from kernel_obligation_assess import UnavailableEvidence, _unavailable_evidence

if TYPE_CHECKING:
    from kernel_working_set_render import CarrierWitness
    from kernel_workspace_consumers import WorkspaceConsumers
    from kernel_workspace_tree import Directory, Entry


SCHEMA = "stateframe-request-source-window/1"
WINDOW_MARKER = "[Request budget source window]"
WINDOW_CONTENT_MARKER = "[Source window content]"
WINDOW_END_MARKER = "[End source window]"
MODEL_WINDOW_MARKER = "[Model source window]"
MODEL_WINDOW_SCHEMA = SCHEMA + "-projection/1"
_HEADER = re.compile(r"^\[(?:Current|Working) source: ([^\]\n]+)\]$")
_RANGE = re.compile(r"^--- source lines (\d+)-(\d+) ---$")
_PATH = re.compile(r"(?<![\w./-])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+")
_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_MAX_PAGE_LINES = 1000
_MAX_PAGE_CHARS = 64_000
_DEFAULT_CONTEXT_LINES = 12
C5_TARGET_CONTEXT_LINES = 50
_MIN_WINDOW_CHARS = 512
_VERIFIED_SOURCE_HISTORY_LIMIT = 256
_VERIFIED_SOURCE_LOCATION = re.compile(r"^\$(?:\.messages)?\[(\d+)\]\.content$")
_VERIFIED_SOURCE_HISTORY_LOCK = threading.RLock()
_LANGUAGE_BY_SUFFIX = {
    ".py": "python", ".go": "go", ".rs": "rust", ".ts": "typescript",
    ".tsx": "typescript", ".js": "javascript", ".jsx": "javascript",
    ".java": "java", ".php": "php", ".vue": "vue",
}

DEFERRED_SOURCE_NOTICE_HEADER = "[Deferred required source paths]"
_DEFERRED_SOURCE_PATHS_LABEL = _workspace_truth.TRUTHFUL_DEFERRED_SOURCE_PATHS_LABEL
DEFERRED_SOURCE_RANGES_LABEL = "Source paths with deferred ranges (read only if needed):"
_LEGACY_DEFERRED_SOURCE_PATHS_LABEL = "Required source paths omitted from this request:"
_READ_PAGE_HEADER = re.compile(
    r"^\[read page\] path=(?P<path>.+?) revision=(?P<revision>sha256:[0-9a-f]{64}) "
    r"lines=(?P<start>\d+)-(?P<end>\d+)/(?P<total>\d+) requested=.+? "
    r"effective=lines:(?P<effective_start>\d+)-(?P<effective_end>\d+)@"
    r"(?P<start_column>\d+):(?P<end_column>\d+) clip=\S+ "
    r"chars=(?P<chars>\d+) bytes=(?P<bytes>\d+) "
    r"truncated=(?P<truncated>true|false) decoded_with_replacement=(?P<replaced>true|false)$"
)
_LIVE_WORKSPACE_DEFERRED_FACT_PATTERNS = (
    re.compile(
        r"^File (?P<path>.+) (?:exists|does not exist) in the live workspace "
        r"\(probe=stat(?:;revision=\S+)?\)\.$"
    ),
    re.compile(
        r"^Lines \d+-\d+ of (?P<path>.+?) were "
        r"(?:last delivered|delivered but clipped) at turn \d+ "
        r"\(read receipt(?: revision=\S+)?\)\.$"
    ),
    re.compile(
        r"^No current read receipt for (?P<path>.+?)(?: lines=\d+-\d+)?; "
        r"fetch current source before relying on it\.$"
    ),
    re.compile(
        r"^Current workspace fact unavailable for (?P<path>.+?) "
        r"\(probe=(?:stat|receipt), reason=.+\); refresh evidence\.$"
    ),
)


def _normalized_deferred_paths(paths: Sequence[object]) -> tuple[str, ...]:
    normalized: list[str] = []
    for path in paths:
        value = str(path).replace("\\", "/").strip().removeprefix("./")
        if value and value not in normalized:
            normalized.append(value)
    return tuple(normalized)


def discovery_read_source_receipts(runtime: object, root: Path) -> dict[str, dict[str, str]]:
    """Retain only exact current source bytes already observed by this run."""
    raw = getattr(runtime, "_empirical_frame_sources", {})
    if not isinstance(raw, Mapping):
        return {}
    from kernel_public_localization import public_path
    from kernel_stateframe_headcarry import _read_optional_source

    receipts: dict[str, dict[str, str]] = {}
    for path, row in raw.items():
        if not isinstance(path, str) or not isinstance(row, Mapping):
            continue
        safe = _safe_framefit_path(path)
        content = row.get("content")
        revision = row.get("revision")
        reference = row.get("reference")
        if (safe != path or public_path(path) != path or row.get("full") is not True
                or not isinstance(content, str) or not isinstance(revision, str)
                or source_revision(content) != revision
                or not isinstance(reference, str) or not reference.strip()):
            continue
        current = _read_optional_source(root, path)
        if current is None or current != content.encode("utf-8"):
            continue
        receipts[path] = {"revision": revision, "reference": reference.strip()}
    return receipts


def _render_truthful_deferred_source_notice(
        paths: Sequence[object], *,
        delivered_source_ranges: Sequence[tuple[str, str, int, int]] = (),
        range_deferrals: bool = False,
) -> str:
    """Render delivered source spans and excerpts omitted from this request."""
    normalized = _normalized_deferred_paths(paths)
    if not normalized:
        raise ValueError("deferred source notice requires at least one path")
    lines = [
        DEFERRED_SOURCE_NOTICE_HEADER,
        "Source ranges delivered in this request:",
    ]
    delivered = sorted({
        (str(path).replace("\\", "/").strip().removeprefix("./"),
         str(revision or ""), int(start), int(end))
        for path, revision, start, end in delivered_source_ranges
        if str(path).strip() and isinstance(start, int) and not isinstance(start, bool)
        and isinstance(end, int) and not isinstance(end, bool) and start > 0 and end >= start
    })
    if delivered:
        lines.extend(
            f"- {path}:{start}-{end} revision={revision or 'unknown'}"
            for path, revision, start, end in delivered
        )
    else:
        lines.append("- none")
    lines.append(DEFERRED_SOURCE_RANGES_LABEL if range_deferrals else _DEFERRED_SOURCE_PATHS_LABEL)
    lines.extend(f"- {path}" for path in normalized)
    return "\n".join(lines)


def _upsert_truthful_deferred_source_notice(
        messages: list[dict[str, object]], paths: Sequence[object],
) -> None:
    from kernel_request_diet import (
        _fully_delivered_source_paths,
        _source_delivery_ranges,
        truthful_read_panels_enabled,
    )

    requested = _normalized_deferred_paths(paths)
    if not truthful_read_panels_enabled():
        if not requested:
            return
        messages[:] = [
            message for message in messages
            if not (
                isinstance(message, Mapping)
                and message.get("role") == "user"
                and isinstance(message.get("content"), str)
                and message["content"].startswith(DEFERRED_SOURCE_NOTICE_HEADER)
            )
        ]
        messages.append({
            "role": "user",
            "content": "\n".join((
                DEFERRED_SOURCE_NOTICE_HEADER,
                _workspace_truth.READ_BEFORE_USE_LABEL,
                *(f"- {path}" for path in requested),
            )),
            "_request_budget_section": "stage_evidence",
        })
        return
    fully_delivered = _fully_delivered_source_paths(messages)
    normalized = tuple(path for path in requested if path not in fully_delivered)
    delivered = [
        (path, revision, start, end)
        for (path, revision), ranges in sorted(_source_delivery_ranges(messages).items())
        for start, end in ranges
    ]
    # These notices are host-generated request panels, including legacy panels
    # that carried a standing read imperative. Rebuild them from the current
    # request contents so stale paths and imperatives cannot survive in history.
    messages[:] = [
        message for message in messages
        if not (
            isinstance(message, Mapping)
            and message.get("role") == "user"
            and isinstance(message.get("content"), str)
            and message["content"].startswith(DEFERRED_SOURCE_NOTICE_HEADER)
        )
    ]
    if not normalized:
        return
    content = _render_truthful_deferred_source_notice(
        normalized, delivered_source_ranges=delivered, range_deferrals=True,
    )
    notice = {
        "role": "user",
        "content": content,
        "_request_budget_section": "stage_evidence",
    }
    messages.append(notice)


def _executable_deferred_read_route(
        path: object, revision: object, route: object,
) -> bool:
    normalized_path = _normalized_deferred_paths((path,))
    if not normalized_path or not isinstance(route, Mapping):
        return False
    path_text = normalized_path[0]
    if not isinstance(revision, str):
        return False
    revision_text = revision.strip()
    route_paths = _normalized_deferred_paths((route.get("path", ""),))
    handles = route.get("unit_handles")
    return bool(
        str(route.get("status", "")).upper() == "EXECUTABLE_BOUNDED_READ"
        and route.get("tool") == "read"
        and route_paths == (path_text,)
        and revision_text.casefold() not in {"", "unknown", "none", "null"}
        and str(route.get("revision", "")).strip() == revision_text
        and isinstance(handles, Sequence)
        and not isinstance(handles, (str, bytes, bytearray))
        and handles
        and all(isinstance(handle, str) and handle.strip() for handle in handles)
    )


def source_delivery_satisfied(receipt: object) -> bool:
    """Accept only exact-wire COMPLETE or a fully verified deferred receipt."""
    if not isinstance(receipt, Mapping):
        return False
    proof_status = str(receipt.get("proof_status", "")).upper()
    status = str(receipt.get("status", "")).upper()
    if proof_status != "VERIFIED":
        return False
    if status == "COMPLETE":
        return True
    deferred_paths = receipt.get("deferred_paths")
    path_results = receipt.get("paths")
    if (status != "DEFERRED"
            or not isinstance(deferred_paths, Sequence)
            or isinstance(deferred_paths, (str, bytes, bytearray))
            or receipt.get("deferred_notice_verified") is not True
            or receipt.get("read_tool_available") is not True
            or not isinstance(path_results, Mapping)):
        return False
    for raw_path in deferred_paths:
        path_values = _normalized_deferred_paths((raw_path,))
        if not path_values:
            return False
        path = path_values[0]
        row = path_results.get(path)
        route = row.get("retrieval_route") if isinstance(row, Mapping) else None
        revision = row.get("revision", "") if isinstance(row, Mapping) else ""
        if (not isinstance(row, Mapping)
                or str(row.get("status", "")).upper() != "DEFERRED"
                or str(row.get("proof_status", "")).upper() != "VERIFIED"
                or not _executable_deferred_read_route(path, revision, route)):
            return False
    return bool(deferred_paths)


def record_verified_source_messages(
        runtime: object, messages: Sequence[Mapping[str, object]], receipt: object,
) -> int:
    """Remember exact source messages only after a verified provider submission."""
    if not source_delivery_satisfied(receipt) or not isinstance(receipt, Mapping):
        return 0
    locations = receipt.get("final_message_locations")
    paths = receipt.get("paths")
    if not isinstance(locations, Mapping) or not isinstance(paths, Mapping):
        return 0
    additions: list[dict[str, str]] = []
    for raw_path, raw_locations in locations.items():
        normalized = _normalized_deferred_paths((raw_path,))
        if not normalized:
            continue
        path = normalized[0]
        path_receipt = paths.get(path)
        if (not isinstance(path_receipt, Mapping)
                or str(path_receipt.get("proof_status", "")).upper() != "VERIFIED"):
            continue
        revision = str(path_receipt.get("revision", "")).strip()
        if not revision or revision.casefold() in {"unknown", "none", "null"}:
            continue
        if not isinstance(raw_locations, Sequence) or isinstance(
                raw_locations, (str, bytes, bytearray)):
            continue
        for location in raw_locations:
            match = _VERIFIED_SOURCE_LOCATION.fullmatch(str(location))
            if match is None:
                continue
            index = int(match.group(1))
            if not 0 <= index < len(messages):
                continue
            message = messages[index]
            content = message.get("content") if isinstance(message, Mapping) else None
            if not isinstance(content, str):
                continue
            additions.append({
                "path": path,
                "revision": revision,
                "message_sha256": _digest(content),
            })
    if not additions:
        return 0
    with _VERIFIED_SOURCE_HISTORY_LOCK:
        existing = getattr(runtime, "_verified_source_message_history", ())
        history = [dict(item) for item in existing
                   if isinstance(item, Mapping)
                   and isinstance(item.get("path"), str)
                   and isinstance(item.get("revision"), str)
                   and isinstance(item.get("message_sha256"), str)] \
            if isinstance(existing, Sequence) and not isinstance(
                existing, (str, bytes, bytearray)) else []
        for item in additions:
            history = [previous for previous in history if (
                previous["path"], previous["revision"], previous["message_sha256"]
            ) != (item["path"], item["revision"], item["message_sha256"])]
            history.append(item)
        setattr(runtime, "_verified_source_message_history",
                history[-_VERIFIED_SOURCE_HISTORY_LIMIT:])
    return len(additions)


def _verified_prior_source_message(
        plan: Mapping[str, object], path: str, content: str, current_revision: object,
) -> bool:
    history = plan.get("verified_prior_source_messages", ())
    if not isinstance(history, Sequence) or isinstance(history, (str, bytes, bytearray)):
        return False
    digest = _digest(content)
    expected_revision = str(current_revision)
    return any(
        isinstance(item, Mapping)
        and str(item.get("path", "")).replace("\\", "/") == path
        and str(item.get("revision", "")) != expected_revision
        and str(item.get("message_sha256", "")) == digest
        for item in history
    )


def partial_source_paths_for_deferred_delivery(
        plan: Mapping[str, object], receipt: object, *,
        absent_pages_deferrable: bool = False,
) -> tuple[str, ...]:
    """Return selected, proven-partial paths with a revision-bound read route.

    The absent-pages option permits final allocation to defer paths whose
    selected pages are absent from the final wire. Other proof failures remain
    terminal; in that mode, already-deferred and fully delivered paths are
    excluded.
    """
    if not isinstance(receipt, Mapping):
        return ()
    authorization = receipt.get("workspace_authorization")
    path_results = receipt.get("paths")
    raw_failures = receipt.get("proof_failures")
    failures = (
        raw_failures
        if isinstance(raw_failures, Sequence)
        and not isinstance(raw_failures, (str, bytes, bytearray))
        else ()
    )
    proof_status = str(receipt.get("proof_status", "")).upper()
    failure_paths: list[str] = []
    all_absent = bool(failures)
    for failure in failures:
        normalized = (
            _normalized_deferred_paths((failure.get("path", ""),))
            if isinstance(failure, Mapping)
            and failure.get("kind") == "final_wire_proof_missing"
            else ()
        )
        if not normalized:
            all_absent = False
            break
        failure_paths.append(normalized[0])
    absent_only = absent_pages_deferrable and proof_status == "FAILED" and all_absent
    absent_failure_paths = set(failure_paths) if absent_only else set()
    accepted_proof = {"VERIFIED", "FAILED"} if absent_only else {"VERIFIED"}
    if (
        str(receipt.get("status", "")).upper() != "PARTIAL"
        or proof_status not in accepted_proof
        or (raw_failures and not absent_only)
        or receipt.get("read_tool_available") is not True
        or not isinstance(authorization, Mapping)
        or str(authorization.get("status", "")).upper() != "VERIFIED"
        or not isinstance(path_results, Mapping)
    ):
        return ()
    raw_deferred = plan.get("deferred_paths", ())
    deferred_paths = set(
        raw_deferred
        if isinstance(raw_deferred, Sequence)
        and not isinstance(raw_deferred, (str, bytes, bytearray))
        else ()
    )
    revisions = plan.get("revisions")
    revisions = revisions if isinstance(revisions, Mapping) else {}
    units_by_path: dict[str, list[str]] = {}
    for unit in plan.get("units", ()):
        if not isinstance(unit, Mapping):
            continue
        normalized = _normalized_deferred_paths((unit.get("path", ""),))
        handle = str(
            unit.get("unit_handle") or unit.get("unit_id") or unit.get("handle") or ""
        ).strip()
        if normalized:
            units_by_path.setdefault(normalized[0], []).append(handle)
    ordered_paths: list[str] = []
    for raw_path in plan.get("paths", ()):
        normalized = _normalized_deferred_paths((raw_path,))
        if normalized and normalized[0] in units_by_path and normalized[0] not in ordered_paths:
            ordered_paths.append(normalized[0])
    ordered_paths.extend(path for path in units_by_path if path not in ordered_paths)

    candidates: list[str] = []
    for path in ordered_paths:
        row = path_results.get(path)
        if (not isinstance(row, Mapping)
                or str(row.get("status", "")).upper() != "PARTIAL"
                or str(row.get("proof_status", "")).upper() not in accepted_proof):
            continue
        omitted_units = row.get("omitted_units")
        if absent_only and (
            path in deferred_paths
            or not (
                (type(omitted_units) is int and omitted_units > 0)
                or path in absent_failure_paths
            )
        ):
            continue
        handles = units_by_path[path]
        revision = str(row.get("revision") or revisions.get(path, "")).strip()
        route = row.get("retrieval_route")
        if (not handles or any(not handle for handle in handles)
                or not _executable_deferred_read_route(path, revision, route)):
            continue
        candidates.append(path)
    return tuple(candidates)


def _wire_deferred_notice_state(
        decoded_wire: object, paths: Sequence[str],
) -> tuple[bool, bool]:
    if isinstance(decoded_wire, Mapping):
        messages = decoded_wire.get("messages")
        tools = decoded_wire.get("tools")
    else:
        messages = decoded_wire if isinstance(decoded_wire, list) else None
        tools = None
    read_available = any(
        isinstance(tool, Mapping)
        and str((tool.get("function", {}) if isinstance(tool.get("function"), Mapping)
                 else tool).get("name", "")) == "read"
        for tool in (tools if isinstance(tools, list) else ())
    )
    required_paths = set(_normalized_deferred_paths(paths))
    notices = deferred_source_notice_paths(messages)
    # Cache projection concatenates host tail messages into V. Parse exact
    # standalone blocks only from that validated region, never source pages,
    # frame JSON, or arbitrary tool text; the canonical notice parser is kept.
    from kernel_cache_layout_view import CacheLayoutError, volatile_blocks
    try:
        blocks = volatile_blocks(messages)
    except CacheLayoutError:
        return False, read_available
    notices += deferred_source_notice_paths([
        {"role": "user", "content": block} for block in blocks
        if block.startswith(DEFERRED_SOURCE_NOTICE_HEADER)
    ])
    # Earlier request notices remain prefix-stable. A canonical historical
    # notice may cover a smaller current deferral set; it can only over-instruct
    # the reader, while every currently deferred path still needs an exact match.
    notice_verified = bool(required_paths and any(
        required_paths.issubset(set(notice)) for notice in notices
    ))
    return notice_verified, read_available


def _read_page_source_range(
        content: object, source_map: Mapping[str, str],
        declared_revisions: Mapping[str, object],
        *, witness: CarrierWitness | None = None,
) -> tuple[str, tuple[int, int], str | None] | None:
    """Accept only an exact, revision-bound, whole-line host read page."""
    if not isinstance(content, str):
        return None
    header, first_separator, remainder = content.partition("\n")
    more_line, second_separator, body = remainder.partition("\n")
    if not first_separator or not second_separator:
        return None
    match = _READ_PAGE_HEADER.fullmatch(header.removesuffix("\r"))
    if match is None:
        return None
    fields = match.groupdict()
    path = fields["path"].replace("\\", "/")
    source = source_map.get(path)
    declared_revision = declared_revisions.get(path)
    if (declared_revision is None or fields["revision"] != str(declared_revision)
            or fields["replaced"] != "false"):
        return None
    try:
        start = int(fields["start"])
        end = int(fields["end"])
        total = int(fields["total"])
        effective_start = int(fields["effective_start"])
        effective_end = int(fields["effective_end"])
        start_column = int(fields["start_column"])
        end_column = int(fields["end_column"])
        chars = int(fields["chars"])
        byte_count = int(fields["bytes"])
    except (TypeError, ValueError):
        return None
    # The host can append other captured context after a read result in the
    # same tool message. The page's authenticated extent is its declared char
    # and byte count; qualify that prefix and leave any later context outside it.
    page_body = body[:chars]
    body_bytes = page_body.encode("utf-8")
    if (len(page_body) != chars or len(body_bytes) != byte_count
            or more_line.startswith("READ_CURSOR_STALE")
            or start != effective_start or end != effective_end or start < 1
            or end < start or end > total or start_column != 0):
        return None
    if witness is not None:
        identity = witness.receipt_identity
        payload_start = len(f"{header}\n{more_line}\n".encode())
        if (identity.path != path or identity.revision != fields["revision"]
                or (identity.first_line, identity.last_line) != (start, end)
                or witness.payload_start != payload_start
                or witness.payload_end != payload_start + byte_count
                or hashlib.sha256(content.encode()).hexdigest() != witness.carrier_sha256):
            return None
    full_source_from_page = None
    if isinstance(source, str) and source_revision(source) == fields["revision"]:
        page_source = source
    else:
        # A single complete read page carries its own full-file revision hash;
        # partial pages still need the host's frozen full source to qualify.
        if (start != 1 or end != total or fields["truncated"] != "false"
                or source_revision(page_body) != fields["revision"]):
            return None
        page_source = page_body
        full_source_from_page = page_body
    source_lines = page_source.splitlines(keepends=True)
    if (total != len(source_lines) or end_column != len(source_lines[end - 1])):
        return None
    expected = "".join(source_lines[start - 1:end])
    if page_body != expected:
        return None
    return path, (start, end), full_source_from_page


def deferred_source_notice_paths(
        messages: object,
) -> tuple[tuple[str, ...], ...]:
    """Return canonical deferred notices in user messages or the latest tool result."""
    if not isinstance(messages, list):
        return ()
    last_tool_index = next(
        (index for index in range(len(messages) - 1, -1, -1)
         if isinstance(messages[index], Mapping)
         and messages[index].get("role") == "tool"),
        -1,
    )
    notices: list[tuple[str, ...]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            continue
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if role == "user":
            if not content.startswith(DEFERRED_SOURCE_NOTICE_HEADER):
                continue
            workspace_notice = _parse_live_workspace_deferred_notice(content)
            if workspace_notice:
                notices.append(workspace_notice)
                continue
            lines = content.splitlines()
            if len(lines) >= 3 and lines[1] == _workspace_truth.READ_BEFORE_USE_LABEL:
                paths = tuple(line[2:] for line in lines[2:] if line.startswith("- "))
                canonical = "\n".join((
                    DEFERRED_SOURCE_NOTICE_HEADER,
                    _workspace_truth.READ_BEFORE_USE_LABEL,
                    *(f"- {path}" for path in paths),
                ))
                if paths and content == canonical:
                    notices.append(paths)
                continue
            parsed = _parse_deferred_source_notice(content)
            if parsed:
                notices.append(parsed)
            continue
        if role != "tool" or index != last_tool_index:
            continue
        lines = content.splitlines()
        for start, line in enumerate(lines):
            if line != DEFERRED_SOURCE_NOTICE_HEADER:
                continue
            notice_lines = lines[start:]
            notice = "\n".join(notice_lines)
            workspace_notice = _parse_live_workspace_deferred_notice(notice)
            if workspace_notice:
                notices.append(workspace_notice)
                continue
            if len(notice_lines) >= 3 and notice_lines[1] == _workspace_truth.READ_BEFORE_USE_LABEL:
                paths = tuple(item[2:] for item in notice_lines[2:] if item.startswith("- "))
                canonical = "\n".join((
                    DEFERRED_SOURCE_NOTICE_HEADER,
                    _workspace_truth.READ_BEFORE_USE_LABEL,
                    *(f"- {path}" for path in paths),
                ))
                if paths and notice == canonical:
                    notices.append(paths)
                continue
            parsed = _parse_deferred_source_notice(notice)
            if parsed:
                notices.append(parsed)
    return tuple(notices)


def _parse_deferred_source_notice(content: str) -> tuple[str, ...]:
    lines = content.splitlines()
    if (len(lines) < 4 or lines[0] != DEFERRED_SOURCE_NOTICE_HEADER
            or lines[1] != "Source ranges delivered in this request:"):
        return ()
    label = next((line for line in lines
                  if line in {
                      _DEFERRED_SOURCE_PATHS_LABEL,
                      _LEGACY_DEFERRED_SOURCE_PATHS_LABEL,
                      DEFERRED_SOURCE_RANGES_LABEL,
                  }), None)
    if label is None:
        return ()
    omitted_index = lines.index(label)
    delivered_rows: list[tuple[str, str, int, int]] = []
    for line in lines[2:omitted_index]:
        if line == "- none":
            continue
        match = re.match(r"^- (.+):(\d+)-(\d+) revision=(\S+)$", line)
        if match is None:
            return ()
        path, start, end, revision = match.groups()
        delivered_rows.append((path, "" if revision == "unknown" else revision,
                               int(start), int(end)))
    paths = tuple(line[2:] for line in lines[omitted_index + 1:] if line.startswith("- "))
    if not paths:
        return ()
    canonical = _render_truthful_deferred_source_notice(
        paths, delivered_source_ranges=delivered_rows,
        range_deferrals=label == DEFERRED_SOURCE_RANGES_LABEL,
    )
    if label == _LEGACY_DEFERRED_SOURCE_PATHS_LABEL:
        canonical = canonical.replace(
            _DEFERRED_SOURCE_PATHS_LABEL,
            _LEGACY_DEFERRED_SOURCE_PATHS_LABEL,
            1,
        )
    if content != canonical:
        return ()
    return paths


def _parse_live_workspace_deferred_notice(content: str) -> tuple[str, ...]:
    """Parse only the exact one-line facts emitted for deferred source paths."""
    from kernel_workspace_truth import enabled as workspace_truth_enabled

    if not workspace_truth_enabled():
        return ()
    lines = content.splitlines()
    if (len(lines) < 3 or lines[0] != DEFERRED_SOURCE_NOTICE_HEADER
            or lines[1] != "Current live-workspace source status:"):
        return ()

    paths: list[str] = []
    unattached_paths: list[str] = []
    footer = lines.index(_DEFERRED_SOURCE_PATHS_LABEL, 2) if _DEFERRED_SOURCE_PATHS_LABEL in lines else len(lines)
    for line in lines[2:footer]:
        match = None
        for pattern in _LIVE_WORKSPACE_DEFERRED_FACT_PATTERNS:
            match = pattern.fullmatch(line)
            if match is not None:
                break
        if match is None:
            return ()
        path = match.group("path").replace("\\", "/").strip().removeprefix("./")
        if not path or path in paths:
            return ()
        paths.append(path)
        if line.startswith("No current read receipt for "):
            unattached_paths.append(path)
    if footer < len(lines) and (
            not unattached_paths or lines[footer + 1:] != [f"- {path}" for path in unattached_paths]):
        return ()
    return tuple(paths) if content == "\n".join(lines) else ()


def _final_wire_proof_identity(
        receipt: Mapping[str, object],
) -> tuple[str, str, str, str] | None:
    authorization = receipt.get("workspace_authorization")
    authorization = authorization if isinstance(authorization, Mapping) else {}
    context_digest = str(receipt.get("context_digest", "")).strip()
    submitted_digest = str(receipt.get("submitted_http_bytes_digest", "")).strip()
    scope = str(authorization.get("scope", "")).strip()
    generation = str(authorization.get("generation", "")).strip()
    if (
        str(receipt.get("proof_status", "")).upper() != "VERIFIED"
        or receipt.get("proof_failures")
        or receipt.get("transport_identity") != "VERIFIED"
        or authorization.get("status") != "VERIFIED"
        or not scope or not generation
        or not context_digest or context_digest.upper() in {"UNKNOWN", "UNVERIFIED"}
        or not submitted_digest or submitted_digest.upper() in {"UNKNOWN", "UNVERIFIED"}
    ):
        return None
    return context_digest, submitted_digest, scope, generation


def _complete_source_path_delivery_is_verified(row: object) -> bool:
    if (not isinstance(row, Mapping)
            or str(row.get("status", "")).upper() != "COMPLETE"
            or str(row.get("proof_status", "")).upper() != "VERIFIED"):
        return False
    selected_units = row.get("selected_units")
    delivered_units = row.get("delivered_units")
    omitted_units = row.get("omitted_units")
    selected_handles = row.get("selected_unit_handles")
    delivered_handles = row.get("delivered_unit_handles")
    omitted_handles = row.get("omitted_unit_handles")
    return (
        type(selected_units) is int and selected_units > 0
        and type(delivered_units) is int and delivered_units == selected_units
        and type(omitted_units) is int and omitted_units == 0
        and isinstance(selected_handles, Sequence)
        and not isinstance(selected_handles, (str, bytes, bytearray))
        and bool(selected_handles)
        and isinstance(delivered_handles, Sequence)
        and not isinstance(delivered_handles, (str, bytes, bytearray))
        and isinstance(omitted_handles, Sequence)
        and not isinstance(omitted_handles, (str, bytes, bytearray))
        and not omitted_handles
        and len(selected_handles) == selected_units
        and tuple(selected_handles) == tuple(delivered_handles)
        and all(isinstance(handle, str) and handle.strip() for handle in selected_handles)
    )


def _delivery_proof_matches_final_wire(
        proof: object, path: str, identity: tuple[str, str, str, str],
) -> bool:
    if not isinstance(proof, Mapping):
        return False
    context_digest, submitted_digest, scope, generation = identity
    key = proof.get("key")
    return (
        proof.get("schema") == "stateframe-delivery-proof/1"
        and proof.get("request_id") == context_digest
        and proof.get("serialized_request_digest") == context_digest
        and proof.get("context_digest") == context_digest
        and proof.get("submitted_payload_hash") == context_digest
        and proof.get("submitted_http_bytes_digest") == submitted_digest
        and proof.get("transport_identity") == "VERIFIED"
        and proof.get("wire_contains_exact") is True
        and bool(str(proof.get("final_message_location", "")).strip())
        and isinstance(key, Mapping)
        and key.get("canonical_path") == path
        and key.get("workspace_scope") == scope
        and key.get("workspace_generation") == generation
    )


def _verified_complete_final_wire_paths(
        receipt: Mapping[str, object], selected_paths: set[str],
) -> set[str]:
    identity = _final_wire_proof_identity(receipt)
    path_results = receipt.get("paths")
    proof_rows_by_path = receipt.get("delivery_proofs")
    if (identity is None or not isinstance(path_results, Mapping)
            or not isinstance(proof_rows_by_path, Mapping)):
        return set()
    verified: set[str] = set()
    for path in selected_paths:
        row = path_results.get(path)
        proofs = proof_rows_by_path.get(path)
        if (not _complete_source_path_delivery_is_verified(row)
                or not isinstance(proofs, Sequence)
                or isinstance(proofs, (str, bytes, bytearray)) or not proofs):
            continue
        if all(_delivery_proof_matches_final_wire(proof, path, identity) for proof in proofs):
            verified.add(path)
    return verified


def _plan_omission_rows(value: object) -> Sequence[object]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    return ()


def _plan_omission_is_relevant(
        row: object, selected_paths: set[str], covered_paths: set[str],
) -> bool:
    if not isinstance(row, Mapping):
        return True
    path = str(row.get("path", "")).strip()
    if not path:
        return True
    return path not in covered_paths and omission_blocks_delivery(row, selected_paths)


def _plan_has_relevant_omissions(
        plan: Mapping[str, object], selected_paths: set[str],
        verified_deferred_paths: set[str], verified_complete_paths: set[str],
) -> bool:
    covered_paths = verified_deferred_paths | verified_complete_paths
    return any(
        _plan_omission_is_relevant(row, selected_paths, covered_paths)
        for key in ("omissions", "skipped_files")
        for row in _plan_omission_rows(plan.get(key, ()))
    )


def _prune_verified_complete_path_omissions(
        plan: dict[str, object], verified_complete_paths: set[str],
) -> None:
    if not verified_complete_paths:
        return
    for key in ("omissions", "skipped_files"):
        rows = plan.get(key)
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
            continue
        retained = [
            row for row in rows
            if not isinstance(row, Mapping)
            or str(row.get("path", "")).strip() not in verified_complete_paths
        ]
        if len(retained) != len(rows):
            plan[key] = tuple(retained) if isinstance(rows, tuple) else retained


def _selected_delivery_paths_satisfied(
        path_results: Mapping[str, object], selected_paths: set[str],
) -> bool:
    if not selected_paths:
        return False
    for path in selected_paths:
        row = path_results.get(path)
        if (
            not isinstance(row, Mapping)
            or str(row.get("status", "")).upper() not in {"COMPLETE", "DEFERRED"}
            or str(row.get("proof_status", "")).upper() != "VERIFIED"
        ):
            return False
    return True


def _mark_complete_delivery_status(
        plan: Mapping[str, object], receipt: dict[str, object],
) -> None:
    receipt["status"] = "COMPLETE"
    if not isinstance(plan, dict):
        return
    plan["final_delivery_status"] = "COMPLETE"
    coverage = plan.get("coverage")
    delivered_span = coverage.get("delivered_span") if isinstance(coverage, dict) else None
    if isinstance(delivered_span, dict):
        delivered_span.update({
            "status": "COMPLETE", "deferred_paths": [],
            "deferred_units": 0, "proof_status": "VERIFIED",
        })


def _apply_deferred_delivery_status(
        plan: Mapping[str, object], receipt: dict[str, object],
        deferred_paths: Sequence[str], selected_paths: set[str],
        *, notice_verified: bool,
) -> tuple[str, ...]:
    if (receipt.get("proof_status") != "VERIFIED" or receipt.get("proof_failures")):
        return ()
    path_results = receipt.get("paths")
    if not isinstance(path_results, dict):
        return ()
    # A complete, exact-wire proof can discharge historical omission rows even
    # when this candidate has no deferred path and therefore needs no notice.
    verified_complete_set = _verified_complete_final_wire_paths(receipt, selected_paths)
    if isinstance(plan, dict):
        _prune_verified_complete_path_omissions(plan, verified_complete_set)
    def promote_complete() -> tuple[str, ...]:
        if (
            selected_paths
            and selected_paths.issubset(verified_complete_set)
            and _selected_delivery_paths_satisfied(path_results, selected_paths)
            and not _plan_has_relevant_omissions(
                plan, selected_paths, set(), verified_complete_set,
            )
        ):
            _mark_complete_delivery_status(plan, receipt)
        return ()

    if not notice_verified:
        return promote_complete()
    delivery = plan.get("delivery")
    revisions = plan.get("revisions")
    revisions = revisions if isinstance(revisions, Mapping) else {}
    units_by_path: dict[str, list[str]] = {}
    for unit in plan.get("units", ()):
        if isinstance(unit, Mapping):
            normalized_paths = _normalized_deferred_paths((unit.get("path", ""),))
            handle = str(
                unit.get("unit_handle") or unit.get("unit_id") or unit.get("handle") or ""
            ).strip()
            if normalized_paths:
                units_by_path.setdefault(normalized_paths[0], []).append(handle)
    verified: list[str] = []
    for path in deferred_paths:
        row = path_results.get(path)
        if path not in selected_paths or not isinstance(row, dict):
            continue
        if str(row.get("status", "")).upper() == "COMPLETE":
            continue
        delivery_row = delivery.get(path) if isinstance(delivery, Mapping) else None
        route = row.get("retrieval_route")
        if not isinstance(route, Mapping) and isinstance(delivery_row, Mapping):
            route = delivery_row.get("retrieval_route")
        revision = str(revisions.get(path, "")).strip()
        unit_handles = units_by_path.get(path, [])
        if (not _executable_deferred_read_route(path, revision, route)
                or not unit_handles or any(not handle for handle in unit_handles)):
            continue
        retrieval_route = dict(route)
        retrieval_route.update({
            "path": path,
            "revision": revision,
            "unit_handles": unit_handles,
        })
        row.update({
            "status": "DEFERRED",
            "proof_status": "VERIFIED",
            "deferred_notice_verified": True,
            "retrieval_route": retrieval_route,
        })
        if isinstance(delivery_row, dict):
            delivery_row.update({
                "status": "DEFERRED",
                "proof_status": "VERIFIED",
                "deferred_notice_verified": True,
                "retrieval_route": retrieval_route,
            })
        verified.append(path)
    if not verified:
        # Every declared deferral was re-read and is complete on this wire; the
        # historical notice in the stable prefix must not keep the receipt PARTIAL.
        return promote_complete()

    verified_set = set(verified)
    has_omissions = _plan_has_relevant_omissions(
        plan, selected_paths, verified_set, verified_complete_set,
    )
    all_satisfied = _selected_delivery_paths_satisfied(path_results, selected_paths)
    if all_satisfied and not has_omissions:
        receipt["status"] = "DEFERRED"
        coverage = plan.get("coverage")
        if isinstance(coverage, dict):
            delivered_span = coverage.get("delivered_span")
            if isinstance(delivered_span, dict):
                delivered_span.update({
                    "status": "DEFERRED",
                    "deferred_paths": list(verified),
                    "deferred_units": sum(len(units_by_path.get(path, ())) for path in verified),
                    "proof_status": "VERIFIED",
                })
        if isinstance(plan, dict):
            _prune_verified_complete_path_omissions(plan, verified_complete_set)
            plan["final_delivery_status"] = "DEFERRED"
    return tuple(verified)


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _source_stat_token(root: Path, relative: str, *, strong: bool = False) -> tuple[object, ...]:
    try:
        stat = (root / relative).stat()
    except OSError:
        return (relative, None, None, None)
    token = (relative, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return (*token, stat.st_dev, stat.st_mode, stat.st_ctime_ns) if strong else token


def _line_count(source: str) -> int:
    return len(source.splitlines(keepends=True))


def _source_unavailable(journal: object, reason_code: str) -> UnavailableEvidence:
    return _unavailable_evidence(journal, reason_code,
                                 producer="kernel_request_source_window")


def _path_from_runtime(runtime: object) -> str | None | UnavailableEvidence:
    target = getattr(runtime, "target", None)
    owner = getattr(runtime, "owner", None)
    root = getattr(owner, "root", None)
    if not isinstance(target, Path) or root is None:
        return None
    projected = project_workspace_paths(
        runtime, lambda facts: _target_in_path_facts(runtime, facts, target),
    )
    if projected is not None:
        return projected
    try:
        return target.resolve().relative_to(Path(root).resolve()).as_posix()
    except (OSError, RuntimeError, ValueError):
        return _source_unavailable(getattr(runtime, "journal", None),
                                   "REQUEST_SOURCE_TARGET_UNAVAILABLE")


def _target_in_path_facts(runtime: object, facts: WorkspacePathFacts,
                          target: Path) -> str | UnavailableEvidence:
    try:
        return facts.contained_path(target.absolute())
    except (OSError, RuntimeError, ValueError):
        return _source_unavailable(getattr(runtime, "journal", None),
                                   "REQUEST_SOURCE_TARGET_UNAVAILABLE")


_CONVERSATION_HISTORY = re.compile(
    r"(?:previous conversation|prior conversation|earlier conversation|conversation history|"
    r"earlier session|continuation context):", re.IGNORECASE)
_CONVERSATION_ROLE = re.compile(r"(?:user|assistant|tool):", re.IGNORECASE)
_CURRENT_REQUEST = re.compile(r"(?:current task|current request):", re.IGNORECASE)
_MARKDOWN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _source_selection_text(text: str) -> tuple[str, int]:
    """Exclude labeled prior dialogue from selection, keeping the task untouched."""
    lines = text.splitlines(keepends=True)
    history_start = None
    fence = None
    for index, line in enumerate(lines):
        if match := _MARKDOWN_FENCE.match(line):
            marker, rest = match.groups()
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not rest.strip():
                fence = None
            continue
        if (fence is not None or line.startswith(("    ", "\t"))
                or index > 0 and lines[index - 1].strip()):
            continue
        heading = line.strip()
        if history_start is not None and _CURRENT_REQUEST.fullmatch(heading):
            before = "".join(lines[:history_start])
            if before.strip() or any(row.strip() for row in lines[index + 1:]):
                active = (before + "".join(lines[index:])).strip()
                return active, len("".join(lines[history_start:index]).encode())
            return text, 0
        if history_start is None and _CONVERSATION_HISTORY.fullmatch(heading):
            dialogue = next((row.strip() for row in lines[index + 1:] if row.strip()), "")
            if _CONVERSATION_ROLE.match(dialogue):
                history_start = index
    if history_start is not None:
        active = "".join(lines[:history_start]).strip()
        if active:
            return active, len("".join(lines[history_start:]).encode())
    return text, 0


def _ticket_text(runtime: object) -> str:
    identity = ticket_identity_for_runtime(runtime)
    if identity is not None:
        return identity.text
    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    values: list[str] = []
    if isinstance(row, Mapping):
        for key in (
                "localized_target", "target", "entry", "problem_statement", "ticket_text",
                "public_brief", "brief_text", "symptom", "clause", "msg", "brief"):
            value = row.get(key)
            if isinstance(value, Mapping):
                values.extend(str(item) for item in value.values() if isinstance(item, str))
            elif isinstance(value, str):
                values.append(value)
    information = getattr(owner, "information_policy", None)
    ordinary_brief = getattr(information, "ordinary_brief", None)
    if isinstance(ordinary_brief, str):
        values.append(ordinary_brief)
    return "\n".join(dict.fromkeys(value.strip() for value in values if value.strip()))


def _source_ticket_text(runtime: object) -> str:
    from kernel_read_receipts import enabled as working_set_enabled

    text = _ticket_text(runtime)
    return _source_selection_text(text)[0] if working_set_enabled() else text


def _target_names(runtime: object, ticket: str) -> tuple[str, ...]:
    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    values: list[str] = []
    for value in (getattr(owner, "fn", None),):
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
    if isinstance(row, Mapping):
        for key in ("fn", "symbol", "symbol_name", "target_fn", "localized_symbol"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                values.append(value.strip())
    # Explicit calls and quoted identifiers are safer anchors than arbitrary
    # ticket words.  The broad identifier fallback is used only when the
    # localized owner did not supply a symbol.
    values.extend(match.group(1) for match in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*\(", ticket))
    values.extend(match.group(2) for match in re.finditer(
        r"(['\"])([^'\"\n]+)(?:['\"])", ticket))
    return tuple(dict.fromkeys(value for value in values if value))


_SourceAnchor = tuple[int, int, str]


@dataclass(frozen=True)
class _SourceBlob:
    lines: tuple[str, ...]
    revision: str


@dataclass(frozen=True)
class _SourceAdmission:
    key: tuple[object, ...]
    target: str
    watch: SourceClosureWatch
    plan: Mapping[str, object]


class SourceFit:
    """Derived source work scoped to a single request's budget passes."""

    def __init__(self):
        self.admission: _SourceAdmission | None = None
        self.blobs: dict[str, _SourceBlob] = {}
        self.lexical_anchors: dict[tuple[object, ...], tuple[tuple[_SourceAnchor, ...], bool]] = {}
        self.anchors: dict[tuple[object, ...], tuple[_SourceAnchor, ...]] = {}
        self.windows: dict[tuple[object, ...], str] = {}
        self.reservations: dict[tuple[object, ...], SourceReservation] = {}

    def blob(self, source: str) -> _SourceBlob:
        if source not in self.blobs:
            self.blobs[source] = _SourceBlob(
                tuple(source.splitlines(keepends=True)), source_revision(source),
            )
        return self.blobs[source]

    def anchor_ranges(self, source: str, runtime: object, ticket: str, *,
                      path: str, is_target: bool) -> tuple[_SourceAnchor, ...]:
        with_sites = site_facts_mode() == "on"
        units = units_for_path(closure_plan_for_runtime(runtime), path) if with_sites else ()
        key = (source, path, is_target, ticket, with_sites, _target_names(runtime, ticket),
               entry_symbol(runtime) if with_sites else "", tuple(unit.key() for unit in units))
        if key not in self.anchors:
            self.anchors[key] = _anchor_ranges(
                source, runtime, ticket, path=path, is_target=is_target, source_fit=self,
            )
        return self.anchors[key]


class _LookupWitness:
    """``SourceClosureWatch`` semantics over plain strings, for hot lookups.

    Every path below ``root`` that the resolver consults is stamped together
    with each parent directory. A path below a missing or non-directory
    parent is not stamped: the parent's stamp already decides it. Anything
    that is neither a directory nor a regular file (a symlink, a socket) or
    any unexpected stat error makes the witness permanently non-reusable.
    """

    __slots__ = ("root", "_entries", "_reusable")

    def __init__(self, root: str):
        self.root = root
        self._entries: dict[str, tuple[int, ...] | None] = {}
        self._reusable = True

    @staticmethod
    def _stamp(path: str) -> tuple[int, ...] | None:
        try:
            row = os.lstat(path)
        except FileNotFoundError:
            return None
        identity = (row.st_mode, row.st_dev, row.st_ino)
        if stat.S_ISDIR(row.st_mode):
            return identity
        return (*identity, row.st_size, row.st_mtime_ns, row.st_ctime_ns)

    def _watch(self, path: str) -> tuple[int, ...] | None:
        if path in self._entries:
            return self._entries[path]
        stamp = self._stamp(path)
        self._entries[path] = stamp
        if stamp is not None and not (stat.S_ISDIR(stamp[0]) or stat.S_ISREG(stamp[0])):
            self._reusable = False
        return stamp

    def observe(self, relative: str) -> None:
        parts = PurePosixPath(relative.replace("\\", "/")).parts
        if (not parts or parts[0] == "/" or ".." in parts or relative.startswith("~")
                or any(part.casefold() in _LOOKUP_DENIED_PARTS for part in parts)):
            return  # The resolver rejects it before consulting the workspace.
        try:
            current = self.root
            if self._watch(current) is None:
                return
            for part in parts:
                parent = self._entries[current]
                if parent is None or not stat.S_ISDIR(parent[0]):
                    return
                current = os.path.join(current, part)
                self._watch(current)
        except (OSError, ValueError):
            self._reusable = False

    def current(self) -> bool:
        if not self._reusable:
            return False
        try:
            return all(self._stamp(path) == stamp for path, stamp in self._entries.items())
        except (OSError, ValueError):
            return False


class SourcePassMemo:
    """Import-resolution results shared by the budget passes of one request.

    ``bound_runtime_sources`` revalidates the cached closure on every budget
    pass, and resolving each import candidate (``_dependency_candidates``) is
    the dominant cost of that check. One instance lives for exactly one
    ``_apply_budget_with_diet`` call and is never stored on the runtime.

    A result is reused only when all of its inputs are unchanged: the exact
    source text (part of the key, so content is compared, not timestamps),
    the resolved workspace root, the resolver configuration, and every path
    the resolver consulted, including missing candidates and each parent
    directory. Those are witnessed by ``_LookupWitness`` through lstat
    identity (mode, device, inode; plus size and times for regular files),
    so a created, deleted, retyped or replaced candidate misses without
    relying on timestamps, and any symlink on the way disables reuse. The
    caller still reads and digests every revision and dependency file in
    each pass; only the lookup of which files exist is shared.
    """

    MAX_ENTRIES = 4096

    def __init__(self) -> None:
        self._candidates: dict[tuple[object, ...], tuple[_LookupWitness, tuple[str, ...]]] = {}
        self.hits = 0
        self.misses = 0

    def dependency_candidates(
            self, root: Path, path: str, source: str, adapter: object, *,
            root_resolved: Path | None = None,
            observe_path: Callable[[str], None] | None = None,
    ) -> tuple[str, ...]:
        # Looked up per call so instrumentation of the closure module applies.
        import kernel_request_evidence_closure as evidence_closure

        resolve = evidence_closure._dependency_candidates
        options: dict[str, object] = {}
        if root_resolved is not None:
            options["root_resolved"] = root_resolved
        if observe_path is not None:
            # An outer witness must see every lookup; never answer from memory.
            return resolve(root, path, source, adapter, observe_path=observe_path, **options)
        try:
            resolved = Path(root).resolve()
        except (OSError, RuntimeError, ValueError):
            return resolve(root, path, source, adapter, **options)
        key = (str(root), str(resolved), None if root_resolved is None else str(root_resolved),
               path, source, adapter, evidence_closure.source_resolver_key())
        try:
            cached = self._candidates.get(key)
        except TypeError:  # An unhashable adapter or resolver input: never memoize it.
            return resolve(root, path, source, adapter, **options)
        if cached is not None and cached[0].current():
            self.hits += 1
            return cached[1]
        self.misses += 1
        watch = _LookupWitness(str(resolved))
        result = tuple(resolve(root, path, source, adapter, observe_path=watch.observe, **options))
        if not watch.current():
            # The tree moved while the resolver was reading it (a concurrent
            # writer): the stamps no longer describe what the result saw.
            self._candidates.pop(key, None)
            return result
        if cached is not None or len(self._candidates) < self.MAX_ENTRIES:
            self._candidates[key] = (watch, result)
        return result


def _lexical_source_anchors(
        source: str, lines: Sequence[str], ticket: str, names: Sequence[str],
        entry: str, *, is_target: bool, with_sites: bool,
) -> tuple[tuple[_SourceAnchor, ...], bool]:
    anchors: list[tuple[int, int, str]] = []
    for name in names:
        located = locate_symbol(source, name)
        if located is not None:
            anchors.append((located[0], located[1], f"symbol:{name}"))
            continue
        short_name = name.rsplit(".", 1)[-1]
        for index, line in enumerate(lines, 1):
            if re.search(rf"\b{re.escape(short_name)}\b", line):
                anchors.append((index, index, f"text:{short_name}"))
                break
    entry_absent = False
    if with_sites:
        # A declared entry symbol that this target never mentions is a phantom
        # (P3): the ticket-word fallback below would then anchor on an
        # arbitrary line, so it is suppressed in favour of the module head.
        entry_absent = bool(is_target and entry and locate_symbol(source, entry) is None
                            and not re.search(rf"\b{re.escape(entry.rsplit('.', 1)[-1])}\b",
                                              source))
        literal_hits = 0
        for token in literal_tokens(ticket, exclude=(entry,)):
            pattern = _literal_pattern(token)
            for index, line in enumerate(lines, 1):
                if literal_hits >= _MAX_LITERAL_ANCHORS:
                    break
                if not _is_comment(line) and pattern.search(line):
                    anchors.append((index, index, f"literal:{token}"))
                    literal_hits += 1
    return tuple(anchors), entry_absent


@profiled_function_span("source_anchor_resolution")
def _anchor_ranges(source: str, runtime: object, ticket: str, *,
                   path: str = "", is_target: bool = True,
                   source_fit: SourceFit | None = None) -> tuple[_SourceAnchor, ...]:
    lines = (source_fit.blob(source).lines if source_fit is not None
             else source.splitlines(keepends=True))
    total = len(lines)
    names = _target_names(runtime, ticket)
    with_sites = site_facts_mode() == "on"
    entry = entry_symbol(runtime) if with_sites else ""
    key = (source, ticket, names, entry, is_target, with_sites)
    lexical = source_fit.lexical_anchors if source_fit is not None else {}
    if key not in lexical:
        lexical[key] = _lexical_source_anchors(
            source, lines, ticket, names, entry, is_target=is_target, with_sites=with_sites)
    lexical_anchors, entry_absent = lexical[key]
    anchors = list(lexical_anchors)
    if with_sites:
        # The closure planner owns complete statement/body spans through the
        # shared outline contract.  Source-window fitting only projects those
        # already-authorized units; it does not create a second parser/index.
        plan = closure_plan_for_runtime(runtime)
        for unit in units_for_path(plan, path):
            # A unit whose lines are all blank carries no code; anchoring on it
            # produced the live "blank line 22 of 599" window (J857).
            if not "".join(lines[max(0, unit.start_line - 1):unit.end_line]).strip():
                continue
            anchors.append((unit.start_line, unit.end_line, f"closure:{unit.role}"))
        if is_target and (entry_absent or _MODULE_HEAD_TRIGGER.search(ticket)):
            head_end = module_head_end(source, path)
            if head_end >= 1:
                anchors.append((1, head_end, "module-head"))
    if not anchors and not entry_absent:
        words = tuple(dict.fromkeys(
            word for word in _IDENTIFIER.findall(ticket)
            if word.casefold() not in {"the", "and", "for", "with", "must", "should", "return"}
        ))
        scored: list[tuple[int, int, str]] = []
        for index, line in enumerate(lines, 1):
            score = sum(bool(re.search(rf"\b{re.escape(word)}\b", line, re.IGNORECASE))
                        for word in words)
            if score:
                scored.append((score, index, line.strip()[:80]))
        if scored:
            score, index, label = max(scored, key=lambda row: (row[0], -row[1]))
            anchors.append((index, index, f"ticket:{label}"))
    anchors = [
        anchor for anchor in anchors
        if any(
            line.strip()
            for line in lines[max(0, anchor[0] - 1):min(total, anchor[1])]
        )
    ]
    if not anchors and total:
        first_nonblank = next(
            (index for index, line in enumerate(lines, 1) if line.strip()), None,
        )
        if first_nonblank is not None:
            anchors.append((first_nonblank, first_nonblank, "fallback:first-nonblank-line"))
    return tuple(anchors)


def _merge_ranges(
        anchors: Sequence[tuple[int, int, str]], total: int,
        context_lines: int = _DEFAULT_CONTEXT_LINES,
) -> list[dict[str, object]]:
    expanded = sorted((max(1, start - context_lines), min(total, end + context_lines), label)
                      for start, end, label in anchors)
    merged: list[dict[str, object]] = []
    for start, end, label in expanded:
        if merged and start <= int(merged[-1]["end_line"]) + 1:
            merged[-1]["end_line"] = max(int(merged[-1]["end_line"]), end)
            merged[-1]["anchors"].append(label)
            continue
        merged.append({"start_line": start, "end_line": end, "anchors": [label]})
    return merged


def _render_ranges(
        source_lines: Sequence[str], ranges: Sequence[Mapping[str, object]],
        *, path: str, revision: str, total_lines: int,
        page_max_lines: int = _MAX_PAGE_LINES,
        max_bytes: int | None = None,
) -> str:
    normalized: list[dict[str, object]] = []
    chunks: list[str] = []
    for row in ranges:
        start = int(row["start_line"])
        end = int(row["end_line"])
        text = "".join(source_lines[start - 1:end])
        normalized.append({
            "start_line": start,
            "end_line": end,
            "anchors": list(row.get("anchors", ())),
            "trailing_newline": text.endswith("\n"),
        })
        chunks.append(f"--- source lines {start}-{end} ---\n{text}"
                      + ("" if text.endswith("\n") else "\n"))
    covered_lines = sum(int(row["end_line"]) - int(row["start_line"]) + 1
                        for row in normalized)
    omitted_lines = covered_lines < total_lines
    continuation = {
        "status": "CONTINUATION_AVAILABLE" if omitted_lines else "COMPLETE",
        "omitted_lines": max(0, total_lines - covered_lines),
        "expansion_handle": (
            "expand:" + hashlib.sha256(json.dumps({
                "path": path, "revision": revision, "ranges": normalized,
            }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            if omitted_lines else None
        ),
    }
    metadata = {
        "schema": SCHEMA,
        "path": path,
        "revision": revision,
        "sha256": revision.removeprefix("sha256:"),
        "total_lines": total_lines,
        "ranges": normalized,
        "omitted_lines": omitted_lines,
        "continuation_receipt": continuation,
        "page": {
            "tool": "read",
            "path": path,
            "revision": revision,
            "max_lines": page_max_lines,
            "max_chars": _MAX_PAGE_CHARS,
            "full_revision_required": True,
        },
    }
    def envelope(fields: Mapping[str, object]) -> str:
        return (WINDOW_MARKER + "\n"
                + json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n" + WINDOW_CONTENT_MARKER + "\n"
                + "".join(chunks) + WINDOW_END_MARKER)

    full = envelope(metadata)
    if max_bytes is None or len(full.encode("utf-8")) <= max_bytes:
        return full
    # A tight request need not repeat the digest, path, and revision in its
    # page descriptor. parse_window restores those deterministic fields before
    # the existing exact-source and provider-edge validators inspect them.
    compact = {key: value for key, value in metadata.items()
               if key not in {"sha256", "page"}}
    compact["encoding"] = "compact-page/1"
    smaller = envelope(compact)
    return smaller if len(smaller.encode("utf-8")) < len(full.encode("utf-8")) else full


def project_source_window(content: object, *, owner: str = "UNKNOWN_OWNER") -> str | None:
    """Project a verified source window without exposing host bookkeeping.

    The returned body is byte-for-byte identical for every displayed source
    range.  Revision/hash/page data stays in the host manifest and is checked
    by :func:`verify_final_source_delivery`; the continuation handle remains a
    real read route, not display advice.
    """
    if not isinstance(content, str):
        return None
    metadata = parse_window(content)
    if metadata is None:
        return None
    path = str(metadata.get("path", "")).replace("\\", "/")
    if not path:
        return None
    continuation = metadata.get("continuation_receipt")
    continuation_map = dict(continuation) if isinstance(continuation, Mapping) else {
        "status": "UNKNOWN", "omitted_lines": None, "expansion_handle": None,
    }
    status = str(continuation_map.get("status", "UNKNOWN"))
    ranges = metadata.get("ranges")
    compact_ranges = [
        {
            key: row[key]
            for key in ("start_line", "end_line", "anchors", "trailing_newline")
            if key in row
        }
        for row in (ranges if isinstance(ranges, list) else ())
        if isinstance(row, Mapping)
    ]
    projection = {
        "schema": MODEL_WINDOW_SCHEMA,
        "path": path,
        "owner": str(owner or "UNKNOWN_OWNER"),
        "revision": metadata.get("revision"),
        "sha256": metadata.get("sha256"),
        "ranges": compact_ranges,
        "total_lines": metadata.get("total_lines"),
        "status": status,
        "continuation": continuation_map,
        "absence": "NONE",
    }
    segments = _window_segments(content, metadata)
    chunks = []
    for row, text in segments:
        start, end = int(row["start_line"]), int(row["end_line"])
        chunks.append(f"--- source lines {start}-{end} ---\n{text}"
                      + ("" if text.endswith("\n") else "\n"))
    # The public source header leads, as for every other source block: the
    # presentation contract, diet protection and refusal compaction classify
    # source messages by this prefix.  parse_model_source_window finds the
    # marker within the first three lines.
    header = f"[Current source: {path}]"
    return (header + "\n" + MODEL_WINDOW_MARKER + "\n"
            + json.dumps(projection, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n" + WINDOW_CONTENT_MARKER + "\n"
            + "".join(chunks) + WINDOW_END_MARKER)


def project_source_absence(*, path: str, owner: str, reason: str = "NOT_FOUND") -> str:
    """Render scoped absence without pretending a source body was delivered."""
    metadata = {
        "schema": MODEL_WINDOW_SCHEMA,
        "path": path.replace("\\", "/"),
        "owner": owner or "UNKNOWN_OWNER",
        "ranges": [],
        "total_lines": 0,
        "status": "ABSENT",
        "continuation": {"status": "UNAVAILABLE", "omitted_lines": None, "expansion_handle": None},
        "absence": reason,
    }
    return (MODEL_WINDOW_MARKER + "\n"
            + json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n" + WINDOW_END_MARKER)


def parse_model_source_window(content: object) -> dict[str, object] | None:
    if not isinstance(content, str):
        return None
    lines = content.splitlines(keepends=True)
    marker_index = next((index for index, line in enumerate(lines[:3])
                         if line.rstrip("\r\n") == MODEL_WINDOW_MARKER), None)
    if marker_index is None or marker_index + 1 >= len(lines):
        return None
    try:
        value = json.loads(lines[marker_index + 1])
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) and value.get("schema") == MODEL_WINDOW_SCHEMA else None


def _walk_window_body(
        lines: Sequence[str], start: int,
) -> tuple[list[tuple[dict[str, object], list[str]]], int] | None:
    """Frame a window body by the line counts its range headers declare.

    Each "--- source lines A-B ---" header owns exactly B-A+1 following lines,
    whatever those lines say, so file text that looks like a header or like
    the end marker stays inert.  Returns the segments and the index of the
    end marker, or None when the declared framing does not fit the body.
    """
    segments: list[tuple[dict[str, object], list[str]]] = []
    index = start
    while index < len(lines):
        text = lines[index].rstrip("\r\n")
        if text == WINDOW_END_MARKER:
            return segments, index
        match = _RANGE.match(text)
        if match is None:
            return None
        first, last = int(match.group(1)), int(match.group(2))
        count = last - first + 1
        if count < 1 or index + 1 + count > len(lines):
            return None
        segments.append(({"start_line": first, "end_line": last},
                         list(lines[index + 1:index + 1 + count])))
        index += 1 + count
    return None


def _scan_window_segments(
        lines: Sequence[str], start: int,
) -> list[tuple[dict[str, object], str]]:
    """Segments of a window body, or [] when the declared framing does not fit.

    There is deliberately no marker-search fallback: a body whose range
    headers do not account for every line up to the end marker is malformed
    (truncated, tampered with, or rendered from stale ranges), and every
    caller treats an empty segment list as an unverifiable window.  Scanning
    such a body for header or end-marker text would let file content shape
    the parse again, which is the failure this framing exists to prevent.
    """
    framed = _walk_window_body(lines, start)
    if framed is None:
        return []
    return [(row, "".join(body)) for row, body in framed[0]]


def _window_body_envelope_ok(lines: Sequence[str], start: int) -> bool:
    """The body parses by declared lengths and the end marker is the last line."""
    framed = _walk_window_body(lines, start)
    return (framed is not None and bool(framed[0])
            and framed[1] == len(lines) - 1)


def _model_window_segments(content: str, metadata: Mapping[str, object]) -> list[tuple[dict[str, object], str]]:
    lines = content.splitlines(keepends=True)
    try:
        start = next(index for index, line in enumerate(lines)
                     if line.rstrip("\r\n") == WINDOW_CONTENT_MARKER) + 1
    except StopIteration:
        return []
    segments = _scan_window_segments(lines, start)
    declared = metadata.get("ranges")
    if not isinstance(declared, list) or len(declared) != len(segments):
        return []
    return [({**dict(declared[index]), **row}, text)
            for index, (row, text) in enumerate(segments)
            if isinstance(declared[index], Mapping)]


def range_expansion_handle(path, revision, ranges) -> str:
    """Identify continuation by source coordinates, independent of selection hints."""
    coordinates = [[row["start_line"], row["end_line"]] for row in ranges]
    return "expand:" + _digest(json.dumps({
        "path": path.replace("\\", "/"), "revision": revision, "ranges": coordinates,
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def verify_model_source_window(
        content: object, *, path: str, source: str | None = None, owner: str | None = None,
) -> bool:
    """Verify compact projection structure and, when present, exact source bytes."""
    if not isinstance(content, str):
        return False
    metadata = parse_model_source_window(content)
    if metadata is None or str(metadata.get("path", "")).replace("\\", "/") != path.replace("\\", "/"):
        return False
    if owner is not None and metadata.get("owner") != owner:
        return False
    status = str(metadata.get("status", ""))
    ranges = metadata.get("ranges")
    total_lines = metadata.get("total_lines")
    continuation = metadata.get("continuation")
    if (not isinstance(metadata.get("owner"), str) or not metadata["owner"]
            or not isinstance(ranges, list) or type(total_lines) is not int
            or total_lines < 0 or not isinstance(continuation, Mapping)):
        return False
    if status == "PARTIAL_READ":
        partial = metadata.get("partial_read")
        if not isinstance(partial, Mapping) or ranges:
            return False
        start, end = partial.get("start_line"), partial.get("end_line")
        start_column, end_column = partial.get("start_column"), partial.get("end_column")
        length, expected_hash = partial.get("chars"), partial.get("content_sha256")
        if (type(start) is not int or type(end) is not int or not 1 <= start <= end <= total_lines
                or type(start_column) is not int or start_column < 0
                or (end_column is not None and (type(end_column) is not int or end_column < 0))
                or type(length) is not int or length < 1
                or not isinstance(expected_hash, str)
                or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None):
            return False
        marker = "\n" + WINDOW_CONTENT_MARKER + "\n"
        offset = content.find(marker)
        if offset < 0:
            return False
        offset += len(marker)
        actual = content[offset:offset + length]
        ending = "" if actual.endswith("\n") else "\n"
        if (hashlib.sha256(actual.encode()).hexdigest() != expected_hash
                or content[offset + length:] != ending + WINDOW_END_MARKER):
            return False
        if source is not None:
            if metadata.get("revision") != source_revision(source):
                return False
            lines = source.splitlines(keepends=True)[start - 1:end]
            if start == end:
                expected = lines[0][start_column:end_column]
            else:
                lines[0] = lines[0][start_column:]
                if end_column is not None:
                    lines[-1] = lines[-1][:end_column]
                expected = "".join(lines)
            if actual != expected:
                return False
        return True
    if status == "ABSENT":
        return not ranges and metadata.get("absence") not in (None, "", "NONE")
    if status not in {"COMPLETE", "CONTINUATION_AVAILABLE"} or not ranges:
        return False
    segments = _model_window_segments(content, metadata)
    if len(segments) != len(ranges):
        return False
    previous_end = 0
    covered_lines = 0
    source_lines = source.splitlines(keepends=True) if source is not None else None
    for row, actual in segments:
        start, end = row.get("start_line"), row.get("end_line")
        if (type(start) is not int or type(end) is not int or start < 1 or end < start
                or start <= previous_end or end > total_lines or not actual):
            return False
        trailing_newline = row.get("trailing_newline")
        if type(trailing_newline) is not bool:
            return False
        actual_source = actual
        if not trailing_newline and actual.endswith("\n"):
            # The range separator contributes a framing newline when the
            # selected source line itself has no terminal newline.
            actual_source = actual[:-1]
        elif trailing_newline and not actual.endswith("\n"):
            return False
        if source_lines is not None:
            if end > len(source_lines) or "".join(source_lines[start - 1:end]) != actual_source:
                return False
        covered_lines += end - start + 1
        previous_end = end
    if (covered_lines == total_lines) != (status == "COMPLETE"):
        return False
    handle = continuation.get("expansion_handle")
    if status == "CONTINUATION_AVAILABLE":
        if not isinstance(handle, str) or not handle.startswith("expand:"):
            return False
        if source is not None:
            expected = "expand:" + hashlib.sha256(json.dumps({
                "path": path.replace("\\", "/"), "revision": source_revision(source),
                "ranges": [dict(row) for row, _text in segments],
            }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            coordinate_handle = range_expansion_handle(path, source_revision(source), ranges)
            if handle not in (expected, coordinate_handle):
                return False
    return True


def _allocated_prefix_snapshot(
        layout: Mapping[str, object], prefix_start: int, state_index: int, suffix_start: int,
) -> dict[int, Mapping[str, object]]:
    from kernel_stateframe_framefit5 import FrameFit5Error

    facts = layout.get("current_user_facts")
    carriers = layout.get("carriers")
    if not isinstance(facts, list) or not isinstance(carriers, list):
        raise FrameFit5Error("frame-only source allocation has invalid current facts or carriers")
    expected: dict[int, Mapping[str, object]] = {}
    for fact in facts:
        if not isinstance(fact, Mapping):
            raise FrameFit5Error("frame-only source allocation contains an invalid fact")
        expected[fact.get("location")] = fact.get("message")
    for carrier in carriers:
        if not isinstance(carrier, Mapping):
            raise FrameFit5Error("frame-only source allocation contains an invalid carrier")
        if carrier.get("kind") == "prepared_source":
            expected[carrier.get("location")] = carrier.get("message")
    if (suffix_start < prefix_start
            or sorted(expected) != [index for index in range(prefix_start, suffix_start)
                                    if index != state_index]):
        raise FrameFit5Error("frame-only source allocation prefix locations are not contiguous")
    return expected


def _verify_allocated_carriers(
        messages: Sequence[Mapping[str, object]],
        carriers: Sequence[object],
) -> None:
    from kernel_stateframe_f4 import escape_state_marker_data
    from kernel_stateframe_framefit5 import FrameFit5Error

    for carrier in carriers:
        if not isinstance(carrier, Mapping):
            raise FrameFit5Error("frame-only source allocation contains an invalid carrier")
        location = carrier.get("location")
        message = carrier.get("message")
        expected = escape_state_marker_data(message) if isinstance(message, Mapping) else None
        if (type(location) is not int or not isinstance(message, Mapping)
                or location >= len(messages) or messages[location] != expected):
            raise FrameFit5Error("frame-only source carrier moved after allocation")
        matches = [
            index for index, candidate in enumerate(messages) if candidate == expected
        ]
        if matches != [location]:
            raise FrameFit5Error("frame-only allocated source carrier is duplicated")


def _validate_frame_request_allocation_placement(
        messages: Sequence[Mapping[str, object]],
        allocation: FrameRequestAllocation,
) -> None:
    from kernel_stateframe_envelope import STATE_HEADER
    from kernel_stateframe_f4 import escape_state_marker_data
    from kernel_stateframe_framefit5 import FrameFit5Error, _is_volatile_tail_message

    try:
        allocation.validate()
    except FrameRequestAllocationError as exc:
        raise FrameFit5Error("frame-only source allocation failed integrity validation") from exc
    layout = allocation.source_layout
    task = layout.get("task_message")
    suffix = layout.get("newest_user_suffix")
    suffix_start = layout.get("newest_user_suffix_start")
    exchange = layout.get("newest_tool_exchange")
    exchange_start = layout.get("newest_exchange_start")
    carriers = layout.get("carriers")
    if (not isinstance(task, Mapping) or not isinstance(suffix, list)
            or type(suffix_start) is not int or not isinstance(exchange, list)
            or type(exchange_start) is not int or not isinstance(carriers, list)):
        raise FrameFit5Error("frame-only source allocation has an invalid layout")

    first_non_system = next(
        (index for index, message in enumerate(messages)
         if message.get("role") != "system"),
        len(messages),
    )
    state_index = layout.get("state_index", first_non_system + 1)
    if (first_non_system >= len(messages)
            or messages[first_non_system] != escape_state_marker_data(task)
            or type(state_index) is not int
            or not first_non_system < state_index < min(len(messages), suffix_start)
            or not str(messages[state_index].get("content") or "").startswith(
                STATE_HEADER + "\n",
            )):
        raise FrameFit5Error("frame-only source allocation task or StateFrame moved")

    state_indexes = [
        index for index, message in enumerate(messages)
        if str(message.get("content") or "").startswith(STATE_HEADER + "\n")
    ]
    if state_indexes != [state_index]:
        raise FrameFit5Error("frame-only source allocation requires one StateFrame")
    prefix_start = first_non_system + 1
    expected_prefix = _allocated_prefix_snapshot(layout, prefix_start, state_index, suffix_start)
    for location, message in expected_prefix.items():
        if (type(location) is not int or not isinstance(message, Mapping)
                or location >= len(messages)
                or messages[location] != escape_state_marker_data(message)):
            raise FrameFit5Error("frame-only allocated fact/source carrier moved")

    suffix_end = suffix_start + len(suffix)
    if (suffix_end != exchange_start
            or messages[suffix_start:suffix_end]
            != [escape_state_marker_data(message) for message in suffix]):
        raise FrameFit5Error("frame-only newest-user suffix moved after allocation")
    exchange_end = exchange_start + len(exchange)
    wire_exchange = [escape_state_marker_data(message) for message in exchange]
    if messages[exchange_start:exchange_end] != wire_exchange:
        raise FrameFit5Error("frame-only newest tool exchange moved after allocation")
    action_messages = [
        message for message in messages
        if message.get("role") in {"assistant", "tool"}
    ]
    if action_messages != wire_exchange:
        raise FrameFit5Error("frame-only source allocation changed the newest action exchange")
    _verify_allocated_carriers(messages, carriers)
    if (exchange_end != len(messages) - 1
            or not _is_volatile_tail_message(messages[-1])):
        raise FrameFit5Error("frame-only source allocation lost its final volatile tail")


@profiled_function_span("source_window_projection")
def project_model_source_messages(
        messages: list[dict[str, object]], plan: Mapping[str, object] | None = None,
        *, allocation_plan: dict[str, object] | None = None,
        materialize_framefit5_closure_units: bool = False,
        sources: Mapping[str, str] | None = None,
        frame_request_allocation: FrameRequestAllocation | None = None,
        preserve_source_messages: Sequence[Mapping[str, object]] = (),
) -> int:
    """Apply the compact projection at the final provider-facing boundary."""
    if frame_request_allocation is not None:
        _append_framefit5_closure_source_messages(
            messages, plan, sources, frame_request_allocation=frame_request_allocation,
        )
        return 0
    if allocation_plan is None:
        from kernel_owner_first import allocation_enabled, build_priority_plan
        if allocation_enabled():
            from types import SimpleNamespace
            allocation_plan = build_priority_plan(
                {"messages": messages, "tools": []},
                SimpleNamespace(_request_source_closure=plan),
            )
    owners: dict[str, str] = {}
    if isinstance(plan, Mapping):
        for unit in plan.get("units", ()):
            if not isinstance(unit, Mapping):
                continue
            unit_path = str(unit.get("path", "")).replace("\\", "/")
            owner = unit.get("owner", unit.get("symbol_owner", unit.get("enclosing", unit.get("symbol", ""))))
            if unit_path and str(owner or "").strip():
                owners.setdefault(unit_path, str(owner))
    changed = 0
    for message in messages:
        if message in preserve_source_messages:
            continue
        content = message.get("content") if isinstance(message, Mapping) else None
        metadata = parse_window(content)
        if metadata is None or not isinstance(content, str):
            continue
        if (evictfix_enabled()
                and not _standalone_raw_window_envelope(content, metadata)):
            continue
        path = str(metadata.get("path", "")).replace("\\", "/")
        projected = project_source_window(content, owner=owners.get(path, "UNKNOWN_OWNER"))
        if projected is not None and projected != content:
            message["content"] = projected
            changed += 1
    if materialize_framefit5_closure_units:
        changed += _append_framefit5_closure_source_messages(messages, plan, sources)
        changed += _order_framefit5_source_messages(
            messages, plan, preserve_source_messages=preserve_source_messages,
        )
    if evictfix_enabled():
        changed += _coalesce_generated_source_windows(
            messages, plan, sources, preserve_source_messages=preserve_source_messages,
        )
    if allocation_plan is not None:
        from kernel_owner_first import allocation_enabled, finalize_range_plan
        if allocation_enabled():
            finalize_range_plan(allocation_plan, messages)
    return changed


def _standalone_raw_window_envelope(
        content: str, metadata: Mapping[str, object],
) -> bool:
    """Do not project away text outside a raw source window's owned envelope."""
    path = metadata.get("path")
    if not isinstance(path, str) or not path:
        return False
    lines = content.splitlines()
    marker_index = 0 if lines and lines[0] == WINDOW_MARKER else 1
    if marker_index == 1 and (not lines or lines[0] not in {
            f"[{label} source: {path}]" for label in ("Current", "Working")
    }):
        return False
    return (
        len(lines) >= marker_index + 5
        and lines[marker_index] == WINDOW_MARKER
        and lines[marker_index + 2] == WINDOW_CONTENT_MARKER
        and _RANGE.fullmatch(lines[marker_index + 3]) is not None
        and _window_body_envelope_ok(lines, marker_index + 3)
        and content.endswith(WINDOW_END_MARKER)
    )


def _standalone_window_envelope(content: str, path: str, marker: str,
                                *, labels: tuple[str, ...]) -> bool:
    lines = content.splitlines()
    return (
        len(lines) >= 5
        and lines[0] in {f"[{label} source: {path}]" for label in labels}
        and lines[1] == marker
        and lines[3] == WINDOW_CONTENT_MARKER
        and _RANGE.fullmatch(lines[4]) is not None
        and _window_body_envelope_ok(lines, 4)
        and content.endswith(WINDOW_END_MARKER)
    )


def _generated_window_ranges(
        content: str, *, path: str, revision: str, source: str,
) -> tuple[list[dict[str, object]], str] | None:
    """Accept only current, byte-verified standalone source carriers."""
    model = parse_model_source_window(content)
    if isinstance(model, Mapping):
        if (not _standalone_window_envelope(
                    content, path, MODEL_WINDOW_MARKER, labels=("Current",))
                or model.get("path") != path or model.get("revision") != revision
                or not verify_model_source_window(content, path=path, source=source)):
            return None
        rows = model.get("ranges")
        owner = str(model.get("owner") or "UNKNOWN_OWNER")
    else:
        raw = parse_window(content)
        if isinstance(raw, Mapping):
            if (not _standalone_window_envelope(
                        content, path, WINDOW_MARKER, labels=("Current", "Working"))
                    or raw.get("path") != path or raw.get("revision") != revision
                    or not verify_window(content, path=path, source=source)):
                return None
            rows = raw.get("ranges")
            owner = "UNKNOWN_OWNER"
        else:
            # F4 emits metadata blocks and plain Coverage trailers. Both must
            # match the pinned source bytes before a whole message is replaced.
            header, separator, remainder = content.partition("\n")
            if not separator:
                return None
            if (header not in {f"[{label} source: {path}]" for label in
                               ("Current", "Working", "Observed", "Retained")}):
                return None
            lines = source.splitlines(keepends=True)
            if remainder.startswith("[Source metadata]\n"):
                encoded, separator, remainder = remainder[len("[Source metadata]\n"):].partition("\n")
                if not separator:
                    return None
                try:
                    metadata = json.loads(encoded)
                except (TypeError, ValueError):
                    return None
                if (not isinstance(metadata, Mapping)
                        or metadata.get("path") != path
                        or metadata.get("revision") != revision):
                    return None
                start = metadata.get("start_line")
                end = metadata.get("selected_end_line", metadata.get("end_line"))
                prefix = f"[Source content: {path}]\n"
                suffix = f"\n[End source content: {path}]"
                if not remainder.startswith(prefix) or not remainder.endswith(suffix):
                    return None
                body = remainder[len(prefix):-len(suffix)]
                expected = "".join(lines[start - 1:end]) if (
                    type(start) is int and type(end) is int and 1 <= start <= end <= len(lines)
                ) else None
                trailing = body[len(expected):] if expected is not None and body.startswith(expected) else None
                coverage = (rf"\nCoverage: lines {start}-{end}, columns 0-0; "
                            r"current bytes are delivered for this range\.")
                if trailing is None or not (
                        trailing in {"", "\n"}
                        or re.fullmatch(coverage + r"\n?", trailing)):
                    return None
            else:
                trailer = re.search(
                    r"\nCoverage: lines (\d+)-(\d+), columns 0-0; "
                    r"current bytes are delivered for this range\.\Z", remainder,
                )
                if trailer is None:
                    return None
                start, end = int(trailer.group(1)), int(trailer.group(2))
                if not 1 <= start <= end <= len(lines):
                    return None
                expected = "".join(lines[start - 1:end])
                if remainder[:trailer.start()] not in {expected, expected + "\n"}:
                    return None
            rows = [{"start_line": start, "end_line": end, "anchors": ["observed"]}]
            owner = "UNKNOWN_OWNER"
    if not isinstance(rows, list) or not rows:
        return None
    ranges = [dict(row) for row in rows if isinstance(row, Mapping)]
    if (len(ranges) != len(rows)
            or any(type(row.get("start_line")) is not int
                   or type(row.get("end_line")) is not int for row in ranges)):
        return None
    if model is not None or raw is not None:
        body_lines = content.splitlines()
        body_start = next((index + 1 for index, line in enumerate(body_lines)
                           if line == WINDOW_CONTENT_MARKER), None)
        framed = (_walk_window_body(body_lines, body_start)
                  if body_start is not None else None)
        # Headers are counted by declared lengths, never by scanning file text.
        rendered = framed[0] if framed is not None else []
        if (len(rendered) != len(ranges)
                or any((row["start_line"], row["end_line"]) !=
                       (seg["start_line"], seg["end_line"])
                       for row, (seg, _body) in zip(ranges, rendered))):
            return None
    return ranges, owner


def complete_model_source(content: str, *, path: str, revision: str) -> str | None:
    """Recover exact whole-file bytes only from a current, complete host carrier."""
    meta = parse_model_source_window(content)
    if (meta is None or meta.get("status") != "COMPLETE" or meta.get("path") != path
            or meta.get("revision") != revision or meta.get("sha256") != revision.removeprefix("sha256:")
            or not isinstance(meta.get("ranges"), list)
            or any(not isinstance(row, dict) or "start_column" in row or "end_column" in row
                   for row in meta["ranges"])):
        return None
    segments = _model_window_segments(content, meta)
    source = "".join(text.removesuffix("\n") if row.get("trailing_newline") is False else text
                     for row, text in segments)
    if (source_revision(source) != revision or
            _generated_window_ranges(content, path=path, revision=revision, source=source) is None):
        return None
    return source


def _coalesce_generated_source_windows(
        messages: list[dict[str, object]], plan: Mapping[str, object] | None,
        sources: Mapping[str, str] | None, *,
        preserve_source_messages: Sequence[Mapping[str, object]] = (),
) -> int:
    """Carry each path/revision's union once without changing protected input."""
    if not isinstance(plan, Mapping):
        return 0
    revisions = plan.get("revisions")
    if not isinstance(revisions, Mapping):
        return 0
    # Deferred closures can carry independently retained read pages. Their
    # visibility receipts bind exact ranges, so a larger union is not the same
    # delivery identity. Keep those carriers until capacity explicitly spends
    # them; ordinary closure windows remain eligible for coalescing.
    deferred_paths = set(_normalized_deferred_paths(plan.get("deferred_paths", ())))
    source_map = dict(plan.get("source_contents", {})) if isinstance(
        plan.get("source_contents"), Mapping) else {}
    if isinstance(sources, Mapping):
        source_map.update(sources)
    groups: dict[tuple[str, str], list[tuple[int, list[dict[str, object]], str]]] = {}
    for index, message in enumerate(messages):
        if message.get("role") != "user" or message in preserve_source_messages:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        for path, revision in revisions.items():
            if path in deferred_paths:
                continue
            source = source_map.get(path)
            if (not isinstance(path, str) or not isinstance(revision, str)
                    or not isinstance(source, str)
                    or source_revision(source) != revision):
                continue
            candidate = _generated_window_ranges(
                content, path=path, revision=revision, source=source,
            )
            if candidate is not None:
                ranges, owner = candidate
                groups.setdefault((path, revision), []).append((index, ranges, owner))
                break
    replacements: dict[int, str] = {}
    removals: set[int] = set()
    for (path, revision), group in groups.items():
        if len(group) < 2:
            continue
        source = source_map[path]
        source_lines = source.splitlines(keepends=True)
        merged = _merge_closure_source_ranges([
            row for _index, ranges, _owner in group for row in ranges
        ])
        owners = {owner for _index, _ranges, owner in group}
        owner = next(iter(owners)) if len(owners) == 1 else "MULTIPLE_OWNERS"
        projected = project_source_window(_render_ranges(
            source_lines, merged, path=path, revision=revision,
            total_lines=len(source_lines),
        ), owner=owner)
        if projected is None or not verify_model_source_window(
                projected, path=path, source=source):
            continue
        original_bytes = sum(len(str(messages[index]["content"]).encode("utf-8"))
                             for index, _ranges, _owner in group)
        # F4's metadata blocks are cheaper as one exact line span than as a
        # model-window JSON envelope. The final source verifier already proves
        # this canonical Coverage trailer against the same pinned revision.
        if len(projected.encode("utf-8")) >= original_bytes and len(merged) == 1:
            start, end = int(merged[0]["start_line"]), int(merged[0]["end_line"])
            body = "".join(source_lines[start - 1:end])
            projected = (f"[Current source: {path}]\n{body}\n"
                         f"Coverage: lines {start}-{end}, columns 0-0; "
                         "current bytes are delivered for this range.")
        if len(projected.encode("utf-8")) >= original_bytes:
            continue
        if _generated_window_ranges(projected, path=path, revision=revision,
                                    source=source) is None:
            continue
        first = group[0][0]
        replacements[first] = projected
        removals.update(index for index, _ranges, _owner in group[1:])
    for index, projected in replacements.items():
        messages[index]["content"] = projected
    for index in sorted(removals, reverse=True):
        del messages[index]
    return len(replacements) + len(removals)


def _order_framefit5_source_messages(
        messages: list[dict[str, object]], plan: Mapping[str, object] | None,
        *, preserve_source_messages: Sequence[Mapping[str, object]] = (),
) -> int:
    """Order prepared carriers by closure relevance, then exact source identity.

    Reconstructed and surviving windows have equal authority; insertion history
    cannot choose their order. Only source slots before the newest exchange move.
    """
    if not isinstance(plan, Mapping) or not _is_framefit5_closure_projection_input(messages):
        return 0
    ranks = {path: index for index, path in enumerate(dict.fromkeys(plan.get("paths", ())))}
    slots = []
    candidates = []
    for index, message in enumerate(messages):
        if message.get("role") in {"assistant", "tool"}:
            break
        if message.get("role") != "user" or message in preserve_source_messages:
            continue
        metadata = parse_model_source_window(message.get("content"))
        if metadata is None:
            continue
        path, revision = str(metadata.get("path", "")), str(metadata.get("revision", ""))
        slots.append(index)
        candidates.append((
            (ranks.get(path, len(ranks)), path, revision,
             json.dumps(message, ensure_ascii=False, sort_keys=True)),
            message,
        ))
    ordered = [message for _key, message in sorted(candidates, key=lambda row: row[0])]
    changed = sum(messages[index] != message for index, message in zip(slots, ordered))
    for index, message in zip(slots, ordered):
        messages[index] = message
    return changed


def _verified_source_message_ranges(
        content: str, *, path: str, source: str, revision: str,
) -> tuple[tuple[int, int], ...]:
    model_metadata = parse_model_source_window(content)
    if isinstance(model_metadata, Mapping):
        model_path = str(model_metadata.get("path", "")).replace("\\", "/")
        if (model_path != path
                or str(model_metadata.get("revision", "")) != revision
                or not verify_model_source_window(content, path=path, source=source)):
            return ()
        raw_ranges = model_metadata.get("ranges")
        return tuple(
            (int(row["start_line"]), int(row["end_line"]))
            for row in raw_ranges if isinstance(row, Mapping)
            and type(row.get("start_line")) is int
            and type(row.get("end_line")) is int
        ) if isinstance(raw_ranges, list) else ()

    metadata = parse_window(content)
    if not isinstance(metadata, Mapping):
        return ()
    if (str(metadata.get("path", "")).replace("\\", "/") != path
            or str(metadata.get("revision", "")) != revision):
        return ()
    framed = content
    content_lines = content.splitlines()
    if not content_lines or not content_lines[0].startswith(
            (f"[Current source: {path}]", f"[Working source: {path}]")):
        framed = f"[Current source: {path}]\n{content}"
    if not verify_window(framed, path=path, source=source):
        return ()
    raw_ranges = metadata.get("ranges")
    return tuple(
        (int(row["start_line"]), int(row["end_line"]))
        for row in raw_ranges if isinstance(row, Mapping)
        and type(row.get("start_line")) is int
        and type(row.get("end_line")) is int
    ) if isinstance(raw_ranges, list) else ()


def _range_is_covered(
        delivered: Sequence[tuple[int, int]], start: int, end: int,
) -> bool:
    next_line = start
    for first, last in sorted(delivered):
        if last < next_line:
            continue
        if first > next_line:
            return False
        next_line = max(next_line, last + 1)
        if next_line > end:
            return True
    return False


def _merge_closure_source_ranges(
        ranges: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Merge touching planned spans so each generated source window is valid."""
    merged: list[dict[str, object]] = []
    for row in sorted(
            ranges,
            key=lambda item: (int(item["start_line"]), int(item["end_line"])),
    ):
        start, end = int(row["start_line"]), int(row["end_line"])
        anchors = [str(anchor) for anchor in row.get("anchors", ()) if str(anchor)]
        if merged and start <= int(merged[-1]["end_line"]) + 1:
            merged[-1]["end_line"] = max(int(merged[-1]["end_line"]), end)
            merged[-1]["anchors"] = sorted(set(
                [*merged[-1]["anchors"], *anchors]
            ))
            continue
        merged.append({
            "start_line": start,
            "end_line": end,
            "anchors": sorted(set(anchors)),
        })
    return merged


def _append_framefit5_closure_source_messages(
        messages: list[dict[str, object]], plan: Mapping[str, object] | None,
        sources: Mapping[str, str] | None, *,
        frame_request_allocation: FrameRequestAllocation | None = None,
) -> int:
    """Render retained closure units in the exact format final-wire proof accepts."""
    if frame_request_allocation is not None:
        _validate_frame_request_allocation_placement(messages, frame_request_allocation)
        return 0
    if not isinstance(plan, Mapping) or not isinstance(sources, Mapping):
        return 0
    if not _is_framefit5_closure_projection_input(messages):
        return 0
    raw_units = plan.get("units", ())
    if not isinstance(raw_units, Sequence) or isinstance(raw_units, (str, bytes, bytearray)):
        return 0
    revisions = plan.get("revisions")
    revisions = revisions if isinstance(revisions, Mapping) else {}
    bounded = plan.get("bounded_delivery")
    if not isinstance(bounded, Mapping):
        return 0
    raw_retained = bounded.get("retained_handles")
    raw_omitted = bounded.get("omitted_handles", ())
    if (
        not isinstance(raw_retained, Sequence)
        or isinstance(raw_retained, (str, bytes, bytearray))
        or any(not isinstance(handle, str) or not handle.strip() for handle in raw_retained)
        or not isinstance(raw_omitted, Sequence)
        or isinstance(raw_omitted, (str, bytes, bytearray))
        or any(not isinstance(handle, str) or not handle.strip() for handle in raw_omitted)
    ):
        return 0
    retained_handles = {handle.strip() for handle in raw_retained}
    omitted_handles = {handle.strip() for handle in raw_omitted}
    deferred = set(_normalized_deferred_paths(
        plan.get("deferred_paths", ())
        if isinstance(plan.get("deferred_paths", ()), Sequence)
        and not isinstance(plan.get("deferred_paths", ()), (str, bytes, bytearray))
        else ()
    ))
    from kernel_public_localization import public_path

    planned: dict[str, dict[str, object]] = {}
    source_lines_by_path: dict[str, list[str]] = {}
    for unit in raw_units:
        if not isinstance(unit, Mapping):
            continue
        handle = str(unit.get("unit_handle") or unit.get("unit_id") or unit.get("handle") or "").strip()
        if ((retained_handles is not None and handle not in retained_handles)
                or (handle and handle in omitted_handles)):
            continue
        path = str(unit.get("path", "")).replace("\\", "/").strip()
        if not path or path in deferred or public_path(path) != path:
            continue
        source = sources.get(path)
        revision = str(revisions.get(path, "") or "").strip()
        unit_revision = str(unit.get("revision", "") or "").strip()
        if (not isinstance(source, str) or not revision
                or source_revision(source) != revision
                or (unit_revision and unit_revision != revision)):
            continue
        start, end = unit.get("start_line"), unit.get("end_line")
        source_lines = source_lines_by_path.get(path)
        if source_lines is None:
            source_lines = source.splitlines(keepends=True)
            source_lines_by_path[path] = source_lines
        if (type(start) is not int or type(end) is not int
                or start < 1 or end < start or end > len(source_lines)):
            continue
        row = planned.setdefault(path, {
            "source": source,
            "revision": revision,
            "units": [],
            "owner": str(unit.get(
                "owner", unit.get("symbol_owner", unit.get("enclosing", unit.get("symbol", "UNKNOWN_OWNER")))
            ) or "UNKNOWN_OWNER"),
        })
        ranges = row["units"]
        if isinstance(ranges, list):
            ranges.append((start, end, str(unit.get("role") or "request_source_closure")))
    if not planned:
        return 0

    delivered: dict[str, list[tuple[int, int]]] = {path: [] for path in planned}
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str):
            continue
        from kernel_source_presentation import strip_callsite_census
        content = strip_callsite_census(content)
        for path, row in planned.items():
            source = row.get("source")
            revision = row.get("revision")
            if isinstance(source, str) and isinstance(revision, str):
                delivered[path].extend(_verified_source_message_ranges(
                    content, path=path, source=source, revision=revision,
                ))

    additions: list[dict[str, object]] = []
    for path, row in planned.items():
        source = row.get("source")
        revision = row.get("revision")
        units = row.get("units")
        if (not isinstance(source, str) or not isinstance(revision, str)
                or not isinstance(units, list)):
            continue
        pending: dict[tuple[int, int], dict[str, object]] = {}
        for start, end, role in units:
            if _range_is_covered(delivered[path], start, end):
                continue
            pending.setdefault((start, end), {
                "start_line": start,
                "end_line": end,
                "anchors": [role],
            })
        if not pending:
            continue
        source_lines = source_lines_by_path[path]
        window = _render_ranges(
            source_lines,
            _merge_closure_source_ranges([pending[key] for key in sorted(pending)]),
            path=path,
            revision=revision,
            total_lines=len(source_lines),
        )
        projected = project_source_window(
            window, owner=str(row.get("owner") or "UNKNOWN_OWNER"),
        )
        if projected is not None:
            additions.append({"role": "user", "content": projected})
    if not additions:
        return 0

    state_index = next((index for index, message in enumerate(messages)
                        if str(message.get("content") or "").startswith("[StateFrame]\n")), None)
    if state_index is None:
        return 0
    insert_at = state_index + 1
    messages[insert_at:insert_at] = additions
    return len(additions)


def _is_framefit5_closure_projection_input(
        messages: Sequence[Mapping[str, object]],
) -> bool:
    """Accept final products or the typed pre-final frame used before wire assembly."""
    from kernel_stateframe_f4 import HANDOFF_HEADER, STATE_HEADER
    from kernel_stateframe_framefit5 import (
        PRODUCT_MODE,
        FrameFit5Error,
        _is_volatile_tail_message,
        _state_payload,
        has_framefit5_state,
        is_frame_only,
    )

    if is_frame_only(messages):
        return True
    if (not has_framefit5_state(messages)
            or any(message.get("role") not in {"system", "user"} for message in messages)
            or any(_is_volatile_tail_message(message) for message in messages)
            or any(str(message.get("content") or "").startswith(HANDOFF_HEADER)
                   for message in messages)):
        return False
    system_count = next(
        (index for index, message in enumerate(messages)
         if message.get("role") != "system"),
        len(messages),
    )
    if (system_count < 1
            or any(message.get("role") == "system" for message in messages[system_count:])
            or len(messages) < system_count + 2):
        return False
    task = messages[system_count]
    state_message = messages[system_count + 1]
    if (task.get("role") != "user"
            or not str(task.get("content") or "").startswith("Task:")
            or state_message.get("role") != "user"
            or not str(state_message.get("content") or "").startswith(STATE_HEADER + "\n")):
        return False
    state_blocks = [
        message for message in messages
        if str(message.get("content") or "").startswith(STATE_HEADER + "\n")
    ]
    if len(state_blocks) != 1:
        return False
    try:
        _payload, state = _state_payload(state_message)
    except (FrameFit5Error, TypeError, ValueError):
        return False
    framefit5 = state.get("framefit5")
    return isinstance(framefit5, Mapping) and framefit5.get("mode") == PRODUCT_MODE


def _fit_ranges(
        source_lines: Sequence[str], anchors: Sequence[tuple[int, int, str]],
        *, path: str, revision: str, total_lines: int, max_chars: int,
        required: Sequence[tuple[int, int, str]] = (),
        optional_order: Sequence[Sequence[tuple[int, int, str]]] = (),
        context_lines: int | None = None,
) -> str:
    # The caller's value is a serialized UTF-8 byte ceiling despite the legacy
    # parameter name.  Do not silently raise it: a tiny remaining budget must
    # produce a bounded continuation receipt, not an oversized request.
    max_chars = max(1, int(max_chars))
    context_limit = (_DEFAULT_CONTEXT_LINES if context_lines is None
                     else max(0, int(context_lines)))
    initial = _merge_ranges(anchors, total_lines, context_lines=context_limit)
    rendered = _render_ranges(source_lines, initial, path=path, revision=revision,
                              total_lines=total_lines, max_bytes=max_chars)
    if len(rendered.encode("utf-8")) <= max_chars:
        return rendered
    # Reduce context first, then retain each anchor line.  The target symbol
    # is never lost merely because the request is at the S3 ceiling.
    def anchor_rank(label: str) -> tuple[int, str]:
        # Complete closure/body/type units outrank lexical and ticket-word
        # hints.  Stable lexical ordering keeps identical inputs deterministic.
        if label.startswith(("closure:", "symbol:")):
            return (0, label)
        if label.startswith("text:"):
            return (1, label)
        if label.startswith("literal:"):
            return (2, label)
        if label == "module-head":
            return (3, label)
        return (4, label)

    anchors = list(anchors)
    anchors.sort(key=lambda item: (anchor_rank(item[2]), item[0], item[1]))
    context = context_limit
    while context >= 0:
        candidate = _merge_ranges(anchors, total_lines, context_lines=context)
        rendered = _render_ranges(source_lines, candidate, path=path, revision=revision,
                                  total_lines=total_lines, max_bytes=max_chars)
        if len(rendered.encode("utf-8")) <= max_chars:
            return rendered
        context -= 1
    # Optional host anchors (module head, then literal sites) are shed before
    # the target's own anchor ever loses context (``optional_order`` holds the
    # successively smaller anchor sets; ``required`` is the target-only set).
    for kept in optional_order:
        context = context_limit
        while kept and context >= 0:
            candidate = _merge_ranges(kept, total_lines, context_lines=context)
            rendered = _render_ranges(source_lines, candidate, path=path, revision=revision,
                                      total_lines=total_lines, max_bytes=max_chars)
            if len(rendered.encode("utf-8")) <= max_chars:
                return rendered
            context -= 1
    if required:
        anchors = list(required)
    # A very large target body can still exceed the ceiling.  Allocate a
    # deterministic line budget around its first anchor and let the model page
    # the rest.  This branch keeps the source identity, never invents bytes.
    first = anchors[0] if anchors else (1, 1, "fallback:first-line")
    center = max(1, min(total_lines, (first[0] + first[1]) // 2))
    lines_budget = max(1, min(_MAX_PAGE_LINES, max_chars // 80))
    # The window metadata is not free: shrink the page until the serialized
    # window fits instead of jumping straight to a single line.
    while lines_budget >= 2:
        start = max(1, center - lines_budget // 2)
        end = min(total_lines, start + lines_budget - 1)
        start = max(1, end - lines_budget + 1)
        candidate = [{"start_line": start, "end_line": end, "anchors": [first[2]]}]
        rendered = _render_ranges(source_lines, candidate, path=path, revision=revision,
                                  total_lines=total_lines, max_bytes=max_chars)
        if len(rendered.encode("utf-8")) <= max_chars:
            return rendered
        lines_budget = lines_budget * 2 // 3
    # Metadata is small, but preserve a final exact line rather than return a
    # malformed source block if an unusually long single line dominates.  Never
    # spend that line on whitespace when the file has code nearby.
    center = _nearest_code_line(source_lines, center)
    candidate = [{"start_line": center, "end_line": center, "anchors": [first[2]]}]
    # Keep the actual source line number in the final fallback; this branch is
    # only for a single pathological line longer than the request allowance.
    rendered = _render_ranges(source_lines, candidate, path=path, revision=revision,
                              total_lines=total_lines, max_bytes=max_chars)
    return rendered


def _nearest_code_line(source_lines: Sequence[str], center: int) -> int:
    """Return the non-blank line closest to ``center`` (ties go earlier)."""
    total = len(source_lines)
    for distance in range(total):
        for candidate in (center - distance, center + distance):
            if 1 <= candidate <= total and source_lines[candidate - 1].strip():
                return candidate
    return center


def parse_window(content: object) -> dict[str, object] | None:
    if not isinstance(content, str):
        return None
    lines = content.splitlines(keepends=True)
    if len(lines) < 4:
        return None
    # Accept the current framing (marker, metadata) and the legacy framing
    # (preamble, marker, metadata).  Final-delivery accounting must parse the
    # payload that was actually emitted, not silently downgrade valid spans.
    marker_index = next(
        (index for index, line in enumerate(lines[:3]) if line.rstrip("\r\n") == WINDOW_MARKER),
        None,
    )
    if marker_index is None or marker_index + 1 >= len(lines):
        return None
    try:
        value = json.loads(lines[marker_index + 1])
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        return None
    if value.get("encoding") == "compact-page/1":
        revision = value.get("revision")
        path = value.get("path")
        if (not isinstance(revision, str)
                or re.fullmatch(r"sha256:[0-9a-f]{64}", revision) is None
                or not isinstance(path, str) or not path):
            return None
        value = dict(value)
        value["sha256"] = revision.removeprefix("sha256:")
        value["page"] = {
            "tool": "read", "path": path, "revision": revision,
            "max_lines": _MAX_PAGE_LINES, "max_chars": _MAX_PAGE_CHARS,
            "full_revision_required": True,
        }
    return value


def is_source_window(content: object) -> bool:
    return parse_window(content) is not None


def _window_segments(content: str, metadata: Mapping[str, object]) -> list[tuple[dict[str, object], str]]:
    lines = content.splitlines(keepends=True)
    try:
        start = next(index for index, line in enumerate(lines) if line.rstrip("\r\n") == WINDOW_CONTENT_MARKER) + 1
    except StopIteration:
        return []
    segments = _scan_window_segments(lines, start)
    metadata_ranges = metadata.get("ranges")
    if not isinstance(metadata_ranges, list):
        return []
    for index, (row, text) in enumerate(segments):
        if index >= len(metadata_ranges) or not isinstance(metadata_ranges[index], Mapping):
            continue
        merged = {**dict(metadata_ranges[index]), **row}
        segments[index] = (merged, text)
    return segments


def verify_window(content: object, *, path: str, source: str) -> bool:
    """Verify exact current bytes, ranges, and the revision-bound page contract."""
    if not isinstance(content, str):
        return False
    header = content.splitlines()[0] if content.splitlines() else ""
    header_match = _HEADER.match(header)
    metadata = parse_window(content)
    if header_match is None or metadata is None:
        return False
    if header_match.group(1).replace("\\", "/") != path.replace("\\", "/"):
        return False
    revision = source_revision(source)
    if (metadata.get("path") != path.replace("\\", "/")
            or metadata.get("revision") != revision
            or metadata.get("sha256") != _digest(source)
            or metadata.get("total_lines") != _line_count(source)
            or type(metadata.get("omitted_lines")) is not bool):
        return False
    page = metadata.get("page")
    if (not isinstance(page, Mapping) or page.get("tool") != "read"
            or page.get("path") != metadata.get("path")
            or page.get("revision") != revision
            or page.get("full_revision_required") is not True
            or _page_limit(page.get("max_lines"), _MAX_PAGE_LINES) is False
            or _page_limit(page.get("max_chars"), _MAX_PAGE_CHARS) is False):
        return False
    source_lines = source.splitlines(keepends=True)
    previous_end = 0
    segments = _window_segments(content, metadata)
    declared = metadata.get("ranges")
    if not isinstance(declared, list) or len(segments) != len(declared) or not segments:
        return False
    covered_lines = 0
    for row, actual in segments:
        start = row.get("start_line")
        end = row.get("end_line")
        if (type(start) is not int or type(end) is not int or start < 1 or end < start
                or end > len(source_lines) or start <= previous_end):
            return False
        expected = "".join(source_lines[start - 1:end])
        if not bool(row.get("trailing_newline", expected.endswith("\n"))) and actual.endswith("\n"):
            actual = actual[:-1]
        if actual != expected:
            return False
        covered_lines += end - start + 1
        previous_end = end
    return metadata.get("omitted_lines") is (covered_lines < len(source_lines))


def verify_current_source_message(content: object, *, path: str, source: str) -> bool:
    """Prove a current source block, including one folded into tool output."""
    if not isinstance(content, str) or not path or not source:
        return False
    normalized_path = path.replace("\\", "/")
    if (verify_window(content, path=normalized_path, source=source)
            or verify_model_source_window(content, path=normalized_path, source=source)):
        return True
    header = re.compile(
        rf"(?m)^\[(?:Current|Working) source: {re.escape(normalized_path)}\]$",
    )
    for match in reversed(tuple(header.finditer(content))):
        block = content[match.start():]
        if (verify_window(block, path=normalized_path, source=source)
                or verify_model_source_window(block, path=normalized_path, source=source)):
            return True
        if source in content[match.end():]:
            return True
    return False


def _page_limit(value: object, maximum: int) -> bool:
    try:
        return 0 < int(value) <= maximum
    except (TypeError, ValueError, OverflowError):
        return False


def verify_window_projection(content: object, *, path: str) -> bool:
    """Validate a serialized window when only its visible projection is available.

    The loopback provider reconstructs a disposable workspace from the bytes it
    received.  That workspace contains the window envelope, not the original
    full file, so full-source digest validation is impossible there.  The live
    preflight still uses :func:`verify_window`; this fallback checks only the
    self-describing envelope and exact excerpt structure at the provider edge.
    """
    if not isinstance(content, str):
        return False
    lines = content.splitlines(keepends=True)
    header_match = _HEADER.match(lines[0] if lines else "")
    metadata = parse_window(content)
    if header_match is None or metadata is None:
        return False
    if header_match.group(1).replace("\\", "/") != path.replace("\\", "/"):
        return False
    if (metadata.get("path") != path.replace("\\", "/")
            or not isinstance(metadata.get("revision"), str)
            or not str(metadata["revision"]).startswith("sha256:")
            or not isinstance(metadata.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", str(metadata["sha256"]))
            or type(metadata.get("total_lines")) is not int
            or metadata["total_lines"] < 1
            or type(metadata.get("omitted_lines")) is not bool):
        return False
    page = metadata.get("page")
    if (not isinstance(page, Mapping) or page.get("tool") != "read"
            or page.get("path") != metadata.get("path")
            or page.get("revision") != metadata.get("revision")
            or page.get("full_revision_required") is not True
            or _page_limit(page.get("max_lines"), _MAX_PAGE_LINES) is False
            or _page_limit(page.get("max_chars"), _MAX_PAGE_CHARS) is False):
        return False
    declared = metadata.get("ranges")
    segments = _window_segments(content, metadata)
    if not isinstance(declared, list) or not declared or len(segments) != len(declared):
        return False
    previous_end = 0
    covered_lines = 0
    total_lines = int(metadata["total_lines"])
    for index, (row, actual) in enumerate(segments):
        declared_row = declared[index]
        if not isinstance(declared_row, Mapping):
            return False
        start = row.get("start_line")
        end = row.get("end_line")
        if (type(start) is not int or type(end) is not int
                or declared_row.get("start_line") != start
                or declared_row.get("end_line") != end
                or start < 1 or end < start or end > total_lines
                or start <= previous_end or not actual):
            return False
        trailing_newline = declared_row.get("trailing_newline")
        if type(trailing_newline) is not bool:
            return False
        if trailing_newline != actual.endswith("\n"):
            return False
        covered_lines += end - start + 1
        previous_end = end
    return metadata.get("omitted_lines") is (covered_lines < total_lines)


@profiled_function_span("source_message_window")
def bound_source_message(
        content: str, *, path: str, source: str, runtime: object,
        max_chars: int, is_target: bool = True,
        context_lines: int | None = None, source_fit: SourceFit | None = None,
) -> str:
    """Return a bounded exact excerpt; full source remains host-owned."""
    blob = source_fit.blob(source) if source_fit is not None else None
    reservation = getattr(runtime, "_aha11_source_reservation", None)
    if (isinstance(reservation, Mapping)
            and reservation.get("path") == path
            and reservation.get("revision") == (blob.revision if blob else source_revision(source))
            and reservation.get("complete") is True):
        header, separator, body = content.partition("\n")
        if header in {f"[Current source: {path}]", f"[Working source: {path}]"}:
            prefix = header + "\n"
            if body.startswith("Coverage: COMPLETE FILE;"):
                _coverage, newline, body = body.partition("\n")
                prefix += _coverage + (newline if newline else "")
            full_content = prefix + source
            if len(full_content.encode("utf-8")) <= max_chars:
                return full_content
    total_lines = len(blob.lines) if blob else _line_count(source)
    if not total_lines:
        return content
    ticket = _source_ticket_text(runtime)
    resolve_anchors = _anchor_ranges if source_fit is None else source_fit.anchor_ranges
    anchors = resolve_anchors(source, runtime, ticket, path=path, is_target=is_target)
    without_head = [anchor for anchor in anchors if anchor[2] != "module-head"]
    required = [anchor for anchor in without_head if not anchor[2].startswith("literal:")]
    optional_order: list[list[tuple[int, int, str]]] = []
    if required and len(required) < len(anchors):
        if len(without_head) < len(anchors) and len(without_head) > len(required):
            optional_order.append(without_head)
        optional_order.append(required)
    first_line = next(iter(content.splitlines()), "")
    if not anchors:
        # An all-whitespace source has no useful excerpt; final request
        # settlement will replace this header-only message with a read route.
        return first_line + "\n"
    # The rendered body depends on effective source space. Changes to the
    # schema or overall budget flow through max_chars at each call site.
    key = (source, path, anchors, max_chars, context_lines)
    windows = source_fit.windows if source_fit is not None else {}
    if key not in windows:
        windows[key] = _fit_ranges(
            blob.lines if blob else source.splitlines(keepends=True), anchors,
            path=path, revision=blob.revision if blob else source_revision(source),
            total_lines=total_lines, max_chars=max_chars,
            required=required if optional_order else (),
            optional_order=optional_order, context_lines=context_lines,
        )
    return first_line + "\n" + windows[key]


def _cached_closure_is_fresh(root: Path, closure: Mapping[str, object], *,
                             journal: object = None,
                             watch: SourceClosureWatch | None = None,
                             pass_memo: SourcePassMemo | None = None) -> bool | UnavailableEvidence:
    """Bind cached dependency revisions to their ordered path lists as well."""
    from kernel_request_evidence_closure import (
        _dependency_candidates, dependency_revision, language_adapter_for,
    )
    resolve_dependencies = (pass_memo.dependency_candidates if pass_memo is not None
                            else _dependency_candidates)
    revisions = closure.get("revisions")
    dependency_revisions = closure.get("dependency_revisions")
    dependency_paths = closure.get("dependency_paths")
    if (not isinstance(revisions, Mapping) or not isinstance(dependency_revisions, Mapping)
            or not isinstance(dependency_paths, Mapping)
            or set(dependency_revisions) != set(revisions)
            or set(dependency_paths) != set(revisions)):
        return False
    indexed = os.environ.get("STATEFRAME_TURN_INDEXED_READS") == "on"
    # Containment tests throughout the same freshness check share the resolved
    # workspace root. Still test every candidate, including missing providers.
    try:
        resolved = root.resolve() if indexed and revisions else None
    except (OSError, RuntimeError, ValueError):
        return False
    for raw_path, expected in revisions.items():
        path = str(raw_path)
        if watch is not None:
            watch.observe(path)
        current = _read_product_file(root, path, journal=journal)
        if isinstance(current, UnavailableEvidence):
            return current
        if current is None or source_revision(current) != str(expected):
            return False
        try:
            dependency_options = {}
            if resolved is not None:
                dependency_options["root_resolved"] = resolved
            if watch is not None:
                dependency_options["observe_path"] = watch.observe
            connected = resolve_dependencies(
                root, path, current, language_adapter_for(path), **dependency_options)
            paths = tuple(sorted(set((path, *connected))))
            if watch is not None:
                for relative in paths:
                    watch.observe(relative)
            stored = dependency_paths.get(path)
            if (not isinstance(stored, (list, tuple)) or tuple(stored) != paths
                    or dependency_revision(root, paths) != dependency_revisions.get(path)):
                return False
        except (OSError, RecursionError, RuntimeError, SyntaxError, TypeError, ValueError):
            return False
    return True


def _source_unit_binding_key(unit: Mapping[str, object]) -> tuple[str, int, int, str] | None:
    paths = _normalized_deferred_paths((unit.get("path", ""),))
    start = unit.get("start_line")
    end = unit.get("end_line")
    if not paths or type(start) is not int or type(end) is not int:
        return None
    return paths[0], start, end, str(unit.get("role") or "statement")


def _retain_bound_source_unit_handles(
        plan_units: object,
        bounded_units: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Keep exact bounded-read handles on the closure units used by admission."""
    handles: dict[tuple[str, int, int, str], str] = {}
    for unit in bounded_units:
        key = _source_unit_binding_key(unit)
        handle = str(unit.get("unit_handle") or "").strip()
        if key is not None and handle:
            handles[key] = handle
    units = (
        plan_units if isinstance(plan_units, Sequence)
        and not isinstance(plan_units, (str, bytes, bytearray)) else ()
    )
    retained: list[dict[str, object]] = []
    for raw_unit in units:
        if not isinstance(raw_unit, Mapping):
            continue
        unit = dict(raw_unit)
        key = _source_unit_binding_key(unit)
        handle = handles.get(key) if key is not None else None
        if handle:
            unit["unit_handle"] = handle
        retained.append(unit)
    return retained


def _record_required_source_deferral(
        candidate: str,
        *,
        required_paths: set[str],
        deferred_paths: list[str],
        closure_plan: dict[str, object],
        runtime: object,
) -> None:
    if candidate not in required_paths:
        return
    if zero_byte_source_path(closure_plan, candidate):
        # Nothing to read back: the empty revision is the proof (see
        # ensure_source_message). Every deferral producer stays unit-bearing.
        return
    if candidate not in deferred_paths:
        deferred_paths.append(candidate)
    closure_plan["deferred_paths"] = list(deferred_paths)
    setattr(runtime, "_request_deferred_source_paths", tuple(deferred_paths))


@profiled_function_span("source_closure_projection")
def bound_runtime_sources(
        messages: list[dict[str, object]], runtime: object,
        *, max_request_bytes: int, tools: Sequence[object] = (),
        source_fit: SourceFit | None = None,
        pass_memo: SourcePassMemo | None = None,
) -> dict[str, object]:
    """Window exact target source blocks until the protected set is bounded."""
    from kernel_public_localization import public_path
    from stateframe.workcopy import frame_source_path_allowed

    target = getattr(runtime, "target", None)
    root = getattr(getattr(runtime, "owner", None), "root", None)
    path = _path_from_runtime(runtime)
    unit_policy = getattr(runtime, "_unit_policy", None)
    if unit_policy is not None:
        if root is None:
            raise ValueError("subframe source allocation requires a workspace root")
        owned = tuple(unit_policy.spec.contract.owns)
        check_paths = tuple(path for path in unit_policy.spec.contract.check.source_paths
                            if path not in owned)
        required = owned + check_paths
        sources: dict[str, str] = {}
        for relative in required:
            source_path = Path(root) / relative
            if source_path.is_symlink() or not source_path.is_file():
                raise ValueError(f"subframe required source is unavailable: {relative}")
            source = source_path.read_text(encoding="utf-8")
            sources[relative] = source
            if not any(verify_current_source_message(
                    item.get("content"), path=relative, source=source)
                    for item in messages if isinstance(item, Mapping)):
                messages.append({"role": "user", "content":
                                 f"[Current source: {relative}]\n{source}"})
        revisions = {relative: source_revision(source)
                     for relative, source in sources.items()}
        units = [{"path": relative, "start_line": 1,
                  "end_line": max(1, len(source.splitlines())),
                  "revision": revisions[relative],
                  "role": ("subframe_owned_source" if relative in owned else "subframe_check_source"),
                  "reason": ("subframe_contract" if relative in owned else "subframe_frozen_check"),
                  "priority": 1,
                  "handle": (f"subframe:owned:{relative}" if relative in owned
                             else f"subframe:check:{relative}"),
                  "unit_handle": (f"subframe:owned:{relative}" if relative in owned
                                  else f"subframe:check:{relative}")}
                 for relative, source in sources.items()]
        from kernel_aha10_honest_loop import bounded_source_delivery
        delivery = bounded_source_delivery(
            [{**unit, "text": sources[unit["path"]]} for unit in units],
            max_chars=max(1, sum(len(source.encode("utf-8")) for source in sources.values())),
            required_unit_handles=[unit["unit_handle"] for unit in units],
            required_paths=required,
        )
        if delivery["omitted_units"]:
            raise ValueError("subframe source allocation omitted a required file")
        closure_plan = {
            "schema": "stateframe-request-evidence-closure/1",
            "ticket_sha256": unit_policy.spec.contract.digest(),
            "paths": list(required), "source_contents": sources,
            "revisions": revisions, "dependency_revisions": {},
            "units": units,
            "bounded_delivery": {
                "schema": delivery["schema"],
                "complete_units": delivery["complete_units"],
                "status": delivery["status"],
                "continuation": delivery["continuation"],
                "continuation_action": delivery["continuation_action"],
                "source_paths": delivery["source_paths"],
                "coverage": delivery["coverage"],
                "retained_handles": [unit["unit_handle"] for unit in units],
                "omitted_handles": [],
            },
            "lexical_sites": [], "omissions": [], "skipped_files": [],
            "workspace_authorization": {
                "scope": str(getattr(runtime, "workspace_scope", root)),
                "generation": str(getattr(runtime, "workspace_revision",
                                          getattr(runtime, "product_revision", "0"))),
            },
        }
        setattr(runtime, "_request_source_closure", closure_plan)
        return {"changed": bool(required), "windowed": len(required),
                "paths": required, "deferred_paths": (),
                "unit_full_source_revisions": revisions,
                "closure": closure_plan}
    if isinstance(path, UnavailableEvidence):
        return path
    raw_deferred_paths = getattr(runtime, "_request_deferred_source_paths", ())
    deferred_paths = list(_normalized_deferred_paths(
        raw_deferred_paths
        if isinstance(raw_deferred_paths, Sequence)
        and not isinstance(raw_deferred_paths, (str, bytes, bytearray))
        else ()
    ))
    if target is None or root is None or path is None:
        owner = getattr(runtime, "owner", None)
        row = getattr(owner, "task_row", {})
        discovery = (
            target is None and root is not None and isinstance(row, Mapping)
            and row.get("scope_source") == "discovery"
            and row.get("scoped_edits") is True
            and isinstance(row.get("files"), Mapping) and not row["files"]
        )
        if discovery:
            closure_plan = build_source_closure(Path(root), (), _ticket_text(runtime)).as_dict()
            closure_plan["scope_source"] = "discovery"
            closure_plan["read_only_empty_scope"] = True
            closure_plan["read_source_receipts"] = discovery_read_source_receipts(
                runtime, Path(root))
            closure_plan["workspace_authorization"] = {
                "scope": str(getattr(runtime, "workspace_scope", root)),
                "generation": str(getattr(runtime, "workspace_revision",
                                           getattr(runtime, "product_revision", "0"))),
            }
            closure_plan["deferred_paths"] = []
            setattr(runtime, "_request_source_closure", closure_plan)
            return {"changed": False, "windowed": 0, "paths": (),
                    "deferred_paths": (), "closure": closure_plan}
        from kernel_empty_tree import TARGETLESS, is_empty_tree_row
        if target is None and root is not None and is_empty_tree_row(row):
            # New work in an empty tree: no source to window, but writes stay admitted.
            closure_plan = build_source_closure(Path(root), (), _ticket_text(runtime)).as_dict()
            closure_plan["targetless"] = TARGETLESS
            closure_plan["workspace_authorization"] = {
                "scope": str(getattr(runtime, "workspace_scope", root)),
                "generation": str(getattr(runtime, "workspace_revision",
                                           getattr(runtime, "product_revision", "0"))),
            }
            closure_plan["deferred_paths"] = []
            setattr(runtime, "_request_source_closure", closure_plan)
            return {"changed": False, "windowed": 0, "paths": (),
                    "deferred_paths": (), "closure": closure_plan}
        return {"changed": False, "windowed": 0, "paths": ()}
    try:
        _public_path(path)
    except ValueError:
        return {"changed": False, "windowed": 0, "paths": ()}
    target_is_file = Path(target).is_file()
    public_source = public_path(path) == path and frame_source_path_allowed(path)
    mixed_output = False
    if not target_is_file or not public_source:
        owner = getattr(runtime, "owner", None)
        row = getattr(owner, "task_row", {})
        roots = row.get("new_file_roots", ()) if isinstance(row, Mapping) else ()
        declared_output = isinstance(roots, (list, tuple)) and path.split("/", 1)[0] in roots
        if not public_source and not declared_output:
            return {"changed": False, "windowed": 0, "paths": ()}
        editable = editable_product_paths(runtime)
        if isinstance(editable, UnavailableEvidence):
            return editable
        mutations = None
        if os.environ.get("STATEFRAME_MUTATIONS", "off") in {"prebuilt", "authored"}:
            from kernel_mutate_runtime import service as mutation_service
            mutations = mutation_service()
        # A newly materialized output can remain outside public source scope.
        # Its output admission does not authorize carrying its bytes as evidence.
        if not (declared_output and (target_is_file or not Path(target).exists())):
            return {"changed": False, "windowed": 0, "paths": ()}
        ticket = _ticket_text(runtime)
        editable = tuple(relative for relative in editable if relative != path)
        if not editable or mutations is not None:
            if ticket:
                plan = build_source_closure(Path(root), (), ticket).as_dict()
                plan["new_output_target"] = path
                plan["workspace_authorization"] = {
                    "scope": str(getattr(runtime, "workspace_scope", root)),
                    "generation": str(getattr(runtime, "workspace_revision",
                                              getattr(runtime, "product_revision", "0"))),
                }
                plan["deferred_paths"] = []
                setattr(runtime, "_request_source_closure", plan)
        else:
            mixed_output = bool(ticket)
        if not mixed_output:
            return {"changed": False, "windowed": 0, "paths": ()}
        # Bind the companion files through the usual closure, without turning
        # the not-yet-created output into a source revision or a read debt.
        source_fit = None
    base = Path(root)
    journal = getattr(runtime, "journal", None)
    admission = source_fit.admission if source_fit is not None else None
    watch = None
    if source_fit is not None:
        resolved_base = base.resolve()
        if (admission is not None and admission.target == path
                and admission.watch.root == resolved_base and admission.watch.current()):
            watch = admission.watch
        else:
            admission = source_fit.admission = None
    source = ("" if mixed_output else
              admission.plan["source_contents"].get(path) if admission is not None else None)
    if source is None:
        try:
            from kernel_request_evidence_closure import read_product_source_text

            source = read_product_source_text(Path(target))
        except (OSError, UnicodeError):
            return {"changed": False, "windowed": 0, "paths": ()}
    source_hash = (None if mixed_output else
                   source_fit.blob(source).revision if source_fit is not None else source_revision(source))
    reservation = None
    if source_hash is not None:
        non_source_bytes = sum(
            len(str(item.get("content", "")).encode("utf-8"))
            for item in messages
            if isinstance(item, Mapping) and not str(item.get("content", "")).startswith(
                (f"[Current source: {path}]", f"[Working source: {path}]")
            )
        )
        non_source_bytes += sum(len(str(tool).encode("utf-8")) for tool in tools)
        non_source_bytes += len(f"[Current source: {path}]\n".encode("utf-8"))
        resolve_anchors = _anchor_ranges if source_fit is None else source_fit.anchor_ranges
        anchors = resolve_anchors(source, runtime, _source_ticket_text(runtime), path=path, is_target=True)
        reservation_key = (source, path, max_request_bytes, non_source_bytes, anchors)
        reservations = source_fit.reservations if source_fit is not None else {}
        if reservation_key not in reservations:
            with profile_active_host_span("request_source_target_reservation"):
                reservations[reservation_key] = reserve_source_unit(
                    source,
                    path=path,
                    revision=source_hash,
                    max_bytes=max_request_bytes,
                    non_source_bytes=non_source_bytes,
                    required_ranges=tuple(
                        (start, end) for start, end, label in anchors if label != "module-head"),
                    signature_ranges=tuple(
                        (start, end) for start, end, label in anchors if label == "entry-symbol"),
                )
        reservation = reservations[reservation_key].as_dict()
    setattr(runtime, "_aha11_source_reservation", reservation)
    changed_paths: list[str] = []
    acquired_paths: list[str] = []
    omission_receipts: list[dict[str, object]] = []
    ticket = _source_ticket_text(runtime)
    identity = ticket_identity_for_runtime(runtime)
    declared_paths = editable if mixed_output else editable_product_paths(runtime)
    if isinstance(declared_paths, UnavailableEvidence):
        return declared_paths
    parent_sources = _parent_sources(runtime)
    tokens = literal_tokens(ticket, exclude=(entry_symbol(runtime),))
    origins = _token_origins(ticket)
    source_stats = tuple(_source_stat_token(base, item, strong=source_fit is not None)
                         for item in declared_paths)
    input_key = (str(base.resolve()), str(getattr(runtime, "product_revision", "")),
                 source_hash, tuple(declared_paths), source_stats)
    inventory_key = (*input_key, tuple(tokens), tuple(sorted(origins.items())))
    inventory_cache = getattr(runtime, "_request_literal_site_inventory_cache", None)
    if not isinstance(inventory_cache, dict):
        inventory_cache = {}
        setattr(runtime, "_request_literal_site_inventory_cache", inventory_cache)
    if tokens:
        cached_sites = inventory_cache.get(inventory_key)
        if cached_sites is None:
            scanned = literal_site_inventory(base, declared_paths, tokens, origins=origins,
                                             journal=getattr(runtime, "journal", None))
            if isinstance(scanned, UnavailableEvidence):
                return scanned
            cached_sites = tuple(scanned)
            inventory_cache[inventory_key] = cached_sites
        sites = copy.deepcopy(cached_sites)
    else:
        sites = ()
    if identity is not None or ticket:
        from kernel_read_receipts import enabled as working_set_enabled

        compact_units = working_set_enabled()
        ticket_key = identity.sha256 if identity is not None else _digest(ticket)
        parent_key = tuple(sorted((name, source_revision(value))
                                  for name, value in parent_sources.items()))
        closure_key = (*input_key, ticket_key, path, parent_key)
        state = getattr(runtime, "working_set_state", None)
        paging_layout = getattr(state, "paging_layout", None)
        joined = ()
        if paging_layout is not None:
            joined = tuple(sorted({(entry.identity.path, entry.identity.revision)
                                   for entry in state.active_obligations()}))
            closure_key = (*closure_key, ("paged", paging_layout, joined))
        if compact_units:
            closure_key = (*closure_key, compact_units)
        if identity is not None and ticket != identity.text:
            closure_key = (*closure_key, _digest(ticket))
        if source_fit is not None:
            closure_key = (*closure_key, source_resolver_key())
        admission_key = (
            *closure_key,
            str(getattr(runtime, "workspace_scope", base)),
            str(getattr(runtime, "workspace_revision", getattr(runtime, "product_revision", "0"))),
        )
        if admission is not None and admission.key == admission_key:
            cached_closure = admission.plan
        else:
            if source_fit is not None:
                source_fit.admission = None
                watch = SourceClosureWatch(resolved_base)
                for relative in (path, *declared_paths):
                    watch.observe(relative)
            closure_cache = getattr(runtime, "_request_source_closure_cache", None)
            if not isinstance(closure_cache, dict):
                closure_cache = {}
                setattr(runtime, "_request_source_closure_cache", closure_cache)
            cached_closure = closure_cache.get(closure_key)
            freshness = (False if not isinstance(cached_closure, Mapping) else
                         _cached_closure_is_fresh(base, cached_closure, journal=journal, watch=watch,
                                                  pass_memo=pass_memo if watch is None else None))
            if isinstance(freshness, UnavailableEvidence):
                return freshness
            if not freshness:
                with profile_active_host_span("request_source_closure_build"):
                    closure_options = {"join_revisions": joined} if joined else {}
                    if mixed_output:
                        closure_options["excluded_source_paths"] = frozenset({path})
                    selection = (TicketIdentity(identity.task_id, ticket)
                                 if identity is not None and ticket != identity.text else identity or ticket)
                    closure = build_source_closure(
                        base, declared_paths, selection, target_path="" if mixed_output else path,
                        parent_sources=parent_sources, watch=watch,
                        compact_units=compact_units, **closure_options,
                    )
                cached_closure = closure.as_dict()
                if identity is not None and ticket != identity.text:
                    # Source selection uses the active request. The authorization
                    # and model message still bind the exact complete ticket.
                    cached_closure["ticket_sha256"] = identity.sha256
                    _, dropped = _source_selection_text(identity.text)
                    cached_closure["optional_evidence_drop"] = {
                        "reason": "LABELED_CONVERSATION_HISTORY",
                        "evidence_category": "historical_source_hints",
                        "dropped_bytes": dropped,
                    }
                closure_cache[closure_key] = copy.deepcopy(cached_closure)
            if source_fit is not None:
                if (watch.current()
                        and cached_closure.get("revisions", {}).get(path) == source_hash):
                    # The cached mapping stays private; working delivery ledgers
                    # below each receive their own detached copy.
                    source_fit.admission = _SourceAdmission(
                        admission_key, path, watch, MappingProxyType(copy.deepcopy(cached_closure)),
                    )
                else:
                    watch = None
        closure_plan = copy.deepcopy(dict(cached_closure))
    else:
        # Launch/completion fixtures may intentionally have no public ticket;
        # preserve an explicit unknown closure rather than inventing ticket text.
        closure_plan = {
            "schema": "stateframe-request-evidence-closure/1",
            "ticket_sha256": None,
            "paths": [], "lexical_sites": [], "units": [], "omissions": [],
            "skipped_files": [], "revisions": {}, "dependency_revisions": {},
            "identities": {}, "adapters": {}, "delivery": {},
            "coverage": {
                "completeness": {"status": "UNKNOWN", "reason": "no authorized ticket"},
                "skipped_file": {"status": "UNKNOWN", "reason": "no authorized ticket"},
                "omission": {"status": "UNKNOWN", "reason": "no authorized ticket"},
                "lexical_site": {"status": "UNKNOWN", "reason": "no authorized ticket"},
                "acquired_span": {"status": "UNKNOWN", "reason": "no authorized ticket"},
                "delivered_span": {"status": "UNKNOWN", "reason": "no authorized ticket"},
                "textual_edit": {"status": "UNKNOWN", "reason": "no authorized ticket"},
                "resolved_use_definition": {"status": "UNKNOWN", "reason": "no authorized ticket"},
                "observed_behavior": {"status": "UNCOVERED", "reason": "request assembly has no behavior evidence"},
            },
        }
    # The final ledger must carry the same authorization identity as the
    # source-read planner; a path/revision match alone is not cross-workspace
    # evidence.
    closure_plan["workspace_authorization"] = {
        "scope": str(getattr(runtime, "workspace_scope", base)),
        "generation": str(getattr(runtime, "workspace_revision",
                                   getattr(runtime, "product_revision", "0"))),
    }
    with _VERIFIED_SOURCE_HISTORY_LOCK:
        verified_history = getattr(runtime, "_verified_source_message_history", ())
        closure_plan["verified_prior_source_messages"] = copy.deepcopy(
            list(verified_history[-_VERIFIED_SOURCE_HISTORY_LIMIT:])
            if isinstance(verified_history, Sequence)
            and not isinstance(verified_history, (str, bytes, bytearray)) else []
        )
    if mixed_output:
        closure_plan["new_output_target"] = path
    elif reservation is not None:
        _ensure_target_unit(closure_plan, path, reservation)
    # A path deferred on an earlier request may have been emptied by an edit
    # since (or come from an older checkpoint). A zero-byte source is proven by
    # its revision alone and has no unit to read back, so it leaves the
    # deferral set here, before the runtime carries it into another request.
    settled_deferred_paths = [
        candidate for candidate in deferred_paths
        if (not mixed_output or candidate != path)
        and not zero_byte_source_path(closure_plan, candidate)
    ]
    if settled_deferred_paths != deferred_paths:
        deferred_paths = settled_deferred_paths
        setattr(runtime, "_request_deferred_source_paths", tuple(deferred_paths))
    closure_plan["deferred_paths"] = list(deferred_paths)
    snapshot_sources = closure_plan.get("source_contents", {})

    def read_fit_source(relative: str) -> str | None | UnavailableEvidence:
        if watch is not None and relative in snapshot_sources:
            size = watch.regular_size(relative)
            if size is not None:
                return snapshot_sources[relative] if size <= _MAX_FILE_BYTES else None
        return _read_product_file(base, relative, journal=journal)

    from kernel_aha10_honest_loop import bounded_source_delivery
    bounded_units: list[dict[str, object]] = []
    with profile_active_host_span("request_source_unit_materialization"):
        for raw_unit in closure_plan.get("units", ()):
            if not isinstance(raw_unit, Mapping):
                continue
            unit = dict(raw_unit)
            unit_path = str(unit.get("path", ""))
            unit_source = read_fit_source(unit_path)
            if isinstance(unit_source, UnavailableEvidence):
                return unit_source
            start = int(unit.get("start_line", 0) or 0)
            end = int(unit.get("end_line", 0) or 0)
            if unit_source is None:
                source_lines = ()
            elif source_fit is not None:
                source_lines = source_fit.blob(unit_source).lines
            else:
                source_lines = unit_source.splitlines(keepends=True)
            complete = bool(source_lines and 1 <= start <= end <= len(source_lines))
            unit["text"] = "".join(source_lines[start - 1:end]) if complete else ""
            unit["complete"] = complete
            unit["revision"] = closure_plan.get("revisions", {}).get(unit_path, "")
            unit["language"] = _LANGUAGE_BY_SUFFIX.get(
                Path(unit_path).suffix.casefold(), "unknown")
            unit["unit_handle"] = "unit:" + _digest(json.dumps({
                "path": unit_path, "start": start, "end": end,
                "revision": unit["revision"], "role": unit.get("role", "statement"),
            }, sort_keys=True))[:32]
            bounded_units.append(unit)
    closure_plan["units"] = _retain_bound_source_unit_handles(
        closure_plan.get("units", ()), bounded_units,
    )
    required_paths = set() if mixed_output else {path}
    required_paths.update(
        str(item.get("path")) for item in closure_plan.get("lexical_sites", ())
        if isinstance(item, Mapping) and item.get("path")
    )

    required_handles = tuple(
        str(item.get("unit_handle")) for item in bounded_units
        if str(item.get("path")) in required_paths and item.get("unit_handle")
    )
    bounded_delivery = bounded_source_delivery(
        bounded_units, max_chars=min(64_000, max(512, max_request_bytes // 2)),
        required_unit_handles=required_handles, required_paths=tuple(required_paths),
    )
    closure_plan["bounded_delivery"] = {
        "schema": bounded_delivery["schema"],
        "complete_units": bounded_delivery["complete_units"],
        "status": bounded_delivery["status"],
        "continuation": bounded_delivery["continuation"],
        "continuation_action": bounded_delivery["continuation_action"],
        "source_paths": bounded_delivery["source_paths"],
        "coverage": bounded_delivery["coverage"],
        "retained_handles": [
            str(item.get("unit_handle", item.get("unit_id", item.get("id", ""))))
            for item in bounded_delivery["retained_units"]
            if isinstance(item, Mapping)
        ],
        "omitted_handles": [
            str(item.get("unit_handle", item.get("unit_id", item.get("id", ""))))
            for item in bounded_delivery["omitted_units"]
            if isinstance(item, Mapping)
        ],
    }
    setattr(runtime, "_request_source_closure", closure_plan)
    connected = tuple(str(item) for item in closure_plan.get("paths", ()) or ())
    connected_for_delivery, filtered_import_windows = _framefit_connected_paths(
        runtime, messages, connected, target_path=path, declared_paths=declared_paths,
    )
    if filtered_import_windows:
        closure_plan["framefit_source_window_filter"] = {
            "omitted_import_windows": filtered_import_windows,
            "retained_requested_windows": len(connected_for_delivery),
        }
        journal = getattr(runtime, "journal", None)
        emit = getattr(journal, "emit", None)
        request_id = getattr(runtime, "current_request_id", None)
        request_key = request_id if request_id is not None else id(messages)
        last_request_id = getattr(runtime, "_framefit_source_filter_journaled_request", None)
        if callable(emit) and request_key != last_request_id:
            emit(
                "stateframe_framefit_source_windows",
                producer="kernel_request_source_window",
                omitted_import_windows=filtered_import_windows,
                retained_requested_windows=len(connected_for_delivery),
                dispatch=False,
            )
            setattr(runtime, "_framefit_source_filter_journaled_request", request_key)
    omission_receipts.extend(
        dict(item) for item in closure_plan.get("omissions", ())
        if isinstance(item, Mapping)
    )

    def has_source_message(candidate: str, candidate_source: str) -> bool:
        from kernel_source_presentation import strip_callsite_census
        prefixes = (f"[Current source: {candidate}]\n", f"[Working source: {candidate}]\n")
        return any(
            isinstance(item, dict) and isinstance(item.get("content"), str)
            and (
                strip_callsite_census(item["content"]).startswith(prefixes)
                or verify_current_source_message(
                    item["content"], path=candidate, source=candidate_source,
                )
            )
            for item in messages
        )

    def ensure_source_message(candidate: str, candidate_source: str, *,
                              ahead_of_optional: bool = False) -> None:
        if candidate_source == "" and zero_byte_source_path(closure_plan, candidate):
            # A zero-byte file has no window to insert and nothing to read back;
            # its revision (sha256 of the empty bytes) is the whole proof. It is
            # never deferred: a deferral would leave a path with no selected unit
            # on deferred_paths, which the final proof cannot verify mid-run.
            return
        if candidate in deferred_paths or has_source_message(candidate, candidate_source):
            return
        header = f"[Current source: {candidate}]\n"
        # The required target body is reserved before optional panels, in
        # position as well as in bytes; connected files keep append order. Measure
        # the serialized envelope before inserting source so a floor-sized page
        # cannot push an append-only transcript over its request ceiling.
        index = next((position for position, item in enumerate(messages)
                      if ahead_of_optional and _is_optional_panel(item)), len(messages))
        projected = list(messages)
        projected.insert(index, {"role": "user", "content": header})
        # The fixed reserve is useful on large requests, but consumes nearly
        # the entire ceiling of a small request. The exact envelope is checked
        # below, so small requests can use their actual available bytes.
        limit = int(max_request_bytes) - (768 if max_request_bytes >= 4096 else 0)
        base_bytes = len(json.dumps({"messages": projected, "tools": list(tools)}).encode("utf-8"))
        max_chars = min(12_000, limit - base_bytes)
        if max_chars < _MIN_WINDOW_CHARS:
            _record_required_source_deferral(
                candidate, required_paths=required_paths, deferred_paths=deferred_paths,
                closure_plan=closure_plan, runtime=runtime,
            )
            return

        message = {"role": "user", "content": header}
        for _attempt in range(8):
            message["content"] = bound_source_message(
                header, path=candidate, source=candidate_source, runtime=runtime,
                max_chars=max_chars, is_target=candidate == path, source_fit=source_fit,
            )
            window_metadata = parse_window(message["content"])
            if (candidate == path and candidate in required_paths
                    and isinstance(window_metadata, Mapping)
                    and window_metadata.get("omitted_lines") is True):
                # A partial target cannot replace the exact read route.
                _record_required_source_deferral(
                    candidate, required_paths=required_paths,
                    deferred_paths=deferred_paths, closure_plan=closure_plan,
                    runtime=runtime,
                )
                return
            projected[index] = message
            request_bytes = len(json.dumps(
                {"messages": projected, "tools": list(tools)}
            ).encode("utf-8"))
            if request_bytes <= limit:
                messages.insert(index, message)
                acquired_paths.append(candidate)
                if message["content"] != header + candidate_source:
                    changed_paths.append(candidate)
                if (candidate in required_paths
                        and isinstance(window_metadata, Mapping)
                        and window_metadata.get("omitted_lines") is True):
                    # Preserve the verified excerpt while keeping the missing
                    # ranges on the read route; partial is never COMPLETE.
                    _record_required_source_deferral(
                        candidate, required_paths=required_paths,
                        deferred_paths=deferred_paths, closure_plan=closure_plan,
                        runtime=runtime,
                    )
                return
            max_chars -= max(32, request_bytes - limit)
            if max_chars < _MIN_WINDOW_CHARS:
                break

        _record_required_source_deferral(
            candidate, required_paths=required_paths, deferred_paths=deferred_paths,
            closure_plan=closure_plan, runtime=runtime,
        )

    if not mixed_output:
        deferred_target = _framefit_deferred_target_present(
            messages, runtime=runtime, path=path, source=source, tools=tools)
        if not has_source_message(path, source) and not deferred_target:
            ensure_source_message(path, source, ahead_of_optional=True)
        if not deferred_target:
            _window_path_messages(messages, runtime, path=path, source=source,
                                  max_request_bytes=max_request_bytes, tools=tools,
                                  changed_paths=changed_paths, is_target=True, source_fit=source_fit)
    if mixed_output or site_facts_mode() == "on":
        # P2: connected files are selected from lexical sites/imports/
        # construction responsibility, never from message history.
        for other in connected_for_delivery:
            if other == path:
                continue
            other_source = read_fit_source(other)
            if isinstance(other_source, UnavailableEvidence):
                return other_source
            if other_source is None:
                continue
            ensure_source_message(other, other_source)
            _window_path_messages(messages, runtime, path=other, source=other_source,
                                  max_request_bytes=max_request_bytes, tools=tools,
                                  changed_paths=changed_paths, is_target=False, source_fit=source_fit)
    for item in messages:
        content = item.get("content") if isinstance(item, dict) else None
        metadata = parse_window(content)
        if metadata is None or not metadata.get("omitted_lines"):
            continue
        receipt = metadata.get("continuation_receipt")
        if isinstance(receipt, Mapping):
            omission_receipts.append({
                "path": metadata.get("path"),
                "revision": metadata.get("revision"),
                **dict(receipt),
            })
    delivered_spans = 0
    delivery_records: list[Mapping[str, object]] = []
    for item in messages:
        metadata = parse_window(item.get("content")) if isinstance(item, dict) else None
        ranges = metadata.get("ranges") if isinstance(metadata, Mapping) else None
        if isinstance(ranges, list):
            delivered_spans += len(ranges)
            path_value = metadata.get("path") if isinstance(metadata, Mapping) else None
            if isinstance(path_value, str):
                delivery = record_source_delivery(
                    closure_plan,
                    path_value,
                    tuple(
                        (int(row["start_line"]), int(row["end_line"]))
                        for row in ranges
                        if isinstance(row, Mapping)
                        and type(row.get("start_line")) is int
                        and type(row.get("end_line")) is int
                    ),
                    provisional=True,
                )
                delivery_records.append(delivery)
    setattr(runtime, "_request_source_closure", closure_plan)
    closure_receipt = render_closure_receipt(closure_plan)
    result = {
        "changed": bool(changed_paths or acquired_paths),
        "windowed": len(changed_paths),
        "paths": tuple(dict.fromkeys(changed_paths)),
        "acquired_paths": tuple(dict.fromkeys(acquired_paths)),
        "omissions": tuple(omission_receipts),
        "lexical_sites": len(sites),
        "acquired_spans": sum(int(item.get("acquired_spans", 0))
                             for item in delivery_records),
        "delivered_spans": delivered_spans,
        "textual_edit_coverage": None,
        "resolved_use_definition": "UNKNOWN",
        "observed_behavior": "UNKNOWN",
        "ticket_sha256": identity.sha256 if identity is not None else None,
        "retrieval_ticket_sha256": identity.sha256 if identity is not None else None,
        "revision": source_hash,
        "source_reservation": copy.deepcopy(reservation),
        "deferred_paths": deferred_paths,
        "delivery_phase": "acquisition",
        "final_delivery_status": "UNVERIFIED",
        "closure": closure_plan,
        "closure_receipt": closure_receipt,
        "coverage": closure_plan.get("coverage", {}),
    }
    journal = getattr(runtime, "journal", None)
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit("request_source_closure", producer="kernel_request_source_window", **result, dispatch=False)
    return result


def _dropped_source_claim_visible(
        messages: Sequence[Mapping[str, object]], paths: Sequence[str],
) -> bool:
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str):
            continue
        for path in paths:
            if any(marker in content for marker in (
                f"[Current source: {path}]",
                f"[Working source: {path}]",
                f"[Retained source: {path}]",
                f"[Observed source: {path}]",
                f"[read page] path={path} ",
                f"[read reuse] path={path} ",
                f"CURRENT_SOURCE {path} ",
                f"Observed source {path}",
            )):
                return True
            for parser in (parse_model_source_window, parse_window):
                parsed = parser(content)
                if isinstance(parsed, Mapping) and str(
                        parsed.get("path", "")).replace("\\\\", "/") == path:
                    return True
    return False


def verify_final_source_delivery(
        plan: Mapping[str, object], messages: Sequence[Mapping[str, object]],
        *, payload: object | bytes | None = None,
        sources: Mapping[str, str] | None = None,
        verified_capture_witnesses: Sequence[CarrierWitness] = (),
) -> dict[str, object]:
    """Recompute delivered spans from the post-diet provider payload.

    Metadata is only a locator.  A final source receipt is complete when the
    declared revision, parsed body/ranges, workspace authorization, and exact
    bytes all agree with a ``DeliveryProof`` over the submitted payload.
    Capture witnesses must come from a host certificate verified on this wire.
    """

    from kernel_read_reuse import ReadKey, content_handle, proof_for_serialized_request

    physical_messages = messages
    source_map: dict[str, str] = {}
    if isinstance(plan.get("source_contents"), Mapping):
        source_map.update({str(path): str(value) for path, value in plan["source_contents"].items()
                           if isinstance(value, str)})
    if isinstance(sources, Mapping):
        source_map.update({str(path): str(value) for path, value in sources.items()
                           if isinstance(value, str)})
    declared_revisions = plan.get("revisions", {})
    declared_revisions = declared_revisions if isinstance(declared_revisions, Mapping) else {}
    authorization = plan.get("workspace_authorization", {})
    authorization = authorization if isinstance(authorization, Mapping) else {}
    workspace_scope = str(authorization.get("scope", "")).strip()
    workspace_generation = str(authorization.get("generation", "")).strip()
    integrity_omissions: list[dict[str, object]] = []
    authorization_verified = bool(workspace_scope and workspace_generation)
    if not authorization_verified:
        integrity_omissions.append({
            "kind": "workspace_authorization_unverified",
            "status": "UNVERIFIED",
            "reason": "workspace authorization is absent or incomplete",
        })

    ranges_by_path: dict[str, list[tuple[int, int]]] = {}
    locations_by_path: dict[str, list[str]] = {}
    range_records_by_path: dict[str, list[tuple[tuple[int, int], str | None, str]]] = {}

    def remember_ranges(
            path: str, ranges: Sequence[tuple[int, int]], message_index: int,
            content: str,
    ) -> None:
        location = final_message_location(message_index)
        ranges_by_path.setdefault(path, []).extend(ranges)
        if location is not None:
            locations_by_path.setdefault(path, []).append(location)
        range_records_by_path.setdefault(path, []).extend(
            (item, location, physical_messages[message_index]["content"]) for item in ranges
        )

    payload_is_http = isinstance(payload, bytes)
    if payload_is_http:
        wire_bytes = bytes(payload)
        context_value: object = {"messages": list(messages)}
    elif payload is not None:
        context_value = payload
        wire_bytes = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
        ).encode("utf-8")
    else:
        context_value = list(messages)
        wire_bytes = json.dumps(
            list(messages), ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
        ).encode("utf-8")
    context_bytes = json.dumps(
        context_value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
    ).encode("utf-8")
    context_digest = "sha256:" + hashlib.sha256(context_bytes).hexdigest()
    # Bind proofs to the submitted wire, but only current log pages can satisfy
    # source obligations. Preserve indices and literal live-page bytes.
    from kernel_cache_layout_view import source_messages
    messages = source_messages(messages, unwrap_pages=True)
    submitted_http_bytes_digest = (
        "sha256:" + hashlib.sha256(wire_bytes).hexdigest() if payload_is_http else None
    )
    try:
        decoded_wire = json.loads(wire_bytes.decode("utf-8"))
    except (UnicodeDecodeError, TypeError, ValueError, json.JSONDecodeError):
        decoded_wire = None
    if isinstance(decoded_wire, Mapping) and isinstance(decoded_wire.get("messages"), list):
        message_location_prefix = "$.messages"
        wire_messages = decoded_wire["messages"]
    elif isinstance(decoded_wire, list):
        message_location_prefix = "$"
        wire_messages = decoded_wire
    else:
        message_location_prefix = None
        wire_messages = ()
    raw_deferred_paths = plan.get("deferred_paths", ())
    deferred_paths = _normalized_deferred_paths(
        raw_deferred_paths
        if isinstance(raw_deferred_paths, Sequence)
        and not isinstance(raw_deferred_paths, (str, bytes, bytearray))
        else ()
    )
    # A zero-byte source carries no unit and no read route; its revision is its
    # whole proof, so a deferral recorded for it (an older plan or checkpoint)
    # can neither be selected nor verified. Settle it here, before the notice
    # and the unselected-path checks, and prune the plan the same way
    # _apply_deferred_delivery_status settles COMPLETE rows.
    zero_byte_deferred_paths = tuple(
        candidate for candidate in deferred_paths
        if zero_byte_source_path(plan, candidate)
    )
    if zero_byte_deferred_paths:
        deferred_paths = tuple(
            candidate for candidate in deferred_paths
            if candidate not in zero_byte_deferred_paths
        )
        if isinstance(plan, dict):
            plan["deferred_paths"] = list(deferred_paths)
    exact_notice, wire_read_tool_available = _wire_deferred_notice_state(
        decoded_wire, deferred_paths,
    )
    deferred_notice_verified = exact_notice and wire_read_tool_available

    def final_message_location(message_index: int) -> str | None:
        if message_location_prefix is None:
            return None
        return f"{message_location_prefix}[{message_index}].content"

    # The source map and declared revisions do not change during the header
    # scan below, so each path's revision check and header pattern are computed
    # once (same order, same result) instead of once per message. The build is
    # deferred to the first message with text content because hashing a source
    # can raise, and the original only did so inside the message loop.
    header_candidates: list[tuple[str, str, str, re.Pattern[str]]] | None = None
    # LEAN can keep the request ending on the latest tool result by placing a
    # newly refreshed source block inside that result. Parse the block from its
    # own header while binding every proof to the containing serialized message.
    for message_index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str):
            continue
        from kernel_source_presentation import strip_callsite_census
        source_content = strip_callsite_census(content)
        if header_candidates is None:
            header_candidates = []
            for raw_path, expected_revision in declared_revisions.items():
                path = str(raw_path).replace("\\", "/")
                source = source_map.get(path)
                if (not isinstance(source, str)
                        or source_revision(source) != str(expected_revision)):
                    continue
                header_candidates.append((path, source, f"source: {path}]", re.compile(
                    rf"(?m)^\[(?:Current|Working) source: {re.escape(path)}\]$",
                )))
        for path, source, header_text, header in header_candidates:
            if header_text not in source_content:
                continue  # Every header match contains this literal text.
            matches = tuple(header.finditer(source_content))
            match = next((item for item in reversed(matches) if item.start() > 0), None)
            if match is None:
                continue
            block = source_content[match.start():]
            model_metadata = parse_model_source_window(block)
            if (isinstance(model_metadata, Mapping)
                    and str(model_metadata.get("path", "")).replace("\\", "/") == path
                    and verify_model_source_window(block, path=path, source=source)):
                raw_ranges = model_metadata.get("ranges")
                ranges = tuple(
                    (int(row["start_line"]), int(row["end_line"]))
                    for row in raw_ranges if isinstance(row, Mapping)
                    and type(row.get("start_line")) is int
                    and type(row.get("end_line")) is int
                ) if isinstance(raw_ranges, list) else ()
            else:
                window_metadata = parse_window(block)
                raw_ranges = (
                    window_metadata.get("ranges")
                    if isinstance(window_metadata, Mapping) else None
                )
                if (isinstance(window_metadata, Mapping)
                        and str(window_metadata.get("path", "")).replace("\\", "/") == path
                        and verify_window(block, path=path, source=source)):
                    ranges = tuple(
                        (int(row["start_line"]), int(row["end_line"]))
                        for row in raw_ranges if isinstance(row, Mapping)
                        and type(row.get("start_line")) is int
                        and type(row.get("end_line")) is int
                    ) if isinstance(raw_ranges, list) else ()
                elif source in source_content[match.end():]:
                    line_count = len(source.splitlines(keepends=True))
                    ranges = ((1, line_count),) if line_count else ()
                else:
                    ranges = ()
            if ranges:
                remember_ranges(path, ranges, message_index, content)

    for message_index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, Mapping) else None
        source_content = content
        if isinstance(source_content, str):
            from kernel_source_presentation import strip_callsite_census
            source_content = strip_callsite_census(source_content)
        model_metadata = parse_model_source_window(source_content) if isinstance(source_content, str) else None
        if isinstance(model_metadata, Mapping):
            model_path = str(model_metadata.get("path", "")).replace("\\", "/")
            model_source = source_map.get(model_path)
            expected_model_revision = declared_revisions.get(model_path)
            if (isinstance(content, str)
                    and _verified_prior_source_message(
                        plan, model_path, content, expected_model_revision)):
                continue
            if str(model_metadata.get("status", "")) == "ABSENT":
                integrity_omissions.append({
                    "kind": "source_explicit_absence", "path": model_path,
                    "message": message_index,
                    "reason": model_metadata.get("absence", "UNKNOWN"),
                })
                continue
            expected_model_revision = declared_revisions.get(model_path)
            if (expected_model_revision is None
                    or str(model_metadata.get("revision", "")) != str(expected_model_revision)):
                integrity_omissions.append({
                    "kind": "source_revision_mismatch", "path": model_path,
                    "message": message_index,
                })
                continue
            if model_source is None or not verify_model_source_window(
                    content, path=model_path, source=model_source):
                integrity_omissions.append({
                    "kind": "source_projection_bytes_mismatch" if model_source is not None
                    else "source_bytes_unavailable",
                    "path": model_path, "message": message_index,
                })
                continue
            model_ranges = model_metadata.get("ranges")
            if isinstance(model_ranges, list):
                model_range_values = tuple(
                    (int(row["start_line"]), int(row["end_line"]))
                    for row in model_ranges if isinstance(row, Mapping)
                    and type(row.get("start_line")) is int
                    and type(row.get("end_line")) is int
                )
                remember_ranges(model_path, model_range_values, message_index, content)
            continue
        metadata = parse_window(source_content) if isinstance(source_content, str) else None
        ranges = metadata.get("ranges") if isinstance(metadata, Mapping) else None
        path = metadata.get("path") if isinstance(metadata, Mapping) else None
        if isinstance(source_content, str) and isinstance(declared_revisions, Mapping):
            for candidate_path, revision in declared_revisions.items():
                prefixes = (
                    f"[Current source: {candidate_path}]\n",
                    f"[Working source: {candidate_path}]\n",
                )
                if not source_content.startswith(prefixes):
                    continue
                if _verified_prior_source_message(
                        plan, str(candidate_path), content, revision):
                    continue
                full_source = source_content.split("\n", 1)[1]
                if full_source.startswith("Coverage: COMPLETE FILE;"):
                    _coverage, newline, full_source = full_source.partition("\n")
                    if not newline:
                        full_source = ""
                known_source = source_map.get(str(candidate_path))
                # A bounded source window can follow the public source header.
                # Validate that framed body here: treating an invalid window as
                # absent would let later deferral hide a byte/revision failure.
                model_metadata = parse_model_source_window(full_source)
                if isinstance(model_metadata, Mapping):
                    model_path = str(model_metadata.get("path", "")).replace("\\", "/")
                    model_revision = str(model_metadata.get("revision", ""))
                    if model_path != str(candidate_path):
                        integrity_omissions.append({
                            "kind": "source_projection_path_mismatch",
                            "path": str(candidate_path), "message": message_index,
                        })
                    elif model_revision != str(revision):
                        integrity_omissions.append({
                            "kind": "source_revision_mismatch",
                            "path": str(candidate_path), "message": message_index,
                        })
                    elif not isinstance(known_source, str):
                        integrity_omissions.append({
                            "kind": "source_bytes_unavailable",
                            "path": str(candidate_path), "message": message_index,
                        })
                    elif not verify_model_source_window(
                            full_source, path=str(candidate_path), source=known_source):
                        integrity_omissions.append({
                            "kind": "source_projection_bytes_mismatch",
                            "path": str(candidate_path), "message": message_index,
                        })
                    else:
                        raw_ranges = model_metadata.get("ranges")
                        ranges = tuple(
                            (int(row["start_line"]), int(row["end_line"]))
                            for row in raw_ranges if isinstance(row, Mapping)
                            and type(row.get("start_line")) is int
                            and type(row.get("end_line")) is int
                        ) if isinstance(raw_ranges, list) else ()
                        if ranges:
                            remember_ranges(str(candidate_path), ranges, message_index, content)
                    continue
                # Preserve the checked path header; verify_window validates the framed body.
                source_header = source_content.split("\n", 1)[0]
                framed_source_window = f"{source_header}\n{full_source}"
                window_metadata = parse_window(full_source)
                if isinstance(window_metadata, Mapping):
                    window_path = str(window_metadata.get("path", "")).replace("\\", "/")
                    window_revision = str(window_metadata.get("revision", ""))
                    if window_path != str(candidate_path):
                        integrity_omissions.append({
                            "kind": "source_window_path_mismatch",
                            "path": str(candidate_path), "message": message_index,
                        })
                    elif window_revision != str(revision):
                        integrity_omissions.append({
                            "kind": "source_revision_mismatch",
                            "path": str(candidate_path), "message": message_index,
                        })
                    elif not isinstance(known_source, str):
                        integrity_omissions.append({
                            "kind": "source_bytes_unavailable",
                            "path": str(candidate_path), "message": message_index,
                        })
                    elif not verify_window(
                            framed_source_window, path=str(candidate_path), source=known_source):
                        integrity_omissions.append({
                            "kind": "source_range_bytes_mismatch",
                            "path": str(candidate_path), "message": message_index,
                            "declared_revision": str(revision),
                            "observed_revision": window_revision,
                        })
                    else:
                        raw_ranges = window_metadata.get("ranges")
                        ranges = tuple(
                            (int(row["start_line"]), int(row["end_line"]))
                            for row in raw_ranges if isinstance(row, Mapping)
                            and type(row.get("start_line")) is int
                            and type(row.get("end_line")) is int
                        ) if isinstance(raw_ranges, list) else ()
                        if ranges:
                            remember_ranges(str(candidate_path), ranges, message_index, content)
                    continue
                source_body, separator, range_trailer = full_source.rpartition("\nCoverage: lines ")
                trailer_match = re.fullmatch(
                    r"([0-9]+)-([0-9]+), columns ([0-9]+)-([0-9]+); "
                    r"current bytes are delivered for this range\.", range_trailer)
                if separator and trailer_match is not None and full_source != known_source:
                    start, end, first_column, last_column = map(int, trailer_match.groups())
                    known_lines = known_source.splitlines(keepends=True) if known_source is not None else []
                    # F4's 0-0 columns mean complete selected lines. Validate
                    # the exact revision/range bytes before accepting framing.
                    expected_range = (
                        "".join(known_lines[start - 1:end])
                        if 1 <= start <= end <= len(known_lines) else ""
                    )
                    exact_range = source_body == expected_range
                    if (expected_range and not expected_range.endswith(("\n", "\r"))
                            and source_body == expected_range + "\n"):
                        # The final newline separates exact no-newline source bytes
                        # from the coverage trailer added by the pin renderer.
                        exact_range = True
                    if (expected_range.endswith(("\n", "\r"))
                            and source_body + "\n" == expected_range):
                        # rpartition consumes the LF that separates a newline-
                        # terminated source range from its coverage trailer.
                        exact_range = True
                    if (known_source is not None
                            and source_revision(known_source) == str(revision)
                            and first_column == last_column == 0
                            and 1 <= start <= end <= len(known_lines)
                            and exact_range):
                        remember_ranges(str(candidate_path), ((start, end),), message_index, content)
                    else:
                        integrity_omissions.append({
                            "kind": "source_range_bytes_mismatch", "path": str(candidate_path),
                            "message": message_index,
                            "declared_revision": str(revision),
                            "known_source_revision": (
                                source_revision(known_source)
                                if isinstance(known_source, str) else None
                            ),
                            "expected_range_sha256": (
                                hashlib.sha256(expected_range.encode("utf-8")).hexdigest()
                                if expected_range else None
                            ),
                            "observed_range_sha256": hashlib.sha256(
                                source_body.encode("utf-8")).hexdigest(),
                            "expected_range_bytes": len(expected_range.encode("utf-8")),
                            "observed_range_bytes": len(source_body.encode("utf-8")),
                        })
                    continue
                if known_source is not None and full_source != known_source:
                    integrity_omissions.append({
                        "kind": "source_bytes_mismatch", "path": str(candidate_path),
                        "message": message_index,
                    })
                    continue
                if source_revision(full_source) != str(revision):
                    integrity_omissions.append({
                        "kind": "source_revision_mismatch", "path": str(candidate_path),
                        "message": message_index,
                    })
                    continue
                line_count = len(full_source.splitlines(keepends=True))
                remember_ranges(
                    str(candidate_path),
                    ((1, line_count) if line_count else (1, 0),),
                    message_index,
                    content,
                )
                source_map.setdefault(str(candidate_path), full_source)
                break
        if not isinstance(path, str) or not isinstance(ranges, list):
            continue
        source = source_map.get(path)
        expected_revision = declared_revisions.get(path)
        if source is None:
            integrity_omissions.append({
                "kind": "source_bytes_unavailable", "path": path,
                "message": message_index,
            })
            continue
        if expected_revision is None or source_revision(source) != str(expected_revision):
            integrity_omissions.append({
                "kind": "source_revision_mismatch", "path": path,
                "message": message_index,
            })
            continue
        window_for_validation = content
        if not content.splitlines() or _HEADER.match(content.splitlines()[0]) is None:
            # The standalone source-window renderer is also used as a message
            # body without the optional Current/Working source wrapper.
            window_for_validation = f"[Current source: {path}]\n{content}"
        if not verify_window(window_for_validation, path=path, source=source):
            integrity_omissions.append({
                "kind": "source_window_bytes_mismatch", "path": path,
                "message": message_index,
            })
            continue
        window_range_values = tuple(
            (int(row["start_line"]), int(row["end_line"]))
            for row in ranges
            if isinstance(row, Mapping)
            and type(row.get("start_line")) is int
            and type(row.get("end_line")) is int
        )
        remember_ranges(path, window_range_values, message_index, content)
    # A retained capture can be a generated user row. Only its certified
    # physical carrier has native read-page authority in that role.
    # A ranged read nested in a whole-file carrier shares its message index, so
    # keep every witness per index; any one that validates the page accepts it.
    capture_by_index: dict[int, list[CarrierWitness]] = {}
    for captured in verified_capture_witnesses:
        if captured.mode == "FULL":
            capture_by_index.setdefault(captured.message_index, []).append(captured)
    for message_index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            continue
        candidates: tuple[CarrierWitness | None, ...] = (None,)
        if str(message.get("role", "")) != "tool":
            indexed = capture_by_index.get(message_index, [])
            if (not indexed or message.get("role") != "user"
                    or message_index >= len(wire_messages) or wire_messages[message_index] != message):
                continue
            candidates = tuple(indexed)
        read_page = None
        for witness in candidates:
            read_page = _read_page_source_range(
                message.get("content"), source_map, declared_revisions, witness=witness,
            )
            if read_page is not None:
                break
        if read_page is not None:
            read_path, read_range, source_from_page = read_page
            if source_from_page is not None:
                source_map[read_path] = source_from_page
            remember_ranges(read_path, (read_range,), message_index,
                            str(message.get("content", "")))
    proofs_by_path: dict[str, list[dict[str, object]]] = {}
    if authorization_verified:
        for path, records in range_records_by_path.items():
            source = source_map.get(path)
            if source is None:
                continue
            raw = source.encode("utf-8")
            lines = source.splitlines(keepends=True)
            try:
                handle = content_handle(
                    path, raw, workspace_scope=workspace_scope,
                    workspace_generation=workspace_generation,
                )
            except (TypeError, ValueError):
                integrity_omissions.append({"kind": "delivery_proof_handle", "path": path})
                continue
            for (start_line, end_line), location, message_content in records:
                if not (1 <= start_line <= end_line <= len(lines)):
                    integrity_omissions.append({
                        "kind": "delivery_range_invalid", "path": path,
                        "range": [start_line, end_line],
                    })
                    continue
                if location is None:
                    integrity_omissions.append({
                        "kind": "final_message_location_unavailable", "path": path,
                        "range": [start_line, end_line],
                    })
                    continue
                byte_start = sum(len(item.encode("utf-8")) for item in lines[:start_line - 1])
                exact = b"".join(item.encode("utf-8") for item in lines[start_line - 1:end_line])
                byte_end = byte_start + len(exact)
                key = ReadKey(
                    path, workspace_scope, handle.content_digest,
                    byte_start, byte_end, handle.decoding,
                    handle.presentation_version, workspace_generation,
                )
                try:
                    proof = proof_for_serialized_request(
                        key, exact, wire_bytes,
                        request_id=context_digest,
                        final_message_context=message_content,
                        expected_message_location=location,
                        context_digest=context_digest,
                        submitted_http_bytes=wire_bytes if payload_is_http else None,
                    )
                except (TypeError, UnicodeError, ValueError):
                    integrity_omissions.append({
                        "kind": "delivery_proof_bytes", "path": path,
                        "range": [start_line, end_line],
                    })
                    continue
                proofs_by_path.setdefault(path, []).append(proof.as_dict())
    selected_paths = {
        str(item.get("path"))
        for item in plan.get("units", ())
        if isinstance(item, Mapping) and str(item.get("path", "")).strip()
    }
    proof_failures = [
        omission for omission in integrity_omissions
        if not str(omission.get("path", "")).strip()
        or str(omission.get("path", "")) in selected_paths
    ]
    raw_dropped_paths = plan.get("dropped_source_paths", ())
    dropped_paths = _normalized_deferred_paths(
        raw_dropped_paths
        if isinstance(raw_dropped_paths, Sequence)
        and not isinstance(raw_dropped_paths, (str, bytes, bytearray))
        else ()
    )
    declared_paths = plan.get("paths", ())
    declared_paths = {
        str(path).replace("\\\\", "/") for path in declared_paths
    } if isinstance(declared_paths, Sequence) and not isinstance(
        declared_paths, (str, bytes, bytearray)
    ) else set()
    revisions_value = plan.get("revisions", {})
    revision_paths = {
        str(path).replace("\\\\", "/") for path in revisions_value
    } if isinstance(revisions_value, Mapping) else set()
    if dropped_paths and (
            set(dropped_paths) & (selected_paths | declared_paths | revision_paths)
            or _dropped_source_claim_visible(messages, dropped_paths)):
        proof_failures.append({"kind": "dropped_source_claim_still_visible"})
    selected_deferred_paths = set(deferred_paths) & selected_paths
    if deferred_paths and not deferred_notice_verified:
        proof_failures.append({
            "kind": "deferred_source_notice_unverified",
            "paths": list(deferred_paths),
            "notice_present": bool(exact_notice),
            "read_tool_available": wire_read_tool_available,
        })
    unselected_deferred_paths = set(deferred_paths) - selected_paths
    if unselected_deferred_paths:
        proof_failures.append({
            "kind": "deferred_source_path_unselected",
            "paths": sorted(unselected_deferred_paths),
        })
    if not authorization_verified:
        proof_failures.append({
            "kind": "workspace_authorization_unverified",
            "status": "UNVERIFIED",
        })
    for path in selected_paths:
        expected_proofs = range_records_by_path.get(path, ())
        actual_proofs = proofs_by_path.get(path, ())
        if path not in selected_deferred_paths and not expected_proofs:
            proof_failures.append({
                "kind": "final_wire_proof_missing",
                "path": path,
                "expected": 1,
                "actual": 0,
            })
        elif path not in selected_deferred_paths and len(actual_proofs) < len(expected_proofs):
            proof_failures.append({
                "kind": "final_wire_proof_incomplete",
                "path": path,
                "expected": len(expected_proofs),
                "actual": len(actual_proofs),
            })
        path_source = source_map.get(path)
        if (path not in selected_deferred_paths and expected_proofs
                and isinstance(path_source, str) and path_source.strip()):
            # Exact bytes are necessary, not sufficient: a window whose every
            # delivered line is whitespace (J857: blank line 22 of 599) carries
            # no code, so it can never complete delivery of a non-empty file.
            path_lines = path_source.splitlines(keepends=True)
            delivered_text = "".join(
                "".join(path_lines[start - 1:end])
                for (start, end), _location, _content in expected_proofs
                if 1 <= start <= end <= len(path_lines)
            )
            if not delivered_text.strip():
                proof_failures.append({
                    "kind": "source_body_blank",
                    "path": path,
                    "ranges": [[start, end] for (start, end), _l, _c in expected_proofs],
                })
    proof_failure = bool(proof_failures)
    receipt = record_final_source_delivery(
        plan,
        ranges_by_path,
        payload_revision=context_digest,
        context_digest=context_digest,
        submitted_http_bytes_digest=submitted_http_bytes_digest,
        wire_proof_verified=not proof_failure,
        wire_failure_reason=(
            "final message location, revision, range, byte, or authorization proof failed"
            if proof_failure else ""
        ),
    )
    receipt["submitted_payload_hash"] = context_digest
    receipt["proof_status"] = "FAILED" if proof_failure else "VERIFIED"
    if dropped_paths and not selected_paths and not proof_failure and receipt.get("status") == "UNKNOWN":
        receipt["status"] = "COMPLETE"
        receipt["dropped_source_claims_verified"] = True
    if (isinstance(plan.get("working_set_omitted_paths"), list)
            and not selected_paths and not declared_paths and not revision_paths
            and not deferred_paths and not proof_failure and authorization_verified
            and receipt.get("status") == "UNKNOWN"):
        receipt["status"] = "COMPLETE"
        receipt["working_set_omitted_paths"] = plan["working_set_omitted_paths"]
    if (plan.get("new_output_target") and not selected_paths and not declared_paths
            and not revision_paths and not deferred_paths and not proof_failure
            and receipt.get("status") == "UNKNOWN"):
        receipt["status"] = "COMPLETE"
        receipt["new_output_without_source"] = True
    if (plan.get("scope_source") == "discovery"
            and plan.get("read_only_empty_scope") is True
            and not selected_paths and not declared_paths and not revision_paths
            and not deferred_paths and not proof_failure and authorization_verified
            and receipt.get("status") == "UNKNOWN"):
        read_receipts = plan.get("read_source_receipts", {})
        read_sources_verified = (
            isinstance(read_receipts, Mapping)
            and set(source_map) == set(read_receipts)
            and all(
                isinstance(receipt, Mapping)
                and isinstance(receipt.get("revision"), str)
                and isinstance(receipt.get("reference"), str)
                and bool(receipt["reference"].strip())
                and source_revision(source_map[path]) == receipt["revision"]
                for path, receipt in read_receipts.items()
                if isinstance(path, str) and isinstance(source_map.get(path), str)
            )
            and all(isinstance(path, str) and isinstance(source, str)
                    for path, source in source_map.items())
        )
        if read_sources_verified:
            receipt["status"] = "COMPLETE"
            receipt["empty_discovery_scope_verified"] = True
            receipt["read_source_receipts"] = copy.deepcopy(dict(read_receipts))
    receipt["context_digest"] = context_digest
    receipt["submitted_http_bytes_digest"] = submitted_http_bytes_digest or "UNVERIFIED"
    receipt["workspace_authorization"] = {
        "scope": workspace_scope or "UNKNOWN",
        "generation": workspace_generation or "UNKNOWN",
        "status": "VERIFIED" if authorization_verified else "UNVERIFIED",
    }
    receipt["final_message_locations"] = {
        path: tuple(locations) for path, locations in locations_by_path.items()
    }
    receipt["delivery_proofs"] = proofs_by_path
    receipt["proof_failures"] = copy.deepcopy(proof_failures)
    if integrity_omissions:
        receipt["integrity_omissions"] = integrity_omissions
    if isinstance(plan, dict):
        plan["delivery_proofs"] = copy.deepcopy(proofs_by_path)
        plan["proof_failures"] = copy.deepcopy(proof_failures)
        plan["integrity_omissions"] = copy.deepcopy(integrity_omissions)
        plan["context_digest"] = context_digest
        plan["submitted_http_bytes_digest"] = submitted_http_bytes_digest or "UNVERIFIED"
        plan["proof_status"] = receipt["proof_status"]
    revisions = plan.get("revisions", {})
    for path, result in receipt.get("paths", {}).items():
        if not isinstance(result, dict):
            continue
        result["revision"] = revisions.get(path, "UNKNOWN") if isinstance(revisions, Mapping) else "UNKNOWN"
        result["ranges"] = [list(item) for item in ranges_by_path.get(path, ())]
        result["workspace_authorization"] = receipt["workspace_authorization"]
        result["final_message_locations"] = tuple(locations_by_path.get(path, ()))
        result["proof_status"] = receipt["proof_status"]
    verified_deferred_paths = _apply_deferred_delivery_status(
        plan, receipt, deferred_paths, selected_paths,
        notice_verified=deferred_notice_verified,
    )
    receipt["deferred_paths"] = list(verified_deferred_paths)
    # The plan's declared deferral set, independent of proof status: any proof
    # failure empties ``deferred_paths`` above, yet a page the notice declares
    # deferred on this wire is not lost. The post-owner reconciliation folds
    # this set in only when the notice is actually on the wire.
    receipt["declared_deferred_paths"] = list(deferred_paths)
    receipt["deferred_notice_verified"] = deferred_notice_verified
    receipt["read_tool_available"] = wire_read_tool_available
    if isinstance(plan, dict):
        plan["submitted_payload_hash"] = receipt["submitted_payload_hash"]
    if isinstance(plan, dict):
        plan["final_delivery_status"] = receipt["status"]
    return receipt


def _ensure_target_unit(plan: dict[str, object], path: str,
                        reservation: Mapping[str, object]) -> None:
    """Give the target a required unit when the closure planner selected none.

    Without one, a fully delivered and byte-proven target could never be
    COMPLETE (``selected_units == 0``).  The unit is the host's own source
    reservation span, so no second planner or parser is introduced.
    """
    paths = plan.get("paths")
    if not isinstance(paths, (list, tuple)) or path not in [str(item) for item in paths]:
        return
    units = plan.get("units")
    if not isinstance(units, list):
        return
    if any(isinstance(unit, Mapping) and str(unit.get("path")) == path for unit in units):
        return
    lines = [int(line) for line in reservation.get("selected_lines", ()) or ()
             if isinstance(line, int) and line >= 1]
    if reservation.get("path") != path:
        return
    if not lines:
        # No source bytes fit behind the mandatory envelope. Keep an obligation
        # for the nonempty target so its revision-bound read route can be proved;
        # an empty selection must never turn into an unselected deferred path.
        total = reservation.get("total_lines")
        if (type(total) is not int or total < 1
                or reservation.get("revision") != plan.get("revisions", {}).get(path)):
            return
        lines = [1, total]
    units.append({
        "path": path, "start_line": min(lines), "end_line": max(lines),
        "role": "target_reservation", "reason": "source_reservation", "priority": 1,
        "handle": f"unit:target-reservation:{min(lines)}-{max(lines)}",
    })


# Panels the request diet sheds before operational evidence.  The target body
# is sized as if they were absent: it is reserved first and the diet then
# trims these panels to fit, never the other way round.
_PANELS_YIELDING_TO_TARGET = frozenset({
    "history_ledger", "passive_conclusions", "coordination_ledger",
    "get_sure_state", "environment_state", "ship_tree",
})


_OPTIONAL_BUDGET_SECTIONS = frozenset({
    "optional", "advice", "playbook", "history", "history_ledger", "diagnostic", "scratch",
})


def _is_optional_panel(message: object) -> bool:
    """An explicitly optional message or a panel the diet sheds first."""
    if not isinstance(message, Mapping) or message.get("role") in {"system", "developer", "tool"} \
            or message.get("tool_calls"):
        return False
    explicit = str(message.get("_request_budget_section") or "").strip().lower()
    if explicit:
        return explicit in _OPTIONAL_BUDGET_SECTIONS
    from kernel_request_diet import section_name
    return section_name(message) in _PANELS_YIELDING_TO_TARGET


def _yields_to_required_source(message: object) -> bool:
    """True for content the target source body is allocated ahead of."""
    if not isinstance(message, Mapping) or message.get("role") == "tool" \
            or message.get("tool_calls"):
        return False
    from kernel_request_diet import section_name, source_window_path
    content = str(message.get("content") or "")
    if source_window_path(content) is not None:
        # Another path's bounded window (the target's own message is excluded
        # by the caller); connected excerpts never starve the target body.
        return True
    return section_name(message) in _PANELS_YIELDING_TO_TARGET


def _window_has_nonblank_source_body(content: object) -> bool:
    """A valid range can still carry no code when every delivered line is blank."""
    if not isinstance(content, str):
        return False
    metadata = parse_window(content)
    if metadata is not None:
        return any(text.strip() for _row, text in _window_segments(content, metadata))
    model_metadata = parse_model_source_window(content)
    if model_metadata is None:
        return False
    return any(text.strip() for _row, text in _model_window_segments(content, model_metadata))


def record_deferred_source_paths(
        plan: dict[str, object], messages: list[dict[str, object]],
        paths: Sequence[object],
) -> tuple[str, ...]:
    """Keep selected-path deferrals and their canonical read notice in sync."""
    requested = _normalized_deferred_paths(paths)
    raw_units = plan.get("units", ())
    units = (
        raw_units if isinstance(raw_units, Sequence)
        and not isinstance(raw_units, (str, bytes, bytearray)) else ()
    )
    selected_paths = {
        normalized[0]
        for unit in units if isinstance(unit, Mapping)
        and (normalized := _normalized_deferred_paths((unit.get("path", ""),)))
    }
    deferred = tuple(path for path in requested if path in selected_paths)
    if not deferred:
        return ()

    current = plan.get("deferred_paths", ())
    existing = (
        current if isinstance(current, Sequence)
        and not isinstance(current, (str, bytes, bytearray)) else ()
    )
    combined = _normalized_deferred_paths((*existing, *deferred))
    plan["deferred_paths"] = list(combined)
    upsert_deferred_source_notice(messages, combined)
    return deferred


def settle_blank_source_windows(
        plan: dict[str, object], messages: list[dict[str, object]],
) -> tuple[str, ...]:
    """Replace blank-only source messages with the existing verified read route."""
    source_indices: dict[str, list[int]] = {}
    blank_indices: dict[str, list[int]] = {}
    nonblank_paths: set[str] = set()
    for index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str):
            continue

        model_metadata = parse_model_source_window(content)
        window_metadata = parse_window(content)
        if model_metadata is not None and model_metadata.get("status") != "ABSENT":
            path = str(model_metadata.get("path", "")).replace("\\", "/").strip()
            segments = _model_window_segments(content, model_metadata)
            if not path or not segments:
                continue
            body = "".join(text for _row, text in segments)
        elif window_metadata is not None:
            path = str(window_metadata.get("path", "")).replace("\\", "/").strip()
            segments = _window_segments(content, window_metadata)
            if not path or not segments:
                continue
            body = "".join(text for _row, text in segments)
        else:
            lines = content.splitlines()
            header = _HEADER.match(lines[0] if lines else "")
            if header is None:
                continue
            path = header.group(1).replace("\\", "/").strip()
            _header, separator, body = content.partition("\n")
            if not separator:
                body = ""
            if body.startswith("Coverage: COMPLETE FILE;"):
                _coverage, newline, body = body.partition("\n")
                if not newline:
                    body = ""

        if not path:
            continue
        source_indices.setdefault(path, []).append(index)
        if body.strip():
            nonblank_paths.add(path)
        else:
            blank_indices.setdefault(path, []).append(index)

    blank_paths = tuple(
        path for path in source_indices if path not in nonblank_paths
    )
    removal_indices = {
        index for indices in blank_indices.values() for index in indices
    }
    if not removal_indices:
        return ()

    selected_paths = {
        normalized[0]
        for unit in plan.get("units", ())
        if isinstance(unit, Mapping)
        and (normalized := _normalized_deferred_paths((unit.get("path", ""),)))
    }
    messages[:] = [
        message for index, message in enumerate(messages)
        if index not in removal_indices
    ]
    deferred = tuple(path for path in blank_paths if path in selected_paths)
    return record_deferred_source_paths(plan, messages, deferred)


@profiled_function_span("request_source_windowing")
def _window_path_messages(
        messages: list[dict[str, object]], runtime: object, *, path: str, source: str,
        max_request_bytes: int, tools: Sequence[object], changed_paths: list[str],
        is_target: bool, source_fit: SourceFit | None = None,
) -> None:
    lines = (source_fit.blob(source).lines if source_fit is not None
             else source.splitlines(keepends=True))
    expected_prefixes = (
        f"[Current source: {path}]\n", f"[Working source: {path}]\n",
    )
    full_candidates = {
        prefix + source for prefix in expected_prefixes
    }
    scope_lines = len(lines)
    if getattr(runtime, "working_source_scope", False):
        full_candidates.update(
            prefix + f"Coverage: COMPLETE FILE; lines {1 if scope_lines else 0}-{scope_lines} of {scope_lines}; nothing omitted.\n" + source
            for prefix in expected_prefixes
        )
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        is_full_source = isinstance(content, str) and content in full_candidates
        is_valid_window = (
            isinstance(content, str)
            and is_source_window(content)
            and verify_window(content, path=path, source=source)
        )
        is_valid_model_window = (
            isinstance(content, str)
            and parse_model_source_window(content) is not None
            and verify_model_source_window(content, path=path, source=source)
        )
        if not is_full_source and not is_valid_window and not is_valid_model_window:
            continue
        non_source = {
            "messages": [item for item in messages
                         if item is not message
                         and not (is_target and _yields_to_required_source(item))],
            "tools": list(tools),
        }
        non_source_bytes = len(json.dumps(non_source).encode())
        available = max(_MIN_WINDOW_CHARS, int(max_request_bytes) - non_source_bytes - 768)
        # Preserve an exact full carrier when it fits; wrapping it adds bytes
        # and can make repeated connected-source acquisition non-idempotent.
        if is_full_source and len(content.encode("utf-8")) <= min(12_000, available):
            continue
        if (is_valid_window or is_valid_model_window) \
                and len(str(content).encode("utf-8")) <= available:
            metadata = (
                parse_window(content) if is_valid_window
                else parse_model_source_window(content)
            )
            partial = isinstance(metadata, Mapping) and (
                metadata.get("omitted_lines") is True
                or metadata.get("status") == "CONTINUATION_AVAILABLE"
            )
            has_body = _window_has_nonblank_source_body(content)
            if has_body and (not partial or available <= len(str(content).encode("utf-8")) + 128):
                continue
        rendered = bound_source_message(
            str(content), path=path, source=source, runtime=runtime,
            max_chars=min(12_000, available), is_target=is_target, source_fit=source_fit,
        )
        if rendered != content:
            message["content"] = rendered
            changed_paths.append(path)


# =============================================================== host site facts (P2 / P3)

SITE_FACTS_ENV = "STATEFRAME_SITE_FACTS"
INVENTORY_HEADER = "[LITERAL SITE INVENTORY"
ENTRY_HEADER = "[ENTRY SYMBOL VERIFICATION"
MODULE_HEAD_HEADER = "[MODULE HEAD"
IMPORT_FACT_HEADER = "[IMPORT GRAPH FACT"
OWNER_COORDS_HEADER = "[SOURCE OWNER COORDINATES"
_MAX_TOKENS = 8
_MAX_SITES = 40
_MAX_RENDERED_SITES = 20
_MAX_LITERAL_ANCHORS = 12
_MAX_FILE_BYTES = 2_000_000
_MAX_EDITABLE_FILES = 16
_MODULE_HEAD_MAX_LINES = 120
_MODULE_HEAD_ROWS = 30
_MODULE_HEAD_TRIGGER = re.compile(
    r"\b(?:import(?:s|ed|ing)?|modules?|defaults?|engines?)\b", re.IGNORECASE)
_COMMENT_PREFIXES = ("#", "//", "/*", "* ", "<!--", "--")
_QUOTED = re.compile(r"(['\"`])([^'\"`\n]{3,80})\1")
_SLASH_DIGIT = re.compile(
    r"(?<![\w/.:-])([A-Za-z][A-Za-z0-9.]*(?:[/-][A-Za-z0-9.]+)+|[A-Za-z][A-Za-z_]*\d[A-Za-z0-9_]*)"
    r"(?![\w/-])")
_CODE_IDENT = re.compile(
    r"(?<![\w.])((?:[A-Za-z_$][A-Za-z0-9_$]*\.)*"
    r"[A-Za-z_$][A-Za-z0-9_$]*)"
    r"(?![\w.])")
_CALL_NAME = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_WORD = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")


def _code_identifier(value: str) -> bool:
    terminal = value.rsplit(".", 1)[-1]
    return "." in value or "_" in terminal or bool(re.search(r"[a-z][A-Z]", terminal))
_TEST_PATH = re.compile(
    r"(?:^|/)(?:tests?|__tests__|specs?)/|(?:^|/)test_[^/]*$|_test\.[A-Za-z]+$"
    r"|\.(?:spec|test)\.[A-Za-z]+$|(?:^|/)conftest\.py$")
_FORBIDDEN_PARTS = frozenset({"grader", "graders", "gold", "private", "hidden", "hidden_tests",
                              "backups", "evaluator"})
_SENTINEL_SYMBOLS = frozenset({"__multi_file__", "feature_behavior"})
_WORD_STOPWORDS = frozenset({
    "that", "this", "with", "from", "into", "when", "then", "than", "them", "they", "their",
    "there", "these", "those", "have", "been", "were", "will", "would", "should", "could",
    "must", "only", "each", "every", "also", "after", "before", "about", "other", "which",
    "while", "where", "what", "does", "done", "make", "made", "uses", "used", "using",
    "file", "files", "line", "lines", "code", "test", "tests", "task", "ticket", "change",
    "changes", "import", "imports", "module", "modules", "default", "defaults", "value",
    "values", "first", "still", "true", "false", "none", "self", "return", "returns",
})


def site_facts_mode(environ: Mapping[str, str] | None = None) -> str:
    """``STATEFRAME_SITE_FACTS`` (default ``on``; ``off`` restores the pre-P2 window)."""
    values = os.environ if environ is None else environ
    value = str(values.get(SITE_FACTS_ENV, "on") or "on").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{SITE_FACTS_ENV} must be off or on")
    return value


@dataclass(frozen=True)
class Site:
    path: str
    line: int
    text: str
    enclosing: str
    token: str
    role: str = "executable"
    language: str = "unknown"
    revision: str = ""
    symbol_name: str = ""
    symbol_owner: str = ""
    symbol_start_line: int = 0
    symbol_end_line: int = 0


def _is_comment(line: str) -> bool:
    return line.strip().startswith(_COMMENT_PREFIXES)


def _python_docstring_lines(source: str) -> frozenset[int]:
    """Return docstring lines so prose is not counted as executable use."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return frozenset()
    lines: set[int] = set()
    scopes = [tree, *[node for node in ast.walk(tree)
                      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]]
    for scope in scopes:
        body = getattr(scope, "body", ())
        if not body:
            continue
        first = body[0]
        value = getattr(first, "value", None)
        if isinstance(first, ast.Expr) and isinstance(value, ast.Constant) and isinstance(value.value, str):
            start = int(getattr(first, "lineno", 0) or 0)
            end = int(getattr(first, "end_lineno", start) or start)
            lines.update(range(start, end + 1))
    return frozenset(lines)


def _site_role(text: str, line: int, docstring_lines: frozenset[int]) -> str:
    if _is_comment(text):
        return "comment"
    if line in docstring_lines:
        return "docstring"
    return "executable"


def _looks_like_path(token: str) -> bool:
    return token.count("/") >= 2 or bool(re.search(r"/[^/]*\.[A-Za-z]{1,5}$", token))


def _literal_candidates(text: str) -> list[tuple[str, str]]:
    """(query, original) pairs in first-appearance order."""
    rows: list[tuple[int, str, str]] = []
    for match in _QUOTED.finditer(text):
        value = match.group(2).strip()
        if re.search(r"[A-Za-z0-9]", value) and not _looks_like_path(value):
            rows.append((match.start(), value, value))
    for match in _SLASH_DIGIT.finditer(text):
        raw = match.group(1).strip(".")
        if _looks_like_path(raw):
            continue
        query = raw.replace("/", "").replace("-", "").lower() if re.search(r"[/-]", raw) else raw
        if len(query) >= 4 and re.search(r"[A-Za-z]", query):
            rows.append((match.start(), query, raw))
    for match in _CODE_IDENT.finditer(text):
        value = match.group(1)
        if len(value.rsplit(".", 1)[-1].strip("_")) >= 4 and _code_identifier(value):
            rows.append((match.start(), value, value))
    rows.sort(key=lambda row: row[0])
    return [(query, original) for _, query, original in rows]


def literal_tokens(ticket: str, focus: str = "", *,
                   exclude: Sequence[str] = ()) -> tuple[str, ...]:
    """Grep queries for the literals in Task/Focus text (deduplicated, bounded).

    Quoted strings, code-shaped identifiers (snake_case, camelCase,
    qualified/dotted names,
    UPPER_CASE) and tokens containing digits or slashes; ``/`` and ``-`` are
    removed and the token lower-cased when present (``HTTP/2`` -> ``http2``).
    Plain English words are never literals.
    """
    excluded = {str(item).casefold() for item in exclude if item}
    excluded.update(str(item).rsplit(".", 1)[-1].casefold() for item in exclude if item)
    seen: set[str] = set()
    result: list[str] = []
    for query, _original in _literal_candidates(f"{ticket}\n{focus}"):
        key = query.casefold()
        if key in seen or key in excluded or key in _WORD_STOPWORDS:
            continue
        seen.add(key)
        result.append(query)
        if len(result) >= _MAX_TOKENS:
            break
    return tuple(result)


def _token_origins(ticket: str, focus: str = "") -> dict[str, str]:
    origins: dict[str, str] = {}
    for query, original in _literal_candidates(f"{ticket}\n{focus}"):
        if query != original:
            origins.setdefault(query, original)
    return origins


@functools.lru_cache(maxsize=256)
def _literal_pattern_cached(token: str, original: str) -> re.Pattern[str]:
    alternatives = [re.escape(token)]
    if original and original != token:
        alternatives.append(re.escape(original))
    terminal = token.rsplit(".", 1)[-1]
    if "." in token and terminal != token:
        # A qualified ticket identity remains the emitted query, while its
        # terminal definition/call is still resolvable in ordinary imports.
        alternatives.append(re.escape(terminal))
    return re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(alternatives) + r")(?![A-Za-z0-9_])",
                      re.IGNORECASE)


def _literal_pattern(token: str, original: str = "") -> re.Pattern[str]:
    return _literal_pattern_cached(token, original)


def entry_symbol(runtime: object) -> str:
    """The task row's declared entry symbol (``fn``), or "" when none/sentinel."""
    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    values: list[object] = [getattr(owner, "fn", None)]
    if isinstance(row, Mapping):
        values.extend(row.get(key) for key in ("fn", "symbol", "symbol_name", "target_fn",
                                               "localized_symbol"))
        entry = row.get("entry")
        if isinstance(entry, Mapping):
            values.append(entry.get("fn"))
    for value in values:
        text = str(value or "").strip()
        if (text and text not in _SENTINEL_SYMBOLS
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", text)):
            return text
    return ""


def _declared_path_values(runtime: object, target: str | None) -> list[object]:
    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    values: list[object] = []
    if target:
        values.append(target)
    from kernel_edit_affordance import frame_edit_contract
    contract = frame_edit_contract(runtime)
    if isinstance(contract, Mapping):
        authority = contract.get("edit_authority")
        for scope in (authority, contract):
            if isinstance(scope, Mapping):
                raw = scope.get("editable_paths", ())
                if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                    values.extend(raw)
    if isinstance(row, Mapping):
        for key in ("editable_paths", "target_files", "files", "source_paths", "entrypoints"):
            value = row.get(key)
            if isinstance(value, Mapping):
                values.extend(value.keys())
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                values.extend(
                    item.get("path") if isinstance(item, Mapping) else item
                    for item in value
                )
        entry = row.get("entry")
        if isinstance(entry, Mapping):
            values.append(entry.get("path"))
    return values


_PathResult = TypeVar("_PathResult")


def path_inputs(values: Sequence[object]) -> tuple[str, ...]:
    """Snapshot mutable declarations by value before consulting a projection."""
    return tuple(value if type(value) is str else str(value or "") for value in values)


def _path_text(value: str) -> str:
    return value.strip().replace("\\", "/")


class WorkspacePathFacts:
    """Derived path facts of a fenced workspace, with separate scope policies."""

    def __init__(self, root: Path, tree: Directory, epoch: bytes):
        self.root = root
        self.tree = tree
        self.epoch = epoch
        self.text = functools.lru_cache(maxsize=16_384)(_path_text)
        self._scopes: dict[str, tuple[tuple[object, ...], object]] = {}
        self._indexed_paths: dict[Path, tuple[Path, Entry] | None] = {}
        self._page: tuple[tuple[str, ...], tuple[str, ...], dict[str, bool]] | None = None

    def scope(self, policy: str, inputs: tuple[object, ...],
              build: Callable[[], _PathResult]) -> _PathResult:
        cached = self._scopes.get(policy)
        if cached is not None and cached[0] == inputs:
            return cast(_PathResult, cached[1])
        result = build()
        self._scopes[policy] = (inputs, result)
        return result

    def indexed_path(self, relative: Path) -> tuple[Path, Entry] | None:
        """Follow only paths whose full resolution is covered by the tree."""
        # Cache only within the pinned generation, including misses.
        if relative in self._indexed_paths:
            return self._indexed_paths[relative]
        result = self._walk_indexed_path(relative)
        if len(self._indexed_paths) >= 128:
            self._indexed_paths.clear()
        self._indexed_paths[relative] = result
        return result

    def _walk_indexed_path(self, relative: Path) -> tuple[Path, Entry] | None:
        from kernel_workspace_tree import Directory, Symlink, lookup

        for _ in range(40):
            node = self.tree
            parts = relative.parts
            for index, part in enumerate(parts):
                if not isinstance(node, Directory) or "\x00" in part or part == "/":
                    return None
                if part == "..":
                    if index == 0:
                        return None
                    relative = Path(*parts[:index - 1], *parts[index + 1:])
                    break
                node = lookup(node, (os.fsencode(part),))
                if node is None:
                    return None
                if isinstance(node, Symlink):
                    target = Path(os.fsdecode(node.target))
                    if target.is_absolute():
                        if not target.is_relative_to(self.root):
                            return None
                        target = target.relative_to(self.root)
                    else:
                        target = Path(*parts[:index]) / target
                    relative = target.joinpath(*parts[index + 1:])
                    break
            else:
                return relative, node
        return None

    def contained_path(self, path: Path) -> str:
        if path.is_absolute():
            if path.is_relative_to(self.root):
                relative = path.relative_to(self.root)
            else:
                return path.resolve().relative_to(self.root).as_posix()
        else:
            relative = path
        indexed = self.indexed_path(relative)
        if indexed is not None:
            return indexed[0].as_posix()
        # Missing/filtered entries and links use the live containment check.
        return (self.root / relative).resolve().relative_to(self.root).as_posix()

    def page(self, names: tuple[str, ...]) -> tuple[str, ...]:
        from kernel_workspace_tree import File

        if self._page is not None and self._page[0] is names:
            _, page, live_checks = self._page
            if all(_eligible_editable_path(self.root, path) == eligible
                   for path, eligible in live_checks.items()):
                return page
        live_checks = {}

        def eligible(relative: str) -> bool:
            indexed = self.indexed_path(Path(relative))
            if indexed is not None:
                return isinstance(indexed[1], File)
            # Alias referents can depend on paths beyond the observed tree.
            live_checks[relative] = _eligible_editable_path(self.root, relative)
            return live_checks[relative]

        result = _first_editable_page(names, eligible)
        self._page = (names, result, live_checks)
        return result


_workspace_path_facts: WeakKeyDictionary[WorkspaceConsumers, WorkspacePathFacts] = WeakKeyDictionary()


def project_workspace_paths(runtime: object,
                            project: Callable[[WorkspacePathFacts], _PathResult],
                            ) -> _PathResult | None:
    """Reuse only under the attempt's current workspace observation."""
    if (os.environ.get("STATEFRAME_TURN_INDEXED_READS") != "on"
            or os.environ.get("STATEFRAME_WORKSPACE_OBJECTS", "").strip().lower() != "on"):
        return None
    root = getattr(getattr(runtime, "owner", None), "root", None)
    module = sys.modules.get("kernel_workspace_consumers")
    consumers = (module.consumers_for(root)
                 if module is not None and isinstance(root, (str, os.PathLike)) else None)
    if consumers is None:
        return None
    from kernel_workspace_state import WorkspaceUnavailable

    boundary = "editable-path-facts"
    try:
        with consumers.state.pin(boundary) as observation:
            facts = _workspace_path_facts.get(consumers)
            if (facts is None or facts.tree.digest != observation.tree.digest
                    or facts.epoch != observation.epoch):
                facts = WorkspacePathFacts(consumers.state.fence.root, observation.tree,
                                           observation.epoch)
                _workspace_path_facts[consumers] = facts
            result = project(facts)
            if observation.validate_for_use(boundary):
                return result
    except WorkspaceUnavailable:
        pass
    return None


def _first_editable_page(names: Sequence[str], eligible: Callable[[str], bool]) -> tuple[str, ...]:
    result: list[str] = []
    for relative in names:
        if eligible(relative):
            result.append(relative)
            if len(result) == _MAX_EDITABLE_FILES:
                break
    return tuple(result)


def _prioritized_paths(values: Sequence[object], target: str | None,
                       text: Callable[[str], str] = _path_text) -> tuple[str, ...]:
    names = set(_editable_path_names(values, text))
    return tuple(sorted(names, key=lambda path: (path != target, path)))


def _projected_editable_page(runtime: object, facts: WorkspacePathFacts,
                             ) -> tuple[str, ...] | UnavailableEvidence:
    raw_target = getattr(runtime, "target", None)
    target = None
    if isinstance(raw_target, Path):
        target = _target_in_path_facts(runtime, facts, raw_target)
        if isinstance(target, UnavailableEvidence):
            return target
    values = path_inputs(_declared_path_values(runtime, target))
    names = facts.scope("wire", (target, values), lambda: _prioritized_paths(values, target, facts.text))
    return facts.page(names)


def editable_product_paths(runtime: object) -> tuple[str, ...] | UnavailableEvidence:
    """Declared editable PRODUCT files (target first): existing, no tests, no evaluator scope."""
    owner = getattr(runtime, "owner", None)
    root = getattr(owner, "root", None)
    if root is None:
        return ()
    row = getattr(owner, "task_row", None)
    if isinstance(row, Mapping) and row.get("scope_source") == "discovery":
        from kernel_edit_affordance import WIDENED_PATHS_KEY
        raw = row.get(WIDENED_PATHS_KEY, ())
        values = ((raw,) if isinstance(raw, str) else
                  raw if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray))
                  else ())
        base = Path(root).resolve()
        return tuple(sorted({str(path).replace("\\", "/").lstrip("./") for path in values
                             if str(path).strip()
                             and _eligible_editable_path(
                                 base, str(path).replace("\\", "/").lstrip("./"))}))
    projected = project_workspace_paths(runtime, lambda facts: _projected_editable_page(runtime, facts))
    if projected is not None:
        return projected
    base = Path(root).resolve()
    target = _path_from_runtime(runtime)
    if isinstance(target, UnavailableEvidence):
        return target
    values = _declared_path_values(runtime, target)
    if os.environ.get("STATEFRAME_TURN_INDEXED_READS") == "on":
        # The wire only carries the first eligible page. In priority order,
        # later paths can neither displace a page member nor change its order.
        return _first_editable_page(_prioritized_paths(values, target),
                                    lambda relative: _eligible_editable_path(base, relative))
    result = {relative for relative in _editable_path_names(values)
              if _eligible_editable_path(base, relative)}
    return tuple(sorted(result, key=lambda path: (path != target, path)))[:_MAX_EDITABLE_FILES]


def _editable_path_names(values: Sequence[object],
                         text: Callable[[str], str] = _path_text) -> Iterator[str]:
    for value in values:
        relative = text(str(value or "")).removeprefix("./")
        if (not relative or relative.startswith("/") or _TEST_PATH.search(relative)
                or any(part.casefold() in _FORBIDDEN_PARTS for part in relative.split("/"))):
            continue
        yield relative


def _eligible_editable_path(base: Path, relative: str) -> bool:
    try:
        candidate = (base / relative).resolve()
        candidate.relative_to(base)
        return candidate.is_file()
    except (OSError, RuntimeError, ValueError):
        return False


def _read_product_file(root: Path, relative: str, *,
                       journal: object = None) -> str | None | UnavailableEvidence:
    from kernel_request_evidence_closure import read_product_source_text

    path = Path(root) / relative
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            return None
        return read_product_source_text(path)
    except (OSError, UnicodeDecodeError):
        return _source_unavailable(journal, "REQUEST_SOURCE_FILE_UNAVAILABLE")


def _safe_framefit_path(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    path = value.strip().replace("\\", "/").removeprefix("./")
    parts = path.split("/")
    if (not path or path.startswith("/") or re.match(r"^[A-Za-z]:", path)
            or any(part in {"", ".", ".."} or part.casefold() == "backups"
                   for part in parts)
            or "\x00" in path or "\n" in path or "\r" in path):
        return None
    return path


def _model_requested_read_paths(messages: Sequence[object]) -> set[str]:
    requested: set[str] = set()
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if not isinstance(calls, Sequence) or isinstance(calls, (str, bytes, bytearray)):
            continue
        for call in calls:
            if not isinstance(call, Mapping):
                continue
            function = call.get("function")
            if not isinstance(function, Mapping) or function.get("name") != "read":
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
            if isinstance(arguments, Mapping):
                path = _safe_framefit_path(arguments.get("path"))
                if path:
                    requested.add(path)
    return requested


def _task_requested_source_paths(runtime: object) -> set[str]:
    owner = getattr(runtime, "owner", None)
    root_value = getattr(owner, "root", None)
    if root_value is None:
        return set()
    try:
        root = Path(root_value).resolve()
    except (OSError, TypeError, ValueError):
        return set()
    requested: set[str] = set()
    for match in _PATH.finditer(_source_ticket_text(runtime)):
        path = _safe_framefit_path(match.group(0).rstrip(".,;:!?)]}'\""))
        if path is None:
            continue
        try:
            candidate = (root / path).resolve()
            candidate.relative_to(root)
            if candidate.is_file():
                requested.add(path)
        except (OSError, ValueError):
            continue
    return requested


def _framefit_connected_paths(
        runtime: object, messages: Sequence[object], connected: Sequence[str], *,
        target_path: str, declared_paths: Sequence[str],
) -> tuple[tuple[str, ...], int]:
    """Keep task-declared/model-read files and drop import-only closure windows."""
    from kernel_stateframe_f4_fit import framefit_mode
    mode = getattr(runtime, "stateframe_framefit_mode", None)
    if mode is None:
        mode = framefit_mode()
    if mode != "on" or not (
            getattr(runtime, "stateframe_f4_mode", "off") == "on"
            or getattr(runtime, "_hybrid_crossed", False)):
        return tuple(connected), 0
    allowed = {target_path} if target_path else set()
    allowed.update(path for value in declared_paths
                   if (path := _safe_framefit_path(value)))
    allowed.update(_task_requested_source_paths(runtime))
    allowed.update(_model_requested_read_paths(messages))
    retained = tuple(path for path in connected
                     if (normalized := _safe_framefit_path(path)) in allowed
                     and normalized is not None)
    return retained, max(0, len(connected) - len(retained))


def _framefit_deferred_target_present(messages: Sequence[object], *,
                                      runtime: object, path: str,
                                      source: str, tools: object) -> bool:
    from kernel_stateframe_f4_fit import (
        framefit_mode, is_valid_deferred_target_source_message,
    )
    mode = getattr(runtime, "stateframe_framefit_mode", None)
    if mode is None:
        mode = framefit_mode()
    if mode != "on" or not (
            getattr(runtime, "stateframe_f4_mode", "off") == "on"
            or getattr(runtime, "_hybrid_crossed", False)):
        return False
    return any(
        isinstance(message, Mapping)
        and is_valid_deferred_target_source_message(
            message.get("content"), path=path, source=source, tools=tools)
        for message in messages
    )


def _bracket_span(lines: Sequence[str], index: int) -> tuple[int, int]:
    """0-based (start, end) of the bracket-balanced statement around ``lines[index]``."""
    depth = 0
    start = index
    for cursor in range(index - 1, max(-1, index - 200), -1):
        for char in reversed(lines[cursor]):
            if char in ")]}":
                depth += 1
            elif char in "([{":
                depth -= 1
        if depth < 0:
            start = cursor
            break
    depth = 0
    end = index
    for cursor in range(start, min(len(lines), start + 400)):
        for char in lines[cursor]:
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
        if cursor >= index and depth <= 0:
            end = cursor
            break
    return start, end


def owner_coordinates_mode(environ: Mapping[str, str] | None = None) -> str:
    """Resolve the owner-coordinate switch with strict off/on values."""
    from kernel_owner_first import coordinates_enabled
    return "on" if coordinates_enabled(environ) else "off"


def owner_coordinate_data(path: str, source: str) -> dict[str, object]:
    """Project top-level owner ranges from the shared language-generic outline."""
    normalized = str(path).replace("\\", "/")
    outline = _outline_for(normalized, source)
    lines = source.splitlines()
    owners: list[dict[str, object]] = []
    for collection, kind in (("types", "type"), ("functions", "function")):
        for raw in outline.get(collection, ()) or ():
            if not isinstance(raw, Mapping):
                continue
            parent = str(raw.get("parent") or "").strip()
            qualified = str(raw.get("qualified_name") or raw.get("name") or "").strip()
            if parent and parent.casefold() not in {"module", "<module>", "none"}:
                continue
            if not parent and "." in qualified:
                continue
            name = str(raw.get("name") or qualified.rsplit(".", 1)[-1]).strip()
            start = raw.get("line", raw.get("start_line"))
            end = raw.get("end_line", raw.get("end"))
            if not name or type(start) is not int or start < 1:
                continue
            if type(end) is not int or end < start:
                end = start
            owners.append({"name": name, "kind": kind,
                           "start_line": start, "end_line": end})
    if outline.get("degraded") and lines:
        starts = sorted({int(row["start_line"]) for row in owners})
        for row in owners:
            start, end = int(row["start_line"]), int(row["end_line"])
            if end > start or start > len(lines):
                continue
            next_start = next((line for line in starts if line > start), len(lines) + 1)
            declaration = lines[start - 1]
            if normalized.casefold().endswith(".py"):
                indentation = len(declaration) - len(declaration.lstrip())
                end = len(lines)
                for line_number, line in enumerate(lines[start:], start + 1):
                    if line.strip() and len(line) - len(line.lstrip()) <= indentation:
                        end = line_number - 1
                        break
            else:
                _open, close = _bracket_span(lines, start - 1)
                end = close + 1 if close + 1 > start else next_start - 1
            row["end_line"] = max(start, min(end, len(lines), next_start - 1))
    distinct: dict[tuple[str, int, int, str], dict[str, object]] = {}
    total_lines = _line_count(source)
    for row in owners:
        start, end = int(row["start_line"]), int(row["end_line"])
        if start < 1 or end < start or end > total_lines:
            continue
        distinct.setdefault((str(row["name"]), start, end, str(row["kind"])), row)
    ordered = sorted(distinct.values(), key=lambda row: (
        int(row["start_line"]), int(row["end_line"]), str(row["name"]), str(row["kind"])))
    bounded = ordered[:40]
    revision = source_revision(source)
    for row in bounded:
        row["read"] = {
            "tool": "read", "path": normalized,
            "start_line": row["start_line"], "end_line": row["end_line"],
            "expected_revision": revision,
        }
    return {"schema": "stateframe-source-owner-coordinates/1", "path": normalized,
            "revision": revision, "owners": bounded, "owners_listed": len(bounded),
            "owners_omitted": max(0, len(ordered) - len(bounded))}


def owner_coordinate_block(data: Mapping[str, object]) -> str:
    path = str(data.get("path", ""))
    revision = str(data.get("revision", "UNKNOWN"))
    owners = [row for row in data.get("owners", ()) or () if isinstance(row, Mapping)]
    lines = [f"[SOURCE OWNER COORDINATES | {path} revision={revision} "
             f"owners_listed={len(owners)}]"]
    for row in owners:
        start, end = row.get("start_line"), row.get("end_line")
        if type(start) is not int or type(end) is not int or start < 1 or end < start:
            continue
        quoted_path = json.dumps(path, ensure_ascii=False)
        lines.append(f"  owner={row.get('name')} kind={row.get('kind')} lines={start}-{end} "
                     f"read(path={quoted_path}, start_line={start}, end_line={end}, "
                     f"expected_revision={json.dumps(revision)})")
    omitted = int(data.get("owners_omitted", 0) or 0)
    if omitted:
        lines.append(f"  ... {omitted} additional top-level owner(s); use outline(path={path})")
    return "\n".join(lines)


def owner_coordinate_is_current(record: Mapping[str, object], *, path: str,
                                source: str) -> bool:
    """Reject a coordinate when path, revision, or exact line bounds differ."""
    if str(record.get("path", "")).replace("\\", "/") != str(path).replace("\\", "/"):
        return False
    if record.get("revision") != source_revision(source):
        return False
    start, end = record.get("start_line"), record.get("end_line")
    return (type(start) is int and type(end) is int and start > 0
            and end >= start and end <= _line_count(source))


def owner_coordinates_for_runtime(runtime: object, path: str
                                  ) -> dict[str, object] | None | UnavailableEvidence:
    if owner_coordinates_mode() != "on":
        return None
    normalized = str(path).replace("\\", "/")
    root = getattr(getattr(runtime, "owner", None), "root", None)
    paths = editable_product_paths(runtime)
    if isinstance(paths, UnavailableEvidence):
        return paths
    if root is None or normalized not in paths:
        return None
    source = _read_product_file(Path(root), normalized,
                                journal=getattr(runtime, "journal", None))
    if isinstance(source, UnavailableEvidence):
        return source
    return owner_coordinate_data(normalized, source) if source is not None else None


def _module_level_label(lines: Sequence[str], start: int, end: int) -> str:
    first = lines[start - 1].strip()[:72] if 0 < start <= len(lines) else ""
    if start == end:
        return f"module level: `{first}` (line {start}, no enclosing function)"
    return f"module level: `{first}` spans lines {start}-{end} (no enclosing function)"


# L112: 64 entries thrashed: state-owner inventory outlines every product file (~500-900)
# per call, so each call evicted the whole cache.  Pure function; size only.
@functools.lru_cache(maxsize=4096)
def _outline_cached(path: str, source: str, capability_key: str) -> Mapping[str, object]:
    from repo_intel_core.ts_dispatch import outline_source
    return outline_source(source, path)


@profiled_function_span("outline_resolution")
def _outline_for(path: str, source: str) -> Mapping[str, object]:
    """Resolve an outline with parser capability in the cache identity."""

    from repo_intel_core.ts_dispatch import (
        outline_capability_key,
        report_outline_parser_capability,
    )
    outline = _outline_cached(path, source, outline_capability_key(path, source))
    report_outline_parser_capability(outline)
    return outline


def _python_enclosing(source: str, line: int, lines: Sequence[str]) -> str | None:
    rows = [row for row in symbol_outline(source)
            if int(row["start_line"]) <= line <= int(row["end_line"])]
    if rows:
        row = max(rows, key=lambda item: (int(item["start_line"]), -int(item["end_line"])))
        return (f"inside `{row['qualified_name']}` "
                f"(lines {row['start_line']}-{row['end_line']})")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    for node in tree.body:
        start = int(getattr(node, "lineno", 0) or 0)
        end = int(getattr(node, "end_lineno", start) or start)
        if start <= line <= end:
            return _module_level_label(lines, start, end)
    return None


def _outlined_function_at_line(source: str, outline: Mapping[str, object],
                               line: int) -> tuple[Mapping[str, object], int, int] | None:
    """Find an outlined function span, extending degraded signature-only rows safely."""
    rows = [row for row in outline.get("functions", ()) or ()
            if isinstance(row, Mapping) and int(row.get("line", 0) or 0) <= line]
    if not rows:
        return None
    rows.sort(key=lambda item: int(item.get("line", 0) or 0))
    lines = source.splitlines()
    candidates: list[tuple[Mapping[str, object], int, int]] = []
    for index, row in enumerate(rows):
        start = int(row.get("line", 0) or 0)
        end = int(row.get("end_line", start) or start)
        if end < line:
            _span_start, bracket_end = _bracket_span(lines, max(0, start - 1))
            next_start = (int(rows[index + 1].get("line", 0) or 0)
                          if index + 1 < len(rows) else len(lines) + 1)
            end = max(end, min(bracket_end + 1, next_start - 1))
        if start <= line <= end:
            candidates.append((row, start, end))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[2] - item[1], -item[1]))


def _outlined_owner(outline: Mapping[str, object], line: int) -> str:
    """Resolve a missing degraded-parser parent from the existing type outline."""
    owners: list[tuple[int, str]] = []
    for row in outline.get("types", ()) or ():
        if not isinstance(row, Mapping):
            continue
        start = int(row.get("line", 0) or 0)
        if start > line:
            continue
        if row.get("name"):
            owners.append((start, str(row["name"])))
    return max(owners, default=(0, "module"))[1]


def _candidate_symbol(path: str, source: str, line: int) -> tuple[str, str, int, int] | None:
    """Return ``(name, owner, start, end)`` for the executable symbol at ``line``.

    The source-window owner is deliberately resolved through the same outline
    authorities as the enclosing label.  This keeps the candidate identity
    language-generic without introducing a second parser for any language.
    """
    if path.casefold().endswith(".py"):
        rows = [row for row in symbol_outline(source)
                if int(row["start_line"]) <= line <= int(row["end_line"])]
        if not rows:
            return None
        row = min(rows, key=lambda item: (
            int(item["end_line"]) - int(item["start_line"]),
            -int(item["start_line"]),
        ))
        qualified = str(row.get("qualified_name") or row.get("name") or "")
        name = str(row.get("name") or qualified.rsplit(".", 1)[-1])
        owner = qualified.rsplit(".", 1)[0] if "." in qualified else "module"
        return name, owner, int(row["start_line"]), int(row["end_line"])

    try:
        outline = _outline_for(path, source)
    except (ImportError, OSError, TypeError, ValueError):
        return None
    outlined = _outlined_function_at_line(source, outline, line)
    if outlined is None:
        return None
    row, start, end = outlined
    name = str(row.get("name") or "")
    if not name:
        return None
    owner = str(row.get("parent") or _outlined_owner(outline, start))
    return name, owner, start, end


def _outline_enclosing(path: str, source: str, line: int, lines: Sequence[str]) -> str | None:
    outline = _outline_for(path, source)
    functions = [row for row in outline.get("functions", ()) or ()
                 if isinstance(row, Mapping)
                 and int(row.get("line", 0) or 0) <= line <= int(row.get("end_line", 0) or 0)]
    if functions:
        row = max(functions, key=lambda item: (int(item["line"]), -int(item["end_line"])))
        name = ".".join(str(part) for part in (row.get("parent"), row.get("name")) if part)
        return f"inside `{name}` (lines {row['line']}-{row['end_line']})"
    types = [row for row in outline.get("types", ()) or ()
             if isinstance(row, Mapping)
             and int(row.get("line", 0) or 0) <= line <= int(row.get("end_line", 0) or 0)]
    if types:
        row = max(types, key=lambda item: int(item["line"]))
        return f"inside `{row.get('name')}` (lines {row['line']}-{row['end_line']})"
    for key in ("module_statements", "imports"):
        for row in outline.get(key, ()) or ():
            if (isinstance(row, Mapping)
                    and int(row.get("line", 0) or 0) <= line <= int(row.get("end_line", 0) or 0)):
                return _module_level_label(lines, int(row["line"]), int(row["end_line"]))
    return None


def enclosing_label(path: str, source: str, line: int) -> str:
    """Host label for one source line: enclosing symbol span, else module-level statement."""
    lines = source.splitlines()
    label = None
    if path.endswith(".py"):
        label = _python_enclosing(source, line, lines)
    else:
        try:
            label = _outline_enclosing(path, source, line, lines)
        except (ImportError, OSError, TypeError, ValueError):
            label = None
    if label is not None:
        return label
    start, end = _bracket_span(lines, max(0, line - 1))
    return _module_level_label(lines, start + 1, end + 1)


@profiled_function_span("request_source_literal_site_inventory")
def literal_site_inventory(root: Path, editable_paths: Sequence[str],
                           tokens: Sequence[str], *, origins: Mapping[str, str] | None = None,
                           max_sites: int = _MAX_SITES,
                           journal: object = None) -> list[Site] | UnavailableEvidence:
    """Every lexical match, typed as executable code, comment, or docstring."""
    origins = origins or {}
    patterns = [(token, _literal_pattern(token, origins.get(token, ""))) for token in tokens]
    sites: list[Site] = []
    for path in editable_paths:
        source = _read_product_file(Path(root), path, journal=journal)
        if isinstance(source, UnavailableEvidence):
            return source
        if source is None:
            continue
        lines = source.splitlines()
        docstring_lines = _python_docstring_lines(source) if path.casefold().endswith(".py") else frozenset()
        revision = _digest(source)
        language = _LANGUAGE_BY_SUFFIX.get(Path(path).suffix.casefold(), "unknown")
        for index, line in enumerate(lines, 1):
            for token, pattern in patterns:
                if not pattern.search(line):
                    continue
                sites.append(Site(
                    path, index, line.rstrip(), enclosing_label(path, source, index), token,
                    _site_role(line, index, docstring_lines), language, revision,
                    *(_candidate_symbol(path, source, index) or ("", "", 0, 0)),
                ))
                if len(sites) >= max_sites:
                    return sites
    return sites


def changed_lines(parent: str, current: str) -> frozenset[int]:
    """1-based current-file lines an edit changed relative to the parent revision."""
    matcher = difflib.SequenceMatcher(None, parent.splitlines(), current.splitlines(),
                                      autojunk=False)
    changed: set[int] = set()
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            changed.update(range(j1 + 1, j2 + 1))
    return frozenset(changed)


def _parent_sources(runtime: object) -> dict[str, str]:
    row = getattr(getattr(runtime, "owner", None), "task_row", {})
    files = row.get("files") if isinstance(row, Mapping) else None
    result: dict[str, str] = {}
    if isinstance(files, Mapping):
        for path, payload in files.items():
            if isinstance(payload, Mapping) and isinstance(payload.get("parent_src"), str):
                result[str(path)] = payload["parent_src"]
    return result


def _revision12(root: Path, paths: Sequence[str]) -> str:
    # Keep the historical helper name for callers, but expose the complete
    # revision. Truncation would make entry/import facts collision-prone and
    # could leave a dependency-backed cache apparently current.  The value is
    # rendered into fact blocks, so it uses the request-compatible encoding:
    # regular files hash exactly as before; a missing file is typed, not "<missing>".
    rows = [read_row(Path(root) / path, path) for path in sorted(paths)]
    return "sha256:" + compatible_revision("stateframe.request_source_revision/2", rows)


def render_literal_inventory(sites: Sequence[Site], tokens: Sequence[str], *,
                             origins: Mapping[str, str], revision: str,
                             covered: int) -> str:
    lines = [f"{INVENTORY_HEADER} | host grep over declared product files at revision {revision}]"]
    for token in tokens:
        if not any(site.token == token for site in sites):
            continue
        original = origins.get(token)
        lines.append(f"query: {token}" + (f"   (normalized from the ticket literal \"{original}\")"
                                         if original else ""))
    executable = sum(site.role == "executable" for site in sites)
    comments = sum(site.role == "comment" for site in sites)
    docstrings = sum(site.role == "docstring" for site in sites)
    lines.append(f"sites={len(sites)}   executable_sites={executable}   comments={comments}   docstrings={docstrings}   "
                 f"covered_by_current_edits={covered}   "
                 f"textual_edit_coverage={covered}   resolved_use_definition=UNKNOWN   "
                 "observed_behavior=UNKNOWN")
    many = len({site.token for site in sites}) > 1
    symbol_candidates: dict[str, set[tuple[str, str, int, int]]] = {}
    for site in sites:
        if site.role != "executable" or not site.symbol_name:
            continue
        symbol_candidates.setdefault(site.symbol_name, set()).add((
            site.path, site.symbol_owner, site.symbol_start_line, site.symbol_end_line,
        ))
    colliding_names = frozenset(
        name for name, candidates in symbol_candidates.items() if len(candidates) > 1
    )
    for site in sites[:_MAX_RENDERED_SITES]:
        text = site.text if len(site.text) <= 100 else site.text[:97] + "..."
        owner_label = ""
        if site.role == "executable" and site.symbol_name in colliding_names:
            owner_label = (f"   owner={site.path}::{site.symbol_owner}::"
                           f"{site.symbol_name}")
        lines.append(f"- {site.path}:{site.line}   `{text}`   {site.enclosing}   role={site.role}"
                     f"   language={site.language}   revision={site.revision}"
                     + (f"   [query {site.token}]" if many else "")
                     + owner_label)
    if len(sites) > _MAX_RENDERED_SITES:
        lines.append(f"- ... {len(sites) - _MAX_RENDERED_SITES} more site(s) not listed")
    lines.append("Line numbers are host-counted at this revision. covered_by_current_edits is a "
                 "textual-edit count only; it does not establish resolved use/definition or "
                 "observed behavior. Lexical, delivered-span, textual-edit, resolved-use, and "
                 "observed-behavior coverage are separate facts.")
    return "\n".join(lines)


def literal_inventory_block(runtime: object
                            ) -> tuple[str | None, dict[str, object]] | UnavailableEvidence:
    """(rendered block or None, journal summary).  Rendered when N >= 2 or a site is module level."""
    root = getattr(getattr(runtime, "owner", None), "root", None)
    if root is None:
        return None, {}
    ticket = _source_ticket_text(runtime)
    tokens = literal_tokens(ticket, exclude=(entry_symbol(runtime),))
    paths = editable_product_paths(runtime)
    if isinstance(paths, UnavailableEvidence):
        return paths
    if not tokens or not paths:
        return None, {}
    origins = _token_origins(ticket)
    journal = getattr(runtime, "journal", None)
    sites = literal_site_inventory(Path(root), paths, tokens, origins=origins,
                                   journal=journal)
    if isinstance(sites, UnavailableEvidence):
        return sites
    parents = _parent_sources(runtime)
    covered = 0
    changed_by_path: dict[str, frozenset[int]] = {}
    for site in sites:
        if site.path not in changed_by_path:
            current = _read_product_file(Path(root), site.path, journal=journal)
            if isinstance(current, UnavailableEvidence):
                return current
            parent = parents.get(site.path)
            changed_by_path[site.path] = (changed_lines(parent, current)
                                          if parent is not None and current is not None
                                          else frozenset())
        if site.role == "executable":
            covered += site.line in changed_by_path[site.path]
    site_paths = sorted({site.path for site in sites})
    current_sources = {}
    for path in site_paths:
        current = _read_product_file(Path(root), path, journal=journal)
        if isinstance(current, UnavailableEvidence):
            return current
        current_sources[path] = current
    current_revisions = {
        path: source_revision(source) for path, source in current_sources.items()
        if isinstance(source, str)
    }
    summary = {
        "tokens": list(tokens),
        "sites": len(sites),
        "lexical_sites": len(sites),
        "executable_sites": sum(site.role == "executable" for site in sites),
        "comment_sites": sum(site.role == "comment" for site in sites),
        "docstring_sites": sum(site.role == "docstring" for site in sites),
        "covered": covered,
        "textual_edit_coverage": covered,
        "delivered_spans": 0,
        "resolved_use_definition": "UNKNOWN",
        "observed_behavior": "UNKNOWN",
        "paths": site_paths,
        "source_revisions": current_revisions,
        "parent_revisions": {
            path: source_revision(parent) for path, parent in parents.items()
            if path in {site.path for site in sites}
        },
        "current_parent_identity": {
            path: {
                "current_revision": current_revisions.get(path),
                "parent_revision": source_revision(parents[path]) if path in parents else None,
                "status": ("UNKNOWN" if path not in parents or path not in current_revisions else
                           "UNCHANGED" if current_revisions[path] == source_revision(parents[path])
                           else "CHANGED"),
            }
            for path in site_paths
        },
    }
    module_level = any(site.enclosing.startswith("module level") for site in sites)
    if len(sites) < 2 and not module_level:
        return None, summary
    revision = _revision12(Path(root), paths)
    return render_literal_inventory(sites, tokens, origins=origins, revision=revision,
                                    covered=covered), summary


# ----------------------------------------------------------------- entry symbol verification (P3)

def _declared_definitions(root: Path, paths: Sequence[str], symbol: str, *,
                          journal: object = None) -> list[tuple[str, int]] | UnavailableEvidence:
    short = symbol.rsplit(".", 1)[-1]
    found: list[tuple[str, int]] = []
    for path in paths:
        source = _read_product_file(root, path, journal=journal)
        if isinstance(source, UnavailableEvidence):
            return source
        if source is None:
            continue
        if path.endswith(".py"):
            located = locate_symbol(source, symbol) or locate_symbol(source, short)
            if located is not None:
                found.append((path, located[0]))
            continue
        try:
            outline = _outline_for(path, source)
        except (ImportError, OSError, ValueError):
            return _source_unavailable(journal, "REQUEST_SOURCE_OUTLINE_UNAVAILABLE")
        for row in [*(outline.get("functions", ()) or ()), *(outline.get("types", ()) or ())]:
            if isinstance(row, Mapping) and row.get("name") == short:
                found.append((path, int(row.get("line", 0) or 0)))
                break
    return found


def _declared_references(root: Path, paths: Sequence[str], symbol: str, *,
                         journal: object = None) -> int | UnavailableEvidence:
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(symbol.rsplit('.', 1)[-1])}(?![A-Za-z0-9_])")
    count = 0
    for path in paths:
        source = _read_product_file(root, path, journal=journal)
        if isinstance(source, UnavailableEvidence):
            return source
        if source is not None:
            count += sum(1 for line in source.splitlines() if pattern.search(line))
    return count


ENTRY_ABSENT_STATUSES = frozenset({"NOT_FOUND", "REFERENCED_ONLY"})


def entry_marked_new(runtime: object) -> bool:
    """Q1: the task row declares its entry as a NEW symbol (``kind: "new_symbol"``)."""
    row = getattr(getattr(runtime, "owner", None), "task_row", {})
    if not isinstance(row, Mapping):
        return False
    entry = row.get("entry") if isinstance(row.get("entry"), Mapping) else {}
    return "new_symbol" in {str(row.get("kind") or ""), str(row.get("entry_kind") or ""),
                            str(entry.get("kind") or "")}


def public_test_paths(runtime: object) -> tuple[str, ...]:
    """Q1: declared public test files (selectors stripped), existing, no evaluator scope."""
    root = getattr(getattr(runtime, "owner", None), "root", None)
    row = getattr(getattr(runtime, "owner", None), "task_row", {})
    if root is None or not isinstance(row, Mapping):
        return ()
    values: list[object] = []
    for key in ("public_check_paths", "public_tests", "test_files", "files", "editable_paths"):
        value = row.get(key)
        values.extend(value.keys() if isinstance(value, Mapping) else
                      value if isinstance(value, Sequence) and not isinstance(value, (str, bytes))
                      else ())
    base = Path(root).resolve()
    result: list[str] = []
    for value in values:
        relative = str(value or "").split("::", 1)[0].strip().replace("\\", "/").removeprefix("./")
        if (not relative or relative.startswith("/") or not _TEST_PATH.search(relative)
                or any(part.casefold() in _FORBIDDEN_PARTS for part in relative.split("/"))):
            continue
        candidate = (base / relative).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            continue
        if candidate.is_file():
            result.append(relative)
    return tuple(dict.fromkeys(result))[:_MAX_EDITABLE_FILES]


def entry_verification(runtime: object) -> dict[str, object] | None | UnavailableEvidence:
    """Host ``where_defined`` of the task row's entry symbol (declared files first).

    Q1: the declared public test files are scanned too.  A symbol with 0
    definitions that the tests reference is ``REFERENCED_ONLY`` (not
    ``NOT_FOUND``); a row marked ``kind: "new_symbol"`` records ``new_symbol``.
    """
    symbol = entry_symbol(runtime)
    root = getattr(getattr(runtime, "owner", None), "root", None)
    if not symbol or root is None:
        return None
    base = Path(root).resolve()
    paths = editable_product_paths(runtime)
    if isinstance(paths, UnavailableEvidence):
        return paths
    revision = _revision12(base, paths)
    journal = getattr(runtime, "journal", None)
    definitions = _declared_definitions(base, paths, symbol, journal=journal)
    if isinstance(definitions, UnavailableEvidence):
        return definitions
    if definitions:
        return {"symbol": symbol, "status": "FOUND", "definitions": definitions,
                "revision": revision, "paths": list(paths)}
    references = _declared_references(base, paths, symbol, journal=journal)
    if isinstance(references, UnavailableEvidence):
        return references
    tests = public_test_paths(runtime)
    test_definitions = _declared_definitions(base, tests, symbol, journal=journal) if tests else []
    if isinstance(test_definitions, UnavailableEvidence):
        return test_definitions
    test_references = _declared_references(base, tests, symbol, journal=journal) if tests else 0
    if isinstance(test_references, UnavailableEvidence):
        return test_references
    from kernel_repo_intel import host_where_defined
    payload = host_where_defined(base, symbol)
    status = str(payload.get("status", "UNAVAILABLE"))
    coverage = payload.get("coverage", {}) if isinstance(payload.get("coverage"), Mapping) else {}
    result: dict[str, object] = {
        "symbol": symbol, "revision": revision, "paths": list(paths),
        "references": references, "repo_status": status,
        "coverage": coverage,
        "suggestions": payload.get("suggestions", []),
        "test_paths": list(tests), "test_references": test_references,
        "new_symbol": entry_marked_new(runtime),
    }
    definition = payload.get("definition") if isinstance(payload.get("definition"), Mapping) else None
    if status == "FOUND" and definition is not None:
        result.update({"status": "FOUND_OUTSIDE_DECLARED", "definition": dict(definition)})
    elif test_definitions:
        path, line = test_definitions[0]
        result.update({"status": "FOUND_OUTSIDE_DECLARED",
                       "definition": {"file": path, "lineno": line}})
    elif test_references:
        result["status"] = "REFERENCED_ONLY"
    elif status in {"UNAVAILABLE", "PARTIAL", "UNKNOWN", "STALE"}:
        result["status"] = status
    else:
        result["status"] = "NOT_FOUND"
    from kernel_fivefix_control import NegativeLookupLedger, classify_negative_lookup
    coverage_complete = bool(paths) and (
        coverage.get("complete") is True
        or (type(coverage.get("indexed")) is int and coverage.get("indexed", 0) >= len(paths))
    )
    negative_lookup = classify_negative_lookup(
        status=result["status"],
        complete=coverage_complete,
        query=symbol,
        scope="|".join(paths) or "declared_product_scope",
        product_revision=revision,
        paths=tuple(sorted(paths)),
    )
    ledger = getattr(runtime, "_fivefix_negative_lookup_ledger", None)
    if not isinstance(ledger, NegativeLookupLedger):
        ledger = NegativeLookupLedger()
        try:
            setattr(runtime, "_fivefix_negative_lookup_ledger", ledger)
        except (AttributeError, TypeError):
            pass
    negative_lookup["new_fact"] = ledger.record(negative_lookup)
    result["negative_lookup"] = negative_lookup
    return result


def render_entry_verification(
        result: Mapping[str, object] | None, *,
        workspace_root: str | Path | None = None,
        revision: str | None = None, journal: object = None) -> str | None:
    if _workspace_truth.enabled():
        return _workspace_truth.render_entry_fact(
            result, workspace_root, revision=revision, journal=journal,
            header_prefix=ENTRY_HEADER,
        )
    return _workspace_truth.render_legacy_entry_verification(
        result, header_prefix=ENTRY_HEADER,
    )


# ----------------------------------------------------------------- module head + import fact (P3)

def module_head_end(source: str, path: str = "") -> int:
    """Last line of the module head: the line before the first top-level definition."""
    lines = source.splitlines()
    first_def = _first_definition_line(source, path)
    end = (first_def - 1) if first_def else len(lines)
    return max(0, min(end, _MODULE_HEAD_MAX_LINES, len(lines)))


def _first_definition_line(source: str, path: str) -> int | None:
    if path.endswith(".py") or not path:
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            return None
        starts = [min([node.lineno, *(item.lineno for item in node.decorator_list)])
                  for node in tree.body
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        return min(starts) if starts else None
    try:
        outline = _outline_for(path, source)
    except (ImportError, OSError, TypeError, ValueError):
        return None
    starts = [int(row.get("line", 0) or 0)
              for row in [*(outline.get("functions", ()) or ()), *(outline.get("types", ()) or ())]
              if isinstance(row, Mapping) and not row.get("parent")]
    starts = [line for line in starts if line > 0]
    return min(starts) if starts else None


def _construction_names(ticket: str) -> tuple[str, ...]:
    names: list[str] = [match.group(1) for match in _CALL_NAME.finditer(ticket)]
    for match in _CODE_IDENT.finditer(ticket):
        value = match.group(1)
        if _code_identifier(value):
            names.extend((value, value.rsplit(".", 1)[-1]))
    names.extend(word for word in _WORD.findall(ticket) if word.casefold() not in _WORD_STOPWORDS)
    return tuple(dict.fromkeys(
        name for name in names
        if re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*", name)
    ))[:30]


@functools.lru_cache(maxsize=32)
def _import_fact_cached(root: str, path: str, digest: str,
                        names: tuple[str, ...], dependency_revision: str = "",
                        connected: tuple[str, ...] = ()) -> Mapping[str, object] | None:
    del digest, dependency_revision, connected  # arguments bind the LRU entry
    from kernel_repo_intel import import_construction_fact
    return import_construction_fact(Path(root), path, names)


def module_head_blocks(runtime: object,
                       entry: Mapping[str, object] | None = None
                       ) -> list[str] | UnavailableEvidence:
    """``[MODULE HEAD]`` (+ ``[IMPORT GRAPH FACT]``) for the target when P3 triggers."""
    root = getattr(getattr(runtime, "owner", None), "root", None)
    path = _path_from_runtime(runtime)
    if isinstance(path, UnavailableEvidence):
        return path
    if root is None or not path:
        return []
    blocks: list[str] = []
    if owner_coordinates_mode() == "on":
        coordinates = owner_coordinates_for_runtime(runtime, path)
        if isinstance(coordinates, UnavailableEvidence):
            return coordinates
        if coordinates and coordinates.get("owners_listed"):
            blocks.append(owner_coordinate_block(coordinates))
    ticket = _source_ticket_text(runtime)
    absent = bool(entry) and entry.get("status") in {"NOT_FOUND", "REFERENCED_ONLY",
                                                     "FOUND_OUTSIDE_DECLARED"}
    if not absent and not _MODULE_HEAD_TRIGGER.search(ticket):
        return blocks
    source = _read_product_file(Path(root), path,
                                journal=getattr(runtime, "journal", None))
    if isinstance(source, UnavailableEvidence):
        return source
    if source is None:
        return blocks
    fact = None
    generic_fact = None
    if path.endswith(".py"):
        names = _construction_names(ticket)
        if names:
            plan = closure_plan_for_runtime(runtime)
            connected = tuple(str(item) for item in (plan or {}).get("paths", (path,)))
            dependency_revision = _revision12(Path(root), connected)
            fact = _import_fact_cached(
                str(Path(root).resolve()), path, _digest(source), names, dependency_revision,
                tuple(sorted(connected)),
            )
            generic_fact = initialization_fact(Path(root), path, names, ticket=ticket)
    else:
        names = _construction_names(ticket)
        if names:
            generic_fact = initialization_fact(Path(root), path, names, ticket=ticket)
    head = render_module_head(path, source, fact)
    if head:
        blocks.append(head)
    if fact:
        blocks.append(render_import_fact(fact, revision=_revision12(Path(root), (path,))))
    if generic_fact is not None:
        blocks.append(render_initialization_fact(generic_fact))
    return blocks


def render_module_head(path: str, source: str,
                       fact: Mapping[str, object] | None = None) -> str | None:
    lines = source.splitlines()
    end = module_head_end(source, path)
    if end < 1:
        return None
    try:
        outline = _outline_for(path, source)
    except (ImportError, OSError, TypeError, ValueError):
        outline = {}
    rows: list[tuple[int, int, str]] = []
    for key in ("imports", "module_statements"):
        for row in outline.get(key, ()) or ():
            if not isinstance(row, Mapping):
                continue
            start = int(row.get("line", 0) or 0)
            stop = int(row.get("end_line", start) or start)
            if 1 <= start <= end:
                rows.append((start, stop, lines[start - 1].strip() if start <= len(lines) else ""))
    rows.sort()
    fact_line = int(fact.get("line", 0) or 0) if fact else 0
    rendered = [f"{MODULE_HEAD_HEADER} | {path} lines 1-{end}, host outline with line numbers]"]
    for start, stop, text in rows[:_MODULE_HEAD_ROWS]:
        span = f"{start}-{stop}" if stop > start else f"{start}"
        text = text if len(text) <= 100 else text[:97] + "..."
        marker = (f"   <- first statement that transitively constructs `{fact.get('name')}` "
                  "(see IMPORT GRAPH FACT)" if fact and start == fact_line else "")
        rendered.append(f"  {span:<9} `{text}`{marker}")
    if len(rows) > _MODULE_HEAD_ROWS:
        rendered.append(f"  ... {len(rows) - _MODULE_HEAD_ROWS} more module-level statement(s)")
    first_def = _first_definition_line(source, path)
    if first_def and first_def <= len(lines):
        rendered.append(f"  {first_def:<9} first definition: `{lines[first_def - 1].strip()[:90]}`")
    return "\n".join(rendered)


def render_import_fact(fact: Mapping[str, object], *, revision: str) -> str:
    constructor = fact.get("constructor") if isinstance(fact.get("constructor"), Mapping) else {}
    chain = " -> ".join(str(item) for item in fact.get("chain", ()) or ())
    return (f"{IMPORT_FACT_HEADER} | host, Python import closure at revision {revision}]\n"
            f"  First statement in {fact.get('path')} that transitively constructs "
            f"`{fact.get('name')}`: line {fact.get('line')} (`{fact.get('statement')}`)\n"
            f"  constructor site: {constructor.get('path')}:{constructor.get('line')} "
             f"`{constructor.get('text')}`" + (f"   (import chain: {chain})" if chain else ""))


def render_initialization_fact(fact: Mapping[str, object]) -> str:
    """Render language-generic ownership without claiming behavior was observed."""
    return ("[INITIALIZATION / CONSTRUCTION FACT]\n"
            f"language={fact.get('language', 'unknown')} status={fact.get('status', 'UNKNOWN')} "
            f"source={fact.get('path', 'UNKNOWN')} "
            f"source_revision={fact.get('source_revision', 'UNKNOWN')} "
            f"dependency_revision={fact.get('dependency_revision', 'UNKNOWN')}\n"
            f"adapter={fact.get('adapter', 'UNKNOWN')} "
            f"line={fact.get('line', 'UNKNOWN')} reason={fact.get('reason', 'outline-backed source fact')}")


def site_fact_blocks(runtime: object, entry: Mapping[str, object] | None
                     ) -> tuple[list[str], dict[str, object]] | UnavailableEvidence:
    """All P2/P3 sidecars for one provider request (entry verification is supplied cached)."""
    blocks: list[str] = []
    owner = getattr(runtime, "owner", None)
    rendered_entry = render_entry_verification(
        entry, workspace_root=getattr(owner, "root", None),
        journal=getattr(runtime, "journal", None),
    )
    if rendered_entry:
        blocks.append(rendered_entry)
    module_blocks = module_head_blocks(runtime, entry)
    if isinstance(module_blocks, UnavailableEvidence):
        return module_blocks
    blocks.extend(module_blocks)
    inventory_result = literal_inventory_block(runtime)
    if isinstance(inventory_result, UnavailableEvidence):
        return inventory_result
    inventory, summary = inventory_result
    if inventory:
        blocks.append(inventory)
    if owner_coordinates_mode() == "on":
        summary["owners_listed"] = sum(
            1 for block in module_blocks for line in block.splitlines()
            if line.startswith("  owner=")
        )
    return blocks, summary


__all__ = [
    "ENTRY_ABSENT_STATUSES", "ENTRY_HEADER", "IMPORT_FACT_HEADER", "OWNER_COORDS_HEADER",
    "entry_marked_new",
    "public_test_paths", "INVENTORY_HEADER", "MODULE_HEAD_HEADER",
    "SCHEMA", "SITE_FACTS_ENV", "Site", "WINDOW_MARKER", "bound_runtime_sources",
    "bound_source_message", "changed_lines", "editable_product_paths", "enclosing_label",
    "entry_symbol", "entry_verification", "is_source_window", "literal_inventory_block",
    "literal_site_inventory", "literal_tokens", "module_head_blocks", "module_head_end",
    "parse_model_source_window", "parse_window", "project_model_source_messages",
    "project_source_absence", "project_source_window", "render_entry_verification",
    "render_initialization_fact", "render_literal_inventory",
    "owner_coordinate_block", "owner_coordinate_data", "owner_coordinate_is_current",
    "owner_coordinates_for_runtime", "owner_coordinates_mode", "site_fact_blocks",
    "site_facts_mode", "partial_source_paths_for_deferred_delivery",
    "verify_final_source_delivery", "verify_window",
    "verify_model_source_window", "verify_window_projection",
    "settle_blank_source_windows", "record_deferred_source_paths",
]


# Flag OFF (STATEFRAME_TRUTHFUL_READ_PANELS default): the earlier run functions verbatim.
def _normalized_deferred_paths_r2fo(paths: Sequence[object]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        str(path).replace("\\", "/").strip()
        for path in paths if str(path).strip()
    ))


def _render_deferred_source_notice_r2fo(paths: Sequence[object]) -> str:
    """Render the one host-authored notice that proves source deferral."""
    normalized = _normalized_deferred_paths_r2fo(paths)
    if not normalized:
        raise ValueError("deferred source notice requires at least one path")
    return _workspace_truth.render_legacy_deferred_notice(
        DEFERRED_SOURCE_NOTICE_HEADER, normalized,
    )


def _upsert_deferred_source_notice_r2fo(
        messages: list[dict[str, object]], paths: Sequence[object],
) -> None:
    normalized = _normalized_deferred_paths_r2fo(paths)
    if not normalized:
        return
    content = _render_deferred_source_notice_r2fo(normalized)
    last_exchange_index = max(
        (index for index, message in enumerate(messages)
         if isinstance(message, Mapping)
         and message.get("role") in ("assistant", "tool")),
        default=-1,
    )
    if last_exchange_index >= 0:
        current_tail_start = last_exchange_index + 1
    else:
        task_index = next(
            (index for index, message in enumerate(messages)
             if isinstance(message, Mapping)
             and message.get("role") == "user"
             and message.get("_request_budget_section") == "task"),
            None,
        )
        if task_index is None:
            task_index = next(
                (index for index, message in enumerate(messages)
                 if isinstance(message, Mapping) and message.get("role") == "user"),
                None,
            )
        current_tail_start = task_index + 1 if task_index is not None else len(messages)

    # Budget/diet retries can revise the deferred path set several times before
    # dispatch. Replace only notices staged after the latest conversation turn;
    # already-sent notices stay prefix-stable in the transcript.
    messages[:] = [
        message for index, message in enumerate(messages)
        if not (
            index >= current_tail_start
            and isinstance(message, Mapping)
            and message.get("role") == "user"
            and message.get("_request_budget_section") == "stage_evidence"
            and str(message.get("content", "")).startswith(
                DEFERRED_SOURCE_NOTICE_HEADER,
            )
        )
    ]
    notice = {
        "role": "user",
        "content": content,
        "_request_budget_section": "stage_evidence",
    }
    if any(
            isinstance(message, Mapping)
            and message.get("role") == "user"
            and message.get("content") == content
            for message in messages):
        return
    # Existing transcript turns are prefix-stable; differing current notices
    # are appended at the tail instead of rewriting an earlier user message.
    messages.append(notice)




def render_deferred_source_notice(
        paths: Sequence[object], *,
        delivered_source_ranges: Sequence[tuple[str, str, int, int]] = (),
        workspace_root: str | Path | None = None,
        revision: str | None = None, messages: Sequence[object] = (),
        journal: object = None,
) -> str:
    if _workspace_truth.enabled():
        return _workspace_truth.render_deferred_source_facts(
            DEFERRED_SOURCE_NOTICE_HEADER, _normalized_deferred_paths(paths),
            workspace_root, messages=messages, revision=revision, journal=journal,
        )
    from kernel_request_diet import truthful_read_panels_enabled
    if not truthful_read_panels_enabled():
        return _render_deferred_source_notice_r2fo(paths)
    return _render_truthful_deferred_source_notice(
        paths, delivered_source_ranges=delivered_source_ranges, range_deferrals=True)


def _upsert_live_workspace_deferred_notice(messages, paths, **kwargs):
    normalized = _normalized_deferred_paths(paths)
    workspace_root = kwargs.get("workspace_root")
    revision = kwargs.get("revision")
    journal = kwargs.get("journal")
    messages[:] = [
        message for message in messages
        if not (
            isinstance(message, Mapping)
            and message.get("role") == "user"
            and isinstance(message.get("content"), str)
            and message["content"].startswith(DEFERRED_SOURCE_NOTICE_HEADER)
        )
    ]
    if not normalized:
        return
    content = _workspace_truth.render_deferred_source_facts(
        DEFERRED_SOURCE_NOTICE_HEADER, normalized, workspace_root,
        messages=messages, revision=revision, journal=journal,
    )
    messages.append({
        "role": "user", "content": content,
        "_request_budget_section": "stage_evidence",
    })


def upsert_deferred_source_notice(messages, paths, *args, **kwargs):
    if _workspace_truth.enabled():
        return _upsert_live_workspace_deferred_notice(messages, paths, **kwargs)
    from kernel_request_diet import truthful_read_panels_enabled
    if not truthful_read_panels_enabled():
        return _upsert_deferred_source_notice_r2fo(messages, paths, *args, **kwargs)
    return _upsert_truthful_deferred_source_notice(messages, paths, *args, **kwargs)


# --- owner-admission receipt reconciliation --------------------------------

_DEFERRAL_PROOF_FAILURE_KINDS = frozenset({
    "deferred_source_path_unselected", "deferred_source_notice_unverified",
})


def _receipt_failures(receipt: Mapping[str, object]) -> list[Mapping[str, object]]:
    raw = receipt.get("proof_failures")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    return [failure for failure in raw if isinstance(failure, Mapping)]


def _failure_paths(failure: Mapping[str, object]) -> tuple[str, ...]:
    named = failure.get("paths")
    if not isinstance(named, Sequence) or isinstance(named, (str, bytes, bytearray)):
        named = (failure.get("path"),) if failure.get("path") else ()
    return _normalized_deferred_paths(tuple(named))


def _normalized_key_map(rows: object) -> dict[str, Mapping[str, object]]:
    if not isinstance(rows, Mapping):
        return {}
    out: dict[str, Mapping[str, object]] = {}
    for raw_path, row in rows.items():
        if not isinstance(row, Mapping):
            continue
        for path in _normalized_deferred_paths((raw_path,)):
            out[path] = row
    return out


def _delivered_paths_on_wire(receipt: Mapping[str, object]) -> dict[str, str]:
    """Paths a receipt proves delivered, judged from per-path evidence.

    ``verify_final_source_delivery`` stamps the receipt-wide ``proof_status``
    onto every row and demotes COMPLETE rows to PARTIAL as soon as any proof
    failure exists, so an unsatisfied receipt carries no VERIFIED row even
    for pages that are complete on the wire.  A page therefore counts as
    delivered when its own evidence says so: every selected unit carried by a
    delivered range with a final-wire proof (or a zero-byte source proven by
    revision) and no proof failure scoped to that path.  DEFERRED rows count
    only when the receipt verified the deferral (``deferred_paths``).
    """
    rows = _normalized_key_map(receipt.get("paths"))
    if not rows:
        return {}
    raw_proofs = receipt.get("delivery_proofs")
    proof_paths: set[str] = set()
    if isinstance(raw_proofs, Mapping):
        for raw_path, items in raw_proofs.items():
            if (isinstance(items, Sequence) and not isinstance(items, (str, bytes, bytearray))
                    and items):
                proof_paths.update(_normalized_deferred_paths((raw_path,)))
    failed_paths: set[str] = set()
    for failure in _receipt_failures(receipt):
        if failure.get("path"):
            failed_paths.update(_normalized_deferred_paths((failure.get("path"),)))
    verified_deferred = set(_normalized_deferred_paths(tuple(
        receipt.get("deferred_paths", ()) or ())))
    receipt_verified = str(receipt.get("proof_status", "")).upper() == "VERIFIED"
    out: dict[str, str] = {}
    for path, row in rows.items():
        status = str(row.get("status", "")).upper()
        if status == "DEFERRED" and path in verified_deferred:
            out[path] = "DEFERRED"
            continue
        if path in failed_paths:
            continue
        if (receipt_verified and status == "COMPLETE"
                and str(row.get("proof_status", "")).upper() == "VERIFIED"):
            out[path] = "COMPLETE"
            continue
        selected = row.get("selected_units")
        delivered = row.get("delivered_units")
        omitted = row.get("omitted_units")
        ranges = row.get("ranges")
        has_ranges = (isinstance(ranges, Sequence)
                      and not isinstance(ranges, (str, bytes, bytearray)) and bool(ranges))
        if (type(selected) is int and selected > 0 and omitted == 0 and delivered == selected
                and has_ranges and path in proof_paths):
            out[path] = "COMPLETE"
        elif selected == 0 and row.get("empty_source") is True:
            out[path] = "COMPLETE"
    return out


def _tools_admit_read(tools: object) -> bool:
    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes, bytearray)):
        return False
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        function = tool.get("function")
        name = function.get("name") if isinstance(function, Mapping) else tool.get("name")
        if str(name or "") == "read":
            return True
    return False


def classify_final_delivery_regression(
        previous: Mapping[str, object], final: Mapping[str, object], *,
        tools: object = None,
) -> dict[str, object]:
    """Explain why a satisfied receipt became unsatisfied after owner admission.

    ``genuine_loss`` is True unless the regression is exactly a late or
    unqualifiable deferral: every page the earlier receipt proved is still
    delivered on the final wire (per-path evidence) or is declared deferred
    by a notice that is actually on the wire, the ``read`` tool is admitted,
    and every proof failure is one of the deferral kinds.  A page that is
    neither delivered nor declared deferred, a deferral with no notice on the
    wire, a dropped ``read`` route, or any proof failure the reconciliation
    does not understand keeps the fail-closed stop.
    """
    previous_delivered = _delivered_paths_on_wire(previous)
    final_delivered = _delivered_paths_on_wire(final)
    previous_deferred = set(_normalized_deferred_paths(tuple(
        previous.get("deferred_paths", ()) or ())))
    final_deferred = set(_normalized_deferred_paths(tuple(
        final.get("deferred_paths", ()) or ())))
    failures = _receipt_failures(final)
    # A deferral the verifier could not qualify (no selected units, no read
    # route) is still a declared deferral when the notice is on the wire. With
    # no notice the model has neither the page nor any statement that it was
    # deferred, so the path counts as lost.
    notice_on_wire = final.get("deferred_notice_verified") is True or any(
        str(failure.get("kind", "")) == "deferred_source_notice_unverified"
        and failure.get("notice_present") is True
        for failure in failures
    )
    unqualified_deferred: set[str] = set()
    undeclared_deferred: set[str] = set()
    unexplained_failure_kinds: list[str] = []
    for failure in failures:
        kind = str(failure.get("kind", ""))
        if kind not in _DEFERRAL_PROOF_FAILURE_KINDS:
            if kind not in unexplained_failure_kinds:
                unexplained_failure_kinds.append(kind)
            continue
        named = set(_failure_paths(failure))
        if notice_on_wire:
            unqualified_deferred |= named
        else:
            undeclared_deferred |= named
    final_deferred |= unqualified_deferred
    # Any proof failure empties the verified ``deferred_paths``; the plan's
    # declared set survives on the receipt and, with the notice on the wire,
    # every page in it is declared deferred to the model rather than lost.
    if notice_on_wire:
        final_deferred |= set(_normalized_deferred_paths(tuple(
            final.get("declared_deferred_paths", ()) or ())))
    lost_paths = sorted(
        path for path in previous_delivered
        if path not in final_delivered and path not in final_deferred
    )
    read_admitted = (
        final.get("read_tool_available") is True
        or (tools is not None and _tools_admit_read(tools))
    )
    pending_deferred = final_deferred | undeclared_deferred
    read_tool_dropped = bool(pending_deferred) and not read_admitted and (
        previous.get("read_tool_available") is True or not previous_deferred
    )
    late_deferred = sorted(final_deferred - previous_deferred)
    unresolved_deferred: list[dict[str, object]] = []
    final_rows = _normalized_key_map(final.get("paths"))
    for path in sorted(pending_deferred):
        row = final_rows.get(path, {})
        route = row.get("retrieval_route")
        unresolved_deferred.append({
            "path": path,
            "status": str(row.get("status", "ABSENT")).upper(),
            "proof_status": str(row.get("proof_status", "UNVERIFIED")).upper(),
            "route_status": (str(route.get("status", "")) if isinstance(route, Mapping) else "NONE"),
            "unit_count": (len(route.get("unit_handles", ()))
                           if isinstance(route, Mapping)
                           and isinstance(route.get("unit_handles"), Sequence) else 0),
            "late": path in late_deferred,
            "declared": path not in undeclared_deferred,
        })
    if lost_paths:
        reason = "verified_page_absent_after_admission"
    elif read_tool_dropped:
        reason = "read_tool_dropped_by_admission"
    elif unexplained_failure_kinds:
        reason = "final_receipt_unsatisfied"
    elif unqualified_deferred:
        reason = "deferral_unqualifiable"
    elif late_deferred:
        reason = "late_deferral_unsatisfied"
    else:
        reason = "final_receipt_unsatisfied"
    genuine_loss = bool(lost_paths or read_tool_dropped) or reason == "final_receipt_unsatisfied"
    return {
        "genuine_loss": genuine_loss,
        "reason": reason,
        "lost_paths": lost_paths,
        "read_tool_dropped": read_tool_dropped,
        "read_tool_admitted": bool(read_admitted),
        "late_deferred_paths": late_deferred,
        "deferred_paths": sorted(final_deferred),
        "unqualified_deferred_paths": sorted(unqualified_deferred),
        "undeclared_deferred_paths": sorted(undeclared_deferred),
        "unexplained_failure_kinds": unexplained_failure_kinds,
        "deferred_notice_on_wire": bool(notice_on_wire),
        "deferred_notice_verified": final.get("deferred_notice_verified") is True,
        "deferred_rows": unresolved_deferred,
        "previous_status": str(previous.get("status", "")).upper(),
        "final_status": str(final.get("status", "")).upper(),
        "final_proof_status": str(final.get("proof_status", "")).upper(),
    }


def reconcile_owner_source_delivery(
        runtime: object | None, capture: object,
        previous: object, final: Mapping[str, object], *, tools: object = None,
) -> dict[str, object] | None:
    """Record delivery regression so final preparation can omit or restore the source.

    Returns the regression verdict (also stored on ``capture``), or None when
    the final receipt is satisfied or there was no satisfied receipt before.
    """
    if source_delivery_satisfied(final):
        return None
    if not isinstance(previous, Mapping) or not source_delivery_satisfied(previous):
        return None
    verdict = classify_final_delivery_regression(previous, final, tools=tools)
    previous_proofs = _normalized_key_map(previous.get("paths"))
    delivered_proofs = previous.get("delivery_proofs")
    if isinstance(delivered_proofs, Mapping) and verdict["genuine_loss"]:
        lost_sizes = {}
        for path in verdict["lost_paths"]:
            proofs = delivered_proofs.get(path)
            if not isinstance(proofs, (list, tuple)) or path not in previous_proofs:
                continue
            sizes = [proof.get("delivered_bytes") for proof in proofs if isinstance(proof, Mapping)]
            if sizes and all(type(size) is int and size >= 0 for size in sizes):
                lost_sizes[path] = sum(sizes)
        if lost_sizes:
            verdict["lost_path_bytes"] = lost_sizes
    setattr(capture, "request_source_delivery_regression", copy.deepcopy(verdict))
    from kernel_harden8 import record_failure
    record_failure(
        runtime,
        "completion_owner.source_delivery_receipt",
        RuntimeError(
            f"{verdict['reason']}: lost={verdict['lost_paths']} deferred={verdict['deferred_paths']} "
            f"late={verdict['late_deferred_paths']} "
            f"undeclared={verdict['undeclared_deferred_paths']} "
            f"failures={verdict['unexplained_failure_kinds']} "
            f"notice_verified={verdict['deferred_notice_verified']} "
            f"read_admitted={verdict['read_tool_admitted']} "
            f"rows={verdict['deferred_rows']}"
        ),
        authority=False,
        disposition="degrade",
    )
    return verdict
