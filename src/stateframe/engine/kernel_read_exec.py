"""Shared read execution, range-aware reuse, and live receipt closure.

React owns path authorization and annotations. This module normalizes the request, delivers the
effective source range, records the contract fields on the receipt before it is journaled, and
keeps the native live dispatch and its replay tests on one executor.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import time
from collections import OrderedDict
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from kernel_nav_basics import missing_path_message
from kernel_navigation_pages import directory_page
from kernel_source_delivery import (
    READ_CONTRACT_FIELDS, NormalizedReadRequest, NonRegularReadPath as _NonRegularReadPath,
    ReadArgumentError, _signature_for_stat, deliver_source,
    normalize_read_request, read_regular_file as _read_regular_file,
)
from kernel_launch_identity_cost import ENVIRONMENT, UNKNOWN, PhaseMeter
from kernel_read_evidence import note_read_evidence
from kernel_read_receipts import (capture_read, capture_failed, enabled as read_captures_enabled,
                                  uncaptured_path_reason,
                                  relative_path as _receipt_relative_path)


def read_limit(args: object) -> int:
    """Return the actual line budget after the canonical range is resolved."""
    return normalize_read_request(args).max_lines


@dataclass
class _ReadSourceCacheEntry:
    content: bytes | None
    revision: str
    signature: tuple[int, int, int, int, int]
    workspace_generation: str | None
    pages: OrderedDict[str, dict[str, object]] = field(default_factory=OrderedDict)


_READ_CACHE_MAX_FILES = 16
_READ_CACHE_MAX_FILE_BYTES = 1_000_000
_READ_CACHE_MAX_TOTAL_BYTES = 4_000_000
_READ_CACHE_MAX_PAGES_PER_FILE = 8


def _source_identity(root: Path, path: Path) -> str:
    # Identity is cache bookkeeping only: it must never raise before the read's own failure is recorded as an
    # UNKNOWN outcome (10-08 regression: test_read_delivery_retains_explicit_environment_and_unknown_outcomes).
    try:
        base = root.resolve()
    except (OSError, AttributeError, TypeError):
        base = root
    try:
        relative = path.resolve().relative_to(base).as_posix()
    except (OSError, ValueError, AttributeError, TypeError):
        try:
            relative = str(path.resolve())
        except (OSError, AttributeError, TypeError):
            relative = str(path)
    return f"{base}::{relative}"


def _file_signature(path: Path) -> tuple[int, int, int, int, int]:
    return _signature_for_stat(path.stat())


def _workspace_generation(measurement: object) -> str | None:
    for name in ("workspace_revision", "current_revision"):
        try:
            value = getattr(measurement, name, None)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            continue
        if value is not None:
            return str(value)
    return None


def _read_cache(measurement: object) -> OrderedDict[str, _ReadSourceCacheEntry] | None:
    try:
        cache = getattr(measurement, "_read_contract_source_cache", None)
        if isinstance(cache, OrderedDict):
            return cache
        cache = OrderedDict()
        setattr(measurement, "_read_contract_source_cache", cache)
        return cache
    except (AttributeError, TypeError):
        return None


def delivered_page_snapshot(measurement: object) -> list[list[object]]:
    """Persist bounded page identities, never source bytes or observations."""
    pages = OrderedDict(getattr(measurement, "_read_page_delivery_replay", {}))
    cache = getattr(measurement, "_read_contract_source_cache", None)
    if isinstance(cache, OrderedDict):
        for entry in cache.values():
            for key, page in entry.pages.items():
                number = page.get("delivered_request_number")
                if type(number) is int and number > 0:
                    pages[key] = number
    return [[key, number] for key, number in list(pages.items())[-128:]]


def _cached_source(measurement: object, identity: str, signature: tuple[int, int, int, int, int],
                   generation: str | None) -> _ReadSourceCacheEntry | None:
    cache = _read_cache(measurement)
    if cache is None:
        return None
    entry = cache.get(identity)
    if (entry is None or entry.signature != signature
            or entry.workspace_generation != generation):
        if entry is not None:
            del cache[identity]
        return None
    cache.move_to_end(identity)
    return entry


def _store_source(measurement: object, identity: str, content: bytes,
                  signature: tuple[int, int, int, int, int],
                  generation: str | None) -> _ReadSourceCacheEntry | None:
    cache = _read_cache(measurement)
    if cache is None:
        return None
    previous = cache.get(identity)
    pages = (previous.pages if previous is not None
             and previous.signature == signature
             and previous.workspace_generation == generation else OrderedDict())
    entry = _ReadSourceCacheEntry(
        content=content if len(content) <= _READ_CACHE_MAX_FILE_BYTES else None,
        revision="sha256:" + hashlib.sha256(content).hexdigest(),
        signature=signature,
        workspace_generation=generation,
        pages=pages,
    )
    cache[identity] = entry
    cache.move_to_end(identity)
    while (len(cache) > _READ_CACHE_MAX_FILES
           or sum(len(item.content or b"") for item in cache.values())
           > _READ_CACHE_MAX_TOTAL_BYTES):
        cache.popitem(last=False)
    return entry if cache.get(identity) is entry else None


def _page_request_fingerprint(request: NormalizedReadRequest, path: str,
                              revision: str) -> str:
    payload = {
        "arguments": dict(request.identity_arguments),
        "path": path,
        "revision": revision,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cached_page_for_request(
        entry: _ReadSourceCacheEntry, request: NormalizedReadRequest,
        path: str) -> tuple[str, dict[str, object]] | None:
    fingerprint = _page_request_fingerprint(request, path, entry.revision)
    for key, page in reversed(entry.pages.items()):
        if page.get("request_fingerprint") == fingerprint:
            return key, page
    return None


def _page_cache_key(request: NormalizedReadRequest, path: str, revision: str,
                    metadata: Mapping[str, object], content: str) -> str:
    effective = metadata.get("effective_range")
    effective = dict(effective) if isinstance(effective, Mapping) else {
        "start_line": metadata.get("start_line"),
        "end_line": metadata.get("selected_end_line"),
        "byte_start": metadata.get("byte_start"),
        "byte_end": metadata.get("byte_end"),
    }
    payload = {
        "arguments": dict(request.identity_arguments),
        "path": path,
        "revision": revision,
        "effective_interval": effective,
        "content_sha256": "sha256:" + hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _visible_in_messages(messages: Sequence[Mapping[str, object]] | None,
                         prior_text: object) -> bool:
    if not isinstance(prior_text, str) or not prior_text:
        return False
    for message in messages or ():
        content = message.get("content")
        if isinstance(content, str) and prior_text in content:
            return True
    return False


def _source_interval(value: object) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Half-open source coordinates, preserving clipped boundary columns."""
    if not isinstance(value, Mapping):
        return None
    start, end = value.get("start_line"), value.get("end_line")
    first, last = value.get("start_column", 0), value.get("end_column")
    if (type(start) is not int or type(end) is not int or not 1 <= start <= end
            or type(first) is not int or first < 0
            or (last is not None and (type(last) is not int or last < 0))):
        return None
    lo, hi = (start, first), ((end + 1, 0) if last is None else (end, last))
    return (lo, hi) if lo < hi else None


def _visible_read_page(content: object) -> Mapping[str, object] | None:
    """Parse the host page's source extent, excluding trailing annotations."""
    from kernel_request_source_window import _READ_PAGE_HEADER
    if not isinstance(content, str):
        return None
    header, separator, rest = content.partition("\n")
    more, body_separator, body = rest.partition("\n")
    match = _READ_PAGE_HEADER.fullmatch(header.removesuffix("\r"))
    if not separator or not body_separator or match is None:
        return None
    fields = match.groupdict()
    start, end, total, first, last, chars, size = (
        int(fields[key]) for key in
        ("start", "end", "total", "start_column", "end_column", "chars", "bytes"))
    exact = body[:chars]
    lines = exact.splitlines(keepends=True)
    if (fields["replaced"] != "false" or not chars or len(exact) != chars
            or len(exact.encode("utf-8")) != size or not 1 <= start <= end <= total
            or int(fields["effective_start"]) != start or int(fields["effective_end"]) != end
            or more.startswith("READ_CURSOR_STALE") or len(lines) != end - start + 1
            or last != len(lines[-1]) + (first if start == end else 0)):
        return None
    return {"path": fields["path"], "revision": fields["revision"],
            "start_line": start, "end_line": end,
            "total_lines": total, "content": exact,
            "truncated": fields["truncated"] == "true",
            "start_column": first, "end_column": None if exact.endswith("\n") else last}


def _sent_read_messages(measurement: object) -> Sequence[Mapping[str, object]] | None:
    from kernel_pilot import ACTIVE_RUNTIME

    for runtime in (ACTIVE_RUNTIME.get(), measurement,
                    getattr(measurement, "presentation_runtime", None),
                    getattr(measurement, "completion_owner_runtime", None)):
        messages = getattr(runtime, "_last_wire_messages_for_reads", None)
        if messages is not None:
            return messages
    return None


def _requested_source_bytes_visible(
        messages: Sequence[Mapping[str, object]] | None, path: str,
        source_bytes: bytes | None, revision: object, effective_range: object,
) -> bool:
    """Prove the exact requested source lines are carried in this request."""
    if (messages is None or not isinstance(source_bytes, bytes)
            or not isinstance(revision, str)
            or "sha256:" + hashlib.sha256(source_bytes).hexdigest() != revision):
        return False
    try:
        source = source_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return False
    lines = source.splitlines(keepends=True)
    bounds = effective_range if isinstance(effective_range, Mapping) else {}
    first, last = bounds.get("start_line"), bounds.get("end_line")
    if type(first) is not int or type(last) is not int:
        first, last = 1, len(lines)
    if not lines or not 1 <= first <= last <= len(lines):
        return False

    wanted_path = path.replace("\\", "/").strip().removeprefix("./")
    from kernel_request_source_window import (
        _model_window_segments, parse_model_source_window, verify_model_source_window,
    )

    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        page = _visible_read_page(content) if message.get("role") == "tool" else None
        if (page is not None
                and str(page.get("path", "")).replace("\\", "/").removeprefix("./")
                == wanted_path
                and page.get("revision") == revision
                and page.get("truncated") is False
                and page.get("start_column") == 0):
            start, end = page.get("start_line"), page.get("end_line")
            page_text = page.get("content")
            if (type(start) is int and type(end) is int
                    and 1 <= start <= first <= last <= end <= len(lines)
                    and isinstance(page_text, str)
                    and page_text == "".join(lines[start - 1:end])):
                return True
            continue

        metadata = parse_model_source_window(content)
        if (metadata is None
                or str(metadata.get("path", "")).replace("\\", "/").removeprefix("./")
                != wanted_path
                or metadata.get("revision") != revision
                or not verify_model_source_window(content, path=wanted_path, source=source)):
            continue
        if metadata.get("status") == "COMPLETE":
            return True
        for row, _text in _model_window_segments(content, metadata):
            start, end = row.get("start_line"), row.get("end_line")
            if (type(start) is int and type(end) is int
                    and 1 <= start <= first <= last <= end <= len(lines)
                    and row.get("start_column", 0) == 0
                    and row.get("end_column") in (None, len(lines[end - 1].rstrip("\r\n")))):
                return True
    return False


def _cached_complete_file(content: str, metadata: Mapping[str, object],
                          revision: object) -> bytes | None:
    """Return cached bytes only when the cached page proves the full file."""
    start, selected_end, total = (metadata.get("start_line"),
                                  metadata.get("selected_end_line"),
                                  metadata.get("total_lines"))
    lines = content.splitlines(keepends=True)
    raw = content.encode("utf-8")
    if (start == 1 and type(selected_end) is int and type(total) is int
            and selected_end == total == len(lines)
            and metadata.get("truncated") is False
            and isinstance(revision, str)
            and "sha256:" + hashlib.sha256(raw).hexdigest() == revision):
        return raw
    return None


def read_span_visible(
        messages: Sequence[Mapping[str, object]] | None, path: str,
        delivery: Mapping[str, object] | None, observation: object = None,
) -> bool | None:
    """Whether a read's span is currently shown in the last request wire.

    True: revision-bound source windows or host read pages cover the span.
    False: the wire is known and does not show it (evicted, folded, deferred).
    None: unknown (no wire snapshot, no usable range) so callers keep legacy handling.
    """
    if messages is None or not path:
        return None
    from kernel_request_source_window import parse_model_source_window, verify_model_source_window
    wanted = path.replace("\\", "/").strip().removeprefix("./")
    effective = delivery.get("effective_range") if isinstance(delivery, Mapping) else None
    revision = delivery.get("revision") if isinstance(delivery, Mapping) else None
    requested = _source_interval(effective)
    spans: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        meta = parse_model_source_window(content)
        rows: list[object] = []
        if isinstance(meta, Mapping):
            if (meta.get("absence") != "NONE"
                    or not verify_model_source_window(content, path=str(meta.get("path", "")))):
                continue
            rows.extend(meta.get("ranges", ()))
            if meta.get("status") == "PARTIAL_READ":
                rows.append(meta.get("partial_read"))
        elif isinstance(message, Mapping) and message.get("role") == "tool":
            meta = _visible_read_page(content)
            if meta is not None:
                rows.append(meta)
        if not isinstance(meta, Mapping):
            continue
        if str(meta.get("path", "")).replace("\\", "/").strip().removeprefix("./") != wanted:
            continue
        if not isinstance(revision, str) or meta.get("revision") != revision:
            continue
        for row in rows:
            interval = _source_interval(row)
            if interval is not None:
                spans.append(interval)
    if requested is not None:
        cursor, end = requested
        for lo, hi in sorted(spans):
            if lo <= cursor <= hi:
                cursor = hi
            if cursor >= end:
                return True
        return False
    if (isinstance(observation, str) and len(observation) >= 16
            and _visible_in_messages(messages, observation)):
        return True
    return None


def _unchanged_request_number(
        measurement: object, page: Mapping[str, object] | None,
        args: Mapping[str, object], start: int) -> int | None:
    """Only a prior delivered default page may become an unchanged notice."""
    from kernel_read_receipts import enabled as allocator_enabled
    if allocator_enabled():
        return None  # delivery request numbers are never source-presence proof
    if page is None or start != 0 or any(
            args.get(key) not in (None, "", 0)
            for key in ("line", "start_line", "end_line", "symbol", "cursor",
                        "column", "max_lines", "max_chars", "page_size")):
        return None
    prior = page.get("delivered_request_number")
    current = getattr(measurement, "_frame_budget_request_count", None)
    if (type(prior) is not int or type(current) is not int
            or prior < 1 or current <= prior):
        return None
    return prior


def record_serialized_read_pages(
        measurement: object, messages: Sequence[Mapping[str, object]],
        request_number: int) -> None:
    """Mark cached pages only when their host reply survived the request wire."""
    from kernel_code_bookmarks import enabled as bookmarks_enabled
    if not bookmarks_enabled():
        return
    if type(request_number) is not int or request_number < 1:
        return
    cache = getattr(measurement, "_read_contract_source_cache", None)
    if not isinstance(cache, OrderedDict):
        return
    replies = [message for message in messages
               if isinstance(message, Mapping) and message.get("role") == "tool"]
    from kernel_request_source_window import parse_model_source_window, verify_model_source_window
    windows: dict[str, list[str]] = {}
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.startswith("[Current source:"):
            continue
        metadata = parse_model_source_window(content)
        path = metadata.get("path") if isinstance(metadata, Mapping) else None
        if isinstance(path, str):
            windows.setdefault(path, []).append(content)
    for identity, entry in cache.items():
        path = identity.rsplit("::", 1)[-1]
        source = (entry.content.decode("utf-8", errors="replace")
                  if isinstance(entry.content, bytes) else None)
        verified_windows = (
            [window for window in windows.get(path, ())
             if verify_model_source_window(window, path=path, source=source)]
            if isinstance(source, str) else ())
        for page in entry.pages.values():
            page_content = page.get("content")
            in_window = (isinstance(page_content, str) and bool(page_content)
                         and any(page_content in window for window in verified_windows))
            if _visible_in_messages(replies, page.get("observation")) or in_window:
                page["delivered_request_number"] = request_number


def _unchanged_text(path: str, request_number: int) -> str:
    from kernel_code_bookmarks import enabled as bookmarks_enabled
    if not bookmarks_enabled():
        return (f"[read] {path[:120]} unchanged since request {request_number}; "
                "request an explicit line range for the exact bytes.")
    return (f"[read] {path[:120]} unchanged since request {request_number}; "
            "the exact range was previously delivered.")


def _dropped_range_withheld(
        measurement: object, relative_path: str, effective_range: object,
) -> bool:
    notice = getattr(measurement, "_request_dropped_ranges_notice", None)
    if not isinstance(notice, str) or "[Request diet: dropped source ranges]" not in notice:
        return False
    bounds = effective_range if isinstance(effective_range, Mapping) else None
    start = bounds.get("start_line") if bounds is not None else None
    end = bounds.get("end_line") if bounds is not None else None
    has_bounds = (
        type(start) is int and type(end) is int and start >= 1 and end >= start
    )
    for line in notice.splitlines():
        match = re.match(r"^- (.+):(\d+)-(\d+) revision=\S+ reason=\S+$", line.strip())
        if match is None:
            continue
        path, dropped_start, dropped_end = match.groups()
        if path.replace("\\", "/") != relative_path:
            continue
        if not has_bounds:
            return True
        # Read metadata uses an exclusive end line; diet notices use inclusive ends.
        if start < int(dropped_end) + 1 and int(dropped_start) < end:
            return True
    return False


def _withheld_from_wire(
        measurement: object, root: Path, p: Path, effective_range: object = None,
) -> bool:
    """True when the exact requested source span is absent from this request wire."""
    raw_paths = getattr(measurement, "_request_deferred_source_paths", ())
    try:
        relative = p.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return False
    deferred_paths = (
        {str(path).replace("\\", "/").strip() for path in raw_paths}
        if isinstance(raw_paths, Sequence)
        and not isinstance(raw_paths, (str, bytes, bytearray))
        else set()
    )
    return relative in deferred_paths or _dropped_range_withheld(
        measurement, relative, effective_range,
    )


def _reuse_text(path: str, revision: str, requested: object,
                effective: object) -> str:
    path_label = path[:120]
    requested_label = json.dumps(requested, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":"))[:120]
    effective_label = json.dumps(effective, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":"))[:120]
    text = (f"[read reuse] path={path_label} revision={revision[:80]} "
            f"requested={requested_label} effective={effective_label}; "
            "the source bytes may be absent from the current request until final visibility qualification; this result omits duplicate bytes.")
    return text if len(text) <= 512 else text[:509] + "..."


def _retention_revision(measurement: object, step: object) -> int:
    for name in ("workspace_revision", "current_revision"):
        value = getattr(measurement, name, None)
        try:
            revision = int(value)
        except (TypeError, ValueError):
            continue
        if revision >= 0:
            return revision
    try:
        return max(0, int(step))
    except (TypeError, ValueError):
        return 0


def _observe_retained_source(
        retained: object, path: str, content: bytes, *, measurement: object,
        step: object) -> None:
    """Adapt legacy byte retention and world-fact text retention at one seam."""
    observer = getattr(retained, "observe_source", None)
    if not callable(observer):
        raise TypeError("retained source store has no observe_source method")
    evidence_ref = f"read@{step}"
    try:
        parameters = inspect.signature(observer).parameters
    except (TypeError, ValueError):
        parameters = {}
    if {"path", "content", "revision", "evidence_ref"} <= set(parameters):
        observer(
            path=path,
            content=content.decode("utf-8", errors="replace"),
            revision=_retention_revision(measurement, step),
            evidence_ref=evidence_ref,
        )
        return
    observer(path, content, evidence_ref)


def _ordinary_read_receipt(step: object, raw: str, start: int, reason: str) -> dict[str, object]:
    """Keep a chargeable read fact even when no source bytes exist to reuse."""
    from kernel_read_reuse import ORDINARY_READ, ReadReuseReceipt

    ordinal = int(step) if str(step).isdigit() else 0
    return ReadReuseReceipt(
        f"read:{step}:{raw}:{start}", ordinal, ORDINARY_READ, None, b"",
        reason=reason,
    ).as_dict()


def _append_decoding_note(text: str, metadata: Mapping[str, object],
                          request: NormalizedReadRequest) -> str:
    note = metadata.get("decoding_note")
    result = text + "\n" + note if isinstance(note, str) else text
    return result if len(result) <= request.max_chars and (
        request.max_bytes is None or len(result.encode("utf-8")) <= request.max_bytes) else text


def _record_requested_byte_delivery(
        delivery: MutableMapping[str, object] | None, *, status: str,
        content: str = "", metadata: Mapping[str, object] | None = None,
) -> None:
    """Record bytes returned by this request, excluding proof-backed reuse stubs."""
    from kernel_gate_switches import deliver_requested_bytes_enabled

    if delivery is None or not deliver_requested_bytes_enabled():
        return
    delivered = content.encode("utf-8", errors="replace") if status == "DELIVERED" else b""
    delivery.update({
        "delivery_status": status,
        "requested_bytes_delivered": len(delivered),
    })
    page_digest = (metadata or {}).get("page_bytes_sha256")
    if isinstance(page_digest, str) and page_digest:
        delivery["requested_bytes_sha256"] = page_digest
    elif status == "DELIVERED":
        delivery["requested_bytes_sha256"] = (
            "sha256:" + hashlib.sha256(delivered).hexdigest())


def _stale_coordinate_result(expected: object, current: str, *, display: str,
                             delivery: MutableMapping[str, object] | None,
                             step: object, raw: str, start: int
                             ) -> tuple[str, str, None] | None:
    if not isinstance(expected, str) or not expected or expected == current:
        return None
    if delivery is not None:
        delivery.update({
            "host_outcome": "STALE", "result": "STALE_REVISION",
            "expected_revision": expected, "revision": current,
            "clip_reason": "stale_coordinate", "effective_range": None,
            "next_cursor": None, "byte_length": 0,
            "read_reuse": _ordinary_read_receipt(step, raw, start, "stale_coordinate"),
        })
    path = display[:160]
    observation = (f"[read stale] path={path} expected_revision={expected} "
                   f"current_revision={current}; coordinates expired, refresh the source outline.")
    return "STALE_REVISION", observation, None


def _missing_read_message(root: Path, raw: str, display: str, arguments: Mapping[str, object],
                          measurement: object) -> str:
    if arguments.get("path") == raw and re.fullmatch(r"stateframe-task-[0-9a-f]{64}", raw):
        from kernel_guaranteed_floor import certified_floor_task
        from kernel_working_set_paging import has_certified_task_page

        path = "@" + raw
        capture = getattr(measurement, "_active_capture", None)
        if certified_floor_task(capture, path) is not None or has_certified_task_page(measurement, path):
            if len(arguments) > 1:
                return (f'MISSING: this task reference needs its leading @. Retry with path="{path}" '
                        "and the same read arguments.")
            return f'MISSING: this task reference needs its leading @. Use read(path="{path}").'
    return missing_path_message(root, display)


def execute_read(root: Path, p: Path, raw: str, display: str, start: int, *,
                 args: object, measurement: object, step: object,
                 policy: object | None = None,
                 delivery: MutableMapping[str, object] | None = None,
                 visible_messages: Sequence[Mapping[str, object]] | None = None,
                 page_line_limit: int | None = None,
                 page_byte_limit: int | None = None,
                 fit_on_next_request: bool = False,
                 ) -> tuple[str, str, bytes | None]:
    """Read ``p`` exactly as the runner does.  Returns (result_class, observation, bytes)."""
    import sys
    unit_module = sys.modules.get("kernel_unit_policy")
    unit_policy = unit_module.active() if unit_module is not None else None
    if unit_policy is not None:
        try:
            relative = p.relative_to(root).as_posix()
        except ValueError:
            relative = raw
        if not (unit_policy.visible_scope(relative) if p.is_dir()
                else unit_policy.visible(relative)):
            journal = getattr(measurement, "journal", None)
            if journal is not None:
                journal.emit("unit_hidden_path", producer="read", path=relative)
            if delivery is not None:
                delivery.update({"host_outcome": "REFUSED", "failure_class": "HIDDEN_PATH"})
            return "HIDDEN_PATH", f"REFUSED HIDDEN_PATH: {relative} is withheld", None
    read_bytes: bytes | None = None
    from kernel_reread_result_truth import enabled as result_truth_enabled, result_note
    from kernel_read_receipts import enabled as allocator_enabled
    from kernel_read_receipts import hero_source_evidence_enabled, source_first_enabled

    # An accepted paging layout already owns continuation admission. Its byte
    # budget and cursor witness must survive the next native read.
    paging = getattr(getattr(measurement, "working_set_state", None), "paging_layout", None)
    source_first = (paging is None and fit_on_next_request
                    and getattr(measurement, "_active_capture", None) is not None
                    and source_first_enabled() and getattr(measurement, "owner", None) is not None
                    and _receipt_relative_path(root, p) is not None)
    result_truth = result_truth_enabled() or allocator_enabled()
    sent_messages = _sent_read_messages(measurement)
    if sent_messages is not None:
        visible_messages = sent_messages
    read_arguments = args if isinstance(args, Mapping) else {}
    plain_read = start == 0 and not any(
        read_arguments.get(key) not in (None, "", 0)
        for key in ("line", "start_line", "end_line", "cursor", "symbol", "column",
                    "max_lines", "max_chars", "page_size")
    )
    # Whole-source recovery needs a request boundary to fit or an explicit
    # provider-wire view from a standalone caller. Legacy paging stays intact.
    whole_file_read = plain_read and hero_source_evidence_enabled() and (
        source_first or (not fit_on_next_request and visible_messages is not None)
    )
    if delivery is not None:
        # A requested read is chargeable even when authorization or the host
        # reports a typed failure; callers must not silently erase its receipt.
        delivery["budget_charge"] = 1
    meter = getattr(measurement, "host_cost_meter", None)
    if not isinstance(meter, PhaseMeter):
        meter = PhaseMeter()
        try:
            setattr(measurement, "host_cost_meter", meter)
        except (AttributeError, TypeError):
            pass
    started = time.perf_counter_ns()
    delivery_elapsed_ns = 0
    delivery_segment_started: int | None = started
    try:
        # The next request, with its actual output allocation and template, owns
        # fitting. The pager still bounds I/O and honors caller coordinates.
        request = normalize_read_request(
            args, default_start_line=start + 1,
            page_line_limit=None if source_first or whole_file_read else page_line_limit,
            page_byte_limit=None if source_first or whole_file_read else page_byte_limit,
            prefer_full_range=source_first,
            whole_file=whole_file_read,
        )
        if not p.exists():
            if delivery is not None:
                delivery.update({"host_outcome": UNKNOWN, "failure_class": "missing"})
                delivery["read_reuse"] = _ordinary_read_receipt(step, raw, start, "source_missing")
            message = _missing_read_message(root, raw, display, read_arguments, measurement)
            return "MISSING", message, None
        if p.is_dir():
            _cursor = args.get("cursor") if isinstance(args, Mapping) else None
            _page_size = args.get("page_size") if isinstance(args, Mapping) else None
            page = (unit_policy.directory_page(root, p, display, cursor=_cursor,
                                               page_size=_page_size)
                    if unit_policy is not None else directory_page(
                        p, display, cursor=_cursor, requested_page_size=_page_size,
                        policy=policy))
            if delivery is not None:
                delivery.update(page.metadata)
                if page.evidence_digest:
                    delivery["page_evidence_digest"] = page.evidence_digest
                delivery["host_outcome"] = "OBSERVED"
                delivery["read_reuse"] = _ordinary_read_receipt(step, raw, start, "directory_listing")
            return "DIRECTORY", page.text, None
        identity = _source_identity(root, p)
        generation = _workspace_generation(measurement)
        try:
            signature = _file_signature(p)
        except (OSError, AttributeError, TypeError):  # cache key only; the read records its own failure
            signature = None
        expected_revision = request.arguments.get("expected_revision")
        fresh_revision_bytes: bytes | None = None
        if expected_revision:
            # Revision-pinned reads bypass stat-keyed content so coordinates
            # are checked against current bytes, even when a cache has a page.
            fresh_revision_bytes, opened_signature = _read_regular_file(p)
            try:
                signature = _file_signature(p)
            except OSError:
                signature = None
            if signature != opened_signature:
                signature = None
            cache_entry = (_store_source(
                measurement, identity, fresh_revision_bytes, signature, generation,
            ) if signature is not None else None)
        else:
            cache_entry = (_cached_source(measurement, identity, signature, generation)
                           if signature is not None else None)
        cached_page = (_cached_page_for_request(cache_entry, request, identity)
                       if cache_entry is not None else None)
        if cache_entry is not None:
            stale = _stale_coordinate_result(
                expected_revision, cache_entry.revision, display=display,
                delivery=delivery, step=step, raw=raw, start=start,
            )
            if stale is not None:
                return stale
        if (cached_page is not None and read_captures_enabled() and not source_first
                and str(cached_page[1].get("metadata", {}).get("result_class", "OK")) == "OK"):
            # A1b: a cached page that overflows the fresh-exposure allowance is
            # re-rendered shorter by the live path instead of being replayed whole.
            from kernel_read_admission import fits as admission_fits, spend as admission_spend
            cached_text = str(cached_page[1].get("observation", ""))
            if not admission_fits(measurement, visible_messages, cached_text):
                cached_page = None
            elif cache_entry is not None and cache_entry.content is None:
                # The replay below bypasses admit(); charge it so the batch total stays truthful.
                admission_spend(measurement, visible_messages, cached_text, path=display)
        if cache_entry is not None and cache_entry.content is None and cached_page is not None:
            cached_key, page = cached_page
            cached_metadata = dict(page.get("metadata", {}))
            cached_content = str(page.get("content", ""))
            if read_captures_enabled():
                try:
                    capture_read(
                        measurement, path=_receipt_relative_path(root, p),
                        metadata=cached_metadata, payload=cached_content,
                        original_page=str(page.get("observation", "")), source="page_cache",
                        arguments=request.arguments, skip_reason=uncaptured_path_reason(root, p))
                except Exception as error:
                    capture_failed(measurement, error)
                    if allocator_enabled():
                        # No successful page may escape without durable exposure debt.
                        if delivery is not None:
                            delivery.update({
                                "result_class": "ERROR", "host_outcome": ENVIRONMENT,
                                "failure_class": "capture_failed", "error_type": type(error).__name__,
                                "effective_range": None, "delivery_status": "WITHHELD",
                                "requested_bytes_delivered": 0,
                            })
                        return "ERROR", f"Read failed for {raw}: {type(error).__name__}. Retry or choose another path.", None
            cached_observation = str(page.get("observation", ""))
            effective = cached_metadata.get("effective_range")
            dedup_receipt: dict[str, object] = {
                "schema": "stateframe-read-dedup/1",
                "status": "CACHED_BYTES",
                "key": cached_key,
                "revision": cache_entry.revision,
                "effective_range": effective,
            }
            observation = cached_observation
            from kernel_gate_switches import deliver_requested_bytes_enabled
            deliver_requested = deliver_requested_bytes_enabled() or result_truth
            cached_full_source = _cached_complete_file(
                cached_content, cached_metadata, cache_entry.revision)
            visibility_range = (None if whole_file_read
                                else cached_metadata.get("effective_range"))
            requested_content_visible = (
                not cached_metadata.get("truncated") and _requested_source_bytes_visible(
                    visible_messages, display, cached_full_source, cache_entry.revision,
                    visibility_range,
                )
            )
            from kernel_code_bookmarks import enabled as bookmarks_enabled
            repeat_request = (_unchanged_request_number(
                measurement, page, request.arguments, start)
                if bookmarks_enabled() else None)
            if repeat_request is not None and not requested_content_visible:
                repeat_request = None
            if (repeat_request is not None and not _withheld_from_wire(
                    measurement, root, p, cached_metadata.get("effective_range"))):
                dedup_receipt["status"] = "UNCHANGED_VISIBLE"
                observation = _unchanged_text(display, repeat_request)
            elif (not deliver_requested and not _withheld_from_wire(
                    measurement, root, p, cached_metadata.get("effective_range"))
                    and requested_content_visible
                    and _visible_in_messages(visible_messages, cached_observation)):
                dedup_receipt["status"] = "UNCHANGED_VISIBLE"
                observation = _reuse_text(
                    display, cache_entry.revision,
                    cached_metadata.get("requested_range"), effective,
                )
            cached_metadata["read_dedup"] = dedup_receipt
            if delivery is not None:
                delivery.update(cached_metadata)
                from kernel_code_bookmarks import enabled as bookmarks_enabled
                if bookmarks_enabled():
                    delivery["read_dedup"] = dedup_receipt
                delivery["host_outcome"] = "OBSERVED"
                delivery["read_reuse"] = _ordinary_read_receipt(
                    step, raw, start, "cached_exact_page")
                _record_requested_byte_delivery(
                    delivery,
                    status="DELIVERED" if observation == cached_observation else "REUSED_PROVEN",
                    content=cached_content, metadata=cached_metadata,
                )
            if measurement.step_ledger is not None:
                try:
                    evidence_path = p.resolve().relative_to(root.resolve()).as_posix()
                except ValueError:
                    evidence_path = str(p.resolve())
                measurement.step_ledger.read_evidence(
                    path=evidence_path, requested_path=raw,
                    revision=cache_entry.revision, content=cached_content,
                    start_line=int(cached_metadata.get("start_line", start + 1)),
                    returned_lines=(int(cached_metadata["selected_end_line"])
                                    - int(cached_metadata.get("start_line", start + 1)) + 1),
                    total_lines=int(cached_metadata.get("total_lines", 0)),
                    delivery_status=(str(delivery.get("delivery_status"))
                                     if delivery is not None and deliver_requested else None),
                    delivered_bytes=(int(delivery.get("requested_bytes_delivered", 0))
                                     if delivery is not None and deliver_requested else None))
            if str(cached_metadata.get("result_class", "OK")) == "OK":
                try:
                    from kernel_read_reuse_visibility import remember_read_span
                    remember_read_span(
                        measurement, root, p, cache_entry.revision,
                        cached_metadata, cached_content,
                    )
                except (AttributeError, OSError, TypeError, ValueError):
                    pass
            if observation == cached_observation:
                observation = _append_decoding_note(observation, cached_metadata, request)
            if (str(cached_metadata.get("result_class", "OK")) == "OK"
                    and result_truth and repeat_request is None):
                note = result_note(
                    measurement, identity, generation, cache_entry.revision, step,
                    requested_range=cached_metadata.get("requested_range"),
                    effective_range=cached_metadata.get("effective_range"),
                    content_present=requested_content_visible)
                if note:
                    observation += "\n" + note
            return str(cached_metadata.get("result_class", "OK")), observation, None

        file_cache_hit = False
        if cache_entry is not None and cache_entry.content is not None:
            file_cache_hit = True
            read_bytes = cache_entry.content
        else:
            if fresh_revision_bytes is not None:
                read_bytes = fresh_revision_bytes
            else:
                read_bytes, opened_signature = _read_regular_file(p)
                try:
                    after_signature = _file_signature(p)
                except OSError:
                    after_signature = None
                if (signature is not None and after_signature == signature
                        and opened_signature == signature):
                    cache_entry = _store_source(
                        measurement, identity, read_bytes, signature, generation)
                else:
                    signature = after_signature
        current_revision = cache_entry.revision if cache_entry is not None else (
            "sha256:" + hashlib.sha256(read_bytes).hexdigest())
        stale = _stale_coordinate_result(
            expected_revision, current_revision, display=display,
            delivery=delivery, step=step, raw=raw, start=start,
        )
        if stale is not None:
            return stale
        now = time.perf_counter_ns()
        delivery_elapsed_ns += now - (delivery_segment_started or now)
        delivery_segment_started = now
        if measurement.retained is not None and b"\0" not in read_bytes:
            # Retention has its own extraction/binding/journaling meters; do not
            # attribute its work to the request-delivery phase.
            delivery_segment_started = None
            retained_meter = getattr(measurement.retained, "cost_meter", None)
            if isinstance(retained_meter, PhaseMeter) and retained_meter is not meter:
                # Source phases and read phases share one bounded receipt; this
                # avoids merging cumulative snapshots on every reread.
                try:
                    measurement.retained.cost_meter = meter
                except (AttributeError, TypeError):
                    pass
            try:
                retained_path = p.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                measurement.journal.emit('retained_external_read_unbound', requested_path=str(p))
            else:
                _observe_retained_source(
                    measurement.retained,
                    retained_path,
                    read_bytes,
                    measurement=measurement,
                    step=step,
                )
                trace = getattr(measurement.retained, "trace", ())
                if delivery is not None and trace:
                    latest = trace[-1]
                    if isinstance(latest, Mapping):
                        parser_status = latest.get("parser_status")
                        if parser_status is not None:
                            delivery["parser_status"] = parser_status
                            delivery["source_observation_outcome"] = (
                                "UNKNOWN" if parser_status == UNKNOWN else "OBSERVED"
                            )
        delivery_segment_started = time.perf_counter_ns()
        reuse_dispatch = None
        try:
            from kernel_read_reuse import runtime_dispatch
            options = request.arguments
            range_requested = start != 0 or any(
                options.get(key) not in (None, "", 0)
                for key in ("line", "start_line", "end_line", "symbol", "cursor",
                            "column", "max_lines", "max_chars", "page_size")
            )
            relative = p.resolve().relative_to(root.resolve()).as_posix()
            reuse_dispatch = runtime_dispatch(
                measurement, relative, start,
                range_requested=range_requested,
                current_content=read_bytes,
            )
        except (OSError, TypeError, ValueError, RuntimeError):
            reuse_dispatch = None
        shaped: dict[str, object] = {}
        source = deliver_source(read_bytes, display, start, args=request, metadata_out=shaped)
        if read_captures_enabled() and not source_first:
            # A1b admission BEFORE capture: the capture covers exactly the delivered range.
            from kernel_read_admission import admit as admit_fresh_page
            source = admit_fresh_page(
                measurement, raw=read_bytes, display=display, start=start, request=request,
                source=source, visible_messages=visible_messages)
            shaped.clear()
            shaped.update(source.metadata)
        if read_captures_enabled() and source.result_class == "OK":
            try:
                capture_read(
                    measurement, path=_receipt_relative_path(root, p),
                    metadata=source.metadata, payload=source.content, original_page=source.text,
                    source="file_cache" if file_cache_hit else "disk", arguments=request.arguments,
                    skip_reason=uncaptured_path_reason(root, p))
            except Exception as error:
                capture_failed(measurement, error)
                if allocator_enabled():
                    # Fail before reuse, caching or visibility can claim delivery.
                    if delivery is not None:
                        delivery.update({
                            "result_class": "ERROR", "host_outcome": ENVIRONMENT,
                            "failure_class": "capture_failed", "error_type": type(error).__name__,
                            "effective_range": None, "delivery_status": "WITHHELD",
                            "requested_bytes_delivered": 0,
                        })
                    return "ERROR", f"Read failed for {raw}: {type(error).__name__}. Retry or choose another path.", None
        if source.result_class == "OK":
            try:
                from kernel_read_reuse_visibility import remember_read_span
                remember_read_span(
                    measurement, root, p, source.metadata.get("revision"),
                    source.metadata, source.content,
                )
            except (AttributeError, OSError, TypeError, ValueError):
                pass
        observation = source.text
        if source.result_class == "OK":
            observation = _append_decoding_note(observation, source.metadata, request)
        dedup_key = _page_cache_key(
            request, identity, str(source.metadata.get("revision") or ""),
            source.metadata, source.content)
        duplicate = (cache_entry.pages.get(dedup_key)
                     if cache_entry is not None and source.result_class == "OK" else None)
        from kernel_code_bookmarks import enabled as bookmarks_enabled
        if duplicate is None and bookmarks_enabled() and source.result_class == "OK":
            replay = getattr(measurement, "_read_page_delivery_replay", None)
            number = replay.get(dedup_key) if isinstance(replay, Mapping) else None
            if type(number) is int and number > 0:
                duplicate = {"delivered_request_number": number}
        visibility_range = (None if whole_file_read
                            else source.metadata.get("effective_range"))
        requested_content_visible = (
            not source.metadata.get("truncated") and _requested_source_bytes_visible(
                visible_messages, display, read_bytes,
                source.metadata.get("revision"), visibility_range,
            )
        )
        repeat_request = (_unchanged_request_number(
            measurement, duplicate, request.arguments, start)
            if bookmarks_enabled() else None)
        if repeat_request is not None and (
                not requested_content_visible or _withheld_from_wire(
                    measurement, root, p, source.metadata.get("effective_range"))):
            repeat_request = None
        dedup_receipt: dict[str, object] = {
            "schema": "stateframe-read-dedup/1",
            "status": "CACHE_DELIVERED" if file_cache_hit else "EXECUTED",
            "key": dedup_key,
            "revision": source.metadata.get("revision"),
            "effective_range": source.metadata.get("effective_range"),
        }
        from kernel_gate_switches import deliver_requested_bytes_enabled
        deliver_requested = deliver_requested_bytes_enabled() or result_truth
        if duplicate is not None:
            prior_text = duplicate.get("observation")
            if repeat_request is not None:
                dedup_receipt["status"] = "UNCHANGED_VISIBLE"
                observation = _unchanged_text(display, repeat_request)
            elif (not deliver_requested and not _withheld_from_wire(
                    measurement, root, p, source.metadata.get("effective_range"))
                    and requested_content_visible
                    and _visible_in_messages(visible_messages, prior_text)):
                dedup_receipt["status"] = "UNCHANGED_VISIBLE"
                observation = _reuse_text(
                    display, str(source.metadata.get("revision") or ""),
                    source.metadata.get("requested_range"),
                    source.metadata.get("effective_range"),
                )
            elif file_cache_hit:
                dedup_receipt["status"] = "CACHED_BYTES"
            else:
                dedup_receipt["status"] = "REEXECUTED"
        if cache_entry is not None and source.result_class == "OK":
            cache_entry.pages[dedup_key] = {
                "observation": source.text,
                "content": source.content,
                "revision": source.metadata.get("revision"),
                "effective_range": source.metadata.get("effective_range"),
                "metadata": dict(source.metadata),
                "request_fingerprint": _page_request_fingerprint(
                    request, identity, str(source.metadata.get("revision") or "")),
                "delivered_request_number": (
                    duplicate.get("delivered_request_number")
                    if isinstance(duplicate, Mapping) else None),
            }
            cache_entry.pages.move_to_end(dedup_key)
            while len(cache_entry.pages) > _READ_CACHE_MAX_PAGES_PER_FILE:
                cache_entry.pages.popitem(last=False)
        shaped["read_dedup"] = dedup_receipt
        if reuse_dispatch is not None and reuse_dispatch.exact_bytes_delivered:
            shaped["read_cache_dispatch"] = reuse_dispatch.as_dict()
        if delivery is not None:
            delivery.update(shaped)
            delivery["host_outcome"] = (
                "OBSERVED" if source.result_class in {"OK", "OUT_OF_RANGE", "BINARY"}
                else "UNKNOWN"
            )
            if source.result_class == "BINARY":
                delivery.update({"failure_class": "BINARY_FILE", "delivery_status": "WITHHELD",
                                 "requested_bytes_delivered": 0})
            if source.result_class != "OK":
                delivery["read_reuse"] = _ordinary_read_receipt(
                    step, raw, start, "binary_file" if source.result_class == "BINARY"
                    else f"host_result:{source.result_class}")
            if source.result_class == "OK":
                exact_reuse = False
                try:
                    from kernel_read_reuse import ReadRequest, content_handle, decide_read
                    relative = p.resolve().relative_to(root.resolve()).as_posix()
                    generation = getattr(measurement, "workspace_revision",
                                         getattr(measurement, "current_revision", step))
                    handle = content_handle(
                        relative, read_bytes or b"",
                        workspace_scope=str(getattr(measurement, "workspace_scope", root.resolve())),
                        workspace_generation=str(generation),
                        decoding=str(source.metadata.get("decoding", "utf-8")),
                        presentation_version=str(source.metadata.get("presentation_version", "read-page/1")),
                    )
                    request = ReadRequest(
                        f"read:{step}:{relative}:{start}", relative,
                        int(source.metadata.get("byte_start", 0)),
                        int(source.metadata.get("byte_end", len(read_bytes or b""))),
                        workspace_scope=handle.workspace_scope,
                        workspace_generation=handle.workspace_generation,
                        decoding=handle.decoding,
                        presentation_version=handle.presentation_version,
                    )
                    receipt = decide_read(
                        handle, request,
                        getattr(measurement, "read_delivery_proofs", ()),
                        ordinal=int(step) if str(step).isdigit() else 0,
                    )
                    delivery["read_reuse"] = receipt.as_dict()
                    exact_reuse = receipt.exact_bytes_delivered
                except (OSError, TypeError, ValueError, RuntimeError):
                    # Reuse is advisory; inability to construct its proof never
                    # suppresses the ordinary exact read already in progress.
                    delivery["read_reuse"] = {
                        "schema": "stateframe-read-reuse/1", "status": "ORDINARY_READ",
                        "reason": "reuse_planner_unavailable", "budget_charge": 1,
                    }
                if deliver_requested:
                    if (repeat_request is not None
                            or (exact_reuse and not result_truth
                                and requested_content_visible)):
                        reuse = delivery.get("read_reuse")
                        reuse_status = (reuse.get("status")
                                        if isinstance(reuse, Mapping) else None)
                        from kernel_code_bookmarks import enabled as bookmarks_enabled
                        dedup_receipt["status"] = (
                            "UNCHANGED_VISIBLE" if (bookmarks_enabled() and repeat_request is not None)
                            or reuse_status == "UNCHANGED_VISIBLE"
                            else "CACHED_BYTES")
                        observation = (_unchanged_text(display, repeat_request)
                                       if repeat_request is not None else _reuse_text(
                                           display, str(source.metadata.get("revision") or ""),
                                           source.metadata.get("requested_range"),
                                           source.metadata.get("effective_range")))
                        _record_requested_byte_delivery(
                            delivery, status="REUSED_PROVEN",
                            content=source.content, metadata=source.metadata,
                        )
                    else:
                        _record_requested_byte_delivery(
                            delivery, status="DELIVERED",
                            content=source.content, metadata=source.metadata,
                        )
            elif deliver_requested:
                _record_requested_byte_delivery(delivery, status="WITHHELD")
        if measurement.step_ledger is not None:
            # Legacy information policy can permit external reads. Keep their
            # absolute identity without claiming workspace freshness.
            try:
                evidence_path = p.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                evidence_path = str(p.resolve())
            measurement.step_ledger.read_evidence(
                path=evidence_path, requested_path=raw,
                revision=str(source.metadata.get("revision") or "UNKNOWN"),
                content=source.content,
                start_line=int(source.metadata.get("start_line", start + 1)),
                returned_lines=(int(source.metadata["selected_end_line"])
                                - int(source.metadata.get("start_line", start + 1)) + 1
                                if source.result_class == "OK" else 0),
                total_lines=int(source.metadata.get("total_lines", 0)),
                delivery_status=(str(delivery.get("delivery_status"))
                                 if delivery is not None and deliver_requested else None),
                delivered_bytes=(int(delivery.get("requested_bytes_delivered", 0))
                                 if delivery is not None and deliver_requested else None))
        if delivery_segment_started is not None:
            delivery_elapsed_ns += time.perf_counter_ns() - delivery_segment_started
            delivery_segment_started = None
        if source.result_class == "OK" and result_truth and repeat_request is None:
            note = result_note(
                measurement, identity, _workspace_generation(measurement),
                source.metadata.get("revision"), step,
                requested_range=source.metadata.get("requested_range"),
                effective_range=source.metadata.get("effective_range"),
                content_present=requested_content_visible)
            if note:
                observation += "\n" + note
        return source.result_class, observation, None if source.result_class == "BINARY" else read_bytes
    except ReadArgumentError as error:
        repair = error.as_dict(path=raw)
        if delivery is not None:
            coordinate_fields = (
                "line", "start_line", "end_line", "cursor", "max_lines",
                "max_chars", "symbol", "column",
            )
            requested_range = ({key: args[key] for key in coordinate_fields if key in args}
                               if isinstance(args, Mapping) else {})
            delivery.update({
                "schema": repair["schema"], "argument_error": repair,
                "revision": None, "requested_range": requested_range,
                "effective_range": None, "next_cursor": None,
                "clip_reason": "invalid_request", "host_outcome": "OBSERVED",
                "failure_class": "read_contract",
                "byte_length": 0,
                "page_bytes_sha256": "sha256:" + hashlib.sha256(b"").hexdigest(),
                "read_reuse": _ordinary_read_receipt(step, raw, start, "invalid_read_arguments"),
            })
        return "INVALID_ARGUMENT", json.dumps(
            repair, sort_keys=True, ensure_ascii=False, separators=(",", ":")), None
    except _NonRegularReadPath:
        message = f"REFUSED NON_REGULAR_FILE: {display} is not a regular file."
        if delivery is not None:
            delivery.update({
                "schema": "read-page/1", "path": display, "effective_range": None,
                "result_class": "NON_REGULAR_FILE", "refusal_cause": "non_regular_file",
                "byte_length": 0,
                "host_outcome": "REFUSED", "failure_class": "NON_REGULAR_FILE",
                "delivery_status": "WITHHELD",
                "requested_bytes_delivered": 0,
                "read_reuse": _ordinary_read_receipt(step, raw, start, "non_regular_file"),
            })
        return "NON_REGULAR_FILE", message, None
    except OSError as error:
        if delivery is not None:
            delivery.update({
                "host_outcome": "ENVIRONMENT",
                "failure_class": "host",
                "error_type": type(error).__name__,
            })
            delivery.setdefault("read_reuse", _ordinary_read_receipt(step, raw, start, "host_error"))
        return "ERROR", f"Read failed for {raw}: {type(error).__name__}. Retry or choose another path.", read_bytes
    except TypeError as error:
        if delivery is not None:
            delivery.update({
                "host_outcome": ENVIRONMENT,
                "failure_class": "retention_contract",
                "error_type": type(error).__name__,
            })
            delivery.setdefault("read_reuse", _ordinary_read_receipt(step, raw, start, "retention_contract"))
        return "ERROR", f"Read failed for {raw}: {type(error).__name__}. Retry or choose another path.", read_bytes
    except RuntimeError as error:
        if delivery is not None:
            delivery.update({
                "host_outcome": ENVIRONMENT,
                "failure_class": "retention_or_delivery",
                "error_type": type(error).__name__,
            })
            delivery.setdefault("read_reuse", _ordinary_read_receipt(step, raw, start, "retention_or_delivery"))
        return "ERROR", f"Read failed for {raw}: {type(error).__name__}. Retry or choose another path.", read_bytes
    except ValueError as error:
        # Directory pagination is a model-visible argument boundary.  Letting a
        # stale/foreign cursor escape as an unknown effect strands the action
        # continuation; return a typed repair that can be retried without losing
        # the normal read receipt.
        reason = " ".join(str(error).split())[:240] or "the continuation is invalid"
        code = "INVALID_READ_CURSOR" if "cursor" in reason.lower() or "continuation" in reason.lower() else "INVALID_READ_ARGUMENT"
        repair = {
            "schema": "stateframe-read-argument-repair/1",
            "status": "REJECTED",
            "code": code,
            "tool": "read",
            "field": "cursor" if code == "INVALID_READ_CURSOR" else "arguments",
            "path": raw,
            "reason": reason,
            "repair": {
                "action": "read",
                "arguments": {
                    "path": raw,
                    "page_size": (args.get("page_size")
                                   if isinstance(args, Mapping) else None),
                },
                "instruction": "retry without cursor or use the latest continuation returned for this path",
            },
        }
        if delivery is not None:
            delivery.update({
                "host_outcome": "UNKNOWN",
                "failure_class": "parser_or_argument",
            })
            delivery["read_reuse"] = _ordinary_read_receipt(step, raw, start, "parser_or_argument")
        return "INVALID_ARGUMENT", json.dumps(repair, sort_keys=True, ensure_ascii=False), read_bytes
    finally:
        if delivery_segment_started is not None:
            delivery_elapsed_ns += time.perf_counter_ns() - delivery_segment_started
        if delivery_elapsed_ns <= 0:
            delivery_elapsed_ns = time.perf_counter_ns() - started
        meter.record(
            "request_delivery",
            delivery_elapsed_ns,
            count=1,
            items=len(read_bytes or b""),
        )


def emit_read_receipt(bolt: object, root: Path, p: Path, raw: str, start: int,
                      result: str, delivery: Mapping[str, object] | None = None, *,
                      new_evidence: bool = False) -> None:
    """E346: read receipts complete the action tape (re-read-rate vital).

    ``new_evidence`` (MR-8 v2 only, from kernel_read_evidence) marks the row as new evidence so
    the router resets its reads-without-action counter. Schema 1 always passes False.
    """
    from kernel_tool_paths import receipt_target_path
    result_status = str(result).upper()
    if result_status in {
            "INVALID_ARGUMENT", "READ_CURSOR_INVALID", "READ_CURSOR_STALE",
            "SYMBOL_NOT_FOUND", "OUT_OF_RANGE", "MISSING"}:
        result_status = "REJECTED"
    elif result_status == "ERROR":
        result_status = "FAILED"
    elif result_status == "DIRECTORY":
        result_status = "OK"
    bolt.receipt("read", f"{raw}@{start + 1}", f"{raw}|{start}",
                 result_status,
                 detail=json.dumps({key: value for key, value in (delivery or {}).items()
                                    if key != "page_evidence_digest"}, sort_keys=True,
                                     ensure_ascii=False, separators=(",", ":"))[:150],
                 target_path=receipt_target_path(root, p),
                 read_contract={field: (delivery or {}).get(field)
                                for field in READ_CONTRACT_FIELDS})
    receipts = getattr(bolt, "_receipts", None)
    if receipts is None:
        receipts = getattr(bolt, "receipts", None)
    if receipts and delivery:
        receipts[-1]["delivery"] = dict(delivery)
    if new_evidence and receipts:
        receipts[-1]["new_evidence"] = True


def dispatch_certified_task_page_read(capture: object, arguments: Mapping[str, object], *,
                            runtime: object) -> tuple[str, str, dict[str, object]] | None:
    """Serve a sealed task continuation without creating product read authority."""
    from kernel_working_set_paging import read_task_page

    if getattr(getattr(runtime, "working_set_state", None), "paging_layout", None) is None:
        return None
    page = read_task_page(capture, arguments)
    if page is None:
        return None
    if page.result_class == "OK":
        from kernel_read_admission import admit
        raw = capture.ticket_identity["text"].encode()
        request = normalize_read_request(arguments)
        page = admit(runtime, raw=raw, display=str(arguments["path"]), start=0, request=request,
                     source=page, visible_messages=None, task_page=True)
    scope = getattr(runtime, "_read_attempt_scope", None)
    if scope is not None:
        scope.finish(page.result_class)
    return page.result_class, page.text, {**page.metadata, "task_page": True}


def dispatch_live_read(root: Path, p: Path, raw: str, display: str, start: int, *,
                       args: object, measurement: object, step: object,
                       bolt: object, policy: object | None, resolved_path: str,
                       visible_messages: Sequence[Mapping[str, object]] | None = None,
                       page_line_limit: int | None = None,
                       page_byte_limit: int | None = None,
                       ) -> tuple[str, str, bytes | None, dict[str, object]]:
    """Run the shared live read executor and close its receipt with the same delivery."""
    delivery: dict[str, object] = {}
    ledger = getattr(measurement, "read_capture_ledger", None)
    capture_count = len(ledger) if ledger is not None else 0
    result, observation, source_bytes = execute_read(
        root, p, raw, display, start, args=args, measurement=measurement,
        step=step, policy=policy, delivery=delivery,
        visible_messages=visible_messages, page_line_limit=page_line_limit,
        page_byte_limit=page_byte_limit, fit_on_next_request=True,
    )
    from kernel_read_once import note_for as read_once_note_for
    read_once_note = read_once_note_for(
        # Bind repeat tracking to the workspace file itself. ``resolved_path``
        # is the tool-facing relative name in the live repair loop.
        measurement, delivery, source_path=p,
    )
    from kernel_reread_result_truth import enabled as result_truth_enabled
    if read_once_note is not None and not result_truth_enabled():
        observation = f"{observation}\n{read_once_note}"
    # A menu decision needs the outcome actually returned to the model, rather
    # than a cache hit (which may still have delivered source bytes).
    from kernel_code_bookmarks import enabled as bookmarks_enabled
    if bookmarks_enabled():
        dedup = delivery.get("read_dedup")
        delivery["unchanged_since_request"] = (
            result == "OK"
            and isinstance(dedup, Mapping)
            and dedup.get("status") == "UNCHANGED_VISIBLE"
            and observation.startswith(f"[read] {display[:120]} unchanged since request ")
            and delivery.get("requested_bytes_delivered", 0) == 0)
    if read_captures_enabled() and result == "OK":
        ledger = getattr(measurement, "read_capture_ledger", None)
        if ledger is not None and len(ledger) > capture_count:
            capture = ledger.all()[-1]
            # Host-only loop accounting, never source-presence authority. Full
            # repeated reads still charge one idle native batch, like before.
            delivery["working_set_repeat_capture"] = len(ledger.by_identity(capture.identity)) > 1
    from kernel_serve_reads import enabled as serve_reads_enabled, note_read_outcome
    if serve_reads_enabled():
        from kernel_gate_switches import deliver_requested_bytes_enabled
        bytes_read = (int(delivery.get("requested_bytes_delivered", 0) or 0)
                      if deliver_requested_bytes_enabled()
                      else len(source_bytes or b""))
        note_read_outcome(
            measurement, resolved_path, result,
            bytes_read=bytes_read,
        )
    # MR-8 v2: an OK read of content the run has not returned before is new evidence.
    new_evidence = result == "OK" and note_read_evidence(measurement, str(p), delivery)
    emit_read_receipt(bolt, root, p, raw, start, result, delivery, new_evidence=new_evidence)
    scope = getattr(measurement, "_read_attempt_scope", None)
    if scope is not None:
        dedup = delivery.get("read_dedup")
        audit_status = {"PermissionError": "PERMISSION", "TimeoutError": "DEADLINE",
                        "FileNotFoundError": "MISSING"}.get(delivery.get("error_type"), result)
        scope.finish(audit_status, dedup=(
            delivery.get("delivery_status") == "REUSED_PROVEN"
            or (isinstance(dedup, Mapping) and dedup.get("status") == "UNCHANGED_VISIBLE")))
    return result, observation, source_bytes, delivery


def dispatch_task_page_read(root: Path, task: str | None, path: str, args: object, *,
                            measurement: object, bolt: object,
                            ) -> tuple[str, str, dict[str, object]]:
    """Deliver a verified virtual task page through the ordinary read receipts."""
    from kernel_source_delivery import DEFAULT_MAX_CHARS
    from kernel_source_delivery import MAX_READ_CHARS

    options = dict(args) if isinstance(args, Mapping) else {}
    if task is None:
        delivery = {
            "result_class": "ERROR", "host_outcome": "ENVIRONMENT",
            "delivery_status": "WITHHELD", "requested_bytes_delivered": 0,
            "error_type": "TaskPageUnavailable",
        }
        observation = (
            f"Read failed for {path}: the verified task page's original content is unavailable."
        )
        emit_read_receipt(bolt, root, root / path, path, 0, "ERROR", delivery)
        return "ERROR", observation, delivery

    raw = task.encode("utf-8")
    # An implicit page read gets the ordinary read default, not the inline head size.
    requested = options.get("max_chars", DEFAULT_MAX_CHARS)
    maximum = min(requested, MAX_READ_CHARS) if type(requested) is int else requested
    options["max_chars"] = maximum
    try:
        request = normalize_read_request(options, default_start_line=1)
    except ReadArgumentError as error:
        # Same repair contract as ordinary reads: the model gets a tool error, the run goes on.
        repair = error.as_dict(path=path)
        delivery = {
            "result_class": "INVALID_ARGUMENT", "host_outcome": "OBSERVED",
            "delivery_status": "WITHHELD", "requested_bytes_delivered": 0,
            "failure_class": "read_contract", "clip_reason": "invalid_request",
            "schema": repair["schema"], "argument_error": repair,
        }
        emit_read_receipt(bolt, root, root / path, path, 0, "INVALID_ARGUMENT", delivery)
        return "INVALID_ARGUMENT", json.dumps(
            repair, sort_keys=True, ensure_ascii=False, separators=(",", ":")), delivery
    source = deliver_source(raw, path, 0, args=request)

    delivery = dict(source.metadata)
    result = source.result_class
    observation = source.text.replace("[read page]", "[Task page]", 1)
    page_bytes = b""
    if result == "OK":
        page_bytes = source.content.encode("utf-8")
        delivery.update(
            host_outcome="OBSERVED",
            delivery_status="DELIVERED",
            requested_bytes_delivered=len(page_bytes),
        )
        if read_captures_enabled():
            try:
                capture = capture_read(
                    measurement, path=path, metadata=source.metadata,
                    payload=source.content, original_page=observation,
                    source="page_cache", arguments=request.arguments,
                )
            except Exception as error:
                capture_failed(measurement, error)
                result = "ERROR"
                observation = f"Read failed for {path}: {type(error).__name__}."
                delivery.update(
                    host_outcome="ENVIRONMENT", delivery_status="WITHHELD",
                    requested_bytes_delivered=0, error_type=type(error).__name__,
                )
            else:
                ledger = getattr(measurement, "read_capture_ledger", None)
                if capture is not None and ledger is not None:
                    delivery["working_set_repeat_capture"] = (
                        len(ledger.by_identity(capture.identity)) > 1)

    if result == "OK":
        from kernel_serve_reads import enabled as serve_reads_enabled, note_read_outcome

        if serve_reads_enabled():
            note_read_outcome(measurement, path, result, bytes_read=len(page_bytes))
    new_evidence = result == "OK" and note_read_evidence(measurement, path, delivery)
    emit_read_receipt(
        bolt, root, root / path, path, 0, result, delivery, new_evidence=new_evidence,
    )
    return result, observation, delivery
