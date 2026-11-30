"""Pure proof of an executable recovery call for one omitted captured interval.

A path or range printed in a notice never authorizes recovery. The frozen host
receipt supplies coordinates, while the actual final schema and owner supply
callability. This module neither reads source files nor invokes a tool.
"""
from __future__ import annotations

import json
import re

if __package__:
    from .kernel_completion_owner import validate_json_schema
    from .kernel_source_delivery import (
        MAX_READ_CHARS,
        MAX_READ_LINES,
        MIN_READ_CHARS,
        normalize_read_request,
        read_page_header_reserve,
    )
else:
    from kernel_completion_owner import validate_json_schema
    from kernel_source_delivery import (
        MAX_READ_CHARS,
        MAX_READ_LINES,
        MIN_READ_CHARS,
        normalize_read_request,
        read_page_header_reserve,
    )


class RecoveryRouteUnavailable(ValueError):
    """The frozen final read surface cannot recover this exact interval."""


_COORDINATES = frozenset({"path", "line", "start_line", "end_line", "max_lines", "max_chars",
                          "column", "cursor", "symbol", "expected_revision", "page_size"})
_PAGE_POSITION = re.compile(r"effective=lines:(\d+)-(\d+)@(\d+):(\d+)(?: |$)")


def _cursor_position(value, revision):
    if not isinstance(value, str):
        return None
    parts = value.split(":")
    digest = revision.removeprefix("sha256:")
    if (len(parts) not in {4, 5} or parts[0] != "read1"
            or parts[1] not in {digest, digest[:24]}):
        return None
    try:
        line, column = int(parts[2]), int(parts[3])
        scope = int(parts[4]) if len(parts) == 5 else None
    except ValueError:
        return None
    if line < 1 or column < 0 or (scope is not None and scope < line):
        return None
    return line, column, scope


def _start_column(slot, original):
    identity = slot.identity
    if identity.lossy_span is not None:
        return identity.lossy_span.first_column
    match = _PAGE_POSITION.search(slot.page.split("\n", 1)[0])
    if match is not None:
        if int(match[1]) != identity.first_line or int(match[2]) != identity.last_line:
            raise RecoveryRouteUnavailable("captured page coordinates differ from receipt")
        return int(match[3])
    position = _cursor_position(original.get("cursor"), identity.revision)
    if position is not None and position[0] == identity.first_line:
        return position[1]
    column = original.get("column", 0)
    if type(column) is not int or column < 0:
        raise RecoveryRouteUnavailable("captured source column is unavailable")
    return column


def _degradation_scope_end(slot, original):
    position = _cursor_position(original.get("cursor"), slot.identity.revision)
    if position is not None:
        return position[2]
    if not original.get("symbol"):
        return original.get("end_line")
    # Symbol bounds are resolved by the source pager, and are absent from the
    # call arguments. The captured page records either completion or the bound
    # in its revision-pinned cursor.
    page = slot.page.split("\n", 2)
    if len(page) > 1:
        if page[1] == "0 more; complete=true":
            return slot.identity.last_line
        _, _, cursor = page[1].partition("page with cursor=")
        position = _cursor_position(cursor, slot.identity.revision)
        if position is not None and position[2] is not None:
            return position[2]
    raise RecoveryRouteUnavailable("captured symbol scope is unavailable")


def _schema(snapshot):
    if snapshot.recovery_schema:
        value = json.loads(snapshot.recovery_schema)
        if not isinstance(value, dict):
            raise RecoveryRouteUnavailable("frozen read schema is malformed")
        return value
    # Direct, host-constructed snapshots use the established source pager's
    # argument contract. Production freeze_preparation records the actual final
    # tool schema and marks missing tools unavailable before reaching this path.
    return {"type": "object", "required": ["path"], "properties": {
        "path": {"type": "string"}, "start_line": {"type": "integer", "minimum": 1},
        "end_line": {"type": "integer", "minimum": 1},
        "max_lines": {"type": "integer", "minimum": 1, "maximum": MAX_READ_LINES},
        "max_chars": {"type": "integer", "minimum": MIN_READ_CHARS, "maximum": MAX_READ_CHARS},
        "column": {"type": "integer", "minimum": 0}, "cursor": {"type": "string"},
        "expected_revision": {"type": "string"}}}


def validate_recovery(snapshot, slot) -> dict[str, object]:
    """Return proven concrete read arguments, or refuse the omission.

    Captured initial arguments can describe a larger range or symbol than the
    admitted page. Rebuild from the receipt rather than replaying that claim.
    Cursor-only surfaces retain an existing cursor after exact coordinate and
    revision checks; no new cursor format or positional guess is introduced.
    """
    if not snapshot.recovery_allowed or not snapshot.recovery_owner_allowed:
        raise RecoveryRouteUnavailable("frozen tool or owner refuses source recovery")
    original = json.loads(slot.recovery_arguments)
    identity = slot.identity
    if not isinstance(original, dict) or original.get("path") != identity.path:
        raise RecoveryRouteUnavailable("recovery path differs from receipt")
    current = dict(snapshot.current_revisions).get(identity.path)
    if current is not None and current != identity.revision:
        raise RecoveryRouteUnavailable("captured interval is not at the frozen current revision")
    line_count = identity.last_line - identity.first_line + 1
    # max_chars bounds the whole page, not just its source body. Use the same
    # reserve as the pager so the advertised route restores the entire receipt.
    reserve = read_page_header_reserve(identity.path, identity.revision)
    max_chars = max(MIN_READ_CHARS, len(slot.payload) + reserve)
    if not 1 <= line_count <= MAX_READ_LINES or max_chars > MAX_READ_CHARS:
        raise RecoveryRouteUnavailable("captured interval exceeds a single read page")
    column = _start_column(slot, original)
    extras = {key: value for key, value in original.items() if key not in _COORDINATES}
    common = {**extras, "path": identity.path, "max_chars": max_chars}
    if column:
        common["column"] = column
    variants = [
        {**common, "start_line": identity.first_line, "end_line": identity.last_line},
        {**common, "start_line": identity.first_line, "max_lines": line_count},
    ]
    position = _cursor_position(original.get("cursor"), identity.revision)
    if (position is not None and position[:2] == (identity.first_line, column)
            and (position[2] is None or position[2] >= identity.last_line)):
        cursor_common = {key: value for key, value in common.items() if key != "column"}
        variants.append({**cursor_common, "cursor": original["cursor"], "max_lines": line_count})
    schema = _schema(snapshot)
    properties = schema.get("properties", {})
    # Revision guards are used whenever the final schema admits them. Replaying
    # an expected revision from a different capture is never permitted.
    revision_allowed = (isinstance(properties, dict) and "expected_revision" in properties
                        or schema.get("additionalProperties", True) is not False)
    for arguments in variants:
        guarded = {**arguments, "expected_revision": identity.revision} if revision_allowed else arguments
        if validate_json_schema(schema, guarded):
            continue
        normalized = normalize_read_request(guarded)
        if normalized.mode not in {"lines", "cursor"} or normalized.max_lines < line_count:
            continue
        overhead = min(normalized.max_chars - 1, reserve)
        if normalized.max_chars - overhead < len(slot.payload):
            continue
        return guarded
    raise RecoveryRouteUnavailable("final read schema cannot recover the captured interval")


def degradation_arguments(snapshot, slot) -> dict[str, object]:
    """Build a revision-bound page route when a fresh full read cannot fit.

    Start at the first omitted character in the captured interval. The host
    retains the complete capture, and the read cursor binds later pages to it.
    """
    identity = slot.identity
    original = json.loads(slot.recovery_arguments)
    if not isinstance(original, dict) or original.get("path") != identity.path:
        raise RecoveryRouteUnavailable("degraded read path differs from receipt")
    if dict(snapshot.current_revisions).get(identity.path, identity.revision) != identity.revision:
        raise RecoveryRouteUnavailable("degraded read is not at the frozen revision")
    line_count = identity.last_line - identity.first_line + 1
    if line_count < 1:
        raise RecoveryRouteUnavailable("degraded read has no source lines")

    start = identity.first_line
    column = _start_column(slot, original)
    excerpt = dict(snapshot.degrade_excerpts).get(slot.key, 0)
    if excerpt:
        lines = slot.payload.splitlines(keepends=True)
        for line in lines:
            if excerpt < len(line):
                column += excerpt
                break
            excerpt -= len(line)
            start += 1
            column = 0
        return _degradation_continuation(snapshot, slot, original, start, column)
    end = min(identity.last_line, start + min(MAX_READ_LINES, 160) - 1)

    reserve = read_page_header_reserve(identity.path, identity.revision)
    # A second oversized read of the same range must request fewer source
    # characters. The minimum pager budget can also advance inside a long line.
    max_chars = max(MIN_READ_CHARS, reserve + min(2048, len(slot.payload) // 2))
    digest = identity.revision.removeprefix("sha256:")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RecoveryRouteUnavailable("degraded read lacks a complete revision")
    scope_end = _degradation_scope_end(slot, original)
    suffix = f":{scope_end}" if type(scope_end) is int and scope_end >= end else ""
    # Positional ranges keep that schema's exact window. Native read accepts
    # only a cursor for revision-bound recovery and can continue beyond a page.
    positional = {"path": identity.path, "start_line": start, "end_line": end,
                  "expected_revision": identity.revision, "max_chars": max_chars}
    if column:
        positional["column"] = column
    cursor = {"path": identity.path, "cursor": f"read1:{digest}:{start}:{column}{suffix}",
              "max_lines": end - start + 1, "max_chars": max_chars}
    schema = _schema(snapshot)
    short_positional = {k: v for k, v in positional.items() if k != "max_chars"}
    properties = schema.get("properties", {})
    if snapshot.recovery_schema and "cursor" in properties and "expected_revision" not in properties:
        variants = (cursor,)
    elif type(scope_end) is int and scope_end > end:
        # When the capture spans beyond the first page, prefer the
        # revision-bound cursor. A positional end_line would cap its pager
        # continuation at that page and make the remaining bytes unreachable.
        variants = (cursor, positional, short_positional)
    else:
        variants = (positional, cursor, short_positional)
    for args in variants:
        if validate_json_schema(schema, args):
            continue
        normalized = normalize_read_request(args)
        if (normalized.max_lines < line_count
                or normalized.max_chars - min(normalized.max_chars - 1, reserve) < len(slot.payload)):
            return args
    raise RecoveryRouteUnavailable("frozen read schema cannot bound a smaller revision-pinned page")


def _degradation_continuation(snapshot, slot, original, start, column):
    identity = slot.identity
    digest = identity.revision.removeprefix("sha256:")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RecoveryRouteUnavailable("degraded read lacks a complete revision")
    count = min(MAX_READ_LINES, identity.last_line - start + 1)
    scope_end = _degradation_scope_end(slot, original)
    suffix = f":{scope_end}" if type(scope_end) is int and scope_end >= start else ""
    cursor = {"path": identity.path, "cursor": f"read1:{digest}:{start}:{column}{suffix}",
              "max_lines": count, "max_chars": MAX_READ_CHARS}
    positional = {"path": identity.path, "start_line": start, "end_line": start + count - 1,
                  "expected_revision": identity.revision, "max_chars": MAX_READ_CHARS}
    if column:
        positional["column"] = column
    schema = _schema(snapshot)
    properties = schema.get("properties", {})
    if snapshot.recovery_schema and "cursor" in properties and "expected_revision" not in properties:
        variants = (cursor,)
    else:
        variants = (positional, cursor)
    for args in variants:
        if not validate_json_schema(schema, args) and valid_degradation_route(identity, args):
            return args
    raise RecoveryRouteUnavailable("frozen read schema cannot continue the captured excerpt")


def valid_degradation_route(identity, args) -> bool:
    """Verify revision and coordinates again when applying a submission event."""
    from collections.abc import Mapping

    if not isinstance(args, Mapping) or args.get("path") != identity.path:
        return False
    try:
        normalized = normalize_read_request(args)
    except ValueError:
        return False
    if normalized.mode == "cursor":
        position = _cursor_position(args.get("cursor"), identity.revision)
        if position is None:
            return False
        start = position[0]
    elif normalized.mode == "lines" and args.get("expected_revision") == identity.revision:
        start = normalized.requested_start_line
    else:
        return False
    if args.get("expected_revision") not in (None, identity.revision):
        return False
    end = start + normalized.max_lines - 1
    return identity.first_line <= start <= end <= identity.last_line
