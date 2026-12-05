"""Host-owned typed work records for durable goals, steps, and decisions.

The work record is deliberately separate from hypotheses and from completion
evidence.  The model may propose typed operations, but this module validates and
installs them atomically.  The host owns identifiers, status transitions, and
the bounded rendering surface.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence

from kernel_obligation_seed import (
    PROVENANCE as HOST_BRIEF_PROVENANCE,
    PublicBrief,
    display_text,
    enabled as obligation_seed_enabled,
    evidence_ref_satisfies,
    extract_obligations,
    host_seed_operations,
    open_obligations as _open_seed_obligations,
    outcome_milestones_enabled,
    public_manifest_for_owner,
)

MODE_ENV = "STATEFRAME_WORK_RECORD"
SCHEMA = "stateframe-work-record/1"

GOAL_STATUSES = ("open", "done", "blocked", "dropped")
STEP_STATUSES = ("todo", "doing", "done", "blocked", "dropped")
ALL_STATUSES = tuple(dict.fromkeys((*GOAL_STATUSES, *STEP_STATUSES)))

MAX_GOALS = 256
MAX_STEPS = 512
MAX_DECISIONS = 256
MAX_OPS = 32
MAX_TITLE = 240
MAX_STEP_TEXT = 400
MAX_CHOICE = 320
MAX_DROP_REASON = 240
MAX_EVIDENCE_REF = 180
MAX_FIELD_KEY = 64
MAX_FIELDS = 16
MAX_FIELD_ARRAY_VALUES = 16
MAX_BASIS_REFS = 8
MAX_REF = 180
MAX_FIELD_VALUE_BYTES = 1200
MAX_FIELDS_BYTES = MAX_FIELD_VALUE_BYTES * MAX_FIELDS
MAX_FIELD_DEPTH = 3
MAX_RENDER_CHARS = 8_192
MAX_RENDER_OPEN = 32
MAX_RENDER_SUMMARIES = 64
MAX_RENDER_DECISIONS = 8
_SPEC_CLOSE_HINT = (
    "test_O<id>_<what>/docstring O<id>: fail without, pass with; green cited test closes"
)

_ID_RE = re.compile(r"^[a-z][a-z0-9-]{0,63}$")
_FIELD_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")


def _host_brief_step(row: Mapping[str, object]) -> bool:
    fields = row.get("fields", {})
    return (isinstance(fields, Mapping)
            and fields.get("provenance") == HOST_BRIEF_PROVENANCE
            and isinstance(fields.get("obligation_id"), str))


def mode() -> str:
    value = os.environ.get(MODE_ENV, "off")
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def enabled() -> bool:
    return mode() == "on"


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _clip_seed(value: object, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 3)] + "..."


def _string(value: object, name: str, limit: int, *, required: bool = True) -> str:
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        suffix = " and nonempty" if required else ""
        raise ValueError(f"{name} must be a string of at most {limit} characters{suffix}")
    return value


def _optional_string(value: object, name: str, limit: int) -> str | None:
    if value is None:
        return None
    return _string(value, name, limit)


def _refs(value: object, name: str, *, limit: int = MAX_BASIS_REFS) -> list[str]:
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError(f"{name} must be a list of at most {limit} references")
    result = []
    for item in value:
        ref = _string(item, name + " item", MAX_REF)
        if ref in result:
            raise ValueError(f"{name} contains duplicate references")
        result.append(ref)
    return result


def _field_value(value: object, *, depth: int = 0) -> object:
    """Validate a bounded JSON value without allowing an unbounded field sink."""
    if depth > MAX_FIELD_DEPTH:
        raise ValueError(f"field value nesting exceeds {MAX_FIELD_DEPTH} levels")
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str) and len(value) > MAX_STEP_TEXT:
            raise ValueError(f"field string values must be at most {MAX_STEP_TEXT} characters")
        return copy.deepcopy(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("field numeric values must be finite")
        return value
    if isinstance(value, list):
        if len(value) > MAX_FIELD_ARRAY_VALUES:
            raise ValueError(f"field arrays may contain at most {MAX_FIELD_ARRAY_VALUES} values")
        return [_field_value(item, depth=depth + 1) for item in value]
    if isinstance(value, Mapping):
        if len(value) > 16:
            raise ValueError("field objects may contain at most 16 keys")
        result = {}
        for key, item in value.items():
            field_key = _string(key, "field object key", MAX_FIELD_KEY)
            result[field_key] = _field_value(item, depth=depth + 1)
        return result
    raise ValueError("field value must be JSON-compatible")


class WorkRecordError(ValueError):
    """A typed rejection carrying the unchanged host state."""

    def __init__(self, reason: str, current_state: Mapping[str, object] | None = None):
        self.reason = str(reason)
        self.current_state = copy.deepcopy(dict(current_state or {}))
        super().__init__(self.reason)


def _state_error(reason: str, state: Mapping[str, object]) -> WorkRecordError:
    return WorkRecordError(reason, state)


def _record_id(value: object, name: str = "id") -> str:
    ident = _string(value, name, 64)
    if not _ID_RE.fullmatch(ident):
        raise ValueError(f"{name} must match {_ID_RE.pattern}")
    return ident


def _field_bytes(fields: Mapping[str, object]) -> int:
    return len(_canonical(fields).encode("utf-8"))


def _fields(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("fields must be an object")
    if len(value) > MAX_FIELDS:
        raise ValueError(f"fields may contain at most {MAX_FIELDS} keys")
    result = {}
    for key, item in value.items():
        field_key = _string(key, "field key", MAX_FIELD_KEY)
        if not _FIELD_KEY_RE.fullmatch(field_key):
            raise ValueError(f"field key must match {_FIELD_KEY_RE.pattern}")
        result[field_key] = _field_value(item)
    if _field_bytes(result) > MAX_FIELDS_BYTES:
        raise ValueError("fields exceed the bounded record field budget")
    return result


def _project_seed_mentions(fields: object) -> tuple[dict[str, object], dict[str, int]]:
    """Fit advisory grounding to the record without cutting candidate names or task text."""
    if not isinstance(fields, Mapping):
        raise TypeError("fields must be an object")
    projected = dict(fields)
    counts: dict[str, int] = {}
    selected: dict[str, list[str]] = {}
    for key in ("mentioned_symbols", "mentioned_files"):
        candidates = fields.get(key)
        if isinstance(candidates, list) and candidates:
            counts[key] = len(candidates)
            eligible = [value for value in candidates
                        if isinstance(value, str) and len(value) <= MAX_STEP_TEXT]
            selected[key] = eligible[:MAX_FIELD_ARRAY_VALUES]
            projected[key] = selected[key]
    if selected:
        # Keep the highest-ranked prefix of each list. If they do not both fit,
        # prefer direct symbol mentions over their repository file suggestions.
        while _field_bytes(projected) > MAX_FIELDS_BYTES:
            tail = next((values for values in reversed(selected.values()) if values), None)
            if tail is None:
                break
            tail.pop()
    omitted = {key: counts[key] - len(values) for key, values in selected.items()
               if len(values) < counts[key]}
    return projected, omitted


def _validate_record_shape(state: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(state, Mapping):
        raise ValueError("work record state must be an object")
    allowed_state = {"schema", "goals", "steps", "decisions"}
    unknown = set(state) - allowed_state
    if unknown:
        raise ValueError("unknown work-record top-level key: " + sorted(map(str, unknown))[0])
    if state.get("schema", SCHEMA) != SCHEMA:
        raise ValueError("unsupported work-record schema")
    for collection, limit in (("goals", MAX_GOALS), ("steps", MAX_STEPS),
                              ("decisions", MAX_DECISIONS)):
        rows = state.get(collection)
        if not isinstance(rows, list) or len(rows) > limit:
            raise ValueError(f"{collection} must be a list of at most {limit} records")

    goals = []
    steps = []
    decisions = []
    seen: set[str] = set()

    for raw in state["goals"]:
        if not isinstance(raw, Mapping):
            raise ValueError("goal records must be objects")
        unknown = set(raw) - {"id", "title", "status", "drop_reason", "fields"}
        if unknown:
            raise ValueError("unknown goal record key: " + sorted(map(str, unknown))[0])
        ident = _record_id(raw.get("id"), "goal id")
        if ident in seen:
            raise ValueError("record ids must be unique")
        seen.add(ident)
        status = raw.get("status")
        if status not in GOAL_STATUSES:
            raise ValueError("unknown goal status")
        row = {"id": ident, "title": _string(raw.get("title"), "goal title", MAX_TITLE),
               "status": status, "fields": _fields(raw.get("fields", {}))}
        if "drop_reason" in raw:
            reason = _string(raw["drop_reason"], "drop_reason", MAX_DROP_REASON)
            if status != "dropped":
                raise ValueError("drop_reason is only valid for dropped records")
            row["drop_reason"] = reason
        if status == "dropped" and "drop_reason" not in row:
            raise ValueError("dropped goals require drop_reason")
        goals.append(row)

    goal_ids = {row["id"] for row in goals}
    for raw in state["steps"]:
        if not isinstance(raw, Mapping):
            raise ValueError("step records must be objects")
        unknown = set(raw) - {"id", "goal_id", "text", "status", "drop_reason",
                              "evidence_ref", "fields"}
        if unknown:
            raise ValueError("unknown step record key: " + sorted(map(str, unknown))[0])
        ident = _record_id(raw.get("id"), "step id")
        if ident in seen:
            raise ValueError("record ids must be unique")
        seen.add(ident)
        goal_id = _record_id(raw.get("goal_id"), "goal_id")
        if goal_id not in goal_ids:
            raise ValueError("step references an unknown goal")
        status = raw.get("status")
        if status not in STEP_STATUSES:
            raise ValueError("unknown step status")
        row = {"id": ident, "goal_id": goal_id,
               "text": _string(raw.get("text"), "step text", MAX_STEP_TEXT),
               "status": status, "fields": _fields(raw.get("fields", {}))}
        if "drop_reason" in raw:
            reason = _string(raw["drop_reason"], "drop_reason", MAX_DROP_REASON)
            if status != "dropped":
                raise ValueError("drop_reason is only valid for dropped records")
            row["drop_reason"] = reason
        if status == "dropped" and "drop_reason" not in row:
            raise ValueError("dropped steps require drop_reason")
        if "evidence_ref" in raw:
            row["evidence_ref"] = _string(raw["evidence_ref"], "evidence_ref", MAX_EVIDENCE_REF)
        steps.append(row)

    decision_ids = set()
    for raw in state["decisions"]:
        if not isinstance(raw, Mapping):
            raise ValueError("decision records must be objects")
        unknown = set(raw) - {"id", "choice", "basis_refs", "supersedes", "fields"}
        if unknown:
            raise ValueError("unknown decision record key: " + sorted(map(str, unknown))[0])
        ident = _record_id(raw.get("id"), "decision id")
        if ident in seen:
            raise ValueError("record ids must be unique")
        seen.add(ident)
        decision_ids.add(ident)
        row = {"id": ident, "choice": _string(raw.get("choice"), "choice", MAX_CHOICE),
               "basis_refs": _refs(raw.get("basis_refs"), "basis_refs"),
               "fields": _fields(raw.get("fields", {}))}
        if "supersedes" in raw and raw["supersedes"] is not None:
            row["supersedes"] = _record_id(raw["supersedes"], "supersedes")
        decisions.append(row)

    for row in decisions:
        if "supersedes" in row and row["supersedes"] not in decision_ids:
            raise ValueError("decision supersedes an unknown decision")
    return {"schema": SCHEMA, "goals": goals, "steps": steps, "decisions": decisions}


def _summary(row: Mapping[str, object], *, kind: str) -> dict[str, object]:
    if row.get("status") == "dropped":
        return {"id": row["id"], "status": "dropped", "reason": row["drop_reason"]}
    title = row.get("title") if kind == "goal" else row.get("text")
    return {"id": row["id"], "status": row["status"],
            "title": display_text(title) if isinstance(title, str) else title}


def _is_open_obligation_step(row: Mapping[str, object]) -> bool:
    fields = row.get("fields")
    return (row.get("status") in {"todo", "doing", "blocked"} and isinstance(fields, Mapping)
            and bool(fields.get("obligation_id")))


def _obligation_notice(payload: dict, validated_steps: Sequence[Mapping[str, object]],
                       shown_steps: Sequence[Mapping[str, object]], *,
                       spec_notice: str = "") -> None:
    """Add an explicit, counted notice when open obligation steps are not displayed."""
    shown_ids = {row["id"] for row in shown_steps}
    hidden = sum(1 for row in validated_steps
                 if _is_open_obligation_step(row) and row["id"] not in shown_ids)
    notices = []
    if hidden:
        notices.append(f"({hidden} more obligations not shown; all are tracked)")
        payload["omitted"]["obligations_not_shown"] = hidden
    if spec_notice:
        notices.append(spec_notice)
    if notices:
        payload["notice"] = "\n".join(notices)


def _mapping_value(row: object, *names: str, default: object = "") -> object:
    if isinstance(row, Mapping):
        for name in names:
            if name in row:
                return row[name]
    else:
        for name in names:
            if hasattr(row, name):
                return getattr(row, name)
    return default


def _plain_text(value: object) -> str:
    if isinstance(value, str):
        return " ".join(value.split())
    return ""


def _spec_id(row: object) -> str:
    ident = _plain_text(_mapping_value(row, "id"))
    if ident:
        return ident
    key = _plain_text(_mapping_value(row, "key"))
    return key.removeprefix("spec:")


def _bounded_line(value: str, *, max_bytes: int = 512) -> str:
    raw = value.encode("utf-8")
    if len(raw) <= max_bytes:
        return value
    suffix = "..."
    return raw[:max(0, max_bytes - len(suffix))].decode("utf-8", errors="ignore") + suffix


def _open_spec_line(row: object) -> tuple[bool, str] | None:
    ident = _spec_id(row)
    if not ident:
        return None
    status_value = _mapping_value(row, "status", "state", default="READY")
    status = _plain_text(getattr(status_value, "value", status_value)).upper()
    blockers_value = _mapping_value(
        row, "blocking_ids", "blocked_by", "blocking", default=())
    if isinstance(blockers_value, str):
        blockers = (blockers_value,)
    elif isinstance(blockers_value, Sequence):
        blockers = tuple(_plain_text(item) for item in blockers_value if _plain_text(item))
    else:
        blockers = ()
    blocked = status.startswith("BLOCKED") or bool(blockers)
    description = _plain_text(_mapping_value(row, "obligation", "text", "title"))
    prefix = ("BLOCKED-BY " + (",".join(blockers) or "?") + f" {ident}:"
              if blocked else f"READY {ident}:")
    line = prefix + (f" {description}" if description else "")
    return blocked, _bounded_line(line)


def _cycle_line(cycle: object) -> str:
    if isinstance(cycle, str):
        text = _plain_text(cycle)
        if not text:
            return ""
        if "cycle" in text.lower() and "depend" in text.lower():
            return _bounded_line(text)
        ids = tuple(part.strip() for part in text.split("<->") if part.strip())
    else:
        raw_ids = _mapping_value(cycle, "ids", "cycle", "members", default=cycle)
        if isinstance(raw_ids, str):
            ids = tuple(part.strip() for part in raw_ids.split("<->") if part.strip())
        elif isinstance(raw_ids, Sequence):
            ids = tuple(_plain_text(item) for item in raw_ids if _plain_text(item))
        else:
            ids = ()
    if len(ids) < 2:
        return ""
    return _bounded_line(" <-> ".join(ids) + " cycle; pick one with depend")


def _regression_line(row: object) -> str:
    regression = _mapping_value(row, "regression", "regression_notice", default=None)
    if regression is None:
        regressions = _mapping_value(row, "regressions", default=())
        if isinstance(regressions, Sequence) and not isinstance(regressions, (str, bytes)):
            regression = next(
                (item for item in reversed(regressions) if isinstance(item, Mapping)), None)
    status = _plain_text(_mapping_value(row, "status", "state")).lower()
    kind = _plain_text(_mapping_value(row, "kind")).lower()
    if regression is None and status not in {"regression", "regressed"} \
            and kind not in {"regression", "regress"}:
        return ""
    test = _plain_text(_mapping_value(
        regression, "test", "test_name", default=_mapping_value(
            row, "regression_test", "test")))
    edit = _plain_text(_mapping_value(
        regression, "edit", "edit_name", default=_mapping_value(
            row, "regression_edit", "edit", "edit_receipt")))
    detail = _plain_text(regression) if isinstance(regression, str) else ""
    ident = _plain_text(_mapping_value(row, "id", "key"))
    label = ident or test or detail or "test"
    subject = test or detail or label
    return _bounded_line(f"REGRESSION {label}: {subject} failed after edit {edit or 'unknown edit'}")


def _test_display_name(value: object) -> str:
    name = _plain_text(value)
    if not name:
        return ""
    if "::" in name:
        name = name.rsplit("::", 1)[-1]
    else:
        name = name.rsplit("/", 1)[-1]
        if name.endswith(".py"):
            name = name[:-3]
    return _bounded_line(name, max_bytes=128)


def _spec_metadata(row: object) -> Mapping[str, object]:
    raw = _mapping_value(row, "metadata", default={})
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return {
            str(pair[0]): pair[1]
            for pair in raw
            if isinstance(pair, Sequence) and not isinstance(pair, (str, bytes))
            and len(pair) == 2
        }
    return {}


def _graph_test_hint(row: object) -> tuple[str, str] | None:
    kind_value = _mapping_value(row, "kind", default="")
    kind = _plain_text(getattr(kind_value, "value", kind_value)).lower()
    if kind != "spec":
        return None
    metadata = _spec_metadata(row)
    ident = _plain_text(metadata.get("spec_id") or metadata.get("id")) or _spec_id(row)
    if not ident:
        return None
    test = _test_display_name(
        metadata.get("test") or metadata.get("test_name")
        or _mapping_value(row, "test", "test_name", default=""))
    state_value = _mapping_value(row, "state", "status", default="")
    state = _plain_text(getattr(state_value, "value", state_value)).upper()
    reason = _plain_text(_mapping_value(row, "reason", default=""))
    if state in {"MISSING", "RED", "FAILED", "REGRESSION", "REGRESSED"}:
        return ident, (test, "red")
    if state == "VACUOUS" or "asserts nothing" in reason.lower():
        return ident, (test, "asserts nothing")
    return None


def _graph_test_hints(graph: object | None) -> dict[str, tuple[str, str]]:
    obligations = _mapping_value(graph, "obligations", default=())
    if not isinstance(obligations, Sequence) or isinstance(obligations, (str, bytes)):
        return {}
    hints: dict[str, tuple[str, str]] = {}
    recorded = _mapping_value(graph, "spec_test_hints", default={})
    if isinstance(recorded, Mapping):
        for raw_ident, raw_hint in recorded.items():
            if (not isinstance(raw_hint, Sequence)
                    or isinstance(raw_hint, (str, bytes)) or len(raw_hint) != 2):
                continue
            ident = _plain_text(raw_ident)
            test = _test_display_name(raw_hint[0])
            status = _plain_text(raw_hint[1]).upper()
            label = (
                "red" if status in {"MISSING", "RED", "FAILED", "REGRESSION", "REGRESSED"}
                else "asserts nothing" if status in {"VACUOUS", "ASSERTS NOTHING"}
                else ""
            )
            if ident and label:
                hints[ident] = (test, label)
    for row in obligations:
        hint = _graph_test_hint(row)
        if hint is not None:
            previous = hints.get(hint[0])
            if previous is None:
                hints[hint[0]] = hint[1]
            else:
                hints[hint[0]] = (hint[1][0] or previous[0], hint[1][1])
    return hints


def _row_test_hint(row: object) -> tuple[str, str] | None:
    test = _test_display_name(
        _mapping_value(row, "citing_test", "test_name", "test", default=""))
    vacuous = _mapping_value(row, "vacuous", default=None)
    if isinstance(vacuous, Mapping):
        test = _test_display_name(
            _mapping_value(vacuous, "test", "test_name", default=test)) or test
        if vacuous:
            return test, "asserts nothing"
    elif _plain_text(vacuous):
        return test, "asserts nothing"

    status_value = _mapping_value(
        row, "test_status", "citing_test_status", default="")
    if isinstance(status_value, Mapping):
        test = _test_display_name(
            _mapping_value(status_value, "test", "test_name", default=test)) or test
        status_value = _mapping_value(status_value, "state", "status", default="")
    status = _plain_text(getattr(status_value, "value", status_value)).upper()
    if status in {"MISSING", "RED", "FAILED", "REGRESSION", "REGRESSED"}:
        return test, "red"
    if status in {"VACUOUS", "ASSERTS NOTHING"}:
        return test, "asserts nothing"

    regression = _mapping_value(row, "regression", "regression_notice", default=None)
    if regression is None:
        regressions = _mapping_value(row, "regressions", default=())
        if isinstance(regressions, Sequence) and not isinstance(regressions, (str, bytes)):
            regression = next(
                (item for item in reversed(regressions) if isinstance(item, Mapping)), None)
    row_status = _plain_text(_mapping_value(row, "status", "state")).lower()
    row_kind = _plain_text(_mapping_value(row, "kind")).lower()
    has_regression = (regression is not None or row_status in {"regression", "regressed"}
                      or row_kind in {"regression", "regress"})
    if has_regression:
        regression_test = _test_display_name(_mapping_value(
            regression, "test", "test_name", default=_mapping_value(
                row, "regression_test", "test", default=test)))
        return regression_test or test, "red"
    graph_hint = _graph_test_hint(row)
    return graph_hint[1] if graph_hint is not None else None


def _spec_test_suffix(row: object, ident: str,
                      graph_hints: Mapping[str, tuple[str, str]]) -> str:
    hint = graph_hints.get(ident) or _row_test_hint(row)
    if hint is None:
        return ""
    test, status = hint
    label = test or f"test_{ident}_*"
    return f" ({label} {status})"


def linked_files_not_shown_note(paths: Sequence[str]) -> str:
    """Render the allocator's bounded linked-file omission note."""
    unique = tuple(dict.fromkeys(path for path in paths if isinstance(path, str) and path))
    if not unique:
        return ""
    return f"{len(unique)} linked files not shown: " + ", ".join(unique)


def render_open_spec(ledger_open: Sequence[object], *, cycles: Sequence[object] = (),
                     current_clause: str = "", cap_items: int = 8,
                     cap_bytes: int = 24_000,
                     obligation_graph: object | None = None) -> str:
    """Render one clause-sized NEXT batch plus a counted compact remainder."""
    if (not isinstance(ledger_open, Sequence) or isinstance(ledger_open, (str, bytes))
            or not isinstance(cycles, Sequence) or isinstance(cycles, (str, bytes))):
        raise TypeError("ledger_open and cycles must be finite sequences")
    if type(cap_items) is not int or cap_items < 0:
        raise ValueError("cap_items must be a non-negative integer")
    if type(cap_bytes) is not int or cap_bytes < 0:
        raise ValueError("cap_bytes must be a non-negative integer")

    graph_hints = _graph_test_hints(obligation_graph)
    ready: list[object] = []
    blocked: list[object] = []
    regressions: list[str] = []
    vacuous: list[str] = []
    for row in ledger_open:
        rendered = _open_spec_line(row)
        if rendered is None:
            continue
        is_blocked, _line = rendered
        (blocked if is_blocked else ready).append(row)
        regression = _regression_line(row)
        if regression and regression not in regressions:
            regressions.append(regression)
        reason = _plain_text(_mapping_value(row, "vacuous", default=""))
        if reason:
            ident = _plain_text(_mapping_value(row, "id", "key"))
            line = _bounded_line(f"VACUOUS {ident}: {reason}")
            if line not in vacuous:
                vacuous.append(line)

    if not ready and not blocked:
        return ""
    cycle_lines = list(dict.fromkeys(line for line in map(_cycle_line, cycles) if line))
    if current_clause and any(
            str(_mapping_value(row, "clause", default="")) == current_clause for row in ready):
        batch_clause = current_clause
    else:
        batch_clause = str(_mapping_value(ready[0], "clause", default="")) if ready else ""
    batch = [row for row in ready
             if str(_mapping_value(row, "clause", default="")) == batch_clause][:min(cap_items, 8)]

    def render_batch(selected: Sequence[object]) -> str:
        shown_ids = {_spec_id(row) for row in selected}
        remaining = [row for row in (*ready, *blocked)
                     if _spec_id(row) not in shown_ids]
        counts: Counter[str] = Counter()
        labels: list[str] = []
        for row in remaining:
            kind = _plain_text(_mapping_value(row, "kind", default=""))
            clause = _plain_text(_mapping_value(row, "clause", default=""))
            label = kind or (f"clause {clause}" if clause else "unspecified")
            if label not in counts:
                labels.append(label)
            counts[label] += 1
        lines = ["NEXT:", _SPEC_CLOSE_HINT]
        for row in selected:
            ident = _spec_id(row)
            clause = _plain_text(_mapping_value(row, "clause", default=""))
            kind = _plain_text(_mapping_value(row, "kind", default=""))
            obligation = _plain_text(_mapping_value(row, "obligation", "text", "title"))
            context = ", ".join(value for value in
                                 (f"clause {clause}" if clause else "", kind) if value)
            line = f"{ident}{f' [{context}]' if context else ''} (test_{ident}_*): {obligation}"
            suffix = _spec_test_suffix(row, ident, graph_hints)
            if suffix:
                line += suffix
            lines.append(line)
        if not selected and not ready:
            lines.append("No READY obligations; repair dependencies or dispute blocked work.")
        if remaining:
            count_line = ", ".join(f"{label} {counts[label]}" for label in labels)
            lines.append(f"+{len(remaining)} open: {count_line}")
        lines.append("work incrementally; the ledger tracks the rest")
        for row in blocked[:3]:
            ident = _spec_id(row)
            blockers = _mapping_value(row, "blocking_ids", "blocked_by", "blocking", default=())
            if isinstance(blockers, str):
                blockers = (blockers,)
            blocking_text = (",".join(_plain_text(value) for value in blockers)
                             if isinstance(blockers, Sequence) else "?")
            lines.append(_bounded_line(f"BLOCKED-BY {blocking_text or '?'}: {ident}"))
        lines.extend(cycle_lines[:3])
        lines.extend(regressions[:3])
        lines.extend(vacuous[:3])
        return "\n".join(lines)

    for keep in range(len(batch), -1, -1):
        rendered = render_batch(batch[:keep])
        if len(rendered.encode("utf-8")) <= cap_bytes:
            return rendered
    raise ValueError("cap_bytes is too small to show the counted open remainder")


def _spec_obligations_enabled() -> bool:
    try:
        from kernel_spec_obligations import enabled as spec_obligations_enabled
    except ModuleNotFoundError as error:
        if error.name != "kernel_spec_obligations":
            raise
        value = os.environ.get("STATEFRAME_SPEC_OBLIGATIONS", "off")
        if value not in {"off", "on"}:
            raise ValueError("STATEFRAME_SPEC_OBLIGATIONS must be off or on")
        return value == "on"
    return spec_obligations_enabled()


def _spec_notice(spec_ledger: object | None, linked_files_not_shown: Sequence[str]) -> str:
    if spec_ledger is None or not _spec_obligations_enabled():
        return ""
    open_items = getattr(spec_ledger, "open_items", None)
    cycles = getattr(spec_ledger, "cycles", None)
    if not callable(open_items) or not callable(cycles):
        raise TypeError("spec_ledger must provide open_items() and cycles()")
    current_clause = getattr(spec_ledger, "current_clause", None)
    clause = current_clause() if callable(current_clause) else ""
    graph = getattr(spec_ledger, "obligation_graph", None)
    if graph is None:
        graph = getattr(spec_ledger, "graph", None)
    if graph is None:
        rendered = render_open_spec(open_items(), cycles=cycles(), current_clause=clause)
    else:
        rendered = render_open_spec(open_items(), cycles=cycles(), current_clause=clause,
                                    obligation_graph=graph)
    parts = [rendered]
    linked_note = linked_files_not_shown_note(linked_files_not_shown)
    if linked_note:
        parts.append(_bounded_line(linked_note, max_bytes=512))
    return "\n".join(part for part in parts if part)


def _take_bounded(rows: list[dict], limit: int) -> tuple[list[dict], int]:
    if len(rows) <= limit:
        return rows, 0
    # Preserve the oldest frontier and the newest additions; both ends are
    # deterministic and the omitted count makes loss explicit to the model.
    left = limit // 2
    right = limit - left
    return rows[:left] + rows[-right:], len(rows) - limit


OUTCOME_MILESTONE_PREFIX = "[OUTCOME MILESTONES] "
_OUTCOME_MILESTONE_FIELD = "outcome_milestone"
_OUTCOME_MILESTONE_RULE = (
    "Work backward from each requested outcome. Cut at the earliest point a real user "
    "can take the action and see the expected result if development stops there. "
    "Assign each prerequisite to the first outcome that needs it. Wire that outcome's "
    "real caller now and defer infrastructure used only by later outcomes. "
    "Use an open work goal, add_step and add_field. Keep milestones in delivery order. "
    "Put 'User action: … | Expected result: …' "
    "in milestone step text. Set the outcome_milestone field to an object with "
    "source_clauses (1–8 IDs from this brief) and prerequisites (0–8 existing earlier "
    "step IDs, in dependency order). Reuse prerequisite IDs. For the next action, "
    "resolve missing prerequisites and exercise the user path. Work-record status "
    "is advisory for milestones. Use existing checks to verify completion."
)


def is_outcome_milestone_projection(line: str) -> bool:
    if not line.startswith(OUTCOME_MILESTONE_PREFIX):
        return False
    try:
        payload = json.loads(line[len(OUTCOME_MILESTONE_PREFIX):])
    except ValueError:
        return False
    return isinstance(payload, dict) and payload.get("rule") == _OUTCOME_MILESTONE_RULE


def _outcome_milestone_refs(step: Mapping[str, object]) -> tuple[list[str], list[str]] | None:
    # Host-seeded work (including the untyped fallback) retains its normal
    # completion authority even if a model adds milestone metadata to it.
    if step["id"] == "step-0" or _host_brief_step(step):
        return None
    metadata = step["fields"].get(_OUTCOME_MILESTONE_FIELD)
    if not isinstance(metadata, Mapping) or set(metadata) != {"source_clauses", "prerequisites"}:
        return None
    try:
        clauses = _refs(metadata["source_clauses"], "source_clauses")
        prerequisites = _refs(metadata["prerequisites"], "prerequisites")
    except ValueError:
        return None
    prefix = "User action: "
    text = step["text"]
    action, separator, result = text.removeprefix(prefix).partition(" | Expected result: ")
    if (not text.startswith(prefix) or not separator or not action.strip() or not result.strip()
            or not clauses or any(not re.fullmatch(r"obl-[0-9]{3,4}", ref) for ref in clauses)
            or any(not _ID_RE.fullmatch(ref) for ref in prerequisites)):
        return None
    return clauses, prerequisites


def _outcome_milestone_projection(steps: Sequence[Mapping[str, object]],
                                  sources: Mapping[str, str]) -> dict | None:
    """Bind the active milestone to public clauses and earlier work-record steps."""
    earlier = {}
    for step in steps:
        fields = step["fields"]
        if (step["status"] in {"todo", "doing", "blocked"} and step["id"] != "step-0"
                and not _host_brief_step(step) and _OUTCOME_MILESTONE_FIELD in fields):
            refs = _outcome_milestone_refs(step)
            if refs is None:
                return None
            clause_ids, prerequisite_ids = refs
            if (any(ref not in sources for ref in clause_ids)
                    or any(ref not in earlier for ref in prerequisite_ids)):
                return None
            return {
                "active_outcome": {
                    "id": step["id"], "goal_id": step["goal_id"],
                    "status": step["status"], "text": step["text"], "source_clauses": clause_ids,
                },
                "prerequisites": [earlier[ref] for ref in prerequisite_ids],
            }
        if step["status"] != "dropped":
            earlier[step["id"]] = {key: step[key] for key in ("id", "status", "text")}
    return {}


def render_work_record(state: Mapping[str, object] | "WorkRecordStore",
                       *, max_chars: int = MAX_RENDER_CHARS,
                       compact: bool = False,
                       outcome_sources: Mapping[str, str] | None = None,
                       spec_ledger: object | None = None,
                       linked_files_not_shown: Sequence[str] = ()) -> str:
    """Render a deterministic, bounded model-facing work-record block."""
    if isinstance(state, WorkRecordStore):
        state = state.snapshot()
    validated = _validate_record_shape(state)
    if type(max_chars) is not int or max_chars < 256:
        raise ValueError("max_chars must be an integer of at least 256")
    if outcome_sources is not None:
        if not outcome_sources:
            return ""
        outcome = _outcome_milestone_projection(validated["steps"], outcome_sources)
        if outcome is None:
            return ""
        goals = [row["id"] for row in validated["goals"] if row["status"] == "open"]
        payload = {"rule": _OUTCOME_MILESTONE_RULE, "source_clauses": outcome_sources,
                   "open_goals": goals, **outcome}
        rendered = OUTCOME_MILESTONE_PREFIX + _canonical(payload)
        return rendered if len(rendered.encode("utf-8")) <= max_chars else ""
    spec_notice = _spec_notice(spec_ledger, linked_files_not_shown)
    if compact:
        open_goals = [
            {"id": row["id"], "status": row["status"], "title": row["title"]}
            for row in validated["goals"] if row["status"] in {"open", "blocked"}
        ]
        open_steps = []
        for row in validated["steps"]:
            if row["status"] not in {"todo", "doing", "blocked"}:
                continue
            item = {"id": row["id"], "status": row["status"],
                    "text": display_text(row["text"])}
            fields = row.get("fields", {})
            if isinstance(fields, Mapping) and fields.get("obligation_id"):
                item["obligation_id"] = fields["obligation_id"]
            open_steps.append(item)
        decisions = [
            {"id": row["id"], "choice": row["choice"],
             "basis_refs": list(row["basis_refs"])}
            for row in validated["decisions"][-3:]
        ]
        shown_open_steps = open_steps[-MAX_RENDER_OPEN:]
        payload = {
            "schema": SCHEMA,
            "frontier": {"goals": open_goals[-MAX_RENDER_OPEN:],
                          "steps": shown_open_steps},
            "decisions": decisions,
            "omitted": {
                "goals_closed": sum(row["status"] not in {"open", "blocked"}
                                     for row in validated["goals"]),
                "steps_closed": sum(row["status"] not in {"todo", "doing", "blocked"}
                                     for row in validated["steps"]),
                "decisions_older": max(0, len(validated["decisions"]) - len(decisions)),
            },
        }
        _obligation_notice(payload, validated["steps"], shown_open_steps,
                           spec_notice=spec_notice)
        encoded = _canonical(payload)
        return "[WORK RECORD]\n" + encoded + "\n[/WORK RECORD]"
    goals_open = [copy.deepcopy(row) for row in validated["goals"]
                  if row["status"] in {"open", "blocked"}]
    goals_done = [_summary(row, kind="goal") for row in validated["goals"]
                  if row["status"] == "done"]
    goals_dropped = [_summary(row, kind="goal") for row in validated["goals"]
                     if row["status"] == "dropped"]
    steps_open = [copy.deepcopy(row) for row in validated["steps"]
                  if row["status"] in {"todo", "doing", "blocked"}]
    steps_done = [_summary(row, kind="step") for row in validated["steps"]
                  if row["status"] == "done"]
    steps_dropped = [_summary(row, kind="step") for row in validated["steps"]
                     if row["status"] == "dropped"]
    decisions = validated["decisions"]
    recent_decisions = [copy.deepcopy(row) for row in decisions[-MAX_RENDER_DECISIONS:]]
    older_decisions = [{"id": row["id"]} for row in decisions[:-MAX_RENDER_DECISIONS]]
    goals_open, goals_open_omitted = _take_bounded(goals_open, MAX_RENDER_OPEN)
    steps_open, steps_open_omitted = _take_bounded(steps_open, MAX_RENDER_OPEN)
    steps_open = [{**row, "text": display_text(row["text"])} for row in steps_open]
    goals_done, goals_done_omitted = _take_bounded(goals_done, MAX_RENDER_SUMMARIES)
    goals_dropped, goals_dropped_omitted = _take_bounded(goals_dropped, MAX_RENDER_SUMMARIES)
    steps_done, steps_done_omitted = _take_bounded(steps_done, MAX_RENDER_SUMMARIES)
    steps_dropped, steps_dropped_omitted = _take_bounded(steps_dropped, MAX_RENDER_SUMMARIES)
    payload = {
        "schema": SCHEMA,
        "goals": {"open": goals_open, "done": goals_done, "dropped": goals_dropped},
        "steps": {"open": steps_open, "done": steps_done, "dropped": steps_dropped},
        "decisions": recent_decisions + older_decisions,
        "omitted": {
            "goals_open": goals_open_omitted, "goals_done": goals_done_omitted,
            "goals_dropped": goals_dropped_omitted, "steps_open": steps_open_omitted,
            "steps_done": steps_done_omitted, "steps_dropped": steps_dropped_omitted,
        },
    }
    _obligation_notice(payload, validated["steps"], steps_open,
                       spec_notice=spec_notice)
    prefix_len = len("[WORK RECORD]\n") + len("\n[/WORK RECORD]")
    payload_limit = max(1, max_chars - prefix_len)
    encoded = _canonical(payload)
    if len(encoded) > payload_limit:
        # The record fields are already bounded.  If a caller requests a
        # smaller-than-default display, reduce only low-priority summaries and
        # older decision ids; visible open records remain structurally complete.
        for key in ("goals", "steps"):
            for bucket in ("done", "dropped"):
                payload[key][bucket] = payload[key][bucket][: max(1, len(payload[key][bucket]) // 2)]
        payload["decisions"] = payload["decisions"][-MAX_RENDER_DECISIONS:]
        payload["omitted"]["render_compacted"] = True
        encoded = _canonical(payload)
    if len(encoded) > payload_limit:
        compact = {
            "schema": SCHEMA,
            "goals": {"open": [{"id": row["id"], "status": row["status"],
                                "title": row["title"]} for row in goals_open],
                      "done": [], "dropped": []},
            "steps": {"open": [{"id": row["id"], "status": row["status"],
                                "text": row["text"]} for row in steps_open],
                      "done": [], "dropped": []},
            "decisions": [],
            "omitted": {"goals_open": goals_open_omitted, "steps_open": steps_open_omitted,
                        "render_compacted": True},
        }
        _obligation_notice(compact, validated["steps"], compact["steps"]["open"],
                           spec_notice=spec_notice)
        encoded = _canonical(compact)
        while len(encoded) > payload_limit:
            goals = compact["goals"]["open"]
            steps = compact["steps"]["open"]
            if not goals and not steps:
                break
            key = "goals" if len(goals) > len(steps) else "steps"
            compact[key]["open"].pop()
            compact["omitted"][key + "_open"] += 1
            encoded = _canonical(compact)
        fallback = encoded
        visible = compact["steps"]["open"]
        _obligation_notice(compact, validated["steps"], visible,
                           spec_notice=spec_notice)
        encoded = _canonical(compact)
        while len(encoded) > payload_limit:
            goals, steps = compact["goals"]["open"], compact["steps"]["open"]
            if not goals and not steps:
                encoded = fallback
                break
            key = "goals" if len(goals) > len(steps) else "steps"
            compact[key]["open"].pop()
            compact["omitted"][key + "_open"] += 1
            _obligation_notice(compact, validated["steps"], compact["steps"]["open"],
                               spec_notice=spec_notice)
            encoded = _canonical(compact)
    return "[WORK RECORD]\n" + encoded + "\n[/WORK RECORD]"


def open_work(state: Mapping[str, object] | "WorkRecordStore") -> list[str]:
    """Return host-record ids that remain open; pure and read-only.

    Ordinary goal ids precede step ids, preserving host insertion order.  A
    seeded root goal is structural and is omitted; its open steps are exposed
    by obligation id so the reducer and green lock name the actual ticket
    clauses.  Blocked work remains open because it is unresolved; done and
    dropped records do not.
    """
    if isinstance(state, WorkRecordStore):
        state = state.snapshot()
    if isinstance(state, Mapping) and isinstance(state.get("work_record"), Mapping):
        state = state["work_record"]
    validated = _validate_record_shape(state)
    host_seeded = any(_host_brief_step(row) for row in validated["steps"])
    advisory_milestones = outcome_milestones_enabled()
    seed_refs = set()
    if advisory_milestones:
        for row in validated["steps"]:
            if _host_brief_step(row):
                fields = row["fields"]
                seed_refs.add(fields["obligation_id"])
                parent = fields.get("parent_obligation_id")
                if isinstance(parent, str):
                    seed_refs.add(parent)
    earlier_steps = set()
    result: list[str] = []
    for row in validated["goals"]:
        if row["status"] not in {"open", "blocked"}:
            continue
        fields = row.get("fields", {})
        if (host_seeded and isinstance(fields, Mapping)
                and fields.get("provenance") == HOST_BRIEF_PROVENANCE
                and fields.get("seeded_obligations") is True):
            continue
        result.append(row["id"])
    for row in validated["steps"]:
        refs = _outcome_milestone_refs(row) if advisory_milestones else None
        advisory = (refs is not None and (not seed_refs or seed_refs.issuperset(refs[0]))
                    and earlier_steps.issuperset(refs[1]))
        if advisory_milestones and row["status"] != "dropped":
            earlier_steps.add(row["id"])
        if row["status"] not in {"todo", "doing", "blocked"}:
            continue
        if advisory:
            continue
        if _host_brief_step(row):
            ident = row["fields"].get("obligation_id")
            if isinstance(ident, str):
                result.append(ident)
                continue
        result.append(row["id"])
    return list(dict.fromkeys(result))


def open_obligations(state: Mapping[str, object] | "WorkRecordStore") -> list[str]:
    """Expose unresolved HOST_BRIEF obligation ids as a pure host hook."""
    return _open_seed_obligations(state)


def _op_schema(op: str, properties: Mapping[str, object], required: Sequence[str]) -> dict:
    return {"type": "object", "properties": {"op": {"const": op}, **dict(properties)},
            "required": list(required), "additionalProperties": False}


_TEXT = lambda limit: {"type": "string", "maxLength": limit}
_ID = {"type": "string", "maxLength": 64}
_VALUE = {"type": ["string", "number", "boolean", "array", "object", "null"]}

OP_SCHEMAS = (
    _op_schema("add_goal", {"title": _TEXT(MAX_TITLE)}, ["op", "title"]),
    _op_schema("add_step", {"goal_id": _ID, "text": _TEXT(MAX_STEP_TEXT),
                             "after": {"anyOf": [_ID, {"type": "null"}]}},
                ["op", "goal_id", "text"]),
    _op_schema("split_step", {"id": _ID, "into": {"type": "array", "minItems": 2,
                                                    "maxItems": 8, "items": _TEXT(MAX_STEP_TEXT)}},
                ["op", "id", "into"]),
    _op_schema("amend_step", {"id": _ID, "text": _TEXT(MAX_STEP_TEXT)}, ["op", "id", "text"]),
    _op_schema("set_status", {"id": _ID, "status": {"type": "string", "enum": list(ALL_STATUSES)},
                               "evidence_ref": {"type": ["string", "null"],
                                                 "maxLength": MAX_EVIDENCE_REF}},
                ["op", "id", "status"]),
    _op_schema("drop", {"id": _ID, "reason": _TEXT(MAX_DROP_REASON)}, ["op", "id", "reason"]),
    _op_schema("add_decision", {"choice": _TEXT(MAX_CHOICE),
                                 "basis_refs": {"type": "array", "maxItems": MAX_BASIS_REFS,
                                                 "items": _TEXT(MAX_REF)},
                                 "supersedes": {"anyOf": [_ID, {"type": "null"}]}},
                ["op", "choice", "basis_refs"]),
    _op_schema("add_field", {"record_id": _ID, "key": _TEXT(MAX_FIELD_KEY), "value": _VALUE},
                ["op", "record_id", "key", "value"]),
)

INTENT_OP_SCHEMAS = (
    _op_schema(
        "claim_implemented",
        {"id": _ID, "evidence_refs": {"type": "array", "maxItems": 8,
                                         "items": _TEXT(MAX_REF)}},
        ["op", "id", "evidence_refs"],
    ),
)


WORK_TOOL = {"type": "function", "function": {
    "name": "work",
    "description": "Apply a bounded list of typed goal, step, decision, or field operations. "
                   "The host assigns ids and rejects invalid or stale mutations with the current "
                   "record. There is no replace or overwrite operation; use amend_step or add_field "
                   "only where its contract permits. Every drop requires a reason.",
    "parameters": {"type": "object", "properties": {
        "ops": {"type": "array", "minItems": 1, "maxItems": MAX_OPS,
                "items": {"oneOf": list(OP_SCHEMAS)}},
    }, "required": ["ops"], "additionalProperties": False},
}}

WORK_INTENT_TOOL = {"type": "function", "function": {
    "name": "work",
    "description": "Submit an intent-only implementation claim for a host obligation. "
                   "The host does not accept model-controlled status changes; it re-runs "
                   "the bound check and keeps the typed record compact.",
    "parameters": {"type": "object", "properties": {
        "ops": {"type": "array", "minItems": 1, "maxItems": 8,
                "items": {"oneOf": list(INTENT_OP_SCHEMAS)}},
    }, "required": ["ops"], "additionalProperties": False},
}}


def tool_surface(base: object, *, intent_only: bool = False) -> object:
    """Append the work tool only when enabled; OFF returns the exact input object."""
    if not enabled() or base is None:
        return base
    result = list(base)
    desired = WORK_INTENT_TOOL if intent_only else WORK_TOOL
    existing = {tool.get("function", {}).get("name"): tool for tool in result
                if isinstance(tool, Mapping) and isinstance(tool.get("function"), Mapping)}
    if "work" in existing:
        if existing["work"] == desired:
            return result
        # STATEFRAME_DECISION_CACHE adds one optional, host-stripped memory
        # field to native tool schemas.  It must not make the existing work
        # tool look like a conflicting definition to this older surface.
        from kernel_decision_cache import enabled as decision_cache_enabled
        if decision_cache_enabled():
            comparable = copy.deepcopy(existing["work"])
            parameters = comparable.get("function", {}).get("parameters", {})
            if isinstance(parameters, Mapping):
                properties = parameters.get("properties")
                if isinstance(properties, Mapping) and "memory" in properties:
                    properties = dict(properties)
                    properties.pop("memory", None)
                    parameters = dict(parameters)
                    parameters["properties"] = properties
                    comparable["function"] = {**comparable["function"],
                                                "parameters": parameters}
                    if comparable == desired:
                        return result
        if intent_only and existing["work"] == WORK_TOOL:
            index = next(index for index, tool in enumerate(result)
                         if tool.get("function", {}).get("name") == "work")
            result[index] = copy.deepcopy(desired)
            return result
        if existing["work"] != desired:
            raise ValueError("conflicting work tool definition")
    result.append(copy.deepcopy(desired))
    return result


def instructions(base: str, *, intent_only: bool = False) -> str:
    if not enabled():
        return base
    if intent_only:
        return base + (
            "\nThe `work` tool is intent-only in host-closure mode: submit only a "
            "claim_implemented operation with host evidence references. The host owns "
            "status and re-runs the bound checks; do not attempt to set or drop records."
        )
    text = base + (
        "\nThe `work` tool is the durable typed work record. Use it for goals, ordered steps, "
        "and decisions that must survive the next frame. It is host-owned: ids are assigned "
        "by the host, invalid operations are rejected with the current state, drops require "
        "a reason, and there is no replace operation. Keep mutations small; use evidence_ref "
        "when reopening a completed item."
    )
    if obligation_seed_enabled():
        text += " HOST_BRIEF steps require an evidence_ref when closing."
    return text


class WorkRecordStore:
    """An atomic host-owned store with no model-controlled ids or top-level keys."""

    def __init__(self, brief: str = "", *, state: Mapping[str, object] | None = None,
                 manifest: Mapping[str, object] | None = None,
                 obligations: Sequence[object] | None = None):
        self.seed_mention_projection: dict[str, object] = {}
        if state is not None:
            clean = _validate_record_shape(state)
            self.goals = clean["goals"]
            self.steps = clean["steps"]
            self.decisions = clean["decisions"]
        else:
            title = _clip_seed(brief, MAX_TITLE) or "Complete the task"
            text = _clip_seed(brief, MAX_STEP_TEXT) or title
            self.goals = [{"id": "goal-0", "title": title, "status": "open", "fields": {}}]
            self.steps = []
            self.decisions = []
            self._counters = {"goal": 0, "step": 0, "decision": 0}
            if obligation_seed_enabled():
                seed_manifest = manifest
                if seed_manifest is None:
                    candidate = getattr(brief, "manifest", None)
                    seed_manifest = candidate if isinstance(candidate, Mapping) else None
                seed = (tuple(obligations) if obligations is not None else
                        extract_obligations(str(brief), seed_manifest))
            else:
                seed = ()
            if seed:
                self.goals[0]["fields"] = {
                    "provenance": HOST_BRIEF_PROVENANCE,
                    "seeded_obligations": True,
                }
                omitted_by_obligation: dict[str, dict[str, int]] = {}
                for operation in host_seed_operations(seed):
                    projected, omitted = _project_seed_mentions(operation["fields"])
                    operation["fields"] = projected
                    if omitted:
                        omitted_by_obligation[str(projected["obligation_id"])] = omitted
                    self._apply_one(operation, host_seed=True)
                if omitted_by_obligation:
                    self.seed_mention_projection = {
                        "array_limit": MAX_FIELD_ARRAY_VALUES,
                        "value_chars_limit": MAX_STEP_TEXT,
                        "fields_bytes_limit": MAX_FIELDS_BYTES,
                        "omitted_by_obligation": omitted_by_obligation,
                    }
            else:
                self.steps = [{"id": "step-0", "goal_id": "goal-0", "text": text,
                               "status": "todo", "fields": {}}]
        self._counters = {"goal": self._next_counter("goal", self.goals),
                          "step": self._next_counter("step", self.steps),
                          "decision": self._next_counter("decision", self.decisions)}
        self.sequence = 0

    @classmethod
    def from_state(cls, state: Mapping[str, object]) -> "WorkRecordStore":
        return cls(state=state)

    @staticmethod
    def _next_counter(prefix: str, rows: Sequence[Mapping[str, object]]) -> int:
        values = []
        for row in rows:
            ident = row.get("id")
            if isinstance(ident, str) and ident.startswith(prefix + "-"):
                suffix = ident[len(prefix) + 1:]
                if suffix.isdigit():
                    values.append(int(suffix))
        return max(values, default=-1) + 1

    def _new_id(self, prefix: str) -> str:
        ident = f"{prefix}-{self._counters[prefix]}"
        self._counters[prefix] += 1
        return ident

    def snapshot(self) -> dict[str, object]:
        return {"schema": SCHEMA, "goals": copy.deepcopy(self.goals),
                "steps": copy.deepcopy(self.steps), "decisions": copy.deepcopy(self.decisions)}

    def render(self, *, max_chars: int = MAX_RENDER_CHARS) -> str:
        return render_work_record(self.snapshot(), max_chars=max_chars)

    def _records(self) -> dict[str, dict]:
        return {row["id"]: row for row in (*self.goals, *self.steps, *self.decisions)}

    def _goal(self, ident: str) -> dict:
        row = next((row for row in self.goals if row["id"] == ident), None)
        if row is None:
            raise ValueError("unknown goal id: " + ident)
        return row

    def _step(self, ident: str) -> dict:
        row = next((row for row in self.steps if row["id"] == ident), None)
        if row is None:
            raise ValueError("unknown step id: " + ident)
        return row

    def _record(self, ident: object) -> dict:
        return self._records().get(ident) or (_ for _ in ()).throw(
            ValueError("unknown record id: " + str(ident)))

    @staticmethod
    def _exact_op(op: object, name: str, required: set[str], optional: set[str] = set()) -> None:
        if not isinstance(op, Mapping):
            raise ValueError("each work operation must be an object")
        if op.get("op") != name:
            raise ValueError("expected operation " + name)
        unknown = set(op) - ({"op"} | required | optional)
        if unknown:
            raise ValueError(f"unknown fields for {name}: " + sorted(map(str, unknown))[0])
        missing = required - set(op)
        if missing:
            raise ValueError(f"{name} requires " + sorted(missing)[0])

    def _apply_one(self, op: Mapping[str, object], *, host_seed: bool = False
                   ) -> str | list[str] | None:
        if not isinstance(op, Mapping):
            raise ValueError("each work operation must be an object")
        name = op.get("op")
        if name == "add_goal":
            self._exact_op(op, name, {"title"})
            if len(self.goals) >= MAX_GOALS:
                raise ValueError(f"goal capacity reached ({MAX_GOALS})")
            self.goals.append({"id": self._new_id("goal"),
                               "title": _string(op["title"], "title", MAX_TITLE),
                               "status": "open", "fields": {}})
            return self.goals[-1]["id"]
        if name == "add_step":
            optional = {"after", "fields"} if host_seed else {"after"}
            self._exact_op(op, name, {"goal_id", "text"}, optional)
            if len(self.steps) >= MAX_STEPS:
                raise ValueError(f"step capacity reached ({MAX_STEPS})")
            goal_id = _record_id(op["goal_id"], "goal_id")
            goal = self._goal(goal_id)
            if goal["status"] in {"done", "dropped"}:
                raise ValueError("cannot add a step to a locked goal; reopen it with evidence_ref first")
            row = {"id": self._new_id("step"), "goal_id": goal_id,
                   "text": _string(op["text"], "text", MAX_STEP_TEXT),
                   "status": "todo", "fields": (_fields(op.get("fields", {}))
                                                    if host_seed else {})}
            after = op.get("after")
            if after is not None:
                after_id = _record_id(after, "after")
                after_row = self._step(after_id)
                if after_row["goal_id"] != goal_id:
                    raise ValueError("after must reference a step in the same goal")
                index = self.steps.index(after_row) + 1
                self.steps.insert(index, row)
            else:
                self.steps.append(row)
            return row["id"]
        if name == "split_step":
            self._exact_op(op, name, {"id", "into"})
            ident = _record_id(op["id"])
            original = self._step(ident)
            self._assert_not_locked(original, action="split")
            original_index = self.steps.index(original)
            values = op["into"]
            if not isinstance(values, list) or not 2 <= len(values) <= 8:
                raise ValueError("into must contain 2 to 8 step texts")
            texts = [_string(value, "into item", MAX_STEP_TEXT) for value in values]
            original["status"] = "dropped"
            original["drop_reason"] = "split into " + ", ".join(self._clip_reason(item) for item in texts)
            index = self.steps.index(original) + 1
            created = []
            for part_index, text in enumerate(texts, start=1):
                fields = copy.deepcopy(original["fields"])
                if _host_brief_step(original):
                    parent = str(fields.get("obligation_id"))
                    fields["parent_obligation_id"] = parent
                    fields["obligation_id"] = f"{parent}-part-{part_index}"
                row = {"id": self._new_id("step"), "goal_id": original["goal_id"],
                       "text": text, "status": "todo", "fields": fields}
                self.steps.insert(index, row)
                index += 1
                created.append(row["id"])
            if outcome_milestones_enabled():
                self._rewrite_split_milestone_prerequisites(
                    ident, created, start_index=original_index + len(created) + 1,
                )
            return created
        if name == "amend_step":
            self._exact_op(op, name, {"id", "text"})
            row = self._step(_record_id(op["id"]))
            self._assert_not_locked(row, action="amend")
            text = _string(op["text"], "text", MAX_STEP_TEXT)
            if row["text"] == text:
                raise ValueError("amend_step is a semantic no-op")
            row["text"] = text
            return row["id"]
        if name == "set_status":
            self._exact_op(op, name, {"id", "status"}, {"evidence_ref"})
            ident = _record_id(op["id"])
            row = self._record(ident)
            if "choice" in row:
                raise ValueError("decisions do not have a status")
            status = op["status"]
            statuses = GOAL_STATUSES if "title" in row else STEP_STATUSES
            if status not in statuses:
                raise ValueError(f"status {status!r} is invalid for this record")
            if status == "dropped":
                raise ValueError("use drop with a required reason for dropped records")
            previous = row["status"]
            evidence = _optional_string(op.get("evidence_ref"), "evidence_ref", MAX_EVIDENCE_REF)
            if previous == "dropped":
                raise ValueError("dropped records are terminal")
            if status == "done" and _host_brief_step(row):
                if not evidence:
                    raise ValueError("HOST_BRIEF steps require evidence_ref to close")
                if not evidence_ref_satisfies(row, evidence):
                    raise ValueError("HOST_BRIEF evidence_ref must name an edit or test receipt")
            if previous == "done" and status != "done" and not evidence:
                raise ValueError("done records are locked; reopening requires evidence_ref")
            if previous == status and (evidence is None or row.get("evidence_ref") == evidence):
                raise ValueError("set_status is a semantic no-op")
            row["status"] = status
            if evidence is not None and "title" not in row:
                row["evidence_ref"] = evidence
            return ident
        if name == "drop":
            self._exact_op(op, name, {"id", "reason"})
            ident = _record_id(op["id"])
            row = self._record(ident)
            if "choice" in row:
                raise ValueError("decisions cannot be dropped; record a superseding decision")
            self._assert_not_locked(row, action="drop")
            reason = _string(op["reason"], "reason", MAX_DROP_REASON)
            row["status"] = "dropped"
            row["drop_reason"] = reason
            row.pop("evidence_ref", None)
            return ident
        if name == "add_decision":
            self._exact_op(op, name, {"choice", "basis_refs"}, {"supersedes"})
            if len(self.decisions) >= MAX_DECISIONS:
                raise ValueError(f"decision capacity reached ({MAX_DECISIONS})")
            choice = _string(op["choice"], "choice", MAX_CHOICE)
            basis = _refs(op["basis_refs"], "basis_refs")
            supersedes = op.get("supersedes")
            if supersedes is not None:
                supersedes = _record_id(supersedes, "supersedes")
                if supersedes not in {row["id"] for row in self.decisions}:
                    raise ValueError("supersedes must reference an existing decision")
            row = {"id": self._new_id("decision"), "choice": choice,
                   "basis_refs": basis, "fields": {}}
            if supersedes is not None:
                row["supersedes"] = supersedes
            self.decisions.append(row)
            return row["id"]
        if name == "add_field":
            self._exact_op(op, name, {"record_id", "key", "value"})
            row = self._record(_record_id(op["record_id"], "record_id"))
            if "status" in row:
                self._assert_not_locked(row, action="add a field to")
            key = _string(op["key"], "key", MAX_FIELD_KEY)
            if not _FIELD_KEY_RE.fullmatch(key):
                raise ValueError(f"key must match {_FIELD_KEY_RE.pattern}")
            if key in row["fields"]:
                raise ValueError("field already exists; no replace or overwrite operation exists")
            if len(row["fields"]) >= MAX_FIELDS:
                raise ValueError(f"field capacity reached ({MAX_FIELDS})")
            row["fields"][key] = _field_value(op["value"])
            return row["id"] + ".fields." + key
        raise ValueError("unknown work operation; replace and overwrite are not supported")

    @staticmethod
    def _clip_reason(value: str) -> str:
        return value if len(value) <= 48 else value[:45] + "..."

    def _rewrite_split_milestone_prerequisites(
            self, prerequisite_id: str, replacements: Sequence[str], *, start_index: int,
    ) -> None:
        """Keep downstream advisory milestones bound to every split prerequisite."""
        for step in self.steps[start_index:]:
            if step["status"] not in {"todo", "doing", "blocked"}:
                continue
            refs = _outcome_milestone_refs(step)
            if refs is None:
                continue
            _source_clauses, prerequisites = refs
            if prerequisite_id not in prerequisites:
                continue
            rewritten = [
                replacement
                for reference in prerequisites
                for replacement in (
                    replacements if reference == prerequisite_id else (reference,)
                )
            ]
            if len(rewritten) > MAX_BASIS_REFS:
                raise ValueError(
                    "splitting prerequisite would exceed the outcome milestone reference limit"
                )
            metadata = dict(step["fields"][_OUTCOME_MILESTONE_FIELD])
            metadata["prerequisites"] = rewritten
            step["fields"][_OUTCOME_MILESTONE_FIELD] = metadata

    @staticmethod
    def _assert_not_locked(row: Mapping[str, object], *, action: str) -> None:
        if row.get("status") == "done":
            raise ValueError(f"done records are locked; reopen with evidence_ref before {action}")
        if row.get("status") == "dropped":
            raise ValueError(f"dropped records are terminal; cannot {action}")

    def apply(self, arguments: Mapping[str, object] | Sequence[Mapping[str, object]]) -> dict[str, object]:
        """Validate and commit one work call atomically."""
        if isinstance(arguments, Mapping):
            if set(arguments) != {"ops"}:
                raise WorkRecordError("work arguments must contain only ops", self.snapshot())
            ops = arguments.get("ops")
        else:
            ops = arguments
        try:
            if not isinstance(ops, list) or not 1 <= len(ops) <= MAX_OPS:
                raise ValueError(f"ops must be a list of 1 to {MAX_OPS} operations")
            open_steps = sum(row["status"] in {"todo", "doing", "blocked"}
                             for row in self.steps)
            rewrite_ops = sum(isinstance(op, Mapping) and op.get("op") in {"drop", "split_step"}
                              for op in ops)
            bulk_limit = max(2, math.ceil(open_steps * 0.20))
            if rewrite_ops > bulk_limit:
                raise ValueError(f"bulk rewrite guard: {rewrite_ops} drop/split operations exceed "
                                 f"the limit of {bulk_limit} for {open_steps} open steps")
            staged = WorkRecordStore.from_state(self.snapshot())
            created = []
            for op in ops:
                result = staged._apply_one(op)
                if result is not None and isinstance(op, Mapping) and op.get("op") in {
                    "add_goal", "add_step", "split_step", "add_decision"
                }:
                    created.extend(result if isinstance(result, list) else [result])
            staged.sequence = self.sequence + 1
        except WorkRecordError:
            raise
        except (TypeError, ValueError, KeyError) as error:
            raise WorkRecordError(str(error), self.snapshot()) from error
        self.goals, self.steps, self.decisions = staged.goals, staged.steps, staged.decisions
        self._counters = staged._counters
        self.sequence = staged.sequence
        return {"schema": SCHEMA, "sequence": self.sequence, "created": created,
                "state": self.snapshot()}


def brief_for_owner(owner: object) -> str:
    """Extract only the public task brief used for the initial host seed."""
    policy = getattr(owner, "information_policy", None)
    brief = getattr(policy, "ordinary_brief", None)
    if not (isinstance(brief, str) and brief.strip()):
        row = getattr(owner, "task_row", {})
        if isinstance(row, Mapping):
            for key in ("_bridge_ordinary_brief", "msg", "brief", "symptom"):
                value = row.get(key)
                if isinstance(value, str) and value.strip():
                    brief = value
                    break
    brief = brief if isinstance(brief, str) else ""
    if obligation_seed_enabled():
        return PublicBrief(brief, public_manifest_for_owner(owner))
    return brief


__all__ = [
    "ALL_STATUSES", "GOAL_STATUSES", "MAX_RENDER_CHARS", "MODE_ENV", "OP_SCHEMAS",
    "SCHEMA", "STEP_STATUSES", "WORK_TOOL", "WorkRecordError", "WorkRecordStore",
    "brief_for_owner", "enabled", "instructions", "linked_files_not_shown_note", "mode",
    "open_obligations", "open_work", "render_open_spec", "render_work_record", "tool_surface",
]
