"""FrameFit5: replace prior assistant/tool turns with one typed StateFrame."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from kernel_stateframe_f4 import (
    HANDOFF_HEADER, escape_state_marker_data, latest_complete_tool_exchange,
)
from kernel_stateframe_envelope import STATE_HEADER, serialize_stateframe_payload
from kernel_greenfact import GREENFACT_TEXT, greenfact_suffix
from kernel_wire_stability import VOLATILE_TAIL_MARKER
from kernel_frame_request_allocation import (
    FrameRequestAllocation,
    FrameRequestAllocationError,
)

if TYPE_CHECKING:
    from kernel_working_set_prepare import PreparedCandidate

SCHEMA = "stateframe-framefit5/1"
PRODUCT_MODE = "FRAME_ONLY"
MAX_SITE_LINES = 80
MAX_SITE_BYTES = 64 * 1024
MAX_CONTEXT_BYTES = 32 * 1024
MAX_OPAQUE_RECEIPT_BYTES = 4 * 1024
MAX_PRODUCT_BYTES = 2 * 1024 * 1024
MAX_SOURCE_REFRESH_ATTEMPTS = 3
_REPORT_DECLARATION = "Report denominators: "
_REPORT_PANEL = (
    "\n\nReport denominators (task-declared CSV, eligible means confirmed by the rule, "
    "null means unknown): "
)
MIGRATION_SITE_PARTITION_ENV = "STATEFRAME_MIGRATION_SITE_PARTITION"


def migration_site_partition_enabled() -> bool:
    return os.environ.get(MIGRATION_SITE_PARTITION_ENV, "off").strip().lower() == "on"


def _arithmetic_units_enabled() -> bool:
    return os.environ.get("STATEFRAME_ARITHMETIC_UNITS", "off").strip().lower() in {"on", "true"}


def _api_attribute_rows_enabled() -> bool:
    return os.environ.get("STATEFRAME_API_ATTRIBUTE_ROWS", "off").strip().lower() == "on"


class FrameFit5Error(RuntimeError):
    """The frame-only request cannot prove its typed replacement state."""


class FrameFit5ProducerError(FrameFit5Error):
    """A StateFrame JSON payload is invalid, with its producer identified."""

    def __init__(self, producer: str) -> None:
        self.producer = producer
        super().__init__(f"frame-only StateFrame JSON is invalid; producer={producer}")


class _CandidateSourceChanged(FrameFit5Error):
    """Candidate bytes moved while a frame-only source window was being rendered."""


class _SiteRequiresPaging(FrameFit5Error):
    """This site cannot be presented as a complete inline edit window."""


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_text(value: object) -> str:
    """Serialize structured StateFrame data without interpolating source text."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _serialize_state_message(payload: Mapping[str, object]) -> str:
    """Serialize one complete StateFrame payload after its structured fields are assembled."""
    from kernel_framefit_receipt_history import model_facing_payload

    return serialize_stateframe_payload(model_facing_payload(payload))


def _json_value(value: object) -> object:
    """Normalize a value through JSON while preserving strings and their exact characters."""
    return json.loads(_json_text(value))


def _legacy_source_path(
        frame_request_allocation: object, allocator_on: bool, runtime: object = None) -> bool:
    """True when legacy source branches run: unallocated and (allocator OFF or subframe worker).

    A subframe worker has an active unit policy, process-wide or bound to the runtime.

    Outside a subframe worker this is exactly the pre-UNITVIS-073 gate, so allocator-ON parent
    requests keep their bytes. Inside a worker the allocator-ON unallocated case is included.
    """
    if frame_request_allocation is not None:
        return False
    if not allocator_on:
        return True
    if getattr(runtime, "_unit_policy", None) is not None:
        return True
    unit_module = sys.modules.get("kernel_unit_policy")
    active = getattr(unit_module, "active", None) if unit_module is not None else None
    return bool(callable(active) and active() is not None)


def _active_unit_spec() -> object | None:
    module = sys.modules.get("kernel_unit_policy")
    active = getattr(module, "active", None) if module is not None else None
    policy = active() if callable(active) else None
    return getattr(policy, "spec", None) if policy is not None else None


def _unit_rows(value: object, paths: set[str]) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    rows = []
    for row in value:
        if not isinstance(row, Mapping):
            continue
        path = row.get("path")
        if isinstance(path, str) and path in paths:
            rows.append(copy.deepcopy(dict(row)))
    return rows


def site_ref_or_inline(
        site: Mapping[str, object], delivered_windows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Reference only source bytes proven present in this request's window bodies."""
    inline = copy.deepcopy(dict(site))
    path, revision, bounds = site.get("path"), site.get("revision"), site.get("lines")
    content, digest = site.get("current_bytes"), site.get("content_sha256")
    if (not isinstance(path, str) or not isinstance(revision, str)
            or not isinstance(bounds, Mapping) or not isinstance(content, str)
            or not isinstance(digest, str) or _sha256(content.encode("utf-8")) != digest):
        return inline
    start, end = bounds.get("start"), bounds.get("end")
    if (type(start) is not int or type(end) is not int or start < 1 or end < start):
        return inline
    from kernel_request_source_window import (
        _model_window_segments, _window_segments,
        parse_model_source_window, parse_window,
    )

    delivered: dict[int, str] = {}
    for message in delivered_windows:
        body = message.get("content")
        if not isinstance(body, str):
            continue
        metadata = parse_model_source_window(body)
        segmenter = _model_window_segments
        if metadata is None:
            metadata = parse_window(body)
            segmenter = _window_segments
        if (metadata is None or metadata.get("path") != path
                or metadata.get("revision") != revision):
            continue
        for row, text in segmenter(body, metadata):
            first, last = row.get("start_line"), row.get("end_line")
            if (type(first) is not int or type(last) is not int
                    or first < 1 or last < first):
                continue
            if row.get("trailing_newline") is False and text.endswith("\n"):
                text = text[:-1]
            lines = text.splitlines(keepends=True)
            if len(lines) != last - first + 1:
                continue
            for number, line_text in enumerate(lines, first):
                if number in delivered and delivered[number] != line_text:
                    return inline
                delivered[number] = line_text
    if any(number not in delivered for number in range(start, end + 1)):
        return inline
    actual = "".join(delivered[number] for number in range(start, end + 1))
    if _sha256(actual.encode("utf-8")) != digest:
        return inline
    inline.pop("current_bytes", None)
    inline["source_ref"] = {
        "path": path, "lines": {"start": start, "end": end},
        "content_sha256": digest,
    }
    return inline


def carry_scoped_continuation_limits(messages: list[dict[str, object]]) -> bool:
    """Keep the host's serialized budget line in a child's typed owner protocol."""
    from kernel_completion_owner import _contract_host_text

    line = next((value.strip() for value in _contract_host_text(messages).splitlines()
                 if value.startswith("[CONTINUATION LIMITS |")), None)
    if line is None:
        return False
    for message in messages:
        if not str(message.get("content") or "").startswith(STATE_HEADER + "\n"):
            continue
        payload, state = _state_payload(message)
        frame = state.get("framefit5")
        if not isinstance(frame, dict) or not isinstance(frame.get("subframe_scope"), Mapping):
            return False
        raw_protocol = frame.get("owner_protocol")
        protocol = dict(raw_protocol) if isinstance(raw_protocol, Mapping) else {
            "schema": "stateframe-framefit5-owner/1"}
        if protocol.get("continuation_limits") == line:
            return False
        protocol["continuation_limits"] = line
        frame["owner_protocol"] = protocol
        state["framefit5"] = frame
        payload["state"] = state
        message["content"] = _serialize_state_message(payload)
        return True
    return False


def _allocator_owns_final_delivery() -> bool:
    from kernel_read_receipts import enabled as working_set_enabled
    return working_set_enabled()


def scope_typed_state_for_unit(
        state: Mapping[str, object], unit_spec: object, *, root: Path | None = None,
        delivered_windows: Sequence[Mapping[str, object]] | None = None,
        continuation_limits: str = "",
) -> dict[str, object]:
    """Keep a worker frame to its contract and receipts; source stays in request messages."""
    serialize = getattr(unit_spec, "to_json", None)
    if not callable(serialize):
        raise FrameFit5Error("subframe state scope has no serializable unit specification")
    raw_spec = serialize()
    if not isinstance(raw_spec, Mapping):
        raise FrameFit5Error("subframe state scope has an invalid unit specification")
    raw_contract = raw_spec.get("contract")
    if not isinstance(raw_contract, Mapping):
        raise FrameFit5Error("subframe state scope has no unit contract")
    raw_check = raw_contract.get("check")
    if not isinstance(raw_check, Mapping):
        raise FrameFit5Error("subframe state scope has no unit check")

    def strings(value: object, label: str) -> list[str]:
        if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
            raise FrameFit5Error(f"subframe state scope has invalid {label}")
        return list(value)

    owns = strings(raw_contract.get("owns"), "owned paths")
    creates = strings(raw_contract.get("creates"), "created paths")
    reads = strings(raw_contract.get("reads"), "read paths")
    hidden_paths = set(strings(raw_spec.get("hidden_paths", []), "hidden paths"))
    requirement_ids = strings(raw_contract.get("requirement_ids"), "requirement ids")
    selectors = strings(raw_check.get("selectors"), "check selectors")
    check_sources = strings(raw_check.get("source_paths"), "check source paths")
    if (set(owns) | set(creates) | set(check_sources)) & hidden_paths:
        raise FrameFit5Error("subframe state scope contract refers to a hidden path")
    reads = [path for path in reads if path not in hidden_paths]
    owned_paths = set(owns) | set(creates)
    visible_paths = owned_paths | set(reads) | set(check_sources)
    from kernel_open_site_capacity import LOCATION_MODE, expand_location_inventory

    if state.get("site_inventory_encoding") == LOCATION_MODE:
        if root is None:
            raise FrameFit5Error("subframe location inventory has no workspace authority")
        source_sites = expand_location_inventory(state, root)
    else:
        source_sites = state.get("open_sites")
        if not isinstance(source_sites, list):
            next_site = state.get("next_site")
            source_sites = [next_site] if isinstance(next_site, Mapping) else []
    if any(not isinstance(site, Mapping) or not isinstance(site.get("path"), str)
           for site in source_sites):
        raise FrameFit5Error("subframe state scope has a malformed edit site")
    unit_sites = _unit_rows(source_sites, owned_paths)
    if delivered_windows is not None and not _allocator_owns_final_delivery():
        # Refs are decided here against pre-final windows. With the working-set
        # allocator on, final delivery is unknown at scope time, so bytes stay inline.
        unit_sites = [site_ref_or_inline(site, delivered_windows) for site in unit_sites]
    requirements = raw_spec.get("requirement_clauses", [])
    if not isinstance(requirements, (list, tuple)):
        raise FrameFit5Error("subframe state scope has invalid requirements")

    ledger_source = state.get("action_ledger")
    ledger = ledger_source if isinstance(ledger_source, Mapping) else {}
    opaque = ledger.get("unclassified_actions", [])
    local_opaque = []
    if isinstance(opaque, list):
        for action in opaque:
            if not isinstance(action, Mapping):
                continue
            if action.get("kind") == "parallel_disposition" or action.get("tool") == "parallel":
                continue
            local_opaque.append(copy.deepcopy(dict(action)))
    last_test = ledger.get("last_test")
    if isinstance(last_test, Mapping):
        selector = last_test.get("target") or last_test.get("selector")
        if isinstance(selector, str) and selector not in selectors:
            last_test = None
    else:
        last_test = None
    scoped_ledger: dict[str, object] = {
        "schema": ledger.get("schema", "stateframe-framefit3-action-ledger/1"),
        "reads": _unit_rows(ledger.get("reads"), visible_paths),
        "edits": _unit_rows(ledger.get("edits"), owned_paths),
        "applied_edits": _unit_rows(state.get("applied_edits"), owned_paths),
        "last_test": copy.deepcopy(dict(last_test)) if isinstance(last_test, Mapping) else None,
        "superseded_test_count": ledger.get("superseded_test_count", 0),
        "unclassified_actions": local_opaque,
    }
    if type(scoped_ledger["superseded_test_count"]) is not int:
        scoped_ledger["superseded_test_count"] = 0

    raw_owner = state.get("owner_protocol")
    owner_protocol: dict[str, object] | None = None
    if isinstance(raw_owner, Mapping):
        owner_protocol = {
            key: copy.deepcopy(raw_owner[key])
            for key in ("schema", "menu_source", "route", "admitted_actions",
                        "continuation_limits", "evidence_pin", "terminal_line")
            if key in raw_owner
        }
    live_continuation_limits = continuation_limits
    continuation_limits = ""
    if delivered_windows is not None:
        from kernel_completion_owner import _contract_host_text

        # The request contract pins the serialized line, which can differ from
        # the live counter after a decision is reserved for this send.
        continuation_limits = next((line.strip() for line in
                                    _contract_host_text(delivered_windows).splitlines()
                                    if line.startswith("[CONTINUATION LIMITS |")),
                                   None)
    if not continuation_limits and owner_protocol is not None:
        # An already-serialized protocol line is what the request contract pinned; the live
        # counter may be one decision ahead of it once this send is reserved.
        existing = owner_protocol.get("continuation_limits")
        continuation_limits = existing if isinstance(existing, str) and existing else None
    if not continuation_limits:
        continuation_limits = live_continuation_limits
    if continuation_limits:
        if owner_protocol is None:
            owner_protocol = {"schema": "stateframe-framefit5-owner/1"}
        owner_protocol["continuation_limits"] = continuation_limits
    raw_verdict = state.get("last_verdict")
    verdict: dict[str, object] = {}
    if isinstance(raw_verdict, Mapping):
        verdict = {
            key: copy.deepcopy(raw_verdict[key])
            for key in ("schema", "status", "current_revision", "tested_revision",
                        "changed_since_check", "check_receipt_id")
            if key in raw_verdict
        }
    verdict.setdefault("schema", "stateframe-framefit4-last-verdict/1")
    verdict["line"] = "Subframe-local check state is recorded in this frame."

    contract: dict[str, object] = {
        key: copy.deepcopy(raw_contract[key])
        for key in ("id", "outcome")
        if key in raw_contract
    }
    contract.update({
        "owns": owns,
        "creates": creates,
        "reads": reads,
        "requirement_ids": requirement_ids,
        "check": {
            "command_kind": raw_check.get("command_kind"),
            "selectors": selectors,
            "source_paths": check_sources,
        },
    })
    for field in ("exports", "consumes"):
        rows = raw_contract.get(field)
        if not isinstance(rows, (list, tuple)):
            continue
        # Contract links keep symbols and ids while omitting paths owned elsewhere.
        keep = ("id", "symbol", "signature") if field == "exports" else (
            "export_id", "symbol", "signature")
        contract[field] = [
            {key: copy.deepcopy(row[key]) for key in keep if key in row}
            for row in rows if isinstance(row, Mapping)
        ]

    result: dict[str, object] = {
        "schema": state.get("schema", SCHEMA),
        "mode": state.get("mode", PRODUCT_MODE),
        "task": copy.deepcopy(state.get("task", {})),
        "next_site": copy.deepcopy(unit_sites[0]) if unit_sites else None,
        "open_sites": unit_sites,
        "read_facts": _unit_rows(state.get("read_facts"), visible_paths),
        "applied_edits": _unit_rows(state.get("applied_edits"), owned_paths),
        "last_verdict": verdict,
        "action_ledger": scoped_ledger,
        "open_work": {
            "next_site_available": bool(unit_sites),
            "open_edit_site_count": len(unit_sites),
            "next_site_source": "unit_scoped_paths",
            "open_requirement_ids": requirement_ids,
            "ticket_clause_completion": "OPEN" if requirements else "not_inferred",
        },
        "subframe_scope": {
            "schema": "stateframe-subframe-state-scope/1",
            "unit_id": raw_spec.get("unit_id"),
            "contract": contract,
            "requirements": copy.deepcopy(list(requirements)),
        },
    }
    if owner_protocol is not None:
        result["owner_protocol"] = owner_protocol
    return result


def _headcarry_mode() -> str:
    value = (os.environ.get("STATEFRAME_HEADCARRY", "off") or "off").strip().lower()
    return value if value in {"off", "shadow", "on"} else "off"


def _validate_unit_headcarry(panel: Mapping[str, object]) -> None:
    unit_module = sys.modules.get("kernel_unit_policy")
    policy = unit_module.active() if unit_module is not None else None
    if policy is None:
        return
    heads = panel.get("heads")
    if not isinstance(heads, list) or any(
            not isinstance(head, Mapping) or not policy.visible(str(head.get("path", "")))
            for head in heads):
        raise FrameFit5Error("subframe head-carry contains a withheld path")


def _update_headcarry(
    frame: dict[str, object],
    *,
    runtime: object,
    root: Path,
    open_sites: Sequence[object],
    applied_edits: Sequence[object],
    messages: Sequence[Mapping[str, object]],
    initial: bool = False,
) -> None:
    mode = _headcarry_mode()
    already_attached = isinstance(frame.get("headcarry"), Mapping)
    if mode == "off" and not already_attached:
        return
    from kernel_stateframe_headcarry import headcarry_owed_reads_enabled, owed_read_rows

    # T2FIX: reads the frame still owes ride the same typed carrier, so the
    # read-delivery truth can mark them present instead of "re-read to see it".
    # Evaluated outside the renderer guard: a misspelled switch must fail loudly,
    # not silently disable every head.
    owed_reads = (owed_read_rows(frame.get("read_facts"))
                  if headcarry_owed_reads_enabled() else [])
    try:
        from kernel_stateframe_headcarry import (
            record_headcarry_rendered,
            record_headcarry_shadow_mismatches,
            render_headcarry,
        )

        from kernel_obligation_assess import UnavailableEvidence
        panel = render_headcarry(
            root,
            open_sites,
            applied_edits,
            messages=messages,
            wire_sites=open_sites,
            owed_reads=owed_reads,
            journal=getattr(runtime, "journal", None),
        )
        if isinstance(panel, UnavailableEvidence):
            frame.pop("headcarry", None)
            setattr(runtime, "_framefit5_headcarry_failed", True)
            setattr(runtime, "_framefit5_headcarry_unavailable", panel)
            return
        panel = _json_value(panel)
        if not isinstance(panel, dict):
            raise TypeError("head-carry renderer did not return a JSON object")
        _validate_unit_headcarry(panel)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        # Head carry is enrichment; a renderer fault must leave the legacy frame usable.
        frame.pop("headcarry", None)
        try:
            setattr(runtime, "_framefit5_headcarry_failed", True)
        except Exception:
            pass
        return

    try:
        setattr(runtime, "_framefit5_headcarry_failed", False)
        setattr(runtime, "_framefit5_headcarry_unavailable", None)
    except Exception:
        pass
    if mode == "shadow" and not already_attached:
        record_headcarry_shadow_mismatches(getattr(runtime, "journal", None), panel)
        return
    frame["headcarry"] = panel
    if initial and mode == "on":
        record_headcarry_rendered(getattr(runtime, "journal", None), panel)


def _pathless_source_path(value: object) -> bool:
    """Missing/blank handles confer no source identity; other values need validation."""
    return value is None or (isinstance(value, str) and not value.strip())


def _safe_relative_path(value: object) -> str:
    raw = str(value or "").replace("\\", "/")
    path = PurePosixPath(raw)
    if (not raw or not path.parts or any(char in raw for char in ("\x00", "\n", "\r"))
            or path.is_absolute() or any(
            part in {"", ".", ".."} or part.casefold() == "backups"
            for part in path.parts)):
        raise FrameFit5Error("frame-only source path is unsafe")
    return path.as_posix()


def _first_content_text(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and isinstance(value.get("text"), str):
        return str(value["text"])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for part in value:
            text = _first_content_text(part)
            if text is not None:
                return text
    return None


def _is_volatile_tail_message(message: Mapping[str, object]) -> bool:
    return (
        message.get("role") == "user"
        and (_first_content_text(message.get("content")) or "").startswith(
            VOLATILE_TAIL_MARKER
        )
    )


def _regenerated_wire_fact(message: Mapping[str, object]) -> str | None:
    content = message.get("content")
    if (message.get("role") == "user" and isinstance(content, str)
            and content.startswith("[WIRE_TRUTH_FACT ")):
        return content
    return None


_FrameSections = tuple[dict[str, object], tuple[dict[str, object], ...], int, int]


def _task_and_latest_turn(
        messages: Sequence[Mapping[str, object]],
) -> _FrameSections:
    from kernel_stateframe_message_layout import is_working_note

    user_rows = [
        (index, message) for index, message in enumerate(messages)
        if message.get("role") == "user"
    ]
    task_row = next(
        ((index, message) for index, message in user_rows
         if str(message.get("content") or "").startswith("Task:")),
        user_rows[0] if user_rows else None,
    )
    if task_row is None:
        raise FrameFit5Error("frame-only request has no task message")
    task_index, task_message = task_row
    last_action_index = max(
        (index for index, message in enumerate(messages)
         if message.get("role") in {"assistant", "tool"}),
        default=-1,
    )
    latest_start = max(task_index + 1, last_action_index + 1)
    latest_rows: list[dict[str, object]] = []
    for message in messages[latest_start:]:
        if (message.get("role") != "user" or not index_safe_message(message)
                or is_working_note(message)):
            continue
        content = message.get("content")
        if message.get("_stateframe_host_state") is True or (
                isinstance(content, str) and content.startswith(HANDOFF_HEADER)):
            continue
        if _is_volatile_tail_message(message) or _regenerated_wire_fact(message) is not None:
            continue
        latest_rows.append(copy.deepcopy(dict(message)))
    latest = tuple(latest_rows)
    return copy.deepcopy(dict(task_message)), latest, task_index, last_action_index


def _reuse_frame_sections() -> bool:
    try:
        from stateframe import _startup_optimization_enabled as enabled
    except ModuleNotFoundError as error:
        if error.name != "stateframe":
            raise
        return False
    return enabled()


def index_safe_message(message: Mapping[str, object]) -> bool:
    return isinstance(message.get("content"), (str, list, type(None)))


def _is_legacy_generated_stateframe_unavailable(message: Mapping[str, object]) -> bool:
    content = message.get("content")
    if not isinstance(content, str):
        return False
    lines = content.splitlines()
    return (
        message.get("role") == "user"
        and len(lines) == 3
        and lines[0] == "[Host fact: StateFrame unavailable]"
        and lines[1].startswith("Reason: ")
        and lines[2] == (
            "Automatic StateFrame and carried source sections are omitted; a current target "
            "section is included only after its bytes are verified. Continue from recorded "
            "conversation history."
        )
    )


def _is_legacy_generated_vacuity_certificate(message: Mapping[str, object]) -> bool:
    content = message.get("content")
    suffix = " Observation only; it never blocks done or certifies repair."
    return (
        message.get("role") == "user"
        and isinstance(content, str)
        and content.startswith("[VERIFICATION CERTIFICATE] ")
        and content.endswith(suffix)
        and all(token in content for token in (
            "; selectors=", "; execution_ids=", "; receipt_ids=", "; counts=",
        ))
    )


def _is_framefit5_source_notice(message: Mapping[str, object]) -> bool:
    if message.get("role") != "user":
        return False
    if _is_legacy_generated_stateframe_unavailable(message):
        return True
    if message.get("_request_budget_section") != "stage_evidence":
        return False
    content = message.get("content")
    if not isinstance(content, str):
        return False
    return content.startswith((
        "[Deferred required source paths]",
        "[Request diet: dropped source ranges]",
        "[Host fact]",
    ))


_FRAMEFIT5_ENGINE_SOURCE_PREFIXES = (
    "[current source:", "[working source:", "[observed source:",
    "[retained source:", "[repair source:", "[paged source:",
    "current_source ", "[source metadata]", "[source content:",
    "[read page]", "[read ",
)


def _is_framefit5_engine_delivery_context(message: Mapping[str, object]) -> bool:
    """Recognize source and check panels whose authority is carried elsewhere."""
    if message.get("role") != "user":
        return False
    if (message.get("_stateframe_host_state") is True
            or message.get("authored_check_context") is True):
        return True
    section = message.get("_request_budget_section", message.get("section"))
    if isinstance(section, str) and section.strip().casefold() in {
            "file_excerpts", "file_reads"}:
        return True
    content = message.get("content")
    if not isinstance(content, str):
        return False
    first_line = content.lstrip().splitlines()[0] if content.strip() else ""
    first_line = first_line.casefold()
    return (first_line.startswith(_FRAMEFIT5_ENGINE_SOURCE_PREFIXES)
            or first_line.startswith("[public check output]"))


def _emit_prior_context_degraded(
        runtime: object, *, dropped_message_count: int, dropped_bytes: int,
) -> None:
    """Journal context shedding without making the typed-state allocator fail closed."""
    fields = {
        "producer": "kernel_stateframe_framefit5",
        "dropped_message_count": dropped_message_count,
        "dropped_bytes": dropped_bytes,
        "dispatch": False,
    }
    emit = getattr(getattr(runtime, "journal", None), "emit", None)
    fallback = {"kind": "framefit_prior_context_degraded", "journaled": False, **fields}
    if not callable(emit):
        print("[stateframe] " + _json_text(fallback), file=sys.stderr)
        return
    try:
        emit("framefit_prior_context_degraded", **fields)
    except Exception:
        print("[stateframe] " + _json_text(fallback), file=sys.stderr)


_FRAMEFIT5_HOST_CONTEXT_PREFIXES = (
    "[Unified stop authority]",
    "[MODULE HEAD |",
    "[INITIALIZATION / CONSTRUCTION FACT]",
    "[LITERAL SITE INVENTORY |",
    "[OPEN UNKNOWNS]",
    "[CONTINUATION LIMITS |",
    "[COMPLETION OWNER]",
    "[WIRE_READ_CONTRACT]",
    "[NATIVE BATCH RECEIPTS]",
    "[USER HOOKS]",
    "Convention evidence from ",
)


def _is_framefit5_host_context_panel(message: Mapping[str, object]) -> bool:
    """Recognize current host panels that must accompany the selected exchange."""
    content = message.get("content")
    return (
        message.get("role") == "user"
        and isinstance(content, str)
        and content.startswith(_FRAMEFIT5_HOST_CONTEXT_PREFIXES)
        and (not content.startswith("[USER HOOKS]")
             or message.get("_request_budget_section") == "user_hooks")
    )


def _wire_truth_facts(messages: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    facts: list[dict[str, object]] = []
    for index, message in enumerate(messages):
        if message.get("role") != "user":
            continue
        content = str(message.get("content") or "")
        if not content.startswith("[WIRE_TRUTH_FACT"):
            continue
        body = content.splitlines()[0].split("]", 1)[-1].strip()
        name, separator, value = body.partition(":")
        if not separator or not name.strip() or not value.strip():
            continue
        facts.append({
            "name": name.strip(),
            "value": value.strip(),
            "source": "recorded_wire_truth",
            "message_index": index,
        })
    return facts


def _prior_user_context(
        messages: Sequence[Mapping[str, object]], task_index: int,
        last_action_index: int, runtime: object = None,
) -> list[dict[str, object]]:
    start = task_index + 1
    stop = last_action_index + 1
    candidates: list[tuple[dict[str, object], int]] = []
    unrepresentable: list[int] = []
    for index in range(start, stop):
        message = messages[index]
        if (message.get("role") != "user"
                or _is_framefit5_source_notice(message)
                or _is_legacy_generated_vacuity_certificate(message)):
            continue
        # A replay may contain the previous generated envelope. Its typed
        # state has its own authority; nesting it as user prose duplicates
        # owner pins and makes historical host bytes part of the minimum.
        if _is_framefit5_engine_delivery_context(message):
            continue
        content_value = message.get("content")
        if not isinstance(content_value, str):
            try:
                size = len(_json_text(content_value).encode("utf-8"))
            except (TypeError, ValueError, RecursionError):
                size = len(str(content_value).encode("utf-8", errors="replace"))
            unrepresentable.append(size)
            continue
        raw = content_value.encode("utf-8")
        header = content_value.splitlines()[0] if content_value else ""
        candidates.append(({
            "kind": "prior_user_context",
            "header": header[:240],
            "content": content_value,
            "content_sha256": _sha256(raw),
            "message_index": index,
        }, len(raw)))

    kept: set[int] = set()
    total = 0
    dropped_message_count = len(unrepresentable)
    dropped_bytes = sum(unrepresentable)
    for row, size in reversed(candidates):
        if size <= MAX_CONTEXT_BYTES - total:
            kept.add(int(row["message_index"]))
            total += size
        else:
            dropped_message_count += 1
            dropped_bytes += size
    if dropped_message_count:
        _emit_prior_context_degraded(
            runtime, dropped_message_count=dropped_message_count,
            dropped_bytes=dropped_bytes,
        )
    return [row for row, _size in candidates if row["message_index"] in kept]


def _row_call_ids(rows: Sequence[Mapping[str, object]]) -> set[str]:
    return {
        call_id
        for row in rows
        for call_id in row.get("call_ids", ())
        if isinstance(call_id, str) and call_id
    }


def _opaque_actions(
        turns: object,
        journal: object = None,
) -> tuple[list[dict[str, object]], set[str]]:
    from kernel_stateframe_action_ledger import (
        MAX_ACTION_ARGUMENT_BYTES,
        _bounded_action_receipt,
        _call_argument_bytes,
        _receipt_line,
        _tool_name,
    )

    if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes, bytearray)):
        raise FrameFit5Error("unclassified action turns are malformed")
    from kernel_wire_identity import public_wire_text

    disabled_parallel_result = (
        "REFUSED RESOURCES_UNAVAILABLE: subframe execution is disabled for this run"
    )
    unit_policy = sys.modules.get("kernel_unit_policy")
    is_subframe_child = unit_policy is not None and unit_policy.active() is not None
    latest_parallel_call_id: str | None = None
    for turn in turns:
        if not isinstance(turn, Sequence) or isinstance(turn, (str, bytes, bytearray)):
            continue
        turn_results = {
            str(item.get("tool_call_id")): item
            for item in turn
            if isinstance(item, Mapping) and item.get("role") == "tool"
        }
        for assistant in turn:
            if not isinstance(assistant, Mapping) or assistant.get("role") != "assistant":
                continue
            calls = assistant.get("tool_calls") or ()
            if not isinstance(calls, Sequence) or isinstance(calls, (str, bytes, bytearray)):
                continue
            for call in calls:
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function")
                call_id = str(call.get("id") or "")
                result = turn_results.get(call_id)
                if (not isinstance(function, Mapping) or function.get("name") != "parallel"
                        or not isinstance(result, Mapping)):
                    continue
                result_text = public_wire_text(str(result.get("content") or ""), journal)
                if call_id and result_text != disabled_parallel_result:
                    latest_parallel_call_id = call_id
    rows: list[dict[str, object]] = []
    ids: set[str] = set()
    seen_turn_objects: set[int] = set()
    seen_call_objects: set[int] = set()
    for turn_index, turn in enumerate(turns):
        if not isinstance(turn, Sequence) or isinstance(turn, (str, bytes, bytearray)):
            raise FrameFit5Error("unclassified action turn is malformed")
        turn_identity = id(turn)
        if turn_identity in seen_turn_objects:
            raise FrameFit5Error("unclassified action turn was supplied more than once")
        seen_turn_objects.add(turn_identity)
        turn_ids: set[str] = set()
        results = {
            str(item.get("tool_call_id")): item
            for item in turn
            if isinstance(item, Mapping) and item.get("role") == "tool"
        }
        assistant_rows = [
            item for item in turn
            if isinstance(item, Mapping) and item.get("role") == "assistant"
        ]
        if not assistant_rows:
            raise FrameFit5Error("unclassified action turn has no assistant action")
        for assistant in assistant_rows:
            text = str(assistant.get("content") or "")
            if text:
                encoded = text.encode("utf-8")
                if len(encoded) > MAX_OPAQUE_RECEIPT_BYTES:
                    rows.append({
                        "kind": "assistant_note_receipt",
                        "turn_index": turn_index,
                        "byte_size": len(encoded),
                        "sha256": _sha256(encoded),
                        "first_line": _receipt_line(text),
                    })
                else:
                    rows.append({
                        "kind": "assistant_note",
                        "turn_index": turn_index,
                        "text": text,
                        "text_sha256": _sha256(encoded),
                    })
            calls = assistant.get("tool_calls") or ()
            if not isinstance(calls, Sequence) or isinstance(calls, (str, bytes, bytearray)):
                raise FrameFit5Error("unclassified assistant tool calls are malformed")
            for call in calls:
                if not isinstance(call, Mapping):
                    raise FrameFit5Error("unclassified tool call is malformed")
                call_identity = id(call)
                if call_identity in seen_call_objects:
                    raise FrameFit5Error("unclassified tool call was supplied more than once")
                seen_call_objects.add(call_identity)
                call_id = str(call.get("id") or "")
                # IDs can be reused by later calls; repeats within a turn are ambiguous.
                if not call_id or call_id in turn_ids:
                    raise FrameFit5Error("unclassified tool call id is invalid")
                turn_ids.add(call_id)
                ids.add(call_id)
                function = call.get("function")
                if not isinstance(function, Mapping):
                    raise FrameFit5Error("unclassified tool call has no function")
                raw_arguments = function.get("arguments", {})
                if isinstance(raw_arguments, str):
                    try:
                        arguments: object = json.loads(raw_arguments)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        arguments = raw_arguments
                else:
                    arguments = copy.deepcopy(raw_arguments)
                argument_bytes = _call_argument_bytes(call)
                result = results.get(call_id)
                if not isinstance(result, Mapping):
                    raise FrameFit5Error("unclassified tool result is missing")
                from kernel_wire_identity import public_wire_text
                result_text = public_wire_text(str(result.get("content") or ""), journal)
                result_bytes = result_text.encode("utf-8")
                tool_name = str(function.get("name") or "unknown")
                if tool_name == "parallel" and result_text != disabled_parallel_result:
                    if is_subframe_child:
                        # The inherited parent exchange is not an action owned by this worker.
                        continue
                    from kernel_parallel import (
                        ParallelError, ParallelReceiptMissing, action_receipt_source,
                        action_receipt_summary, render_parallel_disposition,
                    )
                    try:
                        parallel_result, expanded_plan = action_receipt_source(call_id)
                        if public_wire_text(parallel_result.observation, journal) != result_text:
                            raise ParallelError("subframe result differs from the tool reply")
                        if call_id == latest_parallel_call_id:
                            rows.append(render_parallel_disposition(
                                parallel_result, expanded_plan, journal=journal,
                            ))
                            continue
                        summary, omitted = action_receipt_summary(parallel_result, expanded_plan)
                        summary = public_wire_text(summary, journal)
                    except ParallelReceiptMissing:
                        # Backstop only: a missing receipt is a refused exchange, not corruption.
                        # Present-but-invalid receipts still fail closed in the branch below.
                        _journal_parallel_receipt_missing(journal, call_id)
                        from kernel_parallel import PARALLEL_ACTION_SUMMARY_BYTES
                        summary = result_text.encode("utf-8")[:PARALLEL_ACTION_SUMMARY_BYTES].decode(
                            "utf-8", errors="ignore")
                        rows.append(_validated_bounded_action_receipt(_bounded_action_receipt(
                            call_id, tool_name, arguments, argument_bytes, result_text,
                            turn_index=turn_index, journal=journal, result_summary=summary,
                            omitted_committed=0, outcome="REJECTED",
                        )))
                        continue
                    except ParallelError as error:
                        raise FrameFit5Error(f"typed subframe action receipt is unavailable: {error}") from error
                    receipt = _bounded_action_receipt(
                        call_id, tool_name, arguments, argument_bytes, result_text,
                        turn_index=turn_index, journal=journal,
                        result_summary=summary, omitted_committed=omitted,
                        outcome=("REJECTED" if parallel_result.admission.status == "REFUSED"
                                 or not parallel_result.txn_order else "APPLIED"),
                    )
                    rows.append(_validated_bounded_action_receipt(receipt))
                    continue
                if len(argument_bytes) > MAX_ACTION_ARGUMENT_BYTES:
                    receipt = _bounded_action_receipt(
                        call_id,
                        _tool_name(call) or "unknown",
                        arguments,
                        argument_bytes,
                        result_text,
                        turn_index=turn_index,
                        journal=journal,
                    )
                    rows.append(_validated_bounded_action_receipt(receipt))
                    continue
                first_line = result_text.splitlines()[0] if result_text else ""
                rows.append({
                    "kind": "unclassified_tool_action",
                    "turn_index": turn_index,
                    "call_id": call_id,
                    "tool": str(function.get("name") or "unknown"),
                    "arguments": arguments,
                    "result_receipt": first_line[:240],
                    "result_chars": len(result_text),
                    "result_sha256": _sha256(result_bytes),
                })
    return rows, ids


def _valid_bounded_receipt_path(path: object) -> bool:
    if path is None:
        return True
    if not isinstance(path, str):
        return False
    try:
        if len(path.encode("utf-8")) > 512:
            return False
        return _safe_relative_path(path) == path
    except (FrameFit5Error, UnicodeError):
        return False


def _journal_parallel_receipt_missing(journal: object, call_id: str) -> None:
    """Record that a parallel exchange lacked its receipt; the fold continues with a refusal."""
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit("parallel_receipt_missing", producer="kernel_stateframe_framefit5",
             call_id=call_id[:160], tool="parallel", dispatch=False)


def _validated_bounded_action_receipt(value: object) -> dict[str, object]:
    required = {
        "schema", "kind", "call_id", "tool", "path", "outcome",
        "argument_size_bytes", "argument_sha256", "result_first_line",
        "result_size_bytes", "result_sha256",
    }
    optional = {"call_id_sha256", "tool_sha256", "path_sha256", "turn_index"}
    schema = value.get("schema") if isinstance(value, Mapping) else None
    if schema == "stateframe-bounded-action-receipt/2":
        optional.update({"result_summary", "result_chars", "omitted_committed"})
    if not isinstance(value, Mapping) or not required.issubset(value):
        raise FrameFit5Error("typed oversized action receipt is malformed")
    if set(value) - required - optional:
        raise FrameFit5Error("typed oversized action receipt has unknown fields")

    def valid_digest(candidate: object) -> bool:
        return (
            isinstance(candidate, str)
            and len(candidate) == 64
            and all(character in "0123456789abcdef" for character in candidate)
        )

    from kernel_stateframe_action_ledger import MAX_ACTION_ARGUMENT_BYTES

    call_id = value.get("call_id")
    tool = value.get("tool")
    path = value.get("path")
    argument_size = value.get("argument_size_bytes")
    result_size = value.get("result_size_bytes")
    first_line = value.get("result_first_line")
    path_valid = _valid_bounded_receipt_path(path)
    if (
        schema not in {"stateframe-bounded-action-receipt/1",
                       "stateframe-bounded-action-receipt/2"}
        or value.get("kind") != "bounded_action_receipt"
        or not isinstance(call_id, str) or not call_id or len(call_id) > 160
        or not isinstance(tool, str) or not tool or len(tool) > 120
        or not path_valid
        or value.get("outcome") not in {"APPLIED", "REJECTED", "CLOSED"}
        or type(argument_size) is not int or (
            argument_size <= MAX_ACTION_ARGUMENT_BYTES
            if schema == "stateframe-bounded-action-receipt/1" else argument_size < 0)
        or not valid_digest(value.get("argument_sha256"))
        or type(result_size) is not int or result_size < 0
        or not valid_digest(value.get("result_sha256"))
        or not isinstance(first_line, str) or len(first_line) > 240
    ):
        raise FrameFit5Error("typed oversized action receipt fields are invalid")
    for field in ("call_id_sha256", "tool_sha256", "path_sha256"):
        if field in value and not valid_digest(value[field]):
            raise FrameFit5Error("typed oversized action receipt digest is invalid")
    turn_index = value.get("turn_index")
    if "turn_index" in value and (type(turn_index) is not int or turn_index < 0):
        raise FrameFit5Error("typed oversized action receipt index is invalid")
    if schema == "stateframe-bounded-action-receipt/2":
        from kernel_parallel import PARALLEL_ACTION_SUMMARY_BYTES
        summary = value.get("result_summary")
        if (tool != "parallel" or not isinstance(summary, str) or not summary
                or len(summary.encode("utf-8")) > PARALLEL_ACTION_SUMMARY_BYTES
                or type(value.get("result_chars")) is not int or value["result_chars"] <= 0
                or value["result_chars"] > result_size
                or type(value.get("omitted_committed")) is not int
                or value["omitted_committed"] < 0):
            raise FrameFit5Error("typed subframe action receipt fields are invalid")
    return copy.deepcopy(dict(value))


def _validated_parallel_disposition(value: object) -> dict[str, object]:
    from kernel_fanout_continuation import WRITER_DETAIL_FIELDS, WRITER_SCOPE_FIELDS
    from kernel_parallel import (
        MAX_PARALLEL_DISPOSITION_BYTES, MAX_PARALLEL_UNITS,
        PARALLEL_ACTION_SUMMARY_BYTES, PARALLEL_DISPOSITION_SCHEMA,
    )

    if not isinstance(value, Mapping):
        raise FrameFit5Error("parallel disposition is not an object")
    sections = value.get("sections")
    truncation = value.get("truncation")
    if (
        value.get("schema") != PARALLEL_DISPOSITION_SCHEMA
        or value.get("kind") != "parallel_disposition"
        or not isinstance(value.get("call_id"), str)
        or not value["call_id"] or len(value["call_id"]) > 160
        or not isinstance(sections, Mapping)
        or not isinstance(sections.get("disposition"), Mapping)
        or not isinstance(truncation, Mapping)
    ):
        raise FrameFit5Error("parallel disposition envelope is malformed")
    disposition = sections["disposition"]
    summary = disposition.get("result_summary")
    admission = disposition.get("admission")
    units = disposition.get("units")
    details = disposition.get("unit_details")
    if isinstance(summary, str):
        try:
            summary_bytes = len(summary.encode("utf-8"))
        except UnicodeError as error:
            raise FrameFit5Error("parallel disposition summary is not valid UTF-8") from error
    else:
        summary_bytes = 0
    if (
        not isinstance(summary, str) or not summary
        or summary_bytes > PARALLEL_ACTION_SUMMARY_BYTES
        or not isinstance(disposition.get("final_check"), str)
        or not isinstance(disposition.get("integration"), str)
        or disposition.get("unit_fields") != ["id", "status"]
        or disposition.get("unit_details_fields") != list(WRITER_DETAIL_FIELDS)
        or not isinstance(admission, Mapping)
        or not isinstance(admission.get("status"), str)
        or admission["status"] not in {"ADMITTED", "REFUSED"}
        or not isinstance(units, list) or not isinstance(details, list)
        or len(units) > MAX_PARALLEL_UNITS or len(details) > MAX_PARALLEL_UNITS
    ):
        raise FrameFit5Error("parallel disposition section is malformed")
    unit_ids: set[str] = set()
    allowed_statuses = {
        "NOT_STARTED", "COMMITTED", "COMMITTED_UNVERIFIED", "REFUSED", "BLOCKED",
        "BUDGET_EXHAUSTED", "ENGINE_ERROR", "CANCELLED", "TIMED_OUT", "RECOVERY_REQUIRED",
    }
    for row in units:
        if (not isinstance(row, list) or len(row) != 2
                or not isinstance(row[0], str) or not row[0]
                or len(row[0]) > 24
                or row[0] in unit_ids or not isinstance(row[1], str)
                or row[1] not in allowed_statuses):
            raise FrameFit5Error("parallel disposition unit identity is invalid")
        unit_ids.add(row[0])
    detail_ids: set[str] = set()
    for row in details:
        if (
            not isinstance(row, list) or len(row) != len(WRITER_DETAIL_FIELDS)
            or not isinstance(row[0], str) or row[0] not in unit_ids
            or row[0] in detail_ids
            or row[1] is not None and not isinstance(row[1], str)
            or not isinstance(row[2], list)
            or row[3] is not True and row[3] is not False and row[3] is not None
            or not isinstance(row[4], str)
            or type(row[5]) is not int or row[5] < 0
        ):
            raise FrameFit5Error("parallel disposition unit detail is invalid")
        for file_row in row[2]:
            if (not isinstance(file_row, list) or len(file_row) != 4
                    or not isinstance(file_row[0], str)
                    or not isinstance(file_row[1], str)
                    or file_row[1] not in {"modify", "create"}
                    or type(file_row[2]) is not int or file_row[2] < 0
                    or type(file_row[3]) is not int or file_row[3] < 0):
                raise FrameFit5Error("parallel disposition changed-file detail is invalid")
        detail_ids.add(row[0])
    # unit_scopes is additive: absent on older records, and always the same width when present.
    if (disposition.get("unit_scope_fields", list(WRITER_SCOPE_FIELDS)) != list(WRITER_SCOPE_FIELDS)
            or not isinstance(disposition.get("unit_scopes", []), list)):
        raise FrameFit5Error("parallel disposition unit scopes are malformed")
    scope_ids: set[str] = set()
    for row in disposition.get("unit_scopes", []):
        if (
            not isinstance(row, list) or len(row) != len(WRITER_SCOPE_FIELDS)
            or not isinstance(row[0], str) or row[0] not in unit_ids or row[0] in scope_ids
            or not isinstance(row[1], list) or not isinstance(row[2], list)
            or any(not isinstance(item, str) for item in (*row[1], *row[2]))
        ):
            raise FrameFit5Error("parallel disposition unit scope is invalid")
        scope_ids.add(row[0])
    omitted_units = truncation.get("omitted_units")
    omitted_details = truncation.get("omitted_details")
    status_counts = truncation.get("omitted_status_counts")
    if (
        type(truncation.get("truncated")) is not bool
        or type(omitted_units) is not int or omitted_units < 0
        or type(omitted_details) is not int or omitted_details < 0
        or not isinstance(status_counts, Mapping)
        or any(not isinstance(status, str) or type(count) is not int or count < 0
               for status, count in status_counts.items())
        or any(status not in allowed_statuses for status in status_counts)
        or sum(status_counts.values()) != omitted_units
        or len(details) + omitted_details != len(units) + omitted_units
        or (omitted_units > 0 or omitted_details > 0) and not truncation.get("truncated")
    ):
        raise FrameFit5Error("parallel disposition truncation metadata is invalid")
    try:
        encoded_bytes = len(json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8"))
    except (TypeError, UnicodeError, ValueError) as error:
        raise FrameFit5Error("parallel disposition cannot be serialized") from error
    if encoded_bytes > MAX_PARALLEL_DISPOSITION_BYTES:
        raise FrameFit5Error("parallel disposition exceeds its byte budget")
    return copy.deepcopy(dict(value))


def _ledger_projection(action_context: Mapping[str, object]) -> dict[str, object]:
    raw_ledger = action_context.get("ledger")
    if not isinstance(raw_ledger, Mapping):
        ledger_rows: list[dict[str, object]] = []
    else:
        source_rows = raw_ledger.get("rows")
        if not isinstance(source_rows, Sequence) or isinstance(
                source_rows, (str, bytes, bytearray)):
            raise FrameFit5Error("typed action ledger rows are malformed")
        ledger_rows = [copy.deepcopy(dict(row)) for row in source_rows
                       if isinstance(row, Mapping)]
        if len(ledger_rows) != len(source_rows):
            raise FrameFit5Error("typed action ledger contains an invalid row")
    reads = []
    non_file_reads = []
    for row in ledger_rows:
        if row.get("kind") != "read":
            continue
        target = row.get("path")
        if _pathless_source_path(target):
            # Retain the action and its call coverage, without source-file credit.
            non_file_reads.append({"kind": "non_file_read_receipt",
                                   "call_ids": list(row.get("call_ids", ())), "receipt": row})
        else:
            reads.append(row)
    edits = [row for row in ledger_rows if row.get("kind") == "edit"]
    tests = [row for row in ledger_rows if row.get("kind") == "test"]
    for row in reads:
        if (not isinstance(row.get("path"), str)
                or not isinstance(row.get("lines"), Mapping)
                or not isinstance(row.get("revision"), str)):
            raise FrameFit5Error("typed read receipt lacks path, range, or revision")
    for row in edits:
        if (not isinstance(row.get("path"), str)
                or not isinstance(row.get("lines"), Mapping)
                or not isinstance(row.get("post_edit_revision"), str)):
            raise FrameFit5Error("typed edit receipt lacks path, span, or post-edit revision")
        receipt = row.get("bounded_action_receipt")
        if receipt is not None:
            row["bounded_action_receipt"] = _validated_bounded_action_receipt(receipt)
    latest_test = copy.deepcopy(tests[-1]) if tests else None
    return {
        "schema": "stateframe-framefit3-action-ledger/1",
        "reads": reads,
        "edits": edits,
        "last_test": latest_test,
        "call_ids": sorted(_row_call_ids(ledger_rows)),
        **({"non_file_reads": non_file_reads} if non_file_reads else {}),
    }


def _journal_truth_projection(
        action_context: Mapping[str, object], runtime: object,
        messages: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    records = action_context.get("journal_receipt_records")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        raise FrameFit5Error("FRAMEFIT5 requires a journal receipt projection")
    if any(not isinstance(record, Mapping) for record in records):
        raise FrameFit5Error("FRAMEFIT5 journal receipt projection is malformed")
    from kernel_stateframe_action_ledger import _candidate_revision
    from kernel_vacuity_truth import journal_applied_edit_rows, project_journal_truth

    binding_method = getattr(runtime, "binding", None)
    binding = binding_method() if callable(binding_method) else {}
    candidate_revision = _candidate_revision(messages)
    truth = project_journal_truth(
        records, binding, current_revision=candidate_revision or None,
    )
    status = truth.last_status
    if status is None:
        verdict_line = "GATE_NEVER_RAN"
    else:
        verdict_line = f"LAST {status} at rev {truth.tested_rev or 'UNKNOWN'}"
        if truth.changed_since_check and truth.changed_by:
            verdict_line += f"; changed by edit {truth.changed_by}"
    verdict: dict[str, object] = {
        "schema": "stateframe-vacuity-truth/1",
        "status": status,
        "tested_revision": truth.tested_rev,
        "current_revision": truth.current_rev,
        "changed_since_check": truth.changed_since_check,
        "changed_by": truth.changed_by,
        "check_receipt_id": truth.check_receipt_id,
        "line": verdict_line,
    }
    # Journal positions remain available to audit/replay consumers. The frame
    # references the canonical edit receipt alone, independent of other events.
    applied_edits = [
        {key: value for key, value in row.items() if key != "journal_event_id"}
        for row in journal_applied_edit_rows(records)
    ]
    return applied_edits, verdict


def _mark_stale_check_after_edit(
        framefit5: dict[str, object], rows: Sequence[Mapping[str, object]],
) -> None:
    """Do not present a pre-edit check as a verdict on the current revision."""
    ledger = framefit5.get("action_ledger")
    verdict = framefit5.get("last_verdict")
    if not isinstance(ledger, dict) or not isinstance(verdict, dict):
        return
    last_test = ledger.get("last_test")
    if not isinstance(last_test, dict):
        return
    latest_test_at = max((i for i, row in enumerate(rows)
                          if row.get("kind") == "test"), default=-1)
    later_edit = any(row.get("kind") == "edit" and i > latest_test_at
                     for i, row in enumerate(rows)) if latest_test_at >= 0 else False
    tested = verdict.get("tested_revision") or last_test.get("revision")
    current = verdict.get("current_revision")
    drift = (isinstance(tested, str) and isinstance(current, str)
             and current not in {"", "UNKNOWN"} and tested != current)
    # Journal check receipts are the ordering authority when present. A later
    # typed edit matters only if no journal check can supersede it.
    if not (verdict.get("changed_since_check") or drift
            or (later_edit and not verdict.get("check_receipt_id"))):
        return
    last_test["stale"] = True
    last_test["current_revision"] = current
    verdict["changed_since_check"] = True
    line = str(verdict.get("line") or "")
    if "STALE" not in line:
        verdict["line"] = (f"{line}; STALE check at rev {tested or 'UNKNOWN'}"
                           f"; current rev {current or 'UNKNOWN'}")


def _current_file_revision(root: Path, path: str) -> str | None:
    from kernel_stateframe_action_ledger import _read_open_site_file_bytes

    try:
        raw = _read_open_site_file_bytes(root, path)
    except (OSError, RuntimeError, ValueError):
        return None
    return "sha256:" + _sha256(raw)


def _journal_read_facts(
        action_context: Mapping[str, object], root: Path,
        action_ledger: Mapping[str, object],
) -> list[dict[str, object]]:
    records = action_context.get("journal_receipt_records")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        raise FrameFit5Error("FRAMEFIT5 requires journal read-receipt records")
    if any(not isinstance(record, Mapping) for record in records):
        raise FrameFit5Error("FRAMEFIT5 journal read-receipt records are malformed")

    from kernel_framefit_receipt_history import read_receipt, validate_context

    history = validate_context(action_context)
    receipts_by_path: dict[str, list[dict[str, object]]] = {}
    for event in records:
        read = read_receipt(event)
        if read is not None:
            path, receipt = read
            receipts_by_path.setdefault(path, []).append(receipt)

    raw_reads = action_ledger.get("reads")
    if not isinstance(raw_reads, Sequence) or isinstance(raw_reads, (str, bytes, bytearray)):
        raise FrameFit5Error("FRAMEFIT5 typed read ledger is malformed")
    read_rows: dict[str, list[Mapping[str, object]]] = {}
    for row in raw_reads:
        if not isinstance(row, Mapping):
            raise FrameFit5Error("FRAMEFIT5 typed read ledger contains an invalid row")
        target = row.get("path")
        # Handle/receipt lookups have no source path and confer no file credit.
        # Keep validation strict for every present, nonempty file path.
        if _pathless_source_path(target):
            continue
        path = _safe_relative_path(target)
        read_rows.setdefault(path, []).append(row)

    facts: list[dict[str, object]] = []
    for path, receipts in receipts_by_path.items():
        matched_rows = read_rows.get(path, [])
        source_read = matched_rows[-1] if matched_rows else None
        read_revision = (
            source_read.get("revision")
            if isinstance(source_read, Mapping)
            and isinstance(source_read.get("revision"), str)
            else None
        )
        current_revision = _current_file_revision(root, path)
        unchanged = bool(
            isinstance(read_revision, str)
            and current_revision is not None
            and current_revision == read_revision
        )
        fact: dict[str, object] = {
            "path": path,
            "read_revision": read_revision,
            "current_revision": current_revision,
            "revision_scope": "source_file" if read_revision is not None else "unavailable",
            "unchanged_since_read": unchanged,
            "status": "UNCHANGED" if unchanged else (
                "CHANGED" if read_revision is not None and current_revision is not None
                else "UNVERIFIABLE"
            ),
            "receipt_count": len(receipts),
            "receipts": receipts,
        }
        if history is not None:
            summary = history["reads"][path]
            historical = summary["historical_receipts"]
            if summary["receipt_count"] != len(receipts) + historical["count"]:
                raise FrameFit5Error("journal read receipt accounting is incomplete")
            fact["receipt_count"] = summary["receipt_count"]
            if historical["count"]:
                fact["historical_receipts"] = copy.deepcopy(historical)
        if isinstance(source_read, Mapping):
            lines = source_read.get("lines")
            if isinstance(lines, Mapping):
                fact["lines"] = copy.deepcopy(dict(lines))
            content_sha256 = source_read.get("content_sha256")
            if isinstance(content_sha256, str):
                fact["content_sha256"] = content_sha256
        if not matched_rows:
            fact["journal_workspace_revisions"] = sorted({
                item["workspace_revision"] for item in receipts
                if item["workspace_revision"]
            })
        facts.append(fact)
    return facts


def _site_context_is_unverifiable(action_context: Mapping[str, object]) -> bool:
    site_context = action_context.get("site_context")
    return (
        isinstance(site_context, Mapping)
        and site_context.get("status") == "UNVERIFIABLE"
    )


def _fallback_site_anchor(action_context: Mapping[str, object]) -> tuple[str, int] | None:
    if _site_context_is_unverifiable(action_context):
        return None

    open_site = action_context.get("open_edit_site")
    if isinstance(open_site, Mapping):
        path = _safe_relative_path(open_site.get("path"))
        lines = open_site.get("lines")
        # A rendered site has an exact anchor plus a surrounding excerpt range.
        # Reusing the excerpt's start walks the anchor backwards on each refresh.
        line = open_site.get("line")
        if type(line) is not int or line < 1:
            line = lines.get("start") if isinstance(lines, Mapping) else None
        if type(line) is int and line > 0:
            return path, line

    ledger = action_context.get("ledger")
    rows = ledger.get("rows", ()) if isinstance(ledger, Mapping) else ()
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return None
    row = next(
        (item for item in reversed(rows)
         if isinstance(item, Mapping) and item.get("kind") in {"read", "edit"}
         and not (item.get("kind") == "read" and _pathless_source_path(item.get("path")))),
        None,
    )
    if not isinstance(row, Mapping):
        return None
    path = _safe_relative_path(row.get("path"))
    lines = row.get("lines")
    line = lines.get("start") if isinstance(lines, Mapping) else None
    if type(line) is not int or line < 1:
        raise FrameFit5Error("last read or edit site has no valid line anchor")
    return path, line


def _workspace_root(runtime: object) -> Path:
    owner = getattr(runtime, "owner", None)
    root_value = getattr(owner, "root", None)
    if root_value is None:
        raise FrameFit5Error("frame-only workspace root is unavailable")
    return Path(root_value).resolve(strict=True)


def _editable_site(runtime: object, root: Path, path: str) -> bool:
    """Whether edit advice may name ``path``: never a protected test or a path outside the workspace.

    Advice only. Edit authority (including files created or moved during the run) is enforced
    where edits execute, so this deliberately does not consult the startup edit contract.
    """
    try:
        candidate = (root / path).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    if not candidate.is_relative_to(root):
        return False
    protected = getattr(runtime, "protected_tests", ()) or ()
    return candidate not in protected


def _render_next_site(
    root: Path,
    path: str,
    line: int,
    *,
    source: str,
    literal: str = "",
    expected_text: str | None = None,
) -> dict[str, object]:
    from kernel_stateframe_action_ledger import _read_open_site_file_bytes

    try:
        raw = _read_open_site_file_bytes(root, path)
    except (OSError, RuntimeError) as error:
        raise _CandidateSourceChanged(
            "candidate source became unavailable during frame rendering"
        ) from error
    file_lines = raw.splitlines(keepends=True)
    if not file_lines:
        raise FrameFit5Error("next site file is empty")
    if expected_text is None:
        line = min(line, len(file_lines))
    elif line > len(file_lines):
        raise _CandidateSourceChanged("next remaining site moved outside the current file")
    observed = file_lines[line - 1].decode("utf-8").rstrip("\r\n")
    if expected_text is not None and observed != expected_text:
        raise _CandidateSourceChanged("next remaining site changed during frame construction")
    start = max(1, min(line - 39, len(file_lines) - MAX_SITE_LINES + 1))
    end = min(len(file_lines), start + MAX_SITE_LINES - 1)
    excerpt = b"".join(file_lines[start - 1:end])
    if len(excerpt) > MAX_SITE_BYTES:
        # Keep the independently verifiable anchor when its neighbors need paging.
        excerpt = file_lines[line - 1]
        if len(excerpt) > MAX_SITE_BYTES:
            raise _SiteRequiresPaging("next site exceeds its byte limit")
        start = end = line
    return {
        "schema": "stateframe-framefit4-open-edit-site/1",
        "source": source,
        "literal": literal,
        "path": path,
        "line": line,
        "lines": {"start": start, "end": end, "total": len(file_lines)},
        "revision": "sha256:" + _sha256(raw),
        "content_sha256": _sha256(excerpt),
        "current_bytes": excerpt.decode("utf-8"),
        "current_line": observed,
        "read_this_request": True,
        "action_guidance": {
            "preferred_tool": "str_replace",
            "first_matching_tool": "str_replace",
            "max_calls_to_edit": 2,
            "unchanged_rereads": 0,
        },
    }


def _next_sites(runtime: object, action_context: Mapping[str, object]) -> list[dict[str, object]]:
    from kernel_remaining_sites import remaining_site_inventory
    from kernel_read_receipts import enabled as paging_enabled

    root = _workspace_root(runtime)
    for _attempt in range(MAX_SOURCE_REFRESH_ATTEMPTS):
        inventory = remaining_site_inventory(runtime)
        if not inventory:
            fallback = _fallback_site_anchor(action_context)
            if fallback is None:
                return []
            path, line = fallback
            if not _editable_site(runtime, root, path):
                return []
            try:
                site = _render_next_site(
                    root, path, line, source="last_read_or_edit_region")
                _verify_next_site_bytes(site, root)
                return [site]
            except _CandidateSourceChanged:
                continue
            except _SiteRequiresPaging:
                if not paging_enabled():
                    raise
                return []

        rendered: list[dict[str, object]] = []
        retry = False
        for candidate in inventory:
            path = _safe_relative_path(candidate.get("path"))
            if not _editable_site(runtime, root, path):
                continue
            line = candidate.get("line")
            expected_text = candidate.get("text")
            expected_revision = candidate.get("revision")
            if (type(line) is not int or line < 1
                    or not isinstance(expected_text, str)
                    or not isinstance(expected_revision, str)):
                raise FrameFit5Error("remaining edit-site inventory is malformed")
            try:
                site = _render_next_site(
                    root, path, line, source="remaining_sites_inventory",
                    literal=str(candidate.get("literal") or ""),
                    expected_text=expected_text,
                )
                if site.get("revision") != expected_revision:
                    retry = True
                    break
                _verify_next_site_bytes(site, root)
            except _CandidateSourceChanged:
                retry = True
                break
            except _SiteRequiresPaging:
                if not paging_enabled():
                    raise
                continue
            rendered.append(site)
        if not retry:
            return rendered
    raise FrameFit5Error("candidate source kept changing during final frame rendering")


def _next_site(runtime: object, action_context: Mapping[str, object]) -> dict[str, object] | None:
    sites = _next_sites(runtime, action_context)
    return sites[0] if sites else None


def _run_check_receipts(records: Sequence[object]) -> list[Mapping[str, object]]:
    """The latest run's canonical check receipts: the trailing contiguous check_receipt group."""
    rows = list(records)
    end = next((i for i in range(len(rows) - 1, -1, -1)
                if isinstance(rows[i], Mapping) and rows[i].get("kind") == "check_receipt"), None)
    if end is None:
        return []
    start = end
    while start > 0 and isinstance(rows[start - 1], Mapping) \
            and rows[start - 1].get("kind") == "check_receipt":
        start -= 1
    return [row for row in rows[start:end + 1] if isinstance(row, Mapping)]


def _receipt_selectors(check: Mapping[str, object]) -> list[str]:
    scope = check.get("selector_scope")
    if isinstance(scope, (list, tuple)) and scope:
        return [str(item).strip() for item in scope if str(item).strip()]
    return [part.strip() for part in str(check.get("selector") or "").split(",") if part.strip()]


def _scoped_ratio(runtime: object, checks: Sequence[Mapping[str, object]]) -> tuple[int, int] | None:
    """(covered, required) when the run's passing receipts covered only part of the task's
    declared selectors.  Coverage aggregates every receipt of the run, never just the last."""
    from kernel_public_evidence import declared_task_selectors, scoped_pass_ratio

    owner = getattr(runtime, "owner", None)
    fallback: list[str] = []
    getter = getattr(runtime, "required_public_selectors", None)
    if callable(getter):
        try:
            fallback = [str(item) for item in getter()]
        except Exception:  # noqa: BLE001 - advisory projection must not break frame build
            return None
    row = getattr(owner, "task_row", None)
    declared = declared_task_selectors(
        row if isinstance(row, Mapping) else None,
        tuple(getattr(owner, "f2p_ids", ()) or ()), fallback)
    ran: list[str] = []
    for check in checks:
        status = str(check.get("status") or "").strip().upper()
        if status not in {"PASS", "PASSED", "GREEN", "FAIL", "FAILED", "RED", "BEHAVIOR_FAIL"}:
            continue  # refused / unknown receipts never count as executed
        for name in _receipt_selectors(check):
            if name not in ran:
                ran.append(name)
    return scoped_pass_ratio(declared, ran) if ran else None


def _report_denominators_enabled() -> bool:
    return os.environ.get("STATEFRAME_REPORT_DENOMINATORS", "off") == "on"


def _report_source(root: Path, path: str) -> bytes:
    from kernel_expert_gap_sidecars import _open_root, _read_root_file
    from kernel_public_localization import public_path
    from kernel_read_pointer import _inline_path_allowed
    from kernel_secret_paths import is_secret_file

    if (public_path(path) != path or not _inline_path_allowed(path)
            or not path.endswith(".csv") or is_secret_file(PurePosixPath(path).name)
            or any(char in path for char in ("\n", "\r"))):
        raise ValueError("report source must be an exact public workspace CSV")
    opened = _open_root(root)
    if opened is None:
        raise ValueError("report workspace is unavailable")
    _, descriptor = opened
    try:
        raw = _read_root_file(descriptor, path, byte_limit=MAX_SITE_BYTES)
    finally:
        os.close(descriptor)
    if raw is None:
        raise ValueError("bounded report source is unavailable")
    return raw


def _report_rule(value: object) -> tuple[str, str] | None:
    if value is None:
        return None
    if (not isinstance(value, dict) or value.keys() != {"field", "equals"}
            or not isinstance(value["field"], str) or not value["field"]
            or not isinstance(value["equals"], str)):
        raise ValueError("report rules require a field and exact equality value")
    return value["field"], value["equals"]


def _report_denominator_rows(task_text: str, root: Path) -> list[dict[str, object]]:
    import csv
    import io

    declarations = [line[len(_REPORT_DECLARATION):]
                    for line in task_text.splitlines()
                    if line.startswith(_REPORT_DECLARATION)]
    if len(declarations) != 1 or len(declarations[0]) > MAX_CONTEXT_BYTES:
        return []
    try:
        def unique_fields(pairs):
            fields = dict(pairs)
            if len(fields) != len(pairs):
                raise ValueError("duplicate report declaration field")
            return fields

        spec = json.loads(declarations[0], object_pairs_hook=unique_fields)
        if not isinstance(spec, dict) or spec.keys() - {
                "path", "unit_key", "cohort_field", "eligibility", "outcome", "missing_values"}:
            return []
        path, unit, cohort = (spec.get(key) for key in ("path", "unit_key", "cohort_field"))
        if not isinstance(path, str) or any(
                value is not None and (not isinstance(value, str) or not value)
                for value in (unit, cohort)):
            return []
        eligible = _report_rule(spec.get("eligibility"))
        outcome = _report_rule(spec.get("outcome"))
        missing = spec.get("missing_values")
        if missing is not None and (not isinstance(missing, list)
                                    or any(not isinstance(value, str) for value in missing)):
            return []
        missing_values = set(missing or ())
        if any(rule is not None and rule[1] in missing_values for rule in (eligible, outcome)):
            return []
        raw = _report_source(root, path)
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        columns = {name: index for index, name in enumerate(header)}
        declared = (unit, cohort, eligible[0] if eligible else None, outcome[0] if outcome else None)
        if not header or len(columns) != len(header) or "" in columns or any(
                field is not None and field not in columns for field in declared):
            return []
        revision = "sha256:" + _sha256(raw)
        seen: set[str] = set()
        rows: dict[str | None, dict[str, object]] = {}
        for cells in reader:
            if len(cells) != len(header):
                return []
            if unit is not None:
                key = cells[columns[unit]]
                if not key or key in missing_values or key in seen:
                    return []  # Ambiguous unit identity prevents an exact count.
                seen.add(key)
            label = cells[columns[cohort]] if cohort is not None and missing is not None else None
            if label in missing_values:
                label = None
            if label not in rows:
                can_count = unit is not None and label is not None and eligible is not None
                rows[label] = {
                    "source": path, "source_revision": revision, "cohort": label,
                    "eligible_population": 0 if can_count else None,
                    "observed_denominator": 0 if can_count and outcome is not None else None,
                    "numerator": 0 if can_count and outcome is not None else None,
                    "exclusions": (
                        {"ineligible": 0, "eligibility_missing": 0,
                         "outcome_missing": 0 if outcome is not None else None}
                        if can_count else None
                    ),
                }
            row = rows[label]
            exclusions = row["exclusions"]
            if not isinstance(exclusions, dict):
                continue
            eligibility_value = cells[columns[eligible[0]]]
            if eligibility_value in missing_values:
                exclusions["eligibility_missing"] += 1
            elif eligibility_value != eligible[1]:
                exclusions["ineligible"] += 1
            else:
                row["eligible_population"] += 1
                if outcome is not None:
                    outcome_value = cells[columns[outcome[0]]]
                    if outcome_value in missing_values:
                        exclusions["outcome_missing"] += 1
                    else:
                        row["observed_denominator"] += 1
                        row["numerator"] += outcome_value == outcome[1]
        return list(rows.values())
    except (OSError, RuntimeError, ValueError, csv.Error):
        return []


def build_typed_state(
        messages: Sequence[Mapping[str, object]], action_context: Mapping[str, object],
        runtime: object,
) -> dict[str, object]:
    """Build complete typed state; unsupported turns become typed receipts, never messages."""
    task, _latest, task_index, last_action_index = _task_and_latest_turn(messages)
    ledger = _ledger_projection(action_context)
    applied_edits, last_verdict = _journal_truth_projection(
        action_context, runtime, messages,
    )
    ledger["applied_edits"] = applied_edits
    run_checks = _run_check_receipts(action_context["journal_receipt_records"])
    latest_check = run_checks[-1] if run_checks else None
    if isinstance(latest_check, Mapping):
        latest_test = ledger.get("last_test")
        latest_test = dict(latest_test) if isinstance(latest_test, Mapping) else {}
        receipt_status = str(latest_check.get("status") or "UNKNOWN").strip().upper()
        if receipt_status in {"PASS", "PASSED", "GREEN"} and any(
                str(check.get("status") or "").strip().upper() in {"FAIL", "FAILED", "RED", "BEHAVIOR_FAIL"}
                for check in run_checks):
            receipt_status = "FAIL"  # one failing selector makes the run red
        if receipt_status in {"PASS", "PASSED", "GREEN"}:
            latest_test["verdict"] = "GREEN"
            ratio = _scoped_ratio(runtime, run_checks)
            if ratio is not None:
                # Scoped pass: carry covered/required, never a green fact.
                latest_test["verdict"] = "PARTIAL_PASS"
                latest_test["required_selectors"] = f"{ratio[0]}/{ratio[1]}"
                last_verdict["status"] = "PARTIAL_PASS"
                last_verdict["required_selectors"] = latest_test["required_selectors"]
                last_verdict["line"] = str(last_verdict.get("line") or "").replace(
                    "LAST PASS", f"LAST PARTIAL_PASS ({ratio[0]} of {ratio[1]} required selectors)", 1)
        elif receipt_status in {"FAIL", "FAILED", "RED", "BEHAVIOR_FAIL"}:
            latest_test["verdict"] = "RED"
        latest_test["revision"] = last_verdict["tested_revision"] or "UNKNOWN"
        selector = latest_check.get("selector")
        if isinstance(selector, str) and selector:
            latest_test["target"] = selector
        ledger["last_test"] = latest_test
    # The shared verdict is final here: both projections carry the same status.
    ledger["journal_verdict"] = copy.deepcopy(last_verdict)
    source_ledger = action_context.get("ledger")
    source_rows = source_ledger.get("rows") if isinstance(source_ledger, Mapping) else None
    if isinstance(source_rows, list):
        _mark_stale_check_after_edit(
            {"action_ledger": ledger, "last_verdict": last_verdict}, source_rows,
        )
    opaque, opaque_ids = _opaque_actions(
        action_context.get("unclassified_turns", ()), getattr(runtime, "journal", None))
    opaque.extend(ledger.pop("non_file_reads", ()))
    parallel_dispositions = [
        row for row in opaque
        if isinstance(row, Mapping) and row.get("kind") == "parallel_disposition"
    ]
    if len(parallel_dispositions) > 1:
        raise FrameFit5Error("multiple latest parallel dispositions were produced")
    if parallel_dispositions:
        latest_disposition = parallel_dispositions[0]
        ledger["latest_parallel_disposition"] = _validated_parallel_disposition(
            latest_disposition,
        )
        opaque = [row for row in opaque if row is not latest_disposition]
    ledger_ids = set(ledger["call_ids"])
    source_call_ids = {
        str(call.get("id"))
        for message in messages
        if message.get("role") == "assistant"
        for call in (message.get("tool_calls") or ())
        if isinstance(call, Mapping) and call.get("id")
    }
    superseded_test_ids = {
        value for value in action_context.get("superseded_test_call_ids", ())
        if isinstance(value, str)
    }
    missing = source_call_ids - ledger_ids - opaque_ids - superseded_test_ids
    if missing:
        raise FrameFit5Error("one or more prior tool actions lack typed state")
    ledger.pop("call_ids", None)
    ledger["unclassified_actions"] = opaque
    ledger["superseded_test_count"] = len(superseded_test_ids)
    open_sites = _next_sites(runtime, action_context)
    next_site = open_sites[0] if open_sites else None
    owner_root = _workspace_root(runtime)
    read_facts = _journal_read_facts(action_context, owner_root, ledger)
    wire_facts = _wire_truth_facts(messages)
    owner = getattr(runtime, "owner", None)
    task_row = getattr(owner, "task_row", {})
    task_row = task_row if isinstance(task_row, Mapping) else {}
    ticket_text = task_row.get("ticket")
    ticket_clauses: list[dict[str, object]] = []
    if isinstance(ticket_text, str):
        paragraphs = [part.strip() for part in ticket_text.split("\n\n") if part.strip()]
        if paragraphs and paragraphs[0].startswith("# "):
            paragraphs = paragraphs[1:]
        ticket_clauses = [
            {
                "clause_id": f"C{index}",
                "text": clause,
                "status": "OPEN",
                "source": "runtime_ticket",
                "sha256": _sha256(clause.encode("utf-8")),
            }
            for index, clause in enumerate(paragraphs, 1)
        ]
    open_requirements = next(
        (fact["value"] for fact in wire_facts
         if fact.get("name") == "open_requirement_ids"),
        "UNKNOWN",
    )
    open_work: dict[str, object] = {
        "next_site_available": next_site is not None,
        "open_edit_site_count": len(open_sites),
        "next_site_source": next_site.get("source") if next_site else "unavailable",
        "open_requirement_ids": open_requirements,
        "ticket_clauses": ticket_clauses,
        "ticket_clause_completion": "OPEN" if ticket_clauses else "not_inferred",
    }
    site_context = action_context.get("site_context")
    if isinstance(site_context, Mapping) and site_context.get("status") == "UNVERIFIABLE":
        open_work["site_context_status"] = "UNVERIFIABLE"
        open_work["site_context_reason"] = "latest_file_action_has_no_exact_current_site"
    state = {
        "schema": SCHEMA,
        "mode": PRODUCT_MODE,
        "task": {
            "source": "original_task_message",
            "sha256": _sha256(str(task.get("content") or "").encode("utf-8")),
            "ticket_sha256": (
                _sha256(ticket_text.encode("utf-8")) if isinstance(ticket_text, str) else None
            ),
        },
        "next_site": next_site,
        "open_sites": open_sites,
        "read_facts": read_facts,
        "applied_edits": applied_edits,
        "last_verdict": last_verdict,
        "action_ledger": ledger,
        "established_facts": wire_facts,
        "prior_user_context": _prior_user_context(
            messages, task_index, last_action_index, runtime),
        "open_work": open_work,
    }
    from unit_planner_v2 import unit_plan_state
    current_plan = unit_plan_state(owner)
    if current_plan is not None:
        state["unit_plan"] = current_plan
    from kernel_agent_tools import service as agent_tools_service
    host_tools = agent_tools_service()
    if host_tools is not None and host_tools.jobs.jobs:
        state["jobs"] = host_tools.snapshot()
    from kernel_skills import service as skills_service
    skills = skills_service()
    if skills is not None:
        state["skills"] = skills.catalog()
    from kernel_framefit_receipt_history import attach_history

    attach_history(state, action_context)
    _update_headcarry(
        state,
        runtime=runtime,
        root=owner_root,
        open_sites=open_sites,
        applied_edits=applied_edits,
        messages=messages,
        initial=True,
    )
    from kernel_stateframe_capacity import bound_typed_state

    state = bound_typed_state(state, semantic_messages=messages, action_context=action_context)
    serialized = _json_text(state)
    if len(serialized.encode("utf-8")) > MAX_PRODUCT_BYTES:
        raise FrameFit5Error("typed frame exceeds its product byte limit")
    if (_report_denominators_enabled() and _active_unit_spec() is None
            and getattr(runtime, "_unit_policy", None) is None):
        brief = task_row.get("msg")
        if isinstance(brief, str) and (rows := _report_denominator_rows(brief, owner_root)):
            state["report_denominators"] = rows
    return state


def attach_typed_state(
        action_context: Mapping[str, object], typed_state: Mapping[str, object],
) -> dict[str, object]:
    """Attach FrameFit5 data and select the inventory's next site as F4's open site."""
    result = copy.deepcopy(dict(action_context))
    result["framefit5"] = copy.deepcopy(dict(typed_state))
    report_rows = result["framefit5"].pop("report_denominators", None)
    if report_rows:
        # Optional derived data goes to the volatile tail after evidence fitting.
        result["report_denominators"] = report_rows
    result.pop("open_edit_site", None)
    site = typed_state.get("next_site")
    if isinstance(site, Mapping):
        result["open_edit_site"] = copy.deepcopy(dict(site))
    result["verbatim_turns"] = ()
    result["protected_call_ids"] = ()
    result["keep_k_call_ids"] = ()
    return result


def _state_payload(message: Mapping[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    text = message.get("content")
    if not isinstance(text, str) or not text.startswith(STATE_HEADER + "\n"):
        raise FrameFit5Error("frame-only request lacks a StateFrame block")
    try:
        payload = json.loads(text.split("\n", 1)[1])
    except (TypeError, ValueError, RecursionError) as error:
        producer = (
            "kernel_request_budget._bound_oversized_panels"
            if "[panel excerpt]" in text
            else "kernel_stateframe_framefit5._serialize_state_message"
        )
        raise FrameFit5ProducerError(producer) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("state"), dict):
        # Name the envelope shape (schema field names only, never values) so a fail-closed projection is diagnosable.
        keys = sorted(str(key) for key in payload)[:8] if isinstance(payload, dict) else [type(payload).__name__]
        schema = payload.get("schema") if isinstance(payload, dict) and isinstance(payload.get("schema"), str) else None
        raise FrameFit5Error(
            "frame-only StateFrame state is invalid"
            f" (schema={str(schema)[:40] if schema else 'none'}; keys={','.join(keys)[:120]})"
        )
    state = payload["state"]
    framefit5 = state.get("framefit5")
    if not isinstance(framefit5, Mapping) or framefit5.get("mode") != PRODUCT_MODE:
        raise FrameFit5Error("StateFrame does not contain the frame-only product state")
    return payload, state


def fit_headcarry_to_request_budget(
        messages: list[object],
        *,
        max_request_bytes: int | None = None,
        measure_request_bytes: Callable[[], int] | None = None,
        max_request_tokens: int | None = None,
        measure_request_tokens: Callable[[], int] | None = None,
) -> int:
    """Trim typed headcarry to active request ceilings while preserving valid JSON."""
    if (max_request_bytes is None) != (measure_request_bytes is None):
        raise ValueError("head-carry byte ceiling and measurement must be provided together")
    if (max_request_tokens is None) != (measure_request_tokens is None):
        raise ValueError("head-carry token ceiling and measurement must be provided together")
    from kernel_host_facts import CONFIG_PROVENANCE, config_provenance_enabled
    provenance_on = config_provenance_enabled()
    if (_arithmetic_units_enabled() and (max_request_bytes is not None or max_request_tokens is not None)
            and messages and isinstance(messages[-1], dict)):
        # Leave the head-carry intact if dropping the advisory makes this fit.
        tail = messages[-1]
        if _is_volatile_tail_message(tail) and _remove_arithmetic_units(tail):
            if ((max_request_bytes is None or measure_request_bytes() <= max_request_bytes)
                    and (max_request_tokens is None or measure_request_tokens() <= max_request_tokens)):
                return 0
    if _headcarry_mode() != "on" and not provenance_on:
        return 0
    state_messages = [
        message for message in messages
        if isinstance(message, dict)
        and str(message.get("content") or "").startswith(STATE_HEADER + "\n")
        and ('"framefit5"' in str(message.get("content") or "")
             or "stateframe-framefit5/1" in str(message.get("content") or ""))
    ]
    if len(state_messages) != 1:
        return 0
    state_message = state_messages[0]
    payload, state = _state_payload(state_message)
    frame = state.get("framefit5")
    if (provenance_on and isinstance(frame, dict) and CONFIG_PROVENANCE in frame and (
            measure_request_bytes is not None and measure_request_bytes() > max_request_bytes
            or measure_request_tokens is not None and measure_request_tokens() > max_request_tokens)):
        frame.pop(CONFIG_PROVENANCE)
        state_message["content"] = _serialize_state_message(payload)
    if _headcarry_mode() != "on":
        return 0
    panel = frame.get("headcarry") if isinstance(frame, dict) else None
    if not isinstance(frame, dict) or not isinstance(panel, dict):
        return 0
    original_omitted = panel.get("omitted_count")
    if type(original_omitted) is not int or original_omitted < 0:
        raise FrameFit5Error("typed head-carry omitted count is invalid")

    from kernel_stateframe_headcarry import fit_headcarry_panel_for_request

    original_content = str(state_message["content"])

    def with_candidate(
            candidate: Mapping[str, object],
            measure_request: Callable[[], int],
    ) -> int:
        frame["headcarry"] = dict(candidate)
        state_message["content"] = _serialize_state_message(payload)
        try:
            return measure_request()
        finally:
            frame["headcarry"] = panel
            state_message["content"] = original_content

    fitted = fit_headcarry_panel_for_request(
        panel,
        max_request_bytes=max_request_bytes,
        measure_request_bytes=(
            lambda candidate: with_candidate(candidate, measure_request_bytes)
            if measure_request_bytes is not None else None
        ) if max_request_bytes is not None else None,
        max_request_tokens=max_request_tokens,
        measure_request_tokens=(
            lambda candidate: with_candidate(candidate, measure_request_tokens)
            if measure_request_tokens is not None else None
        ) if max_request_tokens is not None else None,
    )
    removed = fitted["omitted_count"] - original_omitted
    if removed <= 0:
        return 0
    frame["headcarry"] = fitted
    payload["state"] = state
    state_message["content"] = _serialize_state_message(payload)
    _state_payload(state_message)
    return removed


def validate_no_verbatim_turns(turns: object) -> None:
    """Reject every transcript-preservation path in a FRAMEFIT5 product request."""
    if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes, bytearray)):
        raise FrameFit5Error("frame-only prior turns are malformed")
    if turns:
        raise FrameFit5Error("frame-only product cannot retain prior turns")


_FrameSourceRange = tuple[int, int] | tuple[tuple[int, int], ...]


def _framefit_source_identity(
    message: Mapping[str, object],
) -> tuple[str, str, str, _FrameSourceRange | None] | None:
    """Read presentation identity using the source format's own metadata parser.

    This selects carriers, not delivery proof. The final source verifier still
    checks revisions and exact bytes before any allocation can be published.
    """
    from kernel_request_diet import _source_identity
    from kernel_request_source_window import parse_model_source_window, parse_window

    content = message.get("content")
    metadata = parse_model_source_window(content) or parse_window(content)
    if isinstance(metadata, Mapping):
        path, revision, ranges = (
            metadata.get("path"), metadata.get("revision"), metadata.get("ranges"),
        )
        if isinstance(path, str) and isinstance(revision, str) and isinstance(ranges, list):
            spans = tuple(
                (row.get("start_line"), row.get("end_line"))
                for row in ranges if isinstance(row, Mapping)
            )
            if spans and len(spans) == len(ranges) and all(
                type(start) is int and type(end) is int and 1 <= start <= end
                for start, end in spans
            ):
                return "source", path.replace("\\", "/"), revision, spans
    return _source_identity(message)


def _prepared_current_source_messages(
        messages: Sequence[Mapping[str, object]],
        *,
        task: Mapping[str, object],
        newest: Sequence[Mapping[str, object]],
        structured_sources: bool = False,
) -> list[dict[str, object]]:
    """Keep only F4-selected, revision-bound source excerpts in the product request."""
    from kernel_request_diet import section_name, _source_identity

    # Closure-backed candidates need structured identities. Legacy rendering
    # without source authority retains its original source-selection contract.
    source_identity = _framefit_source_identity if structured_sources else _source_identity

    excluded = [task, *newest]
    newest_source_identities = {
        (path, revision, source_range)
        for message in newest
        if message.get("role") == "user"
        for identity in (source_identity(message),)
        if identity is not None
        for kind, path, revision, source_range in (identity,)
        if kind == "source" and path and revision and source_range is not None
    }
    selected: list[dict[str, object]] = []
    seen: set[tuple[str, str, _FrameSourceRange, str]] = set()
    for index, message in enumerate(messages):
        if message.get("role") != "user" or message in excluded:
            continue
        content = message.get("content")
        if (not isinstance(content, str)
                or message.get("_stateframe_host_state") is True
                or section_name(message, index) != "file_excerpts"):
            continue
        identity = source_identity(message)
        if identity is None:
            continue
        kind, path, revision, source_range = identity
        if kind != "source" or not path or not revision or source_range is None:
            continue
        # A selected excerpt already present in the newest user suffix stays in
        # that original position; adding its prepared copy ahead of the suffix
        # duplicates source panels and changes the pinned frame projection.
        if (path, revision, source_range) in newest_source_identities:
            continue
        key = (path, revision, source_range, content)
        if key in seen:
            continue
        seen.add(key)
        selected.append(copy.deepcopy(dict(message)))
    return selected


def _restore_live_hypotheses(
        state_message: Mapping[str, object], live_frame: Mapping[str, object],
) -> dict[str, object]:
    """Restore the bounded hypotheses carrier from the live journal projection."""
    if "hypotheses" not in live_frame:
        return copy.deepcopy(dict(state_message))
    payload, state = _state_payload(state_message)
    from kernel_stateframe_frame_continuity import project_continuity

    candidate, _mismatches = project_continuity(live_frame, payload)
    projected_state = candidate.get("state")
    if not isinstance(projected_state, Mapping) or "hypotheses" not in projected_state:
        return copy.deepcopy(dict(state_message))
    restored_state = copy.deepcopy(state)
    for key in (
            "hypotheses", "hypotheses_omitted", "hypothesis_state",
            "hypothesis_state_omitted"):
        if key in projected_state:
            restored_state[key] = copy.deepcopy(projected_state[key])
        else:
            restored_state.pop(key, None)
    payload["state"] = restored_state
    return {
        **dict(state_message),
        "content": _serialize_state_message(payload),
    }


def _wire_messages(
        messages: Sequence[Mapping[str, object]],
        host_state: Mapping[str, object] | None = None,
) -> list[dict[str, object]]:
    """Apply the shared escape to every final-request message in one place."""
    return [escape_state_marker_data(message, host_state=message is host_state)
            for message in messages]


def _allocated_task_suffix_exchange(
        layout: Mapping[str, object],
        task_message: Mapping[str, object] | None,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]], int]:
    captured_task = layout.get("task_message")
    raw_suffix = layout.get("newest_user_suffix")
    raw_exchange = layout.get("newest_tool_exchange")
    suffix_start = layout.get("newest_user_suffix_start")
    if (not isinstance(captured_task, Mapping) or not isinstance(raw_suffix, list)
            or not isinstance(raw_exchange, list) or type(suffix_start) is not int):
        raise FrameFit5Error("frame-only allocation has an invalid message layout")

    task = copy.deepcopy(dict(captured_task))
    if task_message is not None:
        if (not isinstance(task_message, Mapping) or task_message.get("role") != "user"
                or not index_safe_message(task_message)
                or dict(task_message) != task):
            raise FrameFit5Error("captured frame-only task changed after allocation")

    suffix = [
        copy.deepcopy(dict(message))
        for message in raw_suffix if isinstance(message, Mapping)
    ]
    exchange = [
        copy.deepcopy(dict(message))
        for message in raw_exchange if isinstance(message, Mapping)
    ]
    if len(suffix) != len(raw_suffix) or len(exchange) != len(raw_exchange):
        raise FrameFit5Error("frame-only allocation contains malformed messages")
    return task, suffix, exchange, suffix_start


def _allocated_prefix_messages(
        layout: Mapping[str, object], prefix_start: int, suffix_start: int,
) -> list[dict[str, object]]:
    raw_facts = layout.get("current_user_facts")
    raw_carriers = layout.get("carriers")
    if not isinstance(raw_facts, list) or not isinstance(raw_carriers, list):
        raise FrameFit5Error("frame-only allocation has invalid current facts or carriers")

    rows: list[tuple[object, object]] = []
    rows.extend(
        (fact.get("location"), fact.get("message"))
        for fact in raw_facts if isinstance(fact, Mapping)
    )
    rows.extend(
        (carrier.get("location"), carrier.get("message"))
        for carrier in raw_carriers
        if isinstance(carrier, Mapping) and carrier.get("kind") == "prepared_source"
    )
    expected_count = len(raw_facts) + sum(
        isinstance(carrier, Mapping) and carrier.get("kind") == "prepared_source"
        for carrier in raw_carriers
    )
    if len(rows) != expected_count:
        raise FrameFit5Error("frame-only allocation contains malformed prefix rows")

    by_location: dict[int, dict[str, object]] = {}
    for location, raw_message in rows:
        if (type(location) is not int or not isinstance(raw_message, Mapping)
                or raw_message.get("role") != "user"
                or not index_safe_message(raw_message)):
            raise FrameFit5Error("frame-only allocation contains an invalid prefix message")
        content = raw_message.get("content")
        if (isinstance(content, str)
                and (content.startswith(HANDOFF_HEADER)
                     or _is_volatile_tail_message(raw_message))):
            raise FrameFit5Error("frame-only allocation prefix contains a reserved message")
        if location in by_location:
            raise FrameFit5Error("frame-only allocation repeats a prefix location")
        by_location[location] = copy.deepcopy(dict(raw_message))

    if (suffix_start < prefix_start
            or sorted(by_location) != list(range(prefix_start, suffix_start))):
        raise FrameFit5Error("frame-only allocation prefix locations are not contiguous")
    return [by_location[index] for index in range(prefix_start, suffix_start)]


def _validate_allocated_composition(
        result: Sequence[Mapping[str, object]],
        exchange: Sequence[Mapping[str, object]],
) -> None:
    action_messages = [
        message for message in result if message.get("role") in {"assistant", "tool"}
    ]
    if action_messages != list(exchange):
        raise FrameFit5Error("frame-only allocation retained messages outside newest exchange")
    if (not result or not _is_volatile_tail_message(result[-1])
            or any(str(message.get("content") or "").startswith(HANDOFF_HEADER)
                   for message in result)):
        raise FrameFit5Error("frame-only allocation did not preserve final wire structure")
    if len(json.dumps(result, ensure_ascii=False, default=str).encode("utf-8")) > MAX_PRODUCT_BYTES:
        raise FrameFit5Error("frame-only request exceeds its product byte limit")


def _compose_allocated_frame_only(
        systems: Sequence[Mapping[str, object]],
        task_message: Mapping[str, object] | None,
        state_block: Mapping[str, object],
        allocation: FrameRequestAllocation,
) -> list[dict[str, object]]:
    try:
        allocation.validate()
    except FrameRequestAllocationError as exc:
        raise FrameFit5Error("frame-only allocation failed integrity validation") from exc

    layout = allocation.source_layout
    task, suffix, exchange, suffix_start = _allocated_task_suffix_exchange(
        layout, task_message,
    )
    prefix_start = len(systems) + 2
    prefix = _allocated_prefix_messages(layout, prefix_start, suffix_start)
    result = _wire_messages([
        *[copy.deepcopy(dict(message)) for message in systems],
        task,
        state_block,
        *prefix,
        *suffix,
        *exchange,
        {"role": "user", "content": VOLATILE_TAIL_MARKER},
    ], state_block)
    _validate_allocated_composition(result, _wire_messages(exchange))
    return result


_VIABLE_PAIR_PANEL = "viable_alternatives"
_VIABLE_PAIR_PANEL_TOKENS = 120


def viable_pair_fits_panel(panel: Mapping[str, object]) -> bool:
    from kernel_context import token_estimate

    return token_estimate({_VIABLE_PAIR_PANEL: panel}) <= _VIABLE_PAIR_PANEL_TOKENS


def _viable_pair_request_fits(
        runtime: object, capture: object, messages: list[dict[str, object]],
        source_plan: Mapping[str, object] | None,
) -> bool:
    """Price the intact envelope. Leave the advisory out under source pressure."""
    from kernel_context import token_estimate
    from kernel_read_receipts import enabled as working_set_enabled
    from kernel_request_budget import (
        FREE_STAGE,
        _lean_request_limits,
        _request_token_meter,
    )

    preparation = getattr(capture, "_request_preparation_input", None)
    body = getattr(capture, "_capacity_retry_original_body", None)
    surface = getattr(capture, "final_tool_surface", None)
    request_id = capture.request_id
    if getattr(preparation, "request_id", None) == request_id:
        body = json.loads(preparation.body)
    if (not isinstance(body, Mapping) or not isinstance(surface, Mapping)
            or surface.get("request_id") != request_id
            or not isinstance(surface.get("tools"), list)):
        return False
    body = {**body, "messages": messages, "tools": surface["tools"]}
    meter = _request_token_meter(runtime, capture)
    if working_set_enabled():
        return isinstance(source_plan, Mapping) and _viable_pair_working_set_fits(
            runtime, capture, body, source_plan, meter,
        )
    tokens, method = meter.measure(body)
    byte_limit, prompt_limit = _lean_request_limits(
        body, FREE_STAGE, exact_tokenizer=method == "tokenize", meter=meter,
    )
    budget = getattr(capture, "request_budget_final_wire", None) or {}
    limits = getattr(capture, "_capacity_retry_limits", None)
    return (
        len(json.dumps(body).encode("utf-8"))
        <= min(byte_limit, budget.get("max_request_bytes", byte_limit),
               getattr(limits, "max_request_bytes", byte_limit))
        and tokens <= min(prompt_limit, budget.get("max_prompt_tokens", prompt_limit),
                          getattr(limits, "max_prompt_tokens", prompt_limit))
        and token_estimate(body) <= runtime.frame_ceiling
    )


def _viable_pair_working_set_fits(runtime, capture, body, source_plan, meter) -> bool:
    from dataclasses import replace

    from kernel_cache_layout_candidate import compose_stable_guidance, final_layout_mode
    from kernel_greenfact import GREENFACT_TEXT
    from kernel_launch_identity_cost import reasoning_profile
    from kernel_request_diet import provider_bytes_per_token
    from kernel_working_set_live import (
        STABLE_FIRST_ENV,
        _source_plan_with_deferred_omissions,
        live_measure,
        working_set_limits,
    )
    from kernel_working_set_prepare import _layout_candidates, _violations
    from kernel_working_set_render import propose_slots
    from kernel_working_set_shadow import freeze_shadow
    from kernel_working_set_snapshot import PreparationSnapshot

    # Price the complete preferred envelope with all source slots at their
    # richest policy mode. The advisory never competes with a source slot.
    body = compose_stable_guidance(capture, copy.deepcopy(body))
    tail = body["messages"][-1]
    if not isinstance(tail.get("content"), str):
        return False
    if not greenfact_suffix(tail["content"]):
        tail["content"] += GREENFACT_TEXT  # reserve the later conditional host fact
    context = copy.copy(runtime)
    context._request_source_closure = _source_plan_with_deferred_omissions(
        copy.deepcopy(source_plan),
    )
    snapshot = freeze_shadow(
        body, context, request_id=capture.request_id,
        dialect="openai-strict" if "max_completion_tokens" in body else "llama.cpp",
        reasoning_mode=reasoning_profile(manifest=capture.journal.manifest).mode,
    )
    if not isinstance(snapshot, PreparationSnapshot):
        return False
    ratio = provider_bytes_per_token(meter, body)
    if ratio is not None:
        cap, _, prompt_limit = working_set_limits(body, meter)
        snapshot = replace(snapshot, byte_cap=cap, prompt_limit=prompt_limit, bytes_per_token=ratio)
    limits = getattr(capture, "_capacity_retry_limits", None)
    layouts = ("plain",)
    if final_layout_mode() == "on":
        layouts += ("final_cache",)
        if os.environ.get(STABLE_FIRST_ENV, "off").strip().lower() == "on":
            layouts += ("stable_first",)
    snapshot = replace(
        snapshot, layouts=layouts, frame_limit=runtime.frame_ceiling,
        byte_cap=min(snapshot.byte_cap, getattr(limits, "max_request_bytes", snapshot.byte_cap)),
        prompt_limit=min(snapshot.prompt_limit,
                         getattr(limits, "max_prompt_tokens", snapshot.prompt_limit)),
    )
    try:
        richest = {slot.key: slot.richest_first[0][0] for slot in propose_slots(snapshot)}
        measure = live_measure(meter)
        return all(not _violations(snapshot, candidate, measure(candidate.wire))
                   for candidate in _layout_candidates(snapshot, richest))
    except (KeyError, TypeError, ValueError):
        return False


def _viable_pair_for_frame(alternatives: object, frame: Mapping[str, object]) -> dict | None:
    sites = [frame.get("next_site"), *frame.get("open_sites", ())]
    paths = [site["path"] for site in sites
             if isinstance(site, Mapping) and isinstance(site.get("path"), str)]
    pair = alternatives.for_edit(paths)
    return pair if pair is not None else alternatives.for_evidence(paths)


def _owned_state_message(
        messages: Sequence[Mapping[str, object]], runtime: object,
        capture: object = None,
) -> Mapping[str, object] | None:
    """Use structural ownership and reject explicit ledger disagreement."""
    from kernel_frame_optional_allocation import FrameAllocationReplanNeeded
    from kernel_host_authorship import ledger_of, row_kinds, structural_class
    from kernel_stable_wire_ownership import request_frame_index

    ledger = ledger_of(capture) or ledger_of(runtime)
    kinds = row_kinds(ledger, messages, capture=capture)
    try:
        state_index = request_frame_index(messages, capture=capture)
    except (FrameAllocationReplanNeeded, ValueError):
        return None
    if (type(state_index) is not int or not 0 <= state_index < len(messages)
            or structural_class(messages, state_index, capture=capture) != "frame"
            or kinds[state_index] not in (None, "state")
            or any(kind == "state" and index != state_index
                   for index, kind in enumerate(kinds))):
        return None
    return messages[state_index]


def _fit_viable_pair(runtime: object, messages: list[dict[str, object]],
                     source_plan: Mapping[str, object] | None) -> None:
    alternatives = getattr(runtime, "viable_alternatives", None)
    if alternatives is None:
        return
    capture = getattr(runtime, "_active_capture", None)
    state_message = _owned_state_message(messages, runtime, capture)
    if not isinstance(state_message, dict):
        return
    payload, state = _state_payload(state_message)
    frame = state["framefit5"]
    if frame.pop(_VIABLE_PAIR_PANEL, None) is not None:
        state_message["content"] = _serialize_state_message(payload)
    panel = _viable_pair_for_frame(alternatives, frame)
    if (panel is None or not viable_pair_fits_panel(panel) or capture is None
            or capture.request_id != getattr(runtime, "current_request_id", None)):
        return
    original = state_message["content"]
    frame[_VIABLE_PAIR_PANEL] = panel
    state_message["content"] = _serialize_state_message(payload)
    if not _viable_pair_request_fits(runtime, capture, messages, source_plan):
        state_message["content"] = original


def viable_pair_delivery_receipt(
        runtime: object, submission_fields: Mapping[str, object],
) -> dict[str, object] | None:
    """Build a receipt for the exact final wire before its submit event is committed."""
    request_id = submission_fields.get("request_id")
    attempt = submission_fields.get("transport_attempt")
    payload_sha256 = submission_fields.get("payload_hash")
    journal = getattr(runtime, "journal", None)
    alternatives = getattr(runtime, "viable_alternatives", None)
    request_records = getattr(journal, "request_records", None)
    if (not isinstance(request_id, str) or not request_id or alternatives is None
            or type(attempt) is not int or attempt < 1
            or not isinstance(payload_sha256, str)
            or not payload_sha256.startswith("sha256:")
            or len(payload_sha256) != len("sha256:") + 64
            or not callable(request_records)):
        return None
    try:
        int(payload_sha256.removeprefix("sha256:"), 16)
    except ValueError:
        return None

    events = tuple(request_records(request_id))
    preparations = [
        event for event in events
        if isinstance(event, Mapping)
        and event.get("kind") == "request_final_wire_prepared"
        and event.get("request_id") == request_id
        and event.get("transport_attempt") == attempt
        and type(event.get("sequence")) is int
        and event["sequence"] > 0
    ]
    if not preparations:
        return None
    prepared = max(
        preparations,
        key=lambda event: event.get("sequence", 0)
        if type(event.get("sequence")) is int else 0,
    )
    if (prepared.get("provider_request") is not True
            or prepared.get("payload_sha256") != payload_sha256):
        return None
    from kernel_cache_layout_view import semantic_messages

    prepared_messages = prepared.get("messages")
    if not isinstance(prepared_messages, (list, tuple)):
        return None
    try:
        capture = getattr(runtime, "_active_capture", None)
        messages = semantic_messages(prepared_messages)
        state_message = _owned_state_message(messages, runtime, capture)
        if state_message is None:
            return None
        frame = _state_payload(state_message)[1]["framefit5"]
    except (FrameFit5Error, IndexError, KeyError, RecursionError, TypeError, ValueError):
        return None
    panel = frame.get(_VIABLE_PAIR_PANEL) if isinstance(frame, Mapping) else None
    if not isinstance(panel, Mapping):
        return None
    try:
        if (not viable_pair_fits_panel(panel)
                or dict(panel) != _viable_pair_for_frame(alternatives, frame)):
            return None
    except (KeyError, RecursionError, TypeError, ValueError):
        return None
    pair_sha256 = "sha256:" + _sha256(_json_text(panel).encode("utf-8"))
    return {
        "event_schema": "stateframe-viable-alternatives-delivery/1",
        "transport_attempt": attempt,
        "payload_sha256": payload_sha256,
        "pair_sha256": pair_sha256,
        "pair": copy.deepcopy(dict(panel)),
    }


def compose_frame_only(
        prepared: Sequence[Mapping[str, object]],
        source_messages: Sequence[Mapping[str, object]],
        *, live_frame: Mapping[str, object] | None = None,
        task_message: Mapping[str, object] | None = None,
        host_text_messages: Sequence[Mapping[str, object]] = (),
        frame_request_allocation: FrameRequestAllocation | None = None,
        structured_sources: bool = False,
        volatile_micrograph: bool = False,
        _source_sections: _FrameSections | None = None,
) -> list[dict[str, object]]:
    """Assemble the StateFrame, current user blocks, newest exchange, and volatile tail."""
    systems = [copy.deepcopy(dict(message)) for message in prepared
               if message.get("role") == "system"]
    if not systems:
        systems = [copy.deepcopy(dict(message)) for message in source_messages
                   if message.get("role") == "system"]
    if frame_request_allocation is None:
        sections = (_source_sections if _source_sections is not None
                    else _task_and_latest_turn(source_messages))
        task, newest, _task_index, _last_action_index = sections
        if isinstance(task_message, Mapping):
            if (task_message.get("role") != "user"
                    or not index_safe_message(task_message)):
                raise FrameFit5Error("captured FrameFit5 task message is invalid")
            task = copy.deepcopy(dict(task_message))
    state_blocks = [message for message in prepared
                    if isinstance(message, Mapping)
                    and str(message.get("content") or "").startswith(STATE_HEADER + "\n")]
    if len(state_blocks) != 1:
        header_mentions = sum(
            str(message.get("content") or "").count(STATE_HEADER)
            for message in prepared
        )
        roles = tuple(str(message.get("role") or "") for message in prepared)
        raise FrameFit5Error(
            f"frame-only projection requires one StateFrame, found {len(state_blocks)}; "
            f"header_mentions={header_mentions}; roles={roles}"
        )
    state_block = copy.deepcopy(dict(state_blocks[0]))
    _payload, _state = _state_payload(state_block)
    if frame_request_allocation is not None:
        from kernel_frame_optional_allocation import render_optional_selection
        # Legacy hand-built allocations need no optional projection; production
        # snapshots carry the exact semantic site records and original panel.
        if "sites" in frame_request_allocation.site_inventory:
            _state["framefit5"] = render_optional_selection(
                _state["framefit5"], frame_request_allocation.optional_heads,
                frame_request_allocation.site_inventory,
            )
            state_block["content"] = _serialize_state_message(_payload)
    if isinstance(live_frame, Mapping):
        state_block = _restore_live_hypotheses(state_block, live_frame)
    if volatile_micrograph:
        payload, state = _state_payload(state_block)
        if "micrograph" in state:
            state.pop("micrograph")
            state_block["content"] = _serialize_state_message(payload)
    if frame_request_allocation is not None:
        return _compose_allocated_frame_only(
            systems, task_message, state_block, frame_request_allocation,
        )
    current_sources = _prepared_current_source_messages(
        prepared, task=task, newest=newest, structured_sources=structured_sources,
    )
    source_notices = []
    seen_source_notices: set[str] = set()
    for message in prepared:
        content = message.get("content")
        if (message.get("role") != "user"
                or not isinstance(content, str)
                or message in newest
                or not _is_framefit5_source_notice(message)
                or content in seen_source_notices):
            continue
        seen_source_notices.add(content)
        source_notices.append(copy.deepcopy(dict(message)))
    host_context_panels = []
    seen_host_context_panels: set[str] = set()
    for message in host_text_messages:
        content = message.get("content")
        if (message.get("role") != "user"
                or not isinstance(content, str)
                or message in newest
                or not _is_framefit5_host_context_panel(message)
                or content in seen_host_context_panels):
            continue
        seen_host_context_panels.add(content)
        host_context_panels.append(copy.deepcopy(dict(message)))
    latest_exchange = latest_complete_tool_exchange(source_messages)
    if latest_exchange is None:
        raise FrameFit5Error("latest assistant tool-call exchange is incomplete or mismatched")
    task_is_state_frame = task.get("_stateframe_host_state") is True
    task_messages = [] if task_is_state_frame else [task]
    from kernel_skills import service as skills_service
    skills = skills_service()
    skill_messages = skills.messages() if skills is not None else []
    from kernel_stateframe_message_layout import is_working_note
    working_notes = [message for message in source_messages[_last_action_index + 1:]
                     if is_working_note(message)][-1:]
    result = _wire_messages([
        *systems, *task_messages, state_block, *skill_messages, *current_sources, *source_notices,
        *host_context_panels, *working_notes, *newest,
        *(copy.deepcopy(dict(message)) for message in latest_exchange),
        {"role": "user", "content": VOLATILE_TAIL_MARKER},
    ], state_block)
    wire_exchange = _wire_messages(latest_exchange)
    action_messages = [message for message in result
                       if message.get("role") in {"assistant", "tool"}]
    if action_messages != wire_exchange:
        raise FrameFit5Error("frame-only projection retained messages outside the newest tool exchange")
    if (len(result) < len(wire_exchange) + 1
            or result[-len(wire_exchange) - 1:-1] != wire_exchange
            or not _is_volatile_tail_message(result[-1])):
        raise FrameFit5Error("frame-only projection must place one volatile tail after its newest exchange")
    if any(str(message.get("content") or "").startswith(HANDOFF_HEADER) for message in result):
        raise FrameFit5Error("frame-only projection retained an F4 handoff")
    if len(json.dumps(result, ensure_ascii=False, default=str).encode("utf-8")) > MAX_PRODUCT_BYTES:
        raise FrameFit5Error("frame-only request exceeds its product byte limit")
    return result


def _require_owned_source_rendered(
        messages: Sequence[Mapping[str, object]],
        source_plan: Mapping[str, object],
        sources: Mapping[str, str] | None,
) -> None:
    """Fail closed when allocator-ON unallocated assembly drops retained owned source.

    Every path behind a retained bounded-delivery unit must render as a verified
    current source block. Deferred paths are withheld on purpose behind a notice
    and are exempt.
    """
    bounded = source_plan.get("bounded_delivery")
    if not isinstance(bounded, Mapping):
        return
    from kernel_request_source_window import verify_current_source_message
    retained_raw = bounded.get("retained_handles", ())
    if not isinstance(retained_raw, Sequence) or isinstance(retained_raw, (str, bytes, bytearray)):
        raise FrameFit5Error("owned source delivery has malformed retained handles")
    retained = {str(handle).strip() for handle in retained_raw if str(handle).strip()}
    if not retained:
        return
    deferred_raw = source_plan.get("deferred_paths", ())
    deferred: set[str] = set()
    if isinstance(deferred_raw, Sequence) and not isinstance(deferred_raw, (str, bytes, bytearray)):
        deferred = {str(path).replace("\\", "/") for path in deferred_raw}
    units_raw = source_plan.get("units", ())
    if not isinstance(units_raw, Sequence) or isinstance(units_raw, (str, bytes, bytearray)):
        raise FrameFit5Error("owned source delivery has malformed units")
    required: list[str] = []
    for unit in units_raw:
        if not isinstance(unit, Mapping):
            continue
        handle = str(unit.get("unit_handle") or unit.get("unit_id") or unit.get("handle") or "").strip()
        path = str(unit.get("path", "")).replace("\\", "/").strip()
        if handle in retained and path and path not in deferred and path not in required:
            required.append(path)
    for path in required:
        source = sources.get(path) if isinstance(sources, Mapping) else None
        if not isinstance(source, str):
            raise FrameFit5Error(f"owned source for {path} has no snapshot to deliver")
        if not any(
                verify_current_source_message(message.get("content"), path=path, source=source)
                for message in messages if isinstance(message, Mapping)
        ):
            raise FrameFit5Error(f"owned source for {path} was not rendered into the request")


def _add_report_chronology(
        messages: list[dict[str, object]], runtime: object,
        sources: Mapping[str, str] | None,
) -> None:
    chronology = getattr(getattr(runtime, "owner", None), "_report_chronology", None)
    if chronology is None:
        return
    from kernel_request_budget import (
        ENDPOINT_PROMPT_TOKEN_BUDGET, ENDPOINT_SAFETY_HEADROOM_TOKENS, HARD_MAX_REQUEST_BYTES,
        _request_token_meter,
    )
    from kernel_request_evidence_closure import ticket_identity_for_runtime

    task_index = next(i for i, row in enumerate(messages) if row.get("role") != "system")
    task = messages[task_index].get("content")
    ticket = chronology.ticket
    if (ticket_identity_for_runtime(runtime) != ticket or not isinstance(task, str)
            or not (task == f"Task: {ticket.text}"
                    or task.startswith(f"Task: {ticket.text}\n\n"))):
        return
    capture = getattr(runtime, "_active_capture", None)
    if getattr(capture, "_capacity_retry_limits", None) is not None:
        return  # Resend capacity belongs to the existing evidence.
    surface = getattr(capture, "final_tool_surface", None) or {}
    tools = surface.get("tools", getattr(runtime, "_lean_base_tools", None))
    panel = {"role": "user", "content": chronology.panel}
    # A prior send can leave its panel in the prepared transcript. Evaluate it
    # as optional on this request so it cannot reduce the next source read.
    had_panel = False
    without_panel: list[dict[str, object]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and chronology.panel in content:
            had_panel = True
            retained_content = content.replace(chronology.panel, "")
            if not retained_content.strip() and message.get("role") == "user":
                continue
            retained_message = copy.deepcopy(dict(message))
            retained_message["content"] = retained_content
            without_panel.append(retained_message)
        else:
            without_panel.append(message)
    task_index = next(i for i, row in enumerate(without_panel) if row.get("role") != "system")
    # Reserve the complete source snapshot on top of the prepared messages.
    # Qualification can still render source windows and final host facts.
    if not isinstance(sources, Mapping):
        return
    projected = without_panel[:task_index + 2] + [panel] + without_panel[task_index + 2:]
    body = {"messages": projected, "tools": tools}
    wire_bytes = len(json.dumps(body).encode("utf-8"))
    reserve = ENDPOINT_SAFETY_HEADROOM_TOKENS + sum(
        1024 + len(json.dumps(value)) for value in sources.values())
    ceiling = min(getattr(runtime, "frame_ceiling", 0), ENDPOINT_PROMPT_TOKEN_BUDGET)
    retained = getattr(runtime, "working_set_state", None)
    if retained is not None:
        from kernel_measurement import _read_journal_blob

        ledger = getattr(runtime, "read_capture_ledger", None)
        captures = {item.capture_id: item for item in ledger.all()} if ledger is not None else {}
        for obligation in retained.active_obligations():
            item = captures.get(obligation.capture_ids[-1]) if obligation.capture_ids else None
            if item is None or reserve >= ceiling:
                return
            try:
                reserve += 1024 + len(_read_journal_blob(runtime.journal.path, item.original_page_blob_ref))
            except (OSError, ValueError):
                return
    if reserve >= ceiling or wire_bytes + reserve > HARD_MAX_REQUEST_BYTES:
        if len(without_panel) != len(messages) or had_panel:
            messages[:] = without_panel
        return
    tokens, method = _request_token_meter(runtime, capture).measure(body)
    if method not in {"tokenize", "verified_byte_bound"}:
        tokens = max(tokens, wire_bytes)
    if tokens + reserve <= ceiling:
        messages[:] = projected
    elif had_panel:
        messages[:] = without_panel


def prepare_report_chronology_read_admission(
        runtime: object, visible_messages: Sequence[Mapping[str, object]] | None,
):
    """Install a panel-free view while admission prices the next source read.

    Final assembly still fits the panel alongside delivered source and omits it
    when that source needs the room.

    Return the sanitized visible messages and a restoration record. The caller
    restores that record immediately after read dispatch; keeping this explicit
    avoids a generator frame in checkpoint state while the read is in flight.
    """
    chronology = getattr(getattr(runtime, "owner", None), "_report_chronology", None)
    if chronology is None:
        return visible_messages, None

    from kernel_cache_layout_view import FINAL_LAYOUT_NAME
    from kernel_stable_wire import is_stable_wire_projection
    from kernel_working_set_snapshot_compat import snapshot_semantic_messages

    panel = chronology.panel

    def without_panel(messages):
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
            return messages
        if not any(isinstance(message, Mapping) and isinstance(message.get("content"), str)
                   and panel in message["content"] for message in messages):
            return messages
        if (is_stable_wire_projection(messages) or
                (isinstance(messages[-1], Mapping) and messages[-1].get("name") == FINAL_LAYOUT_NAME)):
            # Decode while all physical rows still bind. Admission will render
            # and verify a fresh layout from the canonical panel-free request.
            try:
                messages = snapshot_semantic_messages(messages)
            except (ValueError, TypeError, KeyError, IndexError, RuntimeError):
                return messages  # Preserve malformed input for admission to refuse.
        result = []
        for message in messages:
            if not isinstance(message, Mapping):
                result.append(message)
                continue
            content = message.get("content")
            if isinstance(content, str) and panel in content:
                retained = content.replace(panel, "")
                if not retained.strip() and message.get("role") == "user":
                    continue
                updated = copy.deepcopy(dict(message))
                updated["content"] = retained
                result.append(updated)
            else:
                result.append(copy.deepcopy(dict(message)))
        return result

    had_body = hasattr(runtime, "_read_admission_provider_body")
    old_body = getattr(runtime, "_read_admission_provider_body", None)
    capture = getattr(runtime, "_active_capture", None)
    old_qualified = getattr(capture, "qualified_request", None)
    installed_qualified = False
    if isinstance(old_body, Mapping):
        body = copy.deepcopy(dict(old_body))
        body["messages"] = without_panel(body.get("messages", ()))
        runtime._read_admission_provider_body = body
    if old_qualified is not None:
        from types import SimpleNamespace

        body = copy.deepcopy(old_qualified.body)
        body["messages"] = without_panel(body.get("messages", ()))
        capture.qualified_request = SimpleNamespace(body=body)
        installed_qualified = True
    restore = (had_body, old_body, old_qualified, installed_qualified)
    return without_panel(visible_messages), restore


def restore_report_chronology_read_admission(runtime: object, restore: object) -> None:
    """Restore the sealed provider and qualified request after source admission."""
    if not isinstance(restore, tuple) or len(restore) != 4:
        return
    had_body, old_body, old_qualified, installed_qualified = restore
    capture = getattr(runtime, "_active_capture", None)
    if installed_qualified and capture is not None:
        capture.qualified_request = old_qualified
    if had_body:
        runtime._read_admission_provider_body = old_body
    else:
        try:
            del runtime._read_admission_provider_body
        except AttributeError:
            pass


def _project_config_provenance(message: dict[str, object], messages: list[dict[str, object]], runtime: object,
                               allocation: FrameRequestAllocation | None) -> None:
    from kernel_host_facts import CONFIG_PROVENANCE, current_config_provenance
    from kernel_read_receipts import enabled as allocator_enabled

    try:
        observation = current_config_provenance(_workspace_root(runtime))
    except (FrameFit5Error, OSError, ValueError):
        observation = None
    if allocation is None and _legacy_source_path(None, allocator_enabled(), runtime):
        # The legacy request fitter can trim required newest results before its
        # late optional-row pass. Omit the advisory before that path starts.
        observation = None
    elif allocation is not None and observation != allocation.optional_heads.get(CONFIG_PROVENANCE):
        observation = None
    payload, state = _state_payload(message)
    frame = state["framefit5"]
    if (CONFIG_PROVENANCE in frame) == (observation is not None) and frame.get(CONFIG_PROVENANCE) == observation:
        return
    if observation is None:
        frame.pop(CONFIG_PROVENANCE, None)
        message["content"] = _serialize_state_message(payload)
    else:
        from kernel_read_receipts import enabled as working_set_enabled

        # Price the observation independently of the redundant singleton site
        # encoding. The working-set fitter can still choose this body without it.
        site = frame.get("next_site")
        if working_set_enabled() and isinstance(site, Mapping) and frame.get("open_sites") == [site]:
            frame.pop("open_sites")
        frame[CONFIG_PROVENANCE] = observation
        original = message["content"]
        message["content"] = _serialize_state_message(payload)
        if len(json.dumps(messages, ensure_ascii=False, default=str).encode("utf-8")) > MAX_PRODUCT_BYTES:
            message["content"] = original



def assemble_framefit5_request(
        prepared: Sequence[Mapping[str, object]],
        source_messages: Sequence[Mapping[str, object]],
        *, live_frame: Mapping[str, object] | None = None,
        task_message: Mapping[str, object] | None = None,
        source_plan: Mapping[str, object] | None = None,
        sources: Mapping[str, str] | None = None,
        allocation_plan: dict[str, object] | None = None,
        runtime: object | None = None,
        owner_contract: object = None,
        owner_source_messages: Sequence[Mapping[str, object]] | None = None,
        owner_presentation: object = None,
        projection_audit: dict[str, object] | None = None,
        host_text_messages: Sequence[Mapping[str, object]] = (),
        frame_request_allocation: FrameRequestAllocation | None = None,
        tools: Sequence[Mapping[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Build one complete FrameFit5 provider surface for prep and every recovery path."""
    consumer_memory_on = os.environ.get(
        "STATEFRAME_EFFECT_CONSUMER_MEMORY", "off"
    ).strip().lower() in {"on", "true", "1", "yes"}
    if consumer_memory_on and runtime is not None:
        from kernel_r200_f046_remember_product_consumer import install

        install()
    from kernel_read_receipts import enabled as allocator_enabled
    allocator_on = allocator_enabled()
    unallocated = frame_request_allocation is None
    # Legacy source branches keep their pre-UNITVIS-073 meaning for parents: allocator OFF
    # and unallocated. Subframe workers (unit policy active) also run them with the allocator
    # ON, which is what delivers owned source to unallocated children (UNITVIS-073).
    legacy_path = _legacy_source_path(frame_request_allocation, allocator_on, runtime)
    prepared_for_composition: Sequence[Mapping[str, object]] = prepared
    source_sections = None
    if unallocated:
        source_sections = _task_and_latest_turn(source_messages)
        original_newest = source_sections[1]
    else:
        # Allocated assembly must consume its captured ownership, including
        # callers that intentionally supply no mutable transcript at all.
        original_newest = frame_request_allocation.source_layout["newest_user_suffix"]
    if legacy_path and isinstance(source_plan, Mapping):
        from kernel_frame_source_snapshot import retire_f4_deferred_carriers

        prepared_for_composition = retire_f4_deferred_carriers(
            prepared, source_messages, source_plan, sources,
        )
    required_deferred_paths: list[object] = []
    if (not allocator_on or legacy_path) and isinstance(source_plan, Mapping):
        deferred_paths = source_plan.get("deferred_paths", ())
        if (isinstance(deferred_paths, Sequence)
                and not isinstance(deferred_paths, (str, bytes, bytearray))
                and deferred_paths):
            required_deferred_paths = list(deferred_paths)
            if frame_request_allocation is None:
                from kernel_request_source_window import upsert_deferred_source_notice

                prepared_for_composition = [
                    copy.deepcopy(dict(message)) for message in prepared_for_composition
                ]
                from kernel_workspace_truth import enabled as workspace_truth_enabled
                if workspace_truth_enabled() and runtime is not None:
                    from kernel_read_reuse_visibility import _runtime_workspace_context
                    workspace_root, revision, journal = _runtime_workspace_context(runtime)
                    upsert_deferred_source_notice(
                        prepared_for_composition, deferred_paths,
                        workspace_root=workspace_root, revision=revision, journal=journal,
                    )
                else:
                    upsert_deferred_source_notice(prepared_for_composition, deferred_paths)

    preserved_tail_content: object = None
    preserve_tail = False
    if (has_framefit5_state(prepared_for_composition)
            and latest_complete_tool_exchange(prepared_for_composition) is not None
            and any(_is_volatile_tail_message(message)
                    for message in prepared_for_composition)):
        normalized_input = finalize_frame_only_wire_order(prepared_for_composition)
        preserved_tail_content = copy.deepcopy(normalized_input[-1].get("content"))
        if consumer_memory_on:
            stripped_tail = effect_consumer_tail(preserved_tail_content, None)
            if stripped_tail is not None:
                preserved_tail_content = stripped_tail
        preserve_tail = True

    result = compose_frame_only(
        prepared_for_composition, source_messages, live_frame=live_frame,
        task_message=task_message, host_text_messages=host_text_messages,
        frame_request_allocation=frame_request_allocation,
        structured_sources=isinstance(source_plan, Mapping),
        volatile_micrograph=getattr(runtime, "micrograph_wire", None) is not None,
        # Both readers consume the same ordered transcript during this call.
        # Legacy source preparation can consult live state, so render it eagerly.
        _source_sections=(source_sections if source_sections is not None
                          and not legacy_path and _reuse_frame_sections() else None),
    )
    projected_count = 0
    if legacy_path and isinstance(source_plan, Mapping):
        from kernel_request_source_window import project_model_source_messages

        projected_count = project_model_source_messages(
            result,
            source_plan,
            allocation_plan=allocation_plan,
            materialize_framefit5_closure_units=True,
            sources=sources,
            preserve_source_messages=original_newest,
        )
        if allocator_on:
            _require_owned_source_rendered(result, source_plan, sources)
    if runtime is not None and isinstance(owner_contract, Mapping):
        result = attach_owner_protocol(
            result,
            owner_source_messages if owner_source_messages is not None else source_messages,
            runtime,
            owner_contract,
            owner_presentation=owner_presentation,
        )
    if preserve_tail:
        volatile_indexes = [
            index for index, message in enumerate(result)
            if _is_volatile_tail_message(message)
        ]
        if len(volatile_indexes) != 1:
            raise FrameFit5Error(
                "FrameFit5 assembly could not preserve the existing volatile tail"
            )
        result[volatile_indexes[0]]["content"] = preserved_tail_content
    if legacy_path:
        from kernel_stateframe_capacity import refresh_read_ranges

        refresh_read_ranges(result, getattr(runtime, "_framefit_action_context", None))
    # Allocated layouts already pin source notices as ordered facts. Rebuilding
    # them from mutable runtime evidence here would move captured carriers.
    source_notice_requested = legacy_path and (
        bool(required_deferred_paths)
        or any(
            _is_framefit5_source_notice(message)
            and message not in original_newest
            for message in prepared_for_composition
        )
    )
    if source_notice_requested:
        state_messages = [
            message for message in result
            if str(message.get("content") or "").startswith(STATE_HEADER + "\n")
        ]
        if len(state_messages) != 1:
            raise FrameFit5Error(
                "source notice reconciliation requires one StateFrame"
            )
        _payload, frame_state = _state_payload(state_messages[0])
        framefit5_state = frame_state.get("framefit5")
        if not isinstance(framefit5_state, dict):
            raise FrameFit5Error(
                "source notice reconciliation requires mutable FRAMEFIT5 state"
            )
        from kernel_reread_result_truth import reconcile_source_truth

        reconcile_source_truth(
            result, framefit5_state,
            required_deferred_paths=required_deferred_paths,
            include_host_fact=True,
        )
    micrograph_fact = None
    wire = getattr(runtime, "micrograph_wire", None)
    if wire is not None:
        from kernel_measurement import canonical_bytes

        micrograph_fact = "micrograph: " + canonical_bytes(
            wire.projection()).decode("utf-8")
    result = finalize_frame_only_wire_order(result, micrograph_fact=micrograph_fact)
    opportunity = getattr(runtime, "_plan_observation", None)
    if opportunity is not None and opportunity.offering:
        panel = opportunity.panel()
        if (_PLAN_OBSERVATION_PREFIX + panel in str(result[-1].get("content"))
                and (opportunity.current_result(runtime, result) != opportunity.result_hash
                     or getattr(getattr(runtime, "_active_capture", None),
                                "_capacity_retry_limits", None) is not None)):
            result = plan_observation_tail(result, panel, add=False)
    if not allocator_on and frame_request_allocation is not None:
        from kernel_request_source_window import project_model_source_messages

        projected_count = project_model_source_messages(
            result,
            source_plan,
            materialize_framefit5_closure_units=True,
            sources=sources,
            frame_request_allocation=frame_request_allocation,
        )
    if migration_site_partition_enabled():
        _fit_migration_site_partition(
            result, runtime, owner_contract, sources, frame_request_allocation)
    if wire is not None:
        state_messages = [message for message in result
                          if str(message.get("content") or "").startswith(STATE_HEADER + "\n")]
        if len(state_messages) != 1 or not isinstance(state_messages[0], dict):
            raise FrameFit5Error("MicroGraph projection requires one mutable StateFrame")
        if len(json.dumps(result, ensure_ascii=False, default=str).encode("utf-8")) > MAX_PRODUCT_BYTES:
            raise FrameFit5Error("frame-only request exceeds its product byte limit")
    unit_spec = _active_unit_spec()
    if unit_spec is not None:
        state_messages = [message for message in result
                          if isinstance(message, dict)
                          and str(message.get("content") or "").startswith(STATE_HEADER + "\n")]
        if len(state_messages) != 1:
            raise FrameFit5Error("subframe state scoping requires one StateFrame")
        state_message = state_messages[0]
        payload, state = _state_payload(state_message)
        frame = state.get("framefit5")
        if not isinstance(frame, Mapping):
            raise FrameFit5Error("subframe state scoping requires typed FrameFit5 state")
        from kernel_lean_presentation import _runtime_continuation_limits
        from kernel_cache_layout_view import semantic_messages

        state["framefit5"] = scope_typed_state_for_unit(
            frame, unit_spec, root=_workspace_root(runtime),
            delivered_windows=semantic_messages(result),
            continuation_limits=_runtime_continuation_limits(runtime),
        )
        payload["state"] = state
        state_message["content"] = _serialize_state_message(payload)
    if _arithmetic_units_enabled():
        _attach_arithmetic_units(result, runtime, owner_presentation, source_plan, allocator_on)
    if _api_attribute_rows_enabled():
        _render_api_attribute_rows(
            result, runtime, owner_contract, frame_request_allocation, sources,
        )
    _fit_viable_pair(runtime, result, source_plan)
    if getattr(runtime, "_proposition_footnotes", None) is not None:
        if tools is None and isinstance(owner_contract, Mapping):
            tools = owner_contract.get("admitted_tool_schemas")
        _project_report_footnotes(result, runtime, tools, frame_request_allocation)
    if projection_audit is not None:
        projection_audit["projected_count"] = projected_count
    if unallocated:
        # Allocated reassembly already owns the exact prefix, including any
        # chronology admitted before capture. Leave its task and facts intact.
        _add_report_chronology(result, runtime, sources)
    if _report_denominators_enabled():
        _attach_report_denominators(
            result, runtime, source_plan, qualified_surface=owner_presentation is not None,
        )
    from kernel_obligation_seed import outcome_milestones_enabled
    if outcome_milestones_enabled():
        _project_outcome_milestones(
            result, runtime, owner_contract, sources, frame_request_allocation,
        )
    from kernel_host_facts import config_provenance_enabled
    if config_provenance_enabled() and runtime is not None:
        # Composition places the host frame after the system/task prefix. An
        # unallocated frame that owns the task slot has no separate task row.
        system_count = next(i for i, row in enumerate(result) if row.get("role") != "system")
        task_row = task_message if isinstance(task_message, Mapping) else (
            source_sections[0] if source_sections is not None else {})
        frame_offset = 0 if unallocated and task_row.get("_stateframe_host_state") is True else 1
        _project_config_provenance(result[system_count + frame_offset], result, runtime,
                                   frame_request_allocation)

    return result


def _api_attribute_rows(messages, runtime):
    from kernel_r200_r015_edit_depends_choice import comparison
    from kernel_frame_optional_allocation import FrameAllocationReplanNeeded
    from kernel_host_authorship import ledger_of, row_kinds, structural_class
    from kernel_stable_wire_ownership import request_frame_index

    exchange = latest_complete_tool_exchange(messages)
    if not exchange or runtime is None:
        return None
    capture = getattr(runtime, "_active_capture", None)
    ledger = ledger_of(capture) or ledger_of(runtime)
    kinds = row_kinds(ledger, messages, capture=capture)
    try:
        state_index = request_frame_index(messages, capture=capture)
    except (FrameAllocationReplanNeeded, ValueError):
        return None
    if (type(state_index) is not int or not 0 <= state_index < len(messages)
            or structural_class(messages, state_index, capture=capture) != "frame"
            or kinds[state_index] not in (None, "state")
            or any(kind == "state" and index != state_index
                   for index, kind in enumerate(kinds))):
        return None
    state = messages[state_index]
    frame = _state_payload(state)[1]["framefit5"]
    try:
        root = _workspace_root(runtime)
    except (FrameFit5Error, OSError):
        return None
    actions = getattr(getattr(runtime, "actions", None), "actions", ())
    return comparison(
        messages, exchange, frame, root, _framefit5_delivered_source_ranges,
        actions=actions, runtime=runtime,
    )


def _render_api_attribute_rows(messages, runtime, owner_contract, allocation, sources=None):
    from kernel_edit_tool_names import is_edit_tool
    from kernel_r200_r015_edit_depends_choice import fits, strip

    tail = messages[-1]
    original = tail.get("content")
    payload, greenfact = _split_host_greenfact(_split_volatile_tail_content(original))
    clean = strip(payload)
    if clean != payload:
        tail["content"] = _volatile_tail_content(clean, (), greenfact)
    if not isinstance(owner_contract, Mapping) or not any(
            is_edit_tool(name) for name in _owner_menu_names(owner_contract)):
        return
    pair = _api_attribute_rows(messages, runtime)
    if pair is None:
        return
    without_rows = tail.get("content")
    tail["content"] = _volatile_tail_content(clean, (pair[0],), greenfact)
    if not fits(messages, owner_contract.get("admitted_tool_schemas", ()),
                runtime, allocation, sources):
        tail["content"] = without_rows


def _final_api_attribute_rows_receipt(messages, runtime):
    from kernel_cache_layout_view import semantic_messages
    from kernel_r200_r015_edit_depends_choice import blocks

    if not blocks(messages[-1].get("content")):
        return None
    # Cache layouts wrap the volatile tail. Require the block in both the
    # physical provider surface and the semantic view that binds its evidence.
    physical = json.loads(json.dumps(messages))
    present = blocks(physical[-1].get("content"))
    semantic = semantic_messages(physical)
    pair = _api_attribute_rows(semantic, runtime)
    if pair is None or present != [pair[0]] or blocks(semantic[-1].get("content")) != present:
        raise FrameFit5Error("final API attribute rows lack their current declaration evidence")
    return pair[1]


def _project_outcome_milestones(messages, runtime, owner_contract, sources, allocation):
    """Add the optional planning panel only after assembling the existing evidence."""
    from kernel_obligation_seed import outcome_milestone_sources
    from kernel_work_record import (
        WorkRecordStore, brief_for_owner, is_outcome_milestone_projection, render_work_record,
    )

    tail = messages[-1]
    payload, greenfact_count = _split_host_greenfact(
        _split_volatile_tail_content(tail["content"]),
    )
    stripped = _strip_prior_tail_fact(payload, is_outcome_milestone_projection)
    if stripped != payload:
        tail["content"] = _volatile_tail_content(stripped, (), greenfact_count)
    record = getattr(runtime, "work_record", None)
    owner = getattr(runtime, "owner", None)
    if (not isinstance(record, WorkRecordStore) or owner is None
            or _active_unit_spec() is not None):
        return
    if not isinstance(owner_contract, Mapping):
        return
    tools = owner_contract.get("admitted_tool_schemas")
    if not isinstance(tools, list):
        return
    from kernel_completion_owner import callable_action_names
    callable_names = callable_action_names(owner_contract)
    if callable_names is not None and "work" not in callable_names:
        return
    if (str(getattr(runtime, "stateframe_host_closure_mode", "off")).strip().lower() == "on"
            or not _outcome_milestone_work_ops_admitted(tools)):
        return
    clauses = outcome_milestone_sources(brief_for_owner(owner))
    if not clauses:
        return
    fact = render_work_record(record, compact=True, max_chars=4096, outcome_sources=clauses)
    if not fact:
        return
    candidate_tail = _volatile_tail_content(stripped, (fact,), greenfact_count)
    candidate = [*messages[:-1], {**tail, "content": candidate_tail}]
    if _outcome_milestones_fit(candidate, tools, runtime, sources, allocation):
        tail["content"] = candidate_tail


def _outcome_milestones_fit(messages, tools, runtime, sources, allocation):
    from kernel_context import FRAME_CEILING_TOKENS, token_estimate
    from kernel_request_budget import (
        ENDPOINT_PROMPT_TOKEN_BUDGET, ENDPOINT_REQUEST_BYTES_PER_TOKEN,
        HARD_MAX_REQUEST_BYTES,
    )

    ceiling = getattr(runtime, "frame_ceiling", None)
    if type(ceiling) is not int or ceiling <= 0:
        return False
    token_limit = min(ceiling, ENDPOINT_PROMPT_TOKEN_BUDGET)
    byte_limit = HARD_MAX_REQUEST_BYTES
    if allocation is not None:
        token_limit = min(token_limit, allocation.capacity["token_ceiling"])
        byte_limit = min(byte_limit, allocation.capacity["byte_ceiling"])
    capture = getattr(runtime, "_active_capture", None)
    retry_limits = getattr(capture, "_capacity_retry_limits", None)
    if retry_limits is not None:
        token_limit = min(token_limit, retry_limits.max_prompt_tokens)
        byte_limit = min(byte_limit, retry_limits.max_request_bytes)
    measured_frame_budget = (
        ceiling != FRAME_CEILING_TOKENS or "STATEFRAME_CEILING" in os.environ
    )
    token_reserve = 0
    if capture is not None and measured_frame_budget:
        from kernel_evictfix_mode import enabled as evictfix_enabled
        if evictfix_enabled():
            from kernel_frame_allocation_capture import _TOKEN_FIT_RESERVE
            token_reserve = _TOKEN_FIT_RESERVE
    fit_token_limit = max(1, token_limit - token_reserve)

    # Before allocation, source carriers can still grow. Reserve the known
    # closure and raw read ranges so the planning panel cannot compete with
    # source delivery. Lossy read spans have no comparable raw size bound.
    reserve = len(json.dumps(list(sources.values())).encode()) if isinstance(sources, Mapping) else 0
    working_set = getattr(runtime, "working_set_state", None)
    active_obligations = None
    if working_set is not None:
        try:
            active_obligations = tuple(working_set.active_obligations())
        except Exception:
            return False
    pending_source_messages = _outcome_pending_source_messages(
        messages, sources, active_obligations,
    )
    if pending_source_messages is None:
        return False
    reserve += sum(
        len(row["content"].partition("\n")[0].encode()) + 1
        for row in pending_source_messages
    )
    if active_obligations is not None:
        for obligation in active_obligations:
            identity = obligation.identity
            if identity.byte_start is None or identity.byte_end is None:
                return False
            reserve += 6 * (identity.byte_end - identity.byte_start) + 512
    body = _outcome_milestone_token_body(messages, tools, runtime, capture)
    size = len(json.dumps(body).encode()) + reserve
    token_body = body
    if pending_source_messages:
        token_body = {**body, "messages": [*messages, *pending_source_messages]}
    if capture is None:
        measured_tokens = token_estimate(token_body)
    else:
        try:
            from kernel_frame_allocation_capture import final_request_tokens
            from kernel_request_budget import _request_token_meter

            meter = _request_token_meter(runtime, capture)
            measured_tokens, _method = final_request_tokens(token_body, meter, capture)
        except Exception:
            # This panel is advisory. If its request cannot be measured with
            # the active fit authority, omit it and preserve the fitted frame.
            return False
    return (measured_tokens <= fit_token_limit
            and size <= min(byte_limit, token_limit * ENDPOINT_REQUEST_BYTES_PER_TOKEN))


def _outcome_pending_source_messages(
        messages: Sequence[Mapping[str, object]], sources: Mapping[str, str] | None,
        active_obligations: Sequence[object] | None,
) -> list[dict[str, str]] | None:
    """Model pending source windows and their fitter summary during panel fit checks."""
    if not isinstance(sources, Mapping):
        return [] if active_obligations is None or not active_obligations else None
    if active_obligations is None:
        candidates: list[tuple[str, str, str]] = []
        for path, source in sources.items():
            if not isinstance(path, str) or not isinstance(source, str):
                return None
            if not source:
                continue
            line_count = len(source.splitlines(keepends=True))
            if not line_count:
                continue
            window = _outcome_rendered_source_window(path, source, None, 1, line_count)
            if window is None:
                return None
            candidates.append((path, source, window))
    else:
        candidates: list[tuple[str, str, str]] = []
        seen_ranges: set[tuple[str, int, int]] = set()
        seen_windows: set[tuple[str, int, int]] = set()
        read_source_chars = 0
        for obligation in active_obligations:
            identity = getattr(obligation, "identity", None)
            path = getattr(identity, "path", None)
            revision = getattr(identity, "revision", None)
            first_line = getattr(identity, "first_line", None)
            last_line = getattr(identity, "last_line", None)
            byte_start = getattr(identity, "byte_start", None)
            byte_end = getattr(identity, "byte_end", None)
            if (not isinstance(path, str) or not isinstance(revision, str)
                    or type(first_line) is not int or first_line < 1
                    or type(last_line) is not int or last_line < first_line
                    or type(byte_start) is not int
                    or type(byte_end) is not int or byte_start < 0 or byte_end < byte_start):
                return None
            source = sources.get(path)
            if not isinstance(source, str):
                return None
            key = (path, byte_start, byte_end)
            if key in seen_ranges:
                continue
            seen_ranges.add(key)
            window_key = (path, first_line, last_line)
            if window_key in seen_windows:
                continue
            seen_windows.add(window_key)
            try:
                excerpt = source.encode("utf-8")[byte_start:byte_end].decode("utf-8")
            except UnicodeDecodeError:
                return None
            window = _outcome_rendered_source_window(
                path, source, revision, first_line, last_line,
            )
            if window is None:
                return None
            candidates.append((path, excerpt, window))
            source_lines = source.splitlines(keepends=True)
            read_source_chars += len("".join(source_lines[first_line - 1:last_line]))
    pending: list[dict[str, str]] = []
    for path, source, rendered_window in candidates:
        if not isinstance(path, str) or not isinstance(source, str):
            return None
        if not source:
            continue
        # A delivered range must carry the same rendered source-window envelope
        # used by the later fitter. Seeing its raw excerpt in unrelated text is
        # not enough to prove that the window's token cost is already present.
        if _outcome_value_contains_text(messages, rendered_window):
            continue
        pending.append({
            "role": "user",
            "content": rendered_window,
        })
    if active_obligations is not None and candidates:
        read_summary = (
            f"kept {len(candidates)} recent reads; about {read_source_chars} chars of source fit"
        )
        if not _outcome_value_contains_text(messages, read_summary):
            pending.append({"role": "user", "content": read_summary})
    return pending


def _outcome_rendered_source_window(
        path: str, source: str, revision: str | None, start_line: int, end_line: int,
) -> str | None:
    """Render a pending read with the exact envelope charged by FrameFit."""
    from kernel_request_source_window import (
        WINDOW_CONTENT_MARKER, _render_ranges, _safe_framefit_path, project_source_window,
    )

    source_bytes = source.encode("utf-8")
    current_revision = "sha256:" + hashlib.sha256(source_bytes).hexdigest()
    lines = source.splitlines(keepends=True)
    if (_safe_framefit_path(path) != path
            or revision is not None and revision != current_revision
            or end_line > len(lines)
            or start_line < 1 or end_line < start_line):
        return None
    revision = current_revision
    raw_window = _render_ranges(
        lines, [{"start_line": start_line, "end_line": end_line}],
        path=path, revision=revision, total_lines=len(lines),
    )
    rendered = project_source_window(raw_window, owner="recent_editable_read")
    if not rendered:
        return None
    receipt = (f"[read page] path={path} revision={revision} "
               f"lines={start_line}-{end_line}/{len(lines)} complete=true")
    marker = "\n" + WINDOW_CONTENT_MARKER + "\n"
    if marker not in rendered:
        return None
    return rendered.replace(marker, "\n" + receipt + marker, 1)


def _outcome_value_contains_text(value: object, target: str) -> bool:
    if isinstance(value, str):
        return target in value
    if isinstance(value, Mapping):
        return any(_outcome_value_contains_text(item, target) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_outcome_value_contains_text(item, target) for item in value)
    return False


def _outcome_milestone_work_ops_admitted(tools: Sequence[object]) -> bool:
    required = {"add_step", "add_field"}
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        function = tool.get("function")
        if not isinstance(function, Mapping) or function.get("name") != "work":
            continue
        parameters = function.get("parameters")
        if not isinstance(parameters, Mapping):
            continue
        properties = parameters.get("properties")
        if not isinstance(properties, Mapping):
            continue
        operations = properties.get("ops")
        if not isinstance(operations, Mapping):
            continue
        items = operations.get("items")
        variants = items.get("oneOf") if isinstance(items, Mapping) else None
        if not isinstance(variants, Sequence) or isinstance(variants, (str, bytes, bytearray)):
            continue
        admitted: set[str] = set()
        for variant in variants:
            if not isinstance(variant, Mapping):
                continue
            variant_properties = variant.get("properties")
            operation = variant_properties.get("op") if isinstance(variant_properties, Mapping) else None
            name = operation.get("const") if isinstance(operation, Mapping) else None
            if isinstance(name, str):
                admitted.add(name)
        if required <= admitted:
            return True
    return False


def _outcome_milestone_token_body(messages, tools, runtime, capture):
    body = {"messages": messages, "tools": tools}
    route = getattr(capture, "frame_route", None)
    model = getattr(route, "model", None)
    if not isinstance(model, str) or not model:
        journal = getattr(runtime, "journal", None)
        manifest = getattr(journal, "manifest", None)
        model = manifest.get("model") if isinstance(manifest, Mapping) else None
    if isinstance(model, str) and model:
        body["model"] = model
    return body


def _project_report_footnotes(
        messages: list[dict[str, object]], runtime: object, tools: object,
        allocation: FrameRequestAllocation | None,
) -> None:
    from kernel_post_edit_refresh import (
        FOOTNOTE_PROJECTION_PREFIX,
        report_footnote_projection,
    )

    tail = messages[-1]
    old = tail["content"]
    pattern = re.compile(r"(?:^|\n\n)" + re.escape(FOOTNOTE_PROJECTION_PREFIX) + r"\[[^\n]*\](?=\n|$)")
    bare, green = _split_host_greenfact(old)
    if isinstance(bare, str):
        base = pattern.sub("", bare)
    else:
        base = []
        for part in bare:
            text = part.get("text") if isinstance(part, Mapping) else part
            if not isinstance(text, str):
                base.append(part)
                continue
            content = pattern.sub("", text)
            if content == text:
                base.append(part)
            elif content:
                base.append({**part, "text": content} if isinstance(part, Mapping) else content)

    def with_projection(fact: str | None) -> object:
        addition = "\n\n" + fact if fact else ""
        if isinstance(base, str):
            return base + addition + green
        return [*base, *([{"type": "text", "text": addition}] if addition else []),
                *([{"type": "text", "text": green}] if green else [])]

    if base != bare:
        tail["content"] = with_projection(None)
    if not isinstance(tools, (tuple, list)):
        return  # Without the tool schemas there is no complete prompt to size.
    fact = report_footnote_projection(runtime)
    if fact is None:
        return

    from kernel_frame_allocation_capture import calibrated_estimate
    from kernel_request_budget import FREE_STAGE, _lean_request_limits
    from kernel_request_diet import TEMPLATE_OVERHEAD_TOKENS

    capture = getattr(runtime, "_active_capture", None)
    stage = getattr(capture, "request_budget_stage", None) or FREE_STAGE
    body = {"messages": [*messages[:-1], {**tail, "content": with_projection(fact)}], "tools": tools}
    byte_limit, token_limit = _lean_request_limits(body, stage)
    frame_limit = getattr(runtime, "frame_ceiling", 0)
    retry_limits = getattr(capture, "_capacity_retry_limits", None)
    if retry_limits is not None:
        byte_limit = min(byte_limit, retry_limits.max_request_bytes)
        token_limit = min(token_limit, retry_limits.max_prompt_tokens)
    if allocation is not None:
        byte_limit = min(byte_limit, allocation.capacity["byte_ceiling"])
        token_limit = min(token_limit, allocation.capacity["token_ceiling"])
    # Size the complete envelope before adding an optional tail. Charge its full
    # wire growth against the existing conservative estimate and leave room for
    # provider fields and template overhead that are attached after assembly.
    wire_growth = len(json.dumps(body["messages"][-1]).encode()) - len(json.dumps(tail).encode())
    if (len(json.dumps(body).encode()) + 1024 <= min(byte_limit, MAX_PRODUCT_BYTES)
            and calibrated_estimate({"messages": messages, "tools": tools}, None)
            + wire_growth + TEMPLATE_OVERHEAD_TOKENS
            <= min(frame_limit, token_limit)):
        tail["content"] = body["messages"][-1]["content"]


def _split_marker_string(content: str) -> object | None:
    if not content.startswith(VOLATILE_TAIL_MARKER):
        raise FrameFit5Error("volatile tail message lost its marker")
    tail = content[len(VOLATILE_TAIL_MARKER):]
    green = greenfact_suffix(tail)
    if green:
        prefix = tail[:-len(green)].lstrip("\r\n")
        return prefix + green
    tail = tail.lstrip("\r\n")
    return tail or None


def _strip_report_denominators_panel(content: str) -> str:
    """Remove only a complete host-generated report panel from a volatile tail."""
    green = greenfact_suffix(content)
    without_green = content.removesuffix(green)
    prefix, marker, rest = without_green.partition(_REPORT_PANEL)
    if not marker:
        marker_text = _REPORT_PANEL.lstrip("\r\n")
        if not without_green.startswith(marker_text):
            return content
        prefix = ""
        rest = without_green[len(marker_text):]
    encoded_rows, newline, suffix = rest.partition("\n")
    if len(encoded_rows) > MAX_CONTEXT_BYTES or not encoded_rows.isascii():
        return content
    try:
        rows = json.loads(encoded_rows)
    except (TypeError, ValueError, RecursionError):
        return content
    row_fields = {
        "source", "source_revision", "cohort", "numerator", "observed_denominator",
        "eligible_population", "exclusions",
    }
    if (not isinstance(rows, list) or not rows
            or any(not isinstance(row, dict) or set(row) != row_fields for row in rows)):
        return content
    stripped = prefix + newline + suffix
    return stripped.lstrip("\r\n") + green if not prefix else stripped + green


def _split_volatile_tail_content(content: object) -> object | None:
    if isinstance(content, str):
        return _split_marker_string(content)
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        parts = copy.deepcopy(list(content))
        for index, part in enumerate(parts):
            text = part if isinstance(part, str) else (
                part.get("text") if isinstance(part, Mapping) else None
            )
            if not isinstance(text, str) or not text.startswith(VOLATILE_TAIL_MARKER):
                continue
            tail = text[len(VOLATILE_TAIL_MARKER):].lstrip("\r\n")
            if isinstance(part, str):
                if tail:
                    parts[index] = tail
                else:
                    del parts[index]
            elif tail:
                updated = copy.deepcopy(dict(part))
                updated["text"] = tail
                parts[index] = updated
            else:
                del parts[index]
            return parts or None
    raise FrameFit5Error("volatile tail content has an unsupported shape")


def _split_host_greenfact(content: object) -> tuple[object, str]:
    """Separate GREENFACT from the already identified host volatile tail.

    Returns the exact suffix text that was removed ("" when none), so the same
    variant is restored byte for byte.
    """
    if isinstance(content, str):
        green = greenfact_suffix(content)
        if green:
            return content[:-len(green)], green
        return content, ""
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        parts = copy.deepcopy(list(content))
        for index in range(len(parts) - 1, -1, -1):
            part = parts[index]
            text = part if isinstance(part, str) else (
                part.get("text") if isinstance(part, Mapping) else None
            )
            green = greenfact_suffix(text) if isinstance(text, str) else ""
            if not green:
                continue
            stripped = text[:-len(green)]
            if isinstance(part, str):
                if stripped:
                    parts[index] = stripped
                else:
                    del parts[index]
            elif stripped:
                updated = copy.deepcopy(dict(part))
                updated["text"] = stripped
                parts[index] = updated
            else:
                del parts[index]
            return parts, green
        return parts, ""
    return content, ""


def effect_consumer_tail(content: object, fact: str | None) -> str | None:
    """Replace optional consumer memory in the owned text tail, preserving other bytes."""
    from kernel_r200_f046_remember_product_consumer import PREFIX

    if not isinstance(content, str) or not content.startswith(VOLATILE_TAIL_MARKER):
        return None
    green = greenfact_suffix(content)
    text = content.removesuffix(green) if green else content
    parts = text.split("\n\n")
    retained = []
    for part in parts:
        if part.startswith(PREFIX):
            try:
                row = json.loads(part[len(PREFIX):])
            except ValueError:
                row = None
            if (isinstance(row, dict) and {"binding", "callback", "consumer"} <= row.keys()
                    and row.keys() <= {"binding", "callback", "consumer", "firing"}
                    and all(isinstance(value, str) for value in row.values())):
                continue
        retained.append(part)
    text = "\n\n".join(retained)
    return text + ("\n\n" + fact if fact else "") + green


def _volatile_tail_content(
        marker_payload: object | None, wire_facts: Sequence[str], greenfact_count: int | str,
        micrograph_fact: str | None = None,
) -> object:
    # The exact GREENFACT variant text, or a legacy 0/1 flag (1 = the default text).
    if isinstance(greenfact_count, str):
        greenfact_text = greenfact_count
    else:
        if greenfact_count not in {0, 1}:
            raise FrameFit5Error("final frame-only request contains duplicate GREENFACT tails")
        greenfact_text = GREENFACT_TEXT if greenfact_count else ""
    structured_payload = (
        marker_payload is not None
        and not isinstance(marker_payload, str)
    )
    if not structured_payload:
        chunks: list[str] = []
        if isinstance(marker_payload, str) and marker_payload:
            chunks.append(marker_payload)
        chunks.extend(wire_facts)
        if micrograph_fact is not None:
            chunks.append(micrograph_fact)
        content = VOLATILE_TAIL_MARKER
        if chunks:
            content += "\n\n" + "\n\n".join(chunks)
        if greenfact_text:
            content += greenfact_text
        return content

    has_payload = bool(marker_payload)
    has_following = has_payload or bool(wire_facts) or micrograph_fact is not None
    content_parts: list[object] = [{
        "type": "text",
        "text": VOLATILE_TAIL_MARKER + ("\n\n" if has_following else ""),
    }]
    if isinstance(marker_payload, Sequence) and not isinstance(
            marker_payload, (str, bytes, bytearray)):
        content_parts.extend(copy.deepcopy(list(marker_payload)))
    elif marker_payload is not None:
        content_parts.append(copy.deepcopy(marker_payload))
    content_parts.extend(
        {"type": "text", "text": "\n\n" + fact} for fact in wire_facts
    )
    if micrograph_fact is not None:
        content_parts.append({"type": "text", "text": "\n\n" + micrograph_fact})
    if greenfact_text:
        content_parts.append({"type": "text", "text": greenfact_text})
    return content_parts


def _attach_report_denominators(
        messages: list[dict[str, object]], runtime: object, source_plan: object,
        *, qualified_surface: bool,
) -> None:
    tail = messages[-1]
    content = tail.get("content")
    if not (_is_volatile_tail_message(tail) and isinstance(content, str)):
        return
    # The assembler can preserve an earlier host tail during requalification.
    # Remove only our single-line block before checking the current source and fit.
    prefix, marker, rest = content.partition(_REPORT_PANEL)
    if marker:
        _, newline, suffix = rest.partition("\n")
        content = prefix + newline + suffix
        tail["content"] = content
    context = getattr(runtime, "_framefit_action_context", None)
    rows = context.get("report_denominators") if isinstance(context, Mapping) else None
    capture = getattr(runtime, "_active_capture", None)
    original = getattr(capture, "_capacity_retry_original_body", None)
    surface = getattr(capture, "final_tool_surface", None)
    if (not qualified_surface or not rows
            or getattr(runtime, "current_request_id", None) != getattr(capture, "request_id", None)
            or not isinstance(original, dict) or not isinstance(surface, Mapping)
            or surface.get("request_id") != getattr(capture, "request_id", None)
            or not isinstance(surface.get("tools"), list)
            or not isinstance(source_plan, Mapping)
            or _active_unit_spec() is not None or getattr(runtime, "_unit_policy", None) is not None):
        return
    try:
        path = rows[0]["source"]
        if "sha256:" + _sha256(_report_source(_workspace_root(runtime), path)) != rows[0]["source_revision"]:
            return
        # Escape source labels as data even when they quote a host control marker.
        encoded_rows: list[str] = []
        remaining = MAX_CONTEXT_BYTES - 2
        for row in rows:
            encoded = json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
            encoded = encoded.replace("[", r"\u005b").replace("]", r"\u005d")
            encoded = encoded.replace("STATEFRAME_FRAMEFIT_KEEP_K", r"\u0053TATEFRAME_FRAMEFIT_KEEP_K")
            remaining -= len(encoded) + 1
            if remaining < 0:
                return
            encoded_rows.append(encoded)
        green = greenfact_suffix(content)
        enriched = content.removesuffix(green) + _REPORT_PANEL + "[" + ",".join(encoded_rows) + "]" + green
        body = {**original, "tools": surface["tools"],
                "messages": [*messages[:-1], {**tail, "content": enriched}]}
        if (_report_denominators_fit(body, runtime, capture, source_plan)
                and "sha256:" + _sha256(_report_source(_workspace_root(runtime), path))
                == rows[0]["source_revision"]):
            tail["content"] = enriched
    except (OSError, RuntimeError, ValueError):
        # Optional evidence cannot make the ordinary source path fail.
        return


def _report_denominator_preview_meter(live_meter: object, capture: object):
    from kernel_request_diet import RequestTokenMeter

    meter = RequestTokenMeter(
        tokenizer=live_meter._tokenizer,
        endpoint=live_meter.endpoint,
        template_overhead_tokens=live_meter.template_overhead_tokens,
        route_allow_remote=live_meter.route_allow_remote,
        disabled=live_meter._disabled,
        usage_feedback_enabled=live_meter.usage_feedback_enabled,
        auth_key=live_meter._tokenizer_auth_key,
        generation_endpoint=live_meter._generation_endpoint,
    )
    meter.provider_identity = live_meter.provider_identity
    persistent_identity = getattr(live_meter, "_persistent_provider_identity", None)
    if isinstance(persistent_identity, str):
        meter._persistent_provider_identity = persistent_identity
    meter._namespace = getattr(live_meter, "_namespace", None)
    meter._minimum_bytes_per_token = live_meter._minimum_bytes_per_token
    meter._calibration_samples = live_meter._calibration_samples
    meter._provider_usage_samples = getattr(live_meter, "_provider_usage_samples", ())
    meter._provider_usage_scope = getattr(live_meter, "_provider_usage_scope", None)
    meter._provider_measurement_model = getattr(live_meter, "_provider_measurement_model", None)
    request_id = getattr(capture, "request_id", None)
    logical_request_id = (
        getattr(capture, "_tokenize_logical_request_id", None)
        or getattr(capture, "_replacement_lineage", None)
        or request_id
    )
    if isinstance(request_id, str) and isinstance(logical_request_id, str):
        meter.bind_request(
            request_id, logical_request_id,
            deadline=getattr(capture, "_tokenize_deadline", None),
        )
    # bind_request can reset a meter for its new logical request. Restore the
    # live exact-tokenizer status so an outage uses byte calibration directly.
    meter._availability = live_meter._availability
    return meter


def _report_denominators_fit(
        body: dict[str, object], runtime: object, capture: object, source_plan: Mapping[str, object],
) -> bool:
    """Price the unabridged frame and richest permitted source assignment."""
    from dataclasses import replace
    from kernel_cache_layout_candidate import (
        FinalCacheLayoutProjectionError, compose_stable_guidance, final_layout_mode,
    )
    from kernel_context import token_estimate
    from kernel_launch_identity_cost import reasoning_profile
    from kernel_provider_dialect import RUN_CAPABILITY_CACHE, capabilities_for
    from kernel_request_budget import (
        ENDPOINT_CONTEXT_TOKENS, ENDPOINT_PROMPT_TOKEN_BUDGET,
        ENDPOINT_SAFETY_HEADROOM_TOKENS, ENDPOINT_THINKING_BUDGET_TOKENS,
        FREE_STAGE, HARD_MAX_REQUEST_BYTES, _lean_request_limits, _request_token_meter,
    )
    from kernel_request_diet import provider_bytes_per_token, request_tokenizer_credentials
    from kernel_working_set_exact import collect_byte_ceilings
    from kernel_working_set_live import (
        _source_plan_with_deferred_omissions, source_request_context, with_source_request_budget,
    )
    from kernel_working_set_prepare import Measurement, _violations
    from kernel_working_set_render import domain, preview_assignment
    from kernel_working_set_snapshot import freeze_preparation

    body = compose_stable_guidance(capture, body)
    # Include the green fact in the price even when it has yet to be rendered.
    tail = body["messages"][-1]
    if not isinstance(tail.get("content"), str):
        return False
    if not greenfact_suffix(tail["content"]):
        tail["content"] += GREENFACT_TEXT
    key, endpoint = request_tokenizer_credentials(capture)
    endpoint = endpoint or getattr(capture, "_tokenize_endpoint", None)
    if endpoint is None:
        return False
    capabilities = capabilities_for(endpoint, key or "", cache=RUN_CAPABILITY_CACHE)
    source_first, context = source_request_context(body, runtime, getattr(capabilities, "context_tokens", None))
    live_meter = _request_token_meter(runtime, capture)
    ratio = provider_bytes_per_token(live_meter, body)
    options = {"source_first": source_first, "context_tokens": context, "meter": live_meter}
    offline_bytes, prompt_limit = _lean_request_limits(body, FREE_STAGE, **options)
    ceilings = collect_byte_ceilings(capture, calibrated=offline_bytes)
    if source_first:
        exact_bytes, _ = _lean_request_limits(body, FREE_STAGE, exact_tokenizer=True, **options)
        byte_limit = ceilings.exact_cap(exact_bytes)
    else:
        byte_limit = (min(ceilings.release_cap, HARD_MAX_REQUEST_BYTES) if ratio is None
                      else ceilings.release_cap)
        prompt_limit = min(prompt_limit, ENDPOINT_PROMPT_TOKEN_BUDGET)
    limits = getattr(capture, "_capacity_retry_limits", None)
    if limits is not None:
        byte_limit = min(byte_limit, limits.max_request_bytes)
        prompt_limit = min(prompt_limit, limits.max_prompt_tokens)
    scoped = copy.copy(runtime)
    scoped._request_source_closure = _source_plan_with_deferred_omissions(copy.deepcopy(source_plan))
    snapshot = freeze_preparation(
        body, scoped, request_id=capture.request_id, byte_cap=byte_limit,
        prompt_limit=prompt_limit, frame_limit=runtime.frame_ceiling, dialect=capabilities.dialect,
        source_first=source_first,
        reasoning_mode=reasoning_profile(manifest=capture.journal.manifest).mode,
    )
    snapshot = replace(
        snapshot, context_limit=ENDPOINT_CONTEXT_TOKENS,
        output_reserve=ENDPOINT_THINKING_BUDGET_TOKENS,
        safety_reserve=ENDPOINT_SAFETY_HEADROOM_TOKENS,
    )
    if source_first:
        snapshot = with_source_request_budget(snapshot, byte_cap=byte_limit,
                                              prompt_limit=prompt_limit, context_tokens=context)
    modes = {slot.key: max(domain(snapshot, slot), key=lambda mode: mode.rank)
             for slot in snapshot.sources}
    # An optional preview is not a provider request. Keep its tokenizer errors
    # and fallback state out of the meter that qualifies the ordinary request.
    meter = _report_denominator_preview_meter(live_meter, capture)
    layouts = ("plain", "final_cache", "stable_first") if final_layout_mode() == "on" else ("plain",)
    for layout in layouts:
        try:
            preview = preview_assignment(replace(snapshot, layouts=(layout,)), modes, layout)
        except FinalCacheLayoutProjectionError:
            continue  # The allocator can only select renderable layouts.
        if len(preview.wire) > byte_limit:
            return False
        projected = json.loads(preview.wire)
        tokens, method = meter.measure(projected)
        if method == "calibrated_bytes" and len(preview.wire) > ceilings.release_cap:
            return False
        measurement = Measurement(tokens, token_estimate(projected), method)
        if method == "calibrated_bytes" and ratio is not None:
            measurement = replace(measurement, provider_usage_calibrated=True)
        if _violations(snapshot, preview, measurement):
            return False
    return True


def _remove_arithmetic_units(tail: dict[str, object]) -> bool:
    from kernel_r200_r002_repair_turn_numeric import is_advisory

    def strip(value: str) -> str:
        # Generated advice is one paragraph in the host-owned tail.
        before_green = value.removesuffix(greenfact_suffix(value))
        parts = before_green.split("\n\n")
        return ("\n\n".join(part for part in parts if not is_advisory(part))
                + value[len(before_green):])

    content = tail.get("content")
    if isinstance(content, str):
        updated = strip(content)
    elif isinstance(content, list):
        updated = []
        for part in content:
            value = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
            clean = strip(value) if isinstance(value, str) else None
            if clean == value:
                updated.append(part)
            elif clean.strip():
                updated.append({**part, "text": clean})
    else:
        return False
    if updated == content:
        return False
    tail["content"] = updated
    return True


def _attach_arithmetic_units(messages, runtime, owner_presentation, source_plan, allocator_on):
    from kernel_r200_r002_repair_turn_numeric import admit, replay_advisory

    tail = messages[-1]
    _remove_arithmetic_units(tail)
    capture = getattr(runtime, "_active_capture", None)
    if (capture is None or owner_presentation is None
            or capture.request_id != getattr(runtime, "current_request_id", None)):
        return
    exchange = latest_complete_tool_exchange(messages)
    if not exchange or len(exchange) != 2:
        return
    calls = exchange[0].get("tool_calls") or ()
    if len(calls) != 1 or calls[0].get("function", {}).get("name") != "run_tests":
        return
    receipts = getattr(runtime, "_check_output_receipts", {})
    if not isinstance(receipts, Mapping):
        return
    frame = None
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        try:
            candidate = _state_payload(message)[1].get("framefit5")
        except FrameFit5Error:
            continue
        if isinstance(candidate, Mapping):
            frame = candidate
            break
    if frame is None:
        return
    verdict = frame.get("last_verdict")
    if not isinstance(verdict, Mapping) or verdict.get("status") != "FAIL":
        return
    receipt_id = verdict.get("check_receipt_id")
    receipt = receipts.get(receipt_id)
    if not isinstance(receipt, Mapping):
        return

    def render(line):
        # Preserve the original content parts and keep GREENFACT at the end.
        payload = _split_volatile_tail_content(tail.get("content"))
        payload, greenfact = _split_host_greenfact(payload)
        return _volatile_tail_content(payload, (line,), greenfact)

    content = admit(messages, runtime, verdict, receipt, exchange[-1].get("content"),
                    source_plan, allocator_on, render,
                    replay_advisory=replay_advisory())
    if content is not None:
        tail["content"] = content
_PLAN_OBSERVATION_PREFIX = "\n\n[Architecture observation] "


def plan_observation_tail(messages: Sequence[dict], line: str, *, add: bool) -> list[dict]:
    """Edit only the canonical tail, preserving all existing text and exchange bytes."""
    result = copy.deepcopy(list(messages))
    if not result or not _is_volatile_tail_message(result[-1]):
        return result
    tail = result[-1]
    payload = _split_volatile_tail_content(tail["content"])
    payload, greenfacts = _split_host_greenfact(payload)
    if payload is not None and not isinstance(payload, str):
        return result
    block = _PLAN_OBSERVATION_PREFIX + line
    content = tail["content"]
    if not add:
        tail["content"] = content.replace(block, "")
    elif block not in content:
        position = len(content) - (len(greenfacts))
        tail["content"] = content[:position] + block + content[position:]
    return result


def plan_observation_wire_panel(body: Mapping[str, object], line: str) -> tuple[int, dict]:
    """Erase the exact host panel for an equality check, including final cache layout."""
    from kernel_cache_layout_view import semantic_messages

    result = copy.deepcopy(dict(body))
    messages = semantic_messages(result["messages"])
    content = messages[-1].get("content") if messages else None
    count = (content.count(_PLAN_OBSERVATION_PREFIX + line)
             if messages and _is_volatile_tail_message(messages[-1])
             and isinstance(content, str) else 0)
    result["messages"] = plan_observation_tail(messages, line, add=False)
    return count, result


def _fit_migration_site_partition(messages, runtime, owner_contract, sources, allocation):
    from kernel_coordinated_change_ledger import migration_partition
    from kernel_context import token_estimate
    from kernel_frame_allocation_capture import calibrated_estimate
    from kernel_request_budget import ENDPOINT_PROMPT_TOKEN_BUDGET, HARD_MAX_REQUEST_BYTES
    from kernel_r200_r048_grounded_migration_edit import parse_fact

    # Normalize a carried tail even if the source changed since its last fit.
    tail = messages[-1]
    payload = _split_volatile_tail_content(tail["content"])
    payload, greenfact = _split_host_greenfact(payload)
    if isinstance(payload, str):
        clean = "\n\n".join(part for part in payload.split("\n\n") if parse_fact(part) is None)
        if clean != payload:
            payload = clean
            tail["content"] = _volatile_tail_content(payload, (), greenfact)
    elif isinstance(payload, list):
        clean = []
        for part in payload:
            text = part if isinstance(part, str) else (
                part.get("text") if isinstance(part, Mapping) else None)
            if not isinstance(text, str):
                clean.append(part)
                continue
            kept = "\n\n".join(segment for segment in text.split("\n\n")
                                 if parse_fact(segment) is None)
            if kept == text:
                clean.append(part)
            elif kept.strip("\n"):
                clean.append(kept if isinstance(part, str) else {**part, "text": kept})
        if clean != payload:
            payload = clean or None
            tail["content"] = _volatile_tail_content(payload, (), greenfact)
    if runtime is None or not isinstance(owner_contract, Mapping):
        return
    partition = migration_partition(runtime)
    fact = partition.render() if partition is not None else None
    if fact is None:
        return

    # Price the addition with intact messages/tools and reserve the entire
    # source selection before fitter-controlled windows can yield to it.
    proposed = _volatile_tail_content(payload, (fact,), greenfact)
    body = {"messages": [*messages[:-1], {**tail, "content": proposed}],
            "tools": owner_contract.get("admitted_tool_schemas", ())}
    reserve = [{"role": "user", "content": source} for source in (sources or {}).values()]
    state = getattr(runtime, "working_set_state", None)
    ledger = getattr(runtime, "read_capture_ledger", None)
    if state is not None and ledger is not None:
        from kernel_measurement import _read_journal_blob

        captures = {item.capture_id: item for item in ledger.all()}
        try:
            for obligation in state.active_obligations():
                page = json.loads(_read_journal_blob(
                    runtime.journal.path, captures[obligation.capture_ids[-1]].original_page_blob_ref))
                reserve.append({"role": "user", "content": page})
        except (IndexError, KeyError, OSError, ValueError):
            return
    occupied = {"messages": [*body["messages"], *reserve], "tools": body["tools"]}
    byte_limit = min(HARD_MAX_REQUEST_BYTES, MAX_PRODUCT_BYTES)
    token_limit = min(runtime.frame_ceiling, ENDPOINT_PROMPT_TOKEN_BUDGET)
    if allocation is not None:
        byte_limit = min(byte_limit, allocation.capacity["byte_ceiling"])
        token_limit = min(token_limit, allocation.capacity["token_ceiling"])
    capture = getattr(runtime, "_active_capture", None)
    retry = getattr(capture, "_capacity_retry_limits", None)
    if retry is not None:
        byte_limit = min(byte_limit, retry.max_request_bytes)
        token_limit = min(token_limit, retry.max_prompt_tokens)
    meter = getattr(capture, "_request_token_meter", None) or getattr(runtime, "_request_token_meter", None)
    if (len(json.dumps(occupied).encode()) <= byte_limit
            and max(token_estimate(occupied), calibrated_estimate(occupied, meter)) <= token_limit):
        tail["content"] = proposed


def record_migration_delivery(capture, runtime):
    """Observe the final fitted wire rather than an intermediate projection."""
    from kernel_cache_layout_view import semantic_messages
    from kernel_coordinated_change_ledger import LEDGER_EVENT, migration_partition
    from kernel_r200_r048_grounded_migration_edit import DELIVERY_ACTION, parse_fact

    messages = (getattr(capture, "_evictfix_final_wire_messages", None)
                or getattr(runtime, "_last_wire_messages_for_reads", ()))
    tail = next((row for row in reversed(semantic_messages(messages))
                 if _is_volatile_tail_message(row)), None)
    if tail is None:
        return
    content = tail.get("content")
    parts = [content] if isinstance(content, str) else content
    texts = [part if isinstance(part, str) else part.get("text")
             for part in parts or () if isinstance(part, (str, Mapping))]
    facts = [fact for text in texts if isinstance(text, str) for line in text.splitlines()
             if (fact := parse_fact(line)) is not None]
    expected = migration_partition(runtime) if not facts else None
    omitted = parse_fact(expected.render()) if expected is not None else None
    if not facts and omitted is None:
        return
    capture.journal.emit(LEDGER_EVENT, action=DELIVERY_ACTION,
                         request_id=capture.request_id, step=capture.step,
                         partition=facts[0]["partition"] if len(facts) == 1 else
                         omitted["partition"] if omitted is not None else None,
                         delivered_instances=len(facts),
                         sites=[{key: site["caller"][key]
                                 for key in ("path", "revision", "line", "column", "end_line")}
                                | {"classification": site["classification"]}
                                for fact in facts for site in fact["sites"]],
                         dispatch=False)


def _is_micrograph_projection(line: str) -> bool:
    prefix = "micrograph: "
    if not line.startswith(prefix):
        return False
    try:
        prior = json.loads(line[len(prefix):])
    except (TypeError, ValueError):
        return False
    return isinstance(prior, dict) and prior.get("schema") == "stateframe-micrograph-wire/1"


def _strip_projection_lines(text: str) -> str:
    """Drop every whole line that is an assembler micrograph projection; other bytes are untouched."""
    lines = text.split("\n")
    kept = [line for line in lines if not _is_micrograph_projection(line)]
    if len(kept) == len(lines):
        return text
    joined = "\n".join(kept)
    while "\n\n\n" in joined:
        joined = joined.replace("\n\n\n", "\n\n")
    return joined.rstrip("\n") if not text.endswith("\n") else joined


def _strip_prior_micrograph_fact(payload: object) -> object:
    """Remove every prior assembler projection, even after host facts were appended."""
    def strip_projection(text: str) -> str:
        segments = text.split("\n\n")
        retained = [segment for segment in segments if not _is_micrograph_projection(segment)]
        joined = text if len(retained) == len(segments) else "\n\n".join(retained)
        return _strip_projection_lines(joined)

    return _map_tail_text(payload, strip_projection)


def _strip_prior_tail_fact(payload: object, matches: Callable[[str], bool]) -> object:
    def strip_fact(text: str) -> str:
        # The generated fact is one JSON line, with a leading blank separator
        # when it follows another fact in the same text part.
        kept: list[str] = []
        skip_separator = False
        for line in text.split("\n"):
            if skip_separator:
                skip_separator = False
                if not line:
                    continue
            if not matches(line):
                kept.append(line)
                continue
            if kept and kept[-1] == "":
                kept.pop()
            elif not kept:
                skip_separator = True
        return "\n".join(kept)

    return _map_tail_text(payload, strip_fact)


def _map_tail_text(payload: object, transform: Callable[[str], str]) -> object:
    if isinstance(payload, str):
        return transform(payload) or None
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        parts: list[object] = []
        for part in payload:
            if isinstance(part, str):
                stripped = transform(part)
                if stripped or stripped == part:
                    parts.append(stripped)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                stripped = transform(part["text"])
                if stripped or stripped == part["text"]:
                    updated = copy.deepcopy(dict(part))
                    updated["text"] = stripped
                    parts.append(updated)
            else:
                parts.append(copy.deepcopy(part))
        return parts or None
    return payload


def finalize_frame_only_wire_order(
        messages: Sequence[Mapping[str, object]], *,
        micrograph_fact: str | None = None,
) -> list[dict[str, object]]:
    """Place the newest exchange before one final volatile user tail."""
    result = [copy.deepcopy(dict(message)) for message in messages]
    latest_exchange = latest_complete_tool_exchange(result)
    if latest_exchange is None:
        raise FrameFit5Error("final frame-only request has an incomplete tool exchange")
    action_messages = [message for message in result
                       if message.get("role") in {"assistant", "tool"}]
    if action_messages != list(latest_exchange):
        raise FrameFit5Error(
            "final frame-only request contains messages outside the newest tool exchange"
        )
    exchange_start = (
        next(index for index, message in enumerate(result) if message is latest_exchange[0])
        if latest_exchange else len(result)
    )
    exchange_end = exchange_start + len(latest_exchange)
    trailing_facts = result[exchange_end:]
    if any(message.get("role") != "user" for message in trailing_facts):
        raise FrameFit5Error(
            "final frame-only request has unsupported messages after the tool exchange"
        )

    marker_indexes = [
        index for index, message in enumerate(result)
        if _is_volatile_tail_message(message)
    ]
    if len(marker_indexes) != 1:
        raise FrameFit5Error(
            f"final frame-only request requires one volatile tail, found {len(marker_indexes)}"
        )
    marker_index = marker_indexes[0]
    marker_message = copy.deepcopy(result[marker_index])
    marker_payload = _split_volatile_tail_content(marker_message.get("content"))
    if isinstance(marker_payload, str):
        # A prior report projection is optional input to the next request. Drop
        # it before the allocator prices the next source assignment.
        marker_payload = _strip_report_denominators_panel(marker_payload)
    marker_payload, greenfact_count = _split_host_greenfact(marker_payload)
    if micrograph_fact is not None:
        marker_payload = _strip_prior_micrograph_fact(marker_payload)

    wire_facts: list[str] = []
    ordinary_messages: list[dict[str, object]] = []
    for index, message in enumerate(result):
        if exchange_start <= index < exchange_end or index == marker_index:
            continue
        wire_fact = _regenerated_wire_fact(message)
        if wire_fact is not None:
            fact_green = greenfact_suffix(wire_fact)
            content = wire_fact[:-len(fact_green)] if fact_green else wire_fact
            if fact_green:
                if greenfact_count:
                    raise FrameFit5Error("final frame-only request contains duplicate GREENFACT tails")
                greenfact_count = fact_green
            # Wire facts can carry an earlier projection on a separate line.
            wire_facts.append(_strip_projection_lines(content) if micrograph_fact is not None
                              else content)
            continue
        ordinary_messages.append(message)

    volatile_tail = copy.deepcopy(marker_message)
    volatile_tail["content"] = _volatile_tail_content(
        marker_payload, wire_facts, greenfact_count, micrograph_fact,
    )
    return [*ordinary_messages, *latest_exchange, volatile_tail]


def _owner_menu_names(owner_contract: Mapping[str, object]) -> tuple[str, ...]:
    advertised = owner_contract.get("advertised_actions")
    action_names = tuple(
        value for value in advertised
        if isinstance(value, str) and value
    ) if isinstance(advertised, Sequence) and not isinstance(
        advertised, (str, bytes, bytearray)
    ) else ()
    schemas = owner_contract.get("admitted_tool_schemas")
    schema_names: list[str] = []
    if isinstance(schemas, Sequence) and not isinstance(schemas, (str, bytes, bytearray)):
        for schema in schemas:
            if not isinstance(schema, Mapping):
                continue
            function = schema.get("function")
            name = function.get("name") if isinstance(function, Mapping) else None
            if isinstance(name, str) and name:
                schema_names.append(name)
    if action_names and schema_names and action_names != tuple(schema_names):
        raise FrameFit5Error("owner action menu differs from admitted tool schemas")
    names = action_names or tuple(schema_names)
    # Stable tool head: the wire lists the run's tools, but the frame names only this turn's callable menu.
    callable_actions = owner_contract.get("callable_actions")
    if isinstance(callable_actions, Sequence) and not isinstance(callable_actions, (str, bytes, bytearray)):
        callable_names = tuple(value for value in callable_actions if isinstance(value, str) and value)
        if not callable_names or not set(callable_names).issubset(names):
            raise FrameFit5Error("callable action menu is not a subset of the admitted tool schemas")
        names = callable_names
    if len(names) != len(set(names)):
        raise FrameFit5Error("owner action menu contains duplicate tool names")
    return names


def _replace_stale_host_menu(content: str, current_menu: str) -> str:
    lowered = content.casefold()
    if "host_blocker" not in lowered and "no model action is currently admissible" not in lowered:
        return content
    route_start = content.rfind("Typed completion route:")
    if route_start >= 0 and "host_blocker" in content[route_start:].casefold():
        route_end = content.find("\n", route_start)
        route_end = len(content) if route_end < 0 else route_end
        return content[:route_start] + current_menu + content[route_end:]
    completion_owner_start = content.rfind("[COMPLETION OWNER]")
    if completion_owner_start >= 0:
        return content[:completion_owner_start] + current_menu
    choice_start = content.rfind("[TERMINAL CHOICE]")
    if choice_start >= 0 and "no model action is currently admissible" in lowered:
        return content[:choice_start] + current_menu
    raise FrameFit5Error("stale host blocker cannot be reconciled with the admitted menu")


def attach_owner_protocol(
        messages: Sequence[Mapping[str, object]],
        source_messages: Sequence[Mapping[str, object]],
        runtime: object,
        owner_contract: object,
        *, owner_presentation: object = None,
) -> list[dict[str, object]]:
    """Move required owner protocol text inside the typed StateFrame."""
    result = [copy.deepcopy(dict(message)) for message in messages]
    if not isinstance(owner_contract, Mapping):
        return result
    state_messages = [
        message for message in result
        if str(message.get("content") or "").startswith(STATE_HEADER + "\n")
    ]
    if len(state_messages) != 1:
        raise FrameFit5Error(
            "owner protocol requires one frame-only StateFrame; "
            f"found {len(state_messages)}"
        )
    payload, state = _state_payload(state_messages[0])
    framefit5 = state.get("framefit5")
    if not isinstance(framefit5, dict):
        raise FrameFit5Error("owner protocol requires mutable frame-only state")
    protocol: dict[str, object] = {"schema": "stateframe-framefit5-owner/1"}
    menu_names = _owner_menu_names(owner_contract)
    if menu_names:
        route = str(owner_contract.get("route") or "ACTION")
        protocol["route"] = route
        protocol["admitted_actions"] = list(menu_names)
        protocol["menu_source"] = "request_action_contract"
        current_menu = (
            f"[Current admitted host menu: route={route}; "
            f"available actions: {', '.join(menu_names)}.]"
        )
        prior_context = framefit5.get("prior_user_context")
        if isinstance(prior_context, list):
            for row in prior_context:
                if not isinstance(row, dict):
                    continue
                content = row.get("content")
                if not isinstance(content, str):
                    continue
                reconciled = _replace_stale_host_menu(content, current_menu)
                if reconciled == content:
                    continue
                row["content"] = reconciled
                row["header"] = reconciled.splitlines()[0][:240]
                row["content_sha256"] = _sha256(reconciled.encode("utf-8"))
        for message in result:
            content = message.get("content")
            if not isinstance(content, str):
                continue
            if (message.get("role") in {"system", "developer"}
                    or content.lstrip().startswith((
                        "[TERMINAL CHOICE]", "[COMPLETION OWNER]",
                    ))):
                message["content"] = _replace_stale_host_menu(content, current_menu)
    terminal_line = owner_contract.get("terminal_line")
    if isinstance(terminal_line, str) and terminal_line.strip():
        protocol["terminal_line"] = terminal_line.strip()
    from kernel_completion_owner import (
        _contract_evidence_pin_value,
        _wire_continuation_limits,
    )
    if owner_presentation is not None:
        from kernel_request_seal import OwnerPresentation
        if not isinstance(owner_presentation, OwnerPresentation):
            raise FrameFit5Error("invalid explicit owner presentation")
        owner_presentation.validate(owner_contract)
    evidence_pin = (owner_presentation.evidence_pin if owner_presentation is not None
                    else _contract_evidence_pin_value(runtime))
    if isinstance(evidence_pin, str) and evidence_pin:
        protocol["evidence_pin"] = evidence_pin
    expected_budget_digest = owner_contract.get("budget_wire_digest")
    continuation_limits = (owner_presentation.continuation_limits if owner_presentation is not None
                           else _wire_continuation_limits(
                               source_messages,
                               expected_digest=(expected_budget_digest
                                                if isinstance(expected_budget_digest, str)
                                                else None)))
    if not continuation_limits:
        # A schema-only protocol can inherit this typed host block from an
        # earlier frame. Use its recorded host span, never a message-text marker.
        from kernel_host_authorship import find_block, ledger_of

        ledger = ledger_of(runtime)
        for source in (source_messages, result):
            for message in source:
                content = message.get("content") if isinstance(message, Mapping) else None
                if not isinstance(content, str):
                    continue
                block = next((row for row in find_block(
                    ledger, message, "continuation_limits") if row[2]), None)
                if block is not None:
                    continuation_limits = content[block[0]:block[1]].strip()
                    break
            if continuation_limits:
                break
        if not continuation_limits and isinstance(expected_budget_digest, str):
            # Row tracking is optional. When it is off, recover only the exact
            # serialized value already pinned by the frozen owner contract.
            for source in (source_messages, result):
                continuation_limits = _wire_continuation_limits(
                    source, expected_digest=expected_budget_digest)
                if continuation_limits:
                    break
        if (not continuation_limits
                and isinstance(framefit5.get("subframe_scope"), Mapping)):
            from kernel_lean_presentation import _runtime_continuation_limits

            continuation_limits = _runtime_continuation_limits(runtime)
    if isinstance(continuation_limits, str) and continuation_limits:
        protocol["continuation_limits"] = continuation_limits
    framefit5["owner_protocol"] = protocol
    unit_spec = _active_unit_spec()
    if unit_spec is not None:
        context = getattr(runtime, "_framefit_action_context", None)
        context_frame = context.get("framefit5") if isinstance(context, Mapping) else None
        if not isinstance(context_frame, dict):
            raise FrameFit5Error("subframe owner protocol has no host frame authority")
        # Allocation validates a fresh projection of this host frame. Preserve
        # the protocol built from the current owner contract as its authority.
        context_frame["owner_protocol"] = copy.deepcopy(protocol)
    state["framefit5"] = framefit5
    payload["state"] = state
    state_messages[0]["content"] = _serialize_state_message(payload)
    if len(json.dumps(result, ensure_ascii=False, default=str).encode("utf-8")) > MAX_PRODUCT_BYTES:
        raise FrameFit5Error("owner protocol exceeds the frame-only request byte limit")
    return result


def sealed_scoped_owner_protocol(candidate_runtime: object) -> dict[str, object] | None:
    """The subframe owner protocol a detached candidate's final assembly bound.

    Final qualification re-renders the frame from the sealed (possibly rebound)
    owner contract on a detached runtime. Only that copy of the host frame learns
    the sealed protocol; the caller publishes it with the qualified record.
    """
    if _active_unit_spec() is None:
        return None
    context = getattr(candidate_runtime, "_framefit_action_context", None)
    context_frame = context.get("framefit5") if isinstance(context, Mapping) else None
    protocol = context_frame.get("owner_protocol") if isinstance(context_frame, Mapping) else None
    return copy.deepcopy(dict(protocol)) if isinstance(protocol, Mapping) else None


def publish_scoped_owner_protocol(runtime: object, protocol: Mapping[str, object] | None) -> None:
    """Bind the live host frame to the owner protocol its sealed request carries.

    Without this, the live host frame keeps the protocol of the last prepare-time
    attach (for example a callable menu in surface order), while the sealed wire
    frame carries the final rebound contract, and every later allocation
    validation of that sealed request reports an owner_protocol mismatch.
    """
    if protocol is None:
        return
    context = getattr(runtime, "_framefit_action_context", None)
    context_frame = context.get("framefit5") if isinstance(context, Mapping) else None
    if not isinstance(context_frame, dict):
        raise FrameFit5Error("subframe owner protocol has no host frame authority")
    context_frame["owner_protocol"] = copy.deepcopy(dict(protocol))




def _verify_next_site_bytes(site: Mapping[str, object], workspace_root: str | Path) -> bytes:
    raw_path = site.get("path")
    path = _safe_relative_path(raw_path)
    line = site.get("line")
    line_range = site.get("lines")
    current_bytes = site.get("current_bytes")
    source_ref = site.get("source_ref")
    revision = site.get("revision")
    # Delivery truth clears current_bytes (value None) on a site this request did
    # not show. That is a location pointer the model re-reads, not a dropped field.
    not_shown = (site.get("read_this_request") is False and "current_bytes" in site
                 and current_bytes is None and not isinstance(source_ref, Mapping))
    missing_fields = []
    if not isinstance(line_range, Mapping):
        missing_fields.append("lines")
    if (not not_shown and not isinstance(current_bytes, str)
            and not isinstance(source_ref, Mapping)):
        missing_fields.append("current_bytes")
    if not isinstance(revision, str):
        missing_fields.append("revision")
    if type(line) is not int:
        missing_fields.append("line")
    if missing_fields:
        raise FrameFit5Error(
            "typed next-site receipt is incomplete: " + ", ".join(missing_fields)
        )
    from kernel_stateframe_action_ledger import _read_open_site_file_bytes

    try:
        raw = _read_open_site_file_bytes(workspace_root, path)
    except (OSError, RuntimeError) as error:
        raise _CandidateSourceChanged(
            "candidate source became unavailable before dispatch"
        ) from error
    actual_revision = "sha256:" + _sha256(raw)
    if actual_revision != revision:
        raise _CandidateSourceChanged("typed next-site revision changed before dispatch")
    raw_lines = raw.splitlines(keepends=True)
    start, end = line_range.get("start"), line_range.get("end")
    if (type(start) is not int or type(end) is not int
            or start < 1 or end < start or end > len(raw_lines)):
        raise FrameFit5Error("typed next-site range is invalid")
    excerpt = b"".join(raw_lines[start - 1:end])
    if isinstance(source_ref, Mapping):
        expected_ref = {
            "path": path, "lines": {"start": start, "end": end},
            "content_sha256": site.get("content_sha256"),
        }
        if current_bytes is not None or dict(source_ref) != expected_ref:
            raise FrameFit5Error("typed next-site source reference is invalid")
    elif not not_shown and excerpt.decode("utf-8") != current_bytes:
        raise _CandidateSourceChanged("typed next-site bytes changed before dispatch")
    if line is not None:
        if line < start or line > end:
            raise FrameFit5Error("typed next-site line is outside its source window")
        expected_line = raw_lines[line - 1].decode("utf-8").rstrip("\r\n")
        if expected_line != site.get("current_line"):
            raise _CandidateSourceChanged("typed next-site line changed before dispatch")
    if site.get("content_sha256") != _sha256(excerpt):
        raise FrameFit5Error("typed next-site excerpt digest is invalid")
    return raw


def _inline_unmatched_site_references(
        messages: list[dict[str, object]], workspace_root: str | Path,
) -> bool:
    """Inline verified child source ranges whose final wire window was fitted away."""
    state_messages = [message for message in messages
                      if str(message.get("content") or "").startswith(STATE_HEADER + "\n")]
    if len(state_messages) != 1:
        return False
    state_message = state_messages[0]
    payload, state = _state_payload(state_message)
    frame = state["framefit5"]
    if not isinstance(frame.get("subframe_scope"), Mapping):
        return False
    open_sites = frame.get("open_sites")
    if not isinstance(open_sites, list):
        return False

    def inline_if_unmatched(site: object) -> object:
        if not isinstance(site, Mapping) or not isinstance(site.get("source_ref"), Mapping):
            return copy.deepcopy(site)
        raw = _verify_next_site_bytes(site, workspace_root)
        bounds = site["lines"]
        start, end = bounds["start"], bounds["end"]
        excerpt = b"".join(raw.splitlines(keepends=True)[start - 1:end]).decode("utf-8")
        inline = {**site, "current_bytes": excerpt}
        inline.pop("source_ref", None)
        if site_ref_or_inline(inline, messages) == dict(site):
            return copy.deepcopy(dict(site))
        return inline

    repaired_sites = [inline_if_unmatched(site) for site in open_sites]
    next_site = frame.get("next_site")
    if (isinstance(next_site, Mapping) and open_sites
            and isinstance(open_sites[0], Mapping)
            and dict(next_site) == dict(open_sites[0])):
        repaired_next = repaired_sites[0]
    else:
        repaired_next = inline_if_unmatched(next_site)
    changed = repaired_sites != open_sites or repaired_next != next_site
    if not changed:
        return False
    frame["open_sites"] = repaired_sites
    frame["next_site"] = repaired_next
    state["framefit5"] = frame
    payload["state"] = state
    state_message["content"] = _serialize_state_message(payload)
    return True


def _framefit5_deferred_paths(
        messages: Sequence[Mapping[str, object]],
) -> tuple[list[str], list[int]]:
    from kernel_request_diet import (
        _DROPPED_SOURCE_RANGES_HEADER,
        _parse_dropped_source_notice,
    )
    from kernel_request_source_window import (
        DEFERRED_SOURCE_NOTICE_HEADER,
        deferred_source_notice_paths,
    )

    paths: list[str] = []
    indexes: list[int] = []
    for index, message in enumerate(messages):
        if not _is_framefit5_source_notice(message):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if content.startswith(DEFERRED_SOURCE_NOTICE_HEADER):
            notices = deferred_source_notice_paths([dict(message)])
            paths.extend(path for notice in notices for path in notice)
        elif content.startswith(_DROPPED_SOURCE_RANGES_HEADER):
            paths.extend(
                str(row["path"])
                for row in _parse_dropped_source_notice(content)
                if isinstance(row.get("path"), str)
            )
        indexes.append(index)
    normalized: list[str] = []
    for path in paths:
        safe_path = _safe_relative_path(path)
        if safe_path not in normalized:
            normalized.append(safe_path)
    return normalized, indexes


def _framefit5_delivered_source_ranges(
        messages: Sequence[Mapping[str, object]],
) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Count source ranges only when source page bytes are present in message text."""
    from kernel_request_diet import (
        _LEGACY_SOURCE_PATTERN,
        _SOURCE_PATTERN,
        _source_delivery_ranges,
        source_window_path,
    )

    delivered: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        page_header = content.lstrip()
        is_source_page = (
            _SOURCE_PATTERN.match(page_header) is not None
            or _LEGACY_SOURCE_PATTERN.match(page_header) is not None
            or page_header.casefold().startswith("[read ")
            or source_window_path(content) is not None
        )
        if not is_source_page:
            continue

        # The evidence envelope can describe source coverage without carrying
        # any source bytes. The host fact is about delivered pages, so derive it
        # from the visible message body alone.
        visible_message = dict(message)
        visible_message.pop("_framebuild_evidence_envelope", None)
        for identity, spans in _source_delivery_ranges([visible_message]).items():
            delivered.setdefault(identity, []).extend(spans)
    return delivered


def _request_carries_whole_source(
        messages: Sequence[Mapping[str, object]], path: str,
        ranges: Mapping[tuple[str, str], Sequence[tuple[int, int]]],
) -> bool:
    """True when the request carries lines 1..N of ``path`` at the map's revision (FU-070-ALLOC).

    The last ``[Current source map]`` entry is authoritative: it names the revision and
    claims 1..N. Delivered ranges must match that revision exactly and cover 1..N with no
    gap. Revision-less blocks never count: without bytes their freshness is unprovable, so
    the notice stays and errs toward listing. The check is byte-free because the advisory
    deferral notice only needs to be true; the edit gate byte-verifies every carried page.
    """
    from kernel_source_view import parse_source_map

    entry = None
    for message in messages:
        parsed = parse_source_map(message.get("content"))
        if parsed is not None and path in parsed:
            entry = parsed[path]
    if entry is None:
        return False
    revision, claimed = entry
    if len(claimed) != 1 or claimed[0][0] != 1:
        return False
    total = claimed[0][1]
    covered: list[tuple[int, int]] = []
    for (carried_path, carried_revision), spans in ranges.items():
        if carried_path == path and carried_revision == revision:
            covered.extend(spans)
    cursor = 1  # next line not yet covered
    for start, end in sorted(covered):
        if start > cursor:
            break
        cursor = max(cursor, end + 1)
    return cursor > total


def _reconcile_framefit5_source_notices(
        messages: list[dict[str, object]], framefit5: Mapping[str, object],
        *, required_deferred_paths: Sequence[object] = (),
) -> None:
    deferred_paths, notice_indexes = _framefit5_deferred_paths(messages)
    required_paths = {_safe_relative_path(path) for path in required_deferred_paths}
    for raw_path in required_deferred_paths:
        path = _safe_relative_path(raw_path)
        if path not in deferred_paths:
            deferred_paths.append(path)
    last_verdict = framefit5.get("last_verdict")
    if isinstance(last_verdict, Mapping):
        verdict_status = str(last_verdict.get("status") or "").upper()
        verdict_line = str(last_verdict.get("line") or "")
        if verdict_status in {"PASS", "FAIL"} and verdict_line.startswith(
                f"LAST {verdict_status} at rev "):
            for index, message in enumerate(messages):
                content = message.get("content")
                if (isinstance(content, str)
                        and _is_legacy_generated_vacuity_certificate(message)
                        and verdict_line not in content):
                    notice_indexes.append(index)
    notice_indexes = sorted(set(notice_indexes))
    ranges = _framefit5_delivered_source_ranges(messages)
    attached_paths = {path for path, _revision in ranges}
    range_lines = [
        f"{path} lines {start}-{end} revision {revision or 'unavailable'}"
        for (path, revision), spans in sorted(ranges.items())
        for start, end in spans
    ]

    raw_sites = framefit5.get("open_sites")
    if not isinstance(raw_sites, list):
        next_site = framefit5.get("next_site")
        raw_sites = [next_site] if isinstance(next_site, Mapping) else []
    open_sites = [site for site in raw_sites if isinstance(site, Mapping)]
    next_site = framefit5.get("next_site")
    if isinstance(next_site, Mapping) and next_site not in open_sites:
        open_sites = [next_site, *open_sites]
    site_lines: list[str] = []
    for site in open_sites:
        # Compacted location inventories retain identities but not source bytes.
        if not isinstance(site.get("current_bytes"), str) or not site.get("current_bytes"):
            continue
        path = _safe_relative_path(site.get("path"))
        line = site.get("line")
        lines = site.get("lines")
        start = lines.get("start") if isinstance(lines, Mapping) else None
        end = lines.get("end") if isinstance(lines, Mapping) else None
        revision = str(site.get("revision") or "unavailable")
        site_lines.append(
            f"{path}:{line} lines {start}-{end} revision {revision}"
        )

    raw_facts = framefit5.get("read_facts")
    read_facts = raw_facts if isinstance(raw_facts, list) else []
    from kernel_reread_result_truth import read_is_owed

    current_read_paths: set[str] = set()
    read_lines: list[str] = []
    for fact in read_facts:
        if not isinstance(fact, Mapping):
            continue
        path = _safe_relative_path(fact.get("path"))
        read_revision = fact.get("read_revision")
        current_revision = fact.get("current_revision")
        receipts = fact.get("receipts")
        receipt_ids = [
            str(receipt.get("receipt_id"))
            for receipt in receipts
            if isinstance(receipt, Mapping) and receipt.get("receipt_id")
        ] if isinstance(receipts, list) else []
        receipt_text = ", ".join(receipt_ids) if receipt_ids else "receipt id unavailable"
        owed = read_is_owed(fact)
        if not owed:
            read_lines.append(
                f"{path} was read at rev {read_revision or 'unavailable'}; "
                f"current rev {current_revision or 'unavailable'}; file edited since read, "
                f"so old read-body delivery is no longer owed; journal receipts {receipt_text}"
            )
        elif (fact.get("status") == "UNCHANGED"
                and fact.get("unchanged_since_read") is True
                and isinstance(read_revision, str)
                and read_revision == current_revision
                and receipt_ids):
            if fact.get("body_delivery") in {"present", "bookmarked"}:
                current_read_paths.add(path)
            read_lines.append(
                f"{path} already read at rev {read_revision}, unchanged since; "
                f"current rev {current_revision}; journal receipts {receipt_text}"
            )
        elif isinstance(read_revision, str) and isinstance(current_revision, str):
            read_lines.append(
                f"{path} read at rev {read_revision}; current rev {current_revision}; "
                f"changed since read; journal receipts {receipt_text}"
            )
        elif isinstance(read_revision, str):
            read_lines.append(
                f"{path} read at rev {read_revision}; current source revision is "
                f"unavailable, so unchanged status cannot be confirmed; "
                f"journal receipts {receipt_text}"
            )
        else:
            workspace_revisions = fact.get("journal_workspace_revisions")
            revision_text = (
                ", ".join(str(revision) for revision in workspace_revisions)
                if isinstance(workspace_revisions, list) and workspace_revisions
                else "unavailable"
            )
            read_lines.append(
                f"{path} has a journal read receipt at workspace revision "
                f"{revision_text}; per-file read revision is unavailable; "
                f"current file revision {current_revision or 'unavailable'}; "
                f"journal receipts {receipt_text}"
            )
        if owed and fact.get("body_delivery") == "not_shown":
            notice = fact.get("delivery_notice")
            if not isinstance(notice, str):
                from kernel_reread_result_truth import eviction_notice

                notice = eviction_notice(path, current_revision)
            read_lines[-1] += "; " + notice
        elif owed and fact.get("body_delivery") == "bookmarked":
            read_lines[-1] += "; " + str(fact.get("delivery_notice"))

    # Allocator-on (STATEFRAME_WORKING_SET_ALLOCATOR, the same switch the edit gate reads): a path
    # whose full source the request already carries is not "not attached". Allocator-off keeps
    # the legacy list byte for byte.
    from kernel_read_receipts import enabled as allocator_enabled
    allocator_on = allocator_enabled()
    other_paths = [
        path for path in deferred_paths
        if (path in required_paths
            or (path not in attached_paths and path not in current_read_paths))
        and not (allocator_on and _request_carries_whole_source(messages, path, ranges))
    ]
    lines = ["[Host fact]"]
    if range_lines:
        lines.append("Current source bytes attached to this request: " + "; ".join(range_lines))
    else:
        lines.append("No revision-bound source windows are attached outside the StateFrame.")
    if read_lines:
        lines.append("Journal-backed source read facts: " + "; ".join(read_lines))
    if site_lines:
        lines.append("Open edit sites verified against current workspace bytes: " + "; ".join(site_lines))
    if other_paths:
        lines.append(
            "Other required source paths are not attached; read one only if your edit needs it: "
            + ", ".join(other_paths)
        )

    deferred_notice = None
    if other_paths:
        from kernel_request_source_window import _render_truthful_deferred_source_notice

        delivered_ranges = [
            (path, revision, start, end)
            for (path, revision), spans in sorted(ranges.items())
            for start, end in spans
        ]
        deferred_notice = {
            "role": "user",
            "content": _render_truthful_deferred_source_notice(
                other_paths, delivered_source_ranges=delivered_ranges,
            ),
            "_request_budget_section": "stage_evidence",
        }

    notice = {
        "role": "user",
        "content": "\n".join(lines),
        "_request_budget_section": "stage_evidence",
    }
    remove = set(notice_indexes)
    cleaned = [message for index, message in enumerate(messages) if index not in remove]
    latest_exchange = latest_complete_tool_exchange(cleaned)
    if latest_exchange is None:
        exchange_start = len(cleaned)
    elif latest_exchange:
        exchange_start = next(
            index for index, message in enumerate(cleaned) if message is latest_exchange[0]
        )
    else:
        marker_indexes = [
            index for index, message in enumerate(cleaned)
            if _is_volatile_tail_message(message)
        ]
        exchange_start = marker_indexes[0] if len(marker_indexes) == 1 else len(cleaned)
    state_indexes = [
        index for index, message in enumerate(cleaned)
        if str(message.get("content") or "").startswith(STATE_HEADER + "\n")
    ]
    state_end = state_indexes[0] + 1 if len(state_indexes) == 1 else 0
    requested_insert = notice_indexes[0] if notice_indexes else exchange_start
    insert_at = min(exchange_start, max(state_end, requested_insert))
    cleaned.insert(insert_at, notice)
    if deferred_notice is not None:
        cleaned.insert(insert_at + 1, deferred_notice)
    if isinstance(messages, list):
        messages[:] = cleaned


def _refresh_framefit5_sources(
        messages: list[dict[str, object]], runtime: object,
        *, frame_request_allocation: FrameRequestAllocation | None = None,
) -> None:
    if frame_request_allocation is not None:
        from kernel_frame_allocation_validation import validate_allocation_authority
        validate_allocation_authority(frame_request_allocation, runtime, messages)
        return
    state_messages = [
        message for message in messages
        if isinstance(message, Mapping)
        and str(message.get("content") or "").startswith(STATE_HEADER + "\n")
    ]
    if len(state_messages) != 1 or not isinstance(state_messages[0], dict):
        raise FrameFit5Error("final source refresh requires one mutable StateFrame")
    state_message = state_messages[0]
    payload, state = _state_payload(state_message)
    current_frame = state.get("framefit5")
    if not isinstance(current_frame, dict):
        raise FrameFit5Error("final source refresh requires mutable FRAMEFIT5 state")

    action_context = getattr(runtime, "_framefit_action_context", None)
    root = _workspace_root(runtime)
    if isinstance(action_context, Mapping):
        sites = _next_sites(runtime, action_context)
        ledger = current_frame.get("action_ledger")
        if not isinstance(ledger, Mapping):
            raise FrameFit5Error("final source refresh lacks its typed action ledger")
        read_facts = _journal_read_facts(action_context, root, ledger)
        # Fresh journal facts replace the prior projection, including its fold
        # summary; retaining that summary would count the same history twice.
        current_frame.pop("historical_read_facts", None)
        history = action_context.get("journal_receipt_history")
        if isinstance(history, Mapping) and history["historical_read_facts"]["count"]:
            current_frame["historical_read_facts"] = copy.deepcopy(history["historical_read_facts"])
    else:
        raw_sites = current_frame.get("open_sites")
        if isinstance(raw_sites, list):
            sites = [copy.deepcopy(dict(site)) for site in raw_sites
                     if isinstance(site, Mapping)]
        else:
            site = current_frame.get("next_site")
            sites = [copy.deepcopy(dict(site))] if isinstance(site, Mapping) else []
        raw_facts = current_frame.get("read_facts")
        read_facts = copy.deepcopy(raw_facts) if isinstance(raw_facts, list) else []

    from kernel_open_site_capacity import LOCATION_MODE, expand_location_inventory
    if (not isinstance(action_context, Mapping)
            and current_frame.get("site_inventory_encoding") == LOCATION_MODE):
        sites = expand_location_inventory(current_frame, root)
    current_frame.pop("site_inventory_encoding", None)
    sites = [site for site in sites if isinstance(site.get("path"), str)
             and _editable_site(runtime, root, site["path"])]
    for site in sites:
        _verify_next_site_bytes(site, root)
    next_site = sites[0] if sites else None
    current_frame["open_sites"] = sites
    current_frame["open_edit_site_count"] = len(sites)
    current_frame["read_facts"] = read_facts
    current_frame["next_site"] = next_site
    open_work = current_frame.get("open_work")
    if not isinstance(open_work, dict):
        open_work = {}
    open_work["next_site_available"] = next_site is not None
    open_work["open_edit_site_count"] = len(sites)
    open_work["next_site_source"] = (
        next_site.get("source") if isinstance(next_site, Mapping) else "unavailable"
    )
    current_frame["open_work"] = open_work
    applied_edits = current_frame.get("applied_edits")
    if not isinstance(applied_edits, list):
        applied_edits = []
    if frame_request_allocation is None:
        _update_headcarry(
            current_frame,
            runtime=runtime,
            root=root,
            open_sites=sites,
            applied_edits=applied_edits,
            messages=messages,
        )
    if frame_request_allocation is not None:
        from kernel_frame_optional_allocation import render_optional_selection, site_identity
        inventory = frame_request_allocation.site_inventory
        if [site_identity(site) for site in sites] != inventory["inventory_identity"]:
            from kernel_frame_optional_allocation import FrameAllocationReplanNeeded
            raise FrameAllocationReplanNeeded("semantic site inventory changed")
        current_frame = render_optional_selection(
            current_frame, frame_request_allocation.optional_heads, inventory, root=root,
        )
    state["framefit5"] = current_frame
    payload["state"] = state
    state_message["content"] = _serialize_state_message(payload)
    refreshed_ledger = current_frame.get("action_ledger")
    refreshed_reads = refreshed_ledger.get("reads") if isinstance(refreshed_ledger, Mapping) else None
    if isinstance(refreshed_reads, list) and any(
            isinstance(row, Mapping) and row.get("range_delivery") == "same_request"
            for row in refreshed_reads):
        from kernel_stateframe_capacity import refresh_read_ranges

        refresh_read_ranges(messages, action_context)
        current_frame = _state_payload(state_message)[1]["framefit5"]

    from kernel_reread_result_truth import reconcile_source_truth

    reconcile_source_truth(
        messages, current_frame, include_host_fact=frame_request_allocation is None,
    )
    state["framefit5"] = current_frame
    payload["state"] = state
    state_message["content"] = _serialize_state_message(payload)

    if isinstance(action_context, dict) and frame_request_allocation is None:
        action_context["framefit5"] = copy.deepcopy(current_frame)
        if isinstance(next_site, Mapping):
            action_context["open_edit_site"] = copy.deepcopy(dict(next_site))
        else:
            action_context.pop("open_edit_site", None)


def _validated_exchange_and_volatile_tail(
        messages: Sequence[Mapping[str, object]],
) -> tuple[tuple[Mapping[str, object], ...], int, int]:
    latest_exchange = latest_complete_tool_exchange(messages)
    if latest_exchange is None:
        raise FrameFit5Error("latest assistant tool-call exchange is incomplete or mismatched")
    action_messages = [message for message in messages
                       if message.get("role") in {"assistant", "tool"}]
    if action_messages != list(latest_exchange):
        raise FrameFit5Error(
            "frame-only request may contain only the newest complete tool exchange"
        )
    marker_indexes = [
        index for index, message in enumerate(messages)
        if _is_volatile_tail_message(message)
    ]
    if len(marker_indexes) != 1:
        raise FrameFit5Error(
            f"frame-only request requires one volatile tail, found {len(marker_indexes)}"
        )
    tail_index = marker_indexes[0]
    if tail_index != len(messages) - 1:
        raise FrameFit5Error("frame-only volatile tail must be the final user message")
    exchange_start = tail_index - len(latest_exchange)
    if exchange_start < 0 or list(messages[exchange_start:tail_index]) != list(latest_exchange):
        raise FrameFit5Error(
            "frame-only request must place the newest complete tool exchange immediately before its volatile tail"
        )
    return latest_exchange, exchange_start, tail_index


def validate_product_request(
        messages: Sequence[Mapping[str, object]], runtime: object,
        tools: object = None, *, refresh_headcarry: bool = True,
        frame_request_allocation: FrameRequestAllocation | None = None,
        frame_selection: object = None,
        optional_inputs: tuple[Mapping[str, object], Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Verify frame-only shape, newest tool pairing, task identity, and candidate bytes."""
    from kernel_frame_allocation_validation import (
        require_active_allocation, validate_allocation_authority,
    )
    require_active_allocation(runtime, frame_request_allocation)
    if frame_request_allocation is not None:
        validate_allocation_authority(frame_request_allocation, runtime, messages, tools)
        refresh_headcarry = False
    from kernel_cache_layout_view import is_cache_layout, semantic_messages
    cache_layout_view = is_cache_layout(messages)
    if cache_layout_view:
        messages = semantic_messages(messages)
        refresh_headcarry = False
    if not is_frame_only(messages):
        _raise_specific_framefit5_errors_before_shape(messages)
        raise FrameFit5Error("request does not satisfy the frame-only message contract")
    if any(
            "STATEFRAME_FRAMEFIT_KEEP_K" in str(message.get("content") or "")
            for message in messages
            if message.get("_request_budget_section") != "user_hooks"):
        raise FrameFit5Error("diagnostic KEEP_K leaked into the product request")
    roles = [message.get("role") for message in messages]
    system_count = next(
        (index for index, role in enumerate(roles) if role != "system"), len(roles)
    )
    if system_count < 1 or any(role == "system" for role in roles[system_count:]):
        raise FrameFit5Error("frame-only request requires leading system messages")
    if any(role not in {"system", "user", "assistant", "tool"} for role in roles):
        raise FrameFit5Error("frame-only request contains an unsupported message role")
    if len(messages) < system_count + 2:
        raise FrameFit5Error("frame-only request is missing task or StateFrame")
    task = messages[system_count]
    from kernel_read_receipts import enabled as allocator_enabled
    active_capture = getattr(runtime, "_active_capture", None)
    certificate = getattr(active_capture, "_working_set_certificate", None)
    # A certificate, rather than user-message spelling, authorizes this layout.
    certified = (allocator_enabled() and certificate is not None
                 and (frame_selection is not None or frame_request_allocation is not None
                      or optional_inputs is not None))
    state_index = system_count + 1
    if certified and certificate.snapshot.hero_source_evidence:
        from kernel_stable_wire_ownership import request_frame_index

        state_index = request_frame_index(messages, capture=active_capture)
    state_message = messages[state_index]
    if (task.get("role") != "user"
            or not str(task.get("content") or "").startswith("Task:")):
        raise FrameFit5Error("frame-only request must place the original task after system")
    if (state_message.get("role") != "user"
            or not str(state_message.get("content") or "").startswith(STATE_HEADER + "\n")):
        raise FrameFit5Error("frame-only request must place StateFrame after the task")
    latest_exchange, exchange_start, _tail_index = _validated_exchange_and_volatile_tail(
        messages,
    )
    if any(message.get("role") != "user"
           for message in messages[system_count + 2:exchange_start]):
        raise FrameFit5Error("frame-only current facts must use user messages before the tool exchange")
    if any(str(message.get("content") or "").startswith(HANDOFF_HEADER)
           for message in messages):
        raise FrameFit5Error("frame-only request contains an F4 decision handoff")
    _payload, state = _state_payload(state_message)
    framefit5 = state["framefit5"]
    if optional_inputs is not None:
        # Bind selection to the typed frame in the host's slot in the semantic layout.
        from kernel_frame_optional_allocation import selection_from_frame
        from kernel_request_seal import FrameSelectionProposal, freeze

        optional, inventory = selection_from_frame(*optional_inputs, framefit5)
        frame_selection = FrameSelectionProposal(freeze(optional), freeze(inventory), b"{}")
    task_state = framefit5.get("task")
    if (not isinstance(task_state, Mapping)
            or task_state.get("sha256") != _sha256(
                str(task.get("content") or "").encode("utf-8"))):
        raise FrameFit5Error("typed frame task identity does not match the submitted task")
    ledger = framefit5.get("action_ledger")
    if not isinstance(ledger, Mapping):
        raise FrameFit5Error("typed frame action ledger is missing")
    if not isinstance(ledger.get("reads"), list) or not isinstance(ledger.get("edits"), list):
        raise FrameFit5Error("typed frame action ledger lists are malformed")
    opaque = ledger.get("unclassified_actions")
    if not isinstance(opaque, list):
        raise FrameFit5Error("typed frame unclassified actions are malformed")
    for action in opaque:
        if not isinstance(action, Mapping):
            raise FrameFit5Error("typed frame unclassified action is malformed")
        if action.get("kind") == "bounded_action_receipt":
            _validated_bounded_action_receipt(action)
    from kernel_stateframe_capacity import validate_read_ranges, validate_coverage

    if (not certified and isinstance(state_message, dict)
            and (isinstance(framefit5.get("headcarry"), Mapping) or not cache_layout_view)):
        # Any transform after the last delivery reconcile can add or remove a read carrier
        # (headcarry re-renders, trims, evictions), not only headcarry. Derive delivery claims
        # from the carriers in THIS final frame before validating it (the validator still runs below).
        # A cache-layout view is a copy: rewriting it would leave the physical wire stale, so
        # without headcarry it is not reconciled here and a stale claim still fails closed.
        from kernel_reread_result_truth import reconcile_frame

        # reconcile_frame also rewrites prior_user_context labels, so compare the whole frame.
        before_frame = copy.deepcopy(framefit5)
        reconcile_frame(framefit5, messages)
        if framefit5 != before_frame:
            _payload["state"] = state
            state_message["content"] = _serialize_state_message(_payload)
    if certified:
        from kernel_working_set_proof import verify_messages
        verify_messages(messages, certificate)
    else:
        validate_read_ranges(framefit5, messages)
    missing_coverage = validate_coverage(
        framefit5, getattr(runtime, "_framefit_action_context", None),
    )
    if missing_coverage:
        _payload["state"] = state
        state_message["content"] = _serialize_state_message(_payload)
    if not isinstance(framefit5.get("applied_edits"), list):
        raise FrameFit5Error("typed frame journal applied edits are missing")
    verdict = framefit5.get("last_verdict")
    if not isinstance(verdict, Mapping) or not isinstance(verdict.get("line"), str):
        raise FrameFit5Error("typed frame journal verdict is missing")
    if verdict.get("status") is not None and "GATE_NEVER_RAN" in str(verdict.get("line")):
        raise FrameFit5Error("typed frame verdict contradicts its journal status")
    next_site = framefit5.get("next_site")
    raw_open_sites = framefit5.get("open_sites")
    if raw_open_sites is None:
        if not isinstance(next_site, Mapping):
            raise FrameFit5Error("typed frame has no current next-site or last-action fallback")
        open_sites = [next_site]
    elif (not isinstance(raw_open_sites, list)
            or any(not isinstance(site, Mapping) for site in raw_open_sites)):
        raise FrameFit5Error("typed frame open edit-site inventory is malformed")
    else:
        open_sites = raw_open_sites
    from kernel_open_site_capacity import (
        LOCATION_MODE, expand_location_inventory, validate_location_routes,
    )
    compact_inventory = framefit5.get("site_inventory_encoding") == LOCATION_MODE
    verified_sites = open_sites
    if compact_inventory:
        verified_sites = expand_location_inventory(framefit5, _workspace_root(runtime))
        validate_location_routes(framefit5, runtime, tools)
    headcarry_mode = _headcarry_mode()
    current_headcarry = framefit5.get("headcarry")
    headcarry_changed = False
    if (headcarry_mode == "on" or isinstance(current_headcarry, Mapping)):
        if not getattr(runtime, "_framefit5_headcarry_failed", False):
            try:
                selection = frame_request_allocation or frame_selection
                if selection is not None:
                    from kernel_frame_optional_allocation import render_optional_selection
                    projected = render_optional_selection(
                        framefit5, selection.optional_heads,
                        selection.site_inventory, root=_workspace_root(runtime),
                    )
                    fresh_headcarry = projected.get("headcarry")
                else:
                    from kernel_stateframe_headcarry import (
                        headcarry_owed_reads_enabled,
                        owed_read_rows,
                        render_headcarry,
                    )

                    # T2FIX: same owed-read inputs as _update_headcarry, or this final
                    # re-render would silently drop the heads the frame just promised.
                    from kernel_obligation_assess import UnavailableEvidence
                    fresh_headcarry = render_headcarry(
                        _workspace_root(runtime),
                        open_sites,
                        framefit5["applied_edits"],
                        messages=messages,
                        wire_sites=[next_site] if compact_inventory else open_sites,
                        owed_reads=(owed_read_rows(framefit5.get("read_facts"))
                                    if headcarry_owed_reads_enabled() else []),
                        journal=getattr(runtime, "journal", None),
                    )
                    if isinstance(fresh_headcarry, UnavailableEvidence):
                        setattr(runtime, "_framefit5_headcarry_unavailable", fresh_headcarry)
                        fresh_headcarry = current_headcarry
                    else:
                        fresh_headcarry = _json_value(fresh_headcarry)
                    if not isinstance(fresh_headcarry, dict):
                        raise TypeError("head-carry renderer did not return a JSON object")
                if isinstance(fresh_headcarry, Mapping):
                    _validate_unit_headcarry(fresh_headcarry)
            except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
                if not refresh_headcarry:
                    raise FrameFit5Error(
                        "final typed head-carry could not be verified"
                    ) from error
                framefit5.pop("headcarry", None)
                headcarry_changed = current_headcarry is not None
                try:
                    setattr(runtime, "_framefit5_headcarry_failed", True)
                except Exception:
                    pass
                if isinstance(state_message, dict):
                    _payload["state"] = state
                    state_message["content"] = _serialize_state_message(_payload)
            else:
                if current_headcarry != fresh_headcarry:
                    if not refresh_headcarry:
                        raise FrameFit5Error(
                            "final typed head-carry changed after assembly"
                        )
                    framefit5["headcarry"] = fresh_headcarry
                    headcarry_changed = True
                    payload = {
                        **_payload,
                        "state": state,
                    }
                    state_message["content"] = _serialize_state_message(payload)
    if headcarry_changed:
        # Headcarry is an exact read carrier. If host verification changes its
        # bytes, the previously checked delivery facts no longer describe the
        # final serialized frame.
        from kernel_reread_result_truth import reconcile_frame

        reconcile_frame(framefit5, messages)
        if not isinstance(state_message, dict):
            raise FrameFit5Error("refreshed head-carry cannot be serialized")
        _payload["state"] = state
        state_message["content"] = _serialize_state_message(_payload)
        validate_read_ranges(framefit5, messages)
    open_work = framefit5.get("open_work")
    if not isinstance(open_work, Mapping):
        raise FrameFit5Error("typed frame open-work state is missing")
    if raw_open_sites is not None:
        site_count = open_work.get("open_edit_site_count")
        if open_sites:
            if not isinstance(next_site, Mapping) or dict(verified_sites[0]) != dict(next_site):
                raise FrameFit5Error(
                    "typed next-site alias is not the first open inventory site"
                )
            if (open_work.get("next_site_available") is not True
                    or type(site_count) is not int or site_count != len(open_sites)):
                raise FrameFit5Error("typed frame open-work inventory is inconsistent")
        elif (next_site is not None
                or open_work.get("next_site_available") is not False
                or type(site_count) is not int or site_count != 0):
            raise FrameFit5Error("typed frame empty open-site inventory is inconsistent")
    elif not isinstance(next_site, Mapping):
        raise FrameFit5Error("typed frame has no current next-site or last-action fallback")
    if open_sites:
        owner_root = _workspace_root(runtime)
        for site in verified_sites:
            if site.get("source") not in {
                "remaining_sites_inventory", "last_read_or_edit_region",
            }:
                raise FrameFit5Error(
                    "typed next-site source is not an admitted candidate source"
                )
            if not isinstance(site.get("revision"), str):
                raise FrameFit5Error("final typed next-site revision is missing")
            _verify_next_site_bytes(site, owner_root)
            if isinstance(site.get("source_ref"), Mapping):
                from kernel_stateframe_action_ledger import _read_open_site_file_bytes

                path = _safe_relative_path(site.get("path"))
                bounds = site.get("lines")
                if not isinstance(bounds, Mapping):
                    raise FrameFit5Error("typed next-site reference has no range")
                raw_lines = _read_open_site_file_bytes(owner_root, path).splitlines(keepends=True)
                full_site = {**site, "current_bytes": b"".join(
                    raw_lines[bounds["start"] - 1:bounds["end"]]
                ).decode("utf-8")}
                full_site.pop("source_ref", None)
                certified_reference = False
                if certified and certificate.snapshot.source_first:
                    from kernel_working_set_facts import _covered
                    selected = dict(certificate.assignment)
                    full = [slot for slot in certificate.snapshot.sources if selected[slot.key] == "FULL"]
                    certified_reference = _covered(
                        full, path, site["revision"], bounds["start"], bounds["end"])
                if not certified_reference and site_ref_or_inline(full_site, messages) != site:
                    raise FrameFit5Error("typed next-site reference lacks matching source delivery")
    raw_read_facts = framefit5.get("read_facts", [])
    if (not isinstance(raw_read_facts, list)
            or any(not isinstance(fact, Mapping) for fact in raw_read_facts)):
        raise FrameFit5Error("typed journal read facts are malformed")
    for fact in raw_read_facts:
        if fact.get("status") == "UNCHANGED" and (
                fact.get("unchanged_since_read") is not True
                or not isinstance(fact.get("read_revision"), str)
                or fact.get("read_revision") != fact.get("current_revision")
                or not isinstance(fact.get("receipts"), list)
                or not fact["receipts"]):
            raise FrameFit5Error("typed journal read fact overstates unchanged source bytes")
    if tools is not None:
        if (not isinstance(tools, Sequence)
                or isinstance(tools, (str, bytes, bytearray))
                or any(not isinstance(tool, Mapping) for tool in tools)):
            raise FrameFit5Error("frame-only tool schemas are malformed")
    return {
        "checked_before_provider": True,
        "presentation_arm": "frame",
        "message_count": len(messages),
        "history_roles": roles,
        "automatic_frame_present": True,
        "automatic_working_source_present": False,
        "framefit5_schema": SCHEMA,
        "framefit5_mode": PRODUCT_MODE,
        "tool_schema_count": len(tools) if tools is not None else 0,
        "next_site_path": next_site.get("path") if isinstance(next_site, Mapping) else None,
        "next_site_revision": next_site.get("revision") if isinstance(next_site, Mapping) else None,
        "tools_separate_from_messages": tools is not None,
    }


def _raise_specific_framefit5_errors_before_shape(
        messages: Sequence[Mapping[str, object]],
) -> None:
    """Keep task/site failures visible when the final-wire shape check also fails."""
    roles = [message.get("role") for message in messages]
    system_count = next(
        (index for index, role in enumerate(roles) if role != "system"), len(roles)
    )
    if (system_count < 1 or any(role == "system" for role in roles[system_count:])
            or len(messages) < system_count + 2):
        return
    task = messages[system_count]
    state_message = messages[system_count + 1]
    if (task.get("role") != "user"
            or not str(task.get("content") or "").startswith("Task:")
            or state_message.get("role") != "user"
            or not str(state_message.get("content") or "").startswith(STATE_HEADER + "\n")):
        return
    try:
        _payload, state = _state_payload(state_message)
    except FrameFit5Error:
        return
    framefit5 = state.get("framefit5")
    if not isinstance(framefit5, Mapping):
        return
    task_state = framefit5.get("task")
    if (not isinstance(task_state, Mapping)
            or task_state.get("sha256") != _sha256(
                str(task.get("content") or "").encode("utf-8"))):
        raise FrameFit5Error("typed frame task identity does not match the submitted task")
    if (framefit5.get("open_sites") is None
            and not isinstance(framefit5.get("next_site"), Mapping)):
        raise FrameFit5Error("typed frame has no current next-site or last-action fallback")


def refresh_final_product_inputs(
        runtime: object,
        messages: list[dict[str, object]],
        *, frame_request_allocation: FrameRequestAllocation | None = None,
) -> None:
    """Refresh live FrameFit5 source bindings before shared final assembly."""
    from kernel_frame_allocation_validation import (
        require_active_allocation, validate_allocation_authority,
    )
    require_active_allocation(runtime, frame_request_allocation)
    if frame_request_allocation is not None:
        validate_allocation_authority(
            frame_request_allocation, runtime, messages,
        )
        return
    if any(not isinstance(row, dict) for row in messages):
        raise FrameFit5Error("final frame-only messages are not refreshable")

    last_change: _CandidateSourceChanged | None = None
    for _attempt in range(MAX_SOURCE_REFRESH_ATTEMPTS):
        try:
            if frame_request_allocation is None:
                _refresh_framefit5_sources(messages, runtime)
            else:
                _refresh_framefit5_sources(
                    messages, runtime, frame_request_allocation=frame_request_allocation,
                )
            return
        except _CandidateSourceChanged as error:
            last_change = error
    if last_change is not None:
        raise FrameFit5Error(
            "candidate source kept changing before final frame assembly"
        ) from last_change


def validate_final_product_boundary(
        runtime: object,
        messages: Sequence[Mapping[str, object]],
        tools: object,
        *,
        refresh_sources: bool = True,
        refresh_headcarry: bool = True,
        frame_request_allocation: FrameRequestAllocation | None = None,
        frame_selection: object = None,
        optional_inputs: tuple[Mapping[str, object], Mapping[str, object]] | None = None,
        certified_working_set: tuple[Mapping[str, object], PreparedCandidate] | None = None,
) -> dict[str, object]:
    """Validate final dispatch messages; optional refreshes must precede assembly."""
    from kernel_context import token_estimate

    if frame_request_allocation is not None:
        refresh_sources = False
        refresh_headcarry = False

    ceiling = getattr(runtime, "frame_ceiling", None)
    if type(ceiling) is not int or ceiling <= 0:
        raise FrameFit5Error("frame-only request has no valid token ceiling")
    from kernel_endpoint_size import ENDPOINT_SIZE
    if (ENDPOINT_SIZE.expected_output_tokens is not None
            and ENDPOINT_SIZE.budget_explicit):
        ceiling = min(ceiling, ENDPOINT_SIZE.prompt_budget)
    if not isinstance(messages, list) or any(not isinstance(row, dict) for row in messages):
        raise FrameFit5Error("final frame-only messages are not refreshable")

    if refresh_sources:
        last_change: _CandidateSourceChanged | None = None
        for _attempt in range(MAX_SOURCE_REFRESH_ATTEMPTS):
            try:
                if frame_request_allocation is None:
                    _refresh_framefit5_sources(messages, runtime)
                else:
                    _refresh_framefit5_sources(
                        messages, runtime, frame_request_allocation=frame_request_allocation,
                    )
                validation = validate_product_request(
                    messages, runtime, tools=tools,
                    refresh_headcarry=refresh_headcarry,
                    frame_request_allocation=frame_request_allocation,
                    frame_selection=frame_selection,
                    optional_inputs=optional_inputs,
                )
                last_change = None
                break
            except _CandidateSourceChanged as error:
                last_change = error
        if last_change is not None:
            raise FrameFit5Error(
                "candidate source kept changing at the final dispatch boundary"
            ) from last_change
    else:
        validation = validate_product_request(
            messages, runtime, tools=tools,
            refresh_headcarry=refresh_headcarry,
            frame_request_allocation=frame_request_allocation,
            frame_selection=frame_selection,
            optional_inputs=optional_inputs,
        )

    estimate = token_estimate({"messages": messages, "tools": tools})
    if estimate > ceiling:
        # Whole-source fitting charges the physical request against its tokenizer.
        # A token count for that complete envelope also bounds its frame. Other
        # request paths retain their original frame selection ceiling.
        from kernel_working_set_live import certified_source_frame_fits
        fits = False
        if certified_working_set is not None:
            body, prepared = certified_working_set
            fits = (body.get("messages") is messages and body.get("tools") is tools
                    and certified_source_frame_fits(body, prepared, ceiling))
        if not fits:
            raise FrameFit5Error("final frame-only request exceeds its token ceiling")
    from kernel_stateframe_f4 import assert_f4_invariants
    assert_f4_invariants(messages)
    if _api_attribute_rows_enabled():
        receipt = _final_api_attribute_rows_receipt(messages, runtime)
        if receipt is not None:
            validation["api_attribute_rows"] = receipt
    return validation


def has_framefit5_state(messages: Sequence[Mapping[str, object]]) -> bool:
    """Recognize product state even when another check finds its JSON malformed."""
    for message in messages:
        content = message.get("content")
        if (message.get("role") != "user" or not isinstance(content, str)
                or not content.startswith(STATE_HEADER + "\n")):
            continue
        if '"framefit5"' in content or SCHEMA in content:
            return True
    return False


def is_frame_only(messages: Sequence[Mapping[str, object]]) -> bool:
    state_blocks = [message for message in messages
                    if str(message.get("content") or "").startswith(STATE_HEADER + "\n")]
    if len(state_blocks) != 1 or not has_framefit5_state(messages):
        return False
    try:
        _state_payload(state_blocks[0])
        _validated_exchange_and_volatile_tail(messages)
    except FrameFit5Error:
        return False
    return not any(
        str(message.get("content") or "").startswith(HANDOFF_HEADER)
        for message in messages
    )


__all__ = [
    "FrameFit5Error", "FrameFit5ProducerError", "MAX_PRODUCT_BYTES",
    "PRODUCT_MODE", "SCHEMA", "assemble_framefit5_request", "attach_owner_protocol",
    "attach_typed_state", "build_typed_state", "compose_frame_only", "fit_headcarry_to_request_budget",
    "finalize_frame_only_wire_order", "has_framefit5_state", "is_frame_only",
    "validate_final_product_boundary",
    "validate_no_verbatim_turns", "validate_product_request",
]
