"""Floor-first admission over the pure complete-candidate byte oracle.

The core's arithmetic is additive; the provider body's dependent sections are
not. Each core decision therefore prices complete minimum completions relative
to their smallest exact rendering. This includes escaping, shared carriers and
count/overlay growth without pretending that diagnostic marginals add up.
No live runtime, tokenizer service or journal is accessed by this adapter.
"""
from __future__ import annotations


import hashlib
import json
import math
import os
import re
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from functools import lru_cache

if __package__:
    from .kernel_stateframe_message_layout import TASK_MESSAGE_REFERENCE, is_working_note
    from . import kernel_working_set_allocator as core
    from .kernel_working_set_cache import (
        MAX_RENDER_BYTES, MAX_RENDERS, _ACTIVE, alias, base_of, family, frozen,
        transaction, trial_render,
    )
    from .kernel_working_set_proof import CertificateError, verify_certificate
    from .kernel_working_set_render import (
        AssignmentCertificate,
        RenderedCandidate,
        _degradation_arguments,
        materialize,
        preview_assignment,
        propose_slots,
        render_assignment,
    )
    from .kernel_working_set_snapshot import PreparationSnapshot
    from .kernel_working_set_stop import MandatoryEnvelopeProof, PromptLimitDiagnostic, ReasonCode
else:
    from kernel_stateframe_message_layout import TASK_MESSAGE_REFERENCE, is_working_note
    import kernel_working_set_allocator as core
    from kernel_working_set_cache import (
        MAX_RENDER_BYTES, MAX_RENDERS, _ACTIVE, alias, base_of, family, frozen,
        transaction, trial_render,
    )
    from kernel_working_set_proof import CertificateError, verify_certificate
    from kernel_working_set_render import (
        AssignmentCertificate,
        RenderedCandidate,
        _degradation_arguments,
        materialize,
        preview_assignment,
        propose_slots,
        render_assignment,
    )
    from kernel_working_set_snapshot import PreparationSnapshot
    from kernel_working_set_stop import MandatoryEnvelopeProof, PromptLimitDiagnostic, ReasonCode

if TYPE_CHECKING:
    if __package__:
        from .kernel_working_set_exact import ByteCeilings
    else:
        from kernel_working_set_exact import ByteCeilings

MAX_MEASUREMENTS = 8
BYTE_WALL_DEGRADE_ENV = "STATEFRAME_BYTE_WALL_DEGRADE"


def prepare_reclaimed_candidate(snapshot: PreparationSnapshot,
                                measure: Measure | None) -> PreparedCandidate | Blocked | None:
    """Retry a byte-wall block after removing only certified duplicate envelope data."""
    setting = os.environ.get(BYTE_WALL_DEGRADE_ENV, "off").strip().lower()
    if setting not in {"on", "off"}:
        raise ValueError(f"{BYTE_WALL_DEGRADE_ENV} must be on or off")
    if setting != "on":
        return None

    slots = tuple(propose_slots(snapshot))
    richest = {slot.key: slot.richest_first[0][0] for slot in slots}
    candidate = _best_render(snapshot, richest)
    if __package__:
        from .kernel_working_set_reclaim import project_duplicate_envelope
    else:
        from kernel_working_set_reclaim import project_duplicate_envelope
    projected = project_duplicate_envelope(candidate)
    if projected is None:
        return None
    return prepare_candidate(projected.certificate.snapshot, measure=measure)


@dataclass(frozen=True)
class Measurement:
    prompt_tokens: int
    frame_tokens: int
    method: str
    tokenizer_identity: str = ""
    contract_valid: bool = True
    protected_capacity_valid: bool = True
    provider_usage_calibrated: bool = False

    def __post_init__(self) -> None:
        if (type(self.prompt_tokens) is not int or self.prompt_tokens < 0
                or type(self.frame_tokens) is not int or self.frame_tokens < 0
                or not isinstance(self.method, str) or not self.method
                or not isinstance(self.tokenizer_identity, str)
                or type(self.contract_valid) is not bool
                or type(self.protected_capacity_valid) is not bool
                or type(self.provider_usage_calibrated) is not bool):
            raise ValueError("invalid complete-candidate token measurement")


@dataclass(frozen=True)
class Trial:
    assignment_digest: str
    body_sha256: str
    total_bytes: int
    measurement: Measurement
    violated_limits: tuple[str, ...]


@dataclass(frozen=True)
class PreparedCandidate:
    rendered: RenderedCandidate
    measurement: Measurement
    floor_bytes: int
    cap: int
    trials: tuple[Trial, ...]
    fits_without_degrade: bool
    linked_files_not_shown: tuple[str, ...] = ()

    @property
    def total_bytes(self) -> int:
        return len(self.rendered.wire)

    @property
    def wire(self) -> bytes:
        return self.rendered.wire

    @property
    def assignment_digest(self) -> str:
        return self.rendered.certificate.assignment_digest


@dataclass(frozen=True)
class Blocked:
    """Preparation refusal; only FLOOR_INFEASIBLE has a mandatory-byte proof.

    Exhaustion is bounded-search failure, never proof that all requests are
    impossible. This value does not suspend a runtime or change its live state.
    """
    reason: ReasonCode
    floor_bytes: int
    total_bytes: int
    cap: int
    section_breakdown: tuple[tuple[str, int], ...]
    trials: tuple[Trial, ...] = ()
    proof: MandatoryEnvelopeProof | None = None
    detail: str = ""
    assignment_digest: str = ""
    prompt_limit_diagnostic: PromptLimitDiagnostic | None = None


Measure = Callable[[bytes], Measurement | tuple[int, int, str]]


def _is_recovery_route_unavailable(error: ValueError) -> bool:
    if __package__:
        from .kernel_working_set_recovery import RecoveryRouteUnavailable
    else:
        from kernel_working_set_recovery import RecoveryRouteUnavailable
    return isinstance(error, RecoveryRouteUnavailable)


def _compact_history(frame: dict[str, object], *, minimum: bool, tight: bool = False) -> None:
    """Project historical detail without changing a durable coverage proof.

    Existing journal-backed digests are immutable: extending one would require
    a journal commit. Newly folded rows instead retain their exact IDs in an
    ordinary typed history row beside that digest. No host proof is fabricated.
    Source payloads remain in the snapshot's slots, including folded pins.
    """
    from kernel_stateframe_capacity import _fold, _sha

    ledger = frame.get("action_ledger")
    if isinstance(ledger, dict):
        digest = ledger.get("history_digest")
        journal_backed = isinstance(digest, dict) and "coverage_contract" in digest
        folded = {} if journal_backed else ledger
        for field in ("reads", "edits", "unclassified_actions"):
            rows = ledger.get(field)
            if not isinstance(rows, list):
                continue
            keep = 0 if minimum else min(3, len(rows))
            for row in rows[:len(rows) - keep]:
                _fold(folded, row, kind=str(row.get("kind", field)))
            ledger[field] = rows[len(rows) - keep:]
        if tight and frame.get("read_facts") and isinstance((summary := folded.get("history_digest")), dict):
            summary.pop("latest_receipt_line", None)
        if journal_backed and folded:
            ledger.setdefault("unclassified_actions", []).append(folded["history_digest"])

    def summarize(owner, field, summary_name, keep):
        rows = owner.get(field)
        if not isinstance(rows, list) or len(rows) <= keep:
            return
        summary = owner.setdefault(summary_name, {"count": 0, "sha256": _sha([])})
        for row in rows[:len(rows) - keep]:
            summary["count"] += 1
            summary["sha256"] = _sha([summary["sha256"], row])
        owner[field] = rows[len(rows) - keep:]

    facts = frame.get("read_facts", [])
    for fact in facts:
        summarize(fact, "receipts", "historical_receipts", 1)
        summarize(fact, "journal_workspace_revisions", "historical_workspace_revisions", 1)
    if minimum:
        summarize(frame, "read_facts", "historical_read_facts", 0 if tight else 1)
        # Current applied edits are still operational context. Only duplicate
        # older rows per path are historical, as in the protected-frame fitter.
        from kernel_capacity_memo import applied_edit_reductions
        edits = frame.get("applied_edits", [])
        for row in applied_edit_reductions(edits):
            summary = frame.setdefault("historical_applied_edits", {"count": 0, "sha256": _sha([])})
            summary["count"] += 1
            summary["sha256"] = _sha([summary["sha256"], row])
        if isinstance(ledger, dict) and "applied_edits" in ledger:
            ledger["applied_edits"] = list(edits)
        frame.pop("code_bookmarks", None)
        panel = frame.get("headcarry")
        if isinstance(panel, dict) and panel.get("heads"):
            from kernel_stateframe_headcarry import _seal_byte_count
            panel["omitted_count"] = panel.get("omitted_count", 0) + len(panel["heads"])
            panel["heads"] = []
            panel["omitted_line"] = f"omitted {panel['omitted_count']} heads"
            _seal_byte_count(panel)


# Tool calls whose replies are opaque process observations. Their delivery may
# be shortened because the tool tape retains the whole observation. Native
# grep pages have a separate continuation contract. The renderer owns read pages.
EXECUTION_TOOLS = frozenset({"shell", "job_wait", "job_output"})
# Descending per-row byte allowances, priced as envelope variants. Replies and
# narrative rows at or under the legacy 512-byte threshold are never bounded.
EXCHANGE_ALLOWANCES = (4096, 1024, 256)
_EXECUTION_MARKER = "[execution output delivery:"
_TRANSCRIPT_MARKER = "[transcript delivery:"
_HOST_USER_PREFIXES = ("Task:", "[")


def _excerpt(output: bytes, allowance: int) -> tuple[str, str, int]:
    half = allowance // 2
    left = output[:half].decode("utf-8", "ignore")
    right = output[-half:].decode("utf-8", "ignore") if half else ""
    return left, right, len(output) - len(left.encode()) - len(right.encode())



def _execution_delivery_marker(call_id, original: str, omitted: int, prior_omitted: int | None) -> str:
    return (f"\n{_EXECUTION_MARKER} {omitted} observation bytes omitted; "
            f"process output bytes already omitted: "
            f"{prior_omitted if prior_omitted is not None else 'unknown'}; "
            f"full observation in tool-tape.jsonl call {call_id}; "
            f"sha256 {hashlib.sha256(original.encode()).hexdigest()}]\n")


def _bounded_search_page(content, arguments, schema, allowance, *, result_set_digest=None):
    """Keep whole hits. Resume the same result set at the first omitted row."""
    from kernel_completion_owner import validate_json_schema
    from kernel_navigation_pages import _cursor, _offset

    rows = content.split("\n")
    header = re.fullmatch(r"\[search page\] shown=([0-9]{1,9}) total=([0-9]{1,12}) "
                          r"offset=([0-9]{1,12}) complete=(true|false)( .*)?", rows[0])
    if not header or len(rows) < 3:
        return content
    shown, total, offset = map(int, header.groups()[:3])
    if shown < 2 or len(rows) < shown + 2:
        return content
    complete = header[4] == "true"
    if complete:
        footer = re.fullmatch(r"0 more; complete=true(;.*)?", rows[1])
        if not footer or offset + shown != total:
            return content
        warning = footer[1]
        result_digest = result_set_digest
    else:
        footer = re.fullmatch(
            r"([0-9]{1,12}) more, page with cursor=nav1:([0-9a-f]{24}):([0-9]{1,12})(;.*)?", rows[1])
        if (not footer or offset + shown >= total or int(footer[1]) != total - offset - shown
                or int(footer[3]) != offset + shown):
            return content
        result_digest, warning = footer[2], footer[4]
    kept = 1
    size = len(rows[2].encode())
    for row in rows[3:2 + shown]:
        size += 1 + len(row.encode())
        if size > allowance:
            break
        kept += 1
    if kept == shown:
        return content
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(args, dict):
            return content
        requested = args.get("cursor")
        if complete and offset > 0 and result_digest is None and isinstance(requested, str):
            incoming = re.fullmatch(r"nav1:([0-9a-f]{24}):[0-9]{1,12}", requested)
            if incoming:
                result_digest = incoming[1]
        if result_digest is None or _offset(requested, result_digest) != offset:
            return content
    except ValueError:
        return content
    cursor = _cursor(result_digest, offset + kept)
    properties = schema.get("properties")
    if (not isinstance(properties, Mapping) or "cursor" not in properties
            or validate_json_schema(schema, {**args, "cursor": cursor})):
        return content
    # Preserve scan warnings, symbol evidence and host annotations after the hits.
    return "\n".join([f"[search page] shown={kept} total={total} offset={offset} complete=false{header[5] or ''}",
                      f"{total-offset-kept} more, page with cursor={cursor}{warning or ''}",
                      *rows[2:2 + kept], *rows[2 + shown:]])


def _bound_exchange(body: dict[str, object], boundary: int, allowance: int,
                    grep_schema: Mapping | None = None,
                    grep_digests: Mapping[str, str] | None = None) -> bool:
    """Bound oversized execution replies and narrative rows in place.

    This is the allocator's priced counterpart of the legacy fit_execution_
    replies and optional-message trim, which ON skips. Markers match the legacy
    delivery grammar so downstream readers see one vocabulary. Task rows,
    host-marker user rows and the opaque user suffix retain their contents.
    A native grep may yield a shorter page with a callable continuation.
    """
    from kernel_execution_reply_budget import _parts

    messages = body["messages"]
    calls: dict[object, object] = {}
    for row in messages:
        if row.get("role") != "assistant":
            continue
        for call in row.get("tool_calls") or ():
            if isinstance(call, Mapping) and isinstance(call.get("function"), Mapping):
                calls[call.get("id")] = call["function"]
    threshold = max(allowance, 512)
    changed = False
    for index, row in enumerate(messages):
        role, content = row.get("role"), row.get("content")
        if not isinstance(content, str):
            continue
        if role == "tool":
            call_id = row.get("tool_call_id")
            function = calls.get(call_id, {})
            name = function.get("name")
            if (name == "grep" and row.get("name", name) == name and grep_schema is not None
                    and len(content.encode()) > threshold):
                bounded = _bounded_search_page(content, function.get("arguments"), grep_schema, allowance,
                    result_set_digest=grep_digests.get(call_id) if grep_digests else None)
                if bounded != content:
                    row["content"] = bounded
                    changed = True
                continue
            if name not in EXECUTION_TOOLS or _EXECUTION_MARKER in content:
                continue
            head, output, tail, prior_omitted = _parts(content, str(name))
            if len(output) <= threshold:
                continue
            left, right, omitted = _excerpt(output, allowance)
            marker = _execution_delivery_marker(call_id, content, omitted, prior_omitted)
            row["content"] = head + left + marker + right + "\n" + tail
            changed = True
        elif role == "assistant" or (role == "user" and index < boundary
                                     and not content.startswith(_HOST_USER_PREFIXES)):
            encoded = content.encode()
            if len(encoded) <= threshold or _TRANSCRIPT_MARKER in content:
                continue
            left, right, omitted = _excerpt(encoded, allowance)
            marker = (f"\n{_TRANSCRIPT_MARKER} {omitted} bytes omitted; "
                      f"sha256 {hashlib.sha256(encoded).hexdigest()}]\n")
            row["content"] = left + marker + right
            changed = True
    return changed


@lru_cache(maxsize=8)
def _envelope_body_groups(fixed_body: bytes, boundary: int, recovery: bool,
                           recovery_schema: bytes, truth_indexes: tuple[int, ...],
                           grep_result_digests: tuple[tuple[str, str], ...],
                           provenance_enabled: bool, pressure: bool = False,
                           hero_source_evidence: bool = False) -> tuple[tuple[bytes, ...], ...]:
    """Freeze chain envelope groups plus HERO pressure reductions.

    Chain groups retain paired fallback ordering for provenance and bounded
    exchanges. HERO's tight history and source-evidence reductions join those
    same immutable groups so every candidate is still priced as a complete wire.
    """
    if __package__:
        from .kernel_completion_owner import validate_json_schema
        from .kernel_frame_optional_allocation import singleton_alias_candidate
        from .kernel_host_facts import CONFIG_PROVENANCE
        from .kernel_open_site_capacity import location_inventory_candidate
    else:
        from kernel_completion_owner import validate_json_schema
        from kernel_frame_optional_allocation import singleton_alias_candidate
        from kernel_host_facts import CONFIG_PROVENANCE
        from kernel_open_site_capacity import location_inventory_candidate

    groups = [(fixed_body,)]
    seen = {fixed_body}

    def add_group(*bodies: bytes) -> None:
        group = tuple(body for body in dict.fromkeys(bodies) if body not in seen)
        if group:
            groups.append(group)
            seen.update(group)

    fixed = json.loads(fixed_body)
    task = next((row.get("content") for row in fixed["messages"][:boundary]
                 if row.get("role") == "user"), None)
    grep_schema = None
    frame_indexes = []
    advisory_indexes = set()
    for index in truth_indexes:
        if index >= boundary:
            continue
        row = fixed["messages"][index]
        content = row.get("content")
        if row.get("role") != "user" or not isinstance(content, str):
            continue
        _header, _separator, encoded = content.partition("\n")
        if not encoded:
            continue
        payload = json.loads(encoded)
        frame = payload.get("state", payload).get("framefit5")
        if not isinstance(frame, dict):
            continue
        frame_indexes.append(index)
        site = frame.get("next_site")
        if (provenance_enabled and CONFIG_PROVENANCE in frame
                and (not isinstance(site, Mapping) or frame.get("open_sites") != [site])):
            advisory_indexes.add(index)
        actions = frame.get("owner_protocol", {}).get("admitted_actions")
        if isinstance(actions, list) and "grep" in actions:
            grep_schema = next((field["parameters"] for tool in fixed.get("tools", ())
                if isinstance(tool, dict) and isinstance((field := tool.get("function")), dict)
                and field.get("name") == "grep"
                and isinstance(field.get("parameters"), dict)), None)

    read_schema = json.loads(recovery_schema) if recovery else None

    def envelope(history: str | bool | None, *, compact_sites: bool,
                 omit_advisory: bool) -> bytes:
        body = json.loads(fixed_body)
        for index in frame_indexes:
            row = body["messages"][index]
            header, separator, encoded = row["content"].partition("\n")
            payload = json.loads(encoded)
            state = payload.get("state", payload)
            frame = state["framefit5"]
            if omit_advisory and index in advisory_indexes:
                frame.pop(CONFIG_PROVENANCE)
            if compact_sites:
                compact = singleton_alias_candidate(frame)
                if compact is None:
                    compact = location_inventory_candidate(frame)
                    if compact is not None and any(
                            site.get("range_delivery") == "not_carried" and (
                                not recovery or validate_json_schema(
                                    read_schema, site["retrieval_route"]["arguments"]))
                            for site in compact["open_sites"]):
                        compact = None
                if compact is not None:
                    frame = state["framefit5"] = compact
            if history is False or history == "recent":
                _compact_history(frame, minimum=False)
            elif history is True or history in {"minimum", "tight"}:
                _compact_history(frame, minimum=True, tight=history == "tight")
            if pressure and history in {True, "minimum", "tight"}:
                memory = state.get("read_memory")
                if isinstance(memory, list) and memory:
                    state["read_memory_omitted"] = state.get("read_memory_omitted", 0) + len(memory)
                    state["read_memory"] = []
                objective = state.get("objective")
                if isinstance(objective, dict) and isinstance(task, str):
                    requirements = objective.get("public_requirements")
                    if isinstance(requirements, str) and requirements:
                        task_text = task.removeprefix("Task: ")
                        if task.startswith(requirements) or task_text.startswith(requirements):
                            objective["public_requirements"] = TASK_MESSAGE_REFERENCE
            if pressure and history == "tight":
                # Authority stays in the capability contract, action ledger and
                # current frontier; these older continuity rows are advisory.
                fields = ("negative_work", "model_claims")
                if hero_source_evidence:
                    fields += ("hypotheses",)
                for field in fields:
                    rows = state.get(field)
                    if isinstance(rows, list) and rows:
                        omitted = field + "_omitted"
                        state[omitted] = state.get(omitted, 0) + len(rows)
                        state[field] = []
                for field in ("world", "facts", "hypothesis_state"):
                    if state.get(field):
                        state[field] = {}
                        state[field + "_omitted"] = 1
                prerequisites = state.get("action_prerequisites")
                scope = prerequisites.get("edit_scope") if isinstance(prerequisites, dict) else None
                eligibility = scope.get("whole_file_eligibility") if isinstance(scope, dict) else None
                files = eligibility.get("files") if isinstance(eligibility, dict) else None
                if isinstance(eligibility, dict) and eligibility.get("eligible") is False:
                    if isinstance(files, dict) and files:
                        eligibility["file_sizes_omitted"] = len(files)
                        eligibility.pop("files")
            row["content"] = header + separator + json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return json.dumps(body).encode()

    # Price every history and site representation together. Chain's groups
    # preserve rich/provenance fallback order; pressure adds HERO's tight rung.
    rich_fallback = ()
    histories: tuple[str | bool | None, ...] = (None, False, True, "tight") if pressure else (None, False, True)
    for history in histories:
        add_group(envelope(history, compact_sites=False, omit_advisory=False))
        compact = envelope(history, compact_sites=True, omit_advisory=bool(advisory_indexes))
        if advisory_indexes:
            fallback = (envelope(history, compact_sites=False, omit_advisory=True), compact)
            add_group(*fallback)
            if history is None:
                rich_fallback = (fallback,)
        else:
            add_group(compact)

    smallest = min(groups, key=lambda group: min(map(len, group)))
    grep_digests = dict(grep_result_digests)
    for allowance in EXCHANGE_ALLOWANCES:
        for group in ((fixed_body,), *rich_fallback, smallest):
            bounded = []
            for base in group:
                body = json.loads(base)
                if _bound_exchange(body, boundary, allowance, grep_schema, grep_digests):
                    bounded.append(json.dumps(body).encode())
            add_group(*bounded)
    return tuple(groups)


def _envelope_bodies(fixed_body: bytes, boundary: int, recovery: bool,
                     recovery_schema: bytes, truth_indexes: tuple[int, ...],
                     grep_result_digests: tuple[tuple[str, str], ...],
                     pressure: bool = False, hero_source_evidence: bool = False) -> tuple[bytes, ...]:
    if __package__:
        from .kernel_host_facts import config_provenance_enabled
    else:
        from kernel_host_facts import config_provenance_enabled

    return tuple(body for group in _envelope_body_groups(
        fixed_body, boundary, recovery, recovery_schema, truth_indexes, grep_result_digests,
        config_provenance_enabled(), pressure, hero_source_evidence) for body in group)


@frozen
def _envelope_variant_groups(
        snapshot: PreparationSnapshot) -> tuple[tuple[PreparationSnapshot, ...], ...]:

    if __package__:
        from .kernel_host_facts import config_provenance_enabled
        from .kernel_working_set_render import _insertion_index
    else:
        from kernel_host_facts import config_provenance_enabled
        from kernel_working_set_render import _insertion_index
    recovery_schema = snapshot.recovery_schema
    if recovery_schema:
        schema = json.loads(recovery_schema)
        if not isinstance(schema, dict):
            if __package__:
                from .kernel_working_set_recovery import RecoveryRouteUnavailable
            else:
                from kernel_working_set_recovery import RecoveryRouteUnavailable
            raise RecoveryRouteUnavailable("frozen read schema is malformed")
        recovery_schema = json.dumps(schema, sort_keys=True).encode()
    elif snapshot.recovery_allowed and snapshot.recovery_owner_allowed:
        if __package__:
            from .kernel_working_set_recovery import _schema
        else:
            from kernel_working_set_recovery import _schema
        recovery_schema = json.dumps(_schema(snapshot), sort_keys=True).encode()
    else:
        recovery_schema = b"{}"
    messages = json.loads(snapshot.fixed_body)["messages"]
    boundary = _insertion_index(snapshot, messages)
    pressure = snapshot.hero_source_evidence and (
        bool(snapshot.degrade_due_keys) or len(snapshot.fixed_body) > snapshot.byte_cap
        or snapshot.omission_notice)
    groups = _envelope_body_groups(
        snapshot.fixed_body, boundary, snapshot.recovery_allowed and snapshot.recovery_owner_allowed,
        recovery_schema, snapshot.truth_message_indexes,
        snapshot.grep_result_digests, config_provenance_enabled(), pressure,
        snapshot.hero_source_evidence)
    variants = tuple(tuple(replace(snapshot, fixed_body=body) for body in group) for group in groups)
    base = base_of(snapshot)
    if base is not None:
        # Identity-only siblings share every envelope's trial bytes.
        for derived, origin in zip(variants, _envelope_variant_groups(base), strict=True):
            for derived_variant, origin_variant in zip(derived, origin, strict=True):
                alias(derived_variant, origin_variant)
    return variants


@frozen
def _envelope_variants(snapshot: PreparationSnapshot) -> tuple[PreparationSnapshot, ...]:
    return tuple(variant for group in _envelope_variant_groups(snapshot) for variant in group)


def _layout_candidates(snapshot: PreparationSnapshot, modes: Mapping[str, core.Mode]
                       ) -> list[RenderedCandidate]:
    candidates, errors = [], []
    for layout in snapshot.layouts:
        try:
            candidates.append(trial_render(snapshot, modes, layout, preview_assignment))
        except ValueError as error:
            if _is_recovery_route_unavailable(error):
                raise
            errors.append(error)
    if not candidates:
        raise ValueError("no applicable complete-candidate layout") from (errors[0] if errors else None)
    return candidates


def _best_render(snapshot: PreparationSnapshot, modes: Mapping[str, core.Mode]) -> RenderedCandidate:
    cache = _ACTIVE.get()
    assignment = tuple(sorted((key, mode.name) for key, mode in modes.items()))
    cache_key = (_best_render, id(snapshot), assignment)
    if cache is not None and cache_key in cache.renders:
        cache.renders.move_to_end(cache_key)
        return cache.renders[cache_key]
    candidates = (candidate for variant in _envelope_variants(snapshot)
                  for candidate in _layout_candidates(variant, modes))
    result = min(candidates, key=lambda candidate: len(candidate.wire))
    if cache is not None:
        cache.references[id(snapshot)] = snapshot
        cache.renders[cache_key] = result
        cache.render_bytes += len(result.wire)
        while len(cache.renders) > MAX_RENDERS or cache.render_bytes > MAX_RENDER_BYTES:
            _, removed = cache.renders.popitem(last=False)
            cache.render_bytes -= len(removed.wire)
    return result


def enable_overcap_degradation(snapshot: PreparationSnapshot, *, measured_pressure: bool = False,
                               extend_existing: bool = False
                               ) -> PreparationSnapshot:
    """Open source paging when the richest assignment exceeds an admitted limit.

    Byte pressure is priced against the richest complete request. Exact token
    pressure can also open paging after a measured candidate proves it needs
    less source content. Fitting requests keep the same source mode domain.
    """
    if __package__:
        from .kernel_working_set_render import _fixed_tool_carrier, _unit_active, domain
    else:
        from kernel_working_set_render import _fixed_tool_carrier, _unit_active, domain

    messages = json.loads(snapshot.fixed_body)["messages"]
    unit_active = _unit_active()
    pageable = tuple(
        slot for slot in snapshot.sources
        if slot.state == "DUE"
        or (slot.state in {"RESIDENT", "DEGRADED"}
            and _fixed_tool_carrier(messages, slot.page) is not None)
        or (slot.state in {"CLOSURE", "PLAN"} and not unit_active
            and domain(snapshot, slot) == (core.FULL,))
    )
    if (snapshot.degrade_due_keys and not extend_existing) or not pageable:
        return snapshot
    # The fixed envelope may already consume most of the cap, so payload-size
    # thresholds miss small pages that still push the complete request over.
    # Price the exact richest wire before deciding whether to open degradation.
    slots = tuple(propose_slots(snapshot))
    richest = {slot.key: slot.richest_first[0][0] for slot in slots}
    # The richer envelope is the comparison point even if stripping tool
    # descriptions would buy back enough bytes to fit all the source.
    if not measured_pressure and len(_best_render(snapshot, richest).wire) <= snapshot.byte_cap:
        return snapshot
    keys = list(snapshot.degrade_due_keys)
    for source in pageable:
        if source.key in keys:
            continue
        try:
            _degradation_arguments(snapshot, source)
        except (ValueError, TypeError, KeyError):
            continue
        keys.append(source.key)
    return (replace(snapshot, degrade_due_keys=tuple(keys))
            if len(keys) != len(snapshot.degrade_due_keys) else snapshot)


@transaction
def richest_release_candidate(snapshot: PreparationSnapshot) -> RenderedCandidate:
    """Render the original envelope with the richest legal source assignment."""
    modes = {slot.key: slot.richest_first[0][0] for slot in propose_slots(snapshot)}
    candidate = materialize(min(_layout_candidates(snapshot, modes),
                                key=lambda value: len(value.wire)))
    verify_certificate(candidate.wire, candidate.certificate)
    return candidate


@transaction
def render_fixed_assignment(snapshot: PreparationSnapshot, *,
                            assignment: tuple[tuple[str, str], ...],
                            layout: str) -> RenderedCandidate:
    modes_by_slot = {slot.key: {mode.name: mode for mode, _ in slot.allowed}
                     for slot in propose_slots(snapshot)}
    modes = {key: modes_by_slot[key][name] for key, name in assignment}
    if len(modes) != len(assignment):
        raise ValueError("duplicate source mode in fixed assignment")
    candidate = render_assignment(snapshot, modes, layout)
    verify_certificate(candidate.wire, candidate.certificate)
    return candidate


def _preferred_render(snapshot: PreparationSnapshot, modes: Mapping[str, core.Mode],
                      cap: int) -> RenderedCandidate | None:
    for group in _envelope_variant_groups(snapshot):
        candidates = (min(_layout_candidates(variant, modes), key=lambda value: len(value.wire))
                      for variant in group)
        # A pair uses the same history and source assignment. Prefer the
        # largest fitting request, with the full inventory first on a tie.
        fitting = max((candidate for candidate in candidates if len(candidate.wire) <= cap),
                      key=lambda candidate: len(candidate.wire), default=None)
        if fitting is not None:
            return fitting
    return None


def grow_degraded_pages(snapshot, candidate, cap, *,
                        qualify: Callable[[RenderedCandidate], RenderedCandidate | None] | None = None):
    """Spend spare wire capacity on lexicographically largest captured prefixes.

    Compare complete wire sizes across envelopes. At whole-line boundaries
    the cursor column is zero. A route inside the next line adds a column,
    and both that column and the escaped source grow monotonically there.
    Searching those families separately avoids a cost dip at a line break.
    The optional qualifier binds each accepted proposal to its measured limits.
    """
    selected = materialize(candidate)
    modes = {key: {"FULL": core.FULL, "DEGRADED": core.DEGRADED,
                   "DEFERRED": core.DEFERRED}[mode]
             for key, mode in selected.certificate.assignment}
    excerpts = {}
    shown_pages = {slot.page for slot in snapshot.sources if modes[slot.key] == core.FULL}
    ordered = sorted(snapshot.sources, key=lambda s: (s.state != "DUE", s.admission_ordinal, s.key))
    pages = []

    def price(slot, count):
        trial = replace(snapshot, degrade_excerpts=tuple({**excerpts, slot.key: count}.items()))
        try:
            _degradation_arguments(trial, slot)
        except ValueError as error:
            if _is_recovery_route_unavailable(error):
                return None
            raise
        rendered = _best_render(trial, modes)
        if len(rendered.wire) > cap:
            return None
        return qualify(materialize(rendered)) if qualify is not None else rendered

    # Reserve source progress for every distinct page before growing the
    # first one. A prefix in an earlier batch result cannot pay for a sibling.
    for slot in ordered:
        if modes[slot.key] != core.DEGRADED or len(slot.payload) < 2 or slot.page in shown_pages:
            continue
        shown_pages.add(slot.page)
        pages.append(slot)
        if (trial := price(slot, 1)) is not None:
            selected = trial
            excerpts[slot.key] = 1

    for slot in pages:
        best, trial = largest_source_prefix(
            slot.payload, lambda count: price(slot, count), floor=excerpts.get(slot.key, 0))
        if trial is not None:
            selected = trial
        if best:
            excerpts[slot.key] = best
    return selected


def largest_source_prefix(payload, price, *, floor=0):
    """Search line boundaries and then columns, whose wire costs grow separately."""
    ends = [0]
    for line in payload.splitlines(keepends=True):
        ends.append(ends[-1] + len(line))
    best, candidate = floor, None
    low, high = 1, len(ends) - 2
    while low <= high:
        middle = (low + high) // 2
        if (trial := price(ends[middle])) is not None:
            if ends[middle] >= best:
                best, candidate = ends[middle], trial
            low = middle + 1
        else:
            high = middle - 1
    next_end = ends[bisect_right(ends, best)]
    low, high = best + 1, next_end - 1
    while low <= high:
        middle = (low + high) // 2
        if (trial := price(middle)) is not None:
            best, candidate, low = middle, trial, middle + 1
        else:
            high = middle - 1
    return best, candidate


def _minimum_completion(snapshot: PreparationSnapshot, slots: tuple[core.Slot, ...]
                        ) -> tuple[dict[str, core.Mode], RenderedCandidate]:
    """The deterministic minimum policy completion, before fidelity decisions.

    Start from measured marginal minima. Re-price the whole body, including
    simultaneous equivalent carriers: two FULL witnesses may share bytes even
    when neither independent marginal would choose FULL. A coordinate descent
    then corrects count/index-dependent minima. This is the declared policy
    floor, not an exhaustive global optimization over every Cartesian choice.
    """
    cache = _ACTIVE.get()
    memo = ("minimum_completion", family(snapshot), id(slots))
    if cache is not None and memo in cache.values:
        # The descent decides on wire lengths only, which an identity-only
        # sibling snapshot cannot change; re-render the floor it reached.
        modes = dict(cache.values[memo])
        return modes, materialize(_best_render(snapshot, modes))
    modes = {slot.key: min(slot.allowed, key=lambda entry: (entry[1], -entry[0].rank))[0]
             for slot in slots}
    candidate = _best_render(snapshot, modes)
    # Removing the last omission can remove a shared notice/summary shell.
    # That simultaneous improvement is invisible to independent marginals.
    rich = {slot.key: slot.richest_first[0][0] for slot in slots}
    if rich != modes:
        rich_candidate = _best_render(snapshot, rich)
        if len(rich_candidate.wire) < len(candidate.wire):
            modes, candidate = rich, rich_candidate
    groups: dict[tuple[object, ...], list[str]] = {}
    by_key = {slot.key: slot for slot in slots}
    for source in snapshot.sources:
        groups.setdefault((source.identity, source.page), []).append(source.key)
    decisions = [tuple(keys) for keys in groups.values() if len(keys) > 1]
    path_groups: dict[str, list[str]] = {}
    for source in snapshot.sources:
        path_groups.setdefault(source.identity.path, []).append(source.key)
    decisions.extend(tuple(keys) for keys in path_groups.values() if len(keys) > 1)
    decisions.extend((slot.key,) for slot in slots)
    # Strictly decreasing wire lengths prevent cycles. The finite pass bound
    # also bounds work for hostile snapshots with unusually coupled sections.
    for _pass in range(len(slots) + 1):
        changed = False
        for keys in decisions:
            common = {mode for mode, _ in by_key[keys[0]].allowed}
            for key in keys[1:]:
                common.intersection_update(mode for mode, _ in by_key[key].allowed)
            for mode in sorted(common, key=lambda value: value.rank, reverse=True):
                # The selected complete wire already prices this assignment.
                # Re-rendering it can evict useful trials from the bounded cache
                # and repeats every envelope/layout even for FULL-only debt.
                if all(modes[key] == mode for key in keys):
                    continue
                trial_modes = {**modes, **dict.fromkeys(keys, mode)}
                trial = _best_render(snapshot, trial_modes)
                if len(trial.wire) < len(candidate.wire):
                    modes, candidate, changed = trial_modes, trial, True
        if not changed:
            break
    if cache is not None:
        cache.references[id(slots)] = slots
        cache.values[memo] = dict(modes)
    return modes, materialize(candidate)


def _floor_check(slots: tuple[core.Slot, ...], minimum: Mapping[str, core.Mode],
                 floor: RenderedCandidate, cap: int) -> core.Assignment | core.Blocked:
    # Every minimum payload and its dependent bytes are already in the frozen
    # floor wire. Singleton domains carry zero additional bytes, avoiding any
    # double counting of shared carriers or aggregate sections.
    floor_slots = tuple(replace(slot, domain=((minimum[slot.key], 0),)) for slot in slots)
    return core.solve(floor_slots, fixed_bytes=len(floor.wire), cap=cap)


def _mandatory_lower_bound(snapshot: PreparationSnapshot, slots: tuple[core.Slot, ...]) -> bytes:
    """Serialize only fragments every legal layout must physically preserve.

    The coupled policy minimum is not a Cartesian impossibility proof. Omit
    mutable frames, tails and all optional carriers from this independent bound.
    Stable system/task rows and canonical F-only source payloads survive
    both supported layouts. Omit native exchange shells and derived source
    facts so even a bounded variant cannot be mistaken for mandatory bytes.
    """
    if slots and all(tuple(mode for mode, _ in slot.allowed) == (core.FULL,)
                     for slot in slots):
        # No slot has an authorized smaller mode. The smallest complete FULL
        # rendering across supported layouts is therefore a lower bound on
        # every legal request for this snapshot. Price the supported compact
        # tool surface too, so this proof cannot preempt that retry.
        full = {slot.key: core.FULL for slot in slots}
        candidates = [_best_render(snapshot, full)]
        compact = compact_menu_snapshot(snapshot)
        if compact is not snapshot:
            candidates.append(_best_render(compact, full))
        return min(candidates, key=lambda candidate: len(candidate.wire)).wire
    if __package__:
        from .kernel_working_set_render import _fixed_tool_carrier, _fixed_tool_carriers, _insertion_index
        from .kernel_working_set_render import _normalize
    else:
        from kernel_working_set_render import _fixed_tool_carrier, _fixed_tool_carriers, _insertion_index
        from kernel_working_set_render import _normalize

    if __package__:
        from .kernel_capacity_retry import compact_tool_prose
    else:
        from kernel_capacity_retry import compact_tool_prose

    body = json.loads(snapshot.fixed_body)
    # Tool prose is a wire representation choice. Only the shorter surface
    # can contribute to a mandatory-byte bound, regardless of the cap.
    compact = {"tools": json.loads(snapshot.fixed_body).get("tools")}
    compact_tool_prose(compact)
    if len(json.dumps(compact["tools"])) < len(json.dumps(body.get("tools"))):
        body["tools"] = compact["tools"]
    rows = body["messages"]
    boundary = _insertion_index(snapshot, rows)
    mandatory = {slot.key for slot in slots if tuple(mode for mode, _ in slot.allowed) == (core.FULL,)}
    reducible = {index for slot in snapshot.sources if slot.key not in mandatory
                 for index in _fixed_tool_carriers(rows, slot.page)}
    call_names = {call.get("id"): call.get("function", {}).get("name")
                  for row in rows if row.get("role") == "assistant"
                  for call in row.get("tool_calls") or ()}
    messages = []
    for index, row in enumerate(rows):
        role = row.get("role")
        text = row.get("content")
        if role in {"system", "developer"}:
            messages.append(row)
        elif (role == "user" and index not in snapshot.truth_message_indexes
              and (index >= boundary or isinstance(text, str) and text.startswith(_HOST_USER_PREFIXES))):
            messages.append(row)
        elif (role == "tool" and index not in reducible
              and call_names.get(row.get("tool_call_id")) not in (*EXECUTION_TOOLS, "grep")):
            messages.append(row)
    def can_share_closure_payload(source):
        if not snapshot.degrade_due_keys or source.state not in {"CLOSURE", "PLAN"}:
            return False
        identity = source.identity
        # A closure span can reuse a FULL carrier at the same revision. Its
        # payload then has no independent mandatory cost, even if the larger
        # carrier itself is optional in another assignment.
        return any(other.key != source.key and other.identity.path == identity.path
                   and other.identity.revision == identity.revision
                   and other.identity.first_line <= identity.first_line
                   and other.identity.last_line >= identity.last_line
                   for other in snapshot.sources)

    payloads = dict.fromkeys(slot.payload for slot in snapshot.sources if slot.key in mandatory
                             and _fixed_tool_carrier(rows, slot.page) is None
                             and not can_share_closure_payload(slot))
    messages.extend({"role": "user", "content": payload} for payload in payloads)
    body["messages"] = messages
    return json.dumps(_normalize(body, snapshot)).encode()


def mandatory_bytes(snapshot: PreparationSnapshot) -> bytes:
    """Return the single allocator bound used for mandatory-envelope proofs."""
    slots = tuple(propose_slots(snapshot))
    _minimum, floor = _minimum_completion(snapshot, slots)
    return allocator_mandatory_bytes(snapshot, slots, floor)


def allocator_mandatory_bytes(snapshot: PreparationSnapshot,
                              slots: tuple[core.Slot, ...],
                              floor: RenderedCandidate) -> bytes:
    """Bind impossibility proof bytes to the most compact frozen envelope."""
    if all(len(slot.allowed) == 1 for slot in slots):
        compact = compact_menu_snapshot(snapshot)
        if compact is snapshot:
            return floor.wire
        modes = {slot.key: slot.allowed[0][0] for slot in slots}
        return min((floor.wire, _best_render(compact, modes).wire), key=len)
    compact = min(_envelope_variants(snapshot), key=lambda variant: len(variant.fixed_body))
    return _mandatory_lower_bound(compact, slots)


def _extreme_completion(snapshot, slots):
    """Price both extremes when coupled costs defeat the local minimum."""
    assignments = (
        {slot.key: slot.richest_first[choice][0] for slot in slots}
        for choice in (0, -1)
    )
    return min(((modes, _best_render(snapshot, modes)) for modes in assignments),
               key=lambda value: len(value[1].wire))


def _single_choice_completion(snapshot, slots):
    """Price every assignment when at most one source has a choice of modes."""
    fixed = {slot.key: slot.allowed[0][0] for slot in slots if len(slot.allowed) == 1}
    choices = [slot for slot in slots if len(slot.allowed) > 1]
    if len(choices) > 1:
        return None
    assignments = (fixed,) if not choices else (
        {**fixed, choices[0].key: mode} for mode, _ in choices[0].allowed)
    modes, candidate = min(((modes, _best_render(snapshot, modes)) for modes in assignments),
                           key=lambda item: len(item[1].wire))
    return modes, materialize(candidate)


def _completion_floor(snapshot, slots):
    minimum, floor = _minimum_completion(snapshot, slots)
    exact = _single_choice_completion(snapshot, slots)
    if exact is not None and len(exact[1].wire) < len(floor.wire):
        return exact[0], exact[1], True
    return minimum, floor, exact is not None


def _completion_floor_with_parent(snapshot, slots, parent_snapshot):
    minimum, floor, exact = _completion_floor(snapshot, slots)
    if snapshot is parent_snapshot:
        return minimum, floor, exact

    # Degradation can make every due slot cheaper in isolation while its
    # combined notices make the complete wire larger. Keep the parent's
    # already-certified minimum as an incumbent when it remains legal in the
    # expanded domains; coordinate descent is not a global minimum proof.
    parent_slots = tuple(propose_slots(parent_snapshot))
    parent_minimum, parent_floor = _minimum_completion(parent_snapshot, parent_slots)
    domains = {slot.key: {mode for mode, _cost in slot.allowed} for slot in slots}
    if (set(parent_minimum) == set(domains)
            and all(parent_minimum[key] in modes for key, modes in domains.items())
            and len(parent_floor.wire) < len(floor.wire)):
        return parent_minimum, parent_floor, False
    return minimum, floor, exact


def _choose_slot(snapshot: PreparationSnapshot, slot: core.Slot,
                 completion: Mapping[str, core.Mode], cap: int,
                 *, carried_prefix: bool) -> tuple[core.Mode, RenderedCandidate] | None:
    candidates = {mode: _best_render(snapshot, {**completion, slot.key: mode})
                  for mode, _cost in slot.allowed}
    minimum_bytes = min(len(candidate.wire) for candidate in candidates.values())
    priced = replace(slot,
        domain=tuple((mode, len(candidate.wire) - minimum_bytes)
                     for mode, candidate in candidates.items()),
        priority_tier=(slot.priority_tier if carried_prefix else core.PriorityTier.OPTIONAL),
        previous_mode=(slot.previous_mode if carried_prefix else None))
    selected = core.solve((priced,), fixed_bytes=minimum_bytes, cap=cap)
    if isinstance(selected, core.Blocked):
        return None
    mode = selected.modes[slot.key]
    return mode, candidates[mode]


def _solve_bytes(snapshot: PreparationSnapshot, slots: tuple[core.Slot, ...],
                 minimum: Mapping[str, core.Mode], floor: RenderedCandidate,
                 cap: int, *, linked_keep_first: Sequence[str] = ()) -> RenderedCandidate | None:
    if isinstance(_floor_check(slots, minimum, floor, cap), core.Blocked):
        return None
    modes = dict(minimum)
    linked, _hidden = core.cap_linked_keep_first(
        slots, linked_keep_first, source_budget_bytes=max(0, cap - len(floor.wire)))
    fresh, protected, carried, optional = core.priority_groups(
        slots, linked_keep_first=linked)
    for slot in (*fresh, *protected):
        choice = _choose_slot(snapshot, slot, modes, cap, carried_prefix=True)
        if choice is None:
            return None
        modes[slot.key] = choice[0]
    tail = list(optional)
    for index, slot in enumerate(carried):
        choice = _choose_slot(snapshot, slot, modes, cap, carried_prefix=True)
        if choice is None:
            return None
        if choice[0] != slot.previous_mode:
            tail.extend(carried[index:])
            break
        modes[slot.key] = choice[0]
    # Re-tier copies only for ordering; the original carried slots retain their
    # previous-mode domain cap when the optional tail is allocated.
    optional_tail = tuple(
        replace(slot, priority_tier=core.PriorityTier.OPTIONAL) for slot in tail
    )
    _, _, _, ordered_tail = core.priority_groups(
        optional_tail, linked_keep_first=linked)
    tail_by_key = {slot.key: slot for slot in tail}
    for ranked_slot in ordered_tail:
        slot = tail_by_key[ranked_slot.key]
        choice = _choose_slot(snapshot, slot, modes, cap, carried_prefix=False)
        if choice is None:
            return None
        modes[slot.key] = choice[0]
    return _preferred_render(snapshot, modes, cap)


def _offline_measure(snapshot: PreparationSnapshot, wire: bytes) -> Measurement:
    from kernel_context import token_estimate

    ratio = snapshot.bytes_per_token
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("invalid frozen calibration ratio")
    body = json.loads(wire)
    # Preserve the legacy unconfigured frame counter's interpretation; this
    # estimate must not masquerade as a tokenizer's prompt measurement.
    return Measurement(math.ceil(len(wire) / ratio), token_estimate(body),
                       "calibrated_bytes", snapshot.tokenizer_identity)


def _violations(snapshot: PreparationSnapshot, candidate: RenderedCandidate,
                measured: Measurement) -> tuple[str, ...]:
    if __package__:
        from .kernel_request_measurement import prompt_capacity_failed
    else:
        from kernel_request_measurement import prompt_capacity_failed

    failed = []
    if len(candidate.wire) > snapshot.byte_cap:
        failed.append("serialized_bytes")
    if measured.method == "verified_byte_bound":
        failed.append("token_count_unavailable")
    elif (prompt_capacity_failed(measured.prompt_tokens, snapshot.prompt_limit, measured.method)
          or ((snapshot.source_first or measured.provider_usage_calibrated)
              and measured.prompt_tokens > snapshot.prompt_limit)):
        failed.append("prompt_tokens")
    if snapshot.frame_limit is not None and measured.frame_tokens > snapshot.frame_limit:
        failed.append("frame_tokens")
    body = json.loads(candidate.wire)
    output_tokens = body.get("max_completion_tokens", body.get("max_tokens", 0))
    if type(output_tokens) is not int or output_tokens < 0:
        failed.append("output_allocation")
    elif (snapshot.context_limit is not None and snapshot.expected_output_tokens is None
          and measured.method not in {"calibrated_bytes", "verified_byte_bound"}
          and measured.prompt_tokens + output_tokens + snapshot.output_reserve
              + snapshot.safety_reserve > snapshot.context_limit):
        failed.append("context_tokens")
    if not measured.protected_capacity_valid:
        failed.append("protected_capacity")
    return tuple(failed)


def recovery_exact_cap(rendered: RenderedCandidate, ceilings: ByteCeilings) -> int:
    if __package__:
        from .kernel_request_budget import FREE_STAGE, _lean_request_limits
    else:
        from kernel_request_budget import FREE_STAGE, _lean_request_limits

    body = json.loads(rendered.wire)
    exact_envelope, _ = _lean_request_limits(body, FREE_STAGE, exact_tokenizer=True)
    cap = ceilings.exact_cap(exact_envelope)
    if "calibrated" not in ceilings.binding_sources(ceilings.release_cap):
        cap = min(cap, ceilings.release_cap)
    return cap


def qualify_recovery_candidate(rendered: RenderedCandidate, *, ceilings: ByteCeilings,
                               measure: Measure, require_exact: bool,
                               floor_bytes: int) -> PreparedCandidate | None:
    if __package__:
        from .kernel_request_budget import FREE_STAGE, _lean_request_limits
        from .kernel_stateframe_capacity import within_protected_capacity
    else:
        from kernel_request_budget import FREE_STAGE, _lean_request_limits
        from kernel_stateframe_capacity import within_protected_capacity

    certificate = rendered.certificate
    snapshot = certificate.snapshot
    body = json.loads(rendered.wire)
    exact_cap = recovery_exact_cap(rendered, ceilings)
    if len(rendered.wire) > max(exact_cap, 0 if require_exact else ceilings.release_cap):
        return None
    verify_certificate(rendered.wire, certificate)
    # A changing identity invalidates its count, including any cache effects.
    # The existing measurement budget bounds work on this proposal only.
    for _ in range(MAX_MEASUREMENTS):
        raw = measure(rendered.wire)
        measured = raw if isinstance(raw, Measurement) else Measurement(*raw)
        if measured.method != "tokenizer_identity_changed":
            break
    else:
        return None
    exact = measured.method == "tokenize" and bool(measured.tokenizer_identity)
    if (not measured.contract_valid
            or (not exact and (require_exact or measured.method != "calibrated_bytes"))):
        return None
    cap = exact_cap if exact else ceilings.release_cap
    _, prompt = _lean_request_limits(body, FREE_STAGE, exact_tokenizer=exact)
    rebound = replace(snapshot, byte_cap=cap, tokenizer_identity=measured.tokenizer_identity)
    limits = replace(rebound, prompt_limit=min(snapshot.prompt_limit, prompt))
    if (_violations(limits, rendered, measured)
            or not within_protected_capacity(body, exact_tokenizer=exact)):
        return None
    candidate = render_fixed_assignment(rebound, assignment=certificate.assignment,
                                        layout=certificate.layout)
    if (candidate.wire != rendered.wire
            or candidate.certificate.body_sha256 != certificate.body_sha256):
        return None
    trial = Trial(candidate.certificate.assignment_digest, certificate.body_sha256,
                  len(candidate.wire), measured, ())
    selected = dict(certificate.assignment)
    fits_rich = all(selected[slot.key] == slot.richest_first[0][0].name
                    for slot in propose_slots(rebound))
    return PreparedCandidate(candidate, measured, floor_bytes, cap, (trial,), fits_rich)

def _matches_verified_floor(candidate, floor: RenderedCandidate) -> bool:
    """Reuse the already verified floor when search selects the same candidate."""
    if candidate is floor:
        return True
    if getattr(candidate, "wire", None) != floor.wire:
        return False
    certificate = floor.certificate
    candidate_snapshot = getattr(candidate, "snapshot", None)
    assignment = getattr(candidate, "assignment", None)
    if candidate_snapshot is not certificate.snapshot or not isinstance(assignment, tuple):
        return False
    if any(not isinstance(pair, tuple) or len(pair) != 2
           or not isinstance(pair[0], str) or not isinstance(pair[1], core.Mode)
           for pair in assignment):
        return False
    selected = tuple(sorted((key, mode.name) for key, mode in assignment))
    return (selected == certificate.assignment
            and getattr(candidate, "layout", "plain") == certificate.layout)


def unshown_linked_files(
    certificate: AssignmentCertificate, links: Sequence[str],
) -> tuple[str, ...]:
    """Report missing source from the chosen wire, independent of link priority."""
    if not links:
        return ()
    shown = {key for witness in certificate.witnesses
             if witness.mode == "FULL" or witness.payload_start is not None
             for key in (witness.slot_id, witness.receipt_identity.path)}
    shown.update(key for page in certificate.page_witnesses
                 for key in (page.parent_slot_id, page.path))
    return tuple(link for link in dict.fromkeys(links) if link not in shown)


def without_working_notes(snapshot: PreparationSnapshot) -> PreparationSnapshot:
    body = json.loads(snapshot.fixed_body)
    messages = body["messages"]
    keep = [index for index, message in enumerate(messages) if not is_working_note(message)]
    if len(keep) == len(messages):
        return snapshot
    body["messages"] = [messages[index] for index in keep]
    return replace(snapshot, fixed_body=json.dumps(body).encode(),
                   insertion_index=(None if snapshot.insertion_index is None else
                                    sum(index < snapshot.insertion_index for index in keep)),
                   truth_message_indexes=tuple(new for new, old in enumerate(keep)
                                               if old in snapshot.truth_message_indexes))



def _restored_shell_content(delivery, content: str) -> str | None:
    """Recognize the exact legacy truncation and retain its delivered progress."""
    from kernel_execution_reply_budget import _parts

    if content.endswith((delivery.tail, delivery.tail + "\n")) or _EXECUTION_MARKER in delivery.original:
        return None
    head, output, _, prior_omitted = _parts(delivery.original, "shell")
    if head != delivery.head:
        return None
    for allowance in EXCHANGE_ALLOWANCES:
        if len(output) <= max(allowance, 512):
            continue
        left, right, omitted = _excerpt(output, allowance)
        marker = _execution_delivery_marker(delivery.call_id, delivery.original, omitted, prior_omitted)
        if content != head + left + marker + right + "\n" or not delivery.tail.endswith(right):
            continue
        if not delivery.output.startswith(left):
            # All process bytes already reached the left slice. The original
            # observation preserves those bytes and the complete host suffix.
            return delivery.original
        missing = len(delivery.output.encode()) - len(left.encode())
        if not missing:
            return delivery.original
        marker = _execution_delivery_marker(delivery.call_id, delivery.original, missing,
                                            delivery.omitted_bytes)
        return head + left + marker + "\n" + delivery.tail
    return None


def _preserve_shell_effects(prepared: PreparedCandidate, measure: Measure | None) -> PreparedCandidate:
    """Offer one exact re-render of a clipped shell record after ordinary admission.

    The chosen layout, source assignment and all other wire fields must stay
    identical. The original complete candidate remains the fallback if the
    additional genuine evidence cannot fit the same signed limits.
    """
    from kernel_execution_reply_budget import shell_delivery_row

    certificate = prepared.rendered.certificate
    snapshot = certificate.snapshot
    if not snapshot.shell_deliveries or len(prepared.trials) >= MAX_MEASUREMENTS:
        return prepared
    fixed = json.loads(snapshot.fixed_body)
    expected = json.loads(prepared.wire)
    changed = False
    for delivery in snapshot.shell_deliveries:
        bound = shell_delivery_row(fixed["messages"], delivery.call_id)
        wire_bound = shell_delivery_row(expected["messages"], delivery.call_id)
        if bound is None or wire_bound is None:
            continue
        row, arguments = bound
        wire_row, wire_arguments = wire_bound
        if (row["content"] != wire_row["content"] or arguments != wire_arguments
                or hashlib.sha256(arguments).hexdigest() != delivery.arguments_sha256):
            continue
        content = _restored_shell_content(delivery, row["content"])
        if content is None:
            continue
        row["content"] = wire_row["content"] = content
        changed = True
    if not changed:
        return prepared
    expected_wire = json.dumps(expected).encode()
    if len(expected_wire) > min(snapshot.byte_cap, prepared.cap):
        return prepared
    try:
        rendered = render_fixed_assignment(replace(snapshot, fixed_body=json.dumps(fixed).encode()),
                                           assignment=certificate.assignment, layout=certificate.layout)
        if rendered.wire != expected_wire:
            return prepared
        raw = measure(rendered.wire) if measure is not None else _offline_measure(snapshot, rendered.wire)
        measured = raw if isinstance(raw, Measurement) else Measurement(*raw)
        if (not measured.contract_valid or measured.method != prepared.measurement.method
                or measured.tokenizer_identity != prepared.measurement.tokenizer_identity
                or measured.provider_usage_calibrated != prepared.measurement.provider_usage_calibrated
                or _violations(snapshot, rendered, measured)):
            return prepared
    except (ValueError, TypeError, KeyError, OSError):
        return prepared
    trial = Trial(rendered.certificate.assignment_digest, rendered.certificate.body_sha256,
                  len(rendered.wire), measured, ())
    return replace(prepared, rendered=rendered, measurement=measured, trials=(*prepared.trials, trial))


@transaction
def prepare_candidate(snapshot: PreparationSnapshot, *, measure: Measure | None = None,
                      linked_keep_first: Sequence[str] = ()
                      ) -> PreparedCandidate | Blocked:
    """Keep admitted reads and verified shell effects on the next fitted wire."""
    result = _prepare_with_menu(snapshot, measure=measure, linked_keep_first=linked_keep_first)
    return _preserve_shell_effects(result, measure) if isinstance(result, PreparedCandidate) else result


def _prepare_with_menu(snapshot: PreparationSnapshot, *, measure: Measure | None,
                       linked_keep_first: Sequence[str]) -> PreparedCandidate | Blocked:
    result = _prepare_candidate(snapshot, measure=measure, linked_keep_first=linked_keep_first)
    if isinstance(result, Blocked) or not result.fits_without_degrade:
        stripped = without_working_notes(snapshot)
        if stripped is not snapshot:
            return _prepare_with_menu(stripped, measure=measure, linked_keep_first=linked_keep_first)
    fresh = {slot.key for slot in snapshot.sources if slot.state == "DUE" and slot.capture_ids}

    def full_captures(candidate: PreparedCandidate) -> set[str]:
        return {key for key, mode in candidate.rendered.certificate.assignment
                if key in fresh and mode == "FULL"}

    if isinstance(result, PreparedCandidate):
        if full_captures(result) == fresh:
            return result
    elif (result.reason not in {ReasonCode.FLOOR_INFEASIBLE, ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED,
                                ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED}
            and result.detail != "no certified layout found above the mandatory lower bound"):
        return result
    compact = compact_menu_snapshot(snapshot)
    if compact is snapshot:
        return result
    # Reprice against the same full schemas. A compact menu must preserve all
    # previously carried fresh reads and restore at least one more.
    retried = _prepare_candidate(compact, measure=measure, linked_keep_first=linked_keep_first)
    if isinstance(result, PreparedCandidate):
        if not isinstance(retried, PreparedCandidate):
            return result
        if not full_captures(retried) > full_captures(result):
            return result
    return replace(retried, trials=result.trials + retried.trials)


def compact_menu_snapshot(snapshot: PreparationSnapshot) -> PreparationSnapshot:
    if __package__:
        from .kernel_capacity_retry import compact_tool_prose
    else:
        from kernel_capacity_retry import compact_tool_prose

    body = json.loads(snapshot.fixed_body)
    original = json.dumps(body.get("tools"))
    compact_tool_prose(body)
    if len(json.dumps(body.get("tools"))) >= len(original):
        return snapshot
    return replace(snapshot, fixed_body=json.dumps(body).encode())


def _prepare_candidate(snapshot: PreparationSnapshot, *, measure: Measure | None,
                       linked_keep_first: Sequence[str] = ()
                       ) -> PreparedCandidate | Blocked:
    """Prepare candidates until one fits or the frozen search makes no progress.

    Every rejected measurement lowers the cap. The smallest complete body is
    measured when no new assignment remains. Tokenizer identity may change
    once; rebuilding never dispatches.
    """
    trials: list[Trial] = []
    floor: RenderedCandidate | None = None

    def blocked(reason: ReasonCode, candidate: RenderedCandidate | None = None,
                *, detail: str = "", proof: MandatoryEnvelopeProof | None = None) -> Blocked:
        value = candidate or floor
        return Blocked(reason, len(floor.wire) if floor is not None else 0,
            len(value.wire) if value is not None else 0, snapshot.byte_cap,
            value.section_breakdown if value is not None else (), tuple(trials), proof, detail,
            value.certificate.assignment_digest if value is not None else "")

    try:
        base_snapshot = snapshot
        snapshot = enable_overcap_degradation(snapshot)
        slots = tuple(propose_slots(snapshot))
        minimum, floor, exact_minimum = _completion_floor_with_parent(
            snapshot, slots, base_snapshot)
        verify_certificate(floor.wire, floor.certificate)
        if len(floor.wire) > snapshot.byte_cap:
            alternative, candidate = _extreme_completion(snapshot, slots)
            if len(candidate.wire) < len(floor.wire):
                minimum, floor = alternative, materialize(candidate)
                verify_certificate(floor.wire, floor.certificate)
            result = _floor_check(slots, minimum, floor, snapshot.byte_cap)
            if isinstance(result, core.Blocked):
                # Do not report an impossible request from one coordinate
                # descent alone. Use the shared allocator proof over the most
                # compact legal envelope, then the HERO exact one-slot floor.
                mandatory = allocator_mandatory_bytes(snapshot, slots, floor)
                if len(mandatory) > snapshot.byte_cap:
                    proof = MandatoryEnvelopeProof(mandatory, snapshot.byte_cap,
                                                   (("fixed", len(mandatory)),))
                    proof.validate()
                    return blocked(ReasonCode.FLOOR_INFEASIBLE, proof=proof)
                if measure is None:
                    recovered = prepare_reclaimed_candidate(snapshot, measure)
                    if recovered is not None:
                        return recovered
                if exact_minimum:
                    proof = MandatoryEnvelopeProof(floor.wire, snapshot.byte_cap,
                                                   (("fixed", len(floor.wire)),))
                    proof.validate()
                    return blocked(ReasonCode.FLOOR_INFEASIBLE, proof=proof)
                return blocked(ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED,
                               detail="policy minimum exceeds cap without an impossibility proof")
        byte_cap = snapshot.byte_cap
        rejected: set[str] = set()
        floor_measured = False
        identity = snapshot.tokenizer_identity
        identity_restarts = 0
        rich = {slot.key: slot.richest_first[0][0] for slot in slots}
        rich_assignment = tuple(sorted((key, mode.name) for key, mode in rich.items()))

        while True:
            candidate = _solve_bytes(
                snapshot, slots, minimum, floor, byte_cap,
                linked_keep_first=linked_keep_first)
            if candidate is not None and snapshot.degrade_due_keys:
                candidate = grow_degraded_pages(snapshot, candidate, byte_cap)
            digest = hashlib.sha256(candidate.wire).hexdigest() if candidate is not None else ""
            floor_digest = hashlib.sha256(floor.wire).hexdigest()
            if candidate is None:
                if floor_measured:
                    break
                candidate = floor
                digest = floor_digest
            elif digest in rejected:
                if floor_measured:
                    break
                candidate = floor
                digest = floor_digest
            if _matches_verified_floor(candidate, floor):
                candidate = floor
            else:
                candidate = materialize(candidate)
                verify_certificate(candidate.wire, candidate.certificate)
            raw = measure(candidate.wire) if measure is not None else _offline_measure(snapshot, candidate.wire)
            measured = raw if isinstance(raw, Measurement) else Measurement(*raw)
            failed = _violations(snapshot, candidate, measured)
            trials.append(Trial(candidate.certificate.assignment_digest, digest,
                                len(candidate.wire), measured, failed))
            if not measured.contract_valid:
                return blocked(ReasonCode.PREPARATION_CONTRACT_FAILURE, candidate,
                               detail="measurement/source contract failed")
            if measured.tokenizer_identity and identity and measured.tokenizer_identity != identity:
                identity_restarts += 1
                if identity_restarts > 1:
                    return blocked(ReasonCode.PREPARATION_CONTRACT_FAILURE, candidate,
                                   detail="tokenizer authority changed twice")
                identity = measured.tokenizer_identity
                previous_snapshot = snapshot
                snapshot = alias(replace(snapshot, tokenizer_identity=identity), snapshot)
                if base_snapshot is previous_snapshot:
                    base_snapshot = snapshot
                else:
                    base_snapshot = alias(replace(base_snapshot, tokenizer_identity=identity),
                                          base_snapshot)
                # Measurement authority is part of the frozen transaction.
                # Rebuild certificates even though the provider bytes do not
                # change when only the tokenizer identity changes.
                minimum, floor, _exact_minimum = _completion_floor_with_parent(
                    snapshot, slots, base_snapshot)
                verify_certificate(floor.wire, floor.certificate)
                rich_assignment = tuple(sorted((key, mode.name) for key, mode in rich.items()))
                rejected.clear()
                floor_measured = False
                byte_cap = snapshot.byte_cap
                continue
            identity = measured.tokenizer_identity or identity
            if identity and not snapshot.tokenizer_identity:
                previous_snapshot = snapshot
                snapshot = alias(replace(snapshot, tokenizer_identity=identity), snapshot)
                if base_snapshot is previous_snapshot:
                    base_snapshot = snapshot
                else:
                    base_snapshot = alias(replace(base_snapshot, tokenizer_identity=identity),
                                          base_snapshot)
                by_name = {mode.name: mode for slot in slots for mode, _cost in slot.allowed}
                selected = {key: by_name[name] for key, name in candidate.certificate.assignment}
                rebound = render_assignment(replace(candidate.certificate.snapshot,
                    tokenizer_identity=identity), selected, candidate.certificate.layout)
                if rebound.wire != candidate.wire:
                    return blocked(ReasonCode.PREPARATION_CONTRACT_FAILURE, candidate,
                                   detail="tokenizer binding changed provider bytes")
                candidate = rebound
                verify_certificate(candidate.wire, candidate.certificate)
                trials[-1] = replace(trials[-1], assignment_digest=candidate.certificate.assignment_digest)
                minimum, floor, _exact_minimum = _completion_floor_with_parent(
                    snapshot, slots, base_snapshot)
                rich_assignment = tuple(sorted((key, mode.name) for key, mode in rich.items()))
            floor_measured |= candidate.wire == floor.wire
            if not failed:
                hidden_links = unshown_linked_files(candidate.certificate, linked_keep_first)
                return PreparedCandidate(candidate, measured, len(floor.wire), snapshot.byte_cap,
                                         tuple(trials), candidate.certificate.assignment
                                         == rich_assignment, hidden_links)
            rejected.add(digest)
            ratios = [1.0]
            if measured.prompt_tokens > snapshot.prompt_limit:
                ratios.append(snapshot.prompt_limit / measured.prompt_tokens)
            if snapshot.frame_limit is not None and measured.frame_tokens > snapshot.frame_limit:
                ratios.append(snapshot.frame_limit / measured.frame_tokens)
            if (snapshot.context_limit is not None and snapshot.expected_output_tokens is None
                    and measured.prompt_tokens):
                body = json.loads(candidate.wire)
                output_tokens = body.get("max_completion_tokens", body.get("max_tokens", 0))
                if type(output_tokens) is int:
                    available = max(0, snapshot.context_limit - output_tokens
                                    - snapshot.output_reserve - snapshot.safety_reserve)
                    if measured.prompt_tokens > available:
                        ratios.append(available / measured.prompt_tokens)
            projected_cap = math.floor(len(candidate.wire) * min(ratios))
            if candidate.certificate.snapshot.degrade_excerpts and len(ratios) > 1:
                # The ratio also scales mandatory bytes, which cannot shrink.
                # Retain at least half the room above the floor for the next
                # page trial before falling back to the notice-only floor.
                projected_cap = max(projected_cap, (len(floor.wire) + len(candidate.wire)) // 2)
            byte_cap = min(byte_cap - 1, len(candidate.wire) - 1, projected_cap)
            if (measured.method == "tokenize"
                    and set(failed) & {"prompt_tokens", "context_tokens", "frame_tokens"}
                    and not snapshot.degrade_due_keys):
                replanned = enable_overcap_degradation(snapshot, measured_pressure=True)
                if replanned is not snapshot:
                    snapshot = replanned
                    slots = tuple(propose_slots(snapshot))
                    minimum, floor, _exact_minimum = _completion_floor_with_parent(
                        snapshot, slots, base_snapshot)
                    verify_certificate(floor.wire, floor.certificate)
                    rich = {slot.key: slot.richest_first[0][0] for slot in slots}
                    rich_assignment = tuple(sorted((key, mode.name) for key, mode in rich.items()))
                    rejected.clear()
                    floor_measured = False
        return blocked(ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED,
                       detail="all distinct complete candidates were measured without a fitting assignment")
    except (CertificateError, ValueError, TypeError, KeyError) as error:
        if isinstance(error, ValueError) and _is_recovery_route_unavailable(error):
            return blocked(ReasonCode.RECOVERY_ROUTE_UNAVAILABLE)
        # Diagnostics contain only an error type; a malformed provider body or
        # capture can contain secrets and must never be copied into the journal.
        return blocked(ReasonCode.PREPARATION_CONTRACT_FAILURE, detail=type(error).__name__)


allocate = prepare_candidate
