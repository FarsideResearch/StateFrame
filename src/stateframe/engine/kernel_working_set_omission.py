"""Fit a certified request after the ordinary working-set policy is exhausted."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json

from kernel_working_set_allocator import DEGRADED, DEFERRED, FULL
from kernel_working_set_cache import transaction
from kernel_working_set_prepare import (
    Blocked, PreparedCandidate, Trial, _envelope_variants, _violations, compact_menu_snapshot,
    largest_source_prefix,
)
from kernel_working_set_render import (
    _fixed_tool_carrier, _insertion_index, _normalize,
    domain, render_assignment, stale_resident, wire_bytes,
)
from kernel_working_set_recovery import RecoveryRouteUnavailable
from kernel_working_set_stop import MandatoryEnvelopeProof, PromptLimitDiagnostic, ReasonCode

BATCH_RECEIPTS = "[NATIVE BATCH RECEIPTS]"
NOTICE = "Some request context was omitted for space. Re-read omitted source as needed."


def receipt_notices(messages):
    """The short row that stands in for the receipts of the current reply when they do not fit, by index.

    Receipts no longer than their notice stand for themselves.
    """
    from kernel_stateframe_f4 import latest_complete_tool_exchange
    from kernel_unshown_results import receipts_left_out

    exchange = latest_complete_tool_exchange(messages) or ()
    return {index: {**row, "content": notice} if len(notice) < len(row["content"]) else row
            for index, row in enumerate(messages)
            if row.get("role") == "user" and isinstance(row.get("content"), str)
            and row["content"].startswith(BATCH_RECEIPTS)
            and (notice := receipts_left_out(row["content"], exchange)) is not None}


def slot_bytes(slot_id, kind, original_bytes, retained_bytes=0, **fields):
    return {"slot_id": slot_id, "kind": kind, "original_bytes": original_bytes,
            "retained_bytes": retained_bytes, **fields}


# A page the model asked for is useful when it is whole or holds at least this much text.
USEFUL_PAGE_BYTES = 2_000


@dataclass(frozen=True)
class RequestLoss:
    """What fitting took from the parts of a request the model cannot work without."""

    task_cut: bool      # the user's task is shown as a head plus a page route
    reply_bytes: int    # text missing from the newest exchange and the pages it fetched
    starved: int        # replies left with less than one useful page
    other_bytes: int    # everything else, not counting whole-file sources
    reply_kept: int = 0  # text still shown of the replies that were cut
    held_bytes: int = 0  # text missing from loaded skills, a new page of the user's task and the reply's results
    results_missing: bool = False  # results of the newest reply are only counted
    commands_missing: bool = False  # such results are due, and the block of earlier commands gave way

    @property
    def harmful(self) -> bool:
        return self.task_cut or self.starved > 0


def request_loss(snapshot, dropped):
    """Read the loss from the omission rows ``prepare_omission`` returned for ``snapshot``."""
    from kernel_guaranteed_floor import TASK_HEAD_CHARS
    from kernel_skills import service as skills_service
    from kernel_working_set_paging import is_task_page

    messages = json.loads(snapshot.fixed_body)["messages"]
    task, words = next(((f"message:{i}", row.get("content")) for i, row in enumerate(messages)
                        if row.get("role") == "user"), (None, ""))
    # A page head keeps the first characters of the task. The host's listing follows the user's
    # words, so a shorter task loses none of them and is not cut.
    longer_than_head = isinstance(words, str) and len(words) > TASK_HEAD_CHARS
    captured = {slot.key for slot in snapshot.sources if slot.capture_ids}
    seen = {slot.key for slot in snapshot.sources if slot.capture_ids and slot.state != "DUE"}
    whole_files = {slot.key for slot in snapshot.sources if slot.kind == "task_source"}
    skills = skills_service()
    held_rows = {slot.key for slot in snapshot.sources
                 if slot.state == "DUE" and is_task_page(slot.identity.path)}
    if skills is not None:
        held_rows.update(f"message:{i}" for i, row in enumerate(messages)
                         if skills.omission_notices(row.get("content")) is not None)
    results = {f"message:{i}" for i in receipt_notices(messages)}
    held_rows |= results
    commands = {f"message:{i}": size for i, row in enumerate(messages)
                if (size := len(json.dumps(row)) - len(json.dumps(_without_recent_commands(row))))} if results else {}
    task_cut, replies, starved, other, shown, held, missing, gave_way = False, 0, 0, 0, 0, 0, False, False
    for row in dropped:
        size, kept = row["original_bytes"], row["retained_bytes"]
        lost = max(0, size - kept)
        held += lost if row["slot_id"] in held_rows else 0
        missing = missing or lost > 0 and row["slot_id"] in results
        gave_way = gave_way or lost >= commands.get(row["slot_id"], lost + 1)
        if row["slot_id"] == task:
            task_cut = longer_than_head
        elif row["slot_id"] in seen:
            # Already shown in an earlier request, so only a useful rest of it is counted.
            starved += lost > 0 and kept < min(size, USEFUL_PAGE_BYTES)
        elif row["slot_id"] in captured or row.get("role") == "tool":
            replies += lost
            shown += kept if lost else 0
            starved += lost > 0 and kept < min(size, USEFUL_PAGE_BYTES)
        elif row["slot_id"] not in whole_files:
            other += lost
    return RequestLoss(task_cut, replies, starved, other, shown, held, missing, gave_way)


def source_omissions(snapshot, prepared):
    from kernel_working_set_facts import _covered

    certificate = prepared.rendered.certificate
    modes = dict(certificate.assignment)
    excerpts = dict(certificate.snapshot.degrade_excerpts)
    full = [slot for slot in certificate.snapshot.sources if modes[slot.key] == "FULL"]
    # After an edit, the stale notice is the required representation of old
    # residency. Retiring it costs no current source in either fitting mode.
    return [slot_bytes(slot.key, "source", len(slot.payload.encode()),
                       len(slot.payload[:excerpts.get(slot.key, 0)].encode()),
                       path=slot.identity.path)
            for slot in snapshot.sources
            if (modes.get(slot.key) != "FULL"
                and not stale_resident(snapshot, slot)
                and not (slot.state in {"CLOSURE", "PLAN"} and _covered(
                    full, slot.identity.path, slot.identity.revision,
                    slot.identity.first_line, slot.identity.last_line)))]


def message_omissions(original, fitted):
    """Measure ordinary envelope compaction at its fixed message coordinates."""
    before = json.loads(original.fixed_body)["messages"]
    after = json.loads(fitted.fixed_body)["messages"]
    if len(before) != len(after):
        return []
    return [slot_bytes(f"message:{index}", "message", old_size, new_size)
            for index, (old, new) in enumerate(zip(before, after, strict=True))
            if (old_size := len(json.dumps(old).encode())) >
               (new_size := len(json.dumps(new).encode()))]


def _fit_violations(snapshot, candidate, measured, *, strict_prompt_limit):
    limits = _violations(snapshot, candidate, measured)
    if strict_prompt_limit and measured.prompt_tokens > snapshot.prompt_limit and "prompt_tokens" not in limits:
        limits += ("prompt_tokens",)
    return limits


def _fit_measurement(snapshot, candidate, measure, *, strict_prompt_limit):
    if len(candidate.wire) > snapshot.byte_cap:
        return None
    measured = measure(candidate.wire)
    if (not measured.contract_valid
            or _fit_violations(snapshot, candidate, measured, strict_prompt_limit=strict_prompt_limit)):
        return None
    return measured


def with_notice(prepared, measure, *, strict_prompt_limit=False, enabled=True):
    certificate = prepared.rendered.certificate
    snapshot = replace(certificate.snapshot, omission_notice=enabled)
    modes = {mode.name: mode for mode in (FULL, DEGRADED, DEFERRED)}
    assignment = {key: modes[name] for key, name in certificate.assignment}
    if not enabled and any(assignment[slot.key] not in domain(snapshot, slot)
                           for slot in snapshot.sources):
        return None
    candidate = render_assignment(snapshot, assignment, certificate.layout)
    measured = _fit_measurement(snapshot, candidate, measure, strict_prompt_limit=strict_prompt_limit)
    if measured is None:
        return None
    trial = Trial(
        candidate.certificate.assignment_digest, candidate.certificate.body_sha256,
        len(candidate.wire), measured, (),
    )
    return replace(prepared, rendered=candidate, measurement=measured,
                   trials=(*prepared.trials, trial), fits_without_degrade=False)


def reduced_output_prompt_limit(snapshot):
    """Prompt ceiling for one mandatory HERO candidate with the minimum reply reserve."""
    if (not snapshot.source_first or snapshot.context_limit is None
            or snapshot.expected_output_tokens is None):
        return None
    from kernel_endpoint_size import ENDPOINT_SIZE, DEFAULT_HERO_MIN_OUTPUT_TOKENS

    if ENDPOINT_SIZE.budget_explicit:
        return None
    minimum = ENDPOINT_SIZE.minimum_output_tokens
    if type(minimum) is not int or minimum < 1:
        minimum = DEFAULT_HERO_MIN_OUTPUT_TOKENS
    limit = (snapshot.context_limit - minimum - snapshot.output_reserve
             - snapshot.safety_reserve)
    return limit if limit > snapshot.prompt_limit else None


def _split_menu_notes(content):
    """Keep authored menu lines separate from optional text and typed facts."""
    from kernel_stable_tool_head import GUIDANCE_NOTE_HEADER, NOTE_HEADER

    notes = []
    other_lines = []
    for line in content.split("\n"):
        if line.startswith((NOTE_HEADER, GUIDANCE_NOTE_HEADER)):
            notes.append(line)
        else:
            other_lines.append(line)
    return notes, "\n".join(other_lines).strip("\n") if notes else content


def _compact_owned_tail(row, *, include_focus=True):
    from kernel_stable_tool_head import menu_availability_tail_enabled
    from kernel_stateframe_framefit5 import (
        _is_micrograph_projection, _regenerated_wire_fact, _split_host_greenfact,
        _split_volatile_tail_content, _volatile_tail_content,
    )

    content = row.get("content")
    if not isinstance(content, str):
        return row
    payload, green = _split_host_greenfact(_split_volatile_tail_content(content))
    facts = []
    if menu_availability_tail_enabled():
        facts, payload = _split_menu_notes(payload or "")
    keep_focus = include_focus and _focused_red_enabled()
    for chunk in (payload or "").split("\n\n"):
        if (_regenerated_wire_fact({"role": "user", "content": chunk}) is not None
                or _is_micrograph_projection(chunk)
                # The focused failing check is kept with the typed facts: dropping it here
                # left requests at a third of the ceiling without the one failing check.
                or (keep_focus and _is_focus_block(chunk))):
            facts.append(chunk)
        elif _is_finish_panel(chunk):
            facts.append(_brief_panel(chunk))
    return {**row, "content": _volatile_tail_content(None, facts, green)}


def _focused_red_enabled():
    """Whether the tail can carry a block of failing checks that a size cut has to keep."""
    from kernel_finish_panel import enabled as finish_panel_enabled
    from kernel_focused_red import enabled

    return enabled() or finish_panel_enabled()


def _finish_panel_enabled():
    from kernel_finish_panel import enabled

    return enabled()


def _is_focus_block(chunk):
    from kernel_focused_red import enabled, is_block

    return (enabled() and is_block(chunk)) or _is_finish_panel(chunk)


def _is_finish_panel(chunk):
    from kernel_finish_panel import FOOTER, HEADER

    # A note about waiting checks can follow the panel's last line inside the same chunk.
    return _finish_panel_enabled() and chunk.startswith(HEADER + "\n") and "\n" + FOOTER in chunk


def _brief_panel(chunk):
    from kernel_finish_panel import brief

    return brief(chunk)


def _without_recent_commands(row):
    """The tail row without its earlier command results, which are the first thing to give up."""
    from kernel_recent_commands import FOOTER, HEADER

    content = row.get("content")
    if not isinstance(content, str) or HEADER + "\n" not in content:
        return row
    head, _, rest = content.partition(HEADER + "\n")
    _, closed, after = rest.partition("\n" + FOOTER)
    return {**row, "content": head.rstrip("\n") + "\n\n" + after.lstrip("\n")} if closed else row


def _minimal_owned_tail(row, done_dispatch_outcome, *, include_panel=True):
    from kernel_spec_done import GATED_DISPATCH_OUTCOMES
    from kernel_stable_tool_head import menu_availability_tail_enabled
    from kernel_stateframe_framefit5 import (
        _is_volatile_tail_message, _split_host_greenfact,
        _split_volatile_tail_content, _volatile_tail_content,
    )
    from kernel_wire_truth_facts import FACT_SCHEMA

    required = []
    keep_menu_notes = menu_availability_tail_enabled()
    has_gated_outcome = (isinstance(done_dispatch_outcome, str)
                         and done_dispatch_outcome in GATED_DISPATCH_OUTCOMES)
    if (keep_menu_notes or has_gated_outcome) and _is_volatile_tail_message(row):
        payload, _ = _split_host_greenfact(_split_volatile_tail_content(row["content"]))
        if keep_menu_notes and isinstance(payload, str):
            required, payload = _split_menu_notes(payload)
    else:
        payload = None
    if has_gated_outcome:
        parts = payload if isinstance(payload, list) else [payload]
        prefix = f"[WIRE_TRUTH_FACT {FACT_SCHEMA}] done_dispatch_outcome: "
        for part in parts:
            content = part.get("text") if isinstance(part, dict) else part
            if isinstance(content, str):
                required.extend(line for line in content.strip("\n").split("\n\n")
                                if line.startswith(prefix)
                                and line[len(prefix):] in GATED_DISPATCH_OUTCOMES)
    if include_panel and isinstance(content := row.get("content"), str):
        required.extend(_brief_panel(chunk) for chunk in content.split("\n\n") if _is_finish_panel(chunk))
    return {**row, "content": _volatile_tail_content(None, required, 0)}


_READ_PAGE_PREFIX = "[read page] "


def _is_read_page(content: object) -> bool:
    return isinstance(content, str) and content.startswith(_READ_PAGE_PREFIX)


def _elided_read_page(content: str) -> str:
    """Name what was dropped instead of keeping a header for a body that is gone."""
    import re
    path = re.search(r" path=(\S+)", content)
    lines = re.search(r" lines=(\d+-\d+/\d+)", content)
    return ("[read page elided for request room] path=" + (path.group(1) if path else "?")
            + " lines=" + (lines.group(1) if lines else "?")
            + "; the text is not in this message, read again for it")


@transaction
def prepare_omission(snapshot, *, measure, frame_index, newest_suffix, original_task,
                     strict_prompt_limit=False, offline_byte_limit=None,
                     reduced_prompt_limit=None, done_dispatch_outcome=None, carried_first=False,
                     floor_exception=None, exchange_in_exception=False, keep_task=False):
    """Price the required envelope, then recent source, then older context.

    ``carried_first`` is the retry used only when the ordinary order shed a
    carried block: it admits carried rows before optional source growth.
    ``floor_exception`` is ``(prompt_tokens, bytes)`` of room above a frame
    ceiling. Only the minimum required envelope may use it, never optional rows.
    ``exchange_in_exception`` (a narrowed set) counts the whole task, the typed frame and the
    newest exchange as part of that envelope, before anything is cut to fit the ordinary room.
    ``keep_task`` never replaces the task with a page: optional host text, then the exchange, give
    way instead, and a request that still does not fit is refused.
    """
    fixed = json.loads(snapshot.fixed_body)
    original_tools = fixed.get("tools")
    messages = fixed["messages"]
    surface_indexes = {i for i, row in enumerate(messages)
                       if row.get("role") in {"system", "developer"}}
    surface = {**fixed, "messages": [row for i, row in enumerate(messages)
                                     if i in surface_indexes]}
    surface_wire = wire_bytes(_normalize(surface, snapshot), snapshot, "plain")
    if len(surface_wire) > snapshot.byte_cap and snapshot.hero_source_evidence:
        fixed["tools"] = json.loads(compact_menu_snapshot(snapshot).fixed_body).get("tools", [])
        surface["tools"] = fixed["tools"]
        surface_wire = wire_bytes(_normalize(surface, snapshot), snapshot, "plain")
    if len(surface_wire) > snapshot.byte_cap:
        size = len(surface_wire)
        return Blocked(ReasonCode.SYSTEM_TOOL_SURFACE_OVER_CAP, size, size, snapshot.byte_cap,
                       (("fixed", size),), proof=MandatoryEnvelopeProof(
                           surface_wire, snapshot.byte_cap, (("fixed", size),))), [], newest_suffix

    from kernel_stateframe_message_layout import is_working_note
    from kernel_stateframe_f4 import latest_complete_tool_exchange

    task_index = next((i for i, row in enumerate(messages) if row.get("role") == "user"), None)
    exchange = latest_complete_tool_exchange(messages) or ()
    exchange_start = next((i for i, row in enumerate(messages)
                           if exchange and row is exchange[0]), len(messages))
    exchange_indexes = set(range(exchange_start, exchange_start + len(exchange)))
    tail = {i for i in snapshot.truth_message_indexes if i > exchange_start or i == len(messages) - 1}
    suffix_start = exchange_start if exchange else min(tail, default=len(messages))
    suffix_indexes = set(range(suffix_start - len(newest_suffix), suffix_start))
    from kernel_skills import is_omission_notice, service as skills_service
    skills = skills_service()
    # A notice in place of each skill body is part of the required envelope, so a body that does
    # not fit is always named. The body itself is optional and is taken whole or not at all.
    skill_notices = {}
    skill_rows = set()
    if skills is not None:
        skill_notices = {index: notices for index, row in enumerate(messages)
                         if (notices := skills.omission_notices(row.get("content"))) is not None}
        skill_rows = set(skill_notices) | {index for index, row in enumerate(messages)
                                           if row.get("role") == "user"
                                           and is_omission_notice(row.get("content"))}
    # The same holds for the results of the current reply's calls: they are there, or counted.
    short_receipts = {index: row for index, row in receipt_notices(messages).items()
                      if index not in tail | suffix_indexes}
    keep = (surface_indexes | exchange_indexes | tail | suffix_indexes | skill_rows
            | short_receipts.keys() | {task_index, frame_index})
    keep.discard(None)
    optional = sorted((set(range(len(messages))) - keep) | set(skill_notices), reverse=True)
    insertion = _insertion_index(snapshot, messages)

    base = replace(snapshot, sources=(), deferred_paths=(), layouts=("plain",),
                   degrade_due_keys=(), degrade_excerpts=(), omission_notice=True, skills_first=False)
    selected = []
    modes = {}
    prefixes = {}
    rows = {i: messages[i] for i in keep}
    # Reserve the longest wording first; the final wording can only free space.
    rows.update((index, max(notices, key=lambda row: len(row["content"])))
                for index, notices in skill_notices.items())
    rows.update(short_receipts)

    def settle_skill_notices():
        """Word the notices for the bodies this request really carries; True when one changed.

        The reserved wording names another skill as in view. That is untrue when neither is.
        """
        if skills is None:
            return False
        before = dict(rows)
        in_view = [skills.body_name(messages[index]["content"]) for index in skill_notices
                   if rows[index] is messages[index]]
        if not in_view:
            rows.update((index, notices[2]) for index, notices in skill_notices.items())
        standing = skills.standing_notice(skills.resident)
        for index in skill_rows - skill_notices.keys():
            if standing is not None and messages[index].get("content") == standing["content"]:
                rows[index] = skills.standing_notice(in_view)
        return rows != before

    def render_candidate():
        indexes = sorted(rows)
        value = replace(base, fixed_body=json.dumps({**fixed,
            "messages": [rows[i] for i in indexes]}).encode(),
            insertion_index=sum(i < insertion for i in indexes),
            truth_message_indexes=tuple(n for n, i in enumerate(indexes)
                                        if i in snapshot.truth_message_indexes),
            sources=tuple(selected), degrade_due_keys=tuple(
                slot.key for slot in selected if modes[slot.key] == DEGRADED),
            degrade_excerpts=tuple(prefixes.items()))
        return value, render_assignment(value, modes)

    def render():
        value, candidate = render_candidate()
        measured = _fit_measurement(value, candidate, measure, strict_prompt_limit=strict_prompt_limit)
        if measured is None:
            return None
        trial = Trial(
            candidate.certificate.assignment_digest, candidate.certificate.body_sha256,
            len(candidate.wire), measured, (),
        )
        return PreparedCandidate(
            candidate, measured, len(surface_wire), value.byte_cap, (trial,), False,
        )

    def priced_in_exception(value):
        """The rows and sources held now, unchanged, in the required-floor room; None if over it."""
        wide = replace(value, prompt_limit=floor_exception[0], byte_cap=floor_exception[1])
        candidate = render_assignment(wide, modes)
        measured = _fit_measurement(wide, candidate, measure, strict_prompt_limit=False)
        if measured is None:
            return None
        trial = Trial(candidate.certificate.assignment_digest, candidate.certificate.body_sha256,
                      len(candidate.wire), measured, ())
        prepared = PreparedCandidate(candidate, measured, len(surface_wire),
                                     wide.byte_cap, (trial,), False)
        return prepared, source_omissions(snapshot, prepared) + [
            slot_bytes(f"message:{index}", "message", len(json.dumps(row).encode()),
                       len(json.dumps(rows[index]).encode()) if index in rows else 0,
                       role=row.get("role"))
            for index, row in enumerate(messages) if rows.get(index) != row
        ], tuple(rows[index] for index in sorted(suffix_indexes) if index in rows)

    def with_receipts(fitted, price, *, commands_give_way=True):
        """Put the receipts of the current reply's calls in place of their count when ``price`` accepts the request.

        The request owes an answer for every call of the reply, so they are never optional context. They may
        use the wider room of required source. Without such room the block of earlier commands gives way.
        """
        for index, short in short_receipts.items():
            if rows.get(index) == messages[index]:
                continue
            before = dict(rows)
            rows[index] = messages[index]
            tried = price()
            if tried is None and commands_give_way:
                rows.update((at, _without_recent_commands(rows[at])) for at in tail - {frame_index} if at in rows)
                tried = price()
            if tried is None:
                rows.update(before)
                if index not in before:
                    # Not even the count fitted at first. Room may have come free since.
                    rows[index] = short
                    tried = price()
                    if tried is None:
                        rows.pop(index)
            fitted = tried or fitted
        return fitted

    def rendered_in_exception():
        return priced_in_exception(render_candidate()[0])

    def with_skills_in_exception(fitted):
        """Add loaded skill bodies, newest first, to a request that holds everything required.

        They come before any optional context. One that does not fit leaves its notice.
        """
        skill_kept = False
        for index in (index for index in optional if index in skill_notices):
            reserved_notice = rows[index]
            rows[index] = messages[index]
            tried = priced_in_exception(render_candidate()[0])
            if tried is not None:
                skill_kept = True
            else:
                alone, beside, _ = skill_notices[index]
                rows[index] = beside if skill_kept else alone
                tried = priced_in_exception(render_candidate()[0])
                if tried is None:
                    rows[index] = reserved_notice
            fitted = tried or fitted
        if settle_skill_notices():
            fitted = priced_in_exception(render_candidate()[0]) or fitted
        return fitted

    def can_page(slot):
        if (len(slot.payload) <= 1 or slot.recovery_pin or slot.previous_mode == "O"
                or not base.recovery_allowed or not base.recovery_owner_allowed):
            return False
        page_domain = replace(base, sources=(slot,), degrade_due_keys=(slot.key,),
                              degrade_excerpts=((slot.key, 1),))
        return DEGRADED in domain(page_domain, slot)

    def add_source(slot, *, allow_prefix=True):
        allowed = domain(replace(base, sources=(slot,), degrade_due_keys=(),
                                 degrade_excerpts=()), slot)
        selected.append(slot)
        if FULL in allowed:
            modes[slot.key] = FULL
            if (full := render()) is not None:
                return full
        if (allow_prefix
                and slot.state in {"DUE", "RESIDENT", "DEGRADED", "CLOSURE", "PLAN"}
                and can_page(slot)):
            modes[slot.key] = DEGRADED
            def price(count):
                prefixes[slot.key] = count
                try:
                    return render()
                except RecoveryRouteUnavailable:
                    return None

            length, best = largest_source_prefix(slot.payload, price)
            if best is not None:
                prefixes[slot.key] = length
                return best
            prefixes.pop(slot.key, None)
        selected.pop()
        modes.pop(slot.key, None)
        return None

    def grow_message(index, original, fitting):
        content = original["content"]
        if _is_read_page(content):
            # A prefix keeps a "[read page] ... complete=true" header over bytes it no longer
            # carries (seen live: 182 of 4164 chars). Elide the page honestly or not at all.
            rows[index] = {**original, "content": _elided_read_page(content)}
            candidate = render()
            if candidate is not None:
                return candidate
            rows[index] = {**original, "content": ""}
            return fitting
        low, high = 1, len(content)
        while low <= high:
            middle = (low + high) // 2
            rows[index] = {**original, "content": content[:middle]}
            candidate = render()
            if candidate is None:
                high = middle - 1
            else:
                fitting = candidate
                low = middle + 1
        rows[index] = {**original, "content": content[:high]}
        return fitting

    # Price native read replies as real source carriers. Truncating the
    # fixed message would keep a header and cursor for bytes it no longer has.
    required = [slot for slot in snapshot.sources if slot.kind == "task_source"]
    for slot in required:
        selected.append(slot)
        modes[slot.key] = FULL
    from kernel_working_set_render import _fixed_tool_carriers
    native_reads = set()
    reserved = []
    # A captured reply contains a revision-bound cursor and byte range. Even
    # with mandatory whole sources, trimming the raw message invalidates it.
    due_reads = [slot for slot in snapshot.sources if slot.state == "DUE" and slot.capture_ids]
    # Mandatory whole files remain FULL. Their native read replies can still
    # carry a certified prefix and a cursor when duplicating both would overflow.
    reserve_pages = snapshot.hero_source_evidence or len(due_reads) > 1
    for slot in snapshot.sources:
        indexes = tuple(_fixed_tool_carriers(messages, slot.page))
        if not indexes:
            continue
        native_reads.update(indexes)
        if reserve_pages and slot.state in {"DUE", "RESIDENT", "DEGRADED"} and can_page(slot):
            selected.append(slot)
            reserved.append(slot)
            modes[slot.key] = DEGRADED
            prefixes[slot.key] = 1
    if exchange_in_exception and floor_exception is not None and required:
        held = list(selected), dict(modes), dict(prefixes)
        fetched = [slot for slot in snapshot.sources if slot.capture_ids and slot not in required]
        # A read of a file that has changed since goes out as its stale notice, never as text,
        # and does not decide whether the current files and pages may use this room. A current
        # page that cannot be whole for any other reason still does.
        stale = [slot for slot in fetched if stale_resident(snapshot, slot)]
        current = [slot for slot in fetched if slot not in stale]
        selected[:] = [*required, *current, *stale]
        modes.clear()
        modes.update((slot.key, FULL) for slot in (*required, *current))
        modes.update((slot.key, DEFERRED) for slot in stale)
        prefixes.clear()
        if all(FULL in domain(replace(base, sources=(slot,)), slot) for slot in current):
            in_exception = priced_in_exception(render_candidate()[0])
            if in_exception is not None:
                return with_skills_in_exception(with_receipts(in_exception, rendered_in_exception))
        selected[:] = held[0]
        modes.clear()
        modes.update(held[1])
        prefixes.clear()
        prefixes.update(held[2])
    try:
        prepared = render()
    except RecoveryRouteUnavailable:
        selected[:] = required
        reserved.clear()
        modes.clear()
        modes.update((slot.key, FULL) for slot in required)
        prefixes.clear()
        prepared = render()
    if prepared is None:
        # Project typed history first. Keep task, frame identity and the
        # native exchange intact as long as any representation fits.
        variants = _envelope_variants(base)
        compact = min((json.loads(value.fixed_body)["messages"] for value in variants),
                      key=lambda value: sum(len(json.dumps(value[i]).encode()) for i in keep))
        if frame_index is not None:
            rows[frame_index] = compact[frame_index]
        prepared = render()
    if prepared is None and frame_index is not None:
        # The typed frame already carries the owner evidence pin. A duplicate
        # in the owned tail adds bytes without adding any evidence.
        from kernel_stateframe_framefit5 import _state_payload
        _, state = _state_payload(rows[frame_index])
        pin = state["framefit5"].get("owner_protocol", {}).get("evidence_pin")
        if isinstance(pin, str) and pin:
            isolated_pin = "\n\n" + pin + "\n\n"
            for index in tail - {frame_index}:
                row = rows[index]
                content = row.get("content")
                if isinstance(content, str) and isolated_pin in content:
                    rows[index] = {**row, "content": content.replace(isolated_pin, "\n\n", 1)}
            prepared = render()
    if prepared is None:
        for index in sorted(tail - {frame_index}):
            if (shorter := _without_recent_commands(rows[index])) is not rows[index]:
                rows[index] = shorter
                prepared = render()
                if prepared is not None:
                    break
    # Page the long task before sacrificing working truth or the newest user turn.
    if prepared is None and not keep_task and task_index is not None and frame_index is not None:
        from kernel_guaranteed_floor import _with_task_page
        indexes = sorted(rows)
        page_input = replace(base, fixed_body=json.dumps({**fixed,
            "messages": [rows[i] for i in indexes]}).encode(),
            insertion_index=None, truth_message_indexes=())
        paged = _with_task_page(page_input, original_task)
        if paged is not page_input:
            for index, row in zip(indexes, json.loads(paged.fixed_body)["messages"], strict=True):
                rows[index] = row
            # Read retries can take a more compact frame from base. Keep its
            # task and frame paired at their original message coordinates.
            paged_base = {**fixed, "messages": [
                rows.get(index, message) for index, message in enumerate(messages)
            ]}
            base = replace(base, guaranteed_floor=True, fixed_body=json.dumps(paged_base).encode())
            prepared = render()
    if prepared is None:
        # History can also occupy the opaque user suffix. Retire it oldest
        # first, leaving the latest user and native exchange in place.
        for index in sorted(suffix_indexes)[:-1]:
            rows.pop(index)
            prepared = render()
            if prepared is not None:
                break
    if prepared is None:
        # The authored volatile row may still carry an oversized history
        # attachment. Keep its current typed facts and completion cue.
        for index in sorted(tail - {frame_index}):
            rows[index] = _compact_owned_tail(rows[index])
            prepared = render()
            if prepared is not None:
                break
    if prepared is None:
        # Preserve the latest tool call and its result before spending their
        # space on optional menu descriptions. The callable schemas stay intact.
        compact = compact_menu_snapshot(snapshot)
        fixed["tools"] = json.loads(compact.fixed_body).get("tools", [])
        prepared = render()
    if prepared is None and _finish_panel_enabled():
        # The panel can be large. Its short form leaves room for the newest call and its result.
        for index in sorted(tail - {frame_index}):
            rows[index] = _compact_owned_tail(rows[index], include_focus=False)
            prepared = render()
            if prepared is not None:
                break
    if prepared is None:
        # Keep call IDs and arguments paired with their replies. Trim the
        # text of the oldest remaining exchange rows before the latest.
        for index in sorted((exchange_indexes | suffix_indexes) - native_reads):
            row = rows.get(index)
            if row is None or not isinstance(row.get("content"), str):
                continue
            rows[index] = {**row, "content": ""}
            prepared = render()
            if prepared is None:
                continue
            prepared = grow_message(index, row, prepared)
            break
    if prepared is None and exchange_indexes and not (exchange_indexes & native_reads):
        for index in exchange_indexes:
            rows.pop(index, None)
        prepared = render()
    if prepared is None and required:
        if frame_index is not None:
            from kernel_stateframe_framefit5 import _state_payload, _serialize_state_message

            payload, state = _state_payload(rows[frame_index])
            original = state["framefit5"]
            frame = {name: original[name] for name in (
                "schema", "mode", "task", "applied_edits", "last_verdict", "next_site", "open_sites",
                "site_inventory_encoding", "site_inventory", "coverage",
            ) if name in original}
            if "action_ledger" in original:
                frame["action_ledger"] = {"reads": [], "edits": [], "unclassified_actions": []}
            if isinstance(original.get("open_work"), dict):
                frame["open_work"] = {name: original["open_work"][name] for name in (
                    "open_edit_site_count", "next_site_available",
                ) if name in original["open_work"]}
            if isinstance(original.get("owner_protocol"), dict):
                # This typed tail is already bound by the request-action
                # contract. Keep its evidence pin and limits byte-identical
                # when compacting the rest of the frame.
                frame["owner_protocol"] = dict(original["owner_protocol"])
            state.clear()
            state["framefit5"] = frame
            rows[frame_index] = {**rows[frame_index], "content": _serialize_state_message(payload)}
            prepared = render()
    if prepared is None and required:
        if tail - {frame_index}:
            fuller = {index: rows[index] for index in tail - {frame_index}}
            for index, row in fuller.items():
                rows[index] = _minimal_owned_tail(row, done_dispatch_outcome)
            base = replace(base, omitted_wire_facts=True)
            prepared = render()
            if prepared is None and _finish_panel_enabled():
                for index, row in fuller.items():
                    rows[index] = _minimal_owned_tail(row, done_dispatch_outcome, include_panel=False)
                prepared = render()
        if prepared is None:
            for index in suffix_indexes:
                rows.pop(index, None)
            # Keep an omission visible when no selected carrier represents the
            # captured obligation, including when one slot shares another's bytes.
            active_reads = {oid for slot in snapshot.sources if slot.capture_ids
                            for oid in slot.obligation_ids}
            represented_reads = {oid for slot in selected if slot.capture_ids
                                 for oid in slot.obligation_ids}
            base = replace(base, omission_notice=bool(active_reads - represented_reads))
            prepared = render()
    if prepared is None and short_receipts:
        # A request that fits only without the count of its results is still sent.
        kept = dict(rows)
        for index in short_receipts:
            rows.pop(index)
        prepared = render()
        if prepared is None:
            rows.update(kept)
    if prepared is None and required:
        value, candidate = render_candidate()
        wire = candidate.wire
        measured = measure(wire)
        size = len(wire)
        cap = value.byte_cap
        if measured.method == "verified_byte_bound" and offline_byte_limit is not None:
            cap = min(cap, offline_byte_limit)
        if (floor_exception is not None and measured.contract_valid
                and measured.protected_capacity_valid
                and measured.method in ("tokenize", "calibrated_bytes")
                and (measured.prompt_tokens > value.prompt_limit or size > cap)
                and measured.prompt_tokens <= floor_exception[0] and size <= floor_exception[1]):
            # The frame ceiling caps optional content. This minimum is the
            # required floor and the verified context holds it: reprice that
            # same candidate at the wider room and stop (no optional growth
            # beyond the receipts of this reply's calls).
            if settle_skill_notices():
                value, _ = render_candidate()
            in_exception = priced_in_exception(value)
            if in_exception is not None:
                return with_receipts(in_exception, rendered_in_exception)
        proof = None
        token_cap = (reduced_prompt_limit if not strict_prompt_limit and type(reduced_prompt_limit) is int
                     and reduced_prompt_limit > value.prompt_limit else value.prompt_limit)
        token_over = (measured.method == "tokenize"
                      and measured.prompt_tokens > value.prompt_limit)
        if token_over:
            if (token_cap > value.prompt_limit and measured.prompt_tokens <= token_cap and size <= cap
                    and measured.contract_valid and measured.protected_capacity_valid):
                # The minimum fits with a smaller output reserve. Reprice the
                # entire assignment at that ceiling so captured pages, host
                # receipts and omission notices receive the available space.
                def exact_measure(wire):
                    count = measure(wire)
                    if count.method != "tokenize" or count.tokenizer_identity != measured.tokenizer_identity:
                        return replace(count, contract_valid=False)
                    return count

                return prepare_omission(
                    replace(snapshot, prompt_limit=token_cap), measure=exact_measure,
                    frame_index=frame_index, newest_suffix=newest_suffix,
                    original_task=original_task, strict_prompt_limit=True,
                    offline_byte_limit=offline_byte_limit,
                    done_dispatch_outcome=done_dispatch_outcome,
                    floor_exception=floor_exception, keep_task=keep_task,
                )
            if measured.prompt_tokens > token_cap:
                proof = MandatoryEnvelopeProof(wire, cap, (("fixed", size),),
                    measured_tokens=measured.prompt_tokens, token_cap=token_cap)
        if proof is None and size > cap:
            proof = MandatoryEnvelopeProof(wire, cap, (("fixed", size),))
        if measured.method == "tokenize" and measured.prompt_tokens > token_cap:
            detail = (f"whole product and test request needs {measured.prompt_tokens} prompt tokens, "
                      f"available {token_cap}; needs {size} bytes, available {cap} bytes")
        else:
            detail = f"whole product and test request needs {size} bytes, available {cap} bytes"
            if floor_exception is not None and floor_exception[1] > cap:
                detail += f" ({floor_exception[1]} bytes for required source alone)"
        reason = (ReasonCode.HERO_REQUIRED_SOURCE_OVER_CAP if proof is not None
                  else ReasonCode.PREPARATION_CONTRACT_FAILURE)
        certificate = candidate.certificate
        limits = _fit_violations(value, candidate, measured, strict_prompt_limit=strict_prompt_limit)
        if size > cap and "serialized_bytes" not in limits:
            limits += ("serialized_bytes",)
        trial = Trial(certificate.assignment_digest, certificate.body_sha256, size, measured, limits)
        prompt_diagnostic = None
        diagnostic_limit = token_cap if measured.method == "tokenize" else value.prompt_limit
        if ("prompt_tokens" in limits and measured.contract_valid
                and measured.method in ("calibrated_bytes", "tokenize")
                and 0 < diagnostic_limit < measured.prompt_tokens):
            try:
                prompt_diagnostic = PromptLimitDiagnostic(measured.prompt_tokens, diagnostic_limit, measured.method)
            except ValueError:
                # Diagnostic limits cannot change a preparation decision.
                pass
        return Blocked(reason, size, size, cap, (("fixed", size),), (trial,), proof=proof,
                       detail=detail, prompt_limit_diagnostic=prompt_diagnostic), [], newest_suffix
    if prepared is None:
        compact_surface = {**fixed, "messages": surface["messages"]}
        wire = wire_bytes(_normalize(compact_surface, snapshot), snapshot, "plain")
        measured = measure(wire)
        if measured.method == "tokenize" and measured.prompt_tokens > snapshot.prompt_limit:
            proof = MandatoryEnvelopeProof(wire, snapshot.byte_cap, (("fixed", len(wire)),),
                measured_tokens=measured.prompt_tokens, token_cap=snapshot.prompt_limit)
            return Blocked(ReasonCode.SYSTEM_TOOL_SURFACE_OVER_CAP, len(wire), len(wire),
                           snapshot.byte_cap, (("fixed", len(wire)),), proof=proof), [], newest_suffix
        # The system and tool surface fits. Price the retained exchange itself
        # before classifying exhaustion; it is not a mandatory-envelope proof.
        value, candidate = render_candidate()
        count = measure(candidate.wire)
        limits = _fit_violations(value, candidate, count, strict_prompt_limit=strict_prompt_limit)
        if not count.contract_valid or not limits or "protected_capacity" in limits:
            reason = ReasonCode.PREPARATION_CONTRACT_FAILURE
        elif "serialized_bytes" in limits:
            reason = ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED
        else:
            reason = ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED
        certificate = candidate.certificate
        trial = Trial(certificate.assignment_digest, certificate.body_sha256,
                      len(candidate.wire), count, limits)
        blocked = Blocked(reason, len(surface_wire), len(candidate.wire), value.byte_cap,
                          candidate.section_breakdown, (trial,), detail="retained request did not fit")
        return blocked, [], newest_suffix

    # Carried blocks (micrograph facts and other scoped owner content) are
    # small, request-bound facts. On the carried-first retry, admit them before
    # optional source growth so bulk panels cannot crowd them out.
    from kernel_wire_delivery import carries_offered_block
    for index in optional if carried_first else ():
        if index in rows or not carries_offered_block(messages[index].get("content")):
            continue
        rows[index] = messages[index]
        candidate = render()
        if candidate is None:
            rows.pop(index)
        else:
            prepared = candidate

    for index in (index for index in optional if snapshot.skills_first and index in skill_notices):
        reserved_notice = rows[index]
        rows[index] = messages[index]
        candidate = render()
        if candidate is None:
            rows[index] = reserved_notice
        prepared = candidate or prepared
    if snapshot.skills_first:
        prepared = with_receipts(prepared, render, commands_give_way=floor_exception is None)

    # Captures already present in a required tool reply have priority over
    # another copy of the same page in a source panel.
    recent = set(snapshot.recent_source_keys)
    # Whole task windows admit public tests first. Keep that order when
    # fitting fresh task source alongside already requested reads.
    sources = sorted(snapshot.sources, key=lambda slot: (
        snapshot.source_first and slot.state == "DUE",
        slot.kind == "task_source",
        slot.key in recent, slot.last_use_ordinal,
        -slot.admission_ordinal if slot.kind == "task_source" else slot.admission_ordinal),
        reverse=True)
    # A multi-read exchange can put one fresh page in a tool reply and another
    # in a source panel. Grow both before spending space on retained context.
    due_keys = {slot.key for slot in due_reads}
    for fresh in (True, False):
        if not fresh:
            # They follow the pages just asked for and come before all other source.
            prepared = with_receipts(prepared, render, commands_give_way=floor_exception is None)
        group = [slot for slot in sources if (slot.key in due_keys) == fresh]
        for slot in group:
            if (slot.key in modes or (slot.key not in recent
                    and not (snapshot.source_first and slot.capture_ids)
                    and _fixed_tool_carrier(messages, slot.page) is None)):
                continue
            candidate = add_source(slot, allow_prefix=not snapshot.source_first)
            if candidate is None and snapshot.source_first and (
                    slot.state == "DUE" or (snapshot.hero_source_evidence
                                           and (slot.kind == "task_source" or slot.capture_ids))):
                # Leave the current exchange intact and reclaim space from the
                # owned history before trying to shorten a requested page.
                before = rows.copy()
                for index in tail - {frame_index}:
                    rows[index] = _compact_owned_tail(rows[index])
                if frame_index is not None:
                    compact = min(_envelope_variants(base), key=lambda value: len(value.fixed_body))
                    compact_frame = json.loads(compact.fixed_body)["messages"][frame_index]
                    if len(compact_frame["content"]) < len(rows[frame_index]["content"]):
                        rows[frame_index] = compact_frame
                candidate = add_source(slot, allow_prefix=False)
                if candidate is None and slot.kind == "task_source":
                    tools = fixed.get("tools", [])
                    fixed["tools"] = json.loads(compact_menu_snapshot(snapshot).fixed_body).get("tools", [])
                    candidate = add_source(slot, allow_prefix=False)
                    if candidate is None:
                        fixed["tools"] = tools
                if candidate is None and _focused_red_enabled():
                    # Prefer both. If focus alone crowds out a requested page, try the
                    # whole page once more with all other compacted facts intact.
                    without_focus = {
                        index: _compact_owned_tail(before[index], include_focus=False)
                        for index in tail - {frame_index}
                    }
                    if any(rows[index] != row for index, row in without_focus.items()):
                        rows.update(without_focus)
                        candidate = add_source(slot, allow_prefix=False)
                if candidate is None:
                    rows = before
            prepared = candidate or prepared
        if snapshot.source_first:
            for slot in group:
                if slot.key not in modes and (slot.state == "DUE"
                                              or (slot.capture_ids and not snapshot.hero_source_evidence)):
                    prepared = add_source(slot) or prepared
        for slot in reserved:
            if (slot.key in due_keys) != fresh:
                continue
            # Each sibling already has a progressing carrier. Spend the remaining
            # room on this turn's accepted reads before growing older native replies.
            selected.remove(slot)
            modes.pop(slot.key)
            prefixes.pop(slot.key)
            candidate = add_source(slot)
            if candidate is None:
                selected.append(slot)
                modes[slot.key] = DEGRADED
                prefixes[slot.key] = 1
            else:
                prepared = candidate
    if snapshot.hero_source_evidence:
        for slot in sources:
            if slot.key not in modes and slot.capture_ids:
                prepared = add_source(slot) or prepared
    working_notes = [index for index in optional if is_working_note(messages[index])]
    skill_kept = False
    for index in (index for index in optional if index not in working_notes):
        if index in skill_notices:
            # A body that does not fit leaves its notice and lets older context still be tried.
            reserved_notice = rows[index]
            rows[index] = messages[index]
            candidate = render()
            if candidate is not None:
                skill_kept = True
            else:
                alone, beside, _ = skill_notices[index]
                rows[index] = beside if skill_kept else alone
                candidate = render()
                if candidate is None:
                    rows[index] = reserved_notice
            prepared = candidate or prepared
            continue
        rows[index] = messages[index]
        candidate = render()
        if candidate is None:
            rows.pop(index)
            break
        prepared = candidate
    reserved_rows = dict(rows)
    if settle_skill_notices():
        candidate = render()
        if candidate is None:
            rows.clear()
            rows.update(reserved_rows)
        prepared = candidate or prepared
    selected_keys = set(modes)
    for slot in sources:
        if slot.key in recent or slot.key in selected_keys:
            continue
        prepared = add_source(slot) or prepared

    for index in working_notes:
        rows[index] = messages[index]
        candidate = render()
        if candidate is None:
            rows.pop(index)
        else:
            prepared = candidate

    # A smaller typed frame can make room for a native result that was removed
    # while fitting the original frame. Reprice it against the final assignment,
    # keeping its already-admitted host notices, whole sources and read cursors.
    if required and exchange_indexes and exchange_indexes.isdisjoint(native_reads | rows.keys()):
        rows.update((index, messages[index]) for index in exchange_indexes)
        restored = render()
        if restored is None:
            replies = [index for index in sorted(exchange_indexes, reverse=True)
                       if messages[index].get("role") == "tool"
                       and isinstance(messages[index].get("content"), str)]
            for index in replies:
                rows[index] = {**messages[index], "content": ""}
            restored = render()
            if restored is not None:
                for index in replies:
                    restored = grow_message(index, messages[index], restored)
        if restored is None:
            for index in exchange_indexes:
                rows.pop(index)
        else:
            prepared = restored

    # Fitting a large reply can shorten the panel and then end with room to spare. Use it for the whole panel.
    for index in sorted(tail - {frame_index}) if _finish_panel_enabled() else ():
        whole = _compact_owned_tail(messages[index])
        if index not in rows or rows[index] == messages[index] or whole["content"] == rows[index]["content"]:
            continue
        if not any(_is_finish_panel(chunk) and chunk not in str(rows[index]["content"])
                   for chunk in str(whole["content"]).split("\n\n")):
            continue
        shortened, rows[index] = rows[index], whole
        restored = render()
        if restored is None:
            rows[index] = shortened
        else:
            prepared = restored

    if not carried_first:
        shed = [messages[index] for index in optional if index not in rows
                and carries_offered_block(messages[index].get("content"))]
        if shed:
            # Fits that kept every carried row, or never had one, stay byte-identical.
            retried = prepare_omission(
                snapshot, measure=measure, frame_index=frame_index, newest_suffix=newest_suffix,
                original_task=original_task, strict_prompt_limit=strict_prompt_limit,
                offline_byte_limit=offline_byte_limit, reduced_prompt_limit=reduced_prompt_limit,
                done_dispatch_outcome=done_dispatch_outcome, carried_first=True,
                floor_exception=floor_exception, keep_task=keep_task)
            if isinstance(retried[0], PreparedCandidate) and all(
                    json.dumps(row["content"])[1:-1].encode() in retried[0].wire for row in shed):
                return retried

    if floor_exception is not None and any(rows.get(index) != messages[index] for index in short_receipts):
        # Everything else has its place. Only the results still need the room that required source may use.
        kept = dict(rows)
        rows.update((index, messages[index]) for index in short_receipts)
        in_exception = rendered_in_exception()
        if in_exception is not None:
            return in_exception
        rows.clear()
        rows.update(kept)
        prepared = with_receipts(prepared, render)

    omissions = source_omissions(snapshot, prepared)
    for index, row in enumerate(messages):
        if rows.get(index) != row:
            omissions.append(slot_bytes(f"message:{index}", "message", len(json.dumps(row).encode()),
                len(json.dumps(rows[index]).encode()) if index in rows else 0, role=row.get("role")))
    # Reducing the reply reserve can restore the entire request. Remove
    # the fallback notice only after checking the final, certified assignment.
    certificate = prepared.rendered.certificate
    if (not omissions and certificate.snapshot.omission_notice
            and not snapshot.omission_notice and not certificate.snapshot.omitted_wire_facts
            and fixed.get("tools") == original_tools):
        active = {oid for slot in snapshot.sources if slot.capture_ids for oid in slot.obligation_ids}
        represented = {oid for witness in certificate.witnesses if witness.mode == "FULL"
                       for oid in witness.obligation_ids}
        if active <= represented:
            prepared = with_notice(prepared, measure, strict_prompt_limit=strict_prompt_limit,
                                   enabled=False) or prepared
    suffix = tuple(rows[index] for index in sorted(suffix_indexes) if index in rows)
    return prepared, omissions, suffix
