"""Effect-only authority for a model-planned, ordered native action batch."""
from __future__ import annotations

import hashlib
import json
import os

from kernel_continuation_state import ContinuationError
from kernel_measurement import digest

KINDS = frozenset({"native_batch_received", "native_batch_action_selected",
                  "native_batch_action_closed", "native_batch_discarded",
                  "native_batch_calls_held",
                  "native_batch_unexecuted", "native_batch_action_unresolved",
                  "request_source_closure", "working_set_response"})
VALIDATION_KINDS = KINDS | frozenset({
    "action_outcome_closed", "request_prepared", "request_final_wire_prepared",
})


def enabled() -> bool:
    value = os.environ.get("KERNEL_NATIVE_PREFIX_AUTHORITY", "0")
    if value not in {"0", "1"}:
        raise ValueError("KERNEL_NATIVE_PREFIX_AUTHORITY must be 0 or 1")
    return value == "1"


def require(condition, message):
    if not condition:
        raise ContinuationError("native prefix: " + message)


def one(rows, message):
    require(len(rows) == 1, message)
    return rows[0]


def arguments(call):
    try:
        value = json.loads(call["function"]["arguments"])
    except (KeyError, TypeError, ValueError) as error:
        raise ContinuationError("native prefix: invalid arguments") from error
    require(isinstance(value, dict), "arguments must be an object")
    return value


def argument_hash(value):
    return digest({k: v for k, v in value.items() if k not in {"why", "reason"}})


def delivered_source(messages, path, revision):
    # Only complete host source blocks count. References and prose never count.
    for message in messages:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, str):
            continue
        from kernel_source_presentation import strip_callsite_census
        content = strip_callsite_census(content)
        prefix = f"[Working source: {path}]\n"
        candidates = [content[len(prefix):]] if content.startswith(prefix) else []
        if content.startswith(prefix + "Coverage: COMPLETE FILE;"):
            from kernel_source_presentation import working_source_block
            raw = content[len(prefix):].partition("\n")[2]
            if working_source_block(path, raw, exists=True) == content:
                candidates.append(raw)
        if content.startswith(f"[Current source: {path}]\n[Model source window]\n"):
            if __package__:
                from .kernel_request_source_window import complete_model_source
            else:
                from kernel_request_source_window import complete_model_source
            raw = complete_model_source(content, path=path, revision=revision)
            if raw is not None:
                return raw
        header = f"[Retained source: {path}]\n[Source metadata]\n"
        marker, end = f"\n[Source content: {path}]\n", f"\n[End source content: {path}]"
        if content.startswith(header) and marker in content and content.endswith(end):
            metadata, raw = content[len(header):].split(marker, 1)
            try:
                meta = json.loads(metadata)
            except ValueError:
                continue
            if (meta.get("path") == path and meta.get("revision") == revision
                    and meta.get("freshness") == "current" and meta.get("start_line") == 1
                    and meta.get("start_column", 0) == 0
                    and meta.get("omitted_chars_in_selection") == 0
                    and meta.get("more_content_available") is False):
                candidates.append(raw[:-len(end)])
        # STATEFRAME_REREAD_FIX: plain "[Current source: path]" blocks are the same
        # complete source under another label; still hash-verified below.
        from kernel_reread_fix import enabled as _reread_fix_enabled
        if _reread_fix_enabled():
            from kernel_reread_fix import current_source_candidates
            candidates.extend(current_source_candidates(content, path))
        for raw in candidates:
            if "sha256:" + hashlib.sha256(raw.encode()).hexdigest() == revision:
                return raw
    raise ContinuationError("native prefix: complete target source was not delivered")


def _origin_delivery(evidence, selected):
    origin = selected.get("origin_request_id")
    events = evidence.native_validation_events(origin)
    batch = one([e for e in events if e["kind"] == "native_batch_received"
                 and e.get("request_id") == origin], "missing or duplicate batch")
    response = evidence.event(batch.get("origin_response_event_id"), "response_received")
    submitted = evidence.event(response.get("transport_attempt_id"), "request_submitted")
    require(submitted["sequence"] < response["sequence"] < batch["sequence"]
            < selected["sequence"], "invalid proposal order")
    require(response.get("request_id") == submitted.get("request_id") == origin
            and submitted.get("snapshot_id") == batch.get("origin_snapshot_id"),
            "foreign proposal")
    from kernel_native_prefix_delivery import submitted_payload, validate_prepared_delivery
    payload = submitted_payload(evidence, submitted)
    prepared = one([e for e in events if e["kind"] == "request_prepared"
                    and e.get("request_id") == origin], "missing or duplicate prepared request")
    final_delivery = validate_prepared_delivery(evidence.final_delivery_events(submitted), prepared, submitted, payload)
    return events, batch, response, prepared, payload, final_delivery


def queued_unit_edit_messages(evidence, queue, *, request_id, snapshot_id, path, revision):
    """Resolve the generating send for this selected sibling at the same file revision."""
    require(evidence.native_prefix, "authority disabled")
    selected = evidence.event(queue.selected_ref, "native_batch_action_selected")
    index = selected.get("batch_index")
    require(type(index) is int and 0 < index < 16 and index == queue.index - 1
            and selected.get("new_model_request") is False
            and selected.get("request_id") == request_id
            and selected.get("dispatch_snapshot_id") == snapshot_id
            and selected.get("origin_request_id") == queue.origin
            and selected.get("origin_response_event_id") == queue.origin_response_event_id
            and selected.get("origin_snapshot_id") == queue.origin_snapshot, "foreign queued selection")
    _events, batch, response, _prepared, payload, final = _origin_delivery(evidence, selected)
    require(final and response.get("event_id") == queue.origin_response_event_id
            and batch.get("origin_snapshot_id") == queue.origin_snapshot, "foreign generating send")
    binding = batch.get("origin_binding")
    files = binding.get("product_files") if isinstance(binding, dict) else None
    require(isinstance(files, dict) and files.get(path) == revision, "target revision changed")
    messages = payload.get("messages")
    require(isinstance(messages, list), "missing delivered messages")
    # The single-action gate accepts empty input immediately. A queued action must
    # still have actually received that empty file on the generating request.
    if revision == "sha256:" + hashlib.sha256(b"").hexdigest():
        delivered_source(messages, path, revision)
    return messages


def validate(evidence, state, data):
    from kernel_continuation_evidence import binding_versions
    require(evidence.native_prefix, "authority disabled")
    require(data.get("native_selected_ref") not in evidence.native_consumed, "selection already consumed")
    selected = evidence.event(data.get("native_selected_ref"), "native_batch_action_selected")
    fence = evidence.event(data.get("dispatch_ref"), "step_dispatch_binding")
    index = selected.get("batch_index")
    require(type(index) is int and 0 < index < 16, "not a queued action")
    require(selected["sequence"] < fence["sequence"], "selection follows dispatch")
    require(selected.get("request_id") == data.get("request_id")
            and selected.get("dispatch_snapshot_id") == data.get("snapshot_id"),
            "selection belongs to another request")
    origin = selected.get("origin_request_id")
    events, batch, response, prepared, payload, final_delivery = _origin_delivery(evidence, selected)
    choices = response.get("response", {}).get("choices", [])
    require(len(choices) == 1 and choices[0].get("finish_reason") != "length",
            "ambiguous or truncated provider choice")
    calls = batch.get("calls")
    require(isinstance(calls, list) and 1 < len(calls) <= 16
            and calls == choices[0].get("message", {}).get("tool_calls")
            and index < len(calls), "proposal calls differ")
    require(all(isinstance(c, dict) and isinstance(c.get("function"), dict)
                and isinstance(c["function"].get("name"), str)
                and isinstance(c["function"].get("arguments"), str) for c in calls),
            "malformed proposal")
    done = [i for i, call in enumerate(calls) if call["function"]["name"] == "done"]
    require(not done or done == [len(calls)-1], "done must be unique and final")
    # Future siblings cannot poison an earlier valid effect. The queue owns
    # whole-list syntax and done ordering; this proof owns only the selected prefix.
    # Calls the host held after a rejected edit never ran and are not part of the replayed prefix.
    # Only under STATEFRAME_BATCH_INDEPENDENT_EDITS; off keeps the v0.12.32 proof untouched.
    from kernel_batch_independent_edits import enabled as independent_enabled
    switch = independent_enabled()
    held = _held_positions(events, origin, batch, selected) if switch else set()
    require(index not in held, "selected call was held")
    args = [None if i in held else arguments(c) for i, c in enumerate(calls[:index+1])]
    names = [c["function"]["name"] for c in calls[:index+1]]
    from kernel_continuation_evidence import READ_ONLY, result_class_disposition
    from kernel_continuation_menu_authority import EDIT_TOOLS
    ran = [name for number, name in enumerate(names) if number not in held]
    require(all(name in EDIT_TOOLS | READ_ONLY | {"run_tests"} for name in ran),
            "prefix action has no replay contract")
    menu = payload.get("tools")
    require(isinstance(menu, list) and all(name in {
        item.get("function", {}).get("name") for item in menu if isinstance(item, dict)
    } for name in ran), "prefix tool was not offered")
    expected = batch.get("origin_binding")
    require(isinstance(expected, dict), "missing origin binding")
    from kernel_native_effect_chain import OrderedSources, revision
    from kernel_native_shell_calls import TOOL as SHELL
    from kernel_native_shell_calls import replay_shell, shell_receipt
    from kernel_native_tools import closed_receipt_status
    sources = OrderedSources(events, prepared, payload, expected, final_delivery=final_delivery,
                             source_evidence=evidence, edit_mode=batch.get("edit_authority_mode"),
                             shell_sources=data.get("native_sources"))
    prior_sequence = batch["sequence"]
    rejected: list[dict] = []
    for number in range(index + 1):
        if number in held:
            continue
        selection = one([e for e in events if e["kind"] == "native_batch_action_selected"
                         and e.get("origin_request_id") == origin and e.get("batch_index") == number],
                        "missing or duplicate selection")
        call_id = f"native_{origin}_{number}"
        require(selection["sequence"] > prior_sequence
                and selection.get("origin_response_event_id") == response["event_id"]
                and selection.get("origin_snapshot_id") == batch.get("origin_snapshot_id")
                and selection.get("tool_call", {}).get("id") == call_id
                and selection["tool_call"].get("provider_call_id") == calls[number].get("id")
                and selection["tool_call"].get("function") == calls[number]["function"],
                "selection does not match original proposal")
        if number == index:
            if switch:
                _require_independent_of_rejected(names[number], args[number], rejected)
            from kernel_native_created_check import verify_final
            if not verify_final(batch, payload, expected, number, names, args,
                                final_delivery=final_delivery):
                sources.apply(names[number], args[number], number, pending=True)
            require(selection["event_id"] == selected["event_id"], "wrong selected index")
            break
        closed = one([e for e in events if e["kind"] == "native_batch_action_closed"
                      and e.get("origin_request_id") == origin and e.get("batch_index") == number],
                     "missing or duplicate prefix closure")
        outcome = one([e for e in events if e["kind"] == "action_outcome_closed"
                       and e.get("record", {}).get("step_record_id") == closed.get("step_record_id")],
                      "missing prefix step")
        _, record = evidence._closed(outcome["event_id"])
        ran_shell = (names[number] == SHELL
                     and closed_receipt_status(SHELL, record.get("result")) == "APPLIED")
        if switch and names[number] in EDIT_TOOLS and not ran_shell and record.get("result") != "APPLIED":
            # A refused or no-change edit left the workspace as it was and has no applied effect.
            _require_rejected_edit_inert(state, selection, outcome, closed, record, call_id, names[number],
                                         args[number], expected, data)
            status = closed_receipt_status(names[number], record.get("result"))
            if status != "APPLIED":
                # Rejected: later siblings may continue only when independent of it. A NO_OP
                # edit settled as a success that changed nothing, so it constrains nobody.
                _require_independent_of_rejected(names[number], args[number], rejected, rejected_edit=True)
                rejected.append(_rejected_row(names[number], args[number], outcome_known=status != "UNKNOWN"))
            expected, prior_sequence = record["after_binding"], closed["sequence"]
            continue
        path = sources.apply(names[number], args[number], number, pending=False)
        effect = state.effects.get(record.get("continuation_effect_id"))
        if (names[number] not in EDIT_TOOLS
                and result_class_disposition(names[number], record.get("result")) != "settled_applied"):
            # A lookup or check that failed changed no file, so later calls may still run.
            _require_failed_call_inert(effect, selection, outcome, closed, record, call_id, names[number],
                                       args[number], expected, data)
            prior_sequence = closed["sequence"]
            continue
        require(selection["sequence"] < outcome["sequence"] < closed["sequence"]
                and closed.get("tool_call_id") == call_id
                and closed.get("origin_response_event_id") == response["event_id"]
                and closed.get("result") == record.get("result")
                and record.get("tool") == names[number]
                and record.get("arguments_hash") == argument_hash(args[number])
                and record.get("continuation_id") == data.get("intention_id")
                and (ran_shell or names[number] not in EDIT_TOOLS or record.get("result") == "APPLIED")
                and effect is not None and effect.status in ({"applied", "not_applied"} if ran_shell else {"applied"})
                and effect.tool == names[number]
                and effect.arguments_hash == record.get("arguments_hash")
                and effect.intention_id == data.get("intention_id")
                and effect.receipt_ref == outcome["event_id"]
                and effect.dependencies == binding_versions(expected)
                and record.get("before_binding") == expected, "prefix lacks successful bound effect")
        after = record.get("after_binding")
        require(isinstance(after, dict), "missing resulting binding")
        if ran_shell:
            receipts = [evidence.receipts.get(ref) for ref in record.get("receipt_ids", ())]
            receipt = shell_receipt([row["receipt"] for row in receipts if row is not None],
                                    record.get("result"))
            sources.changed_by_shell(replay_shell(record, receipt, effect), after)
            expected, prior_sequence = after, closed["sequence"]
            continue
        before_files, after_files = expected.get("product_files", {}), after.get("product_files", {})
        if path is None:
            require(after == expected, "non-mutating prefix changed workspace binding")
        else:
            planned_files = dict(before_files)
            planned_files[path] = revision(sources.texts[path])
            require(after_files == planned_files,
                    "prefix result differs from exact declared replacement or changed another product")
        ignored = {"artifact", "product_revision", "product_files"}
        require({k: v for k, v in expected.items() if k not in ignored}
                == {k: v for k, v in after.items() if k not in ignored},
                "prefix changed harness or environment")
        expected, prior_sequence = after, closed["sequence"]
    require(not any(e["kind"] in {"native_batch_discarded", "native_batch_unexecuted",
                                 "native_batch_action_unresolved"}
                    and e.get("origin_request_id") == origin
                    and batch["sequence"] < e["sequence"] < selected["sequence"]
                    for e in events), "batch was abandoned")
    require(expected == data.get("current_binding"), "unexpected workspace change")
    require(data.get("tool") == names[index]
            and data.get("arguments_hash") == argument_hash(args[index]), "wrong dispatched edit")
    require(not any(effect.dispatch_ref == fence["event_id"]
                    or effect.request_id == selected["request_id"]
                    for effect in state.effects.values()), "selection already consumed")


def _held_positions(events, origin, batch, selected) -> set[int]:
    """Batch positions the host held after a rejected edit (journaled, never selected)."""
    positions: set[int] = set()
    prefix = f"native_{origin}_"
    for event in events:
        if event["kind"] != "native_batch_calls_held" or event.get("origin_request_id") != origin:
            continue
        require(batch["sequence"] < event["sequence"], "held calls out of order")
        if event["sequence"] > selected["sequence"]:
            continue  # held after this selection; it cannot be part of this prefix
        for call in event.get("calls", ()):
            call_id = call.get("id") if isinstance(call, dict) else None
            require(isinstance(call_id, str) and call_id.startswith(prefix)
                    and call_id[len(prefix):].isdecimal(), "malformed held call")
            positions.add(int(call_id[len(prefix):]))
    return positions


def _edit_path(tool, args):
    from kernel_batch_independent_edits import edit_path, normalize_path
    return normalize_path(edit_path(tool, args))


def _rejected_row(tool, args, *, outcome_known: bool) -> dict:
    """Lexical identity of a rejected prefix edit (the live queue also resolves the real path)."""
    from kernel_batch_independent_edits import path_key, reference_tokens
    path = _edit_path(tool, args) if outcome_known else None
    return {"path": path, "key": path_key(path), "tokens": reference_tokens(path) if path else ()}


def _require_independent_of_rejected(tool, args, rejected, *, rejected_edit=False) -> None:
    """After a rejected edit only reads and edits of other, unmentioning files may be selected."""
    if not rejected:
        return
    from kernel_batch_independent_edits import FILE_EDIT_TOOLS, mentions, path_key
    from kernel_continuation_evidence import READ_ONLY
    if tool in READ_ONLY and not rejected_edit:
        return
    target = _edit_path(tool, args)
    key = path_key(target)
    require(tool in FILE_EDIT_TOOLS and key is not None
            and all(row["key"] is not None and row["key"] != key and not mentions(args, row["tokens"])
                    for row in rejected),
            "queued action follows a rejected edit it may depend on")


def _require_rejected_edit_inert(state, selection, outcome, closed, record, call_id, tool, args,
                                 expected, data) -> None:
    """A rejected prefix edit must be a recorded non-effect that left the workspace unchanged."""
    effect = state.effects.get(record.get("continuation_effect_id"))
    require(selection["sequence"] < outcome["sequence"] < closed["sequence"]
            and closed.get("tool_call_id") == call_id and closed.get("result") == record.get("result")
            and closed.get("origin_response_event_id") == selection.get("origin_response_event_id")
            and record.get("tool") == tool and record.get("arguments_hash") == argument_hash(args)
            and record.get("continuation_id") == data.get("intention_id")
            and (effect is None or effect.status != "applied")
            and record.get("before_binding") == expected and record.get("after_binding") == expected,
            "rejected prefix edit is not an inert recorded refusal")


def _require_failed_call_inert(effect, selection, outcome, closed, record, call_id, tool, args,
                               expected, data) -> None:
    """A failed lookup or check must be settled, or never dispatched, and leave the workspace unchanged."""
    dispatched = record.get("continuation_effect_id") is not None
    require(selection["sequence"] < outcome["sequence"] < closed["sequence"]
            and closed.get("tool_call_id") == call_id and closed.get("result") == record.get("result")
            and closed.get("origin_response_event_id") == selection.get("origin_response_event_id")
            and record.get("tool") == tool
            and (effect is not None and effect.status == "not_applied" and effect.tool == tool
                 and record.get("arguments_hash") == argument_hash(args)
                 and record.get("continuation_id") == data.get("intention_id")
                 if dispatched else effect is None and not record.get("execution_receipt_ids"))
            and record.get("before_binding") == expected and record.get("after_binding") == expected,
            "an earlier failed call has no settled outcome or changed the workspace")
