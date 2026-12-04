"""Bounded continuation context for a large model turn without a tool action."""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping, MutableSequence
from typing import Any

from kernel_stateframe_message_layout import is_working_note


MAX_WORKING_NOTE_BYTES = 16 * 1024
# Default-off: on, tool calls from a reply cut at the output limit are never applied.
LENGTH_CUT_TOOL_REFUSAL_ENV = "STATEFRAME_LENGTH_CUT_TOOL_REFUSAL"
LENGTH_CUT_TOOL_REFUSAL_EVENT = "length_cut_tool_refusal"
LENGTH_CUT_TOOL_REFUSAL_ACTION = "length_cut_tool_refused"
LENGTH_CUT_TOOL_REFUSAL_RESULT = "LENGTH_CUT_TOOL_REFUSED"
LENGTH_CUT_TOOL_REFUSAL_NOTE = (
    "your last reply was cut off by the output limit before its tool call was complete, "
    "so none of those calls ran. Resend smaller edits: one short file, or one small "
    "str_replace per call."
)
MIN_COMPLETION_TOKENS = 8_000
WORKING_NOTE_HEADER = "[Model-authored working notes from the prior no-action turn]\n"
LENGTH_CUTOFF_FACT = (
    "your last turn hit the output limit while planning; make the first edit for the "
    "next 2-3 requirements now, with tool calls."
)
NO_ACTION_FACT = (
    "your last turn planned without acting; make the first edit for the next 2-3 "
    "requirements now, with tool calls."
)
TOOL_CALL_TRUNCATED_FACT = (
    "your last tool call was cut off by the output limit mid-argument; write large "
    "files in smaller pieces (create a short file, then append or str_replace the rest)"
)

REASONING_CUTOFF_SOURCE = "primary_reasoning_cutoff"
REASONING_RECOVERY_SUBMISSION = "primary_reasoning_recovery"
_PENDING_REASONING_RECOVERY = "_pending_primary_reasoning_recovery"


def _primary(capture: object) -> bool:
    from kernel_request_kind import PRIMARY

    return getattr(capture, "request_kind", None) == PRIMARY


def _unbounded_primary(body: Mapping[str, object], dialect: object) -> bool:
    from kernel_provider_dialect import LLAMA_CPP
    from stateframe.config.resolver import DEFAULT_REASONING_BUDGET_TOKENS

    maximum = body.get("max_tokens")
    template = body.get("chat_template_kwargs")
    model = body.get("model")
    return (
        dialect == LLAMA_CPP
        and type(body.get("reasoning_budget_tokens")) is int
        and body["reasoning_budget_tokens"] == -1
        and type(maximum) is int and maximum > DEFAULT_REASONING_BUDGET_TOKENS
        and isinstance(model, str) and bool(model)
        and body.get("tool_choice") in (None, "auto")
        and bool(body.get("tools"))
        and body.get("reasoning_effort") is None
        and body.get("continue_final_message") is not True
        and body.get("enable_thinking") is not False
        and (not isinstance(template, Mapping) or template.get("enable_thinking") is not False)
    )


def reasoning_cutoff_source(
    capture: object, body: Mapping[str, object], response: object, *, dialect: str, origin: str,
) -> dict[str, object] | None:
    """Identify the accepted physical reply eligible to bound one successor."""
    if not _primary(capture):
        return None
    choices = response.get("choices") if isinstance(response, Mapping) else None
    if not isinstance(choices, list) or len(choices) != 1:
        return None
    choice = choices[0]
    if not isinstance(choice, Mapping) or choice.get("finish_reason") != "length":
        return None
    if not _unbounded_primary(body, dialect):
        return None
    message = choice.get("message")
    if not isinstance(message, Mapping):
        return None
    reasoning = message.get("reasoning_content")
    content = message.get("content")
    if (not isinstance(reasoning, str) or not reasoning.strip()
            or (content is not None and (not isinstance(content, str) or content.strip()))
            or message.get("tool_calls") not in (None, [])
            or message.get("function_call") is not None
            or message.get("refusal") not in (None, "")):
        return None
    return {"origin": origin, "model": body.get("model")}


def remember_reasoning_cutoff(journal: object, event: Mapping[str, object]) -> None:
    source = event.get(REASONING_CUTOFF_SOURCE)
    response_id = event.get("event_id")
    if (isinstance(source, Mapping) and isinstance(response_id, str) and response_id
            and isinstance(source.get("origin"), str) and isinstance(source.get("model"), str)):
        setattr(journal, _PENDING_REASONING_RECOVERY, {
            "origin": source["origin"], "model": source["model"], "source_response_id": response_id,
        })


def _pending_reasoning_recovery(journal: object) -> dict[str, str] | None:
    if not hasattr(journal, _PENDING_REASONING_RECOVERY):
        setattr(journal, _PENDING_REASONING_RECOVERY, None)
        records = getattr(journal, "cached_records", None)
        if callable(records):
            # A reopened journal already verifies these events. Rebuild once,
            # using dispatch evidence to avoid replaying a consumed allowance.
            for event in reversed(records()):
                if event["kind"] == "request_submitted" and REASONING_RECOVERY_SUBMISSION in event:
                    break
                if event["kind"] == "response_received" and REASONING_CUTOFF_SOURCE in event:
                    remember_reasoning_cutoff(journal, event)
                    break
    return getattr(journal, _PENDING_REASONING_RECOVERY)


def prepare_reasoning_recovery(
    capture: object, body: Mapping[str, object], *, dialect: str, origin: str,
) -> Mapping[str, object]:
    """Apply the default bound before allocating or sealing a successor."""
    if not _primary(capture) or not _unbounded_primary(body, dialect):
        return body
    pending = _pending_reasoning_recovery(capture.journal)
    if pending is None or (pending["origin"], pending["model"]) != (origin, body.get("model")):
        return body
    from stateframe.config.resolver import DEFAULT_REASONING_BUDGET_TOKENS

    capture._reasoning_recovery_source_id = pending["source_response_id"]
    return {**body, "reasoning_budget_tokens": DEFAULT_REASONING_BUDGET_TOKENS}


def reasoning_recovery_submission(
    capture: object, body: Mapping[str, object],
) -> dict[str, object] | None:
    """Describe pending recovery at the next physical primary submission."""
    if not _primary(capture):
        return None
    pending = _pending_reasoning_recovery(capture.journal)
    if pending is None:
        return None
    from stateframe.config.resolver import DEFAULT_REASONING_BUDGET_TOKENS

    source = pending["source_response_id"]
    budget = body.get("reasoning_budget_tokens")
    return {
        "source_response_id": source,
        "reasoning_budget_tokens": budget,
        "applied": (getattr(capture, "_reasoning_recovery_source_id", None) == source
                    and budget == DEFAULT_REASONING_BUDGET_TOKENS),
    }


def consume_reasoning_recovery(journal: object) -> None:
    setattr(journal, _PENDING_REASONING_RECOVERY, None)


def _bounded_tail(value: str, byte_limit: int) -> str:
    raw = value.encode("utf-8", "replace")
    if len(raw) > byte_limit:
        raw = raw[-byte_limit:]
    return raw.decode("utf-8", "ignore")


def _has_working_note_header(message: Mapping[str, object]) -> bool:
    content = message.get("content")
    return (message.get("role") == "user" and isinstance(content, str)
            and content.startswith(WORKING_NOTE_HEADER))


def working_note_with_tail_bytes(
    message: Mapping[str, object], tail_bytes: int,
) -> dict[str, Any] | None:
    """Return a copy with a bounded reasoning suffix, or None for no note."""
    content = message.get("content")
    if (not (is_working_note(message) or _has_working_note_header(message))
            or not isinstance(content, str)
            or not content.startswith(WORKING_NOTE_HEADER)
            or type(tail_bytes) is not int or tail_bytes < 0):
        return None
    bounded = _bounded_tail(content[len(WORKING_NOTE_HEADER):], tail_bytes)
    if not bounded:
        return None
    result = dict(message)
    result["content"] = WORKING_NOTE_HEADER + bounded
    return result


def fit_working_note_tail(
    messages: MutableSequence[dict[str, Any]],
    fits: Callable[[], bool],
) -> tuple[int, int]:
    """Keep the largest recent note tail that fits, changing notes only."""
    positions = [index for index, message in enumerate(messages)
                 if isinstance(message, Mapping)
                 and (is_working_note(message) or _has_working_note_header(message))]
    original_bytes = sum(
        len(str(messages[index].get("content") or "").encode("utf-8"))
        for index in positions
    )
    if not positions or fits():
        return original_bytes, 0

    latest_index = positions[-1]
    template = dict(messages[latest_index])
    content = template.get("content")
    tail = (content[len(WORKING_NOTE_HEADER):]
            if isinstance(content, str) and content.startswith(WORKING_NOTE_HEADER)
            else "")
    tail_bytes = len(tail.encode("utf-8"))
    insertion_index = latest_index - (len(positions) - 1)
    for index in reversed(positions):
        messages.pop(index)
    if not fits() or tail_bytes <= 0:
        return 0, original_bytes

    low, high = 0, tail_bytes
    while low < high:
        middle = (low + high + 1) // 2
        note = working_note_with_tail_bytes(template, middle)
        if note is None:
            high = middle - 1
            continue
        index = min(insertion_index, len(messages))
        messages.insert(index, note)
        candidate_fits = fits()
        messages.pop(index)
        if candidate_fits:
            low = middle
        else:
            high = middle - 1

    note = working_note_with_tail_bytes(template, low)
    if note is not None:
        messages.insert(min(insertion_index, len(messages)), note)
    kept = len(note["content"].encode("utf-8")) if note is not None else 0
    return kept, max(0, original_bytes - kept)


def settle_empty_turn_recovery(
    journal: object,
    messages: object,
    *,
    fitted_request_id: object = None,
) -> int:
    """Journal fitted note byte counts for queued FRAMEFIT5 recoveries."""
    pending = getattr(journal, "_empty_turn_recovery_pending", None)
    if not isinstance(pending, list) or not pending:
        return 0
    rows = messages if isinstance(messages, (list, tuple)) else ()
    contents = [row.get("content") for row in rows if isinstance(row, Mapping)]
    facts = {value for value in contents if isinstance(value, str)}
    note_bytes = sum(
        len(value.encode("utf-8")) for value in contents
        if isinstance(value, str) and value.startswith(WORKING_NOTE_HEADER)
    )
    emit = getattr(journal, "emit", None)
    if not callable(emit):
        return 0
    kept_by_index: dict[int, int] = {}
    remaining_note_bytes = note_bytes
    for index in range(len(pending) - 1, -1, -1):
        row = pending[index]
        if not isinstance(row, Mapping) or row.get("fact") not in facts:
            continue
        original = row.get("notes_bytes")
        original = original if type(original) is int and original >= 0 else 0
        kept = min(original, remaining_note_bytes)
        kept_by_index[index] = kept
        remaining_note_bytes -= kept
    settled = 0
    remaining = []
    for index, row in enumerate(pending):
        if not isinstance(row, Mapping) or row.get("fact") not in facts:
            remaining.append(row)
            continue
        original = row.get("notes_bytes")
        original = original if type(original) is int and original >= 0 else 0
        kept = kept_by_index.get(index, 0)
        fields = {key: value for key, value in row.items() if key != "fact"}
        fields.update(
            notes_bytes_kept=kept,
            notes_bytes_dropped=max(0, original - kept),
            fitted_request_id=fitted_request_id,
            dispatch=False,
        )
        emit("empty_turn_recovery", **fields)
        settled += 1
    if remaining:
        try:
            journal._empty_turn_recovery_pending = remaining
        except (AttributeError, TypeError):
            pass
    else:
        try:
            delattr(journal, "_empty_turn_recovery_pending")
        except (AttributeError, TypeError):
            pass
    return settled


def append_length_cutoff_recovery(
    messages: MutableSequence[dict[str, Any]],
    *,
    finish_reason: object,
    tool_calls: object,
    reasoning_content: object,
    completion_tokens: object = None,
    content: object = None,
    turn: object = None,
    journal: object = None,
    request_id: object = None,
    tool_call_truncated_by_limit: bool = False,
    defer_journal: bool = False,
) -> bool:
    """Append bounded notes or a host fact after a cutoff or large no-action send.

    The notes are user-role scaffolding in the removable history ledger, so the
    request diet can drop them before source evidence. Their text remains
    model-authored, while the separate one-line fact is host-authored.
    """
    if bool(tool_calls):
        return False

    reasoning = reasoning_content if isinstance(reasoning_content, str) else ""
    response_content = content if isinstance(content, str) else ""
    completion_is_large = (
        type(completion_tokens) is int and completion_tokens >= MIN_COMPLETION_TOKENS
    )
    reasoning_only = bool(reasoning.strip()) and not response_content.strip()
    is_tool_call_truncation = tool_call_truncated_by_limit is True
    is_length_finish = is_tool_call_truncation or finish_reason == "length"
    if not (is_tool_call_truncation or is_length_finish
            or completion_is_large or reasoning_only):
        return False

    header_bytes = len(WORKING_NOTE_HEADER.encode("utf-8"))
    tail = _bounded_tail(reasoning, MAX_WORKING_NOTE_BYTES - header_bytes)
    notes_bytes = 0
    if tail:
        note = WORKING_NOTE_HEADER + tail
        notes_bytes = len(note.encode("utf-8"))
        messages.append({
            "role": "user",
            "content": note,
            "_request_budget_section": "history_ledger",
            "_stateframe_model_working_note": True,
        })
    # The turn changes even when a no-action response repeats its reasoning or
    # the request diet omits the working notes.
    fact = (TOOL_CALL_TRUNCATED_FACT if is_tool_call_truncation else
            LENGTH_CUTOFF_FACT if is_length_finish else NO_ACTION_FACT)
    if type(turn) is int and not is_tool_call_truncation:
        event = "cutoff" if is_length_finish else "no-action response"
        fact += f" The {event} occurred on turn {turn}."
    messages.append({"role": "user", "content": fact})
    emit = getattr(journal, "emit", None)
    fields = {
        "producer": "kernel_length_cutoff",
        "request_id": request_id,
        "step": turn,
        "finish_reason": finish_reason,
        "completion_tokens": completion_tokens,
        "notes_bytes": notes_bytes,
        "fact": fact,
    }
    framefit5_message = any(
        isinstance(message, Mapping)
        and message.get("role") == "user"
        and "stateframe-framefit5/1" in str(message.get("content") or "")
        for message in messages
    )
    if (defer_journal or framefit5_message) and callable(emit):
        pending = getattr(journal, "_empty_turn_recovery_pending", None)
        if not isinstance(pending, list):
            pending = []
        pending.append(fields)
        try:
            journal._empty_turn_recovery_pending = pending
        except (AttributeError, TypeError):
            emit("empty_turn_recovery", **{
                key: value for key, value in fields.items() if key != "fact"
            }, notes_bytes_kept=notes_bytes, notes_bytes_dropped=0, dispatch=False)
    elif callable(emit):
        emit("empty_turn_recovery", **{
            key: value for key, value in fields.items() if key != "fact"
        }, notes_bytes_kept=notes_bytes, notes_bytes_dropped=0, dispatch=False)
    return True


def length_cut_tool_refusal_mode() -> str:
    value = str(os.environ.get(LENGTH_CUT_TOOL_REFUSAL_ENV, "off") or "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{LENGTH_CUT_TOOL_REFUSAL_ENV} must be off or on")
    return value


def length_cut_tool_refusal_enabled() -> bool:
    return length_cut_tool_refusal_mode() == "on"


def _call_name(call: object) -> str:
    function = call.get("function") if isinstance(call, Mapping) else None
    name = function.get("name") if isinstance(function, Mapping) else None
    return name if isinstance(name, str) else ""


def refuse_length_cut_tool_calls(
    messages: MutableSequence[dict[str, Any]],
    *,
    calls: object,
    finish_reason: object,
    content: object = None,
    turn: object = None,
    journal: object = None,
    request_id: object = None,
) -> tuple[str, ...] | None:
    """Refuse the tool calls of a length-cut reply when the switch is on.

    Returns the refused tool names, or None when the reply proceeds unchanged.
    The cut calls never enter the wire history: only the reply text and a
    user-voice note are appended, so no tool_call is left without a reply.
    The caller must not dispatch anything when this returns a tuple.
    """
    if not length_cut_tool_refusal_enabled() or finish_reason != "length":
        return None
    if not isinstance(calls, (list, tuple)) or not calls:
        return None
    names = tuple(_call_name(call) for call in calls)
    messages.append({"role": "assistant", "content": content if isinstance(content, str) else ""})
    messages.append({"role": "user", "content": LENGTH_CUT_TOOL_REFUSAL_NOTE})
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(LENGTH_CUT_TOOL_REFUSAL_EVENT, request_id=request_id, step=turn,
             finish_reason=finish_reason, refused_calls=list(names), dispatch=False)
    return names


__all__ = [
    "LENGTH_CUTOFF_FACT",
    "LENGTH_CUT_TOOL_REFUSAL_ACTION",
    "LENGTH_CUT_TOOL_REFUSAL_ENV",
    "LENGTH_CUT_TOOL_REFUSAL_EVENT",
    "LENGTH_CUT_TOOL_REFUSAL_NOTE",
    "LENGTH_CUT_TOOL_REFUSAL_RESULT",
    "MAX_WORKING_NOTE_BYTES",
    "MIN_COMPLETION_TOKENS",
    "NO_ACTION_FACT",
    "TOOL_CALL_TRUNCATED_FACT",
    "WORKING_NOTE_HEADER",
    "append_length_cutoff_recovery",
    "fit_working_note_tail",
    "is_working_note",
    "length_cut_tool_refusal_enabled",
    "length_cut_tool_refusal_mode",
    "refuse_length_cut_tool_calls",
    "settle_empty_turn_recovery",
    "working_note_with_tail_bytes",
]
