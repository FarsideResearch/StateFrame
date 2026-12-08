"""Raise the output budget after a main solver turn ends at the length limit without acting.

A main solver reply that finishes with ``finish_reason == "length"`` and no tool call spent its whole
output window on reasoning. Resending the same request with the same window repeats the stall. With the
switch on, the next main request gets a larger output window and a bounded user note that carries the
tail of the cut reasoning, so the model continues instead of thinking from zero.

State is plain data in the journal: every main response records ``length_stop_budget_state`` on its
``response_received`` event, and a reopened journal rebuilds the state from those events. The note
travels through the carried-block seam, which places it before the newest user turn.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

MODE_ENV = "STATEFRAME_LENGTH_STOP_BUDGET"
FACTOR_ENV = "STATEFRAME_LENGTH_STOP_BUDGET_FACTOR"
TAIL_ENV = "STATEFRAME_LENGTH_STOP_TAIL_CHARS"
DEFAULT_FACTOR = 2
FACTOR_RANGE = (1, 4)
DEFAULT_TAIL_CHARS = 2000
TAIL_RANGE = (0, 8000)

SOURCE_KEY = "length_stop_budget_state"
RAISED_EVENT = "length_stop_budget_raised"
NOTE_NAME = "length_stop_note"
NOTE_HEADER = "[PREVIOUS TURN RAN OUT OF OUTPUT BUDGET WHILE REASONING]"
NOTE_FOOTER = "Continue from here and act with a tool call."
REASONING_BUDGET_KEY = "reasoning_budget_tokens"
_OUTPUT_KEYS = ("max_completion_tokens", "max_tokens")
_STATE_ATTR = "_length_stop_budget_state"
_RAISED_ATTR = "_length_stop_budget_raised"


def mode() -> str:
    value = str(os.environ.get(MODE_ENV, "off") or "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def enabled() -> bool:
    return mode() == "on"


def _bounded_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    text = raw.strip()
    if not (text.isascii() and text.isdecimal()) or not low <= int(text) <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}")
    return int(text)


def factor() -> int:
    return _bounded_int(FACTOR_ENV, DEFAULT_FACTOR, *FACTOR_RANGE)


def tail_chars() -> int:
    return _bounded_int(TAIL_ENV, DEFAULT_TAIL_CHARS, *TAIL_RANGE)


def _primary(capture: object) -> bool:
    from kernel_request_kind import PRIMARY

    return getattr(capture, "request_kind", None) == PRIMARY


def _valid_state(value: object) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    consecutive, tail = value.get("consecutive"), value.get("tail", "")
    if type(consecutive) is not int or consecutive < 0 or not isinstance(tail, str):
        return None
    return {"consecutive": consecutive, "tail": tail if consecutive else ""}


def state(journal: object) -> dict[str, Any]:
    """The latest main-response state; a reopened journal rebuilds it once from its records."""
    if not hasattr(journal, _STATE_ATTR):
        found: dict[str, Any] = {"consecutive": 0, "tail": ""}
        records = getattr(journal, "cached_records", None)
        if callable(records):
            for event in reversed(records()):
                restored = _valid_state(event.get(SOURCE_KEY)) if event.get("kind") == "response_received" else None
                if restored is not None:
                    found = restored
                    break
        try:
            setattr(journal, _STATE_ATTR, found)
        except (AttributeError, TypeError):
            return found
    return getattr(journal, _STATE_ATTR)


def _reply(response: object) -> Mapping[str, object] | None:
    choices = response.get("choices") if isinstance(response, Mapping) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
        return None
    return choices[0]


def response_source(capture: object, response: object) -> dict[str, Any] | None:
    """State to record on a main response, or None when nothing changes.

    A length finish with no tool call extends the streak; any other main reply ends a streak
    that was running. Side calls never count.
    """
    if not enabled() or not _primary(capture):
        return None
    choice = _reply(response)
    if choice is None:
        return None
    previous = state(getattr(capture, "journal", None))["consecutive"]
    message = choice.get("message")
    message = message if isinstance(message, Mapping) else {}
    acted = bool(message.get("tool_calls")) or message.get("function_call") is not None
    if choice.get("finish_reason") == "length" and not acted:
        reasoning = message.get("reasoning_content")
        limit = tail_chars()
        tail = reasoning[-limit:] if isinstance(reasoning, str) and limit else ""
        return {"consecutive": previous + 1, "tail": tail}
    return {"consecutive": 0, "tail": ""} if previous else None


def remember(journal: object, event: Mapping[str, object]) -> None:
    restored = _valid_state(event.get(SOURCE_KEY))
    if restored is not None:
        try:
            setattr(journal, _STATE_ATTR, restored)
        except (AttributeError, TypeError):
            pass


def planned_budget(current: int, *, configured: int, scale: int, consecutive: int,
                   room: int | None) -> tuple[int, int] | None:
    """(previous request's output tokens, this request's) after ``consecutive`` length stops.

    The engine does not know a provider's own output ceiling, so the configured output budget
    times the factor is the ceiling, further bounded by the room left after the prompt. Returns
    None when no raise is possible.
    """
    if consecutive < 1 or current < 1 or scale < 2:
        return None
    ceiling = max(current, configured) * scale
    if room is not None:
        ceiling = min(ceiling, room)
    if ceiling <= current:
        return None
    return (min(current * scale ** (consecutive - 1), ceiling),
            min(current * scale ** consecutive, ceiling))


def _output_room(capture: object, body: Mapping[str, object]) -> int | None:
    """Context tokens left for output after the prompt and the sealed safety margin."""
    from kernel_context import token_estimate
    from kernel_request_budget import ENDPOINT_SIZE
    from kernel_request_seal import context_window_and_margin

    window, margin = context_window_and_margin(capture)
    prompt = token_estimate({"messages": body.get("messages", []), "tools": body.get("tools", [])})
    prompt = min(prompt, ENDPOINT_SIZE.prompt_budget)
    return max(0, window - prompt - margin)


def apply_budget(capture: object, body: Mapping[str, object]) -> Mapping[str, object]:
    """Return the body with the raised output window for the request after a length stop."""
    if not enabled() or not _primary(capture):
        return body
    journal = getattr(capture, "journal", None)
    consecutive = state(journal)["consecutive"]
    key = next((name for name in _OUTPUT_KEYS if type(body.get(name)) is int), None)
    if consecutive < 1 or key is None:
        return body
    from kernel_endpoint_size import ENDPOINT_SIZE

    current = body[key]
    plan = planned_budget(current, configured=ENDPOINT_SIZE.output_tokens, scale=factor(),
                          consecutive=consecutive, room=_output_room(capture, body))
    if plan is None:
        return body
    previous, target = plan
    raised = {**body, key: target}
    reasoning = body.get(REASONING_BUDGET_KEY)
    if type(reasoning) is int and reasoning > 0:
        raised[REASONING_BUDGET_KEY] = reasoning * target // current
    request_id = getattr(capture, "request_id", None)
    emit = getattr(journal, "emit", None)
    if callable(emit) and getattr(journal, _RAISED_ATTR, None) != request_id:
        emit(RAISED_EVENT, producer="kernel_length_stop_budget", request_id=request_id,
             from_tokens=previous, to_tokens=target, tail_chars=len(state(journal)["tail"]),
             consecutive=consecutive, dispatch=False)
        try:
            setattr(journal, _RAISED_ATTR, request_id)
        except (AttributeError, TypeError):
            pass
    return raised


def note_text(tail: str) -> str:
    parts = [NOTE_HEADER, tail.strip(), NOTE_FOOTER]
    return " ".join(part for part in parts if part)


def queue_note(journal: object, *, request_id: str | None) -> bool:
    """Offer the note to the carried-block seam, which places it before the newest user turn."""
    if not enabled() or request_id is None:
        return False
    current = state(journal)
    if current["consecutive"] < 1:
        return False
    from kernel_wire_delivery import carry

    return carry(NOTE_NAME, note_text(current["tail"]), marker=NOTE_HEADER,
                 request_id=request_id, consecutive=current["consecutive"]) is not None


__all__ = [
    "FACTOR_ENV", "MODE_ENV", "NOTE_FOOTER", "NOTE_HEADER", "NOTE_NAME", "RAISED_EVENT",
    "SOURCE_KEY", "TAIL_ENV", "apply_budget", "enabled", "factor", "mode", "note_text",
    "planned_budget", "queue_note", "remember", "response_source", "state", "tail_chars",
]
