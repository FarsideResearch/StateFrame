"""Fresh eyes: at the model's first done in a run, one advisory review of the work against the original request.

Modes (STATEFRAME_FRESH_EYES; off by default, and off leaves request bytes unchanged):
  off  nothing runs.
  on   the first done makes one separate model call with no history and no tools. That call sees only the
       original request text and the model's work, and names the requirements that are not visibly met. If it
       names any, that done is refused once with those items. The next done is always accepted.

Advisory and fail-open: any error in the review accepts the done (returns None) and is journaled. The review runs
at most once per run, whether it answered, failed or was skipped. The refusal text rides at the tail of the next
WIRE_REQUESTS provider requests (StateFrame rebuilds requests from its frame, so history does not carry it).
"""
from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping

import kernel_requirement_recheck

SWITCH = "STATEFRAME_FRESH_EYES"
MODES = ("off", "on")
PURPOSE = "fresh_eyes"
REASON_CODE = "FRESH_EYES"
PROMPT = ("Which requirements in this request are not visibly met by this work? For each, name where it should live. "
          "At most 3, most important first. Say NONE if all are met.")
MAX_WORK_CHARS = 120000
MAX_ITEMS_CHARS = 3000
MAX_ANSWER_TOKENS = 6000
WIRE_REQUESTS = 2  # provider requests that carry the refusal text after it fires
_USED = "_fresh_eyes_used"
WIRE_TEXT = "_fresh_eyes_wire_text"
_DELETED = "deleted"
_NONE_RE = re.compile(r"NONE\b")
_LEADING_MARKUP = " \t\r\n*-#_`>\"'(.:"


def mode(environ: Mapping[str, str] | None = None) -> str:
    values = os.environ if environ is None else environ
    value = str(values.get(SWITCH, "off") or "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {', '.join(MODES)}")
    return value


def work_text(root: os.PathLike[str] | str | None, initial_sources: Mapping[str, str | None] | None) -> str:
    """The model's work: every created or modified file in full, deleted files named; a diff when too large."""
    if root is None or not isinstance(initial_sources, Mapping):
        return ""
    from kernel_own_diff import DELETED as _OWN_DELETED, own_changes, render_own_diff

    initial = dict(initial_sources)
    current = kernel_requirement_recheck.current_sources(root, initial)
    changes = own_changes(initial, current)
    if not changes:
        return ""
    parts: list[str] = []
    for path in sorted(changes):
        if changes[path] == _OWN_DELETED:
            parts.append(f"=== {path} === ({_DELETED})\n")
            continue
        body = current.get(path) or ""
        parts.append(f"=== {path} ===\n{body}" + ("" if body.endswith("\n") else "\n"))
    text = "".join(parts)
    if len(text) <= MAX_WORK_CHARS:
        return text
    return ("(the work, as a diff against the starting state)\n"
            + render_own_diff(initial, current, max_bytes=MAX_WORK_CHARS))


def request_text(task: str, work: str) -> str:
    return "Request:\n" + task + "\n\nThe work:\n" + work + "\n\n" + PROMPT


def parse_items(content: object) -> str | None:
    """The unmet requirements the review named, or None when it said NONE (or gave nothing usable)."""
    if not isinstance(content, str):
        return None
    text = content.strip()
    if not text:
        return None
    if _NONE_RE.match(text.lstrip(_LEADING_MARKUP).upper()):
        return None
    return text[:MAX_ITEMS_CHARS]


def render(items: str) -> str:
    return ("REFUSED FRESH_EYES: not done yet. A fresh review of your work against the original request found "
            "these requirements not visibly met:\n" + items
            + "\nAddress them, run the checks, then call done again. This review runs once per run.")


def _journal(measurement: object, kind: str, **fields: object) -> None:
    journal = getattr(measurement, "journal", None)
    if journal is not None and callable(getattr(journal, "emit", None)):
        journal.emit(kind, dispatch=False, **fields)


def _ask(measurement: object, step: int, text: str, *, endpoint: str, key: str, model: str) -> str:
    """One no-history, no-tools auxiliary request; returns the answer text ("" when missing)."""
    import kernel_frame_routes
    from kernel_measurement import RequestCapture
    from kernel_pilot import charge
    from kernel_prompt_cache import configure_pinned_slot
    from kernel_request_kind import bind_auxiliary

    charge("model_calls", "fresh eyes")
    capture = RequestCapture(measurement.journal, step, measurement.snapshot_id, call_purpose=PURPOSE,
                             endpoint_profile=getattr(measurement, "endpoint_profile", None),
                             identity_content=hashlib.sha256(text.encode("utf-8")).hexdigest())
    bind_auxiliary(capture, PURPOSE)
    body: dict[str, object] = {"model": model, "messages": [{"role": "user", "content": text}],
                               "temperature": 0, "max_tokens": MAX_ANSWER_TOKENS}
    if "REACT_SLOT_ID" in os.environ:
        configure_pinned_slot(body, int(os.environ["REACT_SLOT_ID"]))
    if kernel_frame_routes.ROUTES_ACTIVE:
        capture.frame_route = kernel_frame_routes.resolve("edit")
        capture._tokenize_endpoint = str(capture.frame_route.settings.get("tokenizer")
                                         or capture.frame_route.settings["endpoint"])
        kernel_frame_routes.apply_body(body, capture.frame_route, default_endpoint=endpoint)
    choice = capture.send(body, endpoint, key)
    message = choice.get("message") if isinstance(choice, Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    return content if isinstance(content, str) else ""


def closing_refusal(measurement: object, task_row: Mapping[str, object], *,
                    root: os.PathLike[str] | str | None, initial_sources: Mapping[str, str | None] | None,
                    step: int, endpoint: str, key: str, model: str,
                    environ: Mapping[str, str] | None = None) -> str | None:
    """The refusal text for this done, or None to let it proceed. Runs at most once per run."""
    if mode(environ) == "off" or getattr(measurement, _USED, False):
        return None
    setattr(measurement, _USED, True)
    task = kernel_requirement_recheck.task_text(task_row)
    if not task.strip():
        _journal(measurement, "fresh_eyes_skipped", reason="no_task")
        return None
    work = work_text(root, initial_sources)
    if not work:
        _journal(measurement, "fresh_eyes_skipped", reason="no_work")
        return None
    try:
        # Advisory by design: any failure of the review accepts the done rather than breaking it.
        answer = _ask(measurement, step, request_text(task, work),
                      endpoint=endpoint, key=key, model=model)
    except Exception as error:  # noqa: BLE001
        _journal(measurement, "fresh_eyes_failed", error=type(error).__name__)
        return None
    items = parse_items(answer)
    _journal(measurement, "fresh_eyes_answered", none=items is None, chars=len(answer or ""),
             work_chars=len(work))
    if items is None:
        return None
    text = render(items)
    try:
        setattr(measurement, WIRE_TEXT, {"text": text, "left": WIRE_REQUESTS, "requests": []})
    except (AttributeError, TypeError) as error:
        _journal(measurement, "fresh_eyes_failed", error=type(error).__name__)
        return None
    _journal(measurement, "fresh_eyes_refused", items_chars=len(items))
    return text


def _carried(messages: list[object], text: str) -> bool:
    return any(isinstance(message, dict) and isinstance(message.get("content"), str)
               and text in message["content"] for message in messages)


def append_on_wire(messages: object, runtime: object, *, request_id: str | None = None,
                   journal: object | None = None) -> bool:
    """Carry the fired refusal on the next WIRE_REQUESTS provider requests, once per request id.

    A text already present in the outgoing messages is not appended again, but its request still counts.
    """
    state = getattr(runtime, WIRE_TEXT, None)
    if not isinstance(state, dict) or not isinstance(messages, list):
        return False
    seen = state.setdefault("requests", [])
    key = str(request_id or "")
    text = str(state["text"])
    if key and key in seen:
        if _carried(messages, text):
            return False
        messages.append({"role": "user", "content": text})
        return True
    if int(state.get("left", 0)) <= 0:
        return False
    state["left"] = int(state["left"]) - 1
    seen.append(key)
    if _carried(messages, text):
        return False
    messages.append({"role": "user", "content": text})
    active = journal if journal is not None else getattr(runtime, "journal", None)
    if active is not None and callable(getattr(active, "emit", None)):
        active.emit("fresh_eyes_on_wire", dispatch=False, request_id=key, remaining=int(state["left"]))
    return True
