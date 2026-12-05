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
# The review model reasons before answering; a measured review spent ~6.8k tokens, so 6000 left no answer.
MAX_ANSWER_TOKENS = 16000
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


class ReviewTruncated(Exception):
    """The review hit its output limit before giving an answer (e.g. reasoning used the whole budget)."""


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
    return answer_text(capture.send(body, endpoint, key))


def answer_text(choice: object) -> str:
    """The review's answer text ("" when missing). An empty answer cut off at the output limit raises
    ReviewTruncated: it is not a NONE verdict and must not pass as one."""
    message = choice.get("message") if isinstance(choice, Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    text = content if isinstance(content, str) else ""
    finish = choice.get("finish_reason") if isinstance(choice, Mapping) else None
    if finish == "length" and not text.strip():
        raise ReviewTruncated()
    return text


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
    except ReviewTruncated:
        _journal(measurement, "fresh_eyes_failed", error="ReviewTruncated", reason="length_no_answer")
        return None
    except Exception as error:  # noqa: BLE001
        _journal(measurement, "fresh_eyes_failed", error=type(error).__name__)
        return None
    items = parse_items(answer)
    _journal(measurement, "fresh_eyes_answered", none=items is None, chars=len(answer or ""),
             work_chars=len(work))
    if items is None:
        return None
    text = render(items)
    from kernel_wire_delivery import RepeatedNotice

    try:
        setattr(measurement, WIRE_TEXT, RepeatedNotice(text, WIRE_REQUESTS))
    except (AttributeError, TypeError) as error:
        _journal(measurement, "fresh_eyes_failed", error=type(error).__name__)
        return None
    _journal(measurement, "fresh_eyes_refused", items_chars=len(items))
    return text
