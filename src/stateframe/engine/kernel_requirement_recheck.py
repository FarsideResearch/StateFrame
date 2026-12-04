"""Requirement recheck: once per run, make the model check every requirement of the task against its change.

Modes (STATEFRAME_REQUIREMENT_RECHECK; off by default, and off leaves request bytes unchanged):
  on            legacy: the first model done is refused once with the task's sentences as a numbered checklist.
  clauses       the issue's own numbered clauses (verbatim, numbered as in the issue) instead of sentence fragments.
  clauses_diff  clauses plus the model's own product changes since the run started (modified files diffed,
                created files named).
In the clause modes the check also fires earlier: at the first step where the visible checks are green after a
product change, if at least 25% of the provider send budget remains by default. A green check declined for low
budget also skips the closing check. Whichever trigger comes first uses the run's single check; the other then
stays silent. It never fires on the last step or when the task has fewer than two clauses. The text comes from
the task and the workspace only.
"""
from __future__ import annotations

import os
from collections.abc import Mapping

from kernel_lifecycle_table import clauses

SWITCH = "STATEFRAME_REQUIREMENT_RECHECK"
MIN_REMAINING_SHARE_ENV = "STATEFRAME_REQUIREMENT_RECHECK_MIN_REMAINING_SHARE"
DEFAULT_MIN_REMAINING_SHARE = 0.25
MODES = ("off", "on", "clauses", "clauses_diff")
CLAUSE_MODES = ("clauses", "clauses_diff")
REASON_CODE = "REQUIREMENT_RECHECK"
TASK_KEYS = ("_bridge_ordinary_brief", "msg", "brief", "symptom")
MAX_CLAUSES = 20
MAX_CLAUSE_CHARS = 240
MIN_CLAUSES = 2
MIN_STEPS_LEFT = 2
_COUNTER = "_requirement_recheck_refusals"
_GREEN_SKIPS = "_requirement_recheck_green_skips"
WIRE_TEXT = "_requirement_recheck_wire_text"
WIRE_REQUESTS = 4  # requests that carry the green check after it fires (the frame drops older history)


def mode(environ: Mapping[str, str] | None = None) -> str:
    values = os.environ if environ is None else environ
    value = str(values.get(SWITCH, "off") or "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {', '.join(MODES)}")
    return value


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    return mode(environ) != "off"


def _min_remaining_share(environ: Mapping[str, str] | None) -> float:
    values = os.environ if environ is None else environ
    try:
        value = float(values.get(MIN_REMAINING_SHARE_ENV, DEFAULT_MIN_REMAINING_SHARE))
    except ValueError:
        return DEFAULT_MIN_REMAINING_SHARE
    return value if 0 <= value <= 1 else DEFAULT_MIN_REMAINING_SHARE


def task_text(task_row: Mapping[str, object]) -> str:
    """The original task text: the first non-empty string among the brief keys."""
    for key in TASK_KEYS:
        value = task_row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def checklist(text: str) -> list[str]:
    items = []
    for clause in clauses(text)[:MAX_CLAUSES]:
        items.append(clause if len(clause) <= MAX_CLAUSE_CHARS else clause[:MAX_CLAUSE_CHARS - 3].rstrip() + "...")
    return items


def render(items: list[str]) -> str:
    lines = [f"REFUSED {REASON_CODE}: before submitting, re-read the task and check every requirement and edge "
             "case it names against your change. Fix anything unmet and run the tests, then call done again. "
             "This check runs once per run.", "Task requirements:"]
    lines.extend(f"{number}. {item}" for number, item in enumerate(items, 1))
    return "\n".join(lines)


def _requirements_block(text: str) -> tuple[str, int]:
    """The issue's numbered clauses as a table, else the legacy sentence checklist; with its clause count."""
    from kernel_issue_clauses import issue_clauses, render_table

    numbered = issue_clauses(text)
    if len(numbered) >= MIN_CLAUSES:
        return render_table(numbered), len(numbered)
    items = checklist(text)
    return "\n".join(f"{number}. {item}" for number, item in enumerate(items, 1)), len(items)


def current_sources(root: os.PathLike[str] | str | None, initial: Mapping[str, str | None] | None) -> dict[str, str | None]:
    """The current text of every path in the run-start snapshot (None when absent or unreadable)."""
    if root is None or not isinstance(initial, Mapping):
        return {}
    from pathlib import Path

    current: dict[str, str | None] = {}
    for path in initial:
        target = Path(root) / path
        try:
            current[path] = target.read_text(errors="ignore") if target.is_file() else None
        except OSError:
            current[path] = None
    for rel in _created_sources(Path(root), initial):
        try:
            current[rel] = (Path(root) / rel).read_text(errors="ignore")
        except OSError:
            current[rel] = None
    return current


_WALK_SKIP_DIRS = frozenset((".git", "__pycache__", "node_modules", ".venv", "venv"))
MAX_CREATED_SOURCES = 50
MAX_WALK_FILES = 2000


def _created_sources(root: object, initial: Mapping[str, str | None]) -> list[str]:
    """Relative posix paths of .py files under ``root`` that the run-start snapshot does not name (created files).

    Skips VCS/cache/venv dirs, dot-dirs and test trees; capped at MAX_CREATED_SOURCES, after MAX_WALK_FILES examined.
    """
    from pathlib import Path

    base = Path(str(root))
    found: list[str] = []
    examined = 0
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in _WALK_SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            examined += 1
            if examined > MAX_WALK_FILES or len(found) >= MAX_CREATED_SOURCES:
                return found
            if not name.endswith(".py"):
                continue
            rel = (Path(dirpath) / name).relative_to(base).as_posix()
            if rel.startswith("tests/") or "/tests/" in rel or rel in initial:
                continue
            found.append(rel)
        if examined > MAX_WALK_FILES:
            break
    return found


def _own_diff(root: os.PathLike[str] | str | None, initial: Mapping[str, str | None] | None) -> str:
    if not isinstance(initial, Mapping):
        return ""
    from kernel_own_diff import render_own_diff

    return render_own_diff(initial, current_sources(root, initial))


def render_clause_check(text: str, *, trigger: str, diff: str) -> tuple[str, int]:
    """The clause-mode check message and its clause count; ``trigger`` is "green" or "done"."""
    table, count = _requirements_block(text)
    if trigger == "done":
        head = (f"REFUSED {REASON_CODE}: before submitting, check every numbered requirement of the issue below "
                "against your change.")
    else:
        head = f"{REASON_CODE}: your visible checks are green, but they cover only part of the issue."
    lines = [head + " For each requirement, decide from your change and the code whether the current product "
             "satisfies it; for every one that is not yet satisfied, add it with a new function or a small targeted "
             "edit at the site that needs it. Do not replace or regenerate existing functions that already work; "
             "keep the visible checks green and run the tests after each change. This check runs once per run."]
    if diff:
        lines += ["Your changes so far (against the starting code):", diff.rstrip("\n")]
    lines += ["Issue requirements (numbered as in the issue):", table]
    return "\n".join(lines), count


def _mark(measurement: object, kind: str, **fields: object) -> None:
    setattr(measurement, _COUNTER, 1)
    journal = getattr(measurement, "journal", None)
    if journal is not None and callable(getattr(journal, "emit", None)):
        journal.emit(kind, dispatch=False, **fields)


def _skip(measurement: object, reason: str, **fields: object) -> None:
    """Journal why the green check stayed silent, once per reason per run (diagnosis of live runs)."""
    seen = getattr(measurement, _GREEN_SKIPS, None)
    if not isinstance(seen, set):
        seen = set()
        try:
            setattr(measurement, _GREEN_SKIPS, seen)
        except (AttributeError, TypeError):
            return
    if reason in seen:
        return
    seen.add(reason)
    journal = getattr(measurement, "journal", None)
    if journal is not None and callable(getattr(journal, "emit", None)):
        journal.emit("requirement_recheck_green_skipped", dispatch=False, reason=reason, **fields)


def _green_now(measurement: object) -> bool:
    """Green as the post-green done offer sees it: the current owner verdict or the current public verdict."""
    try:
        from kernel_completion_owner import _green_current
        from kernel_green_lock import current_public_verdict_is_green

        return bool(_green_current(measurement) or current_public_verdict_is_green(measurement))
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _used(measurement: object) -> bool:
    # A late green skip also prevents the next done from issuing the same check.
    return (int(getattr(measurement, _COUNTER, 0) or 0) >= 1
            or "budget_low" in getattr(measurement, _GREEN_SKIPS, ()))


def closing_refusal(measurement: object, task_row: Mapping[str, object], steps_left: int | None,
                    environ: Mapping[str, str] | None = None, *, root: os.PathLike[str] | str | None = None,
                    initial_sources: Mapping[str, str | None] | None = None) -> str | None:
    """The refusal text for this done, or None to let it proceed.

    ``steps_left`` counts model steps remaining after this one (None when the run has no step cap).
    """
    current_mode = mode(environ)
    if current_mode == "off" or _used(measurement):
        return None
    if steps_left is not None and steps_left < MIN_STEPS_LEFT:
        return None
    text = task_text(task_row)
    if current_mode == "on":
        items = checklist(text)
        if len(items) < MIN_CLAUSES:
            return None
        _mark(measurement, "requirement_recheck_refused", clauses=len(items))
        return render(items)
    diff = _own_diff(root, initial_sources) if current_mode == "clauses_diff" else ""
    message, count = render_clause_check(text, trigger="done", diff=diff)
    if count < MIN_CLAUSES:
        return None
    _mark(measurement, "requirement_recheck_refused", clauses=count, mode=current_mode,
          diff_bytes=len(diff.encode("utf-8")))
    return message


def green_check(measurement: object, task_row: Mapping[str, object], steps_left: int | None, *,
                root: os.PathLike[str] | str | None, initial_sources: Mapping[str, str | None] | None,
                environ: Mapping[str, str] | None = None, green: bool | None = None) -> str | None:
    """The check message for the first green step after a product change, or None.

    Clause modes only. ``green`` overrides the live visible-check verdict (tests); by default it is read from the
    runtime. A product change means the run-start snapshot differs from the workspace now.
    """
    current_mode = mode(environ)
    if current_mode not in CLAUSE_MODES or _used(measurement):
        return None
    if not isinstance(initial_sources, Mapping) or root is None:
        _skip(measurement, "no_snapshot", snapshot=type(initial_sources).__name__, root=root is not None)
        return None
    # The green verdict is memoized by the runtime; check it before reading any workspace file.
    if green is None:
        green = _green_now(measurement)
    if not green:
        _skip(measurement, "not_green")
        return None
    from kernel_own_diff import own_changes

    changes = own_changes(initial_sources, current_sources(root, initial_sources))
    if not changes:
        _skip(measurement, "no_change", snapshot_paths=len(initial_sources))
        return None
    parent = getattr(measurement, "parent", None)
    total_sends = parent.limits["model_calls"] if parent is not None else None
    if total_sends is not None:
        remaining_sends = max(0, total_sends - parent.used["model_calls"])
        if remaining_sends / total_sends < _min_remaining_share(environ):
            _skip(measurement, "budget_low", remaining_sends=remaining_sends, total_sends=total_sends)
            return None
    if steps_left is not None and steps_left < MIN_STEPS_LEFT:
        _skip(measurement, "last_steps", steps_left=steps_left)
        return None
    diff = _own_diff(root, initial_sources) if current_mode == "clauses_diff" else ""
    message, count = render_clause_check(task_text(task_row), trigger="green", diff=diff)
    if count < MIN_CLAUSES:
        _skip(measurement, "few_clauses", clauses=count, task_chars=len(task_text(task_row)))
        return None
    _mark(measurement, "requirement_recheck_green", clauses=count, mode=current_mode,
          changed_files=len(changes), diff_bytes=len(diff.encode("utf-8")))
    try:
        setattr(measurement, WIRE_TEXT, {"text": message, "left": WIRE_REQUESTS, "requests": []})
        from kernel_wire_delivery import expect
        expect("requirement_recheck", message.strip().splitlines()[0][:160] if message.strip() else "",
               content_bytes=len(message.encode("utf-8")))
    except (AttributeError, TypeError):
        pass
    return message


def append_on_wire(messages: object, runtime: object, *, request_id: str | None = None,
                   journal: object | None = None) -> bool:
    """Carry a fired green check on the next WIRE_REQUESTS provider requests, once per request id.

    StateFrame rebuilds each request from its frame, so a message left in the history does not reach the model;
    the check rides at the tail of the outgoing request instead, like other host facts.
    """
    state = getattr(runtime, WIRE_TEXT, None)
    if not isinstance(state, dict) or not isinstance(messages, list):
        return False
    seen = state.setdefault("requests", [])
    key = str(request_id or "")
    if key and key in seen:
        messages.append({"role": "user", "content": state["text"]})
        return True
    if int(state.get("left", 0)) <= 0:
        return False
    state["left"] = int(state["left"]) - 1
    seen.append(key)
    messages.append({"role": "user", "content": state["text"]})
    active = journal if journal is not None else getattr(runtime, "journal", None)
    if active is not None and callable(getattr(active, "emit", None)):
        active.emit("requirement_recheck_on_wire", dispatch=False, request_id=key,
                    remaining=int(state["left"]))
    return True
