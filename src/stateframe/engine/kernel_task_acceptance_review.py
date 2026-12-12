"""One bounded self-review of attested acceptance items before a no-check run submits.

Chosen mechanism: a host-rendered checklist returned as the reply to the model's first
``done`` (the existing terminal decision message), not a separate clause-review rail. The
clause-review rail executes witness cases, which attested items (prose clauses with no
host check) cannot have. The host runs the checklist exactly once per run:

1. first ``done``: the checklist of attested items is the reply; the run continues;
2. next ``done``: the model's ``acc-N: met|unmet`` marks are parsed from its summary and
   journalled. Any unmet (or unmarked) item reopens the run once with the gap named;
3. the ``done`` after a reopen submits, with the gap recorded. Nothing ever blocks.

State is rebuilt from the journal, so a resumed run never shows the checklist twice.
Active only when the host scoped STATEFRAME_TASK_ACCEPTANCE on (a no-check generic run).
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

if __package__:
    from .kernel_task_acceptance import AcceptanceItem, enabled, extract_acceptance
else:
    from kernel_task_acceptance import AcceptanceItem, enabled, extract_acceptance

EVENT = "task_acceptance_review"
_MARK = re.compile(r"\b(acc-\d{1,3})[ \t]*[:=-][ \t]*(met|unmet)\b(?:[ \t]*[-:\u2013\u2014]?[ \t]*([^\n]*))?",
                   re.IGNORECASE)
MAX_ITEM_TEXT = 240


def attested_items(row: Mapping[str, object]) -> list[AcceptanceItem]:
    files = row.get("files")
    items = extract_acceptance(str(row.get("msg") or ""),
                               sorted(files) if isinstance(files, Mapping) else [])
    return [item for item in items if item.verify == "attested"]


def render_checklist(items: Sequence[AcceptanceItem]) -> str:
    lines = [
        "Self-review before submit (asked once). These parts of the task cannot be checked by "
        "the host. Check your work against each one, fix anything missing, then call done again "
        "with one line per item in the summary: `acc-N: met - where it is done` or "
        "`acc-N: unmet - what is missing`.",
    ]
    lines += [f"- {item.id}: {item.text[:MAX_ITEM_TEXT]}" for item in items]
    return "\n".join(lines)


def parse_marks(summary: str, ids: Sequence[str]) -> dict[str, dict[str, object]]:
    wanted = set(ids)
    marks: dict[str, dict[str, object]] = {}
    for match in _MARK.finditer(summary or ""):
        item_id = match.group(1).lower()
        if item_id in wanted:
            marks[item_id] = {"met": match.group(2).lower() == "met",
                              "note": (match.group(3) or "").strip()[:400]}
    return marks


def _history(journal: object) -> list[Mapping[str, object]]:
    records = getattr(journal, "records", None)
    if callable(records):
        rows = records(rebuild=False)
    else:
        from kernel_measurement import iter_journal_records
        rows = iter_journal_records(journal.path)
    return [row for row in rows if isinstance(row, Mapping) and row.get("kind") == EVENT]


def on_done(row: Mapping[str, object] | None, journal: object, summary: str, *,
            steps_left: int | None = None, candidate_changed: bool = True) -> str | None:
    """Return a reply that keeps the run going, or None to let ``done`` proceed.

    ``steps_left`` is the number of model turns after this one (None: unbounded). The review
    never spends the last turn, so it can never cost a run its submission.
    ``candidate_changed`` False (no product change vs the task parent) skips the review entirely.
    """
    if not enabled() or not isinstance(row, Mapping):
        return None
    # Nothing to review on an unchanged candidate: the host's own no-change refusal must answer
    # this done, never a self-review checklist (e.g. "create X and remove it again").
    if not candidate_changed:
        return None
    items = attested_items(row)
    if not items:
        return None
    history = _history(journal)
    phases = [str(record.get("phase")) for record in history]
    if "submitted" in phases:
        return None
    ids = [item.id for item in items]
    can_continue = steps_left is None or steps_left > 0
    if "checklist" not in phases:
        if not can_continue:
            journal.emit(EVENT, phase="submitted", marks={}, gap=ids, reason="no turn left",
                         dispatch=False)
            return None
        journal.emit(EVENT, phase="checklist", items=ids, dispatch=False)
        return render_checklist(items)
    if "marks" not in phases:
        marks = parse_marks(summary, ids)
        unmet = [item_id for item_id in ids if not marks.get(item_id, {}).get("met")]
        reopen = can_continue and bool(unmet)
        journal.emit(EVENT, phase="marks", marks=marks, unmet=unmet, reopened=reopen,
                     dispatch=False)
        if reopen:
            return ("Self-review left these items unmet: " + ", ".join(unmet)
                    + ". Finish them now if you can, then call done; there is no further review.")
        if not can_continue:
            journal.emit(EVENT, phase="submitted", marks=marks, gap=unmet, reason="no turn left",
                         dispatch=False)
        return None
    # After the single reopen: record the final marks and any remaining gap, then submit.
    prior = next((record for record in reversed(history)
                  if record.get("phase") == "marks"), {})
    marks = {**(prior.get("marks") if isinstance(prior.get("marks"), dict) else {}),
             **parse_marks(summary, ids)}
    gap = [item_id for item_id in ids if not (marks.get(item_id) or {}).get("met")]
    journal.emit(EVENT, phase="submitted", marks=marks, gap=gap, dispatch=False)
    return None


__all__ = ["EVENT", "attested_items", "on_done", "parse_marks", "render_checklist"]
