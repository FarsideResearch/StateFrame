"""Defer completion while current host evidence requires another turn."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence

if __package__:
    from . import kernel_finish_panel, kernel_issue_export_reds, kernel_witness_execution
    from .kernel_measurement import iter_journal_records
else:
    import kernel_finish_panel
    import kernel_issue_export_reds
    import kernel_witness_execution
    from kernel_measurement import iter_journal_records


SWITCH = "STATEFRAME_DONE_DEFERRAL"
RED_NOTICE = "done deferred: host checks are attached to the next request"
CLAUSE_NOTICE = "done deferred once: host checks are attached to the next request"
EXPORT_NOTICE = "done deferred: the task names exports the product does not provide yet"
_SOURCE_NAMES = ("reds", "clauses", "exports")
# Deferrals allowed on one unchanged missing-export set before done is accepted with the gap disclosed.
EXPORT_DEFERRAL_LIMIT = 3
DISCLOSED_GAPS_ATTR = "_done_disclosed_export_gaps"
# Set when decide() let a done through; cleared when it defers. Lets read-only probes know no deferral holds that done.
PASSED_ATTR = "_done_deferral_passed"
_sources: dict[str, Callable[[object], Sequence[str]]] = {}


def enabled() -> bool:
    return os.environ.get(SWITCH, "off").strip().lower() == "on"


def register_source(name: str, fn: Callable[[object], Sequence[str]]) -> None:
    """Register the first producer for a payload field."""
    if name not in _SOURCE_NAMES:
        raise ValueError(f"unknown done deferral source: {name}")
    _sources.setdefault(name, fn)


def _current_reds(runtime: object) -> Sequence:
    witness = kernel_witness_execution
    read_open = getattr(witness, "open_product_reds", None)
    if not callable(read_open):
        return ()
    reds = read_open(runtime)
    return reds if reds and witness.reds_are_current(runtime) else ()


def _open_reds(runtime: object) -> Sequence[str]:
    """Failures that hold this done. The finish panel releases host-written ones the solver has seen."""
    return [verdict.receipt_id
            for verdict in kernel_finish_panel.open_blockers(runtime, _current_reds(runtime))]


def red_notice(runtime: object, journal: object | None = None) -> str:
    """Tool result for a deferral on open reds: names the focused failing check when one is live.

    The decision itself is made by ``decide``; only the text differs, and only while the
    focused failing check switch is on and a validated check is in focus.
    """
    if __package__:
        from .kernel_focused_red import deferral_notice
    else:
        from kernel_focused_red import deferral_notice

    return deferral_notice(runtime, journal) or RED_NOTICE


def _missing_exports(runtime: object) -> Sequence[str]:
    """Task-named exports that witness construction defects could not import."""
    task_text = getattr(runtime, "_issue_task_text", None)
    if not isinstance(task_text, str) or not task_text:
        return ()
    return kernel_issue_export_reds.missing_exports(runtime, task_text)


def has_open_reds(runtime: object) -> bool:
    """Any open failure, released or not: host-initiated finishes still wait for all of them."""
    return enabled() and bool(_current_reds(runtime))


def has_pending_deferral(runtime: object) -> bool:
    """Read-only: true when done would be refused for an open red or a missing task-named export."""
    if not enabled():
        return False
    if _open_reds(runtime):
        return True
    exports = _missing_exports(runtime)
    if not exports:
        return False
    journal = getattr(runtime, "journal", None)
    if journal is None:
        return True
    try:
        return _export_deferrals(_history(journal), exports) < EXPORT_DEFERRAL_LIMIT
    except (OSError, ValueError):
        return True


def _history(journal) -> list[Mapping]:
    records = getattr(journal, "records", None)
    return list(records(rebuild=False) if callable(records) else iter_journal_records(journal.path))


def _export_deferrals(history: Sequence[Mapping], exports: Sequence[str]) -> int:
    """Count the trailing export deferrals on this exact set; a changed set resets the count."""
    current, count = sorted(exports), 0
    for row in reversed(history):
        if row.get("kind") == "done_export_gap_disclosed" and sorted(row.get("exports") or ()) == current:
            return EXPORT_DEFERRAL_LIMIT
        if row.get("kind") != "done_deferred" or not row.get("exports"):
            continue
        if sorted(row["exports"]) != current:
            break
        count += 1
    return count


def decide(runtime, journal) -> Mapping[str, list[str]] | None:
    """Refuse each open product red and give optional clause evidence one slot."""
    if not enabled():
        return None
    payload = {
        name: list(_sources[name](runtime)) if name in _sources else []
        for name in _SOURCE_NAMES
    }
    if payload["clauses"] or payload["exports"]:
        # A restored journal prefix preserves the advisory slot and the export count across checkpoints.
        history = _history(journal)
        if payload["clauses"] and any(row.get("kind") == "done_deferred" and row.get("clauses") for row in history):
            payload["clauses"] = []
        if payload["exports"] and _export_deferrals(history, payload["exports"]) >= EXPORT_DEFERRAL_LIMIT:
            # A run must always be able to end: accept done and disclose the gap in the delivery receipt.
            gaps = sorted(payload["exports"])
            setattr(runtime, DISCLOSED_GAPS_ATTR, gaps)
            journal.emit("done_export_gap_disclosed", exports=gaps, deferrals=EXPORT_DEFERRAL_LIMIT,
                         dispatch=False)
            payload["exports"] = []
    if not any(payload.values()):
        setattr(runtime, PASSED_ATTR, True)
        kernel_finish_panel.note_release(runtime, journal, _current_reds(runtime))
        return None
    setattr(runtime, PASSED_ATTR, False)
    step = getattr(getattr(runtime, "owner", None), "current_step", None)
    journal.emit("done_deferred", **payload, step=step, dispatch=False)
    if payload["reds"]:
        kernel_finish_panel.note_deferral(runtime)
        kernel_witness_execution.queue_red_reshow(runtime)
    return payload


register_source("reds", _open_reds)
register_source("exports", _missing_exports)
