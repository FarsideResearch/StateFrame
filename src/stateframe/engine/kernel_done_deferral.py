"""Defer completion while current host evidence requires another turn."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence

if __package__:
    from . import kernel_issue_export_reds, kernel_witness_execution
    from .kernel_measurement import iter_journal_records
else:
    import kernel_issue_export_reds
    import kernel_witness_execution
    from kernel_measurement import iter_journal_records


SWITCH = "STATEFRAME_DONE_DEFERRAL"
RED_NOTICE = "done deferred: host checks are attached to the next request"
CLAUSE_NOTICE = "done deferred once: host checks are attached to the next request"
EXPORT_NOTICE = "done deferred: the task names exports the product does not provide yet"
_SOURCE_NAMES = ("reds", "clauses", "exports")
_sources: dict[str, Callable[[object], Sequence[str]]] = {}


def enabled() -> bool:
    return os.environ.get(SWITCH, "off").strip().lower() == "on"


def register_source(name: str, fn: Callable[[object], Sequence[str]]) -> None:
    """Register the first producer for a payload field."""
    if name not in _SOURCE_NAMES:
        raise ValueError(f"unknown done deferral source: {name}")
    _sources.setdefault(name, fn)


def _open_reds(runtime: object) -> Sequence[str]:
    witness = kernel_witness_execution
    read_open = getattr(witness, "open_product_reds", None)
    if not callable(read_open):
        return ()
    reds = read_open(runtime)
    if not reds or not witness.reds_are_current(runtime):
        return ()
    return [verdict.receipt_id for verdict in reds]


def _missing_exports(runtime: object) -> Sequence[str]:
    """Task-named exports that witness construction defects could not import."""
    task_text = getattr(runtime, "_issue_task_text", None)
    if not isinstance(task_text, str) or not task_text:
        return ()
    return kernel_issue_export_reds.missing_exports(runtime, task_text)


def has_open_reds(runtime: object) -> bool:
    return enabled() and bool(_open_reds(runtime))


def has_pending_deferral(runtime: object) -> bool:
    """Read-only: true when done would be refused for an open red or a missing task-named export."""
    return enabled() and bool(_open_reds(runtime) or _missing_exports(runtime))


def decide(runtime, journal) -> Mapping[str, list[str]] | None:
    """Refuse each open product red and give optional clause evidence one slot."""
    if not enabled():
        return None
    payload = {
        name: list(_sources[name](runtime)) if name in _sources else []
        for name in _SOURCE_NAMES
    }
    if payload["clauses"]:
        # A restored journal prefix preserves the advisory slot across checkpoints.
        records = getattr(journal, "records", None)
        history = records(rebuild=False) if callable(records) else iter_journal_records(journal.path)
        if any(row.get("kind") == "done_deferred" and row.get("clauses") for row in history):
            payload["clauses"] = []
    if not any(payload.values()):
        return None
    step = getattr(getattr(runtime, "owner", None), "current_step", None)
    journal.emit("done_deferred", **payload, step=step, dispatch=False)
    if payload["reds"]:
        kernel_witness_execution.queue_red_reshow(runtime)
    return payload


register_source("reds", _open_reds)
register_source("exports", _missing_exports)
