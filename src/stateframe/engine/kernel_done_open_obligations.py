"""One-time refusal of a model-initiated done while spec-obligation witnesses remain open.

On the DONE_IS_SUBMIT path a model ``done`` submits at once. When the spec-obligation
witness gate still reports open ids and the run has budget, the first done of the run
is refused with a neutral repair listing the open obligations and their public clause
text. The next done is always accepted: this never loops.

Budget: the refusal needs at least ``MIN_HEADROOM_REQUESTS`` ordinary requests of
headroom, read from ``kernel_optional_work.headroom`` (the engine's existing meter).
Open ids with pending product reds are left to the existing done deferral.
A runtime without a bounded meter has no visible budget limit and counts as ample.
"""
from __future__ import annotations

from collections.abc import Mapping

REASON_CODE = "DONE_OPEN_OBLIGATIONS"
EVENT = "done_refused_open_obligations"
MIN_HEADROOM_REQUESTS = 2
MAX_ITEMS = 12
MAX_CHARS = 1500
MAX_CLAUSE_CHARS = 160
_FLAG = "_done_open_obligations_refused"


def _clause_text(record: object) -> str:
    if not isinstance(record, Mapping):
        return ""
    source = record.get("source")
    source = source if isinstance(source, Mapping) else {}
    for value in (source.get("clause"), record.get("clause"), source.get("quote")):
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())[:MAX_CLAUSE_CHARS]
    return ""


def _deferral_pending(runtime: object) -> bool:
    """Read-only: would the done deferral hold this done? Never consume our budget then."""
    try:
        import kernel_done_deferral as deferral

        probe = getattr(deferral, "has_pending_deferral", None) or deferral.has_open_reds
        return bool(probe(runtime))
    except Exception:  # noqa: BLE001 - advisory gate
        return False


def _open_ids(runtime: object) -> tuple[str, ...]:
    state = getattr(runtime, "_blind_witness_state", None)
    if not isinstance(state, Mapping):
        return ()
    from kernel_blind_witness import witness_gate
    from kernel_witness_execution import current_verdicts, pending_product_reds

    ids = tuple(witness_gate(state, current_verdicts(state))[1])
    # Pending product reds are already handled by the existing done deferral.
    return () if ids and pending_product_reds(state) else ids


def _records(runtime: object) -> Mapping[str, object]:
    from kernel_blind_witness import _witness_records

    return _witness_records(getattr(runtime, "_blind_witness_state", None))


def _repair_text(runtime: object, ids: tuple[str, ...]) -> str:
    try:
        records = _records(runtime)
    except Exception:  # noqa: BLE001 - titles are decoration only
        records = {}
    lines: list[str] = []
    used = 0
    for obligation_id in ids[:MAX_ITEMS]:
        clause = _clause_text(records.get(obligation_id))
        line = f"- {obligation_id}: {clause}" if clause else f"- {obligation_id}"
        if used + len(line) > MAX_CHARS:
            break
        lines.append(line)
        used += len(line) + 1
    more = len(ids) - len(lines)
    if more > 0:
        lines.append(f"+{more} more")
    return (f"{len(ids)} specification obligations are still open:\n" + "\n".join(lines)
            + "\nAddress them, or call done again to submit as-is.")


def done_open_obligations_finding(runtime: object, admissible: bool) -> dict[str, object] | None:
    """Refusal finding for the first model done with open obligations, else None."""
    if not admissible or getattr(runtime, _FLAG, False):
        return None
    try:
        if _deferral_pending(runtime):
            return None
        ids = _open_ids(runtime)
        if not ids:
            return None
        from kernel_optional_work import headroom

        figures = headroom(runtime)
        remaining = None if figures is None else int(figures["remaining"])
        if remaining is not None and remaining < MIN_HEADROOM_REQUESTS:
            return None
        text = _repair_text(runtime, ids)
    except Exception:  # noqa: BLE001 - advisory; failure must never block done
        return None
    setattr(runtime, _FLAG, True)
    emit = getattr(getattr(runtime, "journal", None), "emit", None)
    if callable(emit):
        emit(EVENT, open_count=len(ids), open_ids=list(ids), headroom=remaining, dispatch=False)
    return {"reason_code": REASON_CODE, "finding": text,
            "next_action": "address the open obligations or call done again to submit"}
