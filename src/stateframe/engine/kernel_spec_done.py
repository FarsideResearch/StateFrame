"""Shared completion state for the run's specification and witness gates."""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

_SPEC_GATE_REFUSALS = 3
_LOGGER = logging.getLogger(__name__)

REFUSED_OPEN_REQUIREMENTS = "REFUSED_OPEN_REQUIREMENTS"
WAIVED_OPEN_REQUIREMENTS = "WAIVED_OPEN_REQUIREMENTS"
SPECIFICATION_VERIFICATION_UNAVAILABLE = "SPECIFICATION_VERIFICATION_UNAVAILABLE"
WITNESS_VERIFICATION_REQUIRED = "WITNESS_VERIFICATION_REQUIRED"
WITNESS_VERIFICATION_UNAVAILABLE = "WITNESS_VERIFICATION_UNAVAILABLE"
GATED_DISPATCH_OUTCOMES = frozenset({
    REFUSED_OPEN_REQUIREMENTS, WAIVED_OPEN_REQUIREMENTS,
    SPECIFICATION_VERIFICATION_UNAVAILABLE, WITNESS_VERIFICATION_REQUIRED,
    WITNESS_VERIFICATION_UNAVAILABLE,
})


@dataclass(frozen=True)
class LedgerGateSnapshot:
    marker: object
    open_items: tuple[object, ...]
    refusals: int

    @property
    def open_ids(self) -> tuple[str, ...]:
        ids = []
        for item in self.open_items:
            serialize = getattr(item, "to_dict", None)
            row = item if isinstance(item, Mapping) else serialize() if callable(serialize) else None
            ids.append(str(row.get("id") or "?") if isinstance(row, Mapping) else "?")
        return tuple(ids)

    @property
    def refuses_done(self) -> bool:
        return bool(self.open_items) and self.refusals < _SPEC_GATE_REFUSALS


@dataclass(frozen=True)
class CompletionProjection:
    outcome: str
    explanation: str
    open_ids: tuple[str, ...] = ()


def restore_gate_state(journal: object, marker: object) -> dict[str, object] | None:
    """Recover host refusal count after resume from the durable gate events."""
    expected_marker = str(marker)
    refusals = 0
    found = False

    def observe(row: Mapping[str, object]) -> None:
        nonlocal refusals, found
        if row.get("kind") != "spec_obligation_gate_refused":
            return
        found = True
        if str(row.get("progress_marker", "")) != expected_marker:
            refusals = 0
            return
        try:
            refusals = max(refusals + 1, int(row.get("refusal", refusals + 1)))
        except (TypeError, ValueError):
            refusals += 1

    rows = getattr(journal, "events", None)
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        for row in rows:
            if (isinstance(row, Sequence) and not isinstance(row, (str, bytes))
                    and len(row) == 2 and isinstance(row[0], str)
                    and isinstance(row[1], Mapping)):
                observe({"kind": row[0], **row[1]})
    else:
        path = getattr(journal, "path", None)
        if not isinstance(path, (str, os.PathLike)):
            return None
        try:
            with Path(path).open("r", encoding="utf-8") as source:
                for line in source:
                    try:
                        row = json.loads(line)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(row, Mapping):
                        observe(row)
        except OSError:
            return None
    if not found:
        return None
    return {"marker": marker, "refusals": refusals}


def gate_snapshot(
    ledger: object, gate_state: Mapping[str, object], journal: object = None,
) -> LedgerGateSnapshot:
    """Read the same progress marker and refusal count for preview and dispatch."""
    open_items = tuple(ledger.open_items())
    marker = ledger.progress_marker()
    state = gate_state
    if "marker" not in state and journal is not None:
        state = restore_gate_state(journal, marker) or state
    refusals = int(state.get("refusals", 0) or 0) if state.get("marker") == marker else 0
    return LedgerGateSnapshot(marker, open_items, refusals)


def project_completion(runtime: object | None) -> CompletionProjection | None:
    """Describe extra done gates without running them or consuming a refusal."""
    spec_on = getattr(runtime, "_spec_obligation_done_gate_on", False)
    witnesses_on = getattr(runtime, "_spec_witness_done_gate_on", False)
    if not spec_on and not witnesses_on:
        return None

    open_ids: tuple[str, ...] = ()
    ledger = getattr(runtime, "spec_obligations", None)
    if spec_on and ledger is not None:
        try:
            gate = gate_snapshot(
                ledger, getattr(runtime, "_spec_obligation_gate_state", None) or {},
                getattr(runtime, "journal", None),
            )
            open_ids = gate.open_ids
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
            _LOGGER.warning("specification completion preview unavailable (%s)", type(error).__name__)
            return CompletionProjection(
                SPECIFICATION_VERIFICATION_UNAVAILABLE,
                "specification completion could not be verified",
            )
        if gate.refuses_done:
            return CompletionProjection(
                REFUSED_OPEN_REQUIREMENTS,
                "refused while specification requirements remain open",
                open_ids,
            )

    if witnesses_on:
        from kernel_blind_witness import witness_gate

        state = getattr(runtime, "_blind_witness_state", None)
        try:
            if state is None or getattr(runtime, "_blind_witness_initialization_failed", False):
                raise ValueError("missing initialized witness state")
            # Authored witnesses with no current receipts still need done-time verification.
            clear, witness_ids, _ = witness_gate(state, {})
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
            _LOGGER.warning("witness completion preview unavailable (%s)", type(error).__name__)
            return CompletionProjection(
                WITNESS_VERIFICATION_UNAVAILABLE,
                "independent witness setup could not be verified",
                open_ids,
            )
        if not clear:
            return CompletionProjection(
                WITNESS_VERIFICATION_REQUIRED,
                "independent witness verification still applies",
                tuple(dict.fromkeys((*open_ids, *witness_ids))),
            )

    if open_ids:
        return CompletionProjection(
            WAIVED_OPEN_REQUIREMENTS,
            "the specification refusal limit was reached; requirements remain unmet "
            "and other completion gates still apply",
            open_ids,
        )
    return None
