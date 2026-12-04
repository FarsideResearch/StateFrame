"""Test producer for the witness execution contract."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class WitnessVerdict:
    obligation_id: str
    node_id: str
    revision: str
    outcome: str
    observation: str
    receipt_id: str


def mode() -> str:
    return os.environ.get("STATEFRAME_WITNESS_EXECUTION", "on")


def pending_product_reds(state) -> tuple[WitnessVerdict, ...]:
    # Include control outcomes to test the consumer boundary independently.
    return getattr(state, "_test_witness_verdicts", ())


def mark_delivered(state, verdicts, wire_request_id: str) -> None:
    state.journal.emit("test_witness_marked", wire_request_id=wire_request_id,
                       receipts=[item.receipt_id for item in verdicts], dispatch=False)
    state._test_witness_verdicts = tuple(
        item for item in state._test_witness_verdicts if item not in verdicts
    )
