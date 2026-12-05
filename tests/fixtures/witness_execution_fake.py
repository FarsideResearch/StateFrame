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
    scheduled: bool = True


def mode() -> str:
    return os.environ.get("STATEFRAME_WITNESS_EXECUTION", "on")


def reds_are_current(_state: object) -> bool:
    """The source fixture injects its verdicts during request preparation."""
    return True


def red_reshow_pending(_state: object) -> bool:
    return False


def pending_product_reds(state, *, scheduled: bool = False) -> tuple[WitnessVerdict, ...]:
    # Include control outcomes to test the consumer boundary independently.
    verdicts = getattr(state, "_test_witness_verdicts", ())
    if scheduled:
        return tuple(verdict for verdict in verdicts if verdict.scheduled)
    return verdicts


def proactive_product_reds(state) -> tuple[WitnessVerdict, ...]:
    return pending_product_reds(state, scheduled=True)


def mark_delivered(state, verdicts, wire_request_id: str) -> None:
    state.journal.emit("test_witness_marked", wire_request_id=wire_request_id,
                       receipts=[item.receipt_id for item in verdicts], dispatch=False)
    state._test_witness_verdicts = tuple(
        item for item in state._test_witness_verdicts if item not in verdicts
    )
