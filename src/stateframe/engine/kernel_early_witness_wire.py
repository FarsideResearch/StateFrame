"""Carry one current public witness through its primary request's exact fit."""
from __future__ import annotations

from collections.abc import Mapping

from kernel_check_receipts import current_wire_revision
from kernel_early_witness import EarlyWitnessObservation
from kernel_host_authorship import ledger_of, row_kinds
from kernel_request_kind import PRIMARY
from kernel_stable_wire_ownership import request_frame_index

_WITNESS_NAME = "stateframe_early_witness"


def _observation(capture):
    observation = getattr(capture, "_early_witness_observation", None)
    if (getattr(capture, "request_kind", None) == PRIMARY
            and isinstance(observation, EarlyWitnessObservation)):
        return observation
    return None


def _witness_row(observation):
    return {"role": "user", "name": _WITNESS_NAME, "content": observation.content}


def _revision(runtime):
    try:
        return current_wire_revision(runtime)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


def attach_witness(capture, runtime, messages):
    observation = _observation(capture)
    if observation is None:
        return messages

    # A retry may be handed an earlier fitted body. Replace its owned carrier
    # so a changed product revision can never carry the previous result.
    witness_row = _witness_row(observation)
    messages = [row for row in messages if row != witness_row]
    if _revision(runtime) != observation.product_revision:
        return messages
    ledger = ledger_of(capture) or ledger_of(runtime)
    states = [index for index, kind in enumerate(row_kinds(ledger, messages, capture=capture))
              if kind == "state"]
    if len(states) > 1:
        return messages
    if states:
        frame = states[0]
    else:
        try:
            frame = request_frame_index(messages, capture=capture)
        except ValueError:
            return messages
    messages.insert(frame, witness_row)
    return messages


def attest_witness(capture, body: Mapping[str, object]) -> None:
    observation = _observation(capture)
    if observation is None or getattr(capture, "qualified_request", None) is None:
        return
    revision = _revision(capture.completion_owner_runtime)
    messages = body.get("messages")
    delivered = (revision == observation.product_revision and isinstance(messages, list)
                 and _witness_row(observation) in messages)
    capture.journal.emit(
        "public_observation_final_wire",
        producer="kernel_early_witness_wire",
        request_id=capture.request_id,
        status="delivered" if delivered else "not_present",
        observation_count=int(delivered),
        evidence_ids=[observation.evidence_id] if delivered else [],
        product_revision=revision,
        dispatch=False,
    )
