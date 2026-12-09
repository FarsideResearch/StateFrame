"""Shared completion state for the run's independent-witness gate."""
from __future__ import annotations

import logging
from dataclasses import dataclass

_LOGGER = logging.getLogger(__name__)

WITNESS_VERIFICATION_REQUIRED = "WITNESS_VERIFICATION_REQUIRED"
WITNESS_VERIFICATION_UNAVAILABLE = "WITNESS_VERIFICATION_UNAVAILABLE"
GATED_DISPATCH_OUTCOMES = frozenset({
    WITNESS_VERIFICATION_REQUIRED, WITNESS_VERIFICATION_UNAVAILABLE,
})


@dataclass(frozen=True)
class CompletionProjection:
    outcome: str
    explanation: str
    open_ids: tuple[str, ...] = ()


def project_completion(runtime: object | None) -> CompletionProjection | None:
    """Describe the extra done gate without running it or consuming a refusal."""
    if not getattr(runtime, "_spec_witness_done_gate_on", False):
        return None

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
        )
    if not clear:
        return CompletionProjection(
            WITNESS_VERIFICATION_REQUIRED,
            "independent witness verification still applies",
            tuple(dict.fromkeys(witness_ids)),
        )
    return None
