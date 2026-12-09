"""Run the sealed-request validation once for a send whose inputs did not move.

One main send validates its sealed request at four boundaries (provider entry, transport
prologue, the pre-send guard, the post-submission guard). Each pass re-derives the same
digests, contracts and allocation proofs, which dominates the engine-side cost of a provider
call. A pass that succeeded is remembered under a key made of everything that can change the
verdict from outside the sealed request: the request identity, the capture and runtime objects,
and the journal's receipt generation plus the identities of the authority objects the validation
compares. A receipt written in between moves the key and forces a fresh validation.

STATEFRAME_PROVIDER_VALIDATE_REUSE: off = validate every time; shadow (default) = validate every
time and journal provider_validate_reuse_shadow_mismatch if a pass the key said was unchanged
now fails; on = skip a repeat validation under an unchanged key. The deadline and the
body-equals-wire proof are always evaluated fresh; failures are never remembered.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable

SWITCH = "STATEFRAME_PROVIDER_VALIDATE_REUSE"
_MODES = frozenset({"off", "shadow", "on"})
_STATS_ATTR = "_provider_validate_reuse_stats"
_KEY_ATTR = "_provider_validate_reuse_key"
SHADOW_MISMATCH_KIND = "provider_validate_reuse_shadow_mismatch"


def mode() -> str:
    """Return the configured mode; an unrecognized value disables reuse."""
    value = os.environ.get(SWITCH, "shadow").strip().lower()
    return value if value in _MODES else "off"


def _stats(capture: object) -> dict[str, int]:
    stats = getattr(capture, _STATS_ATTR, None)
    if not isinstance(stats, dict):
        stats = {"full": 0, "reused": 0, "shadow_agree": 0, "shadow_mismatch": 0}
        try:
            setattr(capture, _STATS_ATTR, stats)
        except (AttributeError, TypeError):
            pass
    return stats


# Capture attributes a validation compares against the sealed authority. An identity change means the
# runtime replaced the object, so the remembered pass no longer describes it.
_AUTHORITY_ATTRIBUTES = (
    "frame_request_allocation", "_request_measurement", "request_action_contract",
    "_request_source_closure_override", "request_source_final_delivery",
    "request_budget_final_wire", "final_tool_surface", "framefit5_product_validation",
    "owner_presentation", "release_precomposed_host_text", "_working_set_certificate",
    "_request_token_meter", "_qualified_adapter", "request_kind",
)


def _state_key(seal: object, capture: object, runtime: object) -> tuple[object, ...] | None:
    """Everything outside the sealed bytes that a validation verdict can depend on.

    Audit-only journal records emitted between two guards of one send (for example the provider
    boundary assertions) do not move the key; receipts and replaced authority objects do.
    """
    from kernel_host_cache import _receipt_counts

    journal = getattr(runtime, "journal", None) or getattr(capture, "journal", None)
    generation = int(journal.receipt_cursor().generation)
    return (
        seal.request_id, seal.body_digest, id(capture), id(runtime), generation,
        _receipt_counts(runtime),
        tuple(id(getattr(capture, name, None)) for name in _AUTHORITY_ATTRIBUTES),
    )


def _body_matches_wire(seal: object, body: object) -> bool:
    candidate = seal.body if body is None else body
    return json.dumps(candidate).encode() == seal.wire


def _emit_mismatch(capture: object, error: BaseException) -> None:
    journal = getattr(capture, "journal", None)
    try:
        journal.emit(SHADOW_MISMATCH_KIND, request_id=getattr(capture, "request_id", None),
                     error_type=type(error).__name__, dispatch=False)
    except Exception:  # noqa: BLE001 - evidence must never become the failure it reports
        pass


def validate_with_reuse(seal: object, capture: object, runtime: object, body: object,
                        full: Callable[[], None]) -> None:
    """Validate through ``full`` unless an unchanged send already passed it (see module doc)."""
    current = mode()
    if current == "off":
        full()
        return
    try:
        key = _state_key(seal, capture, runtime)
    except Exception:  # noqa: BLE001 - no usable key means no reuse, never a new failure
        full()
        return
    stats = _stats(capture)
    remembered = getattr(capture, _KEY_ATTR, None)
    hit = remembered == key
    if hit and current == "on":
        deadline = seal.deadline
        if deadline is not None and time.monotonic() >= deadline:
            full()  # the full pass owns the deadline error and its timeout record
            return
        if _body_matches_wire(seal, body):
            stats["reused"] += 1
            return
        hit = False  # a changed body is the full pass's failure to raise
    try:
        full()
    except BaseException as error:
        try:
            setattr(capture, _KEY_ATTR, None)
        except (AttributeError, TypeError):
            pass
        if hit and current == "shadow":
            stats["shadow_mismatch"] += 1
            _emit_mismatch(capture, error)
        raise
    stats["full"] += 1
    if hit and current == "shadow":
        stats["shadow_agree"] += 1
    try:
        setattr(capture, _KEY_ATTR, key)
    except (AttributeError, TypeError):
        pass
