"""Run the sealed-request validation once for a send whose inputs did not move.

One main send validates its sealed request at several boundaries (qualification, preflight,
provider entry, transport prologue, the pre-send guard, the post-submission guard). Each pass
re-derives the same digests, contracts and allocation proofs, which dominates the engine-side
cost of a provider call. A pass that succeeded is remembered under a key made of everything that
can change the verdict from outside the sealed request: the request identity and body digest, the
capture and runtime objects, the runtime receipt counts and the identities of the authority
objects the validation compares. A receipt written or an authority object replaced in between
forces a fresh validation.

The audit trail stays complete: a reused pass journals a compact ``boundary_contract_reused``
record carrying the contract id, the request sha and the sequence of the
``provider_boundary_contract_asserted`` record the full validation wrote, so every boundary of
every send is accounted for by an assertion or by a reuse record that points to one.
The deadline and the body-equals-wire proof are always evaluated fresh; failures are never
remembered; a key error, a missing original assertion or a failed reuse record falls back to full
validation.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable

REUSED_KIND = "boundary_contract_reused"
QUALIFIED_BOUNDARY = "qualified_request"
_STATS_ATTR = "_provider_validate_reuse_stats"
_PASS_ATTR = "_provider_validate_reuse_pass"
_ASSERTION_ATTR = "_completion_owner_last_boundary_assertion"

# Capture attributes a validation compares against the sealed authority. An identity change means the
# runtime replaced the object, so the remembered pass no longer describes it.
_AUTHORITY_ATTRIBUTES = (
    "frame_request_allocation", "_request_measurement", "request_action_contract",
    "_request_source_closure_override", "request_source_final_delivery",
    "request_budget_final_wire", "final_tool_surface", "framefit5_product_validation",
    "owner_presentation", "release_precomposed_host_text", "_working_set_certificate",
    "_request_token_meter", "_qualified_adapter", "request_kind",
)


def _stats(capture: object) -> dict[str, int]:
    stats = getattr(capture, _STATS_ATTR, None)
    if not isinstance(stats, dict):
        stats = {"full": 0, "reused": 0}
        try:
            setattr(capture, _STATS_ATTR, stats)
        except (AttributeError, TypeError):
            pass
    return stats


def _state_key(seal: object, capture: object, runtime: object) -> tuple[object, ...]:
    """Everything outside the sealed bytes that a validation verdict can depend on.

    The journal's own sequence is deliberately not part of the key: every guard emits audit
    records, so it advances between any two guards.
    """
    from kernel_host_cache import _receipt_counts

    return (
        seal.request_id, seal.body_digest, id(capture), id(runtime),
        _receipt_counts(runtime),
        tuple(id(getattr(capture, name, None)) for name in _AUTHORITY_ATTRIBUTES),
    )


def _body_matches_wire(seal: object, body: object) -> bool:
    candidate = seal.body if body is None else body
    return json.dumps(candidate).encode() == seal.wire


def _original_assertion(seal: object, runtime: object) -> dict[str, object] | None:
    """The assertion record this request's full validation wrote, if the runtime kept it."""
    info = getattr(runtime, _ASSERTION_ATTR, None)
    if (isinstance(info, dict) and info.get("request_id") == seal.request_id
            and info.get("boundary") == QUALIFIED_BOUNDARY
            and type(info.get("sequence")) is int):
        return info
    return None


def _journal_reuse(capture: object, seal: object, info: dict[str, object]) -> bool:
    """Write the compact reuse record; False means it could not be written."""
    try:
        capture.journal.emit(
            REUSED_KIND, producer="kernel_provider_validate_reuse",
            request_id=seal.request_id, boundary=info["boundary"],
            contract_id=info.get("decision_digest"),
            request_sha256="sha256:" + str(seal.body_digest),
            asserted_sequence=info["sequence"], dispatch=False)
        return True
    except Exception:  # noqa: BLE001 - an unrecorded reuse is not allowed, so validate in full
        return False


def validate_with_reuse(seal: object, capture: object, runtime: object, body: object,
                        full: Callable[[], None]) -> None:
    """Validate through ``full`` unless an unchanged send already passed it (see module doc)."""
    try:
        key = _state_key(seal, capture, runtime)
    except Exception:  # noqa: BLE001 - no usable key means no reuse, never a new failure
        full()
        return
    stats = _stats(capture)
    remembered = getattr(capture, _PASS_ATTR, None)
    if remembered is not None and remembered[0] == key:
        deadline = seal.deadline
        expired = deadline is not None and time.monotonic() >= deadline
        if not expired and _body_matches_wire(seal, body) and _journal_reuse(
                capture, seal, remembered[1]):
            stats["reused"] += 1
            return
    try:
        full()
    except BaseException:
        try:
            setattr(capture, _PASS_ATTR, None)
        except (AttributeError, TypeError):
            pass
        raise
    stats["full"] += 1
    info = _original_assertion(seal, runtime)
    try:
        setattr(capture, _PASS_ATTR, (key, info) if info is not None else None)
    except (AttributeError, TypeError):
        pass
