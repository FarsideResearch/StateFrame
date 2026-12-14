"""Receipt-bound continuation refresh after automatic public verification."""
from __future__ import annotations

import os
from collections.abc import Mapping

from kernel_verdict import SATISFIED, TrustedTestReceipt, Verdict

MODE_ENV = "STATEFRAME_GREEN_REVALIDATE"
DEFERRED_MODE_ENV = "STATEFRAME_GREEN_REVALIDATE_DEFERRED"
SCHEMA = "stateframe-green-revalidate/1"


def mode() -> str:
    value = os.environ.get(MODE_ENV, "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def deferred_mode() -> str:
    value = os.environ.get(DEFERRED_MODE_ENV, "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{DEFERRED_MODE_ENV} must be off or on")
    return value


def receipt_pair(runtime: object, reference: str) -> tuple[str, Mapping[str, object]] | None:
    """Resolve only a unique provider-to-host pair, including legacy single-key rows."""
    if not isinstance(reference, str) or not reference.strip():
        return None
    rows = [row for row in getattr(runtime, "test_receipts", ()) if isinstance(row, Mapping)]
    matches = [row for row in rows if row.get("receipt_id", row.get("event_id")) == reference]
    if len(matches) != 1:
        return None
    row = matches[0]
    host_id = row.get("event_id", reference)
    if not isinstance(host_id, str) or not host_id.strip():
        return None
    # Either half reused by another row makes the join ambiguous, even
    # when that row is older or no longer counts towards the verdict.
    if any(other is not row and (other.get("event_id") in (reference, host_id)
                                or other.get("receipt_id") in (reference, host_id))
           for other in rows):
        return None
    return host_id, row


def matching_edit_trigger(edit: Mapping[str, object], actions: Mapping[str, dict],
                          test: Mapping[str, object]) -> bool:
    """An earlier queued edit cannot refresh the final edit's continuation."""
    reference = edit.get("receipt_id")
    if not isinstance(reference, str) or not reference.strip():
        return False
    keys = ("continuation_id", "continuation_effect_id", "continuation_dispatch_ref")
    if any(key in edit for key in keys) and any(edit.get(key) != test.get(key) for key in keys):
        return False
    action = actions.get(reference)
    if action is None:
        # A standalone visible refresh can have a synthetic ID and no action.
        return True
    receipt = action.get("receipt")
    return (isinstance(receipt, Mapping) and receipt.get("receipt_id") == reference
            and receipt.get("result_class") == "APPLIED"
            and all(receipt.get(key) == test.get(key) for key in keys))


def trusted_current_receipt(runtime: object, receipt_ref: str) -> tuple[Verdict, TrustedTestReceipt] | None:
    """Select the exact current passing receipt from the shared verdict."""
    verdict_fn = getattr(runtime, "public_test_verdict", None)
    binding_fn = getattr(runtime, "binding", None)
    if not callable(verdict_fn) or not callable(binding_fn):
        return None
    try:
        verdict = verdict_fn()
        current = binding_fn()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None
    if not isinstance(verdict, Verdict) or verdict.state != SATISFIED:
        return None
    if not isinstance(current, Mapping) or not current or verdict.current_binding != current:
        return None
    matches = [receipt for receipt in verdict.trusted_receipts
               if isinstance(receipt, TrustedTestReceipt) and receipt.receipt_id == receipt_ref]
    if len(matches) != 1:
        return None
    receipt = matches[0]
    if (receipt.binding != current or receipt.after_binding != current
            or receipt.exit_code != 0 or receipt.binding_stable is not True):
        return None
    return verdict, receipt


def effect_is_settled(runtime: object, effect_id: str | None) -> bool:
    continuation = getattr(runtime, "continuation", None)
    state = getattr(getattr(continuation, "engine", None), "state", None)
    effects = getattr(state, "effects", {}) if state is not None else {}
    effect = effects.get(effect_id) if isinstance(effects, Mapping) else None
    return effect is not None and getattr(effect, "status", None) == "applied"


__all__ = ["DEFERRED_MODE_ENV", "SCHEMA", "deferred_mode", "effect_is_settled",
           "mode", "trusted_current_receipt"]
