"""Canonical request encoding and HMAC signing."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

from .types import InvalidDelivery


def canonical_body(event_type: str, delivery_id: str, payload: dict[str, Any]) -> bytes:
    """Encode an event consistently so signatures do not depend on key order."""
    if not event_type.strip() or not delivery_id.strip():
        raise InvalidDelivery("event_type and delivery_id must not be blank")
    if not isinstance(payload, dict):
        raise InvalidDelivery("payload must be a JSON object")
    envelope = {
        "delivery_id": delivery_id,
        "event_type": event_type,
        "payload": payload,
    }
    try:
        text = json.dumps(
            envelope,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise InvalidDelivery("event must contain only finite JSON values") from exc
    return text.encode("utf-8")


def make_signature(secret: str, body: bytes) -> str:
    """Return a versioned SHA-256 HMAC suitable for a request header."""
    if not secret:
        raise ValueError("secret must not be blank")
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"v1={digest}"


def verify_signature(secret: str, body: bytes, candidate: str) -> bool:
    """Compare signatures without leaking a timing-dependent prefix check."""
    if not isinstance(candidate, str) or not candidate.startswith("v1="):
        return False
    expected = make_signature(secret, body)
    return hmac.compare_digest(expected, candidate)
