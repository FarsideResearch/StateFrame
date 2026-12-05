"""Stable, task-independent harness literacy prefix for StateFrame requests."""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence


MODE_ENV = "STATEFRAME_HARNESS_CARD"
SCHEMA = "stateframe-harness-card/1"
_OBLIGATION_GUIDANCE = (
    "Obligations are requirements awaiting evidence, not necessarily bugs. Use their stated evidence "
    "action; do not invent missing meanings.\n"
)
_REQUIREMENT_GUIDANCE = (
    "Use the stated evidence actions for task requirements. Do not invent missing meanings.\n"
)

# Keep the harness capability description consistent with its actual tools.
HARNESS_CARD = (
    "StateFrame is your current working state. Requirements define success; current host receipts "
    "establish only their recorded observations. A receipt binds an action/result to a revision; "
    "edits can stale it. Model notes are hypotheses; advisories neither grant permission nor prove failure.\n"
    f"{_OBLIGATION_GUIDANCE}"
    "A witness is a proposed input and expected result for a named requirement. Submit through the offered "
    "typed probe; the host runs it. Derive expectations from requirements, not observed output.\n"
    "Public PASS, done permission, acceptance, and submission are separate. Call done to request completion; "
    "inspect any refusal. Use its available clearing action. Make the code changes the task requires. "
    "Retry done only when explicitly offered. Uncertified submission preserves open "
    "evidence gaps; it does not certify correctness."
)


def mode() -> str:
    value = os.environ.get(MODE_ENV, "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def enabled() -> bool:
    return mode() == "on"


_LEGACY_CARD = HARNESS_CARD.replace(
    "Make the code changes the task requires.",
    "Repair demonstrated failures; do not edit merely to satisfy uncertainty.",
)
_HERO_CARDS = (HARNESS_CARD, HARNESS_CARD.replace(_OBLIGATION_GUIDANCE, _REQUIREMENT_GUIDANCE))
_LEGACY_CARDS = (_LEGACY_CARD, _LEGACY_CARD.replace(_OBLIGATION_GUIDANCE, _REQUIREMENT_GUIDANCE))


def _active_card() -> str:
    from kernel_read_receipts import hero_source_evidence_enabled, source_first_enabled
    from kernel_tool_surface import spec_obligations_guidance_enabled

    cards = _HERO_CARDS if source_first_enabled() and hero_source_evidence_enabled() else _LEGACY_CARDS
    return cards[0] if spec_obligations_guidance_enabled() else cards[1]


def _without_card(text: str) -> str:
    """Remove embedded copies of the card and the newline that joined each copy."""
    for card in (*_HERO_CARDS, *_LEGACY_CARDS):
        text = text.replace(card + "\n", "").replace(card, "")
    return text


def system_prefix(content: str) -> str:
    """Return one stable card followed by the existing generic system content.

    Exactly one copy of the card survives, and it is the prefix: a copy that an upstream
    prompt builder embedded mid-text is hoisted rather than duplicated, so the cacheable
    head stays identical whichever path assembled the system message.
    """
    text = str(content or "")
    card = _active_card()
    text = _without_card(text)
    return card + ("\n" + text if text else "")


def ensure_system_prefix(messages: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Insert the card before task-specific content without mutating ``messages``."""
    projected = [dict(message) for message in messages]
    if not enabled():
        return projected
    for index, message in enumerate(projected):
        if message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = system_prefix(content)
                return projected
            # Preserve structured/multimodal system content byte-for-byte;
            # put the stable text card in its own preceding system message.
            return [{"role": "system", "content": _active_card()}, *projected]
    return [{"role": "system", "content": _active_card()}, *projected]


def card_token_delta(before: str) -> int:
    """Use the local byte/4 accounting used by the request fitting prompt budget."""
    return (len(_active_card().encode("utf-8")) + 3) // 4 - ((len(str(before).encode("utf-8")) + 3) // 4)


__all__ = ["HARNESS_CARD", "MODE_ENV", "SCHEMA", "card_token_delta", "enabled", "ensure_system_prefix", "mode", "system_prefix"]
