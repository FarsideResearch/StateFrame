"""Provider-ingress accounting for prompt cache, reasoning tokens and cost.

llama.cpp timings.prompt_n counts evaluated (uncached) tokens; OpenAI
usage.prompt_tokens counts the total. Missing counters are never zero-filled.
Legacy journals are readable only when raw provider provenance is available.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal
from typing import Literal, TypedDict

MISSING = "MISSING"

UsageSource = Literal["provider_usage", "llama_timings", "none"]


class ProviderUsage(TypedDict):
    prompt_tokens: int | None
    cached_tokens: int | None
    uncached_prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    provider_cost: float | None
    usage_sources: dict[str, UsageSource]


class ProviderUsageObservation:
    """Share one normalization across the consumers of a physical reply."""

    __slots__ = ("_observed", "_usage")

    def __init__(self) -> None:
        self._observed = False
        self._usage: ProviderUsage | None = None

    def reset(self) -> None:
        self._observed = False
        self._usage = None

    def read(self, response: object) -> ProviderUsage | None:
        if not self._observed:
            self._usage = normalize_provider_usage(response)
            self._observed = True
        return self._usage


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _optional_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _count(value: object) -> int | str:
    count = _optional_count(value)
    return count if count is not None else MISSING


def _amount(value: object) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        amount = float(value)
    except OverflowError:
        return None
    return amount if math.isfinite(amount) and amount >= 0 else None


def normalize_provider_usage(response: object) -> ProviderUsage | None:
    """Normalize OpenAI-compatible usage, leaving timing-only records on the legacy path."""
    response = _mapping(response)
    usage = response.get("usage")
    if not isinstance(usage, Mapping):
        return None
    timings = _mapping(response.get("timings"))
    details = _mapping(usage.get("prompt_tokens_details"))
    completion_details = _mapping(usage.get("completion_tokens_details"))
    prompt = _optional_count(usage.get("prompt_tokens"))
    cached = _optional_count(details.get("cached_tokens"))
    evaluated = _optional_count(timings.get("prompt_n"))
    timing_cached = _optional_count(timings.get("cache_n"))
    alias_cached = _optional_count(timings.get("tokens_cached"))
    if alias_cached is None:
        alias_cached = _optional_count(response.get("tokens_cached"))
    if ((evaluated is not None or timing_cached is not None)
            and (cached is None or cached == timing_cached)
            and (timing_cached is not None or alias_cached is None)
            and not ({"estimated_cost", "cost", "completion_tokens_details"} & usage.keys())):
        return None
    if timing_cached is None:
        timing_cached = alias_cached

    prompt_source: UsageSource = "provider_usage" if prompt is not None else "none"
    cache_source: UsageSource = "provider_usage" if cached is not None else "none"
    if cached is None and timing_cached is not None:
        cached, cache_source = timing_cached, "llama_timings"
    if prompt is None and evaluated is not None and cached is not None and timing_cached == cached:
        prompt, prompt_source = evaluated + cached, "llama_timings"
    if prompt is not None and cached is not None and cached > prompt:
        cached, cache_source = None, "none"
    reasoning = _optional_count(completion_details.get("reasoning_tokens"))
    cost = _amount(usage.get("estimated_cost"))
    if cost is None:
        cost = _amount(usage.get("cost"))
    return {
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "uncached_prompt_tokens": prompt - cached if prompt is not None and cached is not None else None,
        "completion_tokens": _optional_count(usage.get("completion_tokens")),
        "reasoning_tokens": reasoning,
        "provider_cost": cost,
        "usage_sources": {
            "prompt_tokens": prompt_source,
            "cached_tokens": cache_source,
            "reasoning_tokens": "provider_usage" if reasoning is not None else "none",
            "provider_cost": "provider_usage" if cost is not None else "none",
        },
    }


def usage_call_kind(capture: object, contract: object = None) -> str:
    """Identify auxiliary calls from their host-owned contract or capture."""
    if contract is None:
        contract = getattr(capture, "_wire_truth_side_call_contract", None)
    for value in (getattr(contract, "tool_name", None), getattr(capture, "request_kind", None),
                  getattr(capture, "model_router_call_purpose", None)):
        if isinstance(value, str) and value:
            return value
    return "solver"


def provider_fields(usage: ProviderUsage, call_kind: str) -> dict[str, object]:
    return {**provider_journal_fields(usage), "call_kind": call_kind}


def provider_journal_fields(record: Mapping[str, object]) -> dict[str, object]:
    return {key: record[key] for key in ("reasoning_tokens", "provider_cost", "usage_sources", "call_kind")
            if key in record}


class ProviderCost:
    """Sum measured charges and track coverage, including explicit free calls."""

    def __init__(self) -> None:
        self.known = 0
        self.total = Decimal(0)

    def add(self, value: object) -> None:
        amount = _amount(value)
        if amount is not None:
            self.known += 1
            self.total += Decimal(str(amount))

    def fields(self, sends: int) -> dict[str, object]:
        total = float(self.total)
        return {
            "provider_cost_total": total if self.known and math.isfinite(total) else None,
            "provider_cost_coverage": {"n_sends_with_cost": self.known, "n_sends": sends},
        }


def _validated(total: object, cached: object, uncached: object) -> dict[str, int | str]:
    total, cached, uncached = _count(total), _count(cached), _count(uncached)
    if (isinstance(total, int) and (
            isinstance(cached, int) and cached > total
            or isinstance(uncached, int) and uncached > total
            or isinstance(cached, int) and isinstance(uncached, int)
            and cached + uncached != total)):
        total = cached = uncached = MISSING
    return {"total": total, "cached": cached, "uncached": uncached}


def normalize_prompt_tokens(response: object) -> dict[str, int | str]:
    """Normalize raw provider counters once, preserving unknown and invalid data."""
    provider = normalize_provider_usage(response)
    if provider is not None:
        return provider_prompt_tokens(provider)
    return legacy_prompt_tokens(response)


def provider_prompt_tokens(usage: ProviderUsage) -> dict[str, int | str]:
    return _validated(usage["prompt_tokens"], usage["cached_tokens"], usage["uncached_prompt_tokens"])


def legacy_prompt_tokens(response: object) -> dict[str, int | str]:
    response = _mapping(response)
    timings = _mapping(response.get("timings"))
    usage = _mapping(response.get("usage"))
    details = _mapping(usage.get("prompt_tokens_details"))
    total = _count(usage.get("prompt_tokens"))
    uncached = _count(timings.get("prompt_n"))
    cached = _count(timings.get("cache_n"))
    usage_cached = _count(details.get("cached_tokens"))
    if cached == MISSING:
        cached = usage_cached
    elif usage_cached != MISSING and cached != usage_cached:
        return _validated(MISSING, MISSING, MISSING)
    if total == MISSING and isinstance(uncached, int) and isinstance(cached, int):
        total = uncached + cached
    if uncached == MISSING and isinstance(total, int) and isinstance(cached, int):
        if cached > total:
            return _validated(MISSING, MISSING, MISSING)
        uncached = total - cached
    return _validated(total, cached, uncached)


def accounting_tokens(accounting: object, response: object = None) -> dict[str, int | str]:
    """Read normalized ingress; adapt older journals only from explicit raw fields."""
    accounting = _mapping(accounting)
    normalized = accounting.get("prompt_tokens")
    if isinstance(normalized, Mapping):
        return _validated(normalized.get("total"), normalized.get("cached"), normalized.get("uncached"))
    raw_timings = _mapping(accounting.get("raw_timings"))
    raw_usage = _mapping(accounting.get("raw_usage"))
    if raw_timings or raw_usage:
        return normalize_prompt_tokens({"timings": raw_timings, "usage": raw_usage})
    return normalize_prompt_tokens(response)


def compatibility_fields(counts: Mapping[str, object]) -> dict[str, object]:
    """Names retained for pre-normalization v30 consumers, with fixed meanings."""
    return {"logical_prompt_tokens": counts["total"], "cached_tokens": counts["cached"],
            "evaluated_prompt_tokens": counts["uncached"]}
