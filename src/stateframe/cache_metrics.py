"""Translate provider responses to the host's send-record format."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

from stateframe.engine.kernel_prompt_accounting import (
    ProviderUsageObservation,
    normalize_provider_usage,
    provider_fields,
)

SIDE_SENDS = "side-sends.jsonl"
# One "start" row before every physical model request and one "end" row when it returns or fails,
# written by the engine child. A request killed in flight keeps only its start row, so it stays
# visible and is counted with unknown cost. Its own file: the replay tape (sends.jsonl, wire/) and
# the side-send receipts keep their exact format.
SEND_STARTS = "send-starts.jsonl"


def append_send_event(run: Path, row: Mapping[str, object]) -> None:
    """Durably append one send start/end row (fsync: it must survive a kill a moment later)."""
    line = (json.dumps(dict(row), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    descriptor = os.open(run / SEND_STARTS,
                         os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.write(descriptor, line)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def unrecorded_requests(run: Path) -> list[dict[str, object]]:
    """Physical requests that have no usage receipt, one row each, in start order.

    ``in_flight``: started and never ended (the engine was stopped while it waited).
    ``failed_unrecorded``: ended with an error that left no sends.jsonl or side-send row.
    ``unreceipted_response``: answered, but no usage receipt exists (a request made outside any
    engine request capture, or whose receipt row could not be written).
    Their cost is unknown, never zero. A torn final line from a killed writer is ignored.
    """
    try:
        raw = (run / SEND_STARTS).read_bytes()
    except FileNotFoundError:
        return []
    starts: dict[str, dict[str, object]] = {}
    ends: dict[str, dict[str, object]] = {}
    for line in raw.split(b"\n"):
        try:
            row = json.loads(line) if line.strip() else None
        except (ValueError, RecursionError):
            continue
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        if row.get("event") == "start":
            starts.setdefault(row["id"], row)
        elif row.get("event") == "end":
            ends.setdefault(row["id"], row)
    result = []
    for request_id, start in starts.items():
        end = ends.get(request_id)
        if end is None:
            state = "in_flight"
        elif end.get("recorded") is False:
            state = "failed_unrecorded" if end.get("outcome") == "error" else "unreceipted_response"
        else:
            continue
        result.append({key: start.get(key) for key in (
            "id", "send", "call_kind", "auxiliary", "attempt", "request_bytes", "request_sha256",
            "max_output_tokens", "started_unix")} | {"state": state, **(
                {"error": end.get("error")} if end is not None else {})})
    return result


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def response_metrics(response: object) -> dict[str, object]:
    response = response if isinstance(response, Mapping) else {}
    provider = normalize_provider_usage(response)
    if provider is not None:
        return {"total": provider["prompt_tokens"], "cached": provider["cached_tokens"],
                "uncached": provider["uncached_prompt_tokens"],
                "completion": provider["completion_tokens"],
                "provider_cost": provider["provider_cost"],
                "usage_sources": provider["usage_sources"]}
    return dict(_legacy_normalize(response.get("usage"), response.get("timings")))


def normalize(response_usage: object, timings: object) -> dict[str, int | None]:
    provider = normalize_provider_usage({"usage": response_usage, "timings": timings})
    if provider is not None:
        return {"total": provider["prompt_tokens"], "cached": provider["cached_tokens"],
                "uncached": provider["uncached_prompt_tokens"]}
    return _legacy_normalize(response_usage, timings)


def send_usage(response: object, call_kind: str = "solver", *,
               observation: ProviderUsageObservation | None = None) -> dict[str, object]:
    response = response if isinstance(response, Mapping) else {}
    provider = (observation.read(response) if observation is not None
                else normalize_provider_usage(response))
    if provider is not None:
        return {"prompt_tokens": provider["prompt_tokens"],
                "completion_tokens": provider["completion_tokens"],
                "cached_tokens": provider["cached_tokens"],
                **provider_fields(provider, call_kind)}
    usage = response.get("usage")
    counts = _legacy_normalize(usage, response.get("timings"))
    completion = _count(usage.get("completion_tokens")) if isinstance(usage, Mapping) else None
    return {"prompt_tokens": counts["total"], "completion_tokens": completion,
            "cached_tokens": counts["cached"]}


def recorded_metrics(record: Mapping[str, object]) -> dict[str, object]:
    """Read a flattened send record when the original response is unavailable."""
    total, cached = _count(record.get("prompt_tokens")), _count(record.get("cached_tokens"))
    if total is not None and cached is not None and cached > total:
        cached = None
    metrics: dict[str, object] = {
        "total": total, "cached": cached,
        "uncached": total - cached if total is not None and cached is not None else None,
    }
    if isinstance(record.get("usage_sources"), Mapping):
        metrics.update(usage_sources=record["usage_sources"], provider_cost=record.get("provider_cost"))
    return metrics


def read_side_sends(run: Path) -> list[dict[str, object]]:
    records = []
    try:
        with (run / SIDE_SENDS).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except FileNotFoundError:
        pass
    return records


def _legacy_normalize(response_usage: object, timings: object) -> dict[str, int | None]:
    """Return prompt token counts without mixing total and uncached counters.

    llama.cpp reports uncached prompt tokens as ``timings.prompt_n`` and reused
    tokens as ``timings.cache_n``. OpenAI-style usage reports a total in
    ``usage.prompt_tokens`` and may report reused tokens in
    ``usage.prompt_tokens_details.cached_tokens``.
    """
    usage = response_usage if isinstance(response_usage, Mapping) else {}
    timing = timings if isinstance(timings, Mapping) else {}
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, Mapping) else {}

    uncached = _count(timing.get("prompt_n"))
    cached = _count(timing.get("cache_n"))
    usage_total = _count(usage.get("prompt_tokens"))
    usage_cached = _count(details.get("cached_tokens"))

    # Redundant provider fields must agree. Prefer neither source on conflict:
    # choosing one would fabricate confidence in both the total and cache share.
    unknown = {"total": None, "cached": None, "uncached": None}
    if cached is not None and usage_cached is not None and cached != usage_cached:
        return unknown
    reported_cached = cached if cached is not None else usage_cached
    if (usage_total is not None and uncached is not None and reported_cached is not None
            and usage_total != uncached + reported_cached):
        return unknown

    # A consistent llama.cpp timing pair separates reused and newly evaluated tokens.
    if uncached is not None and cached is not None:
        return {"total": uncached + cached, "cached": cached, "uncached": uncached}

    if usage_total is not None:
        reported_cached = cached if cached is not None else usage_cached
        if reported_cached is not None:
            if reported_cached > usage_total:
                return {"total": usage_total, "cached": None, "uncached": None}
            return {"total": usage_total, "cached": reported_cached,
                    "uncached": usage_total - reported_cached}
        if uncached is not None:
            if uncached > usage_total:
                return {"total": usage_total, "cached": None, "uncached": None}
            return {"total": usage_total, "cached": usage_total - uncached,
                    "uncached": uncached}
        return {"total": usage_total, "cached": None, "uncached": None}

    # Retain partial measurements; derive total only when both disjoint parts exist.
    partial_cached = cached if cached is not None else usage_cached
    total = (uncached + partial_cached
             if uncached is not None and partial_cached is not None else None)
    return {"total": total, "cached": partial_cached, "uncached": uncached}
