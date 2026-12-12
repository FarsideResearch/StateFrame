"""Proof-bound endpoint dialect and native feature capabilities."""
from __future__ import annotations

import os
import sys
import threading
import time
import urllib.parse
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stateframe.endpoint import ProviderEpoch

try:  # Host runner imports the helper as a package; the engine loads it top-level.
    from .kernel_bounded_http import bounded_json_probe, last_probe_error
    from .kernel_launch_identity_cost import (
        OPENAI_REASONING_EFFORTS, SIDE_CALL_REASONING_EFFORT_ENV,
        ProviderBoundaryContractError, normalized_reasoning_effort, side_call_reasoning_effort,
    )
except ImportError:
    from kernel_bounded_http import bounded_json_probe, last_probe_error
    from kernel_launch_identity_cost import (
        OPENAI_REASONING_EFFORTS, SIDE_CALL_REASONING_EFFORT_ENV,
        ProviderBoundaryContractError, normalized_reasoning_effort, side_call_reasoning_effort,
    )


LLAMA_CPP = "llama.cpp"
OPENAI_STRICT = "openai-strict"
PROVIDER_OVERRIDE_ENV = "STATEFRAME_PROVIDER"
# HTTP 503 and 429 answers may indicate a provider that is loading or rate-limited.
PROBE_RETRY_DELAYS = (1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 30.0)
# No-response outcomes keep the base's short schedule; they cannot identify why
# the endpoint did not answer.
PROBE_UNREACHABLE_RETRY_DELAYS = (0.25, 0.5, 1.0)

# Tests replace this module-local seam without changing subprocess polling sleeps.
_sleep = time.sleep
PROBE_DEGRADED_EVENT = "provider_probe_degraded"
PROBE_DEGRADED_CODE = "props_probe_unreachable"
PROBE_FAULT_HANDLER = "kernel_provider_dialect.props_probe"
PROBE_FALLBACK_ID = "openai_strict_without_props"
RUN_CAPABILITY_CACHE: dict[str, "ProviderCapabilities"] = {}
RUN_DIALECT_JOURNALED: set[str] = set()
_ORIGIN_LOCKS: dict[str, threading.Lock] = {}
_ORIGIN_LOCKS_GUARD = threading.Lock()
_JOURNAL_GUARD = threading.Lock()


# Provider capability: dialects whose hosted providers stream replies as OpenAI-style SSE
# (OpenAI-compatible hosted APIs). llama.cpp stays non-streamed so its request bytes hold.
STREAMING_DIALECTS = frozenset({OPENAI_STRICT})
# Hosted profiles set the remote silence cap; local-model profiles never do.
HOSTED_PROFILE_ENV = "STATEFRAME_REMOTE_SILENCE_CAP_S"


def supports_streaming(dialect: str) -> bool:
    """Whether the dialect's provider capability includes streamed (SSE) replies."""
    return dialect in STREAMING_DIALECTS


def streams_replies(dialect: str, environ: Mapping[str, str] | None = None) -> bool:
    """Whether requests in this dialect go out streamed: a streaming dialect on a hosted profile."""
    source = os.environ if environ is None else environ
    return supports_streaming(dialect) and bool(str(source.get(HOSTED_PROFILE_ENV, "")).strip())


@dataclass(frozen=True)
class ProbeDegradation:
    """Why an unreachable /props forced the openai-strict fallback (no message text)."""

    attempts: int
    last_error_type: str
    elapsed_ms: int


class ProbePropsUnreachable(RuntimeError):
    """Fault-record carrier for a transient /props failure. Built for record_fault, never raised.

    The text names only the transport exception class, attempt count and elapsed time: no origin,
    no key, no errno text.
    """

    fault_code = PROBE_DEGRADED_CODE

    def __init__(self, degradation: ProbeDegradation) -> None:
        super().__init__(
            f"{degradation.last_error_type} after {degradation.attempts} attempt(s) "
            f"in {degradation.elapsed_ms} ms"
        )
        self.degradation = degradation


@dataclass(frozen=True)
class ProviderCapabilities:
    dialect: str = OPENAI_STRICT
    slots: bool = False
    slot_ids: frozenset[int] = frozenset()
    reason: str = "openai-strict because /props was unreachable"
    props_status: int | None = None
    slots_status: int | None = None
    probe_degradation: ProbeDegradation | None = None
    _preflight_epoch: ProviderEpoch | None = field(default=None, compare=False, repr=False)
    context_tokens: int | None = None

    @property
    def continuation(self) -> bool:
        return self.dialect == LLAMA_CPP

    @property
    def streaming(self) -> bool:
        return supports_streaming(self.dialect)

    def to_record(self) -> dict[str, object]:
        return {
            "dialect": self.dialect,
            "slots": self.slots,
            "slot_ids": sorted(self.slot_ids),
            "reason": self.reason,
            "props_status": self.props_status,
            "slots_status": self.slots_status,
            **({"context_tokens": self.context_tokens} if self.context_tokens is not None else {}),
            "probe_degradation": (
                None if self.probe_degradation is None else {
                    "attempts": self.probe_degradation.attempts,
                    "last_error_type": self.probe_degradation.last_error_type,
                    "elapsed_ms": self.probe_degradation.elapsed_ms,
                }
            ),
        }


def _verified_capability_record(record: object) -> ProviderCapabilities | None:
    """Validate the successful, default preflight results eligible for disk reuse."""
    if not isinstance(record, dict) or record.keys() - {"context_tokens"} != {
        "dialect", "slots", "slot_ids", "reason", "props_status", "slots_status", "probe_degradation",
    }:
        return None
    props_status, slots_status = record["props_status"], record["slots_status"]
    ids = record["slot_ids"]
    context = record.get("context_tokens")
    if ((context is not None and (type(context) is not int or context < 1))
            or record["probe_degradation"] is not None
            or type(props_status) is not int or props_status not in {200, 404}
            or type(slots_status) is not int or slots_status not in {200, 404}
            or type(record["slots"]) is not bool or record["slots"] != (slots_status == 200)
            or not isinstance(ids, list) or len(ids) > 256
            or any(type(slot_id) is not int or slot_id < 0 for slot_id in ids)
            or ids != sorted(set(ids)) or bool(ids) != record["slots"]):
        return None
    dialect, reason = record["dialect"], record["reason"]
    if dialect == LLAMA_CPP:
        if reason == "proven by /props":
            if props_status != 200:
                return None
        elif reason != "proven by /slots" or not record["slots"]:
            return None
    elif (dialect != OPENAI_STRICT or props_status != 404 or slots_status != 404
          or reason != "openai-strict because /props was 404 and /slots was unproven"):
        return None
    return ProviderCapabilities(
        dialect=dialect, slots=record["slots"], slot_ids=frozenset(ids), reason=reason,
        props_status=props_status, slots_status=slots_status, context_tokens=context,
    )


def _probe_degradation_from_record(value: object) -> ProbeDegradation | None:
    """Rebuild a host-proven degradation; anything unknown or malformed is dropped."""
    if not isinstance(value, Mapping):
        return None
    attempts = value.get("attempts")
    last_error_type = value.get("last_error_type")
    elapsed_ms = value.get("elapsed_ms")
    if (type(attempts) is not int or attempts < 1
            or type(elapsed_ms) is not int or elapsed_ms < 0
            or not isinstance(last_error_type, str) or not last_error_type.isidentifier()
            or len(last_error_type) > 64):
        return None
    return ProbeDegradation(attempts=attempts, last_error_type=last_error_type, elapsed_ms=elapsed_ms)


def seed_run_capability_cache(records: object) -> None:
    """Install host-proven capabilities before the engine starts sending requests."""
    RUN_CAPABILITY_CACHE.clear()
    with _JOURNAL_GUARD:
        RUN_DIALECT_JOURNALED.clear()
    if not isinstance(records, Mapping):
        return
    for origin, value in records.items():
        if not isinstance(origin, str) or origin_of(origin) != origin or not isinstance(value, Mapping):
            continue
        dialect = value.get("dialect")
        slots = value.get("slots")
        slot_ids = value.get("slot_ids")
        reason = value.get("reason")
        props_status = value.get("props_status")
        slots_status = value.get("slots_status")
        context = value.get("context_tokens")
        if (dialect not in {LLAMA_CPP, OPENAI_STRICT} or type(slots) is not bool
                or not isinstance(slot_ids, list)
                or any(type(slot_id) is not int or slot_id < 0 for slot_id in slot_ids)
                or not isinstance(reason, str)
                or (props_status is not None and type(props_status) is not int)
                or (slots_status is not None and type(slots_status) is not int)):
            continue
        RUN_CAPABILITY_CACHE[origin] = ProviderCapabilities(
            dialect=dialect, slots=slots, slot_ids=frozenset(slot_ids), reason=reason,
            props_status=props_status, slots_status=slots_status,
            context_tokens=context if type(context) is int and context > 0 else None,
            probe_degradation=_probe_degradation_from_record(value.get("probe_degradation")),
        )


def mark_dialect_journaled(origin: str) -> bool:
    """Return true once per run when the first request selects an origin."""
    if not origin:
        return False
    with _JOURNAL_GUARD:
        if origin in RUN_DIALECT_JOURNALED:
            return False
        RUN_DIALECT_JOURNALED.add(origin)
        return True


class ProviderCapabilityError(ProviderBoundaryContractError):
    """A selected native feature lacks proof on its selected endpoint."""

    def __init__(self, feature: str, capability: str) -> None:
        self.feature = feature
        self.capability = capability
        super().__init__(
            "provider_capability_missing",
            f"{feature} requires proven {capability} capability",
        )


def origin_of(endpoint: str) -> str:
    """Return a credential-free HTTP origin for probes and journal records."""
    try:
        parsed = urllib.parse.urlsplit(endpoint)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return ""
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not host:
        return ""
    authority = f"[{host}]" if ":" in host else host
    default_port = 80 if scheme == "http" else 443
    if port is not None and port != default_port:
        authority += f":{port}"
    return urllib.parse.urlunsplit((scheme, authority, "", "", ""))


def _llama_props(payload: object) -> bool:
    if not isinstance(payload, Mapping):
        return False
    settings = payload.get("default_generation_settings")
    if not isinstance(settings, Mapping):
        return False
    context = payload.get("n_ctx", settings.get("n_ctx"))
    model_path = payload.get("model_path", settings.get("model_path"))
    return (type(context) is int and context > 0
            or isinstance(model_path, str) and bool(model_path.strip()))


def _llama_context(props, slots_result, *, slots_proven, cached):
    if slots_proven:
        sizes = [item["n_ctx"] for item in slots_result[1] if isinstance(item, Mapping)
                 and type(item.get("n_ctx")) is int and item["n_ctx"] > 0]
        if sizes:
            return min(sizes)
    if cached is not None:
        return cached.context_tokens
    payload = props[1] if props is not None and props[0] == 200 else None
    if not _llama_props(payload):
        return None
    context = payload.get("n_ctx", payload["default_generation_settings"].get("n_ctx"))
    return context if type(context) is int and context > 0 else None


def _slots_proof(
    result: tuple[int, object] | None, *, require_llama_shape: bool = False,
) -> tuple[bool, frozenset[int], int | None]:
    if result is None:
        return False, frozenset(), None
    status, payload = result
    if status != 200 or not isinstance(payload, list):
        return False, frozenset(), status
    if not require_llama_shape:
        # /props already established the dialect; preserve the older slot contract.
        slot_ids = frozenset(
            item["id"] for item in payload
            if isinstance(item, Mapping) and type(item.get("id")) is int and item["id"] >= 0
        )
        return True, slot_ids, status
    if not payload:
        return False, frozenset(), status
    slot_ids: set[int] = set()
    for item in payload:
        if (not isinstance(item, Mapping)
                or type(item.get("id")) is not int or item["id"] < 0
                or type(item.get("n_ctx")) is not int or item["n_ctx"] <= 0
                or type(item.get("is_processing")) is not bool):
            return False, frozenset(), status
        slot_ids.add(item["id"])
    if len(slot_ids) != len(payload):
        return False, frozenset(), status
    return True, frozenset(slot_ids), status


def _transient_probe(result: tuple[int, object] | None) -> bool:
    """No usable answer, a server fault, or rate limiting: worth another attempt."""
    return result is None or result[0] >= 500 or result[0] == 429


def probe_degradation_warning(capabilities: ProviderCapabilities, origin: str) -> str | None:
    """One operator-facing line for a transient-failure fallback, or None."""
    degradation = capabilities.probe_degradation
    if degradation is None:
        return None
    return (
        f"WARNING: /props probe to {origin} gave no usable answer after "
        f"{degradation.attempts} attempt(s) ({degradation.last_error_type}); running as "
        "openai-strict with no tokenizer and no llama.cpp request shape"
    )


def probe_degradation_event(
    capabilities: ProviderCapabilities, origin: str,
) -> dict[str, object] | None:
    """Return the fields of the once-per-run degradation event, and warn on stderr.

    Callers journal the result under PROBE_DEGRADED_EVENT, gated by the same
    once-per-origin guard that journals provider_dialect. Returns None when the
    dialect was not a transient fallback.
    """
    degradation = capabilities.probe_degradation
    warning = probe_degradation_warning(capabilities, origin)
    if degradation is None or warning is None:
        return None
    # Standalone adapters have no host preflight, so the child prints its own line.
    print(warning, file=sys.stderr, flush=True)
    # Typed fault row in problems.jsonl (logging only; never raises, never changes the fallback).
    # Lazy top-level import: this function runs only in the engine process, where the engine dir is on
    # sys.path; the host runner uses probe_degradation_warning and must not import the reason log.
    from kernel_fault_disposition import record_fault

    record_fault(PROBE_FAULT_HANDLER, ProbePropsUnreachable(degradation), disposition="degraded",
                 observed_at=PROBE_FAULT_HANDLER, origin=origin, fallback_id=PROBE_FALLBACK_ID,
                 journal=False)
    return {
        "code": PROBE_DEGRADED_CODE,
        "endpoint_origin": origin,
        "attempts": degradation.attempts,
        "last_error_type": degradation.last_error_type,
        "elapsed_ms": degradation.elapsed_ms,
        "dialect": OPENAI_STRICT,
        "tokenizer": False,
    }


def capabilities_for(
    endpoint: str,
    key: str,
    *,
    deadline: float | None = None,
    require_slots: bool = True,
    cache: MutableMapping[str, ProviderCapabilities] | None = None,
    environ: Mapping[str, str] | None = None,
    epoch: ProviderEpoch | None = None,
) -> ProviderCapabilities:
    """Classify the selected origin once per run, using its selected API key.

    The engine child owns the default module cache for one run and seeds it from
    the host's route preflight. Standalone adapters can pass their own run cache.
    A host supplying an epoch scopes its run cache to the same selected route.
    """
    origin = origin_of(endpoint)
    if not origin:
        return ProviderCapabilities()
    selected_cache = RUN_CAPABILITY_CACHE if cache is None else cache
    if epoch is not None and not epoch.matches(endpoint, key):
        epoch = None

    def run_cached() -> ProviderCapabilities | None:
        result = selected_cache.get(origin)
        if result is not None and (result._preflight_epoch is not epoch
                                   or epoch is not None and epoch.invalidated):
            return None
        return result

    cached = run_cached()
    if cached is not None and (
        not require_slots or cached.slots or cached.slots_status is not None
    ):
        return cached
    with _ORIGIN_LOCKS_GUARD:
        origin_lock = _ORIGIN_LOCKS.setdefault(origin, threading.Lock())
    if deadline is None:
        origin_lock.acquire()
    else:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not origin_lock.acquire(timeout=remaining):
            raise TimeoutError("tokenizer request deadline expired")
    try:
        cached = run_cached()
        if cached is not None and (
            not require_slots or cached.slots or cached.slots_status is not None
        ):
            return cached
        cached_llama_proof = None
        if (cached is not None and cached.dialect == LLAMA_CPP
                and not cached.slots and cached.slots_status is None):
            cached_llama_proof = cached

        source = os.environ if environ is None else environ
        override = str(source.get(PROVIDER_OVERRIDE_ENV, "")).strip().casefold() == LLAMA_CPP
        persistent = epoch if require_slots and not override and cached_llama_proof is None else None
        if persistent is not None:
            verified = _verified_capability_record(persistent.lookup("capabilities"))
            if verified is not None and verified.dialect == LLAMA_CPP and verified.context_tokens is None:
                capacity = persistent.verified_slot_capacity(verified.slot_ids)
                # A legacy proof cannot supply a context limit without its matching slot evidence.
                verified = replace(verified, context_tokens=capacity) if capacity is not None else None
            if verified is not None and verified.slots == persistent.covers_slots:
                verified = replace(verified, _preflight_epoch=epoch)
                selected_cache[origin] = verified
                return verified

        started = time.monotonic()
        waiting_notice_printed = False

        def probe(path: str, *, retry: bool = True) -> tuple[tuple[int, object] | None, bool, int, str]:
            """Return (result, cut_short, attempts, last_error_type).

            HTTP 503 and 429 answers use the extended per-path schedule. Other
            transient answers retain the short schedule. Definite answers return on
            their first attempt, and no schedule passes the caller deadline.
            """
            nonlocal waiting_notice_printed
            attempts = 0
            last_error = "TimeoutError"
            result: tuple[int, object] | None = None
            # An operator override or an already-proven dialect never waits on retries.
            retries = PROBE_UNREACHABLE_RETRY_DELAYS if retry and not override else ()
            extended_retries = False
            retry_index = 0
            while True:
                if attempts:
                    if retry_index >= len(retries):
                        break
                    delay = retries[retry_index]
                    if deadline is not None and deadline - time.monotonic() <= delay:
                        break
                    if (delay > 5.0 and result is not None and result[0] in {429, 503}
                            and not waiting_notice_printed):
                        waiting_notice_printed = True
                        print(
                            f"INFO: {path} probe received HTTP {result[0]}; "
                            f"waiting {delay:g}s before retry",
                            file=sys.stderr,
                            flush=True,
                        )
                    _sleep(delay)
                    retry_index += 1
                if deadline is not None and deadline <= time.monotonic():
                    break
                attempts += 1
                deadline_kw: dict[str, float] = {} if deadline is None else {"deadline": deadline}
                result = bounded_json_probe(origin, key, path, **deadline_kw)
                if not _transient_probe(result):
                    return result, False, attempts, last_error
                if result is not None:
                    last_error = "HTTPRateLimit" if result[0] == 429 else "HTTPServerError"
                    use_extended_retries = result[0] in {429, 503}
                else:
                    transport_error = last_probe_error()
                    last_error = transport_error or "TimeoutError"
                    use_extended_retries = False
                if use_extended_retries and not extended_retries:
                    extended_retries = True
                    retries = PROBE_RETRY_DELAYS if retry and not override else ()
                    retry_index = 0
            cut_short = result is None and deadline is not None and time.monotonic() >= deadline
            return result, cut_short, attempts, last_error

        if cached_llama_proof is not None:
            # A later slot request upgrades the cached dialect proof without
            # redetecting it through an endpoint whose /props may now be absent.
            props, props_cut_short, props_attempts, props_error = None, False, 0, None
            props_status = cached_llama_proof.props_status
            props_is_llama = True
        else:
            props, props_cut_short, props_attempts, props_error = probe("/props")
            props_status = props[0] if props is not None else None
            props_is_llama = props is not None and props[0] == 200 and _llama_props(props[1])

        # Dialect proof for tokenization needs /props, never slot discovery.
        slots_probe_skipped = not require_slots
        if slots_probe_skipped:
            slots_result, slots_cut_short = None, False
        else:
            slots_result, slots_cut_short, _slots_attempts, _slots_error = probe(
                "/slots", retry=cached_llama_proof is None)
        slots, slot_ids, slots_status = _slots_proof(
            slots_result,
            require_llama_shape=not (override or props_is_llama),
        )

        if cached_llama_proof is not None:
            dialect = LLAMA_CPP
            reason = cached_llama_proof.reason
        elif override:
            dialect = LLAMA_CPP
            if props is None:
                reason = "operator override, /props unreachable"
            elif props_is_llama:
                reason = "operator override, /props answered llama.cpp shape"
            elif props_status == 404:
                reason = "operator override, /props answered 404"
            elif props_status == 200:
                reason = "operator override, /props answered non-llama shape"
            else:
                reason = f"operator override, /props answered HTTP {props_status}"
        elif props_is_llama:
            dialect = LLAMA_CPP
            reason = "proven by /props"
        elif slots:
            # A populated llama.cpp slot array has its own typed fields and remains
            # authoritative when a relay or gateway omits the separate /props route.
            dialect = LLAMA_CPP
            reason = "proven by /slots"
        elif props is None:
            dialect = OPENAI_STRICT
            reason = "openai-strict because /props was unreachable and /slots was unproven"
        elif props_status == 404:
            dialect = OPENAI_STRICT
            reason = "openai-strict because /props was 404 and /slots was unproven"
        else:
            dialect = OPENAI_STRICT
            reason = "openai-strict because /props was not llama.cpp and /slots was unproven"

        # A fallback caused by a transient /props failure is recorded so the caller
        # can journal and announce it. Operator overrides and definite answers are not.
        probe_degradation = None
        if (dialect == OPENAI_STRICT and not override and cached_llama_proof is None
                and (props is None or _transient_probe(props))):
            probe_degradation = ProbeDegradation(
                attempts=props_attempts,
                last_error_type=props_error or "TimeoutError",
                elapsed_ms=int((time.monotonic() - started) * 1000),
            )
        result = ProviderCapabilities(
            dialect=dialect,
            context_tokens=(_llama_context(props, slots_result, slots_proven=slots,
                                            cached=cached_llama_proof)
                            if dialect == LLAMA_CPP else None),
            slots=slots,
            slot_ids=slot_ids,
            reason=reason,
            props_status=props_status,
            slots_status=slots_status,
            probe_degradation=probe_degradation,
            _preflight_epoch=epoch,
        )
        if persistent is not None:
            record = result.to_record()
            complete = not slots or _slots_proof(slots_result, require_llama_shape=True)[0]
            if slots_result is not None:
                persistent.observe_slots(slots_result[1] if slots_status == 200 else None)
            persistent.observe_capabilities(
                record if (complete and slots == persistent.covers_slots
                           and _verified_capability_record(record)) else None,
            )
        if cached_llama_proof is not None:
            if not slots_cut_short:
                selected_cache[origin] = result
        elif slots_probe_skipped and props_is_llama:
            # Keep a successful /props proof even though this caller did not
            # need /slots. A later caller can upgrade it if slots are required.
            selected_cache[origin] = result
        elif not (props_cut_short or slots_cut_short or slots_probe_skipped):
            selected_cache[origin] = result
        return result
    finally:
        origin_lock.release()


def require_feature(
    capabilities: ProviderCapabilities,
    feature: str,
    *,
    slots: bool = False,
    continuation: bool = False,
    slot_id: int | None = None,
) -> None:
    missing: list[str] = []
    if capabilities.dialect != LLAMA_CPP:
        missing.append(LLAMA_CPP)
    if slots and not capabilities.slots:
        missing.append("/slots")
    if continuation and not capabilities.continuation:
        missing.append("llama.cpp continuation")
    if slot_id is not None and slot_id not in capabilities.slot_ids:
        missing.append(f"/slots id {slot_id}")
    if missing:
        raise ProviderCapabilityError(feature, " and ".join(missing))


def require_routed_static_slot(
    capabilities: ProviderCapabilities,
    slot_id: int | None = None,
) -> None:
    """Require proof for a route's explicitly configured static or automatic slot."""
    require_feature(
        capabilities, "routed static slot", slots=True, slot_id=slot_id,
    )


def require_selected_request_features(
    capabilities: ProviderCapabilities,
    body: Mapping[str, object],
    *,
    route_slot: int | None = None,
    call_purpose: str | None = None,
    inherit_run_cache: bool = True,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Refuse explicitly selected native request features before provider dispatch."""
    source = os.environ if environ is None else environ
    run_unpinned = inherit_run_cache and source.get("STATEFRAME_PROMPT_CACHE_UNPINNED", "off") == "on"
    if inherit_run_cache and not run_unpinned and source.get("STATEFRAME_KV_CHUNK_REUSE", "off").strip().lower() in {
            "on", "1", "true", "yes"}:
        require_feature(capabilities, "KV_CHUNK_REUSE", slots=True)
    prompt_cache_enabled = source.get("STATEFRAME_PROMPT_CACHE", "off").strip().lower() in {
        "on", "1", "true", "yes",
    }
    raw_slot = source.get("REACT_SLOT_ID") if inherit_run_cache else None
    prompt_cache_slot_selected = (
        "id_slot" in body or body.get("cache_prompt") is True
        or raw_slot is not None or type(route_slot) is int
    )
    if (prompt_cache_enabled or run_unpinned) and prompt_cache_slot_selected:
        require_feature(capabilities, "STATEFRAME_PROMPT_CACHE", slots=not run_unpinned)
        if run_unpinned:
            if "id_slot" in body or body.get("cache_prompt") is not True:
                raise ProviderCapabilityError(
                    "STATEFRAME_PROMPT_CACHE", "cache_prompt=true without id_slot")
        else:
            if raw_slot is None:
                prompt_cache_slot = route_slot if type(route_slot) is int else body.get("id_slot")
            else:
                try:
                    prompt_cache_slot = int(raw_slot)
                except (TypeError, ValueError) as error:
                    raise ProviderBoundaryContractError(
                        "invalid_id_slot", "REACT_SLOT_ID must be an explicitly selected nonnegative integer",
                    ) from error
            if type(prompt_cache_slot) is not int or prompt_cache_slot < 0:
                raise ProviderCapabilityError(
                    "STATEFRAME_PROMPT_CACHE",
                    "an explicitly selected slot (slot 0 is never inferred)",
                )
            require_feature(
                capabilities, "STATEFRAME_PROMPT_CACHE", slots=True,
                slot_id=prompt_cache_slot,
            )
            if (type(body.get("id_slot")) is not int or body.get("id_slot") != prompt_cache_slot
                    or body.get("cache_prompt") is not True):
                raise ProviderCapabilityError(
                    "STATEFRAME_PROMPT_CACHE",
                    "selected id_slot and cache_prompt=true request fields",
                )
    if type(route_slot) is int and not run_unpinned:
        require_feature(capabilities, "routed static slot", slots=True, slot_id=route_slot)
    if source.get("STATEFRAME_THINK_PREFILL", "off").strip().lower() == "self_plan":
        require_feature(
            capabilities, "THINK_PREFILL=self_plan", slots=not run_unpinned, continuation=True,
        )
    purpose = str(call_purpose or "").casefold()
    response_format = body.get("response_format")
    schema_format = response_format.get("json_schema") if isinstance(response_format, Mapping) else None
    schema_name = schema_format.get("name") if isinstance(schema_format, Mapping) else None
    public_review = (
        "public_review" in purpose or "public review" in purpose
        or schema_name == "public_probe"
    )
    if public_review:
        # The public review calls this body builder with cache_prompt=False;
        # the schema name keeps the refusal visible if route adaptation removed it.
        require_feature(capabilities, "public-review cache_prompt")
    history_summary_cache = (
        purpose in {"summary", "compaction", "history_compaction", "frame_compaction"}
        and source.get("LONG_HORIZON_PROTOCOL", "off").strip().lower()
        in {"on", "1", "true", "yes"}
        and body.get("cache_prompt") is True
    )
    if history_summary_cache:
        # A routed endpoint can strip a default slot before this boundary. The
        # summary purpose still identifies selected cache use after routing.
        require_feature(capabilities, "history-compaction cache/slot", slots=not run_unpinned)
        selected_slot = body.get("id_slot")
        if type(selected_slot) is not int:
            selected_slot = route_slot
        if not run_unpinned and (type(selected_slot) is not int or selected_slot < 0):
            raise ProviderCapabilityError(
                "history-compaction cache/slot",
                "an explicitly selected /slots id when cache_prompt=true",
            )
        if not run_unpinned:
            require_feature(
                capabilities, "history-compaction cache/slot",
                slots=True, slot_id=selected_slot,
            )
    continue_final_message = body.get("continue_final_message")
    continuation_requested = (
        continue_final_message not in (None, False, "")
        or body.get("add_generation_prompt") is True
    )
    if continuation_requested:
        require_feature(capabilities, "true prefill continuation", continuation=True)
    slot_id = body.get("id_slot")
    if "id_slot" in body:
        if type(slot_id) is not int or slot_id < 0:
            raise ProviderBoundaryContractError(
                "invalid_id_slot",
                "id_slot must be explicitly selected as a nonnegative integer",
            )
        require_feature(capabilities, "id_slot", slots=True, slot_id=slot_id)
    if body.get("cache_prompt") is True and not (public_review or history_summary_cache):
        require_feature(
            capabilities,
            "cache_prompt",
            slots=slot_id is not None,
            slot_id=slot_id if type(slot_id) is int else None,
        )


def enforce_selected_endpoint_body(
    body: Mapping[str, object],
    endpoint: str,
    key: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Enforce the dialect for legacy direct sends that have no RequestCapture."""
    capabilities = capabilities_for(endpoint, key, environ=environ)
    require_selected_request_features(capabilities, body, environ=environ)
    if capabilities.dialect == OPENAI_STRICT:
        try:
            from .kernel_launch_identity_cost import (
                assert_openai_chat_body, enforce_provider_body, reasoning_profile,
            )
        except ImportError:
            from kernel_launch_identity_cost import (
                assert_openai_chat_body, enforce_provider_body, reasoning_profile,
            )

        selected = enforce_provider_body(
            body, profile=reasoning_profile(environ=environ), dialect=OPENAI_STRICT,
            environ=environ,
        )
        assert_openai_chat_body(selected)
        return selected
    return dict(body)


def _effort_summary(effort: str | None) -> str:
    if effort is None:
        return "reasoning_effort omitted"
    if effort in OPENAI_REASONING_EFFORTS:
        return f"reasoning_effort={effort}"
    return "reasoning_effort invalid"


def reasoning_controls_summary(
    dialect: str,
    *,
    reasoning_off: bool = False,
    environ: Mapping[str, str] | None = None,
) -> str:
    if dialect == LLAMA_CPP:
        return "llama.cpp reasoning controls unchanged"
    main_effort = normalized_reasoning_effort(environ)
    main = f"main {_effort_summary(main_effort)}"
    if reasoning_off and main_effort != "none":
        main += " (global reasoning-off refused: require REACT_REASONING_EFFORT=none)"
    elif main_effort is not None and main_effort not in OPENAI_REASONING_EFFORTS:
        main += " (unsupported REACT_REASONING_EFFORT)"
    try:
        side_effort = side_call_reasoning_effort(environ)
    except ProviderBoundaryContractError:
        return f"{main}; side-call reasoning_effort invalid (unsupported {SIDE_CALL_REASONING_EFFORT_ENV})"
    side = f"side-call {_effort_summary(side_effort)}"
    if side_effort == "none":
        return f"{main}; {side} (operator-confirmed)"
    return f"{main}; {side} (refused: require operator-confirmed {SIDE_CALL_REASONING_EFFORT_ENV}=none support)"
