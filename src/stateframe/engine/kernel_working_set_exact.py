"""Byte authority and candidate-local tokenizer effects for live recovery."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kernel_request_diet import RequestTokenMeter
    from kernel_working_set_prepare import Measurement


BYTE_WALL_DEGRADE_ENV = "STATEFRAME_BYTE_WALL_DEGRADE"


@dataclass(frozen=True)
class ByteCeilings:
    calibrated: int
    transport: int | None
    provider_retry: int | None
    caller: int | None

    def __post_init__(self) -> None:
        if type(self.calibrated) is not int or self.calibrated < 0:
            raise ValueError("invalid calibrated byte ceiling")
        if any(type(value) is not int or value < 0 for value in self._explicit()):
            raise ValueError("invalid explicit byte ceiling")

    def _explicit(self) -> tuple[int, ...]:
        return tuple(value for value in (self.transport, self.provider_retry, self.caller)
                     if value is not None)

    @property
    def release_cap(self) -> int:
        return min((self.calibrated, *self._explicit()))

    def binding_sources(self, cap: int) -> tuple[str, ...]:
        return tuple(label for label, value in (
            ("calibrated", self.calibrated), ("transport", self.transport),
            ("provider_retry", self.provider_retry), ("caller", self.caller),
        ) if value == cap)

    def exact_cap(self, exact_envelope: int) -> int:
        return min((exact_envelope, *self._explicit()))


def recovery_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    setting = env.get("STATEFRAME_A9_BYTE_WALL_RECOVERY", "off")
    if setting not in {"off", "on"}:
        raise ValueError("STATEFRAME_A9_BYTE_WALL_RECOVERY must be off or on")
    return setting == "on" and env.get("STATEFRAME_WORKING_SET_ALLOCATOR", "off") == "on"


def byte_wall_degrade_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether the opt-in exact-page fallback is active."""
    env = os.environ if environ is None else environ
    setting = env.get(BYTE_WALL_DEGRADE_ENV, "off")
    if setting not in {"off", "on"}:
        raise ValueError(f"{BYTE_WALL_DEGRADE_ENV} must be off or on")
    return setting == "on" and env.get("STATEFRAME_WORKING_SET_ALLOCATOR", "off") == "on"


def degrade_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Compatibility name for the opt-in byte-wall recovery switch."""
    return byte_wall_degrade_enabled(environ)


def frozen_byte_ceilings(capture: object) -> ByteCeilings | None:
    value = getattr(capture, "_working_set_byte_ceilings", None)
    if isinstance(value, ByteCeilings):
        return value
    allocation = (getattr(capture, "frame_request_allocation", None)
                  or getattr(capture, "_replacement_allocation", None))
    capacity = getattr(allocation, "capacity", None)
    if isinstance(capacity, Mapping):
        row = capacity.get("working_set_byte_ceilings")
        if isinstance(row, Mapping):
            return ByteCeilings(row["calibrated"], row["transport"],
                                row["provider_retry"], row["caller"])
    return None


def collect_byte_ceilings(capture: object, *, calibrated: int) -> ByteCeilings:
    from kernel_capacity_retry import RetryLimits

    # A refit may inherit an allocation, but its effective byte ceiling is not
    # provenance. Only the original inputs and this request's retry may bind.
    previous = frozen_byte_ceilings(capture)
    retry = getattr(capture, "_capacity_retry_limits", None)
    transport = getattr(capture, "_transport_byte_ceiling",
                        previous.transport if isinstance(previous, ByteCeilings) else None)
    caller = getattr(capture, "_caller_byte_ceiling",
                     previous.caller if isinstance(previous, ByteCeilings) else None)
    return ByteCeilings(calibrated, transport,
                        retry.max_request_bytes if isinstance(retry, RetryLimits) else None,
                        caller)


class MeasurementTrial:
    """Keep the active meter and stage only count authority and its cache effects."""

    def __init__(self, meter: RequestTokenMeter) -> None:
        from kernel_working_set_live import live_measure

        self._meter = meter
        self._original_pair = getattr(meter, "_evictfix_token_pair", None)
        self.stable_identity = False
        self._measure = live_measure(meter)
        self._exact_measure = live_measure(meter, stable_exact=True)
        self._observed = {}
        self._writes = {}
        self._selected = None
        self._last_wire = None
        self._closed = False
        self._commit_requested = False
        self._committed = False

    def measure(self, wire: bytes) -> Measurement:
        from stateframe.startup_cache_writes import collect_deferred_writes

        with collect_deferred_writes("exact-token-count") as writes:
            measured = (self._exact_measure if self.stable_identity else self._measure)(wire)
        self._last_wire = wire
        if measured.method == "tokenize":
            namespace, key, count = self._meter.candidate_count()
            self._observed[wire] = (measured, namespace, key, count)
            if writes:
                self._writes[wire, measured.tokenizer_identity] = tuple(writes)
        elif measured.method == "calibrated_bytes":
            self._observed[wire] = (measured, self._meter._namespace, None, None)
        else:
            self._observed.pop(wire, None)
        return measured

    def select(self, wire: bytes) -> None:
        """Keep only a count and deferred writes belonging to the chosen wire."""
        from kernel_frame_allocation_capture import _remember_exact_pair

        observed = self._observed.get(wire)
        self._selected = (wire, observed)
        if not self._closed:
            if self._original_pair is None:
                self._meter.__dict__.pop("_evictfix_token_pair", None)
            else:
                self._meter._evictfix_token_pair = self._original_pair
            if observed is not None and observed[0].method == "tokenize":
                _remember_exact_pair(json.loads(wire), self._meter, observed[0].prompt_tokens)

    def _apply_count(self):
        from kernel_frame_allocation_capture import _remember_exact_pair

        if self._selected is None or self._selected[1] is None:
            return None
        wire, (measured, namespace, key, count) = self._selected
        body = json.loads(wire)
        if namespace != measured.tokenizer_identity or namespace != self._meter.tokenizer_identity(body):
            return None
        self._meter.publish_candidate_count(body, namespace, key, count)
        if measured.method == "tokenize":
            _remember_exact_pair(body, self._meter, measured.prompt_tokens)
            return wire, measured.tokenizer_identity
        return None

    @contextmanager
    def validation_scope(self):
        from stateframe.startup_cache_writes import collect_deferred_writes

        with self._meter.stage_candidate_counts(), collect_deferred_writes("exact-token-count"):
            self._apply_count()
            yield

    def commit(self) -> None:
        from stateframe.startup_cache_writes import defer

        if self._committed:
            return
        if not self._closed:
            self._commit_requested = True
            return
        self._committed = True
        for cache, write in self._writes.get(self._apply_count(), ()):
            defer(cache, write)

    def close(self, *, successful: bool) -> None:
        self._closed = True
        if successful and self._selected is None and self._last_wire is not None:
            self.select(self._last_wire)
        if not successful:
            self._selected = None
        if self._selected is not None and self._selected[1] is not None:
            wire, (measured, _, _, _) = self._selected
            key = (wire, measured.tokenizer_identity)
            self._writes = {key: self._writes[key]} if key in self._writes else {}
        else:
            self._writes.clear()
        self._observed.clear()
        self._last_wire = None
        if successful and self._commit_requested:
            self.commit()


@contextmanager
def trial_measurement(meter: RequestTokenMeter) -> Iterator[MeasurementTrial]:
    trial = MeasurementTrial(meter)
    successful = False
    try:
        with meter.stage_candidate_counts():
            yield trial
        successful = True
    finally:
        trial.close(successful=successful)
