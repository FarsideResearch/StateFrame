"""The shell settings a continued run starts under: those of the stopped run, not those of today's shell."""
from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace

from . import best_checkpoint, profiles, runner
from .config.names import canonical_env
from .config.resolver import (
    REASONING_BUDGET_CARRIERS,
    REASONING_BUDGET_SETTINGS,
    ConfigError,
    _parse_budget,
    carrier_scope,
)
from .endpoint import Endpoint, EndpointError

# About this machine or this command and not about the run, so today's values count.
_TODAYS = {
    "STATEFRAME_ENDPOINT", "STATEFRAME_MODEL", "STATEFRAME_ALLOW_REMOTE_ENDPOINT", "STATEFRAME_ENDPOINT_MAX_JSON_BYTES",
    "STATEFRAME_KEEP_CHECKPOINTS", "STATEFRAME_STARTUP_PROBE_SECONDS", "STATEFRAME_KEEP_RUN_ENV", "STATEFRAME_ENV_SEED",
    "STATEFRAME_ENV_SEED_MAX_GB", "STATEFRAME_TURN_MINIMAL_LAUNCH", *runner.CHECKPOINT_ENV}
# What kind of server it is. Another server needs today's values.
_ABOUT_THE_SERVER = ("STATEFRAME_PROVIDER", "STATEFRAME_PROMPT_CACHE_UNPINNED")
_CAPTURE_LIMITS = ("STATEFRAME_FL_CAPTURE_EVERY_K", "STATEFRAME_FL_CAPTURE_MAX_COUNT",
                   "STATEFRAME_FL_CAPTURE_MAX_FILES", "STATEFRAME_FL_CAPTURE_MAX_BYTES")
_SIZES = (*runner.CONTEXT_ENV_NAMES, *runner.HERO_SIZING_ENV)
_SIZE_LIMITS = (runner.FRAME_CEILING_ENV, "STATEFRAME_MAX_CONTEXT")
SIZE_NAMES = frozenset((*_SIZES, *_SIZE_LIMITS))
_BUILT_IN_SIZES = {runner.HERO_OUTPUT_ENV: runner.DEFAULT_HERO_OUTPUT_TOKENS,
                   runner.HERO_EXPECTED_OUTPUT_ENV: runner.DEFAULT_HERO_EXPECTED_OUTPUT_TOKENS,
                   runner.HERO_MIN_OUTPUT_ENV: runner.DEFAULT_HERO_MIN_OUTPUT_TOKENS}
# Kept in spec.json beside the engine environment.
_BESIDE = {best_checkpoint.SWITCH: "best_checkpoint", runner.SCHEDULE_WITNESS_ENV: "schedule_witness"}


@dataclass
class Kept:
    """``values`` are set for the new run; None unsets a name. The other fields hold names to tell the user."""

    values: dict[str, str | None] = field(default_factory=dict)
    refused: list[str] = field(default_factory=list)
    sizes_of_today: list[str] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)

    def lines(self) -> Iterator[str]:
        """What to say. Names only: a value can hold a credential."""
        unused = sorted(name for name, value in self.values.items()
                        if name in os.environ and os.environ[name] != value
                        # These are set to today's sizes; the environment can still hold those of a settings file.
                        and not (self.sizes_of_today and name in SIZE_NAMES))
        if unused:
            yield f"this run keeps the settings it started with; not used from your shell: {', '.join(unused)}"
        if self.sizes_of_today:
            yield ("the server is another one or has other context slots now, so these come from your shell: "
                   + ", ".join(self.sizes_of_today))
        if self.left_out:
            yield ("the server is another one or has other context slots now, so these settings of the stopped run "
                   "are left out: " + ", ".join(sorted(self.left_out)))
        if self.refused:
            yield ("this release does not accept these settings of the stopped run, so they are left out: "
                   + ", ".join(sorted(self.refused)))


def sizes_in_shell() -> dict[str, str]:
    """The size settings of today's shell. Resume reads them before it applies a recorded settings file."""
    return {name: os.environ[name] for name in (*_SIZES, *_SIZE_LIMITS) if os.environ.get(name, "").strip()}


def _profile(spec: Mapping[str, object], configuration: dict | None) -> dict[str, str]:
    try:
        return profiles.recorded_switches(str(spec.get("profile") or profiles.DEFAULT), configuration)
    except (OSError, ValueError):
        return {}  # the run itself reports a profile that is gone


def _chosen(spec: Mapping[str, object], configuration: dict | None, readable: set[str]) -> dict[str, str]:
    """The recorded values that came from the shell, as far as the record tells."""
    recorded = {name: value for name, value in spec["environment"].items() if isinstance(value, str)}
    sources = spec.get("environment_sources") or {}
    chosen = {name: value for name, value in recorded.items() if name not in _TODAYS
              and sources.get(name) in (f"ambient:{name}", *(("runner:extra-env",) if name in readable else ()))}
    marked = spec.get("shell_settings")
    if isinstance(marked, list):
        chosen.update({name: recorded[name] for name in marked if name in recorded})
    else:
        # Before 0.12.67 the record had no mark for these; a value that is no default was chosen.
        defaults = _profile(spec, configuration)
        chosen.update({name: recorded[name] for name in runner.UNMARKED_SHELL_SETTINGS
                       if name in recorded and recorded[name] not in (
                           str(defaults.get(name)), str(_BUILT_IN_SIZES.get(name)))})
    # A provider's limit can have replaced the size the user asked for; the request is recorded beside it.
    asked = (spec.get("provider_context") or {}).get("operator_sizing")
    if isinstance(asked, dict):
        for name in runner.CONTEXT_ENV_NAMES:
            chosen.pop(name, None)
            if isinstance(asked.get(name), str):
                chosen[name] = asked[name]
    for name, key in _BESIDE.items():
        if spec.get(key) in ("on", "off"):
            chosen[name] = str(spec[key])
    return chosen


def _accepted(values: Mapping[str, str | None]) -> bool:
    with carrier_scope(values):
        try:
            runner.resolve_opt_in_switches()
            runner._check_settings({name: value for name, value in values.items() if value is not None})
            runner.resolve_exec_rpc_env()
            runner.resolve_plain_wall_env()
            runner.resolve_parallel_timing_env(parallel_enabled=True)
        except runner.RunError:
            return False
    return True


def _sizes_for_today(chosen: Mapping[str, str], today: Mapping[str, str],
                     defaults: Mapping[str, str]) -> dict[str, str]:
    """Today's sizes, and the recorded ones that are a tighter limit than what today's would lead to."""
    def fits(sizes: Mapping[str, str]) -> tuple[int, int, str, dict[str, str]] | None:
        with carrier_scope({**dict.fromkeys(SIZE_NAMES), **sizes}):
            try:
                return runner.resolve_context(defaults)
            except runner.RunError:
                return None

    # The context stays whatever else is set today: a server or a budget that does not suit it is refused by name.
    sizes = {**{name: chosen[name] for name in (runner.CONTEXT_TOKENS_ENV,) if name in chosen}, **today}
    for name in _SIZES:
        if name not in chosen or name in sizes:
            continue
        derived = fits(sizes)
        if derived is None:
            break  # today's own sizes do not fit together; the start says so
        _, budget, _, others = derived
        limit = budget if name == runner.PROMPT_BUDGET_ENV else others.get(name, 0)
        if int(chosen[name]) < int(limit) and fits({**sizes, name: chosen[name]}) is not None:
            sizes[name] = chosen[name]
    return sizes


def _other_slots(endpoint: Endpoint, spec: Mapping[str, object]) -> bool:
    """Whether the server's slots no longer suit the run. A size that was set must be exactly that of the slot."""
    size = spec["environment"].get(runner.CONTEXT_TOKENS_ENV)
    try:
        slots = replace(endpoint, timeout_s=min(endpoint.timeout_s, 5)).get_slots()
    except (OSError, EndpointError, ValueError):
        return False  # the start checks the server again and says what is wrong
    sizes = [slot["n_ctx"] for slot in slots or [] if isinstance(slot, dict) and type(slot.get("n_ctx")) is int]
    return bool(sizes) and (min(sizes) != int(size) if size else min(sizes) < runner.DEFAULT_CONTEXT_TOKENS)


def moved(spec: Mapping[str, object], endpoint: Endpoint) -> bool:
    from .redaction import redact_url_userinfo

    return redact_url_userinfo(endpoint.chat_url) != spec.get("chat_url")


def kept_settings(spec: Mapping[str, object], endpoint: Endpoint, configuration: dict | None = None,
                  today: Mapping[str, str] | None = None) -> Kept:
    """Judge the record of the stopped run against this release, this server and today's shell.

    A run without a settings file records a shell setting only in its engine environment. The new run must get
    that value and not today's: a smaller context or another switch would change the run without a word.
    ``today`` holds the sizes of the shell when a recorded settings file already replaced them there.
    """
    readable = ((runner.SHELL_SETTINGS | set(runner.UNMARKED_SHELL_SETTINGS) | REASONING_BUDGET_CARRIERS
                 | set(_CAPTURE_LIMITS) | set(_SIZE_LIMITS) | set(_BESIDE)) - _TODAYS)
    chosen = _chosen(spec, configuration, readable)
    elsewhere = moved(spec, endpoint)
    result = Kept(refused=[name for name in chosen if name not in readable])
    left = set(_ABOUT_THE_SERVER) if elsewhere else set()
    result.left_out = sorted(left & chosen.keys())
    today = sizes_in_shell() if today is None else today
    sizes: dict[str, str] | None = None
    if any(name in today for name in runner.CONTEXT_ENV_NAMES) and (elsewhere or _other_slots(endpoint, spec)):
        sizes = _sizes_for_today(chosen, today, _profile(spec, configuration))
        left |= SIZE_NAMES
        result.sizes_of_today = sorted(today)
        result.left_out += [name for name in _SIZES if name in chosen and name not in sizes and name not in today]
    names = {canonical_env(name)[0] for name in readable - left}
    cleared: dict[str, str | None] = {name: None for name in os.environ if canonical_env(name)[0] in names}
    values = {name: value for name, value in chosen.items() if name in readable - left}
    if not _accepted({**cleared, **values}):
        for name in [name for name, value in values.items() if not _accepted({**cleared, name: value})]:
            result.refused.append(name)
            del values[name]
    if sizes is not None:
        cleared.update({**dict.fromkeys(SIZE_NAMES), **sizes})
    result.values = {**cleared, **values}
    return result


def kept_budgets(spec: Mapping[str, object]) -> tuple[dict[str, int], list[str]]:
    """The reasoning budgets the user chose, as flags, and the names of those this release does not accept."""
    flags, refused = {}, []
    for key, budget in (spec.get("reasoning_budgets") or {}).items():
        # The design budget has no effect any more and would only print a warning.
        if budget.get("source") in ("default", "profile") or key == "design_reasoning_budget_tokens":
            continue
        try:
            if key not in REASONING_BUDGET_SETTINGS:
                raise ConfigError(f"unknown budget {key}", key=key)
            flags["--" + key.replace("_", "-")] = _parse_budget(budget.get("value"), "recorded", key)
        except ConfigError:
            refused.append(key)
    return flags, refused


__all__ = ["SIZE_NAMES", "Kept", "kept_budgets", "kept_settings", "moved", "sizes_in_shell"]
