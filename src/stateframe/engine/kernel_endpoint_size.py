"""One run-scoped source of truth for the serving slot and prompt ceiling."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

CONTEXT_ENV = "STATEFRAME_CONTEXT_TOKENS"
PROMPT_ENV = "STATEFRAME_PROMPT_BUDGET"
HERO_OUTPUT_ENV = "STATEFRAME_HERO_OUTPUT_TOKENS"
HERO_EXPECTED_OUTPUT_ENV = "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS"
HERO_MIN_OUTPUT_ENV = "STATEFRAME_HERO_MIN_OUTPUT_TOKENS"
FRAME_CEILING_ENV = "STATEFRAME_CEILING"
DEFAULT_HERO_OUTPUT_TOKENS = 48_000
DEFAULT_HERO_EXPECTED_OUTPUT_TOKENS = 36_000
DEFAULT_HERO_MIN_OUTPUT_TOKENS = 16_000
DEFAULT_CONTEXT_TOKENS = 65_536
DEFAULT_PROMPT_BUDGET = 33_344
DEFAULT_OUTPUT_TOKENS = 24_000
DEFAULT_THINKING_TOKENS = 4_096
DEFAULT_SAFETY_TOKENS = 4_096
HERO_MARGIN_TOKENS = 1_024


@dataclass(frozen=True)
class EndpointSize:
    context_tokens: int
    prompt_budget: int
    output_tokens: int
    thinking_tokens: int
    safety_tokens: int
    configured: bool
    budget_explicit: bool = False
    expected_output_tokens: int | None = None
    minimum_output_tokens: int | None = None
    # The context-derived (or explicit) budget before a frame ceiling lowered it.
    # None when no ceiling lowered the budget. A request's REQUIRED floor may use
    # this room; optional content stays under ``prompt_budget``.
    uncapped_prompt_budget: int | None = None

    def run_config(self) -> dict[str, int | bool]:
        return {"context_tokens": self.context_tokens,
                "prompt_budget": self.prompt_budget,
                "configured": self.configured}

    def startup_line(self) -> str | None:
        if not self.configured:
            return None
        source = ("budget set explicitly" if self.budget_explicit else
                  f"budget derived from {self.expected_output_tokens:,} expected output tokens"
                  if self.expected_output_tokens is not None else
                  f"budget derived from slot at {DEFAULT_PROMPT_BUDGET}/{DEFAULT_CONTEXT_TOKENS}")
        return (f"Context: slot {self.context_tokens} tokens, prompt budget "
                f"{self.prompt_budget} tokens ({source})")


def _positive_integer(name: str, raw: object) -> int:
    try:
        value = int(raw) if isinstance(raw, str) and raw.isdecimal() else 0
    except ValueError:  # Python limits conversion of oversized decimal strings.
        value = 0
    if value < 1:
        supplied = (raw if len(raw) <= 80 else f"{raw[:80]}... ({len(raw)} chars)") \
            if isinstance(raw, str) else f"<{type(raw).__name__}>"
        raise ValueError(f"{name}={supplied} is invalid; minimum 1 token. "
                         "Set it to a positive integer or unset it.")
    return value


def resolve_endpoint_size(environment: Mapping[str, str] | None = None) -> EndpointSize:
    """Resolve once per run; unset preserves the historical request limits."""
    source = os.environ if environment is None else environment
    context_set = CONTEXT_ENV in source
    budget_set = PROMPT_ENV in source
    context = (_positive_integer(CONTEXT_ENV, source[CONTEXT_ENV]) if context_set
               else DEFAULT_CONTEXT_TOKENS)
    output = context * DEFAULT_OUTPUT_TOKENS // DEFAULT_CONTEXT_TOKENS
    thinking = context * DEFAULT_THINKING_TOKENS // DEFAULT_CONTEXT_TOKENS
    safety = context * DEFAULT_SAFETY_TOKENS // DEFAULT_CONTEXT_TOKENS
    hero = HERO_OUTPUT_ENV in source or HERO_EXPECTED_OUTPUT_ENV in source
    expected = None
    minimum_output = None
    legacy_maximum = context - output - thinking - safety
    maximum = legacy_maximum
    if hero:
        output = _positive_integer(
            HERO_OUTPUT_ENV, source.get(HERO_OUTPUT_ENV, str(DEFAULT_HERO_OUTPUT_TOKENS)))
        expected = _positive_integer(HERO_EXPECTED_OUTPUT_ENV, source.get(
            HERO_EXPECTED_OUTPUT_ENV, str(DEFAULT_HERO_EXPECTED_OUTPUT_TOKENS)))
        expected = hero_expected_output_for_context(expected, context)
        minimum_output = _positive_integer(HERO_MIN_OUTPUT_ENV, source.get(
            HERO_MIN_OUTPUT_ENV, str(DEFAULT_HERO_MIN_OUTPUT_TOKENS)))
        thinking, safety = 0, hero_margin_for_context(context)
        maximum = context - expected - safety
    budget = (_positive_integer(PROMPT_ENV, source[PROMPT_ENV]) if budget_set
              else maximum if hero else context * DEFAULT_PROMPT_BUDGET // DEFAULT_CONTEXT_TOKENS)
    # The final frame-only product check and the HERO fitter must agree on one
    # request ceiling. A configured frame ceiling can be tighter than HERO's
    # output-reserve budget; let the working-set fitter cut optional scaffolding
    # to that shared limit before dispatch.
    uncapped = None
    if hero and FRAME_CEILING_ENV in source:
        ceiling = _positive_integer(FRAME_CEILING_ENV, source[FRAME_CEILING_ENV])
        if ceiling < budget:
            uncapped = budget
        budget = min(budget, ceiling)
    # An explicit prompt ceiling can spend the historical prompt allocation.
    # The provider can stop generation at the context boundary.
    if hero and budget_set:
        maximum = max(maximum, legacy_maximum)
    if uncapped is not None:
        uncapped = min(uncapped, maximum)
        if uncapped <= budget:
            uncapped = None
    if context_set or budget_set or hero:
        # The task-dependent protected minimum is measured on the assembled
        # candidate by FrameFit5; its selection ceiling is not that minimum.
        if budget < 1:
            raise ValueError(f"{CONTEXT_ENV}={context} derives a prompt budget below "
                             "the minimum 1 token. Increase it or unset it.")
        if budget > maximum:
            raise ValueError(f"{PROMPT_ENV}={budget} exceeds the maximum {maximum} "
                             f"tokens for {CONTEXT_ENV}={context} after reserving "
                             f"{context - maximum} tokens. Set it to at most "
                             f"{maximum} or unset it.")
    return EndpointSize(context, budget, output, thinking, safety,
                        context_set or budget_set, budget_set, expected, minimum_output,
                        uncapped)


def hero_expected_output_for_context(expected: int, context: int) -> int:
    if context < DEFAULT_CONTEXT_TOKENS:
        return min(expected, context * DEFAULT_OUTPUT_TOKENS // DEFAULT_CONTEXT_TOKENS)
    return expected


def hero_margin_for_context(context: int) -> int:
    if context < DEFAULT_CONTEXT_TOKENS:
        return 2 * (context * DEFAULT_SAFETY_TOKENS // DEFAULT_CONTEXT_TOKENS)
    return HERO_MARGIN_TOKENS


def hero_reduced_prompt_limit(window_tokens: int, minimum_output_tokens: int,
                              margin_tokens: int, frame_ceiling: int | None = None) -> int:
    """Bound HERO's reduced-output prompt allowance by the live frame ceiling."""
    limit = window_tokens - minimum_output_tokens - margin_tokens
    if type(frame_ceiling) is int and frame_ceiling > 0:
        limit = min(limit, frame_ceiling)
    return max(0, limit)


def _legacy_endpoint_size(size: EndpointSize) -> EndpointSize:
    """Keep non-HERO requests on their own capacity envelope."""
    if size.expected_output_tokens is None:
        return size
    values = {CONTEXT_ENV: os.environ[CONTEXT_ENV]} if CONTEXT_ENV in os.environ else {}
    legacy = resolve_endpoint_size(values)
    ceiling = legacy.context_tokens - legacy.output_tokens - legacy.thinking_tokens - legacy.safety_tokens
    if size.budget_explicit and size.prompt_budget <= ceiling:
        return resolve_endpoint_size({**values, PROMPT_ENV: str(size.prompt_budget)})
    return legacy


ENDPOINT_SIZE = resolve_endpoint_size()
LEGACY_ENDPOINT_SIZE = _legacy_endpoint_size(ENDPOINT_SIZE)
