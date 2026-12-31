"""Host check validator: retire host-written checks that contradict the documents.

The host writes its own acceptance checks (blind witnesses) with a side call. A
wrong host check used to be treated as evidence about the product: it was shown
to the solver, steered its edits and deferred finishing. This module asks one
bounded side call, at authoring time and before the check is ever written,
executed, shown or counted, whether the check contradicts the documents.

At authoring time the inputs are only the spec text the author received (task
message plus the referenced documents) and the check's own code. With
``STATEFRAME_CHECK_VALIDATOR_TIMING=first_failure`` (kernel_red_review) a check is
reviewed when it first fails instead, and the call also gets that failure and the
product source from before the task. Never the solver's current code or words, the
journal or anything hidden.

INVARIANT. The validator can only remove a host-written check. It never marks
anything passed, never accepts or refuses a finish, never ends a run, never
lowers or clears a red of any other check, and never reads or touches the
user's own tests or checks the solver wrote. Its only power is the return value
of ``CheckValidator.review``: ``retire=True`` tells the witness author not to
write that one host check. Every uncertain path (cannot tell, an unparseable or
cut verdict, quotes that are not anchored in the inputs, a provider error, an
exhausted budget, reasoning switched off) keeps the check live, exactly as it
would be without this module. Tests in tests/test_check_validator*.py pin this.

A ``contradicts`` verdict retires a check only when the quoted document
sentence is contiguous in the spec text and the quoted check line matches one
whole line of the check code. Both must preserve all internal characters.

Structural faults (a check that does not parse, or fails at import, collection
or setup before reaching an assertion of its own) are classified by the
existing witness rail and never gate or defer; with this switch on they are
also journaled here as host faults (``record_structural_fault``).

Dispute extension point (not built): a solver must never be able to clear a
check by its own claim. A future adjudicator could add an untrusted DISPUTE
block to ``build_prompt`` and accept it only as a second reading of the CHECK,
anchored the same way. Measured: a dispute that cites no document sentence
sways the verdict about half the time, so it can never replace authoring-time
validation. Any such path must keep the invariant above.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field

try:
    import kernel_check_facts as _facts
except ImportError:  # package imports outside the engine's normal sys.path wiring
    from . import kernel_check_facts as _facts

_LOGGER = logging.getLogger(__name__)
SWITCH = "STATEFRAME_CHECK_VALIDATOR"
MAX_TOKENS_ENV = "STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS"
MAX_CALLS_ENV = "STATEFRAME_CHECK_VALIDATOR_MAX_CALLS"
TIMING_ENV = "STATEFRAME_CHECK_VALIDATOR_TIMING"
TIMINGS = ("authoring", "first_failure")
DEFAULT_MAX_TOKENS = 8000
DEFAULT_MAX_CALLS = 40
TOOL_NAME = "check_consistency_verdict"
STATE_KEY = "check_validator"
MAX_SPEC_BYTES = 64 * 1024
MAX_CHECK_BYTES = 16 * 1024
MIN_ANCHOR_CHARS = 8
MAX_QUOTE_SCAN_CHARS = 1000
_JOURNAL_QUOTE_CHARS = 300
_JOURNAL_REASON_CHARS = 400
VERDICTS = ("consistent", "contradicts", "cannot_tell")

# Journal kinds (classified for resume in kernel_continuation_restart).
VERDICT_EVENT = "check_validator_verdict"
RETIRED_EVENT = "host_check_retired"
REPLACED_EVENT = "host_check_replaced"
UNAVAILABLE_EVENT = "host_check_unavailable"
FAULT_EVENT = "host_check_fault"

_INSTRUCTIONS = (
    "You review one acceptance test that the host wrote for a software task. Decide only whether the test "
    "contradicts the project documents below. Do not judge whether the product is finished or correct, and "
    "do not guess how the product is implemented.\n"
    "Answer contradicts only when a specific sentence of the documents and a specific line of the test cannot "
    "both be right, for example a different name, value, order, error type, weekday or boundary than the "
    "documents state. Copy that document sentence and that test line exactly as they appear. Answer consistent "
    "when the test agrees with the documents, checks something they do not address, or follows a reading of "
    "them that a careful engineer could defend. Answer cannot_tell when you are unsure.\n"
    "If your answer depends on a fact you would have to compute, list it in facts_needed and the host will "
    "compute it and ask you once more. Fact kinds: weekday (date), date_add_days (date, days), days_between "
    "(start, end), arithmetic (expression). Write dates as YYYY-MM-DD."
)
_ORIGINAL_HEADER = "=== Original source before the task (existing behaviour, not the submitted solution) ==="
_FAILURE_NOTE = (
    "\n\nMEASURED RESULT:\nThe host ran this test against one candidate implementation and it failed: {observation}\n"
    "The candidate may be right or wrong, so the failure alone proves nothing. Before you answer, work out the exact "
    "value a correct implementation would produce for this setup, step by step, and compare it with the asserted value."
)
_FACTS_HEADER = "HOST-COMPUTED FACTS (exact; use them and do not ask for more):"


def _flag(name: str) -> bool:
    return os.environ.get(name, "off").strip().lower() in {"on", "1", "true"}


def enabled() -> bool:
    """The hosted profile enables this explicitly. An unset switch stays inert."""
    return _flag(SWITCH)


def timing() -> str:
    """When checks are reviewed: before they are written (default) or at their first failure."""
    raw = os.environ.get(TIMING_ENV, TIMINGS[0]).strip().lower()
    return raw if raw in TIMINGS else TIMINGS[0]


def _bounded_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    if not raw.isascii() or not raw.isdigit() or not low <= int(raw) <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}, got {raw!r}")
    return int(raw)


@dataclass(frozen=True)
class Settings:
    max_tokens: int
    max_calls: int
    effort: str | None


def settings() -> Settings:
    """Read the profile values; raises ValueError for a malformed value."""
    try:
        from kernel_launch_identity_cost import (
            check_validator_reasoning_effort,
            reasoning_profile,
        )
    except ImportError:  # package imports outside the engine's normal sys.path wiring
        from .kernel_launch_identity_cost import (
            check_validator_reasoning_effort,
            reasoning_profile,
        )
    try:
        effort = check_validator_reasoning_effort()
    except Exception as error:  # ProviderBoundaryContractError carries the variable name
        raise ValueError(str(error)) from error
    if effort is not None and reasoning_profile().off:
        effort = None
    return Settings(
        max_tokens=_bounded_int(MAX_TOKENS_ENV, DEFAULT_MAX_TOKENS, 256, 65_536),
        max_calls=_bounded_int(MAX_CALLS_ENV, DEFAULT_MAX_CALLS, 0, 10_000),
        effort=effort,
    )


# ---------------------------------------------------------------------------
# Request


def verdict_tool() -> dict[str, object]:
    fact = {
        "type": "object",
        "properties": {
            "kind": {"type": "string"},
            "date": {"type": "string"},
            "days": {"type": "integer"},
            "start": {"type": "string"},
            "end": {"type": "string"},
            "expression": {"type": "string"},
        },
        "required": ["kind"],
        "additionalProperties": False,
    }
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Report whether the test contradicts the documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                    "document_sentence": {"type": "string",
                                          "description": "For contradicts: the document sentence, copied exactly."},
                    "check_line": {"type": "string",
                                   "description": "For contradicts: the conflicting test line, copied exactly."},
                    "reason": {"type": "string"},
                    "facts_needed": {"type": "array", "items": fact, "maxItems": _facts.MAX_FACTS},
                },
                "required": ["verdict", "reason"],
                "additionalProperties": False,
            },
        },
    }


@dataclass(frozen=True)
class Failure:
    """What a review at the first failure adds: the result and the source from before the task."""

    observation: str
    original_source: str = ""

    def documents(self, spec_text: str) -> str:
        return f"{spec_text}\n\n{_ORIGINAL_HEADER}\n{self.original_source}" if self.original_source else spec_text


def build_prompt(spec_text: str, check_code: str, facts: Sequence[str] = ()) -> str:
    prompt = f"{_INSTRUCTIONS}\n\nDOCUMENTS:\n{spec_text}\n\nTEST:\n{check_code}"
    if facts:
        prompt += f"\n\n{_FACTS_HEADER}\n" + "\n".join(f"- {line}" for line in facts)
    return prompt


def build_body(prompt: str, *, model: str, max_tokens: int, effort: str) -> dict[str, object]:
    """The exact side-call body: one forced verdict tool, temperature 0, reasoning at ``effort``."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0,
        "tools": [verdict_tool()],
        "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": effort,
    }


def build_contract(prompt: str, effort: str) -> object:
    try:
        from kernel_v46_mechanism_wiring import Decide2SideCallContract
    except ImportError:  # package imports outside the engine's normal sys.path wiring
        from .kernel_v46_mechanism_wiring import Decide2SideCallContract
    decision_id = "check-validator-" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:24]
    return Decide2SideCallContract(decision_id, tool_name=TOOL_NAME, reasoning_effort=effort)


# ---------------------------------------------------------------------------
# Answer parsing


@dataclass(frozen=True)
class Answer:
    """One parsed side-call answer. ``fault`` is set when no verdict can be trusted."""

    verdict: str | None = None
    document_sentence: str = ""
    check_line: str = ""
    reason: str = ""
    facts_needed: tuple[Mapping[str, object], ...] = ()
    fault: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def _single_choice(response: Mapping) -> Mapping | None:
    if response.get("error") is not None:
        return None
    if "choices" not in response:
        return response
    choices = response["choices"]
    if ("message" in response or "finish_reason" in response or not isinstance(choices, list)
            or len(choices) != 1 or not isinstance(choices[0], Mapping)):
        return None
    choice = choices[0]
    if choice.get("error") is not None or "usage" in choice:
        return None
    return choice


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field in verdict")
    return fields


def parse_answer(response: object, max_tokens: int) -> Answer:
    """Parse one forced verdict call; any doubt is a fault (and keeps the check live)."""
    if not isinstance(response, Mapping) or not isinstance(response.get("usage", {}), Mapping):
        return Answer(fault="unparseable")
    # Account valid envelope counters even when the choice itself is ambiguous.
    # Direct choice callers can omit usage. Full responses need their own
    # completion count, never a choice-local value that can mask a cutoff.
    usage = response.get("usage", {})
    meter = {}
    for key in ("prompt_tokens", "completion_tokens"):
        count = usage.get(key)
        meter[key] = count if type(count) is int and count >= 0 else None
    choice = _single_choice(response)
    finish = choice.get("finish_reason") if choice is not None else None
    message = choice.get("message") if choice is not None else None
    completion = meter["completion_tokens"]
    # A provider may close a cut tool call itself: a completion that used the
    # whole budget is cut whatever finish reason was reported.
    if finish == "length" or (completion is not None and completion >= max_tokens):
        return Answer(fault="truncated", **meter)
    if (any(key in usage and count is None for key, count in meter.items())
            or ("choices" in response and completion is None) or completion == 0
            or finish not in ("tool_calls", "stop") or not isinstance(message, Mapping) or message.get("refusal")
            or message.get("role", "assistant") != "assistant" or message.get("function_call") is not None):
        return Answer(fault="unparseable", **meter)
    calls = message.get("tool_calls")
    if (not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], Mapping)
            or calls[0].get("type") != "function"):
        return Answer(fault="unparseable", **meter)
    function = calls[0].get("function")
    if not isinstance(function, Mapping) or function.get("name") != TOOL_NAME:
        return Answer(fault="unparseable", **meter)
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            return Answer(fault="unparseable", **meter)
    if not isinstance(arguments, Mapping) or set(arguments) - {
        "verdict", "reason", "document_sentence", "check_line", "facts_needed"
    }:
        return Answer(fault="unparseable", **meter)
    verdict = arguments.get("verdict")
    if verdict not in VERDICTS:
        return Answer(fault="unparseable", **meter)
    texts = {}
    for name in ("document_sentence", "check_line", "reason"):
        value = arguments.get(name, "")
        if not isinstance(value, str):
            return Answer(fault="unparseable", **meter)
        texts[name] = value
    facts = arguments.get("facts_needed", [])
    if (not texts["reason"].strip() or not isinstance(facts, list) or len(facts) > _facts.MAX_FACTS
            or any(not _valid_fact(item) for item in facts)):
        return Answer(fault="unparseable", **meter)
    return Answer(verdict=verdict, facts_needed=tuple(facts), **texts, **meter)


def _valid_fact(item: object) -> bool:
    if not isinstance(item, Mapping) or not isinstance(item.get("kind"), str):
        return False
    keys = {
        "weekday": {"date"}, "date_add_days": {"date", "days"},
        "days_between": {"start", "end"}, "arithmetic": {"expression"},
    }.get(item["kind"])
    return (keys is not None and set(item) == keys | {"kind"}
            and all(type(item[name]) is (int if name == "days" else str) for name in keys))


# ---------------------------------------------------------------------------
# Anchored quotes

def anchored(quote: object, source: str) -> bool:
    """Require one verbatim excerpt without splicing or clipping numeric values."""
    if not isinstance(quote, str) or not isinstance(source, str) or len(quote) > MAX_QUOTE_SCAN_CHARS:
        return False
    quote = quote.strip()
    if len(quote) < MIN_ANCHOR_CHARS:
        return False
    return re.search(r"(?<!\w)" + re.escape(quote) + r"(?!\w|[.,]\d)", source) is not None


def _proof(sentence: object, line: object, spec: str, code: str) -> bool:
    """Match a whole physical line. Formatting inside literals and operators matters."""
    if not isinstance(line, str) or len(line) > MAX_QUOTE_SCAN_CHARS or not anchored(sentence, spec):
        return False
    line = line.strip()
    return (len(line) >= MIN_ANCHOR_CHARS and not line.startswith("#")
            and any(line == actual.strip() for actual in code.split("\n")))


# ---------------------------------------------------------------------------
# Review


@dataclass(frozen=True)
class Review:
    """Outcome for one check. Only ``retire`` has an effect, and it can only remove the check."""

    retire: bool
    outcome: str
    document_sentence: str = ""
    check_line: str = ""
    reason: str = ""


LIVE = "live"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


@dataclass
class CheckValidator:
    """Validate host-written checks for one run; bookkeeping lives in checkpointed ``state``.

    ``send(body, contract)`` performs one side call through the host's provider
    abstraction and returns its choice mapping. ``emit(kind, **fields)`` writes
    a journal record.
    """

    spec_text: str
    send: Callable[[Mapping[str, object], object], object]
    emit: Callable[..., object]
    state: MutableMapping[str, object]
    model: str
    config: Settings
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        book = self.state.get(STATE_KEY)
        if not isinstance(book, MutableMapping):
            book = {}
            self.state[STATE_KEY] = book
        book.setdefault("calls", 0)
        book.setdefault("prompt_tokens", 0)
        book.setdefault("completion_tokens", 0)
        book.setdefault("cache", {})
        book.setdefault("retired", [])
        self._book = book
        self._spec_sha = _sha256(self.spec_text)
        # A checkpoint may contain reviews of the same code against different
        # documents. Disclosure needs the exact digest used in the cache key.
        if _flag("STATEFRAME_FOCUSED_RED"):
            book["spec_sha256"] = self._spec_sha

    # -- bookkeeping ------------------------------------------------------------------------

    @property
    def calls_used(self) -> int:
        calls = self._book["calls"]
        return calls if type(calls) is int and calls >= 0 else self.config.max_calls

    def _journal(self, kind: str, **fields: object) -> None:
        try:
            self.emit(kind, **fields)
        except Exception as error:  # noqa: BLE001 - an audit record must never change the check's fate
            _LOGGER.debug("check validator journal write failed", extra={"error_type": type(error).__name__})

    def _cost_fields(self) -> dict[str, object]:
        return {
            "calls_used": self.calls_used, "calls_max": self.config.max_calls,
            "prompt_tokens_total": int(self._book["prompt_tokens"]),
            "completion_tokens_total": int(self._book["completion_tokens"]),
        }

    def _ask(self, prompt: str, *, reserved_calls: int = 0) -> tuple[Answer | None, str, dict[str, object]]:
        """One bounded side call. Returns (answer, outcome, meter); answer None means no verdict."""
        meter: dict[str, object] = {"prompt_bytes": len(prompt.encode("utf-8")),
                                    "max_tokens": self.config.max_tokens}
        with self._lock:
            if self.calls_used >= self.config.max_calls - reserved_calls:
                return None, "skipped_budget", meter
            # Counted before sending, so an interrupted call is never repeated beyond the budget.
            self._book["calls"] = self.calls_used + 1
        effort = self.config.effort
        assert effort is not None
        body = build_body(prompt, model=self.model, max_tokens=self.config.max_tokens, effort=effort)
        try:
            contract = build_contract(prompt, effort)
            response = self.send(body, contract)
        except Exception as error:  # noqa: BLE001 - provider failure keeps the check live
            meter["error_type"] = type(error).__name__
            return None, "provider_error", meter
        response, limit = contract.response_and_limit(response, self.config.max_tokens)
        meter["max_tokens"] = limit
        answer = parse_answer(response, limit)
        meter["prompt_tokens"] = answer.prompt_tokens
        meter["completion_tokens"] = answer.completion_tokens
        with self._lock:
            self._book["prompt_tokens"] = int(self._book["prompt_tokens"]) + int(
                answer.prompt_tokens if answer.prompt_tokens is not None else (meter["prompt_bytes"] + 3) // 4)
            self._book["completion_tokens"] = int(self._book["completion_tokens"]) + int(
                answer.completion_tokens or 0)
        if answer.fault is not None:
            return None, answer.fault, meter
        return answer, answer.verdict or "unparseable", meter

    # -- public -----------------------------------------------------------------------------

    def review(
        self, obligation_id: str, check_code: str, *, attempt: str = "original", reserved_calls: int = 0,
        failure: Failure | None = None,
    ) -> Review:
        """Decide whether one host-written check is retired. Default and every doubt: live."""
        documents = failure.documents(self.spec_text) if failure is not None else self.spec_text
        if type(reserved_calls) is not int or reserved_calls < 0:
            raise ValueError("reserved_calls must be a non-negative integer")
        check_sha = _sha256(check_code)
        base = {"id": obligation_id, "attempt": attempt, "spec_sha256": self._spec_sha,
                "check_sha256": check_sha}
        key = f"{self._spec_sha}:{check_sha}"
        if self.config.effort is None:
            self._journal(VERDICT_EVENT, **base, outcome="skipped_reasoning_off", cached=False,
                          **self._cost_fields())
            return Review(retire=False, outcome="skipped_reasoning_off")
        if (len(self.spec_text.encode("utf-8")) > MAX_SPEC_BYTES
                or len(check_code.encode("utf-8")) > MAX_CHECK_BYTES):
            self._journal(VERDICT_EVENT, **base, outcome="skipped_input_over_budget", cached=False,
                          **self._cost_fields())
            return Review(retire=False, outcome="skipped_input_over_budget")

        cache = self._book["cache"]
        cached = cache.get(key) if isinstance(cache, Mapping) else None
        if isinstance(cached, Mapping) and isinstance(cached.get("retire"), bool):
            review = Review(retire=False, outcome=LIVE)
            if not cached["retire"]:
                review = Review(retire=False, outcome=str(cached.get("outcome", LIVE)))
            elif (cached.get("outcome") == "retired" and isinstance(cached.get("reason"), str)
                  and cached["reason"].strip()
                  and _proof(cached.get("document_sentence"), cached.get("check_line"), self.spec_text, check_code)):
                review = Review(True, "retired", cached["document_sentence"], cached["check_line"], cached["reason"])
            self._journal(VERDICT_EVENT, **base, outcome=review.outcome, cached=True, **self._cost_fields())
            return review

        review, answered, extra = self._evaluate(check_code, documents, failure, reserved_calls=reserved_calls)
        self._journal(VERDICT_EVENT, **base, cached=False, outcome=review.outcome, **extra, **self._cost_fields())
        if answered and isinstance(cache, MutableMapping):
            # Only final answers are cached. A failed fact follow-up may be retried later.
            cache[key] = {"retire": review.retire, "outcome": review.outcome,
                          "document_sentence": review.document_sentence,
                          "check_line": review.check_line, "reason": review.reason}
        if review.retire:
            record = {"id": obligation_id, "attempt": attempt, "check_sha256": check_sha,
                      "document_sentence": review.document_sentence, "check_line": review.check_line}
            retired = self._book["retired"]
            if isinstance(retired, list):
                retired.append(record)
            self._journal(RETIRED_EVENT, **base, fault="contradicts_documents",
                          document_sentence=review.document_sentence, check_line=review.check_line,
                          reason=_clip(review.reason, _JOURNAL_REASON_CHARS))
        return review

    def _evaluate(self, check_code: str, documents: str, failure: Failure | None, *, reserved_calls: int = 0
                  ) -> tuple[Review, bool, dict[str, object]]:
        note = _FAILURE_NOTE.format(observation=failure.observation) if failure is not None else ""
        prompt = build_prompt(documents, check_code) + note
        answer, outcome, meter = self._ask(prompt, reserved_calls=reserved_calls)
        extra: dict[str, object] = {"calls": [meter]}
        if answer is None:
            return Review(retire=False, outcome=outcome), False, extra
        if answer.facts_needed:
            facts = _facts.compute(answer.facts_needed)
            extra["facts"] = facts
            if not facts or any(_facts.NOT_AVAILABLE in fact for fact in facts):
                return Review(retire=False, outcome="facts_unavailable"), False, extra
            second, second_outcome, second_meter = self._ask(
                build_prompt(documents, check_code, facts) + note, reserved_calls=reserved_calls)
            extra["calls"].append(second_meter)
            if second is None:
                return Review(retire=False, outcome=f"facts_{second_outcome}"), False, extra
            answer = second
        extra.update(verdict=answer.verdict,
                     document_sentence=_clip(answer.document_sentence, _JOURNAL_QUOTE_CHARS),
                     check_line=_clip(answer.check_line, _JOURNAL_QUOTE_CHARS),
                     reason=_clip(answer.reason, _JOURNAL_REASON_CHARS))
        # A second request for facts never receives an answer. Preserve the
        # live check and cache policy, but do not record positive confirmation.
        if answer.verdict == "consistent" and answer.facts_needed:
            return Review(retire=False, outcome="facts_unresolved"), True, extra
        if answer.verdict != "contradicts":
            return Review(retire=False, outcome=str(answer.verdict)), True, extra
        if answer.facts_needed:
            return Review(retire=False, outcome="facts_unresolved"), False, extra
        # The earlier source is context only: it may hold the very bug the task asks to fix.
        if not _proof(answer.document_sentence, answer.check_line, self.spec_text, check_code):
            return Review(retire=False, outcome="unanchored"), True, extra
        return Review(retire=True, outcome="retired", document_sentence=answer.document_sentence,
                      check_line=answer.check_line, reason=answer.reason), True, extra

    def replacement_note(self, review: Review) -> str:
        """The only feedback the author gets for its one replacement: the two anchored quotes."""
        return (
            "\n\nA PREVIOUS TEST FOR THIS OBLIGATION CONTRADICTED THE DOCUMENTS AND WAS DISCARDED.\n"
            f"Document sentence: {review.document_sentence}\n"
            f"Conflicting test line: {review.check_line}\n"
            "Write a new test that agrees with the documents."
        )

    def replaced(self, obligation_id: str, check_code: str) -> None:
        self._journal(REPLACED_EVENT, id=obligation_id, spec_sha256=self._spec_sha,
                      check_sha256=_sha256(check_code))

    def unavailable(self, obligation_id: str, reason: str) -> None:
        """The obligation keeps no host check; it never blocks or defers finishing."""
        self._journal(UNAVAILABLE_EVENT, id=obligation_id, reason=reason, **self._cost_fields())


def record_structural_fault(emit: Callable[..., object] | None, obligation_id: str, fault: str,
                            detail: str = "") -> None:
    """Journal a host check that cannot reach an assertion of its own as a host fault.

    Only when the validator switch is on, so journals without it are unchanged.
    The fault changes nothing else: the witness rail already keeps such checks
    off the request, out of the done deferral and out of readiness.
    """
    if not enabled() or not callable(emit):
        return
    try:
        emit(FAULT_EVENT, id=obligation_id, fault=fault, detail=_clip(str(detail), _JOURNAL_REASON_CHARS))
    except Exception as error:  # noqa: BLE001 - audit only
        _LOGGER.debug("host check fault journal write failed", extra={"error_type": type(error).__name__})


def build(spec_text: object, *, send: Callable[[Mapping[str, object], object], object],
          emit: Callable[..., object], state: MutableMapping[str, object], model: str
          ) -> CheckValidator | None:
    """Return a validator for this run, or None when the switch is off or settings are malformed."""
    if not enabled() or not isinstance(spec_text, str) or not spec_text.strip():
        return None
    try:
        config = settings()
    except ValueError as error:
        try:
            emit(UNAVAILABLE_EVENT, id="*", reason="invalid_settings", detail=_clip(str(error), 200))
        except Exception as journal_error:  # noqa: BLE001 - audit only
            _LOGGER.debug("check validator journal write failed", extra={"error_type": type(journal_error).__name__})
        return None
    return CheckValidator(spec_text=spec_text, send=send, emit=emit, state=state, model=model, config=config)


__all__ = [
    "LIVE",
    "TOOL_NAME",
    "CheckValidator",
    "Failure",
    "Review",
    "Settings",
    "anchored",
    "build",
    "build_body",
    "build_prompt",
    "enabled",
    "parse_answer",
    "record_structural_fault",
    "settings",
    "timing",
    "verdict_tool",
]
