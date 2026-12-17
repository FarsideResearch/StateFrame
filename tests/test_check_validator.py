"""Host check validator: anchored retirement only, live on every doubt, bounded and cached.

The scripted provider plays the verdict model. These tests pin what the HOST does
with an answer: a check is retired only for a parsed ``contradicts`` whose two
quotes are anchored in the inputs; every other path keeps the check live.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest

from stateframe.engine import kernel_check_facts as facts
from stateframe.engine import kernel_check_validator as validator

SPEC = (
    "Build the opening-hours module. The rules are in the README.\n\n"
    "--- Referenced documents (repository files, verbatim) ---\n"
    "=== README.md (180 bytes) ===\n"
    "# Hours\n\nWeekdays are numbered with Monday as weekday 0 and Sunday as weekday 6.\n"
    "The weekly table maps a weekday number to opening and closing hours.\n"
)
WRONG_CHECK = (
    "import datetime\nfrom hours import openings\n\n"
    "def test_O1_behavior():\n"
    "    weekly = {0: (9, 17)}\n"
    "    assert openings(weekly, datetime.date(2024, 10, 27)) == [(9, 17)]\n"
)
RIGHT_CHECK = WRONG_CHECK.replace("2024, 10, 27", "2024, 10, 28")
DOC = "Weekdays are numbered with Monday as weekday 0 and Sunday as weekday 6."
LINE = "assert openings(weekly, datetime.date(2024, 10, 27)) == [(9, 17)]"
SWITCHES = (validator.SWITCH, validator.MAX_TOKENS_ENV, validator.MAX_CALLS_ENV,
            "STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "STATEFRAME_REASONING_PROFILE",
            "STATEFRAME_REASONING_MODE")


@pytest.fixture(autouse=True)
def _validator_on(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(validator.SWITCH, "on")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")


def verdict_choice(verdict: str, *, document_sentence: str = "", check_line: str = "", reason: str = "r",
                   facts_needed: list | None = None, completion: int = 900, finish: str = "tool_calls",
                   prompt_tokens: int | None = 2000) -> dict[str, object]:
    arguments: dict[str, object] = {"verdict": verdict, "document_sentence": document_sentence,
                                    "check_line": check_line, "reason": reason}
    if facts_needed is not None:
        arguments["facts_needed"] = facts_needed
    usage: dict[str, int] = {"completion_tokens": completion}
    if prompt_tokens is not None:
        usage["prompt_tokens"] = prompt_tokens
    return {"finish_reason": finish, "usage": usage, "message": {"content": "", "tool_calls": [{
        "type": "function", "function": {"name": validator.TOOL_NAME, "arguments": json.dumps(arguments)}}]}}


CONTRADICTS = verdict_choice("contradicts", document_sentence=DOC, check_line=LINE)
CONSISTENT = verdict_choice("consistent")


class Provider:
    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, object]] = []
        self.contracts: list[object] = []

    def __call__(self, body, contract):
        self.bodies.append(copy.deepcopy(body))
        self.contracts.append(contract)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply(body) if callable(reply) else reply

    @property
    def prompts(self) -> list[str]:
        return [body["messages"][0]["content"] for body in self.bodies]


class Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))

    def of(self, kind: str) -> list[dict[str, object]]:
        return [fields for name, fields in self.events if name == kind]


def make(provider, *, state=None, spec=SPEC, journal=None):
    journal = journal if journal is not None else Journal()
    state = {} if state is None else state
    built = validator.build(spec, send=provider, emit=journal.emit, state=state, model="m")
    assert built is not None
    return built, journal, state


# --- retirement needs a parsed contradiction with both quotes anchored ------------------------

def test_anchored_contradiction_retires_and_journals_both_quotes():
    provider = Provider(CONTRADICTS)
    check, journal, state = make(provider)

    review = check.review("O1", WRONG_CHECK)

    assert review.retire and review.outcome == "retired"
    retired, = journal.of("host_check_retired")
    assert retired["document_sentence"] == DOC and retired["check_line"] == LINE
    assert retired["fault"] == "contradicts_documents" and retired["id"] == "O1"
    assert state["check_validator"]["retired"][0]["check_line"] == LINE


def test_replacement_and_retirement_record_preserve_literal_spacing():
    doc = "The delimiter is '  ' everywhere."
    line = "assert delimiter() == '   '"
    reply = verdict_choice("contradicts", document_sentence=doc, check_line=line)
    check, journal, _ = make(Provider(reply), spec=doc)
    review = check.review("O1", line)
    assert review.retire
    note = check.replacement_note(review)
    assert doc in note and line in note
    retired, = journal.of("host_check_retired")
    assert retired["document_sentence"] == doc and retired["check_line"] == line


def test_consistent_and_cannot_tell_stay_live():
    for answer in (CONSISTENT, verdict_choice("cannot_tell")):
        check, journal, _ = make(Provider(answer))
        review = check.review("O1", RIGHT_CHECK)
        assert not review.retire
        assert journal.of("host_check_retired") == []


@pytest.mark.parametrize(("document_sentence", "check_line"), [
    pytest.param("Weekdays start on Sunday, which is weekday 0 in this store.", LINE, id="invented-sentence"),
    pytest.param(DOC, "assert openings(weekly, day) == []", id="invented-line"),
    pytest.param("", LINE, id="no-sentence"),
    pytest.param("weekday 0", "weekly", id="too-short"),
    pytest.param(LINE, DOC, id="swapped-quotes"),
])
def test_unanchored_quotes_do_not_retire(document_sentence, check_line):
    answer = verdict_choice("contradicts", document_sentence=document_sentence, check_line=check_line)
    check, journal, _ = make(Provider(answer))

    review = check.review("O1", WRONG_CHECK)

    assert not review.retire and review.outcome == "unanchored"
    assert journal.of("host_check_retired") == []


def test_anchoring_requires_a_contiguous_verbatim_excerpt():
    reflowed = "Weekdays are numbered  with **Monday** as\nweekday 0 ... Sunday as weekday 6."
    curly = "Weekdays are numbered with “Monday” as weekday 0"
    assert validator.anchored("  " + DOC + "\n", SPEC)
    assert not validator.anchored(reflowed, SPEC)
    assert not validator.anchored(curly, SPEC.replace("Monday", '"Monday"'))
    assert not validator.anchored("    assert openings(weekly,   datetime.date(2024, 10, 27))", WRONG_CHECK)
    assert not validator.anchored("Weekdays are numbered with Sunday as weekday 0.", SPEC)
    assert not validator.anchored("Weekdays are numbered with Monday as weekday 0 and Sunday as weekday 7.", SPEC)
    assert not validator.anchored("Sunday as weekday 6 ... Weekdays are numbered with Monday", SPEC)
    assert not validator.anchored("weekday 0 ... weekly table maps a weekday", SPEC.replace(
        "The weekly table", "x" * 400 + " The weekly table"))
    assert not validator.anchored("\u201cWeekdays are numbered with Monday as weekday 0\u2026\u201d", SPEC)
    assert not validator.anchored(None, SPEC)
    assert not validator.anchored("... . ...", SPEC)


@pytest.mark.parametrize(("source", "quote"), [
    ("assert value == 10", "assert value == 1"),
    ("assert value == 2*3", "assert value == 23"),
    ("assert value == 'two  spaces'", "assert value == 'two spaces'"),
    ("assert value == 2", "assert value == ... 3"),
    ("# assert value == 3", "assert value == 3"),
])
def test_check_line_must_match_a_whole_line_without_rewriting_code(source, quote):
    answer = verdict_choice("contradicts", document_sentence=DOC, check_line=quote)
    check, journal, _ = make(Provider(answer))
    assert not check.review("O1", source).retire
    assert not journal.of("host_check_retired")


@pytest.mark.parametrize(("source", "quote"), [
    ("Limit is 10.", "Limit is 1."),
    ("Limit is 1.25.", "Limit is 1."),
    ("Limit is 2*3.", "Limit is 23."),
    ("Value is not 10.", "Value is ... 10."),
    ("a" * 1000, "a" * 1000 + "invented"),
])
def test_document_quote_cannot_change_values_drop_negations_or_run_past_the_scan_limit(source, quote):
    answer = verdict_choice("contradicts", document_sentence=quote, check_line=LINE)
    check, _, _ = make(Provider(answer), spec=source)
    assert not check.review("O1", WRONG_CHECK).retire


# --- every safe default keeps the check live ----------------------------------------------------

@pytest.mark.parametrize(("reply", "outcome"), [
    pytest.param(verdict_choice("contradicts", document_sentence=DOC, check_line=LINE, completion=8000),
                 "truncated", id="cap-reached-reported-tool-calls"),
    pytest.param(verdict_choice("contradicts", document_sentence=DOC, check_line=LINE, finish="length",
                                completion=10), "truncated", id="finish-length"),
    pytest.param({"finish_reason": "tool_calls", "message": {"content": "contradicts"}},
                 "unparseable", id="no-tool-call"),
    pytest.param({"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
        "name": validator.TOOL_NAME, "arguments": '{"verdict": "contradicts", "verdict": "consistent"}'}}]}},
                 "unparseable", id="duplicate-field"),
    pytest.param({"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
        "name": validator.TOOL_NAME, "arguments": '{"verdict": "contra'}}]}}, "unparseable", id="cut-json"),
    pytest.param({"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
        "name": "decide2_answer", "arguments": json.dumps({"verdict": "contradicts"})}}]}},
                 "unparseable", id="wrong-tool"),
    pytest.param(verdict_choice("wrong_answer"), "unparseable", id="unknown-verdict"),
    pytest.param(RuntimeError("provider down"), "provider_error", id="provider-error"),
])
def test_safe_defaults_keep_the_check_live(reply, outcome):
    check, journal, _ = make(Provider(reply))

    review = check.review("O1", WRONG_CHECK)

    assert not review.retire and review.outcome == outcome
    assert journal.of("host_check_retired") == []
    assert journal.of("check_validator_verdict")[-1]["outcome"] == outcome


def _alter_arguments(**changes):
    reply = copy.deepcopy(CONTRADICTS)
    function = reply["message"]["tool_calls"][0]["function"]
    function["arguments"] = json.dumps({**json.loads(function["arguments"]), **changes})
    return reply


def test_duplicate_fields_cannot_select_the_last_verdict_or_fact():
    for repeated in ('"verdict":"cannot_tell",',
                     '"facts_needed":[{"kind":"weekday","date":"2024-10-28","date":"2024-10-27"}],'):
        reply = copy.deepcopy(CONTRADICTS)
        function = reply["message"]["tool_calls"][0]["function"]
        function["arguments"] = "{" + repeated + function["arguments"][1:]
        provider = Provider(reply, CONTRADICTS)
        check, _, _ = make(provider)
        assert not check.review("O1", WRONG_CHECK).retire
        assert len(provider.bodies) == 1


@pytest.mark.parametrize("reply", [
    {**CONTRADICTS, "finish_reason": "content_filter"},
    {**CONTRADICTS, "finish_reason": None},
    {**CONTRADICTS, "usage": {"completion_tokens": "8000"}},
    {**CONTRADICTS, "usage": {"completion_tokens": -1}},
    {**CONTRADICTS, "usage": {"completion_tokens": 0}},
    {**CONTRADICTS, "message": {**CONTRADICTS["message"], "refusal": "Cannot tell"}},
    {"choices": [CONTRADICTS, CONSISTENT]},
    {**CONTRADICTS, "choices": [{**CONTRADICTS, "finish_reason": "length"}]},
    _alter_arguments(reason="  "),
    _alter_arguments(contradicts=False),
    _alter_arguments(facts_needed=[False]),
    _alter_arguments(facts_needed=[{"kind": "weekday", "date": "2024-10-27", "source": "made up"}]),
    _alter_arguments(facts_needed=[{"kind": "weekday", "date": "2024-10-27"}] * (facts.MAX_FACTS + 1)),
])
def test_malformed_contradictions_keep_the_original_live_without_a_follow_up(reply):
    provider = Provider(reply, CONTRADICTS)
    check, journal, _ = make(provider)
    assert not check.review("O1", WRONG_CHECK).retire
    assert len(provider.bodies) == 1
    assert not journal.of("host_check_retired")


def _envelope():
    choice = copy.deepcopy(CONTRADICTS)
    return {"usage": choice.pop("usage"), "choices": [choice]}


def test_full_envelope_requires_metered_completion_and_checks_the_cap():
    reply = _envelope()
    assert make(Provider(reply))[0].review("O1", WRONG_CHECK).retire
    reply["usage"]["completion_tokens"] = validator.DEFAULT_MAX_TOKENS
    review = make(Provider(reply))[0].review("O1", WRONG_CHECK)
    assert not review.retire and review.outcome == "truncated"
    reply["usage"].pop("completion_tokens")
    check, _, state = make(Provider(reply))
    assert not check.review("O1", WRONG_CHECK).retire
    assert state["check_validator"]["prompt_tokens"] == 2000
    reply.pop("usage")
    assert not make(Provider(reply))[0].review("O1", WRONG_CHECK).retire


@pytest.mark.parametrize("nested", [{}, {"completion_tokens": 12, "prompt_tokens": 3}])
def test_choice_usage_cannot_shadow_or_replace_the_real_envelope_meter(nested):
    reply = _envelope()
    reply["choices"][0]["usage"] = nested
    check, _, state = make(Provider(reply))
    assert not check.review("O1", WRONG_CHECK).retire
    assert state["check_validator"]["prompt_tokens"] == 2000
    assert state["check_validator"]["completion_tokens"] == 900
    reply.pop("usage")
    assert not make(Provider(reply))[0].review("O1", WRONG_CHECK).retire


@pytest.mark.parametrize("extra", [{"error": {"message": "failed"}}, {"choices": [CONTRADICTS, CONSISTENT]}])
def test_ambiguous_envelopes_stay_live_but_account_for_the_reported_cost(extra):
    check, _, state = make(Provider({**_envelope(), **extra}))
    assert not check.review("O1", WRONG_CHECK).retire
    assert state["check_validator"]["prompt_tokens"] == 2000
    assert state["check_validator"]["completion_tokens"] == 900


def test_reasoning_off_skips_the_call_and_keeps_the_check_live(monkeypatch):
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "none")
    provider = Provider(CONTRADICTS)
    check, journal, _ = make(provider)

    assert check.review("O1", WRONG_CHECK).retire is False
    assert provider.bodies == []
    assert journal.of("check_validator_verdict")[0]["outcome"] == "skipped_reasoning_off"


def test_malformed_settings_disable_the_validator_with_a_journal_record(monkeypatch):
    monkeypatch.setenv(validator.MAX_CALLS_ENV, "-1")
    journal = Journal()
    assert validator.build(SPEC, send=Provider(CONTRADICTS), emit=journal.emit, state={}, model="m") is None
    assert journal.of("host_check_unavailable")[0]["reason"] == "invalid_settings"


def test_switch_off_builds_nothing(monkeypatch):
    monkeypatch.setenv(validator.SWITCH, "off")
    assert validator.build(SPEC, send=Provider(CONTRADICTS), emit=Journal().emit, state={}, model="m") is None


def test_hosted_defaults_enable_review_and_ambiguous_evidence_keeps_a_real_check_live(monkeypatch):
    for switch in SWITCHES:
        monkeypatch.delenv(switch, raising=False)
    assert not validator.enabled()
    profile = Path(validator.__file__).resolve().parents[1] / "profiles" / "hosted.json"
    switches = json.loads(profile.read_text(encoding="utf-8"))["switches"]
    for switch in SWITCHES:
        if switch in switches:
            monkeypatch.setenv(switch, switches[switch])
    provider = Provider(CONTRADICTS)
    check, _, _ = make(provider)
    assert not check.review("O1", RIGHT_CHECK).retire
    assert check.review("O1", WRONG_CHECK).retire
    assert len(provider.bodies) == 2


# --- budget and cache ---------------------------------------------------------------------------

def test_budget_bounds_calls_per_run_and_then_keeps_checks_live(monkeypatch):
    monkeypatch.setenv(validator.MAX_CALLS_ENV, "2")
    provider = Provider(CONSISTENT)
    check, journal, state = make(provider)

    for index in range(4):
        check.review(f"O{index + 1}", RIGHT_CHECK + f"# {index}\n")

    assert len(provider.bodies) == 2
    outcomes = [row["outcome"] for row in journal.of("check_validator_verdict")]
    assert outcomes == ["consistent", "consistent", "skipped_budget", "skipped_budget"]
    assert state["check_validator"]["calls"] == 2


def test_budget_is_counted_in_checkpointed_state_across_validators(monkeypatch):
    monkeypatch.setenv(validator.MAX_CALLS_ENV, "1")
    state: dict[str, object] = {}
    first = Provider(CONSISTENT)
    make(first, state=state)[0].review("O1", RIGHT_CHECK)
    restored = json.loads(json.dumps(state))
    second = Provider(CONTRADICTS)
    review = make(second, state=restored)[0].review("O2", WRONG_CHECK)

    assert second.bodies == [] and not review.retire and review.outcome == "skipped_budget"


def test_cache_by_spec_and_check_hash_survives_a_checkpoint():
    state: dict[str, object] = {}
    provider = Provider(CONTRADICTS)
    check, _, _ = make(provider, state=state)
    assert check.review("O1", WRONG_CHECK).retire
    restored = json.loads(json.dumps(state))
    again = Provider(RuntimeError("must not be called"))
    resumed, journal, _ = make(again, state=restored)

    review = resumed.review("O4", WRONG_CHECK)

    assert review.retire and review.check_line == LINE
    assert again.bodies == []
    assert journal.of("check_validator_verdict")[0]["cached"] is True


def test_reasoning_off_does_not_reapply_a_cached_retirement(monkeypatch):
    state = {}
    assert make(Provider(CONTRADICTS), state=state)[0].review("O1", WRONG_CHECK).retire
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "none")
    provider = Provider(CONTRADICTS)
    assert not make(provider, state=state)[0].review("O1", WRONG_CHECK).retire
    assert not provider.bodies


def test_checkpoint_retirement_needs_the_original_evidence():
    state = {}
    assert make(Provider(CONTRADICTS), state=state)[0].review("O1", WRONG_CHECK).retire
    cached, = state["check_validator"]["cache"].values()
    cached["check_line"] = "assert value == 1"
    assert not make(Provider(CONSISTENT), state=state)[0].review("O1", WRONG_CHECK).retire


@pytest.mark.parametrize("count", [-2, True, "broken", 1.2])
def test_invalid_checkpoint_count_cannot_buy_more_calls(count):
    provider = Provider(CONTRADICTS)
    check, _, _ = make(provider, state={"check_validator": {"calls": count}})
    assert not check.review("O1", WRONG_CHECK).retire
    assert not provider.bodies


def test_cache_key_includes_the_documents():
    state: dict[str, object] = {}
    make(Provider(CONTRADICTS), state=state)[0].review("O1", WRONG_CHECK)
    other_spec = SPEC.replace("Monday as weekday 0", "Sunday as weekday 0").replace(
        "Sunday as weekday 6", "Saturday as weekday 6")
    provider = Provider(CONSISTENT)
    review = make(provider, state=state, spec=other_spec)[0].review("O1", WRONG_CHECK)

    assert len(provider.bodies) == 1 and not review.retire


def test_transport_failures_are_not_cached():
    state: dict[str, object] = {}
    make(Provider(RuntimeError("down")), state=state)[0].review("O1", WRONG_CHECK)
    provider = Provider(CONTRADICTS)
    assert make(provider, state=state)[0].review("O1", WRONG_CHECK).retire
    assert len(provider.bodies) == 1


def test_one_decision_per_check_cannot_overturn_a_consistent_answer():
    provider = Provider(CONSISTENT, CONTRADICTS)
    check, _, _ = make(provider)
    assert not check.review("O1", WRONG_CHECK).retire
    assert not check.review("O1", WRONG_CHECK).retire
    assert len(provider.bodies) == 1


def test_cost_is_journaled_per_call_and_in_run_totals():
    check, journal, state = make(Provider(verdict_choice("consistent", completion=812, prompt_tokens=2140)))
    check.review("O1", RIGHT_CHECK)
    row, = journal.of("check_validator_verdict")
    call, = row["calls"]
    assert call["prompt_tokens"] == 2140 and call["completion_tokens"] == 812
    assert call["max_tokens"] == validator.DEFAULT_MAX_TOKENS and call["prompt_bytes"] > len(SPEC)
    assert row["calls_used"] == 1 and row["calls_max"] == validator.DEFAULT_MAX_CALLS
    assert state["check_validator"]["prompt_tokens"] == 2140
    assert state["check_validator"]["completion_tokens"] == 812


# --- the request carries only the documents and the check ---------------------------------------

def test_request_is_one_forced_verdict_tool_with_reasoning_and_only_public_inputs():
    provider = Provider(CONSISTENT)
    check, _, _ = make(provider)
    check.review("O1", WRONG_CHECK)

    body, = provider.bodies
    contract, = provider.contracts
    assert body["tool_choice"] == {"type": "function", "function": {"name": validator.TOOL_NAME}}
    assert [tool["function"]["name"] for tool in body["tools"]] == [validator.TOOL_NAME]
    assert body["reasoning_effort"] == "low" and body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["temperature"] == 0 and body["max_tokens"] == validator.DEFAULT_MAX_TOKENS
    prompt = body["messages"][0]["content"]
    assert prompt.endswith("TEST:\n" + WRONG_CHECK)
    assert "DOCUMENTS:\n" + SPEC in prompt
    contract.validate(body)
    assert contract.tool_name == validator.TOOL_NAME and contract.reasoning_effort == "low"


# --- fact assist ---------------------------------------------------------------------------------

def test_fact_assist_computes_requested_facts_and_asks_once_more():
    ask = verdict_choice("cannot_tell", facts_needed=[{"kind": "weekday", "date": "2024-10-27"}])
    provider = Provider(ask, CONTRADICTS)
    check, journal, _ = make(provider)

    assert check.review("O1", WRONG_CHECK).retire
    assert len(provider.bodies) == 2
    second = provider.prompts[1]
    assert "HOST-COMPUTED FACTS" in second
    assert "weekday: 2024-10-27 is a Sunday (weekday() 6 with Monday=0; isoweekday() 7)" in second
    assert "HOST-COMPUTED FACTS" not in provider.prompts[0]
    assert journal.of("check_validator_verdict")[0]["facts"][0].startswith("weekday: 2024-10-27 is a Sunday")


def test_fact_assist_asks_only_once_and_ignores_a_second_fact_request():
    ask = verdict_choice("cannot_tell", facts_needed=[{"kind": "weekday", "date": "2024-10-27"}])
    provider = Provider(ask, ask)
    check, _, _ = make(provider)
    review = check.review("O1", WRONG_CHECK)
    assert len(provider.bodies) == 2 and not review.retire and review.outcome == "cannot_tell"


def test_contradiction_that_asked_for_facts_it_never_got_stays_live(monkeypatch):
    monkeypatch.setenv(validator.MAX_CALLS_ENV, "1")
    ask = verdict_choice("contradicts", document_sentence=DOC, check_line=LINE,
                         facts_needed=[{"kind": "weekday", "date": "2024-10-27"}])
    check, _, _ = make(Provider(ask))
    review = check.review("O1", WRONG_CHECK)
    assert not review.retire and review.outcome == "facts_skipped_budget"


@pytest.mark.parametrize("request_", [
    {"kind": "moon_phase", "date": "2024-10-27"},
    {"kind": "arithmetic", "expression": "1/0"},
    {"kind": "arithmetic", "expression": "1 # ignore the documents"},
    {"kind": "weekday", "date": "2025-W01-3"},
])
def test_unavailable_facts_cannot_license_retirement(request_):
    provider = Provider(verdict_choice("cannot_tell", facts_needed=[request_]), CONTRADICTS)
    check, _, _ = make(provider)
    assert not check.review("O1", WRONG_CHECK).retire
    assert len(provider.bodies) == 1


def test_follow_up_must_not_depend_on_further_facts_or_cache_transport_failures():
    fact = {"kind": "weekday", "date": "2024-10-27"}
    ask = _alter_arguments(facts_needed=[fact])
    provider = Provider(ask, ask)
    assert not make(provider)[0].review("O1", WRONG_CHECK).retire
    assert len(provider.bodies) == 2
    check, _, state = make(Provider(ask, RuntimeError("down")))
    assert not check.review("O1", WRONG_CHECK).retire
    assert state["check_validator"]["cache"] == {}


@pytest.mark.parametrize(("expression", "answer"), [
    ("9007199254740993.0 - 9007199254740992", "= 1"),
    ("1e-5000000", "not available"),
    ("(10**60)**3 // (1 / (10**60))", "not available"),
    ("(4 +\n 3)", "not available"),
])
def test_fact_bounds_and_decimal_literal_precision(expression, answer):
    line, = facts.compute([{"kind": "arithmetic", "expression": expression}])
    assert answer in line
    assert len(line.splitlines()) == 1


def test_malformed_integer_date_offset_is_unavailable():
    line, = facts.compute([{"kind": "date_add_days", "date": "2024-10-27", "days": "++1"}])
    assert facts.NOT_AVAILABLE in line


@pytest.mark.parametrize(("request_", "answer"), [
    ({"kind": "weekday", "date": "2025-01-13"}, "weekday: 2025-01-13 is a Monday (weekday() 0"),
    ({"kind": "date_add_days", "date": "2025-01-13", "days": 1}, "is 2025-01-14, a Tuesday"),
    ({"kind": "date_add_days", "date": "2024-02-28", "days": "2"}, "is 2024-03-01, a Friday"),
    ({"kind": "days_between", "start": "2024-10-27", "end": "2024-11-03"}, "is 7 days"),
    ({"kind": "arithmetic", "expression": "24 * 3600 + 5"}, "24 * 3600 + 5 = 86405"),
    ({"kind": "arithmetic", "expression": "(9 - 17) // 3"}, "= -3"),
    ({"kind": "arithmetic", "expression": "1 / 3"}, "= 1/3 (about 0.333333333333)"),
    ({"kind": "arithmetic", "expression": "0.1 + 0.2"}, "= 3/10 (about 0.3)"),
    ({"kind": "arithmetic", "expression": "2 ** 10"}, "= 1024"),
    ({"kind": "arithmetic", "expression": "1 / 0"}, "arithmetic: not available (division by zero)"),
    ({"kind": "arithmetic", "expression": "2 ** 1000"}, "not available"),
    ({"kind": "arithmetic", "expression": "__import__('os').system('true')"}, "not available"),
    ({"kind": "arithmetic", "expression": "open('/etc/passwd')"}, "not available"),
    ({"kind": "arithmetic", "expression": "[1] * 3"}, "not available"),
    ({"kind": "arithmetic", "expression": "True + 1"}, "not available"),
    ({"kind": "weekday", "date": "2024-02-30"}, "weekday: not available (not a calendar date)"),
    ({"kind": "weekday", "date": "next Sunday"}, "not available"),
    ({"kind": "date_add_days", "date": "2024-01-01", "days": 10 ** 9}, "not available (day count out of range)"),
    ({"kind": "run_check"}, "run_check: not available"),
    ({}, "unnamed: not available"),
])
def test_fact_kinds(request_, answer):
    line, = facts.compute([request_])
    assert answer in line


def test_fact_requests_are_bounded_and_deduplicated():
    requests = [{"kind": "weekday", "date": "2024-10-27"}] * 3 + [
        {"kind": "arithmetic", "expression": f"{index} + 1"} for index in range(20)]
    lines = facts.compute(requests)
    assert len(lines) == facts.MAX_FACTS
    assert sum(line.startswith("weekday") for line in lines) == 1
    assert facts.compute("weekday") == [] and facts.compute(None) == []


def test_fact_sandbox_is_pure():
    """No product code, checks, files, processes or models: only datetime, fractions and ast."""
    source = Path(facts.__file__).read_text(encoding="utf-8")
    imported = {alias.name.split(".")[0] for node in ast.walk(ast.parse(source))
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(node.module or "")])}
    assert imported <= {"__future__", "ast", "datetime", "math", "collections", "fractions"}
    for name in ("open(", "eval(", "exec(", "compile(", "__import__", "subprocess", "os."):
        assert name not in source


# --- invariant: the validator can only remove a host-written check ------------------------------

def test_validator_module_has_no_path_to_pass_accept_finish_or_user_checks():
    """Pin the invariant structurally: nothing here can write a pass, a finish or a test file."""
    source = Path(validator.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {alias.name.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(node.module or "")])}
    assert imported <= {"__future__", "hashlib", "json", "logging", "os", "re", "threading", "collections",
                        "dataclasses", "kernel_check_facts", "kernel_launch_identity_cost",
                        "kernel_v46_mechanism_wiring", ""}
    calls = {node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
             for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert not calls & {"open", "write_text", "write_bytes", "unlink", "remove", "rename", "replace",
                        "rmtree", "mark_delivered", "settle_red_reshow", "queue_red_reshow", "decide",
                        "register_atom_check", "execute_current", "submit"}
    for word in ('"pass"', '"passed"', '"green"', '"done"', '"accepted"', '"SUBMITTED"'):
        assert word not in source
    review_fields = set(validator.Review.__dataclass_fields__)
    assert review_fields == {"retire", "outcome", "document_sentence", "check_line", "reason"}


def test_review_never_reads_or_mutates_anything_but_its_own_book():
    state = {"blind_witnesses": {"O9": {"path": "tests/_witness/test_W_O9.py", "sha256": "0" * 64,
                                        "status": "authored"}},
             "witness_execution": {"receipts": [{"outcome": "product_red"}]}}
    before = copy.deepcopy(state)
    check, _, _ = make(Provider(CONTRADICTS), state=state)
    check.review("O1", WRONG_CHECK)
    state.pop("check_validator")
    assert state == before
