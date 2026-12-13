"""A structured side reply can arrive alongside an explanatory message."""

from __future__ import annotations

import json
from types import SimpleNamespace

import kernel_spec_obligations as spec
import pytest
from kernel_request_kind import RequestKindError, validate_auxiliary_response
from probes import react_repair as repair

SPEC = "spec_obligations_answer"
ROW = {
    "id": "O1",
    "clause": "1",
    "obligation": "Retain order.",
    "check": "Compare order.",
}


def _choice(name, arguments, **fields):
    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
    return {"finish_reason": "tool_calls", "message": {"tool_calls": [call], **fields}}


def _extract(choice):
    def provider(body, *, side_call_contract):
        side_call_contract.validate(body)
        capture = SimpleNamespace(
            request_kind="decide2", _wire_truth_side_call_contract=side_call_contract
        )
        validate_auxiliary_response(capture, choice)
        return repair._decide2_provider_result(
            choice, side_call_contract=side_call_contract
        )

    return repair._spec_side_call(
        provider, "1. Retain order.", 2000, decision_id="order"
    )


@pytest.mark.parametrize("field", ["content", "reasoning_content"])
@pytest.mark.parametrize("text", ["Here is the answer.", "[]", "   "])
@pytest.mark.parametrize("encoded", [False, True])
def test_extract_from_answer_even_with_other_text(field, text, encoded):
    data = {"obligations": [ROW]}
    choice = _choice(SPEC, json.dumps(data) if encoded else data, **{field: text})
    rows, coerced = spec._parse_response(_extract(choice))
    assert [row.id for row in rows] == ["O1"]
    assert coerced == 0


def test_empty_answer_stays_empty():
    choice = _choice(SPEC, '{"obligations":[]}', content=json.dumps([ROW]))
    assert spec._parse_response(_extract(choice)) == ((), 0)


def test_cut_answer_preserves_finish_and_usage():
    choice = _choice(SPEC, '{"obligations":[{"id":"O', content="[]")
    choice.update(finish_reason="length", usage={"completion_tokens": 2048})
    result = _extract(choice)
    assert isinstance(result, spec.ExtractionReply)
    assert result.finish_reason == "length"
    assert result.completion_tokens == 2048


def test_repeated_calls_are_not_a_single_spec_answer():
    choice = _choice(SPEC, json.dumps({"obligations": [ROW]}), content="[]")
    choice["message"]["tool_calls"].append(
        _choice(SPEC, '{"obligations":[]}')["message"]["tool_calls"][0]
    )
    with pytest.raises(ValueError):
        spec._parse_response(_extract(choice))


def test_another_tool_is_still_rejected_by_transport():
    with pytest.raises(
        RequestKindError, match="auxiliary_workspace_response_forbidden"
    ):
        _extract(_choice("decide2_answer", '{"obligations":[]}', content="[]"))


@pytest.mark.parametrize("calls", [None, []])
def test_text_only_unchanged(calls):
    message = {"content": "plain answer", "tool_calls": calls}
    assert repair._decide2_provider_result({"message": message}) == "plain answer"
    message["content"] = ""
    message["reasoning_content"] = "prior fallback"
    assert repair._decide2_provider_result({"message": message}) == "prior fallback"


@pytest.mark.parametrize("calls", [{}, False, "fake", ["call"]])
def test_bad_envelope_cannot_promote_text(calls):
    choice = _choice(SPEC, "{}", content=json.dumps([ROW]))
    choice["message"]["tool_calls"] = calls
    assert repair._spec_side_call_text(choice) == ""


@pytest.mark.parametrize(
    "arguments",
    [
        {"notes": [ROW]},
        {"obligations": {"nested": [ROW]}},
        {"obligations": [ROW], "notes": "stray"},
        json.dumps({"obligations": [ROW]})[:-1],
        '{"obligations":[],"obligations":' + json.dumps([ROW]) + "}",
        "[]",
        None,
    ],
)
def test_only_a_dedicated_array_can_supply_rows(arguments):
    choice = _choice(SPEC, arguments, content=json.dumps([ROW]))
    assert _extract(choice) == ""


@pytest.mark.parametrize("key, expected", [("notes", 0), ("obligations", 1)])
def test_cut_recovers_rows_only_in_the_declared_array(key, expected):
    payload = json.dumps({key: [ROW]})[:-2] + ',{"id":'
    choice = _choice(SPEC, payload, content=json.dumps([ROW]))
    choice["finish_reason"] = "length"
    reply = _extract(choice)
    assert reply.finish_reason == "length"
    assert len(spec._salvage_rows(reply.text)) == expected


def test_cut_before_a_call_is_not_a_complete_answer():
    reply = _extract({"message": {"content": "[]"}, "finish_reason": "length"})
    assert reply.finish_reason == "length"


@pytest.mark.parametrize("reason", ["tool_calls", "length"])
def test_unrelated_decisions_keep_their_own_text_contract(reason):
    choice = _choice(
        "decide2_answer", '{"answer":"read"}', content='{"answer":"inspect"}'
    )
    choice["finish_reason"] = reason
    contract = SimpleNamespace(tool_name="decide2_answer")
    for owner in (None, contract):
        assert (
            repair._decide2_provider_result(choice, side_call_contract=owner)
            == '{"answer":"inspect"}'
        )


@pytest.mark.parametrize("kind", [[], {}, ["api"], {"tag": "api"}])
def test_collection_kind_refused_and_recovery_keeps_valid_neighbors(kind):
    valid = {**ROW, "kind": "api"}
    invalid = {**ROW, "id": "O2", "kind": kind}
    last = {**ROW, "id": "O3"}
    data = json.dumps({"obligations": [valid, invalid, last]})
    choice = _choice(SPEC, data, content="Here is the answer.")
    text = _extract(choice)
    with pytest.raises(spec._ParseError, match="kind"):
        spec._parse_response(text)
    assert [row.id for row in spec._salvage_rows(text)] == ["O1", "O3"]

    cut = _choice(SPEC, data[:-2] + ',{"id":', content="[]")
    cut["finish_reason"] = "length"
    reply = _extract(cut)
    assert reply.finish_reason == "length"
    assert [row.id for row in spec._salvage_rows(reply.text)] == ["O1", "O3"]


@pytest.mark.parametrize(
    "kind, expected, count", [("api", "api", 0), ("other", "behavior", 1)]
)
def test_string_kind_preserves_enum_handling(kind, expected, count):
    choice = _choice(SPEC, {"obligations": [{**ROW, "kind": kind}]}, content="[]")
    text = _extract(choice)
    rows, coerced = spec._parse_response(text)
    assert coerced == count
    assert [row.kind for row in rows] == [expected]
    assert spec._salvage_rows(text) == rows
