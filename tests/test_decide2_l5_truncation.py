"""decide2 L5 bounded reasoning: a completion cut at max_tokens must be visible, not a silent invalid."""
from __future__ import annotations

import kernel_decide2
import kernel_decide2_ladder as ladder_mod
from kernel_decide2_ladder import AdaptiveForceLadder, RUNG_BUDGETS
from probes import react_repair


def _request():
    return kernel_decide2.DecisionRequest(
        decision_id="l5-trunc", question_kind="relevance", question="Which route?",
        options=("read", "ABSTAIN"), trigger_reason="truncation test",
    )


def _run_l5(raw):
    bodies = []

    def provider(body):
        bodies.append(dict(body))
        return raw

    request = _request()
    ladder = AdaptiveForceLadder(request, provider, seed=1)
    answer = ladder._bounded_reasoning(kernel_decide2.build_frame(request), "review")
    return answer, ladder.receipts[-1], bodies


def test_empty_content_cut_at_length_journals_length_no_answer():
    choice = {"finish_reason": "length",
              "message": {"content": "", "reasoning_content": "thinking " * 200}}
    answer, receipt, _ = _run_l5(choice)
    assert receipt.status == "length_no_answer"
    assert receipt.error.startswith("length_no_answer")
    # Still advisory and fail-open: nothing ships.
    assert not answer.shippable
    assert answer.status == "invalid"


def test_provider_hands_the_choice_through_when_cut_with_no_answer():
    choice = {"finish_reason": "length",
              "message": {"content": "", "reasoning_content": "thinking"}}
    assert react_repair._decide2_provider_result(choice) is choice


def test_provider_keeps_plain_content_otherwise():
    assert react_repair._decide2_provider_result(
        {"finish_reason": "stop", "message": {"content": '{"answer":"read"}'}}) == '{"answer":"read"}'
    assert react_repair._decide2_provider_result(
        {"finish_reason": "stop", "message": {"content": "", "reasoning_content": "r"}}) == "r"


def test_truncated_but_nonempty_keeps_current_behaviour():
    # Non-empty content reaches the ladder as text, exactly as before the fix.
    answer, receipt, _ = _run_l5('{"answer": "re')
    assert receipt.status == "invalid"
    assert answer.status == "invalid"
    choice = {"finish_reason": "length", "message": {"content": '{"answer": "re'}}
    _, receipt, _ = _run_l5(choice)
    assert receipt.status == "invalid"


def test_clean_answer_still_accepted():
    answer, receipt, _ = _run_l5({"answer": "read", "confidence": 0.99, "evidence_ids": []})
    assert receipt.status == "accepted"
    assert answer.answer == "read"


def test_l5_cap_leaves_room_for_the_answer_beyond_reasoning():
    _, _, bodies = _run_l5({"answer": "read", "confidence": 0.99, "evidence_ids": []})
    body = bodies[0]
    assert body["reasoning_budget_tokens"] == 512
    assert body["max_tokens"] == RUNG_BUDGETS["L5"]
    assert body["max_tokens"] >= body["reasoning_budget_tokens"] + ladder_mod.L5_ANSWER_RESERVE
    assert ladder_mod.L5_ANSWER_RESERVE >= 256


def test_full_walk_still_fits_the_ladder_token_ceiling():
    walk = sum(RUNG_BUDGETS[r] for r in ("L1", "L2", "L3", "L4", "L5", "L6", "L7"))
    assert walk + 5 * RUNG_BUDGETS["L8"] <= ladder_mod.MAX_GENERATED_TOKENS
