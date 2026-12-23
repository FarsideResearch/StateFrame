"""Two messages for the user: a request too large to send, and a task too long for one request."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from _separate_runs import separate_runs  # noqa: F401

BYTE_LIMIT = 16_777_216


def _blocked(*, size, cap, tokens=None, token_cap=None, method=None, estimate=None):
    proof = None
    if tokens is not None or size > cap:
        proof = SimpleNamespace(measured_tokens=tokens, token_cap=token_cap)
    trials = (SimpleNamespace(measurement=SimpleNamespace(method=method)),) if method else ()
    return SimpleNamespace(total_bytes=size, cap=cap, proof=proof, trials=trials,
                           prompt_limit_diagnostic=estimate)


CASES = {
    # The report from the field: 335,858 bytes are far below 16 MB, the prompt tokens are over.
    "counted tokens": (_blocked(size=335_858, cap=BYTE_LIMIT, tokens=84_112, token_cap=49_536,
                                method="tokenize"),
                       "needs 84,112 prompt tokens, limit 49,536. ", 84_112, 49_536),
    "estimated in bytes": (_blocked(size=335_858, cap=328_104, method="calibrated_bytes"),
                           "needs 335,858 bytes, limit 328,104 (the prompt token limit, estimated in bytes). ",
                           335_858, 328_104),
    "real byte limit": (_blocked(size=BYTE_LIMIT + 5, cap=BYTE_LIMIT, method="tokenize"),
                        "needs 16,777,221 bytes, limit 16,777,216. ", BYTE_LIMIT + 5, BYTE_LIMIT),
    "estimated tokens": (_blocked(size=120_000, cap=BYTE_LIMIT, method="calibrated_bytes",
                                  estimate=SimpleNamespace(measured_tokens=48_780, token_limit=40_000,
                                                           method="calibrated_bytes")),
                         "needs 48,780 prompt tokens, limit 40,000 (estimated). ", 48_780, 40_000),
}


@pytest.mark.parametrize("narrowing", [True, False])
@pytest.mark.parametrize("case", CASES)
def test_the_refusal_names_the_limit_that_is_exceeded(case, narrowing):
    from kernel_reason_log import MAX_FIELD_CHARS, _line
    from kernel_working_set_live import too_large_message

    result, sizes, measured, limit = CASES[case]
    text, shown, shown_limit = too_large_message(result, narrowing=narrowing)

    assert text.startswith("the smallest request " + sizes), text
    assert (shown, shown_limit) == (measured, limit) and measured > limit
    if case != "real byte limit":
        assert "16,777,216" not in text
    for advice in ("--target", "--edit", "smaller --repo", "shorten the task", "context_tokens"):
        assert advice in text
    assert "HERO" not in text and "hero" not in text
    # The terminal shows the whole sentence, not a cut one.
    line = _line("WARN", "working_set_live", "the request is too large to send", text,
                 {"measured": shown, "limit": shown_limit})
    assert len(text) <= MAX_FIELD_CHARS and line.endswith(f"measured {measured} vs limit {limit})"), line


@pytest.mark.parametrize(("case", "frame_ceiling", "setting"), [
    ("estimated tokens", 40_000, "STATEFRAME_CEILING"), ("estimated in bytes", 40_000, "STATEFRAME_CEILING"),
    ("counted tokens", 49_536, "STATEFRAME_CEILING"), ("counted tokens", 40_000, "context_tokens"),
    ("counted tokens", None, "context_tokens"), ("estimated in bytes", None, "context_tokens"),
    ("real byte limit", 40_000, "context_tokens")])
def test_the_advice_names_the_setting_that_sets_the_limit(case, frame_ceiling, setting):
    from kernel_working_set_live import too_large_message

    text, _measured, _limit = too_large_message(CASES[case][0], narrowing=True, frame_ceiling=frame_ceiling)

    assert [name for name in ("STATEFRAME_CEILING", "context_tokens") if name in text] == [setting]


@pytest.mark.parametrize(("prompt_limit", "ceiling", "uncapped", "expected"), [
    (49_000, 40_000, None, 40_000),   # the ceiling is below the budget
    (40_000, 40_000, 49_536, 40_000),  # the budget was already lowered to the ceiling
    (40_000, 40_000, None, None),     # the context alone gives this budget
    (30_000, 40_000, None, None), (30_000, 40_000, 49_536, None),
    (40_000, 0, 49_536, None), (40_000, None, 49_536, None)])
def test_the_ceiling_counts_only_when_it_sets_the_limit(monkeypatch, prompt_limit, ceiling, uncapped, expected):
    import kernel_request_budget
    from kernel_working_set_live import limiting_ceiling

    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_SIZE", SimpleNamespace(uncapped_prompt_budget=uncapped))
    assert limiting_ceiling(prompt_limit, ceiling) == expected


def test_a_refusal_without_a_measured_limit_still_says_what_to_do():
    from kernel_working_set_live import too_large_message

    text, measured, limit = too_large_message(_blocked(size=10, cap=20), narrowing=True)

    assert text.startswith("the smallest request does not fit. ") and "--target" in text
    assert measured is None and limit is None


@pytest.mark.parametrize(("suspension", "row"), [
    ({"violated_limits": ["prompt_tokens"], "floor_bytes": 335_858, "cap": BYTE_LIMIT,
      "proof": {"measured_tokens": 84_112, "token_cap": 49_536}},
     "84,112 tokenizer-counted prompt tokens exceed the 49,536-token limit"),
    ({"violated_limits": ["prompt_tokens"], "floor_bytes": 335_858, "cap": BYTE_LIMIT,
      "proof": {"measured_tokens": 84_112, "token_cap": 49_536},
      "prompt_limit_diagnostic": {"measured_tokens": 84_112, "token_limit": 49_536, "method": "tokenize"}},
     "84,112 tokenizer-counted prompt tokens exceed the 49,536-token limit"),
    ({"violated_limits": ["serialized_bytes"], "floor_bytes": 335_858, "cap": 328_104, "proof": {}},
     "335,858 serialized bytes exceed the 328,104-byte limit"),
], ids=["tokens from the proof", "tokens from the diagnostic", "bytes"])
def test_the_summary_line_gives_the_same_limit_as_the_refusal(suspension, row):
    from stateframe.cli import _request_fit_rows

    assert _request_fit_rows({"suspension": suspension}) == [("request fit", row)]


def test_the_summary_line_ignores_a_proof_that_is_not_over_its_limit():
    from stateframe.cli import _request_fit_rows

    for proof in ({"measured_tokens": 10, "token_cap": 20}, {"measured_tokens": True, "token_cap": 0},
                  {"measured_tokens": "9", "token_cap": 1}, {}):
        assert _request_fit_rows({"suspension": {"violated_limits": ["prompt_tokens"], "proof": proof}}) == []


# ---- the task that does not fit ----

PAGED = ("Fix the answer." + "x" * 1_009
         + '\n\n[Task continuation] Retrieve the complete task with read(path="task:abc"). Follow its page cursor.')


def _capture(task):
    return SimpleNamespace(_framefit5_task_message={"role": "user", "content": task}, ticket_identity=None)


def _body(task):
    return {"messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": task},
                         {"role": "user", "content": "[StateFrame]\nstate"}]}


@pytest.fixture
def fresh_log():
    import kernel_reason_log

    kernel_reason_log.reset_for_tests()
    yield kernel_reason_log
    kernel_reason_log.reset_for_tests()


def test_a_task_that_does_not_fit_is_reported_once_and_the_request_is_untouched(fresh_log, capsys):
    from kernel_working_set_live import note_paged_task

    body = _body(PAGED)
    before = copy.deepcopy(body)
    for _ in range(3):
        note_paged_task(_capture("Fix the answer." + "x" * 60_000), body)

    lines = [line for line in capsys.readouterr().err.splitlines() if "task is too long" in line]
    assert lines == [(
        "[stateframe] WARN working_set_live: the task is too long for one request (each request holds "
        "the first 1,024 of 60,015 characters of the task; the model can read the rest page by page and "
        "may miss part of it. Shorten the task, or put the detail in a project file and name it in the task)")]
    assert body == before
    cause = fresh_log.run_summary()["by_cause"]["degrade:task_paged"]
    assert cause["count"] == 3 and cause["what"] == "the task is too long for one request"
    assert "1,024 of 60,015 characters" in cause["why"]


@pytest.mark.parametrize("body", [
    _body("Fix the answer."), _body("Mention of [Task continuation] inside a short task."), {"messages": []}, {},
    {"messages": [None, {"role": "user", "content": None}]}, {"messages": "text"}, None,
], ids=["whole task", "the words in the task", "no messages", "empty", "odd rows", "odd messages", "no body"])
def test_a_whole_task_or_an_odd_body_reports_nothing_and_never_raises(fresh_log, capsys, body):
    from kernel_working_set_live import note_paged_task

    note_paged_task(_capture("Fix the answer."), body)

    assert "task is too long" not in capsys.readouterr().err
    assert "degrade:task_paged" not in fresh_log.run_summary().get("by_cause", {})


def test_a_paged_task_without_its_original_text_still_reports_what_is_shown(fresh_log, capsys):
    from kernel_working_set_live import note_paged_task

    note_paged_task(SimpleNamespace(), _body(PAGED))

    assert "holds the first 1,024 characters of the task;" in capsys.readouterr().err


def test_a_whole_task_that_quotes_the_marker_reports_nothing(fresh_log, capsys):
    from kernel_working_set_live import TASK_PAGED_MARK, note_paged_task

    task = "Document this line:" + TASK_PAGED_MARK + 'notes.md"). Then fix the answer.'
    note_paged_task(_capture(task), _body(task))
    assert "too long" not in "".join(capsys.readouterr())
