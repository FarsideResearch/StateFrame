"""A loaded skill is in the request when it fits, and the notice for one that does not is true."""
from __future__ import annotations

from dataclasses import replace
import json

import pytest

import kernel_skills
from kernel_working_set_omission import prepare_omission
from kernel_working_set_prepare import PreparedCandidate
from stateframe import skills as host
from test_frame_ceiling_required_floor import _measure, _omission_snapshot
from test_skills import make_skill
from _separate_runs import separate_runs  # noqa: F401

NAMES = ("alpha-skill", "beta-skill")


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    records = [host.parse_skill(make_skill(tmp_path, name, body="Follow this instruction.\n" * 200)).record(trusted=False)
               for name in NAMES]
    value = kernel_skills.SkillRuntime(records, host.skills_digest(records), None)
    monkeypatch.setattr(kernel_skills, "_active", value)
    return value


def _fit(runtime, prompt_limit, floor_exception=None, **options):
    """Fit a request that holds the runtime's skill rows; return its messages and token count."""
    snapshot = _omission_snapshot(prompt_limit)
    body = json.loads(snapshot.fixed_body)
    rows = [{key: row[key] for key in ("role", "content")} for row in runtime.messages()]
    body["messages"][2:3] = rows
    result = prepare_omission(replace(snapshot, fixed_body=json.dumps(body).encode()), measure=_measure,
                              frame_index=None, newest_suffix=(), original_task=None,
                              floor_exception=floor_exception, **options)[0]
    assert isinstance(result, PreparedCandidate), result
    return json.loads(result.wire)["messages"], result.measurement.prompt_tokens


def _text(messages):
    return "\n".join(str(row.get("content") or "") for row in messages)


def _assert_true_without_any_body(text):
    assert "USER-PROVIDED SKILL INSTRUCTIONS" not in text
    for name, other in (NAMES, NAMES[::-1]):
        assert (f"skill body {name} omitted for budget; call skill_load again when the request is smaller. "
                f"{other} is not in view either, so work without them for now.") in text
    assert "out of view. Finish" not in text and "Only one of these fits" not in text


def test_required_floor_above_the_ceiling_says_that_neither_skill_is_in_view(runtime):
    for name in NAMES:
        runtime.load(name)
    messages, tokens = _fit(runtime, 600, (50_000, 400_000))
    assert tokens > 600
    _assert_true_without_any_body(_text(messages))


def test_ordinary_request_without_room_for_a_body_says_that_neither_is_in_view(runtime):
    for name in NAMES:
        runtime.load(name)
    messages, tokens = _fit(runtime, 1_300)
    assert tokens <= 1_300
    _assert_true_without_any_body(_text(messages))


def test_a_skill_left_out_earlier_is_not_offered_against_one_that_is_now_gone_too(runtime):
    for name in NAMES:
        runtime.load(name)
    _alpha, beta = runtime.messages()
    runtime.commit_delivery([beta])
    assert "takes beta-skill out of view" in runtime.messages()[-1]["content"]

    text = _text(_fit(runtime, 600, (50_000, 400_000))[0])
    assert "USER-PROVIDED SKILL INSTRUCTIONS" not in text
    assert "skill body beta-skill omitted for budget" in text
    assert "beta-skill is not in view either" in text and "out of view. Finish" not in text

    # The next request starts from the same facts.
    runtime.commit_delivery([])
    assert "out of view. Finish" not in _text(runtime.messages())


def test_one_body_in_view_keeps_the_swap_notice_for_the_other(runtime):
    for name in NAMES:
        runtime.load(name)
    text = _text(_fit(runtime, 2_900)[0])
    assert text.count("USER-PROVIDED SKILL INSTRUCTIONS") == 1 and "INSTRUCTIONS: beta-skill" in text
    assert "loading alpha-skill takes beta-skill out of view" in text


def test_one_skill_alone_keeps_its_own_notice(runtime):
    runtime.load("alpha-skill")
    text = _text(_fit(runtime, 600, (50_000, 400_000))[0])
    assert "It did not fit even without another skill" in text and "not in view either" not in text


# A repository that is larger than the request: the required files may use the room above the
# prompt ceiling, and a loaded skill comes next, before any optional context.
NARROWED = {"exchange_in_exception": True, "keep_task": True}


def _required_is_whole(text):
    return "required public settings\n" * 100 in text and "Task: fix the public settings." in text


def test_a_skill_that_fits_above_the_ceiling_is_whole(runtime):
    runtime.load("alpha-skill")
    messages, tokens = _fit(runtime, 600, (50_000, 400_000), **NARROWED)
    text = _text(messages)
    assert tokens > 600 and _required_is_whole(text)
    assert "Follow this instruction.\n" * 200 in text and "omitted for budget; call skill_load" not in text


def test_a_skill_larger_than_the_room_leaves_its_notice_and_the_required_text(runtime):
    runtime.load("alpha-skill")
    required = _fit(runtime, 600, (50_000, 400_000))[1]
    messages, tokens = _fit(runtime, 600, (required + 100, 400_000), **NARROWED)
    text = _text(messages)
    assert tokens <= required + 100 and _required_is_whole(text)
    assert "USER-PROVIDED SKILL INSTRUCTIONS" not in text
    assert "skill body alpha-skill omitted for budget" in text and "It did not fit even without another" in text


def test_the_newer_of_two_skills_stays_above_the_ceiling(runtime):
    for name in NAMES:
        runtime.load(name)
    both = _fit(runtime, 600, (50_000, 400_000), **NARROWED)
    assert _text(both[0]).count("USER-PROVIDED SKILL INSTRUCTIONS") == 2
    text = _text(_fit(runtime, 600, (both[1] - 400, 400_000), **NARROWED)[0])
    assert _required_is_whole(text)
    assert text.count("USER-PROVIDED SKILL INSTRUCTIONS") == 1 and "INSTRUCTIONS: beta-skill" in text
    assert "loading alpha-skill takes beta-skill out of view" in text

    neither = _text(_fit(runtime, 600, (_fit(runtime, 600, (50_000, 400_000))[1] + 100, 400_000), **NARROWED)[0])
    assert _required_is_whole(neither)
    _assert_true_without_any_body(neither)


def test_a_run_without_a_loaded_skill_sends_the_same_bytes(runtime, monkeypatch):
    chosen = _fit(runtime, 600, (50_000, 400_000), **NARROWED)
    monkeypatch.setattr(kernel_skills, "_active", None)
    assert _fit(runtime, 600, (50_000, 400_000), **NARROWED) == chosen
