"""The run summary says which selected skills were loaded."""
from __future__ import annotations

import json

import pytest

from stateframe.skill_usage import collect, terminal_lines

SKILLS = [{"name": "alpha"}, {"name": "beta"}]


def _tape(run_dir, *calls):
    rows = []
    for number, (tool, args, observation) in enumerate(calls):
        call_id = f"call-{number}"
        rows.append({"kind": "intent", "tool": tool, "args": args, "call_id": call_id})
        if observation is not None:
            rows.append({"kind": "complete", "call_id": call_id, "observation": observation})
    (run_dir / "tool-tape.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_loaded_and_never_loaded_skills_are_separated(tmp_path):
    _tape(tmp_path, ("shell", {"command": "skill beta loaded"}, "skill beta loaded"),
          ("skill_load", {"name": "alpha"}, "skill alpha loaded; evicted: gamma"))
    report = collect(tmp_path, SKILLS, provider_sends=2)
    assert report == {"status": "known", "selected": ["alpha", "beta"],
                      "loaded": ["alpha"], "never_loaded": ["beta"]}
    assert terminal_lines(report) == [
        "skills never loaded, so the model did not see their instructions: beta"]


@pytest.mark.parametrize("observation", [
    None, "REFUSED SKILL_UNKNOWN: available skills: alpha, beta", "skill alphabet loaded"])
def test_an_unfinished_or_refused_load_does_not_count(tmp_path, observation):
    _tape(tmp_path, ("skill_load", {"name": "alpha"}, observation))
    assert collect(tmp_path, SKILLS, provider_sends=1)["never_loaded"] == ["alpha", "beta"]


def test_a_run_without_tool_calls_loaded_nothing(tmp_path):
    assert collect(tmp_path, SKILLS, provider_sends=1)["never_loaded"] == ["alpha", "beta"]


def test_nothing_to_report_without_skills_or_requests(tmp_path):
    assert collect(tmp_path, [], provider_sends=3) is None
    assert collect(tmp_path, SKILLS, provider_sends=0) is None
    assert terminal_lines(None) == []
    _tape(tmp_path, ("skill_load", {"name": "alpha"}, "skill alpha loaded"))
    assert terminal_lines(collect(tmp_path, SKILLS[:1], provider_sends=1)) == []


def test_an_unreadable_tape_is_reported_as_unknown(tmp_path):
    (tmp_path / "tool-tape.jsonl").write_text("{broken\n")
    report = collect(tmp_path, SKILLS, provider_sends=1)
    assert report == {"status": "unknown", "selected": ["alpha", "beta"]}
    assert len(terminal_lines(report)) == 1
