"""Late coverage recertification follows the host frame after HERO source insertion."""
from __future__ import annotations

import pytest

import test_working_set_recertify as recertify


@pytest.mark.host_sandbox
def test_late_coverage_recertifies_and_sends_when_hero_source_moves_frame(
        monkeypatch, tmp_path):
    visible_path = "tests/visible/test_shape.py"
    visible_source = "def test_shape():\n    assert True\n"
    monkeypatch.setenv("STATEFRAME_HERO_SOURCE_EVIDENCE", "on")
    original_fixture = recertify.seal_fixture

    def fixture_with_one_visible_test(*args, **kwargs):
        capture, runtime, body, plan, journal, tools = original_fixture(*args, **kwargs)
        test_file = tmp_path / visible_path
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text(visible_source, encoding="utf-8")
        runtime.owner.f2p_ids = (visible_path,)
        runtime.owner.task_row = {"files": [], "msg": "Task: inspect source"}
        return capture, runtime, body, plan, journal, tools

    monkeypatch.setattr(recertify, "seal_fixture", fixture_with_one_visible_test)
    _result, events, sent = recertify._send_request(
        tmp_path, monkeypatch, coverage_ids=("late-visible-test-coverage",),
        defer_coverage_write=True,
    )

    assert len(sent) == 1
    messages = sent[0]["messages"]
    assert messages[2]["content"].find(visible_source) >= 0
    assert messages[3]["content"].startswith("[StateFrame]\n")
    assert sum(str(row.get("content") or "").count(visible_source)
               for row in messages) == 1
    assert [event["kind"] for event in events].count("working_set_recertified") == 1
    assert any(event.get("kind") == "request_submitted" for event in events)
