"""Regression coverage for the FX1 w2 obligation-ledger review cases."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from enginecheck import Scenario, run


pytestmark = pytest.mark.host_sandbox

_SWITCHES = {
    "STATEFRAME_SPEC_OBLIGATIONS": "on",
    "STATEFRAME_SPEC_WITNESSES": "off",
    "LIVE_GRADER_FEEDBACK": "FINAL_ONLY",
}


def _step(tool: str, **arguments: object) -> dict[str, object]:
    return {"tool": tool, "required": True, "arguments": arguments}


def _obligation_tool_replies(trace) -> list[str]:
    names_by_call_id: dict[str, str] = {}
    replies: dict[str, str] = {}
    for request in trace.request_json:
        messages = request.get("messages", ())
        for message in messages:
            if not isinstance(message, Mapping) or message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls", ()):
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function")
                if isinstance(function, Mapping) and function.get("name") == "obligations":
                    call_id = call.get("id")
                    if isinstance(call_id, str):
                        names_by_call_id[call_id] = "obligations"
        for message in messages:
            if (not isinstance(message, Mapping) or message.get("role") != "tool"
                    or message.get("tool_call_id") not in names_by_call_id):
                continue
            call_id = message["tool_call_id"]
            content = message.get("content")
            assert isinstance(content, str)
            previous = replies.setdefault(call_id, content)
            assert previous == content
    return list(replies.values())


def test_live_obligations_list_paginates_large_ledger_as_valid_json(tmp_path: Path) -> None:
    clauses = [f"{number}. Preserve the public value {number}." for number in range(1, 13)]
    clauses[0] = "1. Return the public value 1."
    long_reason = "The complete validation rationale remains available. " * 2
    obligations = [
        {
            "id": f"O{number}",
            "clause": str(number),
            "obligation": clause.split(". ", 1)[1],
            "check": "tests/test_value.py",
            "depends_on": [],
            "source": {"quote": clause, "clause": str(number)},
            "why": long_reason,
            "kind": "behavior",
        }
        for number, clause in enumerate(clauses, start=1)
    ]
    steps = [_step("spec_obligations_answer", obligations=obligations)]
    steps.append(_step("obligations"))
    steps.extend(
        _step("obligations", op="list", **({"cursor": f"1:{offset}"} if offset else {}))
        for offset in range(0, 12, 3)
    )
    steps.append(_step("str_replace", path="target.py", old_str="VALUE = 0", new_str="VALUE = 1"))
    steps.append(_step("run_tests", target="tests/test_value.py"))
    steps.extend(_step("done", summary="The obligation ledger was reviewed.") for _ in range(4))
    scenario = Scenario(
        files={
            "target.py": b"VALUE = 0\n",
            "tests/test_value.py": b"from target import VALUE\ndef test_value():\n    assert VALUE == 1\n",
        },
        task="\n".join(clauses),
        steps=steps,
        switches=_SWITCHES,
        max_turns=32,
    )

    trace = run(scenario, tmp_path)

    assert trace.exit_code == 0, trace.output
    replies = _obligation_tool_replies(trace)
    assert len(replies) == 5
    assert replies[0] == replies[1]
    pages = [json.loads(reply) for reply in replies[1:]]
    assert all(len(reply) <= 1800 for reply in replies)
    assert all(isinstance(page, dict) for page in pages)
    assert all(page.get("ok") is True for page in pages)
    assert [item["id"] for page in pages for item in page["items"]] == [
        f"O{number}" for number in range(1, 13)
    ]
    assert [len(page["items"]) for page in pages] == [3, 3, 3, 3]
    assert [page["next_cursor"] for page in pages] == ["1:3", "1:6", "1:9", None]

    obligation_tool = next(
        tool
        for request in trace.request_json
        for tool in request.get("tools", ())
        if isinstance(tool, Mapping)
        and isinstance(tool.get("function"), Mapping)
        and tool["function"].get("name") == "obligations"
    )
    list_schema = obligation_tool["function"]["parameters"]["oneOf"]
    list_schema = next(schema for schema in list_schema if schema["properties"]["op"].get("const") == "list")
    assert list_schema["properties"]["cursor"] == {"type": "string", "maxLength": 32}


def test_live_resume_restores_obligation_state_before_startup_extraction(tmp_path: Path) -> None:
    from _journal import measurement_events
    from enginecheck import _write_repo
    from test_checkpoint_b_resume_fidelity import (
        _run_interrupted,
        _write_launcher,
        _write_profile,
    )

    value_clause = "1. Preserve the public value in target.py."
    type_clause = "2. Keep the public value an integer."
    script = {
        "model": "scripted",
        "tokenize": {"mode": "ok"},
        "steps": [
            _step("spec_obligations_answer", obligations=[{
                "id": "O1",
                "clause": "1",
                "obligation": "Preserve the public value in target.py.",
                "check": "tests/test_value.py",
                "depends_on": [],
                "files": ["target.py"],
                "source": {"quote": value_clause, "clause": "1"},
                "why": "Callers rely on the public value.",
                "kind": "compat",
            }, {
                "id": "O2",
                "clause": "2",
                "obligation": "Keep the public value an integer.",
                "check": "tests/test_value.py",
                "depends_on": [],
                "files": ["target.py"],
                "source": {"quote": type_clause, "clause": "2"},
                "why": "Callers rely on the value's type.",
                "kind": "compat",
            }]),
            _step("obligations", op="list"),
            _step("read", path="target.py"),
        ],
    }
    repo = tmp_path / "repo"
    _write_repo(repo, {
        "target.py": b"VALUE = 1\n",
        "tests/test_value.py": b"from target import VALUE\ndef test_value():\n    assert VALUE == 1\n",
    })
    launcher = _write_launcher(tmp_path / "fixed-seed.py")
    profile = _write_profile(tmp_path / "checkpoint-profile.json")
    profile_data = json.loads(profile.read_text(encoding="utf-8"))
    profile_data.setdefault("switches", {}).update({
        "STATEFRAME_SPEC_OBLIGATIONS": "on",
        "STATEFRAME_SPEC_WITNESSES": "off",
    })
    profile.write_text(json.dumps(profile_data), encoding="utf-8")

    outcome = _run_interrupted(
        "tiny_site",
        repo,
        tmp_path / "run",
        launcher,
        profile,
        tmp_path / "home",
        completed_actions=2,
        checkpoint_sends=2,
        script_document=script,
        task=f"{value_clause}\n{type_clause}",
    )

    assert outcome.resumed_request == outcome.pending_request
    extraction_events = [
        event for event in measurement_events(outcome.run_dir)
        if event.get("kind") == "spec_obligations_extract"
    ]
    assert len(extraction_events) == 1
    checkpoint_events = [
        json.loads(line)
        for line in (outcome.run_dir / "checkpoints" / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(event.get("event") == "checkpoint_restored" for event in checkpoint_events)
    assert not (outcome.run_dir / "attempts" / "2").exists()
