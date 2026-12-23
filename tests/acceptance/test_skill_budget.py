"""A loaded skill is in the request, or the request names it and says how to get it back."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ._support import read_requests, run_case
from .test_requested_tools_from_green import PROFILES
from .test_skills import skill_dir

pytestmark = pytest.mark.host_sandbox
LINE = "Verify app.py before changing its value.\n"


def _load(name: str) -> dict:
    return {"tool": "skill_load", "arguments": {"name": name}}


def _body(request: dict, name: str, body: str) -> bool:
    text = "\n".join(str(message.get("content") or "") for message in request["messages"])
    head = f"USER-PROVIDED SKILL INSTRUCTIONS: {name} (sha256 "
    if head not in text:
        return False
    assert body.strip() in text.split(head, 1)[1], f"the body of {name} is cut short"
    return True


def _named(request: dict, name: str) -> bool:
    return any(f"skill body {name} omitted for budget; call skill_load again" in str(message.get("content") or "")
               for message in request["messages"])


def _run(tmp_path: Path, profile: str, bodies: dict[str, str], steps: list[dict]) -> list[dict]:
    flags, slots = PROFILES[profile]
    selected = [value for name, body in bodies.items()
                for value in ("--skill", str(skill_dir(tmp_path, name=name, body=body)))]
    path = tmp_path / "budget.script.json"
    path.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": slots, "steps": [
        *steps, {"tool": "read", "arguments": {"path": "app.py"}},
        {"tool": "done", "arguments": {"summary": "Used the skills."}}]}))
    case = run_case(tmp_path, str(path), task="Change app.py and verify it.",
                    flags=(*flags, *selected, "--shell", "off"),
                    env_overrides={"STATEFRAME_PROMPT_BUDGET": "18000",
                                   "DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"})
    requests = read_requests(case.run_dir)
    assert len(requests) >= len(steps) + 2, case.process.stdout + case.process.stderr
    return requests


def _reply(request: dict) -> str:
    return [str(message.get("content")) for message in request["messages"] if message["role"] == "tool"][-1]


@pytest.mark.parametrize("profile", PROFILES)
def test_two_skills_that_do_not_fit_together_are_never_silently_dropped(tmp_path, profile):
    bodies = {name: LINE * 760 for name in ("edit-app", "audit-app")}
    first, one, two, swapped, later, *_ = _run(
        tmp_path, profile, bodies, [_load("edit-app"), _load("audit-app"), _load("edit-app")])

    def view(request):
        return {name: (_body(request, name, body), _named(request, name)) for name, body in bodies.items()}

    assert view(first) == {"edit-app": (False, False), "audit-app": (False, False)}
    assert view(one) == {"edit-app": (True, False), "audit-app": (False, False)}
    # The newer skill stays. The older one is named in the same request that drops it.
    assert view(two) == {"edit-app": (False, True), "audit-app": (True, False)}
    assert "Only one of these fits in a request" in json.dumps(two["messages"])
    # Loading it again brings it back and says what it costs.
    assert "skill edit-app loaded; it replaces audit-app" in _reply(swapped)
    assert view(swapped) == view(later) == {"edit-app": (True, False), "audit-app": (False, True)}


@pytest.mark.parametrize("profile", PROFILES)
def test_two_skills_that_fit_together_stay_without_a_notice(tmp_path, profile):
    bodies = {name: LINE * 20 for name in ("edit-app", "audit-app")}
    requests = _run(tmp_path, profile, bodies, [_load("edit-app"), _load("audit-app")])
    for request in requests[2:4]:
        assert all(_body(request, name, body) and not _named(request, name) for name, body in bodies.items())
    assert "Skills omitted" not in json.dumps(requests)
