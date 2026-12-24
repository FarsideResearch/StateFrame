"""The menu line never calls a tool unavailable that the engine would run, and never the reverse."""
from __future__ import annotations

import json

import pytest

from ._support import read_requests, run_case

pytestmark = pytest.mark.host_sandbox
MENU = "[Tool menu | this turn] callable now: "
PROFILES = {
    "r2hc3": (("--profile", "r2hc3"), [65536]),
    "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), [262144]),
}
# One harmless call per tool that a passing start can withhold.
CALLS = [
    ("grep", {"pattern": "VALUE"}),
    ("list_files", {"path": "."}),
    ("insert_before", {"path": "app.py", "target_ref": {}, "new_str": "# note\n"}),
    ("file_delete", {"path": "missing.py"}),
    ("file_move", {"source": "missing.py", "destination": "moved.py"}),
    ("read", {"path": "app.py"}),
]


def _menu(request: dict) -> tuple[set[str], set[str]]:
    """The names this request calls callable and unavailable."""
    listed = {tool["function"]["name"] for tool in request["tools"]}
    for message in request["messages"]:
        for line in str(message.get("content") or "").splitlines():
            if line.startswith(MENU):
                callable_now = set(line.removeprefix(MENU).split(".", 1)[0].split(", "))
                return callable_now, listed - callable_now
    return listed, set()


@pytest.mark.parametrize("profile", PROFILES)
def test_menu_line_agrees_with_what_the_engine_accepts(tmp_path, profile):
    flags, slots = PROFILES[profile]
    path = tmp_path / "menu.script.json"
    path.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": slots, "steps": [
        *({"tool": name, "arguments": arguments} for name, arguments in CALLS),
        {"tool": "done", "arguments": {"summary": "Checked the menu."}}]}))
    case = run_case(tmp_path, str(path), flags=flags,
                    env_overrides={"DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"})
    requests = read_requests(case.run_dir)
    assert len(requests) > len(CALLS), case.process.stdout + case.process.stderr
    withheld = 0
    for (name, _), asked, answered in zip(CALLS, requests, requests[1:]):
        callable_now, unavailable = _menu(asked)
        reply = [str(message.get("content")) for message in answered["messages"] if message["role"] == "tool"][-1]
        refused_by_menu = reply.startswith("[kernel-menu]")
        assert refused_by_menu == (name not in callable_now), (name, sorted(unavailable), reply[:200])
        withheld += refused_by_menu
    assert withheld, "no turn withheld a tool, so this run compared nothing"
