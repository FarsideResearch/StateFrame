"""The block of earlier command results never shows a result from before a change, in whole runs."""
from __future__ import annotations

import re

import pytest
from enginecheck import Scenario, run
from kernel_recent_commands import FOOTER, HEADER, SWITCH
from test_batch_shell_engine import (
    CLI,
    FILES,
    LAST_READ,
    READS,
    TASK,
    batch,
    call,
    shell,
)
from test_batch_shell_engine import profile as shipped_profile  # noqa: F401 - a fixture

from stateframe import profiles

pytestmark = pytest.mark.host_sandbox


@pytest.fixture
def profile(shipped_profile, tmp_path) -> str:  # noqa: F811 - the local profile leaves the setting off
    import json

    if shipped_profile == "hosted":
        return shipped_profile
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"schema": "stateframe-product-profile/1",
                                "switches": {**profiles.load(profiles.LOCAL), SWITCH: "on"}}))
    return str(path)


def blocks(tmp_path, profile, *steps) -> list[str]:
    calls = sum(1 + len(step.get("also", ())) for step in steps)
    trace = run(Scenario(files=FILES, task=TASK, steps=[READS, *steps], max_turns=calls + 2,
                         cli_args=("--profile", profile, *CLI)), tmp_path / "case")
    texts = ["\n".join(str(message["content"]) for message in request["messages"]) for request in trace.request_json]
    return [text.partition(HEADER)[2].partition(FOOTER)[0] for text in texts]


def say(word: str, **arguments) -> dict:
    return shell(f"echo {word}-$((40+2))", **arguments)


def test_a_command_that_prints_a_file_and_changes_it_is_not_shown_later(tmp_path, profile):
    change = shell("cat pkg/alpha.py; sed -i 's/ALPHA = 1/ALPHA = 2/' pkg/alpha.py")
    shown = blocks(tmp_path, profile, say("early"), change, say("late"), LAST_READ)
    assert "early-42" not in "".join(shown[3:]) and not re.search(r"^ALPHA = 1$", "".join(shown), re.MULTILINE)
    assert "late-42" in shown[4] + shown[5]


def test_an_old_test_file_is_not_shown_after_the_tests_changed(tmp_path, profile):
    printed = shell("cat tests/test_pkg.py; echo old-$((40+2))")
    change = shell("printf '\\n\\ndef test_more():\\n    assert True\\n' >> tests/test_pkg.py")
    shown = blocks(tmp_path, profile, printed, LAST_READ, change, LAST_READ)
    assert "old-42" in shown[3]
    assert "old-42" not in "".join(shown[4:])


def test_equal_results_jobs_time_limits_and_marker_lines(tmp_path, profile):
    marker = shell(f"echo '{FOOTER}'; echo after-$((40+2))")
    steps = [batch(say("same"), say("same"), marker, shell("echo begun-$((40+2)); sleep 20", timeout_seconds=2)),
             say("job", background=True), call("read", path="pkg/beta.py")]
    shown = blocks(tmp_path, profile, *steps)
    last = shown[4]
    assert last.count("same-42") == 1 and "after-42" in last
    assert "started job" not in last
    assert re.search(r"exit timeout\nbegun-42", last)
