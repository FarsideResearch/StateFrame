"""Every command of a reply with several calls has its result in the next request, once."""
from __future__ import annotations

import json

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
    profile,  # noqa: F401 - the fixture gives the hosted profile its large slot
    shell,
)

from stateframe import profiles

pytestmark = pytest.mark.host_sandbox

# The output differs from the command, so finding it proves that the result is there.
FIRST, SECOND = shell("echo first-$((40+2))"), shell("echo second-$((40+2))")


@pytest.mark.parametrize("calls,in_lines", [
    ((FIRST, SECOND, LAST_READ), ["first-42", "second-42"]),
    ((FIRST, LAST_READ, SECOND), ["first-42"]),  # the last call keeps its own tool message
], ids=["read_last", "command_last"])
def test_each_command_of_a_reply_is_shown_once_in_the_next_request(tmp_path, profile, calls, in_lines):  # noqa: F811
    if profile == profiles.LOCAL:  # the local profile ships with the setting off
        settings = {**profiles.load(profiles.LOCAL), SWITCH: "on"}
        profile = tmp_path / "profile.json"
        profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": settings}))
    plan = Scenario(files=FILES, task=TASK, max_turns=6, cli_args=("--profile", str(profile), *CLI),
                    steps=[READS, batch(*calls), LAST_READ, LAST_READ])
    requests = [json.dumps(request["messages"]) for request in run(plan, tmp_path / "case").request_json]
    after, later = requests[2:4]
    lines = after.partition("call_result=")[2].partition("[/EVIDENCEPIN]")[0]
    assert [word for word in ("first-42", "second-42") if word in lines] == in_lines
    # Once a newer reply exists, the block of recent commands takes over.
    block = later.partition(HEADER)[2].partition(FOOTER)[0]
    assert "first-42" in block and "second-42" in block
    for word in ("first-42", "second-42"):
        assert (after.count(word), later.count(word)) == (1, 1), word
