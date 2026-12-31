"""A continued run still shows the results of commands that ran before the stop."""
from __future__ import annotations

import json

import enginecheck
import pytest
from enginecheck.resume import _document, _engine_arguments, interrupt_in_flight
from kernel_recent_commands import FOOTER, HEADER, SWITCH
from test_jit_wire_delivery_e2e import _step
from test_resume_keeps_saved_work import FILES, FIRST, READ, SECOND, resume

from stateframe import profiles

pytestmark = pytest.mark.host_sandbox

PROBES = [_step("shell", command=f"echo probe-$(({number} + 4))-{name}") for name, number in (("one", 1), ("two", 2))]
RESULTS = ("probe-5-one", "probe-6-two")


def _block(request: bytes) -> str:
    text = request.decode()
    assert text.count(HEADER) <= 1
    return text.partition(HEADER)[2].partition(FOOTER)[0]


@pytest.mark.parametrize("checkpoint", ["on", "off"])
def test_earlier_results_survive_a_stop_and_go_with_the_next_edit(tmp_path, checkpoint):
    # A run takes this setting from its profile, not from the shell.
    settings = {**profiles.load(profiles.LOCAL), SWITCH: "on", "STATEFRAME_CHECKPOINT": checkpoint}
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": settings}))
    scenario = enginecheck.Scenario(
        files=FILES, task="Fix add and mul in pkg/core.py so the tests pass.", steps=[FIRST, *PROBES, READ],
        max_turns=10, cli_args=("--profile", str(profile)))
    repo, run = tmp_path / "case/repo", tmp_path / "case/run"
    enginecheck._write_repo(repo, scenario.files)
    environment = enginecheck._engine_environment(scenario.switches)
    interrupt_in_flight(_engine_arguments(scenario, repo, run, "{endpoint}"), environment, run,
                        _document(scenario.steps), stop_after=3, checkpoint_barrier=checkpoint == "on")
    stopped = [path.read_bytes() for path in enginecheck._request_paths(run)]
    # The newest result is still in its own tool message, so the block holds the earlier one.
    assert RESULTS[0] in _block(stopped[-1]) and RESULTS[1] not in _block(stopped[-1])

    trace = enginecheck.Trace([], [], [], 0, scenario.switches, run, repo)
    output = resume(trace, [READ, SECOND, _step("run_tests"), _step("done", summary="Both fixed.")], 10)

    sent = [path.read_bytes() for path in enginecheck._request_paths(run)]
    assert sent[:len(stopped)] == stopped, output[-3000:]
    after_read, after_edit = sent[len(stopped):len(stopped) + 2]
    assert all(result in _block(after_read) for result in RESULTS), output[-3000:]
    assert not _block(after_edit), "results from before an edit describe older code"
