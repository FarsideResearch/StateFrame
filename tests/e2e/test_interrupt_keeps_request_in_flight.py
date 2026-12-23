"""A stopped run must resume from its newest checkpoint and check the request that was in flight.

Place in tests/e2e/. Expected red on 9c743bee, see DEFECTS.md (D4).
"""
from __future__ import annotations

import signal
import time
from pathlib import Path

import pytest
from _timeouts import scaled
from barrier_endpoint import BarrierEndpoint
from e2e_support import read_json, start_cli, start_resume, tool_step
from process_signals import signal_run_owned

pytestmark = pytest.mark.host_sandbox


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM], ids=["ctrl-c", "kill"])
def test_stop_during_a_model_call_keeps_the_request_in_flight(
        tmp_path: Path, isolated_engine_python: Path, sent: signal.Signals) -> None:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text("VALUE = 1\n")
    (repo / "tests/test_app.py").write_text("import app\n\n\ndef test_value():\n    assert app.VALUE == 2\n")
    steps = [
        tool_step("read", {"path": "app.py"}),
        tool_step("str_replace", {"path": "app.py", "old_str": "VALUE = 1", "new_str": "VALUE = 2"}),
        tool_step("done", {"summary": "app.py sets VALUE to 2."}, required=False),
    ]
    run_dir = tmp_path / "run"
    with BarrierEndpoint(steps, {}, hold_parent_request=2, barrier_timeout=scaled(300)) as endpoint:
        with start_cli(isolated_engine_python, endpoint.url, repo, run_dir,
                       "Set VALUE in app.py to 2.", parallel="off") as process:
            while not endpoint.wait_for_requests("parent", 2, timeout=0.5):
                assert process.poll() is None, process.stdout_text + process.stderr_text
            signal_run_owned(run_dir, process, sent, deadline=time.monotonic() + scaled(60),
                             what="stop during a model call")
            assert process.wait() != 0
        in_flight = (run_dir / "wire/0002.request.json").read_bytes()
        assert not (run_dir / "wire/0002.response.json").exists()
        with start_resume(isolated_engine_python, endpoint.url, run_dir) as resumed:
            assert resumed.wait() == 0, resumed.stdout_text + resumed.stderr_text
    resume = read_json(run_dir / "spec.json")["resume"]
    assert resume.get("pending", {}).get("send") == 2, "the request in flight was recorded as failed"
    assert resume["checkpoint"]["sends"] == 1, "the newest checkpoint was not used"
    assert (run_dir / "wire/0002.request.json").read_bytes() == in_flight
