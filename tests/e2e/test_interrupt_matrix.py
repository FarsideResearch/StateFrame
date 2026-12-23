"""Stopping a run while the model is answering leaves that request in flight on both profiles.

A resume then restores the newest checkpoint and compares the rebuilt request with the recorded
one. Nothing the run started survives the stop.
"""
from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import pytest
from _timeouts import scaled
from barrier_endpoint import BarrierEndpoint
from e2e_support import (
    _engine_lock_holder,
    read_json,
    start_cli,
    start_resume,
    tool_step,
)
from process_signals import signal_run_owned

pytestmark = pytest.mark.host_sandbox

STOPS = {"ctrl-c": signal.SIGINT, "term": signal.SIGTERM, "kill": signal.SIGKILL}
STEPS = [
    tool_step("read", {"path": "app.py"}),
    tool_step("str_replace", {"path": "app.py", "old_str": "VALUE = 1", "new_str": "VALUE = 2"}),
    tool_step("done", {"summary": "app.py sets VALUE to 2."}, required=False),
]


def _started(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]
    except (OSError, IndexError):
        return None


def _family(root: int) -> dict[int, str]:
    """Every live process below ``root``, with its start time, so a reused pid is not mistaken for it."""
    parents = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                parents[int(name)] = int(Path(f"/proc/{name}/stat").read_text().rpartition(")")[2].split()[1])
            except (OSError, IndexError, ValueError):
                continue
    family, frontier = {}, [root]
    while frontier:
        parent = frontier.pop()
        for pid, above in parents.items():
            if above == parent and pid not in family and (started := _started(pid)) is not None:
                family[pid] = started
                frontier.append(pid)
    return family


def _assert_none_left(family: dict[int, str]) -> None:
    deadline = time.monotonic() + scaled(60)
    while True:
        left = [pid for pid, started in family.items() if _started(pid) == started]
        if not left:
            return
        assert time.monotonic() < deadline, f"processes survived the stop: {left}"
        time.sleep(0.2)


def _unanswered(run_dir: Path) -> list[Path]:
    wire = run_dir / "wire"
    return [path for path in sorted(wire.glob("*.request.json"))
            if not Path(str(path).replace(".request.json", ".response.json")).exists()]


def _stop_in_flight(tmp_path: Path, python: Path, endpoint: BarrierEndpoint, *, profile: str,
                    sent: signal.Signals, held: int) -> tuple[Path, Path, bytes, int | None]:
    """Run until parent request ``held`` is waiting for its answer, stop the run, and check what is left."""
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text("VALUE = 1\n")
    (repo / "tests/test_app.py").write_text("import app\n\n\ndef test_value():\n    assert app.VALUE == 2\n")
    run_dir = tmp_path / "run"
    with start_cli(python, endpoint.url, repo, run_dir, "Set VALUE in app.py to 2.", parallel="off",
                   profile=profile) as process:
        while not endpoint.wait_for_requests("parent", held, timeout=0.5):
            assert process.poll() is None, process.stdout_text + process.stderr_text
        family = _family(process.pid)
        assert family, "the run had no engine process to stop"
        signal_run_owned(run_dir, process, sent, deadline=time.monotonic() + scaled(120),
                         what="stop during a model call", require_checkpoint_saved=held > 1)
        assert process.wait() != 0
    _assert_none_left(family)
    deadline = time.monotonic() + scaled(60)
    while _engine_lock_holder(run_dir) is not None:
        assert time.monotonic() < deadline, "the engine lock was still held after the stop"
        time.sleep(0.2)
    assert not list(run_dir.rglob("*.error.txt")), "the request in flight was recorded as failed"
    in_flight, = _unanswered(run_dir)
    saved = [read_json(path)["sends"] for path in (run_dir / "checkpoints").glob("*/checkpoint.json")]
    return run_dir, in_flight, in_flight.read_bytes(), max(saved, default=None)


def _resume(python: Path, endpoint: BarrierEndpoint, run_dir: Path) -> tuple[int, str]:
    # The stopped run's request stays held: releasing it would spend the script step the resume needs.
    with start_resume(python, endpoint.url, run_dir) as resumed:
        code = resumed.wait()
        return code, resumed.stdout_text + resumed.stderr_text


@pytest.mark.parametrize("held", [1, 2], ids=["first-request", "later-request"])
@pytest.mark.parametrize("stop", sorted(STOPS))
@pytest.mark.parametrize("profile", ["r2hc3", "hosted"])
def test_a_stopped_request_stays_in_flight_and_resume_checks_it(
        tmp_path: Path, isolated_engine_python: Path, profile: str, stop: str, held: int) -> None:
    # The hosted profile asks the server for a 262,144-token slot.
    context = 262_144 if profile == "hosted" else 65_536
    with BarrierEndpoint(STEPS, {}, hold_parent_request=held, slot_context=context,
                         barrier_timeout=scaled(600)) as endpoint:
        run_dir, in_flight, recorded, newest = _stop_in_flight(
            tmp_path, isolated_engine_python, endpoint, profile=profile, sent=STOPS[stop], held=held)
        code, output = _resume(isolated_engine_python, endpoint, run_dir)
        assert code == 0, output[-4000:]
    resume = read_json(run_dir / "spec.json")["resume"]
    number = int(in_flight.name.split(".")[0])
    assert resume.get("pending", {}).get("send") == number, "the request in flight was not carried to the resume"
    if newest is not None:
        assert resume["checkpoint"]["sends"] == newest, "the newest checkpoint was not used"
    assert (run_dir / "wire" / in_flight.name).read_bytes() == recorded
    assert not (run_dir / "resume-divergence.json").exists()
    assert (run_dir / "workspace/app.py").read_text() == "VALUE = 2\n"


def test_a_planted_difference_in_the_request_in_flight_is_caught(
        tmp_path: Path, isolated_engine_python: Path) -> None:
    with BarrierEndpoint(STEPS, {}, hold_parent_request=2, barrier_timeout=scaled(600)) as endpoint:
        run_dir, in_flight, recorded, _ = _stop_in_flight(
            tmp_path, isolated_engine_python, endpoint, profile="r2hc3", sent=signal.SIGTERM, held=2)
        planted = recorded.replace(b"Set VALUE in app.py to 2.", b"Set VALUE in app.py to 3.")
        assert planted != recorded
        in_flight.write_bytes(planted)
        code, output = _resume(isolated_engine_python, endpoint, run_dir)
        assert code == 0, output[-4000:]
    # The checkpoint restore sees the mismatch and is refused; the replay that follows records it
    # as well and goes on live with the request the engine really builds.
    refusal = read_json(run_dir / "attempts/2/checkpoint-refused.json")
    assert (refusal["error"], refusal["send"]) == ("CheckpointUnfaithful", 2), refusal
    divergence = read_json(run_dir / "resume-divergence.json")
    assert divergence["recorded_send"] == 2 and divergence["recorded_digest"] != divergence["replayed_digest"]
    resume = read_json(run_dir / "spec.json")["resume"]
    assert resume["checkpoint_refused"].startswith("CheckpointUnfaithful") and "checkpoint" not in resume
    assert (run_dir / "wire/0002.request.json").read_bytes() == recorded, output[-4000:]
    assert (run_dir / "workspace/app.py").read_text() == "VALUE = 2\n"


def test_a_run_folder_with_the_old_failed_record_still_resumes(
        tmp_path: Path, isolated_engine_python: Path) -> None:
    """Earlier releases wrote the stopped request as failed; such a folder resumes by replay as it did."""
    with BarrierEndpoint(STEPS, {}, hold_parent_request=2, barrier_timeout=scaled(600)) as endpoint:
        run_dir, in_flight, _, _ = _stop_in_flight(
            tmp_path, isolated_engine_python, endpoint, profile="r2hc3", sent=signal.SIGTERM, held=2)
        Path(str(in_flight).replace(".request.json", ".error.txt")).write_bytes(b"BoundedTransportError\n")
        code, output = _resume(isolated_engine_python, endpoint, run_dir)
        assert code == 0, output[-4000:]
    resume = read_json(run_dir / "spec.json")["resume"]
    assert "pending" not in resume and "checkpoint" not in resume
    assert (run_dir / "workspace/app.py").read_text() == "VALUE = 2\n"
