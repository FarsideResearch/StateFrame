"""Stopping a run while the model is answering leaves that request in flight on both profiles.

A resume then restores the newest checkpoint and compares the rebuilt request with the recorded
one. Nothing the run started survives the stop.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import signal
import time
from pathlib import Path

import pytest
from _timeouts import scaled
from barrier_endpoint import BarrierEndpoint
from e2e_support import (
    ROOT,
    _clean_environment,
    _engine_lock_holder,
    read_json,
    start_cli,
    start_resume,
    tool_step,
)
from engine_run import start_monitored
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
            if not Path(str(path).replace(".request.json", ".response.json")).exists()
            and not Path(str(path).replace(".request.json", ".error.txt")).exists()]


def _stop_in_flight(tmp_path: Path, python: Path, endpoint: BarrierEndpoint, *, profile: str,
                    sent: signal.Signals, held: int, failed: tuple[str, ...] = ()) -> tuple[Path, Path, bytes, int | None]:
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
    assert tuple(sorted(path.name for path in run_dir.rglob("*.error.txt"))) == failed, "other requests failed"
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


# Stops a resume whose engine has just refused its checkpoint. The signals are real; only their moment is fixed.
STOP_AFTER_REFUSAL = """
import os, runpy, signal, sys, time
from pathlib import Path
from stateframe import runner, storage_gc
run, mark, sent, where = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
drive = runner.drive

def stop(number, moment):
    with mark.open("a") as stream:
        stream.write(moment + "\\n")
    os.kill(os.getpid(), number)
    time.sleep(60)

def driven(*args, **kwargs):
    code = drive(*args, **kwargs)
    if (run / "checkpoint-refused.json").is_file():
        stop(signal.SIGINT if where == "packing" else sent, "engine")
    return code

def packed(*args, **kwargs):
    if where == "packing":
        stop(sent, "packing")

runner.drive, storage_gc.seal_measurements = driven, packed
sys.argv = ["stateframe", *sys.argv[5:]]
runpy.run_module("stateframe", run_name="__main__")
"""


class DroppingEndpoint(BarrierEndpoint):
    """Closes the connection once, instead of answering, when ``drop_after`` requests have arrived."""

    drop_after: int | None = None

    def _arrive_and_wait(self, marker: str) -> tuple[int, float]:
        with self._condition:
            drop = self._arrivals[marker] == self.drop_after
            if drop:
                self.drop_after = None
        if drop:
            raise RuntimeError("the script drops this connection")
        return super()._arrive_and_wait(marker)


def test_an_answer_after_a_failed_request_and_a_resume_is_kept(
        tmp_path: Path, isolated_engine_python: Path) -> None:
    """A failed request keeps its number, so the same request has another number in the resumed attempt."""
    with DroppingEndpoint(STEPS, {}, hold_parent_request=2, barrier_timeout=scaled(600)) as endpoint:
        endpoint.drop_after = 1
        run_dir, in_flight, _, newest = _stop_in_flight(
            tmp_path, isolated_engine_python, endpoint, profile="r2hc3", sent=signal.SIGTERM, held=2,
            failed=("0002.error.txt",))
        assert (in_flight.name, newest) == ("0003.request.json", 1)

        # The second attempt gets the answer with the edit and is stopped during the request after it.
        endpoint.hold_parent_request = 4
        with start_resume(isolated_engine_python, endpoint.url, run_dir) as resumed:
            while not endpoint.wait_for_requests("parent", 4, timeout=0.5):
                assert resumed.poll() is None, resumed.stdout_text + resumed.stderr_text
            signal_run_owned(run_dir, resumed, signal.SIGTERM, deadline=time.monotonic() + scaled(120),
                             what="stop of the resumed run", require_checkpoint_saved=False)
            assert resumed.wait() != 0
        assert '"kind":"checkpoint_verified"' in (run_dir / "engine.log").read_text()
        assert [path.name for path in _unanswered(run_dir)] == ["0003.request.json"]

        code, output = _resume(isolated_engine_python, endpoint, run_dir)
        assert code == 0, output[-4000:]
    resume = read_json(run_dir / "spec.json")["resume"]
    assert Path(resume["previous_attempt"]) == run_dir / "attempts/2"
    assert "checkpoint_refused" not in resume and len(resume["tape"]) == 2
    assert (run_dir / "workspace/app.py").read_text() == "VALUE = 2\n"


def _resume_stopped_after_refusal(python: Path, endpoint: BarrierEndpoint, run_dir: Path, mark: Path,
                                  sent: signal.Signals, where: str) -> tuple[int, str]:
    with start_monitored(
            [str(python), "-I", "-c", STOP_AFTER_REFUSAL, str(run_dir), str(mark), str(int(sent)), where,
             "resume", str(run_dir), "--endpoint", endpoint.url, "--model", "scripted", "--keep-checkpoints", "--json"],
            cwd=ROOT, env=_clean_environment(home=run_dir.parent / "home"), run_dir=run_dir,
            expected_seconds=900, step="resume stopped after a refused checkpoint") as stopped:
        code = stopped.wait()
        return code, stopped.stdout_text + stopped.stderr_text


def _record_second_request(attempt: Path, old: bytes, new: bytes) -> None:
    """Put other bytes in the place of the second request, and their digest into its send record."""
    request, sends = attempt / "wire/0002.request.json", attempt / "sends.jsonl"
    assert request.read_bytes() == old
    before, after = (hashlib.sha256(data).hexdigest() for data in (old, new))
    text = sends.read_text()
    assert text.count(before) == 1
    request.write_bytes(new)
    sends.write_text(text.replace(before, after))


def _assert_replayed_from_the_first_attempt(run_dir: Path, *, exchanges: int) -> None:
    resume = read_json(run_dir / "spec.json")["resume"]
    assert "checkpoint" not in resume, "the refused checkpoint was used again"
    assert Path(resume["previous_attempt"]) == run_dir / "attempts/1"
    assert "refused its checkpoint" in resume["checkpoint_refused"]
    assert [Path(item["request"]).parent for item in resume["tape"]] == [run_dir / "attempts/1/wire"] * exchanges
    assert read_json(run_dir / "summary.json")["resume"]["replayed"] == exchanges
    assert '"kind":"checkpoint_verified"' not in (run_dir / "engine.log").read_text()


@pytest.mark.parametrize("where", ["engine", "packing"])
@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM, signal.SIGKILL], ids=["ctrl-c", "term", "kill"])
def test_a_stop_after_a_refused_checkpoint_sends_nothing_more(
        tmp_path: Path, isolated_engine_python: Path, sent: signal.Signals, where: str) -> None:
    """The replay after a refused checkpoint goes on with model calls, so a stopped resume must not start it."""
    mark = tmp_path / "stops"
    with BarrierEndpoint(STEPS, {}, hold_parent_request=2, barrier_timeout=scaled(600)) as endpoint:
        run_dir, in_flight, recorded, _ = _stop_in_flight(
            tmp_path, isolated_engine_python, endpoint, profile="r2hc3", sent=signal.SIGTERM, held=2)
        in_flight.write_bytes(recorded.replace(b"Set VALUE in app.py to 2.", b"Set VALUE in app.py to 3."))
        before = len(endpoint.requests)
        code, output = _resume_stopped_after_refusal(isolated_engine_python, endpoint, run_dir, mark, sent, where)
        assert mark.read_text().split() == (["engine"] if where == "engine" else ["engine", "packing"]), output[-4000:]
        assert code == (-signal.SIGKILL if sent == signal.SIGKILL else 130), output[-4000:]
        assert "falling back to replaying" not in output
        assert len(endpoint.requests) == before, "the stopped resume sent a request"
        assert not (run_dir / "attempts/2").exists()

        code, output = _resume(isolated_engine_python, endpoint, run_dir)
        assert code == 0, output[-4000:]
    _assert_replayed_from_the_first_attempt(run_dir, exchanges=1)
    assert (run_dir / "workspace/app.py").read_text() == "VALUE = 2\n"


def test_edits_after_a_refused_checkpoint_are_in_the_continued_run(
        tmp_path: Path, isolated_engine_python: Path) -> None:
    """The answer with the edit came after the checkpoint, so only a replay of the first attempt has it."""
    with BarrierEndpoint(STEPS, {}, hold_parent_request=3, barrier_timeout=scaled(600)) as endpoint:
        run_dir, _, _, _ = _stop_in_flight(
            tmp_path, isolated_engine_python, endpoint, profile="r2hc3", sent=signal.SIGTERM, held=3)
        for saved in (run_dir / "checkpoints").glob("*/checkpoint.json"):
            if read_json(saved)["sends"] > 1:
                shutil.rmtree(saved.parent)
        recorded = (run_dir / "wire/0002.request.json").read_bytes()
        planted = recorded.replace(b"Set VALUE in app.py to 2.", b"Set VALUE in app.py to 3.")
        assert planted != recorded
        _record_second_request(run_dir, recorded, planted)
        before = len(endpoint.requests)
        code, output = _resume_stopped_after_refusal(
            isolated_engine_python, endpoint, run_dir, tmp_path / "stops", signal.SIGINT, "engine")
        assert code == 130, output[-4000:]
        assert read_json(run_dir / "checkpoint-refused.json")["send"] == 2
        assert len(endpoint.requests) == before
        # The recording was right all along; the difference stood for a checkpoint that restores a wrong state.
        _record_second_request(run_dir / "attempts/1", planted, recorded)

        code, output = _resume(isolated_engine_python, endpoint, run_dir)
        assert code == 0, output[-4000:]
    _assert_replayed_from_the_first_attempt(run_dir, exchanges=2)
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
