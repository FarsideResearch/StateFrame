"""Resume equivalence for model-free engine runs.

A run interrupted after turn k and resumed in a fresh process must send, as its first provider request, the request
an uninterrupted run sent at turn k+1. Differences fail unless their JSON pointer is declared volatile by the caller.

Prior art: tests/test_checkpoint_b_resume_fidelity.py:83 (holds a scripted reply open to interrupt the run) and :428
(resume in a new process). The engine's clean stop is SIGTERM: src/stateframe/runner.py:3907 Terminated ("stop like
Ctrl-C ... so the run can be resumed"). An HTTP refusal instead stops the engine with HARNESS_CONTRACT, which resume
refuses. Replay serves turns 1..k from the tape on resume (src/stateframe/replay_tape.py:403 Replayer), so the
resumed endpoint only answers turns after k.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

from enginecheck import (
    HarnessError,
    Scenario,
    _engine_environment,
    _post_run_failure,
    _request_paths,
    _write_repo,
    run,
)
from engine_run import run_monitored
from fixtures.process_signals import signal_run_owned
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, serve

_ENGINE_TIMEOUT_SECONDS = 600
_HOLD_SECONDS = 300
_PENDING_WAIT_SECONDS = 120
# A wait on the engine fails only after this long with no evidence that the run is moving.
_IDLE_SECONDS = 120
_CPU_EVIDENCE_SECONDS = 1.0
_VALUE_CHARS = 200
_MASK = "<masked>"
_ABSENT = object()
_MISSING = object()


class ResumeDivergence(AssertionError):
    """A resumed run did not send the request the uninterrupted run sent at the same turn."""


class _HoldAfterTurns(Script):
    """Answers the first `turns` requests, then holds turn turns+1 open until the driver has stopped the engine."""

    def __init__(self, document: dict, turns: int) -> None:
        super().__init__(document)
        self._turns = turns
        self._answered = 0
        self.held = threading.Event()
        self.release = threading.Event()

    def next_call(self, offered: list[str]) -> dict:
        if self._answered >= self._turns:
            self.held.set()
            if not self.release.wait(_HOLD_SECONDS):
                raise TimeoutError("driver never released the held turn")
            raise ScriptStepUnavailable(f"scripted interrupt before turn {self._turns + 1}")
        step = super().next_call(offered)
        self._answered += 1
        return step


class _HoldReply:
    """Mixin for any Script: answers `turns` main steps, then holds the next reply until released.

    Steps a Script subclass serves from elsewhere (side calls with their own cursor) do not move
    `position`, so they are answered as usual and never trip the hold.
    """

    def arm(self, turns: int) -> None:
        self._hold_after = turns
        self.held = threading.Event()
        self.release = threading.Event()

    def next_call(self, offered: list[str]) -> dict:
        before = self.position
        step = super().next_call(offered)
        if before >= self._hold_after and self.position > before:
            self.held.set()
            if not self.release.wait(_HOLD_SECONDS):
                raise TimeoutError("driver never released the held turn")
            raise ScriptStepUnavailable(f"scripted interrupt before turn {self._hold_after + 1}")
        return step


def _session_cpu_seconds(session: int) -> float | None:
    """CPU time used so far by every process of one session; None where /proc is not available."""
    try:
        entries = [name for name in os.listdir("/proc") if name.isdigit()]
        ticks_per_second = os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError):
        return None
    ticks = 0
    for name in entries:
        try:
            fields = Path("/proc", name, "stat").read_text().rpartition(")")[2].split()
            if int(fields[3]) == session:
                ticks += int(fields[11]) + int(fields[12])
        except (OSError, ValueError, IndexError):
            continue  # the process ended between the listing and the read
    return ticks / ticks_per_second


class _Progress:
    """Waits that follow evidence of progress instead of a fixed number of seconds.

    Evidence is growth of the run's own records (requests on the wire, engine log, send and
    checkpoint logs) or at least a second of CPU time used by the engine's session. A busy host
    slows a run down without stopping it; a wait fails only when nothing moved for _IDLE_SECONDS
    or the engine exited.
    """

    _RECORDS = ("engine.log", "sends.jsonl", "send-starts.jsonl", "tool-tape.jsonl", "checkpoints/events.jsonl")

    def __init__(self, run_dir: Path, engine: subprocess.Popen) -> None:
        self._run_dir = run_dir
        self._engine = engine
        self._cpu = _session_cpu_seconds(engine.pid)
        self._cpu_read = time.monotonic()

    def _records(self) -> tuple[int, ...]:
        sizes = []
        for name in self._RECORDS:
            try:
                sizes.append((self._run_dir / name).stat().st_size)
            except OSError:
                sizes.append(-1)
        try:
            sizes.append(len(os.listdir(self._run_dir / "wire")))
        except OSError:
            sizes.append(-1)
        return tuple(sizes)

    def _cpu_moved(self) -> bool:
        now = time.monotonic()
        if now - self._cpu_read < 1.0:
            return False
        self._cpu_read = now
        used = _session_cpu_seconds(self._engine.pid)
        if used is None or self._cpu is None or used - self._cpu < _CPU_EVIDENCE_SECONDS:
            return False
        self._cpu = used
        return True

    def wait(self, done: Callable[[], bool], what: str) -> None:
        records, last_evidence = self._records(), time.monotonic()
        while not done():
            if self._engine.poll() is not None:
                raise HarnessError(f"engine exited with {self._engine.returncode} before {what}")
            current = self._records()
            if current != records or self._cpu_moved():
                records, last_evidence = current, time.monotonic()
            elif time.monotonic() - last_evidence > _IDLE_SECONDS:
                raise HarnessError(f"{what}: no new records and no CPU use for {_IDLE_SECONDS}s "
                                   f"(records {dict(zip((*self._RECORDS, 'wire'), records))})")
            time.sleep(0.05)


def _checkpoint_settled(run_dir: Path) -> bool:
    """A checkpoint save finished, or failed for good, so the checkpoint barrier answers at once."""
    try:
        events = (run_dir / "checkpoints" / "events.jsonl").read_bytes()
    except OSError:
        return False
    return any(marker in events for marker in (b'"checkpoint_saved"', b'"checkpoint_failed"',
                                               b'"checkpoint_disabled"'))


def interrupt_in_flight(arguments: Sequence[str], environment: dict[str, str], run_dir: Path, document: dict,
                        *, stop_after: int, script_class: type[Script] = Script,
                        checkpoint_barrier: bool = True) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    """Start a run and stop it with SIGTERM while the reply to main step stop_after+1 is in flight.

    `arguments` must point the run at http://127.0.0.1:{port}/v1 through the literal "{endpoint}".
    Returns the stopped process and the script steps it has not been given: what a resume needs.
    Every wait follows the run's progress, so a slow host cannot fail it and a stuck run still does.
    Pass checkpoint_barrier=False for a run that saves no checkpoints.
    """
    if stop_after < 1:
        raise ValueError("stop_after must be at least 1")
    held = type("Held" + script_class.__name__, (_HoldReply, script_class), {})(document)
    held.arm(stop_after)
    endpoint = serve(held)
    url = f"http://127.0.0.1:{endpoint.server_port}/v1"
    engine = subprocess.Popen([argument.replace("{endpoint}", url) for argument in arguments], env=environment,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        progress = _Progress(run_dir, engine)
        try:
            progress.wait(held.held.is_set, f"the engine sent turn {stop_after + 1}")
            if checkpoint_barrier:
                # Interrupt only after the run's checkpoint writer has saved.
                progress.wait(lambda: _checkpoint_settled(run_dir), "the first checkpoint save")
        except HarnessError:
            if engine.poll() is None:
                signal_run_owned(run_dir, engine, signal.SIGKILL, deadline=time.monotonic(),
                                 what="stuck run cleanup", require_checkpoint_saved=False)
            raise
        signal_run_owned(run_dir, engine, signal.SIGTERM, deadline=time.monotonic() + _PENDING_WAIT_SECONDS,
                         what=f"interrupt after turn {stop_after}", require_checkpoint_saved=checkpoint_barrier)
    finally:
        held.release.set()
        endpoint.shutdown()
        endpoint.server_close()
    try:
        out, err = engine.communicate(timeout=_ENGINE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as error:
        signal_run_owned(run_dir, engine, signal.SIGKILL, deadline=time.monotonic(), what="stuck interrupt",
                         require_checkpoint_saved=False)
        engine.communicate()
        raise HarnessError("interrupted engine did not stop after SIGTERM") from error
    side = getattr(held, "side", None)
    remaining = [*(side.steps[side.position:] if side is not None else ()), *held.steps[stop_after:]]
    return subprocess.CompletedProcess(engine.args, engine.returncode, out, err), remaining


def _pointer_parts(pointer: str) -> list[str]:
    if not pointer.startswith("/"):
        raise ValueError(f"volatile path must be a JSON pointer starting with '/': {pointer!r}")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def _step(node: object, part: str) -> object:
    if isinstance(node, dict) and part in node:
        return node[part]
    if isinstance(node, list) and part.isdigit() and int(part) < len(node):
        return node[int(part)]
    return _MISSING


def _leaf(document: object, pointer: str) -> object:
    node: object = document
    for part in _pointer_parts(pointer):
        node = _step(node, part)
    return node


def _mask(document: object, pointers: Sequence[str]) -> None:
    """Replace each present pointer's value with a sentinel. Absent pointers are skipped here, not hidden."""
    for pointer in pointers:
        parts = _pointer_parts(pointer)
        parent: object = document
        for part in parts[:-1]:
            parent = _step(parent, part)
        if parent is _MISSING or _step(parent, parts[-1]) is _MISSING:
            continue
        if isinstance(parent, dict):
            parent[parts[-1]] = _MASK
        else:
            parent[int(parts[-1])] = _MASK  # type: ignore[index]


def _show(value: object) -> str:
    text = "<absent>" if value is _ABSENT else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= _VALUE_CHARS else text[:_VALUE_CHARS] + "...(truncated)"


def _first_difference(left: object, right: object, path: str = "") -> tuple[str, object, object] | None:
    """First differing JSON path (pointer form, sorted keys) with both values, or None when equal."""
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            child = f"{path}/{key.replace('~', '~0').replace('/', '~1')}"
            if key not in left or key not in right:
                return child, left.get(key, _ABSENT), right.get(key, _ABSENT)
            found = _first_difference(left[key], right[key], child)
            if found is not None:
                return found
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return path or "/", f"length {len(left)}", f"length {len(right)}"
        for index, (a, b) in enumerate(zip(left, right)):
            found = _first_difference(a, b, f"{path}/{index}")
            if found is not None:
                return found
        return None
    if type(left) is not type(right) or left != right:
        return path or "/", left, right
    return None


def _byte_difference(expected: bytes, actual: bytes) -> str:
    """First differing byte offset with a short window of both sides."""
    limit = min(len(expected), len(actual))
    offset = next((i for i in range(limit) if expected[i] != actual[i]), limit)
    lo, hi = max(0, offset - 40), offset + 40
    return (f"first differing byte offset {offset} (expected {len(expected)} bytes, actual {len(actual)}): "
            f"expected {expected[lo:hi]!r} vs actual {actual[lo:hi]!r}")


def check_resume(uninterrupted: Sequence[bytes], resumed: Sequence[bytes], *, stop_after: int,
                 allowed_volatile: Sequence[str] = ()) -> str:
    """Compare the first post-resume request bytes with the uninterrupted turn stop_after+1 request bytes.

    Returns "byte-equal", or "json-equal-after-mask" when the bodies differ in bytes but are JSON-equal once the
    declared allowed_volatile pointers are masked. Raises ResumeDivergence otherwise: a JSON path diff when the
    parsed bodies differ, or a byte-level diff when they are JSON-equal but no volatile path was declared.
    """
    if stop_after < 1:
        raise ValueError("stop_after must be at least 1")
    for pointer in allowed_volatile:
        _pointer_parts(pointer)
    if len(uninterrupted) <= stop_after:
        raise HarnessError(f"uninterrupted run sent {len(uninterrupted)} requests; need more than {stop_after}")
    turn = stop_after + 1
    if not resumed:
        raise ResumeDivergence(f"resume sent no provider request; expected the turn {turn} request")
    expected, actual = uninterrupted[stop_after], resumed[0]
    if expected == actual:
        return "byte-equal"
    try:
        left = json.loads(expected.decode("utf-8"))
        right = json.loads(actual.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ResumeDivergence(f"turn {turn} request bytes differ and are not JSON; "
                               f"{_byte_difference(expected, actual)}") from None
    for pointer in allowed_volatile:
        if _leaf(left, pointer) is _MISSING:
            raise ValueError(f"volatile path {pointer!r} is not present in the expected request")
    _mask(left, allowed_volatile)
    _mask(right, allowed_volatile)
    found = _first_difference(left, right)
    if found is not None:
        path, a, b = found
        raise ResumeDivergence(f"turn {turn} request differs after resume at {path}: "
                               f"expected {_show(a)} vs actual {_show(b)}; {_byte_difference(expected, actual)}")
    if allowed_volatile:
        return "json-equal-after-mask"
    raise ResumeDivergence(f"turn {turn} request is JSON-equal but not byte-equal with no volatile path declared; "
                           f"{_byte_difference(expected, actual)}")


def _engine_arguments(scenario: Scenario, repo: Path, run_dir: Path, url: str) -> list[str]:
    # Mirrors the run() argument list in tests/enginecheck/__init__.py; keep the two in step.
    return [
        sys.executable, "-m", "stateframe", "run",
        "--repo", str(repo), "--task", scenario.task,
        "--profile", "r2hc3", "--endpoint", url,
        "--model", "scripted", "--run-dir", str(run_dir), "--quiet", "--json",
        "--max-turns", str(scenario.max_turns), "--test-python", sys.executable,
        *scenario.cli_args,
    ]


def _document(steps: list[dict], **extra: object) -> dict:
    return {"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}, **extra}


def assert_resume_equivalent(scenario: Scenario, tmp_path: Path, *, stop_after: int,
                             allowed_volatile: Sequence[str] = ()) -> str:
    """Run uninterrupted, SIGTERM after turn stop_after is in flight, resume in a fresh process, compare turn k+1."""
    if stop_after < 1:
        raise ValueError("stop_after must be at least 1")
    full = run(scenario, tmp_path / "full")
    if full.exit_code != 0:
        raise HarnessError(f"uninterrupted baseline exited {full.exit_code}", exit_code=full.exit_code,
                           output=full.output)

    case = tmp_path / "cut"
    repo, run_dir = case / "repo", case / "run"
    _write_repo(repo, scenario.files)
    environment = _engine_environment(scenario.switches)

    # Phase 1: stop the engine while turn stop_after+1 is in flight; its request stays recorded and unanswered.
    stopped, _ = interrupt_in_flight(_engine_arguments(scenario, repo, run_dir, "{endpoint}"), environment, run_dir,
                                     _document(scenario.steps), stop_after=stop_after)
    if len(_request_paths(run_dir)) < stop_after + 1:
        raise _post_run_failure(f"interrupted run recorded fewer than {stop_after + 1} requests", run_dir, stopped)

    # Phase 2: a fresh process resumes the run; its endpoint only answers the turns after stop_after.
    # resume moves the interrupted wire/ to attempts/<n>/wire (resume.py:38, archive_attempt :971); run_dir/wire
    # then holds the resumed attempt's own raw request bytes.
    endpoint = serve(Script(_document(scenario.steps[stop_after:])))
    url = f"http://127.0.0.1:{endpoint.server_port}/v1"
    try:
        resumed = run_monitored(
            [sys.executable, "-m", "stateframe", "resume", str(run_dir), "--endpoint", url, "--quiet"],
            env=environment, expected_seconds=_ENGINE_TIMEOUT_SECONDS, run_dir=run_dir,
            step="enginecheck resume: resumed run", check=False)
    finally:
        endpoint.shutdown()
        endpoint.server_close()
    if resumed.returncode != 0:
        tail = (resumed.stdout + resumed.stderr)[-_VALUE_CHARS * 5:]
        raise ResumeDivergence(f"resumed engine exited {resumed.returncode}: {tail}")

    # The resumed attempt re-records the replayed turns 1..k into its own wire/ (same bytes as the tape), so the
    # first request sent live after resume is file stop_after+1 (0-based index stop_after), not file 0001.
    paths = _request_paths(run_dir)
    live = paths[stop_after:]
    try:
        return check_resume(full.requests, [path.read_bytes() for path in live], stop_after=stop_after,
                            allowed_volatile=allowed_volatile)
    except ResumeDivergence as error:
        shape = [(path.name, len(json.loads(path.read_bytes()).get("messages", []))) for path in paths]
        raise ResumeDivergence(f"{error} [resumed wire (name, messages): {shape}; "
                               f"uninterrupted messages: {[len(json.loads(r).get('messages', [])) for r in full.requests]}]") from error
