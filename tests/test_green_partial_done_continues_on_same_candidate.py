"""Exercise public completion through the CLI with a scripted, socket-local provider."""
from __future__ import annotations

import json
import os
import signal
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryFile
from types import SimpleNamespace

import pytest

from _journal import journal_bytes, measurement_journal_paths
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored
from fixtures.process_signals import signal_run_owned
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, make_handler
from tools.adjacent_release import ADJACENT_RELEASE


ROOT = Path(__file__).resolve().parents[1]
SWITCH = "STATEFRAME_GREEN_PARTIAL_DONE"
# Integration tip that pins the off-wire bytes: it carries the harness card and tool-menu tail
# of the tool-surface composition, which moved the bytes after the published 0.10.9 release.
PARITY_BASELINE = ADJACENT_RELEASE


def baseline_off_switch(baseline_src):
    """Hold the feature off on the baseline arm, but only where its profile carries the switch.

    An engine refuses a STATEFRAME setting it never reads, so an older baseline gets no value.
    """
    profile = json.loads((Path(baseline_src) / "stateframe/profiles/r2hc3.json").read_text())
    return "off" if SWITCH in profile["switches"] else None


TASK = ("Update `pkg/a.py` to set RATE to 2. Update `pkg/b.py` to set LIMIT to 4. "
        "For example, see `pkg/reference.py` for context.")
PROVIDER_STALL_NO_PROGRESS_SECONDS = 600


def step(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


CHECK = step("run_tests", target="tests/test_visible.py")
DONE = step("done", summary="Product work complete.")
EDIT_A = step("str_replace", path="pkg/a.py", old_str="RATE = 1", new_str="RATE = 2")
EDIT_B = step("str_replace", path="pkg/b.py", old_str="LIMIT = 1", new_str="LIMIT = 4")


def _offline_launcher(tmp_path, *, settle_write=False, environment_change=False, deadline_at_done=None,
                      stalled_step=None, force_transport_deadline=False, advance_before_transport=0,
                      parent_deadline_before_repair=False, honest_suite_mode_marker=None,
                      honest_suite_count_marker=None):
    """Route the provider's HTTP over AF_UNIX in both CLI and transport children."""
    shim = tmp_path / "sitecustomize.py"
    shim.write_text('''\
import importlib.machinery
import os
import socket
import subprocess
import sys

class UnixProviderSocket(socket.socket):
    def setsockopt(self, level, option, value):
        if (level, option) != (socket.IPPROTO_TCP, socket.TCP_NODELAY):
            super().setsockopt(level, option, value)

def connect(address, timeout=None, source_address=None, *, all_errors=False):
    if address[0] != "127.0.0.1":
        raise OSError("the scripted provider has no IP network access")
    connection = UnixProviderSocket(socket.AF_UNIX)
    try:
        if isinstance(timeout, (int, float)):
            connection.settimeout(timeout)
        connection.connect("\\0" + os.environ["SF_TEST_UNIX_PROVIDER"])
        return connection
    except BaseException:
        connection.close()
        raise

socket.create_connection = connect
original_popen = subprocess.Popen

# A Popen subclass, not a function: the engine's orphan reaper hooks
# subprocess.Popen._execute_child at start (5e1435a9).
class popen(original_popen):
    def __init__(self, args, *positional, **kwargs):
        if (isinstance(args, list) and args[-1] in {"--http-child", "--probe-child"}
                and any(str(arg).endswith("/kernel_bounded_http.py") for arg in args)):
            args = [arg for arg in args if arg != "-I"]
        super().__init__(args, *positional, **kwargs)

subprocess.Popen = popen

def no_git_query(*args, **kwargs):
    raise ValueError("git discovery disabled for this test repository")

class EnginePatches:
    patches = {"kernel_git_view": lambda module: setattr(module, "legacy_git_query", no_git_query)}

    def find_spec(self, fullname, path=None, target=None):
        patch = self.patches.get(fullname.rsplit(".", 1)[-1])
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None:
            execute = spec.loader.exec_module
            def exec_module(module):
                execute(module)
                patch(module)
            spec.loader.exec_module = exec_module
        return spec

sys.meta_path.insert(0, EnginePatches())

class ProgressClock:
    def __init__(self, clock):
        self._clock = clock

    def __getattr__(self, name):
        return getattr(self._clock, name)

    def monotonic(self):
        current = self._clock.monotonic()
        marker = os.environ.get("SF_TEST_PROVIDER_STALLED")
        if marker and os.path.exists(marker):
            return current + 3601
        return current

def protect(event, args):
    if event == "socket.connect" and args[0].family in {socket.AF_INET, socket.AF_INET6}:
        raise OSError("IP network access prohibited in scripted CLI test")
    if event == "subprocess.Popen":
        argv = args[1] if isinstance(args[1], (tuple, list)) else (args[0],)
        if any(os.path.basename(os.fsdecode(arg)) == "git" for arg in argv):
            raise FileNotFoundError("git is unavailable in scripted CLI test")

sys.addaudithook(protect)
''')
    if honest_suite_mode_marker is not None:
        with shim.open("a") as output:
            output.write('''\

def gate_suite_changes_by_call_count(module):
    from pathlib import Path

    marker = Path(MARKER_PATH)
    def run(root, *, per_file_timeouts, test_command=()):
        try:
            count = int(marker.read_text(encoding="ascii"))
        except (OSError, ValueError):
            count = 0
        count += 1
        marker.write_text(str(count), encoding="ascii")
        if count == 1:
            return {TEST_ID_VALUE: "pass"}
        if count == 2:
            return {TEST_ID_VALUE: "fail"}
        return {TEST_ID_VALUE: "pass"}

    module.run_existing_suite = run

EnginePatches.patches["kernel_honest_submit_regression"] = gate_suite_changes_by_call_count
'''.replace("MARKER_PATH", repr(str(honest_suite_mode_marker)))
               .replace("TEST_ID_VALUE", repr("tests/test_value.py::test_value_stays_one")))
    if honest_suite_count_marker is not None:
        with shim.open("a") as output:
            output.write('''\

def count_honest_suite_runs(module):
    from pathlib import Path

    marker = Path(COUNT_MARKER_PATH)
    original = module.run_existing_suite

    def run(*args, **kwargs):
        try:
            count = int(marker.read_text(encoding="ascii"))
        except (OSError, ValueError):
            count = 0
        marker.write_text(str(count + 1), encoding="ascii")
        return original(*args, **kwargs)

    module.run_existing_suite = run

EnginePatches.patches["kernel_honest_submit_regression"] = count_honest_suite_runs
'''.replace("COUNT_MARKER_PATH", repr(str(honest_suite_count_marker))))
    if settle_write:
        with shim.open("a") as output:
            output.write('''\

def settle_during_poll(module):
    from pathlib import Path

    original = module._pending_mutations
    polls = 0

    def poll(runtime):
        nonlocal polls
        polls += 1
        if polls == 1:
            runtime._pending_mutation_ids = ("pending-edit",)
        elif polls == 2:
            (Path(runtime.owner.root) / "pkg/a.py").write_text("RATE = 3\\n")
            runtime._pending_mutation_ids = ()
        return original(runtime)

    module._pending_mutations = poll

EnginePatches.patches["kernel_done_is_submit_authority"] = settle_during_poll
''')
    if environment_change:
        with shim.open("a") as output:
            output.write('''\

def simulate_local_install(module):
    original = module.ShellTool.execute

    def execute(tool, args, call_id):
        if args["command"] == "pip install --no-index local-fixture":
            return module.ShellReply(observation="Installed local fixture", exit_code=0,
                                     environment_changed=True, environment_identity="installed-fixture")
        return original(tool, args, call_id)

    module.ShellTool.execute = execute

EnginePatches.patches["kernel_shell_tool"] = simulate_local_install
''')
    if deadline_at_done is not None:
        with shim.open("a") as output:
            output.write('''\

def simulate_deadline_at_done(module):
    original = module.settle_pending_mutations

    def settle(runtime, **kwargs):
        from kernel_read_fixes import resume_sandbox_deadline

        settled = original(runtime, **kwargs)
        resume_sandbox_deadline(DONE_SECONDS_REMAINING)
        return settled

    original_request = module.request_submission

    def request(runtime, **kwargs):
        from kernel_read_fixes import resume_sandbox_deadline

        intent = original_request(runtime, **kwargs)
        if intent.notice:
            # Simulate the clock advancing before the engine can start the next turn.
            resume_sandbox_deadline(0)
        return intent

    module.settle_pending_mutations = settle
    module.request_submission = request

EnginePatches.patches["kernel_done_is_submit_authority"] = simulate_deadline_at_done
'''.replace("DONE_SECONDS_REMAINING", repr(deadline_at_done)))
    if parent_deadline_before_repair:
        with shim.open("a") as output:
            output.write('''\

def parent_deadline_before_repair(module):
    from kernel_pilot import ParentBudgetExhausted
    from kernel_read_fixes import resume_sandbox_deadline

    original = module.RequestCapture._send_transport_with_retries

    def send(capture, *args, **kwargs):
        if capture.step == 2:
            resume_sandbox_deadline(0)
            raise ParentBudgetExhausted("model_calls", "deadline_expired")
        return original(capture, *args, **kwargs)

    module.RequestCapture._send_transport_with_retries = send

EnginePatches.patches["kernel_measurement"] = parent_deadline_before_repair
''')
    elif stalled_step is not None:
        with shim.open("a") as output:
            output.write('''\

def deadline_after_provider_stall(module):
    import kernel_bounded_http
    import kernel_read_fixes

    original = module.RequestCapture._send_transport_with_retries
    clock = ProgressClock(module.time)
    module.time = clock
    kernel_read_fixes.time = clock
    kernel_bounded_http.time = clock

    def send_transport(capture, *args, **kwargs):
        if capture.step == STALLED_STEP:
            now = module.time.monotonic()
            # Allow the child to reach the provider before the marker advances the clock.
            seconds = 3600
            kernel_read_fixes.resume_sandbox_deadline(seconds, now=now)
            kwargs["deadline"] = now + seconds
            # The wrapped timeout uses only the run deadline.
            if WATCHDOG_STALL:
                kwargs["socket_timeout"] = max(kwargs["socket_timeout"], seconds)
                kwargs["wall_timeout"] = max(kwargs["wall_timeout"], seconds)
        return original(capture, *args, **kwargs)

    module.RequestCapture._send_transport_with_retries = send_transport

EnginePatches.patches["kernel_measurement"] = deadline_after_provider_stall
'''.replace("STALLED_STEP", str(stalled_step)).replace("WATCHDOG_STALL", repr(not force_transport_deadline)))
    if stalled_step is not None and advance_before_transport:
        with shim.open("a") as output:
            output.write('''\

import time as wall_clock

# A checkpoint captures the patched method's closure. Keep the clock importable
# in the same sitecustomize module in a fresh interpreter.
class ShiftedClock:
    offset = ADVANCE_BEFORE_TRANSPORT

    def __getattr__(self, name):
        return getattr(wall_clock, name)

    def monotonic(self):
        return wall_clock.monotonic() + self.offset

def age_deadline_while_preparing(module):
    original = module.ContinuationLimits.charge_response

    def charge_response(limits, *, step=None):
        charged = original(limits, step=step)
        if charged and step == STALLED_STEP:
            # Keep the clock jump local to the deadline and transport modules.
            shifted_clock = ShiftedClock()
            clock = ProgressClock(shifted_clock) if os.environ.get("SF_TEST_PROVIDER_STALLED") else shifted_clock
            module.time = clock
            measurement = sys.modules.get("kernel_measurement")
            if measurement is not None:
                measurement.time = clock
                request_bytes = measurement._request_bytes_for_capture

                def dispatch(capture, *args, **kwargs):
                    if capture.step == STALLED_STEP:
                        # Age the deadline between request preparation and child launch.
                        shifted_clock.offset += 3
                    return request_bytes(capture, *args, **kwargs)

                measurement._request_bytes_for_capture = dispatch
            bounded_http = sys.modules.get("kernel_bounded_http")
            if bounded_http is not None:
                bounded_http.time = clock
        return charged

    module.ContinuationLimits.charge_response = charge_response

EnginePatches.patches["kernel_read_fixes"] = age_deadline_while_preparing
'''.replace("STALLED_STEP", str(stalled_step)).replace(
                "ADVANCE_BEFORE_TRANSPORT", str(advance_before_transport)))
    launcher = tmp_path / "launch.py"
    launcher.write_text('''\
import os
from stateframe import cli, runner
if os.environ.get("SF_TEST_PROVIDER_STALLED"):
    runner.PASS_ENV = (*runner.PASS_ENV, "PYTHONPATH", "SF_TEST_UNIX_PROVIDER",
                       "SF_TEST_PROVIDER_STALLED", "SF_TEST_BASE_PASS_EXECUTIONS",
                       "STATEFRAME_PER_REQUEST_TIMEOUT_S")
else:
    runner.PASS_ENV = (*runner.PASS_ENV, "PYTHONPATH", "SF_TEST_UNIX_PROVIDER",
                       "SF_TEST_BASE_PASS_EXECUTIONS")
raise SystemExit(cli.main())
''')
    return launcher


def _switch_registry_text(source_root):
    registry = Path(source_root) / "stateframe/engine/switch-registry.json"
    return registry.read_text() if registry.exists() else ""


def _run(tmp_path, steps, *, switch="on", task=TASK, pause_before=None, source_root=ROOT / "src",
         profile_source=None,
         source_b=b"LIMIT = 1\n", settle_write=False, environment_change=False, max_turns=16,
         deadline_at_done=None, stall_after_steps=False, force_transport_deadline=False,
         advance_before_transport=0, parent_deadline_before_repair=False,
         repo=None, profile_root=None, regression_switch=None,
         honest_suite_mode_marker=None, honest_suite_count_marker=None,
         flags=("--edit", "pkg/a.py", "--edit", "pkg/b.py", "--edit", "pkg/reference.py")):
    if repo is None:
        repo = tmp_path / "repo"
        (repo / "pkg").mkdir(parents=True)
        (repo / "tests").mkdir()
        (repo / "pkg/__init__.py").write_text("")
        (repo / "pkg/a.py").write_text("RATE = 1\n")
        (repo / "pkg/b.py").write_bytes(source_b)
        (repo / "pkg/reference.py").write_text("REFERENCE = True\n")
        (repo / "tests/test_visible.py").write_text(
            "from pkg.a import RATE\nfrom pkg.b import LIMIT\n\n"
            "def test_visible():\n    assert RATE > 0 and LIMIT > 0\n")
    class InterruptedScript(Script):
        interrupted = False

        def next_call(self, offered):
            self._stall_if_finished()
            if self.position == pause_before and not self.interrupted:
                self.interrupted = True
                raise ScriptStepUnavailable("scripted interruption before a reply")
            return super().next_call(offered)

        def next_forced_call(self, offered, tool_name):
            self._stall_if_finished()
            return super().next_forced_call(offered, tool_name)

        def _stall_if_finished(self):
            if stall_after_steps and self.position == len(self.steps):
                raise ScriptStepUnavailable("provider stalled after the scripted steps")

    script = InterruptedScript({"steps": steps, "tokenize": {"mode": "ok"}})
    profile_base = profile_root or profile_source or source_root
    profile = json.loads((profile_base / "stateframe/profiles/r2hc3.json").read_text())
    if profile_source is not None and source_root == ROOT / "src":
        # These comparisons predate HERO's default source and sizing behavior.
        # Suppress that independent default in the current engine only; older
        # engines reject the new switch during preflight.
        profile["switches"]["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    elif profile_source is not None and "STATEFRAME_HERO_SOURCE_EVIDENCE" in _switch_registry_text(source_root):
        # A baseline engine that already reads the switch gets the same hold, or the arms differ by it.
        profile["switches"]["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    # A pinned older profile may still list switches removed from this engine.
    for removed in ("FAILURE_CARDS", "GUIDANCE_MODELS", "HYPOTHESIS_GUIDANCE",
                    "NAVIGATION", "SURFACE_COVERAGE"):
        profile["switches"].pop(f"STATEFRAME_GAPS_{removed}", None)
    if switch is not None:
        profile["switches"][SWITCH] = switch
    if regression_switch is not None:
        profile["switches"]["STATEFRAME_HONEST_SUBMIT_REGRESSION"] = regression_switch
    profile["switches"]["STATEFRAME_CHECKPOINT_EVERY"] = "1"
    # The shipped profile authors spec witnesses through extra forced side calls; they would
    # shift the scripted request indices these tests assert on.
    # Only where the profile carries the switch: a run that never reads it refuses an unconsumed setting.
    if "STATEFRAME_SPEC_WITNESSES" in profile["switches"]:
        profile["switches"]["STATEFRAME_SPEC_WITNESSES"] = "off"
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    provider_stalled_path = tmp_path / "provider-stalled"
    launcher = _offline_launcher(tmp_path, settle_write=settle_write,
                                 environment_change=environment_change, deadline_at_done=deadline_at_done,
                                 stalled_step=len(steps) if stall_after_steps else None,
                                 force_transport_deadline=force_transport_deadline,
                                 advance_before_transport=advance_before_transport,
                                 parent_deadline_before_repair=parent_deadline_before_repair,
                                 honest_suite_mode_marker=honest_suite_mode_marker,
                                 honest_suite_count_marker=honest_suite_count_marker)
    # Linux abstract address, independent of checkout/pytest path length.
    address = "sf-partial-" + str(os.getpid()) + "-" + str(threading.get_ident())
    release_stall = threading.Event()
    stall_wait_timed_out = threading.Event()

    class Handler(make_handler(script)):
        def address_string(self):
            return "scripted"

        def _send(self, status, payload):
            if stall_after_steps and status == 409:
                provider_stalled_path.write_text("provider accepted stalled request\n")
                if not release_stall.wait(timeout=2 * PROVIDER_STALL_NO_PROGRESS_SECONDS):
                    stall_wait_timed_out.set()
                self.close_connection = True
                return
            if status == 409 and payload == {"error": {"message": "scripted interruption before a reply"}}:
                status, payload = 429, {"error": {"code": "insufficient_quota", "message": "scripted pause"}}
            super()._send(status, payload)

    server = socketserver.ThreadingUnixStreamServer("\0" + address, Handler)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    run = tmp_path / "run"
    env = {**os.environ, "NO_PROXY": "*", "SF_TEST_UNIX_PROVIDER": address,
           "PYTHONPATH": os.pathsep.join((str(tmp_path), str(source_root))),
           "TMPDIR": str(tmp_path), "STATEFRAME_HOME": isolated_stateframe_home()}
    env.pop("STATEFRAME_HONEST_SUBMIT_REGRESSION", None)
    if stall_after_steps:
        env["SF_TEST_PROVIDER_STALLED"] = str(provider_stalled_path)
        if not force_transport_deadline:
            env["STATEFRAME_PER_REQUEST_TIMEOUT_S"] = "3600"
    env.pop(SWITCH, None)
    try:
        command = [
            sys.executable, str(launcher), "run", "--repo", str(repo), "--task", task, *flags,
            "--endpoint", "http://127.0.0.1:1/v1", "--model", "scripted",
            "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", str(max_turns),
            "--profile", str(profile_path), "--no-git-tool", "--no-web", "--quiet",
        ]
        if stall_after_steps:
            # The signal helper and the assertions need the save journal even
            # after the CLI's normal terminal-run cleanup has completed.
            command.append("--keep-checkpoints")
            result = _run_until_stall_or_seal(
                command, env, run, provider_stalled=provider_stalled_path.is_file,
            )
        else:
            # The monitor cannot infer the run directory from the shim command.
            result = run_monitored(command, env=env, run_dir=run, expected_seconds=120,
                                   step="run the scripted partial-completion task")
        if pause_before is not None:
            assert script.interrupted, result.stdout + result.stderr
            assert not _seals(run)
            result = run_monitored(
                [sys.executable, str(launcher), "resume", str(run), "--quiet"],
                env=env, run_dir=run, expected_seconds=120, step="resume the partial-completion task",
            )
        return result, run, script
    finally:
        release_stall.set()
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
        assert not worker.is_alive(), "scripted provider did not stop after shutdown"
        assert not stall_wait_timed_out.is_set(), "stalled scripted provider was never released"


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_offline_launch_monitors_the_run_directory(tmp_path, monkeypatch):
    def monitor(command, *, run_dir, **kwargs):
        assert run_dir == tmp_path / "run"
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(sys.modules[__name__], "run_monitored", monitor)
    result, _, _ = _run(tmp_path, [])
    assert result.returncode == 0


def _journal_files(run):
    paths = []
    attempts = run / "attempts"
    if attempts.is_dir():
        for attempt in sorted(attempts.iterdir()):
            if attempt.is_dir():
                paths.extend(measurement_journal_paths(attempt))
    paths.extend(measurement_journal_paths(run))
    return paths


def _events(run, *, live=False):
    result = {}
    for path in _journal_files(run):
        try:
            raw = journal_bytes(path, decompress=True)
        except FileNotFoundError:
            if live:
                continue  # Finalization can replace the plain journal with its packed form.
            raise
        lines = raw.splitlines(keepends=True) if live else raw.splitlines()
        for line in lines:
            if live and not line.endswith(b"\n"):
                break
            row = json.loads(line)
            result[row["event_id"]] = row
    return list(result.values())


def _run_progress(run):
    state = ("spec.json", "sends.jsonl", "checkpoints/LATEST", "engine-result.json", "summary.json")
    snapshot = {}
    for path in (*_journal_files(run), *(run / name for name in state), *_seals(run)):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        snapshot[path] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return snapshot


def _wait_for_run_progress(run, ready, *, idle_seconds=120, step="run progress"):
    previous = _run_progress(run)
    last_progress = time.monotonic()
    while not ready():
        current = _run_progress(run)
        now = time.monotonic()
        if current != previous:
            previous, last_progress = current, now
        elif now - last_progress >= idle_seconds:
            raise TimeoutError(f"No journal or state change for {idle_seconds}s in {run} while waiting for {step}")
        time.sleep(0.1)


@pytest.mark.parametrize("progress", [True, False], ids=["progress", "idle"])
def test_journal_progress_wait_has_only_an_idle_limit(tmp_path, monkeypatch, progress):
    ticks = 0
    journal = tmp_path / "sends.jsonl"

    def poll_interval(_seconds):
        nonlocal ticks
        ticks += 1
        if progress:
            with journal.open("a") as stream:
                stream.write("{}\n")

    clock = SimpleNamespace(monotonic=lambda: ticks, sleep=poll_interval)
    monkeypatch.setattr(sys.modules[__name__], "time", clock)

    def ready():
        return ticks == 5

    if progress:
        _wait_for_run_progress(tmp_path, ready, idle_seconds=2)
        assert ticks == 5
    else:
        with pytest.raises(TimeoutError, match="No journal or state change for 2s"):
            _wait_for_run_progress(tmp_path, ready, idle_seconds=2)
        assert ticks == 2


def _run_until_stall_or_seal(command, env, run, *, provider_stalled):
    with (
        TemporaryFile(mode="w+t", dir=run.parent) as stdout,
        TemporaryFile(mode="w+t", dir=run.parent) as stderr,
    ):
        process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
        def provider_stalled_or_sealed():
            if process.poll() is not None or provider_stalled():
                return True
            return any(row["kind"] == "done_sealed" for row in _events(run, live=True))

        def final_artifacts_published():
            return process.poll() is not None or (
                (run / "engine-result.json").is_file()
                and (run / "summary.json").is_file()
                and len(_seals(run)) == 1
            )

        try:
            _wait_for_run_progress(
                run, provider_stalled_or_sealed,
                idle_seconds=PROVIDER_STALL_NO_PROGRESS_SECONDS,
                step="the provider stall or candidate seal",
            )
            # Assertions consume these durable artifacts; CLI exit is not required.
            _wait_for_run_progress(
                run, final_artifacts_published,
                idle_seconds=PROVIDER_STALL_NO_PROGRESS_SECONDS,
                step="publication of the final candidate artifacts",
            )
            if process.poll() is None:
                try:
                    signal_run_owned(run, process, signal.SIGTERM,
                                     deadline=time.monotonic() + PROVIDER_STALL_NO_PROGRESS_SECONDS,
                                     what="sealed partial-completion run")
                    process.wait(timeout=5)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass  # An exited child needs no signal. A stuck child is reaped below.
        finally:
            if process.poll() is None:
                try:
                    signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic(),
                                     what="partial-completion test cleanup",
                                     require_checkpoint_saved=False)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        stdout.seek(0)
        stderr.seek(0)
        return subprocess.CompletedProcess(command, process.returncode, stdout.read(), stderr.read())


@pytest.mark.parametrize("ignore_term", [False, True])
def test_stall_wait_returns_when_seal_artifacts_exist_even_if_cli_lives(tmp_path, monkeypatch, ignore_term):
    run = tmp_path / "run"
    measurement = run / "worker/measurement-runs/test"
    measurement.mkdir(parents=True)
    (measurement / "events.jsonl").write_text(json.dumps({
        "event_id": "sealed", "kind": "done_sealed", "step": 2,
    }) + "\n")
    (run / "engine-result.json").write_text(json.dumps({"result": "PARTIAL"}))
    (run / "summary.json").write_text(json.dumps({"engine_result": "PARTIAL"}))
    seal = run / "worker/results/react_done_submissions/task/seal.json"
    seal.parent.mkdir(parents=True)
    seal.write_text(json.dumps({"artifact_digest": "sha256:test"}))

    checkpoints = run / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "events.jsonl").write_text(json.dumps({"event": "checkpoint_saved"}) + "\n")
    signals = []
    from fixtures import process_signals
    wait_for_save = process_signals.wait_for_checkpoint_saved

    def observe_save(*args, **kwargs):
        wait_for_save(*args, **kwargs)
        signals.append("checkpoint_saved")

    monkeypatch.setattr(process_signals, "wait_for_checkpoint_saved", observe_save)

    class StuckProcess:
        returncode = None

        def __init__(self, *_args, **_kwargs):
            pass

        def poll(self):
            return self.returncode

        def send_signal(self, sig):
            signals.append(sig)
            if sig != signal.SIGTERM or not ignore_term:
                self.returncode = -int(sig)

        def wait(self, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired("fake-cli", timeout)
            return self.returncode

    def wait_until_ready(_run, ready, **_kwargs):
        if not ready():
            raise TimeoutError("waited for a still-running CLI")

    monkeypatch.setattr(subprocess, "Popen", StuckProcess)
    monkeypatch.setattr(sys.modules[__name__], "_wait_for_run_progress", wait_until_ready)

    completed = _run_until_stall_or_seal(
        ["fake-cli"], {}, run, provider_stalled=lambda: False)

    expected = [signal.SIGTERM, signal.SIGKILL] if ignore_term else [signal.SIGTERM]
    assert signals == ["checkpoint_saved", *expected]
    assert completed.returncode == -int(expected[-1])
    assert _engine_result(run) == "PARTIAL"
    assert json.loads((run / "summary.json").read_text())["engine_result"] == "PARTIAL"
    assert len(_seals(run)) == 1


def _seals(run):
    return sorted(run.glob("worker/results/react_done_submissions/*/*.json"))


def _engine_result(run):
    return json.loads((run / "engine-result.json").read_text())["result"]


def _witness(sources):
    """An independent, discriminating check over the exact stored product bytes."""
    a, b = {}, {}
    exec(compile(sources["pkg/a.py"], "pkg/a.py", "exec"), a)
    exec(compile(sources["pkg/b.py"], "pkg/b.py", "exec"), b)
    return (a["RATE"], b["LIMIT"]) == (2, 4)


def _refusal_in(request):
    matches = [message.get("content") or "" for message in request["messages"] if message["role"] == "tool"]
    return next(text for text in matches if "PUBLIC_CHANGE_OUTSTANDING" in text)


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_untouched_editable_crlf_public_check_cannot_submit(tmp_path):
    repo = tmp_path / "repo"
    app, check = "pkg/a.py", "tests/test_visible.py"
    (repo / app).parent.mkdir(parents=True)
    (repo / check).parent.mkdir()
    (repo / app).write_bytes(b"RATE = 1\n")
    check_source = b"def test_visible():\r\n    assert True\r\n"
    (repo / check).write_bytes(check_source)
    result, run, script = _run(
        tmp_path, [CHECK, DONE, DONE], repo=repo, task=f"Update `{app}` to set RATE to 2.",
        flags=("--protect-tests", "off"), max_turns=3,
    )

    script.assert_consumed()
    row = json.loads((run / "spec.json").read_text())["public_row"]
    assert check in row["files"] and check in row["public_check_paths"]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["files_changed"] == []
    assert (repo / check).read_bytes() == check_source
    assert not _seals(run), result.stdout + result.stderr
    assessments = [row for row in _events(run) if row["kind"] == "public_change_assessed"]
    assert [row["outcome"] for row in assessments] == ["NEEDS_WORK", "NEEDS_WORK"]
    assert "No files changed" in _refusal_in(script.requests[2])


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_honest_submit_empty_discovery_scope_prompts_for_target(tmp_path):
    from test_discovery_scope import DISCOVERY_TASK, _repo

    repo = _repo(tmp_path, 201)
    path = "pkg/source_00000.py"
    result, run, script = _run(
        tmp_path, [step("read", path=path), step("done", summary=f"I read {path}. Which file should I change?"),
                   DONE],
        repo=repo, task=DISCOVERY_TASK, flags=(), max_turns=3,
    )

    row = json.loads((run / "spec.json").read_text())["public_row"]
    assert row["scope_source"] == "discovery" and row["files"] == {}
    summary = json.loads((run / "summary.json").read_text())
    terminal = summary.get("engine_terminal") or {}
    assert terminal.get("reason_code") == "DISCOVERY_SCOPE_NEEDS_TARGET", result.stdout + result.stderr
    assert terminal["candidate_paths"] == [path]
    assert "--target PATH" in terminal["message"] and "--edit PATH" in terminal["message"]
    assert result.returncode == 1 and summary["engine_result"] == "RUN_INCOMPLETE"
    assert len(script.requests) == 2
    assert summary["files_changed"] == []
    assert not _seals(run)


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_green_partial_done_continues_on_same_candidate(tmp_path):
    result, run, script = _run(tmp_path, [CHECK, DONE, EDIT_A, DONE, EDIT_B, CHECK, DONE])
    assert result.returncode == 0, result.stdout + result.stderr
    engine_result = _engine_result(run)
    try:
        script.assert_consumed()
    except AssertionError as error:
        raise AssertionError(f"{error}\nEngine result: {engine_result['result']}, edits={engine_result['edits']}") from error
    assert engine_result["result"] == "SUBMITTED"
    summary = json.loads((run / "summary.json").read_text())
    assert summary["check_outcome"] == "pass"
    assert set(summary["candidate_files_written"]) == {"pkg/a.py", "pkg/b.py"}
    assert any("pytest exit 0" in (message.get("content") or "")
               for message in script.requests[1]["messages"] if message["role"] == "tool")
    for index, expected in [(2, {"obl-000", "obl-001"}), (4, {"obl-001"})]:
        request = script.requests[index]
        reply = _refusal_in(request)
        assert {identifier for identifier in ("obl-000", "obl-001", "obl-002") if identifier in reply} == expected
        assert {"str_replace", "run_tests", "done"} <= {tool["function"]["name"] for tool in request["tools"]}
    assessments = [row for row in _events(run) if row["kind"] == "public_change_assessed"]
    assert [row["outstanding_ids"] for row in assessments] == [["obl-000", "obl-001"], ["obl-001"], []]
    assert len({row["contract_digest"] for row in assessments}) == 1
    assert len({row["candidate_digest"] for row in assessments}) == 3
    assert [row["kind"] for row in _events(run) if row["kind"] in {
        "public_change_assessed", "done_submit_requested", "done_sealed",
    }] == ["public_change_assessed"] * 3 + ["done_submit_requested", "done_sealed"]
    seal_path, = _seals(run)
    artifact = json.loads(seal_path.read_text())
    assert engine_result["submission"]["artifact_digest"] == artifact["artifact_digest"] == assessments[-1]["candidate_digest"]
    assert engine_result["done_facts"]["last_check_result"]["current"] is True
    from kernel_done_is_submit_authority import artifact_digest

    assert artifact_digest(artifact["writes"]) == artifact["artifact_digest"]
    assert _witness(artifact["writes"])
    assert not _witness({"pkg/a.py": "RATE = 1", "pkg/b.py": "LIMIT = 1"})
    assert engine_result["labels"]["independent_behavioral_verification"] == "not_evaluated"


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
@pytest.mark.parametrize("product_changed", [True, False], ids=["alternate-fix", "no-edit"])
def test_done_on_last_funded_response(tmp_path, product_changed):
    task = ("Update `pkg/a.py` to set RATE to 2. "
            "The same requirement can be satisfied by setting LIMIT to 4 in `pkg/b.py`.")
    steps = [EDIT_B, CHECK, DONE] if product_changed else [DONE, DONE]
    result, run, script = _run(tmp_path, steps, task=task, max_turns=len(steps))
    script.assert_consumed()
    assessments = [row for row in _events(run) if row["kind"] == "public_change_assessed"]
    assert assessments[-1]["outstanding_ids"] == ["obl-000"]
    assert len(script.requests) == len(steps)
    if product_changed:
        assert _engine_result(run)["result"] == "PARTIAL", result.stdout + result.stderr
        seal_path, = _seals(run)
        artifact = json.loads(seal_path.read_text())
        assert artifact["writes"]["pkg/b.py"] == "LIMIT = 4\n"
        assert artifact["artifact_digest"] == assessments[-1]["candidate_digest"]
        _assert_notice_before_limit_submission(_events(run), "pkg/a.py", "response_budget")
    else:
        # Repeated done cannot acknowledge a candidate with zero file changes.
        assert [row["outcome"] for row in assessments] == ["NEEDS_WORK", "NEEDS_WORK"]
        assert "No files changed" in _refusal_in(script.requests[-1])
        assert not _seals(run)


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_done_on_last_funded_tool_call_in_native_batch(tmp_path):
    # Two responses fund eight tool calls. The batch spends all eight in one response.
    reads = [step("read", path=path) for path in (
        "pkg/a.py", "pkg/b.py", "pkg/reference.py", "pkg/__init__.py",
        "tests/test_visible.py", "pkg/a.py",
    )]
    result, run, script = _run(tmp_path, [{**EDIT_A, "also": [*reads, DONE]}], max_turns=2)
    script.assert_consumed()
    events = _events(run)
    selected = [row for row in events if row["kind"] == "native_batch_action_selected"]
    budget, = [row for row in events if row["kind"] == "budget_unit_charged"]
    assert [row["tool_call"]["function"]["name"] for row in selected] == [
        "str_replace", *("read" for _ in reads), "done",
    ]
    assert len(selected) == budget["tool_call_cap"] == 8
    assert budget["responses_used"] == 1 < budget["response_budget"]
    assert _engine_result(run)["result"] == "PARTIAL", result.stdout + result.stderr
    assert len(_seals(run)) == 1
    _assert_notice_before_limit_submission(events, "pkg/b.py", "tool_call_cap")


def _assert_notice_before_limit_submission(events, unchanged_path, reason):
    assessment, = [row for row in events if row["kind"] == "public_change_assessed"]
    assert assessment["outcome"] == "NEEDS_WORK"
    expected = f"modify {unchanged_path}"
    notice, = [row for row in events if row["kind"] == "observation_committed"
               and expected in row["observation"]["observation"]
               and "If this is intended, call done again." in row["observation"]["observation"]]
    limit, = [row for row in events if row["kind"] == "public_change_notice_limit_reached"]
    requested, = [row for row in events if row["kind"] == "done_submit_requested"]
    sealed, = [row for row in events if row["kind"] == "done_sealed"]
    assert limit["reason"] == reason
    assert requested["source"] == "host"
    assert sealed["outcome"] == "PARTIAL"
    assert sealed["labels"]["certification"] == "unverified"
    assert sealed["labels"]["public_change_coverage"]["unchanged_paths"] == [unchanged_path]
    assert sealed["artifact_digest"] == limit["candidate_digest"] == assessment["candidate_digest"]
    assert events.index(assessment) < events.index(notice) < events.index(limit) < events.index(requested) < events.index(sealed)


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
@pytest.mark.parametrize("seconds_left", [0.1, 1.5])
def test_done_near_wall_deadline_seals_partial_candidate(tmp_path, seconds_left):
    result, run, script = _run(tmp_path, [EDIT_A, DONE], deadline_at_done=seconds_left)
    script.assert_consumed()
    events = _events(run)
    assessment, = [row for row in events if row["kind"] == "public_change_assessed"]
    assert _engine_result(run)["result"] == "PARTIAL"
    seal_path, = _seals(run)
    assert json.loads(seal_path.read_text())["artifact_digest"] == assessment["candidate_digest"]
    _assert_notice_before_limit_submission(events, "pkg/b.py", "sandbox_deadline")


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_parent_admission_deadline_seals_noticed_candidate(tmp_path):
    result, run, script = _run(
        tmp_path, [EDIT_A, DONE], parent_deadline_before_repair=True)

    assert len(script.requests) == 2, result.stdout + result.stderr
    script.assert_consumed()
    events = _events(run)
    assert _engine_result(run)["result"] == "PARTIAL", result.stdout + result.stderr
    assert len(_seals(run)) == 1
    _assert_notice_before_limit_submission(events, "pkg/b.py", "sandbox_deadline")


def test_wrapped_timeout_launches_transport_after_dispatch_delay(tmp_path):
    _offline_launcher(tmp_path, stalled_step=2, force_transport_deadline=True)
    env = {**os.environ, "STATEFRAME_HOME": isolated_stateframe_home(),
           "PYTHONPATH": os.pathsep.join((str(tmp_path), str(ROOT / "src/stateframe/engine")))}
    driver = """\
import os
from types import SimpleNamespace

import kernel_bounded_http as http
import kernel_read_fixes as limits
from sitecustomize import EnginePatches

os.environ.pop("CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC", None)
limits.time = SimpleNamespace(monotonic=lambda: 100.0)

class ChildLaunched(Exception):
    pass

def launch(argv, **kwargs):
    assert argv[-1] == "--http-child"
    raise ChildLaunched

class Capture:
    step = 2

    def _send_transport_with_retries(self, *, deadline, socket_timeout, wall_timeout):
        http.time = SimpleNamespace(monotonic=lambda: 103.0)
        http.subprocess.Popen = launch
        return http.request_bytes(b"{}", "http://127.0.0.1:1/v1", "",
                                  deadline=deadline, run_deadline=deadline, socket_timeout=socket_timeout)

measurement = SimpleNamespace(time=limits.time, RequestCapture=Capture)
EnginePatches.patches["kernel_measurement"](measurement)
try:
    Capture()._send_transport_with_retries(deadline=None, socket_timeout=30.0, wall_timeout=30.0)
except ChildLaunched:
    pass
else:
    raise AssertionError("transport child did not launch")
"""
    result = run_monitored([sys.executable, "-c", driver], env=env, expected_seconds=60,
                           step="launch transport after the dispatch delay")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
@pytest.mark.parametrize(("force_transport_deadline", "advance_before_transport"), [
    (False, 0), (True, 0), (False, 11), (True, 11),
], ids=["watchdog", "wrapped-timeout", "watchdog-aged-clock", "wrapped-timeout-aged-clock"])
def test_provider_stalling_after_notice_seals_partial_candidate(
        tmp_path, force_transport_deadline, advance_before_transport):
    from kernel_checkpoint import latest

    result, run, script = _run(
        tmp_path, [EDIT_A, DONE], stall_after_steps=True,
        force_transport_deadline=force_transport_deadline,
        advance_before_transport=advance_before_transport)
    assert len(script.requests) >= 3, result.stdout + result.stderr
    script.assert_consumed()
    assert "If this is intended, call done again." in _refusal_in(script.requests[2])
    events = _events(run)
    assert (run / "engine-result.json").is_file(), result.stdout + result.stderr
    assert _engine_result(run)["result"] == "PARTIAL", result.stdout + result.stderr
    checkpoint = latest(run)
    assert checkpoint is not None
    meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
    assert (meta["step"], meta["sends"]) == (2, 2)
    timeout, = [row for row in events if row["kind"] == "transport_error" and row["step"] == 2]
    assert timeout["error_type"] == "TimeoutError"
    assert timeout["retry_scheduled"] is False
    assert len(_seals(run)) == 1
    _assert_notice_before_limit_submission(events, "pkg/b.py", "sandbox_deadline")
    summary = json.loads((run / "summary.json").read_text())
    assert summary["engine_result"] == "PARTIAL"
    assert summary["check_outcome"] == "unverified"
    assert summary["public_change_coverage"]["unchanged_paths"] == ["pkg/b.py"]


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_environment_only_shell_effect_preserves_notice(tmp_path):
    install = step("shell", command="pip install --no-index local-fixture")
    result, run, script = _run(tmp_path, [EDIT_A, DONE, install, DONE], environment_change=True)
    script.assert_consumed()
    events = _events(run)
    assert any(row["kind"] == "shell_environment_changed" for row in events)
    assessments = [row for row in events if row["kind"] == "public_change_assessed"]
    assert [row["outcome"] for row in assessments] == ["NEEDS_WORK", "OUTSTANDING"]
    assert assessments[0]["candidate_digest"] == assessments[1]["candidate_digest"]
    assert _engine_result(run)["result"] == "PARTIAL", result.stdout + result.stderr
    assert len(_seals(run)) == 1


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_acknowledged_unchanged_path_is_recorded_as_partial(tmp_path):
    from stateframe.outcomes import journal_submission
    from stateframe.resume import run_finished_for_good

    result, run, script = _run(tmp_path, [EDIT_A, CHECK, DONE, DONE])
    script.assert_consumed()
    assert "If this is intended, call done again." in _refusal_in(script.requests[-1])
    engine = _engine_result(run)
    assert engine["result"] == "PARTIAL", result.stdout + result.stderr
    assert engine["outcome"] == engine["result_class"] == "PARTIAL"
    assert engine["behaviour"] == "unverified"
    assert engine["certified"] is False
    classified, = [row for row in _events(run) if row["kind"] == "stop_reason_classified"]
    assert classified["stop_reason"] == classified["terminal_status"] == "PARTIAL"
    summary = json.loads((run / "summary.json").read_text())
    assert summary["engine_result"] == "PARTIAL"
    assert summary["runtime_outcome"] == "partial"
    assert summary["check_outcome"] == "unverified"
    assert summary["tests_after"]["passed"] is True
    assert summary["succeeded"] is False
    recovered = journal_submission(run)
    assert recovered["result"] == "PARTIAL"
    assert recovered["behaviour"] == "unverified"
    assert recovered["labels"] == engine["labels"]
    assert run_finished_for_good(run)
    for coverage in (engine["labels"]["public_change_coverage"], summary["public_change_coverage"]):
        assert coverage["unchanged_paths"] == ["pkg/b.py"]
    assert len(_seals(run)) == 1


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_resume_preserves_partial_candidate_and_repeated_done(tmp_path):
    result, run, script = _run(tmp_path, [CHECK, DONE, EDIT_A, DONE, DONE], pause_before=4)
    assert result.returncode == 1, result.stdout + result.stderr
    script.assert_consumed()
    assert _engine_result(run)["result"] == "PARTIAL"
    assessment = [row for row in _events(run) if row["kind"] == "public_change_assessed"]
    assert [row["outstanding_ids"] for row in assessment] == [["obl-000", "obl-001"], ["obl-001"], ["obl-001"]]
    assert assessment[1]["candidate_digest"] == assessment[2]["candidate_digest"]
    assert json.loads(_seals(run)[0].read_text())["artifact_digest"] == assessment[-1]["candidate_digest"]


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_applied_edits_reset_notice_even_after_restoring_noticed_bytes(tmp_path):
    edit_again = step("str_replace", path="pkg/a.py", old_str="RATE = 2", new_str="RATE = 3")
    undo = step("str_replace", path="pkg/a.py", old_str="RATE = 3", new_str="RATE = 2")
    result, run, script = _run(tmp_path, [EDIT_A, DONE, edit_again, undo, DONE, DONE])
    assert _engine_result(run)["result"] == "PARTIAL", result.stdout + result.stderr
    script.assert_consumed()
    assert "If this is intended, call done again." in _refusal_in(script.requests[5])
    assessments = [row for row in _events(run) if row["kind"] == "public_change_assessed"]
    assert [row["outcome"] for row in assessments[:2]] == ["NEEDS_WORK", "NEEDS_WORK"]
    assert len({row["candidate_digest"] for row in assessments}) == 1


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_worker_setup_newlines_do_not_cover_an_untouched_file(tmp_path):
    result, run, script = _run(tmp_path, [EDIT_A, CHECK, DONE, EDIT_B, CHECK, DONE],
                               source_b=b"LIMIT = 1\r\n")
    assessments = [row for row in _events(run) if row["kind"] == "public_change_assessed"]
    assert [row["outstanding_ids"] for row in assessments] == [["obl-001"], []]
    assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    assert "obl-001 modify pkg/b.py" in _refusal_in(script.requests[3])
    assert _engine_result(run)["result"] == "SUBMITTED"


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_done_assesses_the_candidate_after_pending_writes_settle(tmp_path):
    result, run, script = _run(tmp_path, [EDIT_A, EDIT_B, CHECK, DONE], settle_write=True)
    script.assert_consumed()
    engine_result = _engine_result(run)
    assert engine_result["result"] == "SUBMITTED", result.stdout + result.stderr
    assert result.returncode == 0
    seal_path, = _seals(run)
    artifact = json.loads(seal_path.read_text())
    assert artifact["writes"]["pkg/a.py"] == "RATE = 3\n"
    assessment, = [row for row in _events(run) if row["kind"] == "public_change_assessed"]
    assert assessment["outstanding_ids"] == []
    assert assessment["candidate_digest"] == artifact["artifact_digest"]


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets")
def test_off_wire_parity_with_baseline_including_resume(tmp_path, tmp_path_factory):
    from tools.pinned_tree import pinned_tree
    baseline = os.environ.get("SF_TEST_PARTIAL_DONE_BASELINE_SRC")
    baseline = Path(baseline) if baseline else pinned_tree(
        PARITY_BASELINE, tmp_path_factory) / "src"
    sequences = []
    for name, source_root, switch in (("baseline", Path(baseline), baseline_off_switch(baseline)),
                                      ("off", ROOT / "src", "off")):
        case = tmp_path / name
        case.mkdir()
        result, run, script = _run(case, [EDIT_A, DONE], switch=switch, pause_before=1,
                                   source_root=source_root, profile_source=baseline)
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
        assert _engine_result(run)["result"] == "SUBMITTED"
        assert not any(row["kind"].startswith("public_change_") for row in _events(run))
        initial = sorted(run.glob("attempts/*/wire/*.request.json"))
        resumed = sorted((run / "wire").glob("*.request.json"))
        assert initial and resumed
        sequences.append([[path.read_bytes() for path in paths] for paths in (initial, resumed)])
    assert sequences[0] == sequences[1]


def _host(tmp_path, candidate, task=TASK, *, parent_sources=None, excluded_paths=()):
    from kernel_green_partial_done import CoverageContext, compile_contract

    parent = tmp_path / "parent"
    if parent_sources is None:
        parent_sources = {"pkg/a.py": b"RATE = 1\r\n", "pkg/b.py": b"LIMIT = 1\n"}
    parent.mkdir(parents=True)
    for path, source in parent_sources.items():
        target = parent / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source)
    rows = []
    runtime = SimpleNamespace(
        _partial_done_coverage=CoverageContext(
            compile_contract(task, known_paths=tuple(parent_sources), excluded_paths=excluded_paths),
            parent, tuple(parent_sources), lambda: candidate.copy(),
        ),
        journal=SimpleNamespace(emit=lambda kind, **fields: rows.append({"kind": kind, **fields})),
        stateframe_done_is_submit_mode="on", binding=lambda: {"product_revision": "test"},
        public_test_verdict=lambda: SimpleNamespace(state="SATISFIED"),
    )
    return runtime, rows


def test_host_submit_notices_each_changed_digest_once(tmp_path):
    from kernel_done_is_submit_authority import (
        project_final_candidate_tools, submission_pending, submit_done, terminal_from_seal,
    )
    from kernel_stateframe_runtime import StateFrameRuntime

    candidate = {"pkg/a.py": "RATE = 2\n", "pkg/b.py": "LIMIT = 1\n"}
    runtime, events = _host(tmp_path, candidate)
    runtime.binding = dict
    runtime._advisory_done_submit_decision = lambda **_: None
    for rate in (2, 3):
        candidate["pkg/a.py"] = f"RATE = {rate}\n"
        refusal = StateFrameRuntime.completion_decision(runtime, admissible=True, submission_source="host")
        assert not refusal.accepted and refusal.outcome == "NEEDS_WORK"
        change = runtime._partial_done_coverage.contract.changes[1]
        assert "obl-001 modify pkg/b.py" in refusal.detail
        assert f"{change.span.source_id} bytes {change.span.start_byte}:{change.span.end_byte}" in refusal.detail
        assert "If this is intended, call done again." in refusal.detail
        assert refusal.repair_action["tool"] == "done"
        assert not submission_pending(runtime)
    tools = [{"function": {"name": name}} for name in
             ("done", "edit", "str_replace", "file_create", "file_delete", "file_move")]
    repaired, missing = project_final_candidate_tools(runtime, tools[:1], request_id="repair", full_tools=tools)
    assert not missing
    assert "str_replace" in {tool["function"]["name"] for tool in repaired}
    accepted = StateFrameRuntime.completion_decision(runtime, admissible=True, submission_source="host")
    assert accepted.accepted
    seal = submit_done(runtime, source="host", destination=tmp_path / "seals", task_id="task",
                       sources=candidate, parent_sources={}, certification="certified")
    terminal = terminal_from_seal(runtime)
    assert terminal["result"] == "PARTIAL"
    assert terminal["certified"] is False
    assert terminal["labels"]["certification"] == "unverified"
    assessments = [row for row in events if row["kind"] == "public_change_assessed"]
    assert assessments[0]["candidate_digest"] != assessments[1]["candidate_digest"]
    assert assessments[1]["candidate_digest"] == assessments[2]["candidate_digest"] == seal.artifact_digest
    coverage = json.loads(seal.labels_json)["public_change_coverage"]
    assert coverage["status"] == "outstanding"
    assert coverage["outstanding_ids"] == ["obl-001"]
    assert coverage["unchanged_paths"] == ["pkg/b.py"]
    assert seal.label == "partial"


@pytest.mark.parametrize("task", [TASK, "Ensure RATE reads as 2."], ids=["bound", "unbound"])
def test_zero_changes_cannot_be_acknowledged_or_captured(tmp_path, task):
    # The hard gate applies to zero changes even when the brief binds no paths.
    from kernel_done_is_submit_authority import DoneCaptureError, request_submission, submission_pending, submit_done

    test_path = "tests/test_visible.py"
    before = {"pkg/a.py": b"RATE = 1\n", "pkg/b.py": b"LIMIT = 1\n", test_path: b"assert True\n"}
    candidate = {**before, "pkg/never_existed.py": None}
    runtime, _ = _host(tmp_path, candidate, task, parent_sources=before, excluded_paths=(test_path,))
    for source in ("model", "model", "host", "host"):
        refusal = request_submission(runtime, source=source)
        assert refusal.to_dict()["outcome"] == "NEEDS_WORK"
        assert not refusal.notice
        assert "No files changed" in refusal.refusal_detail
        assert "If this is intended" not in refusal.refusal_detail
        assert not submission_pending(runtime)
    with pytest.raises(DoneCaptureError, match="No files changed"):
        submit_done(runtime, source="host", destination=tmp_path / "seals", task_id="task",
                    sources=candidate, parent_sources={})
    assert not (tmp_path / "seals").exists()


@pytest.mark.parametrize(("task", "accepted"), [
    ("Find NEEDLE in app.py and report its value without changing files.", True),
    ("Report the value of NEEDLE. Do not modify any files.", True),
    ("Read app.py and report its value.", True),
    ("Read app.py and tests/test_value.py; run the test and report NEEDLE.", True),
    ("Inspect `app.py`. Report the value of `NEEDLE`.", True),
    ("Read app.py completely and report what it contains.", True),
    ("Inspect app.py and tests/test_value.py in full and report their contents.", True),
    ("Inspect the owned files using two subframes.", True),
    ("Read the owned source with one subframe.", True),
    ("Inspect app.py using a subframe.", True),
    ("Read app.py in full using 2 subframes and report its contents.", True),
    ("Read the declared source via a subframe and report its value to output.py.", False),
    ("Read the owned source with one subframe and fix the bug.", False),
    ("Read the owned source with one subframe to update app.py.", False),
    ("Read app.py completely and report what it contains in README.md.", False),
    ("Read missing.py completely and report what it contains.", False),
    ("Read app.py and report its value in README.md.", False),
    ("Read app.py and report its value. Implement the missing handler.", False),
    ("Read app.py and make the edits, then report NEEDLE.", False),
    ("Read app.py and report its value if the fix works.", False),
    ("Example: Read app.py and report its value.", False),
    ("Read missing.py and report its value.", False),
    ("Set NEEDLE to 8 without changing files other than app.py.", False),
    ("Find NEEDLE and set it to 8. Do not modify any files.", False),
    ("Fix the price calculation. Do not modify source files.", False),
    ('Report the string "Do not modify any files."', False),
    ("Update app.py to set NEEDLE to 8.\n```\nDo not modify any files.\n```", False),
    ("Ensure NEEDLE reads as 8.", False),
])
def test_worker_unchanged_submission_respects_read_only_brief(tmp_path, monkeypatch, task, accepted):
    from kernel_done_is_submit_authority import request_submission
    from probes.react_repair import FileSet, _bind_partial_done_coverage

    parent, worker = tmp_path / "parent", tmp_path / "worker"
    sources = {"app.py": "NEEDLE = 7\n", "tests/test_value.py": "def test_value(): pass\n"}
    for root in (parent, worker):
        (root / "tests").mkdir(parents=True)
        for name, contents in sources.items():
            (root / name).write_text(contents, encoding="utf-8")
    monkeypatch.setenv(SWITCH, "on")
    fileset = FileSet(present=True, parent=sources, fixed=sources, changed={})
    for source in ("model", "host"):
        runtime = SimpleNamespace(stateframe_done_is_submit_mode="on")
        _bind_partial_done_coverage(runtime, worker, parent, fileset, {"_bridge_ordinary_brief": task})
        intent = request_submission(runtime, source=source)
        assert intent.accepted is accepted, intent.refusal_detail


@pytest.mark.parametrize("test_only_change", [False, True], ids=["unbound-no-change", "test-only"])
def test_honest_submit_documented_gate_examples(tmp_path, test_only_change):
    from kernel_done_is_submit_authority import request_submission, submit_done, terminal_from_seal

    app, test = "src/app.js", "spec/pricing.js"
    before = {app: b"export const rate = 1;\n", test: b"require('node:assert').strictEqual(1, 1);\n"}
    candidate = before.copy()
    if test_only_change:
        task = f"Update `{app}` to set rate to 2."
        candidate[test] = b"require('node:assert').strictEqual(2, 2);\n"
    else:
        task = "Set the pricing rate to 2."
    runtime, _ = _host(tmp_path, candidate, task, parent_sources=before, excluded_paths=(test,))

    first = request_submission(runtime, source="model")
    assert first.to_dict()["outcome"] == "NEEDS_WORK"
    second = request_submission(runtime, source="model")
    if not test_only_change:
        assert not runtime._partial_done_coverage.contract.changes
        assert not first.notice and not second.notice
        assert "No files changed" in first.refusal_detail
        assert second.refusal_detail == first.refusal_detail
        assert second.to_dict()["outcome"] == "NEEDS_WORK"
        return

    assert first.notice and f"modify {app}" in first.refusal_detail
    assert second.accepted and second.coverage.binding == first.coverage.binding
    seal = submit_done(runtime, source="model", destination=tmp_path / "seals", task_id="task",
                       sources=candidate, parent_sources=before)
    terminal = terminal_from_seal(runtime)
    assert terminal["result"] == "PARTIAL" and terminal["behaviour"] == "unverified"
    assert json.loads(seal.labels_json)["public_change_coverage"]["unchanged_paths"] == [app]


@pytest.mark.parametrize(("pattern", "function"), [
    ("verify_*.py", "test_pricing"), ("*.py", "test_pricing"), ("*.py", "verify_pricing"),
])
def test_new_custom_pytest_module_receives_a_soft_notice(tmp_path, monkeypatch, pattern, function):
    # A new pytest module counts as a file change and leaves the bound path unchanged.
    from kernel_done_is_submit_authority import request_submission, submission_pending
    from probes.react_repair import FileSet, _bind_partial_done_coverage

    parent, worker = tmp_path / "parent", tmp_path / "worker"
    declared = {"pkg/a.py": "RATE = 1\n"}
    config = f"[pytest]\npython_files = {pattern}\n"
    if function == "verify_pricing":
        config += "python_functions = verify_*\n"
    for root in (parent, worker):
        (root / "pkg").mkdir(parents=True)
        (root / "pkg/a.py").write_text(declared["pkg/a.py"])
        (root / "pytest.ini").write_text(config)
    fileset = FileSet(present=True, parent=declared, fixed=declared, changed={})
    runtime = SimpleNamespace(stateframe_done_is_submit_mode="on")
    monkeypatch.setenv(SWITCH, "on")
    _bind_partial_done_coverage(runtime, worker, parent, fileset, {
        "_bridge_ordinary_brief": "Update pkg/a.py to set RATE to 2.",
        "tier": "USER-REPO", "scoped_edits": False,
    })
    (worker / "pkg/verify_pricing.py").write_text(f"def {function}():\n    assert True\n")
    attempts = [request_submission(runtime, source="host") for _ in range(2)]
    assert attempts[0].notice and "modify pkg/a.py" in attempts[0].refusal_detail
    assert attempts[1].accepted and submission_pending(runtime)


@pytest.mark.parametrize(("import_case", "base"), [
    ("import unittest", "unittest.TestCase"), ("from unittest import TestCase as BaseCase", "BaseCase"),
])
def test_new_custom_unittest_module_receives_a_soft_notice(tmp_path, import_case, base):
    # A collected unittest module counts as a file change and leaves the bound path unchanged.
    from kernel_done_is_submit_authority import request_submission, submission_pending

    test_path = "pkg/regression_suite.py"
    before = {"pkg/a.py": b"RATE = 1\n", "pytest.ini": (
        b"[pytest]\npython_files = *_suite.py\npython_classes = Spec*\npython_functions = check_*\n")}
    test_source = f"""\
{import_case}

class PricingRegression({base}):
    def test_pricing(self):
        self.assertTrue(True)
""".encode()
    candidate = {**before, test_path: test_source}
    runtime, _ = _host(tmp_path, candidate, "Update pkg/a.py to set RATE to 2.", parent_sources=before)
    repository = tmp_path / "collect"
    for path, source in candidate.items():
        target = repository / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source)
    collected = run_monitored(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=repository, env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        check=True, expected_seconds=60, step="collect the generated regression test")
    assert f"{test_path}::PricingRegression::test_pricing" in collected.stdout

    attempts = [request_submission(runtime, source="model") for _ in range(2)]
    assert attempts[0].notice and "modify pkg/a.py" in attempts[0].refusal_detail
    assert attempts[1].accepted and submission_pending(runtime)


@pytest.mark.parametrize("check", ["npm run build", "node --test"])
def test_node_cli_with_test_prefix_counts_as_a_file_change(tmp_path, monkeypatch, check):
    # Node test discovery has no bearing on whether the command file changed.
    from kernel_done_is_submit_authority import request_submission, submit_done, terminal_from_seal
    from probes.react_repair import FileSet, _bind_partial_done_coverage
    from stateframe.test_runners import discover_check, parse_command

    cli = "src/test-connection.js"
    before = {cli: 'console.log("old connection");\n',
              "package.json": '{"scripts":{"build":"node --check src/test-connection.js"}}\n'}
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    for root in (parent, worker):
        (root / "src").mkdir(parents=True)
        for path, source in before.items():
            (root / path).write_text(source, encoding="utf-8")
    build, source, has_tests = discover_check(parent)
    assert (build, source, has_tests) == ("npm run build", "build", False)
    kind, argv = parse_command(check, "generic")
    runtime = SimpleNamespace(stateframe_done_is_submit_mode="on")
    monkeypatch.setenv(SWITCH, "on")
    _bind_partial_done_coverage(runtime, worker, parent, FileSet(present=True, parent=before, fixed=before, changed={}), {
        "_bridge_ordinary_brief": f"Update `{cli}` to print the new connection message.",
        "tier": "USER-REPO", "scoped_edits": False,
        "runner_kind": kind, "test_command": argv, "check_source": source,
    })
    (worker / cli).write_text('console.log("new connection");\n', encoding="utf-8")

    intent = request_submission(runtime, source="model")
    assert intent.coverage.covered and not intent.coverage.outstanding
    assert intent.accepted, intent.refusal_detail
    submit_done(runtime, source="model", destination=tmp_path / "seals", task_id="task",
                sources=runtime._partial_done_coverage.snapshot(), parent_sources=before)
    assert terminal_from_seal(runtime)["result"] == "SUBMITTED"


def test_new_production_check_script_counts_as_a_product_change(tmp_path):
    from kernel_done_is_submit_authority import request_submission, submit_done, terminal_from_seal

    path = "bin/check-updates.sh"
    candidate = {path: b"#!/bin/sh\nprintf '%s\\n' 'Looking for updates'\n"}
    runtime, _ = _host(tmp_path, candidate, f"Create a new file `{path}` to look for updates.",
                       parent_sources={})
    intent = request_submission(runtime, source="model")
    assert intent.accepted, intent.refusal_detail
    seal = submit_done(runtime, source="model", destination=tmp_path / "seals", task_id="task",
                       sources=candidate, parent_sources={})
    assert seal.artifact_digest == intent.coverage.candidate_digest
    assert terminal_from_seal(runtime)["result"] == "SUBMITTED"


def test_invalid_parent_pytest_configuration_does_not_hide_a_product_edit(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    original = {"pkg/a.py": b"RATE = 1\n", "pytest.ini": b"[pytest]\npython_files\n"}
    runtime, _ = _host(tmp_path, {**original, "pkg/a.py": b"RATE = 2\n"},
                       "Update pkg/a.py to set RATE to 2.", parent_sources=original)
    intent = request_submission(runtime, source="host")
    assert intent.accepted, intent.refusal_detail


def test_broad_pytest_file_pattern_does_not_hide_an_application_edit(tmp_path):
    from kernel_done_is_submit_authority import request_submission, submit_done, terminal_from_seal

    path = "pkg/a.py"
    original = {path: b"RATE = 1\n", "pytest.ini": b"[pytest]\npython_files = *.py\ntestpaths = pkg\n"}
    candidate = {**original, path: b"RATE = 2\n"}
    runtime, _ = _host(tmp_path, candidate, f"Update `{path}` to set RATE to 2.", parent_sources=original)
    intent = request_submission(runtime, source="model")
    assert intent.accepted, intent.refusal_detail
    seal = submit_done(runtime, source="model", destination=tmp_path / "seals", task_id="task",
                       sources=candidate, parent_sources=original)
    assert seal.artifact_digest == intent.coverage.candidate_digest
    assert terminal_from_seal(runtime)["result"] == "SUBMITTED"


def test_limit_host_submission_requires_the_noticed_candidate(tmp_path):
    from kernel_done_is_submit_authority import request_submission, submission_pending, submit_partial_at_limit

    candidate = {"pkg/a.py": "RATE = 2\n", "pkg/b.py": "LIMIT = 1\n"}
    runtime, events = _host(tmp_path, candidate)
    assert request_submission(runtime, source="model").notice
    candidate["pkg/a.py"] = "RATE = 3\n"
    assert not submit_partial_at_limit(runtime, reason="response_budget")
    assert not submission_pending(runtime)
    assert not any(row["kind"] == "done_submit_requested" for row in events)
    assert request_submission(runtime, source="model").notice


def test_partial_submission_at_limit_cannot_seal_with_open_witness_red(tmp_path, monkeypatch):
    from dataclasses import asdict

    from kernel_done_is_submit_authority import (
        request_submission,
        submission_pending,
        submit_partial_at_limit,
    )
    from kernel_witness_execution import WitnessVerdict

    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "off")
    runtime, events = _host(tmp_path, {"pkg/a.py": "RATE = 2\n", "pkg/b.py": "LIMIT = 1\n"})
    assert request_submission(runtime, source="model").notice
    red = WitnessVerdict("O1", "test_generated.py::test_rate", "current", "product_red",
                         "AssertionError: rate out of bounds", "receipt-1")
    runtime._blind_witness_state = {
        "witness_execution": {"revision": red.revision, "receipts": [asdict(red)], "delivered": {}},
    }

    assert not submit_partial_at_limit(runtime, reason="response_budget")
    assert not submission_pending(runtime)
    assert not any(row["kind"] == "done_submit_requested" for row in events)


def test_partial_submission_at_limit_runs_the_regression_gate(tmp_path, monkeypatch):
    import kernel_honest_submit_regression_gate as regression_gate
    from kernel_done_is_submit_authority import request_submission, submission_pending, submit_partial_at_limit

    runtime, events = _host(tmp_path, {
        "pkg/a.py": "RATE = 2\n",
        "pkg/b.py": "LIMIT = 1\n",
    })
    runtime.stateframe_honest_submit_regression_mode = "off"
    request_submission(runtime, source="model")
    runtime.stateframe_honest_submit_regression_mode = "on"
    calls = []
    monkeypatch.setattr(regression_gate, "assess_submission", lambda current: (
        calls.append(current) or regression_gate.SubmissionGateResult(
            accepted=False,
            refusal_code="SUBMIT_REGRESSION",
            refusal_detail="A base-passing test regressed.",
        )
    ))

    submitted = submit_partial_at_limit(runtime, reason="response_budget")

    assert calls == [runtime]
    assert not submitted
    assert not submission_pending(runtime)
    assert not any(row["kind"] == "done_submit_requested" for row in events)


def test_worker_submission_compares_against_materialized_declared_sources(tmp_path, monkeypatch):
    from kernel_done_is_submit_authority import request_submission
    from probes.react_repair import FileSet, _bind_partial_done_coverage

    parent = tmp_path / "parent"
    worker = tmp_path / "worker"
    declared = {"pkg/a.py": "RATE = 1\n", "pkg/b.py": "LIMIT = 1\n"}
    test_path = "tests/test_visible.py"
    test_source = "def test_rate():\n    assert True\n"
    for root in (parent, worker):
        (root / "pkg").mkdir(parents=True)
        (root / "tests").mkdir()
    (parent / test_path).write_bytes(test_source.replace("\n", "\r\n").encode())
    (worker / test_path).write_text(test_source, encoding="utf-8")
    for path, source in declared.items():
        (parent / path).write_bytes(source.replace("\n", "\r\n").encode())
        (worker / path).write_text(source, encoding="utf-8")
    (worker / "pkg/a.py").write_text("RATE = 2\n", encoding="utf-8")
    fileset = FileSet(present=True, parent=declared, fixed=declared, changed={},
                      public_tests={test_path: test_source})
    runtime = SimpleNamespace(stateframe_done_is_submit_mode="on")
    monkeypatch.setenv(SWITCH, "on")
    _bind_partial_done_coverage(runtime, worker, parent, fileset, {
        "_bridge_ordinary_brief": TASK, "tier": "USER-REPO", "scoped_edits": False,
    })
    refusal = request_submission(runtime, source="host")
    assert refusal.to_dict()["outcome"] == "NEEDS_WORK"
    assert "obl-001 modify pkg/b.py" in refusal.refusal_detail
    # Startup-only newline conversion must not ship as a public test edit.
    assert runtime._partial_done_coverage.snapshot()[test_path] == (parent / test_path).read_bytes()


@pytest.mark.parametrize("suffix, test_path", [
    ("js", "src/app.test.js"), ("mjs", "src/test-pricing.mjs"),
    ("js", "spec/pricing.js"), ("js", "tests/test_pricing.js"),
])
def test_worker_submission_is_partial_when_only_a_node_test_changed(tmp_path, monkeypatch, suffix, test_path):
    # A test-only edit receives a notice and seals partial when the app path stays unchanged.
    from kernel_done_is_submit_authority import request_submission, submit_done, terminal_from_seal
    from probes.react_repair import FileSet, _bind_partial_done_coverage

    parent = tmp_path / "parent"
    worker = tmp_path / "worker"
    app, existing_test = f"src/app.{suffix}", f"src/app.spec.{suffix}"
    sources = {app: "export const rate = 1;\n", existing_test: "export {};\n"}
    if test_path == "spec/pricing.js":
        sources[test_path] = "const test = require('node:test');\ntest('pricing', () => {});\n"
    for root in (parent, worker):
        for path, source in sources.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
    fileset = FileSet(present=True, parent=sources, fixed=sources, changed={})
    runtime = SimpleNamespace(stateframe_done_is_submit_mode="on")
    monkeypatch.setenv(SWITCH, "on")
    _bind_partial_done_coverage(runtime, worker, parent, fileset, {
        "_bridge_ordinary_brief": f"Update `{app}` to set rate to 2.",
        "tier": "USER-REPO",
        "scoped_edits": False,
        "runner_kind": "generic", "test_command": ("node", "--test"),
        "test_file_paths": tuple(path for path in sources if path != app),
        "protect_tests": "off",
    })
    target = worker / test_path
    target.parent.mkdir(parents=True, exist_ok=True)
    source = ("import test from 'node:test';" if test_path.endswith(".mjs")
              else "const test = require('node:test');")
    target.write_text(source + "\ntest('updated pricing test', () => {});\n", encoding="utf-8")

    first = request_submission(runtime, source="model")
    assert first.to_dict()["outcome"] == "NEEDS_WORK"
    assert first.notice and f"modify {app}" in first.refusal_detail
    second = request_submission(runtime, source="model")
    assert second.accepted and second.coverage.binding == first.coverage.binding
    seal = submit_done(runtime, source="model", destination=tmp_path / "seals", task_id="task",
                       sources=runtime._partial_done_coverage.snapshot(), parent_sources=sources)
    assert seal.artifact_digest == first.coverage.candidate_digest
    terminal = terminal_from_seal(runtime)
    assert terminal["result"] == "PARTIAL" and terminal["behaviour"] == "unverified"
    labels = json.loads(seal.labels_json)
    assert labels["certification"] == "unverified"
    assert labels["public_change_coverage"]["unchanged_paths"] == [app]


@pytest.mark.parametrize(("brief", "operation", "path", "fixed"), [
    ("Create a new file `pkg/new.py`.", "create", "pkg/new.py", b"VALUE = 3\n"),
    ("Update `pkg/b.py` to return 3 if the input is empty.",
     "modify", "pkg/b.py", b"def value(items): return len(items) if items else 3\n"),
    ("Update `pkg/a.py` to return 2 and update `pkg/b.py` to return 3.",
     "modify", "pkg/b.py", b"def value(items): return 3\n"),
])
def test_named_file_operations_produce_notice_before_repair(tmp_path, brief, operation, path, fixed):
    from kernel_done_is_submit_authority import request_submission, submission_pending

    before = {"pkg/a.py": b"def value(): return 1\n", "pkg/b.py": b"def value(items): return 1\n"}
    candidate = {**before, "pkg/a.py": b"def value(): return 2\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    refusal = request_submission(runtime, source="host")
    assert refusal.to_dict()["outcome"] == "NEEDS_WORK"
    assert f"{operation} {path}" in refusal.refusal_detail
    assert not submission_pending(runtime)
    candidate[path] = fixed
    intent = request_submission(runtime, source="host")
    assert intent.accepted, intent.refusal_detail


@pytest.mark.parametrize("path", [".gitignore", "examples/discount_bug/shop/pricing.py"])
def test_worker_submission_binds_runner_product_paths(tmp_path, monkeypatch, path):
    from kernel_done_is_submit_authority import request_submission
    from probes.react_repair import (
        FileSet,
        _bind_partial_done_coverage,
        _is_product_path,
    )

    parent, worker = tmp_path / "parent", tmp_path / "worker"
    row = {"_bridge_ordinary_brief": f"Update `{path}`.", "tier": "USER-REPO", "scoped_edits": False}
    assert _is_product_path(path, row)
    for root in (parent, worker):
        target = root / path
        target.parent.mkdir(parents=True)
        target.write_bytes(b"# original\n")
        (root / "other.py").write_bytes(b"# original\n" if root == parent else b"# changed\n")
    runtime = SimpleNamespace(stateframe_done_is_submit_mode="on")
    monkeypatch.setenv(SWITCH, "on")
    _bind_partial_done_coverage(runtime, worker, parent, FileSet(present=True, parent={}, fixed={}, changed={}), row)
    refusal = request_submission(runtime, source="host")
    assert refusal.to_dict()["outcome"] == "NEEDS_WORK"
    assert f"modify {path}" in refusal.refusal_detail
    (worker / path).write_bytes(b"# changed\n")
    intent = request_submission(runtime, source="host")
    assert intent.accepted, intent.refusal_detail


def test_create_then_update_can_be_submitted_as_one_new_file(tmp_path):
    from kernel_done_is_submit_authority import request_submission, submit_done

    brief = "Create `pkg/new.py`. Update `pkg/new.py` to export a constant."
    candidate = {}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources={})
    refusal = request_submission(runtime, source="host")
    assert refusal.to_dict()["outcome"] == "NEEDS_WORK"
    assert "create pkg/new.py" in refusal.refusal_detail
    assert "modify pkg/new.py" in refusal.refusal_detail
    candidate["pkg/new.py"] = b"CONSTANT = 42\n"
    intent = request_submission(runtime, source="host")
    assert intent.accepted, intent.refusal_detail
    seal = submit_done(runtime, source="host", destination=tmp_path / "seals", task_id="task",
                       sources=candidate, parent_sources={})
    assert seal is not None and seal.artifact_digest == intent.coverage.candidate_digest


def test_coordinated_directives_ignore_quoted_actions_and_bind_both_files():
    from kernel_green_partial_done import compile_contract

    brief = ('Update pkg/a.py to emit "and update pkg/literal.py", '
             'and update pkg/b.py to raise if required fields are missing.')
    changes = compile_contract(brief).changes
    assert [(change.operation, change.path) for change in changes] == [
        ("modify", "pkg/a.py"), ("modify", "pkg/b.py"),
    ]
    assert changes[0].id == changes[1].id
    assert brief.encode()[changes[0].span.start_byte:changes[0].span.end_byte] == brief[:-1].encode()


@pytest.mark.parametrize("brief", [
    "If needed, update pkg/a.py and update pkg/b.py.",
    "Update pkg/a.py if the repository uses the legacy interface.",
    "Update pkg/a.py to return 2 if necessary.",
    "Update pkg/a.py if you remove the legacy interface and update pkg/b.py.",
    "Rename pkg/a.py to pkg/b.py if the file is obsolete.",
])
def test_conditions_on_the_edit_do_not_require_a_change(brief):
    from kernel_green_partial_done import compile_contract

    assert not compile_contract(brief).changes


def test_non_product_dot_paths_do_not_bind():
    from kernel_green_partial_done import compile_contract

    brief = "Update `.git/config`. Update `.env`. Update `../outside.py`. Update `.gitignore`."
    assert [change.path for change in compile_contract(brief).changes] == [".gitignore"]


def test_semicolon_keeps_both_file_obligations(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Update pkg/a.py; update pkg/b.py."
    candidate = {"pkg/a.py": "RATE = 2\n", "pkg/b.py": "LIMIT = 1\n"}
    runtime, _ = _host(tmp_path, candidate, brief)
    refusal = request_submission(runtime, source="host")
    assert refusal.to_dict()["outcome"] == "NEEDS_WORK"
    assert "obl-001 modify pkg/b.py" in refusal.refusal_detail
    changes = runtime._partial_done_coverage.contract.changes
    assert [brief.encode()[change.span.start_byte:change.span.end_byte] for change in changes] == [
        b"Update pkg/a.py", b"update pkg/b.py",
    ]
    candidate["pkg/b.py"] = "LIMIT = 4\n"
    assert request_submission(runtime, source="host").accepted


def test_semicolon_boundaries_preserve_literals_and_example_scope():
    from kernel_green_partial_done import compile_contract

    brief = ("Update pkg/a.py to emit `α; update pkg/literal.py`; update pkg/b.py. "
             "For example, update pkg/sample.py; delete pkg/illustration.py. "
             "If needed, update pkg/optional.py; update pkg/related.py.")
    changes = compile_contract(brief).changes
    assert [change.path for change in changes] == ["pkg/a.py", "pkg/b.py"]
    assert [brief.encode()[change.span.start_byte:change.span.end_byte].decode() for change in changes] == [
        "Update pkg/a.py to emit `α; update pkg/literal.py`", "update pkg/b.py",
    ]


def test_alternative_return_values_still_require_the_named_file(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = 'Update src/a.py to return "yes" or "no". Update src/b.py.'
    before = {"src/a.py": b'return "maybe"\n', "src/b.py": b"LIMIT = 1\n"}
    candidate = {**before, "src/b.py": b"LIMIT = 4\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    refusal = request_submission(runtime, source="model")
    assert refusal.to_dict()["outcome"] == "NEEDS_WORK"
    assert "obl-000 modify src/a.py" in refusal.refusal_detail
    candidate["src/a.py"] = b'return "yes"\n'
    assert request_submission(runtime, source="model").accepted


@pytest.mark.parametrize("directive", [
    "Update src/a.py or src/b.py.",
    'Update src/a.py to return "yes" or update src/b.py.',
])
def test_alternative_edit_targets_are_ambiguous(directive):
    from kernel_green_partial_done import compile_contract

    assert not compile_contract(directive).changes


def test_dotted_function_is_a_behavior_clause(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Update pkg.api.process to return 42. Update src/b.py."
    before = {"pkg/api.py": b"def process(): return 1\n", "src/b.py": b"LIMIT = 1\n"}
    candidate = {"pkg/api.py": b"def process(): return 42\n", "src/b.py": b"LIMIT = 4\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="model")
    assert intent.accepted, intent.refusal_detail
    contract = runtime._partial_done_coverage.contract
    assert contract.behavior_clauses == (("obl-000", "Update pkg.api.process to return 42"),)
    assert [change.path for change in contract.changes] == ["src/b.py"]


def test_exact_parent_path_can_look_like_a_qualified_symbol():
    from kernel_green_partial_done import compile_contract

    contract = compile_contract("Update logging.prod.custom.", known_paths=("logging.prod.custom",))
    assert [change.path for change in contract.changes] == ["logging.prod.custom"]


def test_adding_entries_is_unbound_accepted_limit(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Add config.yml entries for logging. Update src/app.py to read them."
    before = {"config.yml": b"enabled: true\n", "src/app.py": b"LOG_LEVEL = 'info'\n"}
    candidate = {**before, "src/app.py": b"LOG_LEVEL = config['logging']\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    assert [(change.operation, change.path) for change in runtime._partial_done_coverage.contract.changes] == [
        ("modify", "src/app.py"),
    ]
    intent = request_submission(runtime, source="model")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    candidate["config.yml"] += b"logging: debug\n"
    intent = request_submission(runtime, source="model")
    assert intent.accepted, intent.refusal_detail


def test_adding_a_file_is_unbound_accepted_limit():
    from kernel_green_partial_done import assess, compile_contract

    contract = compile_contract("Add config.yml with logging entries.")
    assert not contract.changes
    candidate = {"config.yml": "logging: debug\n"}
    assert not assess(contract, {}, candidate).outstanding
    assert not assess(contract, {"config.yml": "logging: info\n"}, candidate).outstanding
    assert not assess(contract, {}, {}).outstanding


def test_rename_then_update_is_unbound_accepted_limit(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Rename src/old.py to src/new.py. Update src/new.py to return 42."
    original = b"def value(): return 1\n"
    candidate = {"src/old.py": None, "src/new.py": original}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources={"src/old.py": original})
    assert not runtime._partial_done_coverage.contract.changes
    intent = request_submission(runtime, source="model")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    candidate["src/new.py"] = b"def value(): return 42\n"
    candidate["src/old.py"] = original
    intent = request_submission(runtime, source="model")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    candidate["src/old.py"] = None
    intent = request_submission(runtime, source="model")
    assert intent.accepted, intent.refusal_detail


@pytest.mark.parametrize("verb", ["Delete", "Remove"])
def test_removing_imports_does_not_require_deleting_the_module(tmp_path, verb):
    from kernel_done_is_submit_authority import request_submission

    candidate = {"pkg/app.py": "ACTIVE = True\n", "pkg/legacy.py": "OLD = True\n"}
    runtime, _ = _host(tmp_path, candidate, f"{verb} pkg/legacy.py imports from pkg/app.py.")
    package = tmp_path / "parent/pkg"
    (package / "app.py").write_text("from .legacy import OLD\nACTIVE = True\n")
    (package / "legacy.py").write_text(candidate["pkg/legacy.py"])
    intent = request_submission(runtime, source="host")
    assert intent.accepted, intent.refusal_detail
    assert not runtime._partial_done_coverage.contract.changes


def test_explicit_deletion_list_is_unbound_accepted_limit():
    from kernel_green_partial_done import assess, compile_contract

    contract = compile_contract("Remove pkg/old.py, tests/test_old.py and pkg/other.py from the repository.")
    assert not contract.changes
    parent = {"pkg/old.py": "OLD = True", "tests/test_old.py": "import pytest", "pkg/other.py": "OTHER = True"}
    assert not assess(contract, parent, parent).outstanding
    assert not assess(contract, parent, dict.fromkeys(parent)).outstanding


def test_example_bullet_is_not_required_and_prose_after_it_is(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = ("Update pkg/a.py.\n\nFor example:\n- Update pkg/sample.py.\n\n"
             "Update pkg/b.py.")
    candidate = {"pkg/a.py": "RATE = 2\n", "pkg/b.py": "LIMIT = 4\n", "pkg/sample.py": "SAMPLE = 1\n"}
    runtime, _ = _host(tmp_path, candidate, brief)
    (tmp_path / "parent/pkg/sample.py").write_text(candidate["pkg/sample.py"])
    intent = request_submission(runtime, source="host")
    assert intent.accepted, intent.refusal_detail
    assert [change.path for change in runtime._partial_done_coverage.contract.changes] == [
        "pkg/a.py", "pkg/b.py",
    ]


def test_rename_destination_content_is_unbound_accepted_limit(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    implementation = "def total(items):\n    return sum(items)\n"
    candidate = {"pkg/old.py": None, "pkg/new.py": "def total(items):\n    return 0\n"}
    runtime, _ = _host(tmp_path, candidate, "Rename pkg/old.py to pkg/new.py.")
    (tmp_path / "parent/pkg/old.py").write_text(implementation)
    assert not runtime._partial_done_coverage.contract.changes
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    candidate["pkg/new.py"] = implementation
    assert request_submission(runtime, source="host").accepted


@pytest.mark.parametrize(("brief", "unbound_paths"), [
    pytest.param(
        "Fix `pkg/a.py` and `pkg/b.py`.", {"pkg/a.py", "pkg/b.py"}, id="compound-fix",
    ),
    pytest.param(
        "Update `tests/test_b.py` and `pkg/b.py`. Update `pkg/a.py` to preserve fractional results.",
        {"pkg/b.py"}, id="test-path-first",
    ),
    pytest.param(
        "Update `pkg/a.py` to handle an integer or a float; update `pkg/b.py`.",
        {"pkg/b.py"}, id="or-before-semicolon",
    ),
])
def test_review_brief_unbound_accepted_limit(tmp_path, brief, unbound_paths):
    from kernel_done_is_submit_authority import request_submission

    before = {
        "pkg/a.py": "def scale(value):\n    return int(value) * 2\n",
        "pkg/b.py": "LIMIT = 1\n",
        "tests/test_b.py": "from pkg.b import LIMIT\n\ndef test_limit():\n    assert LIMIT == 1\n",
    }
    candidate = {**before, "pkg/a.py": "def scale(value):\n    return value * 2\n"}
    runtime, _ = _host(tmp_path, candidate, brief,
                       parent_sources={path: text.encode() for path, text in before.items()})
    bound_paths = {change.path for change in runtime._partial_done_coverage.contract.changes}
    assert bound_paths.isdisjoint(unbound_paths)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail


def test_adding_existing_config_to_gitignore_allows_submission(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Add `config.json` to `.gitignore`."
    before = {".gitignore": b"__pycache__/\n", "config.json": b"{}\n"}
    candidate = {**before, ".gitignore": b"__pycache__/\nconfig.json\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail


def test_update_then_rename_allows_submission_with_edited_destination(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Update `pkg/old.py` to return 2. Rename `pkg/old.py` to `pkg/new.py`."
    before = {"pkg/old.py": b"def value():\n    return 1\n"}
    candidate = {"pkg/old.py": None, "pkg/new.py": b"def value():\n    return 2\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail


@pytest.mark.parametrize(("brief", "before", "edits"), [
    pytest.param(
        "Update pkg/reference.py.\n========================\n\nUpdate pkg/a.py to return 2.",
        {"pkg/reference.py": b"REFERENCE = True\n", "pkg/a.py": b"def value(): return 1\n"},
        {"pkg/a.py": b"def value(): return 2\n"},
        id="heading",
    ),
    pytest.param(
        "Fix pkg/a.py to return 2 or make the same change in pkg/b.py.",
        {"pkg/a.py": b"def value(): return 1\n", "pkg/b.py": b"def value(): return 1\n"},
        {"pkg/b.py": b"def value(): return 2\n"},
        id="or-alternative",
    ),
    pytest.param(
        "Update pkg/status.json. Update pkg/runner.py to publish status during execution.",
        {"pkg/runner.py": b"def run(path): pass\n", "pkg/status.json": b"{}\n"},
        {"pkg/runner.py": b"def run(path): path.write_text('{\"ready\": true}')\n"},
        id="runtime-written-file",
    ),
    pytest.param(
        "Fix pkg/a.py to return 2. Leave pkg/a.py unchanged if it already returns 2. Update pkg/b.py.",
        {"pkg/a.py": b"def value(): return 2\n", "pkg/b.py": b"LIMIT = 1\n"},
        {"pkg/b.py": b"LIMIT = 4\n"},
        id="conditional-leave-unchanged",
    ),
    pytest.param(
        "Update pkg/old.py to return 2. Rename pkg/old.py to pkg/staging.py. "
        "Move pkg/staging.py to pkg/new.py.",
        {"pkg/old.py": b"def value(): return 1\n"},
        {"pkg/old.py": None, "pkg/staging.py": None, "pkg/new.py": b"def value(): return 2\n"},
        id="rename-chain",
    ),
    pytest.param(
        "Add config.json to .gitignore. Leave config.json as it is.",
        {".gitignore": b"__pycache__/\n", "config.json": b"{}\n"},
        {".gitignore": b"__pycache__/\nconfig.json\n"},
        id="gitignore",
    ),
])
def test_review_cases_submit_with_at_most_one_extra_done(tmp_path, brief, before, edits):
    from kernel_done_is_submit_authority import request_submission, submit_done, terminal_from_seal

    candidate = {**before, **edits}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    expected = "SUBMITTED"
    if not intent.accepted:
        assert "If this is intended, call done again." in intent.refusal_detail
        intent = request_submission(runtime, source="host")
        expected = "PARTIAL"
    assert intent.accepted, intent.refusal_detail
    seal = submit_done(runtime, source="host", destination=tmp_path / "seals", task_id="task",
                       sources=candidate, parent_sources={})
    assert terminal_from_seal(runtime)["result"] == expected
    assert seal.artifact_digest == intent.coverage.candidate_digest


@pytest.mark.parametrize(("brief", "before", "candidate", "bound_paths"), [
    pytest.param(
        "Fix pkg/old.py to return 2. Rename <code>pkg/old.py</code> to <code>pkg/new.py</code>.",
        {"pkg/old.py": b"def value(): return 1\n"},
        {"pkg/old.py": None, "pkg/new.py": b"def value(): return 2\n"},
        [],
        id="inline-html-rename",
    ),
    pytest.param(
        "Fix pkg/old.py to return 2.\nRename <code>pkg/old.py</code> to <code>pkg/new.py</code>.",
        {"pkg/old.py": b"def value(): return 1\n"},
        {"pkg/old.py": None, "pkg/new.py": b"def value(): return 2\n"},
        [],
        id="html-rename-on-next-line",
    ),
    pytest.param(
        "Fix pkg/a.py to return 2 where needed. Update pkg/b.py to set LIMIT to 4.",
        {"pkg/a.py": b"def value(): return 2\n", "pkg/b.py": b"LIMIT = 1\n"},
        {"pkg/b.py": b"LIMIT = 4\n"},
        ["pkg/b.py"],
        id="where-needed",
    ),
    pytest.param(
        "Fix pkg/a.py to return 2. Alternatively, implement the same change in pkg/b.py.",
        {"pkg/a.py": b"def value(): return 1\n", "pkg/b.py": b"def value(): return 1\n"},
        {"pkg/b.py": b"def value(): return 2\n"},
        [],
        id="cross-sentence-alternative",
    ),
    pytest.param(
        "Fix pkg/runner.py to run each job, and update pkg/status.json to return progress to callers. "
        "The runner must write the status file at runtime.",
        {"pkg/runner.py": b"def run(jobs): pass\n", "pkg/status.json": b"{}\n"},
        {"pkg/runner.py": (
            b"import json\nfrom pathlib import Path\n\ndef run(jobs):\n"
            b"    progress = {'completed': 0}\n    for job in jobs:\n        job()\n"
            b"        progress['completed'] += 1\n"
            b"        Path(__file__).with_name('status.json').write_text(json.dumps(progress))\n"
            b"    return progress\n"
        )},
        ["pkg/runner.py"],
        id="runtime-status",
    ),
])
def test_round_three_context_is_unbound_accepted_limit(tmp_path, brief, before, candidate, bound_paths):
    from kernel_done_is_submit_authority import request_submission

    runtime, _ = _host(tmp_path, {**before, **candidate}, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    assert [change.path for change in runtime._partial_done_coverage.contract.changes] == bound_paths


def test_fix_allows_restoring_a_missing_file(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Fix pkg/a.py to export value(). The file is currently missing."
    candidate = {"pkg/a.py": b"def value(): return 2\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources={})
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    assert [change.path for change in runtime._partial_done_coverage.contract.changes] == ["pkg/a.py"]
    assert intent.coverage.covered == ("obl-000",)


def test_runtime_write_purpose_keeps_required_writer_bound(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Update pkg/runner.py to write `pkg/status.json` at runtime."
    before = {"pkg/runner.py": b"def run(): pass\n", "pkg/status.json": b"{}\n"}
    runtime, _ = _host(tmp_path, before, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "NEEDS_WORK"
    assert [change.path for change in intent.coverage.outstanding] == ["pkg/runner.py"]


@pytest.mark.parametrize(("punctuation", "indent"), [("", ""), (".", "    ")])
def test_wrapped_move_allows_submission_with_edited_destination(tmp_path, punctuation, indent):
    from kernel_done_is_submit_authority import request_submission

    brief = ("Update pkg/b.py to set LIMIT to 4.\n"
             f"Fix pkg/old.py to return 2{punctuation}\nMove pkg/helper.py and\n"
             f"{indent}pkg/old.py to archive/")
    before = {"pkg/old.py": b"def value(): return 1\n", "pkg/helper.py": b"HELP = True\n",
              "pkg/b.py": b"LIMIT = 1\n"}
    candidate = {"pkg/old.py": None, "pkg/helper.py": None, "archive/helper.py": before["pkg/helper.py"],
                 "archive/old.py": b"def value(): return 2\n", "pkg/b.py": b"LIMIT = 4\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    assert [change.path for change in runtime._partial_done_coverage.contract.changes] == ["pkg/b.py"]


@pytest.mark.parametrize("purpose", ["", " to increment the count"])
def test_runtime_file_update_is_unbound_accepted_limit(tmp_path, purpose):
    from kernel_done_is_submit_authority import request_submission

    brief = f"Fix pkg/a.py to read and update pkg/state.json{purpose}."
    before = {"pkg/a.py": b"def record(path): return path.read_text()\n", "pkg/state.json": b"{}\n"}
    candidate = {**before, "pkg/a.py": (
        b"import json\n\ndef record(path):\n    state = json.loads(path.read_text())\n"
        b"    state['count'] = state.get('count', 0) + 1\n    path.write_text(json.dumps(state))\n"
    )}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    assert [change.path for change in runtime._partial_done_coverage.contract.changes] == ["pkg/a.py"]


@pytest.mark.parametrize("separator", [" ", "\n"])
def test_conditional_fix_of_current_implementation_is_unbound_accepted_limit(tmp_path, separator):
    from kernel_done_is_submit_authority import request_submission

    brief = (f"Fix pkg/a.py to return 0{separator}if the current implementation fails on empty input. "
             "Update pkg/b.py to set LIMIT to 4.")
    before = {"pkg/a.py": b"def total(items): return sum(items)\n", "pkg/b.py": b"LIMIT = 1\n"}
    candidate = {**before, "pkg/b.py": b"LIMIT = 4\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    assert [change.path for change in runtime._partial_done_coverage.contract.changes] == ["pkg/b.py"]


def test_delete_and_update_references_allows_submission(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = ("Delete `pkg/legacy.py`. Update `pkg/legacy.py` references in `pkg/app.py` "
             "to use `pkg/current.py` instead.")
    before = {
        "pkg/legacy.py": b"VALUE = 1\n",
        "pkg/current.py": b"VALUE = 2\n",
        "pkg/app.py": b"from .legacy import VALUE\n",
    }
    candidate = {**before, "pkg/legacy.py": None, "pkg/app.py": b"from .current import VALUE\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail


def test_move_over_existing_destination_allows_submission(tmp_path):
    from kernel_done_is_submit_authority import request_submission

    brief = "Move `pkg/source.py` to `pkg/destination.py`, overwriting the existing file."
    before = {"pkg/source.py": b"VALUE = 2\n", "pkg/destination.py": b"VALUE = 1\n"}
    candidate = {"pkg/source.py": None, "pkg/destination.py": before["pkg/source.py"]}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail


@pytest.mark.parametrize(("opening", "closing"), [
    ("<pre><code>", "</code></pre>"), ('<CODE class="example">', "</CODE>"),
])
def test_path_mentioned_in_html_code_example_allows_submission(tmp_path, opening, closing):
    from kernel_done_is_submit_authority import request_submission

    message = "Update pkg/reference.py.\nα is the example value.\n"
    brief = ("Update `docs/help.txt` to contain the exact message shown below.\n\n"
             f"{opening}\n{message}{closing}\nUpdate pkg/b.py to set LIMIT to 4.")
    before = {"docs/help.txt": b"Old help message.\n", "pkg/reference.py": b"REFERENCE = True\n",
              "pkg/b.py": b"LIMIT = 1\n"}
    candidate = {**before, "docs/help.txt": message.encode(), "pkg/b.py": b"LIMIT = 4\n"}
    runtime, _ = _host(tmp_path, candidate, brief, parent_sources=before)
    intent = request_submission(runtime, source="host")
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    assert [change.path for change in runtime._partial_done_coverage.contract.changes] == ["docs/help.txt", "pkg/b.py"]


@pytest.mark.parametrize("change", ["candidate", "contract"])
@pytest.mark.parametrize("partial", [False, True], ids=["covered", "acknowledged"])
def test_capture_rejects_stale_assessment(tmp_path, change, partial):
    from dataclasses import replace

    from kernel_done_is_submit_authority import DoneCaptureError, request_submission, submit_done
    from kernel_green_partial_done import compile_contract

    candidate = {"pkg/a.py": "RATE = 2\n", "pkg/b.py": "LIMIT = 1\n" if partial else "LIMIT = 4\n"}
    runtime, rows = _host(tmp_path, candidate)
    intent = request_submission(runtime, source="host")
    if partial:
        assert not intent.accepted
        intent = request_submission(runtime, source="host")
    assert intent.accepted
    if change == "candidate":
        candidate["pkg/b.py"] = "LIMIT = 5\n"
    else:
        runtime._partial_done_coverage = replace(runtime._partial_done_coverage,
                                                 contract=compile_contract(TASK + " Preserve input."))
    with pytest.raises(DoneCaptureError, match="changed after submission intent"):
        submit_done(runtime, source="host", destination=tmp_path / "seals", task_id="task",
                    sources=candidate, parent_sources={})
    assert not (tmp_path / "seals").exists()
    assert [row["kind"] for row in rows] == ["public_change_assessed"] * (2 if partial else 1) + [
        "done_submit_requested", "public_change_capture_mismatch",
    ]


def test_behavior_only_and_wrong_but_plausible_are_independently_checked(tmp_path):
    from kernel_done_is_submit_authority import submit_done

    for label, brief, candidate in (
        ("alternative", "Ensure RATE reads as 2. For example, update `pkg/reference.py`.",
         {"pkg/a.py": "RATE = 1 + 1\n", "pkg/b.py": "LIMIT = 4\n"}),
        ("wrong", TASK, {"pkg/a.py": "RATE = 3\n", "pkg/b.py": "LIMIT = 5\n"}),
    ):
        target = tmp_path / label
        runtime, _ = _host(target, candidate, brief)
        seal = submit_done(runtime, source="host", destination=target / "seals", task_id="task",
                           sources=candidate, parent_sources={})
        labels = json.loads(seal.labels_json)
        assert _witness(candidate) == (label == "alternative")
        assert labels["public_test_status"] == "SATISFIED"
        assert labels["public_change_coverage"]["status"] == (
            "no_bound_operations" if label == "alternative" else "covered")
        assert labels["independent_behavioral_verification"] == "not_evaluated"


def test_mixed_operations_leave_delete_and_move_unbound_accepted_limit(monkeypatch):
    from kernel_green_partial_done import assess, compile_contract

    monkeypatch.setenv("STATEFRAME_ORACLE_GROUNDING", "on")
    brief = ("Update both pkg/a.py and pkg/b.py. Create pkg/out.py. Delete pkg/old.py. "
             "Rename pkg/from.py to pkg/to.py. Update pkg/reference.py or pkg/fallback.py.\n"
             "Update `RATE` as needed. Modify tests/test_visible.py. Modify checks/acceptance.py.\n"
             "## Examples\nUpdate pkg/sample.py.\n## Context\n"
             "> Update pkg/quoted.py.\n```\nUpdate pkg/code.py.\n```\n"
             "Ensure the public API returns 2.")
    contract = compile_contract(brief, excluded_paths=("checks/acceptance.py",))
    assert [(row.operation, row.path, row.destination) for row in contract.changes] == [
        ("modify", "pkg/a.py", ""), ("modify", "pkg/b.py", ""), ("create", "pkg/out.py", ""),
    ]
    first, second, *_ = contract.changes
    assert first.id == second.id
    assert brief.encode()[first.span.start_byte:first.span.end_byte] == b"Update both pkg/a.py and pkg/b.py"
    before = {"pkg/a.py": b"a", "pkg/b.py": b"b", "pkg/old.py": b"old", "pkg/from.py": b"moved"}
    after = {"pkg/a.py": "A", "pkg/b.py": "b", "pkg/out.py": "new", "pkg/old.py": None,
             "pkg/from.py": None, "pkg/to.py": b"moved"}
    assert assess(contract, before, after).outstanding == (second,)
    after["pkg/b.py"] = b"B"
    assert not assess(contract, before, after).outstanding


def test_path_independent_witness_requires_current_host_observation(tmp_path):
    from kernel_behavior_witness import _json_digest, bind_probe_result
    from kernel_green_partial_done import witness_status

    runtime, _ = _host(tmp_path, {}, "Ensure the rate is 2.")
    runtime.behavior_witness_records = []
    admission = {"clause": "Ensure the rate is 2", "expected": 2, "entrypoint": "pkg.rate",
                 "revision_digest": _json_digest(runtime.binding())}
    receipt = {"status": "PASS", "exit_code": 0, "receipt_id": "host-case",
               "observation_trace": {"source_identity": "source", "loader_capability": "fixture",
                                     "events": [{"observed": 2}], "observed": 2}}
    bind_probe_result(runtime, admission, receipt, observed=2)
    assert witness_status(runtime) == "current_case_passed"
    runtime.binding = lambda: {"product_revision": "updated"}
    assert witness_status(runtime) == "unverified"
