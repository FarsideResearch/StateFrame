"""Planning-run request bytes, interruption and resume stay aligned with the pinned baseline."""
from __future__ import annotations

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from acceptance._support import assert_tree_imports, tree_python
from fixtures.process_signals import record_identity, signal_run_owned, signal_run_verified
from stateframe.scripted_endpoint import Script, make_handler
from test_hook_wiring_parity import _write_launchers
from _hero_profile import historical_profile_args
from tools.pinned_tree import pinned_tree


ROOT = Path(__file__).resolve().parents[1]
PIN = "29765b39820fd39800fd7292f52fb5bcb81e6069"
TASK = ("Architecture planning: Decide where the discount calculation belongs.\n"
        "Observation targets: shop/pricing.py\n"
        "Fix the pricing code so the tests pass.")


class _Provider:
    def __init__(self):
        self.arrived = threading.Event()
        self.release = threading.Event()
        self.release_timed_out = threading.Event()
        self.reset()
        provider = self
        script = self.script

        class Handler(make_handler(script)):
            def do_POST(self):  # noqa: N802
                if self.path != "/v1/chat/completions":
                    return super().do_POST()
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                provider.raw.append(raw)
                if len(provider.raw) == provider.reject:
                    self._send(400, {"error": {
                        "message": "This model's maximum context length is 32768 tokens.",
                        "code": "context_length_exceeded",
                    }})
                    return
                if provider.pause and len(provider.raw) == provider.pause:
                    provider.arrived.set()
                    if not provider.release.wait(scaled(90)):
                        provider.release_timed_out.set()
                    return
                reader = self.rfile
                try:
                    self.rfile = io.BytesIO(raw)
                    return super().do_POST()
                finally:
                    self.rfile = reader

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.endpoint = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)

    def reset(self, *, pause=None, reject=None):
        document = json.loads((ROOT / "examples/discount_bug.script.json").read_text())
        if reject:
            _, edit, checks, done = document["steps"]
            document["steps"] = [{**edit, "also": [checks, done]}]
        fresh = Script(document)
        if hasattr(self, "script"):
            self.script.__dict__.update(vars(fresh))
        else:
            self.script = fresh
        self.raw = []
        self.pause = pause
        self.reject = reject
        self.arrived.clear()
        self.release.clear()
        self.release_timed_out.clear()

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, exc_type, *_exc):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(timeout=scaled(10))
        assert not self.worker.is_alive(), "provider server did not stop after shutdown"
        if exc_type is None:
            assert not self.release_timed_out.is_set(), (
                "provider handler did not reach the release signal")


def _run_bounded(command, *, env, step, timeout):
    try:
        return subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{step}: subprocess did not finish before its timeout", pytrace=False)


def _child_processes(process, *, step):
    result = _run_bounded(
        ["pgrep", "-P", str(process.pid)], env=None, step=step, timeout=scaled(10))
    assert result.returncode == 0, f"{step}: child process was not found"
    return result.stdout.split()


def _communicate(process, run, *, step):
    try:
        return process.communicate(timeout=scaled(90))
    except subprocess.TimeoutExpired:
        if process.poll() is None:
            signal_run_owned(
                run, process, signal.SIGKILL, deadline=time.monotonic() + scaled(90),
                what=f"{step} timeout cleanup", require_checkpoint_saved=False)
        pytest.fail(f"{step}: StateFrame process did not exit after release", pytrace=False)


def _launch_args(tmp_path, checkout, tag, provider, *, allocator):
    python = tree_python(checkout / "src", tmp_path / f"python-{tag}")
    assert_tree_imports(python, checkout / "src", Path(checkout.anchor))
    launcher, wrapper = tmp_path / "launcher.py", tmp_path / "child_wrapper.py"
    _write_launchers(launcher, wrapper)
    run, repo = tmp_path / "run", tmp_path / "repo"
    env = {**os.environ, "STATEFRAME_HOME": isolated_stateframe_home(),
           "STATEFRAME_WORKING_SET_ALLOCATOR": allocator,
           "STATEFRAME_FINAL_CACHE_LAYOUT": allocator, "STATEFRAME_CHECKPOINT_MIN_FREE_BYTES": "0"}
    env.pop("PYTHONPATH", None)
    return [python, str(launcher), str(wrapper), str(tmp_path / f"{tag}.json")], run, repo, env


def _run_command(args, run, repo, provider):
    return [*args, "run", "--repo", str(repo), "--task", TASK,
            "--profile", "r2hc3", "--endpoint", provider.endpoint, "--model", "scripted", "--run-dir", str(run),
            "--test-python", sys.executable, "--no-run-env", "--max-turns", "16", "--quiet"]


def _checked_run(command, env, *, step):
    result = _run_bounded(command, env=env, step=step, timeout=scaled(300))
    assert result.returncode == 0, f"{step} failed:\n{result.stdout}{result.stderr}"


def _wire(run):
    return [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]


def _interrupt_and_resume(args, run, repo, env, provider, *, profile_args=()):
    command = [*_run_command(args, run, repo, provider), *profile_args]
    with subprocess.Popen(command, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            assert provider.arrived.wait(scaled(180)), (
                f"run did not reach provider interruption; host exit={process.poll()}")
            before_resume = list(provider.raw)
            children = _child_processes(process, step="planning interruption child discovery")
            assert len(children) == 1, f"planning interruption did not reach one engine child: {children}"
            child = int(children[0])
            identity = record_identity(child, launched_after=0, command_fragment="_child.py")
            signal_run_verified(run, child, identity, signal.SIGKILL,
                                deadline=time.monotonic() + scaled(90), what="planning parity")
            checkpoints = list((run / "checkpoints").glob("*/state.pkl"))
            assert checkpoints
            for checkpoint in checkpoints:
                assert b"_plan_observation" not in zlib.decompress(checkpoint.read_bytes())
            provider.release.set()
            _communicate(process, run, step="interrupted planning run")
        finally:
            if process.poll() is None:
                signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic(),
                                 what="planning parity cleanup", require_checkpoint_saved=False)
    _checked_run([*args, "resume", str(run), "--endpoint", provider.endpoint], env,
                 step="planning resume")
    provider.script.assert_consumed()
    return before_resume, list(provider.raw[len(before_resume):]), _wire(run)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("allocator", ["off", "on"])
def test_f038_committing_architecture_plan_off_request_bytes_match_pinned_099(
        tmp_path, tmp_path_factory, allocator):
    baseline = pinned_tree(PIN, tmp_path_factory)
    shutil.copytree(ROOT / "examples/discount_bug", tmp_path / "repo")
    with _Provider() as provider:
        actual = []
        for checkout, tag in ((baseline, "base"), (ROOT, "current")):
            provider.reset(pause=2)
            args, run, repo, env = _launch_args(
                tmp_path, checkout, tag, provider, allocator=allocator)
            profile_args = historical_profile_args(checkout, baseline, env)
            interrupted, resumed, reconstructed = _interrupt_and_resume(
                args, run, repo, env, provider, profile_args=profile_args)
            assert len(interrupted) == 2 and resumed and reconstructed
            run.rename(tmp_path / f"run-{tag}")
            provider.reset(reject=1)
            _checked_run([*_run_command(args, run, repo, provider), *profile_args], env,
                         step=f"{tag} planning run")
            provider.script.assert_consumed()
            assert len(provider.raw[1]) < len(provider.raw[0])
            assert any(event["kind"] == "capacity_retry" for event in measurement_events(run))
            actual.append((interrupted, resumed, reconstructed, list(provider.raw)))
            run.rename(tmp_path / f"retry-{tag}")
        assert actual[0] == actual[1]
