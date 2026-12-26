"""F038 provider bytes and effects against a pinned release and a shared profile."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from _hero_profile import historical_profile_args
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from acceptance._support import assert_tree_imports, tree_python
from engine_run import start_monitored
from fixtures.process_signals import record_identity, signal_run_verified
from test_hook_wiring_parity import _write_launchers
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree

from stateframe.replay_tape import first_difference
from stateframe.scripted_endpoint import Script, make_handler

ROOT = Path(__file__).resolve().parents[1]
PIN = "29765b39820fd39800fd7292f52fb5bcb81e6069"
PUBLIC_RELEASE = "3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f"  # 0.12.8
PROFILE = Path("src/stateframe/profiles/r2hc3.json")
REGISTRY = Path("src/stateframe/engine/switch-registry.json")
TARGET = "shop/pricing.py"
TASK = ("Architecture planning: Decide where the discount calculation belongs.\n"
        f"Observation targets: {TARGET}\n"
        "Fix the pricing code so the tests pass.")

_RETIRED_GAPS = {
    "STATEFRAME_GAPS_FAILURE_CARDS": "on",
    "STATEFRAME_GAPS_GUIDANCE_MODELS": "",
    "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE": "on",
    "STATEFRAME_GAPS_NAVIGATION": "on",
    "STATEFRAME_GAPS_SURFACE_COVERAGE": "on",
}
_PLANNING_SWITCH = "STATEFRAME_PLAN_OBSERVATION_VALUE"
_HERO_SOURCE_EVIDENCE = "STATEFRAME_HERO_SOURCE_EVIDENCE"
_HISTORY_SWITCHES = {
    "STATEFRAME_HISTORY_CAP": "2048",
    "STATEFRAME_HISTORY_DIGEST_IDS": "off",
    "STATEFRAME_HISTORY_FINDINGS": "on",
}
_ALLOCATOR_SWITCHES = ("STATEFRAME_WORKING_SET_ALLOCATOR", "STATEFRAME_FINAL_CACHE_LAYOUT")
_NO_OBSERVATION = (b"[Architecture observation]", b"Estimate the value of evidence")


class _Provider:
    def __init__(self):
        self.reset()
        provider = self
        script = self.script

        class Handler(make_handler(script)):
            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    return super().do_POST()
                assert self.headers.get("Content-Encoding") is None
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                provider.raw.append(raw)
                if len(provider.raw) == provider.reject:
                    self._send(400, {"error": {
                        "message": "This model's maximum context length is 32768 tokens.",
                        "code": "context_length_exceeded",
                    }})
                    return
                if provider.pause and len(provider.raw) == provider.pause:
                    release = provider.release
                    release_timed_out = provider.release_timed_out
                    provider.arrived.set()
                    if not release.wait(scaled(90)):
                        release_timed_out.set()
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
        self.arrived = threading.Event()
        self.release = threading.Event()
        self.release_timed_out = threading.Event()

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
        return subprocess.run(command, check=False, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{step}: subprocess did not finish before its timeout", pytrace=False)


def _child_processes(process, *, step):
    result = _run_bounded(
        ["pgrep", "-P", str(process.pid)], env=None, step=step, timeout=scaled(10))
    assert result.returncode == 0, f"{step}: child process was not found\n{result.stdout}{result.stderr}"
    return result.stdout.split()


def _communicate(process, *, step, timeout):
    try:
        return process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"{step}: StateFrame did not exit\n"
                    f"stdout:\n{error.stdout}\nstderr:\n{error.stderr}", pytrace=False)


def _read_json(path):
    return json.loads(path.read_bytes())


def _shared_profile(baseline, current, path):
    pinned = _read_json(baseline / PROFILE)
    switches = pinned["switches"]
    old_registry = set(_read_json(baseline / REGISTRY)["switches"])
    new_registry = set(_read_json(current / REGISTRY)["switches"])
    # The profile also carries host and legacy inputs outside both engine registries.
    retired = {name: switches[name] for name in switches.keys() & (old_registry - new_registry)}
    assert retired == _RETIRED_GAPS
    assert _PLANNING_SWITCH not in old_registry | new_registry
    assert _HERO_SOURCE_EVIDENCE not in old_registry and _HERO_SOURCE_EVIDENCE in new_registry
    assert _HERO_SOURCE_EVIDENCE not in switches
    assert (_HISTORY_SWITCHES.keys() | set(_ALLOCATOR_SWITCHES)) <= old_registry & new_registry
    assert {name: switches[name] for name in _HISTORY_SWITCHES} == _HISTORY_SWITCHES

    # In 0.9.9 the truth projections require runtime inputs with no production writers.
    # The empty guidance allow-list also excludes this model. Compare the pinned engine
    # with and without these settings below so this source finding is tested on the wire.
    for name in retired:
        del switches[name]
    path.write_text(json.dumps(pinned), encoding="utf-8")
    return path


def _launch_args(tmp_path, checkout, tag, *, allocator, expected_release=None):
    python = tree_python(checkout / "src", tmp_path / f"python-{tag}")
    assert_tree_imports(python, checkout / "src", Path(checkout.anchor))
    launcher, wrapper = tmp_path / "launcher.py", tmp_path / "child_wrapper.py"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("STATEFRAME_", "REACT_"))
           and key not in ("PYTHONPATH", "LLAMA_CPP_TOKENIZE_URL")}
    env.update({name: allocator for name in _ALLOCATOR_SWITCHES})
    env.update(STATEFRAME_HOME=isolated_stateframe_home(),
               STATEFRAME_CHECKPOINT_MIN_FREE_BYTES="0", PYTHONDONTWRITEBYTECODE="1")
    args = [python, "-B", str(launcher), str(wrapper), str(tmp_path / f"{tag}.json")]
    release = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if expected_release is not None:
        assert release == expected_release
    version = _run_bounded([*args, "--version"], env=env, step=tag, timeout=scaled(10))
    assert version.returncode == 0 and version.stdout.strip() == f"stateframe {release}", version
    return args, env


def _run_command(args, run, repo, provider, profile):
    return [*args, "run", "--repo", str(repo), "--task", TASK,
            "--profile", str(profile), "--endpoint", provider.endpoint, "--model", provider.script.model,
            "--run-dir", str(run),
            "--test-python", sys.executable, "--no-run-env", "--max-turns", "16", "--quiet"]


def _checked_run(command, run, env, *, step):
    timeout = scaled(300)
    with start_monitored(command, env=env, run_dir=run, step=step, expected_seconds=timeout) as process:
        stdout, stderr = _communicate(process, step=step, timeout=timeout)
        assert process.returncode == 0, f"{step} exited {process.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}"


def _wire(run):
    return [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]


def _wire_difference(expected, actual, *, step):
    if len(actual) != len(expected):
        return f"{step}: expected {len(expected)} requests, got {len(actual)}"
    for number, (reference, observed) in enumerate(zip(expected, actual, strict=True), 1):
        if reference != observed:
            return f"{step}, request {number}: {first_difference(reference, observed)}"
    return None


def _assert_wire_equal(expected, actual, *, step):
    difference = _wire_difference(expected, actual, step=step)
    if difference is not None:
        pytest.fail(difference, pytrace=False)


def _wait_for_provider(process, arrived, *, deadline, step):
    while True:
        returncode = process.poll()
        if returncode is not None:
            raise AssertionError(
                f"{step}: StateFrame exited {returncode} before the second provider request\n"
                f"stdout:\n{process.stdout_text}\nstderr:\n{process.stderr_text}")
        if arrived.wait(min(0.1, max(0, deadline - time.monotonic()))):
            return
        assert time.monotonic() < deadline, (
            f"{step}: second provider request missed deadline\n"
            f"stdout:\n{process.stdout_text}\nstderr:\n{process.stderr_text}")


def _checkpoint_sends(run):
    snapshots = list((run / "checkpoints").glob("*/state.pkl"))
    assert snapshots, "interruption did not leave a checkpoint"
    sends = set()
    for snapshot in snapshots:
        meta = _read_json(snapshot.with_name("checkpoint.json"))
        state = zlib.decompress(snapshot.read_bytes())
        assert len(state) == meta["state_bytes"]
        assert hashlib.sha256(state).hexdigest() == meta["state_sha256"]
        assert b"_plan_observation" not in state
        sends.add(meta["sends"])
    assert 1 in sends and sends <= {1, 2}, sends
    return sends


def _interrupt_and_resume(command, args, run, env, provider, *, step):
    started = time.time()
    timeout = scaled(180)
    with start_monitored(command, env=env, run_dir=run, step=step, expected_seconds=timeout) as process:
        try:
            _wait_for_provider(process, provider.arrived, deadline=time.monotonic() + timeout, step=step)
            before = list(provider.raw)
            assert len(before) == 2 and provider.script.position == 1
            _assert_wire_equal(before, _wire(run), step=f"{step} before interruption")
            (child,) = _child_processes(process, step=f"{step} child discovery")
            identity = record_identity(int(child), launched_after=started, command_fragment="_child.py")
            signal_run_verified(run, int(child), identity, signal.SIGKILL,
                                deadline=time.monotonic() + scaled(90), what=step)
            checkpoint_sends = _checkpoint_sends(run)
        finally:
            provider.release.set()
        stdout, stderr = _communicate(process, step=step, timeout=scaled(90))
        assert process.returncode != 0, f"{step}: interrupted run reported success\n{stdout}\n{stderr}"
        assert not provider.release_timed_out.is_set(), f"{step}: provider released before interruption"

    _checked_run([*args, "resume", str(run), "--endpoint", provider.endpoint], run, env, step=f"{step} resume")
    provider.script.assert_consumed()
    resumed = provider.raw[len(before):]
    reconstructed = _wire(run)
    assert len(resumed) == 3, f"{step}: expected pending send and two live sends"
    _assert_wire_equal(before[1:], resumed[:1], step=f"{step} pending redelivery")
    _assert_wire_equal([before[0], *resumed], reconstructed, step=f"{step} reconstructed")
    assert not (run / "resume-divergence.json").exists()
    checkpoint = _read_json(run / "spec.json")["resume"]["checkpoint"]
    assert checkpoint["sends"] in checkpoint_sends, checkpoint
    assert '"checkpoint_verified"' in (run / "engine.log").read_text(encoding="utf-8")
    return before, resumed, reconstructed


def _assert_effects(run, repo, checkout, profile, allocator, raw, *, requests, retired):
    spec = _read_json(run / "spec.json")
    assert Path(spec["engine_dir"]).resolve() == checkout / "src/stateframe/engine"
    assert spec["profile"] == str(profile)
    assert spec["public_row"]["msg"] == TASK
    assert spec["public_row"]["entry"]["path"] == TARGET
    assert spec["public_row"]["public_check_paths"] == ["tests/test_pricing.py"]
    environment = spec["environment"]
    assert {name: environment.get(name) for name in _HISTORY_SWITCHES} == _HISTORY_SWITCHES
    assert all(environment.get(name) == allocator for name in _ALLOCATOR_SWITCHES)
    assert {name: environment[name] for name in _RETIRED_GAPS.keys() & environment.keys()} == retired
    registry = _read_json(checkout / REGISTRY)["switches"]
    if _PLANNING_SWITCH in registry:
        assert environment[_PLANNING_SWITCH] == "off"
    else:
        # The run spec can record a retired setting supplied in an old profile.
        # The request and event assertions prove it no longer has an effect.
        assert environment.get(_PLANNING_SWITCH) == _read_json(profile)["switches"].get(_PLANNING_SWITCH)
    if _HERO_SOURCE_EVIDENCE in registry:
        assert environment[_HERO_SOURCE_EVIDENCE] == "off"
    else:
        assert _HERO_SOURCE_EVIDENCE not in environment
    assert all(marker not in body for body in raw for marker in _NO_OBSERVATION)
    assert not any(event["kind"].startswith("plan_observation_") for event in measurement_events(run))

    summary = _read_json(run / "summary.json")
    assert summary["runtime_outcome"] == "completed" and summary["artifact"] == "saved", summary
    assert summary["requests"] == requests and summary["succeeded"], summary
    source_hash = _read_json(checkout / "src/stateframe/engine/ENGINE_SOURCE.json")["source_hash"]
    assert summary["engine_source_hash"] == spec["engine_source"]["source_hash"] == source_hash
    assert summary["tests_before"]["passed"] is False and summary["tests_after"]["passed"] is True
    assert summary["files_changed"] == [TARGET] and summary["test_files_changed"] == []
    assert (repo / TARGET).read_bytes() == (ROOT / "examples/discount_bug" / TARGET).read_bytes()
    diff = (run / "final.diff").read_text(encoding="utf-8")
    assert "-    return round(price * percent / 100, 2)" in diff
    assert "+    return round(price * (100 - percent) / 100, 2)" in diff
    return diff


def _exercise(tmp_path, checkout, tag, args, env, provider, *, profile, allocator, retired):
    run, repo = tmp_path / "run", tmp_path / "repo"
    command = _run_command(args, run, repo, provider, profile)
    provider.reset(pause=2)
    before, resumed, reconstructed = _interrupt_and_resume(command, args, run, env, provider, step=tag)
    resumed_diff = _assert_effects(run, repo, checkout, profile, allocator, provider.raw,
                                   requests=4, retired=retired)
    run.rename(tmp_path / f"run-{tag}")

    provider.reset(reject=1)
    _checked_run(command, run, env, step=f"{tag} capacity retry")
    provider.script.assert_consumed()
    retry = list(provider.raw)
    assert len(retry) == 2 and len(retry[1]) < len(retry[0]), f"{tag}: no smaller capacity retry"
    retry_events = [event for event in measurement_events(run) if event["kind"] == "capacity_retry"]
    assert len(retry_events) == 1, retry_events
    retry_diff = _assert_effects(run, repo, checkout, profile, allocator, retry, requests=2, retired=retired)
    assert retry_diff == resumed_diff
    run.rename(tmp_path / f"retry-{tag}")
    return {
        "before interruption": before,
        "resumed provider": resumed,
        "reconstructed": reconstructed,
        "capacity retry": retry,
    }


@pytest.mark.host_sandbox
@pytest.mark.parametrize("allocator", ["off", "on"])
def test_f038_retired_planning_setting_preserves_current_requests(
        tmp_path, tmp_path_factory, allocator):
    baseline = pinned_tree(PIN, tmp_path_factory)
    published = pinned_tree(PUBLIC_RELEASE, tmp_path_factory)
    adjacent = pinned_tree("bb944536076c2210b108eb1d6f94516d48f08ff4", tmp_path_factory)
    shutil.copytree(ROOT / "examples/discount_bug", tmp_path / "repo")
    _write_launchers(tmp_path / "launcher.py", tmp_path / "child_wrapper.py")
    neutral = _shared_profile(baseline, ROOT, tmp_path / "shared-profile.json")
    legacy_profile = tmp_path / "legacy-planning-profile.json"
    legacy = _read_json(neutral)
    legacy["switches"][_PLANNING_SWITCH] = "on"
    legacy_profile.write_text(json.dumps(legacy), encoding="utf-8")
    base_args, base_env = _launch_args(tmp_path, baseline, "base", allocator=allocator, expected_release="0.9.9")
    published_args, published_env = _launch_args(tmp_path, published, "published", allocator=allocator,
                                                expected_release="0.12.8")
    published_registry = _read_json(published / REGISTRY)["switches"]
    assert _PLANNING_SWITCH in published_registry and _HERO_SOURCE_EVIDENCE in published_registry
    assert _RETIRED_GAPS.keys().isdisjoint(published_registry)
    published_env.update({_PLANNING_SWITCH: "off", _HERO_SOURCE_EVIDENCE: "off"})
    adjacent_args, adjacent_env = _launch_args(tmp_path, adjacent, "adjacent", allocator=allocator,
                                              expected_release="0.12.54")
    adjacent_env[_HERO_SOURCE_EVIDENCE] = "off"
    current_args, current_env = _launch_args(tmp_path, ROOT, "current", allocator=allocator)
    # Preserve the historian's legacy source fitting only where the switch exists.
    flag, adjusted = historical_profile_args(ROOT, baseline, current_env)
    assert flag == "--profile"
    assert _read_json(Path(adjusted)) == _read_json(neutral)
    assert current_env[_HERO_SOURCE_EVIDENCE] == "off" and _HERO_SOURCE_EVIDENCE not in base_env

    with _Provider() as provider:
        historical = _exercise(tmp_path, baseline, "historical", base_args, base_env, provider,
                               profile=baseline / PROFILE, allocator=allocator, retired=_RETIRED_GAPS)
        compatible_base = _exercise(tmp_path, baseline, "base", base_args, base_env, provider,
                                    profile=neutral, allocator=allocator, retired={})
        released = _exercise(tmp_path, published, "published", published_args, published_env, provider,
                             profile=neutral, allocator=allocator, retired={})
        previous = _exercise(tmp_path, adjacent, "adjacent", adjacent_args, adjacent_env, provider,
                             profile=neutral, allocator=allocator, retired={})
        current = _exercise(tmp_path, ROOT, "current", current_args, current_env, provider,
                            profile=neutral, allocator=allocator, retired={})
        legacy_current = _exercise(tmp_path, ROOT, "current-legacy", current_args, current_env, provider,
                                   profile=legacy_profile, allocator=allocator, retired={})

    differences = []
    for reference, observed, comparison in (
        (historical, compatible_base, "0.9.9 original / shared"),
        (previous, current, "signed 0.12.54 / current on shared profile"),
        (current, legacy_current, "current profile without / with the retired planning setting"),
    ):
        for phase, requests in reference.items():
            difference = _wire_difference(requests, observed[phase], step=f"{comparison}: {phase}")
            if difference is not None:
                differences.append(difference)
    # Check stable historical request bytes directly. Later resume turns
    # carry different check guidance. Full comparisons use the more recent
    # pinned release and the two current profiles above.
    stable = {"before interruption": None, "capacity retry": None,
              "resumed provider": 1, "reconstructed": 2}
    for phase, end in stable.items():
        reference = [expected_current_request(body, TASK) for body in released[phase][:end]]
        difference = _wire_difference(reference, current[phase][:end], step=f"0.12.8 / current: {phase}")
        if difference is not None:
            differences.append(difference)
    if differences:
        pytest.fail("\n".join(differences), pytrace=False)


def test_f038_wire_comparison_rejects_a_changed_observation_target():
    pending = b'{"messages":[{"role":"tool","content":"shop/pricing.py"}]}'
    bad_resume = pending.replace(b"shop/pricing.py", b"shop/checkout.py")
    with pytest.raises(pytest.fail.Exception, match=r"pending redelivery, request 1: .*checkout.py"):
        _assert_wire_equal([pending], [bad_resume], step="pending redelivery")


def test_f038_provider_wait_reports_an_early_exit(tmp_path):
    command = [sys.executable, "-B", "-c",
               "import sys; print('reached preflight'); print('refused', file=sys.stderr); sys.exit(3)"]
    with (
        start_monitored(command, run_dir=tmp_path, step="preflight") as process,
        pytest.raises(AssertionError, match=r"(?s)exited 3.*stdout:.*reached preflight.*stderr:.*refused"),
    ):
        _wait_for_provider(process, threading.Event(), deadline=time.monotonic() + scaled(5), step="preflight")
