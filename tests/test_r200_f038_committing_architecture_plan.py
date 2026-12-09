"""Planning observations at the provider, tool-admission and evidence boundaries."""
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
import zlib
from copy import deepcopy
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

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
SWITCH = "STATEFRAME_PLAN_OBSERVATION_VALUE"
TASK = ("Architecture planning: Decide where the discount calculation belongs.\n"
        "Observation targets: shop/pricing.py\n"
        "Fix the pricing code so the tests pass.")
PANEL = "[Architecture observation]"


def _proposal():
    outcomes = [
        {"result": "A boundary already exists", "probability": 500, "decision": 0, "losses": [0, 100]},
        {"result": "The boundary is absent", "probability": 500, "decision": 1, "losses": [80, 20]},
    ]
    return {"fork": "Where does discount logic live?", "decisions": ["Use pricing", "Add a policy"],
            "prior_losses": [40, 60], "observations": [
        {"path": "shop/pricing.py", "first": 4, "last": 5, "cost": 5, "outcomes": outcomes},
        {"path": "shop/pricing.py", "first": 4, "last": 4, "cost": 15, "outcomes": outcomes},
        {"path": "missing.py", "first": 1, "last": 1, "cost": 0, "outcomes": outcomes},
    ]}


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
                body = json.loads(raw)
                provider.raw.append(raw)
                is_advisory = body["messages"][0]["content"].startswith(
                    "Estimate the value of evidence")
                if provider.fail_advisory and is_advisory:
                    provider.advisories += 1
                    self._send(503, {"error": {"message": "advisory endpoint unavailable"}})
                    return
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
                if is_advisory:
                    provider.advisories += 1
                    self._send(200, {"choices": [{"finish_reason": "stop", "message": {
                        "role": "assistant", "content": json.dumps(_proposal())}}]})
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

    def reset(self, *, enabled=False, pause=None, reject=None, fail_advisory=False):
        document = json.loads((ROOT / "examples/discount_bug.script.json").read_text())
        # A local host-selected read must traverse the same native tool admission.
        if enabled:
            document["steps"].pop(0)
        elif reject:
            _, edit, checks, done = document["steps"]
            document["steps"] = [{**edit, "also": [checks, done]}]
        fresh = Script(document)
        if hasattr(self, "script"):
            self.script.__dict__.update(vars(fresh))
        else:
            self.script = fresh
        self.advisories = 0
        self.raw = []
        self.pause = pause
        self.reject = reject
        self.fail_advisory = fail_advisory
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


def _launch_args(tmp_path, checkout, tag, provider, *, allocator, value):
    python = tree_python(checkout / "src", tmp_path / f"python-{tag}")
    assert_tree_imports(python, checkout / "src", Path(checkout.anchor))
    launcher, wrapper = tmp_path / "launcher.py", tmp_path / "child_wrapper.py"
    _write_launchers(launcher, wrapper)
    run, repo = tmp_path / "run", tmp_path / "repo"
    env = {**os.environ, "STATEFRAME_HOME": isolated_stateframe_home(),
           "STATEFRAME_WORKING_SET_ALLOCATOR": allocator,
           "STATEFRAME_FINAL_CACHE_LAYOUT": allocator, "STATEFRAME_CHECKPOINT_MIN_FREE_BYTES": "0"}
    env.pop("PYTHONPATH", None)
    env.pop(SWITCH, None)
    if value is not None:
        env[SWITCH] = value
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
                has_observation = b"_plan_observation" in zlib.decompress(checkpoint.read_bytes())
                assert has_observation == (env.get(SWITCH) == "on")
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
@pytest.mark.parametrize("allocator,value", [("off", "false"), ("on", None)])
def test_f038_committing_architecture_plan_off_request_bytes_match_pinned_099(
        tmp_path, tmp_path_factory, allocator, value):
    baseline = pinned_tree(PIN, tmp_path_factory)
    shutil.copytree(ROOT / "examples/discount_bug", tmp_path / "repo")
    with _Provider() as provider:
        actual = []
        for checkout, tag, switch in ((baseline, "base", None), (ROOT, "current", value)):
            provider.reset(pause=2)
            args, run, repo, env = _launch_args(
                tmp_path, checkout, tag, provider, allocator=allocator, value=switch)
            profile_args = historical_profile_args(checkout, baseline, env)
            interrupted, resumed, reconstructed = _interrupt_and_resume(
                args, run, repo, env, provider, profile_args=profile_args)
            assert len(interrupted) == 2 and resumed and reconstructed
            assert provider.advisories == 0
            assert not any(event["kind"].startswith("plan_observation_")
                           for event in measurement_events(run))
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


def test_f038_committing_architecture_plan_switch_defaults_off(monkeypatch):
    from kernel_stateframe_runtime import _PlanObservation
    from stateframe import runner

    monkeypatch.delenv(SWITCH, raising=False)
    assert SWITCH in runner.OPT_IN_SWITCHES
    assert SWITCH in runner.engine_switches()
    assert SWITCH not in runner.resolve_opt_in_switches()
    assert _PlanObservation.from_task("Fix the pricing code.") is None
    monkeypatch.setenv(SWITCH, "false")
    assert runner.resolve_opt_in_switches()[SWITCH] == "off"


def _assert_evidence_and_budget_guards(tmp_path, monkeypatch):
    from kernel_source_delivery import deliver_source
    from kernel_stateframe_framefit5 import VOLATILE_TAIL_MARKER, plan_observation_tail
    from kernel_stateframe_runtime import _PlanObservation, _PlanRead, _plan_observation_fits

    target = tmp_path / "source.txt"
    original = b"existing boundary\n"
    target.write_bytes(original)
    revision = "sha256:" + hashlib.sha256(original).hexdigest()
    read = _PlanRead(target.name, revision, 1, 1, "test-read")
    opportunity = _PlanObservation("Where is the boundary?", (target.name,), read=read)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path))
    result = deliver_source(original, target.name, 0, args=read.arguments()).text
    transcript = [
        {"role": "assistant", "tool_calls": [{"id": read.call_id, "function": {
            "name": "read", "arguments": json.dumps(read.arguments())}}]},
        {"role": "tool", "tool_call_id": read.call_id, "content": result},
        {"role": "user", "content": VOLATILE_TAIL_MARKER},
    ]
    assert opportunity.current_result(runtime, transcript) == revision
    from kernel_working_set_render import SHARED_READ_NOTICE

    shared = deepcopy(transcript)
    shared[1]["content"] = SHARED_READ_NOTICE
    shared.append({"role": "user", "content": original.decode()})
    identity = SimpleNamespace(path=target.name, revision=revision, first_line=1, last_line=1,
                               payload_sha256=revision.removeprefix("sha256:"))
    witness = SimpleNamespace(slot_id="capture", mode="FULL", receipt_identity=identity)
    slot = SimpleNamespace(key="capture", capture_ids=("actual-read",))
    cert = SimpleNamespace(snapshot=SimpleNamespace(sources=(slot,)), witnesses=(witness,))
    assert opportunity.current_result(runtime, shared) is None
    assert opportunity.current_result(runtime, shared, certificate=cert) == revision
    for obj, field, wrong in ((witness, "mode", "DEGRADED"), (slot, "capture_ids", ()),
                              (identity, "path", "other"), (identity, "revision", "stale"),
                              (identity, "first_line", 2), (identity, "payload_sha256", "wrong")):
        with monkeypatch.context() as patch:
            patch.setattr(obj, field, wrong)
            assert opportunity.current_result(runtime, shared, certificate=cert) is None
    forged = deepcopy(transcript)
    forged[1]["tool_call_id"] = "different-call"
    assert opportunity.current_result(runtime, forged) is None
    forged[1]["tool_call_id"] = read.call_id
    forged[1]["content"] = result.replace("existing boundary", "invented boundary")
    assert opportunity.current_result(runtime, forged) is None
    target.write_text("changed boundary\n")
    assert opportunity.current_result(runtime, transcript) is None

    panel = opportunity.panel()
    annotated = plan_observation_tail(transcript, panel, add=True)
    assert plan_observation_tail(annotated, panel, add=True) == annotated
    assert plan_observation_tail(annotated, panel, add=False) == transcript
    baseline, trial = {"messages": transcript}, {"messages": annotated}
    capture = SimpleNamespace(journal=SimpleNamespace())
    with monkeypatch.context() as patch:
        patch.setattr("kernel_request_candidate.detached_context",
                      lambda capture, runtime: (SimpleNamespace(), SimpleNamespace()))

        def fitting(capture, runtime, body, **kwargs):
            fitted = deepcopy(body)
            if PANEL in fitted["messages"][-1]["content"]:
                fitted["messages"][1]["content"] = "Evidence lost under pressure"
            return SimpleNamespace(body=fitted)

        patch.setattr("kernel_final_wire_allocation.build_qualified_request", fitting)
        assert not _plan_observation_fits(capture, runtime, baseline, trial, panel, "", "", None)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("allocator", ["off", "on"])
def test_f038_committing_architecture_plan_on_path_is_bounded_and_idempotent(
        tmp_path, monkeypatch, allocator):
    from kernel_menu_composer import rank_plan_observations

    proposal = _proposal()

    def feasible(path, first, last):
        return path == "shop/pricing.py"

    selected = rank_plan_observations(json.dumps(proposal), feasible)
    assert (selected.first, selected.last, selected.net_value) == (4, 5, 25000)
    assert rank_plan_observations(json.dumps(proposal), lambda *_: False).path is None
    proposal["observations"][0]["outcomes"][0]["probability"] = True
    assert rank_plan_observations(json.dumps(proposal), feasible) is None
    assert rank_plan_observations(" " * 8193, feasible) is None
    _assert_evidence_and_budget_guards(tmp_path, monkeypatch)

    shutil.copytree(ROOT / "examples/discount_bug", tmp_path / "repo")
    with _Provider() as provider:
        provider.reset(enabled=True, pause=2 if allocator == "on" else None)
        args, run, repo, env = _launch_args(
            tmp_path, ROOT, "enabled", provider, allocator=allocator, value="on")
        if allocator == "on":
            interrupted, resumed, _ = _interrupt_and_resume(args, run, repo, env, provider)
            assert interrupted[-1] == resumed[0]
            raw = [interrupted[0], *resumed]
        else:
            _checked_run(_run_command(args, run, repo, provider), env,
                         step="enabled plan-observation run")
            raw = provider.raw
        provider.script.assert_consumed()
        assert provider.advisories == 1
        requests = [json.loads(body) for body in raw]

    events = [event for event in measurement_events(run)
              if event["kind"].startswith("plan_observation_")]
    assert [event["kind"] for event in events] == [
        "plan_observation_proposal", "plan_observation_selected",
        "plan_observation_delivered", "plan_observation_commitment",
    ]
    assert events[0]["status"] == "valid"
    selection, delivered, commitment = events[1:]
    for field in ("call_id", "path", "revision", "first", "last"):
        assert selection[field] == delivered[field]
    assert commitment["observation_call_id"] == selection["call_id"]
    assert commitment["result_delivered"] is True
    assert not requests[0].get("tools")
    assert requests[0]["max_tokens"] <= 1024
    evidence = [row for row in requests[1]["messages"] if row["role"] == "tool"]
    assert len(evidence) == 1 and evidence[0]["tool_call_id"] == selection["call_id"]
    if allocator == "on":
        from kernel_working_set_render import SHARED_READ_NOTICE

        assert evidence[0]["content"] == SHARED_READ_NOTICE
        carrier, = [row["content"] for row in requests[1]["messages"]
                    if (row.get("content") or "").startswith("[Current source: shop/pricing.py]")]
    else:
        carrier = evidence[0]["content"]
    source = (ROOT / "examples/discount_bug/shop/pricing.py").read_bytes()
    assert selection["revision"] == "sha256:" + hashlib.sha256(source).hexdigest()
    observed = "".join(source.decode().splitlines(keepends=True)[selection["first"] - 1:selection["last"]])
    assert observed in carrier
    assert delivered["result_hash"] == "sha256:" + hashlib.sha256(observed.encode()).hexdigest()
    assert delivered["panel_on_wire"] is True
    assert sum(json.dumps(body).count(PANEL) for body in requests) == 1
    assert all("A boundary already exists" not in json.dumps(body) for body in requests)


def test_f038_observation_selection_rejects_read_ranges_clipped_by_header(tmp_path, monkeypatch):
    import kernel_stateframe_runtime as runtime_module
    from kernel_read_exec import _visible_read_page
    from kernel_source_delivery import deliver_source

    target = tmp_path / "shop" / "pricing.py"
    target.parent.mkdir()
    source = ("x" * 73 + "\n") * 24
    target.write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path))
    opportunity = runtime_module._PlanObservation("Where does pricing belong?", ("shop/pricing.py",))
    revision, _ = opportunity._source(runtime, "shop/pricing.py")
    read = runtime_module._PlanRead("shop/pricing.py", revision, 1, 24, "test-read")
    page = deliver_source(source.encode(), "shop/pricing.py", 0, args=read.arguments()).text
    assert _visible_read_page(page)["end_line"] < 24

    outcomes = [
        {"result": "Boundary exists", "probability": 500, "decision": 0, "losses": [0, 100]},
        {"result": "Boundary is absent", "probability": 500, "decision": 1, "losses": [100, 0]},
    ]
    proposal = {"fork": "Where does pricing belong?", "decisions": ["Keep", "Move"],
                "prior_losses": [50, 50], "observations": [{
                    "path": "shop/pricing.py", "first": 1, "last": 24,
                    "cost": 1, "outcomes": outcomes,
                }]}

    class Adviser:
        request_id = "advisory-request"

        def send(self, *_args, **_kwargs):
            return {"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}

    monkeypatch.setattr(runtime_module, "_private_host_authorship", lambda _capture: Adviser())
    monkeypatch.setattr("kernel_provider_dialect.capabilities_for",
                        lambda *_args, **_kwargs: SimpleNamespace(dialect="openai"))
    monkeypatch.setattr("kernel_request_kind.bind_auxiliary", lambda *_args: None)
    monkeypatch.setattr("kernel_completion_owner._action_dispatch_admissible",
                        lambda *_args: True)
    monkeypatch.setattr("kernel_completion_owner.dispatch_tool_call", lambda *_args: None)
    monkeypatch.setattr("kernel_step_contract.action_schema_enabled", lambda: False)
    monkeypatch.setattr("kernel_step_contract.enabled", lambda: False)
    journal = SimpleNamespace(task_id="test-task", emit=lambda *_args, **_kwargs: None)
    capture = SimpleNamespace(journal=journal, step=1, snapshot_id="snapshot",
                              endpoint_profile=None)
    body = {"model": "local", "tools": [{"function": {"name": "read"}}]}

    selected = opportunity.propose(
        runtime, capture, body, "http://127.0.0.1:8080/v1", "", deadline=None)
    assert selected is None, "a clipped read must not be chosen over proceeding immediately"


@pytest.mark.host_sandbox
def test_f038_failed_advisory_full_replay_keeps_checkpoint_off_resume_aligned(tmp_path):
    shutil.copytree(ROOT / "examples/discount_bug", tmp_path / "repo")
    with _Provider() as provider:
        provider.reset(enabled=True, pause=3, fail_advisory=True)
        args, run, repo, env = _launch_args(
            tmp_path, ROOT, "failed-advisory", provider, allocator="off", value="on")
        env.update(STATEFRAME_CHECKPOINT="off", STATEFRAME_TRANSPORT_MAX_ATTEMPTS="1")
        with subprocess.Popen(_run_command(args, run, repo, provider), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
            assert provider.arrived.wait(scaled(180)), (
                f"run did not reach the post-primary interruption; host exit={process.poll()}")
            children = _child_processes(process, step="failed-advisory child discovery")
            assert len(children) == 1, f"failed advisory did not reach one engine child: {children}"
            child = int(children[0])
            identity = record_identity(child, launched_after=0, command_fragment="_child.py")
            signal_run_verified(run, child, identity, signal.SIGKILL,
                                deadline=time.monotonic() + scaled(90),
                                what="failed plan advisory replay",
                                require_checkpoint_saved=False)
            provider.release.set()
            _communicate(process, run, step="failed-advisory interrupted run")

        assert len(provider.raw) == 3
        # A second full-replay attempt has no advisory request in its own archive.
        # Interrupt it after replaying the primary response, then resume once more.
        provider.pause = 4
        provider.arrived.clear()
        provider.release.clear()
        resume_command = [*args, "resume", str(run), "--endpoint", provider.endpoint]
        with subprocess.Popen(resume_command, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as process:
            try:
                assert provider.arrived.wait(scaled(180)), (
                    f"first resume did not reach the next primary request; host exit={process.poll()}")
                assert len(provider.raw) == 4
                assert not json.loads(provider.raw[-1])["messages"][0]["content"].startswith(
                    "Estimate the value of evidence")
                children = _child_processes(process, step="first-resume child discovery")
                assert len(children) == 1, f"first resume did not reach one engine child: {children}"
                child = int(children[0])
                identity = record_identity(child, launched_after=0, command_fragment="_child.py")
                signal_run_verified(run, child, identity, signal.SIGKILL,
                                    deadline=time.monotonic() + scaled(90),
                                    what="second failed plan advisory replay",
                                    require_checkpoint_saved=False)
                provider.release.set()
                _communicate(process, run, step="first failed-advisory resume")
            finally:
                if process.poll() is None:
                    signal_run_owned(run, process, signal.SIGKILL,
                                     deadline=time.monotonic(),
                                     what="second failed plan advisory replay cleanup",
                                     require_checkpoint_saved=False)

        provider.pause = None
        resumed = _run_bounded(
            [*args, "resume", str(run), "--endpoint", provider.endpoint], env=env,
            step="final failed-advisory resume", timeout=scaled(300))
        assert resumed.returncode == 0, (
            f"final failed-advisory resume failed:\n{resumed.stdout}{resumed.stderr}")
        assert not (run / "resume-divergence.json").exists()
        assert provider.advisories == 1, "resume must preserve the prior failed-advisory fallback"
        provider.script.assert_consumed()


def test_f038_advisory_accepts_cli_loopback_range(tmp_path):
    from kernel_stateframe_runtime import _PlanObservation

    opportunity = _PlanObservation("Where does pricing belong?", ("shop/pricing.py",))
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path))
    capture = SimpleNamespace(journal=SimpleNamespace(task_id="test"), step=1,
                              snapshot_id="snapshot", endpoint_profile=None)
    body = {"model": "local", "tools": []}

    assert opportunity.propose(runtime, capture, body,
                               "http://127.0.0.2:8080/v1", "", deadline=None) is None
    assert opportunity.attempted, "127.0.0.2 is loopback and must pass the eligibility gate"


def test_unreadable_prior_wire_cannot_resample_a_failed_optional_advisory(tmp_path, monkeypatch):
    import kernel_stateframe_runtime as runtime

    output = tmp_path / "worker" / "measurement-runs"
    assert not runtime._prior_attempt_blocks_plan_advisory(output)
    wire = tmp_path / "attempts" / "0001" / "wire"
    wire.mkdir(parents=True)
    request = wire / "0001.request.json"
    request.write_text(json.dumps({"messages": [{"content": "Estimate the value of evidence"}]}))
    (wire / "0001.error.txt").write_text("unavailable")
    assert runtime._prior_attempt_blocks_plan_advisory(output)
    (wire / "0001.response.json").write_text("{}")
    assert not runtime._prior_attempt_blocks_plan_advisory(output)
    messages = []
    monkeypatch.setattr(runtime, "emit_reason", lambda *args, **kwargs: messages.append((args, kwargs)))
    request.write_text('{"retained_private_value"')
    assert runtime._prior_attempt_blocks_plan_advisory(output)
    assert messages[0][0][1] == "plan_advisory_history_unreadable"
    assert messages[0][1]["journal"] is False
    assert "retained_private_value" not in repr(messages)
