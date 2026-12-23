"""Exact provider and replay parity for task-scoped route provenance."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from acceptance._support import assert_tree_imports, tree_python
from fixtures.process_signals import (
    record_identity,
    signal_run_owned,
    signal_run_verified,
)
from test_r200_f038_committing_architecture_plan import _assert_wire_equal
from test_r200_f060_read_only_view import PROFILE, PUBLIC, _shared_profile
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree

from stateframe import runner
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, make_handler

ROOT = Path(__file__).resolve().parents[1]
PIN = "1955adc4b7c1ee323dbeb42e8f7d03762d0e1f6e"  # Published 0.10.9.
SWITCH = "STATEFRAME_CONFIG_PROVENANCE"
TASK = 'Fix the pricing discount in shop/pricing.py.\nConfig provenance: ' + json.dumps({
    "argv": ["python3", "probe.py", "routes.toml"],
    "paths": ["probe.py", "routes.toml", "shop/pricing.py", "stateframe/routes.py"],
})


def _parity_environment(source, stateframe_home):
    env = {name: value for name, value in os.environ.items()
           if not name.startswith("STATEFRAME_") and name != "PYTHONPATH"}
    stateframe_home = _isolated_stateframe_home_at(stateframe_home)
    env["STATEFRAME_HOME"] = str(stateframe_home)
    user_home = stateframe_home.with_name(stateframe_home.name + "-user-home")
    user_home.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(user_home)
    env["PYTHONPATH"] = os.pathsep.join((str(source), str(source / "stateframe/engine")))
    return env


def _isolated_stateframe_home_at(path):
    stateframe_home = Path(path)
    stateframe_home.mkdir(parents=True, exist_ok=True)
    # Ask the shared guard helper to validate this per-test temporary home even
    # when the pytest process inherited a custom STATEFRAME_HOME from its caller.
    with patch.dict(os.environ, {"STATEFRAME_HOME": str(stateframe_home)}):
        return Path(isolated_stateframe_home())


_ROUTE_CONFIG_PROBE = '''\
import json
import os

from stateframe.routes import resolve

default = {"endpoint": "http://127.0.0.1:8080/v1", "temperature": 0.5,
           "top_k": 13, "top_p": 0.9, "min_p": 0.1}
table = resolve(default, environ=os.environ)
print(json.dumps({"value": table.roles["read"]["temperature"],
                  "layer": table.sources["read"]["temperature"]}))
'''


_CLI_ROUTE_CONFIG_PROBE = '''\
import json
import os

from stateframe.routes import resolve

default = {"endpoint": "http://127.0.0.1:8080/v1", "temperature": 0.5,
           "top_k": 13, "top_p": 0.9, "min_p": 0.1}
table = resolve(default, environ=os.environ)
print(json.dumps({"value": table.roles["read"]["temperature"],
                  "layer": table.sources["read"]["temperature"]}))
'''


def _route_config_result(script, env):
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=ROOT, env=env, capture_output=True, text=True,
            timeout=scaled(60), check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise AssertionError("route config parity probe did not finish") from error
    assert result.returncode == 0, (
        "route config parity probe failed: " + result.stdout + result.stderr
    )
    return json.loads(result.stdout)


def test_f026_parity_probe_matches_cli_route_resolution(tmp_path, monkeypatch):
    fake_home = tmp_path / "fake-home"
    config = fake_home / ".stateframe" / "routes.toml"
    config.parent.mkdir(parents=True)
    config.write_text("[roles.read]\ntemperature = 0.5\n")
    monkeypatch.setenv("HOME", str(fake_home))
    parity_home = tmp_path / "parity-stateframe-home"
    parity_home.mkdir()
    env = _parity_environment(ROOT / "src", parity_home)
    env["HOME"] = str(fake_home)

    baseline = _route_config_result(_CLI_ROUTE_CONFIG_PROBE, env)
    config.write_text("[roles.read]\ntemperature = 1.75\n")
    resolved = _route_config_result(_CLI_ROUTE_CONFIG_PROBE, env)
    probed = _route_config_result(_ROUTE_CONFIG_PROBE, env)

    assert baseline["value"] == 0.5
    assert resolved["value"] == 1.75
    assert probed == resolved


def test_f026_parity_result_ignores_user_home_route_config(tmp_path, monkeypatch, target):
    fake_home = tmp_path / "fake-home"
    config = fake_home / ".stateframe" / "routes.toml"
    config.parent.mkdir(parents=True)
    config.write_text("[roles.read]\ntemperature = 1.75\n")
    monkeypatch.setenv("HOME", str(fake_home))

    # Confirm the fixture would change a route if the parity subprocess read the
    # caller's HOME. The actual run below must use its own isolated homes.
    route_env = _parity_environment(ROOT / "src", tmp_path / "route-probe-stateframe-home")
    route_env["HOME"] = str(fake_home)
    assert _route_config_result(_ROUTE_CONFIG_PROBE, route_env)["value"] == 1.75

    python = tree_python(ROOT / "src", tmp_path / "parity-python")
    run = tmp_path / "parity" / "run"
    with _provider() as provider:
        original, tape = _run_and_resume(
            python, target, run, provider, tmp_path=tmp_path, switch="on",
            stable_tool_head="off", final_cache_layout="off",
        )

    stateframe_home = _parity_run_stateframe_home(tmp_path, run)
    spec = json.loads((run / "spec.json").read_bytes())
    assert spec["environment"]["STATEFRAME_HOME"] == str(stateframe_home)
    assert not stateframe_home.is_relative_to(fake_home)
    assert len(original) == 3 and len(tape) == 4
    assert b"1.75" not in original[0]


@pytest.fixture
def target(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples" / "discount_bug", repo)
    for name in ("routes.py", "endpoint.py", "engine/kernel_safe_paths.py", "engine/kernel_route_budget.py"):
        path = repo / "stateframe" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "src/stateframe" / name, path)
    (repo / "routes.toml").write_text('[roles.unit.compare]\ntemperature = 0.5\ntop_k = 13\n')
    (repo / "probe.py").write_text('''\
import json
import sys
from pathlib import Path
from stateframe.routes import resolve

table = resolve({"endpoint": "http://127.0.0.1:8080/v1", "temperature": 0.5,
                 "top_k": 13, "top_p": 0.9, "min_p": 0.1}, file=Path(sys.argv[1]),
                profile={"roles": {"read": {"min_p": 0.1}}},
                environ={"STATEFRAME_ROUTE_READ_TOP_P": "0.9"}, cli=["read.temperature=0.5"])
settings, origins = table.resolve_with_origins("read", unit_class="compare")
print(json.dumps({"resolver": "stateframe-routes/1", "scope": {"role": "read", "unit_class": "compare"},
                  "fields": {field: {"value": settings[field], "layer": origins[field][0],
                                     "scope": origins[field][1]}
                             for field in ("temperature", "top_p", "top_k", "min_p")}}))
''')
    return repo


class InterruptedScript(Script):
    def __init__(self):
        super().__init__({"model": "scripted", "slots": [65536], "tokenize": {"mode": "ok"}, "steps": [
            {"tool": "read", "required": True, "arguments": {"path": "shop/pricing.py"}},
            {"tool": "str_replace", "required": True, "arguments": {"path": "shop/pricing.py",
                "old_str": "    return round(price * percent / 100, 2)",
                "new_str": "    return round(price * (100 - percent) / 100, 2)"}},
            {"tool": "run_tests", "required": True, "arguments": {"target": "tests/test_pricing.py"}},
            {"tool": "done", "required": True, "arguments": {"summary": "Verified the discount fix."}},
        ]})
        self.waiting = threading.Event()
        self.release = threading.Event()

    def next_call(self, offered):
        if self.position == 2 and not self.release.is_set():
            self.waiting.set()
            assert self.release.wait(scaled(60)), "interrupted script never received its release signal"
            raise ScriptStepUnavailable("recorded interruption")
        return super().next_call(offered)


@contextlib.contextmanager
def _provider(script=None):
    script = InterruptedScript() if script is None else script
    received = []

    class RawHandler(make_handler(script)):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return super().do_POST()
            stream = self.rfile
            wire = stream.read(int(self.headers["Content-Length"]))
            received.append(wire)
            self.rfile = io.BytesIO(wire)
            try:
                return super().do_POST()
            except (BrokenPipeError, ConnectionResetError):
                if not isinstance(script, InterruptedScript) or not script.release.is_set():
                    raise
            finally:
                self.rfile = stream

    with ThreadingHTTPServer(("127.0.0.1", 0), RawHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", script, received
        finally:
            if isinstance(script, InterruptedScript):
                script.release.set()
            server.shutdown()
            thread.join(timeout=scaled(10))
            assert not thread.is_alive(), "provider server thread never stopped after shutdown"


LAUNCH = '''\
import sys
from stateframe import cli, runner

if sys.argv[1] == "resume" and hasattr(runner, "_probe_config_provenance"):
    def forbidden(*args):
        raise AssertionError("resume executed the provenance probe again")
    runner._probe_config_provenance = forbidden
raise SystemExit(cli.main(sys.argv[1:]))
'''


_KEEP_SWITCH = object()


def _parity_run_stateframe_home(tmp_path, run):
    home_key = f"{run.parent.parent.name}/{run.parent.name}/home"
    return _isolated_stateframe_home_at(tmp_path / "parity-stateframe-homes" / home_key)


def test_f026_run_resume_home_isolated_from_custom_stateframe_home(tmp_path, monkeypatch):
    caller_home = tmp_path / "caller-installation"
    caller_home.mkdir()
    monkeypatch.setenv("STATEFRAME_HOME", str(caller_home))
    home = _parity_run_stateframe_home(tmp_path, tmp_path / "runs" / "current" / "run")

    assert home.is_relative_to(tmp_path / "parity-stateframe-homes")
    assert not home.is_relative_to(caller_home)


def _run_and_resume(python, target, run, provider, *, tmp_path, stable_tool_head,
                    final_cache_layout, switch="on", resume_switch=_KEEP_SWITCH,
                    profile=None, hero_source_evidence=None):
    endpoint, script, received = provider
    env = {name: value for name, value in os.environ.items()
           if not name.startswith("STATEFRAME_") and name != "PYTHONPATH"}
    # Leave room to observe delivery. The pressure assertion below prices the
    # same observation against an otherwise identical tight envelope.
    stateframe_home = _parity_run_stateframe_home(tmp_path, run)
    user_home = tmp_path / "parity-user-homes" / f"{run.parent.parent.name}/{run.parent.name}/home"
    user_home.mkdir(parents=True, exist_ok=True)
    env.update(HOME=str(user_home), STATEFRAME_HOME=str(stateframe_home),
               STATEFRAME_WORKING_SET_ALLOCATOR="on",
               STATEFRAME_CHECKPOINT="off", STATEFRAME_SEND1_WAVE4="off",
               STATEFRAME_STABLE_TOOL_HEAD=stable_tool_head,
               STATEFRAME_FINAL_CACHE_LAYOUT=final_cache_layout)
    if switch is not None:
        env[SWITCH] = switch
    if hero_source_evidence is not None:
        env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = hero_source_evidence
    command = [python, "-B", "-c", LAUNCH]
    profile_args = ["--profile", str(profile)] if profile is not None else []
    process = subprocess.Popen([*command, "run", "--repo", str(target), "--run-dir", str(run),
                                "--task", TASK, "--target", "shop/pricing.py", "--profile", "r2hc3", "--endpoint", endpoint,
                                "--model", "scripted", "--test-python", sys.executable,
                                "--max-turns", "16", *profile_args, "--quiet"],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def communicate(timeout, *, step):
        try:
            return process.communicate(timeout=scaled(timeout))
        except subprocess.TimeoutExpired as error:
            raise AssertionError(f"{step} did not finish before its timeout") from error

    try:
        deadline = time.monotonic() + scaled(600)
        while not script.waiting.is_set() and process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            script.waiting.wait(min(0.25, remaining))
        if not script.waiting.is_set():
            if process.poll() is None:
                raise AssertionError("runner did not reach the scripted interruption point")
            stdout, stderr = communicate(10, step="runner startup")
            raise AssertionError(stdout + stderr)
        original = tuple(received)
        try:
            children = subprocess.check_output(["pgrep", "-P", str(process.pid)],
                                               text=True, timeout=scaled(10)).split()
        except subprocess.TimeoutExpired as error:
            raise AssertionError("runner child discovery did not finish before its timeout") from error
        assert len(children) == 1, children
        child = int(children[0])
        identity = record_identity(child, launched_after=0, command_fragment="_child.py")
        signal_run_verified(run, child, identity, signal.SIGKILL,
                            deadline=time.monotonic() + scaled(30), what="provenance replay",
                            require_checkpoint_saved=False)
        script.release.set()
        communicate(30, step="interrupted runner shutdown")
        resumed_env = env.copy()
        selected_resume_switch = switch if resume_switch is _KEEP_SWITCH else resume_switch
        if selected_resume_switch is None:
            resumed_env.pop(SWITCH, None)
        else:
            resumed_env[SWITCH] = selected_resume_switch
        try:
            resumed = subprocess.run([*command, "resume", str(run), "--endpoint", endpoint], env=resumed_env,
                                     capture_output=True, text=True, timeout=scaled(600), check=False)
        except subprocess.TimeoutExpired as error:
            raise AssertionError("resume subprocess did not finish before its timeout") from error
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        script.assert_consumed()
        tape = tuple(path.read_bytes() for path in sorted((run / "wire").glob("*.request.json")))
        assert len(original) == 3 and tape[:3] == original
        assert len(tape) == 4 and tape[2:] == tuple(received[3:])
        return original, tape
    finally:
        script.release.set()
        if process.poll() is None:
            signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic(),
                             what="provenance replay cleanup", require_checkpoint_saved=False)
            communicate(10, step="provenance replay cleanup")


_ASSEMBLE_AND_SEND = '''\
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from kernel_bounded_http import request_bytes
from kernel_frame_optional_allocation import snapshot_optional_inputs, selection_from_frame
from kernel_frame_request_allocation import FrameRequestAllocation
from kernel_measurement import _serialize_final_request_body
from kernel_stateframe_framefit5 import (PRODUCT_MODE, _serialize_state_message,
    assemble_framefit5_request, fit_headcarry_to_request_budget)
from stateframe.replay_tape import Replayer

endpoint, work = sys.argv[1:]
root = Path(work)
runtime = SimpleNamespace(owner=SimpleNamespace(root=root))
system = {"role": "system", "content": "Review the declared settings."}
task = {"role": "user", "content": "Task: Check the route setup."}
frame = {"mode": PRODUCT_MODE, "open_sites": []}
state = {"role": "user", "content": _serialize_state_message({"state": {"framefit5": frame}})}
suffix = [{"role": "user", "content": "Explain the route choice."}]
exchange = [
    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
        "function": {"name": "read", "arguments": '{"path":"routes.toml"}'}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "[roles.read]\\ntemperature = 0.5"},
]
tools = [{"type": "function", "function": {"name": "read", "description": "Read a file.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
transcript = [system, task, *exchange, *suffix]

def serialize(messages):
    body = {"model": "scripted", "messages": messages, "tools": tools}
    fit_headcarry_to_request_budget(messages, max_request_bytes=4096,
                                   measure_request_bytes=lambda: len(json.dumps(body).encode()))
    return _serialize_final_request_body(body, runtime, "fixed-request")

def send(wire):
    return request_bytes(wire, endpoint + "/chat/completions", "", deadline=None, socket_timeout=10)

def initial():
    return assemble_framefit5_request([system, state], transcript, task_message=task, runtime=runtime)

def capture_allocation():
    optional, inventory = selection_from_frame(*snapshot_optional_inputs(frame, root), frame)
    return FrameRequestAllocation.create(
        identity={"request_lineage": "request", "generation": 0, "product_revision": "revision",
            "task_digest": "task", "ledger_digest": "ledger", "newest_exchange_digest": "exchange",
            "workspace_authorization": "workspace", "journal_semantic_cutoff": "cutoff"},
        capacity={"byte_ceiling": 4096, "token_ceiling": 4096, "frame_ceiling": 2048,
            "measurement_identity": "tokenize", "template_identity": "template", "tool_schema_digest": "tools"},
        source_obligations=[],
        source_layout={"task_message": task, "newest_user_suffix": suffix, "newest_user_suffix_start": 3,
            "newest_tool_exchange": exchange, "newest_exchange_start": 4, "newest_exchange_state": "COMPLETE",
            "current_user_facts": [], "carriers": [{"carrier_id": "read-result", "kind": "newest_tool_result",
                "location": 5, "message": exchange[1]}]},
        optional_heads=optional, site_inventory=inventory,
        outcome={"status": "COMPLETE", "final_verification_digest": "verification", "body_digest": "body"},
    )

def requalify(allocation):
    return assemble_framefit5_request(
        [system, state], transcript, task_message=task, runtime=runtime,
        frame_request_allocation=allocation,
    )

original = serialize(initial())
response = send(original)
allocation = capture_allocation()
qualified = serialize(requalify(allocation))
send(qualified)
request_path, response_path, pending_path = (root / name for name in ("request", "response", "pending"))
request_path.write_bytes(original)
response_path.write_bytes(response)
pending_path.write_bytes(qualified)
replay = Replayer([{"send": 1, "request": str(request_path), "response": str(response_path),
                    "response_sha256": hashlib.sha256(response).hexdigest()}],
                  pending={"send": 2, "request": str(pending_path)}, strict=True)
rebuilt = serialize(initial())
assert replay.answer(rebuilt) == response
pending = serialize(requalify(FrameRequestAllocation.from_bytes(allocation.to_bytes())))
assert replay.answer(pending) is None and replay.pending_verified and not replay.diverged
send(rebuilt)
send(pending)
'''


@pytest.mark.parametrize("allocator", ["on", "off"])
def test_f026_effective_value_winning_off_request_bytes_match_public_predecessor(
        tmp_path, tmp_path_factory, target, allocator):
    reference = pinned_tree(PIN, tmp_path_factory)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    wires = []
    with _provider(Script({"model": "scripted"})) as (endpoint, script, received):
        for index, (tree, switch) in enumerate([(reference, None), (ROOT, None), (ROOT, "off")]):
            source = tree / "src"
            env = _parity_environment(source, tmp_path / f"parity-stateframe-home-{index}")
            env["STATEFRAME_WORKING_SET_ALLOCATOR"] = allocator
            if switch is not None:
                env[SWITCH] = switch
            script.requests.clear()
            received.clear()
            result = subprocess.run([sys.executable, "-B", "-c", _ASSEMBLE_AND_SEND,
                                     endpoint, str(workspace)], cwd=workspace, env=env,
                                    capture_output=True, timeout=scaled(60), check=False)
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            assert len(received) == 4 and received[:2] == received[2:]
            wires.append(tuple(received))
    baseline, implicit, explicit = wires
    assert implicit == baseline
    assert explicit == baseline
    if allocator == "on":
        published = pinned_tree(PUBLIC, tmp_path_factory)
        shared = _shared_profile(reference, published, tmp_path / "shared-profile.json")
        traces, diffs = {}, {}
        # Public 0.10.9 drops generated-artifact recall from its dynamic green
        # menu. Pin its stable menu so allocation prices identical schemas.
        for label, tree, profile, resume_switch in (
            ("historical", reference, reference / PROFILE, None),
            ("historical-shared", reference, shared, None),
            ("public", published, shared, None),
            ("current", ROOT, shared, "off"),
        ):
            run = tmp_path / label / "run"
            traces[label] = _off_resume_trace(
                tmp_path, tree, target, run, profile, stable_tool_head="on", switch=None,
                resume_switch=resume_switch, hero_source_evidence="off" if tree != reference else None,
                final_cache_layout="off",
            )
            diffs[label] = (run / "final.diff").read_bytes()
        _, baseline_tape = traces["historical"]
        released_tools = json.loads(baseline_tape[0])["tools"]
        assert any(tool["function"]["name"] == "recall_generated_artifact" for tool in released_tools)
        assert all(json.loads(raw)["tools"] == released_tools for raw in baseline_tape)
        for index, phase in enumerate(("interrupted", "stored")):
            _assert_wire_equal(traces["historical"][index], traces["historical-shared"][index],
                               step=f"0.10.9 original/shared {phase}")
            expected = [expected_current_request(raw, TASK) for raw in traces["public"][index]]
            _assert_wire_equal(expected, traces["current"][index], step=f"0.12.8/current {phase}")
        assert len(set(diffs.values())) == 1


def _off_resume_trace(tmp_path, tree, target, run, profile, *, stable_tool_head,
                      switch, resume_switch, hero_source_evidence, final_cache_layout):
    python = tree_python(tree / "src", tmp_path / f"{run.parent.name}-python")
    assert_tree_imports(python, tree / "src", Path(tree.anchor))
    with _provider() as provider:
        trace = _run_and_resume(
            python, target, run, provider, tmp_path=tmp_path, profile=profile, switch=switch,
            resume_switch=resume_switch, hero_source_evidence=hero_source_evidence,
            stable_tool_head=stable_tool_head, final_cache_layout=final_cache_layout,
        )
    assert all("config_provenance" not in _frame(raw) for raw in trace[1])
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["tests_before"]["passed"] is False and summary["tests_after"]["passed"] is True
    assert summary["files_changed"] == ["shop/pricing.py"] and not summary["test_files_changed"]
    assert b"+    return round(price * (100 - percent) / 100, 2)" in (run / "final.diff").read_bytes()
    return trace


@pytest.mark.parametrize("historical_pressure", [False, True], ids=["shipped", "public-pressure"])
def test_f026_current_profile_keeps_default_and_explicit_off_identical_through_resume(
        tmp_path, tmp_path_factory, target, historical_pressure):
    if historical_pressure:
        reference = pinned_tree(PIN, tmp_path_factory)
        published = pinned_tree(PUBLIC, tmp_path_factory)
        profile = _shared_profile(reference, published, tmp_path / "shared-profile.json")
        released = _off_resume_trace(
            tmp_path, published, target, tmp_path / "public" / "run", profile,
            stable_tool_head="off", switch=None, resume_switch=None, hero_source_evidence="off",
            final_cache_layout="off",
        )
    else:
        profile = None
    traces = []
    for name, switch, resumed_switch in (("default", None, "off"), ("off", "off", None)):
        run = tmp_path / name / "run"
        trace = _off_resume_trace(
            tmp_path, ROOT, target, run, profile, switch=switch, resume_switch=resumed_switch,
            hero_source_evidence="off" if historical_pressure else None, stable_tool_head="off",
            final_cache_layout="off",
        )
        if historical_pressure:
            bodies = [json.loads(raw) for raw in trace[1]]
            assert bodies[0]["tools"] != bodies[-1]["tools"]
            assert any(tool["function"]["name"] == "recall_generated_artifact"
                       for tool in bodies[-1]["tools"])
            assert any((row.get("content") or "").startswith("[Source page deferred]")
                       and "Retrieve current bytes with: read(" in row["content"]
                       for row in bodies[-1]["messages"])
            checked = [event for event in measurement_events(run)
                       if event["kind"] == "request_budget_final_wire"
                       and event.get("phase") == "frozen_transport_revalidation"]
            assert [event["request_bytes"] for event in checked] == [len(raw) for raw in trace[1]]
            assert all(event["status"] == "READY" and event["request_bytes"] <= event["max_request_bytes"]
                       for event in checked)
            for old, new in zip(released, trace, strict=True):
                expected = [expected_current_request(raw, TASK) for raw in old]
                _assert_wire_equal(expected, new, step="0.12.8/current historical pressure")
            assert (run / "final.diff").read_bytes() == (
                tmp_path / "public" / "run" / "final.diff").read_bytes()
        traces.append(trace)
    assert traces[0] == traces[1]


def test_f026_effective_value_winning_switch_defaults_off(monkeypatch):
    from kernel_host_facts import config_provenance_enabled

    monkeypatch.delenv(SWITCH, raising=False)
    assert SWITCH not in runner.resolve_opt_in_switches()
    assert not config_provenance_enabled()
    assert SWITCH in runner.engine_switches()
    monkeypatch.setenv(SWITCH, "off")
    assert runner.resolve_opt_in_switches()[SWITCH] == "off"
    assert not config_provenance_enabled()
    monkeypatch.setenv(SWITCH, "on")
    assert runner.resolve_opt_in_switches()[SWITCH] == "on"
    assert config_provenance_enabled()


def test_f026_config_provenance_probe_preflights_containment(target, monkeypatch):
    from types import SimpleNamespace

    from stateframe.engine import kernel_execution_policy

    monkeypatch.setattr(kernel_execution_policy, "capability_report", lambda: SimpleNamespace(
        available=False, network_isolated=False, path_contained=False,
    ))
    monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", lambda *args, **kwargs: pytest.fail(
        "provenance probe launched without filesystem and network containment"))

    assert runner._probe_config_provenance(target, TASK) is None


def test_f026_config_provenance_probe_skips_container_execution_boundary(target, monkeypatch):
    from types import SimpleNamespace

    from stateframe.engine import kernel_execution_policy

    monkeypatch.setattr(kernel_execution_policy, "capability_report", lambda: SimpleNamespace(
        available=True, network_isolated=True, path_contained=True,
    ))
    monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", lambda *args, **kwargs: pytest.fail(
        "provenance probe launched inside the container execution boundary"))

    assert runner._probe_config_provenance(
        target, TASK, execution_boundary_active=True,
    ) is None


def test_f026_config_provenance_probe_rejects_host_task_network_sharing(target, monkeypatch):
    from types import SimpleNamespace

    from stateframe.engine import kernel_execution_policy

    monkeypatch.setenv("STATEFRAME_TASK_NETWORK", "container")
    monkeypatch.setattr(kernel_execution_policy, "capability_report", lambda: SimpleNamespace(
        available=True, network_isolated=True, path_contained=True,
    ))
    monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", lambda *args, **kwargs: pytest.fail(
        "provenance probe launched with the host task network shared"))

    assert runner._probe_config_provenance(target, TASK) is None


def test_f026_config_provenance_multi_site_fallback_keeps_complete_inventory(monkeypatch):
    import hashlib

    from kernel_frame_optional_allocation import singleton_alias_candidate
    from kernel_open_site_capacity import LOCATION_MODE
    from kernel_stateframe_framefit5 import PRODUCT_MODE

    monkeypatch.setenv(SWITCH, "on")

    def site(path, line, content):
        digest = hashlib.sha256(content.encode()).hexdigest()
        return {
            "source": "edit", "path": path, "line": line, "literal": content,
            "revision": "sha256:" + digest,
            "lines": {"start": line, "end": line},
            "content_sha256": digest, "current_bytes": content,
        }

    sites = [site("shop/pricing.py", 1, "price = 10\n"),
             site("shop/tax.py", 2, "tax = 2\n")]
    frame = {
        "mode": PRODUCT_MODE,
        "next_site": sites[0],
        "open_sites": sites,
        "config_provenance": {"kind": "OBSERVATION", "scenario_id": "scenario"},
    }

    candidate = singleton_alias_candidate(frame)

    assert candidate is not None
    assert candidate.get("site_inventory_encoding") != LOCATION_MODE
    assert len(candidate["open_sites"]) == 2
    assert candidate["next_site"] == sites[0]
    assert "config_provenance" not in candidate
    assert [site["current_bytes"] for site in candidate["open_sites"]] == [
        site["current_bytes"] for site in sites
    ]

    whole_file = "price = 10\ntax = 2\n"
    whole_digest = hashlib.sha256(whole_file.encode()).hexdigest()
    tax_digest = hashlib.sha256(b"tax = 2\n").hexdigest()
    delivered_sites = [
        {**site("shop/pricing.py", 1, whole_file),
         "lines": {"start": 1, "end": 2}, "content_sha256": whole_digest,
         "revision": "sha256:" + whole_digest},
        {**site("shop/pricing.py", 2, "tax = 2\n"),
         "lines": {"start": 2, "end": 2}, "content_sha256": tax_digest,
         "revision": "sha256:" + whole_digest},
    ]
    delivered = singleton_alias_candidate({
        **frame, "next_site": delivered_sites[0], "open_sites": delivered_sites,
    })
    assert delivered is not None
    assert delivered.get("site_inventory_encoding") == LOCATION_MODE
    assert [row["range_delivery"] for row in delivered["open_sites"]] == [
        "same_request", "same_request",
    ]


def test_f026_config_provenance_fallback_respects_read_recovery_gate(monkeypatch):
    import hashlib

    from kernel_open_site_capacity import LOCATION_MODE, location_inventory_candidate
    from kernel_stateframe_framefit5 import PRODUCT_MODE
    from kernel_working_set_prepare import _envelope_bodies

    monkeypatch.setenv(SWITCH, "on")

    def site(path, line, content):
        digest = hashlib.sha256(content.encode()).hexdigest()
        return {
            "source": "edit", "path": path, "line": line, "literal": content,
            "revision": "sha256:" + digest,
            "lines": {"start": line, "end": line},
            "content_sha256": digest, "current_bytes": content,
        }

    sites = [site("shop/pricing.py", 1, "price = 10\n"),
             site("shop/tax.py", 2, "tax = 2\n")]
    frame = {
        "mode": PRODUCT_MODE,
        "next_site": sites[0],
        "open_sites": sites,
        "config_provenance": {"kind": "OBSERVATION", "scenario_id": "scenario"},
    }
    unsafe = location_inventory_candidate(frame)
    assert unsafe is not None
    assert unsafe["open_sites"][1]["range_delivery"] == "not_carried"
    assert unsafe["open_sites"][1]["retrieval_route"]["tool"] == "read"

    payload = {"state": {"framefit5": frame}}
    state_message = "[StateFrame]\n" + json.dumps(payload, separators=(",", ":"))
    fixed_body = json.dumps({"messages": [{"role": "user", "content": state_message}]}).encode()
    variants = _envelope_bodies(
        fixed_body, 1, False, b"{}", (0,), (),
    )
    variant_frames = [
        json.loads(row["content"].split("\n", 1)[1])["state"]["framefit5"]
        for variant in variants
        for row in json.loads(variant)["messages"][:1]
        if row.get("role") == "user" and row.get("content", "").startswith("[StateFrame]\n")
    ]

    assert all(candidate.get("site_inventory_encoding") != LOCATION_MODE
               for candidate in variant_frames)
    assert any("config_provenance" not in candidate
               and [site.get("current_bytes") for site in candidate.get("open_sites", [])]
               == [site["current_bytes"] for site in sites]
               for candidate in variant_frames)


@pytest.mark.parametrize("frame_owns_task_slot", [False, True])
def test_f026_config_provenance_is_omitted_before_legacy_request_fit(
        tmp_path, target, monkeypatch, frame_owns_task_slot):
    from types import SimpleNamespace

    from kernel_host_facts import (
        ConfigProvenance,
        config_provenance_declaration,
        config_provenance_revision,
        digest,
    )
    from kernel_stateframe_framefit5 import (
        PRODUCT_MODE, _serialize_state_message, assemble_framefit5_request,
    )

    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    run = tmp_path / "run"
    workspace = run / "workspace"
    shutil.copytree(target, workspace)
    argv, paths = config_provenance_declaration(TASK)
    revision = config_provenance_revision(workspace, paths)
    result = {
        "resolver": "stateframe-routes/1",
        "scope": {"role": "read", "unit_class": "compare"},
        "fields": {"temperature": {"value": 0.5, "layer": "file", "scope": "unit.compare"}},
    }
    observation = ConfigProvenance.from_probe(
        result, digest({"argv": argv, "paths": paths}), revision,
    ).to_dict()
    (run / "spec.json").write_text(json.dumps({
        "config_provenance": observation, "public_row": {"msg": TASK},
    }))

    system = {"role": "system", "content": "Review the declared settings."}
    task = {"role": "user", "content": TASK}
    shell_result = "x" * 2971
    exchange = [
        {"role": "assistant", "tool_calls": [{"id": "shell-1", "type": "function",
            "function": {"name": "shell", "arguments": '{"command":"printf x"}'}}]},
        {"role": "tool", "tool_call_id": "shell-1", "content": shell_result},
    ]
    state = {"role": "user", "content": _serialize_state_message({
        "state": {"framefit5": {"mode": PRODUCT_MODE, "open_sites": [],
                                "config_provenance": observation}},
    })}
    if frame_owns_task_slot:
        state["_stateframe_host_state"] = True
        task = state
    runtime = SimpleNamespace(owner=SimpleNamespace(root=workspace))

    assembled = assemble_framefit5_request(
        [system, state], [system, task, *exchange], task_message=task, runtime=runtime,
    )
    frame_index = 1 if frame_owns_task_slot else 2
    frame = json.loads(assembled[frame_index]["content"].split("\n", 1)[1])["state"]["framefit5"]
    tool_message = next(message for message in assembled if message.get("role") == "tool")

    assert "config_provenance" not in frame
    assert tool_message["content"] == shell_result


def _frame(wire):
    return next(json.loads(row["content"].split("\n", 1)[1])["state"]["framefit5"]
                for row in json.loads(wire)["messages"] if row.get("role") == "user"
                and str(row.get("content", "")).startswith("[StateFrame]\n"))


def test_f026_effective_value_winning_on_path_is_bounded_and_idempotent(tmp_path, target, monkeypatch):
    from kernel_host_facts import (
        ConfigProvenance,
        config_provenance_revision,
        current_config_provenance,
        digest,
    )
    from kernel_stateframe_framefit5 import fit_headcarry_to_request_budget
    from kernel_working_set_prepare import _envelope_bodies

    python = tree_python(ROOT / "src", tmp_path / "current-python")
    run = tmp_path / "run"
    with _provider() as provider:
        _, tape = _run_and_resume(python, target, run, provider, tmp_path=tmp_path,
                                  stable_tool_head="off", final_cache_layout="off")
    spec = json.loads((run / "spec.json").read_bytes())
    observation = spec["config_provenance"]
    declaration = json.loads(TASK.split("Config provenance: ")[1])
    assert observation["scenario_id"] == digest(declaration)
    assert observation["target_revision"] == config_provenance_revision(target, declaration["paths"])
    assert observation["kind"] == "OBSERVATION"
    assert observation["resolver"] == "stateframe-routes/1"
    assert observation["scope"] == {"role": "read", "unit_class": "compare"}
    assert observation["fields"] == {
        "temperature": {"value": 0.5, "layer": "file", "scope": "unit.compare"},
        "top_k": {"value": 13, "layer": "file", "scope": "unit.compare"},
        "top_p": {"value": 0.9, "layer": "env", "scope": "read"},
        "min_p": {"value": 0.1, "layer": "profile", "scope": "read"},
    }
    assert _frame(tape[0])["config_provenance"] == observation
    assert all(_frame(wire).get("config_provenance") in (None, observation) for wire in tape)
    assert all(wire.count(b"config_provenance") <= 1 for wire in tape)
    assert all("config_provenance" not in _frame(wire) for wire in tape[2:])
    assert current_config_provenance(run / "workspace") is None
    delivery = json.loads((run / "summary.json").read_bytes())["config_provenance"]["delivery"]
    assert [row["present"] for row in delivery] == ["config_provenance" in _frame(wire) for wire in tape]
    baseline = json.loads(tape[0])
    state = next(row for row in baseline["messages"] if row["content"].startswith("[StateFrame]\n"))
    payload = json.loads(state["content"].split("\n", 1)[1])
    del payload["state"]["framefit5"]["config_provenance"]
    state["content"] = "[StateFrame]\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                                      separators=(",", ":"))
    candidate = json.loads(tape[0])
    monkeypatch.setenv(SWITCH, "on")
    state_index = baseline["messages"].index(state)
    variants = _envelope_bodies(tape[0], len(baseline["messages"]) - 1, False, b"{}",
                                (state_index,), ())
    assert json.dumps(baseline).encode() in variants
    fit_headcarry_to_request_budget(candidate["messages"], max_request_bytes=len(json.dumps(baseline)),
                                   measure_request_bytes=lambda: len(json.dumps(candidate)))
    assert candidate == baseline
    result = {key: observation[key] for key in ("resolver", "scope", "fields")}
    result["fields"] = {"api_key_env": {"value": "PRIVATE", "layer": "env", "scope": "read"}}
    assert ConfigProvenance.from_probe(result, "scenario", "revision") is None


def test_f026_optional_allocator_uses_schema_checked_read_fallback(tmp_path, monkeypatch):
    from kernel_completion_owner import validate_json_schema
    from kernel_open_site_capacity import LOCATION_MODE
    from kernel_stateframe_framefit5 import PRODUCT_MODE, _render_next_site
    from kernel_working_set_prepare import _envelope_bodies

    monkeypatch.setenv(SWITCH, "on")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sites = []
    for name in ("pricing.py", "tax.py"):
        content = "".join(f'value_{line} = "{"x" * 72}"\n' for line in range(32))
        (workspace / name).write_text(content)
        sites.append(_render_next_site(
            workspace, name, 1, source="remaining_sites_inventory",
        ))

    read_schema = {
        "type": "object", "required": ["path"], "additionalProperties": False,
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1},
            "end_line": {"type": "integer", "minimum": 1},
        },
    }
    frame = {
        "mode": PRODUCT_MODE,
        "next_site": sites[0],
        "open_sites": sites,
        "owner_protocol": {"admitted_actions": ["read"]},
        "config_provenance": {
            "kind": "OBSERVATION", "scenario_id": "same-value-precedence",
            "target_revision": "sha256:" + "a" * 64,
            "resolver": "stateframe-routes/1",
            "scope": {"role": "read", "unit_class": "compare"},
            "fields": {
                "temperature": {"value": 0.5, "layer": "file", "scope": "unit.compare"},
                "top_k": {"value": 16, "layer": "env", "scope": "read"},
            },
        },
    }
    state_message = "[StateFrame]\n" + json.dumps({"state": {"framefit5": frame}})
    body = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Task: inspect config precedence"},
            {"role": "user", "content": state_message},
            {"role": "user", "content": "opaque suffix"},
        ],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": read_schema}}],
        "max_tokens": 128,
    }
    fixed_body = json.dumps(body).encode()
    variants = _envelope_bodies(
        fixed_body, 3, True, json.dumps(read_schema).encode(), (2,), (),
    )
    compact = []
    for wire in variants:
        sent = json.loads(wire)
        sent_state = next(row["content"] for row in sent["messages"]
                          if row.get("content", "").startswith("[StateFrame]\n"))
        sent_frame = json.loads(sent_state.split("\n", 1)[1])["state"]["framefit5"]
        if sent_frame.get("site_inventory_encoding") == LOCATION_MODE:
            compact.append((wire, sent_frame))

    assert len(fixed_body) > 6500
    assert min(map(len, variants)) <= 6500, "no allocator envelope fits the 6,500-byte ceiling"
    assert compact, "the allocator did not receive a schema-checked compact inventory candidate"
    wire, sent_frame = min(compact, key=lambda candidate: len(candidate[0]))
    assert len(wire) <= 6500
    assert "current_bytes" in sent_frame["next_site"]
    assert "current_bytes" not in sent_frame["open_sites"][1]
    route = sent_frame["open_sites"][1]["retrieval_route"]
    assert route["tool"] == "read"
    assert route["arguments"]["path"] == "tax.py"
    assert not validate_json_schema(read_schema, route["arguments"])


def test_f026_optional_allocator_keeps_compact_candidate_when_full_inventory_exceeds_cap(
        tmp_path, monkeypatch):
    import hashlib

    from kernel_completion_owner import validate_json_schema
    from kernel_open_site_capacity import LOCATION_MODE
    from kernel_stateframe_framefit5 import PRODUCT_MODE, _render_next_site
    from kernel_working_set_prepare import _envelope_bodies

    monkeypatch.setenv(SWITCH, "on")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    pricing = "price = 10\nrate = 0.5\n"
    tax = 'tax = "' + "x" * 65 + '"\n'
    (workspace / "pricing.py").write_text(pricing)
    (workspace / "tax.py").write_text(tax)
    sites = [
        _render_next_site(workspace, name, 1, source="remaining_sites_inventory")
        for name in ("pricing.py", "tax.py")
    ]
    frame = {
        "mode": PRODUCT_MODE,
        "next_site": sites[0],
        "open_sites": sites,
        "owner_protocol": {"admitted_actions": ["read"]},
        "config_provenance": {
            "kind": "OBSERVATION",
            "scenario_id": "same-value-precedence",
            "target_revision": "sha256:" + "a" * 64,
            "resolver": "stateframe-routes/1",
            "scope": {"role": "read", "unit_class": "compare"},
            "fields": {
                "temperature": {"value": 0.5, "layer": "file", "scope": "unit.compare"},
                "top_k": {"value": 16, "layer": "env", "scope": "read"},
                "top_p": {"value": 0.9, "layer": "env", "scope": "read"},
                "min_p": {"value": 0.1, "layer": "profile", "scope": "read"},
            },
        },
    }
    read_schema = {
        "type": "object", "required": ["path"], "additionalProperties": False,
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1},
            "end_line": {"type": "integer", "minimum": 1},
        },
    }
    body = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "Review the declared settings."},
            {"role": "user", "content": "Task: inspect route precedence"},
            {"role": "user", "content": "[StateFrame]\n" + json.dumps({"state": {"framefit5": frame}})},
            {"role": "user", "content": "opaque suffix"},
        ],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": read_schema}}],
    }
    no_advisory = json.loads(json.dumps(body))
    payload = json.loads(no_advisory["messages"][2]["content"].split("\n", 1)[1])
    del payload["state"]["framefit5"]["config_provenance"]
    no_advisory["messages"][2]["content"] = "[StateFrame]\n" + json.dumps(payload)
    padding = 82_300 - len(json.dumps(no_advisory).encode())
    assert padding > 0
    no_advisory["messages"][1]["content"] += " " * padding
    body["messages"][1]["content"] += " " * padding
    assert len(json.dumps(no_advisory).encode()) == 82_300
    assert len(json.dumps(body).encode()) > 82_026
    from kernel_frame_optional_allocation import canonical_allocation_bytes
    from kernel_open_site_capacity import location_inventory_candidate
    advisory_free = {key: value for key, value in frame.items() if key != "config_provenance"}
    compact_frame = location_inventory_candidate(advisory_free)
    assert compact_frame is not None
    provenance_savings = len(canonical_allocation_bytes(frame)) - len(
        canonical_allocation_bytes(advisory_free)
    )
    inventory_savings = len(canonical_allocation_bytes(advisory_free)) - len(
        canonical_allocation_bytes(compact_frame)
    )
    assert provenance_savings >= inventory_savings
    assert inventory_savings > 82_300 - 82_026
    variants = _envelope_bodies(
        json.dumps(body).encode(), 3, True, json.dumps(read_schema).encode(), (2,), (),
    )
    compact = []
    for wire in variants:
        sent = json.loads(wire)
        state_message = next(row["content"] for row in sent["messages"]
                             if row.get("content", "").startswith("[StateFrame]\n"))
        sent_frame = json.loads(state_message.split("\n", 1)[1])["state"]["framefit5"]
        if sent_frame.get("site_inventory_encoding") == LOCATION_MODE:
            compact.append((wire, sent_frame))

    assert compact, "the allocator excluded the compact candidate before pricing it"
    wire, sent_frame = min(compact, key=lambda candidate: len(candidate[0]))
    assert len(wire) <= 82_026
    assert "config_provenance" not in sent_frame
    assert sent_frame["open_sites"][1]["range_delivery"] == "not_carried"
    route = sent_frame["open_sites"][1]["retrieval_route"]
    assert route["tool"] == "read"
    assert not validate_json_schema(read_schema, route["arguments"])
    tax_site = sent_frame["open_sites"][1]
    assert tax_site["path"] == "tax.py"
    assert tax_site["content_sha256"] == hashlib.sha256(
        (workspace / tax_site["path"]).read_bytes()
    ).hexdigest()


def test_f026_drops_provenance_before_compacting_a_fitting_full_inventory(
        tmp_path, monkeypatch):
    import hashlib

    from kernel_frame_optional_allocation import site_identity
    from kernel_stateframe_framefit5 import PRODUCT_MODE, _render_next_site
    from kernel_working_set_prepare import _envelope_bodies

    monkeypatch.setenv(SWITCH, "on")
    root = tmp_path / "workspace"
    root.mkdir()
    sites = []
    for name in ("pricing.py", "tax.py"):
        content = ("price = 10\nrate = 0.5\n" if name == "pricing.py"
                   else 'tax = "' + "x" * 256 + '"\n')
        (root / name).write_text(content)
        sites.append(_render_next_site(root, name, 1, source="remaining_sites_inventory"))

    provenance = {
        "kind": "OBSERVATION",
        "scenario_id": "same-value-precedence",
        "target_revision": "sha256:" + "a" * 64,
        "resolver": "stateframe-routes/1",
        "scope": {"role": "read", "unit_class": "compare"},
        "fields": {
            "temperature": {"value": 0.5, "layer": "file", "scope": "unit.compare"},
            "top_k": {"value": 16, "layer": "env", "scope": "read"},
            "top_p": {"value": 0.9, "layer": "env", "scope": "read"},
            "min_p": {"value": 0.1, "layer": "profile", "scope": "read"},
        },
    }
    frame = {
        "mode": PRODUCT_MODE,
        "next_site": sites[0],
        "open_sites": sites,
        "owner_protocol": {"admitted_actions": ["read"]},
        "config_provenance": provenance,
    }
    from kernel_frame_optional_allocation import canonical_allocation_bytes
    from kernel_open_site_capacity import location_inventory_candidate
    advisory_free = {key: value for key, value in frame.items() if key != "config_provenance"}
    compact_frame = location_inventory_candidate(advisory_free)
    assert compact_frame is not None
    assert len(canonical_allocation_bytes(advisory_free)) - len(
        canonical_allocation_bytes(compact_frame)
    ) > len(canonical_allocation_bytes(frame)) - len(
        canonical_allocation_bytes(advisory_free)
    )
    body = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "Review the declared settings."},
            {"role": "user", "content": "Task: inspect route precedence"},
            {"role": "user", "content": "[StateFrame]\n" + json.dumps({"state": {"framefit5": frame}})},
            {"role": "user", "content": "opaque suffix"},
        ],
        "tools": [],
    }
    state_body = json.loads(json.dumps(body))
    state = json.loads(state_body["messages"][2]["content"].split("\n", 1)[1])
    del state["state"]["framefit5"]["config_provenance"]
    state_body["messages"][2]["content"] = "[StateFrame]\n" + json.dumps(state)
    padding = 81_861 - len(json.dumps(state_body).encode())
    assert padding > 0
    state_body["messages"][1]["content"] += " " * padding
    assert len(json.dumps(state_body).encode()) == 81_861
    body["messages"][1]["content"] += " " * padding
    with_provenance = len(json.dumps(body).encode())
    assert with_provenance > 82_026

    read_schema = {
        "type": "object", "required": ["path"], "additionalProperties": False,
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1},
            "end_line": {"type": "integer", "minimum": 1},
        },
    }
    variants = _envelope_bodies(
        json.dumps(body).encode(), 3, True, json.dumps(read_schema).encode(), (2,), (),
    )
    fitting_full_inventory = []
    for wire in variants:
        if len(wire) > 82_026:
            continue
        sent = json.loads(wire)
        state_message = next(row["content"] for row in sent["messages"]
                             if row.get("content", "").startswith("[StateFrame]\n"))
        sent_frame = json.loads(state_message.split("\n", 1)[1])["state"]["framefit5"]
        if ("config_provenance" not in sent_frame
                and "site_inventory_encoding" not in sent_frame
                and sent_frame.get("open_sites") == sites):
            fitting_full_inventory.append(wire)

    assert fitting_full_inventory, (
        "the allocator must retain the complete inventory when dropping the advisory alone fits"
    )
    selected = next(wire for wire in variants if len(wire) <= 82_026)
    selected_body = json.loads(selected)
    selected_state = next(row["content"] for row in selected_body["messages"]
                          if row.get("content", "").startswith("[StateFrame]\n"))
    selected_frame = json.loads(selected_state.split("\n", 1)[1])["state"]["framefit5"]
    assert "config_provenance" not in selected_frame
    assert "site_inventory_encoding" not in selected_frame
    assert selected_frame["open_sites"] == sites
    assert [site_identity(row) for row in selected_frame["open_sites"]] == [
        site_identity(row) for row in sites
    ]
    for site in selected_frame["open_sites"]:
        source = (root / site["path"]).read_bytes()
        assert site["current_bytes"].encode() == source
        assert site["content_sha256"] == hashlib.sha256(source).hexdigest()


@pytest.mark.parametrize("path_padding", [0, 417, 460], ids=["full-larger", "tied", "compact-larger"])
def test_f026_fallback_uses_request_fit_instead_of_relative_savings(
        tmp_path, monkeypatch, path_padding):
    from dataclasses import replace
    from types import SimpleNamespace

    from kernel_open_site_capacity import LOCATION_MODE, location_inventory_candidate
    from kernel_stateframe_envelope import serialize_stateframe_payload
    from kernel_stateframe_framefit5 import PRODUCT_MODE, _render_next_site
    from kernel_working_set_allocator import FULL
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_render import render_assignment
    from kernel_working_set_snapshot import freeze_preparation

    monkeypatch.setenv(SWITCH, "on")
    (tmp_path / "pricing.py").write_text("price = 10\nrate = 0.5\n")
    tax_path = Path("tax.py")
    if path_padding:
        # The compact read route carries an extra copy of this relative path.
        tax_path = Path("a" * 240, "b" * (path_padding - 242), tax_path)
        (tmp_path / tax_path).parent.mkdir(parents=True)
    (tmp_path / tax_path).write_text('tax = "' + "x" * 20 + '"\n')
    sites = [_render_next_site(tmp_path, path, 1, source="remaining_sites_inventory")
             for path in ("pricing.py", tax_path.as_posix())]
    full = {"mode": PRODUCT_MODE, "next_site": sites[0], "open_sites": sites,
            "owner_protocol": {"admitted_actions": ["read"]}}
    compact = location_inventory_candidate(full)
    assert compact is not None
    rich = {**full, "config_provenance": {
        "kind": "OBSERVATION", "scenario_id": "same-value-precedence",
        "target_revision": "sha256:" + "a" * 64, "resolver": "stateframe-routes/1",
        "scope": {"role": "read", "unit_class": "compare"},
        "fields": {
            "temperature": {"value": 0.5, "layer": "file", "scope": "unit.compare"},
            "top_k": {"value": 16, "layer": "env", "scope": "read"},
        },
    }}

    def body(frame):
        return {"model": "local", "messages": [
            {"role": "system", "content": "Review the declared settings."},
            {"role": "user", "content": "Task: inspect route precedence"},
            {"role": "user", "content": serialize_stateframe_payload({"state": {"framefit5": frame}})},
            {"role": "user", "content": "opaque suffix"},
        ], "tools": [{"type": "function", "function": {"name": "read", "parameters": {
            "type": "object", "required": ["path"], "additionalProperties": False,
            "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"},
                           "end_line": {"type": "integer"}},
        }}}]}

    snapshot = freeze_preparation(body(rich), SimpleNamespace(owner=SimpleNamespace(root=tmp_path)),
                                  request_id="provenance-fallback", byte_cap=82_026)
    assignment = {slot.key: FULL for slot in snapshot.sources}
    assert {slot.identity.path for slot in snapshot.sources} == {"pricing.py", tax_path.as_posix()}
    full_wire, compact_wire = (
        render_assignment(replace(snapshot, fixed_body=json.dumps(body(frame)).encode()),
                          assignment).wire for frame in (full, compact)
    )
    assert _frame(full_wire)["open_sites"][1]["current_bytes"] == sites[1]["current_bytes"]
    assert _frame(compact_wire)["site_inventory_encoding"] == LOCATION_MODE
    assert len(compact_wire) - len(full_wire) == path_padding - 417
    assert max(len(full_wire), len(compact_wire)) < len(render_assignment(snapshot, assignment).wire)

    for cap in sorted({len(full_wire), len(compact_wire)}):
        expected = max((wire for wire in (full_wire, compact_wire) if len(wire) <= cap), key=len)
        result = prepare_candidate(replace(snapshot, byte_cap=cap), measure=lambda wire: (1, 0, "test"))
        assert isinstance(result, PreparedCandidate), result
        assert result.wire == expected
        assert verify_certificate(result.wire, result.rendered.certificate)
