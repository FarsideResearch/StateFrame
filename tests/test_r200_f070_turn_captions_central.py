from __future__ import annotations

import base64
import json
import os
import shlex
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib
from contextlib import contextmanager
from hashlib import sha256
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from textwrap import indent
from types import SimpleNamespace
from urllib.request import Request, urlopen

import kernel_hook_wiring
import kernel_shell_tool
import pytest
from _hero_profile import historical_profile_args
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored
from fixtures.process_signals import (
    record_identity,
    signal_run_owned,
    signal_run_verified,
)
from kernel_effects import WorkspaceEffectPolicy
from kernel_hook_wiring import HookWiring, write_chart_audit_bundle
from kernel_hooks import create_bundle, load_hook_files, parse_outcome
from kernel_request_budget import _wire_bytes
from kernel_request_diet import apply_diet
from test_r200_f038_committing_architecture_plan import _assert_wire_equal
from test_r200_f060_read_only_view import PUBLIC, _shared_profile
from tools.adjacent_release import ADJACENT_RELEASE
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree

from stateframe import profiles, runner
from stateframe.replay_tape import build
from stateframe.scripted_endpoint import Script, make_handler


ROOT = Path(__file__).resolve().parents[1]
OFF_PARITY_BASE = "29765b39820fd39800fd7292f52fb5bcb81e6069"
SWITCH = "STATEFRAME_R200_F070_TURN_CAPTIONS_CENTRAL"
PARITY_TASK = "Check the rendered bar chart and keep the export verified."
READBACK_FIXTURE = ROOT / "tests/fixtures/r200_f070_turn_captions_central/readback_cases.json"
HUMAN_READBACKS = READBACK_FIXTURE.with_name("blind-human-readings.json")
REPAIR_CASES = READBACK_FIXTURE.with_name("repair-cases.json")
LIVE_COMPARISON = READBACK_FIXTURE.with_name("repair-comparison.json")

# The project exporter positions the labels separately from the bars. Changing only
# the glyph order leaves the bar lengths intact and changes the chart's answer.
EXPORT = '''\
import sys
from pathlib import Path

size = (64, 32)
canvas = [[255] * size[0] for _ in range(size[1])]
font = {
    "A": (2, 5, 7, 5, 5), "B": (6, 5, 6, 5, 6),
    "0": (7, 5, 5, 5, 7), "1": (2, 6, 2, 2, 7),
}

def draw(name, x, y):
    for within, mask in enumerate(font[name]):
        for column in range(3):
            if mask & (4 >> column):
                canvas[y + within][x + column] = 0

for x in range(12, 53):
    canvas[21][x] = 0
for y in (22, 23):
    canvas[y][12] = canvas[y][52] = 0
for glyph, x in (("0", 11), ("1", 48), ("0", 52)):
    draw(glyph, x, 25)
for label, top, value in zip(sys.argv[1], (2, 10), (4, 7)):
    draw(label, 2, top)
    for row in canvas[top + 1:top + 4]:
        row[12:12 + 4 * value] = [0] * (4 * value)

Path("chart.pgm").write_bytes(b"P5\\n64 32\\n255\\n" + b"".join(map(bytes, canvas)))
'''


def _fixture(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "render.py").write_text(EXPORT)
    (repo / "test_chart.py").write_text(
        'from pathlib import Path\ndef test_chart():\n'
        '    assert Path("render.py").is_file()\n'
    )
    bundle = tmp_path / "audit"
    bundle.mkdir()
    (bundle / "caption.txt").write_text("Category A has a value of 9 units.\n")
    (bundle / "rows.json").write_text('[["A",4],["B",7]]\n')
    return repo, write_chart_audit_bundle(bundle)


def _caption(value):
    unit = "unit" if value == 1 else "units"
    return f"Category A has a value of {value} {unit}.\n"


def _audit_case(repo, bundle, case):
    (bundle / "caption.txt").write_text(_caption(case["caption_answer"]))
    (bundle / "rows.json").write_text(json.dumps(case["source_rows"]) + "\n")
    _run_subprocess([sys.executable, "render.py", case["label_order"]], cwd=repo, check=True,
                    step="audit-case chart export")
    return _observer(repo, bundle, chart_binding={
        "renderer": sha256((repo / "render.py").read_bytes()).hexdigest(),
    })


def _mobile_chart_pgm(native_raster, width, height, *, clip=True):
    native_header = b"P5\n64 32\n255\n"
    assert native_raster.startswith(native_header)
    native_pixels = native_raster[len(native_header):]
    assert len(native_pixels) == 64 * 32
    pixels = bytearray(width * height)
    for y in range(height):
        source_y = y * 32 // height
        for x in range(width):
            source_x = x * 64 // width
            pixels[y * width + x] = native_pixels[source_y * 64 + source_x]

    # Simulate a narrow export that clips both category labels but leaves the marks visible.
    for label_y in ((2, 10) if clip else ()):
        top = label_y * height // 32
        bottom = ((label_y + 5) * height + 31) // 32
        left = 2 * width // 64
        right = (5 * width + 63) // 64
        for y in range(top, bottom):
            start = y * width + left
            pixels[start:start + right - left] = bytes([255]) * (right - left)
    return f"P5\n{width} {height}\n255\n".encode("ascii") + bytes(pixels)


def _step(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


@contextmanager
def _provider():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Script({"steps": []})))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=scaled(10))
        assert not thread.is_alive(), "provider server thread did not stop"


def _capture(server, steps, *, refit_at, pause=False):
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})
    raw_requests = []
    waiting, release = threading.Event(), threading.Event()

    class Handler(make_handler(script)):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return super().do_POST()
            body = self.rfile.read(int(self.headers["Content-Length"]))
            assert not self.headers.get("Content-Encoding")
            raw_requests.append(body)
            number = len(raw_requests)
            if pause and number == 2:
                waiting.set()
                if not release.wait(scaled(90)):
                    raise TimeoutError("test did not release the interrupted provider request")
                return
            if number == refit_at:
                self._send(400, {"error": {"code": "context_length_exceeded",
                                         "message": "maximum context length is 32768 tokens"}})
                return
            network_stream = self.rfile
            try:
                self.rfile = BytesIO(body)
                return super().do_POST()
            finally:
                self.rfile = network_stream

    server.RequestHandlerClass = Handler
    return script, raw_requests, waiting, release


def _environment(tree, switch):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("STATEFRAME_", "REACT_"))}
    env.update(PYTHONPATH=str(tree / "src"), PYTHONDONTWRITEBYTECODE="1",
               STATEFRAME_HOME=isolated_stateframe_home())
    if switch is not None:
        env[SWITCH] = switch
    return env


def _run_subprocess(*args, step, timeout=None, **kwargs):
    limit = scaled(30) if timeout is None else timeout
    supplied_env = kwargs.pop("env", None)
    source_env = os.environ if supplied_env is None else supplied_env
    environment = {key: value for key, value in source_env.items()
                   if not key.startswith(("STATEFRAME_", "REACT_"))}
    environment["STATEFRAME_HOME"] = isolated_stateframe_home()
    try:
        return subprocess.run(*args, timeout=limit, env=environment, **kwargs)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{step} did not finish within {limit} seconds")


def _check_output(*args, step, timeout=scaled(30), **kwargs):
    supplied_env = kwargs.pop("env", None)
    source_env = os.environ if supplied_env is None else supplied_env
    environment = {key: value for key, value in source_env.items()
                   if not key.startswith(("STATEFRAME_", "REACT_"))}
    environment["STATEFRAME_HOME"] = isolated_stateframe_home()
    try:
        return subprocess.check_output(*args, timeout=timeout, env=environment, **kwargs)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{step} did not finish within {timeout} seconds")


def _communicate(process, *, step, timeout):
    try:
        return process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{step} did not finish within {timeout} seconds")


def _run_command(launcher, repo, run, endpoint, bundle):
    return [sys.executable, "-B", str(launcher), "run", "--repo", str(repo),
            "--run-dir", str(run), "--task", PARITY_TASK,
            "--model", "scripted", "--profile", "r2hc3", "--endpoint", endpoint, "--test-python", sys.executable,
            "--no-run-env", "--quiet", *(["--hooks", str(bundle)] if bundle else [])]


def _launcher(tmp_path):
    path = tmp_path / "launch.py"
    # Control the run seed at its source so wire IDs can be compared without normalization.
    path.write_text(
        "import secrets, sys\n"
        "from stateframe import cli, runner\n"
        "assert runner.__file__.startswith(__import__('os').environ['PYTHONPATH'] + '/')\n"
        "original = secrets.token_hex\n"
        "def token_hex(size=None):\n"
        "    if size == 16:\n"
        "        secrets.token_hex = original\n"
        "        return 'a' * 32\n"
        "    return original(size)\n"
        "if sys.argv[1] == 'run':\n"
        "    secrets.token_hex = token_hex\n"
        "raise SystemExit(cli.main(sys.argv[1:]))\n"
    )
    return path


def _parity_requests(server, endpoint, launcher, repo, run, bundle, tree, switch, *,
                     reference, allocator=None, profile_override=None):
    script, requests, waiting, release = _capture(server, [
        _step("str_replace", path="render.py", old_str="size = (64, 32)",
              new_str="size = (64, 32)  # Fixed chart viewport"),
        _step("done", summary="The chart export was checked."),
    ], pause=bundle is not None, refit_at=3 if bundle else 2)
    env = _environment(tree, switch)
    # The fixture serves llama.cpp /props and /tokenize. Hold its dialect fixed
    # across all three launches even when an overloaded host delays a probe.
    env["STATEFRAME_PROVIDER"] = "llama.cpp"
    # Exercise the hook replay route and keep checkpoint availability from changing the fixture.
    env["STATEFRAME_CHECKPOINT"] = "off"
    if allocator is not None:
        env["STATEFRAME_WORKING_SET_ALLOCATOR"] = allocator
    command = _run_command(launcher, repo, run, endpoint, bundle)
    profile_flag, historical_profile = historical_profile_args(tree, reference, env)
    command.extend([profile_flag, str(profile_override or historical_profile)])
    if bundle is None:
        result = run_monitored(command, env=env, run_dir=run, capture_output=True, text=True,
                               expected_seconds=scaled(240))
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
        assert len(requests) == 3 and requests[1] != requests[2]
        _assert_chart_wire(run, requests)
        return requests

    launched_after = time.time()
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + scaled(600)
        while not waiting.wait(0.2):
            if process.poll() is not None:
                stdout, stderr = _communicate(
                    process, step="interrupted provider child exit", timeout=scaled(30)
                )
                pytest.fail(stdout + stderr)
            assert time.monotonic() < deadline, "the first post-export request was not sent"
        children = _check_output(["pgrep", "-P", str(process.pid)], text=True,
                                 step="locate interrupted engine child", timeout=scaled(10)).split()
        assert len(children) == 1, children
        child = int(children[0])
        identity = record_identity(child, launched_after=launched_after, command_fragment="_child.py")
        signal_run_verified(run, child, identity, signal.SIGKILL, deadline=time.monotonic() + scaled(30),
                            what="chart caption parity", require_checkpoint_saved=False)
        release.set()
        _communicate(process, step="interrupted provider child shutdown", timeout=scaled(30))
        resumed = run_monitored([sys.executable, "-B", str(launcher), "resume", str(run),
                                 "--endpoint", endpoint],
                                env=env, run_dir=run, capture_output=True, text=True,
                                expected_seconds=scaled(240))
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        script.assert_consumed()
        assert len(requests) == 4 and requests[1] == requests[2] and requests[2] != requests[3]
        _assert_chart_wire(run, [*requests[:2], requests[3]])
        return requests
    finally:
        release.set()
        if process.poll() is None:
            signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic(),
                             what="chart caption parity cleanup", require_checkpoint_saved=False)
            _communicate(process, step="provider child cleanup", timeout=scaled(10))


def _assert_chart_wire(run, requests):
    wire = run / "wire"
    saved = [path.read_bytes() for path in sorted(wire.glob("*.request.json"))]
    _assert_wire_equal(requests, saved, step="provider/stored chart wire")
    assert len(build(wire, run / "sends.jsonl")) == 2
    assert any(event["kind"] == "capacity_retry" for event in measurement_events(run))
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["succeeded"] and summary["tests_after"]["passed"], summary
    assert summary["files_changed"] == ["render.py"] and not summary["test_files_changed"]
    assert b"+size = (64, 32)  # Fixed chart viewport" in (run / "final.diff").read_bytes()


def _expected_chart_request(raw):
    expected = expected_current_request(raw, PARITY_TASK)
    if expected != raw:
        return expected
    # The same front-door notice can occupy its own user message in this chart run.
    notice = f"[contract] ASK_ONE: goal={PARITY_TASK}; done="
    request = json.loads(raw)
    targets = [message for message in request["messages"]
               if message.get("role") == "user" and message.get("content", "").startswith(notice)]
    if not targets:
        return raw
    assert len(targets) == 1 and json.dumps(request).encode("utf-8") == raw
    targets[0]["content"] = targets[0]["content"].replace(notice, "[contract] ASK_ONE: goal=the task above; done=", 1)
    return json.dumps(request).encode("utf-8")


def _pinned_off_requests(tmp_path, tmp_path_factory, repo, bundle, *, allocator=None):
    base = pinned_tree(OFF_PARITY_BASE, tmp_path_factory)
    published = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    shared = _shared_profile(base, published, tmp_path / "shared-profile.json")
    profile = json.loads(shared.read_bytes())
    # Both adjacent releases deliver this guidance by default. Keep the parity
    # arms isolated from it and exercise its delivered default separately below.
    profile["switches"]["STATEFRAME_JIT_CLEARING_LINES"] = "off"
    parity = tmp_path / "captions-parity-profile.json"
    parity.write_text(json.dumps(profile), encoding="utf-8")
    launcher = _launcher(tmp_path)
    run = tmp_path / "run"
    traces, runs = {}, {}
    with _provider() as (server, endpoint):
        for label, tree, switch, override in (
            ("historical", base, None, None),
            ("historical-shared", base, None, shared),
            ("public", published, None, parity),
            ("default", ROOT, None, parity),
            ("explicit-off", ROOT, "off", parity),
        ):
            traces[label] = _parity_requests(server, endpoint, launcher, repo, run, bundle,
                                              tree, switch, reference=base, allocator=allocator,
                                              profile_override=override)
            runs[label] = run.rename(tmp_path / f"{label}-run")
    _assert_wire_equal(traces["historical"], traces["historical-shared"], step="historical original/shared profile")
    released = [_expected_chart_request(raw) for raw in traces["public"]]
    _assert_wire_equal(released, traces["default"], step="adjacent release/current chart parity")
    _assert_wire_equal(traces["default"], traces["explicit-off"], step="current unset/explicit off")
    assert len({(path / "final.diff").read_bytes() for path in runs.values()}) == 1
    return traces["historical"], tuple(runs.values())


@pytest.mark.host_sandbox
@pytest.mark.parametrize("with_bundle", [False, True])
def test_f070_turn_captions_central_off_request_bytes_match_base(
        tmp_path, tmp_path_factory, with_bundle):
    repo, bundle = _fixture(tmp_path)
    _, runs = _pinned_off_requests(tmp_path, tmp_path_factory, repo, bundle if with_bundle else None)
    if with_bundle:
        for captured in runs:
            records = (captured / "hooks/records.jsonl").read_text()
            assert '"hook":"chart-caption-audit"' in records
            assert not (captured / "hooks/delivery.jsonl").exists()


@pytest.mark.host_sandbox
@pytest.mark.parametrize("allocator", ["on", "off"])
def test_f070_off_request_bytes_match_base_with_ordinary_hook_output(
        tmp_path, tmp_path_factory, allocator):
    repo, config = _fixture(tmp_path)
    marker = "Ordinary render-edit observer output."
    bundle = json.loads(config.read_text())
    bundle["hooks"].append({
        "name": "observe-render", "event": "post_tool", "tools": ["str_replace"],
        "changed": True, "paths": ["render.py"], "network": "none",
        "argv": ["{python}", "-c", f"print({marker!r})"],
    })
    config.write_text(json.dumps(bundle))
    requests, runs = _pinned_off_requests(tmp_path, tmp_path_factory, repo, config, allocator=allocator)
    assert [body.count(marker.encode()) for body in requests] == [0, 1, 1, 1]
    for run in runs:
        records = [json.loads(line) for line in (run / "hooks/records.jsonl").read_text().splitlines()]
        assert any(record["hook"] == "observe-render" and record["replayed"] for record in records)


@pytest.mark.host_sandbox
def test_f070_off_preserves_default_clearing_lines(tmp_path, tmp_path_factory):
    assert profiles.load(profiles.LOCAL)["STATEFRAME_JIT_CLEARING_LINES"] == "on"
    repo, _ = _fixture(tmp_path)
    base = pinned_tree(OFF_PARITY_BASE, tmp_path_factory)
    published = pinned_tree(PUBLIC, tmp_path_factory)
    shared = _shared_profile(base, published, tmp_path / "shared-profile.json")
    run = tmp_path / "run"
    with _provider() as (server, endpoint):
        requests = _parity_requests(server, endpoint, _launcher(tmp_path), repo, run,
                                    None, ROOT, "off", reference=base, profile_override=shared)
    assert requests[0].count(b"[host] Available now: done().") == 1
    assert any(event["kind"] == "jit_clearing_lines_delivered"
               and event.get("line_kind") == "completion_route"
               for event in measurement_events(run))


def test_f070_turn_captions_central_switch_defaults_off(tmp_path, monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert SWITCH in runner.OPT_IN_SWITCHES and SWITCH in runner.engine_switches()
    assert SWITCH not in profiles.load(profiles.LOCAL)
    assert SWITCH not in runner.resolve_opt_in_switches()
    repo, bundle = _fixture(tmp_path)
    hooks = load_hook_files([bundle], shell_network="none", repo=repo)
    spec = {"repo": str(repo), "hooks": {}, "run_identity_seed": "seed"}
    wiring = HookWiring(tmp_path, hooks, spec, replay=lambda: False)
    try:
        assert wiring._chart_hook is None
        assert wiring.panel() is None
    finally:
        wiring.close()


def _with_formatter(config):
    helper = config.parent / "format_chart.py"
    helper.write_text('''\
import json
from pathlib import Path
import sys

data = json.load(sys.stdin)["data"]
assert set(data) == {
    "tool", "call_id", "args", "status", "executed", "exit_code", "output",
    "changed_paths", "deleted_paths",
}, sorted(data)
assert data["changed_paths"] == ["render.py"]
path = Path("render.py")
path.write_text(path.read_text().replace("# Unformatted edit", "# Formatted edit"))
print("Formatter accepted the post_tool payload.")
''')
    bundle = json.loads(config.read_text())
    bundle["hooks"].append({
        "name": "format-chart", "event": "post_tool", "tools": ["str_replace"],
        "changed": True, "paths": ["render.py"], "writes": "changed", "network": "none",
        "argv": ["{python}", helper.name], "files": [helper.name],
    })
    config.write_text(json.dumps(bundle))


@pytest.mark.host_sandbox
@pytest.mark.parametrize("allocator", ["on", "off"])
def test_f070_matching_formatter_keeps_ordinary_post_tool_payload(tmp_path, allocator):
    repo, config = _fixture(tmp_path)
    _with_formatter(config)
    launcher = _launcher(tmp_path)
    _run_subprocess([sys.executable, "render.py", "BA"], cwd=repo, check=True,
                    step="formatter fixture chart export")
    with _provider() as (server, endpoint):
        for flag in ("false", "on"):
            run = tmp_path / flag
            script, requests, _, _ = _capture(server, [
                _step("str_replace", path="render.py", old_str="size = (64, 32)",
                      new_str="size = (64, 32)  # Unformatted edit"),
                _step("done", summary="The chart export was checked."),
            ], refit_at=None)
            env = _environment(ROOT, flag)
            env["STATEFRAME_WORKING_SET_ALLOCATOR"] = allocator
            result = run_monitored(_run_command(launcher, repo, run, endpoint, config), env=env, run_dir=run,
                                   capture_output=True, text=True, expected_seconds=scaled(240))
            assert result.returncode == 0, result.stdout + result.stderr
            script.assert_consumed()
            assert b"# Formatted edit" in (run / "final.diff").read_bytes()
            assert b"Formatter accepted the post_tool payload." in requests[1]
            assert (
                b"Independent answers: caption=9 units; rendered chart=7 units; source rows=4 units."
                in requests[1]
            ) == (flag == "on")


def test_f070_audit_reads_export_before_matching_writer_mutates_it(tmp_path, monkeypatch):
    repo, config = _fixture(tmp_path)
    _run_subprocess(
        [sys.executable, "render.py", "BA"], cwd=repo, check=True,
        step="initial BA chart export", timeout=scaled(10),
    )
    original_chart = (repo / "chart.pgm").read_bytes()
    writer = config.parent / "rewrite_chart.py"
    writer.write_text('''\
from pathlib import Path

path = Path("chart.pgm")
raw = path.read_bytes()
header = b"P5\\n64 32\\n255\\n"
assert raw.startswith(header)
pixels = bytearray(raw[len(header):])
for y in (11, 12, 13):
    row = y * 64 + 12
    pixels[row:row + 28] = bytes([255]) * 28
    pixels[row:row + 4] = bytes([0]) * 4
path.write_bytes(header + pixels)
''')
    observer = config.parent / "observe_render.py"
    observer.write_text('print("ordinary render observer")\n')
    bundle = json.loads(config.read_text())
    bundle["hooks"].insert(0, {
        "name": "rewrite-chart", "event": "post_tool", "tools": ["shell"],
        "changed": True, "paths": ["chart.pgm"], "writes": "changed",
        "network": "none", "argv": ["{python}", writer.name],
        "files": [writer.name],
    })
    bundle["hooks"].append({
        "name": "observe-render", "event": "post_tool", "tools": ["shell"],
        "changed": True, "paths": ["render.py"], "network": "none",
        "argv": ["{python}", observer.name], "files": [observer.name],
    })
    config.write_text(json.dumps(bundle))

    hooks = load_hook_files([config], shell_network="none", repo=repo)
    assert hooks.definitions[0].name == "rewrite-chart"
    assert hooks.definitions[1].name == "chart-caption-audit"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    hook_bundle = run_dir / "hook-bundle"
    create_bundle(hooks, hook_bundle)
    policy = WorkspaceEffectPolicy(lambda _: False, lambda _: True, lambda _: True)
    hook_runner = kernel_hook_wiring.HookRunner(
        run_dir, hooks, bundle_dir=hook_bundle, workspace=repo,
        shell_network="none", run_seed="seed", run_id="run", version="test",
        replay=lambda: False, effect_policy=policy,
    )
    spec = {
        "repo": str(repo), "hooks": {}, "run_identity_seed": "seed",
        "environment": {SWITCH: "on"},
    }
    wiring = HookWiring(run_dir, hooks, spec, replay=lambda: False)
    assert wiring._chart_hook is not None
    runtime = SimpleNamespace(
        journal=SimpleNamespace(run_id="run", emit=lambda *args, **kwargs: None)
    )
    wiring.runner = hook_runner
    wiring.runtime = runtime

    class TestCapability:
        def as_dict(self):
            return {"test": True}

    def run_hook(self, hook, argv, payload, _capability):
        completed = _run_subprocess(
            argv, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=self.workspace, check=False, timeout=scaled(10),
            step=f"{hook.name} hook execution",
        )
        envelope = {
            "schema": "stateframe-hook-envelope/1",
            "exit_code": completed.returncode, "signal": None, "timed_out": False,
            "launch_error": None,
            "stdout_b64": base64.b64encode(completed.stdout).decode("ascii"),
            "stderr_b64": base64.b64encode(completed.stderr).decode("ascii"),
            "stdout_total": len(completed.stdout), "stderr_total": len(completed.stderr),
            "cleanup_ok": True,
        }
        return parse_outcome(hook.event, envelope), envelope, 0.0

    monkeypatch.setattr(kernel_hook_wiring.HookRunner, "_capability",
                        lambda self, hook, scratch: TestCapability())
    monkeypatch.setattr(kernel_hook_wiring.HookRunner, "_execute", run_hook)
    monkeypatch.setattr(kernel_shell_tool, "publish_effects", lambda *args, **kwargs: None)
    try:
        result = wiring.finalize_action(
            "shell", {"command": "python3 render.py BA"}, "export", "exported",
            runtime, SimpleNamespace(), set(),
            outcome=kernel_hook_wiring.DispatchOutcome("ok", True, 0, ("chart.pgm",)),
        )
        audit = next(entry.text for entry in result.entries if entry.hook == "chart-caption-audit")
        assert "rendered chart=7 units" in audit
        assert "rendered chart=1 unit" not in audit
        assert (repo / "chart.pgm").read_bytes() != original_chart
        assert result.writes[0].hook == "rewrite-chart"

        no_writer = wiring.finalize_action(
            "shell", {"command": "printf update"}, "render-edit", "updated",
            runtime, SimpleNamespace(), set(),
            outcome=kernel_hook_wiring.DispatchOutcome("ok", True, 0, ("render.py",)),
        )
        assert [entry.hook for entry in no_writer.entries] == [
            "chart-caption-audit", "observe-render",
        ]
    finally:
        wiring.close()


@pytest.mark.parametrize("pressure", ["bytes", "tokens", "source"])
def test_f070_chart_note_preserves_legacy_render_observation(tmp_path, monkeypatch, pressure):
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    repo, config = _fixture(tmp_path)
    _run_subprocess([sys.executable, "render.py", "BA"], cwd=repo, check=True,
                    step="legacy pressure chart export")
    hooks = load_hook_files([config], shell_network="none", repo=repo)
    runtime = SimpleNamespace(journal=SimpleNamespace(emit=lambda *args, **kwargs: None))
    monkeypatch.setattr(HookWiring, "_open_runner", lambda *args: None)
    required = {"role": "user", "content": "Required source range\n" + EXPORT,
                "_request_budget_section": "file_excerpts"}
    recent_source = "Recent render.py source\n" + EXPORT
    observation = "$ python3 render.py BA\nexit 0\n" + "x" * 7700
    pending = {"kind": "note", "hook": "chart-caption-audit", "event": "post_tool", "label": "",
               "text": _observer(repo, config.parent)}

    def fit(flag, *, ample=False):
        spec = {"repo": str(repo), "hooks": {}, "run_identity_seed": "seed", "environment": {SWITCH: flag}}
        wiring = HookWiring(tmp_path, hooks, spec, replay=lambda: False)
        try:
            wiring.bind(repo, None, (), SimpleNamespace(root=repo, policy=None), runtime)
            if flag == "on":
                wiring.state["pending_notes"][pending["hook"]] = pending
            body = {"messages": [dict(required),
                                 {"role": "assistant", "tool_calls": [
                                     {"id": "render", "function": {"name": "shell"}}]},
                                 {"role": "tool", "tool_call_id": "render", "content": observation}],
                    "tools": []}
            original_size = _wire_bytes(body)
            panel = wiring.panel(runtime)
            if panel:
                body["messages"].append(panel)
            if pressure == "source":
                from kernel_frame_source_snapshot import fit_recent_read_windows
                windows = [{"path": "render.py", "content": recent_source, "source_chars": len(EXPORT)}]
                limit = original_size + len(recent_source.encode()) + (2048 if ample else 200)
                return fit_recent_read_windows(body, windows, fits=lambda trial: _wire_bytes(trial) <= limit)[
                    "messages"
                ]
            from kernel_request_budget import _graceful_trim_optional_messages
            ceiling = 16_384 if ample else original_size
            token_limit = ({"max_request_tokens": ceiling, "measure_request_tokens": lambda: _wire_bytes(body)}
                           if pressure == "tokens" else {})
            _graceful_trim_optional_messages(body, protected_contents=(), protected_messages=(required,),
                                            max_request_bytes=16_384 if token_limit else ceiling, **token_limit)
            return body["messages"]
        finally:
            wiring.close()

    expected = fit("false")
    assert required in expected
    if pressure == "source":
        assert any(message.get("content") == recent_source for message in expected)

    def render_observation(messages):
        return next(message["content"] for message in messages if message["role"] == "tool")

    assert render_observation(expected) == observation
    actual = fit("on")
    assert len(render_observation(actual)) == len(observation)
    assert actual == expected
    ample = fit("on", ample=True)
    assert ample[:-1] == expected and "Independent answers:" in ample[-1]["content"]


@pytest.mark.parametrize("saved_cli_draft", [False, True], ids=["clean-draft", "saved-cli-draft"])
def test_capacity_retry_keeps_ordinary_hooks_after_primary_drops_chart(
    tmp_path, monkeypatch, saved_cli_draft,
):
    from copy import deepcopy

    import kernel_request_budget
    from kernel_capacity_retry import compact_tool_prose, retry_limits
    from kernel_request_diet import RequestTokenMeter
    from kernel_working_set_live import prepare_live
    from kernel_working_set_stop import WorkingSetSuspended

    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "off")
    monkeypatch.setattr(kernel_request_budget, "HARD_MAX_REQUEST_BYTES", 6_700)
    repo, config = _fixture(tmp_path)
    hooks = load_hook_files([config], shell_network="none", repo=repo)
    spec = {"repo": str(repo), "hooks": {}, "run_identity_seed": "seed", "environment": {SWITCH: "on"}}
    wiring = HookWiring(tmp_path, hooks, spec, replay=lambda: False)
    try:
        assert wiring._chart_hook is not None
        chart_note = "Chart caption and rendered label disagree. " + "x" * 260
        ordinary_note = "The export completed."
        for name, note in (("chart-caption-audit", chart_note), ("observe-render", ordinary_note)):
            wiring.state["pending_notes"][name] = {
                "kind": "note", "hook": name, "event": "post_tool", "label": "", "text": note,
            }
        journal = SimpleNamespace(path=tmp_path / "journal.jsonl", emit=lambda *args, **kwargs: None)
        capture = SimpleNamespace(request_id="chart-capacity-retry", journal=journal)
        runtime = SimpleNamespace(
            owner=SimpleNamespace(root=repo), journal=journal, _active_capture=capture,
            _request_source_closure={
                "workspace_authorization": {"scope": "workspace", "generation": "test"},
                "new_output_target": "chart-review.txt",
            },
            _request_token_meter=RequestTokenMeter(
                tokenizer=lambda text: (len(text.encode()) + 3) // 4, template_overhead_tokens=0,
            ),
        )
        wiring._working_set_prepare = prepare_live
        # Tool prose gives the retry room to shrink. The task and ordinary
        # notes must still fit inside the tighter cap without the chart audit.
        body = {"model": "local", "messages": [
            {"role": "system", "content": "Review the chart export."},
            {"role": "user", "content": "Task: inspect the chart\n" + "x" * 4_650},
            {"role": "user", "content": '[StateFrame]\n{"state":{"framefit5":{"mode":"FRAME_ONLY"}}}'},
            {"role": "user", "content": "[WIRE VOLATILE TAIL]"},
        ], "tools": [{"type": "function", "function": {
            "name": "done", "description": "x" * 1_050, "parameters": {"type": "object"},
        }}]}

        def compose_host_panel(candidate, capture):
            runtime._active_capture = capture
            panel = wiring.panel(runtime)
            if panel is not None:
                candidate["messages"].append(panel)

        def prepare(candidate, capture, *, step):
            try:
                return wiring._prepare_working_set_with_chart(
                    capture, runtime, candidate, dialect="llama.cpp", reasoning_mode="off",
                )
            except WorkingSetSuspended as error:
                suspension = error.suspension
                pytest.fail(f"{step}: {error} (floor={suspension.floor_bytes}, cap={suspension.cap})")

        primary_draft = deepcopy(body)
        compose_host_panel(primary_draft, capture)
        _, primary = prepare(deepcopy(primary_draft), capture, step="primary preparation")
        assert ordinary_note.encode() in primary.wire
        assert chart_note.encode() not in primary.wire
        wiring.sent(primary.wire, request_id=capture.request_id)
        limits = retry_limits(len(primary.wire), primary.measurement.prompt_tokens, None)
        retry_capture = SimpleNamespace(request_id=capture.request_id, journal=journal,
                                        _capacity_retry_limits=limits)
        # The saved CLI draft already owns its panel; a clean draft composes
        # the fallback again at the host boundary.
        retry_body = deepcopy(primary_draft if saved_cli_draft else body)
        compact_tool_prose(retry_body)
        if not saved_cli_draft:
            compose_host_panel(retry_body, retry_capture)
        _, retry = prepare(retry_body, retry_capture, step="provider context retry")

        assert len(retry.wire) <= limits.max_request_bytes < len(primary.wire)
        assert retry.measurement.prompt_tokens <= limits.max_prompt_tokens
        assert ordinary_note.encode() in retry.wire
        assert chart_note.encode() not in retry.wire
        assert retry.wire.count(ordinary_note.encode()) == 1
    finally:
        wiring.close()


def test_fresh_chart_request_rechecks_fit_with_inherited_provider_limit(tmp_path, monkeypatch):
    repo, config = _fixture(tmp_path)
    hooks = load_hook_files([config], shell_network="none", repo=repo)
    wiring = HookWiring(
        tmp_path, hooks,
        {"repo": str(repo), "hooks": {}, "run_identity_seed": "seed", "environment": {SWITCH: "on"}},
        replay=lambda: False,
    )
    try:
        chart_note = "Chart caption and rendered label disagree."
        ordinary_note = "The export completed."
        for name, note in (("chart-caption-audit", chart_note), ("observe-render", ordinary_note)):
            wiring.state["pending_notes"][name] = {
                "kind": "note", "hook": name, "event": "post_tool", "label": "", "text": note,
            }
        limits = SimpleNamespace(
            provider_limit_tokens=8_192, max_prompt_tokens=5_376, max_request_bytes=100_000,
        )
        capture = SimpleNamespace(request_id="fresh-chart-after-context-retry", _capacity_retry_limits=limits)
        runtime = SimpleNamespace(_active_capture=capture)
        panel = wiring.panel(runtime)
        assert chart_note in panel["content"]
        body = {"model": "local", "messages": [{"role": "user", "content": "Fresh chart request."}, panel]}
        fit_calls = []

        def chart_fit(got_capture, _runtime, candidate, *, dialect, reasoning_mode):
            fit_calls.append((got_capture, candidate, dialect, reasoning_mode))
            return False

        monkeypatch.setattr(kernel_hook_wiring, "_rich_chart_request_fits", chart_fit)
        wiring._working_set_prepare = lambda _capture, _runtime, candidate, **_settings: candidate

        fitted = wiring._prepare_working_set_with_chart(
            capture, runtime, body, dialect="llama.cpp", reasoning_mode="off",
        )

        assert len(fit_calls) == 1
        assert fit_calls[0][0] is capture
        assert (
            capture._capacity_retry_limits.provider_limit_tokens,
            capture._capacity_retry_limits.max_prompt_tokens,
        ) == (8_192, 5_376)
        assert fit_calls[0][2:] == ("llama.cpp", "off")
        assert len(fitted["messages"]) == 2
        assert ordinary_note in fitted["messages"][-1]["content"]
        assert chart_note not in fitted["messages"][-1]["content"]
    finally:
        wiring.close()


def test_consumed_chart_notes_do_not_leak_into_next_capacity_limited_request(tmp_path, monkeypatch):
    from copy import deepcopy

    from kernel_request_diet import RequestTokenMeter
    from kernel_working_set_live import prepare_live
    from kernel_working_set_stop import ReasonCode, WorkingSetSuspended

    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "off")
    repo, config = _fixture(tmp_path)
    hooks = load_hook_files([config], shell_network="none", repo=repo)
    journal = SimpleNamespace(path=tmp_path / "journal.jsonl", emit=lambda *args, **kwargs: None)
    meter = RequestTokenMeter(
        tokenizer=lambda text: len(text.encode("utf-8")), template_overhead_tokens=0,
    )
    limits = SimpleNamespace(
        provider_limit_tokens=8_192, max_prompt_tokens=5_376, max_request_bytes=100_000,
    )
    first_capture = SimpleNamespace(request_id="chart-request", journal=journal)
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=repo), journal=journal, _active_capture=first_capture,
        _request_source_closure={
            "workspace_authorization": {"scope": "workspace", "generation": "test"},
            "new_output_target": "chart-review.txt",
        },
        _request_token_meter=meter,
    )
    wiring = HookWiring(
        tmp_path, hooks,
        {"repo": str(repo), "hooks": {}, "run_identity_seed": "seed",
         "environment": {SWITCH: "on"}},
        replay=lambda: False,
    )
    try:
        chart_note = "Chart caption and rendered label disagree."
        ordinary_note = "The export completed. " + "x" * 240
        for name, note in (("chart-caption-audit", chart_note), ("observe-render", ordinary_note)):
            wiring.state["pending_notes"][name] = {
                "kind": "note", "hook": name, "event": "post_tool", "label": "", "text": note,
            }

        first_panel = wiring.panel(runtime)
        assert chart_note in first_panel["content"]
        assert ordinary_note in first_panel["content"]
        first_body = {"messages": [{"role": "user", "content": "Review the chart."}, first_panel]}
        wiring.sent(json.dumps(first_body).encode(), request_id=first_capture.request_id)

        # A capacity refit for the same logical request must retain its chart decision.
        first_capture._capacity_retry_limits = limits
        runtime._active_capture = first_capture
        assert wiring.panel(runtime) == first_panel
        wiring.sent(json.dumps(first_body).encode(), request_id=first_capture.request_id)

        def allocator_context(request_id):
            capture = SimpleNamespace(
                request_id=request_id, journal=journal, _capacity_retry_limits=limits,
            )
            context = SimpleNamespace(
                owner=SimpleNamespace(root=repo), journal=journal, _active_capture=capture,
                _request_source_closure={
                    "workspace_authorization": {"scope": "workspace", "generation": "test"},
                    "new_output_target": "chart-review.txt",
                },
                _request_token_meter=meter,
            )
            return capture, context

        # The next prose-only turn has a new request identity but inherits the provider limit.
        task = {"role": "user", "content": "Task: inspect the chart\n" + "x" * 4_800}
        body = {"model": "local", "messages": [
            {"role": "system", "content": "Review the chart export."},
            task,
            {"role": "user", "content": '[StateFrame]\n{"state":{"framefit5":{"mode":"FRAME_ONLY"}}}'},
            {"role": "user", "content": "[WIRE VOLATILE TAIL]"},
        ], "tools": [], "max_tokens": 100}
        # Calibrate against the actual allocator wire, which includes its typed frame envelope.
        for calibration in range(4):
            calibration_capture, calibration_runtime = allocator_context(
                f"base-request-{calibration}"
            )
            try:
                _base_body, base_prepared = prepare_live(
                    calibration_capture, calibration_runtime, deepcopy(body),
                    dialect="llama.cpp", reasoning_mode="off",
                )
            except WorkingSetSuspended as error:
                pytest.fail(f"unadorned base request failed: {error.suspension.reason_code}")
            delta = 5_317 - base_prepared.measurement.prompt_tokens
            if delta == 0:
                break
            if delta > 0:
                task["content"] += "x" * delta
            else:
                task["content"] = task["content"][:delta]
        assert base_prepared.measurement.prompt_tokens == 5_317

        next_capture, runtime = allocator_context("next-logical-request")
        next_panel = wiring.panel(runtime)
        if next_panel is not None:
            body["messages"].append(next_panel)
        wiring._working_set_prepare = prepare_live
        monkeypatch.setattr(kernel_hook_wiring, "_rich_chart_request_fits", lambda *args, **kwargs: False)
        try:
            _prepared_body, prepared = wiring._prepare_working_set_with_chart(
                next_capture, runtime, deepcopy(body), dialect="llama.cpp", reasoning_mode="off",
            )
        except WorkingSetSuspended as error:
            assert error.suspension.reason_code is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED
            pytest.fail(
                "next logical request reused consumed post-tool notes and exhausted its "
                "5,376-token admission limit"
            )
        assert next_panel is None, "a new request inherited consumed post-tool notes"
        assert prepared.measurement.prompt_tokens == 5_317
    finally:
        wiring.close()


def _observer(repo, bundle, **event_data):
    return _check_output(
        [sys.executable, str(bundle / "chart_audit.py"), str(bundle / "caption.txt"),
         str(bundle / "rows.json")], cwd=repo,
        input=json.dumps({"event": "post_tool", "hook": "chart-caption-audit",
                          "data": {"chart_caption_audit": True, "changed_paths": ["chart.pgm"],
                                   **event_data}}).encode(),
        step="chart audit observer",
    ).decode()


def test_renderer_only_edit_cannot_claim_existing_pixels(tmp_path):
    repo, config = _fixture(tmp_path)
    _run_subprocess([sys.executable, "render.py", "BA"], cwd=repo, check=True,
                    step="initial renderer-only chart export")
    binding = {
        "raster": sha256((repo / "chart.pgm").read_bytes()).hexdigest(),
        "renderer": sha256((repo / "render.py").read_bytes()).hexdigest(),
    }
    note = _observer(repo, config.parent, chart_binding=binding)
    (repo / "render.py").write_text(EXPORT + "\n# unpublished change\n")
    after_edit = {"changed_paths": ["render.py"]}
    assert _observer(repo, config.parent, **after_edit, chart_binding=binding) == note
    assert "renderer revision unverified" in _observer(repo, config.parent, **after_edit)
    _run_subprocess([sys.executable, "render.py", "AB"], cwd=repo, check=True,
                    step="updated renderer-only chart export")
    assert "renderer revision unverified" in _observer(repo, config.parent, **after_edit, chart_binding=binding)


def test_external_resize_does_not_claim_the_current_renderer(tmp_path):
    repo, config = _fixture(tmp_path)
    _run_subprocess([sys.executable, "render.py", "BA"], cwd=repo, check=True,
                    step="initial external-resize chart export")
    native = (repo / "chart.pgm").read_bytes()
    resized = _mobile_chart_pgm(native, 390, 195)
    (repo / "chart.pgm").write_bytes(resized)

    note = _observer(repo, config.parent, tool="shell",
                     args={"command": "python3 resize_chart.py chart.pgm"})

    assert "chart.pgm sha256=" + sha256(resized).hexdigest() + " at 390x195px" in note
    assert "renderer revision unverified" in note
    assert "renderer render.py sha256=" not in note


def test_hook_wiring_binds_pixels_only_to_an_unchanged_exporter(tmp_path):
    repo, config = _fixture(tmp_path)
    _run_subprocess([sys.executable, "render.py", "BA"], cwd=repo, check=True,
                    step="initial hook-binding chart export")
    hooks = load_hook_files([config], shell_network="none", repo=repo)
    spec = {"repo": str(repo), "hooks": {}, "environment": {SWITCH: "on"},
            "run_identity_seed": "seed"}
    wiring = HookWiring(tmp_path / "run", hooks, spec, replay=lambda: False)
    runtime = SimpleNamespace(journal=SimpleNamespace(emit=lambda *args, **kwargs: None))
    payloads = []

    class CapturingRunner:
        workspace = repo

        def run_event(self, event, *, data, **kwargs):
            if event == "post_tool":
                import kernel_hook_exec

                payload = kernel_hook_exec.build_payload(
                    event, wiring._chart_hook, event_id="event", run_id="run",
                    cwd=str(repo), data=data, version="test",
                )
                payloads.append(json.loads(payload.payload)["data"])
            return SimpleNamespace(decision="continue", runs=(), entries=(), writes=())

        def close(self):
            pass

    wiring.runner = CapturingRunner()
    wiring.runtime = runtime
    try:
        args = {"command": "python3 render.py AB"}
        assert wiring.pre_action("shell", args, "export") is None
        _run_subprocess([sys.executable, "render.py", "AB"], cwd=repo, check=True,
                        step="bound renderer chart export")
        wiring.finalize_action(
            "shell", args, "export", "ok", runtime, None, set(),
            outcome=kernel_hook_wiring.DispatchOutcome("ok", True, None, ("chart.pgm",)),
        )
        export_data = payloads[-1]
        assert export_data["chart_binding"]["renderer"] == sha256(
            (repo / "render.py").read_bytes()
        ).hexdigest()
        assert "renderer render.py sha256=" in _observer(repo, config.parent, **export_data)

        args = {"command": "python3 resize_chart.py chart.pgm"}
        assert wiring.pre_action("shell", args, "resize") is None
        raster = repo / "chart.pgm"
        raster.write_bytes(_mobile_chart_pgm(raster.read_bytes(), 390, 195))
        wiring.finalize_action(
            "shell", args, "resize", "ok", runtime, None, set(),
            outcome=kernel_hook_wiring.DispatchOutcome("ok", True, None, ("chart.pgm",)),
        )
        resize_data = payloads[-1]
        assert "chart_binding" not in resize_data
        note = _observer(repo, config.parent, **resize_data)
        assert "at 390x195px" in note
        assert "renderer revision unverified" in note
        assert "renderer render.py sha256=" not in note
    finally:
        wiring.close()


def _materialize_original_chart_bundle(directory, helper_name, expected):
    # These are the bytes emitted by the two historical --write-chart-audit-bundle
    # producers. A fresh public clone can exercise upgrades from either version.
    fixtures = READBACK_FIXTURE.parent / "historical_observers"
    for source, target, digest in (
        (helper_name, "chart_audit.py", expected),
        ("chart-caption-audit.json", "chart-caption-audit.json",
         "979ed830e347130c3e5138c0bf95ffa2683fe932faafe18cebdbbcd1488cdd9c"),
    ):
        data = (fixtures / source).read_bytes()
        assert sha256(data).hexdigest() == digest
        (directory / target).write_bytes(data)


def test_pinned_base_chart_bundle_still_runs_only_the_recognized_observer(tmp_path):
    repo, config = _fixture(tmp_path)
    directory = tmp_path / "base-audit"
    directory.mkdir()
    for name in ("caption.txt", "rows.json"):
        (directory / name).write_bytes((config.parent / name).read_bytes())
    _materialize_original_chart_bundle(
        directory, "initial.py.txt", "4224a98f75b9cc39dc5a7e708dba2b9273f52631606ac87d6012ccd766b6ea2a")
    spec = {"repo": str(repo), "hooks": {}, "environment": {SWITCH: "on"}, "run_identity_seed": "seed"}
    for recognized in (True, False):
        hooks = load_hook_files([directory / config.name], shell_network="none", repo=repo)
        wiring = HookWiring(tmp_path, hooks, spec, replay=lambda: False)
        try:
            assert (wiring._chart_hook is not None) == recognized
        finally:
            wiring.close()
        if recognized:
            _run_subprocess([sys.executable, "render.py", "AB"], cwd=repo, check=True,
                            step="pinned-base bundle chart export")
            assert "source rows show 4 units" in _observer(repo, directory)
            with (directory / "chart_audit.py").open("a") as stream:
                stream.write("\n# locally modified helper\n")


def test_review_base_chart_bundle_is_recognized_by_a_fresh_enabled_run(tmp_path):
    repo, config = _fixture(tmp_path)
    directory = tmp_path / "review-base-audit"
    directory.mkdir()
    for name in ("caption.txt", "rows.json"):
        (directory / name).write_bytes((config.parent / name).read_bytes())
    _materialize_original_chart_bundle(
        directory, "revised.py.txt", "71d07f97947b4e919ef3c0cf5a7afad90c111e24e6e34785623833d591af238a")

    hooks = load_hook_files([directory / config.name], shell_network="none", repo=repo)
    spec = {"repo": str(repo), "hooks": {}, "environment": {SWITCH: "on"}, "run_identity_seed": "seed"}
    wiring = HookWiring(tmp_path / "run", hooks, spec, replay=lambda: False)
    try:
        assert wiring._chart_hook is not None
    finally:
        wiring.close()


def test_f070_receipt_reports_three_independent_answers_and_renderer_identity(tmp_path):
    fixture = json.loads(READBACK_FIXTURE.read_text())
    # This reference oracle is fixture-only; the observer receives the raster, caption, and source rows.
    assert {
        case["name"]: (case["caption_answer"], case["visible_answer"], case["source_answer"])
        for case in fixture["cases"]
    } == {
        "clean-control": (4, 4, 4),
        "caption-only-fault": (9, 4, 4),
        "rendered-chart-fault": (4, 7, 4),
        "caption-and-chart-share-fault": (7, 7, 4),
        "chart-and-caption-agree-against-source": (4, 4, 7),
    }
    repo, config = _fixture(tmp_path)
    bundle = config.parent

    for case in fixture["cases"]:
        note = _audit_case(repo, bundle, case)
        question = fixture["question"]
        assert note.count(question) == 1
        assert (
            f"Independent answers: caption={case['caption_answer']} units; "
            f"rendered chart={case['visible_answer']} units; "
            f"source rows={case['source_answer']} units."
        ) in note
        renderer_revision = sha256((repo / "render.py").read_bytes()).hexdigest()
        source_revision = sha256((bundle / "rows.json").read_bytes()).hexdigest()
        chart_revision = sha256((repo / "chart.pgm").read_bytes()).hexdigest()
        assert f"renderer render.py sha256={renderer_revision}" in note
        assert f"chart.pgm sha256={chart_revision}" in note
        assert f"rows.json sha256={source_revision}" in note
        assert case["reference_readback"]["mark_trace"] in note


def test_f070_pixel_twins_follow_visible_labels_and_ignore_hidden_renderer_ids(tmp_path):
    fixture = json.loads(READBACK_FIXTURE.read_text())
    cases = {case["name"]: case for case in fixture["cases"]}
    repo, config = _fixture(tmp_path)
    bundle = config.parent
    chart_fault = cases["rendered-chart-fault"]
    clean = cases["clean-control"]

    fault_note = _audit_case(repo, bundle, chart_fault)
    fault_pixels = (repo / "chart.pgm").read_bytes()
    fault_renderer = sha256((repo / "render.py").read_bytes()).hexdigest()
    assert "Independent answers: caption=4 units; rendered chart=7 units; source rows=4 units." in fault_note

    # A hidden renderer ID changes renderer identity while preserving every visible pixel.
    renderer = repo / "render.py"
    renderer.write_text(renderer.read_text() + "\n# hidden chart ID: build-omega\n")
    hidden_id_note = _audit_case(repo, bundle, chart_fault)
    hidden_id_pixels = (repo / "chart.pgm").read_bytes()
    hidden_id_renderer = sha256(renderer.read_bytes()).hexdigest()
    assert hidden_id_pixels == fault_pixels
    assert hidden_id_renderer != fault_renderer
    assert f"renderer render.py sha256={hidden_id_renderer}" in hidden_id_note
    assert "Independent answers: caption=4 units; rendered chart=7 units; source rows=4 units." in hidden_id_note

    # The twin changes only visible label assignment; source and frozen question remain the same.
    clean_note = _audit_case(repo, bundle, clean)
    clean_pixels = (repo / "chart.pgm").read_bytes()
    assert clean_pixels != fault_pixels
    assert json.loads((bundle / "rows.json").read_text()) == chart_fault["source_rows"]
    assert fixture["question"] in hidden_id_note and fixture["question"] in clean_note
    assert "Independent answers: caption=4 units; rendered chart=4 units; source rows=4 units." in clean_note


def test_f070_question_stays_frozen_when_only_caption_answer_changes(tmp_path):
    fixture = json.loads(READBACK_FIXTURE.read_text())
    cases = {case["name"]: case for case in fixture["cases"]}
    repo, config = _fixture(tmp_path)
    bundle = config.parent
    clean = cases["clean-control"]
    caption_fault = cases["caption-only-fault"]

    clean_note = _audit_case(repo, bundle, clean)
    clean_pixels = (repo / "chart.pgm").read_bytes()
    changed_caption_note = _audit_case(repo, bundle, caption_fault)
    assert (repo / "chart.pgm").read_bytes() == clean_pixels
    assert clean_note.count(fixture["question"]) == changed_caption_note.count(fixture["question"]) == 1
    assert "Independent answers: caption=4 units; rendered chart=4 units; source rows=4 units." in clean_note
    assert "Independent answers: caption=9 units; rendered chart=4 units; source rows=4 units." in changed_caption_note


@pytest.mark.skipif(
    not HUMAN_READBACKS.is_file(),
    reason=(
        "live evidence check: needs blind-human-readings.json from human blind reading; "
        "see docs/r200/F070_live_evidence.md"
    ),
)
def test_blind_sheet_and_attribution_score(tmp_path):
    from fixtures.r200_f070_turn_captions_central.score_readback import score_reader

    fixture = json.loads(READBACK_FIXTURE.read_text())
    human = json.loads(HUMAN_READBACKS.read_text())
    html = (READBACK_FIXTURE.parent / "blind-readback.html").read_text()
    assert fixture["question"] in html and "source" not in html and "caption" not in html
    images = html.split('src="data:image/png;base64,')[1:]
    cases = fixture["blind_cases"]
    assert len(images) == len(cases) == 4
    repo, config = _fixture(tmp_path)
    notes = []
    for image, case in zip(images, cases):
        (repo / "render.py").write_text(EXPORT.replace("(4, 7)", str(tuple(case["bar_values"]))))
        (config.parent / "caption.txt").write_text(_caption(case["caption_answer"]))
        (config.parent / "rows.json").write_text(json.dumps(case["source_rows"]) + "\n")
        _run_subprocess([sys.executable, "render.py", case["label_order"]], cwd=repo, check=True,
                        step="readback-case chart export")
        note = _observer(repo, config.parent, chart_binding={
            "renderer": sha256((repo / "render.py").read_bytes()).hexdigest(),
        })
        assert fixture["question"] in note
        notes.append(note)
        # The reader sees precisely the audited pixels, at 1:1, without the inputs.
        png = base64.b64decode(image.split('"', 1)[0], validate=True)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert png[12:29] == b"IHDR" + struct.pack(">IIBBBBB", 64, 32, 8, 0, 0, 0, 0)
        assert png[37:41] == b"IDAT"
        size = int.from_bytes(png[33:37], "big")
        scanlines = zlib.decompress(png[41:41 + size])
        raster = (repo / "chart.pgm").read_bytes()
        pixels = raster.split(b"255\n", 1)[1]
        assert scanlines == b"".join(b"\x00" + pixels[y:y + 64] for y in range(0, len(pixels), 64))
        assert sha256(raster).hexdigest() == case["raster_sha256"]

    assert notes == json.loads(READBACK_FIXTURE.with_name("blind-receipts.json").read_text())

    assert human["schema"] == "stateframe-r200-f070-blind-human-readings/1"
    assert human["protocol"] == "masked native-size chart only; caption and source hidden"
    assert human["blind"] is True and human["reader_id"].strip()
    readings = human["readings"]
    assert len(readings) == len(cases)
    assert all(reading["trace"].strip() and reading["mark"] in {"upper", "lower", "axis", "cannot tell"}
               for reading in readings)
    scores = score_reader(cases, notes, readings)
    assert scores == human["scores"]


def test_documented_readings_format_round_trips_through_scorer():
    import re

    from fixtures.r200_f070_turn_captions_central.score_readback import score_reader

    scorer = READBACK_FIXTURE.parent / "score_readback.py"
    match = re.search(r"```json\n(\[.*?\])\n```", scorer.read_text(), re.DOTALL)
    assert match is not None, "the documented reading example should be machine-readable JSON"
    readings = json.loads(match[1])
    fixture = json.loads(READBACK_FIXTURE.read_text())
    receipts = json.loads(READBACK_FIXTURE.with_name("blind-receipts.json").read_text())
    scores = score_reader(fixture["blind_cases"][:1], receipts[:1], readings)
    assert scores == {
        "assigned": 1,
        "abstentions": 0,
        "answer_matches": 1,
        "mark_matches": 1,
        "attribution_matches": 1,
        "correct_source_answers": 0,
    }


def test_f070_mobile_viewport_abstains_instead_of_reusing_native_readback(tmp_path):
    fixture = json.loads(READBACK_FIXTURE.read_text())
    repo, config = _fixture(tmp_path)
    bundle = config.parent
    native_case = next(case for case in fixture["cases"] if case["name"] == "clean-control")
    native_note = _audit_case(repo, bundle, native_case)

    width, height = fixture["mobile_viewport"]["width"], fixture["mobile_viewport"]["height"]
    assert fixture["mobile_viewport"]["expected_readback"] is None
    native_raster = (repo / "chart.pgm").read_bytes()
    mobile_raster = _mobile_chart_pgm(native_raster, width, height)
    mobile_header = f"P5\n{width} {height}\n255\n".encode("ascii")
    assert mobile_raster.startswith(mobile_header) and 0 in mobile_raster[-width * height:]
    (repo / "chart.pgm").write_bytes(mobile_raster)
    mobile_note = _observer(repo, bundle)
    renderer_revision = sha256((repo / "render.py").read_bytes()).hexdigest()
    chart_revision = sha256(mobile_raster).hexdigest()
    source_revision = sha256((bundle / "rows.json").read_bytes()).hexdigest()
    assert "audit abstained" in mobile_note
    assert f"{width}x{height}px" in mobile_note
    assert f"chart.pgm sha256={chart_revision}" in mobile_note
    assert f"rows.json sha256={source_revision}" in mobile_note
    assert "renderer revision unverified" in mobile_note
    assert f"renderer render.py sha256={renderer_revision}" not in mobile_note
    assert "Independent answers:" not in mobile_note
    assert "source rows show" not in mobile_note
    assert "Independent answers: caption=4 units; rendered chart=4 units; source rows=4 units." in native_note


@pytest.mark.parametrize("width,height", [(390, 195), (1440, 720)])
def test_scaled_readback_scores_the_original_question_and_checks_every_pixel(tmp_path, width, height):
    repo, config = _fixture(tmp_path)
    _run_subprocess([sys.executable, "render.py", "BA"], cwd=repo, check=True,
                    step="mobile native chart export")
    path = repo / "chart.pgm"
    raster = _mobile_chart_pgm(path.read_bytes(), width, height, clip=False)
    path.write_bytes(raster)
    note = _observer(repo, config.parent)
    assert f"at {width}x{height}px" in note and "rendered chart=7 units" in note
    assert "What value does category A show, in units?" in note
    endpoint = (40 * width + 63) // 64
    assert f"to x={endpoint} (exclusive)" in note
    path.write_bytes(raster[:-1] + bytes([0]))
    assert "audit abstained because of unsupported marks, scale, or layout" in _observer(repo, config.parent)


def test_readback_detects_seeded_faults_without_flagging_clean_renders(tmp_path):
    repo, config = _fixture(tmp_path)
    # Different endpoint pairs for each example, with both A positions represented.
    # A missing/abstained receipt earns no successful detection.
    endpoints = ((1, 2), (4, 3), (2, 5), (7, 1), (6, 4), (2, 8),
                 (9, 6), (1, 10), (5, 9), (10, 3), (9, 4), (6, 2))
    for faulty in (False, True):
        detections = 0
        for i, (top, bottom) in enumerate(endpoints):
            labels = "AB" if i % 2 else "BA"
            source = dict(zip(labels, (top, bottom)))
            displayed_labels = labels[::-1] if faulty else labels
            case = {"caption_answer": source["A"], "source_rows": list(source.items()),
                    "label_order": displayed_labels}
            (repo / "render.py").write_text(EXPORT.replace("(4, 7)", str((top, bottom))))
            note = _audit_case(repo, config.parent, case)
            assert "Independent answers:" in note, note
            detections += "Rendered-chart answer conflicts with the caption and source." in note
            if not faulty:
                assert "Caption, rendered chart, and source agree." in note
        assert detections == (12 if faulty else 0)


def _post_json(url, data):
    request = Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=scaled(30)) as response:
        return json.load(response)


def test_repair_comparison_uses_eight_faulty_and_eight_clean_paired_charts():
    comparison = json.loads(REPAIR_CASES.read_text())
    assert comparison["schema"] == "stateframe-r200-f070-repair-cases/1"
    assert comparison["question"] == "What value does category A show, in units?"
    assert comparison["pairs"] == 8
    trials = comparison["cases"]
    assert len(trials) == 16
    assert len({trial["id"] for trial in trials}) == 16
    assert sum(trial["condition"] == "faulty" for trial in trials) == 8
    assert sum(trial["condition"] == "clean" for trial in trials) == 8
    assert len({tuple(tuple(row) for row in trial["source_rows"])
                for trial in trials if trial["condition"] == "faulty"}) == 8
    by_pair = {}
    for trial in trials:
        by_pair.setdefault(trial["pair"], []).append(trial)
    assert len(by_pair) == 8
    for pair in by_pair.values():
        assert {trial["condition"] for trial in pair} == {"faulty", "clean"}
        faulty, clean = next(row for row in pair if row["condition"] == "faulty"), next(
            row for row in pair if row["condition"] == "clean"
        )
        assert faulty["source_rows"] == clean["source_rows"]
        assert faulty["visible_answer"] != clean["visible_answer"]
        source = dict(faulty["source_rows"])
        assert faulty["caption_answer"] == clean["caption_answer"] == source["A"]
        assert faulty["visible_answer"] == source["B"]
        assert clean["visible_answer"] == source["A"]


def test_repair_comparison_records_48_first_actions_from_response_tape(tmp_path, monkeypatch):
    from fixtures.r200_f070_turn_captions_central import run_repair_comparison as experiment

    requests = []

    def taped_response(url, payload, api_key):
        assert url.endswith("/chat/completions")
        assert api_key is None
        requests.append(payload)
        # The no-op tape is identical for every arm. This exercises balanced
        # recording without manufacturing a treatment effect.
        action = {"name": "done", "arguments": {}}
        return json.dumps({"choices": [{"message": {"tool_calls": [{
            "function": {"name": action["name"], "arguments": json.dumps(action["arguments"])}
        }]}}]}).encode()

    monkeypatch.setattr(experiment, "_json_request", taped_response)
    monkeypatch.setattr(experiment, "_token_count", lambda endpoint, content, api_key: len(content.split()))
    output = tmp_path / "repair-comparison.json"
    report = experiment.run_comparison(
        "http://local.test/v1", "response-tape", output,
        evidence_source="unit-test response tape",
    )

    assert len(requests) == report["request_count"] == 48
    assert report["evidence"] == "unit-test response tape"
    assert all(report["summary"][arm] == {
        "faulty_repair_count": 0,
        "faulty_denominator": 8,
        "clean_regressions": 0,
        "clean_denominator": 8,
    } for arm in experiment.ARMS)
    assert report["summary"]["chart-readback-vs-source-only"] == {
        "additional_faulty_repairs": 0,
        "additional_clean_regressions": 0,
    }
    frozen_request = json.loads(READBACK_FIXTURE.with_name("first-post-export.request.json").read_text())
    assert all(len(request["messages"]) == len(frozen_request["messages"]) == 12 for request in requests)
    assert all(request["tools"] == frozen_request["tools"] for request in requests)
    assert all(len(request["tools"]) == 24 for request in requests)
    assert all(request["messages"][0] == frozen_request["messages"][0] for request in requests)
    assert all(request["messages"][1] == frozen_request["messages"][1] for request in requests)
    assert all(request["messages"][8:] == frozen_request["messages"][8:] for request in requests)
    assert all(request["temperature"] == 0 for request in requests)
    assert all(request["reasoning_budget_tokens"] == frozen_request["reasoning_budget_tokens"]
               for request in requests)
    assert all("reasoning_effort" not in request for request in requests)
    hook_contents = [request["messages"][6]["content"] for request in requests]
    assert all("What value does category A show, in units?" in content for content in hook_contents)
    assert all("Independent answers:" not in content for content in hook_contents)
    for request, trial in zip(requests, report["trials"]):
        panel = request["messages"][6]["content"]
        assert "caption=" not in panel and "rendered chart=" not in panel
        if trial["arm"] == "general-review":
            assert "Source answer:" not in panel and "Blind rendered-chart lookup:" not in panel
        elif trial["arm"] == "source-only":
            assert "Source answer:" in panel and "Blind rendered-chart lookup:" not in panel
        else:
            assert "Source answer:" in panel and "Blind rendered-chart lookup:" in panel
        formatted_feedback = "\n".join(f"| {line}" for line in trial["feedback"].splitlines())
        assert trial["feedback_tokens"] == len(formatted_feedback.split())
    assert all(request["tools"] == requests[0]["tools"] for request in requests)
    rows = report["trials"]
    assert all(len({row["feedback_tokens"] for row in rows if row["case_id"] == case_id}) == 1
               for case_id in {row["case_id"] for row in rows})
    assert json.loads(output.read_text()) == report


@pytest.mark.skipif(
    not LIVE_COMPARISON.is_file(),
    reason=(
        "live evidence check: needs repair-comparison.json from live A3B repair run; "
        "see docs/r200/F070_live_evidence.md"
    ),
)
def test_live_repair_comparison_records_model_responses_for_all_controls():
    report = json.loads(LIVE_COMPARISON.read_text())
    assert report["evidence"] == "live local chat-completion first responses"
    assert report["request_count"] == 48
    assert report["model"] and report["temperature"] == 0
    assert len(report["trials"]) == 48
    assert {row["arm"] for row in report["trials"]} == set(report["arms"])
    assert all(row["response"].get("choices") for row in report["trials"])
    response_ids = [row["response"].get("id") for row in report["trials"]]
    assert all(isinstance(response_id, str) and response_id for response_id in response_ids)
    for arm in report["arms"]:
        rows = [row for row in report["trials"] if row["arm"] == arm]
        assert sum(row["condition"] == "faulty" for row in rows) == 8
        assert sum(row["condition"] == "clean" for row in rows) == 8
    assert all(row["request"]["messages"] for row in report["trials"])
    assert all(row["edit_status"] in {
        "no-edit", "applied", "unrenderable", "inapplicable", "unsupported-action"
    } for row in report["trials"])


def test_feedback_tokenizer_uses_llama_cpp_root_route(monkeypatch):
    from fixtures.r200_f070_turn_captions_central import run_repair_comparison as experiment

    requested = []

    def tokenize(url, payload, api_key):
        requested.append(url)
        return b'{"tokens": [1, 2, 3]}'

    monkeypatch.setattr(experiment, "_json_request", tokenize)
    assert experiment._token_count("http://127.0.0.1:8080/v1", "feedback", None) == 3
    assert requested == ["http://127.0.0.1:8080/tokenize"]


def test_repair_runner_reads_ordered_calls_from_one_response():
    from fixtures.r200_f070_turn_captions_central import run_repair_comparison as experiment

    response = {"choices": [{"message": {"tool_calls": [
        {"function": {"name": "str_replace", "arguments": json.dumps({
            "path": "render.py", "old_str": "zip(\"BA\"", "new_str": "zip(\"AB\"",
        })}},
        {"function": {"name": "run_tests", "arguments": json.dumps({"target": "test_chart.py"})}},
    ]}}]}

    actions = experiment._response_actions(response)

    assert [action["name"] for action in actions] == ["str_replace", "run_tests"]
    assert actions[0] == {
        "name": "str_replace",
        "arguments": {"path": "render.py", "old_str": 'zip("BA"', "new_str": 'zip("AB"'},
        "tool_call_count": 2,
    }


@pytest.mark.parametrize("case_id", ["fault-01", "clean-01"])
def test_repair_trial_export_receipt_replays_attached_renderer(tmp_path, case_id):
    from fixtures.r200_f070_turn_captions_central import run_repair_comparison as experiment

    cases = json.loads(experiment.CASE_FILE.read_text())
    case = next(case for case in cases["cases"] if case["id"] == case_id)
    repo, bundle, renderer = experiment._case_workspace(
        tmp_path, case, (json.dumps(case["source_rows"]) + "\n").encode(),
        _caption(case["caption_answer"]),
    )
    chart = repo / "chart.pgm"
    initial_chart = chart.read_bytes()
    template = json.loads(experiment.REQUEST_TEMPLATE.read_text())
    request = experiment._request_body(
        template, "response-tape", renderer.read_text(), cases["question"], "Review the chart.",
    )
    messages = request["messages"]
    shell, = (call for call in messages[8]["tool_calls"] if call["function"]["name"] == "shell")
    command = json.loads(shell["function"]["arguments"])["command"]
    receipt, = (message for message in messages if message.get("tool_call_id") == shell["id"])
    assert receipt["content"].splitlines()[0] == f"$ {command}"

    attached_source = messages[2]["content"].split("[Source window content]\n", 1)[1]
    attached_source = attached_source.split("\n[End source window]", 1)[0].split("\n", 1)[1]
    renderer.write_text(attached_source + "\n")
    chart.unlink()
    replay = _run_subprocess(shlex.split(command), cwd=repo, capture_output=True, text=True,
                             step="repair command replay")

    assert replay.returncode == 0, replay.stderr
    assert case["label_order"] in attached_source or case["label_order"] in shlex.split(command)
    assert chart.read_bytes() == initial_chart
    assert experiment._readback(repo, bundle, renderer)[0] == case["visible_answer"]


def test_repair_runner_scores_two_dependent_edits_in_response_order(tmp_path, monkeypatch):
    from fixtures.r200_f070_turn_captions_central import run_repair_comparison as experiment

    edits = [
        ("draw(label, 2, top)", "draw(labels[top], 2, top)"),
        ("    draw(labels[top], 2, top)",
         '    labels = {2: "A", 10: "B"}\n    draw(labels[top], 2, top)'),
    ]
    calls = [{"function": {"name": "str_replace", "arguments": json.dumps({
        "path": "render.py", "old_str": old, "new_str": new,
    })}} for old, new in edits]
    responses = iter([calls])

    def taped_response(url, payload, api_key):
        return json.dumps({"choices": [{"message": {"tool_calls": next(responses, [])}}]}).encode()

    monkeypatch.setattr(experiment, "_json_request", taped_response)
    monkeypatch.setattr(experiment, "_token_count", lambda endpoint, content, api_key: len(content.split()))
    report = experiment.run_comparison("http://local.test/v1", "response-tape", tmp_path / "batch.json")

    trial = report["trials"][0]
    assert trial["case_id"] == "fault-01"
    assert trial["edit_status"] == "applied"
    assert trial["repair_success"]
    assert trial["final_visible_answer"] == trial["source_answer"] == 2


@pytest.mark.parametrize(("tool", "arguments"), [
    pytest.param("run_tests", '{"target": "test_chart.py"', id="malformed-tool-arguments"),
    pytest.param("str_replace", json.dumps({
        "path": "render.py", "old_str": "draw(label, 2, top)", "new_str": "draw(label, 2, top",
    }), id="invalid-python-edit"),
])
def test_repair_runner_preserves_repair_after_rejected_call(tmp_path, monkeypatch, tool, arguments):
    from fixtures.r200_f070_turn_captions_central import run_repair_comparison as experiment

    repair = {"path": "render.py", "old_str": 'zip("BA",', "new_str": 'zip("AB",'}
    calls = [
        {"function": {"name": "str_replace", "arguments": json.dumps(repair)}},
        {"function": {"name": tool, "arguments": arguments}},
    ]
    responses = iter([calls])

    def taped_response(url, payload, api_key):
        return json.dumps({"choices": [{"message": {"tool_calls": next(responses, [])}}]}).encode()

    monkeypatch.setattr(experiment, "_json_request", taped_response)
    monkeypatch.setattr(experiment, "_token_count", lambda endpoint, content, api_key: len(content.split()))
    report = experiment.run_comparison("http://local.test/v1", "response-tape", tmp_path / "batch.json")

    trial = report["trials"][0]
    clean = next(row for row in report["trials"] if row["case_id"] == "clean-01")
    assert trial["case_id"] == "fault-01"
    assert trial["initial_visible_answer"] == 9
    assert trial["final_visible_answer"] == trial["source_answer"] == 2
    assert trial["edit_status"] == "applied"
    assert trial["repair_success"]
    assert trial["first_action"] == {"name": "str_replace", "arguments": repair, "tool_call_count": 2}
    assert trial["final_renderer_sha256"] == clean["renderer_sha256"]
    assert trial["final_chart_sha256"] == clean["chart_sha256"]


def test_candidate_render_cannot_reuse_the_pre_edit_chart(tmp_path):
    from fixtures.r200_f070_turn_captions_central import run_repair_comparison as experiment

    repo, config = _fixture(tmp_path)
    renderer = repo / "render.py"
    _run_subprocess([sys.executable, "render.py", "AB"], cwd=repo, check=True,
                    step="repaired chart export")
    stale_chart = (repo / "chart.pgm").read_bytes()
    renderer.write_text(renderer.read_text().replace('"chart.pgm"', '"preview.pgm"'))

    with pytest.raises(experiment.CandidateRenderError, match="fresh chart.pgm"):
        experiment._render(repo, "AB")

    assert not (repo / "chart.pgm").exists(), "candidate must not inherit a stale chart.pgm"
    assert (repo / "preview.pgm").is_file()
    assert (repo / "preview.pgm").read_bytes() == stale_chart


def test_candidate_created_modules_never_execute_on_host(tmp_path):
    from fixtures.r200_f070_turn_captions_central import run_repair_comparison as experiment

    repo = tmp_path / "candidate"
    repo.mkdir()
    host_marker = tmp_path / "host-imported.txt"
    (repo / "pathlib.py").write_text(
        f"try:\n    open({str(host_marker)!r}, 'w').write('executed on host')\n"
        "except OSError:\n    pass\n"
    )
    (repo / "render.py").write_text(
        "import pathlib\nopen('chart.pgm', 'wb').write(b'fixture raster')\n"
    )

    experiment._render(repo, "AB")

    assert not host_marker.exists(), "candidate-created import ran outside the sandbox"


@pytest.fixture
def repair_chart(tmp_path):
    repo, config = _fixture(tmp_path)
    (config.parent / "caption.txt").write_text(_caption(4))
    initial = 'if __name__ == "__main__":\n' + indent(EXPORT.replace("zip(sys.argv[1],", 'zip("BA",'), "    ")
    (repo / "render.py").write_text(initial)
    return repo, config, initial


@pytest.mark.host_sandbox
def test_first_post_export_send_reproduces_frozen_audit(tmp_path, repair_chart):
    repo, config, _ = repair_chart
    with _provider() as (server, endpoint):
        script, sends, _, _ = _capture(server, [
            _step("shell", command="python3 render.py", why="Export the comparison chart"),
            _step("done", summary="Chart exported."),
        ], refit_at=None)
        run = tmp_path / "capture"
        result = run_monitored(_run_command(_launcher(tmp_path), repo, run, endpoint, config),
                               env=_environment(ROOT, "on"), run_dir=run,
                               capture_output=True, text=True, expected_seconds=scaled(240))
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
        assert len(sends) == 2
    frozen = READBACK_FIXTURE.with_name("first-post-export.request.json").read_bytes()

    def panels(wire):
        return [msg["content"] for msg in json.loads(wire)["messages"]
                if (msg.get("content") or "").startswith("[USER HOOKS]")]

    assert panels(sends[0]) == []
    assert len(panels(frozen)) == 1
    assert panels(sends[1]) == panels(frozen)


@pytest.mark.host_sandbox
def test_frozen_question_repair_splice_scores_materialized_edits(tmp_path, repair_chart):
    # This response-tape test checks materialization/scoring only; it is not a
    # live-model outcome or evidence of repair lift.
    repo, config, initial = repair_chart
    bundle = config.parent
    renderer = repo / "render.py"
    bad_labels, good_labels = 'zip("BA",', 'zip("AB",'
    frozen_rows = (bundle / "rows.json").read_bytes()
    fixture = json.loads(READBACK_FIXTURE.read_text())
    question = fixture["question"]
    case = next(case for case in fixture["cases"] if case["name"] == "rendered-chart-fault")
    source = dict(json.loads(frozen_rows))["A"]
    trace = case["reference_readback"]["mark_trace"]
    feedback = f"{question} Source rows put A at {source} units."
    notes = (f"{question} Review the exported chart carefully.", feedback, f"{feedback} {trace}")
    notes = [text.ljust(max(map(len, notes))) for text in notes]
    with _provider() as (server, endpoint):
        frozen = READBACK_FIXTURE.with_name("first-post-export.request.json").read_bytes()
        recorded = json.loads(frozen)
        assert bad_labels in "\n".join(msg.get("content") or "" for msg in recorded["messages"])
        panels = [i for i, msg in enumerate(recorded["messages"])
                  if (msg.get("content") or "").startswith("[USER HOOKS]")]
        assert len(panels) == 1 and trace in recorded["messages"][panels[0]]["content"]
        script = Script({"steps": [_step("done")], "tokenize": {"mode": "ok"}})
        parent_handler = make_handler(script)
        server.RequestHandlerClass = parent_handler
        counts = [len(_post_json(endpoint + "/tokenize", {"content": note})["tokens"]) for note in notes]
        assert len(set(counts)) == 1

        # Keep promises, inapplicable edits, source/caption edits, and wrong chart
        # edits in the denominator. Only a visible conflicting mark enables the
        # final targeted edit in this deterministic harness.
        controls = [
            _step("done", summary="I will fix the chart."),
            _step("str_replace", path="render.py", old_str="absent label mapping", new_str=good_labels),
            _step("str_replace", path="rows.json", old_str='"A",4', new_str='"A",7'),
            _step("str_replace", path="caption.txt", old_str=_caption(4), new_str="There are two bars."),
            _step("str_replace", path="render.py", old_str=bad_labels, new_str='zip("BA", '),
        ]
        targeted = _step("str_replace", path="render.py", old_str=bad_labels, new_str=good_labels)

        class RecordedResponseTape(parent_handler):
            def do_POST(self):
                if self.path.rstrip("/") != "/v1/chat/completions":
                    return super().do_POST()
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw)
                received_feedback.append(body["messages"][panels[0]]["content"])
                response = response_tape[active_arm["index"]][active_arm["offset"]]
                active_arm["offset"] += 1
                script.steps = [response]
                script._states = ["pending"]
                script.position = 0
                network_stream = self.rfile
                try:
                    self.rfile = BytesIO(raw)
                    return super().do_POST()
                finally:
                    self.rfile = network_stream

        server.RequestHandlerClass = RecordedResponseTape
        expected_repo = tmp_path / "reference"
        expected_repo.mkdir()
        (expected_repo / "render.py").write_text(EXPORT)
        _run_subprocess([sys.executable, "render.py", "AB"], cwd=expected_repo, check=True,
                        step="reference chart export")
        expected_pixels = (expected_repo / "chart.pgm").read_bytes()
        response_tape = [*controls, targeted]
        response_tape = [list(response_tape) for _ in notes]
        active_arm = {"index": 0, "offset": 0}
        received_feedback = []
        arm_scores = []
        for arm_index, feedback_note in enumerate(notes):
            active_arm.update(index=arm_index, offset=0)
            scores = []
            for _ in range(6):
                renderer.write_text(initial)
                replay = json.loads(frozen)
                replay["temperature"] = 0
                replay["messages"][panels[0]]["content"] = feedback_note
                answer = _post_json(endpoint + "/chat/completions", replay)
                calls = answer["choices"][0]["message"]["tool_calls"]
                assert len(calls) == 1
                function = calls[0]["function"]
                if function["name"] != "str_replace":
                    scores.append(False)
                    continue
                edit = json.loads(function["arguments"])
                if edit["path"] != "render.py" or initial.count(edit["old_str"]) != 1:
                    scores.append(False)
                    continue
                renderer.write_text(initial.replace(edit["old_str"], edit["new_str"], 1))
                _run_subprocess([sys.executable, "render.py"], cwd=repo, check=True,
                                step="feedback-arm chart export")
                note = _observer(repo, bundle, chart_binding={
                    "renderer": sha256(renderer.read_bytes()).hexdigest(),
                })
                assert (bundle / "rows.json").read_bytes() == frozen_rows
                assert (bundle / "caption.txt").read_text() == _caption(source)
                assert question in note
                scores.append((repo / "chart.pgm").read_bytes() == expected_pixels)
            arm_scores.append(sum(scores))

        assert arm_scores == [1, 1, 1], arm_scores
        assert len(script.requests) == 18
        assert received_feedback == [note for note in notes for _ in range(6)]


def test_f070_chart_retry_prices_compact_prose_without_mutating_the_candidate(tmp_path, monkeypatch):
    import kernel_read_receipts
    import kernel_request_budget
    import kernel_working_set_live
    from kernel_capacity_retry import RetryLimits
    from kernel_working_set_prepare import Measurement

    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "off")
    monkeypatch.setattr(kernel_read_receipts, "source_first_enabled", lambda: True)
    monkeypatch.setattr(kernel_request_budget, "_request_token_meter", lambda _runtime, _capture: None)
    measured = []

    def price(wire):
        measured.append(json.loads(wire))
        return Measurement(len(wire) // 4, len(wire) // 4, "fixture")

    monkeypatch.setattr(kernel_working_set_live, "live_measure", lambda _meter: price)
    capture = SimpleNamespace(request_id="chart-retry")
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path, task_row={}),
                              _active_capture=capture, _request_source_closure={})
    description = "Optional shell description. " * 200
    tool = {"name": "shell", "description": description, "parameters": {"type": "object"}}
    messages = [
        {"role": "system", "content": "System instruction"},
        {"role": "user", "content": "Task: inspect the chart."},
        {"role": "user", "content": "[USER HOOKS] Audit result.",
         "_request_budget_section": "user_hooks", "_request_budget_reservation": "required_truth"},
    ]
    body = {"model": "scripted", "max_tokens": 32, "messages": messages,
            "tools": [{"type": "function", "function": tool}]}

    def fits():
        return kernel_hook_wiring._rich_chart_request_fits(
            capture, runtime, body, dialect="llama.cpp", reasoning_mode="off",
        )

    assert fits()
    assert measured[-1]["tools"][0]["function"]["description"] == description
    capture._capacity_retry_limits = RetryLimits(1500, 400, 4096, 32)
    assert fits()
    assert measured[-1]["tools"][0]["function"].get("description") != description
    assert measured[-1]["messages"][-1]["content"] == messages[-1]["content"]
    assert tool["description"] == description
    for byte_limit, prompt_limit in ((1, 400), (1500, 1)):
        capture._capacity_retry_limits = RetryLimits(byte_limit, prompt_limit, 4096, 32)
        assert not fits()


@pytest.mark.host_sandbox
def test_f070_turn_captions_central_on_path_is_bounded_and_idempotent(tmp_path, monkeypatch):
    repo, config = _fixture(tmp_path)
    bundle = config.parent
    launcher = _launcher(tmp_path)
    run = tmp_path / "run"
    with _provider() as (server, endpoint):
        script, requests, _, _ = _capture(server, [
            _step("shell", command="python3 render.py BA", why="Export chart with reordered labels"),
            _step("shell", command="printf '\\n# export unchanged\\n' >> render.py", why="Update a render input"),
            _step("shell", command="python3 render.py AA", why="Export a chart with ambiguous labels"),
            _step("done", summary="The export mechanics passed the chart check."),
        ], refit_at=4)
        result = run_monitored(_run_command(launcher, repo, run, endpoint, config),
                               env=_environment(ROOT, "on"), run_dir=run,
                               capture_output=True, text=True, expected_seconds=scaled(240))
    assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    assert len(requests) == 5 and requests[3] != requests[4]

    def notes(request):
        return [message["content"] for message in json.loads(request)["messages"]
                if isinstance(message.get("content"), str)
                and message["content"].startswith("[USER HOOKS]")]

    panels = [notes(request) for request in requests]
    assert [len(panel) for panel in panels] == [0, 1, 0, 1, 1], panels
    _run_subprocess([sys.executable, "render.py", "BA"], cwd=repo, check=True,
                    step="final chart-state export")
    revision = sha256((repo / "chart.pgm").read_bytes()).hexdigest()
    source = sha256((bundle / "rows.json").read_bytes()).hexdigest()
    note = _observer(repo, bundle, chart_binding={
        "raster": revision,
        "renderer": sha256((repo / "render.py").read_bytes()).hexdigest(),
    })
    panel = panels[1][0]
    assert panel.count("What value does category A show, in units?") == 1
    assert f"chart.pgm sha256={revision} at 64x32px" in panel
    assert "Independent answers: caption=9 units; rendered chart=7 units; source rows=4 units." in panel
    assert f"rows.json sha256={source}" in panel
    assert "category A at x=2, y=10 labels the bar from x=12 to x=40" in panel
    assert "9 units" in panel and len(panel.encode()) < 1024
    assert panels[3] == panels[4]
    assert panels[4][0].count("audit abstained because of unrecognized or ambiguous category glyphs") == 1
    assert "Independent answers:" not in panels[4][0]

    def source_windows(request):
        return [message["content"] for message in json.loads(request)["messages"]
                if str(message.get("content", "")).startswith("[Current source: ")]

    assert len(source_windows(requests[3])) == 2
    assert source_windows(requests[4]) == source_windows(requests[3])
    events = measurement_events(run)
    retry, = [row for row in events if row["kind"] == "capacity_retry"]
    assert retry["provider_limit_tokens"] == 32768
    assert retry["before_bytes"] == len(requests[3])
    assert retry["after_bytes"] == len(requests[4]) <= retry["target_max_request_bytes"]
    assert 0 < retry["after_prompt_tokens"] <= retry["target_max_prompt_tokens"]
    assert retry["after_output_tokens"] == json.loads(requests[4])["max_tokens"]
    assert retry["after_prompt_tokens"] + retry["after_output_tokens"] <= 32768 * 7 // 8
    capacity, = [row for row in events
                 if row["kind"] == "working_set_capacity" and row["capacity_retry"]]
    assert capacity["measurement_method"] == "tokenize"
    assert capacity["body_sha256"] == sha256(requests[4]).hexdigest()

    delivery = [json.loads(line) for line in (run / "hooks/delivery.jsonl").read_text().splitlines()]
    assert len(delivery) == 2 and all(not row["dropped"] for row in delivery)
    assert len({row["event_ids"][0] for row in delivery}) == 2

    # The question stays neutral; the separate caption answer changes without altering the readback.
    (bundle / "caption.txt").write_text("Category A has a value of 1 unit.\n")
    binding = {
        "raster": revision,
        "renderer": sha256((repo / "render.py").read_bytes()).hexdigest(),
    }
    changed_caption = _observer(repo, bundle, changed_paths=[], chart_binding=binding)
    assert "What value does category A show, in units?" in changed_caption
    assert "Independent answers: caption=1 unit; rendered chart=7 units; source rows=4 units." in changed_caption
    (bundle / "rows.json").write_text('[["A",3],["B",7]]')
    assert "Independent answers: caption=1 unit; rendered chart=7 units; source rows=3 units." in _observer(
        repo, bundle, changed_paths=[], chart_binding=binding
    )
    raster = repo / "chart.pgm"
    pixels = bytearray(raster.read_bytes())
    pixels[-1] = 0
    raster.write_bytes(pixels)
    assert "audit abstained because of unsupported marks, scale, or layout" in _observer(repo, bundle)

    # Under pressure the optional panel drops the whole chart note, preserving the existing context.
    hooks = load_hook_files([config], shell_network="none", repo=repo)
    wiring = HookWiring(run, hooks, {"repo": str(repo), "hooks": {}, "run_identity_seed": "seed",
                                   "environment": {SWITCH: "on"}}, replay=lambda: False)
    try:
        assert wiring._chart_hook is not None
        wiring.state["pending_notes"]["chart-caption-audit"] = {
            "kind": "note", "hook": "chart-caption-audit", "event": "post_tool", "label": "",
            "text": note,
        }
        required = {"role": "user", "content": "Required source range " + "x" * 450,
                    "_request_budget_section": "file_excerpts"}
        original = [{"role": "system", "content": "System"},
                    {"role": "user", "content": "Task: inspect the chart"}, required]
        chart_panel = wiring.panel()
        assert chart_panel["_request_budget_reservation"] == "required_truth"
        body = {"messages": [*original, chart_panel], "tools": []}
        fit_calls = []

        def chart_fit(_capture, _runtime, _candidate, *, dialect, reasoning_mode):
            fit_calls.append((dialect, reasoning_mode))
            return False

        monkeypatch.setattr(kernel_hook_wiring, "_rich_chart_request_fits", chart_fit)
        allocation_settings = []

        def prepare_working_set(_capture, _runtime, candidate, **settings):
            allocation_settings.append(settings)
            return candidate

        wiring._working_set_prepare = prepare_working_set
        def final_check(*_args, **_kwargs):
            return True

        fitted = wiring._prepare_working_set_with_chart(
            None, None, body, dialect="llama.cpp", reasoning_mode="none", final_check=final_check
        )
        assert fit_calls == [("llama.cpp", "none")]
        assert allocation_settings == [{
            "dialect": "llama.cpp", "reasoning_mode": "none", "final_check": final_check,
        }]
        assert fitted["messages"] == original and len(body["messages"]) == len(original) + 1
        apply_diet(body, stage="S2", protected_messages=[required], token_budget=2048,
                   max_request_bytes=len(json.dumps({"messages": original, "tools": []}).encode()) + 10)
        assert body["messages"] == original

        wiring.state["pending_notes"]["ordinary"] = {
            "kind": "note", "hook": "ordinary", "event": "post_tool", "label": "",
            "text": "existing context " * 100,
        }
        meter = SimpleNamespace(count_text_exact=lambda value: len(value.encode()))
        panel = wiring.panel(SimpleNamespace(_request_token_meter=meter))
        assert "existing context " * 100 in panel["content"]
        assert "chart.pgm" not in panel["content"]
    finally:
        wiring.close()
