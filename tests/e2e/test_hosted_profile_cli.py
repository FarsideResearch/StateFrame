"""The default hosted profile runs end to end against a loopback OpenAI-compatible mock.

The endpoint is overridden to the mock, so the provider key is passed through the shipped
``--api-key-env`` path with a sentinel value, and nothing may persist or print it.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from engine_run import run_monitored

from http.server import ThreadingHTTPServer
from threading import Thread

from stateframe.scripted_endpoint import Script, make_handler

ROOT = Path(__file__).resolve().parents[2]
SENTINEL = "sentinel-key-value-0123456789abcdef"
# Built from fragments so this file does not itself mention the id.
MODEL_ID = "deepseek-ai/" + "DeepSeek-V4-" + "Flash-0731"
# The R1 gate run (fl-r2s1-perms) recorded its effective settings; this fixture is its spec environment,
# its profile switches and the top-level params of its first main-loop request (wire 0003; 0001-0002 are side calls).
REFERENCE = json.loads((ROOT / "tests" / "fixtures" / "hosted_reference_run.json").read_text().replace("@MODEL@", MODEL_ID))
REFERENCE_MAIN_REQUEST = REFERENCE["first_main_request"]
# The only permitted request difference (reference, ours): the reference pinned its per-run sampling seed at launch.
DOCUMENTED_DIFFERENCES = {"seed": (120801, 924103)}
# Environment keys that legitimately differ from the reference run, with the reason.
AFTER_GATE = "0.12.8 switch changes after the 0.12.7 gate run"
HOSTED_ONLY_AFTER_GATE = "0.12.8 hosted-only setting after the 0.12.7 gate run (absent from r2hc3)"
ENVIRONMENT_DIFFERENCES = {
    "STATEFRAME_SCOPED_REQUIRED": AFTER_GATE,
    "STATEFRAME_PLATEAU_STOP": AFTER_GATE,
    "STATEFRAME_PLATEAU_STOP_WINDOW": AFTER_GATE,
    "STATEFRAME_GAPS_FAILURE_CARDS": AFTER_GATE,
    "STATEFRAME_GAPS_GUIDANCE_MODELS": AFTER_GATE,
    "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE": AFTER_GATE,
    "STATEFRAME_GAPS_NAVIGATION": AFTER_GATE,
    "STATEFRAME_GAPS_SURFACE_COVERAGE": AFTER_GATE,
    "STATEFRAME_REMOTE_SILENCE_CAP_S": HOSTED_ONLY_AFTER_GATE,
    "REACT_SEED": "the reference pinned its per-run seed; the shipped profile carries its own",
    "REACT_STEPS": "this test passes --max-turns 8; the reference passed 80",
    "DS_URL": "this test targets a loopback mock; the reference targeted the hosted endpoint",
    "STATEFRAME_ALLOW_REMOTE_ENDPOINT": "set only for a remote endpoint; the mock is loopback",
    "STATEFRAME_HOME": "per-run state directory",
    "STATEFRAME_PROBLEMS_FILE": "per-run path",
    "STATEFRAME_REPO_CACHE_DIR": "per-run path",
    "STATEFRAME_RUNNER_HOME_IDENTITY": "per-run home identity",
    "STATEFRAME_RUN_DIR": "carried by the reference launcher, not by the run command",
    "STATEFRAME_SKILL_SETTINGS_FILE": "per-run path",
    "STATEFRAME_TOOL_SETTINGS_FILE": "per-run path",
    "STATEFRAME_TEST_PYTHON": "interpreter path of the machine",
    "CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC": "launcher wall-clock allowance of the reference",
    "STATEFRAME_RUN_TIME_ALLOWANCE_S": "launcher wall-clock allowance of the reference",
    "STATEFRAME_RUN_WALL_SECONDS": "launcher wall-clock allowance of the reference",
}
pytestmark = pytest.mark.host_sandbox


def test_default_profile_run_reaches_the_engine_and_never_stores_the_key(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 7\n", encoding="utf-8")
    script = Script({
        "model": MODEL_ID, "strict_openai": True,
        "steps": [{"tool": "read", "arguments": {"path": "app.py"}},
                  {"tool": "done", "arguments": {"summary": "app.py sets VALUE to seven."}}],
    })

    class Handler(make_handler(script)):
        def do_GET(self):
            # A hosted provider advertises the model's context window; the 262144 setting is verified against it.
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": script.model, "context_length": 262144}]})
            else:
                super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    run_dir = tmp_path / "run"
    home = tmp_path / "home"
    home.mkdir()
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(("STATEFRAME_", "REACT_"))}
    environment.update({"PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
                        "HOME": str(home), "STATEFRAME_HOME": str(home / "stateframe"),
                        "DEEPINFRA_API_KEY": SENTINEL})
    try:
        process = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Read app.py and report VALUE without changing files.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", MODEL_ID,
             "--api-key-env", "DEEPINFRA_API_KEY", "--run-dir", str(run_dir), "--max-turns", "8", "--quiet"],
            cwd=ROOT, env=environment, capture_output=True, text=True, expected_seconds=240,
            run_dir=run_dir, check=False)
        output = process.stdout + process.stderr
        traceback_path = run_dir / "child-traceback.txt"
        if traceback_path.is_file():
            output += "\n" + traceback_path.read_text(encoding="utf-8")
        if ("could not start in the isolated startup probe" in output
                and "sandbox_apply: Operation not permitted" in output):
            pytest.skip("sandbox-exec blocks engine startup; rerun this test on the host")
    finally:
        server.shutdown()
        server.server_close()
    assert process.returncode == 0, output
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["exit_code"] == 0 and summary["provider_sends"] == 2
    # Profile switches reached the engine: the effort on the wire and the recorded spec.
    assert script.requests and not script.strict_openai_errors
    assert {request["reasoning_effort"] for request in script.requests} == {"low"}
    assert {request["max_tokens"] for request in script.requests} == {24000}
    # Param parity with the reference run: every top-level param but messages and tools.
    main = next(r for r in script.requests if "parallel_tool_calls" in r)
    first = {key: value for key, value in main.items() if key not in ("messages", "tools")}
    diff = {key: (REFERENCE_MAIN_REQUEST.get(key), first.get(key))
            for key in sorted(set(first) | set(REFERENCE_MAIN_REQUEST))
            if first.get(key) != REFERENCE_MAIN_REQUEST.get(key)}
    assert diff == DOCUMENTED_DIFFERENCES, diff
    spec = json.loads((run_dir / "spec.json").read_text())
    # Full settings parity: every environment variable the engine receives, against the reference run's record.
    reference_env, our_env = REFERENCE["environment"], spec["environment"]
    env_diff = {key: (reference_env.get(key), our_env.get(key))
                for key in sorted(set(reference_env) | set(our_env)) if reference_env.get(key) != our_env.get(key)}
    assert set(env_diff) == set(ENVIRONMENT_DIFFERENCES), json.dumps(env_diff, indent=1)
    # The 0.12.8 additions carry the local profile's values; the removed capability-gap switches are absent.
    local = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())["switches"]
    for name, reason in ENVIRONMENT_DIFFERENCES.items():
        if reason == AFTER_GATE:
            expected = (reference_env.get(name), local.get(name))
            assert env_diff[name] == expected, (name, env_diff[name], expected)
    hosted = json.loads((ROOT / "src/stateframe/profiles/hosted.json").read_text())["switches"]
    for name, reason in ENVIRONMENT_DIFFERENCES.items():
        if reason == HOSTED_ONLY_AFTER_GATE:
            expected = (reference_env.get(name), hosted[name])
            assert name not in local and env_diff[name] == expected, (name, env_diff[name], expected)
    assert spec["profile"] == "hosted"
    assert spec["api_key_env"] == "DEEPINFRA_API_KEY"
    assert spec["environment"]["REACT_REASONING_EFFORT"] == "low"
    assert spec["environment"]["REACT_SIDE_CALL_REASONING_EFFORT"] == "none"
    assert spec["environment"]["STATEFRAME_CONTEXT_TOKENS"] == "262144"
    # The key value is in no file of the run or state directory and in no output.
    needle = SENTINEL.encode()
    leaks = [str(path) for root in (run_dir, home) for path in root.rglob("*")
             if path.is_file() and needle in path.read_bytes()]
    assert leaks == [] and SENTINEL not in output
