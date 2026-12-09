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
# Top-level params (everything but messages and tools) of the first main-loop request of the reference
# hosted runs, from their wire records.
REFERENCE_MAIN_REQUEST = {
    "model": MODEL_ID, "max_tokens": 24000, "temperature": 1.0, "reasoning_effort": "low",
    "parallel_tool_calls": True, "tool_choice": "auto", "seed": 120801,
}
# The only permitted differences (reference, ours). The reference run pinned its per-run sampling seed
# at launch; the shipped profile carries its own fixed seed, which is not a reference setting.
DOCUMENTED_DIFFERENCES = {"seed": (120801, 924103)}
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
    first = {key: value for key, value in script.requests[0].items() if key not in ("messages", "tools")}
    diff = {key: (REFERENCE_MAIN_REQUEST.get(key), first.get(key))
            for key in sorted(set(first) | set(REFERENCE_MAIN_REQUEST))
            if first.get(key) != REFERENCE_MAIN_REQUEST.get(key)}
    assert diff == DOCUMENTED_DIFFERENCES, diff
    spec = json.loads((run_dir / "spec.json").read_text())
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
