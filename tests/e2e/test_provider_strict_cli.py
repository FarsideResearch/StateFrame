"""A strict OpenAI-shaped mock rejects unknown keys during a real CLI run."""

from __future__ import annotations

import json
import os
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from _journal import measurement_events
from _timeouts import scaled
from engine_run import run_monitored
from test_spec_obligations_applicability_cli import (
    RETRY_TASK,
    _retry_project,
    _retry_script,
)

from stateframe.scripted_endpoint import Script, make_handler, serve

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.host_sandbox


def _assert_read_and_report(script: Script, run_dir: Path, repo: Path, output: str) -> dict:
    # The endpoint supplies fallback done replies if the engine sends anything after the script.
    assert len(script.requests) == 2, output
    script.assert_consumed()
    wire_dir = run_dir / "wire"
    request_paths = sorted(wire_dir.glob("*.request.json"))
    assert [path.read_bytes() for path in request_paths] == script.request_bytes
    response_paths = sorted(wire_dir.glob("*.response.json"))
    assert [path.name for path in response_paths] == ["0001.response.json", "0002.response.json"]
    expected_calls = (
        ("read", {"path": "app.py"}),
        ("done", {"summary": "app.py sets VALUE to seven."}),
    )
    calls = []
    for response_path, (tool, arguments) in zip(response_paths, expected_calls, strict=True):
        response = json.loads(response_path.read_bytes())
        assert response["model"] == script.model
        choice, = response["choices"]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["role"] == "assistant"
        call, = choice["message"]["tool_calls"]
        assert call["id"] and call["type"] == "function"
        assert call["function"]["name"] == tool
        assert json.loads(call["function"]["arguments"]) == arguments
        calls.append(call)

    first, second = script.requests
    assert all(request["model"] == script.model for request in script.requests)
    assert not any(message.get("tool_calls") or message["role"] == "tool"
                   for message in first["messages"])
    exchange = [message for message in second["messages"]
                if message.get("tool_calls") or message["role"] == "tool"]
    assert [message["role"] for message in exchange] == ["assistant", "tool"]
    assistant, result = exchange
    echoed_read, = assistant["tool_calls"]
    # The journal binds the provider's call ID to the native ID used in the next request.
    selected_read, = (
        event["tool_call"] for event in measurement_events(run_dir)
        if event["kind"] == "native_batch_action_selected"
        and event["tool_call"]["function"]["name"] == "read"
    )
    read_call, done_call = calls
    assert selected_read["provider_call_id"] == read_call["id"]
    assert selected_read["function"] == read_call["function"]
    assert echoed_read["id"] == result["tool_call_id"] == selected_read["id"]
    assert echoed_read["type"] == "function" and echoed_read["function"]["name"] == "read"
    assert json.loads(echoed_read["function"]["arguments"]) == {"path": "app.py"}
    assert "VALUE = 7" in result["content"].splitlines()
    assert len({read_call["id"], done_call["id"], echoed_read["id"]}) == 3

    summary = json.loads((run_dir / "summary.json").read_bytes())
    assert summary["exit_code"] == 0 and summary["succeeded"] is True
    assert summary["engine_result"] == "SUBMITTED" and summary["runtime_outcome"] == "completed"
    assert summary["provider_sends"] == 2
    submission = summary["engine_terminal"]["submission"]
    assert submission["stored"] is True and submission["source"] == "model"
    assert submission["label"] == "no_change"
    assert summary["artifact"] == "saved"
    assert submission["artifact_digest"] == summary["candidate_artifact_digest"]
    assert summary["files_changed"] == []
    assert (run_dir / "final.diff").read_bytes() == b""
    assert (repo / "app.py").read_bytes() == b"VALUE = 7\n"
    return summary


def test_slotless_model_listing_effort_and_usage_compose(tmp_path):
    repo = tmp_path / "repo"
    _retry_project(repo, pytest_checks=True)
    config = tmp_path / "remote.toml"
    config.write_text("[context]\ncontext_tokens = 131072\n")
    steps = _retry_script(spec=True, read_first=("retry.py", "tests/test_retry.py")).steps
    side_steps = {step["tool"]: step for step in steps[:2]}

    class ProviderScript(Script):
        def next_forced_call(self, offered, tool_name):
            # Witness checks can ask after the solver has edited the product.
            if tool_name in side_steps and tool_name in offered:
                return side_steps[tool_name]
            return super().next_forced_call(offered, tool_name)

    script = ProviderScript({
        "model": "strict-mock",
        "strict_openai": True,
        "steps": steps[2:],
    })

    class ProviderHandler(make_handler(script)):
        def do_GET(self):
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [
                    {"id": script.model, "context_length": 1_048_576},
                ]})
            else:
                super().do_GET()

        def _send(self, status, payload):
            usage = payload.get("usage")
            if usage is not None:
                usage.update(
                    estimated_cost=0.002,
                    prompt_tokens_details={"cached_tokens": usage["prompt_tokens"] // 2},
                    completion_tokens_details={"reasoning_tokens": 4},
                )
            super()._send(status, payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), ProviderHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    run_dir = tmp_path / "run"
    home = tmp_path / "home"
    home.mkdir()
    try:
        process = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", RETRY_TASK, "--config", str(config),
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", script.model,
             "--test-python", sys.executable, "--run-dir", str(run_dir), "--max-turns", "12",
             "--run-timeout-seconds", "300", "--no-run-environment", "--quiet"],
            cwd=ROOT, run_dir=run_dir, expected_seconds=scaled(300),
            env={
                "HOME": str(home), "STATEFRAME_HOME": str(home / "stateframe"),
                "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath)),
                "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
                "REACT_REASONING_EFFORT": "low", "REACT_SIDE_CALL_REASONING_EFFORT": "none",
            },
        )
    finally:
        server.shutdown()
        thread.join(timeout=scaled(2))
        server.server_close()

    output = process.stdout + process.stderr
    assert process.returncode == 0, output
    assert "context_setting_slot_mismatch" not in (run_dir / "problems.jsonl").read_text()
    script.assert_consumed()
    assert not script.strict_openai_errors
    reasoning = {"main": [], "side": []}
    for body in script.requests:
        choice = body.get("tool_choice")
        forced = choice.get("function", {}).get("name") if isinstance(choice, dict) else None
        kind = "side" if forced in side_steps else "main"
        reasoning[kind].append(body["reasoning_effort"])
    assert set(reasoning["main"]) == {"low"}
    assert set(reasoning["side"]) == {"none"}
    events = measurement_events(run_dir)
    verification = [row for row in events if row["kind"] == "context_verified"]
    assert {(row["source"], row["value"]) for row in verification} == {("provider_models", 1_048_576)}
    assert any(row["kind"] == "provider_context_limit" and row["effective"] == 131_072 for row in events)
    assert any(row["kind"] == "token_calibration_updated" for row in events)
    summary = json.loads((run_dir / "summary.json").read_text())
    sends = len(script.requests)
    assert summary["cached_share"] == pytest.approx(0.5, abs=0.001)
    assert summary["cache_coverage"] == {"n_sends_with_both": sends, "n_sends": sends}
    assert summary["provider_cost_total"] == pytest.approx(0.002 * sends)
    assert summary["provider_cost_coverage"] == {"n_sends_with_cost": sends, "n_sends": sends}


@pytest.mark.parametrize("reasoning_effort", [None, "high"])
def test_shipped_profile_cli_completes_two_turns_on_strict_openai_mock(
        tmp_path, reasoning_effort):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 7\n", encoding="utf-8")
    script = Script({
        "model": "strict-mock",
        "strict_openai": True,
        "steps": [
            {"tool": "read", "arguments": {"path": "app.py"}},
            {"tool": "done", "arguments": {"summary": "app.py sets VALUE to seven."}},
        ],
    })
    server = serve(script)
    run_dir = tmp_path / "run"
    environment = {
        name: value for name, value in os.environ.items()
        if not name.startswith(("STATEFRAME_", "REACT_"))
    }
    environment.update({
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    if reasoning_effort is not None:
        environment["REACT_REASONING_EFFORT"] = reasoning_effort
    try:
        process = run_monitored(
            [
                sys.executable, "-m", "stateframe", "run",
                "--repo", str(repo),
                "--task", "Read app.py and report VALUE without changing files.",
                "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                "--model", "strict-mock",
                "--run-dir", str(run_dir),
                "--max-turns", "8",
                "--quiet",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            expected_seconds=240,
            run_dir=run_dir,
            check=False,
        )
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

    first_line = process.stdout.splitlines()[0] if process.stdout.splitlines() else ""
    assert process.returncode == 0, output
    assert first_line.startswith("capabilities:")
    assert "provider dialect: openai-strict" in first_line
    assert "openai-strict because /props was 404" in first_line
    reasoning_disposition = (
        "main reasoning_effort omitted; side-call reasoning_effort omitted (refused:" if reasoning_effort is None
        else f"main reasoning_effort={reasoning_effort}; side-call reasoning_effort={reasoning_effort}"
    )
    assert reasoning_disposition in first_line
    assert "provider dialects" in output and reasoning_disposition in output
    summary = _assert_read_and_report(script, run_dir, repo, output)
    for request in script.requests:
        if reasoning_effort is None:
            assert "reasoning_effort" not in request
        else:
            assert request["reasoning_effort"] == reasoning_effort
    assert not script.strict_openai_errors
    # The strict mock has neither /props proof nor /slots proof. Its automatic profile pin
    # degrades once, is journaled, and leaves OpenAI-compatible request bodies.
    degradation_line = "cache: prompt-cache pin dropped because provider did not prove llama.cpp /slots"
    assert process.stdout.count(degradation_line) == 1
    assert "prompt-cache slot: degraded: provider did not prove llama.cpp /slots" in process.stdout
    assert all("id_slot" not in request and "cache_prompt" not in request for request in script.requests)
    assert summary["prompt_cache_slot"]["degraded"] is True
    assert summary["prompt_cache_slot"]["reason"] == (
        "provider did not prove llama.cpp /slots; optional prompt-cache pin dropped"
    )
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    assert spec["environment"]["STATEFRAME_PROMPT_CACHE"] == "off"
    journal_events = measurement_events(run_dir)
    notices = [event for event in journal_events if event.get("kind") == "provider_feature_degraded"]
    assert len(notices) == 1
    assert notices[0]["feature"] == "prompt-cache pinned slot"
    assert notices[0]["reason"] == summary["prompt_cache_slot"]["reason"]


def test_slots_proof_honors_automatic_pin_when_props_is_missing(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 7\n", encoding="utf-8")
    script = Script({
        "model": "slots-mock",
        "slots": [65536],
        "steps": [
            {"tool": "read", "arguments": {"path": "app.py"}},
            {"tool": "done", "arguments": {"summary": "app.py sets VALUE to seven."}},
        ],
    })
    handler = make_handler(script)
    normal_get = handler.do_GET

    def missing_props(self):
        if self.path.rstrip("/") == "/props":
            self._send(404, {"error": {"message": "not found"}})
        else:
            normal_get(self)

    handler.do_GET = missing_props
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    run_dir = tmp_path / "run"
    environment = {
        name: value for name, value in os.environ.items()
        if not name.startswith(("STATEFRAME_", "REACT_"))
    }
    environment.update({
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    try:
        process = run_monitored(
            [
                sys.executable, "-m", "stateframe", "run",
                "--repo", str(repo),
                "--task", "Read app.py and report VALUE without changing files.",
                "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                "--model", "slots-mock",
                "--run-dir", str(run_dir),
                "--max-turns", "8",
                "--quiet",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            expected_seconds=240,
            run_dir=run_dir,
            check=False,
        )
        output = process.stdout + process.stderr
        traceback_path = run_dir / "child-traceback.txt"
        if traceback_path.is_file():
            output += "\n" + traceback_path.read_text(encoding="utf-8")
        if ("could not start in the isolated startup probe" in output
                and "sandbox_apply: Operation not permitted" in output):
            pytest.skip("sandbox-exec blocks engine startup; rerun this test on the host")
    finally:
        server.shutdown()
        thread.join(timeout=scaled(2))
        server.server_close()

    assert process.returncode == 0, output
    first_line = process.stdout.splitlines()[0] if process.stdout.splitlines() else ""
    assert "provider dialect: llama.cpp (proven by /slots)" in first_line
    assert "cache: pinned slot 0 (cache_prompt on)" in process.stdout
    assert "cache: prompt-cache pin dropped" not in process.stdout
    summary = _assert_read_and_report(script, run_dir, repo, output)
    assert summary["prompt_cache_slot"]["slot"] == 0
    assert summary["prompt_cache_slot"]["selection"] == "automatic_idle"
    assert "degraded" not in summary["prompt_cache_slot"]
    capability = next(iter(summary["provider_capabilities"].values()))
    assert capability["reason"] == "proven by /slots"
    assert capability["slots"] is True
    assert capability["slot_ids"] == [0]
    assert all(request["id_slot"] == 0 and request["cache_prompt"] is True
               for request in script.requests)
    assert not script.strict_openai_errors


def test_explicit_cli_slot_still_exits_two_without_slot_proof(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 7\n", encoding="utf-8")
    script = Script({"model": "strict-mock", "strict_openai": True, "steps": []})
    server = serve(script)
    run_dir = tmp_path / "run"
    environment = {
        name: value for name, value in os.environ.items()
        if not name.startswith(("STATEFRAME_", "REACT_"))
    }
    environment.update({
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    try:
        process = run_monitored(
            [
                sys.executable, "-m", "stateframe", "run",
                "--repo", str(repo),
                "--task", "Read app.py and report VALUE without changing files.",
                "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                "--model", "strict-mock",
                "--run-dir", str(run_dir),
                "--slot", "0",
                "--max-turns", "8",
                "--quiet",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            expected_seconds=240,
            run_dir=run_dir,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()

    output = process.stdout + process.stderr
    assert process.returncode == 2, output
    assert "provider_capability_missing" in output
    assert "prompt-cache pinned slot requires proven" in output
    assert script.requests == []


def test_operator_override_is_visible_when_props_is_unavailable(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 7\n", encoding="utf-8")
    script = Script({
        "model": "override-mock",
        "steps": [
            {"tool": "read", "arguments": {"path": "app.py"}},
            {"tool": "done", "arguments": {"summary": "app.py sets VALUE to seven."}},
        ],
    })
    handler = make_handler(script)
    normal_get = handler.do_GET

    def missing_props(self):
        if self.path.rstrip("/") == "/props":
            self._send(404, {"error": {"message": "not found"}})
        else:
            normal_get(self)

    handler.do_GET = missing_props
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    run_dir = tmp_path / "run"
    environment = {
        name: value for name, value in os.environ.items()
        if not name.startswith(("STATEFRAME_", "REACT_"))
    }
    environment.update({
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "STATEFRAME_PROVIDER": "llama.cpp",
    })
    try:
        process = run_monitored(
            [
                sys.executable, "-m", "stateframe", "run",
                "--repo", str(repo),
                "--task", "Read app.py and report VALUE without changing files.",
                "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                "--model", "override-mock",
                "--run-dir", str(run_dir),
                "--max-turns", "8",
                "--quiet",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            expected_seconds=240,
            run_dir=run_dir,
            check=False,
        )
        output = process.stdout + process.stderr
        traceback_path = run_dir / "child-traceback.txt"
        if traceback_path.is_file():
            output += "\n" + traceback_path.read_text(encoding="utf-8")
        if ("could not start in the isolated startup probe" in output
                and "sandbox_apply: Operation not permitted" in output):
            pytest.skip("sandbox-exec blocks engine startup; rerun this test on the host")
    finally:
        server.shutdown()
        thread.join(timeout=scaled(2))
        server.server_close()

    first_line = process.stdout.splitlines()[0] if process.stdout.splitlines() else ""
    assert process.returncode == 0, output
    assert "provider dialect: llama.cpp" in first_line
    assert "operator override, /props answered 404" in first_line
    assert "llama.cpp reasoning controls unchanged" in first_line
    assert "provider dialects" in output
    assert "operator override, /props answered 404" in output
    assert "llama.cpp reasoning controls unchanged" in output
    _assert_read_and_report(script, run_dir, repo, output)
    assert "reasoning_budget_tokens" in script.requests[0]
