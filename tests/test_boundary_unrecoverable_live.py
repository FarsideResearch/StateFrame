"""A submitted HERO request with a late boundary failure must fail open once."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from stateframe.scripted_endpoint import Script, make_handler
from test_final_cache_layout_host import ROOT, RUN_TIMEOUT_SECONDS, _parity_launchers, _scripted_environment


FIXTURE = (Path(__file__).parent / "fixtures" / "hero_fail_open" /
           "fx-pk4-8163-perms-sd")
TASK_HANDLE = re.compile(r"@stateframe-task-[0-9a-f]{64}")

# Fault hooks import the engine before the normal worker binds its package.
_WORKER_IMPORT_PATHS = (
    "package = Path(child).resolve().parent\n"
    "engine = package / 'engine'\n"
    "sys.path[:0] = [str(engine / 'probes'), str(engine), str(package), str(package.parent)]\n"
)


def test_fault_worker_pins_the_checkout_before_importing_engine(tmp_path):
    package = tmp_path / "checkout" / "src" / "stateframe"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("origin = 'checkout'\n")
    other = tmp_path / "installed"
    other.mkdir()
    (other / "stateframe.py").write_text("origin = 'installed'\n")
    probe = (
        "import sys\nfrom pathlib import Path\n"
        "child, other = sys.argv[1:]\nsys.path.insert(0, other)\n"
        + _WORKER_IMPORT_PATHS
        + "import stateframe\nassert stateframe.origin == 'checkout'\n"
    )
    subprocess.run([sys.executable, "-I", "-c", probe, str(package / "_child.py"), str(other)],
                   check=True)


def _is_obligation_extraction(request: dict) -> bool:
    """The host-owned spec-obligation side call, in either transport shape.

    Tool-calling dialects send a forced spec_obligations_answer tool; strict-schema dialects
    rewrite the same call to a json_schema response_format requiring "obligations".
    """
    choice = request.get("tool_choice")
    function = choice.get("function") if isinstance(choice, dict) else None
    if isinstance(function, dict) and function.get("name") == "spec_obligations_answer":
        return True
    response_format = request.get("response_format")
    schema = (response_format.get("json_schema") or {}).get("schema") if isinstance(
        response_format, dict) and isinstance(response_format.get("json_schema"), dict) else None
    return isinstance(schema, dict) and schema.get("required") == ["obligations"]


def test_obligation_extraction_requests_are_recognised_by_their_forced_tool():
    forced = {"tool_choice": {"type": "function", "function": {"name": "spec_obligations_answer"}}}
    assert _is_obligation_extraction(forced)
    assert not _is_obligation_extraction({"tool_choice": "auto", "tools": [{}]})
    assert not _is_obligation_extraction({"tool_choice": {"type": "function", "function": {"name": "read"}}})
    strict = {"response_format": {"type": "json_schema", "json_schema": {
        "name": "x", "strict": True, "schema": {"type": "object", "required": ["obligations"]}}}}
    assert _is_obligation_extraction(strict)
    assert not _is_obligation_extraction({"response_format": {"type": "json_object"}})
    assert not _is_obligation_extraction({})


class _CaseScript(Script):
    def next_call(self, offered: list[str]) -> dict:
        if (self.position == 2 and len(self.steps) > 2
                and self.steps[2].get("tool") == "read"):
            request = self.requests[-1]
            text = "\n".join(str(row.get("content") or "")
                             for row in request.get("messages", ()))
            handles = TASK_HANDLE.findall(text)
            assert handles, "the task page handle was absent from the read request"
            self.steps[2]["arguments"] = {"path": handles[0]}
        return super().next_call(offered)


def _run_case(
        tmp_path: Path, *, initial_output_tokens: int = 4000,
        fault_steps: tuple[int, ...] = (3,),
        expected_output_tokens: int | None = None, prompt_budget: int | None = 26000,
        max_turns: int = 5, assert_consumed: bool = True,
        task_text: str | None = None, script_steps: tuple[dict, ...] | None = None,
        wall_seconds: float | None = 240, expire_wall_at_fault: bool = False,
        check_requested_docstring: bool = False,
) -> tuple[Path, list[dict], Path]:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE / "repo", repo)
    # Keep fixture test sources out of pytest's checkout-wide discovery while
    # restoring their project filenames in the isolated candidate repository.
    for source in (repo / "tests").rglob("test_*.py.txt"):
        source.rename(source.with_suffix(""))
    check_args = []
    if check_requested_docstring:
        # These transport cases request just a module docstring. The broader fixture's
        # permission scenarios would correctly trigger a separate completion challenge.
        check = "tests/test_requested_docstring.py"
        (repo / check).write_text(
            "import ast\nfrom pathlib import Path\n\n"
            "def test_requested_docstring():\n"
            "    target = Path(__file__).resolve().parents[1] / 'vaultdocs' / 'permissions.py'\n"
            "    assert target.is_file()\n"
            "    module = ast.parse(target.read_text())\n"
            "    assert len(module.body) == 1\n"
            "    assert ast.get_docstring(module) == 'Policy-based permissions for Vaultdocs.'\n"
        )
        check_args = ["--check", check]
    run = tmp_path / "run"
    task_result_path = run / "task-page-tool-result.json"
    steps = script_steps or (
        {"tool": "read", "arguments": {"path": "vaultdocs/errors.py"}},
        {"tool": "file_create", "arguments": {
            "path": "vaultdocs/permissions.py",
            "content": '"""Policy-based permissions for Vaultdocs."""\n',
        }},
        {"tool": "read", "arguments": {}},
        {"tool": "read", "arguments": {"path": "README.md"}},
    )
    document = {
        "model": "scripted",
        "tokenize": {"mode": "ok"},
        "steps": list(steps),
    }
    script = _CaseScript(document)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(script))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    launcher, wrapper = _parity_launchers(tmp_path)
    wrapper.write_text(
        "import json, os, runpy, sys\n"
        "from pathlib import Path\n"
        "child, run = sys.argv[1:]\n"
        + _WORKER_IMPORT_PATHS
        + "import kernel_request_kind\n"
        "_guard = kernel_request_kind.guard_physical_send\n"
        "_faulted_steps = set()\n"
        f"_fault_steps_to_inject = {set(fault_steps)!r}\n"
        "def _late_gate_fault(capture, runtime, body, wire, **kwargs):\n"
        "    if (capture.step in _fault_steps_to_inject and capture.step not in _faulted_steps\n"
        "            and getattr(capture, '_transport_submission_started', False)):\n"
        "        _faulted_steps.add(capture.step)\n"
        "        capture._qualified_request_gate_passed = False\n"
        "    return _guard(capture, runtime, body, wire, **kwargs)\n"
        "kernel_request_kind.guard_physical_send = _late_gate_fault\n"
        f"if {expire_wall_at_fault!r}:\n"
        "    from kernel_read_fixes import ContinuationLimits\n"
        "    _charge_response = ContinuationLimits.charge_response\n"
        "    def _expire_recovery_wall(limits, **kwargs):\n"
        "        if _faulted_steps:\n"
        "            assert limits.sandbox_deadline_monotonic is not None\n"
        "            limits.sandbox_deadline_monotonic = 0.0\n"
        "        return _charge_response(limits, **kwargs)\n"
        "    ContinuationLimits.charge_response = _expire_recovery_wall\n"
        "import kernel_tool_reply\n"
        "_reply = kernel_tool_reply.tool_reply_for_call\n"
        "def _capture_task_reply(messages, call_id, text, **kwargs):\n"
        "    result = _reply(messages, call_id, text, **kwargs)\n"
        "    if isinstance(text, str) and '[Task page]' in text:\n"
        "        (Path(run) / 'task-page-tool-result.json').write_text(\n"
        "            json.dumps({'role': result.get('role'), 'content': result.get('content')}))\n"
        "    return result\n"
        "kernel_tool_reply.tool_reply_for_call = _capture_task_reply\n"
        "sys.argv = [child, run]\n"
        "runpy.run_path(child, run_name='__main__')\n"
    )
    environment = {
        **_scripted_environment(ROOT),
        "STATEFRAME_HOME": isolated_stateframe_home(),
        "STATEFRAME_CHECKPOINT": "off",
        "STATEFRAME_FRAMEFIT": "on",
        "STATEFRAME_WORKING_SET_ALLOCATOR": "on",
        "REACT_TOOLCALL": "1",
        "REACT_NATIVE_TOOL_BATCHES": "1",
        "REACT_INITIAL_OUTPUT_TOKENS": str(initial_output_tokens),
        "REACT_MAX_OUTPUT_TOKENS": str(initial_output_tokens),
    }
    if prompt_budget is not None:
        environment["STATEFRAME_PROMPT_BUDGET"] = str(prompt_budget)
    if expected_output_tokens is not None:
        environment["STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS"] = str(expected_output_tokens)
    task = task_text if task_text is not None else (FIXTURE / "task.md").read_text()
    timeout_args = (
        [] if wall_seconds is None else ["--timeout", str(max(1, round(scaled(wall_seconds))))]
    )
    try:
        try:
            completed = subprocess.run(
                [sys.executable, str(launcher), str(wrapper), "run", "--repo", str(repo),
                 "--task", task,
                 "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                 "--model", "scripted", "--run-dir", str(run), "--quiet",
                 "--test-python", sys.executable, "--no-run-env", "--shell", "read-only",
                 "--max-turns", str(max_turns), *timeout_args, *check_args],
                env=environment, capture_output=True, text=True, timeout=RUN_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as error:
            raise AssertionError(
                "StateFrame boundary subprocess did not reach completion before timeout"
            ) from error
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "scripted boundary provider did not shut down"
    if assert_consumed:
        try:
            script.assert_consumed()
        except AssertionError as error:
            result = (run / "engine-result.json").read_text() if (run / "engine-result.json").is_file() else ""
            raise AssertionError(
                f"{error}\nchild stdout/stderr:\n{completed.stdout}\n{completed.stderr}\n"
                f"engine result:\n{result}"
            ) from error
    assert (run / "engine-result.json").is_file()
    # The engine front-loads spec-obligation extraction: forced spec_obligations_answer calls
    # (retries included) that are sent before the first agent turn, hence before any wall or
    # boundary fault under test. They are not agent provider requests.
    return run, [request for request in script.requests
                 if not _is_obligation_extraction(request)], task_result_path


def _assert_request_budget(requests: list[dict], *, solver_turns: int) -> None:
    # The multi-clause issue also starts spec extraction and one advisory testmaker
    # request. Account for each physical send so a replay or a new side call fails.
    solver = spec = testmaker = 0
    for request in requests:
        names = {tool["function"]["name"] for tool in request.get("tools", ())}
        choice = request.get("tool_choice")
        schema = (request.get("response_format") or {}).get("json_schema", {})
        if "done" in names and choice == "auto":
            solver += 1
        elif names == {"spec_obligations_answer"} and choice == {
                "type": "function", "function": {"name": "spec_obligations_answer"}}:
            spec += 1
        elif not names and schema.get("name") == "obligations" and schema.get("strict") is True:
            testmaker += 1
        else:
            pytest.fail(f"unaccounted physical request with tools {sorted(names)} and choice {choice!r}")
    assert solver == solver_turns
    assert spec <= 4
    assert testmaker <= 1


@pytest.fixture(scope="module")
def reproduced(tmp_path_factory):
    # This case needs a funded recovery turn. The turn cap and the external
    # subprocess timeout still bound it when the suite is running concurrently.
    return _run_case(tmp_path_factory.mktemp("boundary-unrecoverable-live"), wall_seconds=None)


@pytest.mark.host_sandbox
def test_expired_wall_prevents_dispatch_of_the_fresh_boundary_request(tmp_path):
    run, requests, _ = _run_case(
        tmp_path, fault_steps=(1,), wall_seconds=RUN_TIMEOUT_SECONDS,
        expire_wall_at_fault=True, assert_consumed=False,
    )
    events = measurement_events(run)
    _assert_request_budget(requests, solver_turns=1)
    failure, = [row for row in events if row["kind"] == "boundary_failure"]
    assert (failure["error_detail"], failure["submitted"]) == ("primary_gate_binding_missing", True)
    assert [row["outcome"] for row in events if row["kind"] == "boundary_live_recovery"] == ["retry_scheduled"]
    exhausted, = [row for row in events if row["kind"] == "continuation_deadline_exhausted"]
    assert exhausted["reason"] == "sandbox_deadline"
    assert exhausted["responses_used"] < exhausted["response_budget"]
    withheld, = [row for row in events if row["kind"] == "provider_request_not_dispatched"
                 and row.get("reason_code") == "response_budget_unavailable"]
    assert not any(row["kind"] == "request_submitted" and row.get("request_id") == withheld["request_id"]
                   for row in events)


@pytest.mark.host_sandbox
def test_submitted_boundary_failure_reaches_the_next_provider_request(reproduced):
    run, requests, task_result_path = reproduced
    events = measurement_events(run)
    failures = [row for row in events if row.get("kind") == "boundary_failure"]
    recoveries = [row for row in events if row.get("kind") == "boundary_live_recovery"]

    _assert_request_budget(requests, solver_turns=4)
    assert len(failures) == 1
    failed_id = failures[0]["request_id"]
    submitted = [row for row in events
                 if row.get("kind") == "request_submitted" and row.get("request_id") == failed_id]
    assert len(submitted) == 1
    assert any(row.get("kind") == "FIRED_ON_WIRE" and row.get("request_id") == failed_id
               for row in events)
    assert not any(row.get("kind") == "response_received" and row.get("request_id") == failed_id
                   for row in events)
    assert any(row.get("kind") == "response_received"
               and row.get("request_id") != failed_id for row in events)
    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "continued"]
    continued = next(row for row in recoveries if row.get("outcome") == "continued")
    assert continued["resumed_request_id"] != failed_id
    assert any(row.get("kind") == "request_submitted"
               and row.get("request_id") == continued["resumed_request_id"] for row in events)
    assert task_result_path.is_file()
    task_reply = json.loads(task_result_path.read_text())
    assert task_reply["role"] == "tool"
    assert task_reply["content"].startswith("[Task page]")
    assert "Feature request: workspace permissions for Vaultdocs" in task_reply["content"]


@pytest.mark.host_sandbox
def test_boundary_failure_journal_names_the_reproduced_cause(reproduced):
    run, _requests, _task_result_path = reproduced
    failures = [row for row in measurement_events(run)
                if row.get("kind") == "boundary_failure"]

    assert len(failures) == 1
    assert failures[0]["error_class"] == "RequestKindError"
    assert failures[0]["error_detail"] == "primary_gate_binding_missing"
    assert failures[0]["phase"] == "post_submission_guard"
    assert failures[0]["boundary_stop_code"] != "boundary_unrecoverable"
    assert failures[0]["configuration_error"] is False
    assert failures[0]["submitted"] is True
    assert failures[0]["response_received"] is False
