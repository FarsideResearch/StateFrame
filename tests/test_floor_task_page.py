from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def _ticket_floor_case(carrier: str):
    from kernel_completion_owner import _registry_schemas
    from kernel_working_set_snapshot import PreparationSnapshot

    task = "Task: inspect sample.py and preserve the public API."
    ticket = "Review the implementation and retain every required behavior.\n" + "x" * 30_000
    original = task + "\n\n" + ticket
    state = {
        "objective": {"public_requirements": task},
        "framefit5": {
            "mode": "FRAME_ONLY",
            "task": {"sha256": hashlib.sha256(task.encode()).hexdigest()},
            "open_work": {"ticket_clauses": []},
        },
    }
    if carrier == "state":
        state["objective"]["public_requirements"] = ticket
        state["framefit5"]["open_work"]["ticket_clauses"] = [{"text": ticket}]
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": task},
        {"role": "user", "content": "[StateFrame]\n" + json.dumps({"state": state})},
    ]
    if carrier == "message":
        messages.append({"role": "user", "content": "[AUTHORIZED TICKET]\n" + ticket})
    schema = dict(_registry_schemas())["read"]
    body = {
        "model": "attack",
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "read", "parameters": schema}}],
    }
    cap = 8_192
    snapshot = PreparationSnapshot(
        json.dumps(body).encode(), (), "separate-ticket", 1, int(cap * 2.46),
        prompt_limit=cap, recovery_schema=json.dumps(schema).encode(),
    )
    capture = SimpleNamespace(
        _framefit5_task_message=messages[1],
        ticket_identity={"text": ticket},
    )
    return task, ticket, original, snapshot, capture


def _character_measurement(wire: bytes):
    from kernel_working_set_prepare import Measurement

    messages = json.loads(wire)["messages"]
    count = sum(len(str(row.get("content") or "")) for row in messages)
    return Measurement(count, 0, "tokenize", "character-tokenizer")


@pytest.mark.parametrize("carrier", ["message", "state"])
def test_guaranteed_floor_pages_complete_authorized_ticket_once(carrier):
    from kernel_completion_owner import validate_json_schema
    from kernel_guaranteed_floor import (
        _task_path,
        original_task_text,
        prepare_floor,
        read_task_page,
        verified_task_page_path,
    )
    from kernel_stateframe_framefit5 import _state_payload
    from kernel_source_delivery import deliver_source
    from kernel_working_set_prepare import PreparedCandidate

    task, ticket, original, snapshot, capture = _ticket_floor_case(carrier)
    assert original_task_text(capture) == original
    result = prepare_floor(
        snapshot,
        measure=_character_measurement,
        exact_bytes=8_192 * 16,
        original_task=original,
        qualifies=lambda _: True,
    )

    assert isinstance(result, PreparedCandidate), result
    assert result.total_bytes <= snapshot.byte_cap
    assert ticket.encode() not in result.wire
    body = json.loads(result.wire)
    task_message = body["messages"][1]["content"]
    path = _task_path(original)
    assert task_message.startswith(original[: len(task)])
    assert f'read(path="{path}")' in task_message
    assert not validate_json_schema(
        body["tools"][0]["function"]["parameters"], {"path": path},
    )
    state_message = next(row for row in body["messages"] if row["content"].startswith("[StateFrame]"))
    _, state = _state_payload(state_message)
    assert ticket not in json.dumps(state)
    assert state["framefit5"]["task"]["original_sha256"] == hashlib.sha256(
        original.encode(),
    ).hexdigest()
    if carrier == "message":
        assert all(ticket not in str(row.get("content") or "") for row in body["messages"])
    else:
        assert state["objective"]["public_requirements"] == "See the task and its continuation."
        clauses = state["framefit5"]["open_work"]["ticket_clauses"]
        assert clauses == [{"delivery": "task_continuation"}]

    record = SimpleNamespace(wire=result.wire, body=body)
    capture._guaranteed_floor_used = True
    capture.qualified_request = record
    assert verified_task_page_path(capture, body, result.wire, ticket) == path
    wide_arguments = {"path": path, "max_chars": 4_096}
    wide_page = read_task_page(capture, wide_arguments)
    wide_delivery = deliver_source(original.encode(), path, 0, args=wide_arguments)
    assert wide_page == wide_delivery.text.replace("[read page]", "[Task page]", 1)
    assert len(wide_delivery.content) > 1_024

    collected = []
    arguments = {"path": path, "max_chars": 1_024}
    for _ in range(300):
        page = read_task_page(capture, arguments)
        assert page is not None and page.startswith("[Task page]")
        delivered = deliver_source(original.encode(), path, 0, args=arguments)
        assert page == delivered.text.replace("[read page]", "[Task page]", 1)
        collected.append(delivered.content)
        cursor = delivered.metadata.get("next_cursor")
        if cursor is None:
            break
        arguments = {"path": path, "cursor": cursor, "max_chars": 1_024}
    else:
        pytest.fail("authorized task continuation did not terminate")
    assert "".join(collected) == original



@pytest.mark.parametrize("carrier", ["message", "state"])
def test_guaranteed_floor_retains_whole_authorized_task_when_it_fits(carrier):
    from dataclasses import replace

    from kernel_guaranteed_floor import prepare_floor
    from kernel_stateframe_framefit5 import _state_payload
    from kernel_working_set_prepare import PreparedCandidate

    _, _, original, snapshot, _ = _ticket_floor_case(carrier)
    snapshot = replace(snapshot, prompt_limit=64_000, byte_cap=200_000)
    result = prepare_floor(
        snapshot, measure=_character_measurement, exact_bytes=snapshot.byte_cap,
        original_task=original, qualifies=lambda _: True,
    )

    assert isinstance(result, PreparedCandidate)
    messages = json.loads(result.wire)["messages"]
    assert messages[1]["content"] == original
    assert sum(str(row.get("content") or "").count(original) for row in messages) == 1
    _, state = _state_payload(next(row for row in messages if row["content"].startswith("[StateFrame]")))
    assert state["framefit5"]["task"] == {"sha256": hashlib.sha256(original.encode()).hexdigest()}
    assert "[Task continuation]" not in result.wire.decode()


def test_paged_task_keeps_its_first_1024_characters_inline():
    from kernel_guaranteed_floor import _task_page_notice, _task_path, _with_task_page

    _, _, original, snapshot, _ = _ticket_floor_case("message")
    body = json.loads(snapshot.fixed_body)
    body["messages"] = body["messages"][:3]
    paged = json.loads(_with_task_page(snapshot, original).fixed_body)

    head = original[:1024] + _task_page_notice(_task_path(original))
    assert paged["messages"][1]["content"] == head


def test_ordinary_task_does_not_gain_a_page_or_change_its_text():
    from kernel_completion_owner import _registry_schemas
    from kernel_guaranteed_floor import _with_task_page
    from kernel_working_set_snapshot import PreparationSnapshot

    task = "Task: preserve the current behavior while fixing app.py."
    schema = dict(_registry_schemas())["read"]
    body = {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": task},
            {"role": "user", "content": "[StateFrame]\n{}"},
        ],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": schema}}],
    }
    snapshot = PreparationSnapshot(
        json.dumps(body).encode(), (), "ordinary-task", 1, 82_026,
        recovery_schema=json.dumps(schema).encode(),
    )

    assert _with_task_page(snapshot, task).fixed_body == snapshot.fixed_body


ROOT = Path(__file__).resolve().parents[1]
_TASK_PAGE = re.compile(r'read\(path="(@stateframe-task-[0-9a-f]{64})"\)')


def _large_public_task(size_bytes: int) -> str:
    prefix = (
        "Fix apply_discount in shop/pricing.py to return the discounted price. "
        "Keep two-decimal rounding and pass tests/test_pricing.py.\n\n"
    )
    clause = "保持所有现有调用方及其行为"
    clause_bytes = len(clause.encode("utf-8"))
    remaining = size_bytes - len(prefix.encode("utf-8"))
    repeated, remainder = divmod(remaining, clause_bytes)
    task = prefix + clause * repeated + "x" * remainder
    assert len(task.encode("utf-8")) == size_bytes
    return task


def _public_task_page_script(interrupt: bool, *, context_tokens: int = 65_536, read_prefix: bool = False):
    """Build a public repair sequence that reads the target, edits, checks, and finishes."""
    from stateframe.scripted_endpoint import Script, ScriptStepUnavailable

    class TaskPageScript(Script):
        def __init__(self) -> None:
            super().__init__({
                "model": "scripted",
                "slots": [context_tokens],
                "tokenize": {"mode": "ok"},
                "steps": [
                    {"tool": "read", "arguments": {"path": "shop/pricing.py"}},
                    {"tool": "str_replace", "arguments": {
                        "path": "shop/pricing.py",
                        "old_str": "    return round(price * percent / 100, 2)",
                        "new_str": "    return round(price * (100 - percent) / 100, 2)",
                    }},
                    {"tool": "run_tests", "arguments": {"target": "tests/test_pricing.py"}},
                    {"tool": "done", "arguments": {
                        "summary": "Returned the discounted price and preserved rounding.",
                    }},
                ],
            })
            self.interrupt = interrupt
            self.interrupted = False
            self.waiting = threading.Event()
            self.release = threading.Event()
            self.task_reads: list[dict[str, object]] = []

        def next_call(self, offered: list[str]) -> dict:
            if read_prefix and len(self.task_reads) < 2:
                contents = [str(row.get("content") or "") for row in self.requests[-1]["messages"]]
                task = next((content for content in contents if content.startswith("Task:")), "")
                route = _TASK_PAGE.search(task)
                if route is None or "read" not in offered:
                    raise ScriptStepUnavailable("no callable task continuation was offered")
                arguments: dict[str, object] = {"path": route[1], "max_chars": 1_024}
                if self.task_reads:
                    page = next((content for content in reversed(contents)
                                 if content.startswith("[Task page]")), "")
                    cursor = re.search(r"page with cursor=(\S+)", page)
                    if cursor is None:
                        raise ScriptStepUnavailable("the issued task page did not have a cursor")
                    arguments["cursor"] = cursor[1]
                self.task_reads.append(arguments)
                return {"tool": "read", "arguments": arguments}
            if self.interrupt and self.position == 2 and not self.interrupted:
                self.interrupted = True
                self.waiting.set()
                if not self.release.wait(120):
                    raise TimeoutError("interrupted task run was not released")
                raise ScriptStepUnavailable("request interrupted before a response")
            return super().next_call(offered)

    return TaskPageScript()


def _serve_public_task_script(script: object, *, count_tokens=None):
    from http.server import ThreadingHTTPServer

    from stateframe.scripted_endpoint import make_handler

    base_handler = make_handler(script)

    class Handler(base_handler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/").endswith("/tokenize"):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                content = str(json.loads(raw).get("content") or "")
                count = count_tokens(content) if count_tokens else max(1, len(content) // 5)
                self._send(200, {"tokens": list(range(count))})
                return
            super().do_POST()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_long_task_interrupt_wait_reports_early_child_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import _timeouts
    import engine_run

    # Start a known, finite child and wait for its exit before exercising the
    # interrupt path. Its pipe output remains available for the real diagnosis.
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; print('EARLY_EXIT_MARKER'); sys.exit(23)"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as child:
        assert child.wait(timeout=_timeouts.scaled(20)) == 23
        monkeypatch.setattr(engine_run, "start_monitored", lambda *_args, **_kwargs: child)
        monkeypatch.setattr(_timeouts, "scaled", lambda _seconds: 2.0)
        with pytest.raises(AssertionError, match="stopped before its target request") as error:
            test_public_loopback_long_task_route_and_reaches_done(tmp_path, 60_000, 8192, True)
        assert "EARLY_EXIT_MARKER" in str(error.value)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("task_size", [60 * 1024, 200 * 1024], ids=["60kb", "200kb"])
@pytest.mark.parametrize("prompt_cap", [8_192, 16_384, 33_344], ids=["8k", "16k", "33k"])
@pytest.mark.parametrize("interrupt", [False, True], ids=["plain", "kill-resume"])
def test_public_loopback_long_task_route_and_reaches_done(
        tmp_path, task_size: int, prompt_cap: int, interrupt: bool):
    from _stateframe_home import isolated_stateframe_home
    from _task_in_requests import assert_task_in_every_main_request
    from _timeouts import scaled
    from engine_run import run_monitored, start_monitored
    from fixtures.process_signals import record_identity, signal_run_owned, signal_run_verified
    from test_checkpoint_b_resume_fidelity import _wait_for_pause

    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    task = _large_public_task(task_size)
    task_file = tmp_path / "authorized-task.txt"
    task_file.write_text(task, encoding="utf-8")
    run_dir = tmp_path / "run"
    script = _public_task_page_script(interrupt)
    server = _serve_public_task_script(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("STATEFRAME_")}
    environment.update(
        PYTHONPATH=str(ROOT / "src"),
        STATEFRAME_HOME=isolated_stateframe_home(),
        STATEFRAME_CHECKPOINT="off",
        STATEFRAME_PROMPT_BUDGET=str(prompt_cap),
        STATEFRAME_WORKING_SET_ALLOCATOR="on",
    )
    environment.pop("LLAMA_CPP_TOKENIZE_URL", None)
    environment.pop("LLAMA_CPP_TOKENIZE_KEY_ENV", None)
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", f"@{task_file}", "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted",
        "--run-dir", str(run_dir), "--test-python", sys.executable,
        "--max-turns", "16", "--timeout", "3600", "--no-run-env", "--quiet", "--json",
    ]
    process = None
    launched_after = time.time()
    try:
        if interrupt:
            process = start_monitored(
                command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, run_dir=run_dir, expected_seconds=scaled(900),
                step="long authorized task interrupted run",
            )
            _wait_for_pause(
                script.waiting, process, scaled(900), "long authorized task interrupt",
            )
            assert len(script.requests) == 3
            children = subprocess.check_output(
                ["pgrep", "-P", str(process.pid)], text=True,
            ).split()
            assert len(children) == 1, children
            child = int(children[0])
            identity = record_identity(
                child, launched_after=launched_after, command_fragment="_child.py",
            )
            signal_run_verified(
                run_dir, child, identity, signal.SIGKILL,
                deadline=time.monotonic() + scaled(120),
                what="long authorized task resume verification",
                require_checkpoint_saved=False,
            )
            script.release.set()
            process.communicate(timeout=scaled(120))
            completed = run_monitored(
                [sys.executable, "-m", "stateframe", "resume", str(run_dir),
                 "--endpoint", endpoint],
                env=environment, run_dir=run_dir, expected_seconds=scaled(900),
            )
        else:
            completed = run_monitored(
                command, env=environment, run_dir=run_dir, expected_seconds=scaled(900),
            )
        assert completed.returncode == 0, completed.stdout + completed.stderr
    finally:
        script.release.set()
        if process is not None and process.poll() is None:
            signal_run_owned(
                run_dir, process, signal.SIGKILL, deadline=time.monotonic(),
                what="long authorized task test cleanup", require_checkpoint_saved=False,
                group=True,
            )
            process.communicate(timeout=scaled(10))
        server.shutdown()
        server.server_close()

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["succeeded"] is True, summary
    assert summary["runtime_outcome"] == "completed", summary
    assert summary["check_outcome"] == "pass", summary
    script.assert_consumed()
    # Not only the first request: the task must survive every later turn and a resume.
    # In the smallest windows for the task the page also holds the host's notes.
    assert_task_in_every_main_request(
        script.requests, task,
        host_notes_paged=prompt_cap == 8_192 or (prompt_cap == 16_384 and task_size == 200 * 1024))
    first_request = json.loads((run_dir / "wire" / "0001.request.json").read_text())
    task_message = next(
        (str(row.get("content") or "") for row in first_request["messages"]
         if str(row.get("content") or "").startswith("Task:")),
    )
    task_page = _TASK_PAGE.search(task_message)
    message_text = [str(row.get("content") or "") for row in first_request["messages"]]
    if task_page:
        assert all(task not in content for content in message_text)
    else:
        assert task in task_message
        assert sum(content.count(task) for content in message_text) == 1
    for row in first_request["messages"]:
        content = str(row.get("content") or "")
        if content.startswith("[StateFrame]"):
            state = json.loads(content.split("\n", 1)[1])["state"]

            def string_values(value: object) -> list[str]:
                if isinstance(value, str):
                    return [value]
                if isinstance(value, dict):
                    return [text for item in value.values() for text in string_values(item)]
                if isinstance(value, list):
                    return [text for item in value for text in string_values(item)]
                return []

            if task_page:
                assert all(task not in value for value in string_values(state))

@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", ["implicit-hero", "explicit-output", "small-window", "explicit-prompt"])
def test_native_whole_task_uses_hero_reserve_only_when_negotiable(tmp_path, mode):
    from _journal import measurement_events
    from _stateframe_home import isolated_stateframe_home
    from engine_run import run_monitored

    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    final_requirement = "Keep zero-percent purchases at their original price."
    task = _large_public_task(12_000) + "\n\n" + final_requirement
    task_file = tmp_path / "task.txt"
    task_file.write_text(task, encoding="utf-8")
    run_dir = tmp_path / "run"
    window = 32_768 if mode == "small-window" else 65_536
    script = _public_task_page_script(False, context_tokens=window, read_prefix=mode == "small-window")

    def prompt_tokens(content):
        if final_requirement in content:
            return 32_000
        return max(1, len(content) // 5)

    server = _serve_public_task_script(script, count_tokens=prompt_tokens)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("STATEFRAME_") and not key.startswith("LLAMA_CPP_TOKENIZE")}
    environment.update(
        PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home(),
        STATEFRAME_CONTEXT_TOKENS=str(window), STATEFRAME_WORKING_SET_ALLOCATOR="on",
        STATEFRAME_HERO_SOURCE_EVIDENCE="on",
        STATEFRAME_SPEC_WITNESSES="off",
    )
    if mode == "explicit-prompt":
        environment["STATEFRAME_PROMPT_BUDGET"] = "28512"
    elif mode == "explicit-output":
        environment["STATEFRAME_HERO_OUTPUT_TOKENS"] = "17000"
    try:
        completed = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", f"@{task_file}", "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted",
             "--run-dir", str(run_dir), "--test-python", sys.executable,
             "--max-turns", "10", "--no-run-env", "--quiet", "--json"],
            env=environment, run_dir=run_dir, check=False, expected_seconds=120,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert completed.returncode == 0, completed.stdout + completed.stderr
    script.assert_consumed()
    raw = (run_dir / "wire" / "0001.request.json").read_bytes()
    wire = json.loads(raw)
    if mode == "small-window":
        first, second = script.task_reads
        assert first["path"] == second["path"]
        assert "cursor" not in first and second["cursor"]
        reply = json.loads((run_dir / "wire" / "0003.request.json").read_bytes())
        assert any(str(row.get("content") or "").startswith("[Task page]")
                   for row in reply["messages"] if row.get("role") == "tool")
    task_row = next(row["content"] for row in wire["messages"]
                    if str(row.get("content", "")).startswith("Task:"))
    paged = mode in {"small-window", "explicit-prompt"}
    assert ("[Task continuation]" in task_row) == paged
    if paged:
        assert task not in task_row
        path = _TASK_PAGE.search(task_row)[1]
        assert path in task_row
    else:
        assert task in task_row
        assert task_row.count(task) == 1
    all_text = "\n".join(str(row.get("content") or "") for row in wire["messages"])
    assert "[Current source: shop/pricing.py]" in all_text
    assert "[Current source: tests/test_pricing.py]" in all_text
    assert "[Public check output]" in all_text
    capacity = next(row for row in measurement_events(run_dir)
                    if row.get("kind") == "working_set_capacity"
                    and row.get("body_sha256") == hashlib.sha256(raw).hexdigest())
    assert capacity["measurement_method"] == "tokenize"
    assert capacity["output_tokens"] == wire["max_tokens"]
    assert capacity["prompt_tokens"] + capacity["output_tokens"] + capacity["margin_tokens"] <= window
    if paged:
        assert capacity["prompt_tokens"] <= capacity["prompt_limit"] <= 28_512
    else:
        assert 28_512 < capacity["prompt_tokens"] <= capacity["prompt_limit"]
        assert 16_000 <= capacity["output_tokens"] < 48_000
        if mode == "explicit-output":
            assert capacity["output_tokens"] == 17_000
