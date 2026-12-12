from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from _journal import measurement_blob, measurement_events

ROOT = Path(__file__).resolve().parents[1]
_TASK_PAGE = re.compile(r'read\(path="(@stateframe-task-[0-9a-f]{64})"\)')
_PAGE_MAX_CHARS = 2_048


def _large_task(size_bytes: int) -> str:
    prefix = (
        "Fix apply_discount in shop/pricing.py to return the discounted price. "
        "Keep two-decimal rounding and pass tests/test_pricing.py.\n\n"
    )
    clause = "保持所有现有调用方及其行为"
    remaining = size_bytes - len(prefix.encode("utf-8"))
    repeated, remainder = divmod(remaining, len(clause.encode("utf-8")))
    task = prefix + clause * repeated + "x" * remainder
    assert len(task.encode("utf-8")) == size_bytes
    return task


def _task_page_script(interrupt: bool):
    from stateframe.scripted_endpoint import Script, ScriptStepUnavailable

    steps = [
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
    ]

    class TaskPageScript(Script):
        def __init__(self) -> None:
            super().__init__({
                "model": "scripted",
                "slots": [65_536],
                "tokenize": {"mode": "ok"},
                "steps": steps,
            })
            self.task_path: str | None = None
            self.page_calls: list[dict[str, object]] = []
            self.task_pages_complete = False
            self.interrupt = interrupt
            self.interrupted = False
            self.waiting = threading.Event()
            self.release = threading.Event()

        def next_call(self, offered: list[str]) -> dict:
            if self.task_pages_complete:
                return super().next_call(offered)
            request = self.requests[-1]
            messages = request.get("messages", [])
            if any(message.get("role") == "tool"
                   and "Unresolved effect" in str(message.get("content") or "")
                   for message in messages):
                raise ScriptStepUnavailable(
                    "host refused follow-up after an unsettled task-page read")
            page_outputs = [str(row.get("content") or "") for row in messages
                            if row.get("role") == "tool"
                            and str(row.get("content") or "").startswith("[Task page]")]
            if self.task_path is None:
                task_message = next(
                    (str(row.get("content") or "") for row in messages
                     if str(row.get("content") or "").startswith("Task:")),
                    "",
                )
                route = _TASK_PAGE.search(task_message)
                if route is None:
                    raise ScriptStepUnavailable("the request did not advertise a task page route")
                self.task_path = route.group(1)
            if self.interrupt and len(self.page_calls) == 2 and not self.interrupted:
                self.interrupted = True
                self.waiting.set()
                if not self.release.wait(120):
                    raise TimeoutError("interrupted task run was not released")
                raise ScriptStepUnavailable("request interrupted before a response")
            if not page_outputs:
                arguments: dict[str, object] = {
                    "path": self.task_path, "max_chars": _PAGE_MAX_CHARS,
                }
            else:
                cursor = re.search(r"page with cursor=(\S+)", page_outputs[-1])
                if cursor is None:
                    self.task_pages_complete = True
                    return super().next_call(offered)
                arguments = {
                    "path": self.task_path, "cursor": cursor.group(1),
                    "max_chars": _PAGE_MAX_CHARS,
                }
            self.page_calls.append(arguments)
            if "read" not in offered:
                raise ScriptStepUnavailable("task page read was not offered after paging began")
            return {"tool": "read", "arguments": arguments}

    return TaskPageScript()


def _serve(
    script: object, *, token_count: Callable[[str], int] | None = None,
) -> ThreadingHTTPServer:
    from stateframe.scripted_endpoint import make_handler

    base_handler = make_handler(script)

    class Handler(base_handler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/").endswith("/tokenize"):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                content = str(json.loads(raw).get("content") or "")
                count = token_count(content) if token_count else max(1, len(content) // 5)
                self._send(200, {"tokens": list(range(count))})
                return
            super().do_POST()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _check_submitted_task_pages(run_dir: Path, path: str) -> None:
    """Every submitted native reply carries the complete captured page and cursor."""
    sent = []
    originals = set()
    for attempt in (run_dir, *run_dir.glob("attempts/*")):
        for event in measurement_events(attempt):
            if event.get("kind") == "read_result" and event.get("path") == path:
                page = json.loads(measurement_blob(attempt, event["original_page_blob_ref"]))
                originals.add(page)
        for request in (attempt / "wire").glob("*.request.json"):
            for message in json.loads(request.read_bytes())["messages"]:
                content = message.get("content")
                if (message.get("role") == "tool" and isinstance(content, str)
                        and content.startswith(f"[Task page] path={path} ")):
                    sent.append(content)
    assert sent and originals
    for content in sent:
        assert content in originals or any(content.startswith(page + "\n") for page in originals)


def _task_page_receipts(run_dir: Path, path: str) -> list[dict[str, object]]:
    events = [event for journal_run in (run_dir, *run_dir.glob("attempts/*"))
              for event in measurement_events(journal_run)]
    assert events, "run did not persist its continuation journal"
    attempts = {
        event["attempt_id"]: event for event in events
        if event.get("kind") == "read_attempt" and event.get("path") == path
    }
    results = {
        event["attempt_id"]: event for event in events
        if event.get("kind") == "read_result" and event.get("attempt_id") in attempts
    }
    assert attempts, "no task-page read attempts were journaled"
    assert attempts.keys() == results.keys(), "task-page reads must close with a receipt"
    return list(results.values())


@pytest.mark.host_sandbox
@pytest.mark.parametrize("interrupt", [False, True], ids=["plain", "kill-resume-after-page-2"])
def test_public_task_pages_are_captured_and_do_not_block_followup_actions(tmp_path, interrupt):
    from _stateframe_home import isolated_stateframe_home
    from _timeouts import scaled
    from engine_run import run_monitored, start_monitored
    from fixtures.process_signals import record_identity, signal_run_owned, signal_run_verified

    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    task = _large_task(60 * 1024)
    task_file = tmp_path / "authorized-task.txt"
    task_file.write_text(task, encoding="utf-8")
    run_dir = tmp_path / "run"
    script = _task_page_script(interrupt)
    server = _serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("STATEFRAME_")}
    environment.update(
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"),
                                    str(ROOT / "src/stateframe/engine"), str(ROOT / "tests"))),
        STATEFRAME_HOME=isolated_stateframe_home(),
        STATEFRAME_CHECKPOINT="off",
        STATEFRAME_PROMPT_BUDGET="8192",
        STATEFRAME_WORKING_SET_ALLOCATOR="on",
    )
    environment.pop("LLAMA_CPP_TOKENIZE_URL", None)
    environment.pop("LLAMA_CPP_TOKENIZE_KEY_ENV", None)
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", f"@{task_file}", "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted",
        "--run-dir", str(run_dir), "--test-python", sys.executable,
        "--max-turns", "128", "--timeout", "3600", "--no-run-env", "--quiet", "--json",
    ]
    process = None
    launched_after = time.time()
    try:
        if interrupt:
            process = start_monitored(
                command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, run_dir=run_dir, expected_seconds=scaled(900),
                step="task page run interrupted after page two",
            )
            deadline = time.monotonic() + scaled(900)
            while (not script.waiting.is_set() and process.poll() is None
                   and time.monotonic() < deadline):
                time.sleep(0.05)
            assert script.waiting.is_set(), "run did not reach the request after task page two"
            assert len(script.page_calls) == 2
            assert script.page_calls[0].get("cursor") is None
            assert script.page_calls[1].get("cursor")
            latest_messages = script.requests[-1]["messages"]
            assert any(str(row.get("content") or "").startswith("[Task page]")
                       for row in latest_messages if row.get("role") == "tool")
            children = subprocess.check_output(
                ["pgrep", "-P", str(process.pid)], text=True,
            ).split()
            assert len(children) == 1, children
            child = int(children[0])
            identity = record_identity(child, launched_after=launched_after,
                                       command_fragment="_child.py")
            signal_run_verified(
                run_dir, child, identity, signal.SIGKILL,
                deadline=time.monotonic() + scaled(120),
                what="task page resume verification", require_checkpoint_saved=False,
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
                what="task page test cleanup", require_checkpoint_saved=False, group=True,
            )
            process.communicate(timeout=scaled(10))
        server.shutdown()
        server.server_close()

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["succeeded"] is True, summary
    assert summary["runtime_outcome"] == "completed", summary
    assert summary["check_outcome"] == "pass", summary
    script.assert_consumed()
    assert script.task_pages_complete
    assert script.task_path is not None
    assert len(script.page_calls) > 2
    assert all(arguments["path"] == script.task_path for arguments in script.page_calls)
    assert "cursor" not in script.page_calls[0]
    assert script.page_calls[1].get("cursor")

    first_request = json.loads((run_dir / "wire" / "0001.request.json").read_text())
    task_message = next(str(row.get("content") or "") for row in first_request["messages"]
                        if str(row.get("content") or "").startswith("Task:"))
    route = _TASK_PAGE.search(task_message)
    assert route and route.group(1) == script.task_path
    assert task not in task_message
    page_receipts = _task_page_receipts(run_dir, script.task_path)
    assert len(page_receipts) >= len(script.page_calls)
    assert all(row["status"] in {"OK", "PAGE", "DEDUP_STUB"} for row in page_receipts)
    assert all(row.get("capture_id") and row.get("payload_blob_ref") for row in page_receipts)
    assert all(row.get("capture_ordinal") is not None for row in page_receipts)
    identities = [row.get("identity") for row in page_receipts]
    page_ranges = {
        (identity.get("byte_start"), identity.get("byte_end"))
        for identity in identities if isinstance(identity, dict)
    }
    assert len(page_ranges) > 2, "new task-page ranges must count as distinct read progress"
    _check_submitted_task_pages(run_dir, script.task_path)


@pytest.mark.host_sandbox
def test_cli_recovers_a_missing_task_sigil_after_check_output(tmp_path):
    from _stateframe_home import isolated_stateframe_home
    from _timeouts import scaled
    from engine_run import run_monitored
    from stateframe.scripted_endpoint import Script, ScriptStepUnavailable

    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    source_path = "shop/pricing.py"
    check_path = "tests/test_pricing.py"
    old = "return round(price * percent / 100, 2)"
    new = "return round(price * (100 - percent) / 100, 2)"
    tail = "Round the final discounted price to two decimal places, including fractional cents."
    task = (
        "Fix apply_discount in shop/pricing.py to return the discounted price. "
        "Keep two-decimal rounding, edit only shop/pricing.py and pass tests/test_pricing.py.\n"
        "The following price examples describe the desired behavior.\n"
        + "\n".join(
            f"A ${price}.00 item discounted by 10 percent should cost ${price * 0.9:.2f}."
            for price in range(1, 66)
        )
        + "\n" + tail
    )
    task_file = tmp_path / "task.txt"
    task_file.write_text(task, encoding="utf-8")
    run_dir = tmp_path / "run"

    class RecoverTaskReference(Script):
        path: str | None = None
        sent_initial_check = False

        def next_call(self, offered: list[str]) -> dict:
            messages = self.requests[-1]["messages"]
            task_message = next(row["content"] for row in messages
                                if str(row.get("content")).startswith("Task:"))
            route = _TASK_PAGE.search(task_message)
            replies = [str(row.get("content") or "") for row in messages if row.get("role") == "tool"]
            turn = len(self.requests)
            if turn == 1:
                if route or tail not in task_message:
                    raise ScriptStepUnavailable("the initial request must contain the complete task")
                self.sent_initial_check = True
                call = {"tool": "run_tests", "arguments": {"target": check_path}}
            elif turn == 2:
                if not route or tail in task_message:
                    raise ScriptStepUnavailable("the next request must advertise a task reference")
                self.path = route.group(1)
                call = {"tool": "read", "arguments": {"path": self.path[1:]}}
            elif turn == 3:
                expected = f'MISSING: this task reference needs its leading @. Use read(path="{self.path}").'
                if expected not in replies:
                    raise ScriptStepUnavailable(f"no precise task reference correction in {replies!r}")
                call = {"tool": "read", "arguments": {"path": self.path}}
            else:
                if turn == 4 and not any(
                    reply.startswith(f"[Task page] path={self.path} ") and tail in reply
                    for reply in replies
                ):
                    raise ScriptStepUnavailable("the corrected read did not deliver the task's final line")
                return super().next_call(offered)
            if call["tool"] not in offered:
                raise ScriptStepUnavailable(f"{call['tool']} is not available")
            return call

    script = RecoverTaskReference({
        "model": "scripted", "slots": [65_536], "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "read", "arguments": {"path": source_path}},
            {"tool": "str_replace", "arguments": {"path": source_path, "old_str": old, "new_str": new}},
            {"tool": "run_tests", "arguments": {"target": check_path}},
            {"tool": "done", "arguments": {"summary": "Corrected discount prices and passed the pricing tests."}},
        ],
    })
    budget = 20_000

    def count_tokens(content: str) -> int:
        # The tokenizer receives JSON prompt projections as well as raw text.
        # Exceed the budget only when a user message carries the full ticket after
        # the first check, so the full ticket still fits in a tool reply.
        ordinary_count = max(1, len(content) // 5)
        if not script.sent_initial_check or tail not in content:
            return ordinary_count
        try:
            prompt = json.loads(content)
        except json.JSONDecodeError:
            return ordinary_count
        if isinstance(prompt, dict) and any(
            row.get("role") == "user" and task in (row.get("content") or "")
            for row in prompt.get("messages", ())
        ):
            return budget + 1
        return ordinary_count

    server = _serve(script, token_count=count_tokens)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("STATEFRAME_", "LLAMA_CPP_TOKENIZE_"))}
    environment.update(
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT / "src/stateframe/engine"))),
        STATEFRAME_HOME=isolated_stateframe_home(),
        STATEFRAME_PROMPT_BUDGET_TOKENS=str(budget),
        STATEFRAME_SPEC_WITNESSES="off",
    )
    endpoint = f"http://127.0.0.1:{server.server_port}"
    environment["LLAMA_CPP_TOKENIZE_URL"] = f"{endpoint}/tokenize"
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--apply-changes", "--repo", str(repo),
             "--task", f"@{task_file}", "--endpoint", f"{endpoint}/v1", "--model", "scripted",
             "--profile", str(ROOT / "src/stateframe/profiles/r2hc3.json"),
             "--check", check_path, "--test-python", sys.executable, "--run-dir", str(run_dir),
             "--max-turns", "20", "--run-timeout-seconds", str(int(scaled(600))),
             "--no-run-environment", "--quiet", "--json"],
            env=environment, run_dir=run_dir, expected_seconds=scaled(600),
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        server.shutdown()
        server.server_close()

    script.assert_consumed()
    assert script.path
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["tests_before"]["exit_code"] == 1, summary
    assert summary["succeeded"] is True and summary["check_outcome"] == "pass", summary
    assert new in (repo / source_path).read_text()
    missing = _task_page_receipts(run_dir, script.path[1:])
    assert [row["status"] for row in missing] == ["MISSING"]
    _check_submitted_task_pages(run_dir, script.path)


def test_task_page_dispatch_uses_the_ordinary_read_limits(monkeypatch):
    # An implicit page read gets the ordinary read default. The old 1024-char
    # default minus the 512-char receipt reserve left ~11 lines per page.
    import kernel_read_exec
    from kernel_source_delivery import (
        DEFAULT_MAX_CHARS, MAX_READ_CHARS, NormalizedReadRequest, SourceDelivery,
    )

    observed: list[int] = []

    def fake_deliver_source(raw: bytes, display: str, start: int, *,
                            args: NormalizedReadRequest) -> SourceDelivery:
        observed.append(args.max_chars)
        return SourceDelivery(
            result_class="INVALID_ARGUMENT", text="invalid read", content="",
            metadata={"result_class": "INVALID_ARGUMENT"},
        )

    monkeypatch.setattr(kernel_read_exec, "deliver_source", fake_deliver_source)
    monkeypatch.setattr(kernel_read_exec, "read_captures_enabled", lambda: False)
    monkeypatch.setattr(kernel_read_exec, "note_read_evidence", lambda *args: False)
    monkeypatch.setattr(kernel_read_exec, "emit_read_receipt", lambda *args, **kwargs: None)

    for arguments, expected in (
        ({"path": "@stateframe-task-test"}, DEFAULT_MAX_CHARS),
        ({"path": "@stateframe-task-test", "max_chars": 2048}, 2048),
        ({"path": "@stateframe-task-test", "max_chars": MAX_READ_CHARS * 2}, MAX_READ_CHARS),
    ):
        result, _, _ = kernel_read_exec.dispatch_task_page_read(
            Path.cwd(), "task", "@stateframe-task-test", arguments,
            measurement=object(), bolt=object(),
        )
        assert result == "INVALID_ARGUMENT"
        assert observed[-1] == expected


def test_missing_original_task_returns_typed_read_error_without_raising(monkeypatch, tmp_path):
    import kernel_read_exec

    receipts: list[tuple[str, str, dict[str, object]]] = []

    def record_receipt(_bolt, _root, _page_path, path, _start, result, delivery,
                       *, new_evidence=False):
        assert new_evidence is False
        receipts.append((path, result, dict(delivery or {})))

    monkeypatch.setattr(kernel_read_exec, "emit_read_receipt", record_receipt)
    path = "@stateframe-task-" + "a" * 64
    result, observation, delivery = kernel_read_exec.dispatch_task_page_read(
        tmp_path, None, path, {"path": path}, measurement=object(), bolt=object(),
    )

    assert result == "ERROR"
    assert observation == (
        f"Read failed for {path}: the verified task page's original content is unavailable."
    )
    assert delivery["result_class"] == "ERROR"
    assert delivery["delivery_status"] == "WITHHELD"
    assert receipts == [(path, "ERROR", delivery)]


@pytest.mark.parametrize("reader", ["dispatch", "floor"])
def test_implicit_task_page_read_returns_a_full_page_of_a_long_ticket(monkeypatch, reader):
    """A 693-line ticket read without max_chars must page in full-size chunks."""
    import kernel_read_exec
    import kernel_guaranteed_floor
    from kernel_source_delivery import DEFAULT_MAX_CHARS

    task = "\n".join(f"Requirement {index:03d}: keep field_{index} stable across retries."
                     for index in range(693))
    path = "@stateframe-task-test"
    if reader == "dispatch":
        monkeypatch.setattr(kernel_read_exec, "read_captures_enabled", lambda: False)
        monkeypatch.setattr(kernel_read_exec, "note_read_evidence", lambda *args: False)
        monkeypatch.setattr(kernel_read_exec, "emit_read_receipt", lambda *args, **kwargs: None)
        result, text, _ = kernel_read_exec.dispatch_task_page_read(
            Path.cwd(), task, path, {"path": path}, measurement=object(), bolt=object())
        assert result in {"OK", "PARTIAL"}, (result, text[:200])
    else:
        monkeypatch.setattr(kernel_guaranteed_floor, "certified_floor_task", lambda _c, _p: task)
        text = kernel_guaranteed_floor.read_task_page(object(), {"path": path})
        assert text is not None
    served = [line for line in text.splitlines() if line.startswith("Requirement ")]
    assert len("\n".join(served)) >= 2000, len(served)
    assert len(text) <= DEFAULT_MAX_CHARS
    assert served[0].startswith("Requirement 000")


def test_with_task_page_preserves_native_tool_replies():
    from kernel_completion_owner import _registry_schemas
    from kernel_guaranteed_floor import _task_path, _with_task_page
    from kernel_source_delivery import deliver_source
    from kernel_stateframe_envelope import serialize_stateframe_payload
    from kernel_stateframe_framefit5 import PRODUCT_MODE
    from kernel_working_set_snapshot import PreparationSnapshot

    task = "Task: " + _large_task(6200)
    path = _task_path(task)
    page = deliver_source(task.encode("utf-8"), path, 0, args={"path": path})
    assert page.result_class == "OK" and task in page.text
    tool_replies = [
        {"role": "tool", "tool_call_id": "ticket-read",
         "content": page.text.replace("[read page]", "[Task page]", 1)},
        {"role": "tool", "tool_call_id": "source-read", "content": "price = 10\n"},
    ]
    state = serialize_stateframe_payload({"state": {"framefit5": {"mode": PRODUCT_MODE}}})
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": task},
        {"role": "user", "content": state},
        {"role": "user", "content": f"Ticket context:\n{task}"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {
                "name": "read", "arguments": json.dumps({"path": read_path}),
            }}
            for call_id, read_path in (("ticket-read", path), ("source-read", "shop/pricing.py"))
        ]},
        *tool_replies,
        {"role": "user", "content": f"{task}\nContinue the repair."},
    ]
    schema = dict(_registry_schemas())["read"]
    snapshot = PreparationSnapshot(
        fixed_body=json.dumps({"messages": messages}).encode(), sources=(),
        request_id="full-ticket-page", due_ordinal=1, byte_cap=82_026,
        recovery_schema=json.dumps(schema).encode(),
    )

    prepared = json.loads(_with_task_page(snapshot, task).fixed_body)["messages"]

    route = _TASK_PAGE.search(prepared[1]["content"])
    assert route and route.group(1) == path
    assert prepared[3]["content"] == "Ticket context:\nSee the task and its continuation."
    assert prepared[-1]["content"] == "See the task and its continuation.\nContinue the repair."
    assert [message for message in prepared if message["role"] == "tool"] == tool_replies
