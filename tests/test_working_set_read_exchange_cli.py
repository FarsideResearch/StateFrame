"""The shipped CLI continues after paging a read already in the native exchange."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
from types import ModuleType

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored, start_monitored
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, serve

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
PAGE = "[Source read degraded for request size]\n"
PREFIX = "\nCaptured source prefix:\n"


def _degraded_arguments(content):
    route = re.search(r"read\(([^\n]+)\)\.", content.partition(PREFIX)[0])
    assert route is not None
    fields = re.findall(r'(\w+)=("(?:[^"\\]|\\.)*"|\d+)', route[1])
    return {key: json.loads(value) for key, value in fields}


def _assert_cursor_reaches_end(raw, arguments, *, start, end):
    from kernel_source_delivery import deliver_source

    path = arguments["path"]
    stale = deliver_source(raw + b"\n", path, 0, args=arguments)
    assert stale.result_class == "READ_CURSOR_STALE"
    offset = start
    while arguments["cursor"] is not None:
        page = deliver_source(raw, path, 0, args=arguments)
        assert page.result_class == "OK" and page.content
        assert page.metadata["byte_start"] == offset, arguments
        content = page.content.encode()
        assert raw[offset:offset + len(content)] == content
        offset += len(content)
        arguments = {**arguments, "cursor": page.metadata["next_cursor"]}
    assert offset == end


@pytest.mark.parametrize(("count", "owner_limit"), [(1, None), (1, 43), (2, None)],
                         ids=["token-ceiling", "owner-ceiling", "native-siblings"])
def test_guaranteed_floor_advances_native_reads_within_measured_limits(count, owner_limit):
    from kernel_completion_owner import _registry_schemas
    from kernel_guaranteed_floor import prepare_floor
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_slot
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_snapshot import PreparationSnapshot

    schema = dict(_registry_schemas())["read"]
    files = {f"source{i}.py": (f"# source {i}: 𝜋 with quotes and a slash /\n" * 400).encode()
             for i in range(count)}
    calls, replies, slots = [], [], []
    for ordinal, (path, raw) in enumerate(files.items(), 1):
        args = {"path": path, "max_chars": 16_000}
        page = deliver_source(raw, path, 0, args=args)
        slots.append(read_admission_slot(page, path=path, arguments=args, ordinal=ordinal))
        calls.append({"id": path, "type": "function", "function": {"name": "read", "arguments": json.dumps(args)}})
        replies.append({"role": "tool", "tool_call_id": path, "content": page.text})
    body = {"messages": [
        {"role": "system", "content": "Review source."}, {"role": "user", "content": "Task: review the files"},
        {"role": "user", "content": '[StateFrame]\n{"state":{"framefit5":{}}}'},
        {"role": "assistant", "tool_calls": calls}, *replies,
        {"role": "user", "content": "Continue reviewing the source."},
    ], "tools": [{"type": "function", "function": {"name": "read", "parameters": schema}}]}
    frozen = PreparationSnapshot(json.dumps(body).encode(), tuple(slots), "request", 3, 2_000,
                                 prompt_limit=1_100, recovery_schema=json.dumps(schema).encode())

    def native(wire):
        return {row["tool_call_id"]: row["content"] for row in json.loads(wire)["messages"]
                if row.get("role") == "tool"}

    def qualifies(candidate):
        return owner_limit is None or all(len(text.partition(PREFIX)[2]) <= owner_limit
                                          for text in native(candidate.wire).values())

    result = prepare_floor(frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"),
                           exact_bytes=8_000, qualifies=qualifies)
    assert isinstance(result, PreparedCandidate), result
    certificate = result.rendered.certificate
    assert verify_certificate(result.wire, certificate)
    assert len(result.wire) <= certificate.snapshot.byte_cap == 8_000
    assert result.measurement.prompt_tokens == len(result.wire) // 4 <= frozen.prompt_limit
    delivered = native(result.wire)
    assert delivered.keys() == files.keys()
    for path, reply in delivered.items():
        shown = reply.partition(PREFIX)[2]
        assert shown and files[path].startswith(shown.encode())
        if owner_limit is not None:
            assert len(shown) == owner_limit
        _assert_cursor_reaches_end(files[path], _degraded_arguments(reply),
                                   start=len(shown.encode()), end=len(files[path]))


@pytest.mark.parametrize("can_page", [True, False], ids=["revision-cursor", "path-only"])
def test_guaranteed_floor_prices_the_offered_route_for_optional_discovery(can_page):
    from dataclasses import replace
    from kernel_guaranteed_floor import prepare_floor
    from kernel_working_set_prepare import Blocked, Measurement, PreparedCandidate
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_stop import ReasonCode
    from test_working_set_prepare import snapshot, source

    raw = _source("other").encode()
    window = source("other", raw.decode(), state="CLOSURE")
    identity = replace(window.identity, revision="sha256:" + hashlib.sha256(raw).hexdigest(),
                       last_line=1200)
    window = replace(window, identity=identity,
                     recovery_arguments=b'{"path":"other.py","start_line":1,"end_line":1200}')
    captured = source("sample", "requested source\n", state="DUE", ordinal=2)
    frozen = snapshot(window, captured, byte_cap=8000, prompt_limit=2000)
    body = json.loads(frozen.fixed_body)
    body["messages"].insert(2, {"role": "user", "content": '[StateFrame]\n{"state":{"framefit5":{}}}'})
    frozen = replace(frozen, fixed_body=json.dumps(body).encode())
    if not can_page:
        schema = {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}},
                  "additionalProperties": False}
        frozen = replace(frozen, recovery_schema=json.dumps(schema).encode())
    result = prepare_floor(frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"),
                           exact_bytes=8000, qualifies=lambda _: True)

    if not can_page:
        assert isinstance(result, Blocked) and result.reason is ReasonCode.FLOOR_INFEASIBLE
        assert result.proof is not None and len(result.proof.mandatory_wire) > frozen.byte_cap
        return
    assert isinstance(result, PreparedCandidate), result
    certificate = result.rendered.certificate
    assert verify_certificate(result.wire, certificate)
    assert dict(certificate.assignment) == {window.key: "DEFERRED", captured.key: "FULL"}
    witness = next(row for row in certificate.witnesses if row.slot_id == window.key)
    _assert_cursor_reaches_end(raw, json.loads(witness.recovery_arguments), start=0, end=len(raw))


def _source(label):
    return "".join(f"# {label} {line:04d} " + "abcdefghijk" * 9 + "\n"
                   for line in range(1, 1201))


class ReadScript(Script):
    """Issue the actual recovery call advertised by the request under test."""

    def next_call(self, offered):
        step = super().next_call(offered)
        if step.get("arguments", {}).get("path") != "@continuation":
            return step
        messages = self.requests[-1]["messages"]
        for message in messages:
            content = message.get("content")
            if message.get("role") != "tool" or not isinstance(content, str):
                continue
            if content.startswith(PAGE):
                return _read(**_degraded_arguments(content))
            cursor = re.search(r"cursor=(read1:[\da-f:]+)", content)
            if cursor:
                call = next(call for row in messages for call in (row.get("tool_calls") or ())
                            if call["id"] == message["tool_call_id"])
                arguments = json.loads(call["function"]["arguments"])
                return _read(arguments["path"], cursor=cursor[1])
        return _read(start_line=1, end_line=1)


class PausingReadScript(ReadScript):
    def __init__(self, document, pause_after):
        super().__init__(document)
        self.pause_after = pause_after
        self.waiting = threading.Event()
        self.release = threading.Event()

    def next_call(self, offered):
        if self.position == self.pause_after and not self.waiting.is_set():
            self.waiting.set()
            assert self.release.wait(60), "interrupted read run never released the provider response"
            raise ScriptStepUnavailable("Request interrupted before the response.")
        return super().next_call(offered)


def _read(path="sample.py", **arguments):
    return {"tool": "read", "arguments": {"path": path, **arguments}}


def _assert_measured_capacity(run_dir, requests, budget):
    capacities = {row["body_sha256"]: row for row in measurement_events(run_dir)
                  if row["kind"] == "working_set_capacity"}
    for request in requests:
        digest = hashlib.sha256(json.dumps(request).encode()).hexdigest()
        capacity = capacities[digest]
        assert capacity["measurement_method"] == "tokenize"
        available = capacity["prompt_limit"]
        assert capacity["prompt_tokens"] <= min(int(budget or available), available)


def _assert_read_only_submission(run, terminal, send_count, sources, report):
    response = run / "wire" / f"{send_count:04}.response.json"
    call, = json.loads(response.read_bytes())["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "done"
    assert json.loads(call["function"]["arguments"]) == report
    assert terminal["result"] == "SUBMITTED" and terminal["done_facts"]["empty_diff"]
    workspace = run / "workspace"
    assert all((workspace / path).read_text() == original for path, original in sources.items())


def _run_reads(tmp_path, sources, steps, budget=None, *, resume_after=None, profile=None):
    repo = tmp_path / "repo"
    repo.mkdir()
    for path, source in sources.items():
        (repo / path).write_text(source)
    env = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    env.pop("LLAMA_CPP_TOKENIZE_URL", None)
    env.update(PYTHONPATH=str(SOURCE_ROOT), STATEFRAME_HOME=isolated_stateframe_home())
    env["STATEFRAME_FL_CHECKPOINT_CAPTURE"] = "off"
    env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"  # Exercise pageable product source.
    if budget is not None:
        env["STATEFRAME_PROMPT_BUDGET"] = str(budget)
    report = {"summary": "The sampled rows use a consistent numbered comment format."}
    # Some turn budgets permit a final answer after the requested reads.
    replies = [*steps, {"tool": "done", "arguments": report, "required": False}]
    document = {"model": "scripted", "tokenize": {"mode": "ok"}, "steps": replies}
    script = PausingReadScript(document, resume_after) if resume_after is not None else ReadScript(document)
    server = serve(script)
    run = tmp_path / "run"
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    command = [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
               "--task", "Review sample.py and report whether its rows are consistent.",
               "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted",
               "--run-dir", str(run), "--test-python", sys.executable,
               "--max-turns", str(len(steps)), "--no-run-env", "--quiet", "--json"]
    if profile is not None:
        command.extend(("--profile", str(profile)))
    try:
        if isinstance(script, PausingReadScript):
            _interrupt_read_run(command, script, run, env)
            command = [sys.executable, "-m", "stateframe", "resume", str(run),
                       "--endpoint", endpoint, "--keep-checkpoints", "--quiet", "--json"]
        completed = run_monitored(command, env=env, run_dir=run, expected_seconds=scaled(180),
                                  step="read exchange")
    finally:
        server.shutdown()
        server.server_close()
    summary = json.loads(completed.stdout)
    assert "engine_terminal" in summary, (summary, completed.stderr)
    terminal = summary["engine_terminal"]
    script.assert_consumed()
    if resume_after is not None:
        assert summary["resume"]["divergence"] is None
        assert summary["resume"]["recorded_exchanges"] == resume_after
        assert '"kind":"checkpoint_verified"' in (run / "engine.log").read_text()
        pending = f"{resume_after + 1:04d}.request.json"
        assert (run / "wire" / pending).read_bytes() == (
            run / "attempts" / "1" / "wire" / pending).read_bytes()
        assert script.requests[resume_after] == script.requests.pop(resume_after + 1)
    assert len(steps) <= len(script.requests) <= len(steps) + 1, (terminal, completed.stderr)
    if terminal["result"] == "SUBMITTED":
        assert len(script.requests) == len(steps) + 1
        _assert_read_only_submission(run, terminal, len(script.requests), sources, report)
    else:
        assert terminal.get("reason_code") == "USER_LIMIT_REACHED", terminal
    return script.requests


def _interrupt_read_run(command, script, run, env):
    from fixtures.process_signals import record_identity, signal_run_owned, signal_run_verified
    from test_checkpoint_b_resume_fidelity import _engine_child_pid, _wait_for_pause

    launched_after = time.time()
    with start_monitored(command, env=env, run_dir=run, expected_seconds=scaled(180),
                         step="interruptible read exchange") as process:
        try:
            _wait_for_pause(script.waiting, process, scaled(180), "read run")
            child = _engine_child_pid(process.pid)
            identity = record_identity(child, launched_after=launched_after, command_fragment="_child.py")
            signal_run_verified(run, child, identity, signal.SIGKILL,
                                deadline=time.monotonic() + 30, what="read run interruption",
                                require_checkpoint_saved=False)
            script.release.set()
            process.communicate(timeout=60)
        finally:
            script.release.set()
            if process.poll() is None:
                signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic() + 30,
                                 what="read run cleanup", require_checkpoint_saved=False, group=True)
                process.communicate(timeout=30)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("budget", [None, 24000])
@pytest.mark.parametrize("percent", range(50, 151, 5))
def test_read_exchange_across_byte_cap(tmp_path, budget, percent):
    cap = int((budget or 16_512) * 2.46)
    count = round(cap * percent / (137 * 100))
    source = "".join(f"# sample {line:04d} " + "x" * 122 + "\n"
                     for line in range(1, count + 1))
    first = _read(start_line=1, end_line=count, max_chars=64000)
    steps = [first, _read("@continuation"), _read(start_line=1, end_line=1)]
    requests = _run_reads(tmp_path, {"sample.py": source}, steps, budget)
    _assert_measured_capacity(tmp_path / "run", requests, budget)
    reply, = (row["content"] for row in requests[1]["messages"] if row["role"] == "tool")
    if reply.startswith(PAGE):
        _, _, excerpt = reply.partition(PREFIX)
        assert excerpt and source.startswith(excerpt)
        _assert_cursor_reaches_end(source.encode(), _degraded_arguments(reply),
                                  start=len(excerpt.encode()), end=len(source.encode()))
    else:
        assert reply.startswith("[read page]"), reply[:160]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_six_reads_at_twelve_thousand_tokens(tmp_path, batch_size):
    sources = {path: "".join(f"# row {line:04d} " + chr(97 + i) * 108 + "\n"
                            for line in range(1, 201))
               for i, path in enumerate(["sample.py", *(f"part{i}.py" for i in range(1, 6))])}
    calls = [_read(path, start_line=1, end_line=200, max_chars=64000) for path in sources]
    steps = []
    for index in range(0, len(calls), batch_size):
        first, *also = calls[index:index + batch_size]
        steps.append({**first, "also": also} if also else first)
    steps.append(_read(start_line=1, end_line=1))
    requests = _run_reads(tmp_path, sources, steps, 12000)
    _assert_measured_capacity(tmp_path / "run", requests, 12_000)


def test_final_budget_proves_retained_read_on_exact_wire(tmp_path, monkeypatch):
    from dataclasses import replace
    from kernel_final_wire_budget import (
        capture_source_witness_binding, reconcile_frozen_budget, snapshot_revalidation_inputs,
    )
    from kernel_request_evidence_closure import SpanNeed
    from kernel_request_source_window import source_delivery_satisfied, verify_final_source_delivery
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_slot
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
    from kernel_working_set_snapshot import freeze_preparation
    from test_read_admission_qualification import seal_fixture

    capture, runtime, body, plan, _, tools = seal_fixture(tmp_path, monkeypatch)
    path, source = "sample.py", "# first\n# second\n"
    args = {"path": path, "start_line": 1, "end_line": 2}
    page = deliver_source(source.encode(), path, 0, args=args)
    slot = replace(read_admission_slot(page, path=path, arguments=args, ordinal=1),
                   capture_ids=("retained",))
    snapshot = replace(freeze_preparation(body, runtime, request_id=capture.request_id,
                                          byte_cap=12000), sources=(slot,))
    prepared = prepare_candidate(snapshot)
    assert isinstance(prepared, PreparedCandidate)
    capture._working_set_certificate = prepared.rendered.certificate
    unit = SpanNeed(path, 1, 2, "read", "requested range", 0).as_dict()
    unit["unit_handle"] = "sample:1-2"
    plan.update(paths=[path], units=[unit], source_contents={path: source},
                revisions={path: slot.identity.revision})
    body = json.loads(prepared.wire)
    receipt = verify_final_source_delivery(plan, body["messages"], payload=prepared.wire,
        verified_capture_witnesses=prepared.rendered.certificate.witnesses)
    assert source_delivery_satisfied(receipt)
    assert not source_delivery_satisfied(verify_final_source_delivery(
        plan, body["messages"], payload=prepared.wire))
    # The seal binds the certified witnesses to the plan before revalidation.
    binding = capture_source_witness_binding(
        prepared.rendered.certificate, plan, {path: source},
        prepared.rendered.certificate.witnesses)
    assert binding is not None
    capture._frame_candidate_inputs = {"source_delivery_witness_binding": binding}
    frozen = snapshot_revalidation_inputs(capture, runtime, body)
    assert reconcile_frozen_budget(capture, runtime, body, frozen_inputs=frozen)["status"] == "READY"


def test_tool_prose_is_the_last_allocation_rung():
    from dataclasses import replace
    from kernel_completion_owner import _registry_schemas
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_slot
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
    from kernel_working_set_snapshot import PreparationSnapshot

    path = "sample.py"
    raw = b"# sample row with characters\n" * 150
    args = {"path": path, "start_line": 1, "end_line": 150, "max_chars": 64000}
    page = deliver_source(raw, path, 0, args=args)
    slot = read_admission_slot(page, path=path, arguments=args, ordinal=1)
    schema = dict(_registry_schemas())["read"]
    tools = [{"type": "function", "function": {"name": "read", "parameters": schema,
                                               "description": "x" * 3500}}]
    call = {"id": "read", "type": "function", "function": {
        "name": "read", "arguments": json.dumps(args)}}
    body = {"messages": [{"role": "system", "content": "Review source."},
                         {"role": "user", "content": "Task: Review the sample."},
                         {"role": "assistant", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": "read", "content": page.text}],
            "tools": tools}
    snapshot = PreparationSnapshot(json.dumps(body).encode(), (slot,), "request", 2, 7500,
                                   recovery_schema=json.dumps(schema).encode())
    result = prepare_candidate(snapshot, measure=lambda _: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate), result
    assert json.loads(result.wire)["tools"] == tools
    assert dict(result.rendered.certificate.assignment)[slot.key] == "DEGRADED"
    tighter = prepare_candidate(replace(snapshot, byte_cap=3500), measure=lambda _: (1, 0, "test"))
    assert isinstance(tighter, PreparedCandidate), tighter
    assert len(json.dumps(json.loads(tighter.wire)["tools"])) < len(json.dumps(tools))


@pytest.mark.parametrize("restriction", ["recovery_allowed", "recovery_owner_allowed"])
def test_over_cap_read_requires_an_authorized_continuation(restriction):
    from dataclasses import replace

    from kernel_working_set_prepare import Blocked, prepare_candidate
    from test_working_set_prepare import snapshot, source

    slot = source("sample", "x" * 30_000 + "\n", state="DUE")
    snap = snapshot(slot, byte_cap=82_026)
    body = json.loads(snap.fixed_body)
    body["messages"][0]["content"] = "s" * 58_600
    snap = replace(snap, fixed_body=json.dumps(body).encode(), **{restriction: False})

    result = prepare_candidate(snap, measure=lambda _: (1, 0, "test"))

    assert isinstance(result, Blocked)
    assert result.proof is not None
    result.proof.validate()


@pytest.mark.parametrize("require_delivery", [False, True], ids=["proof", "delivery"])
def test_no_redundant_path_notice_at_the_shipped_byte_cap(require_delivery):
    from kernel_completion_owner import _registry_schemas
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_slot
    from kernel_working_set_prepare import Blocked, prepare_candidate
    from kernel_working_set_snapshot import PreparationSnapshot

    path = "sample.py"
    raw = b"x" * 30_000 + b"\n"
    args = {"path": path, "max_chars": 64_000}
    page = deliver_source(raw, path, 0, args=args)
    slot = read_admission_slot(page, path=path, arguments=args, ordinal=1)
    schema = dict(_registry_schemas())["read"]
    call = {"id": "read", "type": "function", "function": {
        "name": "read", "arguments": json.dumps(args)}}
    body = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "s" * 80_800},
            {"role": "user", "content": "Task: fix"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "read", "content": page.text},
            {"role": "user", "content": "opaque suffix"},
        ],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": schema}}],
        "max_tokens": 100,
    }
    snapshot = PreparationSnapshot(json.dumps(body).encode(), (slot,), "request", 2,
                                   82_026, recovery_schema=json.dumps(schema).encode())
    result = prepare_candidate(snapshot)
    if isinstance(result, Blocked):
        assert result.proof is not None, result
        result.proof.validate()
        assert not require_delivery, result
        return
    assert len(result.wire) <= snapshot.byte_cap
    final = json.loads(result.wire)
    assert final["tools"] == body["tools"]
    reply, = (row["content"] for row in final["messages"] if row["role"] == "tool")
    assert reply.startswith(PAGE)
    _, _, excerpt = reply.partition(PREFIX)
    assert excerpt and raw.startswith(excerpt.encode())
    _assert_cursor_reaches_end(raw, _degraded_arguments(reply),
                              start=len(excerpt.encode()), end=len(raw))


def test_degraded_native_read_route_does_not_repeat_an_unplanned_path_notice():
    from kernel_completion_owner import _registry_schemas
    from kernel_source_delivery import deliver_source
    from kernel_working_set_allocator import DEGRADED
    from kernel_working_set_live import read_admission_slot
    from kernel_working_set_render import render_assignment
    from kernel_working_set_snapshot import PreparationSnapshot

    path = "sample.py"
    raw = b"x" * 100 + b"\n"
    args = {"path": path, "max_chars": 64_000}
    page = deliver_source(raw, path, 0, args=args)
    slot = read_admission_slot(page, path=path, arguments=args, ordinal=1)
    schema = dict(_registry_schemas())["read"]
    call = {"id": "read", "type": "function", "function": {
        "name": "read", "arguments": json.dumps(args)}}
    body = {"model": "local", "messages": [
        {"role": "system", "content": "Review the source."},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "read", "content": page.text},
    ], "tools": [{"type": "function", "function": {
        "name": "read", "parameters": schema}}], "max_tokens": 100}
    snapshot = PreparationSnapshot(
        json.dumps(body).encode(), (slot,), "request", 2, 100_000,
        recovery_schema=json.dumps(schema).encode(), degrade_due_keys=(slot.key,))

    rendered = render_assignment(snapshot, {slot.key: DEGRADED})
    messages = json.loads(rendered.wire)["messages"]

    assert any(row.get("role") == "tool" and row["content"].startswith(PAGE)
               for row in messages)
    assert not any(row.get("role") == "user"
                   and row.get("content", "").startswith("[Deferred required source paths]")
                   for row in messages)


def test_submitted_tool_prose_mode_is_monotone_on_replay():
    from kernel_working_set_state import WorkingSetState, replay_tail

    submitted = {"kind": "working_set_submission", "request_id": "first",
                 "body_sha256": "0" * 64, "modes": {}, "working_set_event_ordinal": 1,
                 "compact_tool_prose": True}
    candidate = WorkingSetState()
    candidate.apply(submitted)
    assert candidate.compact_tool_prose
    restored = replay_tail(WorkingSetState(), [dict(submitted, sequence=1)], 0)
    assert restored.compact_tool_prose
    assert WorkingSetState.from_checkpoint(restored.checkpoint()).compact_tool_prose
    restored.apply({key: value for key, value in dict(submitted, request_id="second",
        working_set_event_ordinal=2).items() if key != "compact_tool_prose"})
    assert restored.compact_tool_prose


def test_empty_degraded_excerpts_are_absent_from_serialized_authority():
    import pickle
    from kernel_working_set_prepare import prepare_candidate
    from test_working_set_prepare import snapshot, source

    slot = source("start", "start = 1\n", state="DUE")
    snap = snapshot(slot)
    prepared = prepare_candidate(snap, measure=lambda _: (1, 0, "test"))
    certificate = prepared.rendered.certificate
    assert hashlib.sha256(prepared.wire).hexdigest() == (
        "9789c69d0e12b9acd2bc058063dafa2597964650802aa1fe6da89e44c649bf7d")
    assert certificate.snapshot_digest == "51e27ea6b5810f1ada682da432faafa7d6e1c08642054d236517b1ec785d85e2"
    assert certificate.assignment_digest == "9f3451afb9720e365eb9766114d0b439dda21cfe2db5c9588bd60a2b11f76197"
    encoded = pickle.dumps(certificate)
    assert b"degrade_excerpts" not in encoded
    assert b"degrade_excerpts" not in pickle.dumps(snap)
    assert pickle.loads(encoded) == certificate


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("budget", "source_lines"), [
    pytest.param(14000, 200, id="14000"),
    # 120 rows, not 200: tool-prose compaction is accepted only if it restores another full read, so
    # its ~7.7 KB saving (tools 18,785 -> 11,021 bytes) must cover the gap between the three reads'
    # source demand and the byte wall. Measured on request 2: wall 82,026 B, unavoidable floor 42,239 B,
    # 200 rows = ~24 KB per file (gap far above 7.7 KB, compaction correctly refused); 120 rows = ~14.5 KB.
    # If the floor grows again and this stops compacting, lower the rows to match.
    pytest.param(None, 120, id="None"),
    pytest.param(None, 20, id="unpressured"),
])
def test_tool_menu_over_twelve_sends(tmp_path, budget, source_lines):
    from stateframe import profiles

    profile = tmp_path / "profile.json"
    settings = profiles.load(profiles.LOCAL)
    settings["KERNEL_GENERATED_ARTIFACTS"] = "0"
    profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": settings}))
    sources = {path: "".join(f"# row {line:04d} " + chr(97 + index) * 108 + "\n"
                            for line in range(1, source_lines + 1))
               for index, path in enumerate(("sample.py", "second.py", "third.py"))}
    first, *also = [_read(path, start_line=1, end_line=source_lines, max_chars=64000) for path in sources]
    steps = [{**first, "also": also}]
    steps += [_read(start_line=line, end_line=line) for line in range(1, 11)]
    requests = _run_reads(tmp_path, sources, steps, budget, resume_after=3 if budget else None,
                          profile=profile)
    assert len(requests) == 12
    menus = [json.dumps(request["tools"]).encode() for request in requests]
    if source_lines == 20:
        assert all(menu == menus[0] for menu in menus)
    else:
        assert len(menus[1]) < len(menus[0])
        assert all(menu == menus[1] for menu in menus[1:])
        # Price the same offered source and tools with their original prose.
        # A named budget and the default budget both hit the real byte wall here.
        wire = (tmp_path / "run/wire/0002.request.json").read_bytes()
        assert json.loads(wire) == requests[1]
        [capacity] = [row for row in measurement_events(tmp_path / "run")
                      if row["kind"] == "working_set_capacity"
                      and row["body_sha256"] == hashlib.sha256(wire).hexdigest()]
        expanded = json.dumps(dict(requests[1], tools=requests[0]["tools"])).encode()
        assert len(wire) <= capacity["byte_limit"] < len(expanded)
    tool_names = [{tool["function"]["name"] for tool in request["tools"]}
                  for request in requests]
    assert all(names == tool_names[0] for names in tool_names)


def test_degraded_window_handle_survives_anchor_changes():
    from dataclasses import replace
    from kernel_request_source_window import parse_model_source_window, verify_model_source_window
    from kernel_working_set_allocator import FULL, DEGRADED, DEFERRED
    from kernel_working_set_render import render_assignment
    from kernel_working_set_windows import render_frozen_span
    from test_working_set_prepare import snapshot, source

    text = "first\nsecond\n"
    revision = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    window = source("sample", "first\n", state="CLOSURE")
    window = replace(window, identity=replace(window.identity, revision=revision))
    fresh = source("notes", "notes " * 750 + "\n", ordinal=2, state="DUE")
    optional = source("optional", "other\n", ordinal=3, state="CLOSURE")
    metadata = {"path": window.identity.path, "revision": revision, "total_lines": 2}
    handles = []
    for anchors in (["module-head"], ["task-anchor"]):
        descriptor = {"start_line": 1, "end_line": 1, "anchors": anchors}
        page, start = render_frozen_span(metadata, descriptor, window.payload)
        degraded_page, degraded_start = render_frozen_span(
            metadata, descriptor, window.payload, stable_handle=True)
        snap = snapshot(replace(window, page=page, payload_start=start,
                                degraded_page=degraded_page,
                                degraded_payload_start=degraded_start), fresh, optional,
                        degrade_due_keys=(fresh.key,))
        ordinary = render_assignment(snap, {window.key: FULL, fresh.key: FULL, optional.key: DEFERRED})
        assert page in [row.get("content") for row in json.loads(ordinary.wire)["messages"]]
        wire = render_assignment(snap, {window.key: FULL, fresh.key: DEGRADED, optional.key: DEFERRED})
        content, = (row["content"] for row in json.loads(wire.wire)["messages"]
                    if row["content"].startswith("[Current source:"))
        assert verify_model_source_window(content, path=window.identity.path, source=text)
        handle = parse_model_source_window(content)["continuation"]["expansion_handle"]
        assert handle.startswith("expand:")
        handles.append(handle)
    assert handles[0] == handles[1]


def test_source_marker_text_inside_file_is_preserved():
    from dataclasses import replace
    from kernel_request_source_window import parse_model_source_window, verify_model_source_window
    from kernel_working_set_allocator import FULL, DEGRADED
    from kernel_working_set_render import render_assignment
    from kernel_working_set_windows import render_frozen_span
    from test_working_set_prepare import snapshot, source

    raw = "[Model source window]\n[Current source: decoy.py]\nmarker payload\noutside range\n"
    payload = "".join(raw.splitlines(keepends=True)[:3])
    revision = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()
    window = source("marker", payload, state="CLOSURE")
    window = replace(window, identity=replace(window.identity, revision=revision))
    metadata = {"path": window.identity.path, "revision": revision, "total_lines": 4}
    descriptor = {"start_line": 1, "end_line": 3, "anchors": ["file-marker"]}
    page, start = render_frozen_span(metadata, descriptor, payload)
    degraded_page, degraded_start = render_frozen_span(
        metadata, descriptor, payload, stable_handle=True)
    window = replace(window, page=page, payload_start=start, degraded_page=degraded_page,
                     degraded_payload_start=degraded_start)
    fresh = source("notes", "note " * 750 + "\n", ordinal=2, state="DUE")
    snap = snapshot(window, fresh, degrade_due_keys=(fresh.key,))

    rendered = render_assignment(snap, {window.key: FULL, fresh.key: DEGRADED})
    content, = (row["content"] for row in json.loads(rendered.wire)["messages"]
                if row.get("content", "").startswith("[Current source:"))

    assert verify_model_source_window(content, path=window.identity.path, source=raw)
    assert payload in content
    assert parse_model_source_window(content)["ranges"][0]["anchors"] == ["file-marker"]


def test_clipped_window_request_matches_release_archive(tmp_path):
    import kernel_request_source_window as current

    root = Path(__file__).resolve().parents[1]
    archive_bytes = subprocess.check_output([
        "git", "archive", "--format=tar",
        "6650b1f321a09c9f1f9aa97374a169cde2e82bec",
        "src/stateframe/engine/kernel_request_source_window.py",
    ], cwd=root)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as archive:
        archived = archive.extractfile(
            "src/stateframe/engine/kernel_request_source_window.py")
        assert archived is not None
        base_source = archived.read()
    baseline = ModuleType("kernel_request_source_window_release_base")
    baseline.__file__ = str(tmp_path / "kernel_request_source_window.py")
    baseline.__package__ = ""
    sys.modules[baseline.__name__] = baseline
    exec(compile(base_source, baseline.__file__, "exec"), baseline.__dict__)  # noqa: S102

    lines = ["first\n", "selected\n", "last\n", "omitted\n"]
    ranges = ({"start_line": 2, "end_line": 3, "anchors": ["clipped-window"],
               "trailing_newline": True},)
    raw = baseline._render_ranges(lines, ranges, path="sample.py",
                                  revision="sha256:" + "a" * 64, total_lines=len(lines))
    old_content = baseline.project_source_window(raw, owner="source_closure")
    new_content = current.project_source_window(raw, owner="source_closure")
    old_request = json.dumps({"model": "local", "messages": [
        {"role": "user", "content": old_content}], "max_tokens": 16}).encode()
    new_request = json.dumps({"model": "local", "messages": [
        {"role": "user", "content": new_content}], "max_tokens": 16}).encode()
    assert new_request == old_request


def test_legacy_window_bytes_remain_exact_when_another_window_degrades():
    from dataclasses import replace
    from kernel_request_source_window import _render_ranges
    from kernel_working_set_allocator import FULL, DEGRADED
    from kernel_working_set_render import render_assignment
    from test_working_set_prepare import snapshot, source

    text = "first line\nsecond line\n"
    revision = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    legacy = _render_ranges(text.splitlines(keepends=True),
        ({"start_line": 1, "end_line": 1, "anchors": ["legacy-selection"]},),
        path="sample.py", revision=revision, total_lines=2)
    payload = "first line\n"
    slot = source("sample", payload, state="CLOSURE")
    start = legacy.index("--- source lines 1-1 ---\n") + len("--- source lines 1-1 ---\n")
    slot = replace(slot, identity=replace(slot.identity, revision=revision),
                   page=legacy, payload_start=len(legacy[:start].encode()))
    fresh = source("notes", "note " * 750 + "\n", ordinal=2, state="DUE")
    snap = snapshot(slot, fresh, degrade_due_keys=(fresh.key,))

    rendered = render_assignment(snap, {slot.key: FULL, fresh.key: DEGRADED})

    assert legacy in [row.get("content") for row in json.loads(rendered.wire)["messages"]]


def test_deferred_closure_route_starts_at_the_first_omitted_byte():
    from kernel_completion_owner import _registry_schemas
    from kernel_read_receipts import ReceiptIdentity, line_digests_with_numbers
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
    from kernel_working_set_snapshot import PreparationSnapshot, SourceSlot

    def slot(path, payload, ordinal, state, previous_mode=None):
        raw = payload.encode()
        digest = hashlib.sha256(raw).hexdigest()
        lines = len(payload.splitlines())
        identity = ReceiptIdentity(path, "sha256:" + digest, 1, lines, 0, len(raw), digest, None)
        return SourceSlot(path, (path,), identity, payload, "[read page]\n" + payload,
                          *line_digests_with_numbers(payload, 1),
                          json.dumps({"path": path, "start_line": 1, "end_line": lines}).encode(),
                          ordinal, ordinal, state, previous_mode=previous_mode)

    closure = slot("sample.py", _source("sample")[:70_000] + "\ndef selected():\n    pass\n",
                   1, "CLOSURE")
    resident = slot("other.py", _source("other")[:31_000], 2, "RESIDENT", "F")
    schema = dict(_registry_schemas())["read"]
    body = {"messages": [{"role": "system", "content": "Review source."},
                         {"role": "user", "content": "Task: Review selected."}],
            "tools": [{"type": "function", "function": {"name": "read", "parameters": schema}}]}
    snapshot = PreparationSnapshot(json.dumps(body).encode(), (closure, resident), "request", 2,
                                   80_000, recovery_schema=json.dumps(schema).encode())
    result = prepare_candidate(snapshot, measure=lambda _: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate), result
    witness = next(row for row in result.rendered.certificate.witnesses if row.slot_id == closure.key)
    raw = closure.payload.encode()
    carrier = json.loads(result.wire)["messages"][witness.message_index]["content"]
    if witness.mode == "FULL":
        assert carrier.encode()[witness.payload_start:witness.payload_end] == raw
    else:
        arguments = _degraded_arguments(carrier)
        assert arguments == json.loads(witness.recovery_arguments)
        _assert_cursor_reaches_end(raw, arguments, start=0, end=len(raw))


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("budget", "form"), [
    (None, "range"), ("24000", "range"), ("12000", "range"),
    ("12000", "full"), ("24000", "chars"), ("24000", "cursor"),
    ("24000", "batch"), ("12000", "batch"), ("12000", "successive"),
    ("24000", "closure-gap"), (None, "submit"),
])
def test_read_exchange_continues(tmp_path, budget, form):
    repo = tmp_path / "repo"
    repo.mkdir()
    sources = {"sample.py": _source("sample"), "other.py": _source("other")}
    if form == "closure-gap":
        sources["other.py"] = "".join(f"# other {line:04d}\n" for line in range(1, 2401))
    for path, source in sources.items():
        (repo / path).write_text(source)
    revision = hashlib.sha256(sources["sample.py"].encode()).hexdigest()
    window = {"start_line": 1, "end_line": 1200, "max_chars": 64000}
    if form == "full":
        first = _read()
    elif form == "cursor":
        first = _read(cursor=f"read1:{revision}:20:3:1200", max_lines=1000, max_chars=64000)
    elif form == "chars":
        first = _read(max_lines=1000, max_chars=64000)
    else:
        first = _read(**window)
    if form == "batch":
        first["also"] = [_read("other.py", **window)]
    steps = [first, _read("@continuation")]
    if form == "successive":
        steps += [_read("other.py", **window), _read("@continuation")]
    if form == "submit":
        steps.append({"tool": "done", "arguments": {"summary": "Reviewed the sample."}})
        (repo / "test_sample.py").write_text(
            "from pathlib import Path\n\ndef test_rows():\n"
            "    assert len(Path('sample.py').read_text().splitlines()) == 1200\n")
        steps.insert(0, {"tool": "run_tests", "arguments": {"target": "test_sample.py"}})
    else:
        # Request the continuation reply at the final decision, then use the
        # turn limit so the separate done/refusal loop stays out of this test.
        steps.append(_read(start_line=1, end_line=1))
    check = (["--test-cmd", f"{sys.executable} -m pytest -p no:cacheprovider "
              "--basetemp=.tmp/pt test_sample.py"] if form == "submit" else [])
    turn_limit = len(steps) + 1 if form == "submit" else len(steps)
    # A closure-gap recovery can open one extra provider request after the
    # three read responses. Give that request an explicit read-only report.
    report = {"summary": "Reviewed the delivered sample.py rows. No files were changed."}
    replies = [*steps, {"tool": "done", "arguments": report, "required": False}] if form == "closure-gap" else steps
    script = ReadScript({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": replies})
    env = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    env.pop("LLAMA_CPP_TOKENIZE_URL", None)
    env.update(PYTHONPATH=str(SOURCE_ROOT), STATEFRAME_HOME=isolated_stateframe_home())
    if budget is not None:
        env["STATEFRAME_PROMPT_BUDGET"] = budget
    env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"  # Exercise native continuations.
    server = serve(script)
    try:
        completed = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Review sample.py and report whether its rows are consistent.",
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(tmp_path / "run"), "--test-python", sys.executable,
             "--max-turns", str(turn_limit), "--no-run-env", "--quiet", "--json", *check],
            env=env, run_dir=tmp_path / "run", expected_seconds=120, step="continued read exchange",
        )
    finally:
        server.shutdown()
        server.server_close()

    summary = json.loads(completed.stdout)
    terminal = summary["engine_terminal"]
    # Keep the two read exchanges and their measured request ceilings exact.
    allowance = 1 if form == "closure-gap" else 0
    assert len(steps) <= len(script.requests) <= len(steps) + allowance, (
        json.dumps(terminal), completed.stderr)
    script.assert_consumed()
    _assert_measured_capacity(tmp_path / "run", script.requests, budget)

    def verify_degraded(reply, start_line, start_column):
        route, _, excerpt = reply.partition(PREFIX)
        cursor = re.search(r'cursor="read1:([0-9a-f]{64}):(\d+):(\d+)(?::(\d+))?"', route)
        path = re.search(r'path="([^"]+)"', route)
        assert cursor and path and excerpt
        source = sources[path[1]]
        assert cursor[1] == hashlib.sha256(source.encode()).hexdigest()
        lines = source.splitlines(keepends=True)
        start = sum(map(len, lines[:start_line - 1])) + start_column
        offset = sum(map(len, lines[:int(cursor[2]) - 1])) + int(cursor[3])
        assert source[start:offset] == excerpt

        end = sum(map(len, lines[:int(cursor[4])])) if cursor[4] else len(source)
        _assert_cursor_reaches_end(source.encode(), _degraded_arguments(reply), start=offset, end=end)
        return int(cursor[2]), int(cursor[3])

    def read_reply(send):
        messages = script.requests[send]["messages"]
        reply, = (m for m in messages if m["role"] == "tool")
        assistant, = (m for m in messages if m["role"] == "assistant")
        assert [call["id"] for call in assistant["tool_calls"]] == [reply["tool_call_id"]]
        if reply["content"].startswith(PAGE):
            assert all("[WIRE_READ_CONTRACT]" not in str(m.get("content", "")) for m in messages)
        return reply["content"]

    sends = (1, 3) if form == "successive" else (2,) if form == "submit" else (1,)
    for send in sends:
        # The last result in a native batch owns the exchange. The earlier
        # sibling can also appear as a certified source carrier before it.
        reply = read_reply(send)
        if reply.startswith("[read page]"):
            cursor = re.search(r"cursor=(read1:[0-9a-f]{64}:(\d+):(\d+)(?::\d+)?)", reply)
            assert cursor is not None
            line, column = map(int, cursor.groups()[1:])
        else:
            assert reply.startswith(PAGE), (len(reply), reply[:240])
            line, column = verify_degraded(reply, 20 if form == "cursor" else 1,
                                          3 if form == "cursor" else 0)
        if form == "batch":
            messages = [str(m.get("content", "")) for m in script.requests[send]["messages"]
                        if m["role"] == "user"]
            earlier = [text for text in messages if text.startswith(PAGE)
                       and 'path="sample.py"' in text.partition(PREFIX)[0]]
            if budget == "12000" or earlier:
                sibling, = earlier
                verify_degraded(sibling, 1, 0)
            else:
                assert any(text.startswith("[read page] path=sample.py ")
                           and sources["sample.py"].splitlines()[0] in text for text in messages)
        following = read_reply(send + 1)
        if following.startswith(PAGE):
            verify_degraded(following, line, column)
        else:
            assert following.startswith("[read page]"), following[:240]
            assert re.search(rf"effective=lines:{line}-\d+@{column}:\d+ ", following)
    if form == "submit":
        assert terminal["result"] == "SUBMITTED", terminal
    elif form == "closure-gap" and len(script.requests) == len(steps) + 1:
        _assert_read_only_submission(tmp_path / "run", terminal, len(script.requests), sources, report)
    else:
        assert terminal.get("reason_code") == "USER_LIMIT_REACHED", terminal
