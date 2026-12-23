"""Read admission keeps oversized pages reachable through executable recovery routes."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import os
import re
import sys
from pathlib import Path

import pytest

from _stateframe_home import isolated_stateframe_home
from _journal import measurement_events
from _narrowed_request import (
    assert_left_out_and_readable, assert_within_measured_cap, solver_bodies, tool_replies,
)
from _timeouts import scaled
from kernel_working_set_live import read_admission_floor
from kernel_working_set_prepare import Measurement
from kernel_working_set_proof import verify_certificate
from test_byte_wall_no_stop import (
    DONE, Provider, _complete, _interrupt, _native_read, _serve, read,
)
from _separate_runs import separate_runs  # noqa: F401


def _resume_args(args):
    """Resume reuses the run's recorded settings and takes no --profile."""
    out, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg == "--profile":
            skip = True
        else:
            out.append(arg)
    return out

def test_over_cap_read_quote_requires_exact_revision_and_keeps_other_replies():
    raw = ("value = " + repr("λ" * 3000) + "\n").encode()
    snapshot, _ = _native_read(raw)
    body = json.loads(snapshot.fixed_body)
    advisory = "\nHost advisory applies to this read."
    body["messages"][-1]["content"] += advisory
    body["messages"][-2]["tool_calls"].append({
        "id": "sibling", "type": "function",
        "function": {"name": "checks", "arguments": "{}"},
    })
    sibling = {"role": "tool", "tool_call_id": "sibling", "content": "Checks passed."}
    body["messages"].append(sibling)
    snapshot = replace(snapshot, fixed_body=json.dumps(body).encode())

    def measure(_):
        return Measurement(20, 20, "tokenize", "fixture")

    assert read_admission_floor(snapshot, require_feasible=True, measure=measure) is None
    assert read_admission_floor(snapshot, require_feasible=True, measure=measure,
                                degradation_sources={"wide.py": b"different revision"}) is None
    floor = read_admission_floor(snapshot, require_feasible=True, measure=measure,
                                degradation_sources={"wide.py": raw})
    assert floor is not None and len(floor.wire) <= snapshot.byte_cap
    messages = json.loads(floor.wire)["messages"]
    assert messages[-1] == sibling
    assert messages[-2]["content"].endswith(advisory)
    assert verify_certificate(floor.wire, floor.certificate)


ROOT = Path(__file__).resolve().parents[1]


PATHS = tuple(f"module_{index}.py" for index in range(3))


READ_PAGE = re.compile(r"read\(([^\n)]*)\)")


def _source(label: str, lines: int = 1200) -> str:
    return "".join(
        f"VALUE_{line:04d} = {line}  # {label} " + "x" * 112 + "\n"
        for line in range(1, lines + 1)
    )


def _read_route(request: dict[str, object]) -> list[dict[str, object]]:
    calls = {
        call["id"]: json.loads(call["function"]["arguments"])
        for message in request.get("messages", []) if message.get("role") == "assistant"
        for call in message.get("tool_calls", ()) if call["function"]["name"] == "read"
    }
    routes = []
    for message in request.get("messages", []):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            continue
        if message.get("role") == "tool" and content.startswith("Not delivered:"):
            arguments = calls.get(message.get("tool_call_id"), {})
            cursor = re.search(r"Resume with cursor=(read1:[0-9a-f]{64}:\d+:\d+(?::\d+)?)\.", content)
            if cursor and "path" in arguments:
                routes.append({"path": arguments["path"], "cursor": cursor[1]})
            continue
        if not content.startswith((
                "[Source page deferred]", "[Source read degraded for request size]")):
            continue
        match = READ_PAGE.search(content)
        if match is None:
            continue
        route: dict[str, object] = {}
        for key, value in re.findall(r'(\w+)=((?:"(?:[^"\\]|\\.)*")|(?:\d+)|null)', match[1]):
            route[key] = json.loads(value)
        routes.append(route)
    return routes


def _represented_paths(request: dict[str, object]) -> set[str]:
    paths = set()
    for message in request.get("messages", []):
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            paths.update(re.findall(r"\[read page\] path=([^ ]+)", content))
    paths.update(str(route["path"]) for route in _read_route(request)
                 if isinstance(route.get("path"), str))
    # A capacity replan may leave a sibling unexecuted. Its paired assistant
    # call contains the exact read the provider can issue on its next turn.
    if any(tool["function"]["name"] == "read" for tool in request.get("tools", ())):
        skipped = {msg.get("tool_call_id") for msg in request["messages"]
                   if msg.get("role") == "tool" and msg.get("content") ==
                   "NOT EXECUTED: skipped because request capacity is needed for the selected read. "
                   "Use the latest results and current menu to choose the next action."}
        for message in request["messages"]:
            for call in message.get("tool_calls", ()) if message.get("role") == "assistant" else ():
                if call["id"] in skipped and call["function"]["name"] == "read":
                    args = json.loads(call["function"]["arguments"])
                    if isinstance(args.get("path"), str):
                        paths.add(args["path"])
    return paths


def test_skipped_read_requires_a_matching_call_and_a_callable_tool():
    call = {"id": "r2", "function": {"name": "read", "arguments": '{"path":"module_2.py"}'}}
    reply = {"role": "tool", "tool_call_id": "r2", "content":
             "NOT EXECUTED: skipped because request capacity is needed for the selected read. "
             "Use the latest results and current menu to choose the next action."}
    request = {"tools": [{"function": {"name": "read"}}],
               "messages": [{"role": "assistant", "tool_calls": [call]}, reply]}
    assert _represented_paths(request) == {"module_2.py"}
    assert not _read_route(request)
    assert not _represented_paths({**request, "tools": []})
    assert not _represented_paths({**request, "messages": [reply]})
    reply["tool_call_id"] = "another-call"
    assert not _represented_paths(request)


@pytest.mark.host_sandbox
def test_degraded_required_page_keeps_an_executable_deferred_receipt(tmp_path):
    import kernel_request_source_window as source_window
    from kernel_completion_owner import _registry_schemas
    from kernel_source_delivery import deliver_source
    from kernel_working_set_allocator import DEGRADED, FULL
    from kernel_working_set_facts import _covered
    from kernel_working_set_live import read_admission_slot
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
    from kernel_working_set_render import render_assignment
    from kernel_working_set_snapshot import PreparationSnapshot
    from types import SimpleNamespace

    path = "parcel/types.py"
    source = "".join(
        f"VALUE_{line:04d} = {line}  # " + "x" * 84 + "\n"
        for line in range(1, 124)
    )
    source_path = tmp_path / path
    source_path.parent.mkdir(parents=True)
    source_path.write_text(source, encoding="utf-8")
    plan = source_window.build_source_closure(
        tmp_path, [path], f"Update {path}", target_path=path,
    ).as_dict()
    page = deliver_source(source.encode(), path, 0,
                          args={"max_lines": 1000, "max_chars": 64_000})
    slot = read_admission_slot(page, path=path, arguments={"path": path}, ordinal=1)
    schema = dict(_registry_schemas())["read"]
    tools = [{"type": "function", "function": {"name": "read", "parameters": schema}}]
    tool_call = {"id": "read-types", "type": "function", "function": {
        "name": "read", "arguments": json.dumps({"path": path}),
    }}
    request = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "x" * 70_000},
            {"role": "user", "content": f"Update {path}"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "name": "read", "tool_call_id": "read-types",
             "content": page.text},
        ],
        "tools": tools,
        "max_tokens": 100,
    }
    previous = source_window.verify_final_source_delivery(
        plan, request["messages"], payload=request, sources={path: source},
    )
    assert source_window.source_delivery_satisfied(previous)

    cap = 82_026
    snapshot = PreparationSnapshot(
        json.dumps(request).encode(), (slot,), "owner-admission", 2, cap,
        current_revisions=((path, slot.identity.revision),),
        recovery_schema=json.dumps(schema).encode(),
        degrade_due_keys=(slot.key,), degrade_excerpts=((slot.key, 128),),
    )
    full = render_assignment(snapshot, {slot.key: FULL})
    prepared = prepare_candidate(snapshot, measure=lambda _wire: (1, 0, "test"))
    assert len(full.wire) > cap
    assert isinstance(prepared, PreparedCandidate), prepared
    assert prepared.total_bytes <= cap
    assert dict(prepared.rendered.certificate.assignment)[slot.key] == DEGRADED.name
    admitted = json.loads(prepared.wire)
    routes = _read_route(admitted)
    assert any(route.get("path") == path for route in routes)

    final_plan = dict(plan)
    deferred = set(final_plan.get("deferred_paths", ()))
    for unit in final_plan.get("units", ()):
        if not _covered((), path, slot.identity.revision,
                        unit["start_line"], unit["end_line"]):
            deferred.add(path)
    final_plan["deferred_paths"] = sorted(deferred)
    final = source_window.verify_final_source_delivery(
        final_plan, admitted["messages"], payload=prepared.wire,
        sources={path: source},
    )

    verdict = source_window.reconcile_owner_source_delivery(
        SimpleNamespace(), SimpleNamespace(), previous, final, tools=tools,
    )

    assert verdict["genuine_loss"] is False
    assert verdict["reason"] == "late_deferral_unsatisfied"
    assert verdict["deferred_notice_verified"] is True
    assert final["status"] == "PARTIAL"
    assert final["declared_deferred_paths"] == [path]
    row = final["paths"][path]
    assert row["status"] != "COMPLETE"
    assert row["retrieval_route"]["status"] == "EXECUTABLE_BOUNDED_READ"


def _run(tmp_path: Path, budget: int, *, interrupt_at: int | None, pageable: bool,
         frame_ceiling: int | None = None, lines: int = 1200, steps: list[dict] | None = None,
         switches: dict[str, str] | None = None):
    repo = tmp_path / "repo"
    repo.mkdir()
    for index, path in enumerate(PATHS):
        (repo / path).write_text(_source(f"page-{index}", lines), encoding="utf-8")

    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("STATEFRAME_", "REACT_"))}
    env.pop("LLAMA_CPP_TOKENIZE_URL", None)
    env.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONHASHSEED="0",
        STATEFRAME_HOME=isolated_stateframe_home(),
        STATEFRAME_WORKING_SET_ALLOCATOR="on",
        STATEFRAME_PROMPT_BUDGET=str(budget),
    )
    if budget > 33_344:
        env["STATEFRAME_CONTEXT_TOKENS"] = "100000"
    if pageable:
        env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    steps = steps or [
        {**read(PATHS[0], max_lines=1000, max_chars=64000),
         "also": [read(path, max_lines=1000, max_chars=64000) for path in PATHS[1:]]},
        read(PATHS[0], max_lines=1000, max_chars=64000),
        read(PATHS[1], max_lines=1000, max_chars=64000),
        read(PATHS[0], max_lines=1000, max_chars=64000),
        DONE,
    ]
    provider = Provider(steps, -1 if interrupt_at is None else interrupt_at, exact=True)
    # The mock slot must reflect the configured context at final wire allocation.
    if context_tokens := env.get("STATEFRAME_CONTEXT_TOKENS"):
        provider.slots = [int(context_tokens)]
    server = _serve(provider, dense_tokens=False)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    run = tmp_path / "run"
    common = ["--endpoint", endpoint, "--quiet", "--json"]
    profile_args = ["--profile", "r2hc3"]
    switches = dict(switches or {})
    if frame_ceiling is not None:
        switches["STATEFRAME_CEILING"] = str(frame_ceiling)
    if switches:
        profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
        profile["switches"].update(switches)
        profile_path = tmp_path / "frame-ceiling.json"
        profile_path.write_text(json.dumps(profile))
        profile_args = ["--profile", str(profile_path)]
    command = [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
               "--task", "Review the three modules for consistency.", "--model", "scripted",
               "--run-dir", str(run), "--test-python", sys.executable, "--max-turns",
               str(len(steps)), "--no-run-env", *profile_args, *common]
    timeout = scaled(900)
    try:
        if interrupt_at is not None:
            _interrupt(command, env, run, provider, timeout=timeout)
            command = [sys.executable, "-m", "stateframe", "resume", str(run),
                       "--keep-checkpoints", *_resume_args(common)]
        output, error = _complete(command, env, run, timeout=timeout)
    finally:
        server.shutdown()
        server.server_close()

    summary = json.loads(output)
    wires = tuple(path.read_bytes() for path in sorted((run / "wire").glob("*.request.json")))
    assert "engine_terminal" in summary, (summary, error)
    return summary, wires, provider


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("frame_ceiling", "expected_cap", "lines"),
                         [(None, 40_000, 1200), (52_000, 49_000, 1500)],
                         ids=["profile-frame-ceiling", "requested-prompt-ceiling"])
def test_default_owner_lists_files_that_are_each_too_large_to_send(
        tmp_path, frame_ceiling, expected_cap, lines):
    """Each file alone exceeds the cap: the run still starts, with every file named as left out."""
    steps = [
        {"tool": "edit", "arguments": {"path": PATHS[0], "function_source": "VALUE = 1\n"}},
        read(PATHS[1], max_lines=200, max_chars=8000),
        {**DONE, "required": False},
    ]
    _summary, wires, _provider = _run(tmp_path, 49_000, interrupt_at=None, pageable=False,
                                     frame_ceiling=frame_ceiling, lines=lines, steps=steps)

    sent = [(wire, json.loads(wire)) for wire in wires if b"[StateFrame]\\n" in wire]
    assert len(sent) >= 3
    events = measurement_events(tmp_path / "run")
    for wire, _body in sent:
        assert_within_measured_cap(wire, events)
    assert all(row["prompt_limit"] <= max(expected_cap, 49_000)
               for row in events if row["kind"] == "working_set_capacity")
    for path in PATHS:
        assert_left_out_and_readable(sent[0][1], path)
    # The blind replacement is refused and changes nothing; the read returns real source.
    assert "REJECTED" in tool_replies(sent[1][1])
    assert (tmp_path / "run/workspace" / PATHS[0]).read_text() == _source("page-0", lines)
    assert "".join(_source("page-1", lines).splitlines(keepends=True)[:20]) in tool_replies(sent[2][1])


@pytest.mark.host_sandbox
def test_a_request_that_does_not_fit_without_any_source_stops_and_says_what_to_do(tmp_path):
    summary, wires, provider = _run(tmp_path, 2_500, interrupt_at=None, pageable=False)

    terminal = summary["engine_terminal"]
    assert terminal["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    assert not wires and not solver_bodies(provider.requests)
    told = json.dumps(summary) + (tmp_path / "run/engine.log").read_text()
    assert "the smallest request needs" in told and "Source files are already left out" in told
    for advice in ("context_tokens", "shorten the task", "--target"):
        assert advice in told
    assert "or raise STATEFRAME_CEILING" not in told, "the context sets this limit, not the ceiling"


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("frame_ceiling", "expected_cap", "lines"),
                         [(None, 40_000, 1200), (52_000, 49_000, 1500)],
                         ids=["profile-frame-ceiling", "requested-prompt-ceiling"])
def test_owner_refuses_oversized_whole_source_when_narrowing_is_off(
        tmp_path, frame_ceiling, expected_cap, lines):
    summary, wires, provider = _run(tmp_path, 49_000, interrupt_at=None, pageable=False,
                                    frame_ceiling=frame_ceiling, lines=lines,
                                    switches={"STATEFRAME_SCOPED_REQUIRED": "off"})
    terminal = summary["engine_terminal"]
    assert terminal["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    proof = terminal["suspension"]["proof"]
    assert proof["mandatory_bytes"] >= sum(
        len(_source(f"page-{index}", lines).encode()) for index in range(len(PATHS))
    )
    assert proof["measured_tokens"] > proof["token_cap"] == expected_cap
    setting = "STATEFRAME_CEILING" if expected_cap < 49_000 else "context_tokens"
    assert f"or raise {setting} if" in (tmp_path / "run/engine.log").read_text()
    assert not provider.requests
    assert not wires


@pytest.mark.host_sandbox
@pytest.mark.parametrize("budget", [12000, 33000, 49000], ids=["12k", "33k", "49k"])
@pytest.mark.parametrize("interrupt_at", [None, 3], ids=["plain", "kill-resume"])
def test_owner_admission_defers_unfitting_reread_pages(tmp_path, budget, interrupt_at):
    summary, wires, provider = _run(tmp_path, budget, interrupt_at=interrupt_at, pageable=True)

    assert summary["engine_terminal"].get("result") != "ENGINE_ERROR", summary["engine_terminal"]
    assert summary["engine_terminal"].get("error_type") is None, summary["engine_terminal"]
    assert len(wires) >= len(provider.steps), summary["engine_terminal"]
    provider.assert_consumed()
    if interrupt_at is not None:
        assert summary["resume"]["divergence"] is None
        assert summary["resume"]["recorded_exchanges"] == interrupt_at
        assert provider.requests[interrupt_at] == provider.requests.pop(interrupt_at + 1)

    from _journal import measurement_events
    from kernel_request_diet import _tokenization_content

    events = measurement_events(tmp_path / "run")
    capacities = [event for event in events if event["kind"] == "working_set_capacity"]
    boundaries = [event for event in events if event["kind"] == "request_budget_final_wire"
                  and event.get("phase") == "frozen_transport_revalidation"]
    for wire, request, capacity, boundary in zip(wires, provider.requests, capacities, boundaries, strict=True):
        assert wire == json.dumps(request).encode()
        assert sha256(wire).hexdigest() == capacity["body_sha256"]
        # This fixture supplies a token budget and an exact scripted tokenizer.
        # A measured floor can use the verified envelope after the byte proxy fills.
        assert capacity["byte_limit"] == boundary["max_request_bytes"]
        assert capacity["byte_limit"] in {int(budget * 2.46), min(budget * 16, 16 * 1024 * 1024)}
        assert len(wire) == boundary["request_bytes"] <= capacity["byte_limit"]
        assert boundary["status"] == "READY" and capacity["measurement_method"] == boundary["measure_method"] == "tokenize"
        counted = max(1, len(_tokenization_content(request)) // 4) + boundary["template_overhead_tokens"]
        assert counted == boundary["measured_prompt_tokens"] == capacity["prompt_tokens"]
        assert counted <= capacity["prompt_limit"] == boundary["max_prompt_tokens"] == budget
    batch = provider.requests[1]
    assert set(PATHS) <= _represented_paths(batch)

    routes = [route for request in provider.requests for route in _read_route(request)]
    assert routes, "an oversized page was not deferred with a read route"
    assert all(route.get("path") in PATHS for route in routes)
    assert all("expected_revision" in route or "cursor" in route for route in routes)
    from kernel_source_delivery import deliver_source

    for route in routes:
        path = route["path"]
        raw = _source(f"page-{PATHS.index(path)}").encode()
        page = deliver_source(raw, path, 0, args=route)
        assert page.result_class == "OK" and page.content
        assert raw[page.metadata["byte_start"]:page.metadata["byte_end"]] == page.content.encode()
    assert any(route.get("path") == PATHS[0] for route in routes)
    rereads = []
    for request in provider.requests:
        for message in request.get("messages", []):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls", []):
                function = call.get("function", {})
                if function.get("name") == "read":
                    try:
                        args = json.loads(function.get("arguments", "{}"))
                    except (TypeError, ValueError, json.JSONDecodeError):
                        continue
                    rereads.append(args.get("path"))
    assert rereads.count(PATHS[0]) >= 2
