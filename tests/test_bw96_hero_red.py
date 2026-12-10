"""Replay the HERO quota-definition byte wall through the public CLI."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import zlib
from pathlib import Path

import pytest
from _journal import measurement_events
from _timeouts import scaled
from engine_run import EngineRunTimeout, run_monitored
from kernel_read_receipts import hero_source_evidence_enabled
from kernel_source_delivery import MIN_READ_CHARS, deliver_source
from kernel_working_set_exact import byte_wall_degrade_enabled

from stateframe.scripted_endpoint import Script, serve

pytestmark = pytest.mark.host_sandbox

ROOT = Path(__file__).resolve().parents[1]
BYTE_CAP = 82_026
WALL = "BYTE_POLICY_DOMAIN_EXHAUSTED"
LEDGER = "quota_core/ledger.py"
OLD_LINE = "        self.clock = clock"
NEW_LINE = OLD_LINE + "\n        self.reservation_ttl_seconds = 300"

# fx-bis2-a9-quota-def stopped before send 6 with a floor of 85,765 bytes.
# This is zlib-compressed, base64-encoded JSON with public_row.msg, the
# parent_src for each public_row.files entry, and the first five read batches.
# It holds no provider or machine configuration and needs no external run dir.
_QUOTA_RECORDING = (
    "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"
)

_PAGE = re.compile(
    r"^\[read page\] path=(?P<path>quota_core/\S+\.py) revision=sha256:(?P<revision>[0-9a-f]{64}) "
    r"lines=\d+-\d+/\d+ requested=(?P<mode>cursor|lines):\S+ "
    r"effective=lines:(?P<line>\d+)-\d+@(?P<column>\d+):\d+ "
    r"clip=\S+ chars=(?P<chars>\d+) bytes=(?P<bytes>\d+) truncated=(?:true|false) "
    r"decoded_with_replacement=false\n(?P<paging>[^\n]*)\n",
    re.MULTILINE,
)
_PAGE_CURSOR = re.compile(r"\bpage with cursor=(?P<cursor>read1:(?P<revision>[0-9a-f]{64}):\d+:\d+(?::\d+)?)$")
_READ_CALL = re.compile(r"\bread\(([^\n)]*)\)")
_FIELD = re.compile(r'\b(\w+)=("[^"]*"|\d+)')
_DEGRADED = "[Source read degraded for request size]"
_DEFERRED = "[Source page deferred]"


def _read(path: str, **arguments: str | int) -> dict:
    return {"tool": "read", "arguments": {"path": path, **arguments}}


def _call_id_for_read(request: dict, route: dict) -> str | None:
    for message in reversed(request["messages"]):
        if message.get("role") != "assistant":
            continue
        for call in reversed(message.get("tool_calls") or []):
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or function.get("name") != "read":
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    continue
            if not isinstance(arguments, dict) or arguments.get("path") != route.get("path"):
                continue
            selectors = ("cursor", "start_line", "end_line", "expected_revision", "max_chars")
            if all(key not in route or arguments.get(key) == route[key] for key in selectors):
                call_id = call.get("id")
                return call_id if isinstance(call_id, str) else None
    return None


def _tool_page(request: dict, route: dict, *, call_id: str | None = None):
    revision = route.get("expected_revision")
    if isinstance(revision, str) and revision.startswith("sha256:"):
        revision = revision.removeprefix("sha256:")
    for message in reversed(request["messages"]):
        if message.get("role") != "tool":
            continue
        if call_id is not None and message.get("tool_call_id") != call_id:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        page = _PAGE.search(content)
        if (page is None or page["path"] != route.get("path")
                or (revision is not None and page["revision"] != revision)
                or ("start_line" in route and int(page["line"]) != route["start_line"])):
            continue
        cursor = _PAGE_CURSOR.search(page["paging"])
        return page, cursor, content
    return None


def _inline_page(request: dict):
    for message in request["messages"]:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        for marker in re.finditer(re.escape(_DEGRADED), content):
            page = _PAGE.search(content, marker.end())
            next_marker = content.find(_DEGRADED, marker.end())
            if page is None or (next_marker >= 0 and page.start() > next_marker):
                continue
            cursor = _PAGE_CURSOR.search(page["paging"])
            if cursor is not None:
                return page, cursor, content
    return None


def _degraded_read(request: dict, *, include_deferred: bool) -> tuple[dict, bool] | None:
    for message in request["messages"]:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        lines = content.splitlines()
        for index, line in enumerate(lines):
            if line != _DEGRADED and not (include_deferred and line == _DEFERRED):
                continue
            remaining = "\n".join(lines[index + 1:index + 4]) + "\n"
            if line == _DEGRADED:
                page = _PAGE.match(remaining)
                cursor = _PAGE_CURSOR.search(page["paging"]) if page is not None else None
                if cursor and cursor["revision"] == page["revision"]:
                    return {"path": page["path"], "cursor": cursor["cursor"]}, True
                continue
            route = _READ_CALL.search(remaining)
            if route is None:
                continue
            arguments = {name: json.loads(value) for name, value in _FIELD.findall(route[1])}
            path = arguments.get("path")
            if (isinstance(path, str) and path.startswith("quota_core/")
                    and ("cursor" in arguments or
                         {"start_line", "end_line", "expected_revision"} <= arguments.keys())):
                return arguments, False
    return None


class _QuotaScript(Script):
    """Repeat the recorded reads, then follow a route from the received wire."""

    def __init__(self, batches: list[list[str]]) -> None:
        steps = [
            {**_read(first), "also": [_read(path) for path in rest]}
            for first, *rest in batches
        ]
        steps.extend([
            _read("@degraded"),
            _read(LEDGER, start_line=30, end_line=40),
            {"tool": "str_replace", "arguments": {
                "path": LEDGER, "old_str": OLD_LINE, "new_str": NEW_LINE}},
            {"tool": "done", "arguments": {"summary": "Set the reservation TTL default."}},
        ])
        super().__init__({
            "model": "qwen3.6-a3b",
            "steps": steps,
            "slots": [65_536] * 12,
            "tokenize": {"mode": "ok"},
        })
        self.continuation: tuple[int, dict] | None = None
        self.continuation_request: dict | None = None
        self.awaiting_page: tuple[int, dict] | None = None
        self.initial_page_sent: int | None = None
        self.initial_page_route: dict | None = None
        self.inline_page = False
        self.recovery_active = False

    def next_call(self, offered: list[str]) -> dict:
        if self.awaiting_page is not None:
            first_sent, first_route = self.awaiting_page
            call_id = _call_id_for_read(self.requests[-1], first_route) or f"call_{first_sent}"
            response = _tool_page(self.requests[-1], first_route, call_id=call_id)
            self.awaiting_page = None
            if response is not None:
                page, cursor, _ = response
                if cursor is not None:
                    self.initial_page_sent = first_sent
                    self.initial_page_route = first_route
                    next_route = {"path": page["path"], "cursor": cursor["cursor"]}
                    self.continuation = (len(self.requests), next_route)
                    self.continuation_request = json.loads(json.dumps(self.requests[-1]))
                    return {"tool": "read", "arguments": next_route}

        step = super().next_call(offered)
        follow_deferred = step["arguments"].get("path") == "@degraded"
        if self.continuation is None:
            found = _degraded_read(self.requests[-1], include_deferred=follow_deferred)
            if found is not None:
                route, inline_page = found
                self.recovery_active = True
                if inline_page:
                    self.continuation = (len(self.requests), route)
                    self.continuation_request = json.loads(json.dumps(self.requests[-1]))
                    self.initial_page_route = route
                    self.inline_page = True
                else:
                    # The post-recording client requests a bounded first page
                    # while preserving the emitted source coordinates and revision.
                    route = {**route, "max_chars": MIN_READ_CHARS}
                    self.awaiting_page = (len(self.requests), route)
                return {"tool": "read", "arguments": route}
        if follow_deferred:
            fallback = _read(LEDGER, start_line=30, end_line=40)
            if self.recovery_active:
                self.awaiting_page = (len(self.requests), fallback["arguments"])
            return fallback
        if (self.recovery_active and step.get("tool") == "read"
                and isinstance(step.get("arguments", {}).get("path"), str)
                and step["arguments"]["path"].startswith("quota_core/")):
            self.awaiting_page = (len(self.requests), step["arguments"])
        return step


@pytest.fixture(scope="module")
def quota_case():
    return json.loads(zlib.decompress(base64.b64decode(_QUOTA_RECORDING, validate=True)))


def _run_quota(work: Path, case: dict, *, historical: bool, degrade: bool,
               max_turns: int | None = None, prompt_budget: int | None = None):
    repo = work / "repo"
    for name, source in case["files"].items():
        file = repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(source, encoding="utf-8")
    env = {name: value for name, value in os.environ.items()
           if not name.startswith(("STATEFRAME_", "REACT_", "LLAMA_CPP_", "KERNEL_",
                                   "SF_LAB_", "DS_", "PILOT_", "UNIT_PLAN_"))}
    env.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        STATEFRAME_HOME=str(work / "home"),
    )
    if historical:
        env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    if degrade:
        env["STATEFRAME_BYTE_WALL_DEGRADE"] = "on"
    if prompt_budget is not None:
        env["STATEFRAME_PROMPT_BUDGET"] = str(prompt_budget)
    # This recording scripts the solver only. Keep the shipped sizing settings
    # while disabling the independent witness and TestMaker side calls.
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_bytes())
    solver_only = {"STATEFRAME_SPEC_WITNESSES": "off", "STATEFRAME_TESTMAKER": "off"}
    profile["switches"].update(solver_only)
    profile_path = work / "quota-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    run_dir = work / "run"
    script = _QuotaScript(case["read_batches"])
    server = serve(script)
    try:
        result = run_monitored(
            [
                sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
                "--task", case["task"], "--model", script.model,
                "--profile", str(profile_path), "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                "--run-dir", str(run_dir), "--test-python", sys.executable,
                "--max-turns", str(max_turns or len(script.steps) + 1),
                "--no-run-env", "--quiet", "--json",
            ],
            env=env, run_dir=run_dir, step="HERO quota replay",
            expected_seconds=scaled(360), progress_probe=lambda: len(script.requests),
        )
    except EngineRunTimeout as error:
        pytest.fail(str(error), pytrace=False)
    finally:
        server.shutdown()
        server.server_close()

    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        pytest.fail(result.stdout + result.stderr, pytrace=False)
    summary = json.loads(summary_path.read_bytes())
    effective_env = json.loads((run_dir / "spec.json").read_bytes())["environment"]
    assert hero_source_evidence_enabled(effective_env) is (not historical)
    assert byte_wall_degrade_enabled(effective_env) is degrade
    assert {name: effective_env[name] for name in solver_only} == solver_only
    if not summary["engine_result"] or summary["engine_result"].startswith("ERR"):
        pytest.fail(f"HERO replay failed before reaching a typed outcome: {summary}")
    wires = sorted((run_dir / "wire").glob("*.request.json"))
    assert [wire.read_bytes() for wire in wires] == script.request_bytes
    assert summary["provider_sends"] == len(wires), summary
    terminal = summary.get("engine_terminal") or {}
    if terminal.get("allocation_reason_code") == WALL:
        suspension = terminal["suspension"]
        if (summary["provider_sends"] > 5 or summary["product_files_changed"]
                or not suspension["floor_bytes"] > suspension["cap"] == BYTE_CAP
                or suspension["section_breakdown"]["full_source"] <= 0):
            pytest.fail(f"HERO replay stopped outside the recorded byte-wall conditions: {summary}")
    return run_dir, script, summary, case["files"]


@pytest.fixture(scope="module")
def hero_run(tmp_path_factory, quota_case):
    replay = _run_quota(tmp_path_factory.mktemp("bw96-hero-quota"), quota_case,
                        historical=True, degrade=True)
    _, script, summary, _ = replay
    assert len(script.requests) >= 2, summary
    return replay


@pytest.mark.parametrize("degrade", [False, True], ids=["shipped", "degrade"])
def test_quota_whole_source_reaches_the_provider_within_the_recorded_slot(tmp_path, quota_case, degrade):
    run_dir, script, _, sources = _run_quota(tmp_path, quota_case, historical=False,
                                             degrade=degrade, max_turns=1)
    request, = script.requests
    wire, = (run_dir / "wire").glob("*.request.json")
    raw = wire.read_bytes()
    assert json.loads(raw) == request
    capacity, = [row for row in measurement_events(run_dir) if row["kind"] == "working_set_capacity"]
    assert capacity["body_sha256"] == hashlib.sha256(raw).hexdigest()
    assert capacity["measurement_method"] == "tokenize"
    assert capacity["prompt_tokens"] <= capacity["prompt_limit"]
    assert capacity["prompt_tokens"] + request["max_tokens"] + capacity["margin_tokens"] <= script.slots[0]
    assert 0 < request["max_tokens"] < 48_000
    contents = [row["content"] for row in request["messages"] if isinstance(row.get("content"), str)]
    assert all(any(source in content for content in contents) for source in sources.values())


def test_quota_whole_source_keeps_an_explicit_prompt_budget(tmp_path, quota_case):
    run_dir, script, summary, _ = _run_quota(tmp_path, quota_case, historical=False, degrade=True,
                                             max_turns=1, prompt_budget=17_000)
    assert not script.requests and not list((run_dir / "wire").glob("*.request.json"))
    assert summary["engine_result"] == "BLOCKED"
    stop = summary["engine_terminal"]["suspension"]
    assert "prompt_tokens" in stop["violated_limits"]


def test_hero_does_not_stop_at_the_byte_wall(hero_run):
    _, _, summary, _ = hero_run
    terminal = summary.get("engine_terminal") or {}
    assert terminal.get("allocation_reason_code") != WALL, terminal


def _offset(raw: bytes, line: int, column: int) -> int:
    lines = raw.decode("utf-8").splitlines(keepends=True)
    assert 1 <= line <= len(lines) and 0 <= column <= len(lines[line - 1])
    prefix = "".join(lines[:line - 1]) + lines[line - 1][:column]
    return len(prefix.encode("utf-8"))


def _cursor_offset(raw: bytes, cursor: str) -> int:
    match = re.fullmatch(r"read1:([0-9a-f]{64}):(\d+):(\d+)(?::\d+)?", cursor)
    assert match is not None, cursor
    assert match[1] == hashlib.sha256(raw).hexdigest()
    return _offset(raw, int(match[2]), int(match[3]))


def _assert_emitted_page_footer(script: _QuotaScript, sources: dict[str, str]) -> tuple[int, dict]:
    if script.continuation is None:
        recent = []
        for send, request in enumerate(script.requests[-3:], start=max(1, len(script.requests) - 2)):
            tools = []
            for message in request["messages"]:
                if message.get("role") != "tool":
                    continue
                content = message.get("content")
                page = _PAGE.search(content) if isinstance(content, str) else None
                tools.append((message.get("tool_call_id"),
                              page.groupdict() if page is not None else str(content)[:80]))
            recent.append((send, tools[-3:]))
        pytest.fail(
            "The provider never received a quota source paging route: "
            f"awaiting={script.awaiting_page} initial={script.initial_page_route} "
            f"position={script.position}/{len(script.steps)} recent={recent}"
        )
    sent, route = script.continuation
    assert sent < len(script.requests), "The provider never received the continuation response"
    assert sent > 0
    emitted = script.continuation_request
    assert emitted is not None
    assert script.initial_page_route is not None
    response = (_inline_page(emitted) if script.inline_page else
                _tool_page(
                    emitted, script.initial_page_route,
                    call_id=(_call_id_for_read(emitted, script.initial_page_route)
                             or f"call_{script.initial_page_sent}")))
    assert response is not None, "The provider did not receive the emitted source page and footer"
    page, cursor, content = response
    assert cursor is not None
    path = page["path"]
    assert path == script.initial_page_route["path"]
    assert path in sources
    raw = sources[path].encode()
    revision = hashlib.sha256(raw).hexdigest()
    assert page["revision"] == cursor["revision"] == revision
    start = _offset(raw, int(page["line"]), int(page["column"]))
    chars, size = int(page["chars"]), int(page["bytes"])
    excerpt = content[page.end():page.end() + chars]
    excerpt_bytes = excerpt.encode()
    assert len(excerpt) == chars and len(excerpt_bytes) == size
    assert excerpt_bytes == raw[start:start + size]
    assert route == {"path": path, "cursor": cursor["cursor"]}
    assert _cursor_offset(raw, route["cursor"]) == start + size > start
    return sent, route


def _assert_exact_continuation_page(script: _QuotaScript, sources: dict[str, str]) -> None:
    sent, route = _assert_emitted_page_footer(script, sources)
    path = route["path"]
    raw = sources[path].encode()
    revision = hashlib.sha256(raw).hexdigest()
    _, cursor_revision, line, offset, *_ = route["cursor"].split(":")
    assert cursor_revision == revision
    mode, first_line, column = "cursor", int(line), int(offset)
    start = _cursor_offset(raw, route["cursor"])
    request = script.requests[sent]
    call_id = _call_id_for_read(request, route) or f"call_{sent}"
    response = _tool_page(request, route, call_id=call_id)
    assert response is not None, f"No exact page for {path} at line {first_line}, column {column}"
    page, next_cursor, content = response
    position = (int(page["line"]), int(page["column"]))
    assert page["path"] == path and page["mode"] == mode and position == (first_line, column)
    chars = int(page["chars"])
    excerpt = content[page.end():page.end() + chars]
    assert page["revision"] == revision
    assert len(excerpt) == chars
    excerpt_bytes = excerpt.encode()
    assert 0 < len(excerpt_bytes) == int(page["bytes"])
    assert excerpt_bytes == raw[start:start + len(excerpt_bytes)]
    if next_cursor is not None:
        assert next_cursor["revision"] == revision
        next_offset = _cursor_offset(raw, next_cursor["cursor"])
        assert next_offset == start + len(excerpt_bytes) > start
        assert next_cursor["cursor"] != route["cursor"]


def test_hero_paged_recovery_follows_footer_cursor_to_exact_next_page(hero_run):
    _, script, _, sources = hero_run
    _assert_exact_continuation_page(script, sources)


def test_hero_model_can_edit_after_the_byte_wall(hero_run):
    run_dir, _, summary, _ = hero_run
    assert summary["product_files_changed"] == [LEDGER], summary["engine_terminal"]
    diff = (run_dir / "final.diff").read_text(encoding="utf-8")
    assert f"+{NEW_LINE.splitlines()[-1]}" in diff.splitlines()


def test_hero_script_follows_cursor_from_degraded_page(quota_case):
    raw = quota_case["files"][LEDGER].encode()
    page = deliver_source(raw, LEDGER, 0, args={"max_chars": 800})
    cursor = page.metadata["next_cursor"]
    assert cursor and f"page with cursor={cursor}" in page.text
    script = _QuotaScript([])
    script.requests.append({"messages": [
        {"role": "tool", "tool_call_id": "original",
         "content": f"{_DEGRADED}\n{page.text}"},
    ]})

    assert script.next_call(["read"]) == _read(LEDGER, cursor=cursor)


@pytest.mark.parametrize("fresh_reply", [False, True], ids=["retained-only", "fresh-reply"])
def test_deferred_range_preserves_revision_and_follows_its_bounded_page(quota_case, fresh_reply):
    raw = quota_case["files"][LEDGER].encode()
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    script = _QuotaScript([])
    script.requests.append({"messages": [{"role": "user", "content": (
        f'{_DEFERRED}\nread(path="{LEDGER}", start_line=2, end_line=80, '
        f'expected_revision="{revision}", max_chars=4000)\n')}]})
    first = script.next_call(["read"])
    arguments = first["arguments"]
    assert first == _read(LEDGER, start_line=2, end_line=80, expected_revision=revision,
                          max_chars=MIN_READ_CHARS)
    page = deliver_source(raw, LEDGER, 0, args=arguments)
    cursor = page.metadata["next_cursor"]
    assert cursor
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "bounded-read", "function": {
            "name": "read", "arguments": json.dumps(arguments)}}]},
        {"role": "tool", "tool_call_id": "bounded-read", "content": page.text}]
    if not fresh_reply:
        messages = [{"role": "tool", "tool_call_id": "earlier-read", "content": page.text}]
    script.requests.append({"messages": messages})
    decision = script.next_call(["read"])
    if fresh_reply:
        assert decision == _read(LEDGER, cursor=cursor)
    else:
        assert "cursor" not in decision["arguments"] and script.continuation is None


@pytest.mark.parametrize("has_continuation_reply", [False, True], ids=["retained-only", "fresh-reply"])
def test_hero_page_must_come_from_the_continuation_call(quota_case, has_continuation_reply):
    sources = dict(quota_case["files"])
    sources[LEDGER] += "\n" + "".join(
        f"# continuation filler {line:04d} to keep the next cursor live\n"
        for line in range(2000))
    raw = sources[LEDGER].encode()
    first = deliver_source(raw, LEDGER, 0, args={"max_chars": 800})
    cursor = first.metadata["next_cursor"]
    assert cursor
    page = deliver_source(raw, LEDGER, 0, args={"cursor": cursor})
    retained = {"role": "tool", "tool_call_id": "earlier-read", "content": page.text}
    script = _QuotaScript([])
    script.requests.append({"messages": [
        retained,
        {"role": "user", "content": f"{_DEGRADED}\n{first.text}"},
    ]})
    assert script.next_call(["read"]) == _read(LEDGER, cursor=cursor)
    script.requests.append({"messages": [
        retained,
        {"role": "tool", "tool_call_id": "call_1",
         "content": page.text if has_continuation_reply else "Read refused"},
    ]})

    if has_continuation_reply:
        _assert_exact_continuation_page(script, sources)
    else:
        with pytest.raises(AssertionError, match="No exact page"):
            _assert_exact_continuation_page(script, sources)
