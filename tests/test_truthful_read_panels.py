"""Provider request coverage for optional source panels."""

from __future__ import annotations

import hashlib
import http.client
from io import BytesIO
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError
from urllib.parse import urlsplit
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "014bb2aded3f592c1490205d51a8854597700727"
PREVIOUS_RELEASE = "626a0150d3556d3422a5cde8006490e95862bcb6"
PROFILE_PATH = Path("src/stateframe/profiles/r2hc3.json")
TASK = "Change VALUE from one to two in pkg/value.py and keep the module importable."
PROMPT_BUDGET = 25000
PAGEABLE_PROVIDER_SLOT = "SF_TEST_PAGEABLE_PROVIDER_SLOT"
SWITCH = "STATEFRAME_TRUTHFUL_READ_PANELS"
PANEL = "Required source paths are not attached; read one only if your edit needs it:"
PARTIAL_PANEL = "Source paths with deferred ranges (read only if needed):"
STALE_REASON = "Source ranges excluded because their evidence is stale:"


def _step(tool: str, **arguments: object) -> dict[str, object]:
    return {"tool": tool, "arguments": arguments}


def _cli_files() -> dict[str, str]:
    filler = "".join(f"# row {index:04d} {'x' * 58}\n" for index in range(1, 1000))
    return {
        "pkg/__init__.py": "",
        "pkg/value.py": "VALUE = 1\n" + filler,
        "pkg/context_a.py": "# " + ("a b c d e f g h i j k l m n o p q r s t u v w x y z " * 1000),
        "pkg/context_b.py": "# " + ("a b c d e f g h i j k l m n o p q r s t u v w x y z " * 1000),
        "pkg/context_c.py": "# " + ("a b c d e f g h i j k l m n o p q r s t u v w x y z " * 1000),
        "tests/test_value.py": (
            "from pkg.value import VALUE\n"
            "def test_value():\n"
            "    assert VALUE == 2\n"
        ),
    }


def _cli_steps() -> list[dict[str, object]]:
    return [
        _step("read", path="pkg/context_a.py", max_chars=64000),
        _step("read", path="pkg/context_b.py", max_chars=64000),
        _step("read", path="pkg/context_c.py", max_chars=64000),
        _step("read", path="pkg/value.py", start_line=1, end_line=1000, max_chars=64000),
        _step("str_replace", path="pkg/value.py", old_str="VALUE = 1", new_str="VALUE = 2"),
        _step("run_tests", target="tests/test_value.py"),
        _step("done", summary="VALUE is two and the test passes."),
    ]


def _run_inputs(path: Path, tree: Path, switch: str, port: int, *,
                profile_tree: Path | None = None, pageable: bool = False):
    # Use the scripted audit's fixture, profile overlay, and CLI arguments in
    # both transports so the runner derives the same public row and runtime.
    repo = path / "repo"
    for relative, content in _cli_files().items():
        source = repo / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(content, encoding="utf-8")
    profile_source = profile_tree if profile_tree is not None else tree
    profile = json.loads((profile_source / PROFILE_PATH).read_text(encoding="utf-8"))
    if pageable:
        profile["switches"]["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    profile["switches"][SWITCH] = switch
    profile_path = path / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    run = path / "run"
    args = [
        "run", "--repo", str(repo), "--task", TASK, "--target", "pkg/value.py",
        "--endpoint", f"http://127.0.0.1:{port}/v1", "--model", "scripted",
        "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "10",
        "--profile", str(profile_path), "--no-run-env", "--quiet",
    ]
    return run, args


def _run_environment(path: Path, tree: Path) -> dict[str, str]:
    return {
        **{key: value for key, value in os.environ.items()
           if not key.startswith(("STATEFRAME_", "SF_", "REACT_", "LLAMA_CPP_"))},
        "STATEFRAME_HOME": str(path / "home"),
        "STATEFRAME_PROMPT_BUDGET": str(PROMPT_BUDGET),
        "PYTHONPATH": os.pathsep.join(map(str, (tree / "src", tree / "src/stateframe/engine"))),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "TMPDIR": str(path),
    }


def _script(*, slots: tuple[int, ...] = ()):
    from stateframe.scripted_endpoint import Script

    return Script({"model": "scripted", "steps": _cli_steps(), "tokenize": {"mode": "ok"},
                   "slots": slots})


def _wire_requests(run: Path) -> list[bytes]:
    return [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]


def _run_cli(path: Path, tree: Path, switch: str, *, profile_tree: Path | None = None,
             pageable: bool = False):
    from engine_run import run_monitored
    from stateframe.scripted_endpoint import serve

    script = _script()
    server = serve(script)
    try:
        run, args = _run_inputs(path, tree, switch, server.server_port,
                                profile_tree=profile_tree, pageable=pageable)
        result = run_monitored(
            [sys.executable, "-m", "stateframe", *args],
            env=_run_environment(path, tree), capture_output=True, text=True, expected_seconds=240,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
        requests = _wire_requests(run)
        assert len(requests) == len(_cli_steps())
        assert [json.loads(body) for body in requests] == script.requests
        return requests, json.loads((run / "spec.json").read_text()), script.tokenize_calls
    finally:
        server.shutdown()
        server.server_close()


def _request_metrics(requests: list[bytes]) -> dict[str, object]:
    sizes = [len(request) for request in requests]
    return {"calls": len(sizes), "bytes_per_call": sizes, "total_bytes": sum(sizes)}


def _deferred_panels(requests: list[bytes]) -> list[str]:
    return [
        message["content"]
        for request in requests
        for message in json.loads(request)["messages"]
        if isinstance(message.get("content"), str)
        and message["content"].startswith("[Deferred required source paths]\n")
    ]


def _assert_switch_on(requests: list[bytes]) -> None:
    source = _cli_files()["pkg/value.py"]
    revision = hashlib.sha256(source.encode()).hexdigest()
    # The fourth scripted response asks the host to read the entire file. The
    # next actual provider request must receive a revision-bound, partial reply.
    read_messages = json.loads(requests[4])["messages"]
    call, = [call for row in read_messages for call in row.get("tool_calls", ())
             if call["function"]["name"] == "read"
             and json.loads(call["function"]["arguments"]).get("path") == "pkg/value.py"]
    reply, = [row["content"] for row in read_messages if row.get("tool_call_id") == call["id"]]
    header, marker, tail = reply.partition("\nVALUE = 1\n")
    assert marker and revision in header
    payload = marker[1:] + tail
    assert 0 < len(payload) < len(source) and source.startswith(payload)

    versions = {hashlib.sha256(text.encode()).hexdigest(): text
                for text in (source, source.replace("VALUE = 1", "VALUE = 2", 1))}
    proved_partial = False
    for request in requests:
        messages = json.loads(request)["messages"]
        for panel in _deferred_panels([request]):
            if f"\n{PARTIAL_PANEL}\n- pkg/value.py" not in panel:
                continue
            assert PANEL not in panel
            ranges = re.findall(r"^- pkg/value\.py:(\d+)-(\d+) revision=sha256:([0-9a-f]{64})$",
                                panel, re.MULTILINE)
            assert ranges
            for start, end, digest in ranges:
                lines = versions[digest].splitlines(keepends=True)
                low, high = int(start), int(end)
                assert 1 <= low <= high < len(lines)
                expected = "".join(lines[low - 1:high])
                assert any(expected in str(row.get("content") or "") for row in messages)
            proved_partial = True
    assert proved_partial


def _assert_current_off_delivery(historical, current, run):
    from _journal import measurement_events

    assert current[:4] == historical[:4]
    assert len(historical) == len(current) == 7
    old_bodies, new_bodies = ([json.loads(wire) for wire in wires] for wires in (historical, current))

    def text(row):
        return row.get("content") or ""

    for index in range(4, 7):
        old, new = old_bodies[index], new_bodies[index]
        assert {k: v for k, v in new.items() if k != "messages"} == {
            k: v for k, v in old.items() if k != "messages"}
        if index == 4:
            # The preceding request's menu is excluded from the source quote.
            # Concrete overlap and the complete native read still reach the wire.
            prefixes = ("[Current source: pkg/value.py]", "[Host fact]\nCurrent source bytes",
                        "kept 3 selected source windows;")
            prior_read, = [row for row in old["messages"] if row["role"] == "tool"]
            current_read, = [row for row in new["messages"] if row["role"] == "tool"]
            assert current_read == prior_read
            source = _cli_files()["pkg/value.py"]
            header, _continuation, delivered = text(current_read).split("\n", 2)
            assert hashlib.sha256(source.encode()).hexdigest() in header
            assert source.startswith(delivered) and 0 < len(delivered) < len(source)
            windows = [text(row) for row in new["messages"]
                       if text(row).startswith("[Current source: pkg/value.py]")]
            old_windows = [row for row in old["messages"] if text(row).startswith("[Current source: pkg/value.py]")]
            assert len(windows) == len(old_windows) > 0
            for window in windows:
                meta = json.loads(window.splitlines()[2])
                assert meta["revision"] == "sha256:" + hashlib.sha256(source.encode()).hexdigest()
                for extent in meta["ranges"]:
                    lines = source.splitlines(keepends=True)
                    expected = "".join(lines[extent["start_line"] - 1:extent["end_line"]])
                    assert expected and expected in window
        else:
            # Fresh request authority supersedes the prior frozen repair menu
            # after the edit and passing host check. The final tool surface is identical.
            prefixes = ("[MODULE HEAD |", "[INITIALIZATION / CONSTRUCTION FACT]",
                        "[StateFrame]\n", "[WIRE VOLATILE TAIL]")

            def state(body):
                frame, = [text(row) for row in body["messages"] if text(row).startswith("[StateFrame]\n")]
                return json.loads(frame.split("\n", 1)[1])

            prior, actual = state(old), state(new)
            assert prior["state"]["submit_option"]["state"] == "NOT_READY"
            assert actual["state"]["submit_option"] == {"state": "OPEN", "open": [], "uncertified": True}
            assert actual["frame_hygiene"]["terminal_submit"] is True
            assert "done" in {tool["function"]["name"] for tool in new["tools"]}
        assert [row for row in old["messages"] if not text(row).startswith(prefixes)] == [
            row for row in new["messages"] if not text(row).startswith(prefixes)]

    events = list(measurement_events(run))
    submissions = [i for i, row in enumerate(events) if row["kind"] == "request_submitted"]
    assert len(submissions) == 7
    assert any(row["kind"] == "check_receipt" and row.get("status") == "PASS"
               and row.get("selector") == "tests/test_value.py"
               for row in events[submissions[4]:submissions[5]])


@pytest.mark.host_sandbox
def test_profile_switch_changes_provider_request_and_off_matches_untouched_base(
        tmp_path, tmp_path_factory, capsys):
    from tools.pinned_tree import pinned_tree

    base = pinned_tree(BASE_COMMIT, tmp_path_factory)
    base_requests, base_spec, base_tokenize = _run_cli(tmp_path / "base", base, "off")
    off_requests, off_spec, off_tokenize = _run_cli(
        tmp_path / "off", ROOT, "off", profile_tree=base, pageable=True)
    on_requests, on_spec, on_tokenize = _run_cli(
        tmp_path / "on", ROOT, "on", profile_tree=base, pageable=True)
    previous = pinned_tree(PREVIOUS_RELEASE, tmp_path_factory)
    previous_requests, previous_spec, _ = _run_cli(
        tmp_path / "previous", previous, "off", profile_tree=base)
    assert previous_spec["public_row"] == base_spec["public_row"]
    assert previous_requests == base_requests

    assert base_spec["public_row"] == off_spec["public_row"] == on_spec["public_row"]
    assert off_spec["environment"][SWITCH] == "off"
    assert on_spec["environment"][SWITCH] == "on"
    _assert_current_off_delivery(base_requests, off_requests, tmp_path / "off" / "run")
    assert any(PANEL in panel for panel in _deferred_panels(off_requests))
    assert all(PARTIAL_PANEL not in panel for panel in _deferred_panels(off_requests))
    _assert_switch_on(on_requests)
    # Within the current release the opt-in changes only the accurate panel
    # label, down to the physical bytes sent across all seven requests.
    assert [wire.replace(PARTIAL_PANEL.encode(), PANEL.encode()) for wire in on_requests] == off_requests

    base_metrics = _request_metrics(base_requests)
    off_metrics = _request_metrics(off_requests)
    on_metrics = _request_metrics(on_requests)
    metrics = {
        "base": base_metrics,
        "off": off_metrics,
        "on": on_metrics,
        "tokenize_calls": {"base": base_tokenize, "off": off_tokenize, "on": on_tokenize},
        "switch_extra_calls": int(on_metrics["calls"]) - int(off_metrics["calls"]),
        "switch_extra_bytes": int(on_metrics["total_bytes"]) - int(off_metrics["total_bytes"]),
        "switch_per_call_byte_delta": [
            len(on_request) - len(off_request)
            for on_request, off_request in zip(on_requests, off_requests)
        ],
    }
    with capsys.disabled():
        print("TRUTHFUL_READ_PANEL_METRICS " + json.dumps(metrics, sort_keys=True), file=sys.stderr)


@pytest.mark.parametrize("pageable", [True, False], ids=["pageable", "shipped-whole-source"])
def test_cli_request_builder_labels_partially_delivered_source(tmp_path, pageable):
    run, args = _run_inputs(tmp_path, ROOT, "on", 8080, pageable=pageable)
    # The child installs process-wide state. Isolate that state while keeping
    # runner and child together inside the socket-free test process.
    env = _run_environment(tmp_path, ROOT)
    if pageable:
        env[PAGEABLE_PROVIDER_SLOT] = "65536"
    result = subprocess.run(
        [sys.executable, "-B", __file__, *args], env=env,
        capture_output=True, text=True, check=False,
    )
    if not pageable:
        from _journal import measurement_blob

        assert result.returncode != 0 and not _wire_requests(run)
        terminal = json.loads((run / "engine-result.json").read_bytes())["result"]
        assert terminal["result"] == "BLOCKED"
        suspension = terminal["suspension"]
        assert suspension["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
        proof = suspension["proof"]
        wire = json.loads(measurement_blob(run, suspension["minimum_policy_candidate_ref"])).encode()
        assert proof["verified"] and proof["mandatory_only"]
        assert len(wire) == proof["mandatory_bytes"] == suspension["floor_bytes"]
        assert hashlib.sha256(wire).hexdigest() == proof["body_sha256"]
        assert proof["measured_tokens"] > proof["token_cap"] == PROMPT_BUDGET
        contents = [row.get("content") or "" for row in json.loads(wire)["messages"]]
        for path, original in _cli_files().items():
            assert any(text.startswith(f"[Current source: {path}]") and original in text
                       for text in contents)
        return
    assert result.returncode == 0, result.stdout + result.stderr
    spec = json.loads((run / "spec.json").read_text())
    assert spec["environment"][SWITCH] == "on"
    assert "STATEFRAME_EXISTENCE_ORACLE" not in spec["environment"]
    assert spec["environment"]["STATEFRAME_WORKING_SET_ALLOCATOR"] == "on"
    from _journal import measurement_events

    assert any(row.get("kind") == "context_verified" and row.get("source") == "slot"
               and row.get("value") == 65536 for row in measurement_events(run))
    _assert_switch_on(_wire_requests(run))


@pytest.mark.parametrize(("slot", "refusal"), [
    pytest.param("", "requires a live server slot of 65536 tokens; observed None", id="slot-unavailable"),
    pytest.param("32768", "the server's context slot holds 32,768 tokens; StateFrame needs 65,536 per slot.",
                 id="slot-undersized"),
])
def test_pageable_cli_refuses_unverified_context_before_provider_send(tmp_path, slot, refusal):
    run, args = _run_inputs(tmp_path, ROOT, "on", 8080, pageable=True)
    result = subprocess.run(
        [sys.executable, "-B", __file__, *args],
        env={**_run_environment(tmp_path, ROOT), PAGEABLE_PROVIDER_SLOT: slot},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2 and not _wire_requests(run)
    assert refusal in result.stderr, result.stdout + result.stderr


def _in_process_cli(args: list[str]) -> int:
    from stateframe import _child, cli, runner
    from stateframe.engine import kernel_test_isolation
    from stateframe.scripted_endpoint import make_handler
    import kernel_bounded_http
    import kernel_execution_policy as execution
    import kernel_provider_dialect
    from stateframe.engine import kernel_provider_dialect as runner_dialect

    def no_sockets(event, _arguments):
        if event in {"socket.__new__", "socket.connect", "socket.bind"}:
            raise PermissionError("unexpected socket in the in-process CLI test")

    sys.addaudithook(no_sockets)
    fixture_slot = os.environ.get(PAGEABLE_PROVIDER_SLOT)
    script = _script(slots=(int(fixture_slot),) if fixture_slot else ())
    handler_type = make_handler(script)
    received = []

    def exchange(url, body=None, headers=()):
        handler = object.__new__(handler_type)
        handler.path = urlsplit(url).path
        handler.headers = {"Content-Length": str(len(body or b"")), **dict(headers)}
        handler.rfile = BytesIO(body or b"")
        reply = []
        handler._send = lambda status, value: reply.extend((status, json.dumps(value).encode()))
        if body is None:
            handler.do_GET()
        else:
            handler.do_POST()
        if fixture_slot == "" and handler.path == "/props":
            # The endpoint identifies its dialect but has no reported capacity.
            payload = json.loads(reply[1])
            payload["default_generation_settings"].pop("n_ctx")
            reply[1] = json.dumps(payload).encode()
        return reply

    def get_capacity_response(connection):
        return connection._frame_fixture_response

    def request_capacity(connection, method, path, *, headers):
        assert (connection.host, connection.port, method) == ("127.0.0.1", 8080, "GET")
        assert path in {"/slots", "/props"}
        status, raw = exchange(path, headers=headers.items())
        response = BytesIO(raw)
        response.status = status
        connection._frame_fixture_response = response

    def open_in_memory(_opener, request, *args, **kwargs):
        url = request.full_url
        status, raw = exchange(url, request.data, request.header_items())
        if status != 200:
            raise HTTPError(url, status, "scripted reply", {}, BytesIO(raw))

        class Response(BytesIO):
            def geturl(self):
                return url

        response = Response(raw)
        response.status = status
        return response

    def probe(_endpoint, _key, path, **kwargs):
        status, raw = exchange(path)
        return status, json.loads(raw)

    def provider(wire, endpoint, _key, **kwargs):
        status, raw = exchange(endpoint, wire)
        assert status == 200, raw
        received.append(wire)
        return raw

    def drive_child(run, _options, _printer):
        spec = json.loads((run / "spec.json").read_text())
        name = _child.RUNNER_HOME_IDENTITY_ENV
        os.environ[name] = spec["environment"][name]
        os.chdir(run)
        return _child.main([_child.__file__, str(run)])

    def startup_probe(python, code, **kwargs):
        return subprocess.check_output([python, "-I", "-B", "-c", code])

    def host_check(command, cwd, **kwargs):
        passed = (cwd / "pkg/value.py").read_text().startswith("VALUE = 2\n")
        return {"command": command, "passed": passed, "exit_code": int(not passed), "tail": ""}

    def child_check(command, cwd, **kwargs):
        check = host_check(command, cwd)
        verdict = "PASSED" if check["passed"] else "FAILED"
        completed = subprocess.CompletedProcess(
            command, check["exit_code"], f"tests/test_value.py::test_value {verdict}\n", "",
        )
        capabilities = execution.CapabilityReport(
            "Linux", "bwrap", True, True, True, True, True, True,
        )
        return execution.PolicyResult(completed, False, False, False, capabilities)

    # Stub transport and host containment. The normal CLI still builds the
    # task row, creates the child runtime, qualifies the wire, and records it.
    urllib.request.OpenerDirector.open = open_in_memory
    kernel_provider_dialect.bounded_json_probe = runner_dialect.bounded_json_probe = probe
    kernel_bounded_http.request_bytes = provider
    runner._startup_probe = startup_probe
    kernel_test_isolation.check_sandbox_exec_denial = lambda _path: None
    runner.run_test_cmd = host_check
    execution.run_sandboxed = child_check
    runner.drive = drive_child
    _child.watch_parent = lambda: None
    if fixture_slot is not None:
        # Route the real HTTP capacity probe over the same socket-free endpoint.
        http.client.HTTPConnection.request = request_capacity
        http.client.HTTPConnection.getresponse = get_capacity_response
    run = Path(args[args.index("--run-dir") + 1])
    status = cli.main(args)
    if status:
        if fixture_slot is not None:
            assert _wire_requests(run) == received
        trace = run / "child-traceback.txt"
        if trace.exists():
            print(trace.read_text(), file=sys.stderr)
        return status
    script.assert_consumed()
    assert _wire_requests(run) == received
    return status


def test_oracle_only_lists_paths_with_no_receipt_as_unattached(tmp_path, monkeypatch):
    import kernel_request_source_window as source_window

    source = tmp_path / "pkg/value.py"
    source.parent.mkdir(parents=True)
    content = "VALUE = 1\n"
    source.write_text(content, encoding="utf-8")
    (source.parent / "unread.py").write_text("OTHER = 1\n", encoding="utf-8")
    revision = "sha256:" + hashlib.sha256(content.encode("utf-8")).hexdigest()
    clipped_read = (
        f"[read page] path=pkg/value.py revision={revision} lines=1-1/1 "
        "requested=1-1 effective=lines:1-1@1:1 clip=max_chars chars=8 bytes=8 "
        "truncated=true decoded_with_replacement=false"
    )
    messages = [
        {"role": "user", "content": "Task"},
        {"role": "tool", "content": clipped_read, "turn": 1},
    ]
    monkeypatch.setenv("STATEFRAME_EXISTENCE_ORACLE", "on")
    monkeypatch.setenv(SWITCH, "on")

    source_window.upsert_deferred_source_notice(
        messages, ("pkg/value.py", "pkg/unread.py"), workspace_root=tmp_path,
    )
    text = "\n".join(str(message.get("content", "")) for message in messages)

    assert "were delivered but clipped" in text
    assert text.split(PANEL + "\n")[1] == "- pkg/unread.py"
    assert source_window.deferred_source_notice_paths(messages) == (
        ("pkg/value.py", "pkg/unread.py"),
    )


def test_stale_source_evidence_is_not_labeled_as_budget_eviction(monkeypatch):
    import kernel_request_diet as request_diet

    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.delenv("STATEFRAME_DIET_EVICT_DUPLICATED_ONLY", raising=False)
    messages = [{
        "role": "user",
        "content": "The current source is attached above.",
        "_framebuild_evidence_envelope": {
            "source_ref": "pkg/value.py",
            "source_revision": "sha256:current",
            "covered_intervals": [{"start_line": 1, "end_line": 2}],
        },
    }]
    request_diet._upsert_dropped_source_notice(messages, [
        {
            "path": "pkg/value.py", "start_line": 1, "end_line": 2,
            "revision": "sha256:budget", "reason": "budget_eviction",
        },
        {
            "path": "pkg/value.py", "start_line": 1, "end_line": 2,
            "revision": "sha256:stale", "reason": "stale_evidence",
        },
        {
            "path": "pkg/value.py", "start_line": 1, "end_line": 2,
            "revision": "sha256:old-revision", "reason": "stale_revision",
        },
    ])
    notice = "\n".join(str(message.get("content", "")) for message in messages)
    budget_header = "Ranges omitted by request budgeting:"
    stale_header = STALE_REASON
    stale_revision_header = "Source ranges excluded because their revision is stale:"
    budget_row = "pkg/value.py:1-2 revision=sha256:budget reason=budget_eviction"
    stale_row = "pkg/value.py:1-2 revision=sha256:stale reason=stale_evidence"
    stale_revision_row = (
        "pkg/value.py:1-2 revision=sha256:old-revision reason=stale_revision"
    )

    assert budget_header in notice
    assert stale_header in notice
    assert stale_revision_header in notice
    assert notice.index(budget_header) < notice.index(budget_row) < notice.index(stale_header)
    assert notice.index(stale_header) < notice.index(stale_row) < notice.index(stale_revision_header)
    assert notice.index(stale_revision_header) < notice.index(stale_revision_row)


if __name__ == "__main__":
    raise SystemExit(_in_process_cli(sys.argv[1:]))
