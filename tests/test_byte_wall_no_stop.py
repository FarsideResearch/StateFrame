"""Byte-wall and owner-admission recovery preserve advancing, revision-bound reads."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from fixtures.process_signals import signal_run_owned
from kernel_guaranteed_floor import iter_degraded_floors
from kernel_source_delivery import deliver_source
from kernel_working_set_live import read_admission_slot
from kernel_working_set_paging import iter_byte_wall_degraded_candidates
from kernel_working_set_prepare import Blocked, prepare_candidate
from kernel_working_set_proof import CertificateError, verify_certificate
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, make_handler, serve
from test_working_set_cutover import hook as hook
from test_working_set_prepare import snapshot
from tools.pinned_tree import pinned_tree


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

def _native_read(raw, **options):
    args = {"path": "wide.py", **options}
    page = deliver_source(raw, args["path"], 0, args=args)
    slot = read_admission_slot(page, path=args["path"], arguments=args, ordinal=1)
    schema = {"type": "object", "properties": {
        "path": {"type": "string"}, "cursor": {"type": "string"}, "symbol": {"type": "string"},
    }, "required": ["path"], "additionalProperties": False}
    frozen = snapshot(slot, byte_cap=2200, recovery_allowed=True,
                      recovery_owner_allowed=True, recovery_schema=json.dumps(schema).encode(),
                      current_revisions=((slot.identity.path, slot.identity.revision),))
    body = json.loads(frozen.fixed_body)
    call = {"id": "wide-read", "type": "function",
            "function": {"name": "read", "arguments": json.dumps(args)}}
    body["messages"].extend((
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": page.text},
    ))
    body["tools"] = [{"type": "function", "function": {"name": "read", "parameters": schema}}]
    return replace(frozen, fixed_body=json.dumps(body).encode()), page


def _captured_read(tmp_path, raw, **options):
    (tmp_path / "wide.py").write_bytes(raw)
    frozen, _ = _native_read(raw, **options)
    slot, = frozen.sources
    return replace(frozen, sources=(replace(slot, capture_ids=("capture",)),))


@pytest.mark.parametrize("mode", ["file", "symbol", "range", "open_cursor", "bounded_cursor"])
def test_native_degraded_cursor_preserves_original_scope(tmp_path, mode):
    before = b"# preface\n" * 150
    symbol = b"def wide():\n" + b"    value = 'inside the symbol'\n" * 63 + b"    return value\n"
    raw = before + symbol + b"# after the symbol\n" * 197
    options = {"file": {}, "symbol": {"symbol": "wide"},
               "range": {"start_line": 151, "end_line": 215},
               "open_cursor": {"start_line": 151},
               "bounded_cursor": {"start_line": 151, "end_line": 215}}[mode]
    start = 0 if mode == "file" else len(before)
    if mode.endswith("_cursor"):
        first = deliver_source(raw, "wide.py", 0, args={**options, "max_chars": 800})
        options = {"cursor": first.metadata["next_cursor"]}
        start = first.metadata["byte_end"]
    stop = len(raw) if mode in ("file", "open_cursor") else len(before) + len(symbol)
    frozen = _captured_read(tmp_path, raw, **options)
    assert isinstance(prepare_candidate(frozen), Blocked)
    page = next(candidate for candidate in iter_byte_wall_degraded_candidates(frozen, root=tmp_path)
                if len(candidate.wire) <= frozen.byte_cap)
    witness, = page.certificate.page_witnesses
    assert witness.byte_start == start < witness.byte_end < stop
    offset, cursor = witness.byte_end, witness.next_cursor
    while cursor is not None:
        continued = deliver_source(raw, "wide.py", 0, args={"cursor": cursor})
        assert continued.metadata["byte_start"] == offset < continued.metadata["byte_end"]
        offset, cursor = continued.metadata["byte_end"], continued.metadata["next_cursor"]
    assert offset == stop


@pytest.mark.parametrize("advisory", ["", "\nHost read advisory"])
def test_degraded_fresh_read_uses_one_native_carrier(tmp_path, advisory):
    frozen = _captured_read(tmp_path, b"unique line of source\n" * 412)
    body = json.loads(frozen.fixed_body)
    body["messages"][-1]["content"] += advisory
    frozen = replace(frozen, fixed_body=json.dumps(body).encode())
    page = next(iter_byte_wall_degraded_candidates(frozen, root=tmp_path))
    messages = json.loads(page.wire)["messages"]
    witness, = page.certificate.witnesses
    native = next(i for i, row in enumerate(messages) if row.get("tool_call_id") == "wide-read")
    assert messages[native]["content"].startswith("[Source read degraded for request size]")
    prefix = frozen.sources[0].payload.encode()[:page.certificate.page_witnesses[0].byte_end].decode()
    assert messages[native]["content"].endswith(prefix + advisory)
    assert [i for i, row in enumerate(messages) if prefix in (row.get("content") or "")] == [native]
    assert witness.message_index == native
    assert verify_certificate(page.wire, page.certificate)


@pytest.mark.parametrize("denied_by", ["owner", "schema"])
def test_uncallable_native_continuation_persists_suspension(
        tmp_path, monkeypatch, hook, denied_by):  # noqa: F811 -- injected fixture
    from kernel_working_set_live import prepare_live
    from kernel_working_set_state import WorkingSetState
    from kernel_working_set_stop import ReasonCode, WorkingSetSuspended

    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    frozen = _captured_read(tmp_path, b"x" * 8000)
    if denied_by == "owner":
        frozen = replace(frozen, recovery_owner_allowed=False)
    else:
        body = json.loads(frozen.fixed_body)
        del body["tools"][0]["function"]["parameters"]["properties"]["cursor"]
        frozen = replace(frozen, fixed_body=json.dumps(body).encode())
    _, capture, runtime, body = hook
    capture._transport_byte_ceiling = frozen.byte_cap
    monkeypatch.setattr("kernel_working_set_shadow.freeze_shadow", lambda *a, **kw: frozen)
    with pytest.raises(WorkingSetSuspended) as stopped:
        prepare_live(capture, runtime, body, dialect="llama.cpp", reasoning_mode="off")
    suspension = stopped.value.suspension
    assert suspension.reason_code is ReasonCode.NO_PROGRESS
    assert suspension.preparation_reason is ReasonCode.FLOOR_INFEASIBLE
    assert suspension.proof is not None
    suspension.proof.validate()
    restored = WorkingSetState.from_checkpoint(runtime.working_set_state.checkpoint())
    assert restored.suspension.document() == stopped.value.suspension.document()


def test_over_cap_fresh_read_keeps_native_call_and_exact_continuation(monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    raw = ("text = " + repr('A💡"\\B' * 1400) + "\n").encode()
    frozen, original = _native_read(raw, max_chars=12_000)
    assert isinstance(prepare_candidate(frozen), Blocked)
    candidate = next(page for page in iter_degraded_floors(frozen, {"wide.py": raw})
                     if len(page.wire) <= frozen.byte_cap)
    assert verify_certificate(candidate.wire, candidate.certificate)
    witness, = candidate.certificate.page_witnesses
    assert witness.byte_start == 0
    assert witness.payload_sha256 == hashlib.sha256(raw[:witness.byte_end]).hexdigest()
    messages = json.loads(candidate.wire)["messages"]
    replies = [row for row in messages if row["role"] == "tool"]
    assert [row["tool_call_id"] for row in replies] == ["wide-read"]
    assert replies[0]["content"].startswith("[Source read degraded for request size]")
    assert original.content not in replies[0]["content"]
    continued = deliver_source(raw, "wide.py", 0, args={"cursor": witness.next_cursor})
    assert continued.metadata["byte_start"] == witness.byte_end
    with pytest.raises(CertificateError):
        verify_certificate(candidate.wire.replace(b"wide-read", b"fake-read"), candidate.certificate)


def test_floor_requires_same_revision_and_callable_cursor(monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    raw = b"x" * 8000 + b"\n"
    frozen, _ = _native_read(raw, max_chars=12_000)
    assert not list(iter_degraded_floors(frozen, {"wide.py": b"y" + raw[1:]}))
    unauthorized = replace(frozen, recovery_owner_allowed=False)
    assert not list(iter_degraded_floors(unauthorized, {"wide.py": raw}))


def test_degraded_symbol_cursor_reaches_end_of_symbol(monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    symbol = (b"def wide():\n" + (b"    value = '" + b"x" * 85 + b"'\n") * 170
              + b"    return value\n")
    prefix = b"# Before the symbol\n"
    raw = prefix + symbol + b"\ndef neighbor():\n    return 2\n"
    frozen, original = _native_read(raw, symbol="wide")
    assert original.metadata["shown_end_line"] < original.metadata["scope_end_line"]
    assert isinstance(prepare_candidate(frozen), Blocked)
    prepared = next(page for page in iter_degraded_floors(frozen, {"wide.py": raw})
                    if len(page.wire) <= frozen.byte_cap)
    assert verify_certificate(prepared.wire, prepared.certificate)
    witness, = prepared.certificate.page_witnesses
    assert witness.byte_start == len(prefix)
    offset, cursor = witness.byte_end, witness.next_cursor
    while cursor is not None:
        page = deliver_source(raw, "wide.py", 0, args={"cursor": cursor})
        assert page.result_class == "OK"
        assert page.metadata["byte_start"] == offset < page.metadata["byte_end"]
        offset, cursor = page.metadata["byte_end"], page.metadata["next_cursor"]
    assert offset == len(prefix) + len(symbol)


@pytest.mark.parametrize(("wall", "recovery"), [
    pytest.param("none", "on", id="none"), pytest.param("bytes", "on", id="bytes"),
    pytest.param("tokens", "on", id="tokens"), pytest.param("none", "off", id="none-ordinary"),
    pytest.param("bytes", "off", id="bytes-ordinary"), pytest.param("tokens", "off", id="tokens-ordinary"),
])
def test_live_byte_wall_switch_only_changes_over_cap_wire(tmp_path, monkeypatch, wall, recovery):
    from kernel_completion_owner import establish_lean_request_action_contract
    from kernel_final_wire_allocation import build_qualified_request
    from kernel_read_receipts import capture_read
    from kernel_request_diet import RequestTokenMeter
    from kernel_request_evidence_closure import SpanNeed
    from kernel_request_seal import OwnerPresentation
    from kernel_stateframe_framefit5 import _serialize_state_message, _state_payload
    from kernel_working_set_state import observe_response, observe_submission
    from kernel_working_set_stop import WorkingSetSuspended
    from test_a9_paging import _context

    raw = ("text = " + repr('A💡"\\B' * 1400) + "\n").encode()
    native, page = _native_read(raw, max_chars=12_000)
    args = {"path": "wide.py", "max_chars": 12_000}
    byte_cap = 8000 if wall == "bytes" else 64_000
    monkeypatch.setenv("STATEFRAME_A9_BYTE_WALL_RECOVERY", recovery)
    monkeypatch.setenv("STATEFRAME_HERO_SOURCE_EVIDENCE", "off")

    def seal(mode):
        root = tmp_path / mode
        root.mkdir()
        (root / "wide.py").write_bytes(raw)
        capture, runtime, body, tools, _ = _context(
            root, monkeypatch, "Review wide.py.", ("wide.py",), stub_admission_measure=False)
        capture._framefit5_task_message = body["messages"][1]
        payload, state = _state_payload(body["messages"][2])
        state["framefit5"]["task"]["sha256"] = hashlib.sha256(body["messages"][1]["content"].encode()).hexdigest()
        body["messages"][2]["content"] = _serialize_state_message(payload)
        monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", mode)
        monkeypatch.setattr("kernel_request_budget.HARD_MAX_REQUEST_BYTES", byte_cap)
        monkeypatch.setattr("kernel_read_admission.request_byte_cap", lambda: byte_cap)
        capture._transport_byte_ceiling = byte_cap
        runtime.target = root / "wide.py"
        capture_read(runtime, path="wide.py", metadata=page.metadata, payload=page.content,
                     original_page=page.text, source="disk", arguments=args)
        unit = SpanNeed("wide.py", 1, 1, "read", "admitted range", 0).as_dict()
        unit["unit_handle"] = "admitted:wide.py:1-1"
        runtime._request_source_closure.update(units=[unit],
                                              source_contents={"wide.py": raw.decode()})
        capture._request_source_closure_override = runtime._request_source_closure
        body["messages"][-1:-1] = json.loads(native.fixed_body)["messages"][-2:]
        capture.request_action_contract = establish_lean_request_action_contract(
            runtime, body["messages"], tools, request_id=capture.request_id)
        capture.owner_presentation = OwnerPresentation.capture(
            runtime, capture.request_action_contract, body["messages"])
        def tokenize(content):
            count = 40_000 if wall == "tokens" and content.count("A") >= 1400 else 20
            return [1] * count

        meter = RequestTokenMeter(tokenizer=tokenize, template_overhead_tokens=0)
        meter.bind_request(capture.request_id, capture.request_id)
        runtime._request_token_meter = meter
        qualified = build_qualified_request(capture, runtime, body, endpoint="http://local/v1", key="")
        return qualified, capture, runtime

    if wall == "none":
        assert seal("on")[0].wire == seal("off")[0].wire
        return
    if recovery == "on":
        # This policy requires an explicit omission receipt, which cannot fit
        # under the same cap unless its byte-wall page witness is enabled.
        with pytest.raises(WorkingSetSuspended) as stopped:
            seal("off")
        limit = "serialized_bytes" if wall == "bytes" else "prompt_tokens"
        assert limit in stopped.value.suspension.violated_limits
        assert stopped.value.suspension.proof is None
    else:
        # The ordinary policy can seal a revision-bound read directly without
        # invoking the exact byte-wall route or adding its second notice.
        from kernel_working_set_recovery import degradation_arguments

        ordinary, capture, _ = seal("off")
        certificate = capture._working_set_certificate
        assert verify_certificate(ordinary.wire, certificate)
        assert len(ordinary.wire) <= byte_cap
        assert ordinary.measurement.prompt_tokens <= ordinary.measurement.max_prompt_tokens
        assert not certificate.page_witnesses and not certificate.snapshot.byte_wall_degraded_slots
        slot, = certificate.snapshot.sources
        assert dict(certificate.assignment)[slot.key] == "DEGRADED"
        prefix = dict(certificate.snapshot.degrade_excerpts)[slot.key]
        continuation = degradation_arguments(certificate.snapshot, slot)
        continued = deliver_source(raw, "wide.py", 0, args=continuation)
        assert continued.metadata["byte_start"] == len(slot.payload[:prefix].encode()) > 0
        assert continued.metadata["revision"] == slot.identity.revision
    qualified, capture, runtime = seal("on")
    assert len(qualified.wire) <= byte_cap
    assert capture._working_set_recovery_exact
    witness, = capture._working_set_certificate.page_witnesses
    assert witness.byte_start == 0 < witness.byte_end < len(raw) and witness.next_cursor
    assert b"[Source read degraded for request size]" in qualified.wire
    observe_submission(runtime, capture, qualified.wire, transport_attempt_id="attempt")
    obligation, = runtime.working_set_state.active_obligations()
    assert obligation.state == "DUE"
    observe_response(runtime, capture, response_id="accepted", disposition="accepted",
                     transport_attempt_id="attempt")
    assert obligation.state == "DEGRADED"
    restored = type(runtime.working_set_state).from_checkpoint(runtime.working_set_state.checkpoint())
    assert restored.active_obligations()[0].state == "DEGRADED"


def test_release_switch_defaults_off_for_the_allocator():
    from kernel_working_set_exact import byte_wall_degrade_enabled

    env = {"STATEFRAME_WORKING_SET_ALLOCATOR": "on"}
    assert not byte_wall_degrade_enabled(env)
    assert not byte_wall_degrade_enabled({**env, "STATEFRAME_BYTE_WALL_DEGRADE": "off"})
    assert byte_wall_degrade_enabled({**env, "STATEFRAME_BYTE_WALL_DEGRADE": "on"})
    assert not byte_wall_degrade_enabled({})


def test_runner_forwards_shell_degrade_override(monkeypatch):
    from kernel_working_set_exact import degrade_enabled

    from stateframe.runner import ignored_shell_settings, resolve_opt_in_switches

    name = "STATEFRAME_BYTE_WALL_DEGRADE"
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv(name, "off")
    overrides = resolve_opt_in_switches()
    assert overrides.get(name) == "off"
    assert name not in ignored_shell_settings()
    assert not degrade_enabled(overrides)


ROOT = Path(__file__).resolve().parents[1]


PRE_BYTE_WALL_RELEASE = "8074b41738d12737df5ae4d3fe840bffbfbefe0c"
HERO_OFF_BASELINE = "626a0150d3556d3422a5cde8006490e95862bcb6"  # public 0.10.9
# The pinned wires predate the menu and guidance defaults (e983e662, 51c2ce32),
# truthful read panels (c10dfb44), and the notice delivery fixes (ecfba4c5, 0.12.0 changelog).
HISTORICAL_WIRE_SWITCHES = dict.fromkeys((
    "STATEFRAME_MENU_AVAILABILITY_TAIL",
    "STATEFRAME_OBLIGATIONS_GUIDANCE_GATE",
    "STATEFRAME_TRUTHFUL_READ_PANELS",
    "STATEFRAME_DETREASON_FRONT_DOOR",
    "STATEFRAME_DETREASON_SUFFICIENCY",
    "STATEFRAME_JIT_CLEARING_LINES",
), "off")
# The original comparison at c37ddf28a802528455988f833cd4f8a6513eefe0
# produced these same two complete endpoint requests.
HERO_OFF_CHAIN_WIRES = (
    "b45e62ccf18f679e852b1090ff8a4ee8e7f1f08b6a1dc547d30ded6c4f8abc23",
    "40db7ba339c547f574721775f0f5ca6fb084a9dc0fbbdc1ec69462b0d0824911",
)


BYTE_CAP = 82_026


OLD = "return subtotal"


NEW = "return subtotal + 1"


MODULES = tuple(f"module_{i}.py" for i in range(10))


def read(path="sample.py", **arguments):
    return {"tool": "read", "arguments": {"path": path, **arguments}}


DONE = {"tool": "done", "arguments": {"summary": "Reviewed the requested modules."}}


class Provider(Script):
    def __init__(self, steps, interrupt_at, *, exact):
        super().__init__({"model": "scripted", "steps": steps,
                          "tokenize": {"mode": "ok"} if exact else {}})
        self.interrupt_at = interrupt_at
        self.waiting = threading.Event()
        self.release = threading.Event()

    def next_call(self, offered):
        if self.position == self.interrupt_at and not self.waiting.is_set():
            self.waiting.set()
            if not self.release.wait(scaled(90)):
                raise ScriptStepUnavailable("Interrupted request was never released")
            raise ScriptStepUnavailable("Provider response interrupted")
        step = super().next_call(offered)
        if step["arguments"].get("path") == "@task":
            for message in self.requests[-1]["messages"]:
                if match := re.search(r'read\(path="(@stateframe-task-[a-f0-9]{64})"\)',
                                      str(message.get("content", ""))):
                    return read(match[1])
            return read(MODULES[0], end_line=1)
        return step


def _serve(provider, *, dense_tokens):
    if not dense_tokens:
        return serve(provider)

    class DenseTokenizer(make_handler(provider)):
        def _tokenize(self, raw):
            text = json.loads(raw)["content"]
            # One-character tokens stress admission independently of the JSON byte proxy.
            self._send(200, {"tokens": list(range(max(1, len(text))))})

    server = ThreadingHTTPServer(("127.0.0.1", 0), DenseTokenizer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _wait_for_engine_unlock(run: Path, deadline: float) -> None:
    from stateframe.resume import ENGINE_LOCK, _lock_holder

    while (holder := _lock_holder(run / ENGINE_LOCK)) is not None:
        if time.monotonic() >= deadline:
            pytest.fail(f"Engine {holder} still holds the interrupted run lock")
        time.sleep(0.05)


def test_interrupted_run_waits_for_its_engine_lock(tmp_path, monkeypatch):
    import fcntl
    from stateframe.resume import ENGINE_LOCK

    with (tmp_path / ENGINE_LOCK).open("w") as handle:
        handle.write(str(os.getpid()))
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(pytest.fail.Exception, match=f"Engine {os.getpid()} still holds"):
            _wait_for_engine_unlock(tmp_path, time.monotonic())
        monkeypatch.setattr(time, "sleep", lambda _: fcntl.flock(handle, fcntl.LOCK_UN))
        _wait_for_engine_unlock(tmp_path, time.monotonic() + 5)


def _interrupt(command, env, run, provider, *, timeout):
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as process:
        try:
            deadline = time.monotonic() + timeout
            def reached_interruption():
                if provider.interrupt_at >= 0:
                    return provider.waiting.wait(0.05)
                log = run / "engine.log"
                return log.is_file() and '"kind":"engine_start"' in log.read_text()

            while not reached_interruption():
                if process.poll() is not None:
                    try:
                        output, error = process.communicate(timeout=30)
                    except subprocess.TimeoutExpired:
                        pytest.fail(f"Process output did not close before interruption at send "
                                    f"{provider.interrupt_at + 1}")
                    pytest.fail(f"Stopped before interruption at send {provider.interrupt_at + 1}"
                                f"\n{output}\n{error}")
                assert time.monotonic() < deadline, "Run did not reach interruption"
                if provider.interrupt_at < 0:
                    time.sleep(0.05)
            signal_run_owned(run, process, signal.SIGKILL, deadline=deadline,
                             what="byte-wall interruption", group=True,
                             require_checkpoint_saved=provider.interrupt_at > 0)
            process.communicate(timeout=30)
            # The engine watches its parent from a separate session. Keep the
            # pending provider reply blocked until the engine releases this run.
            _wait_for_engine_unlock(run, time.monotonic() + scaled(15))
        finally:
            provider.release.set()
            if process.poll() is None:
                signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic() + 30,
                                 what="byte-wall test cleanup", group=True,
                                 require_checkpoint_saved=False)
                process.communicate(timeout=30)


def _complete(command, env, run, *, timeout):
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as process:
        try:
            return process.communicate(timeout=timeout)
        finally:
            if process.poll() is None:
                signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic() + 30,
                                 what="byte-wall test deadline", group=True,
                                 require_checkpoint_saved=False)
                process.communicate(timeout=30)


def _run(tmp_path, sources, task, steps, *, budget=None, interrupt_at=None, engine=ROOT,
         dense_tokens=False, exact=True, target=None, flags=(), min_turns=0,
         whole_source=False, hero_off=False, without_hero_visible_switches=False, switches=None):
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    for name, source in sources.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("STATEFRAME_", "REACT_"))}
    env.pop("LLAMA_CPP_TOKENIZE_URL", None)
    isolated_home = isolated_stateframe_home()
    env.update(HOME=isolated_home, STATEFRAME_HOME=isolated_home,
               PYTHONPATH=str(engine / "src"), PYTHONHASHSEED="0")
    if not whole_source:
        # These scenarios exercise paging in workspaces that exceed the whole-source floor.
        env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    if hero_off or without_hero_visible_switches or switches:
        from _hero_profile import disable_hero_profile, remove_hero_visible_switches

        profile = json.loads((Path(engine) / "src/stateframe/profiles/r2hc3.json").read_text())
        if hero_off:
            disable_hero_profile(profile)
        elif without_hero_visible_switches:
            remove_hero_visible_switches(profile)
        profile["switches"].update(switches or {})
        profile_path = tmp_path / "stitch-test-profile.json"
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        flags = (*flags, "--profile", str(profile_path))
    if budget is not None:
        env["STATEFRAME_PROMPT_BUDGET"] = str(budget)
    run = tmp_path / "run"
    provider = Provider(steps, interrupt_at, exact=exact)
    server = _serve(provider, dense_tokens=dense_tokens)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    common = ["--profile", "r2hc3", "--endpoint", endpoint, "--quiet", "--json"]
    command = [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", task,
               "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
               "--max-turns", str(max(min_turns, len(steps))), "--no-run-env", *common, *flags]
    if target is not None:
        command.extend(["--target", target])
    timeout = scaled(1200 if len(steps) >= 12 else 900)
    try:
        if interrupt_at is not None:
            _interrupt(command, env, run, provider, timeout=timeout)
            command = [sys.executable, "-m", "stateframe", "resume", str(run),
                       "--keep-checkpoints", *_resume_args(common)]
        output, error = _complete(command, env, run, timeout=timeout)
    finally:
        server.shutdown()
        server.server_close()
    assert output.strip(), error
    summary = json.loads(output)
    assert "engine_terminal" in summary, (summary, error)
    wires = tuple(p.read_bytes() for p in sorted((run / "wire").glob("*.request.json")))
    return summary, wires, provider, error


def _python_project(method_count=72):
    sources = {}
    for i, path in enumerate(MODULES):
        methods = "".join(
            f"\n\ndef policy_{i}_{j}(value: int) -> int:\n"
            f'    """Apply rule {j} for dispatch component {i}."""\n'
            f"    return min(value + {j}, 100)\n"
            for j in range(method_count))
        sources[path] = f"DEFAULT = {i}\n" + methods
    task = ("Review dispatch policy and retain the existing public interfaces.\n"
            + "\n".join(f"Inspect `{path}` and review `policy_{i}_20` and `policy_{i}_45`."
                        for i, path in enumerate(MODULES))
            + "\n" + ("The dispatch workflow applies the active workspace policy. "
                       "Keep ceilings compatible with stored requests.\n") * 78)
    return sources, task


def _scenario(name):
    sources, task = _python_project()
    if name == "S1":
        return sources, task, [read("@task"), DONE], None, 0
    if name == "S2":
        sources = {"sample.py": "TARGET = 1\n" + "# " + "x" * 94_000 + "\n"}
        return sources, "Change `TARGET = 1` to `TARGET = 2` in `sample.py`.", [
            read("sample.py", max_chars=2000), DONE], None, 0
    if name == "S3":
        sources, _ = _python_project(method_count=192)
        reads = [read(path, start_line=119, end_line=355, max_chars=5000) for path in MODULES[:8]]
        task = "Inspect the dispatch policy in " + ", ".join(f"`{path}`" for path in MODULES[:8]) + "."
        return sources, task, [
            {**reads[0], "also": reads[1:]}, read(MODULES[0], end_line=1), DONE], 12000, 1
    if name == "S4":
        reads = [read(path, start_line=90, end_line=270, max_chars=8000) for path in MODULES[:4]]
        return sources, task, [{**reads[0], "also": reads[1:]}, DONE], None, 1
    if name == "S5":
        task += "\n" + ("Keep existing queued requests compatible with policy changes.\n" * 940)
        return sources, task, [read(MODULES[0], end_line=1), DONE], None, 0
    raise AssertionError(name)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("name", ["S1", "S2", "S3", "S4", "S5"])
@pytest.mark.parametrize("resume", [False, True], ids=["plain", "resume"])
def test_model_can_act(tmp_path, name, resume):
    sources, task, steps, budget, interruption = _scenario(name)
    summary, wires, provider, stderr = _run(
        tmp_path, sources, task, steps, budget=budget,
        interrupt_at=interruption if resume else None, dense_tokens=name == "S1")
    assert len(wires) >= len(steps), (summary.get("engine_terminal"), stderr)
    provider.assert_consumed()
    received = list(provider.requests)
    if resume:
        assert summary["resume"]["divergence"] is None
        assert summary["resume"]["recorded_exchanges"] == interruption
        assert received[interruption] == received.pop(interruption + 1)
    assert [json.loads(wire) for wire in wires] == received
    if name == "S1":
        assert b"[Task continuation]" in wires[0]
        assert b"[Task page]" in wires[1]
    elif name == "S5":
        assert len(wires[0]) > 82_026
        from _journal import measurement_events

        digest = "sha256:" + hashlib.sha256(wires[0]).hexdigest()
        assert any(
            row.get("kind") == "request_budget_final_wire" and row.get("body_sha256") == digest
            and row.get("status") == "READY" and row.get("measure_method") == "tokenize"
            and 0 < row["measurement"]["prompt_tokens"] <= 33_344
            for row in measurement_events(tmp_path / "run"))


@pytest.mark.host_sandbox
@pytest.mark.parametrize("interrupt_at", [None, 7], ids=["plain", "resume"])
def test_twelve_sends_with_reads_and_edit(tmp_path, interrupt_at):
    sources, task, first_steps, _, _ = _scenario("S4")
    edit = {"tool": "str_replace", "arguments": {
        "path": MODULES[0], "old_str": "DEFAULT = 0", "new_str": "DEFAULT = 42"}}
    steps = [first_steps[0]]
    steps.extend(read(path, start_line=50, end_line=60) for path in MODULES[1:])
    steps.extend([read(MODULES[0], start_line=1, end_line=3), edit, DONE])
    summary, wires, provider, stderr = _run(
        tmp_path, sources, task, steps, interrupt_at=interrupt_at)
    assert len(wires) >= 12, (summary.get("engine_terminal"), stderr)
    provider.assert_consumed()
    assert summary["succeeded"] is True, summary["engine_terminal"]
    if interrupt_at is not None:
        assert summary["resume"]["divergence"] is None
        assert summary["resume"]["recorded_exchanges"] == interrupt_at
    assert (tmp_path / "run" / "workspace" / MODULES[0]).read_text().startswith("DEFAULT = 42\n")


@pytest.mark.host_sandbox
def test_unfit_mandatory_floor_is_proven(tmp_path):
    summary, wires, provider, _ = _run(
        tmp_path, {"sample.py": "VALUE = 1\n"}, "Inspect sample.py.", [DONE],
        budget=128, whole_source=True)
    assert not wires and not provider.requests
    from _journal import measurement_journal_paths
    from kernel_measurement import _read_journal_blob
    from kernel_working_set_stop import Suspension

    suspension = Suspension.from_document(summary["engine_terminal"]["suspension"])
    assert suspension.proof is not None
    suspension.proof.validate()
    journal, = measurement_journal_paths(tmp_path / "run")
    wire = json.loads(_read_journal_blob(journal, suspension.minimum_policy_candidate_ref)).encode()
    proof = suspension.proof
    assert len(wire) == proof.mandatory_bytes
    assert hashlib.sha256(wire).hexdigest() == proof.body_sha256


def test_hero_off_profile_keeps_chain_allocator_enabled():
    from _hero_profile import disable_hero_profile

    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
    disable_hero_profile(profile)

    assert profile["switches"]["STATEFRAME_WORKING_SET_ALLOCATOR"] == "on"


@pytest.mark.host_sandbox
def test_fitting_request_matches_chain_base_with_hero_off(tmp_path, tmp_path_factory):
    baseline = pinned_tree(HERO_OFF_BASELINE, tmp_path_factory)
    sources = {"sample.py": "VALUE = 1\n"}
    steps = [read("sample.py", end_line=1), DONE]
    head_path = tmp_path / "head"
    head_path.mkdir()
    current_path = tmp_path / "current"
    current_path.mkdir()
    _, head, head_provider, _ = _run(
        head_path, sources, "Inspect sample.py.", steps, engine=baseline,
        hero_off=True, whole_source=True)
    _, current, current_provider, _ = _run(
        current_path, sources, "Inspect sample.py.", steps, hero_off=True, switches=HISTORICAL_WIRE_SWITCHES)
    head_provider.assert_consumed()
    current_provider.assert_consumed()
    assert tuple(hashlib.sha256(wire).hexdigest() for wire in head) == HERO_OFF_CHAIN_WIRES
    if current != head:
        changes = []
        for request_index, (baseline_wire, current_wire) in enumerate(zip(head, current), 1):
            if baseline_wire == current_wire:
                continue
            baseline_body = json.loads(baseline_wire)
            current_body = json.loads(current_wire)
            changes.append(
                f"request {request_index}: baseline={len(baseline_wire)} bytes, "
                f"current={len(current_wire)} bytes")
            for message_index, (baseline_message, current_message) in enumerate(
                    zip(baseline_body.get("messages", ()), current_body.get("messages", ())), 1):
                if baseline_message != current_message:
                    changes.append(
                        f"message {message_index}: baseline={str(baseline_message)[:320]!r}, "
                        f"current={str(current_message)[:320]!r}")
        pytest.fail("HERO-off request bytes differ from the chain baseline:\n" + "\n".join(changes))


@pytest.mark.host_sandbox
def test_missing_wire_source_cannot_be_used_as_edit_evidence(tmp_path):
    from types import SimpleNamespace

    from kernel_request_evidence_closure import build_source_closure
    from kernel_wire_truth_gate import evaluate_wire
    from probes.react_repair import _admit_sent_edit

    path = "target.py"
    source = "VALUE = 23\n"
    (tmp_path / path).write_text(source, encoding="utf-8")
    plan = build_source_closure(
        tmp_path, [path], "Change VALUE in target.py.", target_path=path).as_dict()
    plan["workspace_authorization"] = {"scope": "fixture", "generation": "fixture"}
    body = {"messages": [{
        "role": "user", "content": f"Task: change {path} at {plan['revisions'][path]}."
    }], "tools": []}
    result = evaluate_wire(json.dumps(body).encode(), {
        "source_plan": plan, "decision_request": True,
    })
    assert "source_delivery_incomplete" in result.failed
    prepared = SimpleNamespace(capture=SimpleNamespace(qualified_request=SimpleNamespace(body=body)))
    allowed, _, _ = _admit_sent_edit(prepared, path=path, source=source.encode())
    assert not allowed


@pytest.mark.host_sandbox
def test_exact_verified_deferral_survives_an_earlier_unit_revision(tmp_path):
    from probes.react_repair import _admit_sent_edit
    from types import SimpleNamespace
    from kernel_completion_owner import _registry_schemas
    from kernel_request_evidence_closure import build_source_closure
    from kernel_request_source_window import (
        _render_truthful_deferred_source_notice, verify_final_source_delivery,
    )
    from kernel_wire_truth_gate import _bound_source_delivery_paths, evaluate_wire

    path = "target.py"
    (tmp_path / path).write_text("VALUE = 23\n", encoding="utf-8")
    plan = build_source_closure(
        tmp_path, [path], "Change VALUE in target.py.", target_path=path).as_dict()
    plan["workspace_authorization"] = {"scope": "fixture", "generation": "fixture"}
    plan["deferred_paths"] = [path]
    for index, unit in enumerate(plan["units"]):
        unit["unit_handle"] = f"target:{index}"
    body = {
        "messages": [{"role": "user", "content": _render_truthful_deferred_source_notice([path])}],
        "tools": [{"type": "function", "function": {
            "name": "read", "parameters": dict(_registry_schemas())["read"],
        }}],
    }
    wire = json.dumps(body).encode()
    receipt = verify_final_source_delivery(plan, body["messages"], payload=wire)
    assert receipt["deferred_paths"] == [path]
    plan["units"][0]["revision"] = "sha256:" + "a" * 64
    context = {"source_plan": plan, "budget_verdict": {"source_delivery": receipt},
               "decision_request": True}
    assert _bound_source_delivery_paths(body["messages"], context, wire, plan) == (set(), {path})
    assert "source_delivery_incomplete" not in evaluate_wire(wire, context).failed
    # A stale revision gets no delivered-source credit and no edit authority.
    required = {**context, "required_source_units": [{"path": path, "body": "VALUE = 23"}]}
    assert "source_body_missing_or_blank:0" in evaluate_wire(wire, required).failed
    prepared = SimpleNamespace(capture=SimpleNamespace(qualified_request=SimpleNamespace(body=body)))
    assert not _admit_sent_edit(prepared, path=path, source=b"VALUE = 23\n")[0]
    # Rewriting the claimed current revision also invalidates the route receipt.
    changed = {**plan, "revisions": {path: "sha256:" + "b" * 64}}
    assert _bound_source_delivery_paths(body["messages"], context, wire, changed) is None
    # The original proof must not survive removal of the page route.
    body["tools"] = []
    assert "source_delivery_incomplete" in evaluate_wire(json.dumps(body).encode(), context).failed


@pytest.mark.host_sandbox
def test_repeated_source_replan_enters_floor_before_transport(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from kernel_frame_optional_allocation import FrameAllocationReplanNeeded
    from kernel_measurement import RequestCapture

    monkeypatch.setattr("kernel_read_receipts.enabled", lambda: True)
    capture = RequestCapture(Mock(task_id="source-replan", request_records=Mock(return_value=[])),
                             1, "snapshot")
    capture._qualified_adapter = "loopback"
    capture._source_replan_attempted = True
    monkeypatch.setattr(capture, "_send_once", Mock(return_value={"sent": True}))
    body = {"messages": [], "tools": []}
    state = SimpleNamespace(runtime=object(), side_call_contract=None, submitted=False,
                            authoritative_body=body, endpoint="http://127.0.0.1/v1", key="",
                            deadline=None, required=True, transport_attempt_limit=None,
                            journal_timeouts=False)
    assert capture._recover_source_revision_replan(
        FrameAllocationReplanNeeded("refresh"), state) == {"sent": True}
    assert capture._guaranteed_floor_requested
    assert capture._send_once.call_args.args[0] is body
    assert not capture._can_send_guaranteed_floor(state)


@pytest.mark.host_sandbox
def test_first_source_revision_change_propagates_for_fresh_preparation(monkeypatch):
    from types import SimpleNamespace

    import kernel_body_serialization_memo as serialization_memo
    import kernel_final_wire_allocation as allocation
    import kernel_read_receipts as read_receipts
    import kernel_request_kind as request_kind
    import kernel_stable_wire as stable_wire
    from kernel_frame_optional_allocation import FrameAllocationReplanNeeded

    monkeypatch.setattr(read_receipts, "enabled", lambda: True)
    monkeypatch.setattr(stable_wire, "require_allocator_compatibility", lambda _capture: None)
    monkeypatch.setattr(serialization_memo, "qualification_reuse_enabled", lambda: False)
    monkeypatch.setattr(request_kind, "classify", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(request_kind, "validate_adapter", lambda _capture: None)
    attempts = []
    journal_events = []

    def changed(*_args, **kwargs):
        attempts.append(kwargs.get("recovery"))
        raise FrameAllocationReplanNeeded("source revision changed")

    monkeypatch.setattr(allocation, "_build_qualified_request", changed)
    capture = SimpleNamespace(
        request_id="source-replan", qualified_request=None, _qualified_adapter="loopback",
        _guaranteed_floor_requested=False,
        journal=SimpleNamespace(emit=lambda *args, **kwargs: journal_events.append((args, kwargs))),
    )

    with pytest.raises(FrameAllocationReplanNeeded, match="source revision changed"):
        allocation.build_qualified_request(
            capture, object(), {"messages": []}, endpoint="http://127.0.0.1/v1", key="")

    assert attempts == ["normal"]
    assert journal_events == []


@pytest.mark.host_sandbox
def test_floor_task_page_is_bound_to_original_task():
    from types import SimpleNamespace

    from kernel_completion_owner import _registry_schemas
    from kernel_guaranteed_floor import _with_task_page, read_task_page
    from kernel_working_set_snapshot import PreparationSnapshot

    task = "Task: inspect the public interface.\n" * 100
    body = {"messages": [
        {"role": "system", "content": "System"},
        {"role": "user", "content": task},
        {"role": "user", "content": "[StateFrame]\n" + json.dumps({"state": {
            "objective": {"public_requirements": task},
            "framefit5": {"mode": "FRAME_ONLY",
                          "task": {"sha256": hashlib.sha256(task.encode()).hexdigest()}},
        }})},
    ]}
    schema = dict(_registry_schemas())["read"]
    body["tools"] = [{"type": "function", "function": {"name": "read", "parameters": schema}}]
    original = PreparationSnapshot(json.dumps(body).encode(), (), "request", 1, 82_026,
                                   recovery_schema=json.dumps(schema).encode())
    paged = _with_task_page(original, task)
    head, state = json.loads(paged.fixed_body)["messages"][1:]
    handle = re.search(r'read\(path="([^"]+)"\)', head["content"])[1]
    frame_task = json.loads(state["content"].split("\n", 1)[1])["state"]["framefit5"]["task"]
    assert frame_task["sha256"] == hashlib.sha256(head["content"].encode()).hexdigest()
    assert frame_task["original_sha256"] == hashlib.sha256(task.encode()).hexdigest()
    record = SimpleNamespace(wire=paged.fixed_body, body=json.loads(paged.fixed_body))
    capture = SimpleNamespace(_guaranteed_floor_used=True, _framefit5_task_message=body["messages"][1],
                              qualified_request=record)
    page = read_task_page(capture, {"path": handle, "start_line": 100, "end_line": 100})
    assert page.startswith("[Task page]")
    assert task.splitlines()[-1] in page
    assert read_task_page(capture, {"path": handle + "x"}) is None


@pytest.mark.host_sandbox
def test_oversized_site_remains_available_for_paging(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from kernel_stateframe_framefit5 import _next_sites

    source = "TARGET = 1\n# " + "x" * 94_000 + "\n"
    (tmp_path / "sample.py").write_text(source, encoding="utf-8")
    monkeypatch.setattr("kernel_read_receipts.enabled", lambda: True)
    monkeypatch.setattr("kernel_remaining_sites.remaining_site_inventory", lambda _: [
        {"path": "sample.py", "line": 1, "text": "TARGET = 1",
         "revision": "sha256:" + hashlib.sha256(source.encode()).hexdigest()},
    ])
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path))
    sites = _next_sites(runtime, {})
    assert len(sites) == 1
    assert sites[0]["current_bytes"] == "TARGET = 1\n"
    assert sites[0]["lines"] == {"start": 1, "end": 1, "total": 2}


@pytest.mark.host_sandbox
def test_floor_byte_proxy_requires_an_exact_count_to_expand():
    from kernel_guaranteed_floor import prepare_floor
    from kernel_working_set_prepare import Blocked, Measurement, PreparedCandidate
    from kernel_working_set_snapshot import PreparationSnapshot

    body = {"messages": [
        {"role": "system", "content": "system " * 2000},
        {"role": "user", "content": "Task: inspect sample.py"},
        {"role": "user", "content": '[StateFrame]\n{"state":{"framefit5":{}}}'},
    ], "tools": []}
    snapshot = PreparationSnapshot(json.dumps(body).encode(), (), "request", 1, 9800,
                                   prompt_limit=4000)
    def fit(method):
        return prepare_floor(snapshot, measure=lambda _: Measurement(3800, 3800, method),
                             exact_bytes=64000, qualifies=lambda _: True)

    exact = fit("tokenize")
    assert isinstance(exact, PreparedCandidate)
    assert snapshot.byte_cap < len(exact.wire) <= exact.cap
    offline = fit("calibrated_bytes")
    assert isinstance(offline, Blocked)
    assert offline.proof is not None
    offline.proof.validate()


@pytest.mark.host_sandbox
def test_restored_floor_meter_rebinds_live_tokenizer_credentials(monkeypatch):
    from kernel_request_diet import RequestTokenMeter

    endpoint = "http://127.0.0.1:9876/v1"
    meter = RequestTokenMeter(endpoint=endpoint, auth_key="old-key", generation_endpoint=endpoint)
    body = {"model": "scripted"}
    old_identity = meter.tokenizer_identity(body)
    # The checkpoint intentionally drops these two fields.
    del meter._tokenizer_auth_key
    del meter._generation_endpoint
    monkeypatch.setattr("kernel_request_diet.request_tokenizer_credentials",
                        lambda capture: ("new-key", endpoint))
    fresh = RequestTokenMeter(endpoint=endpoint, auth_key="new-key", generation_endpoint=endpoint)
    assert meter.tokenizer_identity(body) == fresh.tokenizer_identity(body)
    assert meter.tokenizer_identity(body) != old_identity


@pytest.mark.host_sandbox
def test_restored_routed_meter_does_not_use_parent_credentials(monkeypatch):
    from kernel_request_diet import RequestTokenMeter

    endpoint = "http://127.0.0.1:9876/v1"
    meter = RequestTokenMeter(endpoint=endpoint, route_allow_remote=False,
                              auth_key="routed-key", generation_endpoint=endpoint)
    del meter._tokenizer_auth_key
    del meter._generation_endpoint
    monkeypatch.setattr("kernel_request_diet.request_tokenizer_credentials",
                        lambda _: pytest.fail("Routed meter used parent credentials"))
    anonymous = RequestTokenMeter(endpoint=endpoint, route_allow_remote=False)
    assert meter.tokenizer_identity({"model": "scripted"}) == anonymous.tokenizer_identity(
        {"model": "scripted"})


def _edit(path="sample.py", old=OLD, new=NEW):
    return {"tool": "str_replace", "arguments": {"path": path, "old_str": old, "new_str": new}}


def _module_b(index, rows, width):
    return "".join(f"ROW_{line:03d} = {index} + {line}  # " + "example " * width + "\n"
                   for line in range(rows))


def _project_b():
    sources = {"sample.py": "def calculate(subtotal):\n    return subtotal\n"}
    sources.update({f"part{i}.py": "from sample import calculate\n" + _module_b(i, 45, 12)
                    for i in range(1, 10)})
    issue = ("Correct calculate in sample.py to add one to the subtotal. "
             "Review " + ", ".join(sources) + ".\n"
             + "The computed value is a subtotal for reconciliation with the original recorded order.\n" * 103)
    return sources, issue


def _assert_submitted_deferred_menus(run, wires):
    from _journal import measurement_events
    from kernel_request_source_window import deferred_source_notice_paths

    menus = {row.get("body_sha256"): row for attempt in (run, *run.glob("attempts/*"))
             for row in measurement_events(attempt)
             if row["kind"] == "boundary_recovery_final_source_menu_checked"}
    declared = {}
    for wire in wires:
        notices = deferred_source_notice_paths(json.loads(wire)["messages"])
        if notices:
            declared["sha256:" + hashlib.sha256(wire).hexdigest()] = {
                path for notice in notices for path in notice}
    assert declared and declared.keys() <= menus.keys()
    for digest, paths in declared.items():
        row = menus[digest]
        assert row["deferred_notice_present"] and row["read_available"]
        assert row["deferred_path_count"] == len(paths)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("resume", [False, True], ids=["plain", "resume"])
@pytest.mark.parametrize("scenario", ["S1", "S2", "S3", "S4", "S5"])
def test_model_can_act_with_attempt_b_inputs(tmp_path, scenario, resume):
    from _journal import measurement_events

    sources, issue = _project_b()
    steps = [read(start_line=1, end_line=2), _edit(), DONE]
    options = {}
    pause_at = -1
    review_note = "sample.py returns subtotal + 1"
    reviewed_edit = f"acc-1: met - {review_note}"
    if scenario == "S1":
        sources = {"sample.py": sources["sample.py"]}
        issue = ("Correct calculate in sample.py to add one to the subtotal. The following order "
                 "numbers are part of the report.\n" + "1234567890 " * 3_000)
        reviewed = {"tool": "done", "arguments": {"summary": (
            f"{reviewed_edit}\n"
            "acc-2: unmet - no report was produced\n"
            "acc-3: unmet - the order numbers were used only as input context"
        )}}
        steps.extend((reviewed, reviewed))
    elif scenario == "S2":
        sources = {"sample.py": "def calculate(subtotal):\n    return subtotal  # " + "x" * 94_000 + "\n"}
        issue = "Replace `return subtotal` with `return subtotal + 1` in sample.py."
        steps = [read(start_line=1, end_line=1), read(start_line=2, max_chars=2048)]
    elif scenario == "S3":
        sources = {"sample.py": sources["sample.py"], **{
            f"part{i}.py": _module_b(i, 50, 10) for i in range(1, 9)}}
        calls = [read(f"part{i}.py", start_line=1, end_line=50, max_chars=64000)
                 for i in range(1, 9)]
        steps.insert(0, {**calls[0], "also": calls[1:]})
        issue = "Correct the result in sample.py."
        options["budget"] = 12_000
        pause_at = 1
        steps.append({"tool": "done", "arguments": {"summary": reviewed_edit}})
    elif scenario == "S4":
        steps.insert(0, {**read("part1.py", start_line=1, end_line=45),
                         "also": [read(f"part{i}.py", start_line=1, end_line=45)
                                  for i in range(2, 7)]})
        steps[2:2] = [read(f"part{i}.py", start_line=1, end_line=4)
                      for i in range(1, 10)]
        pause_at = 1
    else:
        steps = [read(start_line=1, end_line=2), read(start_line=1, end_line=1)]
        # Unicode makes the serialized request large without making
        # the provider's decoded prompt equally expensive to tokenize.
        issue += "\nPrior issue context follows.\n" + "记录 " * 4_800
        assert BYTE_CAP < len(json.dumps(issue).encode()) + 17_000 < 110_000
    summary, wires, script, stderr = _run(
        tmp_path, sources, issue, steps, exact=scenario == "S5", target="sample.py",
        interrupt_at=pause_at if resume else None, min_turns=6, **options)
    run = tmp_path / "run"
    terminal = summary["engine_terminal"]
    assert len(wires) >= len(steps), (terminal, stderr)
    script.assert_consumed()
    requests = list(script.requests)
    if resume:
        assert summary["resume"]["divergence"] is None
        assert summary["resume"]["recorded_exchanges"] == max(pause_at, 0)
        if pause_at >= 0:
            assert requests[pause_at] == requests.pop(pause_at + 1)
    assert [json.loads(wire) for wire in wires] == requests
    if scenario in {"S1", "S3", "S4"}:
        assert len(wires) == len(steps) and terminal["result"] == "SUBMITTED", terminal
    else:
        assert terminal["result"] in {"SUBMITTED", "USER_LIMIT_REACHED", "TOOL_CALL_CAP"}, terminal
    if scenario in {"S1", "S3", "S4"}:
        assert NEW in (run / "workspace/sample.py").read_text()
    if scenario in {"S1", "S3"}:
        review = [row for row in measurement_events(run) if row["kind"] == "task_acceptance_review"]
        gaps = ["acc-2", "acc-3"] if scenario == "S1" else []
        phases = ["checklist", "marks", "submitted"] if gaps else ["checklist", "marks"]
        assert [row["phase"] for row in review] == phases
        checklist, marks, *reopened = review
        assert checklist["items"] == ["acc-1", *gaps]
        assert marks["marks"]["acc-1"] == {"met": True, "note": review_note}
        assert marks["reopened"] is bool(gaps) and marks["unmet"] == gaps
        if reopened:
            submitted, = reopened
            assert submitted["gap"] == gaps
            assert submitted["marks"] == marks["marks"]
    if scenario == "S3":
        events = list(measurement_events(run))
        admissions = [row for row in events if row["kind"] == "read_admission"]
        assert {f"part{i}.py" for i in range(1, 9)} <= {
            row["path"] for row in admissions
            if row["decision"] in {"FULL", "TRUNCATE", "DEGRADE_FOR_PREPARATION"}
        }
        assert any(row["decision"] == "DEGRADE_FOR_PREPARATION" for row in admissions)
        assert any(row["kind"] == "request_budget_final_wire" and row.get("status") == "READY"
                   and row.get("measure_method") == "calibrated_bytes"
                   and row["request_bytes"] <= row["max_request_bytes"]
                   and row["measured_prompt_tokens"] > row["max_prompt_tokens"] for row in events)
    if scenario == "S4":
        assert len(script.requests) >= 12
        _assert_submitted_deferred_menus(run, wires)
    if scenario == "S5":
        first_wire = (run / "wire/0001.request.json").read_bytes()
        assert len(first_wire) > BYTE_CAP
        receipt = next(row for row in measurement_events(run)
                       if row["kind"] == "request_budget_final_wire" and row.get("body_sha256")
                       == "sha256:" + hashlib.sha256(first_wire).hexdigest())
        assert receipt["measure_method"] == "tokenize"
        assert 0 < receipt["measured_prompt_tokens"] <= 33_344
        assert script.tokenize_calls > 0


@pytest.mark.host_sandbox
def test_truth_gate_rejects_missing_undeferred_source(tmp_path):
    from kernel_request_evidence_closure import build_source_closure
    from kernel_request_source_window import verify_final_source_delivery
    from kernel_wire_truth_gate import WireTruthBlocked, check_wire

    source = "VALUE = 1\n"
    (tmp_path / "sample.py").write_text(source)
    plan = build_source_closure(tmp_path, ("sample.py",), "Read sample.py.",
                                target_path="sample.py").as_dict()
    plan["workspace_authorization"] = {"scope": str(tmp_path), "generation": "0"}
    plan["source_contents"] = {"sample.py": source}
    body = {"messages": [{"role": "user", "content": "[Current source: sample.py]\n" + source}],
            "tools": [{"type": "function", "function": {"name": "read"}}]}
    full_wire = json.dumps(body).encode()
    receipt = verify_final_source_delivery(copy.deepcopy(plan), body["messages"], payload=full_wire)
    context = {"source_plan": plan, "budget_verdict": {"source_delivery": receipt}}
    check_wire(full_wire, context)
    body["messages"][0]["content"] = "[Current source: sample.py]\n"
    with pytest.raises(WireTruthBlocked) as blocked:
        check_wire(json.dumps(body).encode(), context)
    assert "source_delivery_incomplete" in blocked.value.failed


@pytest.mark.host_sandbox
def test_unseen_edit_preimage_is_refused(monkeypatch):
    from kernel_continuation_state import ContinuationError
    from test_working_set_native_authority import EDIT, _evicted_sources

    _, sources = _evicted_sources(monkeypatch, first=1, last=1)
    with pytest.raises(ContinuationError, match="anchor was not delivered"):
        sources.apply("str_replace", EDIT, 1, pending=True)


@pytest.mark.host_sandbox
def test_under_byte_cap_uses_bytes_during_tokenizer_outage():
    from kernel_working_set_prepare import Measurement, PreparedCandidate, prepare_candidate
    from test_working_set_prepare import snapshot, source

    candidate = snapshot(source("a"), byte_cap=3_000, prompt_limit=100)
    result = prepare_candidate(candidate, measure=lambda wire: Measurement(101, 0, "calibrated_bytes"))
    assert isinstance(result, PreparedCandidate)
    assert 0 < result.total_bytes <= candidate.byte_cap


@pytest.mark.host_sandbox
def test_read_admission_distinguishes_a_missing_meter_from_a_live_outage():
    from kernel_working_set_live import read_admission_floor
    from kernel_working_set_prepare import Measurement
    from test_working_set_prepare import snapshot, source

    candidate = snapshot(source("a"), byte_cap=3_000, prompt_limit=100)
    violations = []
    assert read_admission_floor(candidate, require_feasible=True, violations_out=violations) is None
    assert violations == ["serialized_bytes"]
    admitted = read_admission_floor(
        candidate, require_feasible=True,
        measure=lambda _: Measurement(101, 0, "calibrated_bytes"),
    )
    assert admitted is not None and len(admitted.wire) <= candidate.byte_cap


@pytest.mark.host_sandbox
def test_folding_read_fact_retires_its_optional_head():
    from kernel_stateframe_capacity import _omit_heads_for_retired_read
    from kernel_stateframe_headcarry import _panel

    revision = "sha256:" + "a" * 64
    fact = {"path": "module.py", "current_revision": revision, "read_revision": revision,
            "unchanged_since_read": True}
    panel = _panel([{"path": "module.py", "source_kind": "owed_read"}],
                   omitted_count=0, deduplicated_count=0, byte_budget=1_000)
    frame = {"read_facts": [fact], "headcarry": panel}
    _omit_heads_for_retired_read(frame, fact)
    assert frame["headcarry"] == panel
    frame["read_facts"].clear()
    _omit_heads_for_retired_read(frame, fact)
    assert frame["headcarry"]["heads"] == []
    assert frame["headcarry"]["omitted_count"] == 1


@pytest.mark.host_sandbox
def test_wire_truth_rejects_delivered_and_deferred_states_without_same_wire_witnesses(tmp_path):
    from kernel_request_evidence_closure import build_source_closure, source_revision
    from kernel_request_source_window import (
        _ensure_target_unit, render_deferred_source_notice, reserve_source_unit,
        verify_final_source_delivery,
    )
    from kernel_wire_truth_gate import WireTruthBlocked, check_wire
    from kernel_working_set_windows import render_frozen_span

    sources = {"sample.py": "VALUE = 1\nOTHER = 3\n", "part.py": "VALUE = 2\n"}
    for path, text in sources.items():
        (tmp_path / path).write_text(text)
    plan = build_source_closure(tmp_path, tuple(sources), "Read sample.py and part.py.",
                                target_path="sample.py").as_dict()
    plan["workspace_authorization"] = {"scope": str(tmp_path), "generation": "0"}
    plan["source_contents"] = sources
    plan["deferred_paths"] = list(sources)
    for path, text in sources.items():
        if not any(unit["path"] == path for unit in plan["units"]):
            reservation = reserve_source_unit(
                text, path=path, revision=source_revision(text), max_bytes=1, non_source_bytes=1000,
            )
            _ensure_target_unit(plan, path, reservation.as_dict())
    for unit in plan["units"]:
        if unit["path"] == "sample.py":
            unit.update(start_line=1, end_line=1)
    page, _ = render_frozen_span(
        {"path": "sample.py", "revision": source_revision(sources["sample.py"]), "total_lines": 2},
        {"start_line": 1, "end_line": 1}, "VALUE = 1\n",
    )
    body = {
        "messages": [
            {"role": "user", "content": page},
            {"role": "user", "content": render_deferred_source_notice(list(sources))},
        ],
        "tools": [{"type": "function", "function": {"name": "read"}}],
    }
    wire = json.dumps(body).encode()
    receipt = verify_final_source_delivery(copy.deepcopy(plan), body["messages"], payload=wire)
    assert receipt["deferred_paths"] == ["part.py"], receipt["proof_failures"]
    # Wire truth has the plan's revisions and source units. It can
    # consume the exact-wire receipt after the full source map is released.
    plan.pop("source_contents")
    context = {"source_plan": plan, "budget_verdict": {"source_delivery": receipt}}
    with pytest.raises(WireTruthBlocked) as blocked:
        check_wire(wire, context)
    assert "source_delivery_incomplete" in blocked.value.failed


@pytest.mark.host_sandbox
def test_oversized_site_does_not_claim_edit_visibility(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from kernel_stateframe_framefit5 import MAX_SITE_BYTES, _next_sites, _verify_next_site_bytes

    raw = "VISIBLE = 1\nHIDDEN = " + "9" * MAX_SITE_BYTES + "\n"
    (tmp_path / "sample.py").write_text(raw)
    revision = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()
    inventory = [{"path": "sample.py", "line": line, "text": text, "revision": revision}
                 for line, text in enumerate(raw.splitlines(), start=1)]
    monkeypatch.setattr("kernel_read_receipts.enabled", lambda: True)
    monkeypatch.setattr("kernel_remaining_sites.remaining_site_inventory", lambda _: inventory)
    visible, = _next_sites(SimpleNamespace(owner=SimpleNamespace(root=tmp_path)), {})
    assert visible["current_bytes"] == "VISIBLE = 1\n"
    assert visible["lines"] == {"start": 1, "end": 1, "total": 2}
    assert _verify_next_site_bytes(visible, tmp_path) == raw.encode()


@pytest.mark.host_sandbox
@pytest.mark.parametrize("cap", [1, 3_000])
def test_exact_mandatory_overflow_has_token_proof(cap):
    from kernel_guaranteed_floor import prepare_floor
    from kernel_working_set_prepare import Blocked, Measurement
    from kernel_working_set_snapshot import PreparationSnapshot
    from kernel_working_set_stop import ReasonCode

    body = {"messages": [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Task: inspect sample.py"},
        {"role": "user", "content": '[StateFrame]\n{"state":{"framefit5":{}}}'},
    ], "tools": []}
    snapshot = PreparationSnapshot(json.dumps(body).encode(), (), "request", 1, cap,
                                   prompt_limit=100)
    result = prepare_floor(snapshot, measure=lambda _: Measurement(101, 0, "tokenize"),
                           exact_bytes=16_000, qualifies=lambda _: True)
    assert isinstance(result, Blocked) and result.reason is ReasonCode.FLOOR_INFEASIBLE
    assert result.proof is not None
    result.proof.validate()
    proof = result.proof.evidence()
    assert proof.measurement_method == "tokenize"
    assert proof.measured_tokens == 101
    assert proof.token_cap == 100


@pytest.mark.host_sandbox
def test_impossible_mandatory_content_has_valid_proof(tmp_path):
    from _journal import measurement_blob, measurement_events
    from kernel_working_set_stop import Suspension

    summary, wires, script, _ = _run(
        tmp_path, {"sample.py": "VALUE = 1\n"},
        "Review sample.py.\n" + "\U00020000" * 5_400, [DONE], budget=12_000, exact=False,
        target="sample.py", min_turns=6, without_hero_visible_switches=True)
    assert not wires and not script.requests
    run_dir = tmp_path / "run"
    stopped = next((row for row in measurement_events(run_dir)
                    if row["kind"] == "working_set_blocked"), None)
    assert stopped is not None, summary["engine_terminal"]
    suspension = Suspension.from_document(stopped["suspension"])
    assert suspension.reason_code.value == "NO_PROGRESS", summary["engine_terminal"]
    assert suspension.proof is not None
    suspension.proof.validate()
    blob_reference = stopped["mandatory_envelope_blob_ref"]
    assert isinstance(blob_reference, str)
    wire = json.loads(measurement_blob(run_dir, blob_reference)).encode()
    assert hashlib.sha256(wire).hexdigest() == suspension.proof.body_sha256
    assert len(wire) == suspension.proof.mandatory_bytes > suspension.proof.byte_cap


@pytest.mark.host_sandbox
def test_ordinary_read_edit_submit_wire_matches_previous_release(tmp_path, tmp_path_factory):
    from _journal import measurement_events

    baseline = pinned_tree(PRE_BYTE_WALL_RELEASE, tmp_path_factory)
    sources = {"sample.py": "def calculate(subtotal):\n    return subtotal\n"}
    issue = "Correct calculate in sample.py to add one to the subtotal."
    steps = [read(start_line=1, end_line=2), _edit(), DONE]
    before, left, before_script, _ = _run(
        tmp_path / "baseline", sources, issue, steps, engine=baseline, exact=False,
        target="sample.py", min_turns=6)
    # The third request also predates carried preflight and refusal notices
    # (ecfba4c5 and d635ec40).
    switches = {**HISTORICAL_WIRE_SWITCHES,
                "STATEFRAME_DETREASON_PREMORTEM": "off",
                "STATEFRAME_DETREASON_WORLD_MODEL": "off",
                "STATEFRAME_REFUSAL_COMPACT": "off"}
    after, right, after_script, _ = _run(
        tmp_path / "current", sources, issue, steps, exact=False, target="sample.py", min_turns=6,
        switches={**switches, "STATEFRAME_TASK_ACCEPTANCE": "off"})
    before_script.assert_consumed()
    after_script.assert_consumed()
    assert before["engine_terminal"]["result"] == after["engine_terminal"]["result"] == "SUBMITTED"
    assert len(left) == len(right) == len(steps)
    assert left == right

    note = "sample.py returns subtotal + 1"
    marked = {"tool": "done", "arguments": {"summary": f"acc-1: met - {note}"}}
    default, default_wires, default_script, _ = _run(
        tmp_path / "current-default", sources, issue, [*steps, marked], exact=False,
        target="sample.py", min_turns=6, switches=switches)
    default_script.assert_consumed()
    assert default["engine_terminal"]["result"] == "SUBMITTED"
    assert len(default_wires) == len(default_script.requests) == len(left) + 1
    assert default_wires[:-1] == left
    checklist_wire = json.loads(default_wires[-1])
    assert checklist_wire == default_script.requests[-1]
    checklist_text, = [
        row["content"] for row in checklist_wire["messages"]
        if row.get("role") == "tool" and (row.get("content") or "").startswith("Self-review before submit")
    ]
    assert checklist_text.splitlines()[1:] == ["- acc-1: Correct calculate in sample.py to add one to the subtotal"]
    review = [row for row in measurement_events(tmp_path / "current-default/run")
              if row["kind"] == "task_acceptance_review"]
    checklist, marks = review
    assert checklist["phase"] == "checklist" and checklist["items"] == ["acc-1"]
    assert marks["phase"] == "marks" and marks["marks"] == {"acc-1": {"met": True, "note": note}}
    assert marks["unmet"] == [] and marks["reopened"] is False
    for arm in ("baseline", "current", "current-default"):
        assert (tmp_path / arm / "run/workspace/sample.py").read_text() == (
            "def calculate(subtotal):\n    return subtotal + 1\n"
        )


@pytest.mark.host_sandbox
def test_thirty_sends_progress_through_rereads_edits_and_check(tmp_path):
    sources, task = _python_project(method_count=90)
    assert len(sources) == 10
    repeated = MODULES[-1]
    assert 9_500 < len(sources[repeated].encode()) < 11_000
    task = ("Set DEFAULT to 42 in module_0.py, module_1.py and module_2.py.\n" + task)
    task += ("Verify queued dispatch requests against the approved defaults.\n" * 200)
    task = task[:9_000]
    assert len(task.encode()) == 9_000
    reads = [read(path, start_line=20, end_line=80) for path in MODULES]
    steps = reads + [reads[0], reads[1]]
    paging_read = read(repeated, start_line=1, end_line=460, max_chars=64_000)
    steps.extend([paging_read] * 3)
    steps.extend(reads[2:9])
    for index, path in enumerate(MODULES[:3]):
        steps.extend([read(path, end_line=1), _edit(path, f"DEFAULT = {index}", "DEFAULT = 42")])
    steps.extend([{"tool": "run_tests", "arguments": {}}, DONE])
    assert len(steps) == 30
    check = (f'{sys.executable} -c "from module_0 import DEFAULT as a; '
             'from module_1 import DEFAULT as b; from module_2 import DEFAULT as c; '
             'assert (a, b, c) == (42, 42, 42)"')

    summary, wires, provider, stderr = _run(
        tmp_path, sources, task, steps, flags=("--check-cmd", check))
    assert len(wires) == 30, (summary["engine_terminal"], stderr)
    provider.assert_consumed()
    assert summary["succeeded"] is True, summary["engine_terminal"]
    assert summary["engine_terminal"]["result"] == "SUBMITTED"
    assert summary["check_outcome"] == "pass"
    for path in MODULES[:3]:
        assert (tmp_path / "run" / "workspace" / path).read_text().startswith("DEFAULT = 42\n")

    # Requests 14–16 contain the replies to the three identical calls.
    source = sources[repeated]
    already_seen = set()
    for wire in wires[13:16]:
        reply = [row["content"] for row in json.loads(wire)["messages"]
                 if row.get("role") == "tool"][-1]
        if reply.startswith("[read page]"):
            header, _, payload = reply.split("\n", 2)
            count = re.search(r"\bchars=(\d+) bytes=", header)
            assert count is not None, header
            page = payload[:int(count[1])]
        else:
            _, marker, page = reply.partition("\nCaptured source prefix:\n")
            assert marker, reply
        start = source.find(page)
        assert page and start >= 0, reply
        delivered = set(range(start, start + len(page)))
        assert page == source or delivered - already_seen, reply
        already_seen.update(delivered)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", ["F", "D"])
def test_repeat_of_partially_delivered_read_continues_through_checkpoint(mode):
    from dataclasses import replace
    from types import SimpleNamespace

    from kernel_read_admission import _continue_partial_reread
    from kernel_read_receipts import CaptureLedger
    from kernel_source_delivery import deliver_source, normalize_read_request
    from kernel_working_set_state import (
        WorkingSetState, capture_document,
    )
    import test_working_set_state as working_set

    path = "source.py"
    raw = b"first = 1\nsecond = 2\nthird = 3\n"
    revision = hashlib.sha256(raw).hexdigest()
    prefix = "first = 1\n"
    text = prefix if mode == "F" else raw.decode()
    page = working_set.capture(path=path, payload=text)
    identity = replace(page.identity, revision="sha256:" + revision,
                       last_line=3 if mode == "D" else 1)
    page = replace(page, identity=identity)
    ledger = CaptureLedger()
    ledger.add(page)
    state = WorkingSetState()
    state.apply({"kind": "working_set_capture", "working_set_event_ordinal": 1,
                 "capture": capture_document(page), "capture_index_root": "capture",
                 "recovery_pin": False})
    oid, = [item.obligation_id for item in state.active_obligations()]
    receipt = {}
    if mode == "D":
        receipt[oid] = {
            "path": path, "revision": identity.revision, "reason": "byte_cap", "prefix_delivered": True,
            "read_arguments": {"path": path, "cursor": f"read1:{revision}:2:0", "max_lines": 2},
        }
    state.apply({"kind": "working_set_submission", "working_set_event_ordinal": 2,
                 "request_id": "request", "body_sha256": "a" * 64, "modes": {oid: mode},
                 "degradation_receipts": receipt})
    restored = WorkingSetState.from_checkpoint(state.checkpoint())
    runtime = SimpleNamespace(working_set_state=restored, read_capture_ledger=ledger)
    request = normalize_read_request({"path": path})
    full = deliver_source(raw, path, 0, args=request)
    assert _continue_partial_reread(runtime, raw, path, path, request, full) is None
    restored.apply({"kind": "working_set_response", "working_set_event_ordinal": 3,
                    "request_id": "request", "body_sha256": "a" * 64,
                    "disposition": "accepted", "response_id": "response"})
    runtime.working_set_state = WorkingSetState.from_checkpoint(restored.checkpoint())
    _, next_page = _continue_partial_reread(runtime, raw, path, path, request, full)
    assert next_page.content.encode() == raw[len(prefix):]


@pytest.mark.host_sandbox
def test_omission_preserves_newest_tool_reply_when_compact_schemas_fit():
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_snapshot import PreparationSnapshot

    parameters = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    tool = {"type": "function", "function": {
        "name": "read", "description": "Read a file. " * 130, "parameters": parameters,
    }}
    call = {"id": "read-call", "type": "function", "function": {"name": "read", "arguments": '{"path":"source.py"}'}}
    exchange = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "read-call", "name": "read",
         "content": "The requested source interval was not delivered. Retry with its cursor."},
    ]
    body = {"model": "scripted", "tools": [tool], "messages": [
        {"role": "system", "content": "Read the requested files."},
        {"role": "user", "content": "Task: " + "review the declared settings. " * 36}, *exchange,
    ]}
    frozen = PreparationSnapshot(json.dumps(body).encode(), (), "request", 1, 2300)
    result, _, _ = prepare_omission(
        frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"),
        frame_index=None, original_task=None, newest_suffix=(),
    )

    assert isinstance(result, PreparedCandidate), result
    assert len(result.wire) <= frozen.byte_cap
    assert verify_certificate(result.wire, result.rendered.certificate)
    wire = json.loads(result.wire)
    assert [m for m in wire["messages"] if m["role"] in {"assistant", "tool"}] == exchange
    assert wire["tools"][0]["function"]["parameters"] == parameters


@pytest.mark.parametrize("capacity", ["roomy", "compact", "below_full"])
def test_fresh_capture_precedes_optional_tool_prose_when_the_page_fits(tmp_path, capacity):
    from kernel_completion_owner import _registry_schemas
    from kernel_working_set_prepare import (
        Measurement, PreparedCandidate, compact_menu_snapshot, richest_release_candidate,
    )

    raw = ("def dispatch(order):\n" + "".join(f"    total += {n}\n" for n in range(200))).encode()
    frozen = _captured_read(tmp_path, raw, start_line=1, end_line=160)
    schema = dict(_registry_schemas())["read"]
    body = json.loads(frozen.fixed_body)
    tool = body["tools"][0]["function"]
    tool["parameters"] = schema
    tool["description"] = "Read a complete interval from a file on disk. " * 75
    frozen = replace(frozen, fixed_body=json.dumps(body).encode(), recovery_schema=json.dumps(schema).encode())
    full_size = len(richest_release_candidate(frozen).wire)
    compact_size = len(richest_release_candidate(compact_menu_snapshot(frozen)).wire)
    budget = {"roomy": full_size, "compact": (full_size + compact_size) // 2,
              "below_full": compact_size - 1}[capacity]

    prepared = prepare_candidate(replace(frozen, byte_cap=budget),
                                 measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"))
    assert isinstance(prepared, PreparedCandidate), prepared
    assert len(prepared.wire) <= budget
    cert = prepared.rendered.certificate
    assert verify_certificate(prepared.wire, cert)
    slot, = frozen.sources
    wire = json.loads(prepared.wire)
    sent_tool, = wire["tools"]
    assert sent_tool["function"]["name"] == tool["name"]
    assert sent_tool["function"]["parameters"] == schema
    delivered = next(row["content"] for row in wire["messages"] if row.get("tool_call_id") == "wide-read")
    if capacity == "below_full":
        assert dict(cert.assignment)[slot.key] == "DEGRADED"
        assert "read1:" in delivered and slot.payload not in delivered
    else:
        assert dict(cert.assignment)[slot.key] == "FULL"
        assert slot.payload in delivered
        if capacity == "roomy":
            assert sent_tool["function"]["description"] == tool["description"]


def test_omission_grows_newly_committed_reads_before_resident_native_replies():
    _assert_omission_prefers_fresh_reads({"old.py", "one.py", "two.py"})


@pytest.mark.parametrize("native", [{"one.py"}, {"two.py"}], ids=["first-native", "last-native"])
def test_omission_grows_fresh_native_sibling_before_recent_source_panel(native):
    _assert_omission_prefers_fresh_reads(native)


def _assert_omission_prefers_fresh_reads(native):
    from kernel_completion_owner import _registry_schemas
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate

    schema = dict(_registry_schemas())["read"]
    rows, slots, calls = [], [], []
    for ordinal, (path, count) in enumerate((("old.py", 170), ("one.py", 28), ("two.py", 28)), 1):
        args = {"path": path, "end_line": count}
        source = "".join(f"setting_{n} = '{path} setting value'\n" for n in range(count))
        page = deliver_source(source.encode(), path, 0, args=args)
        slot = read_admission_slot(page, path=path, arguments=args, ordinal=ordinal)
        slots.append(replace(slot, capture_ids=(f"read-{ordinal}",),
                             state="RESIDENT" if ordinal == 1 else "DUE",
                             previous_mode="F" if ordinal == 1 else None))
        if path not in native:
            continue
        calls.append({"id": path, "type": "function",
                      "function": {"name": "read", "arguments": json.dumps(args)}})
        rows.append({"role": "tool", "name": "read", "tool_call_id": path, "content": page.text})
    frozen = snapshot(*slots, byte_cap=7500, recovery_schema=json.dumps(schema).encode(),
                      recent_source_keys=tuple(slot.key for slot in slots))
    body = json.loads(frozen.fixed_body)
    body["tools"] = [{"type": "function", "function": {"name": "read", "parameters": schema}}]
    body["messages"].extend(({"role": "assistant", "tool_calls": calls}, *rows))
    prepared, _, _ = prepare_omission(
        replace(frozen, fixed_body=json.dumps(body).encode()),
        measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"),
        frame_index=None, newest_suffix=(), original_task="fix",
    )
    assert isinstance(prepared, PreparedCandidate), prepared
    assert len(prepared.wire) <= frozen.byte_cap
    assert verify_certificate(prepared.wire, prepared.rendered.certificate)
    modes = dict(prepared.rendered.certificate.assignment)
    messages = json.loads(prepared.wire)["messages"]
    replies = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    assert list(replies) == [row["tool_call_id"] for row in rows]
    assert modes[slots[0].key] == "DEGRADED"
    if "old.py" in native:
        assert "read1:" in replies["old.py"]
    for slot in slots[1:]:
        assert modes[slot.key] == "FULL"
        if slot.identity.path in native:
            assert slot.payload in replies[slot.identity.path]
        else:
            assert any(slot.payload in str(m.get("content")) for m in messages if m["role"] == "user")


def test_whole_source_and_latest_check_fit_before_optional_history(tmp_path):
    from types import SimpleNamespace
    from kernel_stateframe_framefit5 import _volatile_tail_content
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_windows import whole_task_windows
    from test_working_set_envelope_findings import frame_body, history_frame, typed_frame

    code = "def price(quantity):\n    return quantity * 17\n"
    (tmp_path / "price.py").write_text(code)
    owner = SimpleNamespace(root=tmp_path, task_row={"files": ["price.py"]})
    whole, = whole_task_windows(SimpleNamespace(owner=owner), (), (), ())
    history = history_frame(count=90)
    history["owner_protocol"]["evidence_pin"] = "scope: price.py"
    body = frame_body(history)
    function = {"name": "run_tests", "arguments": "{}"}
    result = {"role": "tool", "tool_call_id": "current-check", "name": "run_tests",
              "content": "AssertionError: unexpected price\n" + "failure detail\n" * 45}
    exchange = [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "current-check", "type": "function", "function": function}]}, result]
    body["messages"][3:] = [*exchange, {"role": "user", "content": _volatile_tail_content(None, [], 0)}]
    frozen = replace(snapshot(whole, byte_cap=4200, hero_source_evidence=True, source_first=True),
                     fixed_body=json.dumps(body).encode(), truth_message_indexes=(5,))
    prepared, _, _ = prepare_omission(
        frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"),
        frame_index=2, newest_suffix=(), original_task=None)
    assert isinstance(prepared, PreparedCandidate), prepared
    assert len(prepared.wire) <= frozen.byte_cap
    assert verify_certificate(prepared.wire, prepared.rendered.certificate)
    assert dict(prepared.rendered.certificate.assignment)[whole.key] == "FULL"
    assert typed_frame(prepared.wire)["owner_protocol"] == history["owner_protocol"]
    messages = json.loads(prepared.wire)["messages"]
    assert [row for row in messages if row["role"] in {"assistant", "tool"}] == exchange


@pytest.mark.parametrize(("dispatch", "active"), [
    (None, False),
    ("REFUSED_OPEN_REQUIREMENTS", False),
    ("WITNESS_VERIFICATION_REQUIRED", True),
    ("WITNESS_VERIFICATION_UNAVAILABLE", True),
])
def test_whole_source_omission_keeps_exact_gated_done_fact(tmp_path, dispatch, active):
    from types import SimpleNamespace

    from kernel_stateframe_framefit5 import _volatile_tail_content
    from kernel_wire_truth_facts import render_fact_messages
    from kernel_wire_truth_gate import evaluate_wire
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_windows import whole_task_windows
    from test_working_set_envelope_findings import frame_body, history_frame

    code = "def price(quantity):\n    return quantity * 17\n"
    (tmp_path / "price.py").write_text(code)
    owner = SimpleNamespace(root=tmp_path, task_row={"files": ["price.py"]})
    whole, = whole_task_windows(SimpleNamespace(owner=owner), (), (), ())
    history = history_frame(count=90)
    history["owner_protocol"]["evidence_pin"] = "scope: price.py"
    body = frame_body(history)
    body["tools"] = [{"type": "function", "function": {"name": "done"}}]
    facts = {"done_dispatch_outcome": dispatch} if active else {}
    optional = "long-check-receipt " * 600
    rendered = render_fact_messages({
        "check_execution_ref": optional,
        "done_dispatch_outcome": dispatch or "WITNESS_VERIFICATION_REQUIRED",
    })
    body["messages"][3:] = [{"role": "user", "content": _volatile_tail_content(
        None, [row["content"] for row in rendered], 0)}]
    frozen = replace(snapshot(whole, byte_cap=4200, hero_source_evidence=True, source_first=True),
                     fixed_body=json.dumps(body).encode(), truth_message_indexes=(3,))
    prepared, _, _ = prepare_omission(
        frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"),
        frame_index=2, newest_suffix=(), original_task=None, done_dispatch_outcome=dispatch)

    assert isinstance(prepared, PreparedCandidate), prepared
    certificate = prepared.rendered.certificate
    assert certificate.snapshot.omitted_wire_facts
    assert len(prepared.wire) <= frozen.byte_cap
    assert verify_certificate(prepared.wire, certificate)
    assert dict(certificate.assignment)[whole.key] == "FULL"
    assert optional.encode() not in prepared.wire
    assert (b"done_dispatch_outcome:" in prepared.wire) == active
    verdict = evaluate_wire(prepared.wire, {
        "require_done": True, "certification_complete": False, "has_applied_edit": True,
        "done_dispatch_outcome": dispatch if active else "UNCERTIFIED_SUBMIT", "required_facts": facts,
    })
    assert verdict.verdict == "PASS", verdict.failed


@pytest.mark.parametrize(("reduced_limit", "strict", "meter", "shows_capture"), (
    (1200, False, "stable", False), (20_000, False, "stable", True),
    (20_000, True, "stable", False), (20_000, False, "outage", False),
    (20_000, False, "changed", False),
))
def test_reduced_reserve_reprices_capture_debt_at_the_effective_limit(
        tmp_path, reduced_limit, strict, meter, shows_capture):
    from types import SimpleNamespace
    from kernel_working_set_omission import NOTICE, prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_windows import whole_task_windows
    from test_working_set_prepare import source

    (tmp_path / "required.py").write_text("answer = 42\n")
    owner = SimpleNamespace(root=tmp_path, task_row={"files": ["required.py"]})
    whole, = whole_task_windows(SimpleNamespace(owner=owner), (), (), ())
    capture = replace(source("captured", "cached source " * 600 + "\n", state="DUE"),
                      capture_ids=("captured-read",))
    frozen = snapshot(whole, capture, prompt_limit=10, byte_cap=24_000,
                      hero_source_evidence=True, source_first=True, recovery_allowed=False)
    def measure(wire):
        includes_capture = capture.payload.encode() in wire or b"cached source " * 10 in wire
        method = "calibrated_bytes" if includes_capture and meter == "outage" else "tokenize"
        identity = "changed" if includes_capture and meter == "changed" else "original"
        return Measurement(len(wire), 0, method, identity)

    prepared, omitted, _ = prepare_omission(
        frozen, measure=measure, frame_index=None,
        original_task=None, newest_suffix=(), reduced_prompt_limit=reduced_limit,
        strict_prompt_limit=strict)

    if strict:
        assert isinstance(prepared, Blocked)
        assert prepared.proof is not None and prepared.proof.token_cap == frozen.prompt_limit
        return
    assert isinstance(prepared, PreparedCandidate), prepared
    assert len(prepared.wire) == prepared.measurement.prompt_tokens <= reduced_limit
    assert verify_certificate(prepared.wire, prepared.rendered.certificate)
    certificate = prepared.rendered.certificate
    assert certificate.snapshot.prompt_limit == reduced_limit
    assignment = dict(certificate.assignment)
    assert assignment[whole.key] == "FULL"
    if shows_capture:
        assert assignment[capture.key] == "FULL"
        assert all(row["slot_id"] != capture.key for row in omitted)
    else:
        assert capture.key not in assignment
        assert certificate.snapshot.omission_notice and NOTICE.encode() in prepared.wire
        assert any(row["slot_id"] == capture.key and row["retained_bytes"] == 0 for row in omitted)


def test_guaranteed_floor_cannot_promote_previously_degraded_reads():
    from dataclasses import replace

    from kernel_working_set_allocator import DEGRADED, DEFERRED
    from kernel_working_set_render import domain
    from test_working_set_prepare import snapshot, source

    slot = replace(source("a", state="DEGRADED"), previous_mode="D")
    floor = replace(snapshot(slot), guaranteed_floor=True)
    assert domain(floor, slot) == (DEFERRED,)
    assert domain(replace(floor, degrade_due_keys=(slot.key,)), slot) == (DEGRADED,)


@pytest.mark.parametrize("native", [False, True], ids=["recent", "native"])
def test_omission_cannot_reoffer_a_stale_degraded_page(tmp_path, native):
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate

    original = _captured_read(tmp_path, b"previous revision\n")
    slot, = original.sources
    carried = replace(slot, state="DEGRADED", previous_mode="D")
    body = json.loads(original.fixed_body)
    if not native:
        body["messages"] = [row for row in body["messages"] if row["role"] not in {"assistant", "tool"}]
    frozen = replace(original, fixed_body=json.dumps(body).encode(), sources=(carried,),
                     current_revisions=((slot.identity.path, "sha256:" + "2" * 64),),
                     recent_source_keys=(slot.key,), hero_source_evidence=native)
    prepared, _, _ = prepare_omission(
        frozen, measure=lambda _: Measurement(20, 20, "tokenize", "fixture"),
        frame_index=None, newest_suffix=(), original_task=None)
    assert isinstance(prepared, PreparedCandidate)
    assert slot.key not in dict(prepared.rendered.certificate.assignment)


@pytest.mark.parametrize("capacity", ["roomy", "tight", "below_whole"])
def test_whole_source_and_captured_read_share_a_sealed_request(tmp_path, capacity):
    from types import SimpleNamespace
    from kernel_completion_owner import _registry_schemas
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_windows import whole_task_windows

    raw = ("# header\n" + "xy01234567" * 900 + "\n# end\n").encode()
    frozen = _captured_read(tmp_path, raw, start_line=2, column=3, max_chars=3600)
    schema = dict(_registry_schemas())["read"]
    body = json.loads(frozen.fixed_body)
    body["tools"][0]["function"]["parameters"] = schema
    frozen = replace(frozen, fixed_body=json.dumps(body).encode(),
                     recovery_schema=json.dumps(schema).encode(), truthful_read_panels=True)
    captured, = frozen.sources
    owner = SimpleNamespace(root=tmp_path, task_row={"files": ["wide.py"]})
    whole, = whole_task_windows(SimpleNamespace(owner=owner), (), (), frozen.sources)
    cap = {"roomy": 24000, "tight": len(whole.page) + 2000, "below_whole": len(raw) - 1}[capacity]
    frozen = replace(frozen, byte_cap=cap, hero_source_evidence=True, source_first=True,
                     sources=(whole, captured))
    prepared, _, _ = prepare_omission(
        frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize", "fixture"),
        frame_index=None, newest_suffix=(), original_task=None)

    if capacity == "below_whole":
        assert isinstance(prepared, Blocked), prepared
        assert prepared.reason.value == "HERO_REQUIRED_SOURCE_OVER_CAP"
        assert prepared.proof.byte_cap == cap < len(prepared.proof.mandatory_wire)
        return
    assert isinstance(prepared, PreparedCandidate), prepared
    cert = prepared.rendered.certificate
    assert verify_certificate(prepared.wire, cert)
    assert len(prepared.wire) <= cap
    assert dict(cert.assignment)[whole.key] == "FULL"
    messages = json.loads(prepared.wire)["messages"]
    assert any(row.get("content") == whole.page for row in messages)
    reply, = [row["content"] for row in messages if row.get("tool_call_id") == "wide-read"]
    if capacity == "roomy":
        assert dict(cert.assignment)[captured.key] == "FULL"
        assert reply == captured.page or reply == "Source for this read is included in this request."
    else:
        assert dict(cert.assignment)[captured.key] == "DEGRADED"
        assert "[Source read degraded for request size]" in reply
        assert "Continue with: read(cursor=" in reply
        assert captured.payload[:12] in reply

@pytest.mark.host_sandbox
@pytest.mark.parametrize(("source_bytes", "frame_ceiling", "fits"), [
    (130_000, 40_000, True), (140_000, 40_000, False),
    (140_000, 60_000, True), (130_000, 24_000, False),
])
def test_whole_source_tokenizer_uses_frozen_frame_limits(tmp_path, source_bytes, frame_ceiling, fits):
    from _journal import measurement_events

    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_bytes())
    # Keep the fixtures above the ordinary prompt ceiling. The 0.11.12
    # profile reduced the output budget and reserve (e7ba4268).
    profile["switches"].update({
        "STATEFRAME_CEILING": str(frame_ceiling),
        "STATEFRAME_HERO_OUTPUT_TOKENS": "48000",
        "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS": "36000",
    })
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    source = "\n" + "x" * source_bytes + "\n" + "".join(f"line{i}\n" for i in range(120))
    summary, wires, server, _ = _run(
        tmp_path, {"app.py": "VALUE = 1\n", "pkg/window.txt": source},
        "Inspect app.py and report VALUE.", [DONE], target="app.py", whole_source=True,
        flags=("--runner-kind", "generic", "--test-cmd", "true", "--profile", str(profile_path)),
    )
    if not fits:
        assert not wires and not server.requests
        terminal = summary["engine_terminal"]
        assert terminal["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
        proof = terminal["suspension"]["proof"]
        assert proof["measured_tokens"] > proof["token_cap"] == frame_ceiling
        assert proof["measurement_method"] == "tokenize"
        return
    server.assert_consumed()
    assert len(wires) == len(server.requests) == 1
    wire, = wires
    assert json.loads(wire) == server.requests[0]
    assert any(source in (row.get("content") or "") for row in server.requests[0]["messages"])
    events = measurement_events(tmp_path / "run")
    capacity, = [row for row in events if row["kind"] == "working_set_capacity"]
    assert capacity["body_sha256"] == hashlib.sha256(wire).hexdigest()
    assert capacity["measurement_method"] == "tokenize"
    reduced, = [row for row in events if row["kind"] == "output_reserve_reduced"]
    assert reduced["expected_prompt_limit"] < capacity["prompt_tokens"] <= min(
        frame_ceiling, reduced["prompt_limit"])
