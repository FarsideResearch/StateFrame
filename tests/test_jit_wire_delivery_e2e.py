"""Wire-level proof: after-write JIT clauses reach the provider request bytes through the real loop.

0.12.0 runs journaled `jit_clauses_attached` eight times while 0 of 314 wire requests carried the
block: the block rode the edit's tool reply in the loop's local history, the host then injected an
auto_verify exchange, and the frame rebuild kept only the newest complete exchange. A journal event
about content computed or appended locally proves nothing about the wire.

This drives the real CLI/turn loop against a scripted endpoint that records every raw request body
and audits the bytes the endpoint received, not any intermediate view. The negative control disables
the delivery hook inside the child process and requires the guard to be loud.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored


def _journal(run: Path) -> list[dict]:
    """Measurement events of a run (shared helper for the JIT suites)."""
    return measurement_events(run)

ROOT = Path(__file__).resolve().parents[1]
MARKER = b"[CLAUSES FOR pkg/"
CLEARING = b"cite this receipt for that observation"
TASK = ("Fix pkg/core.py so that add(a, b) returns the sum of its arguments. "
        "Keep the module importable and make tests/test_core.py pass.")
DESIGN_NOTE = (
    "Design for the fix.\n\n"
    "Clause 1: the `pkg/core.py` add function must return the arithmetic sum of both arguments "
    "and must not mutate or coerce them.\n\n"
    "Clause 2: an unrelated note about packaging that concerns nothing in the edited module.")
# The first edit is a deliberate near-miss: the visible test stays red after the host's auto_verify
# run, so the next request is an ordinary solver turn (a green edit makes it a terminal-submit turn).
EDIT = {"path": "pkg/core.py", "old_str": "return a - b", "new_str": "return a + b + 1"}
FIX = {"path": "pkg/core.py", "old_str": "return a + b + 1", "new_str": "return a + b"}

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="engine sandboxing is exercised on Linux")


def _step(tool: str, **arguments: object) -> dict:
    return {"tool": tool, "required": True, "arguments": arguments}


@contextmanager
def scripted_http_server(handler: type[BaseHTTPRequestHandler]) -> Iterator[ThreadingHTTPServer]:
    """Serve a scripted provider with bounded socket reads and shutdown."""
    class BoundedHandler(handler):
        def setup(self):
            self.request.settimeout(scaled(10))
            super().setup()

    with ThreadingHTTPServer(("127.0.0.1", 0), BoundedHandler) as server:
        server.timeout = 0.1
        stop = threading.Event()

        def serve():
            while not stop.is_set():
                server.handle_request()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            stop.set()
            thread.join(timeout=scaled(5))
            assert not thread.is_alive(), "scripted provider did not stop after the engine run"


def _scripted_design(note: str, *, steps=None):
    """Scripted endpoint: tool-menu requests walk the script; tool-less side calls get prose."""
    from stateframe.scripted_endpoint import Script, make_handler

    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": steps if steps is not None else [
        _step("str_replace", **EDIT),
        _step("str_replace", **FIX),
        _step("done", summary="Done."),
    ]})
    base = make_handler(script)
    sides: list[bytes] = []

    class Handler(base):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            if self.path.rstrip("/").endswith("/chat/completions"):
                body = json.loads(raw if self.headers.get("Content-Encoding") != "gzip"
                                  else __import__("gzip").decompress(raw))
                if not body.get("tools"):
                    sides.append(raw)
                    script.request_bytes.append(bytes(raw))
                    self._send(200, {
                        "id": "chatcmpl-side", "object": "chat.completion", "model": "scripted",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": note}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}})
                    return
            self.rfile = io.BytesIO(raw)
            super().do_POST()

    return script, Handler, sides


def _profile(tmp_path: Path, *, source: Path = ROOT) -> Path:
    document = json.loads((source / "src/stateframe/profiles/r2hc3.json").read_text())
    document["switches"].update({
        "STATEFRAME_DESIGN_CALL": "on",
        "STATEFRAME_JIT_CLAUSES": "on",
        "STATEFRAME_JIT_CLAUSES_TIMING": "after",
        "STATEFRAME_JIT_CLEARING_LINES": "on",
        "STATEFRAME_AUTO_VERIFY": "on",
        # Keep the scripted tool menu to the solver: no witness authoring side calls.
        "STATEFRAME_SPEC_OBLIGATIONS": "off",
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_AUTHORED_WITNESS": "off",
        "STATEFRAME_BEHAVIOR_WITNESS": "off",
        "STATEFRAME_GAPS_WITNESSES": "off",
        "STATEFRAME_WITNESS_GATE_ALL_DONE": "off",
        "STATEFRAME_REQUIREMENT_RECHECK": "off",
    })
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(document))
    return path


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("")
    (repo / "pkg/core.py").write_text("def add(a, b):\n    return a - b\n")
    (repo / "tests/test_core.py").write_text(
        "from pkg.core import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    return repo


def _drive(tmp_path: Path, *, patch: str = "", patched: str = "kernel_jit_clauses.py",
           switches: dict[str, str] | None = None, max_turns: int = 10, task: str = TASK):
    script, handler, sides = _scripted_design(DESIGN_NOTE)
    repo, run = _repo(tmp_path), tmp_path / "run"
    package_root = ROOT / "src"
    if patch:
        # The engine child resolves its modules from its own package tree and drops PYTHONPATH, so
        # a negative control patches a private copy of the package, never the working tree.
        package_root = tmp_path / "patched-src"
        shutil.copytree(ROOT / "src" / "stateframe", package_root / "stateframe",
                        ignore=shutil.ignore_patterns("__pycache__"))
        target = package_root / "stateframe" / "engine" / patched
        target.write_text(target.read_text() + "\n" + patch)
    pythonpath = [str(package_root), str(package_root / "stateframe" / "engine")]
    home = tmp_path / "home"  # fresh: a cached design note would skip the design call
    home.mkdir()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    with pytest.MonkeyPatch.context() as env:
        env.setenv("STATEFRAME_HOME", str(home / ".stateframe"))
        environment.update(HOME=str(home), STATEFRAME_HOME=isolated_stateframe_home(),
                           PYTHONPATH=os.pathsep.join(pythonpath), PYTHONDONTWRITEBYTECODE="1")
    profile = _profile(tmp_path)
    if switches:
        document = json.loads(profile.read_text())
        document["switches"].update(switches)
        profile.write_text(json.dumps(document))
    with scripted_http_server(handler) as server:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", task,
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", str(max_turns),
             "--profile", str(profile), "--quiet"],
            env=environment, expected_seconds=240, run_dir=run, step="JIT final-wire run")
    detail = result.stdout + result.stderr
    events = _journal(run)
    bodies = list(script.request_bytes)
    return bodies, sides, events, detail


def _kind(event: dict) -> str:
    return str(event.get("kind") or event.get("event") or event.get("type") or "")


def _first_solver_request_after_edit(bodies: list[bytes]) -> bytes:
    """The first tool-menu request whose history already holds the applied edit."""
    solver = [raw for raw in bodies if json.loads(raw).get("tools")]
    for raw in solver:
        text = json.dumps(json.loads(raw).get("messages"))
        if "a + b + 1" in text or "edited pkg/core.py" in text or "edit pkg/core.py" in text:
            return raw
    pytest.fail(f"no solver request carried the applied edit ({len(solver)} solver requests)")


@pytest.mark.host_sandbox
def test_after_write_clauses_reach_the_wire_through_the_real_loop(tmp_path: Path) -> None:
    bodies, sides, events, detail = _drive(tmp_path)
    kinds = [_kind(event) for event in events]
    assert "jit_clauses_computed" in kinds, detail
    # Side calls (the design call itself) must never see the block.
    assert sides, "the design call never reached the endpoint"
    assert all(b"[CLAUSES FOR" not in raw for raw in sides)
    assert any(b"Clause 1" in raw or b"design" in raw.lower() for raw in sides)
    assert MARKER in _first_solver_request_after_edit(bodies), (
        "the clause block never reached the first request after the edit")
    assert "jit_clauses_delivered" in kinds, kinds
    # JIT_CLEARING_LINES delivered 0 bytes in every engine run through 0.12.0 (same fold): the
    # receipt line rendered after auto_verify must now reach a solver request too.
    solver = [raw for raw in bodies if json.loads(raw).get("tools")]
    assert any(CLEARING in raw for raw in solver), "no clearing line reached any solver request"
    assert "jit_clearing_lines_delivered" in kinds, sorted(set(kinds))
    missed = [event for event in events
              if _kind(event) in {"content_delivery_missed", "content_delivery_lost"}
              and event.get("content") in {"jit_clauses", "jit_clearing_lines"}]
    assert not missed, missed


@pytest.mark.host_sandbox
def test_disabled_delivery_hook_is_loud_and_block_is_absent(tmp_path: Path) -> None:
    bodies, sides, events, detail = _drive(tmp_path, patch="def append_carried(*args, **kwargs):\n    return False\n",
                                           patched="kernel_wire_delivery.py")
    kinds = [_kind(event) for event in events]
    assert "jit_clauses_computed" in kinds, detail
    assert all(MARKER not in raw for raw in bodies), "block reached the wire with the hook disabled"
    assert all(CLEARING not in raw for raw in bodies if json.loads(raw).get("tools"))
    assert "jit_clauses_delivered" not in kinds and "jit_clearing_lines_delivered" not in kinds
    missed = {event.get("content") for event in events if _kind(event) == "content_delivery_missed"}
    assert {"jit_clauses", "jit_clearing_lines"} <= missed, missed
    missed = [event for event in events
              if _kind(event) == "content_delivery_missed" and event.get("content") == "jit_clauses"]
    assert missed, f"old behaviour must journal content_delivery_missed; kinds={sorted(set(kinds))}"


@pytest.mark.host_sandbox
def test_normal_fit_cannot_claim_omitted_carrier_bytes(tmp_path: Path) -> None:
    small = 'Keep "café" in the receipt.\nVerify the whole block.'
    large_heading = "[Oversized carrier fixture]"
    patch = f"_small = {small!r}\n_large = {large_heading!r} + '\\n' + ' scope' * 10000\n" + """
from hashlib import sha256
import kernel_working_set_live as working_set
from kernel_wire_delivery import carry, carried_pending

_render_candidate = render_candidate
_prepare_live = working_set.prepare_live
_target_request = None

def render_candidate(capture, runtime, body):
    global _target_request
    if _target_request is None and any(name == "jit_clauses" for name, _ in carried_pending()):
        _target_request = capture.request_id
        carry("fixture_small", _small)
        carry("fixture_large", _large)
    return _render_candidate(capture, runtime, body)

def _trace_prepare(capture, runtime, body, **kwargs):
    if capture.request_id != _target_request:
        return _prepare_live(capture, runtime, body, **kwargs)
    carrier = next((row["content"] for row in body["messages"]
                    if _small in str(row.get("content"))), "")
    result = None
    try:
        result = _prepare_live(capture, runtime, body, **kwargs)
        return result
    finally:
        capture.journal.emit("test_cfit_prepared", request_id=capture.request_id,
                             recovery=kwargs.get("recovery"),
                             carrier_sha256=sha256(carrier.encode()).hexdigest(),
                             large_offered=_large in carrier,
                             returned=result is not None,
                             small_fitted=result is not None and any(
                                 _small in str(row.get("content")) for row in result[0]["messages"]),
                             dispatch=False)

working_set.prepare_live = _trace_prepare
"""
    bodies, _, events, detail = _drive(
        tmp_path, patched="kernel_request_candidate.py", patch=patch, max_turns=2,
        switches={
            "STATEFRAME_PROMPT_BUDGET": "12000",
            "STATEFRAME_REFUSAL_COMPACT": "off",
            "STATEFRAME_DETREASON_FRONT_DOOR": "off",
            "STATEFRAME_DETREASON_PREMORTEM": "off",
            "STATEFRAME_DETREASON_WORLD_MODEL": "off",
        },
    )
    passes = [event for event in events if _kind(event) == "test_cfit_prepared"]
    assert passes, detail
    assert passes[0]["returned"], passes
    assert (passes[0]["recovery"], passes[0]["large_offered"], passes[0]["small_fitted"]) == (
        "normal", True, False)
    receipts = [event for event in events if event.get("request_id") == passes[0]["request_id"]]
    (submission,) = [event for event in receipts if _kind(event) == "request_body"]
    (sent,) = [raw for raw in bodies if "sha256:" + sha256(raw).hexdigest() == submission["payload_sha256"]]
    messages = json.loads(sent)["messages"]
    (claim,) = [event for event in receipts if _kind(event) == "carried_content_on_wire"]
    assert "fixture_large" not in claim["contents"], (
        f"carrier claimed {claim['contents']} but the captured request "
        f"has {len(messages)} messages and oversized block present={large_heading.encode() in sent}")
    # A sendable normal request that dropped carried text sheds whole blocks on the
    # normal path (largest first); it never escalates to the guaranteed floor.
    assert [event["recovery"] for event in passes] == ["normal", "normal"]
    assert [event["large_offered"] for event in passes] == [True, False]
    assert not any(_kind(event) in {"guaranteed_floor_recovery", "working_set_blocked"}
                   for event in receipts)
    carrier = next(row["content"] for row in messages if small in str(row.get("content")))
    assert sha256(carrier.encode()).hexdigest() == passes[-1]["carrier_sha256"]
    assert MARKER in sent and large_heading.encode() not in sent
    delivered = [event for event in receipts if _kind(event) in {"jit_clauses_delivered", "fixture_small_delivered"}]
    assert claim["contents"] == ["jit_clauses", "fixture_small"]
    assert claim["body_sha256"] == submission["payload_sha256"]
    (submitted,) = [event for event in receipts if _kind(event) == "request_submitted"]
    assert receipts.index(submitted) < receipts.index(claim)
    assert {event["kind"] for event in delivered} == {"jit_clauses_delivered", "fixture_small_delivered"}
    assert claim["content_bytes"] == sum(event["content_bytes"] for event in delivered)
    assert [event["content"] for event in receipts if _kind(event) == "content_delivery_missed"] == [
        "fixture_large"]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("oversized", [False, True], ids=["fits", "sheds"])
def test_carried_blocks_survive_guaranteed_floor_recovery(tmp_path: Path, oversized: bool) -> None:
    # The CLI fixture has no follow-up user turn. Supply one through the real
    # assembler so the working-set snapshot has to preserve its coordinates.
    # Exercise the floor path while leaving its allocator, snapshot checks,
    # seal, and transport in charge.
    patch = f"_oversized = {oversized!r}\n" + """
from hashlib import sha256
from kernel_guaranteed_floor import FloorRequired
from kernel_jit_untouched import _deliver as queue_coverage
import kernel_working_set_live as working_set
from kernel_wire_delivery import carry, carried_pending

_detached_context = detached_context
_render_candidate = render_candidate
_prepare_live = working_set.prepare_live
_target_request = None
_suffix = {"role": "user", "content": "Preserve this follow-up from the user."}
_mg_text = "[Micrograph invariant] Keep the add function importable."
_clearing = "Receipt for floor fixture: cite this receipt for that observation."

def detached_context(capture, runtime):
    global _target_request
    if _target_request is None and any(name == "jit_clauses" for name, _ in carried_pending()):
        _target_request = capture.request_id
        # The live runtime owns the slot even when the first offer creates it.
        queue_coverage(runtime, [("pkg/__init__.py", ["Keep the package importable."])],
                       "green", coverage=True)
        # This fixture's normal clearing lines are emitted on other turns.
        carry("jit_clearing_lines", _clearing)
        carry("mg_invariant", _mg_text + (" scope" * 60000 if _oversized else ""))
    return _detached_context(capture, runtime)

def render_candidate(capture, runtime, body):
    if capture.request_id == _target_request:
        capture._framefit5_semantic_messages = [
            *capture._framefit5_semantic_messages, _suffix,
        ]
        capture._framefit5_newest_user_suffix = [_suffix]
    return _render_candidate(capture, runtime, body)

def _prepare_with_floor(capture, runtime, body, **kwargs):
    target = capture.request_id == _target_request
    if target:
        carrier = next((row["content"] for row in body["messages"]
                        if _clearing in str(row.get("content"))), "")
        capture.journal.emit("test_carry_preparation", request_id=capture.request_id,
                             recovery=kwargs.get("recovery"),
                             carrier_sha256=sha256(carrier.encode()).hexdigest(),
                             mg_included=_mg_text in carrier, dispatch=False)
        if _oversized and kwargs.get("recovery") == "normal":
            raise FloorRequired("exercise the real floor with oversized carried text")
    result = _prepare_live(capture, runtime, body, **kwargs)
    if target and kwargs.get("recovery") == "normal":
        raise FloorRequired("exercise carried text through guaranteed floor")
    return result

working_set.prepare_live = _prepare_with_floor
"""
    bodies, _, events, detail = _drive(
        tmp_path, patched="kernel_request_candidate.py", switches={"STATEFRAME_JIT_COVERAGE": "on"},
        max_turns=2 if oversized else 10, patch=patch,
    )
    (recovery,) = [event for event in events if _kind(event) == "guaranteed_floor_recovery"
                   and event.get("cause") == "FloorRequired"]
    request_id = recovery["request_id"]
    blocks = [event["suspension"] for event in events if _kind(event) == "working_set_blocked"]
    assert not blocks, blocks
    passes = [event for event in events if _kind(event) == "test_carry_preparation"
              and event["request_id"] == request_id]
    assert [event["recovery"] for event in passes] == ["normal", "floor"] + ["floor"] * oversized
    assert passes[0]["carrier_sha256"] == passes[1]["carrier_sha256"]
    assert [event["mg_included"] for event in passes] == ([True, True, False] if oversized else [True, True])
    sent = _first_solver_request_after_edit(bodies)
    assert sent.count(MARKER) == sent.count(b"Receipt for floor fixture: " + CLEARING) == 1
    assert sent.count(b"[CLAUSES NOT YET COVERED: pkg/__init__.py]") == 1
    assert sent.count(b"[Micrograph invariant]") == (0 if oversized else 1)
    assert sent.count(b"Preserve this follow-up from the user.") == 1
    receipts = [event for event in events if event.get("request_id") == request_id]
    assert {event["kind"] for event in receipts} >= {
        "request_submitted", "jit_clauses_delivered", "jit_coverage_delivered",
        "jit_clearing_lines_delivered",
    }, detail
    missed = [event["content"] for event in receipts if _kind(event) == "content_delivery_missed"]
    assert missed == (["mg_invariant"] if oversized else [])
    assert sum(_kind(event) == "mg_invariant_delivered" for event in receipts) == (0 if oversized else 1)
    assert sum(raw.count(b"[Micrograph invariant]") for raw in bodies) == (0 if oversized else 1)


@pytest.mark.host_sandbox
def test_requirement_recheck_preserves_newest_user_on_guaranteed_floor(tmp_path: Path) -> None:
    # Let a real green edit fire the notice. Add a follow-up through the
    # assembler, then force the fallback if normal qualification succeeds.
    patch = '''
from hashlib import sha256
from kernel_frame_allocation_capture import normalize_framefit5_candidate_body
from kernel_guaranteed_floor import FloorRequired
from kernel_requirement_recheck import WIRE_TEXT
from kernel_stateframe_framefit5 import FrameFit5Error, _validated_exchange_and_volatile_tail
import kernel_working_set_live as working_set

_render_candidate = render_candidate
_prepare_live = working_set.prepare_live
_target = None
_suffix = {"role": "user", "content": "Keep this follow-up from the user."}
_marker = "REQUIREMENT_RECHECK: your visible checks are green"

def render_candidate(capture, runtime, body):
    global _target
    if _target is None and getattr(runtime, WIRE_TEXT, None):
        _target = capture.request_id
    if capture.request_id == _target:
        capture._framefit5_semantic_messages = [*capture._framefit5_semantic_messages, _suffix]
        capture._framefit5_newest_user_suffix = [_suffix]
    return _render_candidate(capture, runtime, body)

def _prepare_with_floor(capture, runtime, body, **kwargs):
    target = capture.request_id == _target
    if target:
        rows = normalize_framefit5_candidate_body(body, capture=capture, runtime=runtime)["messages"]
        index, content = next(((i, row["content"]) for i, row in enumerate(rows)
                               if _marker in str(row.get("content"))), (-1, ""))
        notice = content[content.index(_marker):] if content else ""
        try:
            _, boundary, _ = _validated_exchange_and_volatile_tail(rows)
        except FrameFit5Error:
            default = len(rows) - int(str(rows[-1].get("content", "")).startswith("[WIRE VOLATILE TAIL]"))
            boundary = next((i for i, row in enumerate(rows) if row["role"] in {"assistant", "tool"}), default)
        capture.journal.emit("test_recheck_preparation", request_id=capture.request_id,
                             recovery=kwargs.get("recovery"), notice_index=index,
                             suffix_index=rows.index(_suffix), exchange_boundary=boundary,
                             notice_sha256=sha256(notice.encode()).hexdigest(), dispatch=False)
    result = _prepare_live(capture, runtime, body, **kwargs)
    if target and kwargs.get("recovery") == "normal":
        raise FloorRequired("exercise requirement recheck through guaranteed floor")
    return result

working_set.prepare_live = _prepare_with_floor
'''
    bodies, _, events, detail = _drive(
        tmp_path, patched="kernel_request_candidate.py", patch=patch,
        switches={"STATEFRAME_REQUIREMENT_RECHECK": "clauses_diff"},
    )
    (green,) = [event for event in events if _kind(event) == "requirement_recheck_green"]
    assert green["mode"] == "clauses_diff"
    (recovery,) = [event for event in events if _kind(event) == "guaranteed_floor_recovery"]
    request_id = recovery["request_id"]
    passes = [event for event in events if _kind(event) == "test_recheck_preparation"
              and event["request_id"] == request_id]
    blocks = [event["suspension"] for event in events if _kind(event) == "working_set_blocked"]
    assert not blocks, (blocks, passes)
    assert [event["recovery"] for event in passes] == ["normal", "floor"]
    assert passes[0]["notice_sha256"] == passes[1]["notice_sha256"]
    assert all(0 <= event["notice_index"] < event["suffix_index"] for event in passes)
    target_events = [event for event in events if event.get("request_id") == request_id]
    assert {_kind(event) for event in target_events} >= {
        "request_submitted", "requirement_recheck_delivered",
    }, detail
    sent = [raw for raw in bodies if b"Keep this follow-up from the user." in raw]
    assert any(raw.count(b"REQUIREMENT_RECHECK: your visible checks are green") == 1
               and b"Your changes so far" in raw for raw in sent), detail
