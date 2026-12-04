"""Untouched design clauses at the green and closing boundaries."""
from __future__ import annotations

import io
import json
import os
import sys
import threading
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import kernel_jit_clauses as jit
import kernel_jit_untouched as untouched
import kernel_wire_delivery as delivery
import pytest
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored
from kernel_measurement import _serialize_final_request_body, _settle_wire_delivery
from test_jit_clauses_wiring import Journal
from test_jit_wire_delivery_e2e import (
    ROOT,
    TASK,
    _journal,
    _kind,
    _profile,
    _repo,
    _step,
)

FIXTURE = Path(__file__).parent / "fixtures/jit_untouched"
NOTE = "Clause 1: the dispatcher retries."


@pytest.fixture(autouse=True)
def wire_state():
    delivery.reset()
    delivery.reset_carry()
    yield
    delivery.reset()
    delivery.reset_carry()


def _wire(measurement, request_id="next"):
    messages = []
    delivery.append_carried(messages, request_id=request_id, call_purpose="ORDINARY")
    wire = _serialize_final_request_body({"messages": messages}, measurement, request_id, measurement)
    _settle_wire_delivery(wire, measurement, request_id, submitted=True)
    return wire


def test_real_design_surfaces_untouched_owner_on_first_green(monkeypatch):
    monkeypatch.setenv(untouched.SWITCH, "on")
    monkeypatch.setitem(sys.modules, "kernel_mg_slot", None)
    monkeypatch.delenv(jit.BUDGET_ENV, raising=False)
    state = jit.JitState()
    state._fired.update({"webhook/types.py", "webhook/store.py"})
    measurement = SimpleNamespace(journal=Journal(), jit_clause_state=state,
                                  design_note=(FIXTURE / "design_note.txt").read_text(encoding="utf-8"))
    issue = (FIXTURE / "issue.md").read_text(encoding="utf-8")
    root = FIXTURE / "repo"
    for path in state._fired:
        state._sent.update(jit.matched(measurement.design_note, issue, path, "",
                                       (root / path).read_text(encoding="utf-8")))
    assert state._sent == set(jit.paragraphs(measurement.design_note))

    block = untouched.fire(measurement, {"msg": issue}, "", root, trigger="green")
    assert block is not None
    assert "[UNTOUCHED webhook/worker.py]" in block
    assert block.count("[UNTOUCHED ") <= untouched.MAX_MODULES
    owner_block = block.split("[UNTOUCHED webhook/worker.py]", 1)[1].split("[UNTOUCHED", 1)[0]
    assert "**Clause 14: Configuration validation**" in owner_block
    assert "[UNTOUCHED webhook/types.py]" not in block
    assert "[UNTOUCHED webhook/store.py]" not in block
    wire = _wire(measurement)
    assert b"[UNTOUCHED webhook/worker.py]" in wire
    assert b"**Clause 14: Configuration validation**" in wire
    assert any(kind == "jit_untouched_delivered" and fields["path"] == "webhook/worker.py"
               for kind, fields in measurement.journal.events)
    assert not delivery.pending()


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv(untouched.SWITCH, "on")
    monkeypatch.setitem(sys.modules, "kernel_mg_slot", None)


def _measurement(note=NOTE):
    return SimpleNamespace(design_note=note, journal=Journal())


def _fire(measurement, root, trigger="green"):
    return untouched.fire(measurement, {}, "", root, trigger=trigger)


def _module(root, path="dispatcher.py", source="pass\n"):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")


@pytest.mark.parametrize("value", [None, "off"])
def test_off_keeps_wire_bytes_and_runtime_identical(tmp_path, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(untouched.SWITCH, raising=False)
    else:
        monkeypatch.setenv(untouched.SWITCH, value)
    _module(tmp_path)
    measurement = _measurement()
    before = _wire(measurement)
    assert _fire(measurement, tmp_path) is None
    assert _fire(measurement, tmp_path, "done") is None
    assert _wire(measurement) == before
    assert not untouched.used(measurement)
    assert not measurement.journal.events and not delivery.pending()


def test_switch_is_validated_and_forwarded_to_engine(monkeypatch):
    from stateframe import runner

    assert untouched.mode({}) == "off"
    assert untouched.mode({untouched.SWITCH: " ON "}) == "on"
    for invalid in ("", "yes", "junk"):
        with pytest.raises(ValueError, match=untouched.SWITCH):
            untouched.mode({untouched.SWITCH: invalid})
    monkeypatch.setenv(untouched.SWITCH, "on")
    assert runner.resolve_opt_in_switches()[untouched.SWITCH] == "on"


@pytest.mark.parametrize("first", ["green", "done"])
def test_only_first_boundary_fires(tmp_path, enabled, first):
    _module(tmp_path)
    measurement = _measurement()
    measurement.jit_clause_state = jit.JitState()
    block = _fire(measurement, tmp_path, first)
    assert block and NOTE in block
    assert _fire(measurement, tmp_path) is None
    assert _fire(measurement, tmp_path, "done") is None
    assert measurement.journal.events == [("jit_untouched_fired", {
        "trigger": first, "modules": ["dispatcher.py"], "bytes": len(block.encode()),
        "edge": untouched.EDGE, "dispatch": False,
    })]
    # An untouched advisory leaves the first-write dedup state alone.
    assert not measurement.jit_clause_state._sent
    assert NOTE.encode() in _wire(measurement)
    assert NOTE.encode() not in _wire(measurement, "later")


@pytest.mark.parametrize("source", ["jit", "receipt"])
def test_already_written_module_sends_nothing(tmp_path, enabled, source):
    _module(tmp_path)
    measurement = _measurement()
    if source == "jit":
        measurement.jit_clause_state = jit.JitState()
        measurement.jit_clause_state._fired.add("dispatcher.py")
    else:
        measurement.owner = SimpleNamespace(_receipts=[{
            "kind": "shell_effect", "result_class": "APPLIED", "changed_files": [{"path": "dispatcher.py"}],
        }])
    assert _fire(measurement, tmp_path) is None
    assert untouched.used(measurement)
    assert _fire(measurement, tmp_path, "done") is None
    assert measurement.journal.events == [("jit_untouched_skipped", {
        "reason": "none", "trigger": "green", "dispatch": False,
    })]
    assert not delivery.carried_pending() and not delivery.pending()


def test_done_can_retry_if_green_had_no_design_note(tmp_path, enabled):
    _module(tmp_path)
    measurement = _measurement(None)
    assert _fire(measurement, tmp_path) is None
    assert not untouched.used(measurement)
    assert measurement.journal.events == [("jit_untouched_skipped", {
        "reason": "no_note", "trigger": "green", "dispatch": False,
    })]
    measurement.design_note = NOTE
    assert _fire(measurement, tmp_path, "done") == untouched.render([("dispatcher.py", [NOTE])])
    assert untouched.used(measurement)


def test_module_order_caps_and_product_walk(tmp_path, monkeypatch):
    for path in ("alpha.py", "bravo.py", "charlie.py", "delta.py", "tests/bravo.py",
                 "pkg/tests/bravo.py", ".hidden/bravo.py", "venv/bravo.py", "__pycache__/bravo.py",
                 "build/bravo.py", "__init__.py", "test_bravo.py", "alias.py", "\nbravo.py"):
        if path == "alias.py":
            (tmp_path / path).symlink_to(tmp_path / "bravo.py")
        else:
            _module(tmp_path, path, "class ModuleSymbol: pass\n" if path == "bravo.py" else "pass\n")
    note = "alpha label\n\nbravo label\n\ncharlie label\n\ndelta label\n\nModuleSymbol contract"
    items = untouched.untouched_modules(tmp_path, set(), note, "")
    assert [path for path, _ in items] == ["bravo.py", "alpha.py", "charlie.py"]
    monkeypatch.setattr(untouched, "MAX_FILES", 2)
    assert [path for path, _ in untouched.untouched_modules(tmp_path, set(), note, "")] == ["alpha.py"]


def test_owner_ranking_uses_written_matches_and_source_definitions(tmp_path):
    _module(tmp_path, "aggregator.py", "class GenericThing: pass\n")
    _module(tmp_path, "dispatcher.py", "class DispatchHandler: pass\nasync def handle_updates(): pass\n")
    _module(tmp_path, "ledger.py", "class WrittenRecord: pass\n")
    weak_class = "Clause 1: dispatchhandler and genericthing labels."
    shared = "Clause 2: dispatcher calls ledger and genericthing."
    prior = "Clause 3: dispatcher works with WrittenRecord and genericthing."
    new = "Clause 4: handle_updates validates inputs."
    own_class = "Clause 5: DispatchHandler emits a summary."
    note = f"{weak_class}\n\n{shared}\n\n{prior}\n\n{new}\n\n{own_class}"

    assert untouched.untouched_modules(tmp_path, {"ledger.py"}, note, "") == [
        ("dispatcher.py", [new, own_class, prior, shared, weak_class]),
        ("aggregator.py", [weak_class, shared, prior]),
    ]


def test_shared_byte_budget_skips_oversized_paragraphs(tmp_path, enabled, monkeypatch):
    _module(tmp_path)
    _module(tmp_path, "reporter.py")
    oversized = "Clause 3: dispatcher rolls back. " + "Retain the prior value. " * 20 + "Log the outcome."
    new = "Clause 7: dispatcher emits café status."
    other = "Clause 8: reporter emits a summary."
    note = f"{oversized}\n\n{new}\n\n{other}"
    measurement = _measurement(note)
    budget = len(untouched.render([("dispatcher.py", [new]), ("reporter.py", [other])]).encode())
    monkeypatch.setenv(jit.BUDGET_ENV, str(budget))
    block = _fire(measurement, tmp_path)
    assert block == untouched.render([("dispatcher.py", [new]), ("reporter.py", [other])])
    assert len(block.encode()) == budget
    monkeypatch.setenv(jit.BUDGET_ENV, str(budget - 1))
    assert untouched.untouched_modules(tmp_path, set(), note, "") == [("dispatcher.py", [new])]
    monkeypatch.setenv(jit.BUDGET_ENV, "1")
    assert untouched.untouched_modules(tmp_path, set(), note, "") == []


def test_dedup_is_per_owner_and_preserves_first_write_delivery(tmp_path, enabled):
    _module(tmp_path)
    _module(tmp_path, "reporter.py")
    note = "Clause 1: the dispatcher and reporter record the same result."
    state = jit.JitState()
    measurement = _measurement(note)
    measurement.jit_clause_state = state

    # The same clause belongs in both headers. Only a repeat for the same owner is suppressed.
    block = _fire(measurement, tmp_path)
    assert block == untouched.render([("dispatcher.py", [note]), ("reporter.py", [note])])
    assert measurement._jit_untouched_delivered == {("dispatcher.py", note), ("reporter.py", note)}
    assert untouched.untouched_modules(tmp_path, set(), note, "", delivered={("dispatcher.py", note)}) == [
        ("reporter.py", [note]),
    ]
    assert not state._sent
    first_write = state.block(tool="edit", path="dispatcher.py", new_source="pass\n", root=tmp_path,
                              note=note, issue="", budget_bytes=jit.DEFAULT_BUDGET)
    assert "[CLAUSES FOR dispatcher.py]" in first_write
    assert note in first_write


def test_final_wire_carry_is_stable_across_allocation_passes(tmp_path, enabled):
    _module(tmp_path)
    measurement = _measurement()
    block = _fire(measurement, tmp_path)
    assert block is not None
    expectation, = delivery.pending()
    expected_bytes = block.encode("utf-8")

    allocated = []
    for _ in range(2):
        wire = _wire(measurement, request_id="same-request")
        message, = json.loads(wire)["messages"]
        block_bytes = message["content"].encode("utf-8")
        marker = block_bytes.splitlines()[0]
        assert marker in wire
        allocated.append((block_bytes, sha256(block_bytes).hexdigest(), marker))

    assert allocated[0] == allocated[1] == (expected_bytes, sha256(expected_bytes).hexdigest(), expectation.marker)
    assert not delivery.pending()


def test_slot_offers_each_owner_and_receipts_delivery(tmp_path, enabled, monkeypatch):
    _module(tmp_path)
    _module(tmp_path, "reporter.py")
    slot = ModuleType("kernel_mg_slot")
    offers = []
    slot.offer = lambda **fields: offers.append(fields)
    slot.wire_marker = lambda block: block.partition("\n")[0].split("]")[0] + "]"
    monkeypatch.setitem(sys.modules, slot.__name__, slot)
    measurement = _measurement(NOTE + "\n\nClause 2: the reporter logs an outcome.")

    block = _fire(measurement, tmp_path)
    assert block == "\n\n".join(offer["block"] for offer in offers)
    assert [offer["node_key"] for offer in offers] == ["untouched:dispatcher.py", "untouched:reporter.py"]
    assert not delivery.carried_pending()
    for offer, path in zip(offers, ("dispatcher.py", "reporter.py"), strict=True):
        assert offer == {
            "name": "mg_untouched", "block": offer["block"], "marker": f"[UNTOUCHED {path}]",
            "priority": 4, "node_key": f"untouched:{path}", "measurement": measurement,
            "node_hash": sha256(offer["block"].encode()).hexdigest(),
        }
    # The fake slot selects these offers. Serialization, including receipts, is real.
    body = {"messages": [{"role": "user", "content": offer["block"]} for offer in offers]}
    _serialize_final_request_body(body, measurement, "slot-wire", measurement)
    assert [fields["path"] for kind, fields in measurement.journal.events if kind == "jit_untouched_delivered"] == [
        "dispatcher.py", "reporter.py",
    ]
    assert not delivery.pending()


def test_failure_is_advisory(tmp_path, enabled, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("details should stay private")

    monkeypatch.setattr(untouched, "untouched_modules", fail)
    measurement = _measurement()
    assert _fire(measurement, tmp_path) is None
    assert _fire(measurement, tmp_path, "done") is None
    assert not delivery.pending()
    assert measurement.journal.events == [("jit_untouched_failed", {
        "trigger": "green", "error_type": "RuntimeError", "dispatch": False,
    })]


def _jit_subprocess_environment(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    with pytest.MonkeyPatch.context() as env:
        env.setenv("STATEFRAME_HOME", str(home))
        environment.update(
            STATEFRAME_HOME=isolated_stateframe_home(),
            PYTHONPATH=str(ROOT / "src"),
            PYTHONDONTWRITEBYTECODE="1",
        )
    return environment


def test_jit_subprocess_environment_uses_a_private_home(tmp_path, monkeypatch):
    ambient_home = str(Path.home() / ".stateframe")
    monkeypatch.setenv("STATEFRAME_HOME", ambient_home)
    monkeypatch.setenv(untouched.SWITCH, "off")

    environment = _jit_subprocess_environment(tmp_path)

    home = tmp_path / "home"
    assert environment["STATEFRAME_HOME"] == str(home)
    assert home.is_dir()
    assert untouched.SWITCH not in environment
    assert os.environ["STATEFRAME_HOME"] == ambient_home


@pytest.mark.host_sandbox
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="engine sandboxing is exercised on Linux")
@pytest.mark.parametrize("trigger", ["green", "done"])
def test_live_loop_delivers_once_then_accepts_done(tmp_path, trigger):
    from stateframe.scripted_endpoint import Script, ThreadingHTTPServer, make_handler

    repo = _repo(tmp_path)
    _module(repo, "pkg/dispatcher.py")
    green = trigger == "green"
    replacement = "return a + b" if green else "return a + b + 1"
    steps = [_step("str_replace", path="pkg/core.py", old_str="return a - b", new_str=replacement),
             _step("done", summary="Finished.")]
    if not green:
        steps.append(_step("done", summary="Reviewed the advisory."))
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})

    class Handler(make_handler(script)):
        def do_POST(self):  # noqa: N802
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/v1/chat/completions" and not json.loads(raw).get("tools"):
                self._send(200, {"choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": NOTE + "\n\nClause 2: core computes the sum.",
                }}]})
                return
            self.rfile = io.BytesIO(raw)
            super().do_POST()

    profile = _profile(tmp_path)
    document = json.loads(profile.read_text())
    document["switches"].update({
        untouched.SWITCH: "on", jit.SWITCH: "off",
        "STATEFRAME_AUTO_VERIFY": "on" if green else "off",
        "STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE": "on" if green else "off",
    })
    profile.write_text(json.dumps(document))
    environment = _jit_subprocess_environment(tmp_path)
    run = tmp_path / "run"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "10",
             "--profile", str(profile), "--quiet"],
            env=environment, expected_seconds=240, run_dir=run,
        )
    finally:
        server.shutdown()
        server.server_close()

    # The CLI reports failed visible checks separately from the engine accepting a submission.
    assert result.returncode == (0 if green else 1), result.stdout + result.stderr
    script.assert_consumed()
    events = _journal(run)
    fired = [event for event in events if _kind(event) == "jit_untouched_fired"]
    assert [event["trigger"] for event in fired] == [trigger]
    assert any(_kind(event) == "jit_untouched_delivered" for event in events)
    marker = b"[UNTOUCHED pkg/dispatcher.py]"
    assert sum(raw.count(marker) for raw in script.request_bytes) == 1
    assert all(b"[UNTOUCHED pkg/core.py]" not in raw for raw in script.request_bytes)
    assert json.loads((run / "engine-result.json").read_text())["result"]["result"] == "SUBMITTED"
