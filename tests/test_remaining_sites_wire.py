"""Remaining-site delivery through the provider wire and its request receipts."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import kernel_remaining_sites as sites
import kernel_requirement_recheck as recheck
import kernel_wire_delivery as delivery
import pytest
from _journal import measurement_events as _journal
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored, sandbox_test_python
from kernel_measurement import _serialize_final_request_body, _settle_wire_delivery
from test_jit_wire_delivery_e2e import _kind, _step
from test_read_admission_qualification import seal_fixture

from stateframe.runner import resolve_opt_in_switches
from stateframe.scripted_endpoint import Script, serve

ROOT = Path(__file__).resolve().parents[1]
APP = "LEGACY_MODE = True\n"
TASK = "Disable `LEGACY_MODE = True` in app.py and worker.py."
PREFIX = "[host] Ticket sites still containing LEGACY_MODE = True: "
PANEL = PREFIX + "worker.py:1. Sites already changed: app.py."


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="engine sandboxing is exercised on Linux")
def test_current_green_panel_reaches_the_scripted_provider(tmp_path):
    repo, run = tmp_path / "repo", tmp_path / "run"
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text(APP)
    (repo / "worker.py").write_text(APP)
    (repo / "tests/test_app.py").write_text(
        "from app import LEGACY_MODE\n\ndef test_disabled():\n    assert LEGACY_MODE is False\n")

    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
    profile["switches"].update({
        "STATEFRAME_AUTO_VERIFY": "on",
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_REQUIREMENT_RECHECK": "off",
        "STATEFRAME_SPEC_OBLIGATIONS": "off",
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_AUTHORED_WITNESS": "off",
        "STATEFRAME_GAPS_WITNESSES": "off",
        "STATEFRAME_WITNESS_GATE_ALL_DONE": "off",
    })
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    env = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    with pytest.MonkeyPatch.context() as parent_env:
        parent_env.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
        env.update({
            "STATEFRAME_HOME": isolated_stateframe_home(),
            sites.MODE_ENV: "wire",
            "PYTHONPATH": os.pathsep.join(str(ROOT / path) for path in ("src", "src/stateframe/engine")),
        })
    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [
        _step("read", path="app.py"),
        _step("str_replace", path="app.py", old_str=APP, new_str="LEGACY_MODE = False\n"),
        _step("done", summary="Verified the visible checks."),
    ]})
    server = serve(script)
    try:
        with sandbox_test_python(sys.executable) as python:
            result = run_monitored([
                sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
                "--target", "app.py", "--edit", "worker.py", "--check", "tests/test_app.py",
                "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
                "--run-dir", str(run), "--test-python", python, "--no-run-environment",
                "--profile", str(profile_path), "--max-turns", "10", "--quiet",
            ], env=env, expected_seconds=240, run_dir=run)
    finally:
        server.shutdown()
        server.server_close()

    events = _journal(run)
    panels = [raw for raw in script.request_bytes if (PREFIX + "worker.py:1").encode() in raw]
    assert panels, (result.stdout, result.stderr, [e for e in events if _kind(e).startswith("remaining_sites")])
    wire, = panels
    submitted = next(e for e in events if _kind(e) == "request_submitted"
                     and e.get("payload_hash") == "sha256:" + hashlib.sha256(wire).hexdigest())
    receipts = [e for e in events if e.get("request_id") == submitted["request_id"]]
    carried = next(e for e in receipts if _kind(e) == "remaining_sites_carried")
    delivered = next(e for e in receipts if _kind(e) == "remaining_sites_delivered")
    assert carried["sites"] == delivered["sites"] == 1
    assert carried["bytes"] == delivered["content_bytes"]
    assert events.index(submitted) < events.index(delivered)
    assert all(PREFIX.encode() not in raw for raw in script.request_bytes[:2])


@pytest.fixture
def wire_mode(monkeypatch):
    delivery.reset()
    delivery.reset_carry()
    monkeypatch.setenv(sites.MODE_ENV, "wire")
    monkeypatch.setattr(sites, "_WIRE_REQUESTS", {})
    monkeypatch.setattr(recheck, "_green_now", lambda _rt: True)
    monkeypatch.setattr(sites, "_render_remaining_sites", lambda _rt, **_: ("\n" + PANEL, 1))
    events = []
    journal = SimpleNamespace(emit=lambda kind, **fields: events.append({"kind": kind, **fields}))
    yield journal, events
    delivery.reset()
    delivery.reset_carry()


def _offer(journal, request_id="r1"):
    sites.offer_on_wire(object(), request_id=request_id, call_purpose="ORDINARY", journal=journal)


def _prepare(journal, request_id="r1", *, fit=lambda _messages: None):
    messages = [{"role": "user", "content": "Folded tool result"}]
    capture = SimpleNamespace(journal=journal, call_purpose="ORDINARY")
    sites.append_wire_offer(messages, request_id=request_id, call_purpose="ORDINARY", journal=journal)
    fit(messages)
    return _serialize_final_request_body({"messages": messages}, None, request_id, capture)


def _submit(wire, journal, request_id="r1"):
    capture = SimpleNamespace(journal=journal, call_purpose="ORDINARY")
    _settle_wire_delivery(wire, capture, request_id, submitted=True)
    sites.shed_wire_offer(request_id, journal=journal, reason="fitter_cut")


def test_r_h9_wire_without_a_tool_message_survives_final_allocation(
        tmp_path, monkeypatch, wire_mode):
    from kernel_final_wire_allocation import build_qualified_request
    from kernel_request_evidence_closure import TicketIdentity, build_source_closure

    capture, runtime, body, plan, journal, _ = seal_fixture(tmp_path, monkeypatch, task_text=TASK)
    (tmp_path / "app.py").write_text("LEGACY_MODE = False\n")
    ticket = TicketIdentity("task:remaining-sites", TASK)
    plan.update(build_source_closure(tmp_path, ("app.py",), ticket, target_path="app.py").as_dict())
    for number, unit in enumerate(plan["units"]):
        unit["unit_handle"] = f"app:{number}"
    assert all(message["role"] != "tool" for message in body["messages"])
    sites.offer_on_wire(runtime, request_id=capture.request_id, call_purpose="ORDINARY",
                        journal=journal)
    qualified = build_qualified_request(capture, runtime, body, endpoint="http://local/v1", key="")
    wire = _serialize_final_request_body(qualified.body, runtime, capture.request_id, capture)
    assert wire == qualified.wire
    assert all(message["role"] != "tool" for message in json.loads(wire)["messages"])
    assert wire.count(PANEL.encode()) == 1
    assert b'"kind":"remaining_sites_delivered"' not in journal.path.read_bytes()
    _settle_wire_delivery(wire, capture, capture.request_id, submitted=True)
    events = [json.loads(line) for line in journal.path.read_bytes().splitlines()]
    delivered, = [event for event in events if _kind(event) == "remaining_sites_delivered"]
    assert delivered["request_id"] == capture.request_id
    assert delivered["content_bytes"] == len(PANEL.encode())


@pytest.mark.parametrize("mode", ["on", "off"])
def test_legacy_bytes(mode, monkeypatch, wire_mode):
    monkeypatch.setenv(sites.MODE_ENV, mode)
    journal, events = wire_mode
    _offer(journal)
    messages = [{"role": "tool", "content": "prior"}, {"role": "tool", "content": "latest"}]
    expected = [{"role": "tool", "content": "prior"},
                {"role": "tool", "content": "latest" + ("\n" + PANEL if mode == "on" else "")}]
    assert sites.maybe_append_remaining_sites(messages, object()) is (mode == "on")
    assert json.dumps(messages).encode() == json.dumps(expected).encode()
    assert not sites.maybe_append_remaining_sites(messages, object())
    assert not delivery.pending()
    assert not delivery.carried_pending()
    assert not events


def test_shell_switch_validation(monkeypatch):
    monkeypatch.setenv(sites.MODE_ENV, " WIRE ")
    assert resolve_opt_in_switches()[sites.MODE_ENV] == "wire"
    assert sites.enabled()
    assert not sites.maybe_append_remaining_sites([{"role": "tool", "content": "reply"}], object())


def test_repreparation_reuses_the_same_panel_and_settles_once(wire_mode, monkeypatch):
    journal, events = wire_mode
    _offer(journal)
    first = _prepare(journal)
    receipt, = delivery.pending()
    assert not sites._WIRE_REQUESTS["r1"].sent
    monkeypatch.setattr(sites, "_render_remaining_sites", lambda _: pytest.fail("rendered twice"))
    monkeypatch.setattr(recheck, "_green_now", lambda _: pytest.fail("green checked twice"))
    _offer(journal)
    assert _prepare(journal) == first
    assert delivery.pending() == (receipt,)
    _submit(first, journal)
    assert sites._WIRE_REQUESTS["r1"].sent
    assert not delivery.pending()
    assert _prepare(journal) == first
    _submit(first, journal)
    assert [e["kind"] for e in events].count("remaining_sites_delivered") == 1
    assert all(e["kind"] != "remaining_sites_shed" for e in events)


@pytest.mark.parametrize("reason", ["empty", "not_green", "carrier_refused", "fitter_cut", "not_submitted"])
def test_shed_is_journaled(wire_mode, monkeypatch, reason):
    journal, events = wire_mode
    if reason == "empty":
        monkeypatch.setattr(sites, "_render_remaining_sites", lambda _: ("", 0))
    if reason == "not_green":
        monkeypatch.setattr(recheck, "_green_now", lambda _: False)
        monkeypatch.setattr(sites, "_render_remaining_sites", lambda _: pytest.fail("rendered while red"))
    if reason == "carrier_refused":
        monkeypatch.setattr(delivery, "carry", lambda *a, **k: None)
    _offer(journal)
    if reason == "not_submitted":
        assert PANEL.encode() in _prepare(journal)
        sites.shed_wire_offer("r1", journal=journal, reason="not_submitted")
        sites.shed_wire_offer("r1", journal=journal, reason="not_submitted")
    else:
        wire = _prepare(journal, fit=lambda messages: messages.__delitem__(slice(1, None)))
        _submit(wire, journal)
        _submit(wire, journal)
        assert PREFIX.encode() not in wire
    if reason == "fitter_cut":
        missed, = [e for e in events if e["kind"] == "content_delivery_missed"]
        assert missed["content"] == "remaining_sites"
    assert [e for e in events if e["kind"] == "remaining_sites_shed"] == [
        {"kind": "remaining_sites_shed", "dispatch": False, "request_id": "r1", "reason": reason}]
    assert all(e["kind"] != "remaining_sites_delivered" for e in events)


def test_later_panel_replaces_the_earlier_undelivered_offer(wire_mode, monkeypatch):
    journal, events = wire_mode
    _offer(journal, "r1")
    old_panel = _prepare(journal, "r1")
    monkeypatch.setattr(sites, "_render_remaining_sites",
                        lambda _: ("\n" + PANEL.replace("worker.py", "dispatch.py"), 1))
    _offer(journal, "r2")
    new_panel = _prepare(journal, "r2")
    assert b"dispatch.py" in new_panel and b"worker.py" not in new_panel
    assert _prepare(journal, "r1") == old_panel
    _submit(new_panel, journal, "r2")
    assert [(e["request_id"], e["reason"]) for e in events if e["kind"] == "remaining_sites_shed"] == [
        ("r1", "superseded")]
    assert [e["request_id"] for e in events if e["kind"] == "remaining_sites_delivered"] == ["r2"]


def test_renderer_error_is_advisory_and_journaled(wire_mode, monkeypatch):
    journal, events = wire_mode

    def broken(_runtime):
        raise OSError("private workspace detail")

    monkeypatch.setattr(sites, "_render_remaining_sites", broken)
    _offer(journal)
    assert events == [{"kind": "remaining_sites_failed", "dispatch": False,
                       "request_id": "r1", "error_type": "OSError"}]
    assert b"Folded tool result" in _prepare(journal)


def test_guarded_offer_journals_unexpected_failures(wire_mode, monkeypatch):
    """A failure outside offer_on_wire's own guard must not look like an inert panel."""
    journal, events = wire_mode

    def broken(*_args, **_kwargs):
        raise ImportError("missing sibling module")

    monkeypatch.setattr(sites, "offer_on_wire", broken)
    sites.offer_on_wire_guarded(object(), request_id="r9", call_purpose="ORDINARY", journal=journal)
    assert events == [{"kind": "remaining_sites_failed", "dispatch": False,
                       "request_id": "r9", "error_type": "ImportError"}]


def test_guarded_offer_delegates_when_healthy(wire_mode):
    journal, events = wire_mode
    sites.offer_on_wire_guarded(object(), request_id="r1", call_purpose="ORDINARY", journal=journal)
    assert [event["kind"] for event in events] == ["remaining_sites_carried"]


def test_wire_mode_selected_follows_the_switch(monkeypatch):
    monkeypatch.setenv(sites.MODE_ENV, "wire")
    assert sites.wire_mode_selected() is True
    monkeypatch.setenv(sites.MODE_ENV, "on")
    assert sites.wire_mode_selected() is False
