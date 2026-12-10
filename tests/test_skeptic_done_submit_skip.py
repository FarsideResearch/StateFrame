"""The done-is-submit skeptic audit runs on the real turn loop and journals every skip with a reason."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import kernel_done_deferral as deferral
import kernel_done_open_obligations as obligations
import kernel_v46_mechanism_wiring as wiring

SKIP = "skeptic_skipped"


def _runtime():
    events: list[dict] = []
    runtime = SimpleNamespace(
        journal=SimpleNamespace(emit=lambda kind, **f: events.append({"kind": kind, **f})),
        binding=lambda: {"product_revision": "r1"},
        owner=SimpleNamespace(last_test_exit=0, current_step=3, fn=None),
    )
    return runtime, events


def _reasons(events):
    return [e["payload"]["reason"] for e in events if e["kind"] == SKIP]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DETREASON_SKEPTIC", "on")


def test_skip_not_admissible():
    runtime, events = _runtime()
    assert wiring.done_submit_skeptic_finding(runtime, False) is None
    assert _reasons(events) == ["not_admissible"]


def test_skip_already_running():
    runtime, events = _runtime()
    runtime._v46_skeptic_running = True
    assert wiring.done_submit_skeptic_finding(runtime, True) is None
    assert _reasons(events) == ["already_running"]


def test_skip_same_binding_after_first_audit():
    runtime, events = _runtime()
    wiring.done_submit_skeptic_finding(runtime, True)
    assert "skeptic_fired" in [e["kind"] for e in events]
    assert wiring.done_submit_skeptic_finding(runtime, True) is None
    assert _reasons(events) == ["same_binding"]


def test_switch_off_stays_silent(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DETREASON_SKEPTIC", "off")
    runtime, events = _runtime()
    assert wiring.done_submit_skeptic_finding(runtime, True) is None
    assert not [e for e in events if e["kind"].startswith("skeptic")]


def test_skip_error_logs_type_only(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(wiring, "skeptic_before_completion", boom)
    runtime, events = _runtime()
    assert wiring.done_submit_skeptic_finding(runtime, True) is None
    skips = [e for e in events if e["kind"] == SKIP]
    assert skips[0]["payload"] == {"reason": "error", "error_type": "RuntimeError"}
    assert "secret" not in repr(skips)


def test_skip_journal_failure_never_blocks_done():
    runtime, _ = _runtime()
    runtime.journal = None
    assert wiring.done_submit_skeptic_finding(runtime, False) is None


def _live(tmp_path, monkeypatch, *, tag, done_attempts, refuse_open=False, skeptic="on"):
    from test_spec_obligations_hstack_e2e import _run_live_case, _witness_sources

    monkeypatch.setenv("STATEFRAME_DETREASON_SKEPTIC", skeptic)
    if refuse_open:
        monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")
        monkeypatch.setattr(obligations, "_open_ids", lambda _rt, _receipts: ("O3",))
        monkeypatch.setattr(deferral, "has_pending_deferral", lambda _rt: False)
    else:
        monkeypatch.setattr(obligations, "_open_ids", lambda _rt, _receipts: ())
    return _run_live_case(
        tmp_path, monkeypatch, task_id=f"skeptic-{tag}",
        witness_sources=_witness_sources(setup_broken=False, red=False),
        done_attempts=done_attempts, done_submit_mode="on")


def _kinds(case):
    return [e.get("kind") for e in case.events]


@pytest.mark.host_sandbox
def test_live_done_is_submit_loop_fires_the_skeptic(tmp_path: Path, monkeypatch):
    case = _live(tmp_path, monkeypatch, tag="fired", done_attempts=1)
    kinds = _kinds(case)
    assert "skeptic_fired" in kinds or "skeptic_cleared_by_reused_verification" in kinds
    assert SKIP not in kinds
    assert kinds.index("done_submit_requested") > min(
        i for i, k in enumerate(kinds) if k.startswith("skeptic_"))


@pytest.mark.host_sandbox
def test_live_done_is_submit_loop_switch_off_is_silent(tmp_path: Path, monkeypatch):
    case = _live(tmp_path, monkeypatch, tag="off", done_attempts=1, skeptic="off")
    assert not [k for k in _kinds(case) if k.startswith("skeptic")]
    assert "done_submit_requested" in _kinds(case)


@pytest.mark.host_sandbox
def test_live_second_done_on_same_binding_is_skipped_with_reason(tmp_path: Path, monkeypatch):
    case = _live(tmp_path, monkeypatch, tag="same", done_attempts=2, refuse_open=True)
    kinds = _kinds(case)
    assert kinds.count("done_refused_open_obligations") == 1
    assert kinds.count("skeptic_fired") + kinds.count("skeptic_cleared_by_reused_verification") == 1
    assert [e["payload"]["reason"] for e in case.events if e.get("kind") == SKIP] == ["same_binding"]
