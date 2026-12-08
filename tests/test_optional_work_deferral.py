"""Optional post-green work must leave one real verify/submit request in hand."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

import kernel_green_lock
import kernel_measurement
import kernel_post_green_menu
from kernel_pilot import ParentBudgetExhausted, ParentMeter
from probes import react_repair

EVENT = "optional_work_deferred_for_submission"


class Journal:
    def __init__(self, path):
        self.path = path
        self.task_id = "task"
        self.manifest = {}
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))

    def kinds(self, kind):
        return [fields for name, fields in self.events if name == kind]


def _runtime(tmp_path, *, limit, used, green=True):
    parent = ParentMeter(attempts=1, steps=None, enforce=False, provider_limit=limit)
    parent.used["model_calls"] = used
    runtime = SimpleNamespace(
        parent=parent, journal=Journal(tmp_path / "audit" / "events.jsonl"),
        owner=SimpleNamespace(current_step=3), snapshot_id="snap", model=None, green=green)
    return runtime


@pytest.fixture
def sends(monkeypatch):
    """Replace the transport so a deferred call is provable: nothing may reach it."""
    sent = []

    class FakeCapture:
        def __init__(self, *args, **kwargs):
            self.args = args

        def send(self, body, api, key, **kwargs):
            sent.append(body)
            return {"message": {"content": "answer"}, "finish_reason": "stop"}

    monkeypatch.setattr(kernel_measurement, "RequestCapture", FakeCapture)
    return sent


@pytest.fixture
def green(monkeypatch):
    state = {"green": True}
    monkeypatch.setattr(kernel_green_lock, "current_public_verdict_is_green",
                        lambda runtime: bool(getattr(runtime, "green", state["green"])))
    return state


def _testmaker_provider(runtime, tmp_path):
    return react_repair._testmaker_provider(runtime, tmp_path / "root", "http://127.0.0.1:1", "k")


def test_testmaker_retry_is_not_sent_at_last_slot_and_submission_still_admitted(
        tmp_path, sends, green):
    from kernel_optional_work import OptionalWorkDeferred

    runtime = _runtime(tmp_path, limit=10, used=9)
    provider = _testmaker_provider(runtime, tmp_path)
    with pytest.raises(OptionalWorkDeferred):
        provider({"messages": []})
    assert sends == []
    events = runtime.journal.kinds(EVENT)
    assert len(events) == 1
    assert events[0]["site"] == "testmaker"
    assert events[0]["reason"] == "headroom_at_submission_reserve"
    assert events[0]["remaining"] == 1 and events[0]["limit"] == 10 and events[0]["used"] == 9
    # The slot that optional work did not take is still there for the required turn.
    assert runtime.parent.admit_provider(reason="solver turn", optional=False) is not None


def test_testmaker_not_green_proceeds_unchanged(tmp_path, sends, green):
    runtime = _runtime(tmp_path, limit=10, used=9, green=False)
    assert _testmaker_provider(runtime, tmp_path)({"messages": []}) == "answer"
    assert len(sends) == 1
    assert runtime.journal.kinds(EVENT) == []


def test_testmaker_ample_headroom_proceeds_unchanged(tmp_path, sends, green):
    runtime = _runtime(tmp_path, limit=10, used=7)
    assert _testmaker_provider(runtime, tmp_path)({"messages": []}) == "answer"
    assert len(sends) == 1
    assert runtime.journal.kinds(EVENT) == []


def test_testmaker_calls_the_parent_meter_cannot_see_count_against_headroom(
        tmp_path, sends, green):
    from kernel_optional_work import OptionalWorkDeferred

    runtime = _runtime(tmp_path, limit=10, used=6)
    provider = _testmaker_provider(runtime, tmp_path)
    # Worker-thread calls are not charged to the parent meter; each one still spends a slot.
    for _ in range(3):
        provider({"messages": []})
    assert len(sends) == 3
    with pytest.raises(OptionalWorkDeferred):
        provider({"messages": []})
    assert len(sends) == 3


def test_decide2_auxiliary_is_not_sent_at_last_slot(tmp_path, sends, green):
    from kernel_optional_work import OptionalWorkDeferred

    runtime = _runtime(tmp_path, limit=5, used=4)
    with pytest.raises(OptionalWorkDeferred):
        react_repair._guarded_decide2_choice(runtime, {"messages": []}, "http://x", "k")
    assert sends == []
    assert runtime.parent.used["model_calls"] == 4, "a deferred call must not be charged"
    events = runtime.journal.kinds(EVENT)
    assert [e["site"] for e in events] == ["decide2"]


def test_decide2_not_green_or_ample_headroom_reaches_the_transport(tmp_path, monkeypatch, green):
    calls = []
    monkeypatch.setattr(react_repair, "_capture_decide2_choice",
                        lambda runtime, body, api, key, **kw: calls.append(body) or {"ok": 1})
    not_green = _runtime(tmp_path, limit=5, used=4, green=False)
    ample = _runtime(tmp_path, limit=50, used=4)
    assert react_repair._guarded_decide2_choice(not_green, {"a": 1}, "u", "k") == {"ok": 1}
    assert react_repair._guarded_decide2_choice(ample, {"a": 2}, "u", "k") == {"ok": 1}
    assert len(calls) == 2


def test_typed_refusal_of_optional_call_stops_optional_work_not_the_run(
        tmp_path, monkeypatch, green):
    from kernel_optional_work import optional_work_allowed

    def refused(*args, **kwargs):
        raise ParentBudgetExhausted("model_calls", "provider_cap_exhausted")

    monkeypatch.setattr(react_repair, "_capture_decide2_choice", refused)
    runtime = _runtime(tmp_path, limit=500, used=3)
    assert optional_work_allowed(runtime, site="probe")
    with pytest.raises(ParentBudgetExhausted):
        react_repair._guarded_decide2_choice(runtime, {}, "u", "k")
    # Plenty of slots remain, but the refusal is the only view of a cost ceiling.
    assert not optional_work_allowed(runtime, site="testmaker")
    reasons = [e["reason"] for e in runtime.journal.kinds(EVENT)]
    assert reasons == ["budget_refusal_latched"]
    # The post-green menu collapses to the submission turn instead of reopening work.
    monkeypatch.setattr(kernel_post_green_menu, "reopen_instead_of_sole_submission",
                        lambda *a, **k: True)
    runtime.stateframe_post_green_work_menu_mode = "on"
    from kernel_done_challenge_once import _post_green_reopen
    assert _post_green_reopen(runtime, "rev", ("c1",)) is False


def test_refusal_while_not_green_changes_nothing(tmp_path, monkeypatch, green):
    from kernel_optional_work import note_refusal, optional_work_allowed

    runtime = _runtime(tmp_path, limit=500, used=3, green=False)
    note_refusal(runtime, "decide2", ParentBudgetExhausted("model_calls", "closure_reserve"))
    assert optional_work_allowed(runtime)
    assert runtime.journal.kinds(EVENT) == []


def test_post_green_reopen_is_declined_at_last_slot_and_allowed_with_headroom(
        tmp_path, monkeypatch, green):
    from kernel_done_challenge_once import _post_green_reopen

    monkeypatch.setattr(kernel_post_green_menu, "reopen_instead_of_sole_submission",
                        lambda *a, **k: True)
    tight = _runtime(tmp_path, limit=10, used=9)
    tight.stateframe_post_green_work_menu_mode = "on"
    assert _post_green_reopen(tight, "rev", ("c1",)) is False
    assert [e["site"] for e in tight.journal.kinds(EVENT)] == ["post_green_reopen"]
    roomy = _runtime(tmp_path, limit=100, used=9)
    roomy.stateframe_post_green_work_menu_mode = "on"
    assert _post_green_reopen(roomy, "rev", ("c1",)) is True


def test_work_window_closes_at_last_slot(tmp_path, monkeypatch, green):
    monkeypatch.setattr(kernel_post_green_menu, "open_clause_ids", lambda runtime: ("c1",))

    def window(runtime):
        lock = SimpleNamespace(runtime=runtime, terminal_engaged=True, _green_revision="r",
                               _repair_blocks_done_refusal=lambda: None)
        return kernel_post_green_menu.window_open(lock)

    for runtime, expected in ((_runtime(tmp_path, limit=10, used=9), False),
                              (_runtime(tmp_path, limit=100, used=9), True)):
        runtime.stateframe_post_green_work_menu_mode = "on"
        assert window(runtime) is expected


def test_unbounded_or_unmetered_runtime_never_consults_the_verdict(tmp_path, monkeypatch):
    from kernel_optional_work import optional_work_allowed

    def boom(runtime):
        raise AssertionError("verdict evaluated although headroom is unknown or ample")

    monkeypatch.setattr(kernel_green_lock, "current_public_verdict_is_green", boom)
    assert optional_work_allowed(SimpleNamespace())
    unbounded = SimpleNamespace(parent=ParentMeter(attempts=1, steps=None, enforce=False))
    assert optional_work_allowed(unbounded)
    assert optional_work_allowed(_runtime(tmp_path, limit=100, used=1))


def test_budget_refusal_is_distinct_from_transport_error():
    from kernel_measurement import HarnessTransportError, ProviderRateLimitError
    from kernel_optional_work import OptionalWorkDeferred, is_budget_refusal

    assert is_budget_refusal(ParentBudgetExhausted("model_calls", "provider_cap_exhausted"))
    assert is_budget_refusal(OptionalWorkDeferred("testmaker", "x"))
    quota = ProviderRateLimitError(attempts=1, error_type="HTTPError", server_error=None,
                                   attempt_reasons=(), quota_exhausted=True)
    plain = ProviderRateLimitError(attempts=1, error_type="HTTPError", server_error=None,
                                   attempt_reasons=(), quota_exhausted=False)
    assert quota.quota_exhausted is True and is_budget_refusal(quota)
    assert not is_budget_refusal(plain)
    assert not is_budget_refusal(HarnessTransportError(
        attempts=1, error_type="TimeoutError", http_status=None, relay_error=None))
    assert not is_budget_refusal(ValueError("x"))


@pytest.mark.parametrize("error", [
    ParentBudgetExhausted("model_calls", "provider_cap_exhausted"),
    pytest.param("deferred", id="deferred"),
])
def test_witness_author_does_not_retry_a_budget_refusal(tmp_path, monkeypatch, error):
    import kernel_blind_witness as witness

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    from kernel_optional_work import OptionalWorkDeferred

    if error == "deferred":
        error = OptionalWorkDeferred("decide2", "headroom_at_submission_reserve")
    calls = []

    def call(prompt, limit):
        calls.append(prompt)
        raise error

    spec = "Return 7 from read_value."
    authored = witness.author_witnesses(
        [{"id": "O1", "clause": "1", "obligation": spec}], spec_text=spec, repo_root=tmp_path,
        call=call, window=4096, cap=1024, journal={})
    assert authored == {}
    assert len(calls) == 1, "a budget refusal was retried like a transport failure"


def test_ordinary_failure_still_gets_its_one_retry(tmp_path, monkeypatch):
    import kernel_blind_witness as witness

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")

    calls = []

    def call(prompt, limit):
        calls.append(prompt)
        raise RuntimeError("provider hiccup")

    spec = "Return 7 from read_value."
    witness.author_witnesses(
        [{"id": "O1", "clause": "1", "obligation": spec}], spec_text=spec, repo_root=tmp_path,
        call=call, window=4096, cap=1024, journal={})
    assert len(calls) == 2


def test_testmaker_start_is_gated_when_no_run_is_active(tmp_path, monkeypatch, green):
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on")
    started = []
    import kernel_testmaker
    monkeypatch.setattr(kernel_testmaker, "fire", lambda *a, **k: started.append(1) or 5)
    tight = _runtime(tmp_path, limit=10, used=9)
    roomy = _runtime(tmp_path, limit=100, used=9)
    assert react_repair._run_testmaker(tight, {}, "", tmp_path, "api", "k", trigger="green") == 0
    assert started == []
    assert react_repair._run_testmaker(roomy, {}, "", tmp_path, "api", "k", trigger="green") == 5
    assert started == [1]
