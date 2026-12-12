"""Exact qualification at the final release byte refusal."""
from dataclasses import replace
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

import test_working_set_cutover
from test_working_set_render import snapshot, source

hook = test_working_set_cutover.hook


def _release_wall(hook, monkeypatch, *, more_choices=False):
    from kernel_request_diet import RequestTokenMeter
    from kernel_working_set_allocator import DEFERRED, FULL
    from kernel_working_set_prepare import prepare_candidate
    from kernel_working_set_render import render_assignment
    from kernel_working_set_stop import ReasonCode

    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "off")
    _, capture, runtime, body = hook
    body["messages"][1] = {"role": "user", "content": "Task: fix\n" + "¶" * 710}
    # A retained recovery source must stay full. Ordinary due pages can now
    # shrink to the byte cap before exact qualification is reached.
    target = replace(source("target", "VALUE = 1\n" + "#" * 77_000 + "\n",
                            state="RESIDENT"), recovery_pin=True)
    sibling = source("sibling", "spare\n" * 300, first=9, state="RESIDENT")
    sources = [target, sibling]
    if more_choices:
        sources.append(source("extra", "def extra(): pass\n", first=5, state="RESIDENT"))
    frozen = snapshot(*sources, body=body, cap=82_026, context_limit=65_536)
    full = {slot.key: FULL for slot in sources}
    rich = render_assignment(frozen, full)
    release = prepare_candidate(frozen)
    if more_choices:
        assert release.reason is ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED
        assert release.proof is None
    else:
        assert release.reason is ReasonCode.FLOOR_INFEASIBLE
        # The target is pinned. These are the only two legal assignments.
        floor = min((rich.wire, render_assignment(frozen, {**full, "sibling": DEFERRED}).wire), key=len)
        release.proof.validate()
        assert release.proof.mandatory_wire == floor
        assert len(floor) > frozen.byte_cap
    paged_body = {**body, "messages": [body["messages"][0],
                  {"role": "user", "content": "Task: fix (short rival)"}, *body["messages"][2:]]}
    shorter = render_assignment(replace(frozen, fixed_body=json.dumps(paged_body).encode()),
                               full)
    assert len(shorter.wire) <= frozen.byte_cap < len(rich.wire)
    meter = RequestTokenMeter(tokenizer=lambda _: [1] * 100, template_overhead_tokens=0)
    meter.bind_request(capture.request_id, capture.request_id)
    monkeypatch.setattr("kernel_working_set_shadow.freeze_shadow", lambda *a, **kw: frozen)
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *a, **kw: meter)
    monkeypatch.setenv("STATEFRAME_A9_BYTE_WALL_RECOVERY", "on")
    return capture, runtime, body, frozen, rich, shorter, meter


def _fallbacks(monkeypatch, runtime, shorter, *, reclaim=None):
    """Supply the other writers' interfaces with a fitting rival."""
    from kernel_request_evidence_closure import TicketIdentity

    plan = runtime._request_source_closure
    calls = []

    def project(rendered):
        calls.append("reclaim")
        return reclaim

    def pages(snapshot, *, original_task, closure_inputs):
        calls.append("paging")
        assert original_task == b"fix"
        assert closure_inputs.paths == ("a.py",)
        yield SimpleNamespace(rendered=shorter, closure=plan, task_handle=None)

    monkeypatch.setattr("kernel_request_evidence_closure.ticket_identity_for_runtime",
                        lambda runtime: TicketIdentity("test", "fix"))
    monkeypatch.setattr("kernel_request_source_window.editable_product_paths",
                        lambda runtime: ("a.py",))
    monkeypatch.setattr("kernel_working_set_reclaim.project_duplicate_envelope", project)
    monkeypatch.setattr("kernel_working_set_paging.iter_paged_candidates", pages)
    return calls


def _prepare(capture, runtime, body, *, final_check=None):
    from kernel_working_set_live import prepare_live

    return prepare_live(capture, runtime, body, dialect="llama.cpp", reasoning_mode="off",
                        final_check=final_check)


@pytest.mark.parametrize("transport_cap", [None, 82_026], ids=["calibrated", "hard-limit"])
def test_exact_qualification_precedes_duplicate_envelope_recovery(hook, monkeypatch, transport_cap):
    from kernel_request_diet import RequestTokenMeter, _tokenization_content
    from kernel_working_set_prepare import richest_release_candidate
    from test_a9_reclaim import _rank_one
    from test_working_set_prepare import source as resident_source

    _, capture, runtime, body = hook
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "on")
    frozen = _rank_one("plain", history=False).certificate.snapshot
    envelope = json.loads(frozen.fixed_body)
    # The capture owns this user-supplied suffix even when its text begins
    # with the same marker as the actual host frame.
    capture._framefit5_newest_user_suffix = (envelope["messages"][3],)
    envelope["messages"][0]["content"] += "z" * (82_026 - frozen.byte_cap)
    frozen = replace(frozen, byte_cap=82_026, fixed_body=json.dumps(envelope).encode(),
                     sources=(frozen.sources[0], resident_source("sibling", "z" * 4498 + "\n",
                                                                ordinal=2)))
    rich = richest_release_candidate(frozen)
    assert len(rich.wire) > frozen.byte_cap
    capture._transport_byte_ceiling = transport_cap
    counted = []

    def tokenize(content):
        counted.append(content)
        return [1] * 21_908

    meter = RequestTokenMeter(tokenizer=tokenize, template_overhead_tokens=0)
    meter.bind_request(capture.request_id, capture.request_id)
    monkeypatch.setattr("kernel_working_set_shadow.freeze_shadow", lambda *a, **kw: frozen)
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *a, **kw: meter)

    _, prepared = _prepare(capture, runtime, body)
    full_prompt = _tokenization_content(json.loads(rich.wire))
    if transport_cap is None:
        assert counted[0] == full_prompt
        assert prepared.wire == rich.wire
        assert prepared.measurement.method == "tokenize"
        assert prepared.measurement.prompt_tokens == 21_908
        assert dict(prepared.rendered.certificate.assignment)["sibling"] == "FULL"
    else:
        assert full_prompt not in counted
        assert len(prepared.wire) <= transport_cap
        assert dict(prepared.rendered.certificate.assignment)["sibling"] == "DEFERRED"


def test_full_captured_read_precedes_an_admissible_degraded_assignment(hook, monkeypatch):
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate

    capture, runtime, body, frozen, _, _, _ = _release_wall(hook, monkeypatch)
    target, sibling = frozen.sources
    due = replace(target, state="DUE", recovery_pin=False, capture_ids=("actual-read",))
    frozen = replace(frozen, sources=(due, sibling))
    reduced = prepare_candidate(frozen)
    assert isinstance(reduced, PreparedCandidate)
    assert dict(reduced.rendered.certificate.assignment)[due.key] != "FULL"
    monkeypatch.setattr("kernel_working_set_shadow.freeze_shadow", lambda *args, **kwargs: frozen)
    _, prepared = _prepare(capture, runtime, body)
    assert dict(prepared.rendered.certificate.assignment)[due.key] == "FULL"
    assert any(due.payload in message.get("content", "") for message in json.loads(prepared.wire)["messages"])
    assert prepared.measurement.method == "tokenize"
    assert frozen.byte_cap < len(prepared.wire) <= prepared.cap


def test_recovery_recertifies_output_before_real_final_validator(hook, monkeypatch):
    from kernel_working_set_live import prepare_live

    capture, runtime, body, _, _, _, _ = _release_wall(hook, monkeypatch)
    monkeypatch.setattr("kernel_request_seal.context_window_and_margin", lambda _: (150, 10))
    checked = []

    def validate(proposal, closure):
        assert json.loads(proposal.wire)["max_tokens"] == 40
        assert capture._working_set_certificate == proposal.rendered.certificate
        assert capture._frame_candidate_inputs["source_plan"] == closure
        assert capture._frame_candidate_counter.tokens == 100
        checked.append(proposal.wire)
        return True

    sent, prepared = prepare_live(capture, runtime, body, dialect="llama.cpp", reasoning_mode="off",
                                  final_check=validate, _fit_output_for_seal=True)
    assert checked == [prepared.wire]
    assert sent == json.loads(checked[0])


def test_exactly_measured_fallback_binds_its_new_snapshot(hook, monkeypatch):
    import kernel_working_set_prepare as prepare
    from kernel_request_diet import RequestTokenMeter

    _, capture, runtime, body = hook
    frozen = snapshot(source("one", "value = 1\n"), body=body)
    monkeypatch.setenv("STATEFRAME_A9_BYTE_WALL_RECOVERY", "on")
    monkeypatch.setattr("kernel_working_set_shadow.freeze_shadow", lambda *args, **kwargs: frozen)
    meter = RequestTokenMeter(tokenizer=lambda _: [1] * 100, template_overhead_tokens=0)
    meter.bind_request(capture.request_id, capture.request_id)
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *args, **kwargs: meter)
    ordinary = prepare.prepare_candidate

    def measured_fallback(*args, **kwargs):
        selected = ordinary(*args, **kwargs)
        cert = selected.rendered.certificate
        unbound = prepare.render_fixed_assignment(replace(cert.snapshot, tokenizer_identity=None),
                                                  assignment=cert.assignment, layout=cert.layout)
        return replace(selected, rendered=unbound)

    monkeypatch.setattr(prepare, "prepare_candidate", measured_fallback)
    checked = []

    def check(proposal, _closure):
        assert proposal.rendered.certificate.snapshot.tokenizer_identity == meter.tokenizer_identity(body)
        checked.append(proposal.wire)
        return True

    _, prepared = _prepare(capture, runtime, body, final_check=check)
    assert checked == [prepared.wire]


@pytest.mark.parametrize("more_choices", [False, True], ids=["proven-byte-floor", "byte-search-exhausted"])
def test_full_page_wins_over_fitting_rival(hook, monkeypatch, more_choices):
    from kernel_working_set_proof import verify_certificate

    capture, runtime, body, frozen, rich, shorter, _ = _release_wall(
        hook, monkeypatch, more_choices=more_choices)
    calls = _fallbacks(monkeypatch, runtime, shorter)
    sent, prepared = _prepare(capture, runtime, body)
    wire = json.dumps(sent).encode()
    cert = prepared.rendered.certificate
    assert wire == rich.wire
    assert hashlib.sha256(wire).hexdigest() == cert.body_sha256
    assert cert.assignment == rich.certificate.assignment
    assert cert.snapshot.byte_cap > frozen.byte_cap
    assert cert.snapshot.tokenizer_identity == prepared.measurement.tokenizer_identity
    assert verify_certificate(wire, cert)
    assert not calls
    assert any(frozen.sources[0].page in row.get("content", "") for row in sent["messages"])
    decision, = [json.loads(line) for line in capture.journal.path.read_bytes().splitlines()
                 if b'"recovery_rank"' in line]
    assert decision["cap_provenance"] == ["calibrated"]
    assert decision["body_sha256"] == cert.body_sha256
    assert sum(decision["section_breakdown"].values()) == len(wire)


@pytest.mark.parametrize("source_label", ["transport", "provider_retry", "caller"])
def test_equal_numeric_hard_cap_cannot_be_promoted(hook, monkeypatch, source_label):
    from kernel_capacity_retry import RetryLimits
    from kernel_final_wire_budget import reconcile_frozen_budget, snapshot_revalidation_inputs
    from kernel_frame_allocation_capture import FrozenRequestCounter
    from kernel_working_set_prepare import render_fixed_assignment

    capture, runtime, body, frozen, rich, shorter, meter = _release_wall(hook, monkeypatch)
    if source_label == "provider_retry":
        capture._capacity_retry_limits = RetryLimits(frozen.byte_cap, 33_344, None)
    elif source_label == "caller":
        capture._caller_byte_ceiling = frozen.byte_cap
    else:
        capture._transport_byte_ceiling = frozen.byte_cap
    calls = _fallbacks(monkeypatch, runtime, shorter)
    offered = []

    def final_check(prepared, closure):
        offered.append(prepared.wire)
        assert len(prepared.wire) <= frozen.byte_cap
        return True

    sent, prepared = _prepare(capture, runtime, body, final_check=final_check)
    assert offered == [shorter.wire]
    assert prepared.cap == frozen.byte_cap
    assert json.dumps(sent).encode() != rich.wire
    assert calls == ["reclaim", "paging"]
    rows = [json.loads(line) for line in capture.journal.path.read_bytes().splitlines()]
    refusal = next(row for row in rows if row.get("recovery_rank") == 1)
    assert refusal["cap_provenance"] == ["calibrated", source_label]
    assert refusal["exact_cap"] == frozen.byte_cap
    assert refusal["prompt_tokens"] is None

    # Exercise the final measurement too. Even if a detached candidate claims a
    # larger exact certificate cap, the frozen hard authority still binds.
    before = capture._working_set_byte_ceilings
    over_limit = json.loads(rich.wire)
    identity = meter.tokenizer_identity(over_limit)
    wide = replace(rich.certificate.snapshot, byte_cap=4 * frozen.byte_cap,
                   tokenizer_identity=identity)
    capture._working_set_certificate = render_fixed_assignment(
        wide, assignment=rich.certificate.assignment, layout=rich.certificate.layout).certificate
    capture._frame_candidate_counter = FrozenRequestCounter.capture(
        over_limit, meter, 100, "tokenize", capture.request_id)
    inputs = snapshot_revalidation_inputs(capture, runtime, over_limit)
    capture._working_set_byte_ceilings = replace(before, transport=None, caller=None, provider_retry=None)
    receipt = reconcile_frozen_budget(capture, runtime, over_limit, frozen_inputs=inputs)
    assert receipt["max_request_bytes"] == frozen.byte_cap
    assert "request_bytes_exceed_max_request_bytes" in receipt["final_validation_failures"]


@pytest.mark.parametrize("limit", ["unavailable", "stale", "frame", "prompt", "context", "protected"])
def test_over_proxy_requires_current_exact_capacity(hook, monkeypatch, limit):
    from kernel_context import token_estimate
    from kernel_working_set_exact import ByteCeilings, trial_measurement
    from kernel_working_set_prepare import qualify_recovery_candidate, richest_release_candidate

    _, _, _, frozen, rich, _, meter = _release_wall(hook, monkeypatch)
    if limit == "unavailable":
        meter._availability = "unavailable"
    elif limit == "stale":
        def drifting(_):
            # Each POST changes the tokenizer identity before its result is usable.
            meter._tokenizer = lambda text: drifting(text)
            return [1] * 100
        meter._tokenizer = drifting
    elif limit == "frame":
        frozen = replace(frozen, frame_limit=token_estimate(json.loads(rich.wire)) - 1)
    elif limit == "prompt":
        frozen = replace(frozen, prompt_limit=99)
    elif limit == "context":
        frozen = replace(frozen, prompt_limit=101, context_limit=202,
                         output_reserve=2, safety_reserve=1)
        meter._tokenizer = lambda _: [1] * 102
    else:
        monkeypatch.setattr("kernel_stateframe_capacity.within_protected_capacity",
                            lambda *a, **kw: False)
    rich = richest_release_candidate(frozen)
    with trial_measurement(meter) as trial:
        trial.stable_identity = True
        assert qualify_recovery_candidate(
            rich, ceilings=ByteCeilings(frozen.byte_cap, None, None, None),
            measure=trial.measure, require_exact=True, floor_bytes=len(rich.wire),
        ) is None
    assert not getattr(meter, "_count_cache", {})
    assert not hasattr(meter, "_evictfix_token_pair")


def test_two_identity_changes_then_stable_exact_fit(hook, monkeypatch):
    capture, runtime, body, _, rich, _, meter = _release_wall(hook, monkeypatch)
    calls = []

    def stable(_):
        calls.append("stable")
        return [1] * 13

    def second(_):
        calls.append("second")
        meter._tokenizer = stable
        return [1] * 20_000

    def first(_):
        calls.append("first")
        meter._tokenizer = second
        return [1] * 30_000

    meter._tokenizer = first
    _, prepared = _prepare(capture, runtime, body)
    assert calls == ["first", "second", "stable"]
    assert prepared.wire == rich.wire
    assert prepared.measurement.prompt_tokens == 13
    assert prepared.measurement.tokenizer_identity == meter.tokenizer_identity(json.loads(rich.wire))


def test_exact_count_identity_cannot_drift_during_final_budget_binding(hook, monkeypatch):
    from kernel_final_wire_budget import reconcile_frozen_budget, snapshot_revalidation_inputs
    from kernel_request_seal import RequestSealError

    capture, runtime, body, _, _, _, meter = _release_wall(hook, monkeypatch)
    sent, _ = _prepare(capture, runtime, body)
    frozen = snapshot_revalidation_inputs(capture, runtime, sent)
    bind = meter.bind_measurement

    def changed_identity(*args, **kwargs):
        return replace(bind(*args, **kwargs), tokenizer_identity="different-tokenizer")

    with monkeypatch.context() as stale:
        stale.setattr(meter, "bind_measurement", changed_identity)
        with pytest.raises(RequestSealError, match="identity changed during budget binding"):
            reconcile_frozen_budget(capture, runtime, sent, frozen_inputs=frozen)
    reconcile_frozen_budget(capture, runtime, sent, frozen_inputs=frozen)
    assert capture._request_measurement.tokenizer_identity == meter.tokenizer_identity(sent)


def test_final_refusal_discards_trial_closure_and_count(hook, monkeypatch):
    capture, runtime, body, _, rich, shorter, meter = _release_wall(hook, monkeypatch)
    calls = _fallbacks(monkeypatch, runtime, shorter, reclaim=shorter)
    original = runtime._request_source_closure.copy()

    def final_check(prepared, closure):
        if prepared.wire == rich.wire:
            closure["trial_only"] = True
            assert getattr(meter, "_evictfix_token_pair", None) is not None
            return False
        assert calls == ["reclaim"]
        assert "trial_only" not in closure
        return True

    _, prepared = _prepare(capture, runtime, body, final_check=final_check)
    assert prepared.wire == shorter.wire
    assert runtime._request_source_closure == original
    assert "trial_only" not in capture._request_source_closure_override
    assert not hasattr(meter, "_evictfix_token_pair")
    capture._working_set_measurement_trial.commit()
    assert len(meter._count_cache) == 1
    assert meter._evictfix_token_pair[0] == prepared.measurement.prompt_tokens


def test_preferred_layout_byte_miss_leaves_release_search_in_charge(hook, monkeypatch):
    import kernel_working_set_prepare as prepare
    from kernel_working_set_stop import ReasonCode

    _, capture, runtime, body = hook
    original = prepare.prepare_candidate
    probes = []
    monkeypatch.setenv("STATEFRAME_A9_BYTE_WALL_RECOVERY", "on")
    monkeypatch.setenv("STATEFRAME_WORKING_SET_STABLE_FIRST", "on")
    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "on")

    def prepare_layout(snapshot, *, measure, **kw):
        probes.append((snapshot.layouts, snapshot.byte_cap))
        if snapshot.layouts == ("stable_first",):
            return prepare.Blocked(ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED,
                                   snapshot.byte_cap + 1, snapshot.byte_cap + 1,
                                   snapshot.byte_cap, ())
        return original(snapshot, measure=measure, **kw)

    def early_offer(_):
        pytest.fail("a preferred-layout probe authorized recovery")

    monkeypatch.setattr(prepare, "prepare_candidate", prepare_layout)
    monkeypatch.setattr(prepare, "richest_release_candidate", early_offer)
    _, chosen = _prepare(capture, runtime, body)
    assert [layouts for layouts, _ in probes] == [("stable_first",), ("plain", "final_cache")]
    assert chosen.cap == probes[1][1]


def test_terminal_plain_retry_offers_only_the_narrowed_layout(hook, monkeypatch):
    import kernel_working_set_prepare as prepare
    from kernel_request_diet import RequestTokenMeter
    from kernel_working_set_stop import ReasonCode
    from test_working_set_cache_layout_failopen import (
        _install_layout_proof, _prefer_final_cache, _prepare as layout_fixture,
    )

    run, capture, _ = layout_fixture(hook, monkeypatch)
    _prefer_final_cache(monkeypatch)
    seen = _install_layout_proof(monkeypatch, {"final_cache"})
    monkeypatch.setenv("STATEFRAME_A9_BYTE_WALL_RECOVERY", "on")
    meter = RequestTokenMeter(tokenizer=lambda _: [1] * 100, template_overhead_tokens=0)
    meter.bind_request(capture.request_id, capture.request_id)
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *_: meter)
    release = prepare.prepare_candidate
    richest = prepare.richest_release_candidate
    attempts = []

    def prepare_layout(snapshot, *, measure, **kw):
        attempts.append(snapshot.layouts)
        if snapshot.layouts == ("plain",):
            return prepare.Blocked(ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED,
                                   snapshot.byte_cap + 1, snapshot.byte_cap + 1,
                                   snapshot.byte_cap, ())
        return release(snapshot, measure=measure, **kw)

    def offer_layout(snapshot):
        assert attempts == [("plain", "final_cache"), ("plain",)]
        assert snapshot.layouts == ("plain",)
        return richest(snapshot)

    monkeypatch.setattr(prepare, "prepare_candidate", prepare_layout)
    monkeypatch.setattr(prepare, "richest_release_candidate", offer_layout)
    _, chosen = run()
    assert seen == ["final_cache", "plain"]
    assert chosen.rendered.certificate.layout == "plain"
    assert chosen.measurement.method == "tokenize"


def test_real_cache_writer_rolls_back_and_active_observer_receives_next_usage(tmp_path, monkeypatch):
    from kernel_continuation_journal import ContinuationJournal
    from kernel_request_diet import RequestTokenMeter, _read_exact_count
    from kernel_working_set_exact import trial_measurement
    from stateframe.startup_cache_writes import writer_scope

    journal = ContinuationJournal(tmp_path, "exactq", {})
    meter = RequestTokenMeter(tokenizer=lambda _: [1] * 7, template_overhead_tokens=0)
    meter.bind_request("trial", "trial")
    meter.attach_journal(journal)
    meter.attach_journal(journal)
    monkeypatch.setattr("kernel_request_diet.wave4_token_counts_enabled", lambda: False)
    slots = {}

    def slot(identity, key, **kwargs):
        path = tmp_path / key
        slots[key] = path
        return path, key

    monkeypatch.setattr(meter, "_persistent_count_slot", slot)
    def make_wire(content):
        return json.dumps({"model": "m", "messages": [
            {"role": "user", "content": content}], "tools": []}).encode()
    diagnostics = []
    try:
        with writer_scope(lambda *a, **kw: diagnostics.append((a, kw))) as writer:
            with trial_measurement(meter) as trial:
                assert trial.measure(make_wire("reject")).prompt_tokens == 7
                assert not writer._pending
            rejected, = slots
            assert not writer._pending and not slots[rejected].exists()
            assert not getattr(meter, "_count_cache", {})
            assert not hasattr(meter, "_evictfix_token_pair")
            with trial_measurement(meter) as trial:
                assert trial.measure(make_wire("reject")).prompt_tokens == 7
                offered = make_wire("accept")
                assert trial.measure(offered).prompt_tokens == 7
                trial.select(offered)
                trial.commit()
            assert len(writer._pending) == 1
            writer.seal()
        accepted, = slots.keys() - {rejected}
        assert _read_exact_count(slots[accepted], accepted) == 7
        assert not slots[rejected].exists()
        assert not diagnostics
        journal.emit("request_submitted", request_id="next", payload_utf8="x" * 400)
        journal.emit("response_received", request_id="next", response={"usage": {"prompt_tokens": 100}})
        assert meter._calibration_samples == 1
        assert meter._minimum_bytes_per_token == 4.0
        assert len(meter._attached_journals) == 1
    finally:
        journal.close()


def _public_exact_case(work, recovery, baseline_profile):
    """Run the real supervisor and capture the exact bytes received by the provider."""
    from io import BytesIO
    import secrets

    from _journal import measurement_events
    from stateframe import cli, profiles, runner
    from stateframe.scripted_endpoint import Script, serve

    repo = work / "repo"
    run = work / "run"
    repo.mkdir(parents=True)
    (repo / "target.py").write_text("from sibling import answer\n", encoding="utf-8")
    page = "def answer():\n    return 1\n"
    notes = "\n".join("# " + str(i) + " λ" * 50 for i in range(200))
    (repo / "sibling.py").write_text(page + notes + "\n", encoding="utf-8")
    (repo / "test_target.py").write_text(
        "from target import answer\n\ndef test_answer():\n    assert answer() == 2\n",
        encoding="utf-8",
    )
    # The pinned release predates profiles.LOCAL, so name the local profile directly.
    switches = profiles.load("r2hc3")
    if recovery:
        # Replay the release's own profile, minus switches the current engine retired
        # (it refuses unconsumed settings at seal time).
        released = json.loads(baseline_profile.read_bytes())["switches"]
        switches = {key: value for key, value in released.items() if key in switches}
    switches["STATEFRAME_CEILING"] = "33344"
    if recovery:
        # Compare the original byte-policy incident under its original profile.
        # Source-first HERO sizing was introduced after the pinned release.
        switches["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
        switches["STATEFRAME_A9_BYTE_WALL_RECOVERY"] = "on"
    profile = work / "profile.json"
    profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": switches}))
    script = Script({"model": "scripted", "tokenize": {"mode": "ok", "record_request_bytes": True},
        "steps": [
            {"tool": "read", "arguments": {"path": "sibling.py", "start_line": 1, "end_line": 2}},
            {"tool": "str_replace", "arguments": {
                "path": "sibling.py", "old_str": "    return 1", "new_str": "    return 2"}},
            {"tool": "run_tests", "arguments": {"target": "test_target.py"}},
            {"tool": "done", "arguments": {"summary": "Updated the answer."}},
        ]})
    server = serve(script)
    provider_wires = []

    class RecordWire(server.RequestHandlerClass):
        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return super().do_POST()
            stream = self.rfile
            wire = stream.read(int(self.headers["Content-Length"]))
            provider_wires.append(wire)
            self.rfile = BytesIO(wire)
            try:
                return super().do_POST()
            finally:
                self.rfile = stream

    server.RequestHandlerClass = RecordWire
    task = ("Change target.py so answer() returns 2. Run test_target.py. "
            "The following Unicode sample is inert reference data.\n" + "😀" * 1700)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("STATEFRAME_PROVIDER", "llama.cpp")
        patch.setenv("SF_LAB_DETFIX3", "on")
        patch.setattr(runner, "secrets", SimpleNamespace(
            token_hex=lambda n: "0123456789abcdef" * 2 if n == 16 else secrets.token_hex(n)))
        try:
            cli.main(["run", "--repo", str(repo), "--task", task, "--profile", str(profile),
                      "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
                      "--run-dir", str(run), "--test-python", sys.executable, "--no-run-env", "--quiet"])
        except SystemExit:
            pass
        finally:
            server.shutdown()
            server.server_close()
    summary = json.loads((run / "summary.json").read_bytes())
    events = measurement_events(run)
    wires = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
    assert wires == provider_wires
    assert [json.loads(wire) for wire in wires] == script.requests
    decisions = [event for event in events if event.get("recovery_rank") is not None]
    captures = [event for event in events if event["kind"] == "read_result"
                and event.get("identity", {}).get("path") == "sibling.py"]
    assert len(captures) == 1
    assert captures[0]["status"] == "OK"
    assert captures[0]["identity"]["payload_sha256"] == hashlib.sha256(page.encode()).hexdigest()
    if recovery:
        from kernel_request_diet import TEMPLATE_OVERHEAD_TOKENS, _tokenization_content

        script.assert_consumed()
        wire = wires[1]
        wire_digest = hashlib.sha256(wire).hexdigest()
        decision, = (row for row in decisions if row["body_sha256"] == wire_digest)
        sent_digests = {hashlib.sha256(sent).hexdigest() for sent in wires}
        assert all(row["body_sha256"] in sent_digests for row in decisions
                   if row["recovery_result"] == "accepted")
        assert decision["recovery_rank"] == 1 and decision["recovery_result"] == "accepted"
        assert decision["source_modes"]["FULL"] >= 2
        assert decision["original_cap"] == 82_026 < len(wire) <= decision["exact_cap"]
        assert decision["cap_provenance"] == ["calibrated"]
        assert wire_digest == decision["body_sha256"]
        assert decision["measurement_method"] == "tokenize"
        assert sum(decision["section_breakdown"].values()) == len(wire)
        request = json.loads(wire)
        assert any(page in str(row.get("content", "")) for row in request["messages"])
        content = _tokenization_content(request)
        assert any(json.loads(raw)["content"] == content for raw in script.tokenize_request_bytes)
        assert decision["prompt_tokens"] == max(1, len(content) // 4) + TEMPLATE_OVERHEAD_TOKENS
        assert any(event["kind"] == "action_receipt" and event["receipt"]["kind"] == "edit"
                   and event["receipt"]["result_class"] == "APPLIED" for event in events)
        assert summary["succeeded"] is True and summary["check_outcome"] == "pass"
        assert summary["files_changed"] == ["sibling.py"]
    else:
        assert len(wires) == 1 and not decisions
        suspension = summary["engine_terminal"]["suspension"]
        assert suspension["reason_code"] == "BYTE_POLICY_DOMAIN_EXHAUSTED"
        assert suspension["floor_bytes"] > suspension["cap"] == 82_026
        assert suspension["due_ordinal"] == 2
    # The full-wire bytes legitimately move between releases (system text, tool menu), so the
    # cross-release comparison is on what reached the provider for the page itself.
    (work / "page-messages.json").write_text(json.dumps(
        [[message for message in json.loads(wire)["messages"] if page in str(message.get("content", ""))]
         for wire in wires[:1]]))


@pytest.mark.host_sandbox
def test_proxy_block_sends_same_full_page_before_wall_can_degrade_it(tmp_path, tmp_path_factory):
    import os
    from pathlib import Path
    import subprocess

    from _stateframe_home import isolated_stateframe_home
    from tools.pinned_tree import pinned_tree

    release = pinned_tree("47db805430cb312c05b5b487cc9ff78771723003", tmp_path_factory)
    current = Path(__file__).resolve().parents[1]
    driver = ("import sys; from pathlib import Path; "
              "from test_a9_exactq import _public_exact_case; "
              "_public_exact_case(Path(sys.argv[1]), sys.argv[2] == 'on', Path(sys.argv[3]))")
    digests = {}
    for label, tree in (("off", release), ("on", current)):
        directory = tmp_path / label
        env = {k: v for k, v in os.environ.items() if not k.startswith("STATEFRAME_")}
        env["STATEFRAME_HOME"] = isolated_stateframe_home()
        env["PYTHONPATH"] = os.pathsep.join(map(str, (
            tree / "src", tree / "src/stateframe/engine", tree / "tests", current / "tests")))
        result = subprocess.run([sys.executable, "-c", driver, str(directory), label,
                                 str(tmp_path / "off/profile.json")], cwd=tree,
                                env=env, text=True, capture_output=True, timeout=300, check=False)
        assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-6000:]
        digests[label] = json.loads((directory / "page-messages.json").read_bytes())
    # Same full page, in the same message, on the first provider request of both trees.
    assert digests["off"][0], "release sent no page-bearing message"
    assert digests["on"][0] == digests["off"][0]
