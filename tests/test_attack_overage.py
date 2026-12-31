"""Keep estimate-only fit pressure separate from dispatch authority and replay."""
from __future__ import annotations

import copy
import hashlib
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import pytest

from kernel_context import FRAME_CEILING_TOKENS, token_estimate
from kernel_final_wire_allocation import build_qualified_request
from kernel_frame_allocation_capture import (
    FrameFit5ImpossibleMinimum, calibrated_estimate, finalize_frame_candidate,
)
from engine_run import start_monitored
from kernel_frame_optional_allocation import identity
from kernel_request_diet import RequestTokenMeter
from kernel_request_seal import RequestSealError
from test_seal_frozen_counter import production_boundary  # noqa: F401


PROMPT_LIMIT = 64
ENDPOINT = "http://127.0.0.1:1/v1"
OPTIONAL_ROW = {"role": "user", "content": "removable draft material " * 40}


@pytest.fixture
def overage(production_boundary, monkeypatch):  # noqa: F811 -- injected pytest fixture
    capture, runtime, body = production_boundary
    runtime.frame_ceiling = FRAME_CEILING_TOKENS
    meter = RequestTokenMeter(disabled=True)
    runtime._request_token_meter = meter
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_PROMPT_TOKEN_BUDGET", PROMPT_LIMIT)
    return capture, runtime, body, meter


def qualify(capture, runtime, body):
    return build_qualified_request(capture, runtime, body, endpoint=ENDPOINT, key="")


def events(capture):
    return [json.loads(line) for line in capture.journal.path.read_text().splitlines()]


def observe_fit(monkeypatch, callback):
    """Observe the real fitter before it measures its detached body."""
    from kernel_stateframe_framefit5 import carry_scoped_continuation_limits

    def observe(messages):
        carry_scoped_continuation_limits(messages)
        callback(messages)

    monkeypatch.setattr("kernel_stateframe_framefit5.carry_scoped_continuation_limits", observe)


def test_minimum_keeps_the_trimmed_body_and_complete_state(overage, monkeypatch):
    from kernel_cache_layout_candidate import compose_stable_guidance

    capture, runtime, body, _meter = overage

    def add_optional(candidate, draft):
        rendered = compose_stable_guidance(candidate, draft)
        rendered["messages"].append(copy.deepcopy(OPTIONAL_ROW))
        return rendered

    monkeypatch.setattr("kernel_cache_layout_candidate.compose_stable_guidance", add_optional)
    monkeypatch.setattr("kernel_request_budget._graceful_trim_optional_messages",
                        lambda draft, **_limits: draft["messages"].remove(OPTIONAL_ROW)
                        if OPTIONAL_ROW in draft["messages"] else None)
    record = qualify(capture, runtime, body)
    assert OPTIONAL_ROW not in record.body["messages"]
    assert capture.request_source_final_delivery == capture._frame_candidate_inputs["receipt"]
    assert capture._frame_candidate_inputs["measurement_identity"] == record.measurement.method


def test_unlisted_mutable_candidate_fields_keep_their_aliases(overage, monkeypatch):
    import kernel_request_candidate

    capture, runtime, body, _meter = overage
    capture.read_contract_wire_fields = {"fitted_messages": []}
    original = kernel_request_candidate.detached_context
    detached = []
    marker = "[fit-owned guidance]"

    def detach(parent, context):
        candidate, child = original(parent, context)
        candidate._attack_alias = candidate.read_contract_wire_fields["fitted_messages"]
        detached.append(candidate)
        return candidate, child

    def add_guidance(rows):
        if marker not in rows[0]["content"]:
            rows[0]["content"] += "\n" + marker
            detached[-1]._attack_alias.append(marker)

    monkeypatch.setattr(kernel_request_candidate, "detached_context", detach)
    observe_fit(monkeypatch, add_guidance)
    record = qualify(capture, runtime, body)
    candidate, = detached
    assert candidate._attack_alias is candidate.read_contract_wire_fields["fitted_messages"]
    assert capture.read_contract_wire_fields == candidate.read_contract_wire_fields
    assert marker in record.body["messages"][0]["content"]


def test_fitter_created_bookmark_transition_survives_minimum(overage, monkeypatch):
    capture, runtime, body, _meter = overage
    monkeypatch.setattr("kernel_code_bookmarks.enabled", lambda: True)
    record = qualify(capture, runtime, body)
    decisions = [row for row in events(capture)
                 if row["kind"] == "code_bookmark_activation_decision"]
    assert decisions and all(row["request_id"] == record.request_id for row in decisions)
    assert capture._code_bookmark_transition == (False, [])


def test_fit_publishes_new_attribute_with_its_minimum(overage, monkeypatch):
    from kernel_cache_layout_candidate import render_cache_candidate
    import kernel_request_candidate

    capture, runtime, body, _meter = overage
    detached = []
    original = kernel_request_candidate.detached_context

    def detach(parent, context):
        candidate, child = original(parent, context)
        detached.append(candidate)
        return candidate, child

    def mark(_messages):
        detached[-1]._attack_fit_request_id = detached[-1].request_id

    def render(candidate, context, draft, **options):
        assert candidate._attack_fit_request_id == candidate.request_id
        return render_cache_candidate(candidate, context, draft, **options)

    monkeypatch.setattr(kernel_request_candidate, "detached_context", detach)
    observe_fit(monkeypatch, mark)
    monkeypatch.setattr("kernel_cache_layout_candidate.render_cache_candidate", render)
    qualify(capture, runtime, body)
    assert detached[0]._attack_fit_request_id == capture.request_id


def test_overage_seal_binds_body_counter_and_request(overage):
    from kernel_frame_optional_allocation import FrameAllocationReplanNeeded

    capture, runtime, body, meter = overage
    record = qualify(capture, runtime, body)
    counter = capture._frame_candidate_counter
    assert record.measurement.prompt_tokens > PROMPT_LIMIT
    assert record.measurement.request_id == record.request_id == counter.request_id
    assert counter.body_digest == identity(record.body)
    assert record.measurement.matches(
        record.body, tokenizer_identity=meter.tokenizer_identity(record.body),
        request_id=capture.request_id, logical_request_id=counter.logical_request_id,
    )
    assert record.measurement.body_sha256 == "sha256:" + hashlib.sha256(record.wire).hexdigest()
    record.validate(capture, runtime)
    altered = record.body
    altered["messages"][0]["content"] += "Different body"
    with pytest.raises(RequestSealError, match="body changed"):
        record.validate(capture, runtime, altered)
    runtime.binding = lambda: {"product_revision": "changed-after-seal"}
    with pytest.raises(FrameAllocationReplanNeeded, match="product revision changed"):
        record.validate(capture, runtime)


@pytest.mark.parametrize("with_witness", [False, True], ids=["without-witness", "with-witness"])
def test_replacement_after_overage_rebinds_the_counter(overage, monkeypatch, with_witness):
    from kernel_completion_owner import establish_lean_request_action_contract
    from kernel_request_reprepare import prepare_replacement
    from kernel_wire_identity import request_wire_id

    capture, runtime, body, _meter = overage
    if with_witness:
        from fixtures import witness_execution_fake

        monkeypatch.setitem(sys.modules, "kernel_witness_execution", witness_execution_fake)
        monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
        verdict = witness_execution_fake.WitnessVerdict(
            "obligation-1", "tests/test_store.py::test_saved", "current-revision",
            "product_red", "The save did not persist.", "receipt-1",
        )
        runtime._test_witness_verdicts = (verdict,)

    capture.request_id = request_wire_id(
        capture.journal, capture.step, body["messages"], purpose="primary", ordinal=1)
    runtime.current_request_id = capture.request_id
    runtime.owner.current_request_id = capture.request_id
    capture.request_action_contract = establish_lean_request_action_contract(
        runtime, body["messages"], body["tools"], request_id=capture.request_id)
    first = qualify(capture, runtime, body)
    # A reduction belongs to the measured request. A replacement that fits at
    # its normal output budget must not inherit the old request's permission.
    capture._hero_output_reserve_reduced = {"request_id": first.request_id, "output_tokens": 1}
    prepare_replacement(runtime, capture, capture._request_preparation_input, first.body,
                        deadline=None, endpoint=ENDPOINT, key="")
    second = capture.qualified_request
    assert first.request_id != second.request_id
    assert second.lineage == first.lineage
    assert second.allocation.identity["generation"] == first.allocation.identity["generation"] + 1
    assert second.measurement.request_id == second.request_id
    assert second.measurement.logical_request_id == first.lineage
    assert capture._hero_output_reserve_reduced is None
    second.validate(capture, runtime)
    if with_witness:
        (pending, block), = capture._expected_witness_reds
        assert pending == verdict
        encoded = json.dumps(block)[1:-1].encode()
        assert first.wire.count(encoded) == second.wire.count(encoded) == 1
        assert runtime._test_witness_verdicts == (verdict,)


def test_exact_over_limit_refuses_before_seal(overage, monkeypatch):
    capture, runtime, body, meter = overage
    monkeypatch.setattr(meter, "measure", lambda _value: (PROMPT_LIMIT + 1, "tokenize"))
    with pytest.raises(FrameFit5ImpossibleMinimum) as refusal:
        qualify(capture, runtime, body)
    assert refusal.value.detail["measure_method"] == "tokenize"
    assert refusal.value.detail["prompt_tokens"] > PROMPT_LIMIT
    assert capture.qualified_request is None


@pytest.mark.parametrize("recovered_count", [PROMPT_LIMIT, PROMPT_LIMIT + 1])
def test_tokenizer_recovers_after_fit(overage, monkeypatch, recovered_count):
    import kernel_final_wire_allocation

    capture, runtime, body, meter = overage
    ready = False
    original_measure = meter.measure
    original_finalize = kernel_final_wire_allocation._finalize_provider_request_body

    def provider_body(*args, **kwargs):
        nonlocal ready
        ready = True
        return original_finalize(*args, **kwargs)

    monkeypatch.setattr(kernel_final_wire_allocation, "_finalize_provider_request_body",
                        provider_body)
    monkeypatch.setattr(meter, "measure", lambda value:
                        (recovered_count, "tokenize") if ready else original_measure(value))
    if recovered_count > PROMPT_LIMIT:
        with pytest.raises(RequestSealError, match="request_tokens_exceed_max_prompt_tokens"):
            qualify(capture, runtime, body)
        assert capture.qualified_request is None
    else:
        record = qualify(capture, runtime, body)
        assert record.measurement.prompt_tokens > PROMPT_LIMIT
        assert capture.request_budget_final_wire["fallback_rejection_method"] == "tokenize"
        assert capture.request_budget_final_wire["fallback_rejection_bound"] == PROMPT_LIMIT


def test_byte_ceiling_still_refuses_an_estimated_minimum(overage):
    capture, runtime, body, _meter = overage
    with pytest.raises(FrameFit5ImpossibleMinimum) as refusal:
        finalize_frame_candidate(runtime, capture, body, frame_counter=token_estimate,
                                 byte_ceiling=16)
    assert refusal.value.detail["request_bytes"] > 16
    assert capture.qualified_request is None


def test_same_prompt_estimate_used_as_frame_count_cannot_refuse(overage, monkeypatch):
    capture, runtime, body, _meter = overage
    monkeypatch.setenv("STATEFRAME_EVICTFIX", "on")
    runtime.frame_ceiling = PROMPT_LIMIT
    fitted = finalize_frame_candidate(runtime, capture, body, frame_counter=token_estimate)
    assert capture._frame_candidate_counter.tokens > runtime.frame_ceiling
    assert capture._frame_candidate_counter.body_digest == identity(fitted)


def test_estimated_minimum_preserves_new_source_deferral(overage, tmp_path, monkeypatch):
    from kernel_request_evidence_closure import build_source_closure
    from kernel_request_source_window import (
        _ensure_target_unit, _render_ranges, project_source_window, reserve_source_unit,
        source_delivery_satisfied, source_revision, verify_final_source_delivery,
    )
    from kernel_stateframe_framefit5 import _framefit5_deferred_paths

    capture, runtime, body, _meter = overage
    source = tmp_path / "sample.py"
    code = "def calculate(subtotal):\n    return subtotal\n"
    source.write_text(code)
    plan = build_source_closure(tmp_path, (source.name,), "Review calculate in sample.py",
                                target_path=source.name).as_dict()
    plan["workspace_authorization"] = {"scope": str(tmp_path), "generation": "0"}
    plan["source_contents"] = {source.name: code}
    reservation = reserve_source_unit(
        code, path=source.name, revision=source_revision(code), max_bytes=1,
        non_source_bytes=1000,
    )
    _ensure_target_unit(plan, source.name, reservation.as_dict())
    capture._request_source_closure_override = plan
    runtime._request_source_closure = plan
    monkeypatch.setattr("kernel_completion_owner._current_tool_admission",
                        lambda _runtime, _name: (True, None))
    window = project_source_window(_render_ranges(
        code.splitlines(keepends=True), [{"start_line": 1, "end_line": 2, "anchors": []}],
        path=source.name, revision=source_revision(code), total_lines=2,
    ), owner="read_reuse_visibility")
    draft = copy.deepcopy(body)
    draft["messages"].insert(1, {"role": "user", "content": window})
    initial_receipt = verify_final_source_delivery(
        plan, draft["messages"], payload=json.dumps(draft).encode())
    assert source_delivery_satisfied(initial_receipt), initial_receipt
    fitted = finalize_frame_candidate(runtime, capture, draft, frame_counter=token_estimate)
    receipt = capture.request_source_final_delivery
    assert source_delivery_satisfied(receipt)
    assert receipt["deferred_paths"] == [source.name]
    assert receipt["deferred_notice_verified"]
    assert receipt["submitted_http_bytes_digest"] == (
        "sha256:" + hashlib.sha256(json.dumps(fitted).encode()).hexdigest())
    paths, _indexes = _framefit5_deferred_paths(fitted["messages"])
    assert source.name in paths
    assert not any("return subtotal" in row["content"] for row in fitted["messages"])


def test_journal_records_ready_budget_before_the_seal(overage):
    capture, runtime, body, _meter = overage
    record = qualify(capture, runtime, body)
    rows = [row for row in events(capture) if row.get("request_id") == record.request_id]
    kinds = [row["kind"] for row in rows]
    minimum = kinds.index("estimated_prompt_minimum_sent")
    advisory = kinds.index("estimated_prompt_overage_advisory", minimum)
    budget = kinds.index("request_budget_final_wire", minimum)
    sealed = kinds.index("qualified_request_sealed")
    assert minimum < advisory < budget < sealed
    assert rows[budget]["status"] == "READY"
    assert rows[budget]["final_validation_failures"] == []
    assert rows[budget]["body_sha256"] == rows[sealed]["body_sha256"]


@pytest.mark.host_sandbox
def test_kill_resume_resends_the_estimate_overage_wire_byte_for_byte(tmp_path):
    from _journal import measurement_events
    from _stateframe_home import isolated_stateframe_home
    from _timeouts import scaled
    from fixtures.process_signals import signal_run_owned
    from stateframe.scripted_endpoint import make_handler
    from test_byte_wall_no_stop import Provider, _complete, read
    from threading import Thread

    repo = tmp_path / "repo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "discount_bug", repo)
    source = repo / "shop" / "pricing.py"
    with source.open("a", encoding="utf-8") as stream:
        stream.write("\nPADDING = '" + "x" * 70_000 + "'\n")
    steps = [
        # Exercise the estimate-only overage while the complete wire still
        # fits the serialized-byte limit enforced by the transport.
        read("shop/pricing.py", max_chars=44_000),
        {"tool": "str_replace", "arguments": {
            "path": "shop/pricing.py", "old_str": "    return round(price * percent / 100, 2)",
            "new_str": "    return round(price * (100 - percent) / 100, 2)",
        }},
        {"tool": "run_tests", "arguments": {"target": "tests/test_pricing.py"}},
        {"tool": "done", "arguments": {"summary": "Fixed the discount and preserved rounding."}},
    ]
    provider = Provider(steps, 1, exact=False)
    requests = []

    class RecordingHandler(make_handler(provider)):
        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                return super().do_POST()
            stream = self.rfile
            raw = stream.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                import gzip

                requests.append(gzip.decompress(raw))
            else:
                requests.append(raw)
            try:
                self.rfile = BytesIO(raw)
                return super().do_POST()
            finally:
                self.rfile = stream

    server = ThreadingHTTPServer(("127.0.0.1", 0), RecordingHandler)
    Thread(target=server.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    run = tmp_path / "run"
    env = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    env.update(STATEFRAME_HOME=isolated_stateframe_home(), STATEFRAME_CHECKPOINT="off",
               STATEFRAME_FINAL_CACHE_LAYOUT="on", STATEFRAME_WORKING_SET_ALLOCATOR="off",
               STATEFRAME_PAGE_LOG="off", PYTHONHASHSEED="0")
    env.pop("LLAMA_CPP_TOKENIZE_URL", None)
    common = ["--endpoint", endpoint, "--quiet", "--json"]
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", "Fix apply_discount in shop/pricing.py. Keep two-decimal rounding and pass tests/test_pricing.py.",
        "--model", "scripted", "--test-python", sys.executable,
        # The hosted default needs a larger server slot than the scripted endpoint offers.
        "--profile", "r2hc3",
        "--run-dir", str(run), "--max-turns", "6", "--no-run-env", *common,
    ]
    try:
        with start_monitored(command, env=env, run_dir=run, expected_seconds=900,
                             step="overage before interruption") as process:
            deadline = time.monotonic() + scaled(900)
            try:
                while not provider.waiting.wait(0.05):
                    if process.poll() is not None:
                        stdout, stderr = process.communicate()
                        pytest.fail(stdout + stderr)
                    assert time.monotonic() < deadline, "Overage request did not reach the provider"
            finally:
                if process.poll() is None:
                    signal_run_owned(run, process, signal.SIGKILL, deadline=deadline,
                                     what="estimate-only resume", group=True,
                                     require_checkpoint_saved=False)
                provider.release.set()
                process.communicate(timeout=scaled(30))
        before = {path.name: path.read_bytes() for path in (run / "wire").glob("*.request.json")}
        assert len(before) == 2
        from kernel_request_budget import ENDPOINT_MAX_REQUEST_BYTES, ENDPOINT_PROMPT_TOKEN_BUDGET
        interrupted = sorted(before)[-1]
        assert len(before[interrupted]) <= ENDPOINT_MAX_REQUEST_BYTES
        estimate = calibrated_estimate(json.loads(before[interrupted]), RequestTokenMeter(disabled=True))
        assert estimate > ENDPOINT_PROMPT_TOKEN_BUDGET
        stdout, stderr = _complete(
            [sys.executable, "-m", "stateframe", "resume", str(run), *common],
            env, run, timeout=scaled(900))
    finally:
        server.shutdown()
        server.server_close()
    assert json.loads(stdout)["succeeded"] is True, stdout + stderr
    provider.assert_consumed()
    for name, wire in before.items():
        assert (run / "wire" / name).read_bytes() == wire
    assert requests[1] == before[interrupted] == requests[2]
    assert any(row["kind"] == "estimated_prompt_overage_advisory"
               for row in measurement_events(run))
