"""Exercise provider accounting with captured responses and no live transport."""
from __future__ import annotations

import json
import lzma
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cache_prefill_economics
import kernel_bounded_http
import pytest
from kernel_measurement import (
    RequestCapture,
    _request_bytes_for_capture,
    backend_accounting,
)
from kernel_run_vitals import RunVitalsAccumulator
from kernel_v43g_guard import usage_counts
from long_horizon_metrics import response_record

from stateframe import _child, inspect_run, runner
from stateframe.replay_tape import Replayer

ENDPOINT = "http://provider.invalid/v1/chat/completions"
WIRE = b'{"messages":[]}'
PROVIDER_RESPONSE = {
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 30,
        "total_tokens": 130,
        "estimated_cost": 0.012,
        "cost": 1.0,
        "prompt_tokens_details": {"cached_tokens": 75, "cache_write_tokens": 20},
        "completion_tokens_details": {"reasoning_tokens": 12},
    },
    "choices": [{}],
}
TIMING_RESPONSE = {
    "usage": {"prompt_tokens": 40, "completion_tokens": 5},
    "timings": {"prompt_n": 30, "cache_n": 10, "prompt_ms": 8.0},
    "choices": [{}],
}


def _sources(prompt, cached, reasoning, cost):
    return {"prompt_tokens": prompt, "cached_tokens": cached,
            "reasoning_tokens": reasoning, "provider_cost": cost}


def _capture_calls(run, monkeypatch, responses, *, testmaker=False):
    replies = iter(responses)
    monkeypatch.setattr(kernel_bounded_http, "request_bytes",
                        lambda *_args, **_kwargs: json.dumps(next(replies)).encode())
    monkeypatch.setattr(_child, "HOST_STATE", {})
    monkeypatch.setattr(_child, "emit", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on" if testmaker else "off")
    _child.install_wire_recorder(run, ENDPOINT)


def _send(run, *, kind="framefit5_primary", side_tool=None, endpoint=ENDPOINT):
    capture = SimpleNamespace(
        request_kind=kind,
        _wire_truth_side_call_contract=SimpleNamespace(tool_name=side_tool) if side_tool else None,
    )
    _request_bytes_for_capture(capture, WIRE, endpoint, "")
    path = run / "sends.jsonl"
    if path.exists():
        return json.loads(path.read_text().splitlines()[-1])
    return {}


def test_provider_wire_record_summary_and_inspect(tmp_path, monkeypatch):
    _capture_calls(tmp_path, monkeypatch, [PROVIDER_RESPONSE])
    record = _send(tmp_path)
    assert record["prompt_tokens"] == 100
    assert record["cached_tokens"] == 75
    assert record["reasoning_tokens"] == 12
    assert record["provider_cost"] == 0.012
    assert record["usage_sources"] == _sources(*(["provider_usage"] * 4))
    assert record["call_kind"] == "framefit5_primary"

    summary = runner.summarize(tmp_path, time.monotonic())
    assert summary["prompt_tokens_sent"] == 100
    assert summary["cached_tokens"] == 75
    assert summary["cached_share"] == 0.75
    assert summary["cache_coverage"] == {"n_sends_with_both": 1, "n_sends": 1}
    assert summary["provider_cost_total"] == 0.012
    assert summary["provider_cost_coverage"] == {"n_sends_with_cost": 1, "n_sends": 1}

    (tmp_path / "summary.json").write_text(json.dumps(summary))
    overview = inspect_run.overview(tmp_path)
    assert "cached share: 75.0%" in overview
    assert "provider cost: 0.012; coverage 1/1 sends" in overview
    report = inspect_run.show_send(tmp_path, 1)
    assert "reasoning 12" in report
    assert "provider cost 0.012" in report


def test_inspect_normalizes_old_wire_responses_with_thin_send_records(tmp_path, monkeypatch):
    _capture_calls(tmp_path, monkeypatch, [PROVIDER_RESPONSE])
    _send(tmp_path)
    (tmp_path / "sends.jsonl").write_text('{"send":1,"prompt_tokens":100}\n')
    report = inspect_run.show_send(tmp_path, 1)
    assert "prompt 100 cached 75 completion 30" in report
    assert "reasoning 12" in report
    assert "provider cost 0.012" in report


def test_missing_usage_does_not_become_zero(tmp_path, monkeypatch):
    _capture_calls(tmp_path, monkeypatch, [{"usage": {"prompt_tokens": 100}}])
    record = _send(tmp_path)
    assert record["cached_tokens"] is None
    assert record["reasoning_tokens"] is None
    assert record["provider_cost"] is None
    assert record["usage_sources"] == _sources("provider_usage", "none", "none", "none")
    summary = runner.summarize(tmp_path, time.monotonic())
    assert summary["cached_share"] is None
    assert summary["cache_coverage"] == {"n_sends_with_both": 0, "n_sends": 1}
    assert summary["provider_cost_total"] is None
    assert summary["provider_cost_coverage"] == {"n_sends_with_cost": 0, "n_sends": 1}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert "provider cost: unknown; coverage 0/1 sends" in inspect_run.overview(tmp_path)


def test_summary_reuses_normalized_send_record(tmp_path, monkeypatch):
    _capture_calls(tmp_path, monkeypatch, [PROVIDER_RESPONSE])
    _send(tmp_path)

    def unexpected_normalization(_response):
        pytest.fail("summary re-normalized provider usage already in the send record")

    monkeypatch.setattr("stateframe.cache_metrics.normalize_provider_usage", unexpected_normalization)
    summary = runner.summarize(tmp_path, time.monotonic())

    assert summary["cached_share"] == 0.75
    assert summary["provider_cost_total"] == 0.012


def test_mixed_sends_and_side_calls(tmp_path, monkeypatch):
    side_reply = {"usage": {"prompt_tokens": 20, "completion_tokens": 4,
                            "prompt_tokens_details": {"cached_tokens": 0}, "cost": 0}}
    _capture_calls(tmp_path, monkeypatch,
                   [TIMING_RESPONSE, PROVIDER_RESPONSE, side_reply, side_reply, side_reply],
                   testmaker=True)
    _send(tmp_path)
    record = _send(tmp_path, kind="decide2", side_tool="spec_obligations_answer")
    assert record.get("call_kind") == "spec_obligations_answer"
    record = _send(tmp_path, kind="decide2", side_tool="blind_witness_answer")
    assert record["call_kind"] == "blind_witness_answer"
    assert record["cached_tokens"] == record["provider_cost"] == 0
    _send(tmp_path, kind="testmaker")
    _send(tmp_path, kind="fresh_eyes", endpoint="http://alternate.invalid/v1/chat/completions")

    summary = runner.summarize(tmp_path, time.monotonic())
    assert summary["provider_sends"] == 5
    assert summary["cached_tokens"] == 85
    assert summary["cached_share"] == 0.425
    assert summary["cache_coverage"] == {"n_sends_with_both": 5, "n_sends": 5}
    assert summary["provider_cost_total"] == 0.012
    assert summary["provider_cost_coverage"] == {"n_sends_with_cost": 4, "n_sends": 5}
    assert len(list((tmp_path / "wire").glob("*.request.json"))) == 3
    overview = inspect_run.overview(tmp_path)
    assert "auxiliary call testmaker:" in overview
    assert "auxiliary call fresh_eyes:" in overview


def test_failed_side_send_is_unknown_and_tape_replay_does_not_charge_again(tmp_path, monkeypatch):
    _capture_calls(tmp_path, monkeypatch, [PROVIDER_RESPONSE], testmaker=True)
    _send(tmp_path, kind="testmaker")

    def transport(_wire, _endpoint, _token, *, record_attempts=None, **_kwargs):
        if record_attempts is not None:
            record_attempts([{"http_status": 503}])
        raise OSError("scripted transport error")

    monkeypatch.setattr(kernel_bounded_http, "request_bytes", transport)
    _child.install_wire_recorder(tmp_path, ENDPOINT, Replayer([]))
    _send(tmp_path, kind="testmaker")
    with pytest.raises(OSError, match="scripted transport error"):
        _send(tmp_path, kind="fresh_eyes", endpoint="http://alternate.invalid/v1/chat/completions")

    summary = runner.summarize(tmp_path, time.monotonic())
    assert summary["provider_cost_total"] == 0.012
    assert summary["provider_cost_coverage"] == {"n_sends_with_cost": 1, "n_sends": 2}
    assert summary["cache_coverage"] == {"n_sends_with_both": 1, "n_sends": 2}
    assert summary["cached_share"] is None


def test_cost_aggregation_preserves_small_charges_and_explicit_zero(tmp_path, monkeypatch):
    replies = [{"usage": {"estimated_cost": amount, "cost": 1}} for amount in (1e-10, 2e-10, 0)]
    _capture_calls(tmp_path, monkeypatch, replies)
    for _ in replies:
        _send(tmp_path)
    summary = runner.summarize(tmp_path, time.monotonic())
    assert summary["provider_cost_total"] == 3e-10
    assert summary["provider_cost_coverage"] == {"n_sends_with_cost": 3, "n_sends": 3}


def test_provider_usage_reaches_the_engine_cost_journals(monkeypatch):
    accounting = backend_accounting(PROVIDER_RESPONSE, call_kind="spec_obligations_answer")
    assert accounting["prompt_tokens"] == {"total": 100, "cached": 75, "uncached": 25}
    assert accounting["reasoning_tokens"] == 12
    assert accounting["provider_cost"] == 0.012
    assert accounting["usage_sources"] == _sources(*(["provider_usage"] * 4))
    assert accounting["call_kind"] == "spec_obligations_answer"
    vitals = RunVitalsAccumulator()
    vitals.observe({"kind": "response_received", "accounting": accounting})
    vitals.observe({"kind": "response_received", "accounting": backend_accounting(TIMING_RESPONSE)})
    stats = vitals.snapshot()
    assert stats["provider_cost_total"] == 0.012
    assert stats["provider_cost_coverage"] == {"n_sends_with_cost": 1, "n_sends": 2}
    assert stats["cache_hit_share"] == 0.607143
    horizon = response_record({"response": PROVIDER_RESPONSE, "accounting": accounting})
    assert horizon["provider_cost"] == 0.012
    assert horizon["cost_proxy_tokens"] == 130

    events = []
    journal = SimpleNamespace(emit=lambda kind, **fields: events.append({"kind": kind, **fields}))
    capture = SimpleNamespace(step=1, request_id="req")
    monkeypatch.setenv("STATEFRAME_CACHE_PREFILL_ECONOMICS", "on")
    row = cache_prefill_economics.response_row(capture, accounting, response=PROVIDER_RESPONSE)
    assert row["prompt_n_source"] == row["cache_n_source"] == "provider_usage"
    cache_prefill_economics.record_response(journal, row)
    cache_prefill_economics.emit_run_accounting(journal)
    assert events[0]["provider_cost"] == 0.012
    assert events[0]["call_kind"] == "spec_obligations_answer"
    assert events[-1]["run_perf"]["provider_cost_total"] == 0.012
    assert events[-1]["run_perf"]["provider_cost_coverage"] == {
        "n_sends_with_cost": 1, "n_sends": 1,
    }


def test_discarded_response_retains_its_charge_in_the_engine_journal(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DEGENERATION_GUARD", "on")
    monkeypatch.setenv("STATEFRAME_CACHE_PREFILL_ECONOMICS", "on")
    events = []

    def emit(kind, **fields):
        event = {"event_id": str(len(events) + 1), "kind": kind, **fields}
        events.append(event)
        return event

    capture = SimpleNamespace(
        journal=SimpleNamespace(emit=emit), request_id="request", step=1, qualified_request=None,
        witness_author_attempt=None,
        v43g_logical_prompt_tokens=0, v43g_logical_completion_tokens=0,
        v43g_degradation_retry_used=False, _v43g_note_usage=usage_counts,
        send=lambda *_args, **_kwargs: {"finish_reason": "stop"},
    )
    response = {
        **PROVIDER_RESPONSE,
        "choices": [{"finish_reason": "length", "message": {
            "content": "the same capped output is repeating " * 45,
        }}],
    }
    assert RequestCapture._v43g_retry_degenerate(capture, response, {}, ENDPOINT, "", deadline=None)
    assert events[0]["kind"] == "degeneration_detected"
    assert events[0]["accounting"]["provider_cost"] == 0.012
    vitals = RunVitalsAccumulator()
    vitals.observe(events[0])
    vitals.observe({"kind": "response_received", "accounting": backend_accounting(PROVIDER_RESPONSE)})
    assert vitals.snapshot()["provider_cost_coverage"] == {"n_sends_with_cost": 2, "n_sends": 2}
    assert vitals.snapshot()["provider_cost_total"] == 0.024
    assert cache_prefill_economics.run_accounting(capture.journal)["provider_cost_total"] == 0.012


@pytest.mark.parametrize("invalid", [True, "0.01", -1, float("inf"), float("nan"), 10**400])
def test_invalid_provider_cost_falls_back_and_cache_details_take_priority(invalid):
    response = {
        "usage": {"prompt_tokens": 100, "estimated_cost": invalid, "cost": 0.003,
                  "prompt_tokens_details": {"cached_tokens": 75}},
        "timings": {"prompt_n": 60, "cache_n": 40},
    }
    record = _child._usage(response)
    assert record["cached_tokens"] == 75
    assert record["provider_cost"] == 0.003
    assert record["usage_sources"] == _sources("provider_usage", "provider_usage", "none", "provider_usage")


def test_provider_response_uses_legacy_cache_counter_as_fallback():
    response = {"usage": {"prompt_tokens": 100, "cost": 0.003}, "tokens_cached": 25}
    record = _child._usage(response)
    assert record["cached_tokens"] == 25
    assert record["usage_sources"]["cached_tokens"] == "llama_timings"


@pytest.mark.parametrize("sealed", [False, True])
def test_summary_can_recover_provider_usage_from_a_journal_only_run(tmp_path, sealed):
    journal = tmp_path / "worker" / "measurement-runs" / "run" / "events.jsonl"
    journal.parent.mkdir(parents=True)
    data = (json.dumps({"kind": "response_received", "response": PROVIDER_RESPONSE}) + "\n").encode()
    if sealed:
        journal.with_suffix(".jsonl.xz").write_bytes(lzma.compress(data))
    else:
        journal.write_bytes(data)
    summary = runner.summarize(tmp_path, time.monotonic())
    assert summary["cache_coverage"] == {"n_sends_with_both": 1, "n_sends": 1}
    assert summary["prompt_tokens_sent"] == 100
    assert summary["provider_cost_total"] == 0.012
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert "provider cost: 0.012; coverage 1/1 sends" in inspect_run.overview(tmp_path)


def test_llama_wire_accounting_and_summary_match_base(tmp_path):
    root = Path(__file__).resolve().parents[1]
    # Exact probe stdout from an archive of 8cdbb401bdb2b985822270bd0ec8356e93102d49.
    expected = Path(__file__).with_name("fixtures") / "provider_usage_llama_8cdbb401.receipt.json"
    script = """
import json, sys
from pathlib import Path
import cache_prefill_economics
import kernel_bounded_http
from kernel_measurement import backend_accounting
from kernel_run_vitals import RunVitalsAccumulator
from stateframe import _child, runner
run = Path(sys.argv[1]); run.mkdir()
response = json.loads(sys.argv[2])
kernel_bounded_http.request_bytes = lambda *a, **k: sys.argv[2].encode()
_child.time.monotonic = lambda: 1.0
_child.emit = lambda *a, **k: None
_child.install_wire_recorder(run, "http://provider.invalid/chat")
kernel_bounded_http.request_bytes(b'{"messages":[]}', "http://provider.invalid/chat", "")
accounting = backend_accounting(response)
vitals = RunVitalsAccumulator()
vitals.observe({"kind": "response_received", "accounting": accounting, "response": response})
# send-starts.jsonl (start/end rows of each physical request) is newer than the archived
# commit; every artifact the archive wrote must still match it byte for byte.
starts = [json.loads(line) for line in (run / "send-starts.jsonl").read_text().splitlines()]
assert [(row["event"], row["id"].rsplit(":", 1)[1]) for row in starts] == [("start", "1"), ("end", "1")]
assert starts[1]["recorded"] is True and starts[0]["send"] == 1
print(json.dumps({
    "artifacts": {str(p.relative_to(run)): p.read_bytes().hex()
                  for p in sorted(run.rglob("*")) if p.is_file() and p.name != "send-starts.jsonl"},
    "summary": runner.summarize(run, 1.0),
    "accounting": accounting, "vitals": vitals.snapshot(),
    "economics": cache_prefill_economics.response_row(None, accounting, response=response),
}))
"""
    src = root / "src"
    env = {"PATH": os.defpath, "STATEFRAME_HOME": str(tmp_path / "home"),
           "PYTHONPATH": os.pathsep.join(map(str, (src, src / "stateframe" / "engine")))}
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path / "current"),
                             json.dumps(TIMING_RESPONSE)], cwd=root, env=env, capture_output=True,
                            check=True, timeout=60)
    assert result.stdout == expected.read_bytes()
