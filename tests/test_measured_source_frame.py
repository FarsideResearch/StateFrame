"""Price a complete, certified source request using its own bound tokenizer result."""
from dataclasses import replace
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sys
import threading

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored
from kernel_context import token_estimate
from kernel_request_seal import RequestSealError
from kernel_working_set_live import certified_source_frame_fits
from kernel_working_set_prepare import Blocked, Measurement, PreparedCandidate, prepare_candidate
from kernel_working_set_snapshot import PreparationSnapshot
from stateframe.scripted_endpoint import Script, make_handler

ROOT = Path(__file__).resolve().parents[1]


def test_frame_pricing_requires_a_fitting_tokenizer_trial_for_the_same_wire():
    body = {"messages": [{"role": "user", "content": "x" * 3500}], "tools": [], "max_tokens": 20}
    snapshot = PreparationSnapshot(json.dumps(body).encode(), (), "source-frame", 1, 10_000,
                                   source_first=True, prompt_limit=1_200)
    measured = Measurement(700, 900, "tokenize", "local-tokenizer")
    prepared = prepare_candidate(snapshot, measure=lambda _wire: measured)
    assert isinstance(prepared, PreparedCandidate)
    body = json.loads(prepared.wire)
    assert certified_source_frame_fits(body, prepared, 700)
    assert not certified_source_frame_fits(body, prepared, 699)
    token_over = prepare_candidate(replace(snapshot, prompt_limit=699), measure=lambda _w: measured)
    assert isinstance(token_over, Blocked) and token_over.trials
    assert all(t.violated_limits == ("prompt_tokens",) for t in token_over.trials)
    byte_over = prepare_candidate(replace(snapshot, byte_cap=100), measure=lambda _w: measured)
    assert isinstance(byte_over, Blocked) and byte_over.proof is not None
    assert len(byte_over.proof.mandatory_wire) > byte_over.cap

    assert not certified_source_frame_fits(body, replace(prepared, trials=()), 700)
    unbound = replace(prepared, measurement=replace(measured, prompt_tokens=699))
    assert not certified_source_frame_fits(body, unbound, 699)
    calibrated = prepare_candidate(snapshot, measure=lambda _w: replace(measured, method="calibrated_bytes"))
    assert not certified_source_frame_fits(body, calibrated, 700)
    historical = prepare_candidate(replace(snapshot, source_first=False), measure=lambda _w: measured)
    assert not certified_source_frame_fits(body, historical, 700)
    explicit = prepare_candidate(replace(snapshot, frame_limit=900), measure=lambda _w: measured)
    assert not certified_source_frame_fits(body, explicit, 700)
    with pytest.raises(RequestSealError, match="changed certified working-set body"):
        certified_source_frame_fits(dict(body, max_tokens=21), prepared, 700)


def test_omission_notice_binds_an_exact_trial_to_the_rewritten_certificate():
    from kernel_working_set_omission import NOTICE, with_notice
    from test_working_set_prepare import snapshot, source

    frozen = snapshot(
        source("optional", "x" * 10_000 + "\n", state="OPTIONAL"),
        byte_cap=3_000, source_first=True, prompt_limit=1_200, frame_limit=None,
    )
    measured = Measurement(700, 900, "tokenize", "local-tokenizer")
    prepared = prepare_candidate(frozen, measure=lambda _wire: measured)
    assert isinstance(prepared, PreparedCandidate)
    assert dict(prepared.rendered.certificate.assignment) == {"optional": "DEFERRED"}

    fitted = with_notice(prepared, lambda _wire: measured)
    assert isinstance(fitted, PreparedCandidate)
    assert NOTICE.encode() in fitted.wire
    certificate = fitted.rendered.certificate
    matching = [trial for trial in fitted.trials
                if trial.body_sha256 == certificate.body_sha256
                and trial.assignment_digest == certificate.assignment_digest]
    assert len(matching) == 1
    assert matching[0].total_bytes == len(fitted.wire)
    assert matching[0].measurement == fitted.measurement == measured
    assert matching[0].violated_limits == ()
    assert certified_source_frame_fits(json.loads(fitted.wire), fitted, 700)


def test_prepare_omission_records_a_trial_for_its_final_render():
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_snapshot import PreparationSnapshot

    body = {"model": "scripted", "tools": [], "messages": [
        {"role": "system", "content": "Read the requested source."},
        {"role": "user", "content": "Task: " + "review public settings. " * 100},
        {"role": "assistant", "content": "Prior summary " * 100},
        {"role": "user", "content": "Continue with the current change."},
    ]}
    frozen = PreparationSnapshot(
        json.dumps(body).encode(), (), "omission-trial", 1, 8_000,
        source_first=True, prompt_limit=1_200, frame_limit=None,
    )
    measured = Measurement(700, 900, "tokenize", "local-tokenizer")
    fitted, _, _ = prepare_omission(
        frozen, measure=lambda _wire: measured, frame_index=None,
        newest_suffix=(), original_task=None,
    )
    assert isinstance(fitted, PreparedCandidate), fitted
    certificate = fitted.rendered.certificate
    matching = [trial for trial in fitted.trials
                if trial.body_sha256 == certificate.body_sha256
                and trial.assignment_digest == certificate.assignment_digest]
    assert len(matching) == 1
    assert matching[0].total_bytes == len(fitted.wire)
    assert matching[0].measurement == fitted.measurement == measured
    assert matching[0].violated_limits == ()
    assert certified_source_frame_fits(json.loads(fitted.wire), fitted, 700)


@pytest.mark.host_sandbox
def test_complete_source_above_frame_estimate_reaches_provider_and_finishes(tmp_path):
    fixture = ROOT / "examples/discount_bug"
    repo = tmp_path / "repo"
    shutil.copytree(fixture, repo)
    with (repo / "shop/pricing.py").open("a", encoding="utf-8") as source:
        source.write("\nPADDING = " + repr("x" * 70_000) + "\n")
    document = json.loads((ROOT / "examples/discount_bug.script.json").read_bytes())
    document["steps"][0]["arguments"]["max_chars"] = 46_000
    document["slots"] = [131_072]
    script = Script(document)

    class MeteredHandler(make_handler(script)):
        def _tokenize(self, raw):
            # A compressible source file costs fewer tokens than the frame's fixed bytes/token estimate.
            byte_count = len(json.loads(raw)["content"].encode())
            with script.lock:
                script.tokenize_calls += 1
            self._send(200, {"tokens": list(range(max(1, byte_count // 8)))})

    run = tmp_path / "run"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STATEFRAME_", "LLAMA_CPP_TOKENIZE_"))}
    env.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    with ThreadingHTTPServer(("127.0.0.1", 0), MeteredHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = run_monitored([
                sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task",
                "Fix apply_discount in shop/pricing.py. Keep two-decimal rounding and pass tests/test_pricing.py.",
                "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
                "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "16",
                "--no-run-env", "--quiet", "--json",
            ], env=env, run_dir=run, expected_seconds=600)
        finally:
            server.shutdown()
            thread.join(timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((run / "summary.json").read_bytes())["succeeded"]
    script.assert_consumed()
    assert script.tokenize_calls > 0 and len(script.requests) == 4
    frame_limit = int(json.loads((run / "spec.json").read_bytes())["environment"]["STATEFRAME_CEILING"])
    costs = {r["body_sha256"]: r for r in measurement_events(run) if r["kind"] == "working_set_capacity"}
    over_estimate = []
    for index, request in enumerate(script.requests, start=1):
        wire = (run / "wire" / f"{index:04d}.request.json").read_bytes()
        assert json.loads(wire) == request
        if token_estimate({"messages": request["messages"], "tools": request["tools"]}) <= frame_limit:
            continue
        charge = costs[hashlib.sha256(wire).hexdigest()]
        assert charge["measurement_method"] == "tokenize"
        assert 0 < charge["prompt_tokens"] <= min(charge["prompt_limit"], frame_limit)
        over_estimate.append(index)
    assert over_estimate, "the workflow must actually dispatch a wire above its frame estimate"
