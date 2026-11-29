"""Every sealed provider request fits its measured prompt and output in n_ctx."""
from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from kernel_cache_layout_view import semantic_messages
from kernel_request_seal import RequestSealError, assert_context_fit
from stateframe.scripted_endpoint import Script, serve
import test_hero_fail_open as hero_fail_open
from test_hero_fail_open import replay as hero_replay
from test_hero_reduced_output_reserve import _measure_tokens
from test_hero_reduced_reserve_seal import (
    _hero_size, _qualify_recorded_request, _required_permissions_files,
)


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "hero_fail_open"
CASES = (
    ("fx-pk4-8163-perms-sd/requests/0004.json", 29_704),
    ("fx-pk5-8162-quota-sd/requests/0006.json", 29_859),
)


def _body(path: str) -> dict[str, object]:
    recorded = json.loads((FIXTURE_ROOT / path).read_text(encoding="utf-8"))
    return {
        "model": recorded["model"],
        "messages": semantic_messages(recorded["messages"]),
        "tools": recorded["tools"],
        "max_tokens": recorded["max_tokens"],
    }


def _prepare_recorded_workspace(runtime, body, fixture):
    if fixture.startswith("fx-pk4"):
        _required_permissions_files(runtime)
        return
    from kernel_request_source_window import _model_window_segments, parse_model_source_window

    sources = {}
    for message in body["messages"]:
        metadata = parse_model_source_window(message.get("content") or "")
        if metadata is None or metadata.get("status") != "COMPLETE":
            continue
        segments = _model_window_segments(message.get("content") or "", metadata)
        if len(segments) == 1:
            descriptor, payload = segments[0]
            source = payload if descriptor.get("trailing_newline") else payload[:-1]
            sources[metadata["path"]] = source
    product_paths = sorted(path for path in sources if path.startswith("quota_core/"))
    visible_paths = sorted(path for path in sources if path.startswith("tests/visible/"))
    for relative, source in sources.items():
        target = runtime.owner.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    task_text = str(body["messages"][1].get("content") or "").removeprefix("Task: ")
    runtime.owner.task_row = {"files": product_paths, "msg": task_text}
    runtime.owner.f2p_ids = visible_paths


@pytest.mark.parametrize(("fixture", "prompt_tokens"), CASES, ids=("perms-request-4", "quota-request-6"))
def test_recorded_hero_requests_fit_and_dispatch(
        hero_replay, monkeypatch, fixture, prompt_tokens):
    from kernel_measurement import _request_bytes_for_capture

    size = _hero_size(monkeypatch)
    _, runtime, capture, events = hero_replay
    events.clear()
    _measure_tokens(monkeypatch, prompt_tokens)
    body = _body(fixture)
    _prepare_recorded_workspace(runtime, body, fixture)

    record = _qualify_recorded_request(
        monkeypatch, runtime, capture, body, prompt_tokens=prompt_tokens,
    )

    fitted = size.context_tokens - prompt_tokens - size.safety_tokens
    assert record.body["max_tokens"] == fitted
    assert record.measurement.output_tokens == fitted
    assert record.measurement.prompt_tokens == prompt_tokens
    fit_event, = [fields for kind, fields in events if kind == "max_tokens_fitted"]
    assert {key: fit_event[key] for key in (
        "configured", "fitted", "prompt_tokens", "n_ctx", "margin",
    )} == {
        "configured": 48_000, "fitted": fitted, "prompt_tokens": prompt_tokens,
        "n_ctx": size.context_tokens, "margin": size.safety_tokens,
    }
    assert prompt_tokens + fitted + size.safety_tokens <= size.context_tokens

    script = Script({"model": body["model"], "steps": []})
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    try:
        _request_bytes_for_capture(
            capture, record.wire, endpoint, "", deadline=time.monotonic() + 20,
            socket_timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert len(script.requests) == 1
    assert script.requests[0]["max_tokens"] == fitted


def test_normal_hero_request_keeps_output_and_wire_bytes(hero_replay, monkeypatch, tmp_path):
    from kernel_measurement import _request_bytes_for_capture

    size = _hero_size(monkeypatch)
    _, runtime, capture, events = hero_replay
    events.clear()
    runtime.owner.task_row = {"files": [], "msg": ""}
    runtime.owner.f2p_ids = []
    _measure_tokens(monkeypatch, 1_000)
    body = _body(CASES[0][0])
    record = _qualify_recorded_request(
        monkeypatch, runtime, capture, body, prompt_tokens=1_000,
    )

    baseline_root = tmp_path / "baseline"
    baseline_root.mkdir()
    _, baseline_runtime, baseline_capture, _ = hero_fail_open.replay.__wrapped__(
        baseline_root, monkeypatch,
    )
    baseline_runtime.owner.task_row = {"files": [], "msg": ""}
    baseline_runtime.owner.f2p_ids = []
    _measure_tokens(monkeypatch, 1_000)
    with monkeypatch.context() as baseline:
        baseline.setattr("kernel_request_seal.fit_output_to_context",
                         lambda _capture, _body, **_kwargs: None)
        before = _qualify_recorded_request(
            baseline, baseline_runtime, baseline_capture,
            json.loads(json.dumps(body)), prompt_tokens=1_000,
        )

    assert record.body["max_tokens"] == 48_000
    assert record.body["max_tokens"] <= size.context_tokens - 1_000 - size.safety_tokens
    assert record.wire == before.wire
    assert not [fields for kind, fields in events if kind == "max_tokens_fitted"]

    script = Script({"model": body["model"], "steps": []})
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    try:
        _request_bytes_for_capture(
            capture, record.wire, endpoint, "", deadline=time.monotonic() + 20,
            socket_timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert len(script.requests) == 1
    assert script.requests[0]["max_tokens"] == 48_000


def test_seal_context_invariant_journals_typed_refusal():
    events = []

    class Journal:
        def emit(self, kind, **fields):
            events.append((kind, fields))

    capture = type("Capture", (), {"request_id": "constructed-violation", "step": 1,
                                   "journal": Journal()})()
    body = {"messages": [{"role": "user", "content": "constructed prompt"}],
            "max_tokens": 6_000}

    with pytest.raises(RequestSealError, match=r"prompt_tokens=60000.*max_tokens=6000"):
        assert_context_fit(60_000, body["max_tokens"], 65_536, 1_024, capture=capture)

    refusal, = [fields for kind, fields in events if kind == "context_capacity_refused"]
    assert refusal["reason"] == "prompt_and_output_exceed_context"
    assert refusal["prompt_tokens"] == 60_000
    assert refusal["max_tokens"] == body["max_tokens"]
    assert refusal["n_ctx"] == 65_536
