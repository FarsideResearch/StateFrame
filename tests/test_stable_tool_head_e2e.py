"""End to end: the default stable tool head keeps the provider tool list append-only.

Runs the bundled scripted discount_bug example offline (needs the host sandbox and a local socket).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from stateframe.scripted_endpoint import Script, serve
from engine_run import run_monitored
from enginecheck import Scenario, run as run_scenario
from enginecheck.wire import common_prefix_length
from test_hook_wiring_parity import baseline_checkout  # noqa: F401 -- pytest registers this fixture
from tools.release_wire_allowances import ADDED_EVENT_KINDS, apply_release_allowances

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.host_sandbox


def _run(tmp_path: Path, switch: str | None) -> tuple[subprocess.CompletedProcess, Path]:
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    script = Script(json.loads((ROOT / "examples/discount_bug.script.json").read_text()))
    server = serve(script)
    run = tmp_path / "run"
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    environment.pop("STATEFRAME_STABLE_TOOL_HEAD", None)
    environment.pop("STATEFRAME_KEEP_TOOL_DEFINITIONS", None)
    if switch is not None:
        environment["STATEFRAME_KEEP_TOOL_DEFINITIONS"] = switch
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Fix the pricing code so the tests pass.",
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "16", "--quiet"],
            env=environment, capture_output=True, text=True, expected_seconds=240)
        script.assert_consumed()
        return result, run
    finally:
        server.shutdown()
        server.server_close()


def _wire(run: Path) -> list[dict]:
    return [json.loads(path.read_bytes()) for path in sorted((run / "wire").glob("*.request.json"))]


def _raw_tool_arrays(run: Path) -> list[bytes]:
    arrays = []
    for path in sorted((run / "wire").glob("*.request.json")):
        source = path.read_bytes().decode("utf-8")
        decoder = json.JSONDecoder()
        offset = 1
        while True:
            while source[offset].isspace():
                offset += 1
            if source[offset] == "}":
                raise AssertionError(f"{path.name} has no top-level tools array")
            key, offset = decoder.raw_decode(source, offset)
            while source[offset].isspace():
                offset += 1
            assert source[offset] == ":"
            offset += 1
            while source[offset].isspace():
                offset += 1
            start = offset
            value, offset = decoder.raw_decode(source, offset)
            if key == "tools":
                assert isinstance(value, list)
                arrays.append(source[start:offset].encode("utf-8"))
                break
            while source[offset].isspace():
                offset += 1
            if source[offset] == ",":
                offset += 1
            elif source[offset] == "}":
                raise AssertionError(f"{path.name} has no top-level tools array")
    return arrays


def _tool_array_bytes(request: dict) -> bytes:
    return json.dumps(
        request["tools"], ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _assert_tool_arrays_identical(requests: list[dict]) -> None:
    assert requests
    first = _tool_array_bytes(requests[0])
    for index, request in enumerate(requests[1:], start=2):
        assert _tool_array_bytes(request) == first, f"request {index} changed the tool array"


def test_unset_defaults_on_and_the_run_still_succeeds(tmp_path):
    result, run = _run(tmp_path, None)
    assert result.returncode == 0, result.stdout + result.stderr
    requests = _wire(run)
    assert len(requests) >= 2
    _assert_tool_arrays_identical(requests)
    raw_arrays = _raw_tool_arrays(run)
    assert len(raw_arrays) == len(requests)
    assert all(array == raw_arrays[0] for array in raw_arrays[1:])
    first_names = {item["function"]["name"] for item in requests[0]["tools"]}
    assert "authored_check" in first_names
    summary = json.loads((run / "summary.json").read_text())
    assert summary.get("succeeded") is True


def test_identical_array_assertion_catches_a_planted_late_append():
    def tool(name: str) -> dict:
        return {"type": "function", "function": {
            "name": name, "description": "d",
            "parameters": {"type": "object", "properties": {}, "required": []}}}

    requests = [
        {"tools": [tool("read")]},
        {"tools": [tool("read"), tool("authored_check")]},
    ]
    with pytest.raises(AssertionError, match="request 2 changed the tool array"):
        _assert_tool_arrays_identical(requests)


def test_raw_tool_array_extractor_preserves_serialized_bytes(tmp_path):
    run = tmp_path / "run"
    wire = run / "wire"
    wire.mkdir(parents=True)
    request = b'{"model":"scripted","tools" : [ {"name":"read"} ],"messages":[]}'
    (wire / "0001.request.json").write_bytes(request)

    assert _raw_tool_arrays(run) == [b'[ {"name":"read"} ]']


def test_switch_off_requests_match_the_released_baseline(
        tmp_path, baseline_checkout):  # noqa: F811 -- injected fixture
    from tools.compare_no_mcp_requests import (
        capture, mask_wire_ids, unbacked_result_hash_changes, write_launcher)

    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    launcher = tmp_path / "fixed_seed_run.py"
    write_launcher(launcher)
    script = ROOT / "examples/discount_bug.script.json"
    run_dir = tmp_path / "run"

    # v0.4.0 turns final cache layout on by default; pin the released request order.
    expected = capture(
        baseline_checkout, sys.executable, launcher, script, repo, run_dir,
        stable_tool_head="off", final_cache_layout="off", profile_reference=baseline_checkout,
    )
    run_dir.rename(tmp_path / "baseline-run")
    actual = capture(
        ROOT, sys.executable, launcher, script, repo, run_dir,
        stable_tool_head="off", final_cache_layout="off", profile_reference=baseline_checkout,
    )
    run_dir.rename(tmp_path / "candidate-run")

    # The masked result hash must still hash text that is sent and compared.
    assert unbacked_result_hash_changes(
        tmp_path / "baseline-run", tmp_path / "candidate-run") == []
    # The baseline is the pinned 0.12.8 release; replay its commit-cited intended wire
    # changes (tests/tools/release_wire_allowances.py) and require every other byte to match.
    assert mask_wire_ids(actual) == mask_wire_ids(apply_release_allowances(expected)), (
        "STATEFRAME_STABLE_TOOL_HEAD=off changed requests vs immediate base")


def _capacity_receipt_sequences(events, wires):
    """Validate each added capacity receipt against the same physical send and frozen proof."""
    capacity = [row for row in events if row["kind"] == "working_set_capacity"]
    proofs = [row for row in events
              if row["kind"] == "request_budget_final_wire"
              and row.get("phase") == "frozen_transport_revalidation"]
    assert len(capacity) == len(proofs) == len(wires)
    for receipt, proof, wire in zip(capacity, proofs, wires, strict=True):
        digest = hashlib.sha256(wire).hexdigest()
        assert receipt["request_id"] == proof["request_id"]
        assert receipt["body_sha256"] == digest
        assert proof["body_sha256"] == f"sha256:{digest}"
        assert receipt["prompt_tokens"] == proof["measured_prompt_tokens"]
        assert receipt["sequence"] < proof["sequence"]
    return tuple(row["sequence"] for row in capacity)


def test_capacity_receipt_must_match_the_physical_request():
    wire = b'{"messages":[]}'
    digest = hashlib.sha256(wire).hexdigest()
    capacity = {"kind": "working_set_capacity", "request_id": "send-1",
                "body_sha256": digest, "prompt_tokens": 20, "sequence": 10}
    proof = {"kind": "request_budget_final_wire", "phase": "frozen_transport_revalidation",
             "request_id": "send-1", "body_sha256": f"sha256:{digest}",
             "measured_prompt_tokens": 20, "sequence": 14}
    assert _capacity_receipt_sequences([capacity, proof], [wire]) == (10,)
    with pytest.raises(AssertionError):
        _capacity_receipt_sequences([capacity, proof], [wire + b" "])
    with pytest.raises(AssertionError):
        _capacity_receipt_sequences([capacity, capacity, proof], [wire])


def test_deferred_prefit_layout_off_keeps_released_request_bytes(
        tmp_path, monkeypatch, baseline_checkout):  # noqa: F811 -- injected fixture
    from tools.compare_no_mcp_requests import capture, write_launcher

    # v0.4.0 turns final cache layout on by default; compare released-order bytes.
    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "off")
    monkeypatch.setenv("STATEFRAME_STABLE_TOOL_HEAD", "off")
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    launcher = tmp_path / "fixed_seed_run.py"
    write_launcher(launcher)
    script = ROOT / "examples/discount_bug.script.json"
    run_dir = tmp_path / "run"

    released = capture(baseline_checkout, sys.executable, launcher, script, repo, run_dir,
                       stable_tool_head="off", final_cache_layout="off",
                       profile_reference=baseline_checkout)
    run_dir.rename(tmp_path / "released-run")
    from _journal import measurement_events

    def budget_slots(events, *, capacity_sequences=()):
        return [(row["step"], row["sequence"] - sum(
                    sequence < row["sequence"] for sequence in capacity_sequences),
                 row["request_id"], row.get("phase"), row["status"])
                for row in events
                if row["kind"] == "request_budget_final_wire"]

    released_events = measurement_events(tmp_path / "released-run")
    released_slots = budget_slots(released_events)
    current = capture(ROOT, sys.executable, launcher, script, repo, run_dir,
                      stable_tool_head="off", final_cache_layout="off",
                      profile_reference=baseline_checkout)
    wires = [path.read_bytes() for path in sorted((run_dir / "wire").glob("*.request.json"))]
    assert len(wires) >= 2
    events = measurement_events(run_dir)
    deferred = [row for row in events
                if row.get("kind") == "request_budget_final_wire"
                and row.get("status") == "PRE_FIT_DEFERRED"]
    proofs = [row for row in events
              if row.get("kind") == "request_budget_final_wire"
              and row.get("phase") == "frozen_transport_revalidation"]
    assert deferred and proofs
    assert all(row.get("status") == "READY" and row.get("measure_method") == "tokenize"
               for row in proofs)
    # Includes every provider-visible request_id. The pinned 0.12.8 release gets its
    # commit-cited intended wire changes replayed; every other byte must match.
    assert current == apply_release_allowances(released)
    capacity_sequences = _capacity_receipt_sequences(events, wires)
    # The release predates the capacity journal entry. Its verified addition
    # accounts for the entire movement of the original budget slots.
    comparison_sequences = (
        () if any(row["kind"] == "working_set_capacity" for row in released_events)
        else capacity_sequences
    )
    # Commit-cited journal additions since the pinned release also shift the slots:
    # ee3ef58b retired STATEFRAME_SPEC_OBLIGATIONS, which the pinned 0.12.8 profile still
    # sets (retired_switch_ignored), plus the shared ADDED_EVENT_KINDS. Only kinds the
    # release never journaled are discounted.
    released_kinds = {row["kind"] for row in released_events}
    cited_kinds = (ADDED_EVENT_KINDS | {"retired_switch_ignored"}) - released_kinds
    comparison_sequences = tuple(sorted((*comparison_sequences, *(
        row["sequence"] for row in events if row["kind"] in cited_kinds))))
    assert budget_slots(events, capacity_sequences=comparison_sequences) == released_slots

    # Planted control: dropping one deferred event must break the same slot
    # comparison. Request IDs can be content-derived, so check the journal too.
    skipped_events = list(events)
    skipped_events.remove(deferred[0])
    with pytest.raises(AssertionError):
        assert budget_slots(skipped_events, capacity_sequences=comparison_sequences) == released_slots


def test_switch_off_keeps_per_turn_menus(tmp_path):
    result, run = _run(tmp_path, "off")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not any(str(message.get("content", "")).startswith("[Tool menu | this turn]")
                   for request in _wire(run) for message in request["messages"])


def test_shipped_profile_finishes_scripted_symbol_lookup(tmp_path):
    files = {
        "pkg/value.py": b"VALUE = 1\n\n\ndef get():\n    return VALUE\n",
        "pkg/use.py": b"from pkg.value import get\n\n\ndef run():\n    return get()\n",
        "pkg/__init__.py": b"",
    }
    steps = [{"tool": "read", "arguments": {"path": path}} for path in files]
    steps.append({"tool": "done", "arguments": {"summary": "Looked up get."}})
    # Exercise the profile's unbounded loop and assert a bounded result below.
    scenario = Scenario(files=files, task="Look up symbol get in this repository.",
                        steps=steps, max_turns=0)

    trace = run_scenario(scenario, tmp_path)

    assert trace.exit_code == 0, trace.output
    summary = json.loads((trace.run_dir / "summary.json").read_bytes())
    assert summary["engine_result"] == "SUBMITTED"
    assert len(steps) <= summary["steps"] <= 8
    assert len(steps) <= len(trace.requests) <= 8


def _constant_menu_run(
        tmp_path: Path, switch: str, *, second_action: dict | None = None,
) -> tuple[subprocess.CompletedProcess, Path]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    (repo / "main.py").write_text("def answer():\n    return 42\n")
    script = Script({
        "model": "fixture",
        "steps": [
            {"tool": "read", "required": True, "arguments": {"path": "main.py"}},
            second_action or {"tool": "read", "required": True, "arguments": {"path": "main.py"}},
            {"tool": "done", "required": True,
             "arguments": {"summary": "The answer function returns 42."}},
        ],
        "tokenize": {"mode": "ok"},
    })
    server = serve(script)
    run = tmp_path / "run"
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
    profile["sources"]["STATEFRAME_CONSTANT_TOOL_MENU"] = "env"
    profile["switches"]["STATEFRAME_CONSTANT_TOOL_MENU"] = switch
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
                   "STATEFRAME_TURN_MINIMAL_LAUNCH": "on"}
    environment.pop("STATEFRAME_STABLE_TOOL_HEAD", None)
    environment.pop("STATEFRAME_KEEP_TOOL_DEFINITIONS", None)
    environment.pop("STATEFRAME_CONSTANT_TOOL_MENU", None)
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Inspect main.py and report the result of answer.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "fixture",
             "--profile", str(profile_path), "--run-dir", str(run), "--quiet",
             "--test-python", sys.executable, "--test-cmd", "python -c pass",
             "--runner-kind", "generic"],
            env=environment, capture_output=True, text=True, expected_seconds=240)
        script.assert_consumed()
        return result, run
    finally:
        server.shutdown()
        server.server_close()


def _tools_first_bytes(request: dict) -> bytes:
    """A deterministic bytes proxy for a template that renders tools before messages."""
    return json.dumps(
        {"tools": request.get("tools"), "messages": request.get("messages")},
        ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _prefix_percent(left: bytes, right: bytes) -> float:
    return 100.0 * common_prefix_length(left, right) / len(right)


def _assert_constant_menu(run: Path) -> list[dict]:
    requests = _wire(run)
    assert len(requests) >= 3
    assert [len(request["tools"]) for request in requests] == [24] * len(requests)
    _assert_tool_arrays_identical(requests)
    arrays = _raw_tool_arrays(run)
    assert arrays == arrays[:1] * len(requests)
    return requests


def test_constant_menu_keeps_the_first_transition_prefix(tmp_path):
    off_result, off_run = _constant_menu_run(tmp_path / "off", "off")
    on_result, on_run = _constant_menu_run(tmp_path / "on", "on")
    assert off_result.returncode == 0, off_result.stdout + off_result.stderr
    assert on_result.returncode == 0, on_result.stdout + on_result.stderr

    off_requests = _wire(off_run)
    assert [len(request["tools"]) for request in off_requests[:2]] == [2, 24]
    assert all(len(request["tools"]) == 24 for request in off_requests[1:])
    on_requests = _assert_constant_menu(on_run)
    assert len(off_requests) == len(on_requests)
    first_prompt = _tools_first_bytes(on_requests[0])
    assert first_prompt.count(b"[Tool menu | this turn] callable now: list_files, read") == 1

    off_prompts = [_tools_first_bytes(request) for request in off_requests]
    on_prompts = [_tools_first_bytes(request) for request in on_requests]
    off_prefix = [_prefix_percent(left, right)
                  for left, right in zip(off_prompts, off_prompts[1:])]
    on_prefix = [_prefix_percent(left, right)
                 for left, right in zip(on_prompts, on_prompts[1:])]
    assert off_prefix[0] < 60.0
    assert all(percent >= 60.0 for percent in on_prefix)


@pytest.mark.parametrize("switch", ["off", "on"])
def test_generated_recall_executes_after_minimal_launch(tmp_path, switch):
    result, run = _constant_menu_run(tmp_path, switch, second_action={
        "tool": "recall_generated_artifact", "required": True,
        "arguments": {"reference": "catalog"},
    })
    assert result.returncode == 0, result.stdout + result.stderr
    requests = _wire(run)
    recall_tool = next(tool["function"] for tool in requests[1]["tools"]
                       if tool["function"]["name"] == "recall_generated_artifact")
    assert recall_tool["parameters"]["required"] == ["reference"]
    heading = "[Generated artifact; UNVERIFIED proposal]\n"
    observation = next(message["content"] for message in requests[2]["messages"]
                       if message.get("role") == "tool" and message.get("content", "").startswith(heading))
    catalog = json.loads(observation.removeprefix(heading))
    assert catalog["authority"] == "MODEL_GENERATED_UNVERIFIED"
    assert any(item["tool"] == "read" and item["artifact_kind"] == "native_tool_arguments"
               for item in catalog["items"])
