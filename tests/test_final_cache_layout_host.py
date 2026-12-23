"""The scripted request must carry the cache layout on its sealed provider wire."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kernel_cache_layout_view import CacheLayoutError, FINAL_LAYOUT_NAME, semantic_messages
import kernel_provider_dialect as provider_dialect
from kernel_stateframe_page_log import _payload_has_authority_keys
from _hero_profile import historical_profile_args, worker_profile
from _journal import measurement_events
from stateframe.scripted_endpoint import Script, serve
from tools.immediate_baseline import baseline_checkout as baseline_checkout
from tools.sandbox_temp import timeout_scale
from _separate_runs import separate_runs  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.host_sandbox
# Per scripted run. tiny_site measured ~420 s solo for the whole parity test on the Linux host;
# a 240 s per-call limit flaked under full-suite load, so allow ~1.5x the solo time per call.
RUN_TIMEOUT_SECONDS = 600 * timeout_scale()


def _scripted_environment(checkout: Path) -> dict[str, str]:
    # Cold /props probes can miss under host load and change reasoning controls,
    # which is unrelated to the cache-layout behavior these runs compare.
    return {
        **os.environ,
        "PYTHONPATH": str(checkout / "src"),
        provider_dialect.PROVIDER_OVERRIDE_ENV: provider_dialect.LLAMA_CPP,
        # These tests guard the legacy layout renderer. The allocator owns ON composition.
        "STATEFRAME_WORKING_SET_ALLOCATOR": "off",
    }


def test_scripted_environment_pins_provider_dialect(monkeypatch):
    monkeypatch.setenv(provider_dialect.PROVIDER_OVERRIDE_ENV, "openai-strict")
    environment = _scripted_environment(ROOT)
    assert environment["PYTHONPATH"] == str(ROOT / "src")
    assert environment[provider_dialect.PROVIDER_OVERRIDE_ENV] == provider_dialect.LLAMA_CPP
    assert environment["STATEFRAME_WORKING_SET_ALLOCATOR"] == "off"


def test_historical_profile_keeps_release_settings_in_both_arms(tmp_path):
    release = tmp_path / "release"
    candidate = tmp_path / "candidate"
    baseline_env = {"STATEFRAME_FINAL_CACHE_LAYOUT": "off"}
    candidate_env = baseline_env.copy()
    expected = ["--profile", str(release / "src/stateframe/profiles/r2hc3.json")]

    assert historical_profile_args(release, release, baseline_env) == expected
    assert historical_profile_args(candidate, release, candidate_env) == expected
    assert baseline_env == {"STATEFRAME_FINAL_CACHE_LAYOUT": "off"}
    assert candidate_env == {
        "STATEFRAME_FINAL_CACHE_LAYOUT": "off",
        "STATEFRAME_HERO_SOURCE_EVIDENCE": "off",
    }


def test_historical_profile_preserves_source_evidence_when_both_engines_support_it(tmp_path):
    release = tmp_path / "release"
    src = release / "src/stateframe"
    (src / "engine").mkdir(parents=True)
    (src / "profiles").mkdir()
    setting = "STATEFRAME_HERO_SOURCE_EVIDENCE"
    (src / "engine/switch-registry.json").write_text(json.dumps({"switches": [setting]}))
    profile = {"switches": {setting: "on"}}
    (src / "profiles/r2hc3.json").write_text(json.dumps(profile))
    for tree in (release, tmp_path / "candidate"):
        env = {}
        assert historical_profile_args(tree, release, env) == [
            "--profile", str(src / "profiles/r2hc3.json")
        ]
        assert env == {}
        assert worker_profile(tree, reference=release) == profile


def test_historical_profile_projects_only_retired_switches_for_each_child(tmp_path):
    release = tmp_path / "release"
    source = release / "src/stateframe/profiles/r2hc3.json"
    source.parent.mkdir(parents=True)
    original = b'{"switches":{"STATEFRAME_GAPS_NAVIGATION":"on","STATEFRAME_HISTORY_CAP":"2048"}}'
    source.write_bytes(original)
    paths = []
    for _ in range(2):
        flag, path = historical_profile_args(tmp_path / "current", release, {})
        assert flag == "--profile"
        paths.append(Path(path))
    assert paths[0] != paths[1]
    for path in paths:
        assert json.loads(path.read_bytes()) == {"switches": {"STATEFRAME_HISTORY_CAP": "2048"}}
    assert source.read_bytes() == original


def _parity_launchers(tmp_path):
    launcher = tmp_path / "parity_launcher.py"
    wrapper = tmp_path / "parity_child.py"
    launcher.write_text(
        "import secrets, subprocess, sys\n"
        "from stateframe import cli\n"
        "wrapper, *args = sys.argv[1:]\n"
        "original = secrets.token_hex\n"
        "used = False\n"
        "def fixed_hex(size=None):\n"
        "    global used\n"
        "    if size == 16 and not used:\n"
        "        used = True\n"
        "        return 'a' * 32\n"
        "    return original(size)\n"
        "secrets.token_hex = fixed_hex\n"
        "popen = subprocess.Popen\n"
        "def child(command, *positional, **keywords):\n"
        "    if len(command) == 5 and list(command[1:3]) == ['-B', '-c'] and command[4] == 'stateframe._child':\n"
        "        import ast, os, re\n"
        "        child_path, run_path = ast.literal_eval(re.search(r'sys\\.argv=(\\[.*?\\]);', command[3]).group(1))\n"
        "        command = [os.path.join(keywords.get('cwd') or '.', command[0]), '-B', child_path, run_path]\n"
        "        keywords['cwd'] = run_path\n"
        "    if len(command) >= 4 and str(command[2]).endswith('_child.py'):\n"
        "        command = [command[0], command[1], wrapper, command[2], command[3]]\n"
        "    return popen(command, *positional, **keywords)\n"
        "subprocess.Popen = child\n"
        "raise SystemExit(cli.main(args))\n")
    wrapper.write_text(
        "import os, runpy, sys\n"
        "child, run = sys.argv[1:]\n"
        "sys.path.insert(0, os.path.dirname(child))\n"
        "sys.argv = [child, run]\n"
        "runpy.run_path(child, run_name='__main__')\n")
    return launcher, wrapper


@pytest.mark.parametrize("example,task", [
    ("discount_bug", "Fix the pricing code so the tests pass."),
    ("tiny_site", "Build the small static shop site described in the README."),
    ("brief_to_report", "Write the report the brief asks for."),
])
def test_switch_off_bytes_match_base_release(tmp_path, baseline_checkout, example, task):  # noqa: F811
    baseline = baseline_checkout
    assert (baseline / "src/stateframe/engine/ENGINE_SOURCE.json").is_file()
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples" / example, repo)
    launcher, wrapper = _parity_launchers(tmp_path)
    outputs = []
    for checkout, label in ((baseline, "baseline"), (ROOT, "current")):
        script = Script(json.loads((ROOT / "examples" / f"{example}.script.json").read_text()))
        server = serve(script)
        run = tmp_path / "run"
        environment = _scripted_environment(checkout)
        # Pinned off on both sides: switch-off bytes must match the immediate base release.
        environment["STATEFRAME_FINAL_CACHE_LAYOUT"] = "off"
        environment["STATEFRAME_PAGE_LOG"] = "off"
        profile_args = historical_profile_args(checkout, baseline, environment)
        try:
            result = subprocess.run(
                [sys.executable, str(launcher), str(wrapper), "run", "--repo", str(repo),
                 "--task", task, "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                 "--model", "scripted", "--run-dir", str(run),
                 "--test-python", sys.executable, "--max-turns", "16", "--quiet",
                 *profile_args],
                env=environment, capture_output=True, text=True, timeout=RUN_TIMEOUT_SECONDS)
            assert result.returncode == 0, result.stdout + result.stderr
            script.assert_consumed()
            outputs.append([path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))])
            if label == "baseline":
                run.rename(tmp_path / "baseline_run")
        finally:
            server.shutdown()
            server.server_close()
    assert outputs[0]
    # The receipt-determinism change (11-03) moved request_id and the receipt IDs derived
    # like it; every other byte must still match the base release.
    from tools.compare_no_mcp_requests import (
        DERIVED_RESULT_FIELDS, MOVED_ID_FIELDS, planted_body_change_is_caught,
        release_wire_id_drift, request_id_handle_mismatches, unbacked_result_hash_changes)
    # Both adjacent releases already carry the same public-check wording.
    assert outputs[0] == outputs[1]
    problems, kinds = release_wire_id_drift(outputs[0], outputs[1])
    assert not problems, problems
    assert set(kinds) <= MOVED_ID_FIELDS | DERIVED_RESULT_FIELDS, kinds
    assert unbacked_result_hash_changes(tmp_path / "baseline_run", tmp_path / "run") == []
    assert planted_body_change_is_caught(outputs[1][0])
    assert request_id_handle_mismatches(tmp_path / "run") == []


def _scripted_wire(tmp_path, label, layout, *, example="discount_bug",
                   task="Fix the pricing code so the tests pass.", tokenize=True,
                   return_details=False):
    """Request bodies from one scripted example run; None leaves the switch unset."""
    # Same repo and run paths for every arm (paths reach the request bytes); renamed afterwards.
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples" / example, repo)
    launcher, wrapper = _parity_launchers(tmp_path / f"launch-{label}")
    script_document = json.loads((ROOT / "examples" / f"{example}.script.json").read_text())
    if not tokenize:
        script_document.pop("tokenize", None)
    script = Script(script_document)
    server = serve(script)
    run = tmp_path / "run"
    environment = _scripted_environment(ROOT)
    environment.pop("STATEFRAME_FINAL_CACHE_LAYOUT", None)
    if layout is not None:
        environment["STATEFRAME_FINAL_CACHE_LAYOUT"] = layout
    environment["STATEFRAME_PAGE_LOG"] = "off"
    try:
        result = subprocess.run(
            [sys.executable, str(launcher), str(wrapper), "run", "--repo", str(repo),
             "--task", task,
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
             "--model", "scripted", "--run-dir", str(run),
             "--test-python", sys.executable, "--max-turns", "16", "--quiet"],
            env=environment, capture_output=True, text=True, timeout=RUN_TIMEOUT_SECONDS)
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
    finally:
        server.shutdown()
        server.server_close()
    events = measurement_events(run)
    assert not [row for row in events if (row.get("kind") or row.get("event")) == "final_cache_layout_failed_open"]
    wires = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
    sends = [json.loads(line) for line in (run / "sends.jsonl").read_text().splitlines()]
    run.rename(tmp_path / f"run-{label}")
    repo.rename(tmp_path / f"repo-{label}")
    return (wires, events, sends) if return_details else wires


def test_default_request_order_is_the_layout_on_order(tmp_path):
    (tmp_path / "launch-default").mkdir()
    (tmp_path / "launch-on").mkdir()
    (tmp_path / "launch-off").mkdir()
    default = _scripted_wire(tmp_path, "default", None)
    on = _scripted_wire(tmp_path, "on", "on")
    off = _scripted_wire(tmp_path, "off", "off")
    assert default and default == on
    assert off != on  # the control: switching it off restores the other order


def test_unset_switch_applies_layout_with_estimated_meter(tmp_path):
    (tmp_path / "launch-estimate").mkdir()
    wires, events, sends = _scripted_wire(
        tmp_path, "estimate", None, tokenize=False, return_details=True)
    frame_requests = [json.loads(wire) for wire in wires
                      if any(str(row.get("content", "")).startswith("[StateFrame]\n")
                             for row in json.loads(wire).get("messages", []))]
    assert frame_requests
    assert all(request["messages"][-1].get("name") == FINAL_LAYOUT_NAME
               for request in frame_requests)
    assert not [row for row in events
                if (row.get("kind") or row.get("event")) == "final_cache_layout_failed_open"
                and row.get("reason") in {"exceeds_measured_envelope", "meter_unavailable"}]
    frame_send_numbers = {
        index + 1 for index, wire in enumerate(wires)
        if any(str(row.get("content", "")).startswith("[StateFrame]\n")
               for row in json.loads(wire).get("messages", []))
    }
    sends_by_number = {row["send"]: row for row in sends}
    assert frame_send_numbers
    assert all(sends_by_number[number].get("final_layout", "plain") == "applied"
               for number in frame_send_numbers)


def test_scripted_near_ceiling_layout_failure_rate_guard_and_legacy_control(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import kernel_cache_layout_candidate as candidate
    from kernel_context import token_estimate
    from kernel_stateframe_final_message import AUTHORITY_OVERLAY_HEADER

    (tmp_path / "launch-guard").mkdir()
    wires = _scripted_wire(tmp_path, "guard", None)
    bodies = []
    for wire in wires:
        body = json.loads(wire)
        if body["messages"][-1].get("name") == FINAL_LAYOUT_NAME:
            body["messages"] = semantic_messages(body["messages"])
        frame_index = next((index for index, row in enumerate(body["messages"])
                            if str(row.get("content", "")).startswith("[StateFrame]\n")), None)
        if frame_index is None:
            continue
        body["messages"].insert(frame_index, {
            "role": "user", "content": "[Optional source]\n" + "x" * 16384,
        })
        bodies.append(body)
    assert len(bodies) >= 2, "scripted fixture must produce multiple frame requests"

    class NearCeilingMeter:
        def measure(self, body):
            count = token_estimate(body)
            if body["messages"][-1].get("name") == FINAL_LAYOUT_NAME:
                count += 2000
            return count, "estimate"

    def run_candidates(candidates, *, can_trim):
        results = []
        for index, original in enumerate(candidates, start=1):
            body = copy.deepcopy(original)
            token_ceiling = token_estimate(body)
            byte_ceiling = len(json.dumps(body).encode())
            journal = SimpleNamespace(events=[])

            def emit(kind, **fields):
                journal.events.append((kind, fields))

            journal.emit = emit
            capture = SimpleNamespace(journal=journal, request_id=f"guard-{index}",
                                      request_source_final_delivery=None, step=index)
            if can_trim:
                def trim_optional(_tokens, _bytes):
                    body["messages"] = [row for row in body["messages"]
                                        if not str(row.get("content", "")).startswith("[Optional source]")]

                trim = trim_optional
            else:
                def trim_without_change(_tokens, _bytes):
                    return None

                trim = trim_without_change
            result = candidate.render_final_cache_candidate(
                capture, None, body, meter=NearCeilingMeter(),
                inputs={"token_ceiling": token_ceiling, "byte_ceiling": byte_ceiling,
                        "source_plan": {}, "sources": {}, "receipt": None,
                        "_final_layout_trim": trim})
            failed = sum(kind == "final_cache_layout_failed_open" for kind, _fields in journal.events)
            results.append((result, failed))
        return results

    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "on")
    monkeypatch.setattr("kernel_request_source_window.verify_final_source_delivery",
                        lambda *_args, **_kwargs: {"status": "COMPLETE"})
    monkeypatch.setattr("kernel_request_source_window.source_delivery_satisfied", lambda _receipt: True)

    def assert_failure_rate_guard(results):
        failures = sum(failed for _result, failed in results)
        assert failures / len(results) <= 0.10, (
            f"final_cache_layout_failed_open rate {failures}/{len(results)} exceeds 10%")

    good = run_candidates(bodies, can_trim=True)
    assert_failure_rate_guard(good)
    assert all(result is not None and result["messages"][-1].get("name") == FINAL_LAYOUT_NAME
               for result, _failed in good)

    real_project = candidate._project_final_cache_layout

    def planted_legacy_projection(body):
        projected = real_project(body)
        state = next(row for row in projected["messages"]
                     if str(row.get("content", "")).startswith("[StateFrame]\n"))
        payload = json.loads(state["content"].split("\n", 1)[1])
        state["content"] = "[StateFrame]\n" + json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        final = projected["messages"][-1]
        marker = AUTHORITY_OVERLAY_HEADER + "\n"
        prefix, encoded = final["content"].split(marker, 1)
        overlay, consumed = json.JSONDecoder().raw_decode(encoded)
        order = overlay.pop("order")
        moved_content = {item["index"]: prefix[item["start"]:item["end"]]
                         for item in order["moved"]}
        overlay["fields"] = [
            {"path": field["path"], "value": field["value"] if "value" in field
             else (moved_content[field["message"]][field["span"][0]:field["span"][1]]
                   if "span" in field else moved_content[field["message"]])}
            for field in overlay["fields"]
        ]
        final["content"] = prefix + marker + json.dumps(
            overlay, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + encoded[consumed:]
        return projected

    with monkeypatch.context() as control:
        control.setattr(candidate, "_final_layout_reserve", lambda *_args, **_kwargs: (0, 0))
        control.setattr(candidate, "_project_final_cache_layout", planted_legacy_projection)
        old_projection = run_candidates(bodies, can_trim=False)
        with pytest.raises(AssertionError, match="exceeds 10%"):
            assert_failure_rate_guard(old_projection)


def test_default_layout_steps_aside_for_page_log_and_explicit_on_still_refuses(monkeypatch):
    import kernel_cache_layout_candidate as candidate

    events = []
    capture = type("Capture", (), {"request_id": "r1", "journal": type("J", (), {
        "emit": lambda self, kind, **fields: events.append((kind, fields))})()})()
    body = {"messages": [{"role": "system", "content": "s"}]}
    monkeypatch.setattr(candidate, "mode", lambda: "on")
    monkeypatch.delenv("STATEFRAME_FINAL_CACHE_LAYOUT", raising=False)
    assert candidate.render_final_cache_candidate(capture, None, body, meter=None, inputs={}) is body
    assert events and events[0][0] == "final_cache_layout_failed_open" and events[0][1]["reason"] == "page_log_on"
    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "on")
    with pytest.raises(ValueError, match="page log"):
        candidate.render_final_cache_candidate(capture, None, body, meter=None, inputs={})


def test_default_layout_fails_open_on_an_unprojectable_request(monkeypatch):
    import kernel_cache_layout_candidate as candidate

    events = []
    capture = type("Capture", (), {"request_id": "r1", "journal": type("J", (), {
        "emit": lambda self, kind, **fields: events.append((kind, fields))})()})()
    body = {"messages": []}  # not a frame request: the projection refuses it
    monkeypatch.setattr(candidate, "mode", lambda: "off")
    monkeypatch.delenv("STATEFRAME_FINAL_CACHE_LAYOUT", raising=False)
    assert candidate.render_final_cache_candidate(capture, None, body, meter=None, inputs={}) is body
    assert events[0][1]["reason"] == "cannot_project"
    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "on")
    with pytest.raises(ValueError, match="message array"):
        candidate.render_final_cache_candidate(capture, None, body, meter=None, inputs={})


def test_scripted_final_sealed_wire_and_planted_violation(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    script = Script(json.loads((ROOT / "examples/discount_bug.script.json").read_text()))
    server = serve(script)
    run = tmp_path / "run"
    environment = _scripted_environment(ROOT)
    environment["STATEFRAME_FINAL_CACHE_LAYOUT"] = "on"
    environment["STATEFRAME_PAGE_LOG"] = "off"
    try:
        result = subprocess.run(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Fix the pricing code so the tests pass.",
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
             "--model", "scripted", "--run-dir", str(run),
             "--test-python", sys.executable, "--max-turns", "16", "--quiet"],
            env=environment, capture_output=True, text=True, timeout=RUN_TIMEOUT_SECONDS)
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
    finally:
        server.shutdown()
        server.server_close()

    wires = sorted((run / "wire").glob("*.request.json"))
    assert wires
    digests = set()
    for path in wires:
        raw = path.read_bytes()
        digests.add("sha256:" + hashlib.sha256(raw).hexdigest())
        rows = json.loads(raw)["messages"]
        state_index = next(i for i, row in enumerate(rows)
                           if str(row.get("content") or "").startswith("[StateFrame]\n"))
        assert state_index > 2
        assert any(str(row.get("content") or "").startswith("[Current source:")
                   for row in rows[2:state_index])
        assert sum(str(row.get("content") or "").count("[CONTINUATION LIMITS |")
                   for row in rows) == 1
        assert "[CONTINUATION LIMITS |" in rows[-1]["content"]
        frame = json.loads(rows[state_index]["content"].split("\n", 1)[1])
        assert not _payload_has_authority_keys(frame, final=True)
        assert semantic_messages(rows)[2]["content"].startswith("[StateFrame]\n")

    events = measurement_events(run)
    final_events = [row for row in events if row.get("event") == "cache_layout_final_wire"
                    or row.get("kind") == "cache_layout_final_wire"]
    assert final_events
    assert digests.issubset({row.get("body_sha256") for row in final_events})
    assert all(row.get("authority_message_index") == len(row.get("message_order", ())) - 1
               for row in final_events)
    assert all(row["message_order"][0] == "system"
               and row["message_order"][-1] == "final_authority"
               and row["message_order"].index("source") < row["message_order"].index("state")
               for row in final_events)

    broken = copy.deepcopy(json.loads(wires[0].read_bytes())["messages"])
    broken[2]["content"] += "\n[CONTINUATION LIMITS | planted]"
    with pytest.raises(CacheLayoutError, match="physically final"):
        semantic_messages(broken)


def test_shipped_profile_starts_beside_one_file_too_large_to_send_whole(tmp_path):
    """Without a tokenizer, one 70 KB line cannot be sent whole: list it, page it, protect it."""
    from _narrowed_request import (
        assert_left_out_and_readable, assert_within_measured_cap, tool_replies,
    )
    from _stateframe_home import isolated_stateframe_home
    from _timeouts import scaled
    from engine_run import run_monitored
    from stateframe.scripted_endpoint import Script

    repo, run_dir = tmp_path / "repo", tmp_path / "run"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    source_path = repo / "shop/pricing.py"
    source_path.write_text(source_path.read_text(encoding="utf-8") + "\nPADDING = '" + "x" * 70_000 + "'\n",
                           encoding="utf-8")
    source = source_path.read_bytes()
    script = Script({"model": "scripted", "slots": [131_072], "steps": [
        {"tool": "edit", "arguments": {"path": "shop/pricing.py", "function_source": "VALUE = 1\n"}},
        {"tool": "read", "arguments": {"path": "shop/pricing.py", "max_chars": 46_000}},
        {"tool": "done", "arguments": {"summary": "Read the pricing module."}, "required": False},
    ]})
    server = serve(script)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("STATEFRAME_", "LLAMA_CPP_TOKENIZE_"))}
    environment.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    try:
        run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task",
             "Fix apply_discount in shop/pricing.py and pass tests/test_pricing.py.",
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
             "--model", "scripted", "--run-dir", str(run_dir), "--test-python", sys.executable,
             "--max-turns", "3", "--no-run-env", "--quiet", "--json"],
            env=environment, run_dir=run_dir, expected_seconds=scaled(900))
    finally:
        server.shutdown()
        server.server_close()

    wires = [path.read_bytes() for path in sorted((run_dir / "wire").glob("*.request.json"))]
    sent = [(wire, json.loads(wire)) for wire in wires if b"[StateFrame]\\n" in wire]
    assert len(sent) >= 3
    events = measurement_events(run_dir)
    for wire, _body in sent:
        assert_within_measured_cap(wire, events)
    assert_left_out_and_readable(sent[0][1], "shop/pricing.py")
    assert "REJECTED" in tool_replies(sent[1][1])
    assert (run_dir / "workspace/shop/pricing.py").read_bytes() == source
    assert "return round(price * percent / 100, 2)" in tool_replies(sent[2][1])


def _assert_compact_page_refit(wire, events, full_tools, source):
    from kernel_tokenlab_cache_stable import tool_argument_schema

    def contracts(tools):
        return [(tool["function"]["name"], tool_argument_schema(tool)) for tool in tools]

    body = json.loads(wire)
    [page] = [row["content"] for row in body["messages"] if row["role"] == "tool"]
    header, continuation, delivered = page.split("\n", 2)
    revision = hashlib.sha256(source).hexdigest()
    assert f"revision=sha256:{revision}" in header and f"cursor=read1:{revision}:" in continuation
    assert f"bytes={len(delivered.encode())} " in header
    assert "PADDING = '" in delivered and source.startswith(delivered.encode())

    digest = "sha256:" + hashlib.sha256(wire).hexdigest()
    [receipt] = [row for row in events if row["kind"] == "request_budget_final_wire"
                 and row.get("phase") == "frozen_transport_revalidation"
                 and row.get("measurement_body_sha256") == digest]
    assert receipt["status"] == "READY" and receipt["measure_method"] == "calibrated_bytes"
    assert receipt["measured_prompt_tokens"] <= receipt["max_prompt_tokens"]
    assert receipt["request_bytes"] == len(wire) <= receipt["max_request_bytes"]
    assert contracts(body["tools"]) == contracts(full_tools)
    assert len(json.dumps({**body, "tools": full_tools}).encode()) > receipt["max_request_bytes"]


@pytest.mark.parametrize(("read_chars", "case"), [
    (44_000, "estimated-prompt-overage"),
    (46_000, "protected-page-refit"),
    (60_000, "protected-bytes-over-limit"),
])
def test_calibrated_over_limit_wire_trims_or_resumes_when_no_trim_remains(
    tmp_path, read_chars, case,
):
    import signal
    import threading
    import time

    from _stateframe_home import isolated_stateframe_home
    from _timeouts import scaled
    from engine_run import run_monitored, start_monitored
    from fixtures.process_signals import record_identity, signal_run_verified
    from kernel_frame_allocation_capture import calibrated_estimate
    from kernel_request_budget import ENDPOINT_PROMPT_TOKEN_BUDGET
    from kernel_request_diet import RequestTokenMeter
    from stateframe.scripted_endpoint import Script, ScriptStepUnavailable

    class PausingScript(Script):
        def __init__(self):
            super().__init__({
                "model": "scripted", "slots": [131_072],
                "steps": [
                    {"tool": "read", "arguments": {
                        "path": "shop/pricing.py", "max_chars": read_chars,
                    }},
                    {"tool": "str_replace", "arguments": {
                        "path": "shop/pricing.py",
                        "old_str": "    return round(price * percent / 100, 2)",
                        "new_str": "    return round(price * (100 - percent) / 100, 2)",
                    }},
                    {"tool": "run_tests", "arguments": {"target": "tests/test_pricing.py"}},
                    {"tool": "done", "arguments": {
                        "summary": "Returned the discounted price and preserved rounding.",
                    }},
                ],
            })
            self.waiting = threading.Event()
            self.release = threading.Event()
            self.paused = False

        def next_call(self, offered):
            if len(self.requests) == 2 and not self.paused:
                self.paused = True
                self.waiting.set()
                if not self.release.wait(120):
                    raise TimeoutError("estimate test run was not interrupted")
                raise ScriptStepUnavailable("request interrupted before a response")
            return super().next_call(offered)

    layout = "on"
    repo = tmp_path / f"repo-{layout}"
    shutil.copytree(ROOT / "examples/discount_bug", repo)
    source_path = repo / "shop/pricing.py"
    original_source = source_path.read_text(encoding="utf-8")
    padding = "PADDING = '" + "x" * 70_000 + "'"
    source_path.write_text(
        original_source + "\n" + padding + "\n",
        encoding="utf-8",
    )
    task = "Fix apply_discount in shop/pricing.py. Keep two-decimal rounding and pass tests/test_pricing.py."
    run_dir = tmp_path / f"run-{layout}"
    script = PausingScript()
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("STATEFRAME_")}
    environment.update(
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"),
                                    str(ROOT / "src/stateframe/engine"),
                                    str(ROOT / "tests"))),
        STATEFRAME_HOME=isolated_stateframe_home(),
        STATEFRAME_CHECKPOINT="off",
        STATEFRAME_FINAL_CACHE_LAYOUT=layout,
        STATEFRAME_PAGE_LOG="off",
    )
    environment["STATEFRAME_WORKING_SET_ALLOCATOR"] = "off"
    environment.pop("LLAMA_CPP_TOKENIZE_URL", None)
    environment.pop("LLAMA_CPP_TOKENIZE_KEY_ENV", None)
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
        "--task", task, "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted",
        "--run-dir", str(run_dir), "--test-python", sys.executable,
        "--max-turns", "16", "--timeout", "3600", "--no-run-env", "--quiet", "--json",
    ]
    process = None
    launched_after = time.time()
    try:
        process = start_monitored(
            command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, run_dir=run_dir, expected_seconds=scaled(900),
            step=f"{layout} estimated request before resume",
        )
        deadline = time.monotonic() + scaled(900)
        while (not script.waiting.is_set() and process.poll() is None
               and time.monotonic() < deadline):
            time.sleep(0.05)
        if case == "protected-bytes-over-limit":
            assert not script.waiting.is_set(), "over-byte-limit minimum reached the endpoint"
            assert process.poll() is not None and process.returncode != 0
            assert len(script.requests) == 1
            assert len(list((run_dir / "wire").glob("*.request.json"))) == 1
            events = measurement_events(run_dir)
            [minimum] = [row["minimum_detail"] for row in events
                         if row["kind"] == "frame_minimum_exhausted"]
            assert minimum["measure_method"] == "calibrated_bytes"
            assert minimum["protected_request_bytes"] > minimum["protected_byte_limit"]
            assert minimum["request_bytes"] > minimum["max_request_bytes"]
            assert not any(row["kind"] == "estimated_prompt_overage_advisory" for row in events)
            assert (run_dir / "workspace/shop/pricing.py").read_bytes() == source_path.read_bytes()
            return
        assert script.waiting.is_set(), "run did not reach the over-limit request"
        request = script.requests[-1]
        messages = request.get("messages", [])
        assert any(str(row.get("content") or "").startswith("[read page]")
                   for row in messages if row.get("role") == "tool")
        meter = RequestTokenMeter(disabled=True)
        meter.bind_request("estimate-runtime", "estimate-runtime")
        estimated_tokens = calibrated_estimate(request, meter)
        if case == "estimated-prompt-overage":
            assert estimated_tokens > ENDPOINT_PROMPT_TOKEN_BUDGET, estimated_tokens
        else:
            assert estimated_tokens <= ENDPOINT_PROMPT_TOKEN_BUDGET, estimated_tokens

        children = subprocess.check_output(
            ["pgrep", "-P", str(process.pid)], text=True,
        ).split()
        assert len(children) == 1, children
        child = int(children[0])
        identity = record_identity(child, launched_after=launched_after,
                                   command_fragment="_child.py")
        signal_run_verified(
            run_dir, child, identity, signal.SIGKILL,
            deadline=time.monotonic() + scaled(120),
            what=f"{layout} estimate resume verification",
            require_checkpoint_saved=False,
        )
        script.release.set()
        process.communicate(timeout=scaled(120))
        completed = run_monitored(
            [sys.executable, "-m", "stateframe", "resume", str(run_dir),
             "--endpoint", endpoint],
            env=environment, run_dir=run_dir, expected_seconds=scaled(900),
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
    finally:
        script.release.set()
        if process is not None and process.poll() is None:
            from fixtures.process_signals import signal_run_owned

            signal_run_owned(
                run_dir, process, signal.SIGKILL, deadline=time.monotonic(),
                what=f"{layout} estimate test cleanup",
                require_checkpoint_saved=False, group=True,
            )
            process.communicate(timeout=scaled(10))
        server.shutdown()
        server.server_close()

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["succeeded"] is True, summary
    script.assert_consumed()
    resume = summary["resume"]
    assert resume["faithful"] and resume["divergence"] is None
    assert resume["recorded_exchanges"] == resume["replayed"] == 1
    interrupted = (run_dir / "attempts/1/wire/0002.request.json").read_bytes()
    reissued = (run_dir / "wire/0002.request.json").read_bytes()
    assert interrupted == reissued
    body = json.loads(reissued)
    assert len(script.requests) == 5  # Four answered calls and the interrupted second call.
    assert script.requests[1] == script.requests[2] == body
    joined = "\n".join(str(row.get("content") or "") for row in body["messages"])
    assert "Fix apply_discount in shop/pricing.py" in joined
    assert "return round(price * percent / 100, 2)" in joined
    assert any(tool.get("function", {}).get("name") == "read" for tool in body["tools"])

    events = measurement_events(run_dir)
    if case == "protected-page-refit":
        _assert_compact_page_refit(reissued, events, script.requests[0]["tools"], source_path.read_bytes())
        return
    [minimum] = [row for row in events if row["kind"] == "estimated_prompt_minimum_sent"
                 and row["request_bytes"] == len(reissued)]
    assert minimum["request_bytes"] <= minimum["max_request_bytes"]
    assert minimum["prompt_tokens"] > minimum["max_prompt_tokens"]
    [advisory] = [row for row in events if row["kind"] == "estimated_prompt_overage_advisory"
                  and row["request_id"] == minimum["request_id"]]
    assert advisory["prompt_tokens"] == minimum["prompt_tokens"]
    assert advisory["max_prompt_tokens"] == minimum["max_prompt_tokens"]
    refits = [row for row in events if row["kind"] == "f4_budget_fit"]
    assert any(row["changed"] and row["initial_tokens"] > row["final_tokens"] for row in refits)
