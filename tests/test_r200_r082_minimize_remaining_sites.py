"""Exercise the remaining-sites experiment on a scripted provider wire."""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from _hero_profile import worker_profile
from _journal import measurement_events
from engine_run import run_monitored, sandbox_test_python, start_monitored
from fixtures.process_signals import signal_run_owned
from test_r200_f038_committing_architecture_plan import (
    PUBLIC_RELEASE,
    _assert_wire_equal,
    _wire,
)
from test_r200_f060_read_only_view import SOURCE_EVIDENCE
from tools.adjacent_release import ADJACENT_RELEASE, write_shared_profile
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree

from stateframe.scripted_endpoint import Script, make_handler, serve

ROOT = Path(__file__).resolve().parents[1]
SWITCH = "STATEFRAME_R200_R082_MINIMIZE_REMAINING_SITES"
FULL_SWITCH = "STATEFRAME_REMAINING_SITES"
PREFIX = "\n[host] Remaining ticket site: "
TASK = "Disable `LEGACY_MODE = True` in app.py and worker.py."
# The two pinned release epochs render distinct host policy, frame notices and tails.
# Fingerprint only those exact before/after messages, in physical request order.
HISTORICAL_HOST_DELTA = "5152855e845a5053cf4b72b8a14621119e6426cac566c1dca99c3c1fb161ef3b"
STALE_APP_OBSERVATION = (
    "\nyour belief about app.py:re-observed source predates your edit at turn 1 — re-observe before relying on it"
)


def _step(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


def _scripted_run(folder, tree, *, compact=None, full="off", reference=None,
                  shared_profile=None, record_effects=False):
    folder.mkdir()
    repo = folder / "repo"
    provider = folder / "provider"
    if record_effects:
        provider.mkdir()
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text("LEGACY_MODE = True\n", encoding="utf-8")
    (repo / "worker.py").write_text("# LEGACY_MODE = True\nLEGACY_MODE = True\n", encoding="utf-8")
    (repo / "tests/test_app.py").write_text(
        "from app import LEGACY_MODE\n\ndef test_app():\n    assert LEGACY_MODE is False\n",
        encoding="utf-8",
    )
    steps = [
        _step("read", path="app.py"),
        _step("str_replace", path="app.py", old_str="LEGACY_MODE = True", new_str="LEGACY_MODE = False"),
        _step("read", path="worker.py"),
        _step("str_replace", path="worker.py", old_str="\nLEGACY_MODE = True", new_str="\nLEGACY_MODE = False"),
        _step("done", summary="Disabled both legacy modes."),
    ]
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})
    received = []
    handler = make_handler(script)
    pending = Event()
    release = Event()

    class WireHandler(handler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return super().do_POST()
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            received.append(raw)
            if record_effects:
                (provider / f"{len(received):04d}.request.json").write_bytes(raw)
            if len(received) == 3:
                self._send(429, {"error": {"message": "rate limit"}})
                return
            if len(received) == 4:
                pending.set()
                release.wait()
                self.close_connection = True
                return
            if len(received) == 5:
                self._send(400, {"error": {"code": "context_length_exceeded"}})
                return
            reader = self.rfile
            try:
                self.rfile = BytesIO(raw)
                return super().do_POST()
            finally:
                self.rfile = reader

    profile = (json.loads(shared_profile.read_bytes()) if shared_profile is not None
               else worker_profile(tree, reference=reference))
    if shared_profile is not None and tree != reference:
        profile["switches"][SOURCE_EVIDENCE] = "off"
    profile["switches"][FULL_SWITCH] = full
    profile["switches"]["STATEFRAME_CHECKPOINT_EVERY"] = "1"
    profile_path = folder / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("STATEFRAME_", "REACT_", "LLAMA_CPP_", "SF_"))}
    environment.update({
        "HOME": str(folder), "STATEFRAME_HOME": str(folder / "home"),
        "PYTHONPATH": os.pathsep.join(str(tree / path) for path in ("src", "src/stateframe/engine")),
        "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
        "STATEFRAME_TRANSPORT_BACKOFF_S": "0",
    })
    if compact is not None:
        environment[SWITCH] = compact
    run = folder / "run"
    server = serve(script)
    server.RequestHandlerClass = WireHandler
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        with sandbox_test_python(sys.executable) as test_python:
            command = [
                sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
                "--target", "app.py", "--edit", "worker.py", "--check", "tests/test_app.py",
                "--endpoint", endpoint, "--model", "scripted",
                "--run-dir", str(run), "--test-python", test_python, "--no-run-env",
                "--profile", str(profile_path), "--quiet",
            ]
            with start_monitored(command, env=environment, expected_seconds=120) as first:
                while first.poll() is None and not pending.wait(0.1):
                    pass
                assert pending.is_set(), first.stdout_text + first.stderr_text
                signal_run_owned(run, first, signal.SIGTERM, deadline=time.monotonic() + 60,
                                 what="r082 first run before resume")
                assert first.wait() != 0, first.stdout_text + first.stderr_text
            release.set()
            assert len(received) == 4 and script.position == 2
            process = run_monitored([
                sys.executable, "-m", "stateframe", "resume", str(run),
                "--endpoint", endpoint, "--quiet",
            ], env=environment, capture_output=True, text=True, expected_seconds=120)
        traceback = run / "child-traceback.txt"
        assert process.returncode == 0, (process.stdout + process.stderr
                                          + (traceback.read_text() if traceback.exists() else ""))
        script.assert_consumed()
        assert len(received) == len(steps) + 3
        assert received[2] == received[3] == received[4]
        assert len(received[5]) < len(received[4])
        assert not (run / "resume-divergence.json").exists()
        return received
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def _assert_profile_controls(spec, *, full, compact, source_evidence, task_acceptance):
    env = spec["environment"]
    assert (spec["check_source"], spec["runner_kind"]) == ("tests", "pytest")
    assert env[FULL_SWITCH] == full
    assert env.get(SWITCH) == compact
    assert env["STATEFRAME_CHECKPOINT_EVERY"] == "1"
    assert env.get(SOURCE_EVIDENCE) == source_evidence
    assert env.get("STATEFRAME_TASK_ACCEPTANCE") == task_acceptance
    if task_acceptance == "off":
        assert (spec["environment_sources"]["STATEFRAME_TASK_ACCEPTANCE"]
                == "runner:task-acceptance-needs-no-check")


def _assert_archived_effects(run, tree, repo, received, *, full, compact,
                             source_evidence, task_acceptance=None):
    label = run.parent.name
    spec = json.loads((run / "spec.json").read_bytes())
    assert Path(spec["engine_dir"]).resolve() == (tree / "src/stateframe/engine").resolve()
    _assert_profile_controls(spec, full=full, compact=compact,
                             source_evidence=source_evidence, task_acceptance=task_acceptance)
    replay = spec["resume"]
    previous = Path(replay["previous_attempt"])
    assert previous.parent == run / "attempts"
    assert not replay.get("restart_live")
    assert len(replay["tape"]) == 2
    _assert_wire_equal(received[:4], _wire(previous), step=f"{label} interrupted archive")
    _assert_wire_equal(received[:2] + received[4:], _wire(run), step=f"{label} resumed archive")
    rejected = [event for attempt in (previous, run) for event in measurement_events(attempt)
                if event["kind"] == "transport_error" and event.get("http_status") in (429, 400)]
    (run.parent / "r082-retry-effects.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
    assert [(event["http_status"], event["retry_budget"], event["retry_scheduled"]) for event in rejected] == [
        (429, "rate_limit", True), (400, "capacity", True),
    ], rejected
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["succeeded"] and summary["artifact"] == "saved", summary
    assert summary["tests_before"]["passed"] is False and summary["tests_after"]["passed"] is True
    assert sorted(summary["files_changed"]) == ["app.py", "worker.py"]
    assert (run / "workspace/app.py").read_text() == "LEGACY_MODE = False\n"
    assert (run / "workspace/worker.py").read_text() == "# LEGACY_MODE = True\nLEGACY_MODE = False\n"
    assert (repo / "app.py").read_text() == "LEGACY_MODE = True\n"
    assert (repo / "worker.py").read_text() == "# LEGACY_MODE = True\nLEGACY_MODE = True\n"


def _assert_historical_host_evolution(historical, released):
    host_delta = []
    for number, (historical_body, released_body) in enumerate(zip(historical, released, strict=True), 1):
        old, new = json.loads(historical_body), json.loads(released_body)
        assert json.dumps(old).encode() == historical_body and json.dumps(new).encode() == released_body
        old_messages, new_messages = old.pop("messages"), new.pop("messages")
        assert old == new, f"request {number}: provider envelope changed"

        old_system, new_system = old_messages.pop(0), new_messages.pop(0)
        old_tail, new_tail = old_messages.pop(), new_messages.pop()
        assert old_system["role"] == new_system["role"] == "system"
        for tail in (old_tail, new_tail):
            assert tail["role"] == "user" and tail["content"].startswith("[WIRE VOLATILE TAIL]\n")
        frames = [index for index, message in enumerate(old_messages)
                  if message["role"] == "user" and message["content"].startswith("[StateFrame]\n")]
        assert len(frames) == 1
        frame = frames[0]
        added_notice = new_messages.pop(frame)
        assert added_notice["role"] == "user" and old_messages[frame] == new_messages[frame]

        if number == 7:
            replies = [message for message in new_messages if message["role"] == "tool"
                       and message["content"].startswith("[read page] path=worker.py ")]
            assert len(replies) == 1 and replies[0]["content"].endswith(STALE_APP_OBSERVATION)
            replies[0]["content"] = replies[0]["content"].removesuffix(STALE_APP_OBSERVATION)
        assert old_messages == new_messages, f"request {number}: unexpected change outside evolved host messages"

        changed = (old_system, new_system, added_notice, old_tail, new_tail)
        host_delta.append(sha256(json.dumps(changed, sort_keys=True).encode()).hexdigest())
    assert sha256("".join(host_delta).encode()).hexdigest() == HISTORICAL_HOST_DELTA, host_delta


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("full", "compact"), [("off", None), ("on", "off")])
def test_r082_minimize_remaining_sites_off_request_bytes_match_pinned_099(
        tmp_path, tmp_path_factory, full, compact):
    base = pinned_tree("29765b39820fd39800fd7292f52fb5bcb81e6069", tmp_path_factory)
    public = pinned_tree(PUBLIC_RELEASE, tmp_path_factory)
    adjacent = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    shared = write_shared_profile(base, tmp_path / "shared-profile.json", public, adjacent, ROOT)
    arms = (
        ("historical", base, None, None),
        ("historical-shared", base, None, shared),
        ("public", public, None, shared),
        ("adjacent-unset", adjacent, None, shared),
        ("adjacent-off", adjacent, "off", shared),
        ("current-unset", ROOT, None, shared),
        ("current-off", ROOT, "off", shared),
    )
    traces = {}
    failures = {}
    for label, tree, value, compatible in arms:
        try:
            folder = tmp_path / label
            traces[label] = _scripted_run(folder, tree, compact=value, full=full,
                                          reference=base, shared_profile=compatible, record_effects=True)
            _assert_archived_effects(
                folder / "run", tree, folder / "repo", traces[label],
                full=full, compact=value, source_evidence=None if tree == base else "off",
            )
        except (AssertionError, pytest.fail.Exception) as error:
            failures[label] = str(error)
    assert not failures, json.dumps(failures, indent=2)

    for label, trace in traces.items():
        assert all(PREFIX.strip().encode() not in body for body in trace), label
    _assert_wire_equal(traces["historical"], traces["historical-shared"], step="original 0.9.9 profile")
    mode = "unset" if compact is None else "off"
    projected = [expected_current_request(body, TASK) for body in traces["public"]]
    assert projected != traces["public"]
    _assert_wire_equal(projected, traces[f"adjacent-{mode}"], step="signed public .8/frozen .9")
    _assert_wire_equal(traces["adjacent-unset"], traces["adjacent-off"], step="frozen .9 unset/explicit off")
    _assert_wire_equal(traces[f"adjacent-{mode}"], traces[f"current-{mode}"], step="frozen .9/current .10")
    _assert_wire_equal(traces["current-unset"], traces["current-off"], step="current unset/explicit off")
    _assert_historical_host_evolution(traces["historical"], traces["public"])


def test_r082_minimize_remaining_sites_switch_defaults_off(monkeypatch):
    from kernel_remaining_sites import compact_enabled

    from stateframe import runner

    monkeypatch.delenv(SWITCH, raising=False)
    assert not compact_enabled()
    assert SWITCH not in runner.resolve_opt_in_switches()
    assert runner.OPT_IN_SWITCHES[SWITCH] == ("off", "on")
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_bytes())
    # The shipped profile leaves the switch unset so checkpoint manifests stay byte-identical to the previous release.
    assert SWITCH not in profile["switches"]
    assert profile["switches"][FULL_SWITCH] == "off"
    assert profile["switches"]["STATEFRAME_TASK_ACCEPTANCE"] == "on"
    monkeypatch.setenv(SWITCH, "false")
    assert not compact_enabled()
    assert runner.resolve_opt_in_switches()[SWITCH] == "off"
    monkeypatch.setenv(SWITCH, "on")
    assert compact_enabled()
    assert runner.resolve_opt_in_switches()[SWITCH] == "on"


@pytest.mark.host_sandbox
def test_r082_minimize_remaining_sites_on_path_is_bounded_and_idempotent(tmp_path):
    folder = tmp_path / "compact"
    shipped = worker_profile(ROOT)["switches"]
    received = _scripted_run(folder, ROOT, compact="on", full=shipped[FULL_SWITCH], record_effects=True)
    _assert_archived_effects(
        folder / "run", ROOT, folder / "repo", received, full="off", compact="on",
        source_evidence=shipped.get(SOURCE_EVIDENCE), task_acceptance="off",
    )
    assert [index for index, raw in enumerate(received) if PREFIX.strip().encode() in raw] == [2, 3, 4]
    messages = json.loads(received[3])["messages"]
    tool = [message for message in messages if message["role"] == "tool"][-1]
    assert tool["content"].count(PREFIX) == 1
    assert tool["content"].endswith(PREFIX + "worker.py:2")
    assert "status=PASS" in tool["content"]
    assert "Sites already changed:" not in tool["content"]


def test_compact_refresh_removes_only_the_owned_suffix(tmp_path, monkeypatch):
    import kernel_remaining_sites as sites
    from kernel_measurement import RequestCapture
    from kernel_request_budget import _wire_bytes

    monkeypatch.setattr("kernel_greenfact._green_revision", lambda runtime: (runtime.revision, None))
    monkeypatch.setattr("kernel_request_budget._request_token_meter",
                        lambda *_args, **_kwargs: SimpleNamespace(measure=lambda _body: (1, "tokenize")))
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    parent = "LEGACY_MODE = True\n"
    (tmp_path / "app.py").write_text("LEGACY_MODE = False\n", encoding="utf-8")
    worker = tmp_path / "worker.py"
    worker.write_text("# " + parent + parent, encoding="utf-8")
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=tmp_path, task_row={
            "msg": TASK, "target": "app.py",
            "files": {name: {"parent_src": parent} for name in ("app.py", "worker.py")},
        }),
        revision="tested", frame_ceiling=1000,
        host_check_receipts=[{"status": "PASS", "execution_complete": True,
                              "revision": "tested", "summary": "trusted pass"}],
    )
    quoted = "trusted pass" + PREFIX + "quoted.py:90"
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "check", "function": {"name": "run_tests"}}]},
        {"role": "tool", "tool_call_id": "check", "content": quoted},
    ]
    body = {"messages": messages}
    capture = object.__new__(RequestCapture)
    capture.request_budget_final_wire = {
        "status": "READY", "max_request_bytes": _wire_bytes(body), "max_prompt_tokens": 1000,
    }
    capture._framefit5_semantic_messages = messages
    profile = SimpleNamespace(mode="on")

    def refresh(request):
        return capture._refresh_compact_remaining_site(request, runtime, "mock", dialect="llama.cpp",
                                                       profile=profile)

    assert refresh(body) == body  # The entire budget is occupied by existing evidence.
    capture.request_budget_final_wire["max_request_bytes"] = 4000
    assert sites.render_remaining_sites(runtime, compact=True) == PREFIX + "worker.py:2"
    attached = refresh(body)
    assert attached["messages"][-1]["content"] == quoted + PREFIX + "worker.py:2"
    assert refresh(attached) == attached
    assert messages[-1]["content"] == quoted

    runtime.revision = "current"
    worker.write_text("# file changed after the check\n# " + parent + parent, encoding="utf-8")
    assert refresh(attached) == body
    assert capture._framefit5_semantic_messages == messages
    worker.write_text("# " + parent + "LEGACY_MODE = False\n", encoding="utf-8")
    assert sites.render_remaining_sites(runtime, compact=True) == ""


def test_compact_refresh_respects_learned_prompt_limit(monkeypatch):
    import kernel_remaining_sites as sites
    from kernel_measurement import RequestCapture
    from kernel_request_budget import ENDPOINT_PROMPT_TOKEN_BUDGET, _wire_bytes

    measured = []

    def measure(body):
        has_pointer = PREFIX.strip() in json.dumps(body)
        measured.append(has_pointer)
        return (5387 if has_pointer else 5370, "learned-tokenizer")

    monkeypatch.setattr("kernel_context.token_estimate", lambda _body: 100)
    monkeypatch.setattr("kernel_request_budget._request_token_meter",
                        lambda *_args, **_kwargs: SimpleNamespace(measure=measure))
    monkeypatch.setattr(sites, "compact_attachment", lambda _messages, _runtime:
                        ("check", PREFIX + "worker.py:2"))
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")

    messages = [
        {"role": "assistant", "tool_calls": [{"id": "check", "function": {"name": "run_tests"}}]},
        {"role": "tool", "tool_call_id": "check", "content": "trusted pass"},
    ]
    body = {"messages": messages}
    capture = object.__new__(RequestCapture)
    capture.request_budget_final_wire = {
        "status": "READY", "max_request_bytes": 1_000_000,
        "max_prompt_tokens": ENDPOINT_PROMPT_TOKEN_BUDGET,
    }
    capture._capacity_retry_limits = SimpleNamespace(max_prompt_tokens=5376)
    capture._framefit5_semantic_messages = messages
    runtime = SimpleNamespace(frame_ceiling=100_000)
    profile = SimpleNamespace(mode="on")

    assert measure(body)[0] <= capture._capacity_retry_limits.max_prompt_tokens
    refreshed = capture._refresh_compact_remaining_site(
        body, runtime, "mock", dialect="llama.cpp", profile=profile,
    )

    assert measured == [False, True]
    assert _wire_bytes(body) <= capture.request_budget_final_wire["max_request_bytes"]
    assert refreshed == body


def test_working_set_gate_respects_learned_prompt_limit(monkeypatch):
    from dataclasses import dataclass

    import kernel_remaining_sites as sites
    import kernel_working_set_live as live_module
    import kernel_working_set_prepare as prepare_module
    import kernel_working_set_render as render_module
    import kernel_working_set_shadow as shadow_module
    import kernel_working_set_snapshot as snapshot_module
    from kernel_request_budget import ENDPOINT_PROMPT_TOKEN_BUDGET

    @dataclass(frozen=True)
    class Snapshot:
        frame_limit: int
        layouts: tuple[str, ...]

    slot = SimpleNamespace(key="slot", richest_first=(("richest", 0),))
    monkeypatch.setattr(snapshot_module, "PreparationSnapshot", Snapshot)
    monkeypatch.setattr(shadow_module, "freeze_shadow",
                        lambda *_args, **_kwargs: Snapshot(frame_limit=1, layouts=("old",)))
    monkeypatch.setattr(render_module, "propose_slots", lambda _snapshot: (slot,))
    monkeypatch.setattr(render_module, "render_assignment", lambda *_args: object())
    monkeypatch.setattr(render_module, "materialize", lambda _rendered: SimpleNamespace(wire=b"wire"))
    monkeypatch.setattr(live_module, "live_measure", lambda _meter: lambda _wire:
                        SimpleNamespace(contract_valid=True, prompt_tokens=5387))
    monkeypatch.setattr(prepare_module, "_violations", lambda *_args: ())

    capture = SimpleNamespace(
        request_id="request",
        request_budget_final_wire={"max_prompt_tokens": ENDPOINT_PROMPT_TOKEN_BUDGET},
        _capacity_retry_limits=SimpleNamespace(max_prompt_tokens=5376),
    )
    runtime = SimpleNamespace(frame_ceiling=100_000)

    assert not sites.fits_working_set({}, runtime, capture, object(), "llama.cpp", "on")
