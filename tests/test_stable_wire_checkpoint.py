"""Checkpoint restore must preserve the resumed child's layout replay authority."""
from __future__ import annotations

import contextvars
import io
import json
from types import SimpleNamespace

import pytest

import kernel_bounded_http
import kernel_cache_layout_candidate as layout
import kernel_checkpoint as checkpoint
from kernel_measurement import ACTIVE_REQUEST
from stateframe import _child
from stateframe.replay_tape import Replayer, pending_request
from test_stable_wire_record import ENDPOINT, RESPONSE
from test_stable_wire_trim_selection import allocator as allocator


PROVIDERS = (
    "_REPLAY_LAYOUT_DECISION_PROVIDER",
    "_REPLAY_STABLE_WIRE_DECISION_PROVIDER",
    "_REPLAY_STABLE_WIRE_WINDOWS_PROVIDER",
    "_REPLAY_STABLE_WIRE_RESERVES_PROVIDER",
)


@pytest.fixture
def checkpoint_run(monkeypatch, tmp_path):
    # Direct-engine fixture: no runner spec.json, so opt into the legacy home-identity path.
    monkeypatch.setenv("STATEFRAME_CHECKPOINT_LEGACY_DIRECT_ENGINE", "1")
    # Snapshot the real layout module without serializing this pytest process's
    # unrelated engine patches, contexts or registered host participants.
    for name in ("_STATE", "_SAVE", "_SCANS", "_PARTICIPANTS"):
        monkeypatch.setattr(checkpoint, name, {})
    for name in ("_SIGNING_KEY", "_SECRETS"):
        monkeypatch.setattr(checkpoint, name, [])
    monkeypatch.setattr(checkpoint, "_is_state_module", lambda name, module: module is layout)
    monkeypatch.setattr(checkpoint, "_patched_callables", lambda: {})
    monkeypatch.setattr(checkpoint, "_context_items", lambda: [])
    monkeypatch.setattr(checkpoint.contextvars, "copy_context", contextvars.Context)
    monkeypatch.setattr(checkpoint, "install_continuous_clock", lambda saved: None)
    monkeypatch.setattr(_child, "HOST_STATE", {})
    monkeypatch.setattr(_child, "emit", lambda *args, **kwargs: None)
    checkpoint.register_signing_key(b"checkpoint-layout-test-key-0123456789")
    run = tmp_path / "engine-state"
    run.mkdir()
    frame = SimpleNamespace(f_code=checkpoint.save.__code__, f_locals={"step": 1})
    checkpoint._STATE["setup"] = {"code": frame.f_code, "line": 0, "funcs": frozenset()}
    return run, frame


def _saved_payload(saved):
    _, raw = checkpoint._validate(saved)
    return checkpoint._Unpickler(io.BytesIO(raw), {"framecells": {}, "framefuncs": {}}).load()


@pytest.mark.parametrize("installed", [False, True])
def test_checkpoint_payload_has_no_layout_replay_provider(monkeypatch, checkpoint_run, installed):
    run, frame = checkpoint_run
    for name in PROVIDERS:
        monkeypatch.setattr(layout, name, (lambda: None) if installed else None)
    saved = checkpoint.save(frame, 1, run)
    state = _saved_payload(saved)["modules"][layout.__name__]
    assert not set(PROVIDERS).intersection(state)


@pytest.mark.parametrize("checkpoint_during_replay", [False, True])
def test_checkpoint_repeated_resume_replays_recorded_trim_with_lower_meter(
        monkeypatch, tmp_path, allocator, checkpoint_run, checkpoint_during_replay):
    prepare, render = allocator
    run, frame = checkpoint_run
    prepared = prepare()
    starting = json.dumps(prepared[0]).encode()
    frame.f_locals["runtime"] = prepared[2]
    saved = checkpoint.save(frame, 1, run)
    live = render(prepared)
    wire = json.dumps(live).encode()
    record = prepared[1]._stable_wire_reserves_record
    assert record["reserves"] == [[70, 256]]
    assert not any("[Optional context]" in row.get("content", "") for row in live["messages"])

    class Interrupted(BaseException):
        pass

    def interrupt(sent, *args, **kwargs):
        assert sent == wire
        raise Interrupted

    recorded = tmp_path / "recorded"
    recorded.mkdir()
    monkeypatch.setattr(kernel_bounded_http, "request_bytes", interrupt)
    _child.install_wire_recorder(recorded, ENDPOINT)
    active = ACTIVE_REQUEST.set(prepared[1])
    try:
        with pytest.raises(Interrupted):
            kernel_bounded_http.request_bytes(wire, ENDPOINT, "")
    finally:
        ACTIVE_REQUEST.reset(active)

    # Interrupt the first resumed send too, then resume its checkpoint again.
    # Each attempt installs fresh providers before the actual disk restore.
    for attempt in (1, 2):
        player = Replayer([], strict=True, pending=pending_request(recorded / "wire"))
        resumed = tmp_path / f"resumed-{attempt}"
        resumed.mkdir()
        monkeypatch.setattr(kernel_bounded_http, "request_bytes",
                            interrupt if attempt == 1 else lambda *args, **kwargs: RESPONSE)
        _child.install_wire_recorder(resumed, ENDPOINT, player)
        providers = {name: getattr(layout, name) for name in PROVIDERS}
        checkpoint.restore(frame, saved, run)
        replay = prepare(replay=True)
        assert json.dumps(replay[0]).encode() == starting
        replay = (replay[0], replay[1], frame.f_locals["runtime"], replay[3])
        rebuilt = render(replay)
        active = ACTIVE_REQUEST.set(replay[1])
        try:
            if attempt == 1:
                with pytest.raises(Interrupted):
                    kernel_bounded_http.request_bytes(json.dumps(rebuilt).encode(), ENDPOINT, "")
            else:
                assert kernel_bounded_http.request_bytes(
                    json.dumps(rebuilt).encode(), ENDPOINT, "") == RESPONSE
        finally:
            ACTIVE_REQUEST.reset(active)
        assert json.dumps(rebuilt).encode() == wire
        assert player.diverged is None
        assert player.pending is None
        assert all(getattr(layout, name) is provider for name, provider in providers.items())
        assert replay[1]._stable_wire_reserves_record == record
        assert json.loads((resumed / "wire/0001.stable-wire.json").read_bytes()) == record
        if attempt == 1 and checkpoint_during_replay:
            # Checkpoints taken during replay must not capture provider closures
            # or their bound Replayer either.
            frame.f_locals["runtime"] = prepare(replay=True)[2]
            saved = checkpoint.save(frame, 2, run)
        recorded = resumed


def test_testmaker_worker_replays_across_checkpoint_with_reversed_recorder_order(
        monkeypatch, checkpoint_run, tmp_path):
    import subprocess
    import sys
    import uuid
    from threading import Event

    import kernel_execution_policy
    import kernel_requirement_recheck
    import kernel_testmaker
    import kernel_testmaker_worker
    from kernel_request_kind import bind_auxiliary, isolated_auxiliary_runtime

    from stateframe.replay_tape import build

    run, frame = checkpoint_run
    workspace = run / "workspace"
    workspace.mkdir()
    (workspace / "module.py").write_text("value = 1\n", encoding="utf-8")
    archive = tmp_path / "attempt"
    archive.mkdir()
    prefix = b'{"messages":[{"role":"user","content":"prefix"}]}'
    auxiliary = b'{"messages":[{"role":"user","content":"auxiliary"}]}'
    tail = b'{"messages":[{"role":"user","content":"tail"}]}'
    entered, release, resumed_waiting, resumed_release = Event(), Event(), Event(), Event()
    sends = []
    checks = []
    events = []

    def provider(wire, *_args, **_kwargs):
        sends.append(wire)
        if wire == auxiliary:
            entered.set()
            assert release.wait(5)
        return RESPONSE

    def sandboxed(command, root, **_kwargs):
        checks.append((command, root))
        return SimpleNamespace(completed=subprocess.CompletedProcess(command, 0, "passed", ""))

    def generate(snapshot, _issue, _clause, _visible, call, **_options):
        uuid.uuid4()
        assert call({}) == RESPONSE.decode()
        kernel_execution_policy.run_sandboxed(["worker"], snapshot)
        return []

    def captured_wire(_body):
        capture = SimpleNamespace()
        bind_auxiliary(capture, "testmaker")
        with isolated_auxiliary_runtime(capture):
            return kernel_bounded_http.request_bytes(auxiliary, ENDPOINT, "").decode()

    def install(player=None):
        monkeypatch.setattr(kernel_bounded_http, "request_bytes", provider)
        monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", sandboxed)
        monkeypatch.setattr(uuid, "uuid4", original_uuid4)
        _child.install_run_identity("1" * 32)
        _child.install_wire_recorder(run, ENDPOINT, player)
        _child.install_check_recorder(run, player, archive / "checks" if player else None)
        for name, participant in _child.HOST_STATE.items():
            checkpoint.register_participant(name, participant)

    def start(state, call):
        row = {"msg": "1. `module.py` publishes a value.", "python": sys.executable}
        kernel_testmaker.fire(state, row, "", workspace,
                              trigger="green", provider=lambda: call, max_tokens="1000")
        return state._testmaker_run.worker

    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on")
    monkeypatch.setattr(kernel_requirement_recheck, "_green_now", lambda _state: True)
    monkeypatch.setattr(kernel_testmaker_worker, "_generate_atoms", generate)
    original_uuid4 = uuid.uuid4
    install()
    journal = SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields)))
    state = SimpleNamespace(journal=journal)
    kernel_execution_policy.run_sandboxed(["prefix"], workspace)
    assert kernel_bounded_http.request_bytes(prefix, ENDPOINT, "") == RESPONSE
    worker = start(state, captured_wire)
    try:
        assert entered.wait(5)
        frame.f_locals.update(testmaker_run=state._testmaker_run,
                              testmaker_attempted=state._testmaker_attempted)
        saved = checkpoint.save(frame, 2, run)
        assert worker.thread.is_alive()
        assert not (saved / "run" / "testmaker-tape").exists()
        original_id = uuid.uuid4()
        assert kernel_bounded_http.request_bytes(tail, ENDPOINT, "") == RESPONSE
        assert worker.thread.is_alive()
    finally:
        release.set()
        worker.thread.join(timeout=5)
    assert not worker.thread.is_alive()
    kernel_execution_policy.run_sandboxed(["tail"], workspace)
    assert sends == [prefix, auxiliary, tail]
    assert [command for command, _ in checks] == [["prefix"], ["worker"], ["tail"]]
    assert len(list((run / "testmaker-tape" / "checks").glob("*/0001.json.z"))) == 1

    for name in ("wire", "sends.jsonl", "checks"):
        (run / name).rename(archive / name)
    tape = build(archive / "wire", archive / "sends.jsonl")
    player = Replayer(tape[1:], strict=True)
    install(player)
    checkpoint.restore(frame, saved, run)
    assert frame.f_locals["testmaker_run"] is None
    assert frame.f_locals["testmaker_attempted"] == set()
    resumed = SimpleNamespace(journal=journal, _testmaker_run=frame.f_locals["testmaker_run"],
                              _testmaker_attempted=frame.f_locals["testmaker_attempted"])

    def wait_before_recorder(body):
        resumed_waiting.set()
        assert resumed_release.wait(5)
        return captured_wire(body)

    restarted = start(resumed, wait_before_recorder)
    try:
        assert resumed_waiting.wait(5)
        assert uuid.uuid4() == original_id
        kernel_execution_policy.run_sandboxed(["tail"], workspace)
        assert kernel_bounded_http.request_bytes(tail, ENDPOINT, "") == RESPONSE
        assert player.cursor == 1 and player.diverged is None
        assert (run / "wire" / "0002.request.json").read_bytes() == tail
    finally:
        resumed_release.set()
        restarted.thread.join(timeout=5)
        kernel_testmaker.finish(resumed)

    assert not restarted.thread.is_alive()
    assert resumed._testmaker_attempted == {1}
    assert sends == [prefix, auxiliary, tail]
    assert [command for command, _ in checks[-2:]] == [["tail"], ["worker"]]
    assert sorted(path.name for path in (run / "checks").glob("*.json.z")) == ["0001.json.z", "0002.json.z"]
    assert len(list((run / "testmaker-tape" / "checks").glob("*/0001.json.z"))) == 2
    assert not any(kind == "testmaker_failed" for kind, _ in events)
