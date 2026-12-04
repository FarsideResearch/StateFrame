"""Regression tests for round-one witness checkpoint and retry failures."""
from __future__ import annotations

import hashlib
import importlib
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from _stateframe_home import isolated_stateframe_home
from test_spec_obligations_wfx_e2e import _run_live


@pytest.mark.host_sandbox
def test_live_witness_adapters_round_trip_through_checkpoint_codec(
    tmp_path: Path, monkeypatch,
) -> None:
    checkpoint = importlib.import_module("kernel_checkpoint")
    serialization_errors: list[BaseException] = []
    attempts = 0

    def serialize_live_frame(frame, _step: int, _poc: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts != 1:
            return
        try:
            _payload, context = checkpoint.collect(frame)
            live_runtime = frame.f_locals["_spec_runtime"]
            live_witness_journal = frame.f_locals["_witness_journal"]
            serialized = checkpoint.dumps(
                (live_runtime, live_runtime.journal, live_witness_journal), context,
            )
            frame_cells, frame_functions = checkpoint._frame_maps(frame)
            restore_context = {
                "framecells": frame_cells,
                "framefuncs": frame_functions,
            }
            restored_adapters = checkpoint._Unpickler(
                io.BytesIO(serialized), restore_context,
            ).load()
            assert isinstance(restored_adapters, tuple) and len(restored_adapters) == 3
            assert type(restored_adapters[0]) is type(live_runtime)
            assert type(restored_adapters[1]) is type(live_runtime.journal)
            assert type(restored_adapters[2]) is type(live_witness_journal)
            runtime_type = type(live_runtime)
            journal_type = type(live_runtime.journal)
            probe_runtime = runtime_type(SimpleNamespace(journal=SimpleNamespace()))
            probe_journal = journal_type(SimpleNamespace())
            checkpoint.dumps(
                (live_runtime, live_witness_journal, runtime_type, journal_type,
                 probe_runtime, probe_journal), context,
            )
        except Exception as error:  # checkpoint codec failures must not be swallowed
            serialization_errors.append(error)

    monkeypatch.setattr(checkpoint, "save_point", serialize_live_frame)
    run = _run_live(
        tmp_path,
        monkeypatch,
        task_id="wfx-checkpoint-serializable",
        obligation_ids=("O1", "O2"),
    )

    assert run.result, "the live witness run must complete after the checkpoint probe"
    assert attempts, "live work never reached its checkpoint boundary"
    assert not serialization_errors, (
        "witness-on adapters must serialize with the production checkpoint codec; "
        f"got {type(serialization_errors[0]).__name__}: {serialization_errors[0]}"
        if serialization_errors else ""
    )


def test_capacity_dropped_witness_is_retried_on_next_completion(
    tmp_path: Path, monkeypatch,
) -> None:
    witness = importlib.import_module("kernel_blind_witness")
    root = tmp_path / "repo"
    witness_dir = root / "tests" / "_witness"
    witness_dir.mkdir(parents=True)
    source = "def test_O1_behavior():\n    assert True\n"
    relative = "tests/_witness/test_W_O1.py"
    (root / relative).write_text(source, encoding="utf-8")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    state: dict[str, object] = {
        "spec_obligations": {
            "obligations": [{"id": "O1", "clause": "1", "obligation": "Pass."}],
        },
        "blind_witnesses": {
            "O1": {"path": relative, "sha256": digest, "status": "authored"},
        },
    }
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")

    real_copytree = witness.shutil.copytree
    copy_attempts = 0
    pytest_starts: list[list[str]] = []

    def fail_first_copy(source_path, destination, *args, **kwargs):
        nonlocal copy_attempts
        if Path(destination).name == "workspace-0000":
            copy_attempts += 1
        if Path(destination).name == "workspace-0000" and copy_attempts == 1:
            raise OSError(28, "no space left on device")
        return real_copytree(source_path, destination, *args, **kwargs)

    real_runner = witness._run_witness_sandboxed

    def record_pytest_start(command, sandbox_root, *args, **kwargs):
        pytest_starts.append(list(command))
        return real_runner(command, sandbox_root, *args, **kwargs)

    monkeypatch.setattr(witness.shutil, "copytree", fail_first_copy)
    monkeypatch.setattr(witness, "_run_witness_sandboxed", record_pytest_start)
    first = witness.triage_witnesses(
        root, witness.witness_paths(state), journal=state, timeout_seconds=10,
    )
    assert first["dropped_invalid"] == ["O1"]
    assert witness.witness_gate(state, first["receipts"])[0] is False

    second = witness.triage_witnesses(
        root, witness.witness_paths(state), journal=state, timeout_seconds=10,
    )

    assert copy_attempts == 2, "the next completion must retry the transient ENOSPC copy"
    assert len(pytest_starts) == 1, "retry must start witness pytest after the copy succeeds"
    assert second["receipts"][relative]["status"] == "passed", (
        "retry must copy the workspace and start witness pytest"
    )
    assert witness.witness_gate(state, second["receipts"]) == (True, (), "")
    assert state["blind_witnesses"]["O1"]["status"] == "authored"
    assert any(
        event.get("event") == "blind_witness_capacity_retry" and event.get("id") == "O1"
        for event in state.get("blind_witness_events", [])
        if isinstance(event, dict)
    ), "capacity retry must be journaled"
