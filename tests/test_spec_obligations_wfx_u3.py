"""Regression coverage for witness workspace exhaustion during live triage."""

from __future__ import annotations

import errno
from pathlib import Path
from types import SimpleNamespace

from _stateframe_home import isolated_stateframe_home

from stateframe.engine import kernel_blind_witness as witness


def _isolate_worker_home(tmp_path: Path, monkeypatch) -> None:
    # Exercise the original file-level triage and its capacity receipt format.
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    home = tmp_path / "home"
    home.mkdir()
    stateframe_home = Path(isolated_stateframe_home()) / tmp_path.name
    stateframe_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", str(stateframe_home))


def test_live_enospc_drop_cannot_greenlight_witness_gate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _isolate_worker_home(tmp_path, monkeypatch)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root = tmp_path / "repo"
    root.mkdir()
    obligation = {
        "id": "O1",
        "clause": "1",
        "obligation": "The public function doubles its input.",
        "check": "Call the public function and verify its result.",
        "source": {"clause": "1.2", "quote": "The public function doubles its input."},
    }
    state: dict[str, object] = {"spec_obligations": {"obligations": [obligation]}}
    (root / "api.py").write_text(
        "def double(value):\n    return value * 2\n", encoding="utf-8"
    )
    source = (
        "from api import double\n\n"
        "def test_O1_doubles_input():\n"
        "    assert double(2) == 4\n"
    )
    authored = witness.author_witnesses(
        [obligation],
        spec_text="The public function doubles its input.",
        repo_root=root,
        call=lambda _prompt, _max_tokens: f"```python\n{source}```",
        window=4096,
        cap=1024,
        journal=state,
    )
    assert authored == {"O1": "tests/_witness/test_W_O1.py"}, state

    partial_workspace = tmp_path / "partial-workspace"

    def exhaust_workspace(_source, destination, **_kwargs):
        nonlocal partial_workspace
        partial_workspace = Path(destination)
        partial_workspace.mkdir()
        (partial_workspace / "partial-copy").write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(witness.shutil, "copytree", exhaust_workspace)

    result = witness.triage_witnesses(
        root,
        witness.witness_paths(state),
        journal=state,
    )

    assert result["receipts"] == {}
    assert not partial_workspace.exists(), (
        "partial ENOSPC workspace copy was not removed"
    )
    allowed, open_ids, _tail = witness.witness_gate(state, result["receipts"])
    assert not allowed, "ENOSPC before pytest must leave the authored obligation open"
    assert open_ids == ("O1",)
    copy_drops = [
        event
        for event in state["blind_witness_events"]
        if event["event"] == "blind_witness_workspace_copy_dropped"
    ]
    assert len(copy_drops) == 1
    assert copy_drops[0]["id"] == "O1"
    assert copy_drops[0]["reason"] == "ENOSPC"
    assert copy_drops[0]["detail"] == "workspace_copy_failed:ENOSPC"
    assert (
        state["final_report"]["witnesses"]["O1"]["status"]
        == "witness dropped (capacity)"
    )
    replayed_journal = {
        "spec_obligations": {"obligations": [obligation]},
        "blind_witness_events": state["blind_witness_events"],
    }
    assert witness.witness_gate(replayed_journal, {}) == (False, ("O1",), "")


def test_live_triage_checks_free_space_before_copying(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _isolate_worker_home(tmp_path, monkeypatch)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root = tmp_path / "repo"
    root.mkdir()
    obligation = {
        "id": "O1",
        "clause": "1",
        "obligation": "The public function doubles its input.",
        "check": "Call the public function and verify its result.",
        "source": {"clause": "1.2", "quote": "The public function doubles its input."},
    }
    state: dict[str, object] = {"spec_obligations": {"obligations": [obligation]}}
    (root / "api.py").write_text(
        "def double(value):\n    return value * 2\n", encoding="utf-8"
    )
    source = "from api import double\n\ndef test_double():\n    assert double(2) == 4\n"
    authored = witness.author_witnesses(
        [obligation],
        spec_text="The public function doubles its input.",
        repo_root=root,
        call=lambda _prompt, _max_tokens: f"```python\n{source}```",
        window=4096,
        cap=1024,
        journal=state,
    )
    assert authored == {"O1": "tests/_witness/test_W_O1.py"}

    monkeypatch.setattr(
        witness.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=0, used=0, free=0),
    )
    copy_calls: list[Path] = []
    monkeypatch.setattr(
        witness.shutil,
        "copytree",
        lambda source, destination, **_kwargs: copy_calls.append(Path(destination)),
    )

    result = witness.triage_witnesses(root, witness.witness_paths(state), journal=state)

    assert result["receipts"] == {}
    assert copy_calls == [], "workspace was copied despite insufficient free space"
    assert witness.witness_gate(state, result["receipts"]) == (False, ("O1",), "")
    event = next(
        event
        for event in state["blind_witness_events"]
        if event["event"] == "blind_witness_workspace_copy_dropped"
    )
    assert event["reason"] == "insufficient_space"
    assert event["required_bytes"] > event["available_bytes"]


def test_live_triage_removes_workspace_copy_before_next_witness(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _isolate_worker_home(tmp_path, monkeypatch)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setattr(witness, "WITNESS_PROCESS_TIMEOUT_SECONDS", 10)
    root = tmp_path / "repo"
    root.mkdir()
    obligations = [
        {
            "id": obligation_id,
            "clause": "1",
            "obligation": "The public function doubles its input.",
            "check": "Call the public function and verify its result.",
            "source": {
                "clause": "1.2",
                "quote": "The public function doubles its input.",
            },
        }
        for obligation_id in ("O1", "O2")
    ]
    state: dict[str, object] = {"spec_obligations": {"obligations": obligations}}
    (root / "api.py").write_text(
        "def double(value):\n    return value * 2\n", encoding="utf-8"
    )
    source = (
        "from api import double\n\n"
        "def test_O1_positive():\n    assert double(2) == 4\n\n"
        "def test_O2_negative():\n    assert double(-3) == -6\n"
    )
    authored = witness.author_witnesses(
        obligations,
        spec_text="The public function doubles its input.",
        repo_root=root,
        call=lambda _prompt, _max_tokens: f"```python\n{source}```",
        window=4096,
        cap=1024,
        journal=state,
    )
    assert set(authored) == {"O1", "O2"}

    original_copytree = witness.shutil.copytree
    copied_workspaces: list[Path] = []

    def track_copy(source_root, destination, *args, **kwargs):
        is_workspace_copy = Path(source_root).resolve() == root.resolve() and Path(
            destination
        ).name.startswith("workspace-")
        if is_workspace_copy:
            still_present = [path for path in copied_workspaces if path.exists()]
            assert not still_present, (
                "previous witness workspace remains during the next copy"
            )
        copied = original_copytree(source_root, destination, *args, **kwargs)
        if is_workspace_copy:
            copied_workspaces.append(Path(destination))
        return copied

    monkeypatch.setattr(witness.shutil, "copytree", track_copy)

    result = witness.triage_witnesses(root, witness.witness_paths(state), journal=state)

    assert set(result["receipts"]) == set(authored.values())
    assert all(receipt["status"] == "passed" for receipt in result["receipts"].values())
    assert len(copied_workspaces) == 2
    assert all(not path.exists() for path in copied_workspaces)
    assert witness.witness_gate(state, result["receipts"]) == (True, (), "")
