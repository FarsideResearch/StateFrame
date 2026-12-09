"""Regression coverage for the obligation-ledger w1 core fixes."""
from __future__ import annotations

import copy
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import kernel_obligation_ledger as obligation_ledger
import pytest
from _sandbox_capability import require_host_user_namespace
from stateframe.engine.kernel_obligation_ledger import Ledger


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


@pytest.mark.host_sandbox
def test_auto_and_explicit_links_check_gitignore_and_journal_live_events(tmp_path) -> None:
    require_host_user_namespace(tmp_path)
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    (source_dir / "visible.py").write_text("value = 1\n", encoding="utf-8")
    (source_dir / "ignored.py").write_text("value = 2\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("src/ignored.py\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    journal = _Journal()
    ledger = Ledger(repo_root=tmp_path, journal=journal)

    added = ledger.apply({
        "op": "add",
        "obligation": "Update src/visible.py and src/ignored.py.",
    })
    assert added["ok"] is True
    assert added["links"] == ["src/visible.py"]
    assert any("src/ignored.py" in str(note) and "ignored by Git" in str(note)
               for note in added["notes"])

    explicit = ledger.apply({
        "op": "link", "id": added["id"], "path": "src/ignored.py",
    })
    assert explicit["ok"] is True
    assert explicit["linked"] is False

    emitted = [fields["event"] for kind, fields in journal.events
               if kind == "spec_obligation_ledger_event"]
    assert any(event["op"] == "link" and event["path"] == "src/visible.py"
               for event in emitted)
    ignored_notes = [event for event in emitted if event["op"] == "note"
                     and "src/ignored.py" in str(event.get("text"))]
    assert len(ignored_notes) == 2


def _legacy_oracle_reproduction(module: ModuleType) -> dict[str, object]:
    test_file = "tests/test_legacy_oracle.py"
    graph = module.compile_obligation_graph(
        {"task_id": "legacy-oracle", "oracle_ids": (test_file,)},
        oracle_ids=(test_file,),
    )
    partial_pass = {
        "kind": "test", "selector": f"{test_file}::test_one", "result": "PARTIAL_PASS",
        "turn": 1, "fingerprint": "partial-pass",
    }
    after_partial_pass = module.update_obligation_graph(graph, [partial_pass])
    receipt_tape = [
        partial_pass,
        {"kind": "edit", "result": "OK", "turn": 2, "fingerprint": "edit-after-pass"},
        {"kind": "test", "selector": f"{test_file}::test_one", "result": "FAIL",
         "turn": 3, "fingerprint": "red-after-edit"},
    ]
    updated = module.update_obligation_graph(graph, receipt_tape)
    return {
        "state_after_partial_pass": after_partial_pass.get(f"oracle:{test_file}").state.value,
        "state_after_red": updated.get(f"oracle:{test_file}").state.value,
        "events": [event["event"] for event in updated.events],
    }


def _public_legacy_oracle_reproduction(checkout: Path) -> dict[str, object]:
    engine = checkout / "src/stateframe/engine"
    script = (
        "from __future__ import annotations\n"
        "import json\nfrom pathlib import Path\nimport sys\n"
        "import kernel_obligations\n"
        "assert Path(kernel_obligations.__file__).resolve() == Path(sys.argv[1]).resolve()\n"
        + inspect.getsource(_legacy_oracle_reproduction)
        + "print(json.dumps(_legacy_oracle_reproduction(kernel_obligations)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(engine / "kernel_obligations.py")],
        cwd=checkout, env={"PATH": os.defpath, "PYTHONPATH": os.pathsep.join(
            (str(checkout / "src"), str(engine)))},
        text=True, capture_output=True, timeout=60, check=True,
    )
    return json.loads(result.stdout)


def test_switch_off_legacy_oracle_replay_matches_public_release(tmp_path_factory) -> None:
    from test_spec_obligations_e2e import SPEC_BASE_RELEASE
    from tools.pinned_tree import pinned_tree

    base = _public_legacy_oracle_reproduction(pinned_tree(SPEC_BASE_RELEASE, tmp_path_factory))

    import kernel_obligations as current_obligations

    head = _legacy_oracle_reproduction(current_obligations)

    assert base["state_after_partial_pass"] == "UNKNOWN"
    assert base["state_after_red"] == "MISSING"
    assert "OBLIGATION_REGRESSION_DETECTED" not in base["events"]
    assert head == base


def test_source_label_matches_quote_offset_on_apply_and_restore() -> None:
    spec_text = "1. Keep value stable.\n2. Keep value stable.\n"
    quote = "Keep value stable."
    first_start = spec_text.index(quote)
    second_start = spec_text.rindex(quote)
    journal = _Journal()
    bad_apply = Ledger(spec_text=spec_text, journal=journal).apply({
        "op": "extracted",
        "obligations": [{
            "id": "O1", "clause": "2", "obligation": "Keep value stable.",
            "source": {
                "quote": quote, "clause": "1", "start": first_start,
                "end": first_start + len(quote),
            },
        }],
    })
    assert bad_apply["ok"] is False
    assert "clause" in str(bad_apply["error"]).lower()
    assert journal.events == []

    valid = Ledger(spec_text=spec_text, journal=journal)
    added = valid.apply({
        "op": "extracted",
        "obligations": [{
            "id": "O1", "clause": "2", "obligation": "Keep value stable.",
            "source": {
                "quote": quote, "clause": "2", "start": second_start,
                "end": second_start + len(quote),
            },
        }],
    })
    assert added["ok"] is True
    assert journal.events[-1][0] == "spec_obligation_ledger_event"

    restored = Ledger.from_state(valid.to_state(), spec_text=spec_text)
    assert restored.to_state() == valid.to_state()
    assert restored.apply({"op": "source", "id": "O1"})["clause"] == (
        "2. Keep value stable."
    )

    forged = copy.deepcopy(valid.to_state())
    events = forged["events"]
    assert isinstance(events, list)
    event = events[0]
    assert isinstance(event, dict)
    rows = event["obligations"]
    assert isinstance(rows, list) and isinstance(rows[0], dict)
    rows[0]["clause"] = "1"
    event["sha256"] = obligation_ledger._event_hash(event)
    with pytest.raises(ValueError, match="clause"):
        Ledger.from_state(forged, spec_text=spec_text)

