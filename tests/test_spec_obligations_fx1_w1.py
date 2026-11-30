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

import kernel_destructive_edit_guard
import kernel_obligation_ledger as obligation_ledger
import kernel_obligations as obligation_graph
import pytest
from _sandbox_capability import require_host_user_namespace
from enginecheck import Need, Scenario, run
from stateframe.engine.kernel_obligation_ledger import Ledger


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


def _step(tool: str, **arguments: object) -> dict[str, object]:
    return {"tool": tool, "required": True, "arguments": arguments}


def _journal_ledger_events(trace) -> list[dict[str, object]]:
    return [dict(event) for row in trace.events
            if row.get("kind") == "spec_obligation_ledger_event"
            and isinstance((event := row.get("event")), dict)]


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


def test_switch_off_legacy_oracle_replay_matches_public_release(tmp_path_factory, monkeypatch) -> None:
    from test_spec_obligations_e2e import SPEC_BASE_RELEASE
    from tools.pinned_tree import pinned_tree

    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
    base = _public_legacy_oracle_reproduction(pinned_tree(SPEC_BASE_RELEASE, tmp_path_factory))

    import kernel_obligations as current_obligations

    head = _legacy_oracle_reproduction(current_obligations)

    assert base["state_after_partial_pass"] == "UNKNOWN"
    assert base["state_after_red"] == "MISSING"
    assert "OBLIGATION_REGRESSION_DETECTED" not in base["events"]
    assert head == base


def test_vacuity_is_scoped_to_the_citing_test_function() -> None:
    path = "tests/test_O1_vacuity.py"
    source = (
        "import sample_product\n\n"
        "def test_O1_placeholder():\n"
        "    pass\n\n"
        "def test_sibling_product_behavior():\n"
        "    assert sample_product.value() == 1\n"
    )
    graph = obligation_graph.compile_obligation_graph(
        {"task_id": "function-scoped-vacuity"},
        spec=({"id": "O1", "clause": "1", "obligation": "Keep the value stable."},),
    )

    updated = obligation_graph.discharge_spec(
        graph,
        test_files={path: source},
        receipts=[{
            "kind": "test", "selector": f"{path}::test_O1_placeholder",
            "result": "PARTIAL_PASS", "turn": 1,
        }],
    )

    assert updated.get("O1").state is obligation_graph.ObligationState.UNKNOWN
    assert "asserts nothing about product behavior" in updated.get("O1").reason
    assert any(event.get("event") == "OBLIGATION_GRAPH_SPEC_UPDATED"
               for event in updated.events)


@pytest.mark.host_sandbox
def test_live_engine_does_not_discharge_placeholder_from_sibling_test(tmp_path) -> None:
    clause = "1. Preserve the public value from pkg/value.py."
    status = "2. Keep the exported status equal to ready."
    test_path = "tests/test_contract.py"
    scenario = Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": b"STATUS = 'pending'\n\ndef value():\n    return 1\n",
            test_path: (
                b"from pkg.value import STATUS, value\n\n"
                b"def test_O1_placeholder():\n    pass\n\n"
                b"def test_sibling_assertion():\n    assert value() == 1\n"
                b"def test_O2_status():\n    assert STATUS == 'ready'\n"
            ),
        },
        task=f"{clause}\n{status}",
        steps=[
            _step("spec_obligations_answer", obligations=[{
                "id": "O1", "clause": "1",
                "obligation": "Preserve the public value from pkg/value.py.",
                "check": f"run {test_path}", "depends_on": [], "files": ["pkg/value.py"],
                "source": {"quote": clause, "clause": "1"},
                "why": "Callers rely on the public value.", "kind": "behavior",
            }, {
                "id": "O2", "clause": "2", "obligation": "Keep the exported status equal to ready.",
                "check": f"run {test_path}::test_O2_status", "depends_on": [], "files": ["pkg/value.py"],
                "source": {"quote": status, "clause": "2"},
                "why": "Callers rely on the independent public status.", "kind": "behavior",
            }]),
            _step("str_replace", path="pkg/value.py", old_str="STATUS = 'pending'", new_str="STATUS = 'ready'"),
            _step("run_tests", target=test_path),
            *[_step("done", summary="Updated the public status and ran the contract tests.") for _ in range(4)],
        ],
        switches={
            "STATEFRAME_SPEC_OBLIGATIONS": "on",
            "STATEFRAME_SPEC_WITNESSES": "off",
            "LIVE_GRADER_FEEDBACK": "FINAL_ONLY",
        },
        max_turns=12,
        needs=[Need("engine completes the scripted test run", lambda trace: trace.exit_code == 0)],
    )

    trace = run(scenario, tmp_path)

    events = _journal_ledger_events(trace)
    assert not any(event.get("op") == "discharge" and event.get("id") == "O1"
                   for event in events)
    assert any(event.get("op") == "discharge" and event.get("id") == "O2"
               for event in events)
    assert "VACUOUS O1:" in "\n".join(
        str(message.get("content") or "")
        for request in trace.request_json
        for message in request.get("messages", ())
        if isinstance(message, dict)
    )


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


def test_test_shrink_citations_include_open_and_satisfied_obligations(tmp_path) -> None:
    test_path = tmp_path / "tests" / "test_contract.py"
    test_path.parent.mkdir()
    source = "def test_O1_and_O2_contract():\n    assert True\n"
    test_path.write_text(source, encoding="utf-8")
    ledger = obligation_ledger.Ledger(repo_root=tmp_path)
    added = ledger.apply({
        "op": "extracted",
        "obligations": [
            {"id": "O1", "clause": "1", "obligation": "Keep value stable."},
            {"id": "O2", "clause": "1", "obligation": "Keep output stable."},
        ],
    })
    assert added["ok"] is True
    discharged = ledger.apply({
        "op": "discharge", "id": "O2", "test": "tests/test_contract.py::test_O2_contract",
        "green": True,
    })
    assert discharged["ok"] is True

    assert obligation_ledger._test_shrink_ids(ledger, test_path, source, tmp_path) == (
        "O1", "O2",
    )


def test_test_shrink_guard_refuses_root_level_pytest_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
    test_path = tmp_path / "test_pricing.py"
    old_source = "# retained test context\n" * 1392 + (
        "def test_O1_pricing():\n    assert pricing() == 7\n"
    )
    new_source = "# reduced test file\n" * 38
    test_path.write_text(old_source, encoding="utf-8")
    spec_text = "1. Keep pricing stable."
    ledger = Ledger(repo_root=tmp_path, spec_text=spec_text)
    assert ledger.apply({"op": "extracted", "obligations": [{
        "id": "O1", "clause": "1", "obligation": "Keep pricing stable.",
        "check": "Run test_O1_pricing.", "depends_on": [], "files": [],
        "source": {"quote": spec_text, "clause": "1", "start": 0,
                   "end": len(spec_text)},
    }]})["ok"] is True

    previous_guard = kernel_destructive_edit_guard.guard_write
    previous_ledger = obligation_ledger._TEST_SHRINK_LEDGER
    try:
        ledger.bind_spec_text(spec_text)
        refusal = kernel_destructive_edit_guard.guard_write(
            test_path, new_source, root=tmp_path)
    finally:
        kernel_destructive_edit_guard.guard_write = previous_guard
        obligation_ledger._TEST_SHRINK_LEDGER = previous_ledger

    assert refusal is not None and "OBLIGATION_TEST_SHRINK_REFUSED test_pricing.py" in refusal
    assert "O1" in refusal
    assert test_path.read_text(encoding="utf-8") == old_source
    assert len(new_source.splitlines()) == 38


@pytest.mark.host_sandbox
def test_live_engine_refuses_1394_to_38_test_file_shrink(tmp_path) -> None:
    clause = "1. Keep the exported value stable."
    status = "2. Preserve the public package status as ready."
    test_path = "tests/test_contract.py"
    old_source = "".join(["# retained test context\n"] * 1392 + [
        "def test_O1_contract():\n", "    assert True\n",
    ])
    new_source = "# reduced test file\n" * 38
    assert len(old_source.splitlines()) == 1394
    assert len(new_source.splitlines()) == 38
    scenario = Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/value.py": b"STATUS = 'pending'\n\ndef value():\n    return 1\n",
            test_path: old_source.encode("utf-8"),
            "tests/test_status.py": (b"from pkg.value import STATUS\n"
                                     b"def test_O2_status():\n    assert STATUS == 'ready'\n"),
        },
        task=f"{clause}\n{status}",
        steps=[
            _step("spec_obligations_answer", obligations=[{
                "id": "O1", "clause": "1",
                "obligation": "Keep the exported value stable.",
                "check": f"run {test_path}", "depends_on": [], "files": ["pkg/value.py"],
                "source": {"quote": clause, "clause": "1"},
                "why": "Callers depend on the exported value.", "kind": "behavior",
            }, {
                "id": "O2", "clause": "2", "obligation": "Preserve the public package status as ready.",
                "check": "run tests/test_status.py", "depends_on": [], "files": ["pkg/value.py"],
                "source": {"quote": status, "clause": "2"},
                "why": "Callers rely on the independent public status.", "kind": "behavior",
            }]),
            _step("str_replace", path=test_path, old_str=old_source, new_str=new_source),
            _step("str_replace", path="pkg/value.py", old_str="STATUS = 'pending'", new_str="STATUS = 'ready'"),
            _step("run_tests", target="tests"),
            *[_step("done", summary="Updated the public status and retained the existing test file.")
              for _ in range(4)],
        ],
        switches={
            "STATEFRAME_SPEC_OBLIGATIONS": "on",
            "STATEFRAME_SPEC_WITNESSES": "off",
            "LIVE_GRADER_FEEDBACK": "FINAL_ONLY",
        },
        cli_args=("--apply-changes",),
        max_turns=12,
        needs=[Need("engine completes the scripted shrink attempt", lambda trace: trace.exit_code == 0)],
    )

    trace = run(scenario, tmp_path)

    assert (trace.repo / test_path).read_text(encoding="utf-8") == old_source
    assert (trace.repo / "pkg/value.py").read_bytes() == b"STATUS = 'ready'\n\ndef value():\n    return 1\n"
    shrink_events = [event for event in trace.events
                     if event.get("kind") == "obligation_test_shrink"]
    assert len(shrink_events) == 1
    assert shrink_events[0].get("obligation_ids") == ["O1"]
    assert "O1" in shrink_events[0].get("refusal", "")
    assert shrink_events[0].get("before_lines") == 1394
    assert shrink_events[0].get("after_lines") == 38
