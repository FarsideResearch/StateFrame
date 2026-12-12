"""Gate-level wiring for the spec-obligation evidence ledger."""
from __future__ import annotations

import builtins
import json
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from stateframe import runner
import kernel_obligations as hot_obligations
from stateframe.engine import kernel_stateframe_resume
from stateframe.engine.probes import react_repair


@pytest.mark.parametrize("witness", [False, True])
@pytest.mark.parametrize("guidance", ["off", "on"])
def test_final_only_requirement_refusal_preserves_the_grader_boundary(monkeypatch, witness, guidance):
    from kernel_information_policy import InformationPolicy

    monkeypatch.setenv("LIVE_GRADER_FEEDBACK", "FINAL_ONLY")
    monkeypatch.setenv("STATEFRAME_OBLIGATIONS_GUIDANCE_GATE", guidance)
    policy = InformationPolicy({})
    withheld = "private diagnostic sentinel"
    message = react_repair._public_requirement_refusal(policy, withheld, witness=witness)
    assert "DONE REFUSED" in message
    assert ("obligations" in message) == (guidance == "off")
    assert ("public check results" in message) == (guidance == "on")
    assert withheld not in message
    assert policy.live_payloads == []
    with pytest.raises(ValueError, match="FINAL_ONLY"):
        policy.done_feedback(withheld)


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


class _Ledger:
    def __init__(self, *, open_items: list[dict[str, str]] | None = None) -> None:
        defaults = [{"id": "O1", "obligation": "add retry handling"}]
        self.items = list(defaults if open_items is None else open_items)
        self.marker = 0
        self.notes: list[str] = []

    def open_items(self) -> list[dict[str, str]]:
        return list(self.items)

    def progress_marker(self) -> int:
        return self.marker

    def apply(self, op: dict[str, object]) -> dict[str, object]:
        if op.get("op") == "note":
            self.notes.append(str(op.get("text", "")))
            return {"ok": True}
        return {"error": "unsupported test operation"}

    def final_report(self) -> dict[str, object]:
        unmet = [
            obligation_id
            for note in self.notes if note.startswith("UNMET:")
            for obligation_id in note.partition(":")[2].split()
        ]
        return {"UNMET": unmet, "DISPUTED": []}

    def to_state(self) -> dict[str, object]:
        return {"items": list(self.items), "marker": self.marker, "notes": list(self.notes)}


def test_completion_preview_reports_open_witnesses_only_when_the_witness_gate_is_on(monkeypatch) -> None:
    from kernel_spec_done import project_completion

    runtime = SimpleNamespace(spec_obligations=_Ledger())
    assert project_completion(runtime) is None

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    runtime._spec_witness_done_gate_on = True
    runtime._blind_witness_state = {"spec_obligations": {"obligations": [{"id": "O2"}]}}
    projected = project_completion(runtime)
    assert (projected.outcome, projected.open_ids) == ("WITNESS_VERIFICATION_REQUIRED", ("O2",))

    runtime._spec_witness_done_gate_on = False
    assert project_completion(runtime) is None


def test_gated_dispatch_wire_requires_its_unique_typed_fact() -> None:
    from kernel_wire_truth_facts import render_fact_messages
    from kernel_wire_truth_gate import evaluate_wire

    facts = {"done_dispatch_outcome": "WITNESS_VERIFICATION_REQUIRED"}
    context = {
        "require_done": True,
        "certification_complete": False,
        "has_applied_edit": True,
        "done_dispatch_outcome": facts["done_dispatch_outcome"],
        "required_facts": facts,
    }
    message = render_fact_messages(facts)[0]
    wrong = render_fact_messages({"done_dispatch_outcome": "UNCERTIFIED_SUBMIT"})[0]
    tool = {"type": "function", "function": {"name": "done"}}

    def evaluate(messages):
        return evaluate_wire(json.dumps({"tools": [tool], "messages": messages}).encode(), context)

    assert evaluate([message]).verdict == "PASS"
    assert evaluate([wrong]).failed == ("fact_missing_or_mismatched:done_dispatch_outcome",)
    assert evaluate([message, wrong]).failed == ("fact_duplicate:done_dispatch_outcome",)


def test_off_state_lookup_does_not_import_the_optional_organ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "kernel_spec_obligations":
            raise AssertionError("off path imported the optional organ")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    assert react_repair._spec_obligation_state(SimpleNamespace()) is None


def test_task_start_extracts_once_through_decide2_side_call(monkeypatch: pytest.MonkeyPatch) -> None:
    extracted = [{"id": "O1", "clause": "1", "obligation": "add retry handling",
                  "check": "green retry test"}]
    calls: list[dict[str, object]] = []

    def extract_spec_obligations(task_text: str, *, call, window, cap, journal, repo_root):
        assert task_text == "Fix retry handling."
        assert window > 0 and cap > 0
        assert journal is not None and repo_root.name == "repo"
        response = call("Return obligations", 64)
        assert json.loads(response)[0]["id"] == "O1"
        return extracted

    class ExtractedLedger(_Ledger):
        @classmethod
        def from_extracted(cls, values, *, journal=None, repo_root=None):
            ledger = cls(open_items=values)
            ledger.journal = journal
            ledger.repo_root = repo_root
            ledger.events = [{"op": "extracted", "obligations": list(values)}]
            return ledger

        def to_state(self) -> dict[str, object]:
            return {"events": list(self.events)}

    spec_module = types.ModuleType("kernel_spec_obligations")
    spec_module.STATE_KEY = "spec_obligations"
    spec_module.extract_spec_obligations = extract_spec_obligations
    ledger_module = types.ModuleType("kernel_obligation_ledger")
    ledger_module.Ledger = ExtractedLedger
    monkeypatch.setitem(sys.modules, "kernel_spec_obligations", spec_module)
    monkeypatch.setitem(sys.modules, "kernel_obligation_ledger", ledger_module)

    def provider(body, *, side_call_contract):
        calls.append(dict(body))
        assert side_call_contract.tool_name == "spec_obligations_answer"
        return {"message": {"tool_calls": [{"function": {
            "arguments": json.dumps({"obligations": extracted}),
        }}]}}

    runtime = SimpleNamespace(journal=_Journal())
    task = {"msg": "Fix retry handling."}
    repo_root = Path("repo")
    ledger = react_repair._initialize_spec_obligations(
        task, repo_root, runtime, provider,
    )
    again = react_repair._initialize_spec_obligations(
        task, repo_root, runtime, provider,
    )

    assert ledger is again
    assert len(calls) == 1
    assert runtime.spec_obligations is ledger


def test_ledger_construction_records_extraction_when_constructor_does_not() -> None:
    class BareLedger:
        def __init__(self) -> None:
            self.events: list[dict[str, object]] = []

        def apply(self, operation: dict[str, object]) -> dict[str, object]:
            self.events.append(dict(operation))
            return {"ok": True}

        def to_state(self) -> dict[str, object]:
            return {"events": list(self.events)}

    item = {"id": "O1", "clause": "1", "obligation": "add retries", "check": "green test"}

    ledger = react_repair._new_spec_ledger(BareLedger, (item,), _Journal(), Path("repo"))

    assert ledger.to_state()["events"] == [{"op": "extracted", "obligations": [item]}]


def test_graph_source_includes_model_added_obligations_and_dependencies() -> None:
    extracted = {"id": "O1", "clause": "1", "obligation": "retry safely",
                 "check": "green retry test", "depends_on": []}
    added = {"id": "O2", "clause": "", "obligation": "preserve backoff",
             "check": "green backoff test", "depends_on": []}
    ledger = SimpleNamespace(
        to_state=lambda: {"events": [
            {"op": "extracted", "obligations": [extracted]},
            {"op": "add", "obligation": added},
            {"op": "depend", "id": "O1", "on": "O2"},
        ]},
        open_items=lambda: [added],
    )

    items = react_repair._spec_obligations_from_ledger(ledger, (extracted,))
    by_id = {item["id"]: item for item in items}

    assert set(by_id) == {"O1", "O2"}
    assert by_id["O1"]["depends_on"] == ["O2"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("off", "off"), ("0", "off"), ("false", "off"),
     ("on", "on"), ("1", "on"), ("true", "on")],
)
def test_runner_switch_catalog_normalizes_boolean_aliases(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: str,
) -> None:
    name = "STATEFRAME_SPEC_WITNESSES"
    monkeypatch.setattr(runner, "OPT_IN_SWITCHES", {name: ("off", "on")})
    monkeypatch.setattr(runner, "engine_switches", lambda *_args: frozenset({name}))
    monkeypatch.setenv(name, raw)

    assert runner.resolve_opt_in_switches() == {name: expected}


def test_resume_carries_ledger_state(monkeypatch: pytest.MonkeyPatch) -> None:
    spec_module = types.ModuleType("kernel_spec_obligations")
    spec_module.STATE_KEY = "spec_obligations"
    ledger_module = types.ModuleType("kernel_obligation_ledger")

    class RestorableLedger(_Ledger):
        @classmethod
        def from_state(cls, state: dict[str, object]) -> "RestorableLedger":
            ledger = cls(open_items=list(state["items"]))
            ledger.marker = int(state["marker"])
            ledger.notes = list(state["notes"])
            return ledger

    ledger_module.Ledger = RestorableLedger
    monkeypatch.setitem(sys.modules, "kernel_spec_obligations", spec_module)
    monkeypatch.setitem(sys.modules, "kernel_obligation_ledger", ledger_module)

    off_manifest = kernel_stateframe_resume.capture_owner_restore(SimpleNamespace())
    assert tuple(off_manifest["owners"]) == kernel_stateframe_resume.BASE_OWNER_NAMES
    assert "spec_obligations" not in off_manifest["owners"]

    original = RestorableLedger()
    original.marker = 9
    runtime = SimpleNamespace(spec_obligations=original)
    manifest = kernel_stateframe_resume.capture_owner_restore(runtime)
    restored = SimpleNamespace()
    kernel_stateframe_resume.restore_owner_state(
        restored, kernel_stateframe_resume.validate_owner_restore(manifest),
    )

    assert restored.spec_obligations.to_state() == original.to_state()


def test_oracle_gate_fails_open_without_leaking_error_detail(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    def broken_compile(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("fixture detail must not be copied into logs")

    monkeypatch.setattr(hot_obligations, "compile_obligation_graph", broken_compile)
    monkeypatch.setenv("REACT_STEP_CONTRACT", "0")
    monkeypatch.setenv("REACT_NATIVE_TOOL_BATCHES", "0")
    caplog.set_level(logging.ERROR)

    allowed, _ = react_repair.inworld_obligation_gate(
        {}, ("tests/test_retry.py::test_retry",), (),
    )

    assert allowed is True
    assert "fixture detail" not in caplog.text

    monkeypatch.setenv("REACT_STEP_CONTRACT", "1")
    allowed, reason = react_repair.inworld_obligation_gate(
        {}, ("tests/test_retry.py::test_retry",), (),
    )
    assert allowed is False
    assert "obligation computation failed" in reason
