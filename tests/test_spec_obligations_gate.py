"""Gate-level wiring for the optional spec-obligation ledger."""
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
@pytest.mark.parametrize("spec_mode", ["off", "on"])
def test_final_only_requirement_refusal_preserves_the_grader_boundary(monkeypatch, witness, spec_mode):
    from kernel_information_policy import InformationPolicy

    monkeypatch.setenv("LIVE_GRADER_FEEDBACK", "FINAL_ONLY")
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", spec_mode)
    policy = InformationPolicy({})
    withheld = "private diagnostic sentinel"
    message = react_repair._public_requirement_refusal(policy, withheld, witness=witness)
    assert "DONE REFUSED" in message
    assert ("obligations" in message) == (spec_mode == "on")
    assert ("public check results" in message) == (spec_mode == "off")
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


def _install_ledger_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType("kernel_obligation_ledger")
    module.Ledger = _Ledger
    module.OBLIGATIONS_TOOL = {
        "type": "function",
        "function": {"name": "obligations", "parameters": {"type": "object"}},
    }
    monkeypatch.setitem(sys.modules, "kernel_obligation_ledger", module)
    return module


def test_spec_gate_refuses_done_under_final_only_when_enabled() -> None:
    ledger = _Ledger()
    journal = _Journal()

    assert react_repair._should_run_spec_obligation_gate("FINAL_ONLY", enabled=True)
    allowed, reason = react_repair.inworld_obligation_gate(
        {}, (), (), spec_enabled=True, spec_ledger=ledger, journal=journal,
    )

    assert allowed is False
    assert "O1" in reason
    assert journal.events[-1][0] == "spec_obligation_gate_refused"


def test_spec_gate_accepts_after_three_no_progress_refusals_and_reports_unmet() -> None:
    ledger = _Ledger()
    gate_state: dict[str, object] = {}
    journal = _Journal()

    decisions = [
        react_repair._spec_obligation_done_gate(
            ledger, gate_state=gate_state, journal=journal, red_test_tail="pytest exit 1: test_retry",
        )[0]
        for _ in range(4)
    ]

    assert decisions == [False, False, False, True]
    assert ledger.final_report()["UNMET"] == ["O1"]
    assert any(kind == "spec_obligations_final_report" for kind, _ in journal.events)


def test_spec_gate_keeps_refusing_when_progress_changes_the_marker() -> None:
    ledger = _Ledger()
    gate_state: dict[str, object] = {}
    journal = _Journal()

    assert not react_repair._spec_obligation_done_gate(
        ledger, gate_state=gate_state, journal=journal,
    )[0]
    ledger.marker += 1  # a newly green test resets the consecutive no-progress count
    decisions = [
        react_repair._spec_obligation_done_gate(
            ledger, gate_state=gate_state, journal=journal,
        )[0]
        for _ in range(3)
    ]

    assert decisions == [False, False, False]


def test_no_progress_refusal_count_survives_a_restored_gate_state() -> None:
    ledger = _Ledger()
    journal = _Journal()

    for _ in range(3):
        allowed, _ = react_repair._spec_obligation_done_gate(
            ledger, gate_state={}, journal=journal,
        )
        assert allowed is False

    allowed, _ = react_repair._spec_obligation_done_gate(
        ledger, gate_state={}, journal=journal,
    )

    assert allowed is True
    assert ledger.final_report()["UNMET"] == ["O1"]


def test_completion_preview_uses_the_real_resumed_refusal_cap(tmp_path, monkeypatch) -> None:
    from kernel_spec_done import project_completion

    ledger = _Ledger()
    journal = _Journal()
    gate_state: dict[str, object] = {}
    for refusal in range(1, 4):
        assert not react_repair._spec_obligation_done_gate(
            ledger, gate_state=gate_state, journal=journal,
        )[0]
        assert gate_state["refusals"] == refusal
    path = tmp_path / "journal.jsonl"
    path.write_text("".join(
        json.dumps({"kind": kind, **row}) + "\n" for kind, row in journal.events
    ))
    runtime = SimpleNamespace(
        spec_obligations=ledger, journal=SimpleNamespace(path=path),
        _spec_obligation_done_gate_on=True, _spec_obligation_gate_state={},
    )

    projected = project_completion(runtime)
    assert (projected.outcome, projected.open_ids) == ("WAIVED_OPEN_REQUIREMENTS", ("O1",))
    assert runtime._spec_obligation_gate_state == {} and ledger.notes == []

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    runtime._spec_witness_done_gate_on = True
    runtime._blind_witness_state = {"spec_obligations": {"obligations": [{"id": "O2"}]}}
    projected = project_completion(runtime)
    assert (projected.outcome, projected.open_ids) == ("WITNESS_VERIFICATION_REQUIRED", ("O1", "O2"))

    runtime._spec_witness_done_gate_on = False
    ledger.marker += 1
    assert project_completion(runtime).outcome == "REFUSED_OPEN_REQUIREMENTS"
    ledger.items.clear()
    assert project_completion(runtime) is None

    ledger.items.append({"id": "O1"})
    runtime._spec_obligation_done_gate_on = False
    assert project_completion(runtime) is None


def test_public_pass_keeps_its_clause_scope_when_specification_refuses_done(monkeypatch) -> None:
    import kernel_completion_policy as policy

    ledger = _Ledger()
    runtime = SimpleNamespace(spec_obligations=ledger, _spec_obligation_done_gate_on=True)
    decision = policy.StopDecision(
        "snapshot", policy.SATISFIED,
        (policy.ClauseAssessment("tests.public", policy.SATISFIED, ("real check",)),),
        "pass", True, False, True,
    )
    monkeypatch.setattr(policy, "evaluate", lambda _runtime: decision)

    rendered = policy.render(runtime)
    assert "assessment=UNKNOWN (certified=false)" in rendered
    assert "done now: refused while specification requirements remain open" in rendered
    assert "- tests.public: SATISFIED; provenance=real check" in rendered
    ledger.items.clear()
    rendered = policy.render(runtime)
    assert "assessment=SATISFIED (certified=true)" in rendered
    assert "done now: submits" in rendered


def test_gated_dispatch_wire_requires_its_unique_typed_fact() -> None:
    from kernel_wire_truth_facts import render_fact_messages
    from kernel_wire_truth_gate import evaluate_wire

    facts = {"done_dispatch_outcome": "REFUSED_OPEN_REQUIREMENTS"}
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


def test_accepted_done_records_disputed_items_in_final_report() -> None:
    class DisputedLedger(_Ledger):
        def final_report(self) -> dict[str, object]:
            return {"UNMET": [], "DISPUTED": [{"id": "O2", "reason": "untestable here"}]}

    ledger = DisputedLedger(open_items=[])
    journal = _Journal()

    allowed, reason = react_repair._spec_obligation_done_gate(
        ledger, gate_state={}, journal=journal,
    )

    assert allowed is True and reason == ""
    assert journal.events[-1][0] == "spec_obligations_final_report"
    assert journal.events[-1][1]["report"]["DISPUTED"][0]["id"] == "O2"


def test_open_frame_byte_cap_keeps_an_omission_count() -> None:
    items = [{"id": f"O{index}", "obligation": "x" * 700}
             for index in range(1, 8)]

    rendered = react_repair._render_spec_open_fallback(items, ())

    assert len(rendered.encode("utf-8")) <= 1600
    assert "+" in rendered and "more open" in rendered


def test_open_obligation_state_is_replaced_each_turn_without_rewriting_prompt() -> None:
    messages = [
        {"role": "system", "content": "Stable system instructions."},
        {"role": "user", "content": "Fix retries."},
    ]

    runtime = SimpleNamespace()
    react_repair._install_spec_frame((messages,), "READY: O1 retry handling", runtime=runtime)
    react_repair._install_spec_frame((messages,), "READY: O2 backoff handling", runtime=runtime)

    system_messages = [message for message in messages if message["role"] == "system"]
    assert system_messages[0]["content"] == "Stable system instructions."
    assert len(system_messages) == 2
    assert "O1" not in system_messages[1]["content"]
    assert "O2" in system_messages[1]["content"]

    react_repair._install_spec_frame((messages,), "", runtime=runtime)
    assert [message for message in messages if message["role"] == "system"] == [
        {"role": "system", "content": "Stable system instructions."},
    ]


def test_finish_length_reminder_appears_in_state_and_clears_after_tool_call(tmp_path) -> None:
    from stateframe.engine.kernel_obligation_ledger import Ledger

    ledger = Ledger()
    assert ledger.apply({"op": "extracted", "obligations": [{
        "id": "O1", "clause": "1", "obligation": "Implement the requested behavior.",
        "check": "run the focused test", "kind": "behavior",
    }]})["ok"]
    runtime = SimpleNamespace(spec_obligations=ledger)
    bolt = SimpleNamespace(_receipts=[], f2p_ids=(), unit_plan=None)
    task = {"msg": "1. Implement the requested behavior."}
    messages = [{"role": "system", "content": "Stable system instructions."}]

    react_repair._record_spec_response_nudge(
        runtime, enabled=True, ended_with_length=True, has_tool_call=False)
    react_repair._refresh_spec_obligations(task, tmp_path, bolt, runtime,
                                           frame_messages=(messages,))
    assert any("last reply hit the output limit with no tool call; make the first edit now"
               in str(message.get("content")) for message in messages)

    react_repair._record_spec_response_nudge(
        runtime, enabled=True, ended_with_length=False, has_tool_call=True)
    react_repair._refresh_spec_obligations(task, tmp_path, bolt, runtime,
                                           frame_messages=(messages,))
    assert not any("last reply hit the output limit" in str(message.get("content"))
                   for message in messages)


def test_clause_review_witness_reopens_and_discharges_every_satisfied_spec_item() -> None:
    from stateframe.engine.kernel_obligation_ledger import Ledger

    ledger = Ledger()
    assert ledger.apply({"op": "extracted", "obligations": [
        {"id": "O1", "clause": "1", "obligation": "Update the value.",
         "check": "assert value", "kind": "behavior"},
        {"id": "O2", "clause": "1", "obligation": "Keep the import stable.",
         "check": "import the value", "kind": "compat"},
    ]})["ok"]
    for ident in ("O1", "O2"):
        assert ledger.apply({"op": "discharge", "id": ident,
                             "test": "tests/test_O1_value.py::test_value", "green": True})["ok"]
    assert ledger.closed("O1") and ledger.closed("O2")

    react_repair._feed_clause_review_spec(ledger, {"status": "CASES_EXECUTED", "receipts": [{
        "clause_id": "1", "case_id": "regression", "result": "FAIL",
    }]})
    assert {str(row["id"]) for row in ledger.open_items()} == {"O1", "O2"}
    assert all("clause review witness regression failed" in str(row["regressions"])
               for row in ledger.open_items())

    react_repair._feed_clause_review_spec(ledger, {"status": "CASES_EXECUTED", "receipts": [{
        "clause_id": "1", "case_id": "fixed", "result": "PASS",
    }]})
    assert ledger.closed("O1") and ledger.closed("O2")


def test_requirement_recheck_is_superseded_only_after_model_extraction() -> None:
    from stateframe.engine.kernel_spec_obligations import SpecObligationState, spec_record

    record = spec_record("1. Preserve behavior.")
    state = SpecObligationState(record["text"], record["sha256"], (), True)
    runtime = SimpleNamespace(_spec_obligation_extraction_state={"spec_obligations": state.to_state()})
    assert react_repair._spec_model_extraction_succeeded(runtime)

    fallback_state = SpecObligationState(record["text"], record["sha256"], (), False)
    runtime._spec_obligation_extraction_state = {
        "spec_obligations": fallback_state.to_state(),
    }
    assert not react_repair._spec_model_extraction_succeeded(runtime)


def test_off_preserves_request_bytes_and_journal_and_hides_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_ledger_module(monkeypatch)
    tools = [{"type": "function", "function": {"name": "done", "parameters": {}}}]
    messages = [{"role": "user", "content": "Fix retry handling."}]
    journal = _Journal()
    before = json.dumps({"messages": messages, "tools": tools}, separators=(",", ":"))

    selected = react_repair._spec_obligation_tool_surface(tools, enabled=False)
    after = json.dumps({"messages": messages, "tools": selected}, separators=(",", ":"))
    allowed, _ = react_repair.inworld_obligation_gate(
        {}, (), (), spec_enabled=False, spec_ledger=_Ledger(), journal=journal,
    )

    assert selected == tools
    assert after == before
    assert not any(
        tool.get("function", {}).get("name") == "obligations" for tool in selected
    )
    assert allowed is True
    assert journal.events == []


def test_off_state_lookup_does_not_import_the_optional_organ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STATEFRAME_SPEC_OBLIGATIONS", raising=False)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "kernel_spec_obligations":
            raise AssertionError("off path imported the optional organ")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    assert react_repair._spec_obligation_state(SimpleNamespace()) is None


def test_native_obligation_queries_preserve_the_public_page_and_ledger() -> None:
    from stateframe.engine.kernel_obligation_ledger import Ledger

    ledger = Ledger()
    before = ledger.to_state()
    expected = {"ok": True, "items": [], "next_cursor": None}
    assert react_repair._spec_obligation_action(ledger, {}) == (expected, "OK")
    assert react_repair._spec_obligation_action(ledger, {"op": "list"}) == (expected, "OK")
    for arguments in ({"op": "list", "cursor": "bad"}, {"op": "source", "id": "O9"}):
        reply, receipt = react_repair._spec_obligation_action(ledger, arguments)
        assert reply["ok"] is False and reply["error"]
        assert receipt == "SELECTOR_ERROR"
    assert ledger.to_state() == before
    reply, receipt = react_repair._spec_obligation_action(None, {})
    assert reply["ok"] is False and "unavailable" in reply["error"]
    assert receipt == "UNAVAILABLE"
    for arguments in ({}, {"op": "note", "text": "Remember the decision."}):
        reply, receipt = react_repair._spec_obligation_action(object(), arguments)
        assert reply["ok"] is False and "unavailable" in reply["error"]
        assert receipt == "UNAVAILABLE"


@pytest.mark.parametrize("arguments", [
    {"op": "unknown"},
    {"op": []},
    {"id": "O1"},
    {"op": "discharge", "id": "O1", "test": "test_example", "green": True},
])
def test_native_obligation_contract_refusal_never_mutates(arguments: dict[str, object]) -> None:
    from stateframe.engine.kernel_obligation_ledger import Ledger

    ledger = Ledger()
    assert ledger.apply({"op": "add", "obligation": "Preserve existing behavior."})["ok"]
    before = ledger.to_state()
    reply, receipt = react_repair._spec_obligation_action(ledger, arguments)
    assert reply["ok"] is False and reply["error"]
    assert receipt == "REJECTED_CONTRACT"
    assert ledger.to_state() == before


def test_native_obligation_write_requires_a_journaled_event() -> None:
    from stateframe.engine.kernel_obligation_ledger import Ledger, LedgerJournalError

    class FailedJournal:
        def emit(self, kind: str, **fields: object) -> None:
            raise OSError("could not append event")

    with pytest.raises(LedgerJournalError, match="could not append obligation event"):
        react_repair._spec_obligation_action(
            Ledger(journal=FailedJournal()), {"op": "note", "text": "Preserve the public API."},
        )


def test_obligations_tool_is_registered_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _install_ledger_module(monkeypatch)
    base = [{"type": "function", "function": {"name": "done", "parameters": {}}}]

    enabled_tools = react_repair._spec_obligation_tool_surface(base, enabled=True)
    disabled_tools = react_repair._spec_obligation_tool_surface(base, enabled=False)

    assert [tool["function"]["name"] for tool in enabled_tools] == ["done", "obligations"]
    assert disabled_tools == base
    assert module.OBLIGATIONS_TOOL["function"]["name"] == "obligations"


def test_greenlock_keeps_enabled_ledger_tool_in_its_dispatch_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stateframe.engine import kernel_greenlock_menu_authority as authority
    from stateframe.engine.kernel_continuation_evidence import has_execution_receipt_contract
    from stateframe.engine.kernel_continuation_runtime import CONTROL_TOOLS

    _install_ledger_module(monkeypatch)
    runtime = SimpleNamespace(stateframe_spec_obligations_mode="on")
    selected = authority._with_spec_obligations_tool(runtime, [
        {"type": "function", "function": {"name": "done", "parameters": {}}},
    ])

    decision = authority.decide(SimpleNamespace(runtime=runtime), "obligations")

    assert [tool["function"]["name"] for tool in selected] == ["done", "obligations"]
    assert decision.allowed is True
    assert decision.rule == "spec_obligation_ledger"
    assert has_execution_receipt_contract("obligations")
    assert "obligations" in CONTROL_TOOLS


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
        task, repo_root, runtime, provider, enabled=True,
    )
    again = react_repair._initialize_spec_obligations(
        task, repo_root, runtime, provider, enabled=True,
    )

    assert ledger is again
    assert len(calls) == 1
    assert runtime.spec_obligations is ledger
    assert runtime.stateframe_spec_obligations_mode == "on"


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


def test_graph_state_reads_tuple_metadata_from_obligation_dataclass() -> None:
    graph = SimpleNamespace(obligations=(SimpleNamespace(
        kind="spec", key="spec:O12", state="SATISFIED",
        metadata=(("id", "O12"), ("test", "test_O12_backoff")),
    ),))

    assert react_repair._graph_spec_states(graph) == {
        "O12": ("SATISFIED", "test_O12_backoff"),
    }


def test_new_green_citing_test_advances_the_ledger_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    spec_module = types.ModuleType("kernel_spec_obligations")
    spec_module.STATE_KEY = "spec_obligations"
    monkeypatch.setitem(sys.modules, "kernel_spec_obligations", spec_module)

    class ProgressLedger(_Ledger):
        def __init__(self) -> None:
            super().__init__()
            self.events: list[dict[str, object]] = []

        def apply(self, op: dict[str, object]) -> dict[str, object]:
            self.events.append(dict(op))
            if op.get("op") == "discharge":
                self.marker += 1
                self.items.clear()
            return {"ok": True}

        def to_state(self) -> dict[str, object]:
            return {"events": list(self.events)}

        def links_for_open(self) -> tuple[str, ...]:
            return ("src/retry.py",)

        def cycles(self) -> tuple[str, ...]:
            return ()

    current_test = {"name": "test_O1_retry"}
    compiled_specs: list[tuple[dict[str, object], ...]] = []

    def compile_graph(_task, *, oracle_ids, unit_plan=None, spec=()):
        compiled_specs.append(tuple(spec))
        return SimpleNamespace(obligations=())

    def discharge_spec(_graph, *, test_files, receipts, check_outputs=None):
        assert isinstance(test_files, dict)
        return SimpleNamespace(obligations=(SimpleNamespace(
            kind="spec", key="spec:O1", state="SATISFIED",
            metadata={"id": "O1", "test": current_test["name"]},
        ),))

    monkeypatch.setattr(hot_obligations, "compile_obligation_graph", compile_graph)
    monkeypatch.setattr(hot_obligations, "update_obligation_graph", lambda graph, _receipts: graph)
    monkeypatch.setattr(hot_obligations, "discharge_spec", discharge_spec, raising=False)
    extracted = ({"id": "O1", "clause": "1", "obligation": "add retry handling",
                  "check": "green retry test"},)
    ledger = ProgressLedger()
    runtime = SimpleNamespace(spec_obligations=ledger,
                              _spec_obligations_extracted=extracted)
    bolt = SimpleNamespace(f2p_ids=(), unit_plan=None,
                           _receipts=[{"kind": "test", "result_class": "PASSED",
                                       "material": "test_O1_retry"}])

    react_repair._refresh_spec_obligations({}, tmp_path, bolt, runtime)
    react_repair._refresh_spec_obligations({}, tmp_path, bolt, runtime)
    current_test["name"] = "test_O1_retry_after_edit"
    react_repair._refresh_spec_obligations({}, tmp_path, bolt, runtime)

    discharges = [event for event in ledger.events if event.get("op") == "discharge"]
    assert len(discharges) == 2
    assert discharges[-1]["test"] == "test_O1_retry_after_edit"
    assert ledger.progress_marker() == 2
    assert runtime.linked_keep_first == ("src/retry.py",)
    assert all(spec == extracted for spec in compiled_specs)


def test_same_test_green_again_after_regression_is_new_ledger_progress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    spec_module = types.ModuleType("kernel_spec_obligations")
    spec_module.STATE_KEY = "spec_obligations"
    monkeypatch.setitem(sys.modules, "kernel_spec_obligations", spec_module)

    class RegressionLedger(_Ledger):
        def __init__(self) -> None:
            super().__init__()
            self.events: list[dict[str, object]] = []

        def apply(self, op: dict[str, object]) -> dict[str, object]:
            self.events.append(dict(op))
            if op.get("op") == "discharge":
                self.marker += 1
            return {"ok": True}

        def to_state(self) -> dict[str, object]:
            return {"events": list(self.events)}

        def links_for_open(self) -> tuple[str, ...]:
            return ()

        def cycles(self) -> tuple[str, ...]:
            return ()

    current_state = {"value": "SATISFIED"}
    test_name = "test_O1_retry"

    def compile_graph(_task, *, oracle_ids, unit_plan=None, spec=()):
        return SimpleNamespace(obligations=())

    def discharge_spec(_graph, *, test_files, receipts, check_outputs=None):
        return SimpleNamespace(obligations=(SimpleNamespace(
            kind="spec", key="spec:O1", state=current_state["value"],
            metadata={"id": "O1", "test": test_name},
        ),))

    monkeypatch.setattr(hot_obligations, "compile_obligation_graph", compile_graph)
    monkeypatch.setattr(hot_obligations, "update_obligation_graph", lambda graph, _receipts: graph)
    monkeypatch.setattr(hot_obligations, "discharge_spec", discharge_spec, raising=False)
    extracted = ({"id": "O1", "clause": "1", "obligation": "add retry handling",
                  "check": "green retry test"},)
    ledger = RegressionLedger()
    runtime = SimpleNamespace(spec_obligations=ledger,
                              _spec_obligations_extracted=extracted)
    bolt = SimpleNamespace(f2p_ids=(), unit_plan=None,
                           _receipts=[{"kind": "test", "result_class": "PASSED",
                                       "material": test_name}])

    react_repair._refresh_spec_obligations({}, tmp_path, bolt, runtime)
    current_state["value"] = "MISSING"
    bolt._receipts.append({"kind": "edit", "intent": "adjust retry delay"})
    bolt._receipts.append({"kind": "test", "result_class": "FAILED", "material": test_name})
    react_repair._refresh_spec_obligations({}, tmp_path, bolt, runtime)
    current_state["value"] = "SATISFIED"
    bolt._receipts.append({"kind": "test", "result_class": "PASSED", "material": test_name})
    react_repair._refresh_spec_obligations({}, tmp_path, bolt, runtime)

    operations = [event["op"] for event in ledger.events]
    assert operations == ["discharge", "regress", "discharge"]
    assert ledger.marker == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("off", "off"), ("0", "off"), ("false", "off"),
     ("on", "on"), ("1", "on"), ("true", "on")],
)
def test_runner_switch_catalog_normalizes_boolean_aliases(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: str,
) -> None:
    name = "STATEFRAME_SPEC_OBLIGATIONS"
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


def test_fail_open_obligation_error_is_logged_and_journaled(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    journal = _Journal()

    def broken_compile(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("fixture detail must not be copied into logs")

    monkeypatch.setattr(hot_obligations, "compile_obligation_graph", broken_compile)
    monkeypatch.setenv("REACT_STEP_CONTRACT", "0")
    monkeypatch.setenv("REACT_NATIVE_TOOL_BATCHES", "0")
    caplog.set_level(logging.ERROR)

    allowed, _ = react_repair.inworld_obligation_gate(
        {}, ("tests/test_retry.py::test_retry",), (), spec_enabled=True,
        spec_ledger=_Ledger(open_items=[]), journal=journal,
    )

    assert allowed is True
    assert "obligation computation failed" in caplog.text.lower()
    assert "fixture detail" not in caplog.text
    assert any(kind == "obligation_gate_fail_open" for kind, _ in journal.events)
