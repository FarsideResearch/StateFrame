"""End-to-end coverage for live DECIDE2 witness authoring, triage, and gating."""
from __future__ import annotations

import copy
import errno
import importlib
import json
import sys
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home

from stateframe.engine.kernel_issue_order import issue_order
from stateframe.engine.probes import react_repair
from stateframe.scripted_endpoint import Script, make_handler
from stateframe.task_row import build_row
from stateframe.workcopy import create

_PUBLIC_TASK = (
    "Keep answer() callable without arguments.\n\n"
    "1. Return 42 from answer().\n"
    "2. Return an integer from answer()."
)
_PUBLIC_CHECK = "tests/test_answer.py"
_REQUIREMENTS = {
    "O1": ("1", "Return 42 from answer().", "Call answer() and verify its value is 42."),
    "O2": ("2", "Return an integer from answer().", "Verify answer() returns an integer."),
    "O3": ("intro", "Keep answer() callable without arguments.", "Invoke answer() without arguments."),
}


@dataclass
class _LiveRun:
    result: dict[str, object]
    events: list[dict[str, object]]
    triages: list[dict[str, object]]
    gates: list[tuple[bool, tuple[str, ...], str, dict[str, object]]]
    script: Script


def _obligation(obligation_id: str) -> dict[str, object]:
    clause, requirement, check = _REQUIREMENTS[obligation_id]
    return {
        "id": obligation_id,
        "clause": clause,
        "obligation": requirement,
        "check": check,
        "depends_on": [],
        "files": ["app/answer.py"],
        "source": {"clause": clause, "quote": requirement},
    }


def _witness_sources(obligation_ids: tuple[str, ...]) -> dict[str, str]:
    setup_failure = (
        "import pytest\n\n"
        "from app.answer import answer\n\n"
        "@pytest.fixture\n"
        "def broken_setup():\n"
        "    missing_witness_fixture_setup()\n\n"
        "def test_O1_setup_failure(broken_setup):\n"
        "    assert answer() == 42\n"
    )
    integer_check = (
        "from app.answer import answer\n\n"
        "def test_O2_answer_is_an_integer():\n"
        "    assert isinstance(answer(), int)\n"
    )
    call_check = (
        "from app.answer import answer\n\n"
        "def test_O3_answer_without_arguments():\n"
        "    assert answer() == 42\n"
    )
    sources = {"O1": setup_failure, "O2": integer_check, "O3": call_check}
    return {obligation_id: sources[obligation_id] for obligation_id in obligation_ids}


def _script_for(
    obligation_ids: tuple[str, ...], *,
    enum_failure: str | None = None,
) -> Script:
    obligations = [_obligation(obligation_id) for obligation_id in obligation_ids]
    steps: list[dict[str, object]] = [
        {"tool": "spec_obligations_answer", "arguments": {"obligations": obligations}},
    ]
    sources = _witness_sources(obligation_ids)
    if enum_failure == "authored":
        sources["O1"] = _ENUM_TEST
    elif enum_failure == "protected":
        sources["O1"] = _ENUM_TEST.replace("Phase.open", "'open'")
    if enum_failure is not None:
        obligations[0] = {
            **obligations[0],
            "obligation": _ENUM_REQUIREMENT,
            "check": "Check the public Phase enum and its open value.",
            "source": {"clause": "1", "quote": _ENUM_REQUIREMENT},
        }
    # Witnesses are authored in issue order (the intro clause before clause 1).
    authoring = [item["id"] for item in issue_order(obligations)]
    for index, source in enumerate(sources[obligation_id] for obligation_id in authoring):
        steps.append({
            "tool": "decide2_answer",
            "arguments": {"source": source},
        })
        # One authoring group is due before each new solver turn.
        if enum_failure is not None and index == len(sources) - 1:
            target = "tests/_witness/test_W_O1.py" if enum_failure == "authored" else "tests/test_phase.py"
            steps.append({"tool": "run_tests", "arguments": {"target": target}})
        else:
            steps.append({"tool": "read", "arguments": {"path": "app/answer.py"}})
    if enum_failure is not None:
        steps.append({"tool": "run_tests", "arguments": {"target": _PUBLIC_CHECK}})
    else:
        steps.extend(
            {"tool": "done", "arguments": {"summary": "The public answer returns 42."}}
            for _ in range(4)
        )
    return Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})


def _serve_script(
    script: Script, *, forced_extraction: bool = False,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    base_handler = make_handler(script)

    class Handler(base_handler):
        def _send(self, status: int, payload: object) -> None:
            if not forced_extraction and status == 200 and isinstance(payload, dict):
                choices = payload.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else None
                message = choice.get("message") if isinstance(choice, dict) else None
                calls = message.get("tool_calls") if isinstance(message, dict) else None
                call = calls[0] if isinstance(calls, list) and calls else None
                function = call.get("function") if isinstance(call, dict) else None
                if (
                    isinstance(function, dict)
                    and function.get("name") == "spec_obligations_answer"
                ):
                    arguments = json.loads(function["arguments"])
                    extracted = (
                        arguments.get("obligations") if isinstance(arguments, dict) else None
                    )
                    if isinstance(extracted, list):
                        message["content"] = json.dumps(extracted, ensure_ascii=False)
                        message.pop("tool_calls", None)
                        choice["finish_reason"] = "stop"
            super()._send(status, payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_script_server(server: ThreadingHTTPServer, server_thread: threading.Thread) -> None:
    shutdown_thread = threading.Thread(target=server.shutdown, daemon=True)
    shutdown_thread.start()
    shutdown_thread.join(timeout=5)
    server.server_close()
    server_thread.join(timeout=5)
    assert not shutdown_thread.is_alive(), "scripted endpoint shutdown did not finish"
    assert not server_thread.is_alive(), "scripted endpoint serve loop did not stop"


_ENUM_REQUIREMENT = "Expose Phase.OPEN with value open."
_ENUM_TEST = (
    "from app.answer import Phase\n\n"
    "def test_phase():\n"
    "    assert Phase.OPEN == Phase.open\n"
)


def _build_live_row(
    tmp_path: Path, task_id: str, *, enum_failure: str | None = None,
) -> dict[str, object]:
    repo = tmp_path / f"{task_id}-repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "answer.py").write_text(
        ("from enum import Enum\n\nclass Phase(str, Enum):\n    OPEN = 'open'\n\n"
         if enum_failure else "") + "def answer() -> int:\n    return 42\n", encoding="utf-8",
    )
    (repo / _PUBLIC_CHECK).write_text(
        "from app.answer import answer\n\n"
        "def test_public_answer():\n"
        "    value = answer()\n"
        "    assert isinstance(value, int)\n"
        "    assert value == 42\n",
        encoding="utf-8",
    )
    if enum_failure == "protected":
        (repo / "tests/test_phase.py").write_text(_ENUM_TEST, encoding="utf-8")
    work_copy = create(repo, tmp_path / f"{task_id}-copy")
    return build_row(
        work_copy,
        task=(_PUBLIC_TASK.replace(_REQUIREMENTS["O1"][1], _ENUM_REQUIREMENT)
              if enum_failure is not None else _PUBLIC_TASK),
        checks=[_PUBLIC_CHECK, "tests/test_phase.py"] if enum_failure == "protected" else [_PUBLIC_CHECK],
        target="app/answer.py",
        task_id=task_id,
    )


def _run_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    task_id: str,
    obligation_ids: tuple[str, ...],
    capacity_drop_index: int | None = None,
    enum_failure: str | None = None,
    claim_grounding: str | None = None,
) -> _LiveRun:
    blind_witness = importlib.import_module("kernel_blind_witness")
    run_dir = tmp_path / f"{task_id}-run"
    journal_parent = run_dir / "worker" / "measurement-runs"
    journal_parent.mkdir(parents=True)
    worker_tmp = tmp_path / f"{task_id}-worker-tmp"
    worker_tmp.mkdir()
    home = tmp_path / f"{task_id}-home"
    home.mkdir()
    stateframe_home = Path(isolated_stateframe_home()) / task_id
    stateframe_home.mkdir(parents=True, exist_ok=True)
    row = _build_live_row(tmp_path, task_id, enum_failure=enum_failure)
    script = _script_for(obligation_ids, enum_failure=enum_failure)
    server, server_thread = _serve_script(script, forced_extraction=enum_failure is not None)
    triages: list[dict[str, object]] = []
    gates: list[tuple[bool, tuple[str, ...], str, dict[str, object]]] = []

    with monkeypatch.context() as patch:
        patch.setenv("HOME", str(home))
        patch.setenv("STATEFRAME_HOME", str(stateframe_home))
        patch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
        patch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
        # Keep the script's interleaved author and solver turns.
        patch.setenv("STATEFRAME_SPEC_WITNESS_PARALLEL", "1")
        # This scenario inspects file-level receipts and legacy setup triage.
        patch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
        if claim_grounding is not None:
            patch.setenv("STATEFRAME_CLAIM_GROUNDING", claim_grounding)
        patch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)
        patch.setenv("STATEFRAME_IDEALPATH", "off")
        patch.setenv("STATEFRAME_TURN_MINIMAL_LAUNCH", "off")
        patch.setenv("KERNEL_INTERVENTIONS", "1")
        patch.setenv("FAIR_BRIEF", "0")
        patch.setattr(react_repair, "API",
                      f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
        patch.setattr(react_repair, "MODEL", "scripted")
        patch.setattr(react_repair, "KEY", "")
        patch.setattr(react_repair, "MAX_STEPS", 4 if enum_failure else 8)
        patch.setattr(react_repair, "POC", run_dir / "worker")
        patch.setattr(tempfile, "tempdir", str(worker_tmp))

        original_triage = blind_witness.triage_witnesses

        def capture_triage(*args: object, **kwargs: object) -> dict[str, object]:
            result = original_triage(*args, **kwargs)
            triages.append(copy.deepcopy(result))
            return result

        patch.setattr(blind_witness, "triage_witnesses", capture_triage)

        original_gate = blind_witness.witness_gate

        def capture_gate(state: object, receipts: object) -> tuple[bool, tuple[str, ...], str]:
            result = original_gate(state, receipts)
            recorded_receipts = (
                copy.deepcopy(dict(receipts)) if isinstance(receipts, Mapping) else {}
            )
            gates.append((*result, recorded_receipts))
            return result

        patch.setattr(blind_witness, "witness_gate", capture_gate)

        if capacity_drop_index is not None:
            original_copytree = blind_witness.shutil.copytree
            failed_destination = f"workspace-{capacity_drop_index:04d}"

            def fail_one_workspace_copy(source, destination, *args, **kwargs):
                if Path(destination).name == failed_destination:
                    raise OSError(errno.ENOSPC, "no space left on device")
                return original_copytree(source, destination, *args, **kwargs)

            patch.setattr(blind_witness.shutil, "copytree", fail_one_workspace_copy)

        pilot = importlib.import_module("kernel_pilot")
        measurement_module = importlib.import_module("kernel_measurement")
        identity = importlib.import_module("kernel_verdict_identity")
        context_vars = (
            pilot.ACTIVE_PARENT,
            pilot.ACTIVE_RUNTIME,
            measurement_module.ACTIVE_REQUEST,
            identity._ACTIVE_PROVIDER,
        )
        context_tokens = [(context_var, context_var.set(None)) for context_var in context_vars]
        try:
            result = react_repair.work(row)
        finally:
            for context_var, token in context_tokens:
                context_var.reset(token)
            _stop_script_server(server, server_thread)

    try:
        script.assert_consumed()
    except AssertionError as error:
        offered = [sorted(_tool_names(body)) for body in script.requests]
        raise AssertionError(f"{error}; recorded request tool menus={offered}") from error
    assert isinstance(result, dict), "live worker did not return its run result"
    events = measurement_events(run_dir)
    assert any(
        event.get("kind") == "spec_obligations_extract"
        and event.get("outcome") == "model"
        for event in events
    ), "live caller must use model-backed obligation extraction"
    assert any(
        event.get("kind") == "test_subprocess_completed"
        and event.get("selectors") == [_PUBLIC_CHECK]
        and event.get("exit_code") == 0
        for event in events
    ), "live caller must execute the original public pytest check"
    return _LiveRun(
        result=result,
        events=events,
        triages=triages,
        gates=gates,
        script=script,
    )


def _tool_names(body: Mapping[str, object]) -> set[str]:
    raw_tools = body.get("tools")
    if not isinstance(raw_tools, list):
        return set()
    names: set[str] = set()
    for raw_tool in raw_tools:
        if not isinstance(raw_tool, Mapping):
            continue
        function = raw_tool.get("function")
        if isinstance(function, Mapping) and isinstance(function.get("name"), str):
            names.add(str(function["name"]))
    return names


@pytest.mark.host_sandbox
def test_live_work_authors_reports_drops_and_requires_real_witness_receipts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocked = _run_live(
        tmp_path,
        monkeypatch,
        task_id="wfx-live-blocked",
        obligation_ids=("O1", "O2", "O3"),
        capacity_drop_index=2,  # O2 is the third witness in issue order (intro O3 first)
    )

    extraction_requests = [
        body for body in blocked.script.requests
        if "spec_obligations_answer" in _tool_names(body)
    ]
    author_requests = [
        body for body in blocked.script.requests
        if body.get("tool_choice") == {
            "type": "function", "function": {"name": "decide2_answer"},
        }
    ]
    extraction_events = [
        event for event in blocked.events if event.get("kind") == "spec_obligations_extract"
    ]
    assert len(extraction_requests) == 1
    assert any(event.get("outcome") == "model" for event in extraction_events), (
        "live caller must use model-backed obligation extraction"
    )
    assert len(author_requests) == 3, "every witness must be authored through DECIDE2"
    waves = [event for event in blocked.events if event.get("kind") == "blind_witness_authoring_wave"]
    assert [(event["attempted_count"], event["pending_count"]) for event in waves] == [
        (1, 2), (1, 1), (1, 0),
    ]
    assert len([
        event for event in blocked.events if event.get("kind") == "blind_witness_authored"
    ]) == 3
    assert blocked.triages, "the live done path must triage all authored witnesses"
    first_triage = blocked.triages[0]
    assert first_triage["dropped_invalid"] == ["O1", "O2"]
    assert first_triage["receipts"]["tests/_witness/test_W_O3.py"]["status"] == "passed"
    assert blocked.gates, "the live done path must evaluate the witness gate"
    for allowed, open_ids, _tail, receipts in blocked.gates:
        assert not allowed, "a capacity drop cannot be greenlit by another witness receipt"
        assert open_ids == ("O2",)
        assert set(receipts) == {"tests/_witness/test_W_O3.py"}
        assert receipts["tests/_witness/test_W_O3.py"]["status"] == "passed"

    setup_drop = next(
        event for event in blocked.events
        if event.get("kind") == "blind_witness_dropped" and event.get("id") == "O1"
    )
    assert setup_drop["reason"] == "setup"
    capacity_drop = next(
        event for event in blocked.events
        if event.get("kind") == "blind_witness_workspace_copy_dropped"
        and event.get("id") == "O2"
    )
    assert capacity_drop["reason"] == "ENOSPC"
    assert capacity_drop["detail"] == "workspace_copy_failed:ENOSPC"

    merge_index = next(
        index for index, event in enumerate(blocked.events)
        if event.get("kind") == "spec_obligation_witness_triage_merged"
    )
    report_index = next(
        index for index, event in enumerate(blocked.events)
        if event.get("kind") == "spec_obligations_final_report"
    )
    assert merge_index < report_index, "triage must be merged before the final obligation report"
    report = blocked.events[report_index]["report"]
    assert isinstance(report, Mapping)
    witnesses = report["witnesses"]
    assert isinstance(witnesses, Mapping)
    assert witnesses["O1"]["status"] == "witness dropped (setup)"
    assert witnesses["O2"]["status"] == "witness dropped (capacity)"
    assert witnesses["O3"]["status"] == "passed"

    green = _run_live(
        tmp_path,
        monkeypatch,
        task_id="wfx-live-green",
        obligation_ids=("O1", "O2"),
    )
    assert green.triages
    assert green.triages[0]["dropped_invalid"] == ["O1"]
    assert green.triages[0]["receipts"]["tests/_witness/test_W_O2.py"]["status"] == "passed"
    green_extraction_requests = [
        body for body in green.script.requests
        if "spec_obligations_answer" in _tool_names(body)
    ]
    assert len(green_extraction_requests) == 1
    assert green_extraction_requests[0] == extraction_requests[0], (
        "identical live tasks must send the same extraction request before witness gating"
    )
    assert green.gates, "the passing live done path must evaluate the witness gate"
    for allowed, open_ids, _tail, receipts in green.gates:
        assert allowed and open_ids == ()
        assert set(receipts) == {"tests/_witness/test_W_O2.py"}
        assert receipts["tests/_witness/test_W_O2.py"]["status"] == "passed"


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("enum_failure", "claim_grounding"), [
    ("authored", "on"), ("protected", "on"), ("authored", "off"),
])
def test_native_enum_witness_failure_keeps_red_and_reports_existing_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    enum_failure: str, claim_grounding: str,
) -> None:
    live = _run_live(
        tmp_path, monkeypatch, task_id=f"enum-{enum_failure}-{claim_grounding}",
        obligation_ids=("O1", "O2", "O3"), enum_failure=enum_failure, claim_grounding=claim_grounding,
    )
    feedback = next(
        json.dumps(body["messages"], ensure_ascii=False)
        for body in live.script.requests
        if "has no attribute" in json.dumps(body.get("messages", []))
    )
    assert "outcome=BEHAVIOR_FAIL" in feedback
    assert "Phase.open" in feedback
    fact = "app/answer.py:4 declares Phase.OPEN with value 'open'."
    assert (fact in feedback) is (enum_failure == "authored" and claim_grounding == "on")


@pytest.mark.parametrize("variation", [
    "match", "unowned", "stale_digest", "ambiguous_value", "requested_member",
    "colliding_module", "other_failures", "product_frame", "import_rebound",
])
def test_enum_declaration_requires_exact_authored_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variation: str,
) -> None:
    import hashlib

    from stateframe.engine.kernel_blind_witness import (
        WITNESS_STATE_KEY,
        authored_enum_failure_fact,
    )

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    relative = "tests/_witness/test_W_O3.py"
    witness = tmp_path / relative
    witness.parent.mkdir(parents=True)
    witness.write_text(_ENUM_TEST)
    source = tmp_path / "app/answer.py"
    source.parent.mkdir()
    code = "from enum import Enum\n\nclass Phase(str, Enum):\n    OPEN = 'open'\n"
    output = (
        "E       AttributeError: type object 'Phase' has no attribute 'open'\n\n"
        f"{relative}:4: AttributeError\n\n"
        f"FAILED {relative}::test_phase - AttributeError\n"
    )
    registry = {
        "O3": {"status": "authored", "path": relative,
               "sha256": hashlib.sha256(witness.read_bytes()).hexdigest()},
    }
    if variation == "unowned":
        registry.clear()
    elif variation == "stale_digest":
        witness.write_text(_ENUM_TEST + "\n")
    elif variation == "ambiguous_value":
        code += "    ALSO_OPEN = 'open'\n"
    elif variation == "requested_member":
        code = code.replace("'open'", "'running'")
    elif variation == "colliding_module":
        alternate = tmp_path / "src/app/answer.py"
        alternate.parent.mkdir(parents=True)
        alternate.write_text(code)
    elif variation == "other_failures":
        output += "FAILED tests/test_public.py::test_feature - AssertionError\n"
    elif variation == "product_frame":
        output = "app/answer.py:5: AttributeError\n" + output
    elif variation == "import_rebound":
        witness.write_text(_ENUM_TEST + "\nfrom other import Phase\n")
        registry["O3"]["sha256"] = hashlib.sha256(witness.read_bytes()).hexdigest()
    source.write_text(code)

    fact = authored_enum_failure_fact(tmp_path, {WITNESS_STATE_KEY: registry}, output)

    expected = "app/answer.py:4 declares Phase.OPEN with value 'open'."
    assert fact == (expected if variation == "match" else None)
