"""Host check validator wired into witness authoring, the strict wire and the solver request.

Adverse controls follow the control-report shape: a genuine product defect caught by a
CORRECT host check must stay live and keep deferring finish; a correct product blocked
by a WRONG host check (one that contradicts a document sentence) is the only thing the
validator may retire. The paired case has two checks for two obligations and only one
contradicts its document.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import kernel_context_capacity
import kernel_measurement
import kernel_provider_dialect
import pytest
from kernel_launch_identity_cost import admitted_side_call_effort
from kernel_request_kind import bind_auxiliary

from stateframe.engine import kernel_blind_witness as witness
from stateframe.engine import kernel_check_validator as validator
from stateframe.engine.probes import react_repair

TASK = "Build the opening-hours module. The rules are in the README. Run pytest."
README = (
    "# Hours\n\n"
    "Weekdays are numbered with Monday as weekday 0 and Sunday as weekday 6.\n"
    "A weekday missing from the weekly table is closed: openings returns an empty list.\n"
)
SPEC = (f"{TASK}\n\n--- Referenced documents (repository files, verbatim) ---\n"
        f"=== README.md ({len(README.encode())} bytes) ===\n{README}")
# Correct for the weekday sentence, wrong for the closed-day sentence (returns None).
PRODUCT = (
    "def openings(weekly, day):\n"
    "    hours = weekly.get(day.weekday())\n"
    "    return [hours] if hours else None\n"
)
WRONG_O1 = (
    "import datetime\nfrom hours import openings\n\n\n"
    "def test_O1_behavior():\n"
    "    weekly = {0: (9, 17)}\n"
    "    assert openings(weekly, datetime.date(2024, 10, 27)) == [(9, 17)]\n"
)
RIGHT_O1 = WRONG_O1.replace("2024, 10, 27", "2024, 10, 28")
RIGHT_O2 = (
    "import datetime\nfrom hours import openings\n\n\n"
    "def test_O2_behavior():\n"
    "    assert openings({0: (9, 17)}, datetime.date(2024, 10, 29)) == []\n"
)
WEEKDAY_SENTENCE = "Weekdays are numbered with Monday as weekday 0 and Sunday as weekday 6."
WRONG_LINE = "assert openings(weekly, datetime.date(2024, 10, 27)) == [(9, 17)]"
SWITCHES = ("STATEFRAME_CHECK_VALIDATOR", "STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT",
            "STATEFRAME_CHECK_VALIDATOR_MAX_CALLS",
            "STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS", "STATEFRAME_WITNESS_DECOUPLED", "STATEFRAME_DECOMP_ATOMS",
            "STATEFRAME_TESTMAKER", "STATEFRAME_REASONING_PROFILE", "STATEFRAME_REASONING_MODE",
            "STATEFRAME_SPEC_EXTRACTION_REASONING_EFFORT")


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESS_PARALLEL", "3")


def _validator_on(monkeypatch):
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR", "on")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, copy.deepcopy(fields)))

    def of(self, kind: str) -> list[dict[str, object]]:
        return [fields for name, fields in self.events if name == kind]

    def kinds(self) -> list[str]:
        return [name for name, _ in self.events]


def _obligation(identifier: str, clause: str, quote: str) -> dict[str, object]:
    return {"id": identifier, "status": "READY", "blocking_ids": [], "obligation": quote,
            "check": f"Assert: {quote}", "source": {"clause": clause, "quote": quote}}


OBLIGATIONS = [
    _obligation("O1", "README.md § Hours (weekdays)", WEEKDAY_SENTENCE),
    _obligation("O2", "README.md § Hours (closed days)",
                "A weekday missing from the weekly table is closed: openings returns an empty list."),
]


def _tool_choice(name: str, arguments: dict[str, object], *, completion: int = 700) -> dict[str, object]:
    return {"finish_reason": "tool_calls", "usage": {"completion_tokens": completion},
            "message": {"content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments)}}]}}


def _verdict(verdict: str, document_sentence: str = "", check_line: str = "") -> dict[str, object]:
    return _tool_choice(validator.TOOL_NAME, {"verdict": verdict, "document_sentence": document_sentence,
                                              "check_line": check_line, "reason": "scripted"})


class Model:
    """Plays the witness author and the verdict model from the request alone."""

    def __init__(self, *, replacement: str = RIGHT_O1) -> None:
        self.replacement = replacement
        self.bodies: list[dict[str, object]] = []
        self.contracts: list[object] = []

    def __call__(self, body, *, side_call_contract=None):
        self.bodies.append(copy.deepcopy(body))
        self.contracts.append(side_call_contract)
        prompt = body["messages"][0]["content"]
        tool = body["tool_choice"]["function"]["name"]
        if tool == validator.TOOL_NAME:
            test = prompt.rpartition("\nTEST:\n")[2]
            if "2024, 10, 27" in test and "Monday as weekday 0" in prompt:
                return _verdict("contradicts", WEEKDAY_SENTENCE, WRONG_LINE)
            return _verdict("consistent")
        assert tool == "decide2_answer"
        if "CONTRADICTED THE DOCUMENTS" in prompt:
            source = self.replacement
        elif "OBLIGATION ID:\nO1" in prompt:
            source = WRONG_O1
        else:
            source = RIGHT_O2
        return _tool_choice("decide2_answer", {"source": source})

    def tools(self) -> list[str]:
        return [body["tool_choice"]["function"]["name"] for body in self.bodies]


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    (root / "hours.py").write_text(PRODUCT, encoding="utf-8")
    (root / "README.md").write_text(README, encoding="utf-8")
    return root


def _author(tmp_path: Path, model: Model, *, spec: str = SPEC):
    """The live solver-loop path: schedule, one author wave, validator built by the host."""
    root = _repo(tmp_path)
    recorder = Recorder()
    state: dict[str, object] = {"blind_witnesses": {}, "blind_witness_events": []}
    state["author_schedule"] = witness.prepare_witness_authoring_schedule(
        copy.deepcopy(OBLIGATIONS), spec_text=spec, repo_root=root, journal=recorder)
    journal = react_repair._BlindWitnessRunJournal(state, recorder)
    authored = react_repair._advance_blind_witness_authoring(
        state, journal, step=1, spec_text=spec, root=root, choice=model, window=65_536, cap=8_192)
    return root, state, recorder, authored


# --- authoring: retire, replace once, or keep no host check -------------------------------------

def test_paired_checks_only_the_contradicting_one_is_retired_and_replaced_once(tmp_path, monkeypatch):
    _validator_on(monkeypatch)
    model = Model()
    root, state, recorder, authored = _author(tmp_path, model)

    assert authored == {"O1": "tests/_witness/test_W_O1.py", "O2": "tests/_witness/test_W_O2.py"}
    assert (root / authored["O1"]).read_text() == RIGHT_O1
    assert (root / authored["O2"]).read_text() == RIGHT_O2
    retired, = recorder.of("host_check_retired")
    assert retired["id"] == "O1" and retired["attempt"] == "original"
    assert retired["document_sentence"] == WEEKDAY_SENTENCE and retired["check_line"] == WRONG_LINE
    assert [row["id"] for row in recorder.of("host_check_replaced")] == ["O1"]
    # One author call per clause group, three verdicts (O1, O1 replacement, O2), one replacement ask.
    assert sorted(model.tools()) == sorted(["decide2_answer"] * 3 + [validator.TOOL_NAME] * 3)
    replacement_prompt = next(body["messages"][0]["content"] for body in model.bodies
                              if "CONTRADICTED THE DOCUMENTS" in body["messages"][0]["content"])
    assert f"Document sentence: {WEEKDAY_SENTENCE}" in replacement_prompt
    assert f"Conflicting test line: {WRONG_LINE}" in replacement_prompt
    assert witness.witness_paths(state) == authored


def test_replacement_that_also_contradicts_leaves_no_host_check_and_never_blocks(tmp_path, monkeypatch):
    _validator_on(monkeypatch)
    root, state, recorder, authored = _author(tmp_path, Model(replacement=WRONG_O1.replace("# x", "")))

    assert authored == {"O2": "tests/_witness/test_W_O2.py"}
    assert not (root / "tests/_witness/test_W_O1.py").exists()
    record = state["blind_witnesses"]["O1"]
    assert record["status"] == "missing" and record["host_fault"] == "contradicts_documents"
    assert [row["attempt"] for row in recorder.of("host_check_retired")] == ["original"]
    # The identical replacement is retired from the cache without another verdict call.
    assert [row.get("cached") for row in recorder.of("check_validator_verdict") if row["id"] == "O1"] == [
        False, True]
    unavailable, = recorder.of("host_check_unavailable")
    assert unavailable == {**unavailable, "id": "O1", "reason": "replacement_contradicts_documents"}
    missing = recorder.of("blind_witness_missing")
    assert [row["reason"] for row in missing] == ["host_check_retired"]
    _ok, open_ids, _tail = witness.witness_gate(state, ())
    assert "O1" not in open_ids and "O2" in open_ids
    assert witness.witness_paths(state) == {"O2": "tests/_witness/test_W_O2.py"}


@pytest.mark.parametrize(("failure", "reason"), [
    pytest.param("raise", "replacement_call_failed", id="call-failed"),
    pytest.param("length", "replacement_truncated", id="truncated"),
    pytest.param("garbage", "replacement_not_parseable", id="unparseable"),
])
def test_failed_replacement_leaves_no_host_check(tmp_path, monkeypatch, failure, reason):
    _validator_on(monkeypatch)

    class Failing(Model):
        def __call__(self, body, *, side_call_contract=None):
            if "CONTRADICTED THE DOCUMENTS" in body["messages"][0]["content"]:
                self.bodies.append(copy.deepcopy(body))
                if failure == "raise":
                    raise RuntimeError("provider down")
                if failure == "length":
                    return {**_tool_choice("decide2_answer", {"source": RIGHT_O1}), "finish_reason": "length"}
                return _tool_choice("decide2_answer", {"source": "not python ("})
            return super().__call__(body, side_call_contract=side_call_contract)

    root, state, recorder, authored = _author(tmp_path, Failing())
    assert "O1" not in authored and not (root / "tests/_witness/test_W_O1.py").exists()
    assert recorder.of("host_check_unavailable")[0]["reason"] == reason
    assert state["blind_witnesses"]["O1"]["host_fault"] == "contradicts_documents"


def test_validator_answer_doubt_keeps_the_original_check_live(tmp_path, monkeypatch):
    _validator_on(monkeypatch)

    class Unanchored(Model):
        def __call__(self, body, *, side_call_contract=None):
            if body["tool_choice"]["function"]["name"] == validator.TOOL_NAME:
                self.bodies.append(copy.deepcopy(body))
                return _verdict("contradicts", "Weekdays start on Sunday in this store, weekday 0.", WRONG_LINE)
            return super().__call__(body, side_call_contract=side_call_contract)

    root, _state, recorder, authored = _author(tmp_path, Unanchored())
    assert (root / authored["O1"]).read_text() == WRONG_O1
    assert recorder.of("host_check_retired") == []


def test_a_crashing_validator_keeps_every_check_live(tmp_path, monkeypatch):
    _validator_on(monkeypatch)
    import kernel_check_validator as live_module  # the module object the engine loop imports

    monkeypatch.setattr(live_module.CheckValidator, "review",
                        lambda self, *args, **kwargs: (_ for _ in ()).throw(KeyError("bug")))
    root, _state, recorder, authored = _author(tmp_path, Model())
    assert (root / authored["O1"]).read_text() == WRONG_O1
    assert (root / authored["O2"]).read_text() == RIGHT_O2
    assert recorder.of("blind_witness_missing") == []


def test_structural_faults_are_journaled_as_host_faults_and_never_attached(tmp_path, monkeypatch):
    _validator_on(monkeypatch)

    class Unparseable(Model):
        def __call__(self, body, *, side_call_contract=None):
            if body["tool_choice"]["function"]["name"] == "decide2_answer" and "O1" in str(body):
                self.bodies.append(copy.deepcopy(body))
                return _tool_choice("decide2_answer", {"source": "class FakeClock:\n    pass\n"})
            return super().__call__(body, side_call_contract=side_call_contract)

    model = Unparseable()
    root, state, recorder, authored = _author(tmp_path, model)
    assert "O1" not in authored and not (root / "tests/_witness/test_W_O1.py").exists()
    fault, = recorder.of("host_check_fault")
    assert fault["id"] == "O1" and fault["fault"] == "response_not_one_parseable_test"
    # No verdict call is spent on a check that cannot run at all.
    verdict_prompts = [body["messages"][0]["content"] for body in model.bodies
                       if body["tool_choice"]["function"]["name"] == validator.TOOL_NAME]
    assert verdict_prompts and all("test_O1_behavior" not in prompt for prompt in verdict_prompts)
    _ok, open_ids, _tail = witness.witness_gate(state, ())
    assert "O1" not in open_ids


def test_construction_errors_are_host_faults_and_never_product_reds(monkeypatch):
    _validator_on(monkeypatch)
    from kernel_witness_execution import _execute_selector

    recorder = Recorder()

    class Completed:
        returncode = 1
        stdout = ('STATEFRAME_WITNESS_RESULT ' + json.dumps([
            ["tests/_witness/test_W_O1.py::test_O1_behavior"], "setup_error",
            "construction: AttributeError: type object 'Edit' has no attribute 'add_gallery'"]))

    import kernel_blind_witness

    monkeypatch.setattr(kernel_blind_witness, "_copy_witness_workspace", lambda *args, **kwargs: None)
    monkeypatch.setattr(kernel_blind_witness, "_run_witness_sandboxed",
                        lambda *args, **kwargs: SimpleNamespace(timed_out=False, completed=Completed()))
    import kernel_witness_execution
    monkeypatch.setattr(kernel_witness_execution, "_tree_revision", lambda _path: "rev-1")

    _selected, outcome, _observation = _execute_selector(
        Path("/nonexistent"), "tests/_witness/test_W_O1.py::test_O1_behavior", "O1", "rev-1", recorder, 5.0)

    assert outcome == "setup_error"
    fault, = recorder.of("host_check_fault")
    assert fault["fault"] == "construction_error" and fault["id"] == "O1"
    assert "AttributeError" in fault["detail"]
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR", "off")
    quiet = Recorder()
    _execute_selector(Path("/nonexistent"), "tests/_witness/test_W_O1.py::test_O1_behavior", "O1", "rev-1",
                      quiet, 5.0)
    assert quiet.of("host_check_fault") == [] and len(quiet.of("witness_construction_error")) == 1


# --- the same check, two documents: only the contradicted contract retires it ------------------

def test_same_check_bytes_are_retired_only_under_the_document_they_contradict(tmp_path, monkeypatch):
    _validator_on(monkeypatch)
    other_readme = README.replace("Monday as weekday 0 and Sunday as weekday 6",
                                  "Sunday as weekday 0 and Saturday as weekday 6")
    other_spec = SPEC.replace(README, other_readme)
    first_root, _state, first, first_authored = _author(tmp_path / "a", Model())
    second_root, _state, second, second_authored = _author(tmp_path / "b", Model(), spec=other_spec)

    assert (first_root / first_authored["O1"]).read_text() == RIGHT_O1
    assert (second_root / second_authored["O1"]).read_text() == WRONG_O1
    assert len(first.of("host_check_retired")) == 1 and second.of("host_check_retired") == []


# --- the real built side-call request on the strict wire ----------------------------------------

def _strict_provider(tmp_path, monkeypatch, wires, reply):
    monkeypatch.setenv("STATEFRAME_TRANSPORT_BACKOFF_S", "0")
    monkeypatch.setenv("REACT_REASONING_EFFORT", "low")
    monkeypatch.setenv("REACT_SIDE_CALL_REASONING_EFFORT", "none")
    monkeypatch.setattr(kernel_provider_dialect, "capabilities_for", lambda *args, **kwargs:
                        kernel_provider_dialect.ProviderCapabilities(dialect="openai-strict", slots_status=404))
    monkeypatch.setattr(kernel_context_capacity, "_get_json", lambda *args: None)

    def fake_http(capture, wire, endpoint, key, **kwargs):
        wires.append(json.loads(wire))
        return json.dumps({"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": validator.TOOL_NAME, "arguments": json.dumps(reply)}}]}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 300, "total_tokens": 1200}}).encode()

    monkeypatch.setattr(kernel_measurement, "_request_bytes_for_capture", fake_http)
    journal = kernel_measurement.AuditJournal(tmp_path, "check-validator", {})

    def choice(body, *, side_call_contract):
        capture = kernel_measurement.RequestCapture(journal, 0, "snapshot", call_purpose="decide2")
        bind_auxiliary(capture, "decide2")
        return capture.send(body, "https://provider.invalid/v1/chat/completions", "",
                            side_call_contract=side_call_contract, transport_attempt_limit=1)

    return choice


def test_verdict_request_reaches_the_strict_wire_with_reasoning_and_only_public_inputs(tmp_path, monkeypatch):
    _validator_on(monkeypatch)
    wires: list[dict[str, object]] = []
    reply = {"verdict": "contradicts", "document_sentence": WEEKDAY_SENTENCE, "check_line": WRONG_LINE,
             "reason": "Sunday is weekday 6."}
    choice = _strict_provider(tmp_path, monkeypatch, wires, reply)
    recorder = Recorder()
    state: dict[str, object] = {}
    built = react_repair._host_check_validator(
        choice, spec_text=SPEC, state=state, journal=react_repair._BlindWitnessRunJournal(state, recorder))

    review = built.review("O1", WRONG_O1)

    assert review.retire
    wire, = wires
    assert wire["reasoning_effort"] == "low"
    assert [tool["function"]["name"] for tool in wire["tools"]] == [validator.TOOL_NAME]
    assert wire["tool_choice"]["function"]["name"] == validator.TOOL_NAME
    assert wire["model"] == react_repair.MODEL and wire["max_tokens"] == validator.DEFAULT_MAX_TOKENS
    content = wire["messages"][0]["content"]
    assert SPEC in content and content.endswith(WRONG_O1)
    assert PRODUCT not in content and "return [hours]" not in content


def test_strict_boundary_admits_reasoning_only_for_the_verdict_tool_at_its_configured_effort(monkeypatch):
    body = validator.build_body("p", model="m", max_tokens=10, effort="low")
    assert admitted_side_call_effort(body, {"STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT": "low"}) == "low"
    assert admitted_side_call_effort(body, {"STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT": "medium"}) is None
    assert admitted_side_call_effort(body, {"STATEFRAME_SPEC_EXTRACTION_REASONING_EFFORT": "low"}) is None
    author = {**body, "tools": [{"type": "function", "function": {"name": "decide2_answer"}}],
              "tool_choice": {"type": "function", "function": {"name": "decide2_answer"}}}
    assert admitted_side_call_effort(author, {"STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT": "low"}) is None
    two = {**body, "tools": body["tools"] * 2}
    assert admitted_side_call_effort(two, {"STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT": "low"}) is None


# --- the solver-facing request and the done gate after a retirement -----------------------------

def _execute_and_render(root: Path, state: dict[str, object]):
    import kernel_done_deferral
    from kernel_first_green_disclosure import carry_witness_reds
    from kernel_witness_execution import execute_current, open_product_reds

    recorder = Recorder()
    verdicts = execute_current(root, state, recorder)
    runtime = SimpleNamespace(_blind_witness_state=state, owner=SimpleNamespace(root=root, current_step=4))
    messages: list[dict[str, object]] = [{"role": "user", "content": TASK}]
    carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    deferral = kernel_done_deferral.decide(runtime, recorder)
    reds = {verdict.obligation_id for verdict in open_product_reds(runtime)}
    return verdicts, messages, deferral, reds


@pytest.mark.host_sandbox
def test_adverse_controls_on_the_live_request_and_done_gate(tmp_path, monkeypatch):
    """Validator OFF: the wrong O1 check blocks a correct product. ON: only O1 is retired;
    the correct O2 check still catches the genuine defect, is shown and keeps deferring done."""
    off_root, off_state, _rec, off_authored = _author(tmp_path / "off", Model())
    assert (off_root / off_authored["O1"]).read_text() == WRONG_O1
    _off_verdicts, off_messages, _off_deferral, off_reds = _execute_and_render(off_root, off_state)
    assert off_reds == {"O1", "O2"}
    assert "obligation=O1" in off_messages[-1]["content"]

    _validator_on(monkeypatch)
    root, state, _recorder, _authored = _author(tmp_path / "on", Model())
    verdicts, messages, deferral, reds = _execute_and_render(root, state)

    outcomes = {verdict.obligation_id: verdict.outcome for verdict in verdicts}
    assert outcomes == {"O1": "pass", "O2": "product_red"}
    assert reds == {"O2"}
    assert deferral is not None and len(deferral["reds"]) == 1
    tail = messages[-1]["content"]
    assert "obligation=O2" in tail
    assert "obligation=O1" not in tail and "2024, 10, 27" not in tail


def test_retired_check_has_no_path_to_execute_and_no_open_obligation(tmp_path, monkeypatch):
    """A retired check is never registered with a path, so execution, reds and the backstop never see it."""
    _validator_on(monkeypatch)
    _root, state, _recorder, authored = _author(tmp_path, Model(replacement=WRONG_O1))
    assert "O1" not in authored
    assert set(witness.witness_paths(state)) == {"O2"}
    import kernel_done_open_obligations

    runtime = SimpleNamespace(_blind_witness_state=state, journal=None)
    assert "O1" not in kernel_done_open_obligations._open_ids(runtime, ())


# --- switch OFF: the requests and journal are those of the parent behaviour ----------------------

def test_switch_off_sends_and_journals_exactly_what_authoring_did_before(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")
    model = Model()
    root, state, recorder, authored = _author(tmp_path / "off", model)

    reference = Model()
    monkeypatch.setattr(react_repair, "_host_check_validator", lambda *args, **kwargs: None)
    ref_root, ref_state, ref_recorder, ref_authored = _author(tmp_path / "ref", reference)

    assert model.tools() == ["decide2_answer", "decide2_answer"]
    assert [json.dumps(body, sort_keys=True) for body in model.bodies] == [
        json.dumps(body, sort_keys=True) for body in reference.bodies]
    assert all(contract.reasoning_effort is None for contract in model.contracts)
    assert recorder.events == ref_recorder.events
    assert state == ref_state and "check_validator" not in state
    assert authored == ref_authored
    for relative in authored.values():
        assert (root / relative).read_bytes() == (ref_root / relative).read_bytes()
    assert not any(kind.startswith(("host_check_", "check_validator")) for kind in recorder.kinds())
    assert hashlib.sha256((root / authored["O1"]).read_bytes()).hexdigest() == hashlib.sha256(
        WRONG_O1.encode()).hexdigest()


def test_same_rejected_bytes_cannot_return_when_second_review_breaks(tmp_path, monkeypatch):
    import kernel_check_validator as live

    _validator_on(monkeypatch)
    review = live.CheckValidator.review

    def fail_second(self, identifier, source, *, attempt):
        if attempt == "replacement":
            raise RuntimeError("review unavailable")
        return review(self, identifier, source, attempt=attempt)

    monkeypatch.setattr(live.CheckValidator, "review", fail_second)
    root, state, recorder, authored = _author(tmp_path, Model(replacement=WRONG_O1))
    assert authored == {"O2": "tests/_witness/test_W_O2.py"}
    assert not (root / "tests/_witness/test_W_O1.py").exists()
    assert state["blind_witnesses"]["O1"]["host_fault"] == "contradicts_documents"
    assert not recorder.of("host_check_replaced")


def test_replacement_refused_write_has_no_success_receipt(tmp_path, monkeypatch):
    import kernel_blind_witness as live

    _validator_on(monkeypatch)
    write = live._write_exclusive
    monkeypatch.setattr(live, "_write_exclusive",
                        lambda path, text: False if path.name == "test_W_O1.py" else write(path, text))
    _, state, recorder, authored = _author(tmp_path, Model())
    assert authored == {"O2": "tests/_witness/test_W_O2.py"}
    assert state["blind_witnesses"]["O1"]["status"] == "missing"
    assert not recorder.of("host_check_replaced")


@pytest.mark.parametrize("stage", ["replacement_note", "replaced", "unavailable"])
def test_broken_replacement_callback_does_not_lose_other_checks(tmp_path, monkeypatch, stage):
    import kernel_check_validator as live

    _validator_on(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("diagnostic unavailable")

    monkeypatch.setattr(live.CheckValidator, stage, fail)
    model = Model(replacement=WRONG_O1 if stage == "unavailable" else RIGHT_O1)
    root, state, _recorder, authored = _author(tmp_path, model)
    assert (root / authored["O2"]).read_text() == RIGHT_O2
    assert witness.witness_paths(state) == authored
    if stage == "replaced":
        assert (root / authored["O1"]).read_text() == RIGHT_O1
    else:
        assert "O1" not in authored
        assert state["blind_witnesses"]["O1"]["host_fault"] == "contradicts_documents"


def test_first_failure_timing_writes_every_check_without_a_review(tmp_path, monkeypatch):
    _validator_on(monkeypatch)
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_TIMING", "first_failure")
    coupled = Model()
    _author(tmp_path / "coupled", coupled)
    assert validator.TOOL_NAME in coupled.tools()  # a coupled failure refuses done, so its check is reviewed first
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "on")
    model = Model()
    root, _state, _recorder, authored = _author(tmp_path, model)
    assert set(authored) == {"O1", "O2"} and model.tools() == ["decide2_answer"] * 2
    assert "2024, 10, 27" in (root / authored["O1"]).read_text(encoding="utf-8")
