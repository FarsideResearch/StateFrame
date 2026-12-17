"""Focused failing check: one validated, executed, failing host check shown in full per request.

Every scenario runs the real path: witnesses authored through the wave author with the check
validator on (a scripted model answers both), executed by the host sandbox against a small
product, carried into the solver request by ``carry_witness_reds`` and settled against the exact
serialized bytes by ``settle_witness_reds``. Assertions read the built request and the journal.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import kernel_blind_witness as witness
import kernel_check_validator as validator
import kernel_done_deferral
import kernel_focused_red as focused
import kernel_witness_execution as execution
import pytest
from _journal import CaptureJournal
from kernel_first_green_disclosure import carry_witness_reds, settle_witness_reds

pytestmark = pytest.mark.host_sandbox

TASK = "Build the calc module. The rules are in the README. Run pytest."
README = (
    "# Calc\n\n"
    "## Totals\n\ntotals returns the running totals as a dict: a is 1 and b is 2.\n\n"
    "## Square\n\nsquare(x) returns x times x.\n\n"
    "## Negate\n\nnegate(x) returns minus x.\n\n"
    "## Halve\n\nhalve(x) returns half of x.\n"
)
SPEC = (f"{TASK}\n\n--- Referenced documents (repository files, verbatim) ---\n"
        f"=== README.md ({len(README.encode())} bytes) ===\n{README}")
PRODUCT = (
    "def totals():\n    return {'a': 1, 'b': 3}\n\n\n"
    "def square(x):\n    return x\n\n\n"
    "def negate(x):\n    return x\n\n\n"
    "def halve(x):\n    return x\n"
)
CHECKS = {
    "O1": (
        "import json\n"
        "from calc import totals\n\n"
        "BASE = {'a': 1}\n\n\n"
        "def _expected():\n"
        "    return {**BASE, 'b': 2}\n\n\n"
        "def _unused():\n"
        "    return json.dumps(BASE)\n\n\n"
        "def test_O1_behavior():\n"
        "    result = totals()\n\n"
        "    assert result == _expected()\n"
    ),
    "O2": (
        "import pytest\nfrom calc import square\n\n\n"
        "@pytest.mark.parametrize('value', [3])\n"
        "def test_O2_behavior(value):\n"
        "    assert square(value) == value * value\n"
    ),
    "O3": "from calc import negate\n\n\ndef test_O3_behavior():\n    assert negate(2) == -2\n",
    "O4": "from calc import halve\n\n\ndef test_O4_behavior():\n    assert halve(4) == 2\n",
}
QUOTES = {
    "O1": ("README.md § Totals", "totals returns the running totals as a dict: a is 1 and b is 2."),
    "O2": ("README.md § Square", "square(x) returns x times x."),
    "O3": ("README.md § Negate", "negate(x) returns minus x."),
    "O4": ("README.md § Halve", "halve(x) returns half of x."),
}
OBLIGATIONS = [
    {"id": ident, "status": "READY", "blocking_ids": [], "obligation": quote,
     "check": f"Assert: {quote}", "source": {"clause": clause, "quote": quote}}
    for ident, (clause, quote) in QUOTES.items()
]
ENV_OFF = ("STATEFRAME_DECOMP_ATOMS", "STATEFRAME_TESTMAKER", "STATEFRAME_REASONING_PROFILE",
           "STATEFRAME_REASONING_MODE", "STATEFRAME_WITNESS_MAX_RUNS", "STATEFRAME_WITNESS_REVISION_BUDGET_S",
           "STATEFRAME_CHECK_VALIDATOR_MAX_CALLS",
           "STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS", "STATEFRAME_SPEC_SOURCES")


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    for name in ENV_OFF:
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "STATEFRAME_SPEC_WITNESSES": "on", "STATEFRAME_WITNESS_EXECUTION": "on",
        "STATEFRAME_WITNESS_DECOUPLED": "on", "STATEFRAME_DONE_DEFERRAL": "on",
        "STATEFRAME_SPEC_WITNESS_PARALLEL": "3", "STATEFRAME_CHECK_VALIDATOR": "on",
        "STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT": "low", focused.SWITCH: "on",
    }.items():
        monkeypatch.setenv(name, value)


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, copy.deepcopy(fields)))

    def of(self, kind: str) -> list[dict[str, object]]:
        return [fields for name, fields in self.events if name == kind]


class RunJournal:
    """The witness author's journal view: run state in memory, events forwarded."""

    def __init__(self, run_state: dict[str, object], journal: Recorder) -> None:
        self.run_state = run_state
        self._journal = journal

    def emit(self, event: str, **fields: object) -> object:
        return self._journal.emit(event, **fields)


def _verdict_choice(verdict: str) -> dict[str, object]:
    # A contradiction whose quotes are not in the inputs stays live as "unanchored".
    sentence = "A sentence that appears in no document at all." if verdict == "contradicts" else ""
    arguments = {"verdict": verdict, "document_sentence": sentence, "check_line": "", "reason": "scripted"}
    return {"finish_reason": "tool_calls", "usage": {"completion_tokens": 700},
            "message": {"content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {
                "name": validator.TOOL_NAME, "arguments": json.dumps(arguments)}}]}}


class Bed:
    """One run: authored and validated witnesses, a product, and the solver request path."""

    def __init__(self, tmp_path: Path, *, verdicts: dict[str, str] | None = None,
                 checks: dict[str, str] | None = None) -> None:
        self.checks = {**CHECKS, **(checks or {})}
        self.verdicts = {"O1": "consistent", "O2": "consistent", "O3": "consistent", "O4": "cannot_tell",
                         **(verdicts or {})}
        self.root = tmp_path / "repo"
        self.root.mkdir(parents=True)
        (self.root / "calc.py").write_text(PRODUCT, encoding="utf-8")
        (self.root / "README.md").write_text(README, encoding="utf-8")
        self.journal = Recorder()
        self.state: dict[str, object] = {"blind_witnesses": {}, "blind_witness_events": []}
        self.state["spec_obligations"] = {"obligations": copy.deepcopy(OBLIGATIONS)}
        self.state["author_schedule"] = witness.prepare_witness_authoring_schedule(
            copy.deepcopy(OBLIGATIONS), spec_text=SPEC, repo_root=self.root, journal=self.journal)
        run_journal = RunJournal(self.state, self.journal)
        check_validator = validator.build(SPEC, send=self._verdict, emit=self.journal.emit,
                                          state=self.state, model="scripted")
        for _wave in range(4):
            if not witness.pending_witness_ids(self.state["author_schedule"], spec_text=SPEC):
                break
            witness.author_witness_wave(
                self.state["author_schedule"], spec_text=SPEC, repo_root=self.root, call=self._author,
                window=65_536, cap=8_192, journal=run_journal, max_groups=3, validator=check_validator)
        self.runtime = SimpleNamespace(_blind_witness_state=self.state, journal=self.journal,
                                       owner=SimpleNamespace(root=self.root, current_step=4))
        self.requests = 0

    def _author(self, prompt: str, max_tokens: int) -> str:
        ident = prompt.partition("OBLIGATION ID:\n")[2].split("\n", 1)[0].strip()
        return self.checks[ident]

    def _verdict(self, body, contract):
        test = body["messages"][0]["content"].rpartition("\nTEST:\n")[2]
        ident = next(key for key, code in self.checks.items() if code.strip() and code.strip() in test)
        return _verdict_choice(self.verdicts[ident])

    def product(self, old: str, new: str) -> None:
        path = self.root / "calc.py"
        path.write_text(path.read_text().replace(old, new), encoding="utf-8")

    def execute(self):
        return execution.execute_current(self.root, self.state, self.journal)

    def request(self) -> str:
        """Build one solver request tail the way the final-wire allocator does and settle it."""
        self.requests += 1
        messages: list[dict[str, object]] = [{"role": "user", "content": TASK}]
        reds = carry_witness_reds(self.runtime, messages, call_purpose="ORDINARY")
        body = {"messages": messages}
        settle_witness_reds(self.runtime, self.journal, reds, json.dumps(body).encode(), body,
                            f"request-{self.requests}")
        return messages[-1]["content"] if len(messages) > 1 else ""


def _headers(tail: str) -> list[str]:
    return [line for line in tail.split("\n") if line.startswith("[generated check, failing")]


# --- one block, its source, its marker and its verbose output ----------------------------------

def test_exactly_one_full_block_with_marked_source_and_a_count(tmp_path):
    bed = Bed(tmp_path)
    verdicts = bed.execute()
    assert {v.obligation_id for v in verdicts if v.outcome == "product_red"} == {"O1", "O2", "O3", "O4"}
    tail = bed.request()

    assert len(_headers(tail)) == 1
    assert _headers(tail)[0] == "[generated check, failing] obligation=O1 node=tests/_witness/test_W_O1.py::test_O1_behavior"
    assert focused.SOURCE_HEADER in tail
    # Imports and setup the test reaches, the test itself; an unreferenced helper is left out.
    assert "from calc import totals" in tail and "BASE = {'a': 1}" in tail and "def _expected():" in tail
    assert "def _unused" not in tail and "import json" not in tail
    assert "    assert result == _expected()  # <== fails here" in tail
    assert [line for line in tail.split("\n") if line.endswith(focused.MARKER)] == [
        "    assert result == _expected()" + focused.MARKER]
    assert "\n\n" not in tail.partition(_headers(tail)[0])[2]
    assert "3 other generated checks also fail." in tail
    for other in ("O2", "O3", "O4"):
        assert f"obligation={other}" not in tail
    selected = bed.journal.of(focused.EVENT_SELECTED)
    assert [row["id"] for row in selected] == ["O1"]
    assert selected[0]["held"] == {"not_validated:cannot_tell": ["O4"]}


def test_observation_is_the_verbose_output_without_the_full_diff_and_bounded(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    tail = bed.request()
    observed = tail.partition("This check fails on the current tree: ")[2].split("\n", 1)[0]
    # pytest -vv prints the common items; the quiet run says "use -vv to show" instead.
    assert "Common items" in observed and "use -vv" not in observed
    assert "Full diff" not in observed
    assert len(observed.encode()) <= focused.OBSERVATION_BYTES
    block = tail[tail.index("[generated check"):]
    assert len(block.encode()) <= focused.BLOCK_BYTES


def test_parametrized_check_names_its_failing_instance(tmp_path):
    bed = Bed(tmp_path)
    bed.product("return {'a': 1, 'b': 3}", "return {'a': 1, 'b': 2}")
    bed.execute()
    tail = bed.request()
    assert _headers(tail)[0].endswith("test_O2_behavior[3]")
    assert "failing instance: 3" in tail
    assert "@pytest.mark.parametrize('value', [3])" in tail and "import pytest" in tail
    assert "    assert square(value) == value * value  # <== fails here" in tail


# --- lifecycle ----------------------------------------------------------------------------------

def test_focus_is_shown_on_every_request_until_it_passes(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    tails = [bed.request() for _ in range(4)]
    assert all(_headers(tail) == _headers(tails[0]) and focused.SOURCE_HEADER in tail for tail in tails)
    shown = bed.journal.of(focused.EVENT_SHOWN)
    assert [row["requests_shown"] for row in shown] == [1, 2, 3, 4]
    assert len(bed.journal.of(focused.EVENT_SELECTED)) == 1
    assert len([row for row in bed.journal.of("witness_red_delivered") if row["obligation_id"] == "O1"]) == 4


def test_failing_edit_shows_fresh_output_and_the_line_seen_before(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    first = bed.request()
    assert "observed before your edit" not in first
    bed.product("return {'a': 1, 'b': 3}", "return {'a': 1, 'b': 4}")
    bed.execute()
    second = bed.request()
    assert "obligation=O1" in _headers(second)[0]
    assert "'b': 4" in second
    before = next(line for line in second.split("\n") if line.startswith("observed before your edit"))
    assert "'b': 3" in before and len(before.encode()) <= 200
    # The same failure text after an unrelated edit adds no "before" line.
    (bed.root / "notes.txt").write_text("x\n")
    bed.execute()
    assert "observed before your edit" not in bed.request()
    assert len(bed.journal.of(focused.EVENT_SELECTED)) == 1


def test_focus_moves_in_document_order_when_the_check_passes(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    bed.request()
    bed.product("return {'a': 1, 'b': 3}", "return {'a': 1, 'b': 2}")
    bed.execute()
    tail = bed.request()
    assert "obligation=O2" in _headers(tail)[0] and "obligation=O1" not in tail
    assert [row["id"] for row in bed.journal.of(focused.EVENT_PASSED)] == ["O1"]
    assert [(row["id"], row["reason"]) for row in bed.journal.of(focused.EVENT_SELECTED)] == [
        ("O1", "first"), ("O2", "passed")]


def test_focus_moves_when_the_validator_retires_the_check(tmp_path):
    bed = Bed(tmp_path)
    bed.product("return {'a': 1, 'b': 3}", "return {'a': 1, 'b': 2}")
    bed.execute()
    assert "obligation=O2" in bed.request()
    digest = bed.state["witness_execution"]["sources"]["O2"]["sha256"]
    bed.state[validator.STATE_KEY]["retired"].append({"id": "O2", "check_sha256": digest})
    tail = bed.request()
    assert "obligation=O3" in _headers(tail)[0] and "obligation=O2" not in tail
    assert [(row["id"], row["reason"]) for row in bed.journal.of(focused.EVENT_RELEASED)] == [("O2", "retired")]
    # A retired check never comes back into focus.
    for _ in range(2):
        assert "obligation=O2" not in bed.request()


def test_broken_import_keeps_focus_when_no_current_assertion_is_available(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    assert "obligation=O1" in bed.request()
    (bed.root / "calc.py").write_text("def totals(:\n", encoding="utf-8")  # the product no longer imports
    bed.execute()
    assert bed.request() == ""
    assert [row["reason"] for row in bed.journal.of(focused.EVENT_STALE)] == ["no_assertion_reached"]
    (bed.root / "calc.py").write_text(PRODUCT, encoding="utf-8")
    bed.execute()
    assert "obligation=O1" in _headers(bed.request())[0]
    assert len(bed.journal.of(focused.EVENT_SELECTED)) == 1 and not bed.journal.of(focused.EVENT_RELEASED)


def test_bounded_execution_runs_the_focused_check_first(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WITNESS_MAX_RUNS", "1")
    monkeypatch.setenv("STATEFRAME_WITNESS_REVISION_BUDGET_S", "90")
    bed = Bed(tmp_path)
    bed.execute()
    assert "obligation=O1" in _headers(bed.request())[0]
    bed.product("return {'a': 1, 'b': 3}", "return {'a': 1, 'b': 4}")
    bed.execute()
    bounded = bed.journal.of("witness_execution_bounded")[-1]
    assert bounded["ran"] == ["O1"]
    tail = bed.request()
    assert "obligation=O1" in _headers(tail)[0] and "'b': 4" in tail
    assert not bed.journal.of(focused.EVENT_STALE)


def test_unvalidated_and_cannot_tell_checks_are_never_promoted(tmp_path):
    bed = Bed(tmp_path, verdicts={"O2": "contradicts"})
    bed.execute()
    first = bed.request()
    assert "obligation=O1" in _headers(first)[0] and "obligation=O4" not in first
    assert bed.journal.of(focused.EVENT_SELECTED)[0]["held"] == {
        "not_validated:cannot_tell": ["O4"], "not_validated:unanchored": ["O2"]}
    bed.product("return {'a': 1, 'b': 3}", "return {'a': 1, 'b': 2}")
    bed.product("def square(x):\n    return x\n", "def square(x):\n    return x * x\n")
    bed.product("def negate(x):\n    return x\n", "def negate(x):\n    return -x\n")
    bed.execute()
    tail = bed.request()
    # Only the cannot-tell check fails: exactly today's block, no source, no new focus.
    assert tail == (f"[generated check, failing] obligation=O4 node=tests/_witness/test_W_O4.py::test_O4_behavior\n"
                    f"This check fails on the current tree: {_observation(bed, 'O4')}")
    assert [row["id"] for row in bed.journal.of(focused.EVENT_SELECTED)] == ["O1"]
    assert focused.STATE_KEY not in bed.state


def test_without_validator_verdicts_no_check_takes_focus(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR", "off")
    bed = Bed(tmp_path)
    bed.execute()
    tail = bed.request()
    assert focused.SOURCE_HEADER not in tail and len(_headers(tail)) == 3
    assert not bed.journal.of(focused.EVENT_SELECTED)


def _observation(bed: Bed, ident: str) -> str:
    return next(v.observation for v in execution.current_verdicts(bed.state) if v.obligation_id == ident)


# --- done deferral --------------------------------------------------------------------------------

def test_deferral_names_the_focused_check_and_the_decision_is_unchanged(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    bed.request()
    deferred = kernel_done_deferral.decide(bed.runtime, bed.journal)
    assert deferred is not None and len(deferred["reds"]) == 4
    revision = bed.state["witness_execution"]["revision"].partition(":")[2][:8]
    assert kernel_done_deferral.red_notice(bed.runtime, bed.journal) == (
        f"done deferred: generated check O1 still fails at revision {revision}")
    # The queued reshow carries the focused block, then settles.
    tail = bed.request()
    assert len(_headers(tail)) == 1 and focused.SOURCE_HEADER in tail
    assert not execution.red_reshow_pending(bed.runtime)


def test_deferral_on_held_back_checks_only_keeps_the_constant_text(tmp_path):
    bed = Bed(tmp_path, verdicts={"O1": "cannot_tell", "O2": "cannot_tell", "O3": "cannot_tell"})
    bed.execute()
    bed.request()
    assert kernel_done_deferral.decide(bed.runtime, bed.journal) is not None
    assert kernel_done_deferral.red_notice(bed.runtime, bed.journal) == kernel_done_deferral.RED_NOTICE
    # A held-back check runs exactly as today: quiet pytest output, no recorded failing line.
    assert "Omitting 1 identical items, use -vv to show" in _observation(bed, "O1")
    assert bed.state["witness_execution"][focused.LINES_KEY] == {}


# --- the check file -------------------------------------------------------------------------------

def test_the_focused_check_file_is_readable_by_the_read_tool(tmp_path):
    from kernel_read_exec import execute_read

    bed = Bed(tmp_path)
    bed.execute()
    bed.request()
    relative = "tests/_witness/test_W_O1.py"
    result, text, _data = execute_read(bed.root, bed.root / relative, relative, relative, 0,
                                      args={"path": relative}, step=1, delivery={},
                                      measurement=SimpleNamespace(owner=SimpleNamespace(workspace_revision=1),
                                                                  retained=None, step_ledger=None,
                                                                  _frame_budget_request_count=1,
                                                                  journal=CaptureJournal(tmp_path / "events.jsonl")))
    assert result == "OK", text
    assert "    assert result == _expected()" in text and "BASE = {'a': 1}" in text


def test_solver_edits_to_the_check_file_never_count(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    bed.request()
    path = bed.root / "tests/_witness/test_W_O1.py"
    path.chmod(0o644)
    path.write_text("def test_O1_behavior():\n    assert True\n", encoding="utf-8")
    verdicts = bed.execute()
    assert {v.obligation_id: v.outcome for v in verdicts}["O1"] == "product_red"
    tail = bed.request()
    assert "obligation=O1" in _headers(tail)[0]
    assert "    assert result == _expected()  # <== fails here" in tail and "assert True" not in tail


# --- determinism, resume, off -----------------------------------------------------------------------

def _scrub(tail: str, bed: Bed) -> str:
    return tail.replace(str(bed.root), "<root>")


def test_same_inputs_give_the_same_block_and_journal(tmp_path):
    runs = []
    for name in ("a", "b"):
        bed = Bed(tmp_path / name)
        bed.execute()
        tails = [_scrub(bed.request(), bed) for _ in range(2)]
        kinds = [kind for kind, _ in bed.journal.events if kind.startswith("focused_check_")]
        runs.append((tails, kinds, bed.state[focused.STATE_KEY]))
    assert runs[0] == runs[1]


def test_focus_survives_a_checkpoint_round_trip(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    before = bed.request()
    restored = json.loads(json.dumps(bed.state))
    journal = Recorder()
    runtime = SimpleNamespace(_blind_witness_state=restored, journal=journal,
                              owner=SimpleNamespace(root=bed.root, current_step=5))
    messages: list[dict[str, object]] = [{"role": "user", "content": TASK}]
    carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    assert messages[-1]["content"] == before
    assert not journal.of(focused.EVENT_SELECTED)


def test_switch_off_keeps_todays_request_state_and_journal(tmp_path, monkeypatch):
    monkeypatch.setenv(focused.SWITCH, "off")
    bed = Bed(tmp_path)
    bed.execute()
    tail = bed.request()
    reds = sorted((v for v in execution.current_verdicts(bed.state) if v.outcome == "product_red"),
                  key=lambda v: v.obligation_id)
    expected = "\n\n".join(
        f"[generated check, failing] obligation={v.obligation_id} node={v.node_id}\n"
        f"This check fails on the current tree: {v.observation}" for v in reds[:3])
    assert tail == expected
    assert "Omitting 1 identical items, use -vv to show" in reds[0].observation
    assert focused.LINES_KEY not in bed.state["witness_execution"]
    assert focused.STATE_KEY not in bed.state and focused.UNFIT_KEY not in bed.state
    assert not [kind for kind, _ in bed.journal.events if kind.startswith("focused_check_")]
    # Delivered once per receipt, as before: the fourth red follows, then nothing.
    assert _headers(bed.request()) == [f"[generated check, failing] obligation=O4 node={reds[3].node_id}"]
    assert bed.request() == ""
    assert kernel_done_deferral.decide(bed.runtime, bed.journal) is not None
    assert kernel_done_deferral.red_notice(bed.runtime, bed.journal) == kernel_done_deferral.RED_NOTICE


def test_switch_off_child_command_is_unchanged(monkeypatch):
    seen = []

    def fake_run(argv, workspace, *, environment, timeout):
        seen.append(argv)
        raise RuntimeError("stop")

    import kernel_blind_witness as blind

    monkeypatch.setattr(blind, "_run_witness_sandboxed", fake_run)
    monkeypatch.setattr(blind, "_copy_witness_workspace", lambda *a, **k: None)
    monkeypatch.setattr(execution, "_tree_revision", lambda path: "sha256:x")
    execution._execute_selector(Path("/nonexistent"), "tests/_witness/test_W_O1.py::t", "O1", "sha256:x",
                                None, 5.0)
    execution._execute_selector(Path("/nonexistent"), "tests/_witness/test_W_O1.py::t", "O1", "sha256:x",
                                None, 5.0, lines={})
    assert seen[0][-2:] == [execution._RESULT_PREFIX, execution.CONSTRUCTION_PREFIX]
    assert seen[1][-4:] == [execution._RESULT_PREFIX, execution.CONSTRUCTION_PREFIX, "", "1"]


# --- shedding -------------------------------------------------------------------------------------

def _tail_row(bed: Bed) -> tuple[dict[str, object], str]:
    from kernel_stateframe_framefit5 import _volatile_tail_content
    from kernel_wire_truth_facts import FACT_SCHEMA

    fact = f"[WIRE_TRUTH_FACT {FACT_SCHEMA}] current_revision: r"
    messages = [{"role": "user", "content": TASK},
                {"role": "user", "content": _volatile_tail_content(None, [fact, "older context " * 40], 0)}]
    carry_witness_reds(bed.runtime, messages, call_purpose="ORDINARY")
    block = next(chunk for chunk in messages[-1]["content"].split("\n\n") if focused.is_block(chunk))
    return messages[-1], block


def test_tail_compaction_keeps_the_focused_block(tmp_path):
    from kernel_working_set_omission import _compact_owned_tail

    bed = Bed(tmp_path)
    bed.execute()
    row, block = _tail_row(bed)
    compacted = _compact_owned_tail(row)["content"]
    assert block in compacted and "older context" not in compacted and "WIRE_TRUTH_FACT" in compacted


def test_a_request_far_under_the_ceiling_keeps_the_focused_block(tmp_path):
    """The omission path that frees room for a requested page compacts the owned tail; the
    result lands far under the byte cap, and the focused block must still be in it."""
    from dataclasses import replace

    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_snapshot import PreparationSnapshot
    from test_working_set_prepare import source

    bed = Bed(tmp_path)
    bed.execute()
    row, block = _tail_row(bed)
    row = {**row, "content": row["content"] + "\n\n" + "history attachment " * 600}
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "Task: fix calc.py"},
                {"role": "user", "content": "newest user turn"}, row]
    slot = replace(source("calc", "x = 1  # padding\n" * 200, state="DUE"), capture_ids=())

    def measure(wire):
        return Measurement(len(wire), 0, "tokenize", "byte-counter")

    body = json.dumps({"model": "local", "messages": messages, "max_tokens": 100}).encode()
    cap = len(body) + 2000
    snapshot = PreparationSnapshot(body, (slot,), "focus-shed", 1, cap, source_first=True,
                                   recent_source_keys=(slot.key,), truth_message_indexes=(3,), prompt_limit=cap)
    fitted, _, _ = prepare_omission(snapshot, measure=measure, frame_index=None,
                                    newest_suffix=(messages[2],), original_task=None)
    assert isinstance(fitted, PreparedCandidate), fitted
    wire = fitted.wire.decode()
    assert "history attachment" not in wire  # the tail was compacted
    assert len(fitted.wire) < cap * 0.8  # far under the ceiling
    assert json.dumps(block)[1:-1] in wire


# --- rendering limits -------------------------------------------------------------------------------

def test_large_checks_take_the_ladder_and_never_lose_the_marked_line(tmp_path):
    setup = "".join(f"def _helper_{n}():\n" + "".join(f"    value_{i} = {i}\n" for i in range(12))
                    + "    return 0\n\n\n" for n in range(12))
    body = "".join(f"    step_{i} = {i}\n" for i in range(260))
    calls = " + ".join(f"_helper_{n}()" for n in range(12))
    check = ("from calc import totals\n\n\n" + setup + "def test_O1_behavior():\n"
             f"    base = {calls}\n" + body + "    assert totals() == {'a': 1, 'b': 2}\n")
    bed = Bed(tmp_path, checks={"O1": check})
    bed.execute()
    tail = bed.request()
    block = tail[tail.index("[generated check"):]
    assert len(block.encode()) <= focused.BLOCK_BYTES
    assert "    assert totals() == {'a': 1, 'b': 2}  # <== fails here" in block
    # Setup shrinks to signatures, the test to a window around the marked line.
    assert "def _helper_3():\n    # ...\ndef _helper_4():" in block
    assert "    step_0 = 0" not in block and "    step_259 = 259" in block and "    # ...\n    step_2" in block
    assert [row["ladder_step"] for row in bed.journal.of(focused.EVENT_SHOWN)] == [2]


def test_render_without_a_failing_line_is_unfit_and_falls_back(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    bed.state["witness_execution"][focused.LINES_KEY] = {}
    tail = bed.request()
    assert focused.SOURCE_HEADER not in tail and len(_headers(tail)) == 3
    assert {row["reason"] for row in bed.journal.of(focused.EVENT_UNFIT)} == {"no_failing_line"}


def test_block_bytes_per_request(tmp_path):
    """Bytes the focused block adds against the blocks it replaces (reported in the design notes)."""
    bed = Bed(tmp_path)
    bed.execute()
    on = bed.request()
    off_bed_bytes = sum(len(f"[generated check, failing] obligation={v.obligation_id} node={v.node_id}\n"
                            f"This check fails on the current tree: {v.observation}".encode()) + 2
                        for v in sorted(execution.current_verdicts(bed.state), key=lambda v: v.obligation_id)[:3])
    assert len(on.encode()) <= focused.BLOCK_BYTES
    print(f"focused_block_bytes={len(on.encode())} replaced_three_block_bytes={off_bed_bytes}")


def test_hash_of_rendered_source_is_the_frozen_digest(tmp_path):
    bed = Bed(tmp_path)
    bed.execute()
    record = bed.state["witness_frozen"]["O1"]
    assert hashlib.sha256(Path(record["frozen"]).read_bytes()).hexdigest() == record["sha256"]
    assert focused.validator_outcome(bed.state, "O1", record["sha256"]) == "consistent"
    assert focused.validator_outcome(bed.state, "O4", bed.state["witness_frozen"]["O4"]["sha256"]) == "cannot_tell"
