"""A generated check is reviewed when it first fails, and a review can only withdraw that check."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import kernel_blind_witness as witness
import kernel_check_validator as validator
import kernel_focused_red as focused
import kernel_red_review as review
import kernel_requirement_recheck as recheck
import kernel_witness_execution as execution
import pytest

SPEC = "The hall opens at nine every day.\nClosed days return an empty list.\n"
SENTENCE = "The hall opens at nine every day."
START = {"hall.py": "def opens():\n    return None\n", "README.md": SPEC, "gone.py": None}
WRONG = "from hall import opens\n\n\ndef test_O1():\n    assert opens() == 10\n"
RIGHT = "from hall import opens\n\n\ndef test_O2():\n    assert opens() == 9, 'nine'\n"
PASSING = "from hall import opens\n\n\ndef test_O3():\n    assert opens() is not None\n"


def answer(verdict="consistent", sentence="", line=""):
    return {"finish_reason": "tool_calls", "usage": {"completion_tokens": 9}, "message": {
        "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {
            "name": validator.TOOL_NAME, "arguments": json.dumps({
                "verdict": verdict, "document_sentence": sentence, "check_line": line, "reason": "r"})}}]}}


class Bed:
    def __init__(self, tmp_path, product="def opens():\n    return 8\n"):
        self.root = tmp_path / "repo"
        (self.root / "tests" / "_witness").mkdir(parents=True)
        (self.root / "hall.py").write_text(product)
        self.state = {witness.WITNESS_STATE_KEY: {}, "spec_obligations": {"obligations": []}}
        self.events: list[tuple[str, dict]] = []
        self.journal = SimpleNamespace(emit=lambda kind, **fields: self.events.append((kind, fields)))
        self.runtime = SimpleNamespace(_blind_witness_state=self.state)
        self.prompts: list[str] = []
        self.green = True
        self.reply = lambda prompt: (answer("contradicts", SENTENCE, "assert opens() == 10")
                                     if "opens() == 10" in prompt else answer())
        for ident, code in (("O1", WRONG), ("O2", RIGHT), ("O3", PASSING)):
            path = f"tests/_witness/test_W_{ident}.py"
            (self.root / path).write_text(code)
            self.state[witness.WITNESS_STATE_KEY][ident] = {
                "path": path, "sha256": hashlib.sha256(code.encode()).hexdigest(), "status": "authored"}
            self.state["spec_obligations"]["obligations"].append({"id": ident, "obligation": ident})

    def run(self):
        return execution.execute_current(self.root, self.state, self.journal)

    def send(self, body, contract):
        self.prompts.append(body["messages"][0]["content"])
        return self.reply(self.prompts[-1])

    def review(self):
        return review.review_failing_checks(
            self.runtime, self.state, self.journal, initial_sources=START,
            validator=lambda: validator.build(SPEC, send=self.send, emit=self.journal.emit, state=self.state,
                                              model="m"))

    def red(self):
        return sorted(row.obligation_id for row in execution.scheduled_product_reds(self.state))

    def kinds(self):
        return [kind for kind, _ in self.events]


@pytest.fixture
def bed(tmp_path, monkeypatch):
    for name in ("SPEC_WITNESSES", "WITNESS_EXECUTION", "WITNESS_DECOUPLED", "DONE_DEFERRAL", "FOCUSED_RED",
                 "CHECK_VALIDATOR"):
        monkeypatch.setenv("STATEFRAME_" + name, "on")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_TIMING", "first_failure")
    monkeypatch.setenv("STATEFRAME_WITNESS_MAX_RUNS", "12")
    for name in ("STATEFRAME_CHECK_VALIDATOR_MAX_CALLS", "STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS",
                 "STATEFRAME_REASONING_PROFILE", "STATEFRAME_REASONING_MODE", "STATEFRAME_DECOMP_ATOMS",
                 "STATEFRAME_TESTMAKER"):
        monkeypatch.delenv(name, raising=False)
    made = Bed(tmp_path)
    monkeypatch.setattr(recheck, "_green_now", lambda runtime: getattr(runtime, "bed", made).green)
    made.run()
    return made


def test_only_failing_checks_are_reviewed_and_only_the_contradicting_one_goes(bed):
    assert bed.red() == ["O1", "O2"]
    assert bed.review() == ("O1",)
    assert len(bed.prompts) == 2 and not any("is not None" in prompt for prompt in bed.prompts)
    assert bed.red() == ["O2"]
    assert bed.state[witness.WITNESS_STATE_KEY]["O1"]["host_fault"] == witness.RETIRED_HOST_FAULT
    assert "O1" not in witness.witness_paths(bed.state)
    open_ids = witness.witness_gate(bed.state, execution.current_verdicts(bed.state))[1]
    assert open_ids == ("O2",)
    assert focused.validator_outcome(
        bed.state, "O2", bed.state[witness.WITNESS_STATE_KEY]["O2"]["sha256"]) == "consistent"


def test_the_reviewer_sees_the_failure_and_the_starting_source_but_not_the_current_code(bed):
    bed.review()
    prompt = next(prompt for prompt in bed.prompts if "opens() == 10" in prompt)
    assert "it failed: " in prompt and "8 == 10" in prompt
    assert "--- hall.py ---\ndef opens():\n    return None" in prompt and "return 8" not in prompt
    assert "gone.py" not in prompt


def test_a_withdrawn_check_is_not_run_again_and_the_same_tree_is_not_rerun(bed):
    bed.review()
    before = bed.kinds().count("witness_executed")
    assert "O1" not in {row.obligation_id for row in bed.run()}
    assert bed.kinds().count("witness_executed") == before
    (bed.root / "hall.py").write_text("def opens():\n    return 9\n")
    bed.run()
    assert bed.red() == [] and "O1" not in {row.obligation_id for row in execution.current_verdicts(bed.state)}


def test_each_check_is_asked_about_once_even_when_the_answer_is_lost(bed):
    bed.reply = lambda prompt: {"finish_reason": "length", "message": {}, "usage": {"completion_tokens": 8000}}
    assert bed.review() == () and bed.red() == ["O1", "O2"]
    (bed.root / "hall.py").write_text("def opens():\n    return 7\n")
    bed.run()
    assert bed.review() == () and len(bed.prompts) == 2


def test_the_decision_survives_a_checkpoint(bed):
    bed.review()
    bed.state = json.loads(json.dumps(bed.state))
    bed.runtime._blind_witness_state = bed.state
    bed.run()
    assert bed.red() == ["O2"] and bed.review() == () and len(bed.prompts) == 2


def test_a_check_that_passed_before_is_not_reviewed(tmp_path, bed):
    fresh = Bed(tmp_path / "second", product="def opens():\n    return 10\n")
    fresh.run()
    (fresh.root / "hall.py").write_text("def opens():\n    return 8\n")
    fresh.run()
    assert fresh.red() == ["O1", "O2"]
    assert fresh.review() == () and len(fresh.prompts) == 1 and "opens() == 9" in fresh.prompts[0]


def test_breaking_a_project_check_does_not_stop_the_review_of_other_checks(bed):
    # The ledger labels every later failure as regressed once a change broke a project check.
    execution_state = bed.state["witness_execution"]
    execution_state["regressed"] = {row["receipt_id"]: "r0" for row in execution_state["receipts"]}
    assert bed.review() == ("O1",) and len(bed.prompts) == 2


@pytest.mark.parametrize("reply", [
    lambda prompt: answer("contradicts", "The hall opens at eight.", "assert opens() == 10"),
    lambda prompt: answer("contradicts", SENTENCE, "assert opens() == 11"),
    lambda prompt: answer("cannot_tell"),
    lambda prompt: (_ for _ in ()).throw(OSError("down")),
])
def test_every_doubt_keeps_the_check(bed, reply):
    bed.reply = reply
    assert bed.review() == () and bed.red() == ["O1", "O2"]


def test_the_starting_source_alone_never_proves_a_check_wrong(bed):
    # The task may ask to change exactly that line.
    bed.reply = lambda prompt: (answer("contradicts", "    return None", "assert opens() == 10")
                                if "opens() == 10" in prompt else answer())
    assert bed.review() == () and bed.red() == ["O1", "O2"]


def test_a_withdrawn_file_stays_out_of_the_projects_own_test_run(bed):
    listed = witness.witnesses_for_separate_collection(bed.root, bed.state, ("tests",))
    bed.review()
    assert witness.witnesses_for_separate_collection(bed.root, bed.state, ("tests",)) == listed
    assert "tests/_witness/test_W_O1.py" in listed


def test_requests_go_out_one_at_a_time_in_requirement_order(bed):
    bed.review()
    assert ["opens() == 10" in prompt for prompt in bed.prompts] == [True, False]


def test_no_review_while_the_projects_own_checks_fail(bed):
    bed.green = False
    assert bed.review() == () and not bed.prompts
    bed.green = True
    assert bed.review() == ("O1",)


def test_nothing_is_asked_before_the_first_public_pass_or_after_an_unchecked_edit(bed):
    bed.state["hold_proactive_reds"] = True
    assert bed.review() == () and not bed.prompts
    del bed.state["hold_proactive_reds"]
    (bed.root / "hall.py").write_text("def opens():\n    return 5\n")
    assert bed.review() == () and not bed.prompts


def test_authoring_timing_makes_no_late_review(bed, monkeypatch):
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_TIMING", "authoring")
    assert bed.review() == () and not bed.prompts and review.STATE_KEY not in bed.state


@pytest.mark.parametrize("raw", ["", "later", None])
def test_an_unset_or_unknown_timing_keeps_authoring_review(monkeypatch, raw):
    monkeypatch.delenv("STATEFRAME_CHECK_VALIDATOR_TIMING", raising=False)
    if raw is not None:
        monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_TIMING", raw)
    assert validator.timing() == "authoring"


def test_original_source_keeps_whole_files_within_the_limit(monkeypatch):
    monkeypatch.setattr(review, "MAX_ORIGINAL_BYTES", 40)
    text = review.original_source({"a.py": "x" * 100, "b.py": "ok = 1\n", "c.py": None})
    assert text == "--- b.py ---\nok = 1\n"
    assert review.original_source(None) == ""
