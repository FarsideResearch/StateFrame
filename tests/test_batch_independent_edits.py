"""A rejected edit no longer discards independent later calls of the same tool-call batch.

STATEFRAME_BATCH_INDEPENDENT_EDITS=on keeps later edits of other files (and reads) running,
holds everything that could depend on the rejected edit, and gives every held call a receipt
naming the action, its target and the earlier call that failed. Off restores the old stop.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from kernel_continuation_state import ContinuationError
from kernel_measurement import ACTIVE_REQUEST
from kernel_native_prefix import argument_hash
from kernel_native_tools import NativeToolBatch
from kernel_pilot import ACTIVE_RUNTIME

from stateframe.engine import kernel_batch_independent_edits as independent
from stateframe.engine.kernel_native_effect_chain import revision

SWITCH = "STATEFRAME_BATCH_INDEPENDENT_EDITS"
FILES = {"a.py": "A = 1\n", "b.py": "B = 1\n", "c.py": "C = 1\n"}
BINDING = {"product_files": {path: revision(text) for path, text in FILES.items()}, "harness_files": {}}


def call(index, name, **arguments):
    return {"id": f"p{index}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def edit(index, path):
    return call(index, "edit", path=path, function_source=f"{path[0].upper()} = 2\n")


class Harness:
    """Drive one NativeToolBatch the way the worker does: select, close, repeat."""

    def __init__(self, monkeypatch, calls, *, switch="on", binding=None, root=None):
        monkeypatch.setenv("KERNEL_NATIVE_PREFIX_AUTHORITY", "1")
        monkeypatch.setenv(SWITCH, switch)
        self.events = []
        self.binding = binding or BINDING
        self.runtime = SimpleNamespace(prepared_binding=self.binding, binding=lambda: self.binding,
                                       edit_contract=None, green_lock=None,
                                       owner=SimpleNamespace(root=root))
        self.capture = SimpleNamespace(journal=SimpleNamespace(emit=self._emit),
                                       request_id="origin", snapshot_id="snapshot")
        self.calls = calls
        self.batch = NativeToolBatch()
        self.selected = []
        self._tokens = (ACTIVE_RUNTIME.set(self.runtime), ACTIVE_REQUEST.set(self.capture))

    def finish(self):
        runtime_token, capture_token = self._tokens
        ACTIVE_REQUEST.reset(capture_token)
        ACTIVE_RUNTIME.reset(runtime_token)

    def _emit(self, kind, **fields):
        event = {"kind": kind, "event_id": str(len(self.events)), **fields}
        self.events.append(event)
        return event

    def select(self):
        _content, selected = self.batch.next(lambda *_a, **_k: ("", self.calls), [], tools=[])
        self.selected.extend(item["id"] for item in selected)
        return selected

    def close(self, result):
        self.batch.action_closed({"step_record_id": f"s{len(self.selected)}", "result": result,
                                  "observation": "old_str not found" if result != "APPLIED" else "",
                                  "after_binding": self.binding})

    def kinds(self, kind):
        return [event for event in self.events if event["kind"] == kind]

    def receipts(self):
        return self.batch.render_model_receipts(self.batch.take_model_receipts())

    def results(self):
        messages = []
        self.batch.append_unexecuted_tool_results(messages)
        return {row["tool_call_id"]: row["content"] for row in messages if row["role"] == "tool"}


@pytest.fixture
def harness(monkeypatch):
    made = []

    def build(calls, **kwargs):
        made.append(Harness(monkeypatch, calls, **kwargs))
        return made[-1]

    yield build
    for item in made:
        item.finish()


def test_independent_later_edit_still_runs(harness):
    run = harness([edit(0, "a.py"), edit(1, "b.py"), edit(2, "c.py")])
    assert run.select()[0]["id"] == "native_origin_0"
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1", "native_origin_2"]
    assert run.select()[0]["id"] == "native_origin_1"
    run.close("APPLIED")
    assert run.select()[0]["id"] == "native_origin_2"
    run.close("APPLIED")
    assert run.batch.pending == [] and not run.kinds("native_batch_discarded")
    assert not run.kinds("native_batch_calls_held") and run.results() == {}


def test_same_file_later_edit_is_held_and_other_file_runs(harness):
    run = harness([edit(0, "a.py"), call(1, "str_replace", path="./a.py", old_str="A", new_str="Z"),
                   edit(2, "b.py")])
    run.select()
    run.close("REJECTED_CONTRACT")
    held = run.kinds("native_batch_calls_held")
    assert len(held) == 1 and [item["id"] for item in held[0]["calls"]] == ["native_origin_1"]
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    selected = run.select()
    assert selected[0]["id"] == "native_origin_2"
    # The journaled position is the proposal position, not the count of calls that ran.
    chosen = run.kinds("native_batch_action_selected")[-1]
    assert chosen["batch_index"] == 2 and chosen["remaining"] == 0
    assert run.batch.index == 3


@pytest.mark.parametrize("name", ["run_tests", "authored_check", "shell", "done", "file_delete", "mystery_tool"])
def test_checks_finish_and_anything_unprovable_stay_held(harness, name):
    arguments = {"path": "b.py"} if name == "file_delete" else {}
    run = harness([edit(0, "a.py"), call(1, name, **arguments)])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert run.batch.pending == []
    assert [item["id"] for item in run.kinds("native_batch_calls_held")[0]["calls"]] == ["native_origin_1"]
    text = run.results()["native_origin_1"]
    assert text.startswith("NOT EXECUTED:") and "was not run" in text and "may depend on" in text


def test_reads_may_run_after_a_rejected_edit(harness):
    run = harness([edit(0, "a.py"), call(1, "read", path="a.py"), edit(2, "b.py")])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1", "native_origin_2"]
    assert not run.kinds("native_batch_calls_held")


@pytest.mark.parametrize("bad", [{"path": "../x.py"}, {"path": "/abs.py"}, {"path": ""}, {}, {"path": 7}])
def test_edit_with_an_unprovable_target_is_held(harness, bad):
    run = harness([edit(0, "a.py"), call(1, "edit", function_source="x", **bad)])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert run.batch.pending == []
    assert "could not be determined" in run.results()["native_origin_1"]


def test_failed_edit_with_unprovable_target_holds_every_edit(harness):
    run = harness([call(0, "edit", path="../escape.py", function_source="x"), edit(1, "b.py")])
    run.select()
    run.close("DENIED_PATH")
    assert run.batch.pending == []
    assert "could not be determined" in run.results()["native_origin_1"]


def test_failed_non_file_edit_holds_everything(harness):
    run = harness([call(0, "shell", command="make"), edit(1, "b.py")])
    run.select()
    run.close("ERROR")
    assert run.batch.pending == []
    assert len(run.kinds("native_batch_calls_held")) == 1


def test_second_rejection_holds_siblings_that_share_its_file(harness):
    run = harness([edit(0, "a.py"), edit(1, "b.py"), edit(2, "c.py"), edit(3, "b.py")])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1", "native_origin_2", "native_origin_3"]
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    held = run.kinds("native_batch_calls_held")
    assert [item["id"] for item in held[-1]["calls"]] == ["native_origin_3"]
    assert "call 1 (edit b.py)" in run.results()["native_origin_3"]


def test_stale_workspace_refuses_every_queued_edit(harness):
    run = harness([edit(0, "a.py"), edit(1, "b.py")])
    run.select()
    run.close("REJECTED_CONTRACT")
    # b.py changed outside the batch's own action chain: the base is stale, nothing runs.
    run.binding = {"product_files": {**BINDING["product_files"], "b.py": revision("B = 99\n")},
                   "harness_files": {}}
    content, selected = run.batch.next(lambda *_a, **_k: ("", run.calls), [], tools=[])
    assert selected == [] and "workspace changed" in content
    assert run.batch.pending == [] and run.kinds("native_batch_discarded")
    assert run.selected == ["native_origin_0"]


def test_receipts_name_action_path_and_reason(harness):
    run = harness([edit(0, "a.py"), call(1, "str_replace", path="a.py", old_str="A", new_str="Z"),
                   call(2, "run_tests"), edit(3, "b.py"), call(4, "done")])
    run.select()
    run.close("REJECTED_CONTRACT")
    run.select()
    run.close("APPLIED")
    receipts = run.receipts()
    assert "call 0 edit a.py: REJECTED(reason=RESULT_REJECTED_CONTRACT: old_str not found)" in receipts
    assert ("call 1 str_replace a.py: NOT_RUN(reason=NOT EXECUTED: HELD_AFTER_REJECTION: "
            "call 0 (edit a.py) was not applied; this call edits the same file)") in receipts
    assert "call 2 run_tests: NOT_RUN(" in receipts and "call 4 done: NOT_RUN(" in receipts
    assert "call 3 edit: APPLIED" in receipts
    results = run.results()
    assert set(results) == {"native_origin_1", "native_origin_2", "native_origin_4"}
    assert results["native_origin_1"] == (
        "NOT EXECUTED: str_replace a.py was not run: call 0 (edit a.py) was not applied "
        "[RESULT_REJECTED_CONTRACT: old_str not found]; this call edits the same file. "
        "Re-issue this call once that edit is resolved.")
    assert len(receipts) < 900
    journal = [event for event in run.kinds("native_batch_call_receipt") if event["receipt_status"] == "NOT_RUN"]
    assert {event["tool_call_id"] for event in journal} == set(results)
    assert next(event for event in journal if event["batch_index"] == 1)["receipt_target"] == "a.py"


def test_held_results_pair_with_their_assistant_calls(harness):
    run = harness([edit(0, "a.py"), edit(1, "a.py"), call(2, "done")])
    run.select()
    run.close("REJECTED_CONTRACT")
    messages = []
    assert run.batch.append_unexecuted_tool_results(messages) == 2
    assert [call_["id"] for call_ in messages[0]["tool_calls"]] == ["native_origin_1", "native_origin_2"]
    assert [row["tool_call_id"] for row in messages[1:]] == ["native_origin_1", "native_origin_2"]


def test_all_applied_batch_is_identical_with_the_switch_on_or_off(monkeypatch):
    def run_batch(switch):
        run = Harness(monkeypatch, [edit(0, "a.py"), edit(1, "b.py"), call(2, "run_tests"), call(3, "done")],
                      switch=switch)
        try:
            while run.batch.pending or not run.selected:
                run.select()
                run.close("APPLIED")
            return run.events, run.receipts(), run.results(), run.batch.index
        finally:
            run.finish()

    assert run_batch("on") == run_batch("off")


def test_switch_off_restores_the_old_stop_exactly(harness):
    run = harness([edit(0, "a.py"), edit(1, "b.py"), call(2, "done")], switch="off")
    run.select()
    run.close("REJECTED_CONTRACT")
    assert run.batch.pending == []
    assert not run.kinds("native_batch_calls_held")
    assert [item["id"] for item in run.kinds("native_batch_discarded")[0]["calls"]] == [
        "native_origin_1", "native_origin_2"]
    receipts = run.receipts()
    assert "call 0 edit: REJECTED(reason=RESULT_REJECTED_CONTRACT: old_str not found)" in receipts
    assert ("call 1 edit: NOT_RUN(reason=NOT EXECUTED: BATCH_STOPPED_AFTER_REJECTION: "
            "mutation failed; request a fresh model decision)") in receipts
    assert run.results()["native_origin_1"] == (
        "NOT EXECUTED: call 1 was refused (RESULT_REJECTED_CONTRACT: old_str not found). "
        "Address that refusal before choosing the next action from the current menu.")


def test_switch_is_exact_on_only(monkeypatch):
    for value, want in (("on", True), ("off", False), ("1", False), ("ON", False)):
        monkeypatch.setenv(SWITCH, value)
        assert independent.enabled() is want
    monkeypatch.delenv(SWITCH)
    assert independent.enabled() is False


def test_without_prefix_authority_the_queue_is_untouched(monkeypatch):
    """Only the prefix-authority batch stops after a rejection; this change adds no new stop."""
    run = Harness(monkeypatch, [edit(0, "a.py"), edit(1, "b.py")])
    monkeypatch.setenv("KERNEL_NATIVE_PREFIX_AUTHORITY", "0")
    try:
        run.select()
        run.close("REJECTED_CONTRACT")
        assert [item["id"] for item in run.batch.pending] == ["native_origin_1"]
        assert not run.kinds("native_batch_calls_held")
    finally:
        run.finish()


def test_checkpoint_and_resume_refuse_a_batch_with_rejected_edits(harness):
    from kernel_continuation_restart import WorkerResumeError
    from kernel_native_restart import snapshot

    run = harness([edit(0, "a.py"), edit(1, "b.py")])
    run.select()
    run.close("REJECTED_CONTRACT")
    with pytest.raises(WorkerResumeError):
        snapshot(run.batch)


def test_journal_replay_refuses_held_calls_and_rejected_edits_with_queue(monkeypatch):
    from kernel_continuation_restart import WorkerResumeError
    from kernel_native_restart import replay

    monkeypatch.setenv(SWITCH, "on")
    held = {"kind": "native_batch_calls_held", "event_id": "h", "origin_request_id": "origin", "calls": []}
    with pytest.raises(WorkerResumeError, match="held calls"):
        replay([held])


def test_row6_panel_lists_held_calls(harness):
    from kernel_tokens_row6_runtime import _journal_unexecuted_rows

    run = harness([edit(0, "a.py"), edit(1, "a.py")])
    run.select()
    run.close("REJECTED_CONTRACT")
    runtime = SimpleNamespace(journal=SimpleNamespace(events=[(e["kind"], e) for e in run.events]))
    rows = _journal_unexecuted_rows(runtime)
    assert [(row["tool"], row["path"], row["batch_index"]) for row in rows] == [("edit", "a.py", 1)]


# --- native-prefix replay of a batch that continued past a rejected edit ---------------------------

PAYLOAD_TOOLS = [{"function": {"name": name}} for name in ("edit", "str_replace", "shell", "run_tests", "read", "done")]


def _chain(selected_path="b.py", *, held_event=True, rejected_changed=False, first="edit",
           first_args=None, selected_text="B = 2\n", first_result="REJECTED_CONTRACT",
           first_closure_response="resp"):
    """Journal facts of: call 0 rejected, call 1 held (same file), call 2 selected."""
    origin = "origin"
    calls = [
        call(0, first, **(first_args or {"path": "a.py", "function_source": "A = 2\n"})),
        call(1, "edit", path="a.py", function_source="A = 3\n"),
        call(2, "edit", path=selected_path, function_source=selected_text),
    ]
    events = [{"kind": "native_batch_received", "event_id": "batch", "sequence": 10, "request_id": origin,
               "origin_snapshot_id": "snapshot", "origin_binding": BINDING, "calls": calls,
               "edit_authority_mode": "whole_file"}]
    response = {"event_id": "resp", "response": {"choices": [{"finish_reason": "tool_calls",
                                                                "message": {"tool_calls": calls}}]}}

    def selection(number, sequence):
        return {"kind": "native_batch_action_selected", "event_id": f"sel{number}", "sequence": sequence,
                "request_id": origin, "origin_request_id": origin, "batch_index": number,
                "origin_response_event_id": "resp", "origin_snapshot_id": "snapshot",
                "dispatch_snapshot_id": "snapshot",
                "tool_call": {"id": f"native_{origin}_{number}", "provider_call_id": f"p{number}",
                              "function": calls[number]["function"]}}

    args0 = json.loads(calls[0]["function"]["arguments"])
    records = {}
    events.append(selection(0, 20))
    after = {**BINDING, "product_files": {**BINDING["product_files"], "a.py": revision("A = 2\n")}} \
        if rejected_changed else BINDING
    records["out0"] = {"step_record_id": "s0", "result": first_result, "tool": first,
                       "arguments_hash": argument_hash(args0), "continuation_id": "i1",
                       "before_binding": BINDING, "after_binding": after}
    events.append({"kind": "action_outcome_closed", "event_id": "out0", "sequence": 21,
                   "record": records["out0"]})
    events.append({"kind": "native_batch_action_closed", "event_id": "close0", "sequence": 22,
                   "origin_request_id": origin, "batch_index": 0, "step_record_id": "s0",
                   "tool_call_id": f"native_{origin}_0", "result": first_result,
                   "origin_response_event_id": first_closure_response})
    if held_event:
        events.append({"kind": "native_batch_calls_held", "event_id": "held", "sequence": 23,
                       "origin_request_id": origin, "calls": [{**calls[1], "id": f"native_{origin}_1"}]})
    events.append(selection(2, 30))
    return events, response, calls, records


def _validate(monkeypatch, selected_path="b.py", switch="on", **kwargs):
    import kernel_native_prefix as prefix

    monkeypatch.setenv(SWITCH, switch)
    events, response, calls, records = _chain(selected_path, **kwargs)
    batch = events[0]
    next(e for e in events if e["event_id"] == "sel2")
    texts = {path: text for path, text in FILES.items()}
    messages = [{"role": "user", "content": f"[Working source: {path}]\n{text}"} for path, text in texts.items()]
    payload = {"messages": messages, "tools": PAYLOAD_TOOLS}
    monkeypatch.setattr(prefix, "_origin_delivery", lambda _evidence, _selected: (
        events, batch, response, {"sequence": 1}, payload, True))
    index = {event["event_id"]: event for event in events}
    evidence = SimpleNamespace(
        native_prefix=True, native_consumed=set(),
        event=lambda ref, kind: index.get(ref, {"sequence": 40, "event_id": ref}),
        _closed=lambda ref: (None, records[ref]))
    args = json.loads(calls[2]["function"]["arguments"])
    data = {"native_selected_ref": "sel2", "dispatch_ref": "fence", "request_id": "origin",
            "snapshot_id": "snapshot", "intention_id": "i1", "current_binding": BINDING,
            "tool": "edit", "arguments_hash": argument_hash(args)}
    prefix.validate(evidence, SimpleNamespace(effects={}), data)


def test_prefix_proof_accepts_an_independent_edit_after_a_rejected_one(monkeypatch):
    _validate(monkeypatch)


def test_prefix_proof_refuses_a_later_edit_of_the_rejected_file(monkeypatch):
    with pytest.raises(ContinuationError, match="rejected edit it may depend on"):
        _validate(monkeypatch, selected_path="a.py")


@pytest.mark.parametrize("result", ["UNKNOWN", "NO_EXECUTION_RECEIPT"])
def test_prefix_proof_refuses_an_edit_after_an_unknown_outcome(monkeypatch, result):
    with pytest.raises(ContinuationError, match="queued action follows a rejected edit"):
        _validate(monkeypatch, first_result=result)


def test_prefix_proof_refuses_an_edit_with_a_foreign_prior_closure(monkeypatch):
    with pytest.raises(ContinuationError, match="inert recorded refusal"):
        _validate(monkeypatch, first_closure_response="other-response")


def test_prefix_proof_refuses_a_skipped_call_the_host_never_held(monkeypatch):
    with pytest.raises(ContinuationError, match="missing or duplicate selection"):
        _validate(monkeypatch, held_event=False)


def test_prefix_proof_refuses_a_rejected_edit_that_changed_the_workspace(monkeypatch):
    with pytest.raises(ContinuationError, match="inert recorded refusal"):
        _validate(monkeypatch, rejected_changed=True)


def test_prefix_proof_refuses_a_rejected_non_file_edit_before_an_edit(monkeypatch):
    with pytest.raises(ContinuationError, match="rejected edit it may depend on"):
        _validate(monkeypatch, first="shell", first_args={"command": "make"})


def test_rejected_edit_that_still_moved_the_workspace_holds_every_edit(harness):
    run = harness([edit(0, "a.py"), edit(1, "b.py")])
    run.select()
    moved = {"product_files": {**BINDING["product_files"], "a.py": revision("A = 7\n")}, "harness_files": {}}
    run.batch.action_closed({"step_record_id": "s0", "result": "ERROR", "observation": "write interrupted",
                             "before_binding": BINDING, "after_binding": moved})
    assert run.batch.pending == []
    assert "changed the workspace anyway" in run.results()["native_origin_1"]


def test_prefix_proof_ignores_calls_held_after_the_selection(monkeypatch):
    import kernel_native_prefix as prefix

    batch, selected = {"sequence": 10}, {"sequence": 30}
    events = [{"kind": "native_batch_calls_held", "origin_request_id": "origin", "sequence": 23,
               "calls": [{"id": "native_origin_1"}]},
              {"kind": "native_batch_calls_held", "origin_request_id": "origin", "sequence": 35,
               "calls": [{"id": "native_origin_4"}]},
              {"kind": "native_batch_calls_held", "origin_request_id": "other", "sequence": 24,
               "calls": [{"id": "native_other_2"}]}]
    assert prefix._held_positions(events, "origin", batch, selected) == {1}


# --- review fixes: rejected creates, path identity, NO_OP, switch-off proof ------------------------

def create(index, path, text="def f():\n    return 1\n"):
    return call(index, "file_create", path=path, content=text)


@pytest.mark.parametrize("text", [
    "from .new import f\n", "import pkg.new\n", "x = 'pkg/new.py'\n", "from pkg import NEW\n",
    "from pkg.new import f as g\n"])
def test_rejected_create_holds_a_later_edit_that_mentions_it(harness, text):
    run = harness([create(0, "pkg/new.py"), call(1, "edit", path="pkg/__init__.py", function_source=text),
                   edit(2, "c.py")])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.kinds("native_batch_calls_held")[0]["calls"]] == ["native_origin_1"]
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    assert "refers to the file that edit was meant to change" in run.results()["native_origin_1"]


def test_mention_check_matches_whole_names_only(harness):
    # "newer" and "renew" are different names from the rejected "new"; an unrelated edit still runs.
    run = harness([create(0, "pkg/new.py"),
                   call(1, "edit", path="c.py", function_source="newer = renew(1)\n")])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1"]


def test_every_rejection_constrains_later_calls_including_edits_of_existing_files(harness):
    # The rule is not limited to creates: any rejected edit's file name held in later text holds the call.
    run = harness([edit(0, "a.py"), call(1, "edit", path="b.py", function_source="from a import A\n")])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert run.batch.pending == [] and run.kinds("native_batch_calls_held")


def test_second_rejection_holds_calls_that_mention_the_new_target(harness):
    run = harness([edit(0, "a.py"), edit(1, "b.py"),
                   call(2, "edit", path="c.py", function_source="import b\n")])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1", "native_origin_2"]
    run.select()
    run.close("REJECTED_CONTRACT")
    assert run.batch.pending == []
    assert "call 1 (edit b.py)" in run.results()["native_origin_2"]


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "pkg").mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (tmp_path / name).write_text(FILES[name])
    (tmp_path / "link.py").symlink_to("a.py")
    (tmp_path / "linkdir").symlink_to("pkg")
    (tmp_path / "pkg" / "inner.py").write_text("X = 1\n")
    (tmp_path / "hard.py").hardlink_to(tmp_path / "a.py")
    outside = tmp_path.parent / f"{tmp_path.name}-outside.py"
    outside.write_text("Y = 1\n")
    (tmp_path / "escape.py").symlink_to(outside)
    (tmp_path / "caf\u00e9.py").write_text("Z = 1\n")
    return tmp_path


@pytest.mark.parametrize("alias", [
    "link.py", "hard.py", "A.py", "A.PY", "sub/../a.py", "./a.py", "pkg/../link.py"])
def test_aliases_of_a_rejected_file_are_never_independent(harness, tree, alias):
    run = harness([edit(0, "a.py"), call(1, "edit", path=alias, function_source="Q = 1\n"), edit(2, "c.py")],
                  root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.kinds("native_batch_calls_held")[0]["calls"]] == ["native_origin_1"]
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]


def test_a_symlink_as_the_rejected_target_holds_edits_of_what_it_points_at(harness, tree):
    run = harness([edit(0, "link.py"), edit(1, "a.py"), edit(2, "c.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]


def test_nfd_spelling_of_a_rejected_name_is_the_same_file(harness, tree):
    nfd = "cafe\u0301.py"
    run = harness([edit(0, "caf\u00e9.py"), call(1, "edit", path=nfd, function_source="Q = 1\n"),
                   edit(2, "c.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]


def test_a_path_that_resolves_outside_the_workspace_is_held(harness, tree):
    run = harness([edit(0, "a.py"), call(1, "edit", path="escape.py", function_source="Q = 1\n"),
                   edit(2, "c.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    assert "could not be determined" in run.results()["native_origin_1"]


def test_a_symlinked_directory_resolves_to_the_same_file(harness, tree):
    run = harness([call(0, "edit", path="pkg/inner.py", function_source="X = 2\n"),
                   call(1, "edit", path="linkdir/inner.py", function_source="Q = 1\n"), edit(2, "c.py")],
                  root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]


def test_distinct_real_files_stay_independent_with_a_workspace_root(harness, tree):
    run = harness([edit(0, "a.py"), edit(1, "b.py"), edit(2, "c.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1", "native_origin_2"]


@pytest.mark.parametrize("quoted_path", ["'a.py'", '"a.py"', "`a.py`"])
def test_rejected_quoted_edit_holds_the_same_file(harness, tree, quoted_path):
    run = harness([call(0, "edit", path=quoted_path, function_source="Q = 1\n"),
                   edit(1, "a.py"), edit(2, "c.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    assert "edits the same file" in run.results()["native_origin_1"]


def test_rejected_symlink_holds_mentions_of_the_resolved_target(harness, tree):
    run = harness([edit(0, "link.py"),
                   call(1, "edit", path="b.py", function_source="from a import A\n"),
                   edit(2, "c.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    assert "refers to the file" in run.results()["native_origin_1"]


def test_resolving_dot_dot_after_a_symlink_must_stay_in_the_workspace(harness, tree):
    outside = tree.parent / f"{tree.name}-outside-dir"
    (outside / "nested").mkdir(parents=True)
    (tree / "outside-dir").symlink_to(outside / "nested", target_is_directory=True)
    run = harness([edit(0, "a.py"),
                   call(1, "edit", path="outside-dir/../b.py", function_source="B = 1\n"),
                   edit(2, "c.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    assert "could not be determined" in run.results()["native_origin_1"]


def test_a_new_directory_tree_can_receive_an_independent_create(harness, tree):
    run = harness([edit(0, "a.py"), create(1, "new/pkg/unit.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1"]


@pytest.mark.parametrize("target", ["loop.py", "missing/../loop.py"])
def test_a_symlink_loop_is_an_unprovable_target(harness, tree, target):
    (tree / "loop.py").symlink_to("loop.py")
    run = harness([edit(0, "a.py"), edit(1, target), edit(2, "c.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    assert "could not be determined" in run.results()["native_origin_1"]


@pytest.mark.parametrize("source", ["from .αport import f\n", "from pkg.portable import f\n"])
def test_mention_check_keeps_edits_with_distinct_module_names(harness, source):
    run = harness([create(0, "pkg/port.py"),
                   call(1, "edit", path="c.py", function_source=source)])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1"]


def test_prefix_proof_refuses_a_later_edit_of_a_quoted_rejected_target(monkeypatch):
    with pytest.raises(ContinuationError, match="rejected edit it may depend on"):
        _validate(monkeypatch, selected_path="a.py",
                  first_args={"path": "`a.py`", "function_source": "A = 2\n"})


def test_file_create_preserves_quotes_in_the_literal_filename(harness, tree):
    run = harness([create(0, "'a.py'"), edit(1, "a.py")], root=str(tree))
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1"]


def test_a_str_replace_batch_cannot_use_a_scalar_path_to_prove_independence(harness):
    run = harness([edit(0, "a.py"),
                   call(1, "str_replace", path="b.py", old_str="B", new_str="Q",
                        edits=[{"path": "pkg/other.py", "old_str": "X", "new_str": "Y"}]),
                   edit(2, "c.py")])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_2"]
    assert "could not be determined" in run.results()["native_origin_1"]

@pytest.mark.parametrize("result", ["NO_OP", "RESULT_NO_OP", "NO_OP: old and new text are identical"])
def test_a_no_op_edit_is_a_success_and_never_holds_its_siblings(harness, result):
    run = harness([edit(0, "a.py"), call(1, "str_replace", path="a.py", old_str="A", new_str="Z"),
                   call(2, "run_tests"), edit(3, "b.py")])
    run.select()
    run.close(result)
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1", "native_origin_2", "native_origin_3"]
    assert not run.kinds("native_batch_calls_held") and not run.kinds("native_batch_discarded")
    assert run.batch._rejected_edits == []
    # The receipt says APPLIED, so the batch logic and the receipt agree.
    assert "call 0 edit: APPLIED" in run.receipts()
    assert run.kinds("native_batch_call_receipt")[0]["receipt_status"] == "APPLIED"


@pytest.mark.parametrize("result", ["NO_EXECUTION_RECEIPT", "UNKNOWN"])
def test_an_edit_with_an_unknown_outcome_holds_every_edit(harness, result):
    run = harness([edit(0, "a.py"), edit(1, "b.py")])
    run.select()
    run.close(result)
    assert run.batch.pending == []
    assert "outcome of that edit is unknown" in run.results()["native_origin_1"]


def test_off_prefix_proof_is_the_old_proof_even_for_a_journal_with_a_rejected_edit(monkeypatch):
    # The live engine never produces this journal with the switch off, but the proof must not
    # accept it either: the new branches only exist while the switch is on.
    for held_event in (True, False):
        with pytest.raises(ContinuationError, match="prefix lacks successful bound effect"):
            _validate(monkeypatch, switch="off", held_event=held_event)


def test_prefix_proof_refuses_a_kept_edit_that_mentions_the_rejected_file(monkeypatch):
    with pytest.raises(ContinuationError, match="rejected edit it may depend on"):
        _validate(monkeypatch, selected_text="from a import A\n")


def test_prefix_proof_refuses_a_kept_edit_whose_path_is_a_case_alias(monkeypatch):
    with pytest.raises(ContinuationError, match="rejected edit it may depend on"):
        _validate(monkeypatch, selected_path="A.py")


def test_rejected_package_init_is_named_by_its_package_not_by_dunder_init(harness):
    # Every class text mentions __init__; only the package name should hold a later edit.
    run = harness([call(0, "edit", path="pkg/__init__.py", function_source="x = 1\n"),
                   call(1, "edit", path="c.py", function_source="class C:\n    def __init__(self):\n        pass\n"),
                   call(2, "edit", path="b.py", function_source="from pkg import thing\n")])
    run.select()
    run.close("REJECTED_CONTRACT")
    assert [item["id"] for item in run.batch.pending] == ["native_origin_1"]
    assert [item["id"] for item in run.kinds("native_batch_calls_held")[0]["calls"]] == ["native_origin_2"]


def _record_provider_response(run):
    response = run._emit("response_received", request_id=run.capture.request_id,
                         response={"choices": [{"finish_reason": "tool_calls",
                                                "message": {"tool_calls": run.calls}}]})
    run.capture.selected_response_event_id = response["event_id"]


def _index_batch_events(run):
    from kernel_generated_artifacts import GeneratedArtifactIndex

    index = GeneratedArtifactIndex("run")
    events = [{"kind": "run_started"}, *run.events]
    identities = {event["event_id"]: f"run:{number}"
                  for number, event in enumerate(events[1:], 2)}
    for number, event in enumerate(events, 1):
        row = dict(event, run_id="run", sequence=number, event_id=f"run:{number}",
                   schema="stateframe-audit/1")
        if "origin_response_event_id" in row:
            row["origin_response_event_id"] = identities[row["origin_response_event_id"]]
        index.observe(row)
    return {item["batch_index"]: item["execution_status"]
            for item in index.records.values() if "batch_index" in item}


def test_held_call_has_a_definitive_artifact_execution_status(harness):
    run = harness([edit(0, "a.py"), edit(1, "a.py"), edit(2, "b.py")])
    _record_provider_response(run)
    run.select()
    run.close("REJECTED_CONTRACT")

    assert _index_batch_events(run) == {0: "CLOSED", 1: "NOT_EXECUTED", 2: "NO_EXECUTION_RECEIPT"}


def test_terminal_catalog_records_every_unselected_position_after_multiple_holds(harness):
    run = harness([edit(0, "a.py"), edit(1, "a.py"), edit(2, "b.py"),
                   call(3, "run_tests"), edit(4, "c.py")])
    _record_provider_response(run)
    run.select()
    run.close("REJECTED_CONTRACT")
    run.batch.finish()

    event, = run.kinds("native_batch_unexecuted")
    assert _index_batch_events(run) == {0: "CLOSED", **dict.fromkeys(range(1, 5), "NOT_EXECUTED")}
    assert event["next_index"] == 2


@pytest.mark.parametrize(("prefix", "result"), [("1", "NO_OP"), ("0", "REJECTED_CONTRACT")])
def test_native_replay_keeps_queue_after_nonblocking_edit(harness, monkeypatch, prefix, result):
    from kernel_native_restart import replay, snapshot

    run = harness([edit(0, "a.py"), edit(1, "b.py")])
    monkeypatch.setenv("KERNEL_NATIVE_PREFIX_AUTHORITY", prefix)
    _record_provider_response(run)
    run.select()
    run._emit("action_outcome_closed", record={"step_record_id": "s1", "tool": "edit", "result": result,
                                               "before_binding": BINDING, "after_binding": BINDING})
    run.close(result)
    # Examine the queue replay at the action-closure boundary. Receipt delivery has a separate guard.
    closed_index = next(i for i, event in enumerate(run.events) if event["kind"] == "native_batch_action_closed")
    restored = replay(run.events[:closed_index + 1])
    assert restored["inflight"] is None
    assert restored["pending"] == run.batch.pending
    assert restored["index"] == run.batch.index
    if prefix == "0":
        assert replay(run.events) == snapshot(run.batch)
