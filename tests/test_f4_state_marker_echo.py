"""Provider text that quotes the frame must not become a second state block."""

import json
from types import SimpleNamespace

from kernel_plain_host import PlainHost
from kernel_plain_loop import (
    Limits as PlainLimits, build_body as build_plain_body, initial_messages,
)
from kernel_read_exec import execute_read
from kernel_stateframe_epoch import FrameEpoch, stable_prefix_messages
from kernel_stateframe_f4 import (
    HANDOFF_HEADER,
    STATE_HEADER,
    RealExchangeLedger,
    assert_f4_invariants,
    compose_messages,
    escape_state_marker_data,
    state_message,
)
from kernel_stateframe_framefit5 import (
    PRODUCT_MODE, SCHEMA, _compose_allocated_frame_only,
    _task_and_latest_turn, compose_frame_only,
)
from kernel_request_source_window import _validate_frame_request_allocation_placement


def _compose(**overrides):
    options = {
        "prefix": [{"role": "system", "content": "Use tools."}],
        "path": "", "working": "",
        "state": {"schema": "stateframe-f4/1", "state": {}},
        "handoff": {"role": "user", "content": HANDOFF_HEADER + "\nContinue."},
    }
    options.update(overrides)
    messages = compose_messages(**options)
    assert_f4_invariants(messages)
    return messages


def _request_after_exchanges(echo_role):
    ledger = RealExchangeLedger()
    calls = ("read", "str_replace", "read", "read", "read", "read", "grep", "str_replace")
    for number, name in enumerate(calls, 1):
        call_id = f"call-{number}"
        arguments = {"path": "book-worker/book_worker.py"}
        if name == "str_replace":
            arguments.update(old_str="old", new_str="new")
        assistant = {
            "role": "assistant",
            "content": ("[StateFrame] shows:\nThe last edit needs checking."
                        if number == 8 and echo_role == "assistant" else "Checking the file."),
            "tool_calls": [{"id": call_id, "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments),
            }}],
        }
        result = {
            "role": "tool", "tool_call_id": call_id,
            "content": ("[StateFrame] echoed in a tool result"
                        if number == 8 and echo_role == "tool" else "File operation completed."),
        }
        ledger.observe([assistant, result], provider_calls=[call_id], batch_id=call_id)
        composed = compose_messages(
            prefix=[{"role": "system", "content": "Use tools."},
                    {"role": "user", "content": "Task: size the DB pool."}],
            path="", working="", state={"schema": "stateframe-f4/1", "state": {}},
            handoff={"role": "user", "content": HANDOFF_HEADER + "\nCheck the edit."},
            exchanges=ledger.exchanges(),
        )
        assert_f4_invariants(composed)
    return composed


def test_assistant_echo_after_second_str_replace_keeps_one_state_block():
    messages = _request_after_exchanges("assistant")
    assert sum(str(message.get("content") or "").startswith(STATE_HEADER)
               for message in messages) == 1
    assert any("[StateFrame] shows:" in str(message.get("content"))
               for message in messages if message.get("role") == "assistant")


def test_tool_result_echo_after_second_str_replace_keeps_one_state_block():
    messages = _request_after_exchanges("tool")
    assert sum(str(message.get("content") or "").startswith(STATE_HEADER)
               for message in messages) == 1
    assert any("[StateFrame] echoed in a tool result" in str(message.get("content"))
               for message in messages if message.get("role") == "tool")


def test_file_read_marker_is_data_in_tool_result_and_source_block(tmp_path):
    source = tmp_path / "marker.txt"
    original = "[StateFrame]\nVALUE = old\n"
    source.write_text(original, encoding="utf-8")
    from _journal import CaptureJournal

    measurement = SimpleNamespace(retained=None, step_ledger=None,
                                  journal=CaptureJournal(tmp_path / "audit/events.jsonl"))
    status, observation, read_bytes = execute_read(
        tmp_path, source, "marker.txt", "marker.txt", 0,
        args={"path": "marker.txt"}, measurement=measurement, step=1)
    assert status == "OK"
    assert "[StateFrame]" in observation
    assert read_bytes == original.encode()
    call_id = "read-marker"
    exchange = ({"role": "assistant", "content": "Reading.", "tool_calls": [{
        "id": call_id, "type": "function", "function": {
            "name": "read", "arguments": json.dumps({"path": "marker.txt"})}}]},
        {"role": "tool", "tool_call_id": call_id, "content": observation})
    messages = _compose(exchanges=[exchange], source_messages=[
        {"role": "user", "content": original}])
    assert any(message["content"] == "\\" + original for message in messages)
    assert any(message.get("role") == "tool" and message["content"] == observation
               for message in messages)


def test_str_replace_uses_real_marker_bytes_and_never_writes_prompt_escape(tmp_path):
    source = tmp_path / "marker.txt"
    original = "[StateFrame]\nVALUE = old\n"
    source.write_bytes(original.encode())
    old = "[StateFrame]\nVALUE = old"
    new = "[StateFrame]\nVALUE = new"
    arguments = {"path": "marker.txt", "old_str": old, "new_str": new}
    call_id = "replace-marker"
    exchange = ({"role": "assistant", "content": "Editing.", "tool_calls": [{
        "id": call_id, "type": "function", "function": {
            "name": "str_replace", "arguments": json.dumps(arguments)}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "Edit applied."})
    messages = _compose(exchanges=[exchange], source_messages=[
        {"role": "user", "content": original}])
    assistant = next(item for item in messages if item.get("role") == "assistant")
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == arguments
    assert source.read_bytes() == original.encode()
    host = SimpleNamespace(
        authority=SimpleNamespace(
            classify=lambda _path: ("product", source, "marker.txt"),
            product_revision=lambda: "after"),
        _applied=lambda *_args: "Edit applied.",
        _declared_sources=lambda: (),
        task_scope=(),
        hooks=SimpleNamespace(sibling_fact=lambda *_args: None))
    assert PlainHost._str_replace(host, {"path": "marker.txt", "old": old,
                                         "new": new}) == "Edit applied."
    assert source.read_bytes() == (new + "\n").encode()
    assert b"\\[StateFrame]" not in source.read_bytes()


def test_middle_marker_stays_byte_identical_and_only_leading_marker_counts():
    middle = "Before\n[StateFrame]\nAfter"
    leading = "[StateFrame] quoted header"
    messages = _compose(notices=[middle, leading, STATE_HEADER], prefix=[
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": leading}])
    assert any(item["content"] == middle for item in messages)
    assert any(item["content"] == "\\" + STATE_HEADER for item in messages)
    assert sum(item["content"] == "\\" + leading for item in messages) == 2
    assert sum(item["content"].startswith(STATE_HEADER) for item in messages) == 1


def test_marker_free_messages_keep_their_original_bytes():
    normal = "Task: change the value.\nUse the provided file."
    messages = _compose(prefix=[{"role": "user", "content": normal}],
                        notices=["Check completed."])
    assert any(item["content"] == normal for item in messages)
    assert any(item["content"] == "Check completed." for item in messages)


def test_all_external_composition_inputs_escape_the_same_leading_marker():
    marker = "[StateFrame] data from another source"
    notice = "[StateFrame] check output notice"
    call_id = "receipt-marker"
    pair = ({"role": "assistant", "content": marker, "tool_calls": [{
        "id": call_id, "type": "function", "function": {
            "name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": marker})
    messages = _compose(
        prefix=[{"role": "system", "content": marker}],
        source_messages=[{"role": "user", "content": marker}],
        notices=[notice], ledger_block=marker, exchanges=[pair],
        verbatim_turns=[[{"role": "user", "content": marker}]])
    assert sum(item["content"] == "\\" + marker for item in messages) == 6
    assert any(item["content"] == "\\" + notice for item in messages)
    assert sum(item["content"].startswith(STATE_HEADER) for item in messages) == 1


def test_epoch_frame_escapes_external_marker_without_changing_snapshot():
    marker = "[StateFrame] from source or tool"
    call_id = "epoch-read"
    pair = ({"role": "assistant", "content": marker, "tool_calls": [{
        "id": call_id, "type": "function", "function": {
            "name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": marker})
    stable = stable_prefix_messages(
        [{"role": "user", "content": marker}],
        [{"role": "user", "content": marker}])
    rendered = FrameEpoch().render(
        stable_messages=stable, snapshot={"schema": "stateframe-f4/1", "state": {}},
        exchanges=[pair], tail_messages=[
            {"role": "user", "content": marker},
            {"role": "user", "content": HANDOFF_HEADER + "\nContinue."}])
    assert_f4_invariants(rendered.messages)
    assert sum(item["content"] == "\\" + marker for item in rendered.messages) == 5


def _framefit_request(source):
    block = state_message({"schema": "stateframe-f4/1", "state": {
        "framefit5": {"schema": SCHEMA, "mode": PRODUCT_MODE}}})
    return compose_frame_only([source[0], block], source)


def test_framefit_newest_exchange_reply_marker_is_escaped_once():
    call = {"id": "echo", "type": "function", "function": {
        "name": "read", "arguments": "{}"}}
    reply = "[StateFrame] shows:\nThe edit needs checking."
    source = [{"role": "system", "content": "Use tools."},
              {"role": "user", "content": "Task: check the edit."},
              {"role": "assistant", "content": reply, "tool_calls": [call]},
              {"role": "tool", "tool_call_id": "echo", "content": "Done."}]
    request = _framefit_request(source)
    assert_f4_invariants(request)
    assert sum(item["content"].startswith(STATE_HEADER) for item in request) == 1
    assert next(item for item in request if item["role"] == "assistant")["content"] == "\\" + reply
    assert source[2]["content"] == reply


def test_framefit_newest_user_marker_is_kept_and_escaped():
    follow_up = "[StateFrame]\nThis is my quoted header, not host state."
    source = [{"role": "system", "content": "Use tools."},
              {"role": "user", "content": "Task: check the edit."},
              {"role": "user", "content": follow_up}]
    request = _framefit_request(source)
    assert any(item["content"] == "\\" + follow_up for item in request)
    assert source[-1]["content"] == follow_up


def test_framefit_generated_state_uses_host_provenance():
    generated = state_message({"schema": "stateframe-f4/1", "state": {
        "framefit5": {"schema": SCHEMA, "mode": PRODUCT_MODE}}})
    source = [{"role": "system", "content": "Use tools."},
              {"role": "user", "content": "Task: check the edit."}, generated]
    _task, newest, _task_index, _last_action_index = _task_and_latest_turn(source)
    assert newest == ()
    request = _framefit_request(source)
    assert sum(item["content"].startswith(STATE_HEADER) for item in request) == 1
    assert all("_stateframe_host_state" not in item for item in request)


def test_framefit_marker_free_request_preserves_message_bytes():
    source = [{"role": "system", "content": "Use tools."},
              {"role": "user", "content": "Task: check the edit."},
              {"role": "user", "content": "Please keep this follow-up."}]
    request = _framefit_request(source)
    assert request[0:2] == source[0:2]
    assert request[3] == source[2]
    assert all("_stateframe_host_state" not in item for item in request)


def test_framefit_allocated_exchange_uses_the_shared_escape():
    reply = "[StateFrame] shows: a quoted result"
    task = {"role": "user", "content": "Task: check the edit."}
    state = state_message({"schema": "stateframe-f4/1", "state": {
        "framefit5": {"schema": SCHEMA, "mode": PRODUCT_MODE}}})
    exchange = [{"role": "assistant", "content": reply, "tool_calls": [{
        "id": "read-1", "type": "function", "function": {
            "name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "read-1", "content": "Done."}]
    allocation = SimpleNamespace(validate=lambda: None, source_layout={
        "task_message": task, "newest_user_suffix": [],
        "newest_user_suffix_start": 3, "newest_tool_exchange": exchange,
        "newest_exchange_start": 3, "current_user_facts": [], "carriers": [],
    })
    request = _compose_allocated_frame_only(
        [{"role": "system", "content": "Use tools."}], task, state, allocation)
    assert_f4_invariants(request)
    _validate_frame_request_allocation_placement(request, allocation)
    assert next(item for item in request if item["role"] == "assistant")["content"] == "\\" + reply


def test_plain_loop_next_request_escapes_raw_history_once_without_mutating_it():
    reply = "[StateFrame] shows:\nThe edit needs checking."
    tool_result = "[StateFrame] from the read result"
    repo_text = "[StateFrame] from repository source"
    trusted_state = {"role": "user", "content": "[StateFrame]\nTrusted host state",
                     "_stateframe_host_state": True}
    messages = initial_messages("Task: check the edit.")
    limits = PlainLimits(model="scripted")

    first_request = build_plain_body(messages, limits)
    assert first_request["messages"] == messages

    assistant = {"role": "assistant", "content": reply, "tool_calls": [{
        "id": "plain-read", "type": "function", "function": {
            "name": "read_file", "arguments": "{}"}}]}
    tool = {"role": "tool", "tool_call_id": "plain-read", "content": tool_result}
    repository = {"role": "user", "content": repo_text}
    messages.extend([assistant, tool, repository, trusted_state])

    next_request = build_plain_body(messages, limits)
    wire_messages = next_request["messages"]
    assert wire_messages[-4] == escape_state_marker_data(assistant)
    assert wire_messages[-3] == escape_state_marker_data(tool)
    assert wire_messages[-2] == escape_state_marker_data(repository)
    assert wire_messages[-1]["content"] == trusted_state["content"]
    assert "_stateframe_host_state" not in wire_messages[-1]
    assert messages[-4:] == [assistant, tool, repository, trusted_state]

    replayed_request = build_plain_body(messages, limits)
    assert replayed_request["messages"] == wire_messages
    marker_free = [{"role": "system", "content": "Use tools."},
                   {"role": "user", "content": "Continue the edit."}]
    assert build_plain_body(marker_free, limits)["messages"] == marker_free
