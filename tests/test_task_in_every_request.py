"""The whole-run task check itself fails on each way a request can lose the task."""
import hashlib

import pytest

from _task_in_requests import assert_task_in_every_main_request

_TASK = "Fix the discount.\nKeep zero-percent purchases unchanged."


def _handle(carried):
    return f'See the rest with read(path="@stateframe-task-{hashlib.sha256(carried.encode()).hexdigest()}")'


_HANDLE = _handle(_TASK)


def _request(content, tools=("read", "done")):
    schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    return {"messages": [{"role": "user", "content": content}],
            "tools": [{"type": "function", "function": {"name": name, "parameters": schema}}
                      for name in tools]}


def test_whole_task_or_readable_page_satisfies_every_main_request():
    side_call = {"messages": [{"role": "user", "content": "judge this"}]}
    whole = _request("Task: " + _TASK)
    for paged in (_HANDLE, _handle("Task: " + _TASK)):
        assert_task_in_every_main_request([whole, side_call, _request("Task: Fix\n" + paged)], _TASK)


@pytest.mark.parametrize("later,message", [
    (_request("Task: Fix the discount."), "neither the whole task nor a task page"),
    (_request("Task: Fix\n" + _HANDLE, tools=("done",)), "offers no read"),
    (_request("Task: Fix\n" + _handle("Another task.")), "page of another task"),
], ids=["truncated-later", "page-without-read", "page-of-another-task"])
def test_a_later_request_without_the_task_is_caught(later, message):
    with pytest.raises(AssertionError, match=message):
        assert_task_in_every_main_request([_request("Task: " + _TASK), later], _TASK)


def test_page_that_also_holds_host_notes_must_stay_the_same_page():
    task = "Keep every caller working. " * 40
    first = _request(f"Task: {task[:500]}\n" + _handle(f"Task: {task}\n\nhost notes"))
    assert_task_in_every_main_request([first, first], task, host_notes_paged=True)
    # Every other run must name the exact page, also when the start of the task is there.
    with pytest.raises(AssertionError, match="main request 1 names the page of another task"):
        assert_task_in_every_main_request([first, first], task)
    swapped = _request(f"Task: {task[:500]}\n" + _handle("stale"))
    with pytest.raises(AssertionError, match="main request 2 names another page"):
        assert_task_in_every_main_request([first, swapped], task, host_notes_paged=True)


def test_task_quoted_only_by_a_tool_reply_does_not_count():
    request = _request("working")
    request["messages"].append({"role": "tool", "content": _TASK})
    with pytest.raises(AssertionError, match="neither the whole task"):
        assert_task_in_every_main_request([request], _TASK)
