"""The task promise for a whole run: no main request loses the user's task."""
import hashlib
import re

from kernel_completion_owner import validate_json_schema

TASK_PAGE = re.compile(r'read\(path="(@stateframe-task-[0-9a-f]{64})"\)')
_HEAD = 200  # far less than the engine keeps inline, far more than two tasks share by chance


def _tools(request):
    return {tool["function"]["name"]: tool["function"] for tool in request.get("tools") or ()}


def assert_task_in_every_main_request(requests, task, *, host_notes_paged=False):
    """Each request that carries the agent's menu holds the whole task, or a page of it can be read.

    A page handle only counts when it is the page of this task and the same request offers a
    ``read`` that accepts it.

    ``host_notes_paged`` is only for a run whose window is so small that the engine pages the task
    message with the host's notes still in it. No request lets us recompute that digest, so the
    message must then open with this task and name one page for the whole run. Remaining limit: in
    such a run, a handle that is wrong from the first request on is not caught.
    """
    main = [request for request in requests if "done" in _tools(request)]
    assert main, "the run sent no main request"
    task = task.strip()
    # The handle is the digest of what is paged: the task text, or the whole task message.
    pages = {"@stateframe-task-" + hashlib.sha256((prefix + task).encode()).hexdigest()
             for prefix in ("", "Task: ")}
    run_page = None
    for number, request in enumerate(main, 1):
        # A tool reply that happens to quote the task is not the task being carried.
        contents = [str(row.get("content") or "") for row in request["messages"] if row.get("role") != "tool"]
        if any(task in content for content in contents):
            continue
        carriers = [(handle, content) for content in contents for handle in TASK_PAGE.findall(content)]
        assert carriers, f"main request {number} holds neither the whole task nor a task page handle"
        for handle, content in carriers:
            assert handle in pages or (host_notes_paged and task[:_HEAD] in content), (
                f"main request {number} names the page of another task")
            assert run_page in (None, handle), f"main request {number} names another page than the ones before it"
            run_page = handle
        read = _tools(request).get("read")
        assert read is not None, f"main request {number} names a task page but offers no read"
        assert not validate_json_schema(read["parameters"], {"path": run_page}), (
            f"main request {number} offers a read that refuses its own task page")
