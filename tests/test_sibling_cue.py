"""Default-off sibling-convention cue behavior and owner resolution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import kernel_sibling_cue as sibling_cue
from test_working_set_cutover import hook as hook


def _tool_call(call_id: str, name: str, arguments: dict[str, object]) -> dict[str, object]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _transcript(root: Path, source_paths: tuple[str, ...] = ("pkg/widget.py",), *, failure: str | None = None):
    messages: list[dict[str, object]] = []
    for index, relative in enumerate(source_paths):
        call_id = f"read-{index}"
        source = (root / relative).read_text(encoding="utf-8")
        messages.extend((
            {"role": "assistant", "tool_calls": [_tool_call(call_id, "read", {"path": relative})]},
            {"role": "tool", "tool_call_id": call_id,
             "content": f"[read page] path={relative} revision=current\n{source}"},
        ))
    if failure is not None:
        call_id = "tests-1"
        messages.extend((
            {"role": "assistant", "tool_calls": [_tool_call(call_id, "run_tests", {})]},
            {"role": "tool", "tool_call_id": call_id, "content": failure},
        ))
    return messages


def _widget_source() -> str:
    return (
        "class Widget:\n"
        "    def __init__(self):\n"
        "        self.value = 1\n"
        "\n"
        "    def fail(self):\n"
        "        return self.missing()\n"
        "\n"
        "    def sibling(self):\n"
        "        return self.value\n"
    )


def _write_widget(root: Path) -> int:
    path = root / "pkg" / "widget.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    source = _widget_source()
    path.write_text(source, encoding="utf-8")
    return source.splitlines().index("        return self.missing()") + 1


def _traceback(root: Path, line: int) -> str:
    return (
        "Traceback (most recent call last):\n"
        f'  File "{root / "tests" / "test_widget.py"}", line 12, in test_widget\n'
        f'  File "{root / "pkg" / "widget.py"}", line {line}, in fail\n'
        "AttributeError: 'Widget' object has no attribute 'missing'\n"
    )


def _framefit5_state_message(task: str = "Task: Repair the class.") -> dict[str, object]:
    from kernel_stateframe_framefit5 import PRODUCT_MODE, SCHEMA, STATE_HEADER

    frame = {
        "schema": SCHEMA,
        "mode": PRODUCT_MODE,
        "task": {"sha256": hashlib.sha256(task.encode("utf-8")).hexdigest()},
        "action_ledger": {"reads": [], "edits": [], "unclassified_actions": []},
        "read_facts": [],
        "applied_edits": [],
        "last_verdict": {"line": "NO GATE RAN", "status": None},
        "open_sites": [],
        "open_work": {"next_site_available": False, "open_edit_site_count": 0},
    }
    return {
        "role": "user",
        "content": STATE_HEADER + "\n" + json.dumps({"state": {"framefit5": frame}}),
    }


def _runtime(root: Path, step: int = 0, product_edits: int = 0):
    owner = SimpleNamespace(root=root, current_step=step, product_edits=product_edits)
    return SimpleNamespace(owner=owner, frame_continuation={})


def _round(runtime, messages, *, ceiling=10_000, token_counter=lambda _body: 1,
           enabled_value=True, before_exchange=False):
    return sibling_cue.append_cue(
        runtime, messages, [], token_counter=token_counter, ceiling=ceiling,
        enabled_value=enabled_value, before_exchange=before_exchange,
    )


def test_trigger_waits_for_two_no_edit_rounds_and_resets_after_applied_edit(tmp_path):
    line = _write_widget(tmp_path)
    messages = _transcript(tmp_path, failure=_traceback(tmp_path, line))
    runtime = _runtime(tmp_path, step=10)

    unchanged, rendered = _round(runtime, messages)
    assert unchanged is messages and not rendered
    runtime.owner.current_step = 11
    unchanged, rendered = _round(runtime, messages)
    assert unchanged is messages and not rendered
    assert runtime._sibling_cue_state["classes"]["pkg/widget.py::Widget"]["no_edit_rounds"] == 1

    runtime.owner.current_step = 12
    runtime.owner.product_edits = 1
    unchanged, rendered = _round(runtime, messages)
    assert unchanged is messages and not rendered
    assert runtime._sibling_cue_state["classes"]["pkg/widget.py::Widget"]["no_edit_rounds"] == 0

    runtime.owner.current_step = 13
    unchanged, rendered = _round(runtime, messages)
    assert unchanged is messages and not rendered
    runtime.owner.current_step = 14
    updated, rendered = _round(runtime, messages)
    assert rendered
    assert updated[-1]["role"] == "user"
    assert updated[-1]["content"] == (
        "Convention evidence from Widget.sibling at pkg/widget.py:8:\n"
        "    def sibling(self):\n"
        "        return self.value\n"
    )


def test_owner_resolution_uses_newest_product_traceback_frame(tmp_path):
    line = _write_widget(tmp_path)
    messages = _transcript(tmp_path, failure=_traceback(tmp_path, line))

    assert sibling_cue.resolve_owner(messages, tmp_path) == sibling_cue.OwnerClass(
        "Widget", "pkg/widget.py", "fail",
    )


def test_owner_resolution_supports_pytest_short_traceback_for_ordinary_errors(tmp_path):
    line = _write_widget(tmp_path)
    messages = _transcript(
        tmp_path,
        failure=f"pkg/widget.py:{line}: AssertionError: unexpected value",
    )

    assert sibling_cue.resolve_owner(messages, tmp_path) == sibling_cue.OwnerClass(
        "Widget", "pkg/widget.py", "fail",
    )


def test_owner_resolution_supports_pytest_short_traceback_for_non_error_exception(tmp_path):
    line = _write_widget(tmp_path)
    messages = _transcript(
        tmp_path,
        failure=f"pkg/widget.py:{line}: StopIteration",
    )

    assert sibling_cue.resolve_owner(messages, tmp_path) == sibling_cue.OwnerClass(
        "Widget", "pkg/widget.py", "fail",
    )


def test_owner_resolution_uses_missing_method_class_from_read_page(tmp_path):
    _write_widget(tmp_path)
    messages = _transcript(
        tmp_path,
        failure="AttributeError: 'Widget' object has no attribute 'missing'",
    )

    assert sibling_cue.resolve_owner(messages, tmp_path) == sibling_cue.OwnerClass(
        "Widget", "pkg/widget.py", "missing",
    )


def test_missing_method_owner_survives_fitted_failure_without_product_frame(tmp_path):
    _write_widget(tmp_path)
    failure_only = _transcript(
        tmp_path, (), failure=(
            "Traceback (most recent call last):\n"
            f'  File "{tmp_path / "tests" / "test_widget.py"}", line 12, in test_widget\n'
            "AttributeError: 'Widget' object has no attribute 'missing'\n"
        ),
    )
    owner_read = _transcript(tmp_path)
    runtime = _runtime(tmp_path, step=0)

    unchanged, rendered = _round(runtime, failure_only)
    assert unchanged is failure_only and not rendered
    assert runtime._sibling_cue_state["pending_owner"] == {
        "name": "Widget", "path": None, "target_method": "missing",
    }

    runtime.owner.current_step = 1
    unchanged, rendered = _round(runtime, owner_read)
    assert unchanged is owner_read and not rendered
    assert runtime._sibling_cue_state["classes"]["pkg/widget.py::Widget"]["engaged"] is True

    runtime.owner.current_step = 2
    unchanged, rendered = _round(runtime, owner_read)
    assert unchanged is owner_read and not rendered
    runtime.owner.current_step = 3
    updated, rendered = _round(runtime, owner_read)

    assert rendered
    assert "Convention evidence from Widget.fail" in str(updated[-1].get("content", ""))


def test_owner_resolution_suppresses_ambiguous_missing_method_class(tmp_path):
    first = tmp_path / "pkg" / "first.py"
    second = tmp_path / "pkg" / "second.py"
    first.parent.mkdir(parents=True)
    first.write_text("class Widget:\n    def one(self):\n        return 1\n", encoding="utf-8")
    second.write_text("class Widget:\n    def two(self):\n        return 2\n", encoding="utf-8")
    messages = _transcript(
        tmp_path, ("pkg/first.py", "pkg/second.py"),
        failure="AttributeError: 'Widget' object has no attribute 'missing'",
    )

    assert sibling_cue.resolve_owner(messages, tmp_path) is None


def test_traceback_outside_product_tree_has_no_owner(tmp_path):
    line = _write_widget(tmp_path)
    messages = _transcript(tmp_path, failure=(
        "Traceback (most recent call last):\n"
        f'  File "{tmp_path / "tests" / "test_widget.py"}", line 1, in test_widget\n'
        "AssertionError: failed\n"
    ))
    assert line > 0

    assert sibling_cue.resolve_owner(messages, tmp_path) is None


def test_failure_owner_survives_a_later_fitted_read_without_the_failure(tmp_path):
    line = _write_widget(tmp_path)
    failure_only = _transcript(tmp_path, (), failure=_traceback(tmp_path, line))
    owner_read = _transcript(tmp_path)
    runtime = _runtime(tmp_path, step=0)

    unchanged, rendered = _round(runtime, failure_only)
    assert unchanged is failure_only and not rendered
    assert runtime._sibling_cue_state["pending_owner"] == {
        "name": "Widget", "path": "pkg/widget.py", "target_method": "fail",
    }

    runtime.owner.current_step = 1
    unchanged, rendered = _round(runtime, owner_read)
    assert unchanged is owner_read and not rendered
    assert runtime._sibling_cue_state["classes"]["pkg/widget.py::Widget"]["engaged"] is True
    runtime.owner.current_step = 2
    unchanged, rendered = _round(runtime, owner_read)
    assert unchanged is owner_read and not rendered
    runtime.owner.current_step = 3
    updated, rendered = _round(runtime, owner_read)

    assert rendered
    assert "Convention evidence from Widget.sibling" in str(updated[-1].get("content", ""))


def test_sibling_selection_skips_private_dunder_target_and_overlong_methods():
    long_body = "".join("        pass\n" for _ in range(60))
    source = (
        "class Example:\n"
        "    def __init__(self):\n"
        "        pass\n"
        "\n"
        "    def _private(self):\n"
        "        pass\n"
        "\n"
        "    def target(self):\n"
        "        pass\n"
        "\n"
        "    def overlong(self):\n"
        + long_body
        + "\n"
        "    @staticmethod\n"
        "    def available():\n"
        "        return 7\n"
    )

    selected = sibling_cue.select_sibling(source, "Example", "target")

    assert selected is not None
    assert selected.name == "available"
    assert selected.line == source.splitlines().index("    @staticmethod") + 1
    assert selected.source == "    @staticmethod\n    def available():\n        return 7\n"


def test_cue_is_emitted_once_per_class_per_run(tmp_path):
    line = _write_widget(tmp_path)
    messages = _transcript(tmp_path, failure=_traceback(tmp_path, line))
    runtime = _runtime(tmp_path, step=0)
    _round(runtime, messages)
    runtime.owner.current_step = 1
    _round(runtime, messages)
    runtime.owner.current_step = 2
    updated, rendered = _round(runtime, messages)
    assert rendered

    runtime.owner.current_step = 3
    repeated, rendered = _round(runtime, updated)
    assert not rendered
    assert sum("Convention evidence from Widget." in str(message.get("content", ""))
               for message in repeated) == 1


def test_framefit_cue_is_inserted_before_the_newest_tool_exchange(tmp_path):
    line = _write_widget(tmp_path)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Task: Repair the class."},
        {"role": "user", "content": (
            f"[Current source: pkg/widget.py]\n{_widget_source()}"
        )},
        {"role": "assistant", "tool_calls": [_tool_call("check-1", "run_tests", {})]},
        {"role": "tool", "tool_call_id": "check-1",
         "content": _traceback(tmp_path, line)},
        {"role": "user", "content": "[WIRE VOLATILE TAIL]"},
    ]
    runtime = _runtime(tmp_path, step=0)
    _round(runtime, messages, before_exchange=True)
    runtime.owner.current_step = 1
    _round(runtime, messages, before_exchange=True)
    runtime.owner.current_step = 2

    updated, rendered = _round(runtime, messages, before_exchange=True)

    assert rendered
    assert updated[3]["content"].startswith("Convention evidence from Widget.sibling")
    assert updated[4]["role"] == "assistant"
    assert updated[-1] == messages[-1]


def test_framefit_cue_before_tool_exchange_passes_final_validator(tmp_path):
    from kernel_stateframe_framefit5 import validate_product_request

    line = _write_widget(tmp_path)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Task: Repair the class."},
        _framefit5_state_message(),
        {"role": "user", "content": f"[Current source: pkg/widget.py]\n{_widget_source()}"},
        {"role": "assistant", "tool_calls": [_tool_call("test-1", "run_tests", {})]},
        {"role": "tool", "tool_call_id": "test-1",
         "content": _traceback(tmp_path, line)},
        {"role": "user", "content": "[WIRE VOLATILE TAIL]"},
    ]
    runtime = _runtime(tmp_path, step=0)
    runtime.stateframe_framefit_mode = "on"
    runtime._active_capture = None
    runtime._framefit_action_context = {"ledger": {"rows": []}}
    for step in range(2):
        runtime.owner.current_step = step
        _round(runtime, messages, before_exchange=True)
    runtime.owner.current_step = 2

    draft, rendered = _round(runtime, messages, before_exchange=True)
    assert rendered
    assert any("Convention evidence from Widget.sibling" in str(message.get("content", ""))
               for message in draft)

    validate_product_request(draft, runtime, tools=[])

    assert sum("Convention evidence from Widget.sibling" in str(message.get("content", ""))
               for message in draft) == 1


def test_framefit_cue_passes_the_final_product_validator(tmp_path):
    from kernel_stateframe_framefit5 import (
        PRODUCT_MODE,
        SCHEMA,
        STATE_HEADER,
        validate_product_request,
    )

    line = _write_widget(tmp_path)
    task = "Task: Repair the widget."
    frame = {
        "schema": SCHEMA,
        "mode": PRODUCT_MODE,
        "task": {"sha256": hashlib.sha256(task.encode("utf-8")).hexdigest()},
        "action_ledger": {"reads": [], "edits": [], "unclassified_actions": []},
        "read_facts": [],
        "applied_edits": [],
        "last_verdict": {"line": "NO GATE RAN", "status": None},
        "open_sites": [],
        "open_work": {"next_site_available": False, "open_edit_site_count": 0},
    }
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": task},
        {"role": "user", "content": STATE_HEADER + "\n" + json.dumps({"state": {"framefit5": frame}})},
        {"role": "user", "content": f"[Current source: pkg/widget.py]\n{_widget_source()}"},
        {"role": "assistant", "tool_calls": [_tool_call("test-1", "run_tests", {})]},
        {"role": "tool", "tool_call_id": "test-1", "content": _traceback(tmp_path, line)},
        {"role": "user", "content": "[WIRE VOLATILE TAIL]"},
    ]
    runtime = _runtime(tmp_path, step=0)
    runtime.stateframe_framefit_mode = "on"
    runtime._active_capture = None
    runtime._framefit_action_context = {"ledger": {"rows": []}}

    validate_product_request(messages, runtime, tools=[])
    for step in range(2):
        runtime.owner.current_step = step
        _round(runtime, messages, before_exchange=True)
    runtime.owner.current_step = 2
    updated, rendered = _round(runtime, messages, before_exchange=True)

    assert rendered
    validate_product_request(updated, runtime, tools=[])


def test_framefit_send_time_candidate_rebuild_keeps_the_fired_cue(tmp_path, monkeypatch):
    from kernel_request_candidate import render_candidate
    from kernel_stateframe_framefit5 import validate_product_request

    line = _write_widget(tmp_path)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Task: Repair the class."},
        _framefit5_state_message(),
        {"role": "user", "content": f"[Current source: pkg/widget.py]\n{_widget_source()}"},
        {"role": "assistant", "tool_calls": [_tool_call("test-1", "run_tests", {})]},
        {"role": "tool", "tool_call_id": "test-1", "content": _traceback(tmp_path, line)},
        {"role": "user", "content": "[WIRE VOLATILE TAIL]"},
    ]
    runtime = _runtime(tmp_path, step=0)
    runtime.stateframe_framefit_mode = "on"
    runtime._request_source_closure = {}
    monkeypatch.setattr(
        "kernel_frame_source_snapshot.frame_source_snapshot",
        lambda *_args, **_kwargs: {},
    )
    for step in range(2):
        runtime.owner.current_step = step
        _round(runtime, messages, before_exchange=True)
    runtime.owner.current_step = 2
    draft, rendered = _round(runtime, messages, before_exchange=True)
    assert rendered

    # This is the FrameFit5 candidate reconstruction used at qualification time,
    # after the runtime's draft has already passed product validation.
    capture = SimpleNamespace(
        _framefit5_semantic_messages=messages,
        _framefit5_task_message=messages[1],
        request_action_contract=None,
        owner_presentation=None,
    )
    body = render_candidate(capture, runtime, {"messages": draft, "tools": []})

    cue_messages = [message for message in body["messages"]
                    if str(message.get("content", "")).startswith(
                        "Convention evidence from Widget.sibling")]
    assert len(cue_messages) == 1
    assert cue_messages[0]["_request_budget_section"] == "optional"
    validate_product_request(body["messages"], runtime, tools=[])
    assert runtime._sibling_cue_state["classes"]["pkg/widget.py::Widget"]["fired"] is True


def test_partial_read_before_owner_class_does_not_engage_cue(tmp_path):
    source = "".join(f"# prelude {line}\n" for line in range(1, 8)) + _widget_source()
    path = tmp_path / "pkg" / "widget.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    owner_line = source.splitlines().index("        return self.missing()") + 1
    first_lines = "\n".join(source.splitlines()[:5]) + "\n"
    partial = [
        {"role": "assistant", "tool_calls": [
            _tool_call("read-short", "read", {"path": "pkg/widget.py", "line": 1, "end_line": 5}),
        ]},
        {"role": "tool", "tool_call_id": "read-short", "content": (
            "[read page] path=pkg/widget.py revision=current lines=1-6/15 "
            "requested=lines:1-5 effective=lines:1-6@0:12 clip=none chars=60 bytes=60 "
            "truncated=false decoded_with_replacement=false\n" + first_lines
        )},
        {"role": "assistant", "tool_calls": [_tool_call("test-short", "run_tests", {})]},
        {"role": "tool", "tool_call_id": "test-short",
         "content": _traceback(tmp_path, owner_line)},
    ]
    assert "class Widget" not in first_lines
    runtime = _runtime(tmp_path, step=0)

    _round(runtime, partial)
    runtime.owner.current_step = 1
    _round(runtime, partial)
    runtime.owner.current_step = 2
    updated, rendered = _round(runtime, partial)

    assert not rendered
    assert updated is partial
    assert runtime._sibling_cue_state["classes"]["pkg/widget.py::Widget"]["engaged"] is False


def test_cue_is_omitted_when_it_does_not_fit_then_can_fit_later(tmp_path):
    line = _write_widget(tmp_path)
    messages = _transcript(tmp_path, failure=_traceback(tmp_path, line))
    runtime = _runtime(tmp_path, step=0)
    _round(runtime, messages)
    runtime.owner.current_step = 1
    _round(runtime, messages)
    runtime.owner.current_step = 2

    unchanged, rendered = _round(
        runtime, messages, ceiling=1, token_counter=lambda _body: 2,
    )
    assert unchanged is messages and not rendered
    assert runtime._sibling_cue_state["classes"]["pkg/widget.py::Widget"]["fired"] is False

    updated, rendered = _round(runtime, messages, ceiling=2, token_counter=lambda _body: 2)
    assert rendered and "Convention evidence from Widget.sibling" in updated[-1]["content"]


def test_final_working_set_fit_omits_sibling_cue_instead_of_stopping(
        hook, tmp_path, monkeypatch):  # noqa: F811 -- injected pytest fixture
    import copy
    from types import SimpleNamespace

    import kernel_working_set_live as working_set_live
    from kernel_working_set_live import prepare_live
    from kernel_working_set_prepare import Measurement

    _run, capture, runtime, original_body = hook
    base_body = copy.deepcopy(original_body)
    state_index = next(index for index, message in enumerate(base_body["messages"])
                       if str(message.get("content", "")).startswith("[StateFrame]\n"))
    base_body["messages"][state_index] = _framefit5_state_message("Task: fix")
    system = next(message for message in base_body["messages"]
                  if message.get("role") == "system")
    system["content"] = ""
    target_without_cue = 39_479
    system["content"] = "x" * (target_without_cue - len(json.dumps(base_body).encode()))
    assert len(json.dumps(base_body).encode()) == target_without_cue
    from kernel_measurement import _without_private_message_keys

    def cue_delta(padding: int) -> tuple[int, dict[str, object]]:
        source = (
            "class Widget:\n"
            "    def fail(self):\n"
            "        return self.missing()\n\n"
            "    def sibling(self):\n"
            f"        return '{'x' * padding}'\n"
        )
        selected = sibling_cue.select_sibling(source, "Widget", "fail")
        assert selected is not None
        message = {
            "role": "user",
            "content": (f"Convention evidence from Widget.{selected.name} at "
                        f"pkg/widget.py:{selected.line}:\n{selected.source}"),
            "_request_budget_section": "optional",
        }
        candidate = copy.deepcopy(base_body)
        candidate["messages"].insert(-1, message)
        return (len(json.dumps(_without_private_message_keys(candidate)).encode())
                - target_without_cue), candidate

    low, high = 0, 3_500
    cued_body = None
    while low <= high:
        middle = (low + high) // 2
        delta, candidate = cue_delta(middle)
        if delta == 3_412:
            cued_body = candidate
            break
        if delta < 3_412:
            low = middle + 1
        else:
            high = middle - 1
    assert cued_body is not None
    assert len(json.dumps(_without_private_message_keys(cued_body)).encode()) == 42_891

    import kernel_endpoint_size
    import kernel_request_budget
    endpoint_size = kernel_endpoint_size.resolve_endpoint_size(
        {kernel_endpoint_size.CONTEXT_ENV: "32768"},
    )
    monkeypatch.setattr(kernel_endpoint_size, "ENDPOINT_SIZE", endpoint_size)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_CONTEXT_TOKENS",
                        endpoint_size.context_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_PROMPT_TOKEN_BUDGET",
                        endpoint_size.prompt_budget)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_THINKING_BUDGET_TOKENS",
                        endpoint_size.thinking_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_SAFETY_HEADROOM_TOKENS",
                        endpoint_size.safety_tokens)
    capture._capacity_retry_limits = SimpleNamespace(
        max_request_bytes=41_013, max_prompt_tokens=endpoint_size.prompt_budget,
    )
    from dataclasses import replace as replace_dataclass
    from kernel_working_set_prepare import Blocked, PreparedCandidate, prepare_candidate
    from kernel_working_set_snapshot import freeze_preparation
    from kernel_working_set_stop import ReasonCode

    def freeze(body):
        snapshot = freeze_preparation(
            body, runtime, request_id="hook", byte_cap=41_013,
            prompt_limit=endpoint_size.prompt_budget,
        )
        return replace_dataclass(
            snapshot,
            context_limit=endpoint_size.context_tokens,
            output_reserve=endpoint_size.thinking_tokens,
            safety_reserve=endpoint_size.safety_tokens,
        )

    def measured_fit(_wire):
        return Measurement(12_000, 12_000, "tokenize")
    over_cap = prepare_candidate(freeze(cued_body), measure=measured_fit)
    assert isinstance(over_cap, Blocked)
    assert over_cap.reason is ReasonCode.FLOOR_INFEASIBLE
    fits_without_cue = prepare_candidate(freeze(base_body), measure=measured_fit)
    assert isinstance(fits_without_cue, PreparedCandidate)
    assert fits_without_cue.total_bytes <= 41_013

    monkeypatch.setattr(
        working_set_live, "live_measure",
        lambda _meter: lambda _wire: Measurement(12_000, 12_000, "tokenize"),
    )
    fitted_body, prepared = prepare_live(
        capture, runtime, cued_body, dialect="llama.cpp", reasoning_mode="on",
    )

    assert prepared.cap == 41_013
    assert len(prepared.wire) <= 41_013
    assert prepared.total_bytes == fits_without_cue.total_bytes
    assert not any(str(message.get("content", "")).startswith(
        "Convention evidence from Widget.sibling") for message in fitted_body["messages"])


def test_final_working_set_fit_omits_sibling_cue_that_exceeds_token_budget(
        hook, monkeypatch):  # noqa: F811 -- injected pytest fixture
    import copy
    from types import SimpleNamespace

    import kernel_endpoint_size
    import kernel_request_budget
    import kernel_working_set_live as working_set_live
    from kernel_working_set_live import prepare_live
    from kernel_working_set_prepare import Measurement

    _run, capture, runtime, original_body = hook
    body = copy.deepcopy(original_body)
    body["messages"].insert(-1, {
        "role": "user",
        "content": "Convention evidence from Widget.sibling at pkg/widget.py:5:\n"
                   "    def sibling(self):\n        return 42",
        "_request_budget_section": "optional",
    })

    endpoint_size = kernel_endpoint_size.resolve_endpoint_size(
        {kernel_endpoint_size.CONTEXT_ENV: "32768"},
    )
    monkeypatch.setattr(kernel_endpoint_size, "ENDPOINT_SIZE", endpoint_size)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_CONTEXT_TOKENS",
                        endpoint_size.context_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_PROMPT_TOKEN_BUDGET",
                        endpoint_size.prompt_budget)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_THINKING_BUDGET_TOKENS",
                        endpoint_size.thinking_tokens)
    monkeypatch.setattr(kernel_request_budget, "ENDPOINT_SAFETY_HEADROOM_TOKENS",
                        endpoint_size.safety_tokens)
    capture._capacity_retry_limits = SimpleNamespace(
        max_request_bytes=41_013, max_prompt_tokens=endpoint_size.prompt_budget,
    )
    assert endpoint_size.prompt_budget == 16_672
    assert 16_624 <= endpoint_size.prompt_budget < 16_977
    assert len(json.dumps(body).encode()) < capture._capacity_retry_limits.max_request_bytes

    measured = []

    def calibrated_measure(_meter):
        def measure(wire):
            candidate = json.loads(wire)
            has_cue = any(
                str(message.get("content", "")).startswith("Convention evidence from ")
                for message in candidate["messages"]
            )
            tokens = 16_977 if has_cue else 16_624
            measured.append((has_cue, tokens))
            return Measurement(tokens, 0, "calibrated_bytes")
        return measure

    monkeypatch.setattr(working_set_live, "live_measure", calibrated_measure)

    fitted_body, prepared = prepare_live(
        capture, runtime, body, dialect="llama.cpp", reasoning_mode="on",
    )

    assert measured == [(True, 16_977), (False, 16_624)]
    assert prepared.measurement.prompt_tokens == 16_624
    assert prepared.cap == 41_013 and len(prepared.wire) <= prepared.cap
    assert not any(str(message.get("content", "")).startswith(
        "Convention evidence from Widget.sibling") for message in fitted_body["messages"])


def test_invalid_switch_value_raises_value_error():
    with pytest.raises(ValueError, match="STATEFRAME_SIBLING_CUE"):
        sibling_cue.mode({sibling_cue.MODE_ENV: "sometimes"})


def test_switch_is_registered_as_default_off_and_user_settable():
    from stateframe import runner
    from kernel_protocol_spec import _SWITCH_REFS

    assert runner.OPT_IN_SWITCHES[sibling_cue.MODE_ENV] == ("off", "on")
    spec = next(row for row in _SWITCH_REFS if row.name == sibling_cue.MODE_ENV)
    assert spec.values == ("off", "on") and spec.default == "off"


def test_sibling_cue_off_matches_base_provider_wire(tmp_path, tmp_path_factory):
    import os
    import subprocess
    import sys

    from tools.front_door_notice import expected_current_request
    from tools.pinned_tree import pinned_tree

    historical = pinned_tree("6e3b096cf3059f759138a88f7fdf46acd3d75baa", tmp_path_factory)
    published = pinned_tree("3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f", tmp_path_factory)
    current = Path(__file__).resolve().parents[1]
    relative_profile = Path("src/stateframe/profiles/r2hc3.json")
    relative_registry = Path("src/stateframe/engine/switch-registry.json")
    profile = json.loads((historical / relative_profile).read_bytes())
    switches = profile["switches"]
    historical_registry = set(json.loads((historical / relative_registry).read_bytes())["switches"])
    assert sibling_cue.MODE_ENV not in historical_registry
    assert sibling_cue.MODE_ENV not in switches
    retired = {
        "STATEFRAME_GAPS_FAILURE_CARDS": "on",
        "STATEFRAME_GAPS_GUIDANCE_MODELS": "",
        "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE": "on",
        "STATEFRAME_GAPS_NAVIGATION": "on",
        "STATEFRAME_GAPS_SURFACE_COVERAGE": "on",
    }
    for tree in (published, current):
        registry = set(json.loads((tree / relative_registry).read_bytes())["switches"])
        assert sibling_cue.MODE_ENV in registry
        unavailable = switches.keys() & (historical_registry - registry)
        assert {name: switches[name] for name in unavailable} == retired
    for name in retired:
        del switches[name]
    shared_profile = tmp_path / "historical-profile-for-published-and-current.json"
    shared_profile.write_text(json.dumps(profile), encoding="utf-8")

    task = "Fix the pricing code so the tests pass."
    driver = "\n".join((
        "import json, sys",
        "from pathlib import Path",
        "import pytest",
        "from test_request_determinism import EXAMPLES, _run_scripted_example",
        "patch = pytest.MonkeyPatch()",
        f"assert EXAMPLES['discount_bug'] == {task!r}",
        "options = {'profile': Path(sys.argv[3])} if len(sys.argv) > 3 else {}",
        "hashes, _requests, _events = _run_scripted_example(",
        "    patch, 'discount_bug', EXAMPLES['discount_bug'], Path(sys.argv[1]), **options)",
        "Path(sys.argv[2]).write_text(json.dumps(hashes), encoding='utf-8')",
    ))

    def capture(tree: Path, name: str, *, explicit_off: bool, stable_tool_head: str | None,
                final_cache_layout: str | None) -> tuple[list[bytes], bytes]:
        work = tmp_path / name
        work.mkdir()
        destination = work / "hashes.json"
        environment = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("STATEFRAME_", "KERNEL_", "DS_", "REACT_", "PILOT_", "UNIT_PLAN_"))
            and key != "SF_TEST_PARITY_BASELINE"
        }
        environment["PYTHONPATH"] = os.pathsep.join((
            str(tree / "src"), str(tree / "src" / "stateframe" / "engine"),
            str(tree / "tests"),
        ))
        environment["STATEFRAME_HOME"] = str(work / "stateframe-home")
        if explicit_off:
            environment[sibling_cue.MODE_ENV] = "off"
        for switch, value in (("STATEFRAME_STABLE_TOOL_HEAD", stable_tool_head),
                              ("STATEFRAME_FINAL_CACHE_LAYOUT", final_cache_layout)):
            if value is not None:
                environment[switch] = value
        command = [sys.executable, "-c", driver, str(work), str(destination)]
        if tree != historical:
            environment["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
            command.append(str(shared_profile))
        result = subprocess.run(
            command, cwd=tree, env=environment, capture_output=True, text=True, timeout=600, check=False,
        )
        assert result.returncode == 0, result.stderr + result.stdout
        run = work / "run"
        wires = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
        assert len(wires) == 4
        assert [hashlib.sha256(body).hexdigest() for body in wires] == json.loads(destination.read_bytes())
        summary = json.loads((run / "summary.json").read_bytes())
        assert summary["exit_code"] == 0 and summary["succeeded"] is True
        assert summary["engine_result"] == "SUBMITTED"
        assert summary["provider_sends"] == len(wires)
        assert summary["tests_after"]["passed"] is True
        assert summary["files_changed"] == ["shop/pricing.py"]
        return wires, (run / "workspace/shop/pricing.py").read_bytes()

    # Every tree here ships the same wire-switch defaults, so no call overrides them.
    # Historical feature absence and current default-off are separate full-wire
    # controls. Between releases the only expected change is the task notice.
    published_off, published_edit = capture(published, "published-off", explicit_off=True,
        stable_tool_head=None, final_cache_layout=None)
    current_off, current_edit = capture(current, "current-off", explicit_off=True,
        stable_tool_head=None, final_cache_layout=None)
    current_absent, current_absent_edit = capture(current, "current-absent", explicit_off=False,
        stable_tool_head=None, final_cache_layout=None)
    historical_off, historical_edit = capture(historical, "historical-off", explicit_off=True,
        stable_tool_head=None, final_cache_layout=None)
    historical_absent, historical_absent_edit = capture(historical, "historical-absent", explicit_off=False,
        stable_tool_head=None, final_cache_layout=None)

    assert historical_absent == historical_off
    assert current_absent == current_off
    assert current_off == [expected_current_request(body, task) for body in published_off]
    assert historical_edit == historical_absent_edit == published_edit == current_edit == current_absent_edit
