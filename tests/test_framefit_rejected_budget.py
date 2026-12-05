"""An over-capacity frame can be refused before it needs a source closure."""

import json
from copy import deepcopy
from types import SimpleNamespace

from kernel_request_budget import (
    ENDPOINT_PROMPT_TOKEN_BUDGET,
    HOST_CONTRACT_LIMIT,
    MODE_ENV,
    apply_runtime_budget,
)
from kernel_request_diet import RequestTokenMeter
from kernel_stateframe_framefit5 import PRODUCT_MODE
from kernel_stateframe_runtime import StateFrameRuntime


def test_targetless_frame_reports_the_original_capacity_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_OWNER_FIRST_ALLOC", "on")
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    prompt_tokens = ENDPOINT_PROMPT_TOKEN_BUDGET + 1
    events = []
    capture = SimpleNamespace(
        request_id="targetless-frame",
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))),
        request_source_final_delivery={"stale": True},
    )
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.owner = SimpleNamespace(root=tmp_path, task_row={})
    runtime.declared_environment = {MODE_ENV: "on"}
    runtime.stateframe_framefit_mode = "on"
    runtime._idealpath_owner = None
    runtime.pass_gates_vector = None
    runtime._request_token_meter = RequestTokenMeter(
        lambda _content: prompt_tokens, template_overhead_tokens=0,
    )
    messages = [
        {"role": "system", "content": "Follow the task instructions."},
        {"role": "user", "content": "Task: Create a small Python module."},
        {"role": "user", "content": "[StateFrame]\n" + json.dumps({
            "state": {"framefit5": {"mode": PRODUCT_MODE}},
        })},
    ]
    original = deepcopy(messages)

    assert apply_runtime_budget(runtime, capture, messages, []) == (original, [])
    assert messages == original
    assert capture.request_source_final_delivery is None
    assert capture.request_budget_exceeded is True
    assert capture.request_budget_contract_status == HOST_CONTRACT_LIMIT
    receipt = capture.request_budget_final_wire
    assert receipt["status"] == HOST_CONTRACT_LIMIT
    assert "source_delivery" not in receipt
    assert receipt["request_bytes"] <= receipt["max_request_bytes"]
    assert receipt["measured_prompt_tokens"] == prompt_tokens
    assert receipt["host_limit"]["max_prompt_tokens"] == ENDPOINT_PROMPT_TOKEN_BUDGET
    budget_event, = (fields for kind, fields in events if kind == "request_budget_final_wire")
    assert budget_event["reason"] == HOST_CONTRACT_LIMIT
    assert budget_event["host_limit"] == receipt["host_limit"]
