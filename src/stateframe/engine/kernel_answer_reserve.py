"""Answer-room reserve for the provider thinking budget (STATEFRAME_ANSWER_RESERVE, default off).

Problem: hero/react requests went out with reasoning_budget_tokens=-1 (unlimited) and max_tokens equal to the
slot window minus prompt. The model could spend the whole window thinking and return empty output (finish=length).
Fix: keep answer room. The thinking budget is capped at max_tokens minus a reserve sized to the call type. This is
not a fixed thinking cap: finite budgets that already fit are never touched, and thinking off (0) is never touched.

Applied once, at the llama.cpp final wire seam (kernel_final_wire_allocation._finalize_provider_request_body).
The helper only edits scalar keys in place. It never copies messages, so it stays O(tools) on large bodies.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping

from kernel_edit_tool_names import is_edit_tool

SWITCH = "STATEFRAME_ANSWER_RESERVE"
AUTHORING_RESERVE = 12_000
TOOL_RESERVE = 4_096
FLOOR_BUDGET = 2_048
BUDGET_KEY = "reasoning_budget_tokens"


def answer_reserve_on() -> bool:
    """Only the exact value "on" enables the reserve; anything else is the shipped default (off)."""
    return os.environ.get(SWITCH) == "on"


def _tool_name(tool: object) -> object:
    if not isinstance(tool, Mapping):
        return None
    function = tool.get("function")
    if isinstance(function, Mapping):
        return function.get("name")
    return tool.get("name")


def _offers_write_tool(tools: object) -> bool:
    if not isinstance(tools, list):
        return False
    return any(is_edit_tool(_tool_name(tool)) for tool in tools)


def apply_answer_reserve(body: MutableMapping[str, object], *, journal: object = None,
                         request_id: str | None = None) -> MutableMapping[str, object]:
    """Cap an unbounded or oversized thinking budget so answer room survives. Mutates body in place."""
    if not answer_reserve_on():
        return body
    maximum = body.get("max_tokens")
    if type(maximum) is not int or maximum <= 0:
        return body
    raw = body.get(BUDGET_KEY, -1)
    if raw is None:
        raw = -1
    if type(raw) is not int:
        return body
    if raw == 0:
        return body
    authoring = _offers_write_tool(body.get("tools"))
    reserve = AUTHORING_RESERVE if authoring else TOOL_RESERVE
    call_type = "authoring" if authoring else "tool"
    budget = maximum - reserve
    if raw >= 0 and raw <= budget:
        return body
    if budget < FLOOR_BUDGET:
        target = FLOOR_BUDGET if raw < 0 else min(FLOOR_BUDGET, raw)
        if journal is not None:
            journal.emit("answer_reserve_floor", producer="kernel_answer_reserve", request_id=request_id,
                         max_tokens=maximum, reserve=reserve, call_type=call_type,
                         reasoning_budget=target)
    else:
        target = budget
    if target == raw:
        return body
    body[BUDGET_KEY] = target
    if journal is not None:
        journal.emit("answer_reserve_applied", producer="kernel_answer_reserve", request_id=request_id,
                     max_tokens=maximum, reserve=reserve, reasoning_budget=target, call_type=call_type)
    return body
