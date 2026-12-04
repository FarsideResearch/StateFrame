"""D11 read-first e2e: a large attach must still give a sendable turn 1 under the real request budget.

rf3 regression (12-02): a 40 KB attach block, all protected user sections, made turn 1 96114 B against
max_request_bytes 82026 -> request_budget_exceeded -> BLOCKED with no product edit.
"""
from __future__ import annotations

import json
import sys

import pytest

import kernel_design_call
import kernel_read_first_phase as phase
import kernel_request_budget as krb
from kernel_request_budget import FREE_STAGE, HARD_MAX_REQUEST_BYTES, apply_budget

BLOCKED = "required_request_sections_exceed_max_request_bytes"


def _webhook_sized_repo(root):
    """~60 KB of product modules plus tests: bigger than the old 40 KB block that blocked rf3."""
    (root / "svc").mkdir()
    (root / "svc/__init__.py").write_text("")
    for i in range(12):
        body = "".join(f"def handler_{i}_{j}(event):\n    return event.get('k{j}')\n\n" for j in range(90))
        (root / f"svc/mod{i}.py").write_text(f"from svc.mod{max(i - 1, 0)} import *\n\n{body}")
    (root / "tests").mkdir()
    (root / "tests/test_svc.py").write_text("from svc.mod3 import handler_3_1\n\n"
                                            "def test_h():\n    assert handler_3_1({'k1': 2}) == 3\n")
    return root


def _tools(target_bytes=19_300):
    """A tool schema surface the size the live run carried (19321 B, 21 tools)."""
    tools, i = [], 0
    while len(json.dumps(tools).encode()) < target_bytes:
        tools.append({"type": "function", "function": {
            "name": f"tool_{i}", "description": "d" * 800,
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}})
        i += 1
    return tools


def _turn_one(block):
    return {"model": "m", "max_tokens": 24_000, "tools": _tools(), "messages": [
        {"role": "system", "content": "s" * 14_000},
        {"role": "user", "content": "Task: " + "issue text " * 300},
        {"role": "user", "content": block},
        {"role": "user", "content": "[DESIGN NOTES] " + "clause prose " * 850},   # ~11 KB, a large design note
    ]}


def _decision(block):
    reasons = []
    decision = apply_budget(_turn_one(block), stage=FREE_STAGE,
                            emit=lambda *a, **k: reasons.append(k.get("reason")))
    return decision, reasons


def test_large_attach_still_gives_a_sendable_turn_one(tmp_path):
    root = _webhook_sized_repo(tmp_path)
    built = phase.build({"public_check_paths": ["tests/test_svc.py"]}, root, "Fix handler_3_1 in svc/mod3.py",
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "attach"}, python=sys.executable)
    assert built is not None, "a large repo must degrade to outlines, not skip"
    assert len(built.block.encode()) <= phase.block_cap({})
    assert "=== svc/mod3.py (module," in built.block          # the issue-named module stays full text
    decision, reasons = _decision(built.block)
    assert decision.reason != BLOCKED and BLOCKED not in reasons
    assert decision.after_request_bytes <= HARD_MAX_REQUEST_BYTES


def test_uncapped_block_reproduces_the_rf3_block(tmp_path, monkeypatch):
    """Guard on the guard: without degraders the old uncapped block is unsendable in this same harness."""
    root = _webhook_sized_repo(tmp_path)
    built = phase.build({"public_check_paths": ["tests/test_svc.py"]}, root, "Fix handler_3_1 in svc/mod3.py",
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "attach",
                                 phase.SHARE_ENV: "1"}, python=sys.executable,
                        request_ceiling=10 ** 9)
    monkeypatch.setattr(krb, "_DEGRADERS", [])
    decision, reasons = _decision(built.block)
    assert decision.reason == BLOCKED or BLOCKED in reasons


def _live_turn_one(block, note_bytes=15_000):
    """Live 12-02 shape: read-first block + design note + 19.3 KB tools + evidence section."""
    note = kernel_design_call.message("clause prose " * (note_bytes // 13))
    return {"model": "m", "max_tokens": 24_000, "tools": _tools(), "messages": [
        {"role": "system", "content": "s" * 14_000},
        {"role": "user", "content": "Task: " + "issue text " * 300},
        {"role": "user", "content": block},
        note,
        {"role": "user", "content": "[EVIDENCE PIN] " + "e" * 6_000},
    ]}


def _live_block(tmp_path, share="0.45"):
    """A block above the default share but within the request ceiling, ladder built at the real ceiling."""
    root = _webhook_sized_repo(tmp_path)
    built = phase.build({"public_check_paths": ["tests/test_svc.py"]}, root, "Fix handler_3_1 in svc/mod3.py",
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "attach", phase.SHARE_ENV: share},
                        python=sys.executable)
    assert built is not None
    return built.block


def _apply(body):
    events = []
    # live run kept all 21 tools (registered tools are protected); mimic with a wide tool cap
    budget = krb.StageRequestBudget(stage=FREE_STAGE, max_tools=40, max_schema_bytes=24_576,
                                    max_request_bytes=HARD_MAX_REQUEST_BYTES)
    decision = apply_budget(body, stage=FREE_STAGE, budget=budget,
                            emit=lambda kind, **f: events.append((kind, f)))
    return decision, events


def test_live_turn_one_degrades_read_first_instead_of_blocking(tmp_path):
    block = _live_block(tmp_path)
    body = _live_turn_one(block)
    assert krb._wire_bytes(body) > HARD_MAX_REQUEST_BYTES
    decision, events = _apply(body)
    assert decision.reason != "budget_exceeded"
    assert decision.after_request_bytes <= HARD_MAX_REQUEST_BYTES
    kept = [m for m in body["messages"] if str(m.get("content", "")).startswith(phase.MARKER)]
    assert len(kept) == 1 and len(kept[0]["content"]) < len(block)
    assert any(kind == "request_budget_degraded" for kind, _ in events)
    assert any(str(m.get("content", "")).startswith(kernel_design_call.NOTE_PREFIX) for m in body["messages"])


def test_design_note_dropped_when_smallest_rung_is_not_enough(tmp_path):
    block = _live_block(tmp_path)
    body = _live_turn_one(block, note_bytes=15_000)
    body["messages"].append({"role": "user", "content": "[EVIDENCE PIN 2] " + "e" * 24_000})
    decision, _ = _apply(body)
    assert decision.reason != "budget_exceeded"
    assert "degraded:design_note" in decision.dropped_sections
    assert not any(str(m.get("content", "")).startswith(kernel_design_call.NOTE_PREFIX)
                   for m in body["messages"])
    assert decision.after_request_bytes <= HARD_MAX_REQUEST_BYTES


def test_still_blocks_when_nothing_helps(tmp_path):
    block = _live_block(tmp_path)
    body = _live_turn_one(block)
    body["messages"].append({"role": "user", "content": "[EVIDENCE PIN 3] " + "e" * 120_000})
    decision, events = _apply(body)
    assert decision.reason == "budget_exceeded"
    assert any(f.get("reason") == BLOCKED for _, f in events)


def test_tools_form_turn_one_shrinks_injected_reads_instead_of_blocking(tmp_path):
    """Regression: the earlier default tools form, 95 KB turn 1 -> BLOCKED at send 3, 0 edits.
    Injected read results shrink (full -> outline -> stub, largest first); no call is left dangling."""
    root = _webhook_sized_repo(tmp_path)
    built = phase.build({"public_check_paths": ["tests/test_svc.py"]}, root, "Fix handler_3_1 in svc/mod3.py",
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "tools", phase.SHARE_ENV: "0.45"},
                        python=sys.executable)
    assert built is not None and built.form == "tools"
    messages = [{"role": "system", "content": "s" * 14_000},
                {"role": "user", "content": "Task: " + "issue text " * 300}]
    phase.insert(messages, built)
    messages += [kernel_design_call.message("clause prose " * 1_150),
                 {"role": "user", "content": "[EVIDENCE PIN] " + "e" * 6_000}]
    body = {"model": "m", "max_tokens": 24_000, "tools": _tools(), "messages": messages}
    assert krb._wire_bytes(body) > HARD_MAX_REQUEST_BYTES
    calls = len(built.turns[0]["tool_calls"])
    decision, events = _apply(body)
    assert decision.reason != "budget_exceeded"
    assert decision.after_request_bytes <= HARD_MAX_REQUEST_BYTES
    tool_rows = [m for m in body["messages"] if m.get("role") == "tool"]
    assert len(tool_rows) == calls                       # shrunk, never dropped
    assert any(kind == "request_budget_degraded" and f.get("degrader") == "read_first" for kind, f in events)
    assert any(str(m.get("content", "")).startswith(kernel_design_call.NOTE_PREFIX) for m in body["messages"])


def test_largest_message_degrades_first(monkeypatch):
    monkeypatch.setattr(krb, "_DEGRADERS", [])
    krb.register_degrader("t", 1, lambda m: {**m, "content": "x"} if m.get("content") != "x" else m)
    messages = [{"role": "user", "content": "a" * 10}, {"role": "user", "content": "b" * 100}]
    assert krb._try_degrade(messages)[0] == "t"
    assert messages[0]["content"] == "a" * 10 and messages[1]["content"] == "x"
