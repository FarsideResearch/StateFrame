"""Minimal final-boundary hooks for the witness and behavior-witness projections."""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

from kernel_gap_switches import any_enabled, emit, truth_enabled
from kernel_gap_witnesses import render_witness_suite, run_witnesses


PRODUCER = "kernel_gap_runtime_hooks"
MAX_BLOCK_CHARS = 3000


def _approx_tokens(value: str) -> int:
    return max(1, len(value.encode("utf-8", errors="replace")) // 4)


def apply_gap_request_hooks(runtime: object, frame: Mapping[str, object],
                            prepared: Sequence[Mapping[str, object]], tools: object,
                            *, request_id: str, provider_request: bool = True,
                            capacity_tokens: int | None = None,
                            model_name: str | None = None) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Project enabled gap facts into the existing request boundary.

    With every switch off, the original sequence is returned unchanged and no
    module is asked to inspect runtime state or emit an event.
    """
    behavior_on = os.environ.get("STATEFRAME_BEHAVIOR_WITNESS", "off").strip().lower() == "on"
    if not provider_request or (not any_enabled() and not behavior_on):
        return prepared if isinstance(prepared, list) else list(prepared), {}
    journal = getattr(runtime, "journal", None)
    revision = str(getattr(runtime, "product_revision", ""))
    blocks: list[str] = []
    audit: dict[str, object] = {"request_id": str(request_id), "truth": []}

    cases = getattr(runtime, "gap_witness_cases", ())
    invoke = getattr(runtime, "gap_witness_invoke", None)
    if truth_enabled("STATEFRAME_GAPS_WITNESSES") and cases and callable(invoke):
        suite = run_witnesses(cases, invoke, revision=revision, journal=journal)
        blocks.append(render_witness_suite(suite))
        audit["truth"].append("witnesses")
    suite = getattr(runtime, "gap_witness_suite", None)
    if truth_enabled("STATEFRAME_GAPS_WITNESSES") and suite is not None:
        blocks.append(render_witness_suite(suite))
        audit["truth"].append("witnesses")

    if behavior_on:
        from kernel_behavior_witness import request_block
        decision = getattr(runtime, "_last_completion_decision", None)
        open_ids = getattr(decision, "needs_work_ids", ())
        block = request_block(runtime, open_ids)
        if block:
            blocks.append(block)
            audit["truth"].append("behavior_witness")

    blocks = [block for block in blocks if block]
    if not blocks:
        return prepared if isinstance(prepared, list) else list(prepared), {}
    content = "\n\n".join(blocks)[:MAX_BLOCK_CHARS]
    available = None if capacity_tokens is None else max(0, int(capacity_tokens))
    if available is not None and _approx_tokens(content) + 16 > available:
        emit(journal, "gaps_runtime_projection_omitted", producer=PRODUCER,
             enabled_value=True, request=str(request_id), reason="capacity",
             projected_tokens=_approx_tokens(content), available_tokens=available)
        return list(prepared), {**audit, "omitted": "capacity"}
    outgoing = [dict(message) for message in prepared]
    outgoing.append({"role": "user", "content": content})
    emit(journal, "gaps_runtime_projection", producer=PRODUCER, enabled_value=True,
         request=str(request_id), truth_count=len(audit["truth"]),
         guidance=False, projected_tokens=_approx_tokens(content))
    return outgoing, audit


__all__ = ["PRODUCER", "apply_gap_request_hooks"]
