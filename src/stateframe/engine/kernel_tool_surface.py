"""Opt-in, host-signalled gating for rarely used frame capabilities.

The default is deliberately inert: ``apply`` returns the exact input list and
the budget guidance remains enabled.  When enabled, a capability is retained
only when its host-owned signal is present.  Signals are structured runtime
facts; this module never searches messages or task text for them.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from contextvars import ContextVar


MODE_ENV = "STATEFRAME_TOOL_SURFACE"
OBLIGATIONS_GUIDANCE_GATE_ENV = "STATEFRAME_OBLIGATIONS_GUIDANCE_GATE"

# The mapping is the policy boundary: a capability names the structured host
# condition that makes it useful in the current frame.  Other tools pass
# through unchanged, including tools already gated by their own organ.
TOOL_SIGNALS = {
    "read_ticket": "ticket_needed",
    "dispute": "requirements_dispute",
    "restore_candidate": "candidate_recovery_available",
}
HOST_SIGNALS = frozenset(TOOL_SIGNALS.values())

SPEC_TASK_OBLIGATIONS: ContextVar[bool | None] = ContextVar(
    "spec_task_obligations", default=None,
)


def spec_obligations_dispatchable(
        runtime: object | None = None, environ: Mapping[str, str] | None = None,
) -> bool:
    """Use the run's effective setting, which also accounts for task applicability."""
    configured = getattr(runtime, "stateframe_spec_obligations_mode", None)
    if configured is not None:
        return configured == "on"
    if environ is None and (active := SPEC_TASK_OBLIGATIONS.get()) is not None:
        return active
    env = os.environ if environ is None else environ
    if str(env.get("STATEFRAME_SPEC_OBLIGATIONS", "")).strip().lower() in {"", "off", "0", "false"}:
        return False
    from kernel_spec_obligations import enabled as spec_enabled

    return spec_enabled(env)


def spec_obligations_guidance_enabled() -> bool:
    """Follow the effective ledger setting unless comparing historical request prose."""
    mode = os.environ.get(OBLIGATIONS_GUIDANCE_GATE_ENV, "on").strip().lower()
    if mode not in {"off", "on"}:
        raise ValueError(f"{OBLIGATIONS_GUIDANCE_GATE_ENV} must be off or on")
    return mode == "off" or spec_obligations_dispatchable()


# The native dispatch chain and its always-installed runtime operations.
_CORE_ROUTES = frozenset({
    "authored_check", "dependency_fact", "done", "edit", "file_create", "file_delete",
    "file_list", "file_move", "grep", "insert_before", "list_files", "predict",
    "probe", "read", "read_check_receipt", "recall", "replace_module", "reproduce",
    "restore_candidate", "run_tests", "str_replace", "work",
    "localize", "localization_frontier", "outline", "references", "where_defined", "who_calls",
})
_RUNTIME_ROUTES = {
    "registry_lookup": "project_registries",
    "continuation_detour": "continuation",
    "continuation_reobserve": "continuation",
    "working_set": "working_sets",
    "recall_generated_artifact": "generated",
    "recall_evidence": "retained",
    "work_update": "decision_state",
    "note_update": "decision_state",
    "note_retrieve": "decision_state",
    "launch_job": "job_watch",
    "job_status": "job_watch",
    "job_output": "job_watch",
    "job_kill": "job_watch",
    "subframe_blocked": "_unit_policy",
}
_IDEALPATH_ROUTES = frozenset({
    "question_gate", "requirement_table", "abstain", "backtrack", "typed_check_spec",
    "localization_alternative", "typed_test_writer", "contrastive_check",
})


def composed_dispatchable(name: str, runtime: object) -> bool:
    """Resolve a native tool against installed routes, independent of turn authority."""
    if name in _CORE_ROUTES or name in getattr(runtime, "_composed_dispatch_decoys", ()):
        return True
    if name == "obligations":
        return spec_obligations_dispatchable(runtime)
    if name in {"shell", "parallel", "dispute_check"}:
        return runner_dispatchable(name, runtime=runtime)
    if name in {"read_ticket", "dispute"}:
        return getattr(runtime, "stateframe_requirements_ledger_mode", "off") == "on"
    if name in {"edit_source", "rewrite_source"}:
        from kernel_edit_protocol_switch import handles_enabled
        return handles_enabled()
    if name == "decide":
        return (getattr(runtime, "decisive_factor", None) is not None
                or os.environ.get("STATEFRAME_DECISIVE_FACTOR", "off").strip().lower() == "on")
    if name == "mutate":
        return os.environ.get("STATEFRAME_MUTATIONS", "off") in {"prebuilt", "authored"}
    if name == "job":
        from kernel_frame_diet import enabled as frame_diet_enabled
        return getattr(runtime, "job_watch", None) is not None and frame_diet_enabled()
    if name in _IDEALPATH_ROUTES:
        owner = runtime._idealpath_owner()
        return owner is not None and (name != "contrastive_check" or owner.stage == "S3")
    from kernel_agent_tools import service as agent_tools_service
    host = agent_tools_service()
    if host is not None and name in host.names:
        return True
    attribute = _RUNTIME_ROUTES.get(name)
    if attribute is not None:
        return getattr(runtime, attribute, None) is not None
    if getattr(runtime, "figure_it_out_enabled", False):
        from kernel_figure_it_out import is_operator
        return is_operator(name)
    return False


def _switch() -> bool:
    value = os.environ.get(MODE_ENV, "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value == "on"


def enabled() -> bool:
    return _switch()


def budget_guidance_enabled() -> bool:
    """Whether the legacy response-budget guidance belongs in the prompt."""
    return not enabled()


def _field(value: object, key: str, default: object = None) -> object:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _status(value: object) -> str:
    for key in ("underlying_status", "status", "result", "result_class"):
        candidate = _field(value, key, "")
        if candidate:
            return str(candidate).upper()
    return ""


def _sequence(value: object) -> tuple[object, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return ()


def _has_current_dispute(runtime: object) -> bool:
    """Derive the dispute signal from structured host admissions only."""
    ledger = getattr(runtime, "requirements_ledger", None)
    if not isinstance(ledger, Mapping):
        return False
    checks = {
        str(_field(row, "id", "")): row
        for row in _sequence(ledger.get("checks", ()))
        if _field(row, "id", "")
    }
    decisions = {
        str(_field(row, "check_id", "")): row
        for row in _sequence(getattr(runtime, "requirements_admissions", ()))
        if _field(row, "check_id", "")
    }
    receipts = (
        *tuple(getattr(runtime, "host_check_receipts", ()) or ()),
        *tuple(getattr(runtime, "host_repair_check_receipts", ()) or ()),
    )
    # Freshness: a receipt bound to a snapshot other than the current host
    # closure snapshot is stale evidence and cannot keep a dispute visible
    # (a repair COUNTEREXAMPLE listed after a later PASS would otherwise win).
    current_snapshot = getattr(runtime, "host_closure_snapshot", None)
    if current_snapshot:
        from kernel_obligation_assess import _identity
        current_identity = _identity(current_snapshot)

        def _fresh(receipt: object) -> bool:
            snap = _field(receipt, "snapshot_digest", None) or _field(receipt, "snapshot", None)
            return not snap or _identity(snap) == current_identity

        receipts = tuple(receipt for receipt in receipts if _fresh(receipt))
    latest = {
        str(_field(receipt, "check_id", "")): receipt
        for receipt in receipts if _field(receipt, "check_id", "")
    }
    for receipt in latest.values():
        if _status(receipt) != "COUNTEREXAMPLE":
            continue
        check_id = str(_field(receipt, "check_id", ""))
        check = checks.get(check_id, {})
        admission = decisions.get(check_id, _field(check, "admission", {}))
        if str(_field(admission, "tier", "")).upper() == "GATING":
            return True
    return False


def signals_for(runtime: object | None = None) -> frozenset[str]:
    """Return explicit host signals plus the current structured dispute signal."""
    if runtime is None:
        return frozenset()
    raw = getattr(runtime, "_tool_surface_signals", ())
    signals = {str(signal) for signal in raw if str(signal) in HOST_SIGNALS}
    if _has_current_dispute(runtime):
        signals.add("requirements_dispute")
    if runtime is not None:
        try:
            from kernel_candidate_preservation import restore_available
            if restore_available(runtime):
                signals.add("candidate_recovery_available")
        except (ImportError, TypeError, ValueError):
            pass
    return frozenset(signals)


def note_signal(runtime: object, signal: str, *, reason: str = "") -> bool:
    """Record one host-owned signal; return whether it changed runtime state."""
    if signal not in HOST_SIGNALS:
        raise ValueError(f"unknown {MODE_ENV} signal: {signal}")
    if not enabled():
        return False
    current = set(getattr(runtime, "_tool_surface_signals", ()) or ())
    if signal in current:
        return False
    current.add(signal)
    setattr(runtime, "_tool_surface_signals", current)
    journal = getattr(runtime, "journal", None)
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit("tool_surface_signal", producer="kernel_tool_surface",
             signal=signal, reason=str(reason)[:200], dispatch=False)
    return True


def tool_allowed(name: str, *, runtime: object | None = None,
                 signals: object | None = None) -> bool:
    """Return whether a named capability is available in this frame."""
    if not enabled():
        return True
    required = TOOL_SIGNALS.get(name)
    if required is None:
        return True
    active = (signals_for(runtime) if signals is None else
              frozenset(str(signal) for signal in signals))
    return required in active


def runner_dispatchable(name: str, *, runtime: object | None = None) -> bool:
    """The runner's name-level dispatch-branch conditions, in ONE place (earlier run review5).

    ``probes/react_repair.py`` routes a tool call to an execution branch only when
    this holds; otherwise it falls through to UNKNOWN_TOOL.  The green-lock menu
    authority consumes the same predicate, so it never offers an undispatchable tool.
    """
    if name == "obligations":
        return spec_obligations_dispatchable(runtime)
    from kernel_agent_tools import service as agent_tools_service
    from kernel_agent_schemas import OBSERVATION_NAMES
    from kernel_git_commit import registered_names
    host = agent_tools_service()
    if name == "parallel":
        import sys
        return any(
            module is not None and module.available() and module.writable_workspace()
            for module in (sys.modules.get("kernel_parallel"),
                           sys.modules.get("stateframe.engine.kernel_parallel"))
        )
    if name in OBSERVATION_NAMES or name in registered_names() or (host is not None and name in host.custom):
        return host is not None and host.offered(name)
    if name == "shell":
        from kernel_shell_tool import service
        shell = service()
        return shell is not None and shell.settings.shell != "off"
    if name in {"read_ticket", "dispute"}:
        return (getattr(runtime, "stateframe_requirements_ledger_mode", "off") == "on"
                and tool_allowed(name, runtime=runtime))
    if name == "dispute_check":
        return (getattr(runtime, "stateframe_host_closure_mode", "off") == "on"
                or getattr(runtime, "stateframe_test_integrity_mode", "off") == "on")
    if name == "restore_candidate":
        try:
            from kernel_candidate_preservation import restore_available
            return bool(runtime is not None and restore_available(runtime))
        except (ImportError, TypeError, ValueError):
            return False
    return True


def dispatch_admissible(name: str, *, runtime: object | None = None,
                        signals: object | None = None) -> bool:
    """Share receipt, capability, and runner availability across menus and dispatch."""
    from kernel_continuation_evidence import has_execution_receipt_contract
    if name == "file_create" and new_files_forbidden(runtime):
        return False
    return (has_execution_receipt_contract(name)
            and runner_dispatchable(name, runtime=runtime)
            and tool_allowed(name, runtime=runtime, signals=signals))


def new_files_forbidden(runtime: object | None) -> bool:
    """True only when the task row EXPLICITLY forbids new product files (allow_new_files is False).

    The harness captures a created file only when the row allows new files, so a
    file_create on a forbidding row would be silently dropped from the candidate. Tool and capture contract must
    agree: such a row never offers or admits file_create. An absent key is not a prohibition.
    """
    owner = getattr(runtime, "owner", None) if runtime is not None else None
    row = getattr(owner, "task_row", None)
    if not isinstance(row, Mapping):
        row = getattr(runtime, "task_row", None)
    return isinstance(row, Mapping) and row.get("allow_new_files") is False


def _tool_name(tool: object) -> str:
    if not isinstance(tool, Mapping):
        return ""
    function = tool.get("function", {})
    return str(function.get("name", "")) if isinstance(function, Mapping) else ""


def apply(tools: object, *, runtime: object | None = None,
          signals: object | None = None) -> object:
    """Filter the menu without mutating schemas or changing their order."""
    if not enabled() or not isinstance(tools, list):
        return tools
    active = (signals_for(runtime) if signals is None else
              frozenset(str(signal) for signal in signals))
    return [tool for tool in tools
            if dispatch_admissible(_tool_name(tool), runtime=runtime, signals=active)]


def schema_chars(tool: Mapping[str, object]) -> int:
    """Measure one schema using the request payload's JSON character encoding."""
    return len(json.dumps(tool, ensure_ascii=False))


__all__ = [
    "HOST_SIGNALS", "MODE_ENV", "TOOL_SIGNALS", "apply", "budget_guidance_enabled",
    "dispatch_admissible",
    "enabled", "note_signal", "schema_chars", "signals_for", "tool_allowed",
]
